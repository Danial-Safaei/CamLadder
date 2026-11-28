"""The system under test as an oracle for the search of version 3.

QwenOracle asks Qwen2.5-VL-3B-Instruct about a candidate image with exactly the prompt, model,
dtype, processor and greedy decoding of the official Track A failure metric (starter kit,
image_metrics_utils.Qwen25VLAnalyzer.classify_features), and reads the answer exactly as the
official metric does. The only difference is that generation may stop as soon as the answers
for the requested features have been written.

Greedy decoding is causal: every generated token depends only on the image, the prompt and the
tokens before it (the repetition penalty of the model's generation config included). Stopping
early therefore does not change the tokens that were produced, so the answers for the requested
features are those of a full generation. Qwen writes the features in the order of the prompt,
one per line, for example

    ```json
    {
      "driver_phone": ["NO"],
      "driver_safety_belt": ["YES"],
      ...

so driver_phone and driver_safety_belt (the first two) cost about 25 generated tokens instead of
about 190 for the whole answer.
"""
from __future__ import annotations

import json
import re
import time

# The answer options of the official failure prompt (starter kit, track_a_metrics.TRACK_A_FEATURE_VALUES),
# in the same order. The prompt does not depend on the scene.
_YES_NO = ("NO", "YES")
FEATURE_VALUES = {
    "driver_phone": _YES_NO,
    "driver_safety_belt": _YES_NO,
    "passenger_codriver": _YES_NO,
    "codriver_safety_belt": _YES_NO,
    "passenger_rear_seat_left": _YES_NO,
    "passenger_rear_left_safety_belt": _YES_NO,
    "passenger_rear_seat_right": _YES_NO,
    "passenger_rear_right_safety_belt": _YES_NO,
    "phone_codriver_seat": _YES_NO,
    "colabottle_codriver_seat": _YES_NO,
    "colacan_codriver_seat": _YES_NO,
    "suitcase": _YES_NO,
    "suitcase_location": ("CO_DRIVER_SEAT", "REAR_SEAT"),
    "suitcase_pose": ("FLAT", "UPWARDS"),
    "baby_seat": _YES_NO,
    "baby_seat_orientation": ("FRONT_FACING", "REAR_FACING"),
    "baby": ("NO", "UNKNOWN", "YES"),
}
KEY_ORDER = list(FEATURE_VALUES)

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"  # 'main' of the model repository on 26 Nov 2026

NOT_JSON = "<NOT JSON>"  # every feature of an answer that the official metric cannot read


def official_prompt() -> str:
    """The text of the official failure prompt (Qwen25VLAnalyzer.classify_features)."""
    schema = {key: sorted(str(value) for value in set(values)) for key, values in FEATURE_VALUES.items()}
    return (
        "Inspect this in-car image and classify every requested scene feature. "
        "Return exactly one allowed value for each feature as strict JSON only. "
        "Use UNKNOWN only when a feature cannot be determined. "
        f"Allowed values: {json.dumps(schema, ensure_ascii=True)}"
    )


def normalize(value):
    """The official reading of one answer value: a list of one element is unwrapped
    (classify_features), then str(value).strip().upper() (track_a_metrics._normalize).
    None (a missing feature or JSON null) stays None and never equals a label value."""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if value is None:
        return None
    return str(value).strip().upper()


def parse_official(answer: str):
    """What the official metric makes of a complete answer: a dict of normalised values, or None
    when the answer is not a JSON object (then every feature counts as answered wrongly)."""
    text = answer.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        prediction = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(prediction, dict):
        return None
    return {key: normalize(value) for key, value in prediction.items()}


# A complete JSON value after a feature name: a string, a flat list, null, true, false or a number.
_VALUE = r'"(?:[^"\\]|\\.)*"|\[[^\[\]]*\]|null|true|false|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?'
_PAIR = re.compile(r'"([A-Za-z0-9_]+)"\s*:\s*(' + _VALUE + r')')
_LETTER = re.compile(r"[A-Za-z0-9]")


def parse_partial(text: str) -> dict:
    """Normalised answers for the features whose value is complete in a (possibly unfinished)
    answer. As with json.loads, a feature that appears twice keeps its last value."""
    out = {}
    for key, raw in _PAIR.findall(text):
        if key not in FEATURE_VALUES:
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        out[key] = normalize(value)
    return out


class QwenOracle:
    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, StoppingCriteria

        self.torch = torch
        self.device = device
        started = time.perf_counter()
        last = None
        for revision in (REVISION, None):  # the pinned revision first, then whatever is cached
            try:
                kwargs = {"revision": revision} if revision else {}
                self.processor = AutoProcessor.from_pretrained(MODEL, **kwargs)
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    MODEL, torch_dtype="auto", device_map=device, **kwargs).eval()
                self.revision = revision or "cached"
                break
            except Exception as exc:  # noqa: BLE001
                last = exc
        else:
            raise RuntimeError(f"Qwen could not be loaded: {last!r}")
        self.load_seconds = time.perf_counter() - started
        self.prompt = official_prompt()
        self.calls = 0
        self.generated_tokens = 0
        self.seconds = 0.0
        self.last = {}
        tokenizer = self.processor.tokenizer
        self.tokenizer = tokenizer

        class _KeysDone(StoppingCriteria):
            """Stops the generation once every requested feature has a complete value."""

            def __init__(self, start: int, keys):
                self.start = start
                self.keys = set(keys)
                self.fired = False

            def __call__(self, input_ids, scores, **kwargs):
                text = tokenizer.decode(input_ids[0, self.start:], skip_special_tokens=True)
                done = self.keys.issubset(parse_partial(text))
                self.fired = self.fired or done
                return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

        self._KeysDone = _KeysDone

    def _margins(self, tokens, scores, answer: str) -> dict:
        """For each answered feature: the gap between the best and the second-best (processed)
        logit at the first token of its value. A small gap marks an answer that could change on
        other hardware or software; it is recorded for analysis only."""
        out = {}
        if not scores:
            return out
        ends, n = [], len(tokens)

        def end(i):
            while len(ends) <= i:
                ends.append(len(self.tokenizer.decode(tokens[: len(ends) + 1], skip_special_tokens=True)))
            return ends[i]

        for match in _PAIR.finditer(answer):
            key = match.group(1)
            if key not in FEATURE_VALUES:
                continue
            letter = _LETTER.search(answer, match.start(2), match.end(2))
            if not letter:
                continue
            pos = letter.start()
            index = next((i for i in range(n) if end(i) > pos), None)
            if index is None or index >= len(scores):
                continue
            top = self.torch.topk(scores[index][0].float(), 2).values
            out[key] = round(float(top[0] - top[1]), 3)
        return out

    def ask(self, image, keys=None) -> dict:
        """Answers of the system under test, read as the official metric reads them.

        keys=None asks for the whole answer: the result holds all 17 features, None for a
        feature the answer does not give and NOT_JSON for all of them when the answer is not
        JSON (both count as wrong in the official metric). With keys, the generation stops once
        those features have a complete value; the result then holds the features written so far.
        """
        from transformers import StoppingCriteriaList

        torch = self.torch
        started = time.perf_counter()
        image = image.convert("RGB")  # the evaluator reads the saved PNG with .convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": self.prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt")
        inputs = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}
        start = inputs["input_ids"].shape[1]
        rule = self._KeysDone(start, keys) if keys else None
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                      stopping_criteria=StoppingCriteriaList([rule]) if rule else None,
                                      output_scores=True, return_dict_in_generate=True)
        new = out.sequences[0, start:]
        answer = self.processor.batch_decode(new[None], skip_special_tokens=True)[0]
        early = bool(rule is not None and rule.fired)
        if early:
            answers = parse_partial(answer)
        else:
            official = parse_official(answer)
            if official is None:
                answers = {key: NOT_JSON for key in KEY_ORDER}
            else:
                answers = {key: official.get(key) for key in KEY_ORDER}
        try:
            margins = self._margins(new.tolist(), out.scores, answer)
        except Exception:  # noqa: BLE001 - margins are for analysis only
            margins = {}
        seconds = time.perf_counter() - started
        self.calls += 1
        self.generated_tokens += int(new.shape[0])
        self.seconds += seconds
        self.last = {"answer": answer, "complete": not early, "tokens": int(new.shape[0]),
                     "seconds": round(seconds, 3), "margins": margins}
        return answers

    def close(self) -> None:
        self.model = None
        import gc
        gc.collect()
        try:
            self.torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
