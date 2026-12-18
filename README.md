# CamLadder

Label-preserving test generation for an in-cabin vision-language model, with the system under test in the loop.
Entry of Team 28 (Danial Safaei, WMG, University of Warwick) in Track A of the ISU-Challenge at ICSE 2027.

Version v1.0.0 (28 Nov 2026). Archived on Zenodo: https://doi.org/10.5281/zenodo.24631357
`transfer/revision_tests.py` and its output were added on 18 Dec 2026, after v1.0.0, for the revision of the report.

CamLadder translates a simulated cabin image into a camera-like image with a region-aware camera model that is
fitted once on the 30 public image pairs. It then tries a short ladder of appearance variations, asks the system
under test (Qwen2.5-VL-3B-Instruct) about each candidate, and returns the mildest one that is predicted to fail.
A rule on the scene labels decides which scenes are searched. Nothing is trained.

## What is in this repository

| Folder | Content |
|---|---|
| `camladder/` | The final entry (version 3.1, theta = 0.8): translator, camera model with its fitted coefficients, variations, oracle, policy and Dockerfile. The code has an optional trim offset. The final policy switches it off (`region_field` 0) |
| `policies/` | The policy files of the local runs. `policies/official/` holds the four policies exactly as they were sent for the official runs |
| `versions/` | The code of the earlier versions: `submission` (version 1), `submission_v2` (version 2), `submission_v3` (version 3), `submission_v4` (version 3.1 as first submitted) |
| `experiments/`, `tools/` | The scripts of the local runs on the public scenes, and the scripts that fitted the camera model. The comment at the top of each script says what it does |
| `results/public_runs/` | Result files, logs and cached answers of the local runs 1 to 5 (starter kit metric code, 30 public scenes, NVIDIA RTX 4000 Ada) |
| `results/l40_run/` | The code of the final entry run on an NVIDIA L40 with theta = 0.8, 0 and 1.0 |
| `transfer/` | The transfer study: scripts, the statistical tests with their output, and every answer of the twelve models (`answers/<model>/answers.jsonl`). `manifest.json` maps image ids to scenes and variations |

Not included: model weights, the challenge data, real photos and generated images. The Dockerfile downloads the
weights of the system under test at a pinned revision. The images of the transfer study can be made again from the
public data with `transfer/dump_candidates.py`.

## Official results

30 withheld scenes, organisers' evaluator, NVIDIA L4. Diversity of all 30 labels: 0.234.

| Version | theta | Failing scenes | Failing features | Diversity | FID | KL | PSNR | SAM IoU | s/scene |
|---|---|---|---|---|---|---|---|---|---|
| 1: camera model + backlight | - | 20/30 | 29/285 | 0.251 | 166.2 | 0.863 | 13.04 | 0.660 | 0.53 |
| 3: search, every scene | 0 | 28/30 | 45/285 | 0.229 | 123.6 | 0.051 | 14.53 | 0.692 | 12.16 |
| 3.1: diversity-aware (final) | 0.8 | 25/30 | 40/285 | 0.236 | 122.2 | 0.051 | 14.57 | 0.691 | 10.37 |
| 3.1: diversity-aware | 1.0 | 17/30 | 26/285 | 0.257 | 118.1 | 0.050 | 14.61 | 0.700 | 5.15 |

Source: the evaluation comments of pull request 41 in the starter kit repository.

Code and policy of each official run:

| Version | Code | Policy that was sent |
|---|---|---|
| 1 | `versions/submission` | `policies/official/policy_sent_20261126_110423.json` |
| 3, theta 0 | `versions/submission_v3` | `policies/official/policy_sent_20261127_132414.json` (the same file as `policies/v3_local_t24.json`) |
| 3.1, theta 1.0 | `versions/submission_v4` | `policies/official/policy_sent_20261127_145138.json` (the same file as `policies/v4_div.json`) |
| 3.1, theta 0.8 (final) | `camladder` | `policies/official/policy_sent_20261127_171511.json` (the same file as `policies/v5_div08_notrim.json` and `camladder/policy.json`) |

The `policy.json` inside a folder of `versions/` is the working copy of that folder. It is not always the policy
that was sent.

## How to run

1. Get the starter kit and the public data: https://github.com/isu-challenge/Starterkit-ICSE-2027
   All runs here used commit c80cdbd of the starter kit.
2. `camladder/` is a translator folder in the sense of the starter kit. Use the kit's `track_a/translate_cli.py`
   with `--translator-dir camladder --data-dir <public data> --output <folder>`. The kit's README describes the
   evaluator.
3. To use another policy, set the environment variable `ISU_POLICY` to a policy file.
4. The search runs the system under test, so in practice it needs a GPU. The official runs used an NVIDIA L4. The
   local runs used an NVIDIA RTX 4000 Ada and an NVIDIA L40.

On one machine, translating a scene again gives the same image (checked on three scenes in runs 3 to 5 and in the
L40 run). The system under test does not give exactly the same answers on every GPU, so the chosen variation can
differ between machines.

## Reproduce the numbers of the report

**Table III and the statistics of the transfer study (CPU only, about a minute).** These steps were tested from
this folder layout.

1. Copy the folder `labels` of the public data to `transfer/labels` (30 files `sample_000NN.json`). The folder is
   listed in `.gitignore`, so the challenge data are not committed by accident.
2. `python transfer/transfer_tests.py --bundle transfer --results transfer/answers`
3. `python transfer/transfer_tests.py --bundle transfer --results transfer/answers --robust`
4. `python transfer/analyse_transfer.py --bundle transfer --results transfer/answers`

The three outputs are stored, in this order, in `transfer/transfer_tests_output_28Nov.txt`. With Python 3.13.18,
SciPy 1.18.1 and NumPy 2.5.3 all three are reproduced exactly. With SciPy 1.17.1, three p-values in each of the
first two outputs differ in the second decimal. All of them belong to the comparison with the matched random
baseline (for example 0.945 instead of 0.931). Nothing else changes.

**Numbers added in the revision of the report (CPU only, a few seconds).** With `transfer/labels` in place (step 1):
`python transfer/revision_tests.py --bundle transfer --results transfer/answers --runs results/public_runs`.
It reproduces the column "Fixed" of Table III and its tests (RQ4), the scenes each selection changed
(Section III) and the cross-check of the five questioned scenes (Threats to Validity). From the logged results of
runs 2 and 3 it also reproduces the new row of Table II, the worked example of Section II-E, the 10,000 random
scene orders of RQ2 and the in-sample check of the failure estimate (Section II-D). The output is stored in
`transfer/revision_tests_output_18Dec.txt` (Python 3.13.18, SciPy 1.18.1, NumPy 2.5.3).

**Table II and the other numbers on the public scenes (GPU).** The run scripts in `experiments/` were called like
this: `python experiments/run5/run5.py --kit <starter kit> --data <public data> --sub <translator folder>
--out <result folder> --variants <name>=<policy file> [<name>=<policy file> ...]`. The first lines of each log in
`results/` show the translator folder, the policies and the software versions of that run.

**Table I (official results).** These come from the organisers' evaluator on the withheld scenes and cannot be
repeated without those scenes. The evaluation comments are public in pull request 41 of the starter kit repository.

## Versions

- Local runs (NVIDIA RTX 4000 Ada): Python 3.11.18, NumPy 2.4.6, Pillow 13.0.0, SciPy 1.17.1, scikit-image 0.26.0,
  PyTorch 2.6.0 (CUDA 12.4), Transformers 4.57.6.
- L40 run and transfer study: Python 3.11.15 and the pinned packages in `transfer/run_transfer.sh`.
- Statistics: Python 3.13.18, SciPy 1.18.1, NumPy 2.5.3.
- Model revisions: `transfer/answers/<model>/meta.json`, and the Dockerfile for the system under test.

## Notes

- Private path prefixes in the logs were replaced by `<ISU_FOLDER>`, `<HPC_HOME>` and `<USER_HOME>`.
- Claude (Anthropic) helped to write the code and the analysis scripts, under the author's direction. The report
  says so in its acknowledgment.
- Licence: MIT for the code in this repository. See `LICENSE` and `NOTICE`.
