FROM isu-challenge-base

# Version 3 asks Qwen2.5-VL-3B-Instruct (the system under test of the leaderboard) about candidate
# images while it translates. The weights are downloaded while the image is built, into HF_HOME
# (/opt/huggingface in the base image), which stays readable when the evaluation runs the
# container as a non-root user without network access. The revision is pinned for
# reproducibility ('main' of the model repository on 26 Nov 2026).
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct', revision='66285546d2b821cf421d4f5eb2576359d3770cd3')" \
 && chmod -R a+rX "$HF_HOME"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# The translator itself only needs NumPy, Pillow, SciPy, scikit-image, PyTorch and transformers,
# which the base image provides. translator.py and its data files are read from the submission
# folder that the runner mounts at /submission.
