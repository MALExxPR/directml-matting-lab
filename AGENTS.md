# AGENTS.md

Instructions for Codex CLI and other coding agents working in this repository.

## What this project does

`directml-matting-lab` benchmarks and auto-tunes Robust Video Matting (RVM) on Windows
DirectML GPUs (and CPU) under strict temporal-quality gates. A configuration is only
useful if it is faster **and** does not drop thin props or add flicker.

## Setup and verification commands

Run these before proposing any change, and again after your edit:

```bash
pip install -e ".[test]"
pytest -q
python scripts/codex_pr_review.py --diff-file AGENTS.md --dry-run
```

If an RVM model and DirectML runtime are available locally, run the benchmark smoke test:

```bash
python scripts/download_rvm.py --model rvm_mobilenetv3_fp32.onnx
python -m dml_matting_lab.cli --model models/rvm_mobilenetv3_fp32.onnx --devices cpu,dml \
  --frames 12 --width 640 --height 360 --ort-dir /path/to/ort_dml
```

## Hard rules for agent-proposed changes

- Never remove or loosen `QualityGate` thresholds just to make a benchmark pass.
- Never report DirectML timing if the session fell back to `CPUExecutionProvider`.
- Never include warmup frames or model loading inside timed `s_per_frame`.
- Keep unit tests free of model downloads and network calls; they must run on CPU.
- Do not commit `.onnx` weights, client footage, or personal data.
- Codex CLI proposals are candidates only. A human maintainer reviews and merges.
