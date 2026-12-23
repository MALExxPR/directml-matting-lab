# directml-matting-lab

Quality-gated benchmark and parameter tuner for [Robust Video Matting (RVM)](https://github.com/PeterL1n/RobustVideoMatting) on Windows DirectML GPUs and CPU.

On consumer laptops with 8 GB of VRAM, moving RVM inference from CPU to DirectML is 5 to 15 times faster. The hard part is choosing `downsample_ratio` and session settings without quietly blurring hair edges or dropping thin foreground details for a frame. This tool measures that trade-off explicitly and only recommends configurations that pass all quality gates.

## Measured results

Hardware: Windows 11 laptop, NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM), `onnxruntime-directml` 1.24.4.
Input: 24-frame sequence at 1280x720 (720p), local human footage used for verification and **not redistributed**. Reference is CPU inference at `downsample_ratio=0.4` and 2 intra-op threads. Metrics are computed against the CPU reference alpha masks (all error metrics in 0–255 alpha units).

### RVM ResNet50 (`rvm_resnet50_fp32.onnx`)

| Config | Ratio | s/frame | Speedup | MAE vs ref | Edge MAE | Excess flicker | Worst-frame FG recall | Passed gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| CPU baseline | 0.4 | 0.4540 | 1.00x | 0.000 | 0.000 | 0.000 | 1.000 | yes |
| DirectML `r0.20` | 0.2 | 0.0253 | 17.96x | 3.252 | 30.933 | 2.503 | 0.981 | **NO** |
| DirectML `r0.35` | 0.35 | 0.0305 | 14.91x | 1.190 | 13.713 | 0.857 | 0.980 | yes |
| **Selected: DirectML `r0.40`** | **0.4** | **0.0302** | **15.01x** | **0.000** | **0.000** | **0.000** | **1.000** | **yes** |
| DirectML `r0.50` | 0.5 | 0.0398 | 11.42x | 1.179 | 13.875 | 0.976 | 0.979 | yes |

At ratio `0.4`, DirectML produces masks identical to CPU (`0.000` mean alpha error across all 24 frames) while running at **~33 fps instead of 2.2 fps**. Ratio `0.2` is slightly faster still, but the gates reject it for edge and temporal degradation.

### RVM MobileNetV3 (`rvm_mobilenetv3_fp32.onnx`)

Same clip and reference. Ratios swept: `0.35, 0.4, 0.45, 0.55`.

| Config | Ratio | s/frame | Speedup | MAE vs ref | Edge MAE | Excess flicker | Worst-frame FG recall | Passed gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| CPU baseline | 0.4 | 0.1443 | 1.00x | 0.000 | 0.000 | 0.000 | 1.000 | yes |
| **Selected: DirectML `r0.35`** | **0.35** | **0.0261** | **5.52x** | **1.210** | **15.816** | **1.100** | **0.985** | **yes** |
| DirectML `r0.40` | 0.4 | 0.0458 | 3.15x | 0.000 | 0.000 | 0.000 | 1.000 | yes |
| DirectML `r0.45` | 0.45 | 0.0322 | 4.49x | 1.046 | 14.404 | 0.920 | 0.984 | yes |
| DirectML `r0.55` | 0.55 | 0.0304 | 4.75x | 1.398 | 18.085 | 1.270 | 0.981 | **NO** |

Raw JSON reports for these runs are in [`results/`](results/). Timings vary slightly with machine load; run the CLI on your own clip to reproduce.

## Why global MAE alone is not enough

A mask that loses a thin limb strip on a single frame can still have a low global mean error, because most pixels in a frame are background. The gates here combine:

- **Global MAE vs reference** (`max_mae_vs_ref_255`, default `2.0`).
- **Boundary MAE** (`max_boundary_mae_255`, default `16.0`): MAE restricted to a band around reference silhouette edges, where hair and thin limbs live. Default tolerance allows normal softness changes when `downsample_ratio` changes (typically 13–16/255 on fine edges) while rejecting coarse blur (~30/255).
- **Per-pixel excess temporal flicker** (`max_excess_flicker_255`, default `1.5`): positive frame-to-frame alpha change beyond the reference, computed per pixel so a one-frame dropout is not averaged away by motion elsewhere.
- **Foreground IoU and worst-frame foreground recall** (`min_foreground_iou` default `0.90`, `min_frame_fg_recall` default `0.90`): the worst single frame must keep at least 90% of the reference foreground. This catches one- or two-frame limb dropouts that aggregate recall hides.
- **Optional VRAM ceiling** (`--max-vram-mib`): peak GPU memory sampled from `nvidia-smi` during the measured pass.

## Install

Requires Python 3.10+ on Windows (CPU-only runs also work on Linux/macOS).

```bash
pip install -e ".[test]"
pytest -q
```

### Installing `onnxruntime-directml` without breaking CPU `onnxruntime`

`onnxruntime` and `onnxruntime-directml` both install into the `onnxruntime` package path and overwrite each other if installed into the same environment. Two reliable options:

1. **Separate venv (simplest):** create a dedicated venv with `onnxruntime-directml` and run the CLI inside it.
2. **Isolated folder (used for the results above):** install `onnxruntime-directml` into its own folder and pass `--ort-dir` so `directml-matting-lab` loads that build directly while keeping your main environment untouched:

```bash
pip install onnxruntime-directml==1.24.4 --target C:\tools\ort_dml --upgrade
```

Our `create_rvm_session` checks `session.get_providers()` and raises an error if DirectML was requested but the session fell back to CPU, so benchmark numbers are never silently CPU timings.

## Quickstart

1. Download RVM weights from the official upstream release (see [License and upstream weights](#license-and-upstream-weights)):

```bash
python scripts/download_rvm.py --model rvm_resnet50_fp32.onnx
```

2. Run on your own sequence of image frames (JPG or PNG) for real human-matting quality gates:

```bash
python -m dml_matting_lab.cli \
  --model models/rvm_resnet50_fp32.onnx \
  --devices dml \
  --input-dir C:\path\to\frames \
  --width 1280 --height 720 --frames 24 \
  --ratios 0.2,0.35,0.4,0.5 \
  --out-json out/report.json --out-md out/report.md
```

Omit `--input-dir` to run an offline deterministic synthetic clip (no files needed). Note that RVM is a **human-matting model**: on non-human geometric patterns its recurrent state converges to near-zero masks. When the reference foreground covers less than 0.5% of pixels, the report flags `foreground_present: false` and gates on global MAE and flicker only, instead of pretending boundary/IoU scores are meaningful on background noise. Use real human footage (`--input-dir`) for semantic matting tuning.

## How Codex CLI and OpenAI models are used in maintenance

This project is built to use Codex CLI and OpenAI API models as part of its day-to-day maintenance loop, with human sign-off before any merge:

- **Repository instructions for Codex CLI (`AGENTS.md`):** defines verification commands and non-negotiable rules for any agent proposing speed optimizations (never loosen quality gates, never count warmup in timing, never report CPU fallback as DirectML).
- **Advisory PR review (`scripts/codex_pr_review.py` + `.github/workflows/pr-review.yml`):** reviews diffs against failure modes specific to this project (unnoticed CPU fallback, recurrent-state leaks across measured runs, timing loops polluted by model load, weakened gates). The script runs in `--dry-run` mode in CI without network access unless the maintainer sets `OPENAI_API_KEY`. It calls the OpenAI Responses API with `OPENAI_REVIEW_MODEL` (default `gpt-5.1-codex`).
- **Planned Codex-driven optimization loop:** Codex CLI agents proposing changes to session options, memory patterns or parameter-search strategies in isolated branches, each validated by `pytest` and a benchmark quality-gate run before a human maintainer reviews the PR. See [`docs/codex-workflows.md`](docs/codex-workflows.md).

More detail on how API credits would be spent is in [`docs/codex-workflows.md`](docs/codex-workflows.md).

## Project status and roadmap

Maintained by Moisés López Echemendia ([moiseslopez.app](https://moiseslopez.app)). Current release is `0.1.0`, built from real Windows GPU matting work on an RTX 5070 Laptop with 8 GB VRAM.

Near-term roadmap:

- Batch/frame-chunk scheduling to reduce peak VRAM when decoding, segmentation and rendering compete on 8 GB cards.
- Semi-automatic parameter search with Codex CLI proposing candidate session/scheduler changes evaluated by the quality gate.
- Pre-exported mask and flicker overlays for visual inspection of failed candidates.

## Testing

```bash
pytest -q
python scripts/codex_pr_review.py --diff-file README.md --dry-run
```

Unit tests run on CPU with no network access and no model downloads.

## License and upstream weights

This repository's source code is MIT licensed (see [`LICENSE`](LICENSE)). **No model weights or video frames are bundled or committed.**

The download script fetches RVM weights from the official `PeterL1n/RobustVideoMatting` v1.0.0 release. Upstream RobustVideoMatting is licensed under **GPL-3.0**; review its license before commercial or redistributed use of the model weights. Downloading weights separately keeps this MIT-licensed tooling separate from those model weights.
