"""Command-line benchmark and quality-gated auto-tuner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .gate import GateThresholds, summarize_sweep
from .metrics import (
    boundary_mae_255,
    excess_flicker_255,
    foreground_iou,
    mae_255,
    min_frame_foreground_recall,
)
from .runner import run_clip
from .session import create_rvm_session
from .synthetic import generate_clip


def load_frames_dir(input_dir: str | Path, max_frames: int, width: int | None = None, height: int | None = None) -> np.ndarray:
    files = sorted(
        p for p in Path(input_dir).iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.stem.lower().startswith(("rgb", "frame", "img", "0"))
    )
    if not files:
        files = sorted(p for p in Path(input_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(files) < 2:
        raise ValueError(f"Need at least 2 image frames in {input_dir}; found {len(files)}.")
    files = files[:max_frames]
    imgs = []
    target_wh = None
    for p in files:
        im = Image.open(p).convert("RGB")
        if target_wh is None:
            if width and height:
                target_wh = (width, height)
            else:
                target_wh = im.size
        imgs.append(np.asarray(im.resize(target_wh, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)
    return np.stack(imgs)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark RVM video matting on CPU and DirectML with quality gates."
    )
    p.add_argument("--model", required=True, help="Path to RVM ONNX model (see scripts/download_rvm.py).")
    p.add_argument("--devices", default="cpu,dml", help="Comma-separated subset of: cpu,dml")
    p.add_argument("--input-dir", default=None, help="Optional folder of local image frames (e.g. your own footage). Defaults to built-in synthetic clip.")
    p.add_argument("--ort-dir", default=None, help="Optional folder with an isolated onnxruntime-directml install.")
    p.add_argument("--width", type=int, default=None, help="Frame width (default: 960 for synthetic, native for --input-dir).")
    p.add_argument("--height", type=int, default=None, help="Frame height (default: 540 for synthetic, native for --input-dir).")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--ref-ratio", type=float, default=0.4, help="Baseline CPU downsample_ratio used as quality reference.")
    p.add_argument("--ref-threads", type=int, default=2)
    p.add_argument("--ratios", default="0.2,0.3,0.5,0.65", help="Candidate ratios to sweep on accelerated providers.")
    p.add_argument("--threads", default="2", help="Candidate intra-op thread counts.")
    p.add_argument("--max-mae", type=float, default=2.0)
    p.add_argument("--max-boundary-mae", type=float, default=16.0)
    p.add_argument("--max-flicker", type=float, default=1.5)
    p.add_argument("--min-iou", type=float, default=0.90)
    p.add_argument("--min-fg-recall", type=float, default=0.90)
    p.add_argument("--max-vram-mib", type=float, default=None)
    p.add_argument("--include-cpu-sweep", action="store_true", help="Also sweep ratios on CPU (slow).")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    return p


def run_benchmark(args: argparse.Namespace) -> dict:
    devices = [d.strip().lower() for d in args.devices.split(",") if d.strip()]
    if "cpu" not in devices:
        devices.insert(0, "cpu")

    if args.input_dir:
        frames = load_frames_dir(args.input_dir, args.frames, args.width, args.height)
        source = "local-frames"
    else:
        clip = generate_clip(
            n_frames=args.frames,
            width=args.width or 960,
            height=args.height or 540,
            seed=args.seed,
        )
        frames = clip.frames
        source = f"synthetic(seed={args.seed})"

    thresholds = GateThresholds(
        max_mae_vs_ref_255=args.max_mae,
        max_boundary_mae_255=args.max_boundary_mae,
        max_excess_flicker_255=args.max_flicker,
        min_foreground_iou=args.min_iou,
        min_frame_fg_recall=args.min_fg_recall,
        max_peak_vram_mib=args.max_vram_mib,
    )

    ratios = sorted({float(x) for x in args.ratios.split(",") if x.strip()})
    thread_counts = sorted({int(x) for x in args.threads.split(",") if x.strip()})

    ref_session, ref_active = create_rvm_session(
        args.model, provider="cpu", threads=args.ref_threads, ort_dir=args.ort_dir
    )
    ref_pred, ref_timing = run_clip(ref_session, frames, downsample_ratio=args.ref_ratio)
    del ref_session
    fg_present = float(np.mean(ref_pred >= 0.5)) >= 0.005

    def quality_vs_ref(pred: np.ndarray) -> dict:
        return {
            "mae_vs_ref_255": round(mae_255(pred, ref_pred), 4),
            "boundary_mae_255": round(boundary_mae_255(pred, ref_pred), 4),
            "excess_flicker_255": round(excess_flicker_255(pred, ref_pred), 4),
            "foreground_iou": round(foreground_iou(pred, ref_pred), 4),
            "min_frame_fg_recall": round(min_frame_foreground_recall(pred, ref_pred), 4),
            "foreground_present": fg_present,
        }

    raw: list[dict] = [
        {
            "label": "cpu-baseline",
            "provider": ref_active,
            "downsample_ratio": args.ref_ratio,
            "threads": args.ref_threads,
            "timing": ref_timing,
            "thresholds": thresholds.to_dict(),
            "quality": quality_vs_ref(ref_pred),
        }
    ]
    configs: list[tuple[str, str, float, int]] = []
    for dev in devices:
        if dev == "cpu" and not args.include_cpu_sweep:
            continue
        for th in thread_counts:
            for r in ratios:
                if dev == "cpu" and r == args.ref_ratio and th == args.ref_threads:
                    continue
                configs.append((f"{dev}-r{r:.2f}-t{th}", dev, r, th))

    for label, provider, ratio, threads in configs:
        session, active = create_rvm_session(
            args.model, provider=provider, threads=threads, ort_dir=args.ort_dir
        )
        pred, timing = run_clip(session, frames, downsample_ratio=ratio)
        del session
        raw.append(
            {
                "label": label,
                "provider": active,
                "downsample_ratio": ratio,
                "threads": threads,
                "timing": timing,
                "thresholds": thresholds.to_dict(),
                "quality": quality_vs_ref(pred),
            }
        )

    summary = summarize_sweep(raw, baseline_index=0)
    return {
        "benchmark": "rvm-quality-gated",
        "input_source": source,
        "reference": {
            "provider": ref_active,
            "downsample_ratio": args.ref_ratio,
            "threads": args.ref_threads,
            "timing": ref_timing,
        },
        "thresholds": thresholds.to_dict(),
        **summary,
    }


def format_markdown(report: dict) -> str:
    ref = report["reference"]
    best = report["best_config"]
    sel = f"`{best['label']}` ({best['speedup_vs_baseline']}x speedup)" if best else "none (no candidate passed all gates)"
    lines = [
        "## Benchmark summary",
        "",
        f"- Input: `{report['input_source']}`",
        f"- Reference: `{ref['provider']}`, ratio `{ref['downsample_ratio']}`, threads `{ref['threads']}`, "
        f"`{ref['timing']['s_per_frame']:.4f}` s/frame (`{ref['timing']['fps']}` fps).",
        f"- Selected config: {sel}",
        "",
        "| Config | Ratio | Threads | s/frame | Speedup | MAE (0-255) | Edge MAE | Flicker | Worst-frame FG recall | Passed gates |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for c in report["candidates"]:
        t, q = c["timing"], c["quality"]
        lines.append(
            f"| {c['label']} | {c['downsample_ratio']} | {c['threads']} "
            f"| {t['s_per_frame']:.4f} | {c['speedup_vs_baseline']}x | {q['mae_vs_ref_255']:.3f} "
            f"| {q['boundary_mae_255']:.3f} | {q['excess_flicker_255']:.3f} | {q['min_frame_fg_recall']:.3f} | {'yes' if c['passed'] else 'NO'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_benchmark(args)
    md = format_markdown(report)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
