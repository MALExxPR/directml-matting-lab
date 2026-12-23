"""Quality gates and auto-tuning over benchmark candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class GateThresholds:
    max_mae_vs_ref_255: float = 2.0
    max_boundary_mae_255: float = 16.0
    max_excess_flicker_255: float = 1.5
    min_foreground_iou: float = 0.90
    min_frame_fg_recall: float = 0.90
    max_peak_vram_mib: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_candidate(metrics: dict, thresholds: GateThresholds) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if metrics["mae_vs_ref_255"] > thresholds.max_mae_vs_ref_255:
        failures.append(
            f"mae_vs_ref_255 {metrics['mae_vs_ref_255']:.3f} > {thresholds.max_mae_vs_ref_255}"
        )
    if metrics["excess_flicker_255"] > thresholds.max_excess_flicker_255:
        failures.append(
            f"excess_flicker_255 {metrics['excess_flicker_255']:.3f} > {thresholds.max_excess_flicker_255}"
        )
    # Boundary and foreground-recall gates only apply when the reference mask
    # contains a meaningful foreground subject (RVM is a human-matting model and
    # outputs near-zero masks on non-human geometric patterns).
    if metrics.get("foreground_present", True):
        if metrics["boundary_mae_255"] > thresholds.max_boundary_mae_255:
            failures.append(
                f"boundary_mae_255 {metrics['boundary_mae_255']:.3f} > {thresholds.max_boundary_mae_255}"
            )
        if metrics["foreground_iou"] < thresholds.min_foreground_iou:
            failures.append(
                f"foreground_iou {metrics['foreground_iou']:.3f} < {thresholds.min_foreground_iou}"
            )
        if metrics["min_frame_fg_recall"] < thresholds.min_frame_fg_recall:
            failures.append(
                f"min_frame_fg_recall {metrics['min_frame_fg_recall']:.3f} < {thresholds.min_frame_fg_recall}"
            )
    if thresholds.max_peak_vram_mib is not None:
        vram = metrics.get("peak_vram_mib")
        if vram is None or vram > thresholds.max_peak_vram_mib:
            failures.append(f"peak_vram_mib {vram} > {thresholds.max_peak_vram_mib}")
    return len(failures) == 0, failures


def summarize_sweep(sweep_results: list[dict], baseline_index: int = 0) -> dict:
    """Given raw candidate dicts (metrics + timing), flag pass/fail and pick the fastest passing one."""
    ref_s_per_frame = sweep_results[baseline_index]["timing"]["s_per_frame"]
    passing = []
    for r in sweep_results:
        ok, failures = evaluate_candidate(r["quality"], GateThresholds(**r["thresholds"]))
        r["passed"] = ok
        r["failures"] = failures
        r["speedup_vs_baseline"] = round(ref_s_per_frame / r["timing"]["s_per_frame"], 3)
        if ok:
            passing.append(r)
    best = min(passing, key=lambda r: r["timing"]["s_per_frame"]) if passing else None
    return {
        "best_config": {
            k: best[k]
            for k in ("label", "provider", "downsample_ratio", "threads", "timing")
        }
        | {"speedup_vs_baseline": best["speedup_vs_baseline"]}
        if best
        else None,
        "candidates": sweep_results,
    }
