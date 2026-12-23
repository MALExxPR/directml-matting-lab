from dml_matting_lab.gate import GateThresholds, evaluate_candidate, summarize_sweep


def _q(mae=0.0, edge=0.0, flick=0.0, iou=1.0, recall=1.0):
    return {
        "mae_vs_ref_255": mae,
        "p99_vs_ref_255": mae * 2,
        "boundary_mae_255": edge,
        "excess_flicker_255": flick,
        "foreground_iou": iou,
        "min_frame_fg_recall": recall,
    }


def test_fast_but_degrading_config_fails_gates():
    th = GateThresholds().to_dict()
    rows = [
        {"label": "cpu-baseline", "provider": "CPUExecutionProvider", "downsample_ratio": 0.4, "threads": 2,
         "timing": {"s_per_frame": 0.10}, "quality": _q(), "thresholds": th},
        {"label": "broken-fast", "provider": "DmlExecutionProvider", "downsample_ratio": 0.2, "threads": 2,
         "timing": {"s_per_frame": 0.02},
         "quality": _q(mae=4.0, edge=12.0, flick=2.0, iou=0.6, recall=0.3), "thresholds": th},
        {"label": "clean-fast", "provider": "DmlExecutionProvider", "downsample_ratio": 0.35, "threads": 2,
         "timing": {"s_per_frame": 0.05},
         "quality": _q(mae=0.05, edge=0.2, flick=0.01, iou=0.995, recall=0.99), "thresholds": th},
    ]
    out = summarize_sweep(rows)
    assert out["candidates"][0]["passed"] is True  # reference must pass its own gates
    assert out["candidates"][1]["passed"] is False
    assert out["candidates"][2]["passed"] is True
    assert out["best_config"]["label"] == "clean-fast"
    assert out["best_config"]["speedup_vs_baseline"] == 2.0


def test_vram_cap_enforced():
    th = GateThresholds(max_peak_vram_mib=2000)
    m = _q() | {"peak_vram_mib": 3500}
    ok, failures = evaluate_candidate(m, th)
    assert ok is False and any("peak_vram_mib" in f for f in failures)
