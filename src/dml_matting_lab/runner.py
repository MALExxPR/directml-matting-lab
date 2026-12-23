"""RVM inference runner with recurrent-state warmup and resource measurement."""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np
import psutil


class VramMonitor:
    """Samples NVIDIA VRAM (MiB) in a background thread when nvidia-smi exists."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "VramMonitor":
        def loop() -> None:
            while not self._stop.is_set():
                try:
                    out = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=3,
                    )
                    first = out.stdout.strip().splitlines()[0]
                    self.samples.append(int(first.strip()))
                except Exception:
                    pass
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    @property
    def peak_mib(self) -> float | None:
        return float(max(self.samples)) if self.samples else None


def _run_frame(session, frame_rgb01: np.ndarray, states: list, ratio: float, downsample_ratio: float | None = None):
    dr = float(downsample_ratio if downsample_ratio is not None else ratio)
    x = np.ascontiguousarray(frame_rgb01.transpose(2, 0, 1)[None], dtype=np.float32)
    feed = {
        "src": x,
        "r1i": states[0],
        "r2i": states[1],
        "r3i": states[2],
        "r4i": states[3],
        "downsample_ratio": np.array([dr], dtype=np.float32),
    }
    _, pha, *new_states = session.run(None, feed)
    return np.clip(pha[0, 0], 0.0, 1.0).astype(np.float32), new_states


def run_clip(
    session,
    frames: np.ndarray,
    downsample_ratio: float = 0.4,
    warmup_frames: int = 4,
    measure_peak_rss: bool = True,
) -> tuple[np.ndarray, dict]:
    """Run RVM on a clip. Warmup stabilizes recurrent state and is excluded from timing."""
    h, w = frames.shape[1], frames.shape[2]
    proc = psutil.Process()
    rss_start = proc.memory_info().rss / (1024 * 1024)

    states = [np.zeros((1, 1, 1, 1), np.float32) for _ in range(4)]
    warm_n = min(warmup_frames, len(frames))
    t_warm = time.perf_counter()
    for idx in range(warm_n - 1, -1, -1):
        _, states = _run_frame(session, frames[idx], states, downsample_ratio)
    warmup_s = time.perf_counter() - t_warm

    # Fresh recurrent state for the measured pass so all configs start equal.
    states = [np.zeros((1, 1, 1, 1), np.float32) for _ in range(4)]
    pred = np.empty((len(frames), h, w), dtype=np.float32)
    with VramMonitor() as mon:
        t0 = time.perf_counter()
        for k in range(len(frames)):
            pred[k], states = _run_frame(session, frames[k], states, downsample_ratio)
        elapsed = time.perf_counter() - t0

    rss_end = proc.memory_info().rss / (1024 * 1024)
    s_per_frame = elapsed / max(1, len(frames))
    stats = {
        "frames": len(frames),
        "width": w,
        "height": h,
        "downsample_ratio": downsample_ratio,
        "inference_s": round(elapsed, 4),
        "s_per_frame": round(s_per_frame, 5),
        "fps": round(1.0 / s_per_frame, 2) if s_per_frame > 0 else 0.0,
        "warmup_s": round(warmup_s, 4),
        "peak_vram_mib": mon.peak_mib,
        "process_rss_mib_end": round(rss_end, 1),
        "process_rss_delta_mib": round(rss_end - rss_start, 1) if measure_peak_rss else None,
    }
    return pred, stats
