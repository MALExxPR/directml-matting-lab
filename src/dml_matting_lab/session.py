"""ONNX Runtime session creation for CPU and DirectML providers.

If you installed onnxruntime-directml into a separate directory (recommended so a
CPU-only onnxruntime install in the same environment is not overwritten), pass its
path via --ort-dir or ORT_EXTERNAL_DIR before importing this module's session
factory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any


def load_onnxruntime(ort_dir: str | Path | None = None) -> Any:
    """Return an onnxruntime module, optionally loaded from an external folder."""
    target = str(ort_dir or os.environ.get("ORT_EXTERNAL_DIR") or "")
    if target:
        target = str(Path(target).resolve())
        if target not in sys.path:
            sys.path.insert(0, target)
    import onnxruntime as ort

    return ort


def create_rvm_session(
    model_path: str | Path,
    provider: str = "cpu",
    device_id: int = 0,
    threads: int = 2,
    ort_dir: str | Path | None = None,
    intra_op_threads: int | None = None,
    enable_mem_pattern: bool = False,
) -> tuple[Any, str]:
    """Create an RVM ONNX Runtime session and verify the active provider.

    Returns (session, active_provider_name). Raises RuntimeError if the caller
    asked for DirectML and the session silently fell back to CPU only.
    """
    ort = load_onnxruntime(ort_dir)
    model_path = str(Path(model_path).resolve())
    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run scripts/download_rvm.py first."
        )

    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_op_threads if intra_op_threads is not None else threads
    so.enable_mem_pattern = enable_mem_pattern
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    if provider.lower() == "dml":
        providers: list[Any] = [
            ("DmlExecutionProvider", {"device_id": device_id}),
            "CPUExecutionProvider",
        ]
    elif provider.lower() == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        raise ValueError(f"Unknown provider {provider!r}; expected 'cpu' or 'dml'.")

    session = ort.InferenceSession(model_path, so, providers=providers)
    active = session.get_providers()[0]
    if provider.lower() == "dml" and active != "DmlExecutionProvider":
        raise RuntimeError(
            f"Requested DirectML but active provider is {active!r}. "
            f"Available providers: {session.get_providers()}"
        )
    return session, active
