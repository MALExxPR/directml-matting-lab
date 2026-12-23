import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_codex_pr_review_dry_run_makes_no_network_call(tmp_path):
    diff_file = tmp_path / "sample.diff"
    diff_file.write_text("diff --git a/a.py b/a.py\n+print('hello')\n", encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "codex_pr_review.py"),
         "--diff-file", str(diff_file), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(out.stdout.strip())
    assert data["dry_run"] is True
    assert data["prompt_chars"] > data["diff_chars"]


def test_download_script_rejects_unknown_model():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "download_rvm.py"), "--model", "evil.onnx"],
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0
