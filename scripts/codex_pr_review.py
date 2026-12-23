#!/usr/bin/env python3
"""Generate an automated pull-request review using the OpenAI Responses API.

Maintainer workflow, not an auto-merge bot:
  - Run locally or from .github/workflows/pr-review.yml when OPENAI_API_KEY is set.
  - Prints a Markdown review focused on memory regressions, provider fallback,
    silent quality loss and test coverage. A human reviews before merging.
  - --dry-run builds and prints the prompt without making any network call.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request

REVIEW_INSTRUCTIONS = (
    "You are reviewing a Python pull request for an ONNX Runtime video matting "
    "benchmark and tuning library. Focus only on defects that would corrupt "
    "benchmark numbers or degrade output quality silently: (1) DirectML to CPU "
    "fallback going unnoticed, (2) timing loops including warmup or model load, "
    "(3) recurrent state leaks between measured runs, (4) quality gates bypassed "
    "by rounding or missing metrics, (5) unbounded memory or VRAM growth, and "
    "(6) missing tests for changed logic. Be concise, cite file and hunk, and do "
    "not invent style nits. If nothing material is found, say 'No blocking issues found.'"
)


def get_diff(base: str, head: str) -> str:
    cmd = ["git", "diff", "--no-color", f"{base}...{head}"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out.stdout


def build_prompt(diff: str, max_chars: int = 60000) -> str:
    truncated = diff[:max_chars]
    note = f"\n\n[Diff truncated to {max_chars} characters]" if len(diff) > max_chars else ""
    return f"{REVIEW_INSTRUCTIONS}\n\nReview this unified diff:{note}\n\n```diff\n{truncated}\n```"


def call_openai(prompt: str, model: str, api_key: str) -> str:
    body = json.dumps({"model": model, "input": prompt}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("output_text"):
        return data["output_text"]
    parts = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in ("output_text", "text") and content.get("text"):
                parts.append(content["text"])
    return "\n".join(parts).strip() or "(empty response from API)"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="origin/main")
    p.add_argument("--head", default="HEAD")
    p.add_argument("--diff-file", default=None, help="Read a diff from a file instead of git diff.")
    p.add_argument("--model", default=os.environ.get("OPENAI_REVIEW_MODEL", "gpt-5.1-codex"))
    p.add_argument("--out", default=None, help="Write Markdown review to this path.")
    p.add_argument("--dry-run", action="store_true", help="Print prompt stats; no network call.")
    args = p.parse_args()

    diff = open(args.diff_file, encoding="utf-8").read() if args.diff_file else get_diff(args.base, args.head)
    prompt = build_prompt(diff)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "diff_chars": len(diff), "prompt_chars": len(prompt)}))
        return 0

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("OPENAI_API_KEY is not set. Nothing sent. Use --dry-run to test.", file=sys.stderr)
        return 2

    review = call_openai(prompt, args.model, api_key)
    md = f"## Automated OpenAI review (advisory)\n\n{review}\n\n---\n*Advisory review; a maintainer decides merges.*\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
