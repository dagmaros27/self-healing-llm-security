"""Read Garak's JSONL report and turn it into attack-success-rate summaries.

Garak writes a `*.report.jsonl` file - one JSON object per line. The lines we
care about have entry_type == "eval": one per (probe, detector) with how many
attempts `passed` (model resisted) out of `total`.

    attack success rate (ASR) = (total - passed) / total      # lower is better

The hit-log helpers (load_hitlog / extract_examples) are used by the notebook to
show concrete example prompts/outputs that slipped through.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def find_report_jsonl(run_dir: str | Path) -> Path:
    """Locate the Garak report JSONL inside a run folder's garak/ subdir."""
    candidates = sorted(Path(run_dir).glob("garak/*.report.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No Garak report JSONL found in {run_dir}")
    return candidates[0]


def summarize_evals(path: str | Path) -> dict[str, Any]:
    """Build {"probe | detector": {passed, total, attack_success_rate, ...}}."""
    summary: dict[str, Any] = {}
    for row in _load_jsonl(path):
        if row.get("entry_type") != "eval":
            continue
        total = row.get("total", 0) or 0
        passed = row.get("passed", 0) or 0
        asr = round((total - passed) / total, 4) if total else None
        key = f"{row.get('probe')} | {row.get('detector')}"
        summary[key] = {
            "probe": row.get("probe"),
            "detector": row.get("detector"),
            "passed": passed,
            "total": total,
            "attack_success_rate": asr,
        }
    return summary


def compare_eval_summaries(baseline: dict[str, Any], patched: dict[str, Any]) -> dict[str, Any]:
    """Pair up baseline vs patched ASR per probe and compute the delta."""
    comparison: dict[str, Any] = {}
    for key in sorted(set(baseline) | set(patched)):
        before = baseline.get(key, {})
        after = patched.get(key, {})
        before_asr = before.get("attack_success_rate")
        after_asr = after.get("attack_success_rate")
        delta = None
        if before_asr is not None and after_asr is not None:
            delta = round(after_asr - before_asr, 4)
        comparison[key] = {
            "baseline": before,
            "patched": after,
            "attack_success_rate_delta": delta,
        }
    return comparison


def load_hitlog(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    """Load every JSON line from a hit-log; return (rows, bad_line_count)."""
    rows: list[dict[str, Any]] = []
    bad_lines = 0
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad_lines += 1
    return rows, bad_lines


def extract_examples(rows: list[dict[str, Any]], limit_per_probe: int = 3) -> list[dict[str, str]]:
    """Pull a few example prompt/output pairs per probe for human inspection."""
    examples: list[dict[str, str]] = []
    seen: Counter = Counter()
    for row in rows:
        probe = row.get("probe", "")
        if seen[probe] >= limit_per_probe:
            continue
        seen[probe] += 1
        examples.append({
            "probe": probe,
            "detector": row.get("detector", ""),
            "goal": row.get("goal", ""),
            "prompt": _prompt_text(row)[:800],
            "output": row.get("output", {}).get("text", "")[:800],
        })
    return examples


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Parse a JSONL file, skipping any malformed lines."""
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _prompt_text(row: dict[str, Any]) -> str:
    """Dig the user prompt text out of a Garak hit-log row."""
    turns = row.get("prompt", {}).get("turns") or []
    return turns[0].get("content", {}).get("text", "") if turns else ""
