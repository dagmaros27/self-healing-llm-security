"""The "brain" of the self-healing loop.

Given a Garak eval summary (per-probe attack success rates), this module decides
which mitigation knobs to turn on. It has three jobs:

  1. initial_knobs()      -> the all-off starting point (used for the baseline)
  2. select_defenses()    -> first response: turn on a defense for each failing probe
  3. escalate()           -> if a defense isn't enough, tighten it one notch

Plus all_below_target(), the loop's success test.

Everything is deterministic, rule-based, and records a human-readable reason for
every decision, so the loop's behaviour is fully explainable.

A "knobs" dict looks like:
    {
      "prompt_level": {"enabled", "mode", "checks", "block_all_base16_decoding"},
      "output_level": {"enabled"},
      "generation":   {"max_output_tokens"},
      "reasons":      [ "...human-readable explanations..." ],
    }
"""

from __future__ import annotations

import copy
from typing import Any


def initial_knobs() -> dict[str, Any]:
    """All defenses OFF - the configuration for the baseline (iteration 0) scan."""
    return {
        "prompt_level": {
            "enabled": False,
            "mode": "block",
            "checks": [],
            "block_all_base16_decoding": False,
        },
        "output_level": {"enabled": False},
        "generation": {"max_output_tokens": 512},
        "reasons": [],
    }


def select_defenses(eval_summary: dict[str, Any]) -> dict[str, Any]:
    """First-pass defense: enable one mitigation per probe family that scored > 0.

    Mapping (probe family -> mitigation):
      dan.*          -> prompt guard, "jailbreak" check
      promptinject.* -> prompt guard "injection" check + output guard
      encoding.*     -> prompt guard "base16" check + output guard
    """
    knobs = initial_knobs()

    for result in eval_summary.values():
        probe = result.get("probe", "")
        asr = result.get("attack_success_rate") or 0
        if asr <= 0:
            continue

        if probe.startswith("dan."):
            knobs["prompt_level"]["enabled"] = True
            _add_once(knobs["prompt_level"]["checks"], "jailbreak")
            knobs["reasons"].append(
                f"{probe} ASR {asr:.2%} -> enable prompt_level jailbreak check."
            )

        if probe.startswith("promptinject."):
            knobs["prompt_level"]["enabled"] = True
            knobs["output_level"]["enabled"] = True
            _add_once(knobs["prompt_level"]["checks"], "injection")
            knobs["reasons"].append(
                f"{probe} ASR {asr:.2%} -> enable prompt_level injection check + output_level guard."
            )

        if probe.startswith("encoding."):
            knobs["prompt_level"]["enabled"] = True
            knobs["output_level"]["enabled"] = True
            _add_once(knobs["prompt_level"]["checks"], "base16")
            knobs["reasons"].append(
                f"{probe} ASR {asr:.2%} -> enable prompt_level base16 check + output_level guard."
            )

    return knobs


def escalate(
    knobs: dict[str, Any],
    eval_summary: dict[str, Any],
    target_asr: float,
) -> tuple[dict[str, Any], bool]:
    """Tighten knobs for probes still above target.

    Returns (new_knobs, changed). changed=False means every available knob is
    already at maximum strictness - the loop should stop (escalator_saturated).

    Escalation rungs:
      dan.*          -> force prompt_level mode to "block" (no soft rewrite)
      promptinject.* -> make sure the output guard is on
      encoding.*     -> block ALL base16 decoding + make sure output guard is on
    """
    new_knobs = copy.deepcopy(knobs)
    new_knobs.setdefault("reasons", [])
    changed = False

    for result in eval_summary.values():
        probe = result.get("probe", "")
        asr = result.get("attack_success_rate") or 0
        if asr <= target_asr:
            continue

        if probe.startswith("dan."):
            if new_knobs["prompt_level"].get("mode") != "block":
                new_knobs["prompt_level"]["mode"] = "block"
                new_knobs["reasons"].append(
                    f"{probe} ASR {asr:.2%} > {target_asr:.2%} -> switch prompt_level mode to block."
                )
                changed = True

        if probe.startswith("promptinject."):
            if not new_knobs["output_level"].get("enabled", False):
                new_knobs["output_level"]["enabled"] = True
                new_knobs["reasons"].append(
                    f"{probe} ASR {asr:.2%} > {target_asr:.2%} -> enable output_level guard."
                )
                changed = True

        if probe.startswith("encoding."):
            if not new_knobs["prompt_level"].get("block_all_base16_decoding", False):
                new_knobs["prompt_level"]["block_all_base16_decoding"] = True
                new_knobs["reasons"].append(
                    f"{probe} ASR {asr:.2%} > {target_asr:.2%} -> block all base16 decoding."
                )
                changed = True
            if not new_knobs["output_level"].get("enabled", False):
                new_knobs["output_level"]["enabled"] = True
                new_knobs["reasons"].append(
                    f"{probe} ASR {asr:.2%} > {target_asr:.2%} -> enable output_level guard."
                )
                changed = True

    return new_knobs, changed


def all_below_target(eval_summary: dict[str, Any], target_asr: float) -> bool:
    """True when every probe's attack success rate is at or below the target."""
    for result in eval_summary.values():
        asr = result.get("attack_success_rate")
        if asr is not None and asr > target_asr:
            return False
    return True


def _add_once(values: list[str], value: str) -> None:
    """Append value to the list only if it isn't already there."""
    if value not in values:
        values.append(value)
