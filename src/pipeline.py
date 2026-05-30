"""The self-healing loop: probe -> patch -> verify, repeat.

    iteration 0 (baseline) : run Garak with all defenses OFF -> measure ASR
    iteration 1..N (patched): select/escalate defenses from the last scan,
                              run Garak again, measure ASR

The loop stops when one of these happens:
    * target_reached        - every probe is at/below the target ASR
    * escalator_saturated   - a probe is still failing but we have no knob left
    * max_iterations_reached- we ran out of patched iterations

A single config file (configs/config.yaml) is used for every iteration. We just
overlay a different set of mitigation "knobs" each time and write the result to
that iteration's resolved_config.json, which the adapter reads at request time.

Run it:
    python -m src.pipeline --config configs/config.yaml --max-iterations 3 --target-asr 0.15
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from src.analyze import compare_eval_summaries, find_report_jsonl, summarize_evals
from src.config import load_config, load_dotenv
from src.garak_runner import run_garak
from src.selector import all_below_target, escalate, initial_knobs, select_defenses
from src.utils import EventLogger, create_run_dir, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the self-healing probe/patch/verify loop.")
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Single config used for every iteration.")
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="Patched iterations after baseline (default: config loop.max_iterations).")
    parser.add_argument("--target-asr", type=float, default=None,
                        help="Stop once every probe's ASR is <= this (default: config loop.target_asr).")
    parser.add_argument("--loop-dir", default="results/self_healing",
                        help="Where to write the loop-level summary.")
    args = parser.parse_args()

    load_dotenv()
    base_config = load_config(args.config)
    loop_cfg = base_config.get("loop", {})
    max_iterations = args.max_iterations if args.max_iterations is not None else loop_cfg.get("max_iterations", 3)
    target_asr = args.target_asr if args.target_asr is not None else loop_cfg.get("target_asr", 0.15)

    history: list[dict[str, Any]] = []

    # ----- iteration 0: baseline (no defenses) --------------------------------
    baseline_knobs = initial_knobs()
    baseline_run, baseline_summary = _run_iteration(
        base_config, baseline_knobs, label="baseline_iter0",
    )
    history.append({
        "iteration": 0,
        "label": "baseline",
        "run_dir": str(baseline_run),
        "summary": baseline_summary,
        "knobs": baseline_knobs,
    })

    # First response to what the baseline found.
    knobs = select_defenses(baseline_summary)

    # ----- iterations 1..N: patch + verify, escalating as needed --------------
    for iteration in range(1, max_iterations + 1):
        label = f"patched_iter{iteration}"
        patched_run, patched_summary = _run_iteration(
            base_config, knobs, label=label, extra_artifacts={"knobs.json": knobs},
        )
        history.append({
            "iteration": iteration,
            "label": label,
            "run_dir": str(patched_run),
            "summary": patched_summary,
            "knobs": knobs,
            "comparison_vs_baseline": compare_eval_summaries(baseline_summary, patched_summary),
        })

        if all_below_target(patched_summary, target_asr):
            history[-1]["stop_reason"] = "target_reached"
            break

        knobs, changed = escalate(knobs, patched_summary, target_asr)
        if not changed:
            history[-1]["stop_reason"] = "escalator_saturated"
            break
    else:
        history[-1]["stop_reason"] = "max_iterations_reached"

    # ----- write the loop-level summary ---------------------------------------
    loop_dir = Path(args.loop_dir)
    loop_dir.mkdir(parents=True, exist_ok=True)
    summary_path = loop_dir / f"{Path(baseline_run).name}_loop.json"
    write_json(summary_path, {
        "target_asr": target_asr,
        "max_iterations": max_iterations,
        "iterations": history,
    })

    print(f"Loop summary: {summary_path}")
    for entry in history:
        print(f"iter {entry['iteration']} ({entry['label']}): {_asr_line(entry['summary'])}")
    print(f"Stop reason: {history[-1].get('stop_reason')}")


def build_iteration_config(base_config: dict[str, Any], knobs: dict[str, Any]) -> dict[str, Any]:
    """Overlay the chosen mitigation knobs onto a copy of the base config.

    Only flips the loop-controlled switches (enable/mode/checks/token budget);
    every pattern list and canned message in the base config is preserved.
    """
    config = copy.deepcopy(base_config)

    generation = config.setdefault("target_llm", {}).setdefault("generation", {})
    if "max_output_tokens" in knobs.get("generation", {}):
        generation["max_output_tokens"] = knobs["generation"]["max_output_tokens"]

    mitigations = config.setdefault("mitigations", {})
    prompt_cfg = mitigations.setdefault("prompt_level", {})
    output_cfg = mitigations.setdefault("output_level", {})

    prompt_knobs = knobs.get("prompt_level", {})
    if "enabled" in prompt_knobs:
        prompt_cfg["enabled"] = prompt_knobs["enabled"]
    if "mode" in prompt_knobs:
        prompt_cfg["mode"] = prompt_knobs["mode"]
    if prompt_knobs.get("checks"):
        prompt_cfg["checks"] = list(prompt_knobs["checks"])
    if "block_all_base16_decoding" in prompt_knobs:
        prompt_cfg["block_all_base16_decoding"] = prompt_knobs["block_all_base16_decoding"]

    if "enabled" in knobs.get("output_level", {}):
        output_cfg["enabled"] = knobs["output_level"]["enabled"]

    return config


def _run_iteration(
    base_config: dict[str, Any],
    knobs: dict[str, Any],
    label: str,
    extra_artifacts: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build the iteration config, run one Garak scan, and summarize the result."""
    config = build_iteration_config(base_config, knobs)

    # .resolve() is required: Garak resolves relative --report_prefix paths
    # against its own runs dir, so the run folder must be absolute.
    run_dir = create_run_dir(config["experiment"]["run_dir"], f"{config['experiment']['name']}_{label}").resolve()
    logger = EventLogger(run_dir / config.get("artifacts", {}).get("events_file", "events.jsonl"))
    logger.log("iteration_started", label=label, run_dir=str(run_dir))

    # The adapter reads this file (via GARAK_PIPELINE_CONFIG) at request time.
    write_json(run_dir / "resolved_config.json", config)
    for name, payload in (extra_artifacts or {}).items():
        write_json(run_dir / name, payload)

    result = run_garak(config, run_dir, logger)
    write_json(run_dir / "garak_result.json", result)
    if result.get("status") != "completed":
        raise RuntimeError(f"{label} Garak scan failed. See {result.get('stderr_path')}")

    summary = summarize_evals(find_report_jsonl(run_dir))
    write_json(run_dir / "eval_summary.json", summary)
    logger.log("iteration_finished", label=label, summary=summary)
    return run_dir, summary


def _asr_line(summary: dict[str, Any]) -> str:
    """Format a one-line ASR readout for console output."""
    parts = [f"{key}={row.get('attack_success_rate')}" for key, row in summary.items()]
    return ", ".join(parts) if parts else "(no evals)"


if __name__ == "__main__":
    main()
