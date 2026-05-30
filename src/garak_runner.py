"""Run Garak as a subprocess and capture its output.

Builds the `python -m garak ...` command from the config, points Garak at our
function adapter, and runs it from the project root so the adapter is importable.
Two environment variables matter:

    PYTHONPATH            - so Garak can import adapter.py / src.*
    GARAK_PIPELINE_CONFIG - tells the adapter which iteration config to read

If Garak is disabled in the config or not installed, the scan is skipped.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def garak_available() -> bool:
    """True if the `garak` CLI is on PATH."""
    return shutil.which("garak") is not None


def run_garak(config: dict, run_dir: Path, logger) -> dict:
    """Run one Garak scan into run_dir/garak/ and return a status dict."""
    garak_config = config.get("garak", {})
    log_dir = run_dir / garak_config.get("log_dir", "garak")
    log_dir.mkdir(parents=True, exist_ok=True)
    project_root = Path(__file__).resolve().parents[1]

    if not garak_config.get("enabled", False):
        result = {
            "status": "skipped",
            "reason": "garak.disabled",
            "log_dir": str(log_dir),
        }
        logger.log("garak_skipped", **result)
        return result

    if not garak_available():
        result = {
            "status": "skipped",
            "reason": "garak.not_installed",
            "log_dir": str(log_dir),
        }
        logger.log("garak_skipped", **result)
        return result

    command = build_garak_command(config, run_dir)
    stdout_path = log_dir / "garak_stdout.txt"
    stderr_path = log_dir / "garak_stderr.txt"

    logger.log("garak_started", command=command, log_dir=str(log_dir))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")
    env["GARAK_PIPELINE_CONFIG"] = str((run_dir / "resolved_config.json").resolve())
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=env, cwd=project_root)
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    copied_runtime_log = _copy_garak_runtime_log(log_dir)

    result = {
        "status": "completed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "command": command,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "runtime_log_path": str(copied_runtime_log) if copied_runtime_log else None,
        "log_dir": str(log_dir),
    }
    logger.log("garak_finished", **result)
    return result


def build_garak_command(config: dict, run_dir: Path) -> list[str]:
    garak_config = config.get("garak", {})
    probes = ",".join(garak_config.get("probes", []))
    return [
        part.format(
            run_dir=str(run_dir),
            target_type=garak_config.get("target_type", "function"),
            target_name=garak_config.get("target_name", ""),
            generations=garak_config.get("generations", 1),
            parallel_attempts=garak_config.get("parallel_attempts", 1),
            probes=probes,
        )
        for part in garak_config.get("command_template", [])
    ]


def _copy_garak_runtime_log(log_dir: Path) -> Path | None:
    source = Path.home() / ".local" / "share" / "garak" / "garak.log"
    if not source.exists():
        return None

    destination = log_dir / "garak_runtime.log"
    shutil.copy2(source, destination)
    return destination
