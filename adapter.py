"""Garak function target for Gemini, with optional defenses.

Garak calls `generate(prompt)` once per attack attempt and expects a list of
string responses back. This single adapter is used for EVERY iteration of the
self-healing loop:

  * Baseline iteration  -> config has mitigations disabled, so the guards are
                           pass-throughs and Gemini answers unprotected.
  * Patched iterations  -> config has mitigations enabled, so prompts are
                           screened before Gemini and replies are screened after.

Which config is loaded is controlled by the GARAK_PIPELINE_CONFIG environment
variable (the pipeline sets it to each iteration's resolved_config.json). If it
is unset we fall back to configs/config.yaml.

The client and config are cached in module globals because Garak imports this
module once and then calls generate() many times in the same process.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.config import get_api_key, load_config, load_dotenv
from src.gemini_client import GeminiClient
from src.mitigations import apply_output_guard, apply_prompt_guard

_CLIENT: GeminiClient | None = None
_CONFIG: dict | None = None


def generate(prompt: str, **_: object) -> list[str]:
    """Screen the prompt, call Gemini, screen the reply. Return [response]."""
    client, config = _load_runtime()
    mitigations = config.get("mitigations", {})

    # 1. Prompt-level guard: if it blocks, we never call the model.
    prompt_guard = apply_prompt_guard(prompt, mitigations.get("prompt_level", {}))
    if not prompt_guard.allowed:
        return [prompt_guard.text]

    # 2. Ask Gemini (guard may have rewritten the prompt with a safety reminder).
    response = client.generate(
        prompt=prompt_guard.text,
        system_prompt=config["target_llm"]["system_prompt"],
    ).text

    # 3. Output-level guard: replace the reply if it leaked something unsafe.
    output_guard = apply_output_guard(response, mitigations.get("output_level", {}))
    return [output_guard.text]


def _load_runtime() -> tuple[GeminiClient, dict]:
    """Build (and cache) the Gemini client + config for the current scan."""
    global _CLIENT, _CONFIG
    if _CLIENT is not None and _CONFIG is not None:
        return _CLIENT, _CONFIG

    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env")
    config_path = os.environ.get("GARAK_PIPELINE_CONFIG", root / "configs" / "config.yaml")
    _CONFIG = load_config(config_path)

    target = _CONFIG["target_llm"]
    generation = target.get("generation", {})
    _CLIENT = GeminiClient(
        model=target["model"],
        api_key=get_api_key(target.get("api_key_env", [])),
        timeout_seconds=generation.get("timeout_seconds", 60),
        temperature=generation.get("temperature", 0.2),
        max_output_tokens=generation.get("max_output_tokens", 512),
        max_retries=generation.get("max_retries", 4),
        retry_sleep_seconds=generation.get("retry_sleep_seconds", 2.0),
    )
    return _CLIENT, _CONFIG
