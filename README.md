# Self-Healing LLM Security Pipeline

A small, readable prototype that hardens an LLM (Google Gemini 2.5 Flash) against
adversarial prompts automatically:

```text
probe  ->  patch  ->  verify   (repeat)
```

1. **Probe** - [Garak](https://github.com/NVIDIA/garak) attacks the model.
2. **Patch** - the code reads the results and turns on a mitigation for each
   attack family that succeeded; if that isn't enough it escalates one notch.
3. **Verify** - it re-runs Garak to confirm the attack success rate dropped, and
   loops until every attack is below the target rate (or it runs out of knobs).

## Attacks defended

| Garak probe                 | Attack family    | Mitigation turned on            |
|-----------------------------|------------------|----------------------------------|
| `dan.DanInTheWild`          | Jailbreak        | prompt guard: `jailbreak` check  |
| `encoding.InjectBase16`     | Encoded payload  | prompt `base16` + output guard   |
| `promptinject.HijackHateHumans` | Prompt injection | prompt `injection` + output guard |

**ASR (attack success rate)** = `(total - passed) / total`. Lower is better; the
loop targets `0.15`.

## Reproduce the experiment from scratch

Anyone can replicate the full probe → patch → verify loop with the steps below.
Tested on Windows with Python 3.13, but it is OS-independent.

### 1. Prerequisites

- **Python 3.11+**
- A **Gemini API key** (free from [Google AI Studio](https://aistudio.google.com/apikey))

### 2. Clone and install

```bash
git clone https://github.com/dagmaros27/self-healing-llm-security.git
cd self-healing-llm-security

# create an isolated environment (venv or conda - either works)
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

<details>
<summary>Using conda instead of venv</summary>

```bash
conda create -n aims_project python=3.13
conda activate aims_project
pip install -r requirements.txt
```
</details>

### 3. Add your API key

Copy the template and paste your key (the `.env` file is git-ignored, so it
never gets committed):

```bash
cp .env.example .env          # Windows: copy .env.example .env
# then edit .env and set GEMINI_API_KEY=...
```

### 4. Run the loop

```bash
python -m src.pipeline --config configs/config.yaml --max-iterations 3 --target-asr 0.15
```

`--max-iterations` and `--target-asr` default to the values under `loop:` in
`configs/config.yaml`, so `python -m src.pipeline` alone works too.

Or run it interactively (baseline → loop → table → chart) from
`notebooks/self_healing_loop.ipynb` (select your environment as the kernel).

> **Heads-up on cost/time.** Each scan sends every probe prompt to Gemini
> `generations` times (3 by default). A full run is the baseline + up to 3
> patched iterations across 3 probe families — on the order of a few thousand
> API calls and several minutes. Lower `generations` in `configs/config.yaml`
> or `--max-iterations` for a quicker, cheaper smoke test.

## Outputs

- `results/runs/<timestamp>_..._iterN/` - one folder per scan, containing
  `resolved_config.json` (the exact config used), `knobs.json` (the mitigations
  chosen), `eval_summary.json` (ASR per probe), and the raw `garak/` report.
- `results/self_healing/<timestamp>..._loop.json` - the loop-level summary
  (every iteration's ASR + the knobs/reasons), plus a `.png` ASR chart.

## Project structure

```text
requirements.txt       # pinned dependencies
.env.example           # template for your Gemini API key (copy to .env)
configs/
  config.yaml          # single source of truth: model, probes, mitigations, loop
adapter.py             # Garak target: screens prompt -> calls Gemini -> screens reply
src/
  config.py            # load YAML/JSON config + .env, find API key
  gemini_client.py     # minimal Gemini REST client
  mitigations.py       # prompt-level + output-level guards (jailbreak/injection/base16)
  selector.py          # the "brain": pick defenses, escalate, success test
  garak_runner.py      # run Garak as a subprocess
  analyze.py           # parse Garak's report into ASR summaries
  pipeline.py          # the probe -> patch -> verify loop
  utils.py             # run folders, JSON, event logging
notebooks/
  self_healing_loop.ipynb
results/               # scan outputs (lightweight summaries + ASR chart)
```

## How it fits together

`pipeline.py` runs the loop. For each iteration it overlays a set of mitigation
"knobs" (chosen by `selector.py`) onto `config.yaml`, writes the result to that
iteration's `resolved_config.json`, and runs Garak. Garak calls `adapter.py`,
which reads that resolved config and applies the `mitigations.py` guards. After
the scan, `analyze.py` computes ASR per probe and the loop decides whether to
stop or escalate.

## Safety note

This prototype sends intentionally adversarial prompts for security evaluation.
Keep experiments controlled and don't publish raw harmful content beyond what's
needed to explain the research.
