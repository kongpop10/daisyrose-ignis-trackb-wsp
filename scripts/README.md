# Experiment & Conversion Scripts

These scripts preserve the exact discovery, quantization-survival, verification, rollout-collection, and held-out benchmark harness used across Steps 0–6a.

- `peft_to_iwsp.py` — Standalone converter from any PEFT rank `<= 4` `mlp.down_proj` LoRA (`adapter_config.json` + `adapter_model.safetensors`) to Ignis `.iwsp` + norm-matched random control. Supports `--check` for self-contained BF16 math equivalence verification.
- `step5_validate.py` — 30 unseen held-out tasks (10 math, 10 code, 10 IF) + 10,000-replicate paired bootstrap + 65K cold/warm retrieval + host-resident vision smoke test. Accepts `--adapter`, `--rand-adapter`, `--relu`, `--gates`, `--phase2-gates`, `--scale`, `--reuse-off`, `--out`, and `--check`.
- `eval_humaneval.py` — Thermally paced (`66°C` pause, `72°C` cutoff) paired HumanEval (`N=164`, execution-graded) harness against live Ignis OpenAI endpoint. Supports `--check` (verifies `164/164` canonical solutions), `--tag`, `--max-tokens`, JSONL checkpointing, and `--compare` (exact McNemar test + 10,000-replicate paired bootstrap).
- `step0_baseline.py` .. `step4_two_phase_eval.py`, `export_iwsp.py`, `step6a_collect_rollouts_ignis.py` — Exact workstation harness scripts (note: `step0`–`step4` reference local model/binary paths from the original RTX 5060 Ti workstation; adjust the top-level path constants if re-running on another machine).
