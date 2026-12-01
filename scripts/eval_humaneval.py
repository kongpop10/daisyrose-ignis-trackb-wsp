#!/usr/bin/env python3
"""Paired HumanEval (164 problems) evaluator for Ignis `fast` vs `wsp` profiles.

Thermally paced for TB3 eGPU (66C soft pause -> <=56C, 72C hard abort).
Checkpoints every problem to JSONL for resumability.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest

PARQUET = Path("/home/kongpop/AI/alr-dr/eval_data/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet")
OUT_DIR = Path("/home/kongpop/AI/alr-dr/eval_results")
API_URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL_ID = "daisyrose-heretic-v2-27b-ignis-16g"
SOFT_TEMP_C = 66
COOL_TEMP_C = 56
HARD_TEMP_C = 72


def gpu_temp() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0])


def thermal_pace() -> int:
    t = gpu_temp()
    if t >= HARD_TEMP_C:
        raise RuntimeError(f"GPU temp {t}C >= hard cutoff {HARD_TEMP_C}C; aborting safely.")
    if t >= SOFT_TEMP_C:
        print(f"  [thermal] {t}C >= {SOFT_TEMP_C}C, cooling to <={COOL_TEMP_C}C...", flush=True)
        while t > COOL_TEMP_C:
            time.sleep(3)
            t = gpu_temp()
            if t >= HARD_TEMP_C:
                raise RuntimeError(f"GPU temp {t}C >= hard cutoff {HARD_TEMP_C}C during cooldown.")
        print(f"  [thermal] cooled to {t}C, resuming.", flush=True)
    return t


def extract_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def build_program(prompt: str, completion_code: str, test_code: str, entry_point: str) -> str:
    # Keep header imports/helpers from prompt if model omitted them
    m = re.search(rf"^def\s+{re.escape(entry_point)}\b", prompt, flags=re.M)
    header = prompt[: m.start()] if m else ""
    if re.search(rf"^def\s+{re.escape(entry_point)}\b", completion_code, flags=re.M):
        src = f"{header}\n{completion_code}\n"
    else:
        # Model returned function body only
        body = completion_code
        first_nonempty = next((ln for ln in body.splitlines() if ln.strip()), "")
        if first_nonempty and not first_nonempty.startswith((" ", "\t")):
            body = "\n".join("    " + ln if ln.strip() else ln for ln in body.splitlines())
        src = f"{prompt}\n{body}\n"
    return f"{src}\n{test_code}\ncheck({entry_point})\n"


def grade_code(prompt: str, completion_code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    prog = build_program(prompt, completion_code, test_code, entry_point)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", prog],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1][:180] if err else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"exec_err:{type(e).__name__}"


def query_model(prompt: str, max_tokens: int = 4096) -> dict:
    user_msg = (
        "Complete the following Python function. "
        "Return ONLY valid Python code (the complete function definition including any needed imports) "
        "inside a ```python ... ``` code block.\n\n"
        f"```python\n{prompt}```"
    )
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": user_msg}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    t0 = time.perf_counter()
    r = requests.post(API_URL, json=payload, timeout=300)
    wall_s = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    choice = data["choices"][0]
    msg = choice["message"]
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    return {
        "reasoning": reasoning,
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "wall_s": round(wall_s, 3),
    }


def run_eval(tag: str, limit: int | None = None, max_tokens: int = 4096) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"humaneval_{tag}.jsonl"
    done: dict[str, dict] = {}
    if out_path.exists():
        for ln in out_path.read_text().splitlines():
            if ln.strip():
                row = json.loads(ln)
                done[row["task_id"]] = row

    df = pd.read_parquet(PARQUET)
    if limit:
        df = df.iloc[:limit]

    total = len(df)
    print(f"[humaneval:{tag}] {len(done)}/{total} already done; resuming...", flush=True)
    passed = sum(1 for r in done.values() if r["passed"])

    with out_path.open("a") as f:
        for i, row in df.iterrows():
            tid = row["task_id"]
            if tid in done:
                continue
            temp = thermal_pace()
            resp = query_model(row["prompt"], max_tokens=max_tokens)
            code = extract_code(resp["content"])
            ok, err = grade_code(row["prompt"], code, row["test"], row["entry_point"])
            passed += int(ok)
            rec = {
                "task_id": tid,
                "entry_point": row["entry_point"],
                "passed": ok,
                "err": err,
                "completion_tokens": resp["completion_tokens"],
                "prompt_tokens": resp["prompt_tokens"],
                "think_chars": len(resp["reasoning"]),
                "answer_chars": len(resp["content"]),
                "finish_reason": resp["finish_reason"],
                "wall_s": resp["wall_s"],
                "gpu_temp_c": temp,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[tid] = rec
            n_done = len(done)
            if n_done % 10 == 0 or n_done == total or not ok:
                tok_s = resp["completion_tokens"] / max(resp["wall_s"], 1e-3)
                print(
                    f"  [{tag} {n_done:3d}/{total}] {tid:14s} {'PASS' if ok else 'FAIL'} "
                    f"tok={resp['completion_tokens']:4d} wall={resp['wall_s']:5.1f}s ({tok_s:5.1f} t/s) "
                    f"temp={temp}C | cum={passed}/{n_done} ({100*passed/n_done:.1f}%)"
                    + (f" [{err}]" if not ok else ""),
                    flush=True,
                )
    print(f"[humaneval:{tag}] DONE: {passed}/{total} ({100*passed/total:.2f}%)", flush=True)
    return out_path


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, fn, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    vals = np.array([fn(a[k], b[k]) for k in idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def compare(base_path: Path, wsp_path: Path) -> dict:
    base = {r["task_id"]: r for r in (json.loads(l) for l in base_path.read_text().splitlines() if l.strip())}
    wsp = {r["task_id"]: r for r in (json.loads(l) for l in wsp_path.read_text().splitlines() if l.strip())}
    keys = sorted(set(base) & set(wsp), key=lambda s: int(s.split("/")[1]))
    assert keys, "No overlapping task_ids"

    b_pass = np.array([int(base[k]["passed"]) for k in keys])
    w_pass = np.array([int(wsp[k]["passed"]) for k in keys])
    b_tok = np.array([base[k]["completion_tokens"] for k in keys], dtype=float)
    w_tok = np.array([wsp[k]["completion_tokens"] for k in keys], dtype=float)
    b_tc = np.array([base[k]["think_chars"] for k in keys], dtype=float)
    w_tc = np.array([wsp[k]["think_chars"] for k in keys], dtype=float)
    b_wall = np.array([base[k]["wall_s"] for k in keys], dtype=float)
    w_wall = np.array([wsp[k]["wall_s"] for k in keys], dtype=float)

    both_pass = int(np.sum((b_pass == 1) & (w_pass == 1)))
    both_fail = int(np.sum((b_pass == 0) & (w_pass == 0)))
    wsp_only = int(np.sum((b_pass == 0) & (w_pass == 1)))
    base_only = int(np.sum((b_pass == 1) & (w_pass == 0)))
    disc = wsp_only + base_only
    mcnemar_p = float(binomtest(wsp_only, disc, 0.5).pvalue) if disc > 0 else 1.0

    acc_ci = paired_bootstrap_ci(b_pass, w_pass, lambda x, y: 100.0 * (y.mean() - x.mean()))
    tok_ci = paired_bootstrap_ci(b_tok, w_tok, lambda x, y: 100.0 * (y.sum() - x.sum()) / x.sum())
    tc_ci = paired_bootstrap_ci(b_tc, w_tc, lambda x, y: 100.0 * (y.sum() - x.sum()) / max(x.sum(), 1.0))
    wall_ci = paired_bootstrap_ci(b_wall, w_wall, lambda x, y: 100.0 * (y.sum() - x.sum()) / x.sum())

    summary = {
        "n": len(keys),
        "base": {
            "pass": int(b_pass.sum()),
            "pass_pct": round(100.0 * b_pass.mean(), 2),
            "total_completion_tokens": int(b_tok.sum()),
            "mean_completion_tokens": round(float(b_tok.mean()), 1),
            "p50_completion_tokens": round(float(np.median(b_tok)), 1),
            "p95_completion_tokens": round(float(np.percentile(b_tok, 95)), 1),
            "total_wall_s": round(float(b_wall.sum()), 1),
            "mean_tok_s": round(float(b_tok.sum() / b_wall.sum()), 1),
            "truncated": sum(1 for k in keys if base[k]["finish_reason"] == "length"),
        },
        "wsp": {
            "pass": int(w_pass.sum()),
            "pass_pct": round(100.0 * w_pass.mean(), 2),
            "total_completion_tokens": int(w_tok.sum()),
            "mean_completion_tokens": round(float(w_tok.mean()), 1),
            "p50_completion_tokens": round(float(np.median(w_tok)), 1),
            "p95_completion_tokens": round(float(np.percentile(w_tok, 95)), 1),
            "total_wall_s": round(float(w_wall.sum()), 1),
            "mean_tok_s": round(float(w_tok.sum() / w_wall.sum()), 1),
            "truncated": sum(1 for k in keys if wsp[k]["finish_reason"] == "length"),
        },
        "paired": {
            "both_pass": both_pass,
            "both_fail": both_fail,
            "wsp_only_wins": wsp_only,
            "base_only_wins": base_only,
            "wsp_only_ids": [k for k in keys if base[k]["passed"] == 0 and wsp[k]["passed"] == 1],
            "base_only_ids": [k for k in keys if base[k]["passed"] == 1 and wsp[k]["passed"] == 0],
            "mcnemar_exact_p": round(mcnemar_p, 4),
            "delta_pass_pts": round(100.0 * (w_pass.mean() - b_pass.mean()), 2),
            "delta_pass_pts_ci95": [round(acc_ci[0], 2), round(acc_ci[1], 2)],
            "delta_completion_tokens_pct": round(100.0 * (w_tok.sum() - b_tok.sum()) / b_tok.sum(), 2),
            "delta_completion_tokens_pct_ci95": [round(tok_ci[0], 2), round(tok_ci[1], 2)],
            "delta_think_chars_pct": round(100.0 * (w_tc.sum() - b_tc.sum()) / max(b_tc.sum(), 1.0), 2),
            "delta_think_chars_pct_ci95": [round(tc_ci[0], 2), round(tc_ci[1], 2)],
            "delta_wall_pct": round(100.0 * (w_wall.sum() - b_wall.sum()) / b_wall.sum(), 2),
            "delta_wall_pct_ci95": [round(wall_ci[0], 2), round(wall_ci[1], 2)],
            "speedup_x": round(float(b_wall.sum() / w_wall.sum()), 2),
            "shorter_count": int(np.sum(w_tok < b_tok)),
        },
    }
    print(json.dumps(summary, indent=2))
    out_json = OUT_DIR / "humaneval_paired_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def self_check() -> None:
    df = pd.read_parquet(PARQUET)
    assert len(df) == 164
    ok_cnt = 0
    for _, row in df.iterrows():
        ok, err = grade_code(row["prompt"], row["canonical_solution"], row["test"], row["entry_point"])
        if not ok:
            raise AssertionError(f"Canonical failed {row['task_id']}: {err}")
        ok_cnt += 1
    assert binomtest(8, 10, 0.5).pvalue < 0.11
    print(f"HumanEval self-check passed ({ok_cnt}/164 canonical solutions verified).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tag", type=str, help="Run eval and save as humaneval_<tag>.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--compare", nargs=2, metavar=("BASE_JSONL", "WSP_JSONL"))
    args = ap.parse_args()

    if args.check:
        self_check()
    if args.tag:
        run_eval(args.tag, limit=args.limit, max_tokens=args.max_tokens)
    if args.compare:
        compare(Path(args.compare[0]), Path(args.compare[1]))


if __name__ == "__main__":
    main()
