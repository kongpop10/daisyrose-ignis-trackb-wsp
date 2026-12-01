#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Path 2: Collect on-policy K=4 rollouts directly on local Ignis + DFlash2 (3bpw Heretic V2)
for Colab Track B <think>-only LoRA training.

Produces rollouts.jsonl + pairs.jsonl 100% schema-compatible with colab_train_trackb_lora.ipynb
(Cells 6-9). Adaptive TB3 eGPU thermal pacing: soft pause at 66C -> <=56C, hard cutoff 72C.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/kongpop/AI/alr-dr")
import step0_baseline as s0

ROOT = Path("/home/kongpop/AI/alr-dr")
OUT_DIR = ROOT / "trackb_lora_data"
SERVER_BIN = Path("/home/kongpop/AI/ignis/ignis-v0.9.6-x86_64-unknown-linux-gnu/ignis-server")
ARTIFACT, MODEL_ID = s0.ARTIFACTS["heretic_v2"]


def gpu_pace(soft_hi: int = 66, soft_lo: int = 56, hard_max: int = 72) -> int:
    def read():
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,gpu_recovery_action", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip().split(",")
        return int(out[0].strip()), out[1].strip()

    t, rec = read()
    if rec != "None" or t >= hard_max:
        raise RuntimeError(f"eGPU safety cutoff: temp={t}C rec={rec}")
    if t >= soft_hi:
        print(f"    [thermal-pace] GPU {t}C >= {soft_hi}C; cooling to <= {soft_lo}C...", flush=True)
        for _ in range(60):
            time.sleep(2)
            t, rec = read()
            if rec != "None" or t >= hard_max:
                raise RuntimeError(f"eGPU cutoff during cooldown: temp={t}C rec={rec}")
            if t <= soft_lo:
                break
        print(f"    [thermal-pace] resumed at {t}C", flush=True)
    return t


def fetch_hf_rows(dataset: str, config: str, split: str, n_rows: int) -> list[dict]:
    rows = []
    offset = 0
    while len(rows) < n_rows:
        length = min(100, n_rows - len(rows))
        qs = urllib.parse.urlencode({
            "dataset": dataset, "config": config, "split": split,
            "offset": offset, "length": length,
        })
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def extract_last_number(text: str) -> str | None:
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    src = boxed[-1] if boxed else text
    nums = re.findall(r"-?\d+(?:\.\d+)?", src.replace(",", ""))
    return nums[-1] if nums else None


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return blocks[-1].strip() if blocks else text.strip()


def run_python_tests(code_str: str, test_list: list[str], setup_code: str = "") -> bool:
    script = f"{setup_code}\n{code_str}\n" + "\n".join(test_list) + "\n"
    try:
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=3)
        return r.returncode == 0
    except Exception:
        return False


def parse_json_loose(text: str):
    s = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, flags=re.I)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        return None


def grade_item(item: dict, answer: str) -> bool:
    cat = item["cat"]
    meta = item["meta"]
    if cat == "math":
        got = extract_last_number(answer)
        if got is None:
            return False
        try:
            return abs(float(got) - float(meta["ans"])) < 1e-4
        except Exception:
            return False
    if cat == "code":
        return run_python_tests(extract_python_code(answer), meta["tests"], meta.get("setup", ""))
    if cat == "if":
        kind = meta["kind"]
        if kind == "alpha_words":
            obj = parse_json_loose(answer)
            if not isinstance(obj, list) or len(obj) != meta["n"] or not all(isinstance(x, str) for x in obj):
                return False
            return (
                len(set(obj)) == meta["n"]
                and obj == sorted(obj, reverse=meta["rev"])
                and all(len(w) == meta["len"] and w.isalpha() and w.islower() and w.startswith(meta["letter"]) for w in obj)
            )
        if kind == "json_kv":
            obj = parse_json_loose(answer)
            if not isinstance(obj, dict) or set(obj.keys()) != set(meta["keys"]):
                return False
            return (
                obj.get("total") == meta["total"]
                and isinstance(obj.get("tag"), str)
                and len(obj["tag"]) == meta["tag_len"]
                and isinstance(obj.get("items"), list)
                and len(obj["items"]) == 2
                and all(isinstance(x, str) for x in obj["items"])
            )
        if kind == "lines":
            lines = [ln.strip() for ln in answer.strip().splitlines() if ln.strip()]
            if len(lines) != meta["n"]:
                return False
            for idx, ln in enumerate(lines, 1):
                pref = f"{idx}) "
                if not ln.startswith(pref):
                    return False
                body = ln[len(pref):].strip()
                words = re.findall(r"[A-Za-z']+", body)
                if not (meta["min_w"] <= len(words) <= meta["max_w"]):
                    return False
                if any(ch.isdigit() for ch in body):
                    return False
                if not words or words[-1].lower() != meta["end_word"]:
                    return False
            return True
    return False


def build_prompts(n_math: int, n_code: int, n_if: int, seed: int = 20261201) -> list[dict]:
    rng = random.Random(seed)
    items = []

    gsm_rows = fetch_hf_rows("openai/gsm8k", "main", "train", max(n_math + 20, 120))
    rng.shuffle(gsm_rows)
    m_added = 0
    for row in gsm_rows:
        if m_added >= n_math:
            break
        m = re.search(r"####\s*([-\d,\.]+)", row["answer"])
        if not m:
            continue
        ans = m.group(1).replace(",", "").strip()
        items.append({
            "id": f"tr_m{m_added:03d}",
            "cat": "math",
            "prompt": row["question"].strip() + "\nGive only the final numeric answer.",
            "meta": {"ans": ans},
        })
        m_added += 1

    mbpp_rows = fetch_hf_rows("google-research-datasets/mbpp", "full", "train", max(n_code + 40, 160))
    rng.shuffle(mbpp_rows)
    c_added = 0
    for row in mbpp_rows:
        if c_added >= n_code:
            break
        tests = list(row.get("test_list") or [])
        if not tests:
            continue
        desc = (row.get("text") or row.get("prompt") or "").strip()
        prompt = (
            "Write a Python function to solve the following task.\n"
            f"{desc}\n"
            f"It must pass this test: `{tests[0]}`\n"
            "Return only a single ```python``` code block."
        )
        items.append({
            "id": f"tr_c{c_added:03d}",
            "cat": "code",
            "prompt": prompt,
            "meta": {"tests": tests, "setup": row.get("test_setup_code") or ""},
        })
        c_added += 1

    letters = ["b", "c", "d", "f", "g", "h", "l", "m", "p", "w"]
    end_words = ["stone", "river", "spark", "cloud", "frame", "glass", "cedar", "bloom"]
    for j in range(n_if):
        kind_idx = j % 3
        if kind_idx == 0:
            letter = letters[j % len(letters)]
            length = 4 + (j % 3)
            cnt = 4 + (j % 2)
            rev = bool((j // 3) % 2)
            order = "reverse alphabetical" if rev else "alphabetical"
            prompt = (
                f"Output ONLY a valid JSON array of {cnt} distinct lowercase English words, each exactly "
                f"{length} letters long, starting with '{letter}', sorted in {order} order. No extra text."
            )
            meta = {"kind": "alpha_words", "letter": letter, "len": length, "n": cnt, "rev": rev}
        elif kind_idx == 1:
            a, b = rng.randint(12, 95), rng.randint(15, 88)
            tag_len = 5 + (j % 4)
            prompt = (
                'Output ONLY a JSON object with exact keys "total", "tag", "items" where '
                f'"total" is the integer sum {a} + {b}, "tag" is a {tag_len}-character lowercase string, '
                'and "items" is a list of 2 strings. No markdown or prose.'
            )
            meta = {"kind": "json_kv", "keys": ["total", "tag", "items"], "total": a + b, "tag_len": tag_len}
        else:
            n_lines = 3 + (j % 2)
            ew = end_words[j % len(end_words)]
            prompt = (
                f"Write exactly {n_lines} numbered lines starting with '1) ', '2) ', etc. "
                f"Each line after the prefix must contain 4 to 7 words, contain no digits, "
                f"and end with the exact word '{ew}' (no punctuation after it). Output only the lines."
            )
            meta = {"kind": "lines", "n": n_lines, "min_w": 4, "max_w": 7, "end_word": ew}
        items.append({"id": f"tr_i{j:03d}", "cat": "if", "prompt": prompt, "meta": meta})

    rng.shuffle(items)
    return items


def start_ignis(log_path: Path):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{s0.CUDA_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        str(SERVER_BIN),
        "--model-artifact", str(ARTIFACT),
        "--model-id", MODEL_ID,
        "--server-bind", f"{s0.HOST}:{s0.PORT}",
        "--profile", "rtx50-16gb",
        "--model-max-context", "262144",
        "--spec-backend", "dflash2",
        "--spec-draft-tokens", "7",
        "--spec-decode-lanes", "2",
        "--model-loop-guard", "rewind",
        "--model-idle-unload", "0",
        "--download-enabled", "false",
        "--server-metrics", "false",
        "--server-ui", "false",
        "--qwen38-reuse-kv-host-pool-bytes", "0",
    ]
    lf = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    for _ in range(180):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"ignis-server exited ({proc.returncode}); see {log_path}")
        try:
            with urllib.request.urlopen(s0.BASE_URL + "/v1/models", timeout=3) as resp:
                if MODEL_ID in resp.read().decode():
                    return proc, lf
        except Exception:
            time.sleep(1)
    proc.terminate()
    lf.close()
    raise TimeoutError(f"ignis-server ready timeout; see {log_path}")


def sample_one(prompt: str, seed: int, temp: float = 0.7, top_p: float = 0.95, max_tokens: int = 2560) -> dict:
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": top_p,
        "seed": seed,
        "max_tokens": max_tokens,
        "enable_thinking": True,
        "thinking_budget": max_tokens - 256,
    }
    req = urllib.request.Request(
        s0.BASE_URL + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    ch = data["choices"][0]
    msg = ch["message"]
    rc = msg.get("reasoning_content") or ""
    ct = (msg.get("content") or "").strip()
    forced = ch.get("thinking_budget_forced_at")
    closed = (forced is None) and bool(ct) and (ch.get("finish_reason") == "stop")
    think_text = (rc.rstrip() + "\n</think>") if closed else rc
    return {
        "closed": closed,
        "content": ct,
        "think_text": think_text,
        "think_len": s0.count_tokens(think_text),
        "forced_at": forced,
    }


def build_pairs(rollouts_path: Path, pairs_path: Path) -> dict:
    pairs = []
    cat_stats = {}
    for ln in rollouts_path.read_text().splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        samples = rec["samples"]
        passing = [s for s in samples if s["pass"] and s["closed"] and s["think_len"] >= 8]
        if not passing:
            continue
        chosen = min(passing, key=lambda s: s["think_len"])
        candidates = [
            s for s in samples
            if s is not chosen and (
                (not s["pass"] and s["think_len"] > chosen["think_len"])
                or (s["think_len"] >= max(int(1.30 * chosen["think_len"]), chosen["think_len"] + 64))
            )
        ]
        if not candidates:
            continue
        rejected = max(candidates, key=lambda s: (not s["pass"], s["think_len"]))
        pairs.append({
            "id": rec["id"],
            "cat": rec["cat"],
            "prompt": rec["prompt"],
            "chosen_think": chosen["think_text"],
            "rejected_think": rejected["think_text"],
            "chosen_len": chosen["think_len"],
            "rejected_len": rejected["think_len"],
            "rejected_pass": rejected["pass"],
        })
        st = cat_stats.setdefault(rec["cat"], [0, 0, 0])
        st[0] += 1
        st[1] += chosen["think_len"]
        st[2] += rejected["think_len"]

    with pairs_path.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    return {"total_pairs": len(pairs), "by_cat": {
        k: {"n": v[0], "mean_chosen": round(v[1]/v[0], 1), "mean_rejected": round(v[2]/v[0], 1)}
        for k, v in sorted(cat_stats.items())
    }}


def self_check() -> None:
    assert grade_item({"cat": "math", "meta": {"ans": "42"}}, "\\boxed{42}")
    assert not grade_item({"cat": "math", "meta": {"ans": "42"}}, "41")
    assert grade_item({"cat": "code", "meta": {"tests": ["assert add(2,3)==5"], "setup": ""}}, "```python\ndef add(a,b): return a+b\n```")
    assert not grade_item({"cat": "code", "meta": {"tests": ["assert add(2,3)==5"], "setup": ""}}, "```python\ndef add(a,b): return a-b\n```")
    assert grade_item({"cat": "if", "meta": {"kind": "alpha_words", "letter": "b", "len": 4, "n": 4, "rev": False}}, '["bail","bark","bell","blue"]')
    assert grade_item({"cat": "if", "meta": {"kind": "json_kv", "keys": ["total", "tag", "items"], "total": 50, "tag_len": 5}}, '{"total":50,"tag":"alpha","items":["x","y"]}')
    assert grade_item({"cat": "if", "meta": {"kind": "lines", "n": 3, "min_w": 4, "max_w": 7, "end_word": "stone"}}, "1) wind moves over gray stone\n2) rain taps on cold stone\n3) moss grows near wet stone")
    print("step6a_collect_rollouts_ignis self-check passed.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Path 2 local Ignis K=4 on-policy rollout collector")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n-math", type=int, default=90)
    ap.add_argument("--n-code", type=int, default=90)
    ap.add_argument("--n-if", type=int, default=60)
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2560)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    self_check()
    if args.check:
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompts_path = OUT_DIR / "prompts.json"
    rollouts_path = OUT_DIR / "rollouts.jsonl"
    pairs_path = OUT_DIR / "pairs.jsonl"

    if prompts_path.exists():
        prompts = json.loads(prompts_path.read_text())
        print(f"Loaded {len(prompts)} existing prompts from {prompts_path}", flush=True)
    else:
        prompts = build_prompts(args.n_math, args.n_code, args.n_if)
        prompts_path.write_text(json.dumps(prompts, indent=2) + "\n")
        print(f"Built {len(prompts)} prompts ({Counter(p['cat'] for p in prompts)}) -> {prompts_path}", flush=True)

    done_ids = set()
    if rollouts_path.exists():
        for ln in rollouts_path.read_text().splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])
    todo = [p for p in prompts if p["id"] not in done_ids]
    print(f"Resuming: {len(done_ids)}/{len(prompts)} done, {len(todo)} remaining", flush=True)

    if todo:
        t0 = time.time()
        gpu_pace()
        proc, lf = start_ignis(OUT_DIR / "ignis_rollouts.jsonl")
        try:
            with rollouts_path.open("a") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                for i, item in enumerate(todo, 1):
                    t_gpu = gpu_pace()
                    base_seed = 10000 + (len(done_ids) + i) * 17
                    futs = [
                        pool.submit(sample_one, item["prompt"], base_seed + k, 0.7, 0.95, args.max_tokens)
                        for k in range(args.k_samples)
                    ]
                    raw_samples = [f.result() for f in futs]
                    samples = []
                    for s in raw_samples:
                        ok = s["closed"] and grade_item(item, s["content"])
                        samples.append({
                            "closed": s["closed"],
                            "pass": ok,
                            "think_len": s["think_len"],
                            "think_text": s["think_text"],
                            "answer_preview": s["content"][:160],
                        })
                    rec = {"id": item["id"], "cat": item["cat"], "prompt": item["prompt"], "samples": samples}
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if i % 5 == 0 or i == len(todo) or i == 1:
                        n_pass = sum(1 for x in samples if x["pass"])
                        lens = [x["think_len"] for x in samples]
                        el = (time.time() - t0) / 60.0
                        rate = i / max(el, 1e-6)
                        eta = (len(todo) - i) / max(rate, 1e-6)
                        print(f"[{len(done_ids)+i:3d}/{len(prompts)}] {item['id']} ({item['cat']:4s}) "
                              f"pass={n_pass}/{args.k_samples} lens={lens} gpu={t_gpu}C el={el:.1f}m eta={eta:.1f}m",
                              flush=True)
        finally:
            s0.stop_ignis(proc, lf)

    summary = build_pairs(rollouts_path, pairs_path)
    (OUT_DIR / "pairs_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== PAIRS READY FOR COLAB ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Upload {pairs_path} (or {rollouts_path}) to Google Drive: MyDrive/daisyrose-trackb-lora/", flush=True)


if __name__ == "__main__":
    main()
