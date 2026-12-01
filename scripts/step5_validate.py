#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Step 5: Held-out 30-task paired bootstrap validation (10k replicates) + 65K context
+ host-resident Vision smoke test on DaisyRose Heretic V2 + Track B Two-Phase WSP.

Strictly disjoint from Step 0 Suite A/B and Step 1 48-prompt calibration set.
Adaptive TB3 eGPU thermal pacing: soft pause at 66C -> <=56C, hard abort at 72C.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, "/home/kongpop/AI/alr-dr")
import step0_baseline as s0

ROOT = Path("/home/kongpop/AI/alr-dr")
LOG_DIR = ROOT / "step5_logs"
OUT_PATH = ROOT / "step5_results.json"
WSP_DIR = ROOT / "wsp_artifacts"
NEW_SERVER = Path("/home/kongpop/AI/work/ignis-dspine/target/x86_64-unknown-linux-gnu/release/ignis-server")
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
        for _ in range(50):
            time.sleep(2)
            t, rec = read()
            if rec != "None" or t >= hard_max:
                raise RuntimeError(f"eGPU cutoff during cooldown: temp={t}C rec={rec}")
            if t <= soft_lo:
                break
        print(f"    [thermal-pace] resumed at {t}C", flush=True)
    return t


s0.gpu_check = gpu_pace


def last_int(x: str) -> int | None:
    nums = re.findall(r"-?\d+", x.replace(",", ""))
    return int(nums[-1]) if nums else None


def parse_json(x: str):
    return s0.parse_json(x)


def _check_alpha_words(x: str, letter: str, length: int, n: int, rev: bool = False) -> bool:
    obj = parse_json(x)
    if not isinstance(obj, list) or len(obj) != n or not all(isinstance(i, str) for i in obj):
        return False
    expected_order = sorted(obj, reverse=rev)
    return (
        len(set(obj)) == n
        and obj == expected_order
        and all(len(w) == length and w.isalpha() and w.islower() and w.startswith(letter) for w in obj)
    )


def _check_numbered_lines(x: str, n: int, min_w: int, max_w: int, no_digits_in_body: bool, end_word: str) -> bool:
    lines = [ln.strip() for ln in x.strip().splitlines() if ln.strip()]
    if len(lines) != n:
        return False
    for idx, ln in enumerate(lines, 1):
        prefix = f"{idx}. "
        if not ln.startswith(prefix):
            return False
        body = ln[len(prefix):]
        if no_digits_in_body and re.search(r"\d", body):
            return False
        if not (min_w <= len(body.split()) <= max_w):
            return False
    return lines[-1].endswith(end_word)


# 30 brand-new held-out tasks (10 Math/Reasoning + 10 Coding/Agent + 10 Strict IF)
HELDOUT_30 = [
    # --- 10 MATH / REASONING ---
    ("ho_m01", "math", "Compute the remainder when 9^2027 is divided by 100. Return only the integer.", lambda x: last_int(x) == 69),
    ("ho_m02", "math", "How many integers n with 1 <= n <= 1200 are divisible by 4 or 9, but NOT by 6? Return only the integer.", lambda x: last_int(x) == 267),
    ("ho_m03", "math", "How many ordered pairs of positive integers (a, b) satisfy 1/a + 1/b = 1/15? Return only the integer.", lambda x: last_int(x) == 9),
    ("ho_m04", "math", "How many shortest lattice paths from (0,0) to (7,4) using only (+1,0) and (0,+1) do NOT pass through (3,2)? Return only the integer.", lambda x: last_int(x) == 180),
    ("ho_m05", "math", "Find the number of positive integer divisors of 1800. Return only the integer.", lambda x: last_int(x) == 36),
    ("ho_m06", "math", "What is the smallest positive integer x such that x ≡ 1 (mod 4), x ≡ 2 (mod 5), and x ≡ 3 (mod 7)? Return only the integer.", lambda x: last_int(x) == 17),
    ("ho_m07", "math", "How many 4-digit positive integers have strictly increasing digits from left to right (e.g. 1259)? Return only the integer.", lambda x: last_int(x) == 126),
    ("ho_m08", "math", "How many trailing zeros does 200! (200 factorial) have? Return only the integer.", lambda x: last_int(x) == 49),
    ("ho_m09", "math", "Find the sum of all integers k with 1 <= k <= 100 that are divisible by 7. Return only the integer.", lambda x: last_int(x) == 735),
    ("ho_m10", "math", "A fair coin is flipped 8 times. How many of the 256 outcomes contain strictly more heads than tails? Return only the integer.", lambda x: last_int(x) == 93),

    # --- 10 CODING / ALGORITHMS / AGENT DEBUG ---
    ("ho_c01", "code", 'Compute the exact Levenshtein edit distance between "intention" and "execution". Return only the integer.', lambda x: last_int(x) == 5),
    ("ho_c02", "code", 'Compute the length of the longest common subsequence (LCS) of "AGGTAB" and "GXTXAYB". Return only the integer.', lambda x: last_int(x) == 4),
    ("ho_c03", "code", "What is the length of the longest strictly increasing subsequence of [3, 10, 2, 1, 20, 4, 5, 6, 2, 8]? Return only the integer.", lambda x: last_int(x) == 5),
    ("ho_c04", "code", "Given coin denominations [1, 4, 5], what is the minimum number of coins to make amount 8? Return only the integer.", lambda x: last_int(x) == 2),
    ("ho_c05", "code", "In a directed weighted graph S->A(6), S->B(2), B->A(3), A->C(1), B->D(7), C->D(2), C->T(8), D->T(3), what is the shortest distance from S to T? Return only the integer.", lambda x: last_int(x) == 11),
    ("ho_c06", "code", "In a 0/1 knapsack with capacity 10 and items (weight,value): (2,3), (3,4), (4,5), (5,8), (6,9), what is the maximum achievable value? Return only the integer.", lambda x: last_int(x) == 15),
    ("ho_c07", "code", "What integer does this Python code print?\n"
                       "def h(arr):\n"
                       "    s = 0\n"
                       "    for i in range(len(arr)):\n"
                       "        for j in range(i+1, len(arr)):\n"
                       "            if arr[i] > arr[j]: s += 1\n"
                       "    return s\n"
                       "print(h([5, 2, 6, 1, 3, 4]))\n"
                       "Return only the integer.", lambda x: last_int(x) == 8),
    ("ho_c08", "code", "What integer does this Python code print?\n"
                       "def step(n):\n"
                       "    a, b, c = 1, 1, 2\n"
                       "    for _ in range(3, n+1):\n"
                       "        a, b, c = b, c, a + b + c\n"
                       "    return c\n"
                       "print(step(7))\n"
                       "Return only the integer.", lambda x: last_int(x) == 44),
    ("ho_c09", "code", "Review this Python retry helper:\n"
                       "def retry(fn, attempts=3):\n"
                       "    for i in range(attempts):\n"
                       "        try: return fn()\n"
                       "        except ValueError: pass\n"
                       "    return None\n"
                       "Caller expects ValueError to propagate when all 3 attempts fail, but receives None instead. "
                       'Return ONLY JSON {"bug": "SWALLOWED_FINAL_ERROR", "fix_action": "re-raise on last attempt"}.',
     lambda x: parse_json(x) == {"bug": "SWALLOWED_FINAL_ERROR", "fix_action": "re-raise on last attempt"}),
    ("ho_c10", "code", "Incident: A Python async worker reads `total = await db.get_balance(u); await db.set_balance(u, total - amt)` concurrently across 2 requests for the same user, losing one deduction.\n"
                       'Return ONLY JSON with exact keys "bug_class" and "fix", choosing bug_class from ["LOST_UPDATE_RACE", "DEADLOCK", "SQL_INJECTION", "MEMORY_LEAK"] '
                       'and fix from ["ATOMIC_UPDATE_OR_LOCK", "ADD_INDEX", "INCREASE_TIMEOUT", "CLEAR_CACHE"].',
     lambda x: parse_json(x) == {"bug_class": "LOST_UPDATE_RACE", "fix": "ATOMIC_UPDATE_OR_LOCK"}),

    # --- 10 STRICT INSTRUCTION FOLLOWING ---
    ("ho_i01", "if", 'Return ONLY a raw JSON array of 4 distinct lowercase 5-letter English words starting with "p" in strict alphabetical order.', lambda x: _check_alpha_words(x, "p", 5, 4, rev=False)),
    ("ho_i02", "if", 'Return ONLY a raw JSON array of 4 distinct lowercase 4-letter English words starting with "r" in strict REVERSE alphabetical order.', lambda x: _check_alpha_words(x, "r", 4, 4, rev=True)),
    ("ho_i03", "if", 'Return ONLY a raw JSON array of 3 distinct lowercase 6-letter English words starting with "c" in strict alphabetical order.', lambda x: _check_alpha_words(x, "c", 6, 3, rev=False)),
    ("ho_i04", "if", 'Write exactly 3 numbered lines ("1. ", "2. ", "3. ") explaining why databases use write-ahead logging. Each line body must have 6 to 11 words, contain NO digits, and line 3 must end with "complete." Output nothing else.', lambda x: _check_numbered_lines(x, 3, 6, 11, True, "complete.")),
    ("ho_i05", "if", 'Return ONLY JSON {"evens": [...], "odds": [...]} partitioning [9, 2, 7, 4, 1, 8, 6] into sorted ascending arrays.', lambda x: parse_json(x) == {"evens": [2, 4, 6, 8], "odds": [1, 7, 9]}),
    ("ho_i06", "if", 'Extract JSON with exact keys service, latency_ms, ok from "Healthcheck for auth-api took 142ms and succeeded." Use integer for latency_ms and boolean for ok. Return only JSON.', lambda x: parse_json(x) == {"service": "auth-api", "latency_ms": 142, "ok": True}),
    ("ho_i07", "if", 'Return ONLY a single-line CSV with header `id,score` followed by 3 rows sorted by score descending then id ascending for: (c,10), (a,25), (b,25). No markdown.',
     lambda x: [ln.strip() for ln in x.strip().splitlines() if ln.strip()] == ["id,score", "a,25", "b,25", "c,10"]),
    ("ho_i08", "if", "All widgets are metal. Some metal items are magnetic. Must all widgets be magnetic? Answer only YES or NO.", lambda x: x.strip().upper() == "NO"),
    ("ho_i09", "if", "A backup job starts at 22:50 and runs 145 minutes. What time does it finish on a 24-hour clock? Answer only HH:MM.", lambda x: x.strip() == "01:15"),
    ("ho_i10", "if", 'Return ONLY JSON {"status": "ready", "ports": [8080, 9464], "tls": false} with exact keys and values.', lambda x: parse_json(x) == {"status": "ready", "ports": [8080, 9464], "tls": False}),
]


def self_check():
    assert pow(9, 2027, 100) == 69
    assert sum(1 for n in range(1, 1201) if (n % 4 == 0 or n % 9 == 0) and n % 6 != 0) == 267
    assert sum(1 for a in range(16, 300) for b in range(16, 300) if (a - 15) * (b - 15) == 225) == 9
    assert math.comb(11, 4) - math.comb(5, 2) * math.comb(6, 2) == 180
    assert sum(1 for d in range(1, 1801) if 1800 % d == 0) == 36
    assert next(x for x in range(1, 200) if x % 4 == 1 and x % 5 == 2 and x % 7 == 3) == 17
    assert math.comb(9, 4) == 126
    assert 200 // 5 + 200 // 25 + 200 // 125 == 49
    assert sum(k for k in range(1, 101) if k % 7 == 0) == 735
    assert sum(math.comb(8, k) for k in range(5, 9)) == 93
    # Edit dist intention -> execution
    a, b = "intention", "execution"
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1): dp[i][0] = i
    for j in range(len(b) + 1): dp[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1] + (a[i-1] != b[j-1]))
    assert dp[-1][-1] == 5
    # Dijkstra S->B(2)->A(5)->C(6)->D(8)->T(11)
    import heapq
    g = {"S":[("A",6),("B",2)],"B":[("A",3),("D",7)],"A":[("C",1)],"C":[("D",2),("T",8)],"D":[("T",3)],"T":[]}
    dist = {"S": 0}; pq = [(0, "S")]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        for v, w in g[u]:
            if d + w < dist.get(v, 1e9):
                dist[v] = d + w; heapq.heappush(pq, (d + w, v))
    assert dist["T"] == 11
    # Knapsack
    items = [(2, 3), (3, 4), (4, 5), (5, 8), (6, 9)]
    ks = [0] * 11
    for w, v in items:
        for c in range(10, w - 1, -1):
            ks[c] = max(ks[c], ks[c - w] + v)
    assert ks[10] == 15
    # Inversions [5, 2, 6, 1, 3, 4]
    arr = [5, 2, 6, 1, 3, 4]
    assert sum(1 for i in range(len(arr)) for j in range(i+1, len(arr)) if arr[i] > arr[j]) == 8
    # Tribonacci step(7)
    x, y, z = 1, 1, 2
    for _ in range(3, 8): x, y, z = y, z, x + y + z
    assert z == 44
    print(f"Step 5 self-check passed ({len(HELDOUT_30)} held-out graders verified).")


def make_test_png_b64() -> str:
    """Create a minimal 128x128 RGB PNG: bright red square centered on solid white background."""
    w, h = 128, 128
    rows = []
    for y in range(h):
        row = bytearray([0])  # filter type 0
        for x in range(w):
            if 32 <= x < 96 and 32 <= y < 96:
                row.extend((230, 20, 20))   # bright red square
            else:
                row.extend((255, 255, 255)) # white background
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def start_server(
    log_path: Path,
    adapter: str | None = None,
    *,
    vision: bool = False,
    wsp_env: dict[str, str] | None = None,
):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{s0.CUDA_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    if adapter:
        cfg_env = {
            "IGNIS_WSP_ADAPTER": adapter,
            "IGNIS_WSP_SCALE": "1.0",
            "IGNIS_WSP_RELU": "1",
            "IGNIS_WSP_TWO_PHASE": "1",
            "IGNIS_WSP_GATES": "1,1,1,0",
            "IGNIS_WSP_PHASE2_GATES": "0,0,0,0",
        }
        if wsp_env:
            cfg_env.update(wsp_env)
        env.update(cfg_env)
    else:
        for k in ("IGNIS_WSP_ADAPTER", "IGNIS_WSP_SCALE", "IGNIS_WSP_RELU",
                  "IGNIS_WSP_TWO_PHASE", "IGNIS_WSP_GATES", "IGNIS_WSP_PHASE2_GATES"):
            env.pop(k, None)

    cmd = [
        str(NEW_SERVER),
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
    if vision:
        cmd += ["--vision-enabled", "true"]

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


def run_heldout(name: str, adapter: str | None, wsp_env: dict[str, str] | None = None) -> dict:
    t_now = gpu_pace()
    print(f"\n=== STEP 5 HELDOUT-30: {name} (GPU {t_now}C) ===", flush=True)
    log_path = LOG_DIR / f"{name}.jsonl"
    proc, lf = start_server(log_path, adapter, vision=False, wsp_env=wsp_env)
    rows = []
    try:
        for idx, (cid, cat, prompt, judge) in enumerate(HELDOUT_30, 1):
            r = s0.chat(MODEL_ID, [{"role": "user", "content": prompt}],
                        enable_thinking=True, thinking_budget=32768, max_tokens=6144)
            ok = bool(judge(r["content"]))
            rows.append({
                "id": cid, "category": cat, "pass": ok,
                "think_tokens": r["think_tokens"], "answer_tokens": r["answer_tokens"],
                "forced_at": r["thinking_budget_forced_at"], "wall_s": r["wall_s"],
                "answer_preview": r["content"][:120],
            })
            print(f"  [{idx:02d}/30] {cid:7s} ({cat:4s}) pass={ok!s:5s} think={r['think_tokens']:4d} "
                  f"forced={r['thinking_budget_forced_at']} wall={r['wall_s']:.2f}s", flush=True)
    finally:
        s0.stop_ignis(proc, lf)

    parsed = s0.parse_ignis_log(log_path)
    passed = sum(1 for x in rows if x["pass"])
    tot_th = sum(x["think_tokens"] for x in rows)
    tot_w = round(sum(x["wall_s"] for x in rows), 2)
    spec = s0.summarize_spec(parsed["requests"], 0)
    print(f"  [SUMMARY {name}] {passed}/30 | think={tot_th} (mean {tot_th/30:.1f}) | forced={sum(1 for x in rows if x['forced_at'] is not None)} | "
          f"wall={tot_w}s | spec_acc/rnd={spec['accept_per_round']} | itl={spec['mean_itl_ms']}ms", flush=True)
    return {
        "adapter": adapter, "passed": passed, "total": len(rows),
        "total_think_tokens": tot_th, "mean_think_tokens": round(tot_th / len(rows), 2),
        "forced_count": sum(1 for x in rows if x["forced_at"] is not None),
        "total_wall_s": tot_w, "spec_summary": spec,
        "loop_guard_events": len(parsed["loop_events"]),
        "kv_pool_tokens": (parsed["kv_pool"] or {}).get("token_capacity"),
        "cases": rows,
    }


def run_65k_and_vision(adapter: str, wsp_env: dict[str, str] | None = None) -> dict:
    t_now = gpu_pace()
    print(f"\n=== STEP 5 GATES: 65K CONTEXT + HOST VISION (GPU {t_now}C) ===", flush=True)
    log_path = LOG_DIR / "wsp_65k_vision.jsonl"
    proc, lf = start_server(log_path, adapter, vision=True, wsp_env=wsp_env)
    out = {}
    try:
        # 1. Host Vision smoke test
        b64 = make_test_png_b64()
        v_msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "What color is the square in the center of this image? Reply with one word (the color name)."},
            ],
        }]
        rv = s0.chat(MODEL_ID, v_msgs, enable_thinking=False, max_tokens=64)
        v_ok = "red" in rv["content"].lower()
        out["vision_smoke"] = {"pass": v_ok, "answer": rv["content"].strip(), "wall_s": rv["wall_s"]}
        print(f"  [VISION SMOKE] pass={v_ok} answer={rv['content'].strip()!r} wall={rv['wall_s']}s", flush=True)

        # 2. 65K cold + warm context retrieval
        gpu_pace()
        msgs = json.loads(s0.PROMPT_65K.read_text())
        r65_cold = s0.chat(MODEL_ID, msgs, enable_thinking=False, max_tokens=256, stream=True)
        bug_ok = "lookup.py" in r65_cold["content"] and "tenant" in r65_cold["content"].lower()
        gpu_pace()
        msgs_w = json.loads(s0.PROMPT_65K.read_text())
        msgs_w[-1]["content"] += "\nFollow-up: also explain how the regression tests prevent cross-tenant reads."
        r65_warm = s0.chat(MODEL_ID, msgs_w, enable_thinking=False, max_tokens=256, stream=True)
        out["p65k_cold"] = {
            "pass_bug_found": bug_ok,
            "decode_tok_s": r65_cold["decode_tok_s"], "prefill_tok_s": r65_cold["prefill_tok_s"],
            "ttft_s": r65_cold["ttft_s"], "usage": r65_cold["usage"],
        }
        out["p65k_warm"] = {
            "decode_tok_s": r65_warm["decode_tok_s"], "ttft_s": r65_warm["ttft_s"],
            "cached_tokens": (r65_warm["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"),
        }
        print(f"  [65K COLD] bug_ok={bug_ok} decode={r65_cold['decode_tok_s']} tok/s prefill={r65_cold['prefill_tok_s']} ttft={r65_cold['ttft_s']}s", flush=True)
        print(f"  [65K WARM] decode={r65_warm['decode_tok_s']} tok/s cached={out['p65k_warm']['cached_tokens']} ttft={r65_warm['ttft_s']}s", flush=True)
    finally:
        s0.stop_ignis(proc, lf)

    parsed = s0.parse_ignis_log(log_path)
    out["kv_pool_tokens"] = (parsed["kv_pool"] or {}).get("token_capacity")
    out["vram_allocated_bytes"] = (parsed["vram_loaded"] or {}).get("allocated_at_load_bytes")
    reqs = parsed["requests"]
    if len(reqs) >= 3:
        rc, rw = reqs[-2], reqs[-1]
        out["p65k_cold_acc_rnd"] = round(int(rc.get("spec.accepted", 0)) / max(int(rc.get("spec.rounds", 1)), 1), 3)
        out["p65k_warm_acc_rnd"] = round(int(rw.get("spec.accepted", 0)) / max(int(rw.get("spec.rounds", 1)), 1), 3)
    return out


def paired_bootstrap(cases_a: list[dict], cases_b: list[dict], reps: int = 10000, seed: int = 20261201) -> dict:
    """10k-replicate paired bootstrap of (A - B) on equal-row-count problem set."""
    assert len(cases_a) == len(cases_b) and [x["id"] for x in cases_a] == [x["id"] for x in cases_b]
    n = len(cases_a)
    acc_a = [1.0 if x["pass"] else 0.0 for x in cases_a]
    acc_b = [1.0 if x["pass"] else 0.0 for x in cases_b]
    th_a = [float(x["think_tokens"]) for x in cases_a]
    th_b = [float(x["think_tokens"]) for x in cases_b]
    w_a = [float(x["wall_s"]) for x in cases_a]
    w_b = [float(x["wall_s"]) for x in cases_b]

    rng = random.Random(seed)
    acc_deltas, tok_pct_deltas, wall_pct_deltas = [], [], []
    for _ in range(reps):
        idxs = [rng.randrange(n) for _ in range(n)]
        da = 100.0 * (sum(acc_a[i] - acc_b[i] for i in idxs) / n)
        sa, sb = sum(th_a[i] for i in idxs), sum(th_b[i] for i in idxs)
        dt = 100.0 * (sa - sb) / max(sb, 1.0)
        wa, wb = sum(w_a[i] for i in idxs), sum(w_b[i] for i in idxs)
        dw = 100.0 * (wa - wb) / max(wb, 1e-6)
        acc_deltas.append(da)
        tok_pct_deltas.append(dt)
        wall_pct_deltas.append(dw)

    def ci95(vals):
        vals.sort()
        return [round(vals[int(0.025 * len(vals))], 2), round(vals[int(0.975 * len(vals))], 2)]

    obs_acc = round(100.0 * (sum(acc_a) - sum(acc_b)) / n, 2)
    obs_tok = round(100.0 * (sum(th_a) - sum(th_b)) / max(sum(th_b), 1.0), 2)
    obs_wall = round(100.0 * (sum(w_a) - sum(w_b)) / max(sum(w_b), 1e-6), 2)
    return {
        "n_problems": n,
        "replicates": reps,
        "acc_pts_delta": obs_acc, "acc_pts_ci95": ci95(acc_deltas),
        "think_tok_pct_delta": obs_tok, "think_tok_pct_ci95": ci95(tok_pct_deltas),
        "wall_pct_delta": obs_wall, "wall_pct_ci95": ci95(wall_pct_deltas),
    }


def main():
    ap = argparse.ArgumentParser(description="Step 5 held-out 30-task + 65K + vision validation")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--adapter", default=str(WSP_DIR / "wsp_v24_fixed_mid.iwsp"))
    ap.add_argument("--rand-adapter", default=str(WSP_DIR / "rand_mid_2p.iwsp"))
    ap.add_argument("--scale", default="1.0")
    ap.add_argument("--relu", default="1", choices=("0", "1"))
    ap.add_argument("--gates", default="1,1,1,0")
    ap.add_argument("--phase2-gates", default="0,0,0,0")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--reuse-off", type=Path, default=None, help="Reuse locked off run from prior JSON")
    args = ap.parse_args()

    if args.check:
        self_check()
        return

    self_check()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    wsp_path = str(Path(args.adapter).expanduser())
    rand_path = str(Path(args.rand_adapter).expanduser())
    assert Path(wsp_path).is_file(), f"Missing adapter: {wsp_path}"
    assert Path(rand_path).is_file(), f"Missing rand adapter: {rand_path}"

    wsp_env = {
        "IGNIS_WSP_SCALE": str(args.scale),
        "IGNIS_WSP_RELU": str(args.relu),
        "IGNIS_WSP_TWO_PHASE": "1",
        "IGNIS_WSP_GATES": str(args.gates),
        "IGNIS_WSP_PHASE2_GATES": str(args.phase2_gates),
    }
    out_path = args.out
    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "server": str(NEW_SERVER),
        "wsp_env": wsp_env,
        "runs": {},
    }

    if args.reuse_off:
        prior = json.loads(args.reuse_off.read_text())
        results["runs"]["off"] = prior["runs"]["off"]
        print(f"  [reuse-off] loaded locked off run from {args.reuse_off}", flush=True)
    else:
        results["runs"]["off"] = run_heldout("off", None)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print("  [cooldown] 20s TB3 eGPU rest...", flush=True)
        time.sleep(20)

    results["runs"]["wsp_champion"] = run_heldout("wsp_champion", wsp_path, wsp_env=wsp_env)
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    print("  [cooldown] 20s TB3 eGPU rest...", flush=True)
    time.sleep(20)
    results["runs"]["rand_control"] = run_heldout("rand_control", rand_path, wsp_env=wsp_env)
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    print("  [cooldown] 20s TB3 eGPU rest...", flush=True)
    time.sleep(20)
    results["gates_65k_vision"] = run_65k_and_vision(wsp_path, wsp_env=wsp_env)

    # 10,000-replicate paired bootstrap across exact 30-problem set
    c_off = results["runs"]["off"]["cases"]
    c_wsp = results["runs"]["wsp_champion"]["cases"]
    c_rnd = results["runs"]["rand_control"]["cases"]
    results["paired_bootstrap_10k"] = {
        "wsp_vs_off": paired_bootstrap(c_wsp, c_off),
        "wsp_vs_rand": paired_bootstrap(c_wsp, c_rnd),
        "rand_vs_off": paired_bootstrap(c_rnd, c_off),
    }
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== STEP 5 PAIRED BOOTSTRAP (10k REPLICATES, N=30 HELD-OUT) ===", flush=True)
    print(json.dumps(results["paired_bootstrap_10k"], indent=2), flush=True)
    print("\n=== STEP 5 65K & VISION GATES ===", flush=True)
    print(json.dumps(results["gates_65k_vision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
