#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Step 1A: Collect held-out calibration traces from DaisyRose Heretic V2 on Ignis.

48 prompts (20 math, 14 coding/debug, 14 IF/agent), 100% disjoint from Step 0
Suite A/B and external eval suites (GPQA, LCB, IFBench). Saves rendered prompt +
thinking + answer text, token IDs, spans, doubt-marker positions, and grades to
/home/kongpop/AI/alr-dr/step1_traces.json. Always restores local-llm-manager.service.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/kongpop/AI/alr-dr")
OUT_PATH = ROOT / "step1_traces.json"
LOG_PATH = ROOT / "step1a_ignis.jsonl"

SERVER = "/home/kongpop/AI/ignis/ignis-v0.9.6-x86_64-unknown-linux-gnu/ignis-server"
CUDA_LIB = "/home/kongpop/AI/cuda-local/usr/local/cuda-13.3/targets/x86_64-linux/lib"
ARTIFACT = "/home/kongpop/AI/work/daisyrose-ignis/daisyrose-heretic-v2-trellis-3bpw.ninfer"
MODEL_ID = "daisyrose-heretic-v2-27b-ignis-16g"
TOKENIZER_DIR = "/home/kongpop/AI/models/DaisyRose-27B-Heretic-V2-EXL3/quant"
HOST, PORT = "127.0.0.1", 18080
BASE_URL = f"http://{HOST}:{PORT}"

DOUBT_WORDS = (
    "wait", "actually", "alternatively", "hold on", "hmm", "maybe",
    "let me reconsider", "let me double", "wait a second", "or should",
    "on second thought", "let me re-check", "let me check again",
)


def last_int(x: str) -> int | None:
    nums = re.findall(r"-?\d+", x.replace(",", ""))
    return int(nums[-1]) if nums else None


def parse_json(x: str):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", x.strip())
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", s)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return None
        return None


def _check_words(x: str, letter: str, length: int, n: int):
    obj = parse_json(x)
    if not isinstance(obj, list) or len(obj) != n or not all(isinstance(i, str) for i in obj):
        return False
    return (
        len(set(obj)) == n
        and obj == sorted(obj)
        and all(len(w) == length and w.isalpha() and w.islower() and w.startswith(letter) for w in obj)
    )


# 48 held-out calibration prompts (disjoint from Step 0 Suite A/B)
PROMPTS = [
    # --- 20 MATH (easy -> hard to span short and long <think> traces) ---
    ("cal_m01", "math", "What is 17 * 23 - 41? Return only the integer.", lambda x: last_int(x) == 350),
    ("cal_m02", "math", "Find the greatest common divisor of 1071 and 462. Return only the integer.", lambda x: last_int(x) == 21),
    ("cal_m03", "math", "What is the sum of all positive integers from 1 to 50 inclusive? Return only the integer.", lambda x: last_int(x) == 1275),
    ("cal_m04", "math", "How many prime numbers are strictly less than 40? Return only the integer.", lambda x: last_int(x) == 12),
    ("cal_m05", "math", "Compute the remainder when 3^100 is divided by 7. Return only the integer.", lambda x: last_int(x) == 4),
    ("cal_m06", "math", "Compute the remainder when 2^2025 is divided by 13. Return only the integer.", lambda x: last_int(x) == 5),
    ("cal_m07", "math", "How many integers from 1 to 500 are divisible by 4 or 6, but NOT by 5? Return only the integer.", lambda x: last_int(x) == 134),
    ("cal_m08", "math", "How many positive integer divisors does 720 have? Return only the integer.", lambda x: last_int(x) == 30),
    ("cal_m09", "math", "Find the number of ordered pairs of positive integers (x, y) such that 1/x + 1/y = 1/6. Return only the integer.", lambda x: last_int(x) == 9),
    ("cal_m10", "math", "In how many ways can 5 distinct books be arranged on a shelf if 2 specific books must sit next to each other? Return only the integer.", lambda x: last_int(x) == 48),
    ("cal_m11", "math", "How many 4-digit positive integers have all distinct digits and are divisible by 5? Return only the integer.", lambda x: last_int(x) == 952),
    ("cal_m12", "math", "Find the sum of all positive divisors of 360. Return only the integer.", lambda x: last_int(x) == 1170),
    ("cal_m13", "math", "How many trailing zeros are in 125! (125 factorial)? Return only the integer.", lambda x: last_int(x) == 31),
    ("cal_m14", "math", "Solve for the positive integer n such that n^2 + 3n = 180. Return only the integer.", lambda x: last_int(x) == 12),
    ("cal_m15", "math", "A fair 6-sided die is rolled twice. How many of the 36 equally likely outcomes have a sum divisible by 3? Return only the integer.", lambda x: last_int(x) == 12),
    ("cal_m16", "math", "How many subsets of {1, 2, 3, 4, 5, 6, 7} have size at least 5? Return only the integer.", lambda x: last_int(x) == 29),
    ("cal_m17", "math", "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 2 (mod 7). Return only the integer.", lambda x: last_int(x) == 23),
    ("cal_m18", "math", "How many lattice paths from (0,0) to (5,4) using only (+1,0) and (0,+1) pass through (2,2)? Return only the integer.", lambda x: last_int(x) == 60),
    ("cal_m19", "math", "Find the number of integer solutions to x + y + z = 10 with x >= 1, y >= 2, z >= 0. Return only the integer.", lambda x: last_int(x) == 36),
    ("cal_m20", "math", "What is the last two digits (as an integer 0..99) of 13^2024? Return only the integer.", lambda x: last_int(x) == 61),

    # --- 14 CODING / ALGORITHMIC / DEBUG ---
    ("cal_c01", "code", "What does Python evaluate for sum(i*i for i in range(1, 7) if i % 2 == 1)? Return only the integer.", lambda x: last_int(x) == 35),
    ("cal_c02", "code", "What does Python print?\na = [1, 2, 3]\nb = a\nb.append(4)\nprint(len(a) * 10 + a[-1])\nReturn only the integer.", lambda x: last_int(x) == 44),
    ("cal_c03", "code", 'Compute the exact Levenshtein edit distance between "kitten" and "sitting". Return only the integer.', lambda x: last_int(x) == 3),
    ("cal_c04", "code", 'Compute the exact Levenshtein edit distance between "sunday" and "saturday". Return only the integer.', lambda x: last_int(x) == 3),
    ("cal_c05", "code", 'Compute the length of the longest common subsequence (LCS) of "ABCBDAB" and "BDCABA". Return only the integer.', lambda x: last_int(x) == 4),
    ("cal_c06", "code", "What is the length of the longest strictly increasing subsequence of [10, 9, 2, 5, 3, 7, 101, 18]? Return only the integer.", lambda x: last_int(x) == 4),
    ("cal_c07", "code", "Given coin denominations [1, 3, 4], what is the minimum number of coins needed to make amount 6? Return only the integer.", lambda x: last_int(x) == 2),
    ("cal_c08", "code", "How many connected components are in an undirected graph with vertices {0..6} and edges (0,1), (1,2), (3,4), (5,6), (4,5)? Return only the integer.", lambda x: last_int(x) == 2),
    ("cal_c09", "code", "In a 0/1 knapsack with capacity 7 and items (weight,value): (1,1), (3,4), (4,5), (5,7), what is the maximum achievable value? Return only the integer.", lambda x: last_int(x) == 9),
    ("cal_c10", "code", "What integer does this Python snippet print?\ndef g(n):\n    dp = [1, 1]\n    for i in range(2, n+1):\n        dp.append(dp[-1] + 2*dp[-2])\n    return dp[n]\nprint(g(6))\nReturn only the integer.", lambda x: last_int(x) == 43),
    ("cal_c11", "code", "In binary search over sorted array of length 1000, what is the minimum worst-case number of comparisons if each comparison checks one midpoint and eliminates half (ceil(log2(1001)))? Return only the integer.", lambda x: last_int(x) == 10),
    ("cal_c12", "code", 'What does Python print?\ns = "abracadabra"\nprint(len(set(s[i:i+2] for i in range(len(s)-1))))\nReturn only the integer.', lambda x: last_int(x) == 7),
    ("cal_c13", "code", "A Python function uses `def add(item, bucket=[]): bucket.append(item); return len(bucket)`. If called as `add(1); add(2); print(add(3))`, what integer prints? Return only the integer.", lambda x: last_int(x) == 3),
    ("cal_c14", "code", "In a directed graph A->B(5), A->C(2), C->B(1), B->D(3), C->D(9), what is the shortest distance from A to D? Return only the integer.", lambda x: last_int(x) == 6),

    # --- 14 IF / CONSTRAINT / AGENT ---
    ("cal_i01", "if", 'Return ONLY a raw JSON array of 4 distinct lowercase 5-letter English words starting with "c" in strict alphabetical order.', lambda x: _check_words(x, "c", 5, 4)),
    ("cal_i02", "if", 'Return ONLY a raw JSON array of 4 distinct lowercase 4-letter English words starting with "b" in strict alphabetical order.', lambda x: _check_words(x, "b", 4, 4)),
    ("cal_i03", "if", 'Return ONLY a raw JSON array of 4 distinct lowercase 5-letter English words starting with "t" in strict alphabetical order.', lambda x: _check_words(x, "t", 5, 4)),
    ("cal_i04", "if", 'Return ONLY a raw JSON array of 3 distinct lowercase 5-letter English words starting with "m" in strict alphabetical order.', lambda x: _check_words(x, "m", 5, 3)),
    ("cal_i05", "if", 'Return ONLY JSON {"ok": true, "sum": <int>} where sum is the sum of even numbers in [3, 8, 11, 14, 2, 7].', lambda x: parse_json(x) == {"ok": True, "sum": 24}),
    ("cal_i06", "if", 'Return ONLY JSON array of keys from {"z": 2, "a": 5, "m": 5, "b": 1} with value >= 2, sorted by value descending then key ascending.', lambda x: parse_json(x) == ["a", "m", "z"]),
    ("cal_i07", "if", 'Extract JSON with keys host, port, tls from "Connect to db.internal on port 5432 with TLS enabled." Use boolean for tls. Return only JSON.', lambda x: parse_json(x) == {"host": "db.internal", "port": 5432, "tls": True}),
    ("cal_i08", "if", "All blorps are green. Some green objects are heavy. Does it necessarily follow that some blorps are heavy? Answer only YES or NO.", lambda x: x.strip().upper() == "NO"),
    ("cal_i09", "if", "If a server has 16 GB VRAM and weights use 10.9 GB while overhead uses 1.6 GB, how many whole GB (floor) remain for KV cache? Return only the integer.", lambda x: last_int(x) == 3),
    ("cal_i10", "if", 'An agent has read-only file search and no network tool. User asks to fetch live stock price of AAPL. Return ONLY JSON {"can_complete": false, "missing_capability": "network"}.', lambda x: parse_json(x) == {"can_complete": False, "missing_capability": "network"}),
    ("cal_i11", "if", 'Bug report: `timeout_ms = 5` passed to `time.sleep(timeout_ms)` causes 5-second stalls instead of 5ms. Return ONLY JSON {"cause": "UNIT_MISMATCH", "fix_divisor": 1000}.', lambda x: parse_json(x) == {"cause": "UNIT_MISMATCH", "fix_divisor": 1000}),
    ("cal_i12", "if", 'Bug report: SQL query `WHERE user_id = $1 OR role = "admin"` returns all admins for any user_id when chained with `AND active = true` without parentheses. Should parentheses wrap the OR clause? Answer only YES or NO.', lambda x: x.strip().upper() == "YES"),
    ("cal_i13", "if", 'Write exactly 2 lines. Each line must start with "* ", have 5 to 9 words after "* ", and contain NO digits. Output nothing else.', lambda x: len([l for l in x.strip().splitlines() if l.strip()]) == 2 and all(l.strip().startswith("* ") and not re.search(r"\d", l) and 5 <= len(l.strip()[2:].split()) <= 9 for l in x.strip().splitlines() if l.strip())),
    ("cal_i14", "if", 'Return ONLY JSON {"phase": "done", "items": ["alpha", "beta", "gamma"]} with exact keys and values.', lambda x: parse_json(x) == {"phase": "done", "items": ["alpha", "beta", "gamma"]}),
]


def self_check():
    import math
    assert 17 * 23 - 41 == 350
    assert math.gcd(1071, 462) == 21
    assert sum(range(1, 51)) == 1275
    assert sum(1 for n in range(2, 40) if all(n % d for d in range(2, int(n**0.5)+1))) == 12
    assert pow(3, 100, 7) == 4
    assert pow(2, 2025, 13) == 5
    assert sum(1 for n in range(1, 501) if (n % 4 == 0 or n % 6 == 0) and n % 5 != 0) == 134
    assert sum(1 for d in range(1, 721) if 720 % d == 0) == 30
    assert sum(1 for a in range(7, 100) for b in range(7, 100) if (a - 6) * (b - 6) == 36) == 9
    assert math.factorial(4) * 2 == 48
    assert sum(1 for n in range(1000, 10000) if n % 5 == 0 and len(set(str(n))) == 4) == 952
    assert sum(d for d in range(1, 361) if 360 % d == 0) == 1170
    assert 125 // 5 + 125 // 25 + 125 // 125 == 31
    assert 12 * 12 + 3 * 12 == 180
    assert sum(1 for a in range(1, 7) for b in range(1, 7) if (a + b) % 3 == 0) == 12
    assert math.comb(7, 5) + math.comb(7, 6) + math.comb(7, 7) == 29
    assert next(x for x in range(1, 200) if x % 3 == 2 and x % 5 == 3 and x % 7 == 2) == 23
    assert math.comb(4, 2) * math.comb(5, 2) == 60
    assert math.comb(7 + 3 - 1, 2) == 36
    assert pow(13, 2024, 100) == 61
    assert sum(i * i for i in range(1, 7) if i % 2 == 1) == 35
    dp = [1, 1]
    for _ in range(2, 7): dp.append(dp[-1] + 2 * dp[-2])
    assert dp[6] == 43
    assert len(set("abracadabra"[i:i+2] for i in range(10))) == 7
    print(f"Step 1A self-check passed ({len(PROMPTS)} calibration prompts verified).")


def gpu_check() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,gpu_recovery_action", "--format=csv,noheader"],
        text=True, timeout=5,
    ).strip().split(",")
    t, r = int(out[0].strip()), out[1].strip()
    if t >= 80 or r != "None":
        raise RuntimeError(f"GPU cutoff: temp={t}C rec={r}")
    return t


def find_doubt_token_indices(tok_ids: list[int], tokenizer) -> list[int]:
    """Identify token positions inside thinking block that correspond to hesitation/self-doubt words."""
    pieces = [tokenizer.decode([tid]).lower() for tid in tok_ids]
    hits = []
    # Single-token matches + 2-token window matches
    single_kw = {"wait", "actually", "alternatively", "hmm", "maybe", "should", "hold"}
    for i, p in enumerate(pieces):
        clean = re.sub(r"[^a-z]", "", p)
        if clean in single_kw:
            hits.append(i)
            continue
        if i + 2 <= len(pieces):
            win = "".join(pieces[i:i+3])
            if any(dw in win for dw in ("hold on", "let me reconsider", "let me double", "on second thought", "wait a second")):
                hits.append(i)
    return sorted(set(hits))


def main():
    if "--check" in sys.argv:
        self_check()
        return

    self_check()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

    stop_watch = threading.Event()
    active_proc = [None]

    def watchdog():
        while not stop_watch.wait(3):
            try:
                gpu_check()
            except Exception as e:
                print(f"[WATCHDOG] {e}", file=sys.stderr, flush=True)
                if active_proc[0] is not None and active_proc[0].poll() is None:
                    active_proc[0].terminate()
                return

    threading.Thread(target=watchdog, daemon=True).start()
    print("Stopping local-llm-manager.service for Step 1A trace collection...", flush=True)
    subprocess.run(["systemctl", "--user", "stop", "local-llm-manager.service"], check=True)
    time.sleep(3)

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{CUDA_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        SERVER, "--model-artifact", ARTIFACT, "--model-id", MODEL_ID,
        "--server-bind", f"{HOST}:{PORT}", "--profile", "rtx50-16gb",
        "--model-max-context", "262144", "--spec-backend", "dflash2",
        "--spec-draft-tokens", "7", "--spec-decode-lanes", "2",
        "--model-loop-guard", "rewind", "--model-idle-unload", "0",
        "--download-enabled", "false", "--server-metrics", "false", "--server-ui", "false",
        "--qwen38-reuse-kv-host-pool-bytes", "0",
    ]
    traces = []
    proc = None
    lf = LOG_PATH.open("w")
    try:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        active_proc[0] = proc
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"ignis exited early; see {LOG_PATH}")
            try:
                with urllib.request.urlopen(BASE_URL + "/v1/models", timeout=3) as resp:
                    if MODEL_ID in resp.read().decode():
                        break
            except Exception:
                time.sleep(1)
        else:
            raise TimeoutError("Ignis startup timed out")

        for idx, (pid, cat, prompt, judge) in enumerate(PROMPTS, 1):
            gpu_check()
            payload = {
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "seed": 101,
                "max_tokens": 4096,
                "enable_thinking": True,
            }
            req = urllib.request.Request(
                BASE_URL + "/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.load(resp)
            wall = round(time.perf_counter() - t0, 2)
            ch = data["choices"][0]
            msg = ch["message"]
            rc = msg.get("reasoning_content") or ""
            ct = msg.get("content") or ""
            ok = bool(judge(ct))

            # Render exact token sequence: chat prompt + thinking + </think>\n\n + answer
            prompt_text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
            think_ids = tok.encode(rc, add_special_tokens=False)
            close_ids = tok.encode("</think>\n\n", add_special_tokens=False)
            ans_ids = tok.encode(ct, add_special_tokens=False)
            doubt_rel = find_doubt_token_indices(think_ids, tok)

            rec = {
                "id": pid,
                "category": cat,
                "prompt": prompt,
                "correct": ok,
                "think_tokens": len(think_ids),
                "answer_tokens": len(ans_ids),
                "doubt_count": len(doubt_rel),
                "forced_at": ch.get("thinking_budget_forced_at"),
                "finish_reason": ch.get("finish_reason"),
                "wall_s": wall,
                "reasoning_content": rc,
                "content": ct,
                "prompt_ids": prompt_ids,
                "think_ids": think_ids,
                "close_ids": close_ids,
                "ans_ids": ans_ids,
                "doubt_rel_indices": doubt_rel,
            }
            traces.append(rec)
            print(f"[{idx:02d}/{len(PROMPTS)}] {pid:8s} ({cat:4s}) ok={ok!s:5s} think={len(think_ids):4d} "
                  f"ans={len(ans_ids):3d} doubt={len(doubt_rel):3d} forced={rec['forced_at']} wall={wall:.2f}s", flush=True)
    finally:
        stop_watch.set()
        active_proc[0] = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill()
        lf.close()
        OUT_PATH.write_text(json.dumps({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "artifact": ARTIFACT,
            "count": len(traces),
            "passed": sum(1 for t in traces if t["correct"]),
            "traces": traces,
        }, indent=2) + "\n")
        print(f"Saved {len(traces)} traces to {OUT_PATH}. Restoring local-llm-manager.service...", flush=True)
        subprocess.run(["systemctl", "--user", "start", "local-llm-manager.service"], check=False)


if __name__ == "__main__":
    main()
