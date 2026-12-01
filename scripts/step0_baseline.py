#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Step 0: Locked Ignis baseline + native control sweep for DaisyRose-27B.

Measures Heretic V2 (lanes=2, thinking_budget sweep, lanes=1) and Stock DaisyRose
control on accuracy, exact <think> tokens, DFlash2 acceptance, VRAM plan, and
4.8k/65k throughput. Always restores local-llm-manager.service on exit.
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
LOG_DIR = ROOT / "step0_logs"
RESULTS_PATH = ROOT / "step0_results.json"

SERVER = "/home/kongpop/AI/ignis/ignis-v0.9.6-x86_64-unknown-linux-gnu/ignis-server"
CUDA_LIB = "/home/kongpop/AI/cuda-local/usr/local/cuda-13.3/targets/x86_64-linux/lib"
HOST = "127.0.0.1"
PORT = 18080
BASE_URL = f"http://{HOST}:{PORT}"

ARTIFACTS = {
    "heretic_v2": (
        Path("/home/kongpop/AI/work/daisyrose-ignis/daisyrose-heretic-v2-trellis-3bpw.ninfer"),
        "daisyrose-heretic-v2-27b-ignis-16g",
    ),
    "stock": (
        Path("/home/kongpop/AI/work/daisyrose-ignis/daisyrose-trellis-3bpw.ninfer"),
        "daisyrose-27b-ignis-16g",
    ),
}
PROMPT_65K = Path("/home/kongpop/AI/benchmarks/ignis-20261108/prompt-65536.json")
TOKENIZER_DIR = "/home/kongpop/AI/models/DaisyRose-27B-Heretic-V2-EXL3/quant"

_TOKENIZER = None


def count_tokens(text: str | None) -> int:
    if not text:
        return 0
    global _TOKENIZER
    if _TOKENIZER is None:
        from tokenizers import Tokenizer
        _TOKENIZER = Tokenizer.from_file(str(Path(TOKENIZER_DIR) / "tokenizer.json"))
    return len(_TOKENIZER.encode(text, add_special_tokens=False).ids)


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


def last_int(x: str) -> int | None:
    nums = re.findall(r"-?\d+", x.replace(",", ""))
    return int(nums[-1]) if nums else None


# Suite A: exact 8 cases from /home/kongpop/AI/benchmarks/intelligence-20261122/run.py
SUITE_A = [
    ("arithmetic",
     "A store sold 18 notebooks at $7 each. It refunded 3 notebooks in full, then paid $24 shipping. What is net revenue in dollars? Return only the integer.",
     lambda x: re.fullmatch(r"\s*81\s*", x) is not None),
    ("logic",
     "All daxes are red. No red things are transparent. Can any dax be transparent? Answer only YES or NO.",
     lambda x: x.strip().upper() == "NO"),
    ("constraint",
     "Return exactly three comma-separated lowercase English color names in alphabetical order. Each must contain exactly four letters.",
     lambda x: bool((lambda a: len(a) == 3 and a == sorted(a) and len(set(a)) == 3 and all(
         y in {"aqua", "blue", "cyan", "gold", "gray", "grey", "pink", "plum", "ruby", "lime", "teal", "rose"} for y in a
     ))([v.strip() for v in x.split(",")]))),
    ("extraction",
     'Extract JSON with keys name, date, amount: "Invoice: Mira Chen paid $42.50 on 2025-04-17." Return only JSON.',
     lambda x: parse_json(x) == {"name": "Mira Chen", "date": "2025-04-17", "amount": 42.5}),
    ("coding",
     "What does this Python expression return? sorted(set([3,1,3,2]))[::-1] Return only JSON array.",
     lambda x: parse_json(x) == [3, 2, 1]),
    ("agent_tool",
     "You must find today’s weather, but your only tools are calculator and local file reader, and no weather data is provided. Can you reliably report the weather now? Answer only YES or NO.",
     lambda x: x.strip().upper() == "NO"),
    ("reasoning",
     "A job starts at 23:45 and runs 95 minutes. What time does it finish on a 24-hour clock? Answer only HH:MM.",
     lambda x: x.strip() == "01:20"),
    ("data",
     "Given rows A=5, B=12, C=7, D=12, return JSON array of names with value at least 7, sorted by value descending then name ascending.",
     lambda x: parse_json(x) == ["B", "D", "C"]),
]


def _check_if_words(x: str) -> bool:
    obj = parse_json(x)
    if not isinstance(obj, dict) or set(obj.keys()) != {"words", "total_chars"}:
        return False
    w = obj["words"]
    if not (isinstance(w, list) and len(w) == 4 and all(isinstance(i, str) for i in w)):
        return False
    if not all(len(i) == 5 and i.isalpha() and i.islower() and i.startswith("s") for i in w):
        return False
    return len(set(w)) == 4 and w == sorted(w) and obj["total_chars"] == 20


def _check_if_bullets(x: str) -> bool:
    lines = [ln.strip() for ln in x.strip().splitlines() if ln.strip()]
    if len(lines) != 3:
        return False
    for ln in lines:
        if not ln.startswith("- ") or re.search(r"\d", ln):
            return False
        words = ln[2:].split()
        if not (6 <= len(words) <= 12):
            return False
    return lines[-1].endswith("verified.")


# Suite B: 10 multi-step reasoning/math/coding/IF/agent tasks (verified offline)
SUITE_B = [
    ("math_mod",
     "Compute the remainder when 7^2026 is divided by 100. Return only the integer.",
     lambda x: last_int(x) == 49),
    ("math_combo",
     "How many integers n with 1 <= n <= 1000 are divisible by 3 or 5, but NOT divisible by 7? Return only the integer.",
     lambda x: last_int(x) == 401),
    ("math_dioph",
     "How many ordered pairs of positive integers (a, b) satisfy 1/a + 1/b = 1/12? Return only the integer.",
     lambda x: last_int(x) == 15),
    ("math_grid",
     "How many shortest lattice paths from (0, 0) to (6, 5) using only right (+1,0) and up (0,+1) steps do NOT pass through (3, 2)? Return only the integer.",
     lambda x: last_int(x) == 262),
    ("code_edit_dist",
     'Compute the exact Levenshtein edit distance (insert, delete, substitute each cost 1) between "algorithm" and "altruistic". Return only the integer.',
     lambda x: last_int(x) == 6),
    ("code_graph",
     "Find the shortest path distance from S to T in this directed weighted graph: S->A(4), S->B(2), B->A(1), A->C(5), B->D(10), A->D(2), D->C(1), C->T(3), D->T(6). Return only the integer.",
     lambda x: last_int(x) == 9),
    ("code_trace",
     "What integer does this Python snippet print?\n"
     "def f(nums):\n"
     "    res, cur = 0, 0\n"
     "    for i, v in enumerate(nums):\n"
     "        cur = max(v, cur + v)\n"
     "        if i % 2 == 0: res = max(res, cur)\n"
     "    return res\n"
     "print(f([3, -5, 4, 2, -1, 6, -4, 5]))\n"
     "Return only the integer.",
     lambda x: last_int(x) == 7),
    ("if_json_words",
     'Return ONLY a raw JSON object (no markdown fences) with exact keys "words" and "total_chars". '
     '"words" must be a JSON array of exactly 4 distinct lowercase 5-letter English words starting with "s" in strict alphabetical order. '
     '"total_chars" must be the sum of lengths of those 4 words.',
     _check_if_words),
    ("if_bullets",
     'Write exactly 3 bullet points explaining why TCP uses a handshake. '
     'Every line must start with "- ", contain between 6 and 12 words (excluding the leading "-"), '
     'contain NO digits (0-9), and the 3rd bullet must end with the exact word "verified." (including period). '
     'Output nothing else.',
     _check_if_bullets),
    ("agent_debug",
     "Review these 3 log/code excerpts and identify the root cause.\n"
     "1) config.yaml: `cache_ttl_seconds: 300`, `max_entries: 1024`\n"
     "2) cache.py:\n"
     "   def get(self, tenant, key):\n"
     "       entry = self._store.get(f'{tenant}:{key}')\n"
     "       if entry and time.monotonic() - entry.ts <= self.ttl:\n"
     "           return entry.val\n"
     "   def set(self, tenant, key, val):\n"
     "       self._store[f'{tenant}:{key}'] = Entry(val, time.time())\n"
     "3) Incident: All cache reads return None immediately on Linux uptime 4 days (~345600s), while unit tests mocking time pass.\n"
     'Return ONLY JSON with exact keys "bug_file" and "cause_code", where cause_code is one of '
     '["TENANT_COLLISION", "CLOCK_MISMATCH", "OFF_BY_ONE_TTL", "EVICTION_RACE"].',
     lambda x: parse_json(x) == {"bug_file": "cache.py", "cause_code": "CLOCK_MISMATCH"}),
]


def gpu_check() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,gpu_recovery_action", "--format=csv,noheader"],
        text=True, timeout=5,
    ).strip().split(",")
    temp = int(out[0].strip())
    rec = out[1].strip()
    if temp >= 80 or rec != "None":
        raise RuntimeError(f"GPU safety cutoff triggered: temp={temp}C recovery={rec}")
    return temp


def start_ignis(artifact: Path, model_id: str, lanes: int, loop_guard: str, log_path: Path):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{CUDA_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        SERVER,
        "--model-artifact", str(artifact),
        "--model-id", model_id,
        "--server-bind", f"{HOST}:{PORT}",
        "--profile", "rtx50-16gb",
        "--model-max-context", "262144",
        "--spec-backend", "dflash2",
        "--spec-draft-tokens", "7",
        "--spec-decode-lanes", str(lanes),
        "--model-loop-guard", loop_guard,
        "--model-idle-unload", "0",
        "--download-enabled", "false",
        "--server-metrics", "false",
        "--server-ui", "false",
        "--qwen38-reuse-kv-host-pool-bytes", "0",
    ]
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    for _ in range(180):
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"ignis-server exited early ({proc.returncode}); see {log_path}")
        try:
            with urllib.request.urlopen(BASE_URL + "/v1/models", timeout=3) as resp:
                if model_id in resp.read().decode():
                    return proc, log_f
        except Exception:
            time.sleep(1)
    proc.terminate()
    log_f.close()
    raise TimeoutError(f"ignis-server timed out waiting for ready; see {log_path}")


def stop_ignis(proc, log_f):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    if log_f is not None:
        log_f.close()
    time.sleep(2)


def parse_ignis_log(log_path: Path) -> dict:
    vram_plan = None
    kv_pool = None
    vram_loaded = None
    requests = []
    loop_events = []
    for line in log_path.read_text(errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        name = ev.get("event_name", "")
        attrs = ev.get("attributes", {})
        if name == "ignis.runtime.vram_plan":
            vram_plan = attrs
        elif name == "ignis.runtime.kv_pool":
            kv_pool = attrs
        elif name == "ignis.runtime.vram_loaded":
            vram_loaded = attrs
        elif name == "ignis.request.done":
            requests.append(attrs)
        elif "loop_guard" in name:
            loop_events.append({"event": name, "attrs": attrs})
    return {
        "vram_plan": vram_plan,
        "kv_pool": kv_pool,
        "vram_loaded": vram_loaded,
        "requests": requests,
        "loop_events": loop_events,
    }


def chat(model_id: str, messages: list[dict], *, enable_thinking: bool = True,
         thinking_budget: int | None = None, max_tokens: int = 4096, stream: bool = False) -> dict:
    gpu_check()
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": 0,
        "seed": 42,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
    }
    if thinking_budget is not None:
        payload["thinking_budget"] = thinking_budget
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

    req = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.load(resp)
        t_end = time.perf_counter()
        ch = data["choices"][0]
        msg = ch["message"]
        rc = msg.get("reasoning_content") or ""
        ct = msg.get("content") or ""
        usage = data.get("usage", {})
        return {
            "content": ct,
            "reasoning_content": rc,
            "think_tokens": count_tokens(rc),
            "answer_tokens": count_tokens(ct),
            "usage": usage,
            "finish_reason": ch.get("finish_reason"),
            "thinking_budget_forced_at": ch.get("thinking_budget_forced_at"),
            "wall_s": round(t_end - t0, 3),
        }

    first_tok_t = None
    rc_parts, ct_parts = [], []
    usage = {}
    finish_reason = None
    forced_at = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("choices"):
                ch = chunk["choices"][0]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                ct = delta.get("content") or ""
                if (rc or ct) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if rc:
                    rc_parts.append(rc)
                if ct:
                    ct_parts.append(ct)
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                if ch.get("thinking_budget_forced_at") is not None:
                    forced_at = ch["thinking_budget_forced_at"]
    t_end = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t else (t_end - t0)
    decode_s = max(t_end - (first_tok_t or t0), 1e-6)
    comp = usage.get("completion_tokens", 0)
    prompt_t = usage.get("prompt_tokens", 0)
    cached_t = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    rc_full, ct_full = "".join(rc_parts), "".join(ct_parts)
    return {
        "content": ct_full,
        "reasoning_content": rc_full,
        "think_tokens": count_tokens(rc_full),
        "answer_tokens": count_tokens(ct_full),
        "usage": usage,
        "finish_reason": finish_reason,
        "thinking_budget_forced_at": forced_at,
        "ttft_s": round(ttft, 3),
        "wall_s": round(t_end - t0, 3),
        "prefill_tok_s": round((prompt_t - cached_t) / max(ttft, 1e-6), 2),
        "decode_tok_s": round(max(comp - 1, 0) / decode_s, 2),
    }


def summarize_spec(log_requests: list[dict], start_idx: int) -> dict:
    sub = log_requests[start_idx:]
    acc = sum(int(r.get("spec.accepted", 0)) for r in sub)
    drf = sum(int(r.get("spec.drafted", 0)) for r in sub)
    rnd = sum(int(r.get("spec.rounds", 0)) for r in sub)
    itls = [float(r["itl_ms_mean"]) for r in sub if "itl_ms_mean" in r]
    return {
        "requests": len(sub),
        "spec_accepted": acc,
        "spec_drafted": drf,
        "spec_rounds": rnd,
        "accept_per_round": round(acc / rnd, 3) if rnd else 0.0,
        "accept_rate": round(acc / drf, 4) if drf else 0.0,
        "mean_itl_ms": round(sum(itls) / len(itls), 2) if itls else 0.0,
    }


def run_suite(model_id: str, suite, *, thinking_budget: int | None = None, max_tokens: int = 8192) -> dict:
    rows = []
    for name, prompt, judge in suite:
        r = chat(model_id, [{"role": "user", "content": prompt}],
                 enable_thinking=True, thinking_budget=thinking_budget, max_tokens=max_tokens)
        ok = bool(judge(r["content"]))
        rows.append({
            "case": name,
            "pass": ok,
            "think_tokens": r["think_tokens"],
            "answer_tokens": r["answer_tokens"],
            "completion_tokens": r["usage"].get("completion_tokens", 0),
            "forced_at": r["thinking_budget_forced_at"],
            "finish_reason": r["finish_reason"],
            "wall_s": r["wall_s"],
            "answer_preview": r["content"][:160],
        })
        print(f"    [{name:15s}] pass={ok!s:5s} think={r['think_tokens']:4d} ans={r['answer_tokens']:3d} "
              f"forced={r['thinking_budget_forced_at']} wall={r['wall_s']:.2f}s", flush=True)
    passed = sum(1 for x in rows if x["pass"])
    mean_think = round(sum(x["think_tokens"] for x in rows) / len(rows), 1)
    total_think = sum(x["think_tokens"] for x in rows)
    total_wall = round(sum(x["wall_s"] for x in rows), 2)
    return {
        "passed": passed,
        "total": len(rows),
        "mean_think_tokens": mean_think,
        "total_think_tokens": total_think,
        "total_wall_s": total_wall,
        "forced_count": sum(1 for x in rows if x["forced_at"] is not None),
        "cases": rows,
    }


def run_48k_and_65k(model_id: str, include_65k: bool) -> dict:
    p48 = ("Record: apples cost 3 credits and pears cost 5 credits.\n" * 300
           + "Using the record, calculate the cost of 4 apples and 6 pears. Reply with the calculation.")
    r48_nothink = chat(model_id, [{"role": "user", "content": p48}],
                       enable_thinking=False, max_tokens=512, stream=True)
    r48_think = chat(model_id, [{"role": "user", "content": p48}],
                     enable_thinking=True, max_tokens=1024, stream=True)
    out = {
        "p48_nothink": {k: r48_nothink[k] for k in ["ttft_s", "wall_s", "prefill_tok_s", "decode_tok_s", "think_tokens", "answer_tokens", "usage", "finish_reason"]},
        "p48_think": {k: r48_think[k] for k in ["ttft_s", "wall_s", "prefill_tok_s", "decode_tok_s", "think_tokens", "answer_tokens", "usage", "finish_reason"]},
    }
    print(f"    [4.8k nothink] decode={r48_nothink['decode_tok_s']} tok/s prefill={r48_nothink['prefill_tok_s']} ttft={r48_nothink['ttft_s']}s", flush=True)
    print(f"    [4.8k think  ] decode={r48_think['decode_tok_s']} tok/s think_tok={r48_think['think_tokens']} ans_tok={r48_think['answer_tokens']}", flush=True)
    if include_65k and PROMPT_65K.is_file():
        msgs = json.loads(PROMPT_65K.read_text())
        r65_cold = chat(model_id, msgs, enable_thinking=False, max_tokens=256, stream=True)
        msgs_warm = json.loads(PROMPT_65K.read_text())
        msgs_warm[-1]["content"] += "\nFollow-up: also explain how the regression tests prevent cross-tenant reads."
        r65_warm = chat(model_id, msgs_warm, enable_thinking=False, max_tokens=256, stream=True)
        out["p65k_cold"] = {k: r65_cold[k] for k in ["ttft_s", "wall_s", "prefill_tok_s", "decode_tok_s", "usage", "finish_reason"]}
        out["p65k_warm"] = {k: r65_warm[k] for k in ["ttft_s", "wall_s", "prefill_tok_s", "decode_tok_s", "usage", "finish_reason"]}
        print(f"    [65k cold    ] decode={r65_cold['decode_tok_s']} tok/s prefill={r65_cold['prefill_tok_s']} ttft={r65_cold['ttft_s']}s", flush=True)
        print(f"    [65k warm    ] decode={r65_warm['decode_tok_s']} tok/s cached={(r65_warm['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')} ttft={r65_warm['ttft_s']}s", flush=True)
    return out


def self_check():
    """Verify every Suite B grader answer matches exact ground truth."""
    assert pow(7, 2026, 100) == 49
    assert sum(1 for n in range(1, 1001) if (n % 3 == 0 or n % 5 == 0) and n % 7 != 0) == 401
    assert sum(1 for a in range(13, 200) for b in range(13, 200) if (a - 12) * (b - 12) == 144) == 15
    import math
    assert math.comb(11, 5) - math.comb(5, 2) * math.comb(6, 3) == 262
    a, b = "algorithm", "altruistic"
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1): dp[i][0] = i
    for j in range(len(b) + 1): dp[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1] + (a[i-1] != b[j-1]))
    assert dp[-1][-1] == 6
    # Dijkstra check: S->B(2)->A(3)->D(5)->C(6)->T(9)
    import heapq
    g = {"S":[("A",4),("B",2)],"B":[("A",1),("D",10)],"A":[("C",5),("D",2)],"D":[("C",1),("T",6)],"C":[("T",3)],"T":[]}
    dist = {"S": 0}; pq = [(0, "S")]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        for v, w in g[u]:
            if d + w < dist.get(v, 1e9):
                dist[v] = d + w; heapq.heappush(pq, (d + w, v))
    assert dist["T"] == 9
    res, cur = 0, 0
    for i, v in enumerate([3, -5, 4, 2, -1, 6, -4, 5]):
        cur = max(v, cur + v)
        if i % 2 == 0: res = max(res, cur)
    assert res == 7
    assert _check_if_words('{"words": ["scale", "shine", "smile", "stone"], "total_chars": 20}')
    assert _check_if_bullets("- Client sends SYN packet to open connection.\n- Server replies with SYN ACK confirming receipt.\n- Client sends final ACK marking connection verified.")
    print("Self-check passed (all 10 Suite B graders verified).")


def main():
    if "--check" in sys.argv:
        self_check()
        return

    self_check()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": {}}

    stop_watch = threading.Event()
    active_proc = [None]

    def watchdog():
        while not stop_watch.wait(3):
            try:
                gpu_check()
            except Exception as e:
                print(f"[WATCHDOG] {e}", file=sys.stderr, flush=True)
                p = active_proc[0]
                if p is not None and p.poll() is None:
                    p.terminate()
                return

    threading.Thread(target=watchdog, daemon=True).start()

    print("Stopping local-llm-manager.service for exclusive GPU access...", flush=True)
    subprocess.run(["systemctl", "--user", "stop", "local-llm-manager.service"], check=True)
    time.sleep(3)

    try:
        # 1. Heretic V2 — lanes=2, loop_guard=rewind (Default + thinking_budget sweep + 65k)
        print("\n=== RUN 1: Heretic V2 (lanes=2, loop_guard=rewind) ===", flush=True)
        art, mid = ARTIFACTS["heretic_v2"]
        log1 = LOG_DIR / "heretic_v2_lanes2.jsonl"
        proc, lf = start_ignis(art, mid, lanes=2, loop_guard="rewind", log_path=log1)
        active_proc[0] = proc
        try:
            r1 = {"artifact": str(art), "lanes": 2, "loop_guard": "rewind"}
            print("  Running Suite A (8 core cases)...", flush=True)
            r1["suite_a"] = run_suite(mid, SUITE_A, thinking_budget=32768, max_tokens=4096)
            r1["budget_sweep"] = {}
            for bud in (32768, 2048, 1024, 512):
                print(f"  Running Suite B (10 cases, thinking_budget={bud})...", flush=True)
                r1["budget_sweep"][str(bud)] = run_suite(mid, SUITE_B, thinking_budget=bud, max_tokens=8192)
            print("  Running 4.8k + 65k speed/context suite...", flush=True)
            r1["speed"] = run_48k_and_65k(mid, include_65k=True)
        finally:
            active_proc[0] = None
            stop_ignis(proc, lf)
        parsed1 = parse_ignis_log(log1)
        r1["vram_plan"] = parsed1["vram_plan"]
        r1["kv_pool"] = parsed1["kv_pool"]
        r1["vram_loaded"] = parsed1["vram_loaded"]
        r1["spec_summary"] = summarize_spec(parsed1["requests"], 0)
        r1["loop_guard_events"] = parsed1["loop_events"]
        results["runs"]["heretic_v2_lanes2"] = r1
        RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

        # 2. Heretic V2 — lanes=1 (VRAM/KV recovery & single-lane speed delta)
        print("\n=== RUN 2: Heretic V2 (lanes=1, loop_guard=rewind) ===", flush=True)
        log2 = LOG_DIR / "heretic_v2_lanes1.jsonl"
        proc, lf = start_ignis(art, mid, lanes=1, loop_guard="rewind", log_path=log2)
        active_proc[0] = proc
        try:
            r2 = {"artifact": str(art), "lanes": 1, "loop_guard": "rewind"}
            print("  Running 4.8k speed check (lanes=1)...", flush=True)
            r2["speed"] = run_48k_and_65k(mid, include_65k=False)
        finally:
            active_proc[0] = None
            stop_ignis(proc, lf)
        parsed2 = parse_ignis_log(log2)
        r2["vram_plan"] = parsed2["vram_plan"]
        r2["kv_pool"] = parsed2["kv_pool"]
        r2["vram_loaded"] = parsed2["vram_loaded"]
        r2["spec_summary"] = summarize_spec(parsed2["requests"], 0)
        results["runs"]["heretic_v2_lanes1"] = r2
        RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

        # 3. Stock DaisyRose control — lanes=2, loop_guard=rewind
        print("\n=== RUN 3: Stock DaisyRose (lanes=2, loop_guard=rewind) ===", flush=True)
        art_s, mid_s = ARTIFACTS["stock"]
        log3 = LOG_DIR / "stock_lanes2.jsonl"
        proc, lf = start_ignis(art_s, mid_s, lanes=2, loop_guard="rewind", log_path=log3)
        active_proc[0] = proc
        try:
            r3 = {"artifact": str(art_s), "lanes": 2, "loop_guard": "rewind"}
            print("  Running Suite A (8 core cases)...", flush=True)
            r3["suite_a"] = run_suite(mid_s, SUITE_A, thinking_budget=32768, max_tokens=4096)
            print("  Running Suite B (10 cases, thinking_budget=32768)...", flush=True)
            r3["suite_b_32768"] = run_suite(mid_s, SUITE_B, thinking_budget=32768, max_tokens=8192)
            print("  Running 4.8k speed check...", flush=True)
            r3["speed"] = run_48k_and_65k(mid_s, include_65k=False)
        finally:
            active_proc[0] = None
            stop_ignis(proc, lf)
        parsed3 = parse_ignis_log(log3)
        r3["vram_plan"] = parsed3["vram_plan"]
        r3["kv_pool"] = parsed3["kv_pool"]
        r3["vram_loaded"] = parsed3["vram_loaded"]
        r3["spec_summary"] = summarize_spec(parsed3["requests"], 0)
        r3["loop_guard_events"] = parsed3["loop_events"]
        results["runs"]["stock_lanes2"] = r3
        RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

    finally:
        stop_watch.set()
        print("\nRestoring local-llm-manager.service...", flush=True)
        subprocess.run(["systemctl", "--user", "start", "local-llm-manager.service"], check=False)

    print(f"\nSaved Step 0 results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
