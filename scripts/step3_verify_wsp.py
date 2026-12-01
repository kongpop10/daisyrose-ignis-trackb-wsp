#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Step 3 verification: bit-identical off, zero-gate CUDA-graph/VRAM/ITL check,
and live A/B evaluation of Track B BF16 WSP adapters vs norm-matched random controls.

Run via shell trap wrapper that stops/restarts local-llm-manager.service outside Python.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/kongpop/AI/alr-dr")
import step0_baseline as s0

ROOT = Path("/home/kongpop/AI/alr-dr")
LOG_DIR = ROOT / "step3_logs"
OUT_PATH = ROOT / "step3_results.json"
WSP_DIR = ROOT / "wsp_artifacts"

NEW_SERVER = Path("/home/kongpop/AI/work/ignis-dspine/target/x86_64-unknown-linux-gnu/release/ignis-server")
if not NEW_SERVER.is_file():
    NEW_SERVER = Path("/home/kongpop/AI/work/ignis-dspine/target/release/ignis-server")

ARTIFACT, MODEL_ID = s0.ARTIFACTS["heretic_v2"]
CUDA_LIB = s0.CUDA_LIB


def start_server(log_path: Path, wsp_adapter: str | None = None,
                 wsp_scale: str = "1.0", wsp_gates: str = "1,1,1,1"):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{CUDA_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    if wsp_adapter:
        env["IGNIS_WSP_ADAPTER"] = wsp_adapter
        env["IGNIS_WSP_SCALE"] = wsp_scale
        env["IGNIS_WSP_GATES"] = wsp_gates
    else:
        env.pop("IGNIS_WSP_ADAPTER", None)
        env.pop("IGNIS_WSP_SCALE", None)
        env.pop("IGNIS_WSP_GATES", None)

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


def parse_extra(log_path: Path) -> dict:
    base = s0.parse_ignis_log(log_path)
    wsp_lines = []
    graph_ev = None
    for line in log_path.read_text(errors="replace").splitlines():
        if "[ignis-wsp]" in line:
            wsp_lines.append(line.strip())
        else:
            try:
                ev = json.loads(line)
                if ev.get("event_name") == "ignis.runtime.decode_graph_capture":
                    graph_ev = ev.get("attributes")
            except Exception:
                pass
    base["wsp_lines"] = wsp_lines
    base["decode_graph"] = graph_ev
    return base


def run_config(name: str, wsp_adapter: str | None, wsp_scale: str, wsp_gates: str,
               run_suite_b: bool = True) -> dict:
    print(f"\n=== STEP 3 CONFIG: {name} ===", flush=True)
    log_path = LOG_DIR / f"{name}.jsonl"
    proc, lf = start_server(log_path, wsp_adapter, wsp_scale, wsp_gates)
    try:
        out = {"adapter": wsp_adapter, "scale": wsp_scale, "gates": wsp_gates}
        out["suite_a"] = s0.run_suite(MODEL_ID, s0.SUITE_A, thinking_budget=32768, max_tokens=4096)
        if run_suite_b:
            out["suite_b"] = s0.run_suite(MODEL_ID, s0.SUITE_B, thinking_budget=32768, max_tokens=8192)
        out["speed"] = s0.run_48k_and_65k(MODEL_ID, include_65k=False)
    finally:
        s0.stop_ignis(proc, lf)

    parsed = parse_extra(log_path)
    out["vram_plan"] = parsed["vram_plan"]
    out["kv_pool"] = parsed["kv_pool"]
    out["vram_loaded"] = parsed["vram_loaded"]
    out["decode_graph"] = parsed["decode_graph"]
    out["wsp_lines"] = parsed["wsp_lines"]
    out["spec_summary"] = s0.summarize_spec(parsed["requests"], 0)
    out["loop_guard_events"] = len(parsed["loop_events"])
    # Last 2 requests are 4.8k nothink and 4.8k think
    reqs = parsed["requests"]
    if len(reqs) >= 2:
        r_nt, r_th = reqs[-2], reqs[-1]
        out["p48_nothink_itl_ms"] = round(float(r_nt.get("itl_ms_mean", 0)), 3)
        out["p48_nothink_acc_rnd"] = round(int(r_nt.get("spec.accepted", 0)) / max(int(r_nt.get("spec.rounds", 1)), 1), 3)
        out["p48_think_itl_ms"] = round(float(r_th.get("itl_ms_mean", 0)), 3)
        out["p48_think_acc_rnd"] = round(int(r_th.get("spec.accepted", 0)) / max(int(r_th.get("spec.rounds", 1)), 1), 3)
    print(f"  [SUMMARY {name}] A={out['suite_a']['passed']}/8 (think={out['suite_a']['total_think_tokens']}) "
          + (f"B={out['suite_b']['passed']}/10 (think={out['suite_b']['total_think_tokens']}, wall={out['suite_b']['total_wall_s']}s) " if run_suite_b else "")
          + f"| 4.8k={out['speed']['p48_nothink']['decode_tok_s']} tok/s (itl={out.get('p48_nothink_itl_ms')}ms, acc={out.get('p48_nothink_acc_rnd')}) "
          + f"| graph={out['decode_graph']} | kv={out['kv_pool']['token_capacity']} | wsp={out['wsp_lines']}", flush=True)
    return out


def main():
    assert NEW_SERVER.is_file(), f"Missing built binary: {NEW_SERVER}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "server": str(NEW_SERVER), "configs": {}}

    configs = [
        # 1. Bit-identical off check (no adapter loaded)
        ("off", None, "1.0", "1,1,1,1", False),
        # 2. Zero-gate check (2.52 MB adapter loaded, CUDA-graph captured, gates=0,0,0,0 -> bit-identical + <1% ITL!)
        ("v24_zero_gate", str(WSP_DIR / "wsp_v24_orth.iwsp"), "1.0", "0,0,0,0", False),
        # 3. WSP v1 (9 even mid layers, rank 1, 0.5% rel norm, ARA-orthogonalized)
        ("wsp_v1_orth_1.0", str(WSP_DIR / "wsp_v1_orth.iwsp"), "1.0", "1,1,1,1", True),
        # 4. Norm-matched random control v1
        ("rand_v1_1.0", str(WSP_DIR / "rand_v1.iwsp"), "1.0", "1,1,1,1", True),
        # 5. WSP v2.4 (14 mid+late layers, rank 4, Phase-1 gates=1,1,1,0, 0.5% rel norm)
        ("wsp_v24_orth_p1", str(WSP_DIR / "wsp_v24_orth.iwsp"), "1.0", "1,1,1,0", True),
        # 6. WSP v2.4 mid-only (9 even mid layers, Phase-1 gates=1,1,1,0)
        ("wsp_v24_mid_p1", str(WSP_DIR / "wsp_v24_mid_orth.iwsp"), "1.0", "1,1,1,0", True),
        # 7. Norm-matched random control v2.4 (14 layers, gates=1,1,1,0)
        ("rand_v24_p1", str(WSP_DIR / "rand_v24.iwsp"), "1.0", "1,1,1,0", True),
    ]

    for name, adap, sc, gates, do_b in configs:
        results["configs"][name] = run_config(name, adap, sc, gates, run_suite_b=do_b)
        OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")

    # Verify bit-identical off vs Step 0 baseline AND off vs v24_zero_gate
    step0 = json.loads((ROOT / "step0_results.json").read_text())["runs"]["heretic_v2_lanes2"]
    c_off = results["configs"]["off"]
    c_zg = results["configs"]["v24_zero_gate"]
    off_match_s0 = [c["answer_preview"] for c in c_off["suite_a"]["cases"]] == [c["answer_preview"] for c in step0["suite_a"]["cases"]]
    off_think_s0 = [c["think_tokens"] for c in c_off["suite_a"]["cases"]] == [c["think_tokens"] for c in step0["suite_a"]["cases"]]
    zg_match_off = [c["answer_preview"] for c in c_zg["suite_a"]["cases"]] == [c["answer_preview"] for c in c_off["suite_a"]["cases"]]
    zg_think_off = [c["think_tokens"] for c in c_zg["suite_a"]["cases"]] == [c["think_tokens"] for c in c_off["suite_a"]["cases"]]
    itl_off = c_off.get("p48_nothink_itl_ms", 0.0)
    itl_zg = c_zg.get("p48_nothink_itl_ms", 0.0)
    itl_pct = round(100.0 * (itl_zg - itl_off) / max(itl_off, 1e-6), 2)

    results["verification"] = {
        "off_matches_step0_answers": off_match_s0,
        "off_matches_step0_think_tokens": off_think_s0,
        "zero_gate_matches_off_answers": zg_match_off,
        "zero_gate_matches_off_think_tokens": zg_think_off,
        "zero_gate_itl_delta_pct": itl_pct,
        "cuda_graph_ready": (c_zg.get("decode_graph") or {}).get("ready"),
        "vram_allocated_bytes": (c_zg.get("vram_loaded") or {}).get("allocated_at_load_bytes"),
        "kv_pool_tokens": (c_zg.get("kv_pool") or {}).get("token_capacity"),
    }
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== STEP 3 VERIFICATION ===", flush=True)
    print(json.dumps(results["verification"], indent=2), flush=True)


if __name__ == "__main__":
    main()
