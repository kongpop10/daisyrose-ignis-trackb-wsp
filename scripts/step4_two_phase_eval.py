#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Step 4: Evaluate sign-fixed ReLU WSP v2.4 + dynamic </think> Two-Phase gating on Ignis.

Includes adaptive TB3 eGPU thermal pacing (pauses if GPU >= 66C until <= 58C; hard abort
at >= 72C or any gpu_recovery_action != None) and 20s cooldown between configs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/kongpop/AI/alr-dr")
import step0_baseline as s0

ROOT = Path("/home/kongpop/AI/alr-dr")
LOG_DIR = ROOT / "step4_logs"
OUT_PATH = ROOT / "step4_results.json"
WSP_DIR = ROOT / "wsp_artifacts"
NEW_SERVER = Path("/home/kongpop/AI/work/ignis-dspine/target/x86_64-unknown-linux-gnu/release/ignis-server")
ARTIFACT, MODEL_ID = s0.ARTIFACTS["heretic_v2"]


def gpu_temp_and_pace(soft_hi: int = 66, soft_lo: int = 58, hard_max: int = 72) -> int:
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
        for _ in range(45):
            time.sleep(2)
            t, rec = read()
            if rec != "None" or t >= hard_max:
                raise RuntimeError(f"eGPU safety cutoff during cooldown: temp={t}C rec={rec}")
            if t <= soft_lo:
                break
        print(f"    [thermal-pace] resumed at {t}C", flush=True)
    return t


# Monkey-patch step0_baseline's gpu_check so every request uses our stricter 66C/72C eGPU pacing!
s0.gpu_check = gpu_temp_and_pace


def start_server(log_path: Path, adapter: str, scale: str, relu: str, two_phase: str,
                 p1_gates: str, p2_gates: str):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{s0.CUDA_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    env["IGNIS_WSP_ADAPTER"] = adapter
    env["IGNIS_WSP_SCALE"] = scale
    env["IGNIS_WSP_RELU"] = relu
    env["IGNIS_WSP_TWO_PHASE"] = two_phase
    env["IGNIS_WSP_GATES"] = p1_gates
    env["IGNIS_WSP_PHASE2_GATES"] = p2_gates
    env["IGNIS_WSP_LOG"] = "0"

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


def run_config(name: str, adapter: str, scale: str, relu: str, two_phase: str,
               p1_gates: str, p2_gates: str) -> dict:
    t_now = gpu_temp_and_pace()
    print(f"\n=== STEP 4 CONFIG: {name} (GPU {t_now}C) ===", flush=True)
    log_path = LOG_DIR / f"{name}.jsonl"
    proc, lf = start_server(log_path, adapter, scale, relu, two_phase, p1_gates, p2_gates)
    try:
        out = {
            "adapter": adapter, "scale": scale, "relu": relu,
            "two_phase": two_phase, "p1_gates": p1_gates, "p2_gates": p2_gates,
        }
        out["suite_a"] = s0.run_suite(MODEL_ID, s0.SUITE_A, thinking_budget=32768, max_tokens=4096)
        out["suite_b"] = s0.run_suite(MODEL_ID, s0.SUITE_B, thinking_budget=32768, max_tokens=8192)
        out["speed"] = s0.run_48k_and_65k(MODEL_ID, include_65k=False)
    finally:
        s0.stop_ignis(proc, lf)

    parsed = s0.parse_ignis_log(log_path)
    wsp_lines = [ln.strip() for ln in log_path.read_text(errors="replace").splitlines() if "[ignis-wsp]" in ln]
    reqs = parsed["requests"]
    out["vram_loaded"] = parsed["vram_loaded"]
    out["kv_pool"] = parsed["kv_pool"]
    out["spec_summary"] = s0.summarize_spec(reqs, 0)
    out["loop_guard_events"] = len(parsed["loop_events"])
    out["wsp_lines"] = wsp_lines
    if len(reqs) >= 2:
        r_nt, r_th = reqs[-2], reqs[-1]
        out["p48_nothink_itl_ms"] = round(float(r_nt.get("itl_ms_mean", 0)), 3)
        out["p48_nothink_acc_rnd"] = round(int(r_nt.get("spec.accepted", 0)) / max(int(r_nt.get("spec.rounds", 1)), 1), 3)
        out["p48_think_itl_ms"] = round(float(r_th.get("itl_ms_mean", 0)), 3)
        out["p48_think_acc_rnd"] = round(int(r_th.get("spec.accepted", 0)) / max(int(r_th.get("spec.rounds", 1)), 1), 3)
    print(f"  [SUMMARY {name}] A={out['suite_a']['passed']}/8 (think={out['suite_a']['total_think_tokens']}) "
          f"B={out['suite_b']['passed']}/10 (think={out['suite_b']['total_think_tokens']}, wall={out['suite_b']['total_wall_s']}s) "
          f"| 4.8k={out['speed']['p48_nothink']['decode_tok_s']} tok/s (acc={out.get('p48_nothink_acc_rnd')}) "
          f"| 4.8k_th={out['speed']['p48_think']['think_tokens']} (acc={out.get('p48_think_acc_rnd')}) "
          f"| switches={len(wsp_lines)-1}", flush=True)
    return out


def main():
    assert NEW_SERVER.is_file(), f"Missing {NEW_SERVER}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "server": str(NEW_SERVER), "configs": {}}

    configs = [
        # 1. WSP v1 + Two-Phase boundary (zeroed at </think> -> preserves 100% stock answers & nothink DFlash2!)
        ("v1_two_phase", str(WSP_DIR / "wsp_v1_orth.iwsp"), "1.0", "0", "1", "1,0,0,0", "0,0,0,0"),
        # 2. Sign-fixed hybrid WSP v2.4 (9 mid layers, ReLU receptors, zeroed at </think>)
        ("v24_fixed_mid_2p", str(WSP_DIR / "wsp_v24_fixed_mid.iwsp"), "1.0", "1", "1", "1,1,1,0", "0,0,0,0"),
        # 3. Same + Phase-2 answer subspace enabled after </think>
        ("v24_fixed_mid_2p_p2on", str(WSP_DIR / "wsp_v24_fixed_mid.iwsp"), "1.0", "1", "1", "1,1,1,0", "0,0,0,1"),
        # 4. Sign-fixed hybrid WSP v2.4 (14 mid+late tapered 0.4x on L51-63, ReLU, zeroed at </think>)
        ("v24_fixed_taper_2p", str(WSP_DIR / "wsp_v24_fixed_taper.iwsp"), "1.0", "1", "1", "1,1,1,0", "0,0,0,0"),
        # 5. Gentle 1.5x scale on mid-layer two-phase hybrid
        ("v24_fixed_mid_2p_1.5x", str(WSP_DIR / "wsp_v24_fixed_mid.iwsp"), "1.5", "1", "1", "1,1,1,0", "0,0,0,0"),
    ]

    for idx, (name, adap, sc, relu, tp, p1, p2) in enumerate(configs):
        if idx > 0:
            print("  [cooldown] 20s TB3 eGPU rest...", flush=True)
            time.sleep(20)
        results["configs"][name] = run_config(name, adap, sc, relu, tp, p1, p2)
        OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== STEP 4 COMPLETE ===", flush=True)
    for name, c in results["configs"].items():
        sa, sb = c["suite_a"], c["suite_b"]
        print(f"  {name:24s} | A={sa['passed']}/8 th={sa['total_think_tokens']:4d} | "
              f"B={sb['passed']}/10 th={sb['total_think_tokens']:5d} wall={sb['total_wall_s']:6.1f}s | "
              f"4.8k={c['speed']['p48_nothink']['decode_tok_s']:6.2f} acc={c.get('p48_nothink_acc_rnd')} | "
              f"th_acc={c.get('p48_think_acc_rnd')}", flush=True)


if __name__ == "__main__":
    main()
