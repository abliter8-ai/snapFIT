#!/usr/bin/env python3
"""snapFIT offline hardware-keyed autotuner and profile manager.

Generates, prints, or resets read-only JSON environment profiles keyed by CPU
model/ISA, RAM capacity, NPU availability, OS/kernel, and binary/compiler
fingerprint. Zero external dependencies.
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional


DEFAULT_PROFILE_PATH = Path(
    os.environ.get("SNAPFIT_AUTOTUNE_FILE", str(Path.home() / ".config" / "snapfit" / "autotune.json"))
)


def _read_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _run_short(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def collect_fingerprint(bin_dir: Optional[str] = None) -> Dict[str, Any]:
    cpuinfo = _read_text("/proc/cpuinfo")
    flags_line = ""
    model_line = ""
    cores = 0
    for line in cpuinfo.splitlines():
        if line.startswith("processor"):
            cores += 1
        elif line.startswith("Features") or line.startswith("flags"):
            if not flags_line:
                flags_line = line.split(":", 1)[-1].strip()
        elif line.startswith("model name") or line.startswith("Hardware"):
            if not model_line:
                model_line = line.split(":", 1)[-1].strip()

    if cores == 0:
        cores = os.cpu_count() or 1
    flags = set(flags_line.split())
    has_i8mm = "i8mm" in flags
    has_dotprod = ("asimddp" in flags) or ("dotprod" in flags)

    meminfo = _read_text("/proc/meminfo")
    mem_total_kb = 0
    mem_avail_kb = 0
    for line in meminfo.splitlines():
        m = re.match(r"^(MemTotal|MemAvailable):\s+(\d+)\s+kB", line)
        if m:
            if m.group(1) == "MemTotal":
                mem_total_kb = int(m.group(2))
            else:
                mem_avail_kb = int(m.group(2))

    mem_total_gib = round(mem_total_kb / (1024 * 1024), 1)
    mem_avail_gib = round(mem_avail_kb / (1024 * 1024), 1)
    ram_bucket_gib = int(round(mem_total_gib / 8.0) * 8) if mem_total_gib > 0 else 0

    cdsp_devs = sorted(glob.glob("/dev/fastrpc-cdsp*") + glob.glob("/dev/adsprpc*"))
    engine_ver = "unknown"
    npud_present = False
    if bin_dir:
        srv = Path(bin_dir) / "llama-server"
        npud = Path(bin_dir) / "npud"
        npud_present = npud.is_file()
        if srv.is_file():
            st = srv.stat()
            out = _run_short([str(srv), "--version"])
            engine_ver = (out.splitlines()[0][:80] if out else "present") + f"@{st.st_size}"

    compiler_ver = _run_short(["gcc", "--version"]).splitlines()
    compiler_str = compiler_ver[0][:80] if compiler_ver else "unknown"

    fp = {
        "arch": platform.machine(),
        "os": platform.system(),
        "kernel": platform.release(),
        "cpu_model": model_line or platform.processor() or platform.machine(),
        "cpu_cores": cores,
        "isa_i8mm": has_i8mm,
        "isa_dotprod": has_dotprod,
        "ram_total_gib": mem_total_gib,
        "ram_avail_gib": mem_avail_gib,
        "ram_bucket_gib": ram_bucket_gib,
        "npu_devices": len(cdsp_devs),
        "npud_present": npud_present,
        "compiler": compiler_str,
        "engine_version": engine_ver,
    }
    key_material = json.dumps(
        {
            k: fp[k]
            for k in ("arch", "kernel", "cpu_model", "cpu_cores", "isa_i8mm", "isa_dotprod", "ram_bucket_gib", "npu_devices", "compiler", "engine_version")
        },
        sort_keys=True,
    )
    fp["fingerprint_id"] = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:16]
    return fp


def safe_defaults() -> Dict[str, str]:
    return {
        "SNAPFIT_NPU_PROCS": "0",
        "SNAPFIT_NPU_ZC": "0",
        "SNAPFIT_NPU_ASYNC": "0",
        "SNAPFIT_NPU_EXPS": "0",
        "SNAPFIT_PLAN_CACHE": "0",
        "SNAPFIT_SPEC_GUARD": "1",
    }


def build_recommendations(fp: Dict[str, Any], model_hint: Optional[str] = None) -> Dict[str, Any]:
    use_npu = fp["npu_devices"] > 0 and fp["npud_present"]
    npu_procs = 4 if (use_npu and fp["ram_bucket_gib"] >= 24) else (2 if use_npu else 0)
    io_mb = 256 if (use_npu and fp["ram_bucket_gib"] >= 24) else 128

    base_env = {
        "SNAPFIT_NPU_PROCS": str(npu_procs),
        "SNAPFIT_NPU_IO_MB": str(io_mb),
        "SNAPFIT_NPU_ZC": "0",
        "SNAPFIT_NPU_ASYNC": "1" if use_npu else "0",
        "SNAPFIT_NPU_ASYNC_EARLY": "1",
        "SNAPFIT_NPU_REC_SPLIT": "256",
        "SNAPFIT_PLAN_CACHE": "1",
        "SNAPFIT_SPEC_GUARD": "1",
        "SNAPFIT_SPEC_CTL": "1",
        "SNAPFIT_NPU_EXPS": "0",
    }

    buckets = {
        "dense_prefill": {
            **base_env,
            "SNAPFIT_NPU_MIN_M": "16",
            "SNAPFIT_NPU_EXPS": "0",
        },
        "moe_prefill": {
            **base_env,
            "SNAPFIT_NPU_MIN_M": "16",
            "SNAPFIT_NPU_EXPS_SKIP_DOWN": "1",
            "SNAPFIT_NPU_EXPS_MIN_TOK": "256",
            "SNAPFIT_NPU_EXPS_MAX_K": "24",
            "note": "Enable SNAPFIT_NPU_HOT_EXPERTS only after profiling TSV confirms prefill gain for the target model.",
        },
        "decode_short": {
            **base_env,
            "SNAPFIT_SPEC_GUARD": "1",
            "SNAPFIT_SPEC_CTL": "1",
        },
        "decode_long": {
            **base_env,
            "SNAPFIT_SPEC_GUARD": "1",
            "SNAPFIT_SPEC_CTL": "1",
            "note": "Guard throttles speculative drafting above 8K when verify cost exceeds plain decode.",
        },
    }

    return {
        "schema": "snapfit.autotune.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "escape_hatch": "Set SNAPFIT_AUTOTUNE=0 or run with --reset to revert to safe defaults.",
        "fingerprint": fp,
        "model_hint": Path(model_hint).name if model_hint else None,
        "safe_defaults": safe_defaults(),
        "recommended": base_env,
        "buckets": buckets,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="snapFIT hardware-keyed offline autotuner")
    ap.add_argument("--probe", action="store_true", help="Collect hardware fingerprint and write profile JSON")
    ap.add_argument("--show", action="store_true", help="Display active profile JSON or safe defaults")
    ap.add_argument("--reset", action="store_true", help="Remove saved profile and revert to safe defaults")
    ap.add_argument("--out", default=str(DEFAULT_PROFILE_PATH), help="Profile JSON path")
    ap.add_argument("--bin-dir", default=None, help="Optional engine binary directory containing llama-server and npud")
    ap.add_argument("--model", default=None, help="Optional model file path for hint metadata")
    args = ap.parse_args()

    out_path = Path(args.out)
    if os.environ.get("SNAPFIT_AUTOTUNE") == "0":
        print(json.dumps({"mode": "safe_defaults", "reason": "SNAPFIT_AUTOTUNE=0", "env": safe_defaults()}, indent=2))
        return 0

    if args.reset:
        if out_path.exists():
            os.chmod(out_path, 0o644)
            out_path.unlink()
        print(json.dumps({"reset": True, "path": str(out_path), "env": safe_defaults()}, indent=2))
        return 0

    if args.probe:
        fp = collect_fingerprint(args.bin_dir)
        profile = build_recommendations(fp, args.model)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            os.chmod(out_path, 0o644)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
        os.chmod(out_path, 0o444)
        print(json.dumps(profile, indent=2))
        return 0

    if args.show or True:
        if out_path.is_file():
            print(out_path.read_text(encoding="utf-8"))
        else:
            print(json.dumps({"mode": "safe_defaults", "reason": "no profile", "path": str(out_path), "env": safe_defaults()}, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
