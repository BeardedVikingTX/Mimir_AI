#!/usr/bin/env python3
"""
setup/pc.py — Hardware & Ollama Auto-Detector for Mimir_AI.
Zero third-party dependencies; adapts runtime profiles from legacy CPU laptops
up to modern multi-core + RTX GPU workstations.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE_PATH = REPO_ROOT / "data" / "hardware_profile.json"
OLLAMA_DEFAULT_URL = "http://127.0.0.1:11434"


def _read_cpu_info() -> dict[str, Any]:
    logical_cpus = os.cpu_count() or 1
    model_name = platform.processor() or "Unknown CPU"
    flags: list[str] = []
    physical_ids: set[str] = set()
    core_ids: set[tuple[str, str]] = set()

    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        try:
            text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
            current_phys = "0"
            for line in text.splitlines():
                if not line.strip():
                    continue
                if ":" not in line:
                    continue
                key, val = [part.strip() for part in line.split(":", 1)]
                if key == "model name" and model_name in ("", "Unknown CPU", "x86_64"):
                    model_name = val
                elif key == "physical id":
                    current_phys = val
                    physical_ids.add(val)
                elif key == "core id":
                    core_ids.add((current_phys, val))
                elif key in ("flags", "Features") and not flags:
                    flags = val.lower().split()
        except OSError:
            pass

    physical_cores = len(core_ids) if core_ids else max(1, logical_cpus // 2)
    return {
        "model": model_name,
        "arch": platform.machine(),
        "logical_threads": logical_cpus,
        "physical_cores": physical_cores,
        "sockets": max(1, len(physical_ids)),
        "avx2": "avx2" in flags,
        "avx512f": "avx512f" in flags,
    }


def _read_memory_info() -> dict[str, Any]:
    mem_total_kb = 0
    mem_avail_kb = 0
    swap_total_kb = 0
    swap_free_kb = 0

    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        try:
            for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) < 2:
                    continue
                key = parts[0].rstrip(":")
                val_kb = int(parts[1]) if parts[1].isdigit() else 0
                if key == "MemTotal":
                    mem_total_kb = val_kb
                elif key == "MemAvailable":
                    mem_avail_kb = val_kb
                elif key == "SwapTotal":
                    swap_total_kb = val_kb
                elif key == "SwapFree":
                    swap_free_kb = val_kb
        except OSError:
            pass

    total_gib = round(mem_total_kb / (1024 ** 2), 2)
    avail_gib = round(mem_avail_kb / (1024 ** 2), 2)
    swap_total_gib = round(swap_total_kb / (1024 ** 2), 2)
    swap_used_gib = round(max(0, swap_total_kb - swap_free_kb) / (1024 ** 2), 2)

    return {
        "ram_total_gib": total_gib,
        "ram_available_gib": avail_gib,
        "swap_total_gib": swap_total_gib,
        "swap_used_gib": swap_used_gib,
    }


def _read_storage_info(path: Path = REPO_ROOT) -> dict[str, Any]:
    target = path if path.exists() else Path("/")
    usage = shutil.disk_usage(target)
    return {
        "path": str(target),
        "total_gib": round(usage.total / (1024 ** 3), 2),
        "free_gib": round(usage.free / (1024 ** 3), 2),
        "used_pct": round(((usage.total - usage.free) / usage.total) * 100, 1) if usage.total else 0.0,
    }


def _read_gpu_info() -> dict[str, Any]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {"present": False, "gpus": [], "total_vram_mib": 0}

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"present": False, "gpus": [], "total_vram_mib": 0}

        gpus: list[dict[str, Any]] = []
        total_vram = 0
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                name = parts[0]
                vram_match = re.search(r"(\d+(?:\.\d+)?)", parts[1])
                vram_mib = int(float(vram_match.group(1))) if vram_match else 0
                driver = parts[2] if len(parts) >= 3 else "unknown"
                gpus.append({"name": name, "vram_mib": vram_mib, "driver": driver})
                total_vram += vram_mib

        return {
            "present": len(gpus) > 0,
            "gpus": gpus,
            "total_vram_mib": total_vram,
            "total_vram_gib": round(total_vram / 1024, 2),
        }
    except (OSError, subprocess.SubprocessError):
        return {"present": False, "gpus": [], "total_vram_mib": 0}


def _detect_ollama(base_url: str = OLLAMA_DEFAULT_URL) -> dict[str, Any]:
    cli_path = shutil.which("ollama")
    models: list[dict[str, Any]] = []
    reachable = False

    req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            reachable = True
            for m in payload.get("models", []):
                size_bytes = m.get("size", 0) or 0
                models.append({
                    "name": m.get("name", ""),
                    "size_gb": round(size_bytes / (1024 ** 3), 2),
                    "digest_short": (m.get("digest") or "")[:12],
                })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        reachable = False

    # Fallback to `ollama list` if HTTP wasn't reached
    if not models and cli_path:
        try:
            proc = subprocess.run(
                [cli_path, "list"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.strip().splitlines()[1:]:
                    cols = re.split(r"\s{2,}", line.strip())
                    if cols:
                        models.append({
                            "name": cols[0],
                            "id": cols[1] if len(cols) > 1 else "",
                            "size_raw": cols[2] if len(cols) > 2 else "",
                        })
        except (OSError, subprocess.SubprocessError):
            pass

    return {
        "cli_installed": cli_path is not None,
        "cli_path": cli_path,
        "api_reachable": reachable,
        "endpoint": base_url,
        "installed_models": models,
    }


def _pick_best_model(installed_names: list[str], candidates: list[str], fallback: str) -> str:
    lower_map = {name.lower(): name for name in installed_names}
    for cand in candidates:
        cand_l = cand.lower()
        if cand_l in lower_map:
            return lower_map[cand_l]
        for inst_l, orig in lower_map.items():
            if inst_l.startswith(cand_l):
                return orig
    return installed_names[0] if installed_names else fallback


def _build_runtime_plan(
    cpu: dict[str, Any],
    mem: dict[str, Any],
    gpu: dict[str, Any],
    ollama_info: dict[str, Any],
) -> dict[str, Any]:
    ram_gib = mem["ram_total_gib"]
    threads = cpu["logical_threads"]
    vram_gib = gpu.get("total_vram_gib", 0.0) if gpu.get("present") else 0.0
    installed = [m["name"] for m in ollama_info.get("installed_models", []) if m.get("name")]

    if vram_gib >= 20.0:
        tier = "high_gpu_workstation"
        num_ctx = 32768
        max_loaded = 2
        num_thread = max(4, threads - 2)
        triage_model = _pick_best_model(installed, ["qwen3.5:4b", "qwen2.5-coder:7b", "qwen2.5:1.5b"], "qwen3.5:4b")
        coder_model = _pick_best_model(installed, ["qwen3-coder:30b", "devstral:24b", "qwen2.5-coder:7b"], "qwen2.5-coder:7b")
    elif vram_gib >= 8.0:
        tier = "mid_gpu_desktop"
        num_ctx = 16384
        max_loaded = 1
        num_thread = max(4, threads - 2)
        triage_model = _pick_best_model(installed, ["qwen3.5:4b", "qwen2.5-coder:3b", "qwen2.5:1.5b"], "qwen3.5:4b")
        coder_model = _pick_best_model(installed, ["qwen2.5-coder:7b", "mimir-forge", "qwen3.5:4b"], "qwen2.5-coder:7b")
    else:
        tier = "legacy_cpu_constrained" if (threads <= 4 or ram_gib <= 16.5) else "standard_cpu_host"
        num_ctx = 4096 if tier == "legacy_cpu_constrained" else 8192
        max_loaded = 1
        num_thread = max(1, threads if threads <= 4 else threads - 1)
        triage_model = _pick_best_model(
            installed,
            ["qwen2.5:1.5b-instruct-q4_K_M", "qwen2.5:1.5b", "mimir", "qwen2.5-coder:3b", "qwen3.5:4b"],
            "qwen2.5:1.5b-instruct-q4_K_M",
        )
        coder_model = _pick_best_model(
            installed,
            ["qwen3.5:4b", "qwen2.5-coder:7b", "mimir-forge", "qwen2.5-coder:3b"],
            "qwen3.5:4b",
        )

    embed_model = _pick_best_model(
        installed,
        ["nomic-embed-text", "embeddinggemma", "mxbai-embed-large"],
        "nomic-embed-text",
    )

    return {
        "tier": tier,
        "ollama_options": {
            "num_ctx": num_ctx,
            "num_thread": num_thread,
            "max_loaded_models": max_loaded,
        },
        "role_models": {
            "triage": triage_model,
            "reasoner": _pick_best_model(installed, ["qwen3.5:4b", "qwen2.5-coder:7b", triage_model], triage_model),
            "coder": coder_model,
            "embeddings": embed_model,
        },
        "batching": {
            "cve_batch_size": 5000 if tier == "legacy_cpu_constrained" else 15000,
            "pdf_chunk_size": 600 if tier == "legacy_cpu_constrained" else 900,
        },
    }


def detect_profile(save_path: Path = DEFAULT_PROFILE_PATH) -> dict[str, Any]:
    cpu = _read_cpu_info()
    mem = _read_memory_info()
    storage = _read_storage_info(REPO_ROOT)
    gpu = _read_gpu_info()
    ollama_info = _detect_ollama()
    runtime = _build_runtime_plan(cpu, mem, gpu, ollama_info)

    profile: dict[str, Any] = {
        "detected_at": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "distro": platform.freedesktop_os_release().get("PRETTY_NAME", "")
            if hasattr(platform, "freedesktop_os_release")
            else "",
        },
        "cpu": cpu,
        "memory": mem,
        "storage": storage,
        "gpu": gpu,
        "ollama": ollama_info,
        "runtime": runtime,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def main() -> None:
    profile = detect_profile()
    rt = profile["runtime"]
    print(f"[+] Host: {profile['hostname']} ({profile['os'].get('distro') or profile['os']['release']})")
    print(f"[+] CPU:  {profile['cpu']['model']} | {profile['cpu']['logical_threads']} threads | AVX2={profile['cpu']['avx2']}")
    print(f"[+] RAM:  {profile['memory']['ram_available_gib']} / {profile['memory']['ram_total_gib']} GiB available")
    print(f"[+] Disk: {profile['storage']['free_gib']} GiB free on {profile['storage']['path']}")
    print(f"[+] GPU:  {'Yes (' + str(profile['runtime']['tier']) + ')' if profile['gpu']['present'] else 'CPU mode (' + rt['tier'] + ')'}")
    print(f"[+] Ollama API reachable: {profile['ollama']['api_reachable']} | Models found: {len(profile['ollama']['installed_models'])}")
    print(f"[+] Tier Plan -> triage={rt['role_models']['triage']} | reasoner={rt['role_models']['reasoner']} | coder={rt['role_models']['coder']} | ctx={rt['ollama_options']['num_ctx']}")
    print(f"[+] Saved profile -> {DEFAULT_PROFILE_PATH}")


if __name__ == "__main__":
    main()
