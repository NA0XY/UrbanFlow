"""
UrbanFlow Environment & Smoke Check (Step 9)
─────────────────────────────────────────────
Pre-flight checklist that validates the runtime before any heavy work.

Checks performed:
  1. CUDA / GPU availability
  2. System RAM budget
  3. Smoke-mode detection from cities.yaml → limits temporal loops
  4. Critical library versions
"""

import os
import sys
import importlib
import platform
from pathlib import Path
from typing import Optional, Union

import yaml


# ──────────────── Configuration ────────────────

_REQUIRED_LIBS = [
    "torch",
    "torch_geometric",
    "h3",
    "osmnx",
    "geopandas",
    "rasterio",
    "scipy",
    "pyarrow",
]

# When smoke_mode is ON, heavy loops are capped to this range
SMOKE_START = "2004-01-01"
SMOKE_END   = "2004-01-31"


# ──────────────── Core checks ────────────────

def check_cuda() -> dict:
    """Return GPU device info. Warns (does NOT crash) if unavailable."""
    info: dict = {"cuda_available": False, "device_name": "cpu", "vram_gb": 0.0}
    try:
        import torch
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device_name"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_mem / 1e9, 2
            )
    except Exception:
        pass
    return info


def check_ram() -> dict:
    """Return total / available RAM in GB (best-effort)."""
    info: dict = {"total_gb": 0.0, "available_gb": 0.0}
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["total_gb"] = round(vm.total / 1e9, 2)
        info["available_gb"] = round(vm.available / 1e9, 2)
    except ImportError:
        # psutil not installed – try /proc on Linux
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        info["total_gb"] = round(int(line.split()[1]) / 1e6, 2)
                    if line.startswith("MemAvailable"):
                        info["available_gb"] = round(int(line.split()[1]) / 1e6, 2)
        except FileNotFoundError:
            pass
    return info


def check_libraries() -> dict:
    """Check that critical libraries are importable and grab versions."""
    results: dict = {}
    for lib in _REQUIRED_LIBS:
        try:
            mod = importlib.import_module(lib)
            ver = getattr(mod, "__version__", "unknown")
            results[lib] = {"ok": True, "version": ver}
        except Exception as exc:
            results[lib] = {
                "ok": False,
                "version": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return results


def load_smoke_mode(config_path: Optional[Union[Path, str]] = None) -> bool:
    """Read smoke_mode flag from cities.yaml (default: False)."""
    if config_path is None:
        # Resolve relative to this file → repo root / configs
        config_path = Path(__file__).resolve().parent.parent / "configs" / "cities.yaml"
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return bool(cfg.get("smoke_mode", False))
    except Exception:
        return False


def temporal_range(config_path: Optional[Union[Path, str]] = None):
    """Return (start, end) date strings respecting smoke mode."""
    if load_smoke_mode(config_path):
        return SMOKE_START, SMOKE_END
    return "2004-01-01", "2025-12-31"


# ──────────────── Pretty-print runner ────────────────

def run_all(config_path: Optional[Union[Path, str]] = None) -> dict:
    """Execute every check and print a nice summary."""
    report: dict = {}

    # ── CUDA ──
    gpu = check_cuda()
    report["gpu"] = gpu
    if gpu["cuda_available"]:
        print(f"✅ GPU  : {gpu['device_name']}  ({gpu['vram_gb']} GB VRAM)")
    else:
        print("⚠️  GPU  : Not available – training will fall back to CPU (slow)")

    # ── RAM ──
    ram = check_ram()
    report["ram"] = ram
    print(f"🧠 RAM  : {ram['total_gb']} GB total, {ram['available_gb']} GB free")

    # ── Libraries ──
    libs = check_libraries()
    report["libraries"] = libs
    missing = [k for k, v in libs.items() if not v["ok"]]
    if missing:
        print(f"❌ MISSING LIBS: {', '.join(missing)}")
    else:
        print("✅ All critical libraries importable")

    # ── Smoke mode ──
    smoke = load_smoke_mode(config_path)
    report["smoke_mode"] = smoke
    if smoke:
        print(f"🔥 SMOKE MODE ON → temporal loops capped to {SMOKE_START}..{SMOKE_END}")
    else:
        print("📅 Full temporal range: 2004-01-01 → 2025-12-31")

    # ── Platform info ──
    report["platform"] = {
        "python": sys.version,
        "os": platform.platform(),
    }

    print(f"🐍 Python: {sys.version.split()[0]}  |  OS: {platform.platform()}")
    print("─" * 55)
    return report


# ──────────────── CLI entry-point ────────────────

if __name__ == "__main__":
    run_all()
