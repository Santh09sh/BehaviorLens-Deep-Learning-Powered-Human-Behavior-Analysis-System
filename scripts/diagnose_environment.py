"""Environment diagnostic script for M0 and runtime verification.

Reports Python runtime, virtual environment status, PyTorch & CUDA availability,
NVIDIA driver/GPU details, OpenCV status, FFmpeg status, and workspace disk space.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _probe_torch() -> dict[str, Any]:
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_count": 0,
        "devices": [],
        "error": None,
    }
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        info["error"] = str(exc)
        return info

    info["installed"] = True
    info["version"] = getattr(torch, "__version__", None)
    info["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)

    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:  # pragma: no cover - defensive runtime check
        info["error"] = f"torch.cuda.is_available() raised: {exc}"
        return info

    info["cuda_available"] = cuda_available
    if cuda_available:
        count = int(torch.cuda.device_count())
        info["device_count"] = count
        devices: list[dict[str, Any]] = []
        for idx in range(count):
            props = torch.cuda.get_device_properties(idx)
            devices.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_vram_mb": round(props.total_memory / (1024 * 1024), 1),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
        info["devices"] = devices
    return info


def _probe_opencv() -> dict[str, Any]:
    info: dict[str, Any] = {"installed": False, "version": None}
    try:
        cv2 = importlib.import_module("cv2")
    except ImportError:
        return info
    info["installed"] = True
    info["version"] = getattr(cv2, "__version__", None)
    return info


def _probe_ffmpeg() -> dict[str, Any]:
    system_ffmpeg = shutil.which("ffmpeg")
    imageio_ffmpeg_exe: str | None = None
    try:
        iio_ffmpeg = importlib.import_module("imageio_ffmpeg")
        imageio_ffmpeg_exe = iio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        imageio_ffmpeg_exe = None

    return {
        "system_ffmpeg_path": system_ffmpeg,
        "imageio_ffmpeg_available": imageio_ffmpeg_exe is not None,
        "imageio_ffmpeg_path": imageio_ffmpeg_exe,
    }


def _probe_nvidia_smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "gpus": [], "error": "nvidia-smi not found on PATH"}
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - defensive runtime check
        return {"available": False, "gpus": [], "error": str(exc)}

    if proc.returncode != 0:
        return {
            "available": False,
            "gpus": [],
            "error": (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}",
        }

    gpus = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return {"available": True, "gpus": gpus, "error": None}


def collect_diagnostics(target_path: Path | None = None) -> dict[str, Any]:
    """Collect a structured environment report without mutating system state."""
    root = Path(target_path) if target_path is not None else PROJECT_ROOT
    usage = shutil.disk_usage(root)
    return {
        "project_root": str(root),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "architecture": platform.architecture()[0],
            "machine": platform.machine(),
            "platform": platform.platform(),
            "in_venv": sys.prefix != sys.base_prefix,
            "sys_prefix": sys.prefix,
        },
        "disk": {
            "total_gb": round(usage.total / (1024**3), 2),
            "used_gb": round(usage.used / (1024**3), 2),
            "free_gb": round(usage.free / (1024**3), 2),
        },
        "nvidia_smi": _probe_nvidia_smi(),
        "torch": _probe_torch(),
        "opencv": _probe_opencv(),
        "ffmpeg": _probe_ffmpeg(),
    }


def format_report(report: dict[str, Any]) -> str:
    """Format diagnostic metrics as readable console text."""
    py = report["python"]
    disk = report["disk"]
    smi = report["nvidia_smi"]
    torch_info = report["torch"]
    cv_info = report["opencv"]
    ff_info = report["ffmpeg"]

    lines = [
        "=== Environment Diagnostics ===",
        f"Project root      : {report['project_root']}",
        f"Python            : {py['version']} ({py['architecture']}, {py['machine']})",
        f"Executable        : {py['executable']}",
        f"Virtual env       : {'yes' if py['in_venv'] else 'no'} ({py['sys_prefix']})",
        f"Disk free / total : {disk['free_gb']} GiB / {disk['total_gb']} GiB",
        f"nvidia-smi        : {', '.join(smi['gpus']) if smi['available'] else smi['error']}",
    ]

    if torch_info["installed"]:
        lines.append(
            f"PyTorch           : {torch_info['version']} (torch.version.cuda={torch_info['cuda_version']})"
        )
        lines.append(f"CUDA available    : {torch_info['cuda_available']}")
        if torch_info["devices"]:
            for dev in torch_info["devices"]:
                lines.append(
                    f"  GPU [{dev['index']}]         : {dev['name']} ({dev['total_vram_mb']} MiB, sm_{dev['compute_capability']})"
                )
        elif torch_info["error"]:
            lines.append(f"  CUDA diagnostic : {torch_info['error']}")
    else:
        lines.append(f"PyTorch           : not installed ({torch_info['error']})")

    if cv_info["installed"]:
        lines.append(f"OpenCV            : {cv_info['version']}")
    else:
        lines.append("OpenCV            : not installed yet (planned for M1)")

    lines.append(
        f"System ffmpeg     : {ff_info['system_ffmpeg_path'] or 'not found on PATH'}"
    )
    lines.append(
        f"imageio-ffmpeg    : {'available' if ff_info['imageio_ffmpeg_available'] else 'not installed yet (planned for M2)'}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect local Python/GPU environment.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit diagnostics as JSON.",
    )
    args = parser.parse_args(argv)

    report = collect_diagnostics()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
