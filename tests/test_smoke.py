"""M0 smoke tests verifying package skeleton, settings defaults, and diagnostics."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from scripts.diagnose_environment import collect_diagnostics, format_report
from src.config import AppSettings, get_settings


def test_package_skeleton_imports() -> None:
    modules = [
        "src",
        "src.config",
        "src.application",
        "src.media",
        "src.pose",
        "src.tracking",
        "src.features",
        "src.analysis",
        "src.visualization",
        "src.reporting",
        "src.storage",
        "training",
        "scripts",
    ]
    for module_name in modules:
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_settings_defaults_and_privacy_policy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("DELETE_RAW_UPLOADS_AFTER_PROCESSING", raising=False)
    settings = AppSettings.from_env(project_root=tmp_path)

    assert settings.project_root == tmp_path
    assert settings.delete_raw_uploads_after_processing is True
    assert settings.default_inference_size == 640
    assert settings.artifacts_dir == tmp_path / "artifacts"
    assert settings.models_dir == tmp_path / "models"
    assert settings.database_path == tmp_path / "artifacts" / "jobs.db"
    assert get_settings().max_video_duration_sec == 180


def test_environment_diagnostics_structure() -> None:
    report = collect_diagnostics()
    assert set(report.keys()) >= {
        "project_root",
        "python",
        "disk",
        "nvidia_smi",
        "torch",
        "opencv",
        "ffmpeg",
    }
    assert report["python"]["architecture"] == "64bit"
    assert report["disk"]["free_gb"] > 0

    rendered = format_report(report)
    assert "Environment Diagnostics" in rendered
    assert "PyTorch" in rendered


def test_diagnose_environment_cli_json() -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/diagnose_environment.py", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["torch"]["installed"] is True


def test_torch_cpu_and_optional_cuda_execution() -> None:
    cpu_a = torch.ones((4, 4), dtype=torch.float32, device="cpu")
    cpu_b = cpu_a @ cpu_a
    assert float(cpu_b[0, 0].item()) == 4.0

    if torch.cuda.is_available():
        gpu_a = torch.ones((4, 4), dtype=torch.float32, device="cuda")
        gpu_b = gpu_a @ gpu_a
        assert float(gpu_b[0, 0].item()) == 4.0
