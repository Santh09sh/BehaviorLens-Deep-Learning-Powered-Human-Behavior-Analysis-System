"""Integration tests for M7 CLI demo and reproducible benchmark scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.benchmark_pipeline import evaluate_fall_heuristic_scenarios


def test_benchmark_fall_heuristic_scenarios() -> None:
    report = evaluate_fall_heuristic_scenarios()
    assert report["scenario_count"] == 6
    assert report["tp"] == 1
    assert report["fp"] == 0
    assert report["fn"] == 0
    assert report["event_precision"] == 1.0
    assert report["event_recall"] == 1.0


def test_cli_demo_script_runs_end_to_end_and_cleans_artifacts(tmp_path: Path) -> None:
    if not Path("models/yolo26n-pose.pt").is_file():
        pytest.skip("yolo26n-pose.pt not present locally in models/")

    proc = subprocess.run(
        [sys.executable, "scripts/run_demo.py"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "image"
    assert payload["persons_detected"] >= 2
    assert Path(payload["annotated_image"]).is_file()
    assert Path(payload["json_report"]).is_file()
    assert Path(payload["csv_summary"]).is_file()
    assert Path(payload["pdf_report"]).is_file()

    # Clean up the demo job created in local store so workspace stays tidy
    from src.application.analysis_service import AnalysisService

    svc = AnalysisService()
    assert svc.delete_job_artifacts(payload["job_id"]) is True
