"""Unit and integration tests for M6 SQLite JobStore, CSV/PDF exports, MediaPipe, and UI."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

from src.application.analysis_service import AnalysisService
from src.config import AppSettings
from src.pose.schema import mediapipe33_to_canonical_keypoints
from src.storage.job_store import LocalJobStore
from src.visualization.charts import (
    build_joint_angle_dataframe,
    build_timeline_dataframe,
    render_joint_angles_chart_png,
    render_timeline_chart_png,
)
from tests.test_pose_image_mvp import _StubPoseEstimator, _encode_blank_jpg
from tests.test_video_pipeline import _blank_frames, _make_synthetic_video


def test_local_job_store_and_exports_for_image_and_video(tmp_path: Path) -> None:
    settings = AppSettings(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        models_dir=tmp_path / "models",
        data_dir=tmp_path / "data",
        delete_raw_uploads_after_processing=True,
    )
    service = AnalysisService(settings=settings, estimator=_StubPoseEstimator(person_count=1))

    # Image job
    img_res = service.analyze_image_bytes(_encode_blank_jpg(), "person.jpg")
    assert img_res.csv_report_path.is_file()
    pdf_img = service.generate_pdf_report(img_res.job_id)
    assert pdf_img.is_file()
    assert pdf_img.read_bytes().startswith(b"%PDF-")

    # Video job
    clip = _make_synthetic_video(tmp_path / "clip.mp4", _blank_frames(6), fps=10.0)
    vid_res = service.analyze_video_bytes(
        clip.read_bytes(),
        "clip.mp4",
        frame_sample=1,
        enable_tracking=True,
        enable_action_recognition=False,
        prefer_h264=False,
    )
    assert vid_res.csv_report_path.is_file()
    with vid_res.csv_report_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 1

    pdf_vid = service.generate_pdf_report(vid_res.job_id)
    assert pdf_vid.is_file()
    assert pdf_vid.read_bytes().startswith(b"%PDF-")

    # Charts & DataFrames
    tl_df = build_timeline_dataframe(vid_res.json_payload["events"])
    ang_df = build_joint_angle_dataframe(vid_res.json_payload["frames"])
    assert not tl_df.empty
    assert not ang_df.empty
    assert render_timeline_chart_png(vid_res.json_payload["events"], tmp_path / "tl.png") is not None
    assert render_joint_angles_chart_png(vid_res.json_payload["frames"], tmp_path / "ang.png") is not None

    # LocalJobStore queries & cleanup
    store = LocalJobStore(settings.database_path, settings.artifacts_dir)
    jobs = store.list_jobs()
    assert len(jobs) == 2
    assert store.get_job(vid_res.job_id) is not None
    assert len(store.get_job_events(vid_res.job_id)) >= 1
    assert store.storage_stats()["job_count"] == 2

    assert service.delete_job_artifacts(img_res.job_id) is True
    assert store.get_job(img_res.job_id) is None
    assert store.cleanup_all(remove_files=True) == 1
    assert store.storage_stats()["job_count"] == 0


def test_mediapipe33_explicit_index_mapping_and_real_inference(tmp_path: Path) -> None:
    # Synthetic 33 landmarks verifying explicit MP33 -> COCO17 index mapping
    landmarks = [SimpleNamespace(x=0.5, y=0.5, visibility=0.95, presence=0.95) for _ in range(33)]
    landmarks[11] = SimpleNamespace(x=0.4, y=0.3, visibility=0.9, presence=0.92)  # left_shoulder
    landmarks[23] = SimpleNamespace(x=0.42, y=0.6, visibility=0.88, presence=0.9)  # left_hip
    landmarks[28] = SimpleNamespace(x=0.58, y=0.95, visibility=0.1, presence=0.1)  # low conf right_ankle

    mapped = mediapipe33_to_canonical_keypoints(
        landmarks, image_width=1000, image_height=500, min_keypoint_confidence=0.3
    )
    assert mapped["left_shoulder"].native_index == 11
    assert mapped["left_shoulder"].x == pytest.approx(400.0)
    assert mapped["left_shoulder"].y == pytest.approx(150.0)
    assert mapped["left_hip"].native_index == 23
    assert mapped["right_ankle"].visible is False

    # Real MediaPipePoseEstimator check on zidane crop
    from ultralytics.utils import ASSETS

    from src.pose.mediapipe_pose import MediaPipePoseEstimator

    mp_est = MediaPipePoseEstimator(models_dir=Path("models"), auto_download=True)
    mp_est.load("cpu")
    assert mp_est.metadata()["loaded"] is True

    zidane = cv2.imread(str(Path(ASSETS) / "zidane.jpg"))
    assert zidane is not None
    crop = zidane[:, : zidane.shape[1] // 2].copy()
    persons = mp_est.infer_image(crop)
    assert len(persons) >= 1
    assert persons[0].native_layout == "mediapipe33->coco17"


def test_all_streamlit_pages_render_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    project_root = Path(__file__).resolve().parents[1]
    for page in (
        "pages/1_Analyze_Image.py",
        "pages/2_Analyze_Video.py",
        "pages/3_Results.py",
        "pages/4_Settings.py",
    ):
        app = AppTest.from_file(str(project_root / "app.py"), default_timeout=25)
        app.run()
        assert not app.exception
        app.switch_page(page).run()
        assert not app.exception
