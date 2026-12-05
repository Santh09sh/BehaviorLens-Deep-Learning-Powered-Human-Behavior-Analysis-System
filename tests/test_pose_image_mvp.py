"""Unit and integration tests for M1 image pose estimation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.application.analysis_service import AnalysisService
from src.config import AppSettings
from src.pose.base import PoseEstimator
from src.pose.schema import (
    COCO_KEYPOINT_NAMES,
    PersonPose,
    coco17_to_canonical_keypoints,
    compute_pose_quality,
)
from src.visualization.renderer import RenderOptions, draw_poses_on_image


def _make_coco_person(
    *,
    offset_x: float = 0.0,
    low_conf: bool = False,
) -> list[list[float]]:
    base = [
        [200.0, 60.0, 0.95],   # nose
        [195.0, 55.0, 0.92],   # left_eye
        [205.0, 55.0, 0.91],   # right_eye
        [190.0, 58.0, 0.85],   # left_ear
        [210.0, 58.0, 0.86],   # right_ear
        [175.0, 95.0, 0.93],   # left_shoulder
        [225.0, 95.0, 0.94],   # right_shoulder
        [165.0, 140.0, 0.88],  # left_elbow
        [235.0, 140.0, 0.89],  # right_elbow
        [160.0, 185.0, 0.82],  # left_wrist
        [240.0, 185.0, 0.83],  # right_wrist
        [182.0, 180.0, 0.90],  # left_hip
        [218.0, 180.0, 0.91],  # right_hip
        [180.0, 240.0, 0.87],  # left_knee
        [220.0, 240.0, 0.88],  # right_knee
        [180.0, 300.0, 0.84],  # left_ankle
        [220.0, 300.0, 0.85],  # right_ankle
    ]
    out = []
    for x, y, c in base:
        out.append([x + offset_x, y, 0.1 if low_conf else c])
    return out


class _StubPoseEstimator(PoseEstimator):
    """Deterministic stub PoseEstimator for fast offline M1 pipeline tests."""

    def __init__(self, person_count: int = 1) -> None:
        self.person_count = person_count
        self.loaded_device: str | None = None

    def load(self, device: str = "auto") -> None:
        self.loaded_device = device

    def infer_image(
        self,
        image_bgr: np.ndarray,
        *,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        min_keypoint_confidence: float = 0.3,
    ) -> list[PersonPose]:
        return self.infer_frame(
            image_bgr,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            min_keypoint_confidence=min_keypoint_confidence,
        )

    def infer_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_index: int = 0,
        timestamp_ms: float = 0.0,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        min_keypoint_confidence: float = 0.3,
    ) -> list[PersonPose]:
        persons: list[PersonPose] = []
        for idx in range(self.person_count):
            raw = _make_coco_person(offset_x=idx * 140.0)
            kps = coco17_to_canonical_keypoints(
                raw, min_keypoint_confidence=min_keypoint_confidence
            )
            quality = compute_pose_quality(
                kps, min_keypoint_confidence=min_keypoint_confidence
            )
            x0 = 150.0 + idx * 140.0
            persons.append(
                PersonPose(
                    track_id=None,
                    bbox_xyxy=[x0, 45.0, x0 + 100.0, 310.0],
                    detection_confidence=0.92 - idx * 0.05,
                    keypoints=kps,
                    backend_name="stub_pose",
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    pose_quality=quality,
                )
            )
        return persons

    def metadata(self) -> dict[str, Any]:
        return {
            "backend_name": "stub_pose",
            "model_name": "stub-nano-pose",
            "loaded": True,
            "device": self.loaded_device or "cpu",
            "keypoint_layout": "coco17",
        }


def _encode_blank_jpg(width: int = 640, height: int = 480) -> bytes:
    img = np.full((height, width, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_coco17_schema_mapping_and_quality() -> None:
    raw = _make_coco_person()
    mapped = coco17_to_canonical_keypoints(raw, min_keypoint_confidence=0.3)
    assert tuple(mapped.keys()) == COCO_KEYPOINT_NAMES
    assert mapped["nose"].native_index == 0
    assert mapped["right_ankle"].native_index == 16
    assert mapped["left_shoulder"].visible is True

    quality = compute_pose_quality(mapped, min_keypoint_confidence=0.3)
    assert quality.visible_count == 17
    assert quality.is_usable is True

    low_raw = _make_coco_person(low_conf=True)
    low_mapped = coco17_to_canonical_keypoints(low_raw, min_keypoint_confidence=0.3)
    low_quality = compute_pose_quality(low_mapped, min_keypoint_confidence=0.3)
    assert low_quality.visible_count == 0
    assert low_quality.is_usable is False


def test_renderer_does_not_mutate_input_and_handles_zero_and_multi_person() -> None:
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    orig = img.copy()

    out_empty = draw_poses_on_image(img, [])
    assert np.array_equal(img, orig)
    assert np.array_equal(out_empty, orig)

    stub = _StubPoseEstimator(person_count=2)
    persons = stub.infer_image(img)
    out_multi = draw_poses_on_image(
        img,
        persons,
        options=RenderOptions(show_keypoint_names=True, show_confidence=True),
    )
    assert out_multi.shape == img.shape
    assert not np.array_equal(out_multi, orig)


@pytest.mark.parametrize("person_count", [0, 1, 2])
def test_analysis_service_image_pipeline_end_to_end(
    tmp_path: Path, person_count: int
) -> None:
    settings = AppSettings(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        models_dir=tmp_path / "models",
        data_dir=tmp_path / "data",
        delete_raw_uploads_after_processing=True,
    )
    service = AnalysisService(
        settings=settings,
        estimator=_StubPoseEstimator(person_count=person_count),
    )
    jpg_bytes = _encode_blank_jpg()
    result = service.analyze_image_bytes(jpg_bytes, "test_frame.jpg")

    assert result.raw_upload_deleted is True
    assert not list(result.job_dir.glob("raw_*"))
    assert result.annotated_image_path.is_file()
    assert result.comparison_image_path.is_file()
    assert result.json_report_path.is_file()

    saved_json = json.loads(result.json_report_path.read_text(encoding="utf-8"))
    assert saved_json["result"]["person_count"] == person_count
    assert saved_json["model"]["model_name"] == "stub-nano-pose"
    assert "uncalibrated" in saved_json["score_disclaimer"].lower()

    assert service.delete_job_artifacts(result.job_id) is True
    assert not result.job_dir.exists()


def test_real_yolo_pose_no_one_and_multi_person_and_cpu_fallback(
    tmp_path: Path,
) -> None:
    from ultralytics.utils import ASSETS

    from src.pose.yolo_pose import YoloPoseEstimator

    models_dir = Path("models")
    weight_file = models_dir / "yolo26n-pose.pt"
    if not weight_file.is_file():
        pytest.skip("yolo26n-pose.pt not present locally in models/")

    estimator = YoloPoseEstimator(model_name="yolo26n-pose.pt", models_dir=models_dir)
    estimator.load("auto")
    meta = estimator.metadata()
    assert meta["loaded"] is True
    assert meta["keypoint_layout"] == "coco17"

    settings = AppSettings(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        models_dir=models_dir,
        data_dir=tmp_path / "data",
        delete_raw_uploads_after_processing=True,
    )
    service = AnalysisService(settings=settings, estimator=estimator)

    # 1) No-person synthetic image
    blank_res = service.analyze_image_bytes(_encode_blank_jpg(), "blank.jpg")
    assert len(blank_res.frame_analysis.persons) == 0
    assert blank_res.raw_upload_deleted is True

    # 2) One-person crop from zidane.jpg
    zidane_bgr = cv2.imread(str(Path(ASSETS) / "zidane.jpg"))
    assert zidane_bgr is not None
    one_person_crop = zidane_bgr[:, : zidane_bgr.shape[1] // 2].copy()
    ok, one_buf = cv2.imencode(".jpg", one_person_crop)
    assert ok
    one_res = service.analyze_image_bytes(one_buf.tobytes(), "one_person.jpg")
    assert len(one_res.frame_analysis.persons) == 1
    assert one_res.frame_analysis.persons[0].pose_quality.visible_count >= 5

    # 3) Multi-person image (bus.jpg)
    bus_bytes = (Path(ASSETS) / "bus.jpg").read_bytes()
    multi_res = service.analyze_image_bytes(bus_bytes, "bus.jpg")
    assert len(multi_res.frame_analysis.persons) >= 2

    # 4) Explicit CPU fallback test
    cpu_est = YoloPoseEstimator(model_name="yolo26n-pose.pt", models_dir=models_dir)
    cpu_est.load("cpu")
    assert cpu_est.metadata()["device"] == "cpu"
    assert len(cpu_est.infer_image(one_person_crop)) == 1


def test_streamlit_pages_render_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    project_root = Path(__file__).resolve().parents[1]
    home_app = AppTest.from_file(str(project_root / "app.py"), default_timeout=20)
    home_app.run()
    assert not home_app.exception

    home_app.switch_page("pages/1_Analyze_Image.py").run()
    assert not home_app.exception
