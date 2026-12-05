"""Pose skeleton, bounding box, keypoint, and side-by-side comparison rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from src.pose.schema import COCO_SKELETON_EDGES, PersonPose

# Color palette (BGR) cycling cleanly across multiple detected people.
_PERSON_COLORS: tuple[tuple[int, int, int], ...] = (
    (64, 210, 96),
    (255, 165, 45),
    (80, 175, 255),
    (220, 105, 240),
    (70, 225, 235),
)

_LIMB_COLOR = (240, 200, 60)
_LOW_CONF_COLOR = (130, 130, 130)


@dataclass(frozen=True)
class RenderOptions:
    """Configurable visual overlay flags for pose rendering."""

    draw_boxes: bool = True
    draw_skeleton: bool = True
    draw_keypoints: bool = True
    show_keypoint_names: bool = False
    show_confidence: bool = True


def draw_poses_on_image(
    image_bgr: np.ndarray,
    persons: Sequence[PersonPose],
    options: RenderOptions | None = None,
    *,
    person_labels: Sequence[str | None] | None = None,
    alert_track_ids: set[int] | None = None,
    review_banner: str | None = None,
) -> np.ndarray:
    """Return a copy of image_bgr annotated with boxes, skeletons, and keypoints."""
    opts = options or RenderOptions()
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    font_scale = max(0.42, min(0.75, width / 1280.0))
    thickness = max(1, int(round(width / 640.0)))

    for idx, person in enumerate(persons):
        is_alert = (
            alert_track_ids is not None
            and person.track_id is not None
            and person.track_id in alert_track_ids
        )
        color_idx = person.track_id if person.track_id is not None else idx
        color = (0, 60, 235) if is_alert else _PERSON_COLORS[color_idx % len(_PERSON_COLORS)]
        x1, y1, x2, y2 = [int(round(v)) for v in person.bbox_xyxy]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        if opts.draw_boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(2, thickness))
            id_text = f"Track #{person.track_id}" if person.track_id is not None else f"Person #{idx + 1}"
            posture_lbl = (
                person_labels[idx]
                if person_labels is not None and idx < len(person_labels)
                else None
            )
            if posture_lbl:
                id_text = f"{id_text} | {posture_lbl}"
            quality_tag = "" if person.pose_quality.is_usable else " [low quality]"
            if opts.show_confidence:
                header = f"{id_text} ({person.detection_confidence:.2f}){quality_tag}"
            else:
                header = f"{id_text}{quality_tag}"

            (tw, th), baseline = cv2.getTextSize(
                header, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness)
            )
            box_top = max(0, y1 - th - baseline - 6)
            cv2.rectangle(
                canvas,
                (x1, box_top),
                (min(width - 1, x1 + tw + 8), y1),
                color,
                -1,
            )
            cv2.putText(
                canvas,
                header,
                (x1 + 4, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (15, 15, 15),
                max(1, thickness),
                cv2.LINE_AA,
            )

        if opts.draw_skeleton:
            for joint_a, joint_b in COCO_SKELETON_EDGES:
                kp_a = person.keypoints.get(joint_a)
                kp_b = person.keypoints.get(joint_b)
                if kp_a is None or kp_b is None:
                    continue
                if not (kp_a.visible and kp_b.visible):
                    continue
                pt_a = (int(round(kp_a.x)), int(round(kp_a.y)))
                pt_b = (int(round(kp_b.x)), int(round(kp_b.y)))
                cv2.line(canvas, pt_a, pt_b, _LIMB_COLOR, max(2, thickness), cv2.LINE_AA)

        if opts.draw_keypoints:
            radius = max(3, thickness + 2)
            for kp in person.keypoints.values():
                if kp.x <= 0.0 and kp.y <= 0.0:
                    continue
                pt = (int(round(kp.x)), int(round(kp.y)))
                kp_color = color if kp.visible else _LOW_CONF_COLOR
                cv2.circle(canvas, pt, radius, kp_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, radius, (20, 20, 20), 1, cv2.LINE_AA)

                if opts.show_keypoint_names and kp.visible:
                    label = kp.name.replace("left_", "L_").replace("right_", "R_")
                    if opts.show_confidence:
                        label = f"{label}:{kp.confidence:.2f}"
                    cv2.putText(
                        canvas,
                        label,
                        (pt[0] + 5, pt[1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale * 0.72,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

    if review_banner:
        banner_h = max(28, int(round(height * 0.06)))
        cv2.rectangle(canvas, (0, 0), (width, banner_h), (0, 45, 210), -1)
        cv2.putText(
            canvas,
            review_banner,
            (10, int(banner_h * 0.72)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, font_scale * 0.9),
            (255, 255, 255),
            max(1, thickness),
            cv2.LINE_AA,
        )

    return canvas


def build_side_by_side_comparison(
    original_bgr: np.ndarray,
    annotated_bgr: np.ndarray,
    *,
    left_label: str = "Input Preview",
    right_label: str = "Pose Overlay",
) -> np.ndarray:
    """Create a labeled horizontal comparison canvas for image/frame inspection."""
    h, w = original_bgr.shape[:2]
    left = original_bgr.copy()
    right = annotated_bgr.copy()

    banner_h = max(28, int(round(h * 0.05)))
    font_scale = max(0.5, min(0.8, w / 960.0))

    for panel, title in ((left, left_label), (right, right_label)):
        cv2.rectangle(panel, (0, 0), (w, banner_h), (24, 24, 28), -1)
        cv2.putText(
            panel,
            title,
            (10, int(banner_h * 0.72)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    divider = np.full((h, 4, 3), 200, dtype=np.uint8)
    return np.hstack([left, divider, right])
