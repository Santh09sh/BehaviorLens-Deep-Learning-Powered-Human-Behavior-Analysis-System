"""Short CLI demo script running end-to-end image or video analysis and exports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.analysis_service import AnalysisService
from src.config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a quick local pose + behavior analysis demo and generate exports."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to an image (.jpg/.png) or video (.mp4/.avi/.mov). Defaults to ultralytics sample bus.jpg.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="Balanced",
        choices=["Fast", "Balanced"],
        help="Video preset when analyzing a video.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    service = AnalysisService(settings=settings)

    input_path = args.input
    if input_path is None:
        from ultralytics.utils import ASSETS

        input_path = Path(ASSETS) / "bus.jpg"

    suffix = input_path.suffix.lower()
    if suffix in settings.supported_image_extensions:
        res = service.analyze_image_bytes(input_path.read_bytes(), input_path.name)
        pdf_path = service.generate_pdf_report(res.job_id)
        summary = {
            "job_id": res.job_id,
            "mode": "image",
            "persons_detected": len(res.frame_analysis.persons),
            "posture_labels": [e.label for e in res.frame_analysis.events],
            "device": res.frame_analysis.inference_device,
            "annotated_image": str(res.annotated_image_path),
            "json_report": str(res.json_report_path),
            "csv_summary": str(res.csv_report_path),
            "pdf_report": str(pdf_path),
        }
    elif suffix in settings.supported_video_extensions:
        res_v = service.analyze_video_file(input_path, preset_name=args.preset)
        pdf_path = service.generate_pdf_report(res_v.job_id)
        summary = {
            "job_id": res_v.job_id,
            "mode": "video",
            "telemetry": res_v.telemetry,
            "annotated_video": str(res_v.annotated_video_path),
            "json_report": str(res_v.json_report_path),
            "csv_summary": str(res_v.csv_report_path),
            "pdf_report": str(pdf_path),
        }
    else:
        raise ValueError(f"Unsupported demo input extension '{suffix}'.")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
