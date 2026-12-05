"""Application configuration and default runtime settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _parse_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value.strip())
    except ValueError:
        return default


def _load_dotenv_file(env_path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE lines from an optional .env file without mutating os.environ."""
    parsed: dict[str, str] = {}
    if not env_path.is_file():
        return parsed
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        parsed[key.strip()] = value.strip().strip('"').strip("'")
    return parsed


@dataclass(frozen=True)
class AppSettings:
    """Centralized immutable configuration for local analysis pipelines."""

    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )
    app_env: str = "development"
    device: str = "auto"

    max_image_size_mb: int = 20
    max_video_size_mb: int = 250
    max_video_duration_sec: int = 180

    supported_image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    supported_video_extensions: tuple[str, ...] = (".mp4", ".avi", ".mov")

    default_inference_size: int = 640
    default_confidence_threshold: float = 0.25
    default_frame_sample_fast: int = 2
    default_frame_sample_balanced: int = 1

    action_window_size: int = 30
    action_confidence_threshold: float = 0.45
    action_min_valid_frames: int = 12

    delete_raw_uploads_after_processing: bool = True

    artifacts_dir: Path = field(default=None)  # type: ignore[assignment]
    models_dir: Path = field(default=None)  # type: ignore[assignment]
    data_dir: Path = field(default=None)  # type: ignore[assignment]
    database_path: Path = field(default=None)  # type: ignore[assignment]
    action_checkpoint_path: Path = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        root = Path(self.project_root)
        object.__setattr__(self, "project_root", root)
        if self.artifacts_dir is None:
            object.__setattr__(self, "artifacts_dir", root / "artifacts")
        elif not Path(self.artifacts_dir).is_absolute():
            object.__setattr__(self, "artifacts_dir", root / self.artifacts_dir)

        if self.models_dir is None:
            object.__setattr__(self, "models_dir", root / "models")
        elif not Path(self.models_dir).is_absolute():
            object.__setattr__(self, "models_dir", root / self.models_dir)

        if self.data_dir is None:
            object.__setattr__(self, "data_dir", root / "data")
        elif not Path(self.data_dir).is_absolute():
            object.__setattr__(self, "data_dir", root / self.data_dir)

        if self.database_path is None:
            object.__setattr__(
                self, "database_path", Path(self.artifacts_dir) / "jobs.db"
            )
        elif not Path(self.database_path).is_absolute():
            object.__setattr__(self, "database_path", root / self.database_path)

        if self.action_checkpoint_path is None:
            object.__setattr__(
                self, "action_checkpoint_path", Path(self.models_dir) / "stgcn_actions.pt"
            )
        elif not Path(self.action_checkpoint_path).is_absolute():
            object.__setattr__(
                self, "action_checkpoint_path", root / self.action_checkpoint_path
            )

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "AppSettings":
        """Create settings from environment variables with optional .env fallback."""
        root = (
            Path(project_root)
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        file_values = _load_dotenv_file(root / ".env")

        def get_val(key: str) -> str | None:
            return os.environ.get(key, file_values.get(key))

        artifacts_raw = get_val("ARTIFACTS_DIR")
        models_raw = get_val("MODELS_DIR")
        db_raw = get_val("DATABASE_PATH")

        return cls(
            project_root=root,
            app_env=get_val("APP_ENV") or "development",
            device=get_val("APP_DEVICE") or "auto",
            max_image_size_mb=_parse_int(get_val("MAX_IMAGE_SIZE_MB"), 20),
            max_video_size_mb=_parse_int(get_val("MAX_VIDEO_SIZE_MB"), 250),
            max_video_duration_sec=_parse_int(get_val("MAX_VIDEO_DURATION_SEC"), 180),
            default_inference_size=_parse_int(get_val("DEFAULT_INFERENCE_SIZE"), 640),
            default_confidence_threshold=_parse_float(
                get_val("DEFAULT_CONFIDENCE_THRESHOLD"), 0.25
            ),
            default_frame_sample_fast=_parse_int(
                get_val("DEFAULT_FRAME_SAMPLE_FAST"), 2
            ),
            default_frame_sample_balanced=_parse_int(
                get_val("DEFAULT_FRAME_SAMPLE_BALANCED"), 1
            ),
            delete_raw_uploads_after_processing=_parse_bool(
                get_val("DELETE_RAW_UPLOADS_AFTER_PROCESSING"), True
            ),
            artifacts_dir=Path(artifacts_raw) if artifacts_raw else None,  # type: ignore[arg-type]
            models_dir=Path(models_raw) if models_raw else None,  # type: ignore[arg-type]
            database_path=Path(db_raw) if db_raw else None,  # type: ignore[arg-type]
        )


def get_settings() -> AppSettings:
    """Return application settings resolved from the environment."""
    return AppSettings.from_env()
