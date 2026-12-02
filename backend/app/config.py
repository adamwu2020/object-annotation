"""Runtime configuration, read from environment variables (prefix ``ANNOTATOR_``)."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"ANNOTATOR_{name}", default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT_DIR / "data"))))
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", ""))
    # Secret used to sign auth tokens and pre-signed file URLs. Persisted in data_dir if not given.
    secret_key: str = field(default_factory=lambda: _env("SECRET_KEY", ""))
    admin_password: str = field(default_factory=lambda: _env("ADMIN_PASSWORD", "admin"))
    token_ttl_hours: int = field(default_factory=lambda: int(_env("TOKEN_TTL_HOURS", "12")))
    file_url_ttl_seconds: int = field(default_factory=lambda: int(_env("FILE_URL_TTL", "900")))
    lease_minutes: int = field(default_factory=lambda: int(_env("LEASE_MINUTES", "10")))
    # Default detector for new projects: "yolo", "yolo_world", "ensemble" or "mock".
    default_detector: str = field(default_factory=lambda: _env("DETECTOR", "yolo"))
    yolo_weights: str = field(default_factory=lambda: _env("YOLO_WEIGHTS", "yolo11n.pt"))
    yolo_world_weights: str = field(default_factory=lambda: _env("YOLO_WORLD_WEIGHTS", "yolov8s-worldv2.pt"))
    inference_imgsz: int = field(default_factory=lambda: int(_env("INFERENCE_IMGSZ", "640")))
    inference_batch: int = field(default_factory=lambda: int(_env("INFERENCE_BATCH", "16")))
    device: str = field(default_factory=lambda: _env("DEVICE", ""))  # "" = auto (cuda > mps > cpu)
    run_jobs_inline: bool = field(default_factory=lambda: _env("RUN_JOBS_INLINE", "0") == "1")
    # Production mode (set in the Docker image): refuse insecure defaults.
    production: bool = field(default_factory=lambda: _env("PRODUCTION", "0") == "1")
    login_max_failures: int = field(default_factory=lambda: int(_env("LOGIN_MAX_FAILURES", "10")))
    login_window_seconds: int = field(default_factory=lambda: int(_env("LOGIN_WINDOW_SECONDS", "900")))
    # Public self-service sign-up of new organizations.
    allow_registration: bool = field(default_factory=lambda: _env("ALLOW_REGISTRATION", "1") == "1")
    registrations_per_ip_per_hour: int = field(default_factory=lambda: int(_env("REGISTRATIONS_PER_IP_PER_HOUR", "5")))

    def __post_init__(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not self.database_url:
            self.database_url = f"sqlite:///{self.data_dir / 'annotator.db'}"
        if not self.secret_key:
            key_file = self.data_dir / ".secret_key"
            if key_file.exists():
                self.secret_key = key_file.read_text().strip()
            else:
                self.secret_key = secrets.token_hex(32)
                key_file.write_text(self.secret_key)
                key_file.chmod(0o600)

    @property
    def storage_dir(self) -> Path:
        return self.data_dir / "storage"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings(settings: Settings | None = None) -> None:
    """Used by tests to swap configuration."""
    global _settings
    _settings = settings
