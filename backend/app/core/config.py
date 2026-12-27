from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    secret_key: str = "change-this-to-a-long-random-string"
    access_token_expire_minutes: int = 720
    admin_username: str = "admin"
    admin_password: str = "admin12345"
    operator_username: str = "operator"
    operator_password: str = "operator12345"
    viewer_username: str = "viewer"
    viewer_password: str = "viewer12345"
    esp32_device_key: str = "dev-esp32-key-change-me"
    gemini_api_key: str = ""
    database_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'surveillance.db'}"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    config_path: str = "config/settings.yaml"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def resolved_config_path(self) -> Path:
        p = Path(self.config_path)
        return p if p.is_absolute() else PROJECT_ROOT / p


env_settings = EnvSettings()


class ConfigManager:
    """Thread-safe YAML configuration loader/saver editable from the UI."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self.reload()

    def reload(self) -> dict[str, Any]:
        with self._lock:
            if self.path.exists():
                with self.path.open("r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f) or {}
                self._data = loaded
            else:
                self._data = {}
            return copy.deepcopy(self._data)

    def get_all(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        with self._lock:
            node: Any = self._data
            for part in dotted_key.split("."):
                if isinstance(node, dict) and part in node:
                    node = node[part]
                else:
                    return default
            return copy.deepcopy(node)

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._deep_merge(self._data, patch)
            self._save_locked()
            return copy.deepcopy(self._data)

    def replace(self, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._data = copy.deepcopy(data)
            self._save_locked()
            return copy.deepcopy(self._data)

    def _deep_merge(self, target: dict[str, Any], patch: dict[str, Any]) -> None:
        for k, v in patch.items():
            if isinstance(v, dict) and isinstance(target.get(k), dict):
                self._deep_merge(target[k], v)
            else:
                target[k] = copy.deepcopy(v)

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self._data, f, sort_keys=False)

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else PROJECT_ROOT / p


config_manager = ConfigManager(env_settings.resolved_config_path)


def select_device(requested: str = "auto") -> str:
    """Resolve PyTorch compute device: auto prefers MPS on Apple Silicon, then CUDA, then CPU."""
    if requested and requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"
