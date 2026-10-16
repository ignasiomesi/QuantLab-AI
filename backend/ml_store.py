"""Registro local de artefactos ML; nunca contiene credenciales ni conexiones externas."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any


MODEL_ID_PATTERN = re.compile(r"^[a-f0-9-]{8,80}$")
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "data" / "models"


def model_root() -> Path:
    configured = Path(os.environ.get("QUANTLAB_MODEL_DIR", str(DEFAULT_MODEL_DIR)))
    return configured if configured.is_absolute() else Path(__file__).resolve().parent / configured


def validate_model_id(model_id: str) -> str:
    if not MODEL_ID_PATTERN.fullmatch(model_id):
        raise ValueError("Identificador de modelo inválido.")
    return model_id


def model_directory(model_id: str) -> Path:
    return model_root() / validate_model_id(model_id)


def metadata_path(model_id: str) -> Path:
    return model_directory(model_id) / "metadata.json"


def artifact_path(model_id: str) -> Path:
    return model_directory(model_id) / "model.joblib"


def save_metadata(model_id: str, metadata: dict[str, Any]) -> None:
    directory = model_directory(model_id)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "metadata.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temporary, metadata_path(model_id))


def save_artifact(model_id: str, artifact: object, dumper) -> None:
    directory = model_directory(model_id)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "model.joblib.tmp"
    dumper(artifact, temporary)
    os.replace(temporary, artifact_path(model_id))


def load_metadata(model_id: str) -> dict[str, Any]:
    path = metadata_path(model_id)
    if not path.is_file():
        raise FileNotFoundError("Modelo no encontrado.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Metadatos de modelo inválidos.")
    return payload


def list_metadata() -> list[dict[str, Any]]:
    root = model_root()
    if not root.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for directory in root.iterdir():
        if not directory.is_dir() or not (directory / "metadata.json").is_file():
            continue
        try:
            records.append(load_metadata(directory.name))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return sorted(records, key=lambda item: str(item.get("trained_at_utc", "")), reverse=True)
