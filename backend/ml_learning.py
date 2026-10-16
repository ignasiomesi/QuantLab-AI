"""Controlled learning and Champion/Challenger operations.

Candidate artefacts live outside ``backend/data/models`` so the existing
prospective cycle, which reads ``available_models()``, cannot consume them
accidentally.  Promotion changes only the registry state and never deploys a
candidate automatically.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backtest import LAB_FEE, LAB_SLIPPAGE
from ml_agent import DEFAULT_C, DEFAULT_MAX_ITER, DEFAULT_BUY_THRESHOLD, DEFAULT_SELL_THRESHOLD
from ml_features import FEATURE_NAMES, feature_schema
from ml_memory import (
    get_model_version,
    list_experiences,
    list_model_versions,
    register_model_version,
    save_model_comparison,
    sync_model_registry,
    update_model_lifecycle,
)


DEFAULT_CHALLENGER_DIR = Path(__file__).resolve().parent / "data" / "challengers"


class LearningDataError(ValueError):
    """The confirmed experience set is not sufficient or is unsafe."""


def challenger_root() -> Path:
    configured = Path(os.environ.get("QUANTLAB_CHALLENGER_DIR", str(DEFAULT_CHALLENGER_DIR)))
    return configured if configured.is_absolute() else Path(__file__).resolve().parent / configured


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_candidate(candidate_id: str, model: Pipeline, metadata: Mapping[str, Any]) -> tuple[Path, Path]:
    directory = challenger_root() / candidate_id
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / "model.joblib"
    metadata_path = directory / "metadata.json"
    temporary_artifact = directory / "model.joblib.tmp"
    temporary_metadata = directory / "metadata.json.tmp"
    joblib.dump({"model": model, "feature_names": list(FEATURE_NAMES)}, temporary_artifact)
    temporary_metadata.write_text(json.dumps(dict(metadata), indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temporary_artifact, artifact)
    os.replace(temporary_metadata, metadata_path)
    return artifact, metadata_path


def load_challenger(candidate_id: str) -> tuple[dict[str, Any], Pipeline]:
    version = get_model_version(candidate_id)
    if not version or version["role"] != "CHALLENGER":
        raise ValueError("Challenger no encontrado en el registro.")
    if version["lifecycle"] == "ROLLED_BACK":
        raise ValueError("El Challenger está marcado como rollback y no puede evaluarse.")
    directory = challenger_root() / candidate_id
    metadata_path = directory / "metadata.json"
    artifact = directory / "model.joblib"
    if not metadata_path.is_file() or not artifact.is_file():
        raise FileNotFoundError("El artefacto Challenger no existe.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload = joblib.load(artifact)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), Pipeline):
        raise ValueError("Artefacto Challenger inválido.")
    if payload.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("El esquema de características del Challenger no coincide.")
    if _file_digest(artifact) != version["artifact_sha256"]:
        raise ValueError("El hash del artefacto Challenger no coincide con el registro.")
    return metadata, payload["model"]


def _metrics(model: Pipeline, rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"rows": 0, "accuracy": None, "balanced_accuracy": None, "f1_macro": None}
    matrix = [[float(row["features"][name]) for name in FEATURE_NAMES] for row in rows]
    actual = [str(row["actual_label"]) for row in rows]
    predicted = model.predict(matrix)
    return {
        "rows": len(rows),
        "accuracy": round(float(accuracy_score(actual, predicted)), 10),
        "balanced_accuracy": round(float(balanced_accuracy_score(actual, predicted)), 10),
        "f1_macro": round(float(f1_score(actual, predicted, average="macro", zero_division=0)), 10),
    }


def _candidate_parent(symbol: str) -> dict[str, Any] | None:
    champions = [item for item in list_model_versions(role="CHAMPION", symbol=symbol) if item["lifecycle"] == "ACTIVE"]
    return champions[0] if champions else None


def train_challenger(
    *,
    symbol: str,
    min_samples: int = 30,
    c_value: float = DEFAULT_C,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train a candidate only from confirmed, chronologically safe experiences."""

    if symbol not in {"AAPL", "MSFT", "NVDA"}:
        raise LearningDataError("El Challenger solo admite AAPL, MSFT y NVDA.")
    if not 30 <= min_samples <= 10000:
        raise LearningDataError("min_samples debe estar entre 30 y 10000.")
    if not 0.0001 <= c_value <= 100:
        raise LearningDataError("c_value debe estar entre 0.0001 y 100.")
    sync_model_registry()
    experiences = list_experiences(1000, status="evaluated", symbol=symbol)
    safe: list[dict[str, Any]] = []
    excluded_test = 0
    invalid_temporal = 0
    for experience in experiences:
        if experience.get("test_previously_examined") or experience.get("evaluation_period") == "test":
            excluded_test += 1
            continue
        information_date = str(experience.get("information_date") or "")
        target_date = str(experience.get("target_date") or "")
        features = experience.get("features")
        if not information_date or not target_date or information_date >= target_date:
            invalid_temporal += 1
            continue
        if not isinstance(features, Mapping) or set(features) != set(FEATURE_NAMES):
            invalid_temporal += 1
            continue
        try:
            if not all(math.isfinite(float(features[name])) for name in FEATURE_NAMES):
                invalid_temporal += 1
                continue
        except (TypeError, ValueError):
            invalid_temporal += 1
            continue
        if str(experience.get("actual_label") or "") not in {"BUY", "SELL", "HOLD"}:
            continue
        safe.append(experience)
    safe.sort(key=lambda item: (str(item["target_date"]), str(item["experience_id"])))
    if len(safe) < min_samples:
        raise LearningDataError(
            f"No hay suficientes experiencias confirmadas y seguras para {symbol}: "
            f"{len(safe)} disponibles, {min_samples} requeridas; pendientes, prueba final excluida={excluded_test}, "
            f"temporales inválidas={invalid_temporal}."
        )
    dataset_ids = {str(item["dataset_id"]) for item in safe}
    if len(dataset_ids) != 1:
        raise LearningDataError("Las experiencias pertenecen a varios datasets; no se mezclan para entrenar un Challenger.")
    split = max(1, min(len(safe) - 1, int(len(safe) * 0.8)))
    training = safe[:split]
    validation = safe[split:]
    labels = {str(item["actual_label"]) for item in training}
    if len(labels) < 2:
        raise LearningDataError("Las experiencias de entrenamiento contienen una sola clase; no se crea el Challenger.")
    matrix = [[float(row["features"][name]) for name in FEATURE_NAMES] for row in training]
    target = [str(row["actual_label"]) for row in training]
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=c_value, max_iter=DEFAULT_MAX_ITER, random_state=random_state)),
    ])
    model.fit(matrix, target)
    parent = _candidate_parent(symbol)
    candidate_id = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "model_id": candidate_id,
        "model_role": "CHALLENGER",
        "lifecycle": "SHADOW",
        "model_version": "logistic-regression-v1-challenger",
        "model_type": "sklearn.linear_model.LogisticRegression",
        "symbol": symbol,
        "dataset": "HISTORICAL_RAW_PIT",
        "dataset_id": next(iter(dataset_ids)),
        "dataset_sha256": safe[0]["dataset_sha256"],
        "trained_at_utc": now,
        "random_state": random_state,
        "hyperparameters": {"C": c_value, "max_iter": DEFAULT_MAX_ITER},
        "feature_schema": feature_schema(),
        "target": {
            "labels": ["BUY", "SELL", "HOLD"],
            "uses_future_only_for_label": True,
            "buy_threshold": DEFAULT_BUY_THRESHOLD,
            "sell_threshold": DEFAULT_SELL_THRESHOLD,
        },
        "parent_model_id": parent["model_id"] if parent else None,
        "training": {
            "rows": len(training),
            "start_date": training[0]["information_date"],
            "end_date": training[-1]["target_date"],
            "experience_ids": [row["experience_id"] for row in training],
            "test_rows_excluded": excluded_test,
            "invalid_temporal_rows_excluded": invalid_temporal,
        },
        "validation": {
            **_metrics(model, validation),
            "start_date": validation[0]["information_date"] if validation else None,
            "end_date": validation[-1]["target_date"] if validation else None,
            "selection_policy": "validation only; test period is not used",
        },
        "test": {"rows": 0, "reserved_for_final_evaluation": True},
        "confidence_calibrated": False,
        "point_in_time_safe": False,
        "point_in_time_warning": "Las experiencias heredan las limitaciones point-in-time del dataset y de la disponibilidad del proveedor.",
        "notes": "Shadow-only Challenger; no lo consume el ciclo prospectivo y no sustituye al Champion automáticamente.",
    }
    artifact, metadata_path = _write_candidate(candidate_id, model, metadata)
    registered = register_model_version(
        metadata,
        role="CHALLENGER",
        lifecycle="SHADOW",
        artifact=artifact,
        notes=metadata["notes"],
    )
    registered["metadata_path"] = str(metadata_path)
    registered["training"] = metadata["training"]
    registered["validation"] = metadata["validation"]
    return {**metadata, "registry": registered}


def _result_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "model_id": result.get("model_id"),
        "model_version": result.get("model_version"),
        "symbol": result.get("symbol"),
        "evaluation_period": result.get("evaluation_period"),
        "metrics": result.get("metrics", {}),
        "predictive_metrics": result.get("predictive_metrics", {}),
        "evaluation_policy": result.get("evaluation_policy", {}),
    }


def compare_champion_challenger(*, challenger_id: str, champion_id: str | None = None, evaluation_period: str = "validation") -> dict[str, Any]:
    if evaluation_period != "validation":
        raise LearningDataError("La comparación seleccionable del Challenger solo usa validación; la prueba final permanece reservada.")
    challenger_metadata, challenger_model = load_challenger(challenger_id)
    if champion_id:
        champion = get_model_version(champion_id)
        if not champion or champion["role"] != "CHAMPION" or champion["symbol"] != challenger_metadata["symbol"]:
            raise LearningDataError("El Champion indicado no corresponde al símbolo del Challenger.")
    else:
        champion = _candidate_parent(str(challenger_metadata["symbol"]))
    if not champion:
        raise LearningDataError("No existe un Champion registrado para comparar.")
    from ml_backtest import run_ml_backtest
    from ml_agent import load_model

    champion_metadata, champion_model = load_model(str(champion["model_id"]))
    champion_result = run_ml_backtest(model_id=str(champion["model_id"]), evaluation_period=evaluation_period, metadata_override=champion_metadata, model_override=champion_model)
    challenger_result = run_ml_backtest(model_id=challenger_id, evaluation_period=evaluation_period, metadata_override=challenger_metadata, model_override=challenger_model)
    comparison = save_model_comparison({
        "champion_model_id": champion["model_id"],
        "challenger_model_id": challenger_id,
        "symbol": challenger_metadata["symbol"],
        "evaluation_period": evaluation_period,
        "champion_result": _result_summary(champion_result),
        "challenger_result": _result_summary(challenger_result),
        "selection_safe": True,
    })
    return {
        "mode": "PAPER_ONLY",
        "comparison": comparison,
        "champion": _result_summary(champion_result),
        "challenger": _result_summary(challenger_result),
        "promotion": "manual_only; comparison does not change the active Champion or prospective cycle",
        "limitations": ["Dataset point-in-time no demostrado completamente.", "La prueba final no se usa para seleccionar ni promover versiones."],
    }


def promote_challenger(challenger_id: str) -> dict[str, Any]:
    version = get_model_version(challenger_id)
    if not version or version["role"] != "CHALLENGER":
        raise LearningDataError("Challenger no encontrado.")
    return update_model_lifecycle(challenger_id, "PROMOTED_PENDING_DEPLOYMENT")


def rollback_version(model_id: str) -> dict[str, Any]:
    return update_model_lifecycle(model_id, "ROLLED_BACK")
