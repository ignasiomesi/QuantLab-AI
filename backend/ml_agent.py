"""Entrenamiento e inferencia del primer agente ML de QuantLab AI.

El modelo es regresión logística regularizada y se ajusta exclusivamente con
el periodo de desarrollo. La validación y la prueba final son informativas y
no se usan para seleccionar hiperparámetros.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Mapping, Sequence
from uuid import uuid4

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backtest import EVALUATION_PERIOD_KEYS, evaluation_periods
from dataset_compatibility import COMPATIBILITY_SCHEMA_VERSION, supervised_training_evidence
from ml_features import (
    DEFAULT_BUY_THRESHOLD,
    DEFAULT_SELL_THRESHOLD,
    FEATURE_NAMES,
    FeatureSample,
    build_feature_samples,
    feature_schema,
)
from ml_store import artifact_path, load_metadata, list_metadata, save_artifact, save_metadata
from temporal_data import TEMPORAL_DATASET_KEY, load_temporal_dataset


MODEL_VERSION = "logistic-regression-v1"
RANDOM_STATE = 42
DEFAULT_C = 1.0
DEFAULT_MAX_ITER = 1000


def _period_lookup(dataset_rows: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {str(item["key"]): item for item in evaluation_periods(dataset_rows)}


def _samples_for_period(samples: Sequence[FeatureSample], period: Mapping[str, object]) -> list[FeatureSample]:
    start = str(period["start_date"])
    end = str(period["end_date"])
    return [sample for sample in samples if start <= sample.date <= end and sample.target_date <= end]


def _purged_training_samples(samples: Sequence[FeatureSample], period: Mapping[str, object]) -> tuple[list[FeatureSample], int]:
    end = str(period["end_date"])
    selected = [sample for sample in samples if sample.date <= end and sample.target_date <= end]
    purged = sum(sample.date <= end < sample.target_date for sample in samples)
    return selected, purged


def _matrix(samples: Sequence[FeatureSample]) -> tuple[list[list[float]], list[str]]:
    return [[sample.features[name] for name in FEATURE_NAMES] for sample in samples], [sample.target_label for sample in samples]


def _metrics(model: Pipeline, samples: Sequence[FeatureSample]) -> dict[str, object]:
    if not samples:
        return {"rows": 0, "accuracy": None, "balanced_accuracy": None, "f1_macro": None}
    matrix, labels = _matrix(samples)
    predicted = model.predict(matrix)
    return {
        "rows": len(samples),
        "accuracy": round(float(accuracy_score(labels, predicted)), 10),
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, predicted)), 10),
        "f1_macro": round(float(f1_score(labels, predicted, average="macro", zero_division=0)), 10),
    }


def _class_counts(samples: Sequence[FeatureSample]) -> dict[str, int]:
    counts = Counter(sample.target_label for sample in samples)
    return {label: counts.get(label, 0) for label in ("BUY", "SELL", "HOLD")}


def fit_model_in_memory(
    *,
    symbol: str,
    dataset: Any | None = None,
    buy_threshold: float = DEFAULT_BUY_THRESHOLD,
    sell_threshold: float = DEFAULT_SELL_THRESHOLD,
    c_value: float = DEFAULT_C,
    class_weight: str | Mapping[str, float] | None = None,
    training_window_sessions: int | None = None,
) -> tuple[dict[str, Any], Pipeline]:
    """Fit a logistic regression model strictly inside the development period without persisting."""

    if not 0.0001 <= c_value <= 100:
        raise ValueError("c_value debe estar entre 0.0001 y 100.")
    if symbol not in {"AAPL", "MSFT", "NVDA"}:
        raise ValueError("El agente ML solo admite AAPL, MSFT y NVDA en v0.3.3.")
    if training_window_sessions is not None and training_window_sessions < 30:
        raise ValueError("training_window_sessions debe ser al menos 30 sesiones.")

    loaded = dataset if dataset is not None else load_temporal_dataset()
    samples = build_feature_samples(
        loaded,
        symbol,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
    )
    periods = _period_lookup(loaded.rows)
    training_samples, purged_rows = _purged_training_samples(samples, periods["development"])
    if training_window_sessions is not None and len(training_samples) > training_window_sessions:
        training_samples = training_samples[-training_window_sessions:]
    validation_samples = _samples_for_period(samples, periods["validation"])
    test_samples = _samples_for_period(samples, periods["test"])
    if len(training_samples) < 30:
        raise ValueError("No hay suficientes observaciones de desarrollo para entrenar el agente.")
    labels = {sample.target_label for sample in training_samples}
    if len(labels) < 2:
        raise ValueError("El periodo de desarrollo solo contiene una clase; no se puede entrenar regresión logística.")

    matrix, targets = _matrix(training_samples)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=c_value, max_iter=DEFAULT_MAX_ITER, random_state=RANDOM_STATE, class_weight=class_weight)),
    ])
    model.fit(matrix, targets)
    model_id = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()
    hyperparameters: dict[str, Any] = {"C": c_value, "max_iter": DEFAULT_MAX_ITER}
    if class_weight is not None:
        hyperparameters["class_weight"] = class_weight
    training_info: dict[str, Any] = {
        "rows": len(training_samples),
        "class_counts": _class_counts(training_samples),
        "purged_rows": purged_rows,
    }
    if training_window_sessions is not None:
        training_info["training_window_sessions"] = training_window_sessions
        training_info["window_start_date"] = training_samples[0].date
        training_info["window_end_date"] = training_samples[-1].date
    metadata: dict[str, Any] = {
        "model_id": model_id,
        "model_version": MODEL_VERSION,
        "model_type": "sklearn.linear_model.LogisticRegression",
        "dataset": TEMPORAL_DATASET_KEY,
        "dataset_id": loaded.metadata["dataset_id"],
        "dataset_sha256": loaded.metadata["sha256"],
        "provider": loaded.metadata["provider"],
        "point_in_time_safe": loaded.metadata["point_in_time_safe"],
        "point_in_time_status": loaded.metadata["point_in_time_status"],
        "point_in_time_warning": loaded.metadata["point_in_time_warning"],
        "symbol": symbol,
        "trained_at_utc": now,
        "random_state": RANDOM_STATE,
        "hyperparameters": hyperparameters,
        "feature_schema": feature_schema(),
        "target": {
            "horizon_sessions": 1,
            "buy_threshold": buy_threshold,
            "sell_threshold": sell_threshold,
            "labels": ["BUY", "SELL", "HOLD"],
            "uses_future_only_for_label": True,
        },
        "periods": {
            key: {
                "start_date": value["start_date"],
                "end_date": value["end_date"],
            }
            for key, value in periods.items()
        },
        "training": training_info,
        "validation": _metrics(model, validation_samples),
        "test": {
            **_metrics(model, test_samples),
            "reserved_for_final_evaluation": True,
        },
        "confidence_calibrated": False,
        "artifacts": {"model": "model.joblib", "metadata": "metadata.json"},
    }
    return metadata, model


def train_model(
    *,
    symbol: str,
    buy_threshold: float = DEFAULT_BUY_THRESHOLD,
    sell_threshold: float = DEFAULT_SELL_THRESHOLD,
    c_value: float = DEFAULT_C,
    class_weight: str | Mapping[str, float] | None = None,
    training_window_sessions: int | None = None,
) -> dict[str, Any]:
    """Train and persist a model using only the development period."""

    dataset = load_temporal_dataset()
    metadata, model = fit_model_in_memory(
        symbol=symbol,
        dataset=dataset,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
        c_value=c_value,
        class_weight=class_weight,
        training_window_sessions=training_window_sessions,
    )
    training_evidence = supervised_training_evidence(dataset, metadata)
    metadata["compatibility"] = {
        "schema": COMPATIBILITY_SCHEMA_VERSION,
        "training_raw_input_fingerprint": training_evidence["raw_input"]["fingerprint"],
        "training_sample_fingerprint": training_evidence["sample_fingerprint"],
        "training_cutoff": training_evidence["end_date"],
    }
    save_artifact(str(metadata["model_id"]), {"model": model, "feature_names": list(FEATURE_NAMES)}, joblib.dump)
    save_metadata(str(metadata["model_id"]), metadata)
    return metadata


def model_metadata(model_id: str) -> dict[str, Any]:
    return load_metadata(model_id)


def available_models() -> list[dict[str, Any]]:
    return list_metadata()


def load_model(model_id: str) -> tuple[dict[str, Any], Pipeline]:
    metadata = load_metadata(model_id)
    path = artifact_path(model_id)
    if not path.is_file():
        raise FileNotFoundError("El artefacto del modelo no existe.")
    payload = joblib.load(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), Pipeline):
        raise ValueError("Artefacto ML inválido.")
    if payload.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("El esquema de características del modelo no coincide con la versión actual.")
    return metadata, payload["model"]


def predict(model: Pipeline, features: Mapping[str, float]) -> dict[str, Any]:
    vector = [[float(features[name]) for name in FEATURE_NAMES]]
    probabilities = model.predict_proba(vector)[0]
    classes = [str(value) for value in model.classes_]
    distribution = {label: 0.0 for label in ("BUY", "SELL", "HOLD")}
    distribution.update({label: round(float(probability), 10) for label, probability in zip(classes, probabilities)})
    action = str(model.predict(vector)[0])
    scaled = model.named_steps["scaler"].transform(vector)[0]
    classifier = model.named_steps["classifier"]
    class_index = classes.index(action)
    coefficients = classifier.coef_
    if len(coefficients) == 1:
        coefficient_row = coefficients[0] if class_index == 1 else -coefficients[0]
    else:
        coefficient_row = coefficients[class_index]
    contributions = sorted(
        (
            {
                "feature": name,
                "value": round(float(features[name]), 8),
                "contribution": round(float(value * coefficient), 8),
            }
            for name, value, coefficient in zip(FEATURE_NAMES, scaled, coefficient_row)
        ),
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )
    return {
        "action": action,
        "probabilities": distribution,
        "confidence": max(distribution.values()),
        "explanation": contributions[:3],
    }


def dataset_metadata_digest(metadata: Mapping[str, object]) -> str:
    canonical = json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
