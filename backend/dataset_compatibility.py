"""Compatibilidad verificable entre modelos persistidos y snapshots históricos.

Un snapshot nuevo no es automáticamente incompatible con un modelo anterior:
puede ser una extensión append-only que conserva exactamente las observaciones
que se utilizaron para entrenar. Este módulo compara ese subconjunto y también
valida el esquema de features y el preprocesamiento persistido.

La compatibilidad nunca se decide por el símbolo, por la fecha final ni por el
nombre de una carpeta. Cuando faltan evidencias, el resultado es
``not_demonstrable`` y el agente debe abstenerse.
"""
from __future__ import annotations

from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_features import FEATURE_NAMES, build_feature_samples, feature_schema
from temporal_data import TemporalDataIntegrityError, TemporalDataset, load_temporal_dataset_snapshot


COMPATIBILITY_SCHEMA_VERSION = "model-snapshot-compatibility-v1"


def _normalise(value: Any) -> Any:
    """Convert numeric and mapping values to stable JSON-compatible values."""

    if isinstance(value, Mapping):
        return {str(key): _normalise(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    if isinstance(value, float):
        return format(value, ".17g")
    if hasattr(value, "as_tuple") and value.__class__.__name__ == "Decimal":
        return format(value, "f")
    return value


def canonical(value: Any) -> str:
    return json.dumps(_normalise(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha256_payload(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def snapshot_reference(dataset: TemporalDataset) -> dict[str, Any]:
    metadata = dataset.metadata
    return {
        "dataset_id": metadata.get("dataset_id"),
        "dataset_version": metadata.get("dataset_version"),
        "schema_version": metadata.get("schema_version", metadata.get("dataset_version")),
        "sha256": metadata.get("sha256"),
        "content_sha256": metadata.get("content_sha256"),
        "raw_bars_sha256": metadata.get("raw_bars_sha256"),
        "corporate_actions_sha256": metadata.get("corporate_actions_sha256"),
        "first_date": metadata.get("first_date"),
        "last_date": metadata.get("last_date"),
        "as_of": metadata.get("as_of"),
        "captured_at_utc": metadata.get("captured_at_utc"),
    }


def _date_string(value: object) -> str:
    return date.fromisoformat(str(value)[:10]).isoformat()


def _dataset_first_date(dataset: TemporalDataset) -> str:
    return str(dataset.metadata.get("first_date") or (dataset.rows[0]["date"] if dataset.rows else ""))


def _dataset_last_date(dataset: TemporalDataset) -> str:
    return str(dataset.metadata.get("last_date") or (dataset.rows[-1]["date"] if dataset.rows else ""))


def _source_row(row: Mapping[str, Any], symbols: Sequence[str]) -> dict[str, Any]:
    prices = row.get("prices") if isinstance(row.get("prices"), Mapping) else {}
    volumes = row.get("volumes") if isinstance(row.get("volumes"), Mapping) else {}
    return {
        "date": _date_string(row.get("date")),
        "prices": {symbol: prices.get(symbol) for symbol in sorted(symbols)},
        "volumes": {symbol: volumes.get(symbol) for symbol in sorted(symbols)},
    }


def raw_input_fingerprint(
    dataset: TemporalDataset,
    *,
    end_date: str,
    symbols: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fingerprint only raw inputs available up to ``end_date``.

    The complete warm-up history is included because a feature at the start of
    the development period may depend on earlier sessions. Corporate actions
    after the cutoff are deliberately excluded and therefore may be appended.
    """

    selected_symbols = tuple(sorted(str(symbol).upper() for symbol in (symbols or dataset.symbols.keys())))
    cutoff = _date_string(end_date)
    rows = [
        _source_row(row, selected_symbols)
        for row in dataset.rows
        if _date_string(row.get("date")) <= cutoff
    ]
    events = [
        dict(event)
        for event in dataset.events
        if _date_string(event.get("ex_date")) <= cutoff
        and str(event.get("symbol", "")).upper() in selected_symbols
    ]
    events = sorted(events, key=lambda item: (str(item.get("ex_date")), str(item.get("id"))))
    payload = {
        "schema": COMPATIBILITY_SCHEMA_VERSION,
        "cutoff": cutoff,
        "symbols": list(selected_symbols),
        "rows": rows,
        "events": events,
    }
    return {
        "fingerprint": sha256_payload(payload),
        "cutoff": cutoff,
        "rows": len(rows),
        "events": len(events),
        "symbols": list(selected_symbols),
    }


def feature_records_fingerprint(records: Sequence[Mapping[str, Any]]) -> str:
    return sha256_payload({"schema": COMPATIBILITY_SCHEMA_VERSION, "records": list(records)})


def _sample_record(sample: Any) -> dict[str, Any]:
    return {
        "date": str(sample.date),
        "target_date": str(sample.target_date),
        "features": {name: float(sample.features[name]) for name in FEATURE_NAMES},
        "target_return": float(sample.target_return),
        "target_label": str(sample.target_label),
    }


def supervised_training_evidence(dataset: TemporalDataset, metadata: Mapping[str, Any]) -> dict[str, Any]:
    periods = metadata.get("periods")
    target = metadata.get("target")
    symbol = str(metadata.get("symbol", "")).upper()
    if not isinstance(periods, Mapping) or not isinstance(periods.get("development"), Mapping):
        raise ValueError("Faltan los periodos de entrenamiento del modelo.")
    if not isinstance(target, Mapping):
        raise ValueError("Faltan los umbrales de etiquetas del modelo.")
    development = periods["development"]
    end_date = _date_string(development.get("end_date"))
    start_date = _date_string(development.get("start_date"))
    buy_threshold = float(target["buy_threshold"])
    sell_threshold = float(target["sell_threshold"])
    samples = build_feature_samples(
        dataset,
        symbol,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
    )
    selected = [sample for sample in samples if sample.date <= end_date and sample.target_date <= end_date]
    training_meta = metadata.get("training") if isinstance(metadata.get("training"), Mapping) else {}
    window_sessions = training_meta.get("training_window_sessions")
    if isinstance(window_sessions, int) and window_sessions > 0 and len(selected) > window_sessions:
        selected = selected[-window_sessions:]
    records = [_sample_record(sample) for sample in selected]
    counts = Counter(str(sample.target_label) for sample in selected)
    class_counts = {label: counts.get(label, 0) for label in ("BUY", "SELL", "HOLD")}
    return {
        "symbol": symbol,
        "start_date": start_date,
        "end_date": end_date,
        "rows": len(selected),
        "class_counts": class_counts,
        "sample_fingerprint": feature_records_fingerprint(records),
        "raw_input": raw_input_fingerprint(dataset, end_date=end_date, symbols=[symbol]),
    }


def _preprocessor_summary(model: Any, payload: Mapping[str, Any], feature_names: Sequence[str]) -> dict[str, Any]:
    if not isinstance(model, Pipeline):
        raise ValueError("El artefacto no contiene un Pipeline sklearn.")
    if list(payload.get("feature_names", [])) != list(feature_names):
        raise ValueError("El esquema de features del artefacto no coincide.")
    scaler = model.named_steps.get("scaler")
    if not isinstance(scaler, StandardScaler):
        raise ValueError("El modelo no conserva un StandardScaler compatible.")
    classifier = model.named_steps.get("classifier")
    if not isinstance(classifier, LogisticRegression):
        raise ValueError("El clasificador persistido no es LogisticRegression.")
    summary = {
        "pipeline": type(model).__module__ + "." + type(model).__name__,
        "feature_names": list(feature_names),
        "scaler": {
            "type": type(scaler).__module__ + "." + type(scaler).__name__,
            "with_mean": scaler.with_mean,
            "with_std": scaler.with_std,
            "n_features_in_": int(getattr(scaler, "n_features_in_", -1)),
            "mean_": getattr(scaler, "mean_", []).tolist(),
            "scale_": getattr(scaler, "scale_", []).tolist(),
            "var_": getattr(scaler, "var_", []).tolist(),
        },
        "classifier": {
            "type": type(classifier).__module__ + "." + type(classifier).__name__,
            "classes_": getattr(classifier, "classes_", []).tolist(),
            "C": float(classifier.C),
            "max_iter": int(classifier.max_iter),
            "random_state": classifier.random_state,
        },
    }
    return {"fingerprint": sha256_payload(summary), "summary": summary}


def _result(
    *,
    status: str,
    reason_code: str,
    reason: str,
    metadata: Mapping[str, Any],
    inference_dataset: TemporalDataset,
    checks: Mapping[str, Any],
    training_dataset: TemporalDataset | None = None,
) -> dict[str, Any]:
    relation = None
    if training_dataset is not None:
        relation = "same_snapshot" if training_dataset.metadata.get("dataset_id") == inference_dataset.metadata.get("dataset_id") else "append_only_candidate"
    return {
        "compatibility_schema": COMPATIBILITY_SCHEMA_VERSION,
        "status": status,
        "compatible": status == "compatible",
        "reason_code": reason_code,
        "reason": reason,
        "model": {
            "model_id": metadata.get("model_id"),
            "model_version": metadata.get("model_version"),
            "model_type": metadata.get("model_type"),
            "symbol": metadata.get("symbol"),
            "training_dataset_id": metadata.get("dataset_id"),
            "training_dataset_sha256": metadata.get("dataset_sha256"),
        },
        "training_dataset": snapshot_reference(training_dataset) if training_dataset is not None else None,
        "inference_dataset": snapshot_reference(inference_dataset),
        "dataset_relation": relation,
        "checks": dict(checks),
        "automatic_retraining": False,
        "incremental_inference": status == "compatible",
    }


def _load_training_dataset(metadata: Mapping[str, Any]) -> TemporalDataset:
    dataset_id = str(metadata.get("dataset_id") or "")
    if not dataset_id:
        raise ValueError("El modelo no declara el snapshot de entrenamiento.")
    return load_temporal_dataset_snapshot(dataset_id)


def _training_dataset_or_same(metadata: Mapping[str, Any], inference_dataset: TemporalDataset) -> TemporalDataset:
    """Use the exact inference object only when its identity is identical.

    This also supports callers that explicitly pass an immutable in-memory
    dataset (for example a controlled test fixture) without weakening the
    production rule for different snapshot IDs.
    """

    try:
        return _load_training_dataset(metadata)
    except (OSError, ValueError, TemporalDataIntegrityError):
        if (
            str(metadata.get("dataset_id")) == str(inference_dataset.metadata.get("dataset_id"))
            and str(metadata.get("dataset_sha256")) == str(inference_dataset.metadata.get("sha256"))
        ):
            return inference_dataset
        raise


def check_logistic_compatibility(
    *,
    metadata: Mapping[str, Any],
    model: Any,
    payload: Mapping[str, Any],
    inference_dataset: TemporalDataset,
) -> dict[str, Any]:
    """Check whether a persisted LogisticRegression can infer incrementally."""

    required = ("model_id", "model_version", "dataset_id", "dataset_sha256", "symbol", "periods", "target", "feature_schema", "training")
    missing = [field for field in required if metadata.get(field) in (None, "")]
    if missing:
        return _result(
            status="not_demonstrable",
            reason_code="missing_model_metadata",
            reason="Faltan metadatos necesarios para reconstruir exactamente el subconjunto de entrenamiento: " + ", ".join(missing),
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks={"missing_metadata": missing},
        )
    checks: dict[str, Any] = {}
    expected_schema = feature_schema()
    checks["feature_schema"] = {
        "match": metadata.get("feature_schema") == expected_schema,
        "stored": metadata.get("feature_schema"),
        "current": expected_schema,
        "fingerprint": sha256_payload(expected_schema),
    }
    if not checks["feature_schema"]["match"]:
        return _result(
            status="incompatible",
            reason_code="feature_schema_changed",
            reason="El esquema de características persistido no coincide con el esquema actual.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks=checks,
        )
    try:
        preprocessing = _preprocessor_summary(model, payload, FEATURE_NAMES)
    except (AttributeError, TypeError, ValueError) as exc:
        checks["preprocessing"] = {"match": False, "reason": str(exc)}
        return _result(
            status="incompatible",
            reason_code="preprocessing_incompatible",
            reason="El scaler o el pipeline persistido no es compatible con la inferencia incremental.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks=checks,
        )
    checks["preprocessing"] = {"match": True, **preprocessing}
    scaler_summary = preprocessing["summary"]["scaler"]
    classifier_summary = preprocessing["summary"]["classifier"]
    hyperparameters = metadata.get("hyperparameters") or {}
    preprocessing_configuration_match = (
        scaler_summary["with_mean"] is True
        and scaler_summary["with_std"] is True
        and scaler_summary["n_features_in_"] == len(FEATURE_NAMES)
        and float(classifier_summary["C"]) == float(hyperparameters.get("C", classifier_summary["C"]))
        and int(classifier_summary["max_iter"]) == int(hyperparameters.get("max_iter", classifier_summary["max_iter"]))
    )
    checks["preprocessing"]["configuration_match"] = preprocessing_configuration_match
    if not preprocessing_configuration_match:
        checks["preprocessing"]["match"] = False
        return _result(
            status="incompatible",
            reason_code="preprocessing_configuration_changed",
            reason="La configuración del StandardScaler o del clasificador persistido no coincide con la registrada.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks=checks,
        )
    try:
        training_dataset = _training_dataset_or_same(metadata, inference_dataset)
        original = supervised_training_evidence(training_dataset, metadata)
        current = supervised_training_evidence(inference_dataset, metadata)
    except (OSError, ValueError, TemporalDataIntegrityError, KeyError, TypeError) as exc:
        return _result(
            status="not_demonstrable",
            reason_code="training_snapshot_unavailable",
            reason="No se pudo reconstruir de forma verificable el snapshot de entrenamiento conservado.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks={**checks, "error_type": type(exc).__name__},
        )
    checks["training_snapshot_hash"] = {
        "match_model_metadata": training_dataset.metadata.get("sha256") == metadata.get("dataset_sha256"),
        "stored": metadata.get("dataset_sha256"),
        "reconstructed": training_dataset.metadata.get("sha256"),
    }
    checks["raw_training_inputs"] = {
        "match": original["raw_input"]["fingerprint"] == current["raw_input"]["fingerprint"],
        "training": original["raw_input"],
        "inference_projection": current["raw_input"],
    }
    checks["training_samples"] = {
        "match": original["sample_fingerprint"] == current["sample_fingerprint"],
        "training": original,
        "inference_projection": current,
        "metadata_rows_match": int(metadata["training"].get("rows", -1)) == original["rows"],
        "metadata_class_counts_match": dict(metadata["training"].get("class_counts", {})) == original["class_counts"],
    }
    stored_compatibility = metadata.get("compatibility") if isinstance(metadata.get("compatibility"), Mapping) else {}
    if stored_compatibility:
        checks["stored_fingerprints"] = {
            "raw_training_inputs_match": stored_compatibility.get("training_raw_input_fingerprint") == original["raw_input"]["fingerprint"],
            "training_samples_match": stored_compatibility.get("training_sample_fingerprint") == original["sample_fingerprint"],
        }
    checks["inference_window"] = {
        "contains_training_end": _dataset_last_date(inference_dataset) >= original["end_date"]
        and _dataset_first_date(inference_dataset) <= original["start_date"],
        "new_sessions": _dataset_last_date(inference_dataset) > _dataset_last_date(training_dataset),
    }
    if not checks["training_snapshot_hash"]["match_model_metadata"]:
        return _result(
            status="not_demonstrable",
            reason_code="training_snapshot_hash_mismatch",
            reason="El hash del snapshot conservado no coincide con el hash declarado por el modelo.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks=checks,
            training_dataset=training_dataset,
        )
    if stored_compatibility and not all(checks["stored_fingerprints"].values()):
        return _result(
            status="not_demonstrable",
            reason_code="stored_training_fingerprint_mismatch",
            reason="Los fingerprints registrados por el modelo no coinciden con su snapshot original conservado.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks=checks,
            training_dataset=training_dataset,
        )
    if not checks["raw_training_inputs"]["match"] or not checks["training_samples"]["match"]:
        return _result(
            status="incompatible",
            reason_code="historical_revision",
            reason="El subconjunto histórico utilizado para entrenar cambió en el snapshot de inferencia.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks=checks,
            training_dataset=training_dataset,
        )
    if not checks["training_samples"]["metadata_rows_match"] or not checks["training_samples"]["metadata_class_counts_match"]:
        return _result(
            status="not_demonstrable",
            reason_code="training_metadata_inconsistent",
            reason="Los metadatos del modelo no coinciden con las muestras reconstruidas del snapshot original.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks=checks,
            training_dataset=training_dataset,
        )
    if not checks["inference_window"]["contains_training_end"]:
        return _result(
            status="incompatible",
            reason_code="inference_window_incomplete",
            reason="El snapshot de inferencia no contiene todo el periodo utilizado durante el entrenamiento.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks=checks,
            training_dataset=training_dataset,
        )
    return _result(
        status="compatible",
        reason_code="append_only_training_projection_verified",
        reason="La proyección histórica de entrenamiento, el esquema y el preprocesamiento coinciden; las sesiones nuevas son posteriores.",
        metadata=metadata,
        inference_dataset=inference_dataset,
        checks=checks,
        training_dataset=training_dataset,
    )


def check_regime_compatibility(
    *,
    metadata: Mapping[str, Any],
    payload: Mapping[str, Any],
    artifact_path: Path,
    inference_dataset: TemporalDataset,
) -> dict[str, Any]:
    """Check incremental compatibility for the persisted GaussianMixture."""

    required = ("model_id", "model_version", "dataset_id", "dataset_sha256", "periods", "feature_schema", "training")
    missing = [field for field in required if metadata.get(field) in (None, "")]
    if missing:
        return _result(
            status="not_demonstrable",
            reason_code="missing_model_metadata",
            reason="Faltan metadatos necesarios para reconstruir el entrenamiento GMM: " + ", ".join(missing),
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks={"missing_metadata": missing},
        )
    try:
        from market_regime import FEATURE_NAMES as REGIME_FEATURE_NAMES, build_feature_observations, feature_schema as regime_schema

        training_dataset = _training_dataset_or_same(metadata, inference_dataset)
        model_schema = regime_schema()
        schema_match = metadata.get("feature_schema") == model_schema
        stored_features = list(payload.get("feature_names", []))
        feature_names_match = stored_features == list(REGIME_FEATURE_NAMES)
        scaler = payload.get("scaler")
        model = payload.get("model")
        preprocessor_match = (
            isinstance(scaler, StandardScaler)
            and isinstance(model, GaussianMixture)
            and feature_names_match
            and scaler.with_mean is True
            and scaler.with_std is True
            and int(getattr(scaler, "n_features_in_", -1)) == len(REGIME_FEATURE_NAMES)
        )
        if not schema_match or not preprocessor_match:
            return _result(
                status="incompatible",
                reason_code="feature_or_preprocessing_changed",
                reason="El esquema de features o el preprocesamiento del GMM no coincide con el artefacto actual.",
                metadata=metadata,
                inference_dataset=inference_dataset,
                checks={
                    "feature_schema": {"match": schema_match, "stored": metadata.get("feature_schema"), "current": model_schema},
                    "preprocessing": {"match": preprocessor_match, "artifact_features": stored_features, "expected_features": list(REGIME_FEATURE_NAMES)},
                },
                training_dataset=training_dataset,
            )
        development_end = _date_string(metadata["periods"]["development"]["end_date"])
        development_start = _date_string(metadata["periods"]["development"]["start_date"])
        old_observations = [
            item for item in build_feature_observations(training_dataset, end_date=development_end)
            if development_start <= str(item["observed_through"]) <= development_end
        ]
        new_observations = [
            item for item in build_feature_observations(inference_dataset, end_date=development_end)
            if development_start <= str(item["observed_through"]) <= development_end
        ]
        old_fingerprint = feature_records_fingerprint(old_observations)
        new_fingerprint = feature_records_fingerprint(new_observations)
        old_raw = raw_input_fingerprint(training_dataset, end_date=development_end)
        new_raw = raw_input_fingerprint(inference_dataset, end_date=development_end)
        stored_training = metadata.get("training") or {}
        checks = {
            "feature_schema": {"match": schema_match, "fingerprint": sha256_payload(model_schema)},
            "preprocessing": {
                "match": preprocessor_match,
                "scaler_type": type(scaler).__module__ + "." + type(scaler).__name__,
                "model_type": type(model).__module__ + "." + type(model).__name__,
                "feature_names": stored_features,
            },
            "training_snapshot_hash": {
                "match_model_metadata": training_dataset.metadata.get("sha256") == metadata.get("dataset_sha256"),
                "stored": metadata.get("dataset_sha256"),
                "reconstructed": training_dataset.metadata.get("sha256"),
            },
            "raw_training_inputs": {"match": old_raw["fingerprint"] == new_raw["fingerprint"], "training": old_raw, "inference_projection": new_raw},
            "training_observations": {
                "match": old_fingerprint == new_fingerprint,
                "training_rows": len(old_observations),
                "inference_projection_rows": len(new_observations),
                "training_fingerprint": old_fingerprint,
                "inference_projection_fingerprint": new_fingerprint,
                "metadata_rows_match": int(stored_training.get("rows", -1)) == len(old_observations),
            },
            "inference_window": {
                "contains_training_end": _dataset_last_date(inference_dataset) >= development_end,
                "new_sessions": _dataset_last_date(inference_dataset) > _dataset_last_date(training_dataset),
            },
        }
        stored_compatibility = metadata.get("compatibility") if isinstance(metadata.get("compatibility"), Mapping) else {}
        if stored_compatibility:
            checks["stored_fingerprints"] = {
                "raw_training_inputs_match": stored_compatibility.get("training_raw_input_fingerprint") == old_raw["fingerprint"],
                "training_observations_match": stored_compatibility.get("training_observations_fingerprint") == old_fingerprint,
            }
        if not checks["training_snapshot_hash"]["match_model_metadata"]:
            status, code, reason = "not_demonstrable", "training_snapshot_hash_mismatch", "El hash del snapshot original no coincide con el hash declarado por el GMM."
        elif stored_compatibility and not all(checks["stored_fingerprints"].values()):
            status, code, reason = "not_demonstrable", "stored_training_fingerprint_mismatch", "Los fingerprints registrados por el GMM no coinciden con su snapshot original conservado."
        elif not checks["raw_training_inputs"]["match"] or not checks["training_observations"]["match"]:
            status, code, reason = "incompatible", "historical_revision", "Las barras o eventos corporativos del periodo de entrenamiento fueron revisados."
        elif not checks["training_observations"]["metadata_rows_match"]:
            status, code, reason = "not_demonstrable", "training_metadata_inconsistent", "Los metadatos del GMM no coinciden con las observaciones reconstruidas."
        elif not checks["inference_window"]["contains_training_end"]:
            status, code, reason = "incompatible", "inference_window_incomplete", "El snapshot de inferencia no contiene el periodo completo de entrenamiento."
        else:
            status, code, reason = "compatible", "append_only_training_projection_verified", "La proyección de observaciones GMM, el esquema y el scaler coinciden; las sesiones nuevas son posteriores."
        return _result(
            status=status,
            reason_code=code,
            reason=reason,
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks=checks,
            training_dataset=training_dataset,
        )
    except (OSError, ValueError, TemporalDataIntegrityError, KeyError, TypeError, AttributeError) as exc:
        return _result(
            status="not_demonstrable",
            reason_code="training_snapshot_unavailable",
            reason="No se pudo reconstruir de forma verificable el snapshot de entrenamiento del GMM.",
            metadata=metadata,
            inference_dataset=inference_dataset,
            checks={"error_type": type(exc).__name__},
        )


def load_logistic_payload(model_id: str) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Load a model once and expose its payload for compatibility diagnostics."""

    from ml_agent import load_model
    metadata, model = load_model(model_id)
    from ml_store import artifact_path

    payload = joblib.load(artifact_path(model_id))
    if not isinstance(payload, dict):
        raise ValueError("Artefacto ML inválido.")
    return metadata, model, payload
