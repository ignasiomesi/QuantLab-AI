"""Tercer agente: agrupación estadística de condiciones de mercado.

El agente usa un Gaussian Mixture Model (GMM) entrenado exclusivamente con
observaciones del periodo de desarrollo. No genera BUY/SELL/HOLD, no predice
precios y no se reentrena durante la inferencia.

Las características se construyen a partir de barras RAW y corrigen splits y
dividendos únicamente cuando el evento estaba disponible en la fecha de la
observación. Si esa condición no puede demostrarse, la observación se omite y
el agente se abstiene en lugar de fabricar un movimiento ajustado.
"""
from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from backtest import evaluation_periods
from dataset_compatibility import COMPATIBILITY_SCHEMA_VERSION, feature_records_fingerprint, raw_input_fingerprint
from multiagent_contract import MULTIAGENT_CONTRACT_VERSION
from temporal_data import TEMPORAL_DATASET_KEY, TemporalDataIntegrityError, event_available_on, load_temporal_dataset


REGIME_AGENT_ID = "market-regime"
REGIME_MODEL_VERSION = "gmm-regime-v1"
REGIME_MODEL_TYPE = "sklearn.mixture.GaussianMixture"
REGIME_AGENT_VERSION = "market-regime-agent-v0.4.4"
REGIME_RANDOM_STATE = 42
DEFAULT_COMPONENTS = 3
MIN_LOOKBACK = 21
MIN_TRAINING_OBSERVATIONS = 30
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "data" / "regime-models"
REGIME_SYMBOLS = ("AAPL", "MSFT", "NVDA")

FEATURE_NAMES = (
    "return_1d",
    "return_5d",
    "volatility_20d",
    "trend_persistence_10d",
    "volume_change_5d",
    "cross_asset_dispersion_5d",
    "cross_asset_correlation_20d",
    "uncertainty_index",
)


class MarketRegimeUnavailable(RuntimeError):
    """El modelo o las observaciones no permiten una inferencia segura."""

    def __init__(self, message: str, compatibility: dict[str, Any] | None = None):
        super().__init__(message)
        self.compatibility = compatibility


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def feature_schema() -> dict[str, Any]:
    return {
        "names": list(FEATURE_NAMES),
        "lookback_sessions": MIN_LOOKBACK,
        "uses_only_through_observed_session": True,
        "returns": "Raw close returns corrected for available split ratios and cash dividends.",
        "volatility": "Population standard deviation of the last 20 action-aware daily returns.",
        "trend_persistence": "Mean sign of the last 10 action-aware daily returns.",
        "volume_change": "Log change between current volume and the preceding five-session mean.",
        "cross_asset_features": "Computed over the observed AAPL/MSFT/NVDA universe only.",
    }


def _date(value: object) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _float_value(value: object) -> float | None:
    try:
        result = float(value)  # Decimal values from temporal_data are accepted.
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _row_value(row: Mapping[str, object], container_name: str, symbol: str) -> float | None:
    container = row.get(container_name)
    if not isinstance(container, Mapping):
        return None
    value = _float_value(container.get(symbol))
    return value if value is not None and value >= 0 else None


def _events_between(
    events: Sequence[Mapping[str, object]],
    symbol: str,
    previous_day: date,
    current_day: date,
) -> list[Mapping[str, object]]:
    selected = [
        event
        for event in events
        if str(event.get("symbol", "")).upper() == symbol
        and previous_day < _date(event.get("ex_date")) <= current_day
    ]
    return sorted(selected, key=lambda event: (str(event.get("ex_date")), 0 if event.get("action_type") == "split" else 1))


def _action_aware_return(
    previous_row: Mapping[str, object],
    current_row: Mapping[str, object],
    symbol: str,
    events: Sequence[Mapping[str, object]],
) -> tuple[float | None, list[str]]:
    previous_close = _row_value(previous_row, "prices", symbol)
    current_close = _row_value(current_row, "prices", symbol)
    if previous_close is None or current_close is None or previous_close <= 0 or current_close <= 0:
        return None, ["missing_price"]
    previous_day = _date(previous_row.get("date"))
    current_day = _date(current_row.get("date"))
    adjusted_current = current_close
    notes: list[str] = []
    for event in _events_between(events, symbol, previous_day, current_day):
        if not event_available_on(dict(event), current_day.isoformat()):
            return None, ["corporate_action_not_available_on_observation"]
        action_type = event.get("action_type")
        if action_type == "split":
            split_from = _float_value(event.get("split_from"))
            split_to = _float_value(event.get("split_to"))
            if split_from is None or split_to is None or split_from <= 0 or split_to <= 0:
                return None, ["invalid_split_event"]
            adjusted_current *= split_to / split_from
            notes.append("split_adjusted")
        elif action_type == "cash_dividend":
            cash_amount = _float_value(event.get("cash_amount"))
            if cash_amount is None or cash_amount < 0:
                return None, ["invalid_dividend_event"]
            # The dividend is expressed per share in the units of the ex-date.
            adjusted_current += cash_amount
            notes.append("dividend_adjusted")
    return adjusted_current / previous_close - 1.0, notes


def _return_history(
    rows: Sequence[Mapping[str, object]],
    symbol: str,
    events: Sequence[Mapping[str, object]],
) -> tuple[list[float | None], list[list[str]]]:
    values: list[float | None] = [None] * len(rows)
    notes: list[list[str]] = [[] for _ in rows]
    for index in range(1, len(rows)):
        values[index], notes[index] = _action_aware_return(rows[index - 1], rows[index], symbol, events)
    return values, notes


def _compound(values: Iterable[float]) -> float:
    result = 1.0
    for value in values:
        result *= 1.0 + value
    return result - 1.0


def _correlation(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_mean = mean(left)
    right_mean = mean(right)
    left_dev = [value - left_mean for value in left]
    right_dev = [value - right_mean for value in right]
    denominator = math.sqrt(sum(value * value for value in left_dev) * sum(value * value for value in right_dev))
    return sum(a * b for a, b in zip(left_dev, right_dev)) / denominator if denominator else 0.0


def _cross_correlation(return_histories: Mapping[str, Sequence[float | None]], start: int, end: int) -> float:
    pair_values: list[float] = []
    symbols = list(return_histories)
    for index, left_symbol in enumerate(symbols):
        for right_symbol in symbols[index + 1:]:
            left = return_histories[left_symbol][start:end]
            right = return_histories[right_symbol][start:end]
            if any(value is None for value in left) or any(value is None for value in right):
                continue
            pair_values.append(_correlation([float(value) for value in left], [float(value) for value in right]))
    return mean(pair_values) if pair_values else 0.0


def build_feature_observations(
    dataset: Any,
    *,
    end_date: str | date | None = None,
    min_lookback: int = MIN_LOOKBACK,
) -> list[dict[str, Any]]:
    """Construye observaciones sin usar ninguna fila posterior a su fecha."""

    rows = sorted(dataset.rows, key=lambda row: str(row.get("date")))
    if min_lookback < 5:
        raise ValueError("min_lookback debe ser al menos 5 sesiones.")
    cutoff = _date(end_date) if end_date is not None else None
    symbols = tuple(str(symbol) for symbol in getattr(dataset, "symbols", {}).keys()) or REGIME_SYMBOLS
    events = list(getattr(dataset, "events", []))
    histories: dict[str, list[float | None]] = {}
    notes_by_symbol: dict[str, list[list[str]]] = {}
    for symbol in symbols:
        histories[symbol], notes_by_symbol[symbol] = _return_history(rows, symbol, events)
    observations: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        current_day = _date(row.get("date"))
        if cutoff is not None and current_day > cutoff:
            break
        if index < min_lookback:
            continue
        if any(len(histories[symbol]) <= index for symbol in symbols):
            continue
        current_symbol_values = []
        for symbol in symbols:
            window = histories[symbol][index - min_lookback + 1:index + 1]
            if len(window) < min_lookback or any(value is None for value in window):
                current_symbol_values = []
                break
            current_symbol_values.append(symbol)
        if len(current_symbol_values) != len(symbols):
            continue

        cross_5d = []
        for symbol in symbols:
            last_five = histories[symbol][index - 4:index + 1]
            if any(value is None for value in last_five):
                cross_5d = []
                break
            cross_5d.append(_compound(float(value) for value in last_five))
        if len(cross_5d) != len(symbols):
            continue
        cross_dispersion = pstdev(cross_5d) if len(cross_5d) > 1 else 0.0
        cross_correlation = _cross_correlation(histories, index - min_lookback + 1, index + 1)
        shared_warnings = sorted({note for symbol in symbols for notes in notes_by_symbol[symbol][max(1, index - min_lookback + 1):index + 1] for note in notes})

        for symbol in symbols:
            recent = histories[symbol][index - min_lookback + 1:index + 1]
            last_five = recent[-5:]
            last_ten = recent[-10:]
            prices = [_row_value(rows[position], "prices", symbol) for position in range(index - 4, index + 1)]
            volumes = [_row_value(rows[position], "volumes", symbol) for position in range(index - 5, index + 1)]
            if any(value is None for value in recent) or any(value is None for value in prices) or any(value is None for value in volumes):
                continue
            trend = sum(1 if float(value) > 0 else -1 if float(value) < 0 else 0 for value in last_ten) / len(last_ten)
            volume_mean = mean(float(value) for value in volumes[:-1])
            volume_change = math.log((float(volumes[-1]) + 1.0) / (volume_mean + 1.0))
            volatility = pstdev(float(value) for value in recent)
            features = {
                "return_1d": float(recent[-1]),
                "return_5d": _compound(float(value) for value in last_five),
                "volatility_20d": volatility,
                "trend_persistence_10d": trend,
                "volume_change_5d": volume_change,
                "cross_asset_dispersion_5d": cross_dispersion,
                "cross_asset_correlation_20d": cross_correlation,
                "uncertainty_index": volatility + cross_dispersion,
            }
            observations.append({
                "date": current_day.isoformat(),
                "observed_through": current_day.isoformat(),
                "symbol": symbol,
                "features": {name: round(float(features[name]), 12) for name in FEATURE_NAMES},
                "warnings": shared_warnings,
                "corporate_action_adjusted": any(note in {"split_adjusted", "dividend_adjusted"} for note in shared_warnings),
            })
    return observations


def _period_for_date(periods: Sequence[Mapping[str, object]], value: str) -> Mapping[str, object] | None:
    return next((period for period in periods if str(period["start_date"]) <= value <= str(period["end_date"])), None)


def split_observations_by_period(
    observations: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, object]],
) -> dict[str, list[dict[str, Any]]]:
    periods = evaluation_periods([dict(row) for row in rows])
    result = {str(period["key"]): [] for period in periods}
    for observation in observations:
        period = _period_for_date(periods, str(observation["observed_through"]))
        if period is not None:
            result[str(period["key"])].append(dict(observation))
    return result


def _model_root(model_dir: Path | str | None = None) -> Path:
    if model_dir is not None:
        root = Path(model_dir)
    else:
        root = Path(os.environ.get("QUANTLAB_REGIME_MODEL_DIR", str(DEFAULT_MODEL_DIR)))
    return root if root.is_absolute() else Path(__file__).resolve().parent / root


def _model_id(dataset_sha256: str, n_components: int, random_state: int) -> str:
    digest = _sha256_bytes(_canonical({
        "agent_version": REGIME_AGENT_VERSION,
        "dataset_sha256": dataset_sha256,
        "feature_schema": feature_schema(),
        "n_components": n_components,
        "random_state": random_state,
    }).encode("utf-8"))
    return f"market-regime-{digest[:20]}"


def _metadata_path(model_id: str, root: Path) -> Path:
    if "/" in model_id or "\\" in model_id or model_id in {"", ".", ".."}:
        raise ValueError("Identificador de modelo de régimen inválido.")
    return root / model_id / "metadata.json"


def _artifact_path(model_id: str, root: Path) -> Path:
    return root / model_id / "model.joblib"


def _relative_level(value: float, values: Sequence[float]) -> str:
    if not values:
        return "unknown"
    lower = float(np.quantile(values, 0.33))
    upper = float(np.quantile(values, 0.67))
    if value < lower:
        return "low_relative_to_development"
    if value > upper:
        return "high_relative_to_development"
    return "middle_relative_to_development"


def _cluster_profiles(
    model: GaussianMixture,
    scaler: StandardScaler,
    development: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    matrix = np.asarray([[float(item["features"][name]) for name in FEATURE_NAMES] for item in development], dtype=float)
    labels = model.predict(scaler.transform(matrix))
    raw_centers = scaler.inverse_transform(model.means_)
    development_values = {
        name: [float(item["features"][name]) for item in development]
        for name in FEATURE_NAMES
    }
    profiles: list[dict[str, Any]] = []
    for cluster in range(model.n_components):
        members = [development[index] for index, label in enumerate(labels) if int(label) == cluster]
        center = {name: round(float(raw_centers[cluster][index]), 12) for index, name in enumerate(FEATURE_NAMES)}
        trend = center["trend_persistence_10d"]
        trend_description = "persistent_positive_relative" if trend > 0.15 else "persistent_negative_relative" if trend < -0.15 else "weak_or_lateral_relative"
        profiles.append({
            "label": f"REGIME_{cluster}",
            "cluster_index": cluster,
            "development_observations": len(members),
            "development_share": round(len(members) / len(development), 8),
            "center": center,
            "descriptors": {
                "volatility": _relative_level(center["volatility_20d"], development_values["volatility_20d"]),
                "dispersion": _relative_level(center["cross_asset_dispersion_5d"], development_values["cross_asset_dispersion_5d"]),
                "trend": trend_description,
                "volume_change": _relative_level(center["volume_change_5d"], development_values["volume_change_5d"]),
            },
            "semantic_label_source": "development_observations_only",
        })
    return profiles


def _cluster_distribution(model: GaussianMixture, scaler: StandardScaler, observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not observations:
        return {"rows": 0, "counts": {}}
    matrix = np.asarray([[float(item["features"][name]) for name in FEATURE_NAMES] for item in observations], dtype=float)
    labels = model.predict(scaler.transform(matrix))
    counts = Counter(int(label) for label in labels)
    return {
        "rows": len(observations),
        "counts": {f"REGIME_{index}": int(counts.get(index, 0)) for index in range(model.n_components)},
    }


def train_market_regime(
    *,
    dataset: Any | None = None,
    model_dir: Path | str | None = None,
    n_components: int = DEFAULT_COMPONENTS,
    random_state: int = REGIME_RANDOM_STATE,
) -> dict[str, Any]:
    """Entrena explícitamente el GMM solo con desarrollo y persiste el artefacto."""

    if n_components < 2 or n_components > 6:
        raise ValueError("n_components debe estar entre 2 y 6.")
    if dataset is None:
        dataset = load_temporal_dataset()
    observations = build_feature_observations(dataset)
    split = split_observations_by_period(observations, dataset.rows)
    development = split["development"]
    if len(development) < max(MIN_TRAINING_OBSERVATIONS, n_components * 5):
        raise ValueError(
            f"No hay suficientes observaciones de desarrollo para identificar regímenes: {len(development)}."
        )
    matrix = np.asarray([[float(item["features"][name]) for name in FEATURE_NAMES] for item in development], dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Las características de desarrollo contienen valores no finitos.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    model = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        n_init=5,
        random_state=random_state,
        reg_covar=1e-6,
    )
    model.fit(scaled)
    dataset_metadata = dict(dataset.metadata)
    model_id = _model_id(str(dataset_metadata["sha256"]), n_components, random_state)
    root = _model_root(model_dir)
    directory = root / model_id
    directory.mkdir(parents=True, exist_ok=True)
    artifact_path = directory / "model.joblib"
    temporary_artifact = directory / "model.joblib.tmp"
    joblib.dump({"scaler": scaler, "model": model, "feature_names": list(FEATURE_NAMES)}, temporary_artifact)
    os.replace(temporary_artifact, artifact_path)
    periods = evaluation_periods([dict(row) for row in dataset.rows])
    profiles = _cluster_profiles(model, scaler, development)
    metadata: dict[str, Any] = {
        "model_id": model_id,
        "agent_id": REGIME_AGENT_ID,
        "agent_version": REGIME_AGENT_VERSION,
        "model_version": REGIME_MODEL_VERSION,
        "model_type": REGIME_MODEL_TYPE,
        "dataset": TEMPORAL_DATASET_KEY,
        "dataset_id": dataset_metadata["dataset_id"],
        "dataset_sha256": dataset_metadata["sha256"],
        "provider": dataset_metadata.get("provider"),
        "point_in_time_safe": dataset_metadata.get("point_in_time_safe", False),
        "point_in_time_status": dataset_metadata.get("point_in_time_status"),
        "point_in_time_warning": dataset_metadata.get("point_in_time_warning"),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "hyperparameters": {
            "n_components": n_components,
            "covariance_type": "full",
            "n_init": 5,
            "reg_covar": 1e-6,
        },
        "feature_schema": feature_schema(),
        "periods": {str(period["key"]): {"start_date": period["start_date"], "end_date": period["end_date"]} for period in periods},
        "training": {
            "rows": len(development),
            "symbols": dict(Counter(str(item["symbol"]) for item in development)),
            "uses_only_development": True,
            "cluster_profiles": profiles,
        },
        "validation": {
            **_cluster_distribution(model, scaler, split["validation"]),
            "used_for_training": False,
            "used_for_selection": False,
        },
        "test": {
            **_cluster_distribution(model, scaler, split["test"]),
            "reserved_for_final_evaluation": True,
            "used_for_training": False,
            "used_for_selection": False,
        },
        "artifact": "model.joblib",
        "artifact_sha256": _sha256_file(artifact_path),
        "reproducibility": {
            "random_state": random_state,
            "training_split": "development_only",
            "automatic_retraining": False,
        },
    }
    development_period = next(item for item in periods if item["key"] == "development")
    metadata["compatibility"] = {
        "schema": COMPATIBILITY_SCHEMA_VERSION,
        "training_raw_input_fingerprint": raw_input_fingerprint(dataset, end_date=str(development_period["end_date"]))["fingerprint"],
        "training_observations_fingerprint": feature_records_fingerprint(development),
        "training_cutoff": development_period["end_date"],
    }
    temporary_metadata = directory / "metadata.json.tmp"
    temporary_metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temporary_metadata, directory / "metadata.json")
    return metadata


def _available_metadata(root: Path) -> list[dict[str, Any]]:
    if not root.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for directory in root.iterdir():
        metadata_path = directory / "metadata.json"
        if not directory.is_dir() or not metadata_path.is_file():
            continue
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and payload.get("model_id"):
            records.append(payload)
    return sorted(records, key=lambda item: str(item.get("trained_at_utc", "")), reverse=True)


def list_regime_models(model_dir: Path | str | None = None) -> list[dict[str, Any]]:
    return _available_metadata(_model_root(model_dir))


def _load_regime_model(
    dataset: Any,
    *,
    model_id: str | None = None,
    model_dir: Path | str | None = None,
) -> tuple[dict[str, Any], StandardScaler, GaussianMixture]:
    root = _model_root(model_dir)
    metadata = None
    if model_id:
        metadata_path = _metadata_path(model_id, root)
        if not metadata_path.is_file():
            raise MarketRegimeUnavailable("El modelo de régimen solicitado no existe.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        candidates = _available_metadata(root)
        metadata = candidates[0] if candidates else None
    if not isinstance(metadata, dict):
        raise MarketRegimeUnavailable("No hay un modelo de régimen entrenado localmente.")
    if not metadata.get("dataset_sha256"):
        raise MarketRegimeUnavailable("El modelo de régimen pertenece a otro hash de dataset; requiere entrenamiento explícito.")
    selected_id = str(metadata.get("model_id"))
    artifact_path = _artifact_path(selected_id, root)
    if not artifact_path.is_file():
        raise MarketRegimeUnavailable("Falta el artefacto local del modelo de régimen.")
    actual_hash = _sha256_file(artifact_path)
    if actual_hash != str(metadata.get("artifact_sha256")):
        raise MarketRegimeUnavailable("El hash del artefacto del modelo de régimen no coincide.")
    try:
        payload = joblib.load(artifact_path)
    except Exception as exc:  # noqa: BLE001 - report safe model-load failure
        raise MarketRegimeUnavailable("No se pudo cargar el artefacto local del modelo de régimen.") from exc
    if not isinstance(payload, dict) or payload.get("feature_names") != list(FEATURE_NAMES):
        raise MarketRegimeUnavailable("El esquema del modelo de régimen no coincide con la versión actual.")
    scaler = payload.get("scaler")
    model = payload.get("model")
    if not isinstance(scaler, StandardScaler) or not isinstance(model, GaussianMixture):
        raise MarketRegimeUnavailable("El artefacto local del modelo de régimen es inválido.")
    from dataset_compatibility import check_regime_compatibility

    compatibility = check_regime_compatibility(
        metadata=metadata,
        payload=payload,
        artifact_path=artifact_path,
        inference_dataset=dataset,
    )
    if not compatibility.get("compatible"):
        raise MarketRegimeUnavailable(
            str(compatibility.get("reason", "El GMM no es compatible con el snapshot de inferencia.")),
            compatibility,
        )
    metadata = dict(metadata)
    metadata["_compatibility"] = compatibility
    return metadata, scaler, model


def regime_status(*, dataset: Any | None = None, model_dir: Path | str | None = None) -> dict[str, Any]:
    if dataset is None:
        try:
            dataset = load_temporal_dataset()
        except (OSError, ValueError, TemporalDataIntegrityError) as exc:
            return {
                "available": False,
                "agent_id": REGIME_AGENT_ID,
                "model_version": REGIME_MODEL_VERSION,
                "reason": f"Dataset no disponible: {type(exc).__name__}.",
                "dataset": {"available": False, "point_in_time_safe": False},
                "automatic_retraining": False,
            }
    models = list_regime_models(model_dir)
    if not models:
        return {
            "available": False,
            "agent_id": REGIME_AGENT_ID,
            "model_version": REGIME_MODEL_VERSION,
            "reason": "No hay un artefacto entrenado. El entrenamiento debe iniciarse explícitamente.",
            "dataset": dataset.metadata,
            "feature_schema": feature_schema(),
            "automatic_retraining": False,
        }
    metadata = models[0]
    try:
        loaded_metadata, _, _ = _load_regime_model(dataset, model_id=str(metadata["model_id"]), model_dir=model_dir)
    except MarketRegimeUnavailable as exc:
        return {
            "available": False,
            "agent_id": REGIME_AGENT_ID,
            "model_version": REGIME_MODEL_VERSION,
            "reason": str(exc),
            "model": {"model_id": metadata.get("model_id"), "dataset_sha256": metadata.get("dataset_sha256")},
            "dataset": dataset.metadata,
            "model_compatibility": exc.compatibility,
            "feature_schema": feature_schema(),
            "automatic_retraining": False,
        }
    return {
        "available": True,
        "agent_id": REGIME_AGENT_ID,
        "model_id": loaded_metadata["model_id"],
        "model_version": loaded_metadata["model_version"],
        "model_type": loaded_metadata["model_type"],
        "trained_at_utc": loaded_metadata["trained_at_utc"],
        "training": loaded_metadata["training"],
        "validation": loaded_metadata["validation"],
        "test": loaded_metadata["test"],
        "dataset": dataset.metadata,
        "model_compatibility": loaded_metadata.get("_compatibility"),
        "feature_schema": feature_schema(),
        "automatic_retraining": False,
        "point_in_time_safe": bool(dataset.metadata.get("point_in_time_safe", False)),
        "limitations": [
            "Los nombres REGIME_n son grupos estadísticos, no estados económicos universales.",
            "El universo se limita a AAPL, MSFT y NVDA.",
            "La asignación del GMM no es una probabilidad financiera calibrada.",
        ],
    }


def _uncertainty_label(assignment_weight: float, entropy: float) -> str:
    if assignment_weight < 0.55 or entropy > 0.70:
        return "HIGH"
    if assignment_weight < 0.75 or entropy > 0.40:
        return "MEDIUM"
    return "LOW"


def _abstention_result(
    *,
    symbol: str,
    decision_timestamp_utc: str,
    observed_session: str,
    dataset_metadata: Mapping[str, Any],
    reason: str,
    model_id: str = "unavailable",
    model_version: str = REGIME_MODEL_VERSION,
    warnings: Sequence[str] = (),
    model_compatibility: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    body = {
        "agent_id": REGIME_AGENT_ID,
        "agent_version": REGIME_AGENT_VERSION,
        "model_id": model_id,
        "model_version": model_version,
        "implementation": "unsupervised_ml_unavailable",
        "symbol": symbol,
        "decision_timestamp_utc": decision_timestamp_utc,
        "observed_session": observed_session,
        "dataset": {
            "dataset_id": dataset_metadata.get("dataset_id", "unavailable"),
            "dataset_version": dataset_metadata.get("dataset_version"),
            "sha256": dataset_metadata.get("sha256", "unavailable"),
            "provider": dataset_metadata.get("provider"),
            "point_in_time_safe": bool(dataset_metadata.get("point_in_time_safe", False)),
            "point_in_time_status": dataset_metadata.get("point_in_time_status", "unavailable"),
        },
        "model_compatibility": dict(model_compatibility) if model_compatibility else None,
        "regime": None,
        "features": {},
        "evidence": {},
        "uncertainty": "HIGH",
        "uncertainty_measures": {},
        "warnings": list(warnings) + [reason],
        "abstained": True,
        "abstention_reason": reason,
        "temporal_integrity": {
            "future_data_used": False,
            "features_observed_through": observed_session or None,
            "point_in_time_safe": bool(dataset_metadata.get("point_in_time_safe", False)),
        },
        "predictive": False,
        "trading_recommendation": None,
        "evaluation": {"status": "not_evaluated", "outcome": None},
        "contract_version": MULTIAGENT_CONTRACT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    body["analysis_id"] = "market-regime-analysis-" + _sha256_bytes(_canonical({
        key: value for key, value in body.items() if key != "created_at_utc"
    }).encode("utf-8"))
    return body


def analyze_market_regime(
    *,
    symbol: str,
    decision_date: str | date | None = None,
    decision_timestamp_utc: str | None = None,
    dataset: Any | None = None,
    model_id: str | None = None,
    model_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Analiza un símbolo usando únicamente sesiones observadas hasta la fecha."""

    normalized_symbol = symbol.upper()
    if normalized_symbol not in REGIME_SYMBOLS:
        raise ValueError("El agente de mercado solo admite AAPL, MSFT y NVDA.")
    if dataset is None:
        try:
            dataset = load_temporal_dataset()
        except (OSError, ValueError, TemporalDataIntegrityError) as exc:
            return _abstention_result(
                symbol=normalized_symbol,
                decision_timestamp_utc=decision_timestamp_utc or datetime.now(timezone.utc).isoformat(),
                observed_session="",
                dataset_metadata={"available": False},
                reason=f"Dataset no disponible: {type(exc).__name__}.",
            )
    rows = sorted(dataset.rows, key=lambda row: str(row.get("date")))
    latest_day = _date(rows[-1]["date"]) if rows else None
    requested_day = _date(decision_date) if decision_date is not None else latest_day
    if requested_day is None:
        return _abstention_result(
            symbol=normalized_symbol,
            decision_timestamp_utc=decision_timestamp_utc or datetime.now(timezone.utc).isoformat(),
            observed_session="",
            dataset_metadata=dataset.metadata,
            reason="No existen sesiones observadas para inferir un régimen.",
        )
    eligible_rows = [row for row in rows if _date(row["date"]) <= requested_day]
    observed_session = str(eligible_rows[-1]["date"]) if eligible_rows else ""
    decision_timestamp = decision_timestamp_utc or f"{requested_day.isoformat()}T23:59:59+00:00"
    if not eligible_rows:
        return _abstention_result(
            symbol=normalized_symbol,
            decision_timestamp_utc=decision_timestamp,
            observed_session="",
            dataset_metadata=dataset.metadata,
            reason="La fecha solicitada es anterior a la primera sesión disponible.",
        )
    try:
        metadata, scaler, model = _load_regime_model(dataset, model_id=model_id, model_dir=model_dir)
    except MarketRegimeUnavailable as exc:
        return _abstention_result(
            symbol=normalized_symbol,
            decision_timestamp_utc=decision_timestamp,
            observed_session=observed_session,
            dataset_metadata=dataset.metadata,
            reason=str(exc),
            model_id=model_id or "unavailable",
            model_compatibility=exc.compatibility,
        )
    observations = build_feature_observations(dataset, end_date=requested_day)
    candidates = [
        item for item in observations
        if item["symbol"] == normalized_symbol and str(item["observed_through"]) <= observed_session
    ]
    if not candidates:
        return _abstention_result(
            symbol=normalized_symbol,
            decision_timestamp_utc=decision_timestamp,
            observed_session=observed_session,
            dataset_metadata=dataset.metadata,
            reason=f"No hay {MIN_LOOKBACK} sesiones completas y temporalmente utilizables para {normalized_symbol}.",
            model_id=str(metadata["model_id"]),
            model_version=str(metadata["model_version"]),
            warnings=["Los datos faltantes o eventos no disponibles provocaron abstención."],
        )
    observation = max(candidates, key=lambda item: str(item["observed_through"]))
    if str(observation["observed_through"]) != observed_session:
        return _abstention_result(
            symbol=normalized_symbol,
            decision_timestamp_utc=decision_timestamp,
            observed_session=observed_session,
            dataset_metadata=dataset.metadata,
            reason=f"La sesión {observed_session} no tiene características completas para {normalized_symbol}; no se usa una sesión antigua como sustituto.",
            model_id=str(metadata["model_id"]),
            model_version=str(metadata["model_version"]),
            warnings=["Los datos faltantes o eventos no disponibles provocaron abstención."],
        )
    vector = np.asarray([[float(observation["features"][name]) for name in FEATURE_NAMES]], dtype=float)
    scaled = scaler.transform(vector)
    assignments = model.predict_proba(scaled)[0]
    cluster_index = int(np.argmax(assignments))
    assignment_weight = float(assignments[cluster_index])
    entropy = float(-sum(value * math.log(value) for value in assignments if value > 0) / math.log(len(assignments))) if len(assignments) > 1 else 0.0
    centroid_distance = float(np.linalg.norm(scaled[0] - model.means_[cluster_index]))
    profiles = metadata.get("training", {}).get("cluster_profiles", [])
    profile = next((item for item in profiles if int(item.get("cluster_index", -1)) == cluster_index), {"label": f"REGIME_{cluster_index}"})
    warnings = list(observation.get("warnings", []))
    if not bool(dataset.metadata.get("point_in_time_safe", False)):
        warnings.append(str(dataset.metadata.get("point_in_time_warning", "El dataset no garantiza integridad point-in-time completa.")))
    warnings.extend([
        "El régimen describe condiciones estadísticas y no predice necesariamente la dirección futura.",
        "La asignación del GMM no es una probabilidad financiera calibrada.",
        "El universo observado se limita a AAPL, MSFT y NVDA.",
    ])
    body = {
        "agent_id": REGIME_AGENT_ID,
        "agent_version": REGIME_AGENT_VERSION,
        "model_id": metadata["model_id"],
        "model_version": metadata["model_version"],
        "implementation": "unsupervised_ml",
        "symbol": normalized_symbol,
        "decision_timestamp_utc": decision_timestamp,
        "observed_session": observation["observed_through"],
        "dataset": {
            "dataset_id": dataset.metadata["dataset_id"],
            "dataset_version": dataset.metadata["dataset_version"],
            "sha256": dataset.metadata["sha256"],
            "provider": dataset.metadata["provider"],
            "point_in_time_safe": dataset.metadata["point_in_time_safe"],
            "point_in_time_status": dataset.metadata["point_in_time_status"],
        },
        "model_compatibility": metadata.get("_compatibility"),
        "regime": {
            "label": f"REGIME_{cluster_index}",
            "cluster_index": cluster_index,
            "descriptors": profile.get("descriptors", {}),
            "development_profile": profile,
        },
        "features": observation["features"],
        "evidence": {
            "assignment_weight": round(assignment_weight, 10),
            "assignment_weight_semantics": "Peso de asignación del GMM; no es probabilidad de rentabilidad.",
            "cluster_assignment_weights": {f"REGIME_{index}": round(float(value), 10) for index, value in enumerate(assignments)},
            "normalized_entropy": round(entropy, 10),
            "distance_to_cluster_centroid": round(centroid_distance, 10),
            "training_profile_source": "development_only",
        },
        "uncertainty": _uncertainty_label(assignment_weight, entropy),
        "uncertainty_measures": {
            "assignment_weight": round(assignment_weight, 10),
            "normalized_entropy": round(entropy, 10),
            "distance_to_centroid": round(centroid_distance, 10),
            "calibrated": False,
        },
        "warnings": sorted(set(warnings)),
        "abstained": False,
        "abstention_reason": None,
        "temporal_integrity": {
            "future_data_used": False,
            "features_observed_through": observation["observed_through"],
            "point_in_time_safe": dataset.metadata["point_in_time_safe"],
        },
        "predictive": False,
        "trading_recommendation": None,
        "evaluation": {"status": "descriptive_only", "outcome": None},
        "contract_version": MULTIAGENT_CONTRACT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    body["analysis_id"] = "market-regime-analysis-" + _sha256_bytes(_canonical({
        key: value for key, value in body.items() if key != "created_at_utc"
    }).encode("utf-8"))
    return body
