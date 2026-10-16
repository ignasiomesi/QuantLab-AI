"""Second-agent contract for the news observatory.

The module deliberately keeps the textual agent independent from the first
market-prediction agent.  The default implementation is the existing,
explainable heuristic analyzer.  FinBERT is an optional local adapter: it is
never downloaded, it never executes remote model code, and it is only marked
available when a local artifact and its runtime dependencies are present.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Protocol

from news_analysis import analyze_text
from news_temporal import parse_utc


# Pinned candidate selected after a direct license and file-format review.
# The model card declares Apache-2.0; training-data provenance remains a
# documented limitation and the weights are for local educational research.
FINBERT_MODEL_ID = "tabularisai/ModernFinBERT"
FINBERT_MODEL_REVISION = "cc8daf05c1bbb3596f621de4f1d21adc003ec416"
FINBERT_MODEL_URL = f"https://huggingface.co/{FINBERT_MODEL_ID}"
FINBERT_MODEL_REVISION_URL = f"{FINBERT_MODEL_URL}/tree/{FINBERT_MODEL_REVISION}"
FINBERT_BASE_MODEL = "answerdotai/ModernBERT-base"
FINBERT_EXPECTED_WEIGHTS_SHA256 = "498df8a37d2c2e6c8bb74561b7c670d8bdf37e7595c169b939d1a6825fa78dec"
FINBERT_PAPER_URL = "https://arxiv.org/abs/2412.13663"
HEURISTIC_AGENT_ID = "news-heuristic"
HEURISTIC_VERSION = "heuristic-news-v1"
NEWS_AGENT_VERSION = "news-agent-v0.4.3"
_STATUS_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}
_MODEL_CACHE: dict[str, "FinBERTNewsModel"] = {}
DEFAULT_LOCAL_MODEL_PATH = Path(__file__).resolve().parent / "data" / "news-models" / "ModernFinBERT-cc8daf0"


class NewsAgentUnavailable(RuntimeError):
    """Raised when a requested local NLP model cannot be used safely."""


class NewsTextModel(Protocol):
    agent_id: str
    model_version: str
    implementation: str

    def sentiment(self, text: str) -> dict[str, Any]:
        ...


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _file_hash(path: Path) -> str:
    digest = sha256()
    if path.is_file():
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(str(child.relative_to(path)).replace("\\", "/").encode("utf-8"))
        with child.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _model_path() -> Path | None:
    configured = os.environ.get("QUANTLAB_NLP_MODEL_PATH", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    if DEFAULT_LOCAL_MODEL_PATH.is_dir():
        return DEFAULT_LOCAL_MODEL_PATH
    return None


def _finbert_status() -> dict[str, Any]:
    path = _model_path()
    if path is None:
        return {
            "available": False,
            "reason": "No hay un artefacto ModernFinBERT local configurado.",
            "model_path_configured": False,
        }
    if not path.exists() or not path.is_dir():
        return {
            "available": False,
            "reason": "QUANTLAB_NLP_MODEL_PATH no apunta a un directorio local existente.",
            "model_path_configured": True,
        }
    required = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    missing_files = [name for name in required if not (path / name).is_file()]
    if missing_files:
        return {
            "available": False,
            "reason": "Faltan archivos del artefacto local: " + ", ".join(missing_files) + ".",
            "model_path_configured": True,
        }
    missing = [name for name in ("transformers", "torch") if importlib.util.find_spec(name) is None]
    if missing:
        return {
            "available": False,
            "reason": "Faltan dependencias opcionales: " + ", ".join(missing) + ".",
            "model_path_configured": True,
        }
    weights = path / "model.safetensors"
    stat = weights.stat()
    cache_key = str(path)
    cached = _STATUS_CACHE.get(cache_key)
    if cached and cached[:2] == (stat.st_size, stat.st_mtime_ns):
        return dict(cached[2])
    artifact_hash = _file_hash(weights)
    expected_hash = os.environ.get("QUANTLAB_NLP_MODEL_SHA256", "").strip().lower() or FINBERT_EXPECTED_WEIGHTS_SHA256
    if artifact_hash.lower() != expected_hash:
        result = {
            "available": False,
            "reason": "El SHA-256 de model.safetensors no coincide con el modelo fijado.",
            "model_path_configured": True,
            "artifact_sha256": artifact_hash,
            "expected_sha256": expected_hash,
        }
        _STATUS_CACHE[cache_key] = (stat.st_size, stat.st_mtime_ns, result)
        return dict(result)
    result = {
        "available": True,
        "reason": "ModernFinBERT local verificado; la carga se limita a archivos locales.",
        "model_path_configured": True,
        "artifact_sha256": artifact_hash,
        "expected_sha256": expected_hash,
    }
    _STATUS_CACHE[cache_key] = (stat.st_size, stat.st_mtime_ns, result)
    return dict(result)


def finbert_metadata() -> dict[str, Any]:
    status = _finbert_status()
    artifact_hash = status.get("artifact_sha256")
    version = f"revision-{FINBERT_MODEL_REVISION[:8]}"
    return {
        "agent_id": "news-finbert",
        "model_id": FINBERT_MODEL_ID,
        "model_version": version,
        "model_revision": FINBERT_MODEL_REVISION,
        "model_family": "ModernFinBERT/ModernBERT financial sentiment classifier",
        "implementation": "real_nlp" if status["available"] else "unavailable",
        "language": "en",
        "labels": ["positive", "negative", "neutral"],
        "provider": "tabularisai via Hugging Face model repository",
        "base_model": FINBERT_BASE_MODEL,
        "license": "Apache-2.0 declarada en la ficha fijada; la procedencia/licencia completa de los datos de entrenamiento no está auditada.",
        "source_url": FINBERT_MODEL_URL,
        "revision_url": FINBERT_MODEL_REVISION_URL,
        "paper_url": FINBERT_PAPER_URL,
        "artifact_sha256": artifact_hash,
        "expected_sha256": status.get("expected_sha256", FINBERT_EXPECTED_WEIGHTS_SHA256),
        "available": status["available"],
        "availability_reason": status["reason"],
        "local_only": True,
        "trust_remote_code": False,
    }


class HeuristicNewsModel:
    agent_id = HEURISTIC_AGENT_ID
    model_id = HEURISTIC_AGENT_ID
    model_version = HEURISTIC_VERSION
    implementation = "heuristic"

    def sentiment(self, text: str) -> dict[str, Any]:
        result = analyze_text(text, "")
        return {
            "label": result["sentiment"]["label"],
            "evidence": result["sentiment"].get("evidence", []),
            "raw_score": result["sentiment"].get("score"),
            "calibrated": False,
        }


class FinBERTNewsModel:
    agent_id = "news-finbert"
    model_id = FINBERT_MODEL_ID
    implementation = "real_nlp"

    def __init__(self, pipeline: Any, metadata: dict[str, Any], label_map: dict[str, str]) -> None:
        self._pipeline = pipeline
        self.model_version = str(metadata["model_version"])
        self._label_map = label_map
        self.model_id = str(metadata["model_id"])

    @classmethod
    def load(cls) -> "FinBERTNewsModel":
        metadata = finbert_metadata()
        if not metadata["available"]:
            raise NewsAgentUnavailable(str(metadata["availability_reason"]))
        path = _model_path()
        if path is None:
            raise NewsAgentUnavailable("No hay ruta local de ModernFinBERT configurada.")
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

            tokenizer = AutoTokenizer.from_pretrained(
                str(path),
                local_files_only=True,
                trust_remote_code=False,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                str(path),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
            )
            classifier = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                trust_remote_code=False,
                device=-1,
                top_k=None,
            )
            config = getattr(getattr(classifier, "model", None), "config", None)
            raw_labels = getattr(config, "id2label", {}) or {}
            label_map = {}
            for key, value in raw_labels.items():
                normalized = str(value).upper()
                canonical = {"POSITIVE": "POSITIVE", "BULLISH": "POSITIVE", "NEGATIVE": "NEGATIVE", "BEARISH": "NEGATIVE", "NEUTRAL": "NEUTRAL"}.get(normalized)
                if canonical:
                    label_map[str(key).upper()] = canonical
                    label_map[normalized] = canonical
            if not label_map:
                raise NewsAgentUnavailable("El artefacto no expone etiquetas POSITIVE/NEGATIVE/NEUTRAL verificables.")
        except Exception as exc:  # dependency/model errors must be explicit, never a fallback
            if isinstance(exc, NewsAgentUnavailable):
                raise
            raise NewsAgentUnavailable(f"No se pudo cargar el modelo local FinBERT: {type(exc).__name__}.") from exc
        return cls(classifier, metadata, label_map)

    def sentiment(self, text: str) -> dict[str, Any]:
        output = self._pipeline(text[:2000])
        if output and isinstance(output[0], list):
            output = output[0]
        candidates = output if isinstance(output, list) else [output]
        normalized = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label", "")).upper()
            label = self._label_map.get(label, {"POSITIVE": "POSITIVE", "NEGATIVE": "NEGATIVE", "NEUTRAL": "NEUTRAL"}.get(label, "INSUFFICIENT_EVIDENCE"))
            normalized.append({"label": label, "raw_score": item.get("score"), "evidence": ["ModernFinBERT"]})
        if not normalized:
            return {"label": "INSUFFICIENT_EVIDENCE", "raw_score": None, "evidence": [], "calibrated": False}
        best = max(normalized, key=lambda item: float(item.get("raw_score") or 0))
        best["calibrated"] = False
        return best


def agent_status() -> dict[str, Any]:
    heuristic = {
        "agent_id": HEURISTIC_AGENT_ID,
        "model_id": HEURISTIC_AGENT_ID,
        "model_version": HEURISTIC_VERSION,
        "implementation": "heuristic",
        "available": True,
        "predictive": False,
        "confidence_calibrated": False,
        "license": "Código local del proyecto.",
    }
    return {
        "default_agent": "heuristic" if not _finbert_status()["available"] else "finbert",
        "heuristic": heuristic,
        "finbert": finbert_metadata(),
        "limitations": [
            "El sentimiento no es una recomendación ni una predicción de precio.",
            "Las puntuaciones de modelos y reglas no están calibradas como probabilidades.",
            "La disponibilidad point-in-time de las fuentes de noticias no está demostrada.",
        ],
    }


def get_text_model(kind: str = "auto") -> NewsTextModel:
    normalized = kind.strip().lower()
    if normalized not in {"auto", "heuristic", "finbert"}:
        raise ValueError("El agente debe ser auto, heuristic o finbert.")
    if normalized == "heuristic":
        return HeuristicNewsModel()
    if normalized == "finbert":
        path = _model_path()
        key = str(path) if path else ""
        if key and key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        model = FinBERTNewsModel.load()
        if key:
            _MODEL_CACHE[key] = model
        return model
    if _finbert_status()["available"]:
        try:
            return get_text_model("finbert")
        except NewsAgentUnavailable:
            pass
    return HeuristicNewsModel()


def _item_text(item: dict[str, Any]) -> str:
    return f"{item.get('title', '')} {item.get('summary', '')}".strip()


def _item_matches_symbol(item: dict[str, Any], symbol: str | None) -> bool:
    if not symbol:
        return True
    wanted = symbol.upper()
    return wanted in {str(value).upper() for value in item.get("related_symbols", [])} or str(item.get("default_symbol") or "").upper() == wanted


def _temporal_filter(items: list[dict[str, Any]], decision_at: datetime, symbol: str | None, max_age_hours: int, mode: str) -> tuple[list[dict[str, Any]], str | None]:
    eligible: list[dict[str, Any]] = []
    stale = False
    for item in items:
        if not _item_matches_symbol(item, symbol):
            continue
        observed = parse_utc(item.get("first_observed_at_utc"))
        published = parse_utc(item.get("published_at_utc"))
        if observed is None or observed > decision_at:
            continue
        if published is not None and published > decision_at:
            continue
        if str(item.get("temporal_status")) == "publication_after_observation_invalid":
            continue
        if mode == "prospective" and decision_at - observed > timedelta(hours=max_age_hours):
            stale = True
            continue
        eligible.append(item)
    if not eligible and stale:
        return [], "No hay noticias observadas dentro de la ventana temporal reciente."
    return eligible, None


def build_news_analysis(
    items: list[dict[str, Any]],
    *,
    symbol: str | None,
    decision_at: datetime,
    model: NewsTextModel,
    mode: str = "prospective",
    max_age_hours: int = 24,
    min_recent: int = 1,
    analyzed_at: datetime | None = None,
) -> dict[str, Any]:
    if mode not in {"prospective", "research"}:
        raise ValueError("mode debe ser prospective o research.")
    if max_age_hours < 1:
        raise ValueError("max_age_hours debe ser positivo.")
    eligible, temporal_reason = _temporal_filter(items, decision_at, symbol, max_age_hours, mode)
    analyzed = analyzed_at or _utc_now()
    item_results: list[dict[str, Any]] = []
    for item in eligible:
        heuristic = analyze_text(item.get("title", ""), item.get("summary", ""), item.get("default_symbol"))
        sentiment = model.sentiment(_item_text(item)) if model.implementation == "real_nlp" else heuristic["sentiment"] | {"calibrated": False}
        item_results.append({
            "news_id": item["news_id"],
            "title": item["title"],
            "source_key": item.get("source_key"),
            "source_name": item["source_name"],
            "url": item["url"],
            "published_at_utc": item.get("published_at_utc"),
            "first_observed_at_utc": item.get("first_observed_at_utc"),
            "symbols": heuristic["symbols"],
            "topics": heuristic["topics"],
            "scope": "macro" if "macro" in heuristic["topics"] and not heuristic["symbols"] else "corporate",
            "heuristic_sentiment": heuristic["sentiment"],
            "sentiment": sentiment,
            "text_excerpt": f"{item.get('title', '')} {item.get('summary', '')}".strip()[:600],
            "temporal_status": item.get("temporal_status"),
        })

    labels = [str(item["sentiment"].get("label", "INSUFFICIENT_EVIDENCE")) for item in item_results]
    heuristic_labels = [str(item["heuristic_sentiment"].get("label", "INSUFFICIENT_EVIDENCE")) for item in item_results]
    heuristic_meaningful = [item for item in heuristic_labels if item in {"POSITIVE", "NEGATIVE", "NEUTRAL"}]
    heuristic_counts = Counter(heuristic_meaningful)
    if not heuristic_meaningful:
        heuristic_label = "INSUFFICIENT_EVIDENCE"
    elif heuristic_counts["POSITIVE"] and heuristic_counts["NEGATIVE"]:
        heuristic_label = "AMBIGUOUS"
    else:
        heuristic_label = max(("POSITIVE", "NEGATIVE", "NEUTRAL"), key=lambda item: heuristic_counts[item])
    meaningful = [label for label in labels if label in {"POSITIVE", "NEGATIVE", "NEUTRAL"}]
    positive = meaningful.count("POSITIVE")
    negative = meaningful.count("NEGATIVE")
    neutral = meaningful.count("NEUTRAL")
    contradiction = positive > 0 and negative > 0
    if not item_results:
        label = "ABSTAIN"
        uncertainty = "HIGH"
        relevance = "INSUFFICIENT_EVIDENCE"
        reason = temporal_reason or "No hay noticias observadas disponibles para esta consulta."
    elif not meaningful:
        label = "INSUFFICIENT_EVIDENCE"
        uncertainty = "HIGH"
        relevance = "INSUFFICIENT_EVIDENCE"
        reason = "Las noticias disponibles no contienen evidencia textual suficiente."
    elif contradiction:
        label = "AMBIGUOUS"
        uncertainty = "HIGH"
        relevance = "MEDIUM"
        reason = "Las noticias consideradas contienen señales textuales positivas y negativas; no se resuelve la contradicción."
    else:
        label = max({"POSITIVE": positive, "NEGATIVE": negative, "NEUTRAL": neutral}, key={"POSITIVE": positive, "NEGATIVE": negative, "NEUTRAL": neutral}.get)
        uncertainty = "LOW" if len(item_results) >= 2 else "MEDIUM"
        relevance = "HIGH" if any(item["topics"] != ["unclassified"] for item in item_results) else "MEDIUM"
        reason = "Resultado descriptivo del texto observado; no implica una predicción financiera."
    if any(item["scope"] == "macro" for item in item_results) and not symbol:
        scope = "macro"
    elif any(item["scope"] == "corporate" for item in item_results):
        scope = "corporate"
    else:
        scope = "unknown"
    news_ids = [item["news_id"] for item in item_results]
    digest_input = {
        "agent_id": model.agent_id,
        "agent_version": NEWS_AGENT_VERSION,
        "model_version": model.model_version,
        "symbol": symbol,
        "decision_timestamp_utc": _iso(decision_at),
        "news_ids": news_ids,
        "mode": mode,
        "max_age_hours": max_age_hours,
        "min_recent": min_recent,
    }
    analysis_id = "news-analysis-" + sha256(_canonical(digest_input).encode("utf-8")).hexdigest()
    return {
        "analysis_id": analysis_id,
        "agent_id": model.agent_id,
        "agent_version": NEWS_AGENT_VERSION,
        "model_id": getattr(model, "model_id", model.agent_id),
        "model_version": model.model_version,
        "implementation": model.implementation,
        "symbol": symbol,
        "created_at_utc": _iso(analyzed),
        "decision_timestamp_utc": _iso(decision_at),
        "mode": mode,
        "data_used": {"news_count": len(item_results), "news_ids": news_ids, "max_age_hours": max_age_hours},
        "news_considered": item_results,
        "companies": sorted({symbol for item in item_results for symbol in item["symbols"]}),
        "events": sorted({topic for item in item_results for topic in item["topics"] if topic != "unclassified"}),
        "scope": scope,
        "sentiment": {
            "label": label,
            "items": len(item_results),
            "positive": positive,
            "negative": negative,
            "neutral": neutral,
            "contradiction": contradiction,
            "score_distribution": [
                {"news_id": item["news_id"], "label": item["sentiment"].get("label"), "raw_score": item["sentiment"].get("raw_score")}
                for item in item_results
            ],
        },
        "comparison": {
            "heuristic_label": heuristic_label,
            "nlp_label": label,
            "total_items": len(item_results),
            "item_disagreements": sum(
                item["heuristic_sentiment"].get("label") != item["sentiment"].get("label")
                for item in item_results
            ),
            "heuristic_distribution": dict(heuristic_counts),
            "nlp_distribution": dict(Counter(labels)),
        },
        "relevance": relevance,
        "uncertainty": uncertainty,
        "evidence": [{"news_id": item["news_id"], "title": item["title"], "source": item["source_name"], "url": item["url"], "sentiment": item["sentiment"].get("label"), "text_excerpt": item["text_excerpt"], "model_evidence": item["sentiment"].get("evidence", [])} for item in item_results],
        "explanation": reason,
        "abstained": label == "ABSTAIN" or label == "INSUFFICIENT_EVIDENCE",
        "abstention_reason": reason if label in {"ABSTAIN", "INSUFFICIENT_EVIDENCE"} else None,
        "temporal_integrity": {
            "status": "observed_before_decision_but_source_pit_unproven" if item_results else "no_eligible_news",
            "point_in_time_safe": False,
            "mode": mode,
        },
        "predictive": False,
        "trading_recommendation": None,
        "evaluation": {"status": "not_evaluated", "outcome": None},
        "confidence_status": "not_a_calibrated_probability",
        "outcome": None,
        "limitations": [
            "La observación local se distingue de la publicación; no demuestra que el proveedor estuviera disponible históricamente.",
            "El análisis de sentimiento no predice precios ni genera órdenes.",
            "El corpus actual no es un corpus point-in-time completo.",
        ],
    }
