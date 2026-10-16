"""Small, explainable exploratory analysis for news metadata.

This is not a predictive model and does not produce trading decisions.  The
output records its evidence so a later textual agent can be evaluated against
the same source documents and time boundaries.
"""
from __future__ import annotations

import re
from typing import Any


SYMBOL_ALIASES: dict[str, tuple[str, ...]] = {
    "AAPL": ("aapl", "apple", "iphone", "ipad", "macbook", "app store"),
    "MSFT": ("msft", "microsoft", "azure", "windows", "xbox", "copilot"),
    "NVDA": ("nvda", "nvidia", "geforce", "cuda", "rtx", "h100", "blackwell"),
}

TOPIC_RULES: dict[str, tuple[str, ...]] = {
    "earnings": ("earnings", "revenue", "quarter", "fiscal", "profit", "loss", "results"),
    "guidance": ("guidance", "outlook", "forecast", "expects", "expectation"),
    "product": ("launch", "announces", "announcement", "product", "platform", "chip", "device"),
    "corporate_action": ("acquisition", "merger", "buyback", "dividend", "split", "appoints", "resigns"),
    "legal_regulatory": ("lawsuit", "court", "regulator", "regulatory", "investigation", "antitrust", "sec"),
    "macro": ("federal reserve", "interest rate", "inflation", "employment", "gdp", "monetary"),
    "security": ("cybersecurity", "security", "vulnerability", "breach", "incident"),
}

POSITIVE = ("growth", "grows", "increase", "increased", "record", "strong", "beat", "raises", "award", "expands", "approved")
NEGATIVE = ("decline", "declines", "decrease", "decreased", "loss", "weak", "miss", "cuts", "lawsuit", "fine", "breach", "recall", "layoff")
NEUTRAL = ("reports", "statement", "filing", "announces", "update", "publishes", "discloses")


def _contains(text: str, term: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text))


def detect_symbols(text: str, default_symbol: str | None = None) -> list[str]:
    lowered = text.lower()
    found = [symbol for symbol, aliases in SYMBOL_ALIASES.items() if any(_contains(lowered, alias) for alias in aliases)]
    if not found and default_symbol in SYMBOL_ALIASES:
        found = [default_symbol]
    return found


def analyze_text(title: str, summary: str = "", default_symbol: str | None = None) -> dict[str, Any]:
    text = f"{title} {summary}".strip()
    lowered = text.lower()
    symbols = detect_symbols(text, default_symbol)
    topics = [topic for topic, terms in TOPIC_RULES.items() if any(_contains(lowered, term) for term in terms)]
    positive = [term for term in POSITIVE if _contains(lowered, term)]
    negative = [term for term in NEGATIVE if _contains(lowered, term)]
    neutral = [term for term in NEUTRAL if _contains(lowered, term)]
    if len(positive) + len(negative) < 2 or abs(len(positive) - len(negative)) < 2:
        if not positive and not negative and neutral and (topics or symbols):
            label = "NEUTRAL"
            evidence = neutral[:4]
            explanation = "Lenguaje informativo sin términos direccionales suficientes."
        else:
            label = "INSUFFICIENT_EVIDENCE"
            evidence = (positive + negative + neutral)[:4]
            explanation = "El texto disponible no aporta evidencia suficiente para una clasificación direccional."
    elif len(positive) > len(negative):
        label = "POSITIVE"
        evidence = positive[:4]
        explanation = "Se detectaron términos direccionales positivos en el título o resumen disponible."
    else:
        label = "NEGATIVE"
        evidence = negative[:4]
        explanation = "Se detectaron términos direccionales negativos en el título o resumen disponible."
    return {
        "analysis_version": "heuristic-news-v1",
        "experimental": True,
        "predictive": False,
        "symbols": symbols,
        "topics": topics or ["unclassified"],
        "sentiment": {"label": label, "evidence": evidence, "score": len(positive) - len(negative)},
        "explanation": explanation,
        "limitations": [
            "Análisis de reglas sobre metadatos y resumen breve; no es un modelo predictivo.",
            "No genera recomendaciones ni señales de inversión.",
        ],
    }
