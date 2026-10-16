"""Contrato común para los tres agentes y el coordinador de papel.

El catálogo conserva la semántica independiente de cada informe. La
coordinación v0.5.2 tiene un contrato propio y no convierte automáticamente
sentimiento o regímenes descriptivos en órdenes.
"""
from __future__ import annotations

from typing import Any


MULTIAGENT_CONTRACT_VERSION = "multiagent-contract-v1"


def agent_catalog() -> dict[str, Any]:
    return {
        "contract_version": MULTIAGENT_CONTRACT_VERSION,
        "mode": "PAPER_ONLY",
        "agents": [
            {
                "agent_id": "quantitative-ml",
                "role": "financial_movement_prediction",
                "output_type": "BUY_SELL_HOLD_prediction",
                "predictive": True,
                "limitations": [
                    "Predicción entrenada cronológicamente; no es garantía de resultado.",
                    "Las probabilidades del primer agente no se consideran calibradas por defecto.",
                ],
            },
            {
                "agent_id": "news-finbert",
                "role": "news_context",
                "output_type": "textual_sentiment_and_evidence",
                "predictive": False,
                "limitations": [
                    "El componente NLP describe texto observado y no predice precios.",
                    "La integridad point-in-time de las fuentes de noticias no está demostrada.",
                ],
            },
            {
                "agent_id": "market-regime",
                "role": "statistical_market_conditions",
                "output_type": "unsupervised_regime_and_uncertainty",
                "predictive": False,
                "limitations": [
                    "Los grupos describen condiciones estadísticas del universo observado.",
                    "No implican una dirección futura del mercado ni una orden de inversión.",
                ],
            },
        ],
        "coordinator": {
            "agent_id": "multiagent-coordinator",
            "version": "multiagent-coordinator-v0.5.2",
            "mode": "PAPER_COORDINATION",
            "predictive": False,
            "orders_submitted": False,
            "risk_policy_reused": True,
            "policy_version": "conservative-context-v1",
            "supported_policies": ["conservative-context-v1", "partial-context-v1"],
        },
        "coordination_policy": {
            "implemented": True,
            "version": "conservative-context-v1",
            "supported_versions": ["conservative-context-v1", "partial-context-v1"],
            "decision_types": ["BUY", "SELL", "HOLD", "ABSTAIN", "NO_DECISION"],
            "note": "La política parcial es experimental: no inventa evidencia y conserva la política de riesgo.",
        },
    }
