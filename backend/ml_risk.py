"""Gestión de riesgo independiente de la predicción del modelo."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping


MIN_CONFIDENCE = 0.45
VALID_ACTIONS = {"BUY", "SELL", "HOLD"}


@dataclass(frozen=True)
class RiskDecision:
    action: str
    predicted_action: str
    confidence: float
    reason: str


def apply_risk_policy(
    *,
    predicted_action: str,
    probabilities: Mapping[str, float],
    cash: Decimal,
    held_quantity: Decimal | None,
    fee: Decimal,
    min_confidence: float = MIN_CONFIDENCE,
) -> RiskDecision:
    """Converts model output into an executable virtual action.

    Risk rules can downgrade a prediction to HOLD, but never create leverage,
    short positions, or a purchase without enough virtual cash. When
    ``held_quantity`` is ``None`` (position-agnostic signal generation across
    multiple independent portfolios), SELL passes confidence validation and
    each portfolio enforces its own open-position check before execution.
    """

    normalized = predicted_action.upper()
    if normalized not in VALID_ACTIONS:
        return RiskDecision("HOLD", normalized, 0.0, "Predicción inválida; se conserva HOLD.")
    confidence = float(probabilities.get(normalized, 0.0))
    if confidence < min_confidence:
        return RiskDecision("HOLD", normalized, confidence, f"Confianza {confidence:.3f} inferior al mínimo {min_confidence:.3f}.")
    if held_quantity is not None and normalized == "BUY" and held_quantity > 0:
        return RiskDecision("HOLD", normalized, confidence, "Ya existe una posición; no se duplica la entrada.")
    if normalized == "BUY" and cash <= fee:
        return RiskDecision("HOLD", normalized, confidence, "Efectivo virtual insuficiente después de comisión.")
    if held_quantity is not None and normalized == "SELL" and held_quantity <= 0:
        return RiskDecision("HOLD", normalized, confidence, "No existe posición para vender; se evita una posición corta.")
    if held_quantity is None and normalized == "SELL":
        return RiskDecision(normalized, normalized, confidence, "Señal SELL aprobada; cada cartera verificará tenencia abierta antes de ejecutar.")
    return RiskDecision(normalized, normalized, confidence, f"Señal {normalized} aprobada por la política de riesgo.")
