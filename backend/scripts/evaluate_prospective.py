"""Evaluate pending virtual forecasts when a versioned dataset includes targets.

This command is safe to run from Task Scheduler/cron: it is idempotent, does
not retrain models, does not download data, and never connects to a broker.
Import a new immutable OHLC package first with the existing point-in-time
importer, then run this command.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_evaluation_store import forecast_metrics  # noqa: E402
from prospective import evaluate_pending_forecasts  # noqa: E402
from temporal_data import load_temporal_dataset  # noqa: E402


def main() -> None:
    dataset = load_temporal_dataset()
    result = evaluate_pending_forecasts(dataset)
    metrics = forecast_metrics()
    print(
        "Ciclo prospectivo completado: "
        f"{len(result['evaluated'])} evaluados, "
        f"{len(result['waiting'])} pendientes, "
        f"{len(result['skipped'])} omitidos; "
        f"aciertos acumulados={metrics['overall']['correct']}"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"No se pudo evaluar el ciclo prospectivo: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
