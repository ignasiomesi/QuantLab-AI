"""Run one autonomous virtual-portfolio cycle.

This command is safe to invoke manually or from Windows Task Scheduler.  It
does not create a task and never connects to a broker.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from virtual_portfolio_automation import run_virtual_portfolio_cycle  # noqa: E402


def parse_mode(argv: list[str] | None = None) -> str:
    """Resolve the mode without relying on Task Scheduler's environment."""

    parser = argparse.ArgumentParser(description="Ejecuta un ciclo de carteras exclusivamente virtual.")
    parser.add_argument("--mode", choices=("DRY_RUN", "PAPER_ONLY"), default=None)
    args = parser.parse_args(argv)
    return str(args.mode or os.environ.get("QUANTLAB_VIRTUAL_AUTOMATION_MODE", "DRY_RUN")).upper()


if __name__ == "__main__":
    mode = parse_mode()
    outcome = run_virtual_portfolio_cycle(mode=mode)
    print(json.dumps(outcome, ensure_ascii=False, default=str))
    if outcome.get("status") in {"retryable_failure", "blocked"}:
        raise SystemExit(1)
