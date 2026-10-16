"""Observable launcher for the two Windows scheduled QuantLab cycles.

The launcher is intentionally separate from the financial cycles.  It records
the execution before starting the child, captures bounded stdout/stderr, and
keeps PAPER_ONLY explicit for the virtual-portfolio task.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from task_execution import CommandOutcome, run_command  # noqa: E402


TARGETS = {
    "prospective": {
        "task_name": "QuantLabAI-ProspectiveCycle",
        "script": ROOT / "scripts" / "run_prospective_cycle.py",
        "mode": "SIMULATION_ONLY",
    },
    "virtual": {
        "task_name": "QuantLabAI-VirtualPortfolioCycle",
        "script": ROOT / "scripts" / "run_virtual_portfolio_cycle.py",
        "mode": "PAPER_ONLY",
    },
}


def run_target(target: str, *, python_executable: str | None = None, task_name: str | None = None) -> CommandOutcome:
    key = str(target).lower()
    if key not in TARGETS:
        raise ValueError(f"Destino de ciclo no permitido: {target}")
    definition = TARGETS[key]
    executable = python_executable or sys.executable
    command = [executable, "-u", str(definition["script"])]
    if key == "virtual":
        command.extend(["--mode", "PAPER_ONLY"])
    return run_command(
        command,
        task_name=task_name or str(definition["task_name"]),
        mode=str(definition["mode"]),
        cwd=ROOT,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lanzador observable de ciclos QuantLab AI.")
    parser.add_argument("--target", choices=tuple(TARGETS), required=True)
    parser.add_argument("--task-name", default=None)
    parser.add_argument("--mode", choices=("PAPER_ONLY",), default=None)
    args = parser.parse_args(argv)
    if args.target == "virtual" and args.mode != "PAPER_ONLY":
        parser.error("El ciclo de carteras requiere --mode PAPER_ONLY explícito.")
    if args.target == "prospective" and args.mode is not None:
        parser.error("El ciclo prospectivo no acepta un modo de cartera.")
    outcome = run_target(args.target, task_name=args.task_name)
    print(json.dumps(outcome.__dict__, ensure_ascii=False, sort_keys=True))
    return int(outcome.exit_code or 0) if outcome.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
