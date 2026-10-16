"""CLI del ciclo prospectivo multiagente, sin registrar tareas de Windows."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multiagent_prospective import run_multiagent_prospective_cycle  # noqa: E402


if __name__ == "__main__":
    print(json.dumps(run_multiagent_prospective_cycle(), ensure_ascii=False, default=str))
