"""Configuración local del backend sin exponer secretos.

La configuración se carga desde ``backend/.env.local`` independientemente del
directorio de trabajo. ``python-dotenv`` usa ``override=False`` para que una
variable de entorno ya existente siempre tenga prioridad.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


BACKEND_ROOT = Path(__file__).resolve().parent
ENV_LOCAL_PATH = BACKEND_ROOT / ".env.local"


def load_backend_env(env_path: Path | str = ENV_LOCAL_PATH) -> bool:
    """Carga un archivo local si existe, sin reemplazar el entorno existente."""

    path = Path(env_path).expanduser().resolve()
    if not path.is_file():
        return False
    load_dotenv(dotenv_path=path, override=False)
    return True


def get_config(name: str, default: str | None = None, *, env_path: Path | str = ENV_LOCAL_PATH) -> str | None:
    """Devuelve una variable después de cargar la configuración local."""

    load_backend_env(env_path)
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def require_config(name: str, *, env_path: Path | str = ENV_LOCAL_PATH) -> str:
    """Exige una variable sin revelar su valor en errores ni registros."""

    loaded = load_backend_env(env_path)
    value = os.environ.get(name, "").strip()
    if value:
        return value

    path = Path(env_path).expanduser().resolve()
    if loaded:
        detail = f"{path} no define {name}"
    else:
        detail = f"no existe {path} y tampoco se definió {name} en el entorno"
    raise RuntimeError(
        f"Falta configuración requerida: {name}; {detail}. "
        f"Configúrala en {path} o como variable de entorno."
    )


# Hace que cualquier módulo del backend que importe config.py respete el archivo
# local, pero no falla aquí: solo las configuraciones obligatorias fallan al usarse.
load_backend_env()
