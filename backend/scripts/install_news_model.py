"""Download the pinned local news model with an explicit, safe allow-list.

This script is intentionally separate from the API.  It must be invoked
manually, downloads only the files required by Transformers, never uses an
access token, never executes model code, and writes a provenance manifest with
SHA-256 hashes.  The model directory is ignored by Git.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


REPO_ID = "tabularisai/ModernFinBERT"
REVISION = "cc8daf05c1bbb3596f621de4f1d21adc003ec416"
EXPECTED_WEIGHTS_SHA256 = "498df8a37d2c2e6c8bb74561b7c670d8bdf37e7595c169b939d1a6825fa78dec"
FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
DEFAULT_TARGET = Path(__file__).resolve().parents[1] / "data" / "news-models" / "ModernFinBERT-cc8daf0"


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    target = Path(os.environ.get("QUANTLAB_NLP_MODEL_PATH", str(DEFAULT_TARGET))).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = target / "manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (existing.get("model_id"), existing.get("revision")) != (REPO_ID, REVISION):
            raise RuntimeError("La ruta destino ya contiene otro modelo; no se sobrescribió.")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Falta huggingface-hub. Instala requirements-news-nlp.txt en el entorno virtual.") from exc

    for filename in FILES:
        hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            revision=REVISION,
            local_dir=target,
            token=False,
        )

    missing = [filename for filename in FILES if not (target / filename).is_file()]
    if missing:
        raise RuntimeError("La descarga no produjo todos los archivos requeridos: " + ", ".join(missing))
    weights_hash = sha256_file(target / "model.safetensors")
    if weights_hash != EXPECTED_WEIGHTS_SHA256:
        raise RuntimeError("El SHA-256 de model.safetensors no coincide con la revisión fijada.")
    manifest = {
        "model_id": REPO_ID,
        "revision": REVISION,
        "source_url": f"https://huggingface.co/{REPO_ID}/tree/{REVISION}",
        "license_declared_by_model_card": "Apache-2.0",
        "license_warning": "La procedencia y licencia completa de los datos de entrenamiento no está auditada.",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {
            filename: {"sha256": sha256_file(target / filename), "bytes": (target / filename).stat().st_size}
            for filename in FILES
        },
        "weights_sha256": weights_hash,
        "safe_serialization": True,
        "trust_remote_code": False,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"target": str(target), "model_id": REPO_ID, "revision": REVISION, "weights_sha256": weights_hash}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error instalando el modelo NLP: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
