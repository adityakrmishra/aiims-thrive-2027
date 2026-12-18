"""Shared helpers used by every numbered script in this pipeline."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

load_dotenv(ROOT / ".env")


def get_adaption_client():
    """Return an initialized Adaption client, failing loudly if the key is missing."""
    from adaption import Adaption  # imported here so scripts that don't need it stay fast

    api_key = os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ADAPTION_API_KEY is not set. Copy .env.example to .env and paste "
            "your key in, or `export ADAPTION_API_KEY=...` before running this script."
        )
    return Adaption(api_key=api_key)


def save_jsonl(records, path):
    """Write a list of dicts to a .jsonl file, one record per line."""
    import json

    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(records)} rows -> {path}")
