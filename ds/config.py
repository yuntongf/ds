"""Config helpers: env-var lookups for keys and data paths.

Loads `.env` from the nearest parent directory at import time so callers don't
need to source the file manually. Existing environment variables win — `.env`
only fills in what's missing.
"""

from __future__ import annotations

import os
from pathlib import Path


def _find_dotenv(start: Path) -> Path | None:
    for parent in (start, *start.parents):
        candidate = parent / ".env"
        if candidate.is_file():
            return candidate
    return None


def _load_dotenv() -> None:
    path = _find_dotenv(Path(__file__).resolve())
    if path is None:
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :]
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if (len(value) >= 2) and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            os.environ.setdefault(key, value)
    except OSError:
        pass


_load_dotenv()


def _require(value: str | None, name: str) -> str:
    if not value:
        raise RuntimeError(
            f"{name} is not set. Export it as an env var or pass it explicitly."
        )
    return value


def get_google_ais_key(explicit: str | None = None) -> str:
    return _require(explicit or os.environ.get("GOOGLE_AIS_API_KEY"), "GOOGLE_AIS_API_KEY")


def get_anthropic_key(explicit: str | None = None) -> str:
    return _require(explicit or os.environ.get("ANTHROPIC_API_KEY"), "ANTHROPIC_API_KEY")


def get_openai_key(explicit: str | None = None) -> str:
    return _require(explicit or os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY")


_DEFAULT_MONACO_JSONL = Path.home() / "Projects/monaco/monaco_version_1_release.jsonl"


def get_monaco_jsonl(explicit: str | None = None) -> Path:
    p = explicit or os.environ.get("MONACO_JSONL")
    path = Path(p) if p else _DEFAULT_MONACO_JSONL
    if not path.exists():
        raise FileNotFoundError(
            f"MoNaCo dataset not found at {path}. Set MONACO_JSONL or pass --data."
        )
    return path


def get_dsqa_csv(explicit: str | None = None) -> Path:
    p = explicit or os.environ.get("DSQA_CSV")
    if not p:
        raise RuntimeError(
            "DSQA_CSV is not set. Export it or pass --data pointing to DSQA-full.csv."
        )
    path = Path(p)
    if not path.exists():
        raise FileNotFoundError(f"DeepSearchQA CSV not found at {path}.")
    return path
