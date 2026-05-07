"""Per-layer DAG merging dispatchers."""

from .extract import merge_extracts
from .fetch import merge_fetches
from .search import merge_searches

__all__ = ["merge_fetches", "merge_searches", "merge_extracts"]
