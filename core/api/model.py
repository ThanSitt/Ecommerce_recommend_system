"""The model the API answers from.

Each store is served the files in its own folder, models/<store_id>/, written by
core.training.retrain. A file is read once, on the first request that needs it, and kept in
memory; every later request reuses it. When a file is replaced, the
next request loads the new one; no restart is needed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock

from fastapi import Depends

from core.api.auth import get_store_id
from core.config import Settings, get_settings
from core.models.base import Recommender
from core.models.loading import current_model_path, fallback_path, load_model

logger = logging.getLogger(__name__)


# For each file: when it last changed, and the model loaded from it.
_loaded: dict[Path, tuple[int, Recommender]] = {}
_lock = Lock()


def _load(path: Path) -> Recommender:
    changed_at = path.stat().st_mtime_ns
    cached = _loaded.get(path)
    if cached is None or cached[0] != changed_at:
        logger.info("MODEL %s: new file, WAITING for the lock", path.name)
        with _lock:  # only one request loads; the others wait here
            # Check again: another request may have loaded it while this one waited.
            cached = _loaded.get(path)
            if cached is None or cached[0] != changed_at:
                logger.info("MODEL %s: LOADING", path.name)
                cached = (changed_at, load_model(path))
                _loaded[path] = cached
                logger.info("MODEL %s: LOADED", path.name)
            else:
                logger.info("MODEL %s: already loaded by another request", path.name)
    return cached[1]


def get_model(
    store_id: str = Depends(get_store_id),
    settings: Settings = Depends(get_settings),
) -> Recommender | None:
    """FastAPI dependency: the requesting store's model, or None if it has none yet."""
    path = current_model_path(settings.models_dir, store_id)
    logger.info("store %s: model path %s", store_id, path)
    if not path.is_file():
        return None
    return _load(path)


def get_fallback(
    store_id: str = Depends(get_store_id),
    settings: Settings = Depends(get_settings),
) -> Recommender | None:
    """FastAPI dependency: the fallback model saved beside the main one, for when the main
    one has no basis to answer. None if there is no such file."""
    path = fallback_path(current_model_path(settings.models_dir, store_id))
    logger.info("store %s: fallback path %s", store_id, path)
    if not path.is_file():
        return None
    return _load(path)
