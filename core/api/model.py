"""The model the API answers from.

Each store is served the files in its own folder, models/<store_id>/, written by
core.training.retrain. A file is read once, on the first request that needs it, and kept in
memory; every later request reuses it. A new model file is picked up on restart.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import Depends

from core.api.auth import get_store_id
from core.config import Settings, get_settings
from core.models.base import Recommender
from core.models.loading import current_model_path, fallback_path, load_model

logger = logging.getLogger(__name__)


@lru_cache
def _load(path: str) -> Recommender:
    return load_model(path)


def get_model(
    store_id: str = Depends(get_store_id),
    settings: Settings = Depends(get_settings),
) -> Recommender | None:
    """FastAPI dependency: the requesting store's model, or None if it has none yet."""
    path = current_model_path(settings.models_dir, store_id)
    logger.info("store %s: model path %s", store_id, path)
    if not path.is_file():
        return None
    return _load(str(path))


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
    return _load(str(path))
