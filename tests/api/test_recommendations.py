"""GET /v1/recommendations, tested with a fake model.

The model is replaced by a fake that returns fixed answers, so these tests cover the route
itself: auth, parameters and response shape. What the model answers is tested in
tests/core.
"""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from core.api import auth
from core.api.main import app
from core.api.model import get_fallback, get_model
from core.config import Settings, get_settings
from core.db.session import get_db
from core.models.base import ColdStartError
from core.models.loading import current_model_path
from core.training.train import train

AUTH = {"Authorization": "Bearer test-key"}
STORE = "st_test"  # the store "test-key" belongs to (see the client fixture)


@pytest.fixture
def fake_model():
    model = MagicMock()
    model.similar_items.return_value = [("257", 3.0), ("88", 2.0), ("12", 1.0)]
    return model


@pytest.fixture
def client(fake_model, monkeypatch, tmp_path):
    # Stands in for the stores table: only "test-key" belongs to a store.
    monkeypatch.setattr(
        auth, "find_store_id", lambda session, key: STORE if key == "test-key" else None
    )
    # Settings of its own, so no test depends on the local .env or on model files on disk.
    # The folder is empty, so there is no fallback unless a test provides one.
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, database_url="unused", core_admin_key="unused",
        models_dir=str(tmp_path),
    )
    app.dependency_overrides[get_db] = lambda: MagicMock()
    app.dependency_overrides[get_model] = lambda: fake_model
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_returns_item_ids_best_first(client, fake_model):
    response = client.get("/v1/recommendations?item_id=100&n=3", headers=AUTH)

    assert response.status_code == 200
    assert response.json() == {"items": ["257", "88", "12"]}
    fake_model.similar_items.assert_called_once_with("100", n=3)


def test_n_defaults_to_10(client, fake_model):
    client.get("/v1/recommendations?item_id=100", headers=AUTH)

    fake_model.similar_items.assert_called_once_with("100", n=10)


def test_missing_key_is_rejected(client):
    response = client.get("/v1/recommendations?item_id=100")

    assert response.status_code == 401


def test_item_id_is_required(client):
    response = client.get("/v1/recommendations", headers=AUTH)

    assert response.status_code == 422


@pytest.mark.parametrize("n", [0, 51])
def test_n_out_of_range_is_rejected(client, n):
    response = client.get(f"/v1/recommendations?item_id=100&n={n}", headers=AUTH)

    assert response.status_code == 422


def test_store_without_a_model_gets_no_model(tmp_path):
    # A store that has no trained model yet is not an error: the route answers an empty list.
    settings = Settings(
        _env_file=None, database_url="unused", core_admin_key="unused",
        models_dir=str(tmp_path),
    )

    assert get_model(store_id=STORE, settings=settings) is None


# ---- Fallback: the model has no basis to answer -------------------------------------


@pytest.fixture
def cold_model(fake_model):
    fake_model.similar_items.side_effect = ColdStartError("unknown item")
    return fake_model


def test_unknown_product_gets_the_fallback_list(client, cold_model):
    fallback = MagicMock()
    fallback.similar_items.return_value = [("9", 700.0), ("8", 600.0)]
    app.dependency_overrides[get_fallback] = lambda: fallback

    response = client.get("/v1/recommendations?item_id=unknown&n=2", headers=AUTH)

    assert response.status_code == 200
    assert response.json() == {"items": ["9", "8"]}
    fallback.similar_items.assert_called_once_with("unknown", n=2)


def test_no_fallback_file_gives_an_empty_list_not_an_error(client, cold_model):
    app.dependency_overrides[get_fallback] = lambda: None

    response = client.get("/v1/recommendations?item_id=unknown", headers=AUTH)

    assert response.status_code == 200
    assert response.json() == {"items": []}


def test_fallback_is_not_used_when_the_model_answers(client):
    fallback = MagicMock()
    app.dependency_overrides[get_fallback] = lambda: fallback

    client.get("/v1/recommendations?item_id=100", headers=AUTH)

    fallback.similar_items.assert_not_called()


def test_files_written_by_training_serve_the_fallback(client, cold_model, tmp_path):
    # No fake fallback here: the real file that training writes, read the way the API does.
    trained, _, _ = train("fixture", "random", current_model_path(tmp_path, STORE))
    settings = Settings(
        _env_file=None, database_url="unused", core_admin_key="unused",
        models_dir=str(tmp_path),
    )
    app.dependency_overrides[get_settings] = lambda: settings

    response = client.get("/v1/recommendations?item_id=unknown&n=3", headers=AUTH)

    assert response.status_code == 200
    assert len(response.json()["items"]) == 3
    assert trained.name == "random"  # the main model was random; the answer is the fallback
    fallback = get_fallback(store_id=STORE, settings=settings)
    assert fallback.name == "recent"
    assert response.json()["items"] == [item for item, _ in fallback.similar_items("unknown", n=3)]


def test_real_item_to_item_files_through_the_real_endpoint(client, tmp_path):
    # Nothing fake but the stores table: the files training writes, loaded by the API as in
    # production.
    trained, _, prepared = train("fixture", "item-to-item", current_model_path(tmp_path, STORE))
    settings = Settings(
        _env_file=None, database_url="unused", core_admin_key="unused",
        models_dir=str(tmp_path),
    )
    app.dependency_overrides[get_settings] = lambda: settings
    del app.dependency_overrides[get_model]

    known = prepared.grid.item_ids[0]
    known_response = client.get(f"/v1/recommendations?item_id={known}&n=3", headers=AUTH)
    unknown_response = client.get("/v1/recommendations?item_id=not-in-the-shop&n=3", headers=AUTH)

    # A product the model knows gets its neighbours.
    assert known_response.status_code == 200
    assert known_response.json()["items"] == [
        item for item, _ in trained.similar_items(known, n=3)
    ]
    # One it doesn't know used to be a 500. Now it gets recent best sellers.
    assert unknown_response.status_code == 200
    assert unknown_response.json()["items"] == [
        item for item, _ in get_fallback(store_id=STORE, settings=settings).similar_items(
            "not-in-the-shop", n=3
        )
    ]


def test_missing_fallback_file_gives_none(tmp_path):
    settings = Settings(
        _env_file=None, database_url="unused", core_admin_key="unused",
        models_dir=str(tmp_path),
    )
    assert get_fallback(store_id=STORE, settings=settings) is None
