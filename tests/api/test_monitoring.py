"""GET /metrics and the counts behind it.

The counts live for the whole test run, shared by every test, so each test reads a count
before and after its own requests and checks the difference.
"""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from core.api import auth
from core.api.main import app
from core.api.model import get_fallback, get_model
from core.api.monitoring import FALLBACK, MODEL, NOBODY, UNMATCHED
from core.api.routes import events as events_route
from core.db.session import get_db
from core.models.base import ColdStartError

AUTH = {"Authorization": "Bearer metrics-key"}
STORE_ID = "st_metrics"


def count(name: str, **labels: str) -> float:
    """A count's current value; 0 if it has not been recorded yet."""
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def model():
    model = MagicMock()
    model.similar_items.return_value = [("257", 3.0), ("88", 2.0)]
    return model


@pytest.fixture
def fallback():
    fallback = MagicMock()
    fallback.similar_items.return_value = [("9", 700.0)]
    return fallback


@pytest.fixture
def client(monkeypatch, model, fallback):
    # Stands in for the stores table: only "metrics-key" belongs to a store.
    monkeypatch.setattr(
        auth, "find_store_id", lambda session, key: STORE_ID if key == "metrics-key" else None
    )
    # Every event in a batch is new unless a test says otherwise.
    monkeypatch.setattr(
        events_route, "save_events", lambda session, store_id, events: (len(events), 0)
    )
    app.dependency_overrides[get_db] = lambda: MagicMock()
    app.dependency_overrides[get_model] = lambda: model
    app.dependency_overrides[get_fallback] = lambda: fallback
    yield TestClient(app)
    app.dependency_overrides.clear()


def recommended_by(answered_by: str) -> float:
    return count("recsys_recommendations_total", store_id=STORE_ID, answered_by=answered_by)


# ---- The page ------------------------------------------------------------------------


def test_metrics_page_lists_the_counts(client):
    client.get("/v1/recommendations?item_id=100", headers=AUTH)

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    for name in [
        "recsys_http_requests_total",
        "recsys_http_request_duration_seconds_bucket",
        "recsys_recommendations_total",
    ]:
        assert name in response.text


def test_metrics_page_needs_no_api_key(client):
    # Prometheus has no store key. The page is kept private by the network instead (Caddy
    # never forwards /metrics).
    assert client.get("/metrics").status_code == 200


def test_metrics_page_is_not_in_the_public_api_docs(client):
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


# ---- Recommendations: what answered ---------------------------------------------------


def test_a_product_the_model_knows_counts_as_model(client):
    before = recommended_by(MODEL)

    client.get("/v1/recommendations?item_id=100", headers=AUTH)

    assert recommended_by(MODEL) == before + 1


def test_an_unknown_product_counts_as_fallback(client, model):
    model.similar_items.side_effect = ColdStartError("unknown item")
    before_fallback, before_model = recommended_by(FALLBACK), recommended_by(MODEL)

    client.get("/v1/recommendations?item_id=unknown", headers=AUTH)

    assert recommended_by(FALLBACK) == before_fallback + 1
    assert recommended_by(MODEL) == before_model


def test_a_store_without_a_model_counts_as_nobody(client):
    app.dependency_overrides[get_model] = lambda: None
    before = recommended_by(NOBODY)

    response = client.get("/v1/recommendations?item_id=100", headers=AUTH)

    assert response.json() == {"items": []}
    assert recommended_by(NOBODY) == before + 1


def test_a_missing_fallback_file_counts_as_nobody(client, model):
    model.similar_items.side_effect = ColdStartError("unknown item")
    app.dependency_overrides[get_fallback] = lambda: None
    before = recommended_by(NOBODY)

    client.get("/v1/recommendations?item_id=unknown", headers=AUTH)

    assert recommended_by(NOBODY) == before + 1


def test_a_rejected_request_is_not_counted_as_answered(client):
    before = sum(recommended_by(source) for source in [MODEL, FALLBACK, NOBODY])

    client.get("/v1/recommendations?item_id=100")  # no key: 401

    assert sum(recommended_by(source) for source in [MODEL, FALLBACK, NOBODY]) == before


def test_a_stores_counts_all_start_at_zero_when_it_is_first_seen(client, monkeypatch):
    # A new store, so nothing has been counted for it yet in this test run.
    monkeypatch.setattr(auth, "find_store_id", lambda session, key: "st_brand_new")

    client.get("/v1/recommendations?item_id=100", headers=AUTH)

    def value(name: str, **labels: str) -> float | None:
        return REGISTRY.get_sample_value(name, {"store_id": "st_brand_new", **labels})

    assert value("recsys_recommendations_total", answered_by=MODEL) == 1
    # Exist, at 0, rather than missing: a table can show 0% fallback, not "-".
    assert value("recsys_recommendations_total", answered_by=FALLBACK) == 0
    assert value("recsys_recommendations_total", answered_by=NOBODY) == 0
    for event_type in ["view", "cart", "purchase"]:
        assert value("recsys_events_received_total", event_type=event_type) == 0
    assert value("recsys_events_duplicates_total") == 0


# ---- Events ---------------------------------------------------------------------------


def event(event_id: str, event_type: str) -> dict:
    return {
        "event_id": event_id,
        "user_id": "u1",
        "item_id": "i1",
        "event_type": event_type,
        "timestamp": "2026-12-05T12:00:00Z",
        **({"order_id": "o1"} if event_type == "purchase" else {}),
    }


def received(event_type: str) -> float:
    return count("recsys_events_received_total", store_id=STORE_ID, event_type=event_type)


def test_events_are_counted_by_type(client):
    before = {t: received(t) for t in ["view", "cart", "purchase"]}

    client.post(
        "/v1/events",
        json=[event("e1", "view"), event("e2", "view"), event("e3", "purchase")],
        headers=AUTH,
    )

    assert received("view") == before["view"] + 2
    assert received("purchase") == before["purchase"] + 1
    assert received("cart") == before["cart"]


def test_duplicates_are_counted(client, monkeypatch):
    monkeypatch.setattr(
        events_route, "save_events", lambda session, store_id, events: (1, len(events) - 1)
    )
    before = count("recsys_events_duplicates_total", store_id=STORE_ID)

    client.post("/v1/events", json=[event(f"e{i}", "view") for i in range(3)], headers=AUTH)

    assert count("recsys_events_duplicates_total", store_id=STORE_ID) == before + 2


def test_a_rejected_batch_counts_no_events(client):
    before = received("view")

    # Invalid: the timestamp has no UTC offset, so the whole batch is refused with 422.
    bad = event("e1", "view") | {"timestamp": "2026-12-05T12:00:00"}
    response = client.post("/v1/events", json=[event("e0", "view"), bad], headers=AUTH)

    assert response.status_code == 422
    assert received("view") == before


# ---- Every request: count and time ----------------------------------------------------


def requests(route: str, status: str, method: str = "GET") -> float:
    return count("recsys_http_requests_total", method=method, route=route, status=status)


def test_requests_are_counted_by_route_template_and_status(client):
    before_ok = requests("/v1/recommendations", "200")
    before_unauthorised = requests("/v1/recommendations", "401")

    # Different products, one route: the label is the template, not the address sent.
    client.get("/v1/recommendations?item_id=1", headers=AUTH)
    client.get("/v1/recommendations?item_id=2", headers=AUTH)
    client.get("/v1/recommendations?item_id=3")

    assert requests("/v1/recommendations", "200") == before_ok + 2
    assert requests("/v1/recommendations", "401") == before_unauthorised + 1


def test_an_unknown_address_is_counted_under_one_label(client):
    before = requests(UNMATCHED, "404")

    client.get("/v1/made-up-1")
    client.get("/v1/made-up-2")

    assert requests(UNMATCHED, "404") == before + 2
    assert requests("/v1/made-up-1", "404") == 0


def test_requests_are_timed(client):
    name = "recsys_http_request_duration_seconds_count"
    before = count(name, method="POST", route="/v1/events")

    client.post("/v1/events", json=[event("e1", "view")], headers=AUTH)

    assert count(name, method="POST", route="/v1/events") == before + 1


def test_prometheus_reading_the_page_is_not_counted_as_traffic(client):
    client.get("/metrics")
    client.get("/metrics")

    assert requests("/metrics", "200") == 0
