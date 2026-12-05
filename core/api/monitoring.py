"""What the core counts while it runs, for Prometheus.

GET /metrics lists every count below in Prometheus' text format. Prometheus reads that page
every 15 seconds and keeps the history; Grafana draws charts from it.

/metrics is not public. Caddy forwards only /v1/* and /health to the core
(infra/docker/Caddyfile), so the page can be read only from inside the VM's private network.

Every distinct combination of label values is a separate series that Prometheus stores, so
labels only take values from small sets: a route's template (`/v1/recommendations`), never
the path as sent, which anyone can make up. `store_id` is the one label that grows, by one
series per store, which is fine at this project's scale.
"""

from __future__ import annotations

import time
from collections import Counter as Tally
from collections.abc import Awaitable, Callable, Iterable
from typing import get_args

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    disable_created_metrics,
    generate_latest,
)
from starlette.requests import Request
from starlette.responses import Response

from core.api.schemas import Event

# Otherwise every count gets a second "_created" series (when it started), which nothing
# here uses and which doubles what Prometheus stores.
disable_created_metrics()

# What answered a recommendation request.
MODEL = "model"  # the store's model
FALLBACK = "fallback"  # recent best sellers: the model did not know the product
NOBODY = "nobody"  # an empty list: the store has no model yet, or the fallback file is missing

ANSWERED_BY = (MODEL, FALLBACK, NOBODY)
EVENT_TYPES = get_args(Event.model_fields["event_type"].annotation)

# The route label for a request that matched no route, such as a mistyped address.
UNMATCHED = "unmatched"

REQUESTS = Counter(
    "recsys_http_requests",
    "HTTP requests answered, by route and status code.",
    ["method", "route", "status"],
)
# Buckets in seconds, around the 0.05-5 ms a recommendation takes (docs/decisions/0008).
DURATION = Histogram(
    "recsys_http_request_duration_seconds",
    "Time taken to answer an HTTP request.",
    ["method", "route"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
EVENTS = Counter(
    "recsys_events_received",
    "Events received, by store and event type. Includes duplicates.",
    ["store_id", "event_type"],
)
DUPLICATES = Counter(
    "recsys_events_duplicates",
    "Events discarded because the store already had their event_id.",
    ["store_id"],
)
RECOMMENDATIONS = Counter(
    "recsys_recommendations",
    "Recommendation requests answered, by store and by what answered them.",
    ["store_id", "answered_by"],
)


def count_events(store_id: str, event_types: Iterable[str], duplicates: int) -> None:
    """Record a saved batch: each event by its type, and how many were duplicates."""
    _start_counting(store_id)
    for event_type, n in Tally(event_types).items():
        EVENTS.labels(store_id=store_id, event_type=event_type).inc(n)
    DUPLICATES.labels(store_id=store_id).inc(duplicates)


def count_recommendation(store_id: str, answered_by: str) -> None:
    _start_counting(store_id)
    RECOMMENDATIONS.labels(store_id=store_id, answered_by=answered_by).inc()


def _start_counting(store_id: str) -> None:
    """Create every count of a store, at 0, the first time the store is seen.

    A count that does not exist yet is missing, not 0: a store that never had a fallback
    answer would show "-" instead of 0%, and Prometheus could not measure the growth of a
    count from before it first read it. Creating an existing count again changes nothing.
    """
    for event_type in EVENT_TYPES:
        EVENTS.labels(store_id=store_id, event_type=event_type)
    DUPLICATES.labels(store_id=store_id)
    for answered_by in ANSWERED_BY:
        RECOMMENDATIONS.labels(store_id=store_id, answered_by=answered_by)


async def measure_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Middleware: count every request and time it. /metrics itself is left out, so
    Prometheus' own visits do not show up as traffic."""
    if request.url.path == "/metrics":
        return await call_next(request)
    start = time.perf_counter()
    # Stays 500 if the route raises: the client then gets a 500.
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = _route(request)
        DURATION.labels(method=request.method, route=route).observe(time.perf_counter() - start)
        REQUESTS.labels(method=request.method, route=route, status=str(status)).inc()


def _route(request: Request) -> str:
    """The template of the route that answered, set by FastAPI once a route matches."""
    route = request.scope.get("route")
    return getattr(route, "path", UNMATCHED)


def metrics_page() -> Response:
    """Every count, in Prometheus' text format."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
