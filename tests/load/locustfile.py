"""Load test for the core: simulated shoppers browsing product pages.

What one simulated shopper does, and why
----------------------------------------
On a real store, every product page a shopper opens causes two calls to the core:
the recommendations widget asks for `GET /v1/recommendations` for that product, and
the connector forwards a `view` event with `POST /v1/events`. Now and then the shopper
also adds the product to the cart or buys it. This file repeats that pattern.


"""

from __future__ import annotations

import os
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path

from locust import HttpUser, LoadTestShape, between, task

# Per product view, from Retailrocket's totals (see the module docstring).
CART_PER_VIEW = 69_332 / 2_664_312
PURCHASE_PER_VIEW = 22_457 / 2_664_312


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Set {name} before starting Locust (see tests/load/locustfile.py).")
    return value


def _load_items(path: str) -> list[str]:
    items = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if not items:
        raise SystemExit(f"{path} has no item IDs.")
    return items


KEY = _required("LOAD_KEY")
ITEMS = _load_items(_required("LOAD_ITEMS_FILE"))


def _event(user_id: str, item_id: str, event_type: str, order_id: str | None = None) -> dict:
    event = {
        "event_id": uuid.uuid4().hex,
        "user_id": user_id,
        "item_id": item_id,
        "event_type": event_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if order_id is not None:
        event["order_id"] = order_id
    return event


class Shopper(HttpUser):
    # A pause between product pages. Shorter than a real shopper's, so each simulated
    # user produces more traffic; the load is raised by adding users.
    wait_time = between(1, 3)

    def on_start(self) -> None:
        # Anonymous, like the real connectors send: never a name or an email.
        self.user_id = f"load-{uuid.uuid4().hex}"

    def _send(self, *events: dict) -> None:
        self.client.post(
            "/v1/events",
            json=list(events),
            headers={"Authorization": f"Bearer {KEY}"},
            name="/v1/events",
        )

    @task
    def open_product_page(self) -> None:
        item_id = random.choice(ITEMS)

        # The widget's request, as our Shopify app sends it to the core: n=8 is
        # PRODUCTS_SHOWN + 5 spare in connectors/shopify/shpfy-rec-app/app/routes/
        # proxy.recs.ts. `name` groups every product under one line in the results;
        # otherwise each item_id would be counted as its own endpoint.
        self.client.get(
            "/v1/recommendations",
            params={"item_id": item_id, "n": 8},
            headers={"Authorization": f"Bearer {KEY}"},
            name="/v1/recommendations",
        )

        self._send(_event(self.user_id, item_id, "view"))

        roll = random.random()
        if roll < PURCHASE_PER_VIEW:
            self._send(_event(self.user_id, item_id, "purchase", order_id=uuid.uuid4().hex))
        elif roll < PURCHASE_PER_VIEW + CART_PER_VIEW:
            self._send(_event(self.user_id, item_id, "cart"))


# The stepped run. Defined only when LOAD_STEPS is set, because Locust uses a shape
# class automatically whenever the file contains one, and the free-form run should not.
if os.environ.get("LOAD_STEPS"):
    STEPS = [int(users) for users in os.environ["LOAD_STEPS"].split(",")]
    STEP_SECONDS = int(os.environ.get("LOAD_STEP_SECONDS", "300"))

    class Steps(LoadTestShape):
        """Holds each number of users for STEP_SECONDS, then stops after the last step."""

        def tick(self):
            step = int(self.get_run_time() // STEP_SECONDS)
            if step >= len(STEPS):
                return None
            users = STEPS[step]
            # Spawn rate: reach each step's users within about 10 seconds.
            return users, max(1, users // 10)
