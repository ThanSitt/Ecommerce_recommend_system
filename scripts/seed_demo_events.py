"""Fill one Shopify dev store with generated shopper events, so the demo recommends real products.

DEMO DATA ONLY. These events are invented; any accuracy measured on them is meaningless and
must never appear in results (CLAUDE.md, "Data rules").

Steps:
  1. Read the products from a Shopify product export (data/raw/shopify_products_export.csv):
     only active, published, non-gift-card products, with their tags as preference groups.
  2. The export has handles, not product IDs, so take the IDs from the storefront's public
     /products.json, saved to data/raw/shopify_products.json (open
     https://<shop>.myshopify.com/products.json?limit=250 in a browser past the password page).
  3. Generate shoppers who mostly browse one or two groups, add some items to the cart and buy
     a few, spread over the last N days so the retraining gate has a holdout week.
  4. Save through core.db.events.save_events, the same function POST /v1/events uses. Event IDs
     are fixed by the seed, so running the script twice adds nothing.

    python scripts/seed_demo_events.py --store st_71bd23ba7715e590
    python -m core.training.retrain --store st_71bd23ba7715e590
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.api.schemas import Event  # noqa: E402
from core.db.events import save_events  # noqa: E402
from core.db.session import get_session  # noqa: E402

EXPORT = ROOT / "data/raw/shopify_products_export.csv"
IDS = ROOT / "data/raw/shopify_products.json"
CHUNK = 5_000


def read_export(path: Path) -> dict[str, str]:
    """handle -> preference group, for products a shopper can actually open."""
    products: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            # Variant rows repeat the handle with an empty Title; the first row has the product.
            if not row["Title"]:
                continue
            if row["Status"] != "active" or row["Published"] != "true" or row["Gift Card"] == "true":
                continue
            group = row["Type"].strip() or row["Tags"].strip() or "other"
            products[row["Handle"]] = group.lower()
    return products


def product_ids_by_handle(path: Path) -> dict[str, str]:
    """handle -> numeric product ID, from the storefront's /products.json saved to a file."""
    with path.open(encoding="utf-8") as f:
        products = json.load(f)["products"]
    return {p["handle"]: str(p["id"]) for p in products}


def post_events(api_url: str, api_key: str, events: list[Event]) -> tuple[int, int]:
    body = json.dumps([e.model_dump(mode="json", exclude_none=True) for e in events]).encode()
    request = urllib.request.Request(
        api_url.rstrip("/") + "/v1/events", data=body, method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"POST /v1/events failed: {error.code} {error.read().decode()[:500]}") from error
    return result["inserted"], result["duplicates"]


def generate(items: dict[str, str], users: int, days: int, seed: int) -> list[Event]:
    """items: product ID -> group. Shoppers with group preferences and a view > cart > purchase funnel."""
    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for item, group in items.items():
        groups.setdefault(group, []).append(item)
    all_items = list(items)
    # Fixed popularity per item, so some products are clearly more popular than others.
    popularity = {item: 1 / (rank + 1) for rank, item in enumerate(rng.sample(all_items, len(all_items)))}

    def pick(pool: list[str]) -> str:
        return rng.choices(pool, weights=[popularity[i] for i in pool])[0]

    now = datetime.now(timezone.utc).replace(microsecond=0)
    events: list[Event] = []
    for u in range(users):
        user_id = f"demo-{seed}-u{u}"
        liked = rng.sample(list(groups), k=min(len(groups), rng.choice([1, 1, 2])))
        pool = [i for g in liked for i in groups[g]]
        n = 0
        for s in range(rng.randint(1, 3)):
            t = now - timedelta(days=rng.uniform(0, days), minutes=30)
            viewed: list[str] = []
            for _ in range(rng.randint(3, 8)):
                # Mostly the shopper's own groups; sometimes anything in the store.
                item = pick(pool) if rng.random() < 0.85 else pick(all_items)
                viewed.append(item)
                t += timedelta(seconds=rng.randint(20, 180))
                events.append(Event(event_id=f"demo-{seed}-{u}-{n}", user_id=user_id,
                                    item_id=item, event_type="view", timestamp=t))
                n += 1
            carted = [i for i in dict.fromkeys(viewed) if rng.random() < 0.35]
            for item in carted:
                t += timedelta(seconds=rng.randint(10, 60))
                events.append(Event(event_id=f"demo-{seed}-{u}-{n}", user_id=user_id,
                                    item_id=item, event_type="cart", timestamp=t))
                n += 1
            bought = [i for i in carted if rng.random() < 0.5]
            if bought:
                t += timedelta(minutes=rng.randint(2, 10))
                order_id = f"demo-{seed}-{u}-o{s}"
                for item in bought:
                    events.append(Event(event_id=f"demo-{seed}-{u}-{n}", user_id=user_id,
                                        item_id=item, event_type="purchase",
                                        order_id=order_id, timestamp=t))
                    n += 1
    return events


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", help="core store_id: write straight to the local database")
    parser.add_argument("--api-url", help="send through POST /v1/events instead, e.g. https://<domain>")
    parser.add_argument("--api-key", default=os.environ.get("SEED_API_KEY"),
                        help="the store's core API key (or set SEED_API_KEY)")
    parser.add_argument("--export", type=Path, default=EXPORT, help="Shopify product export CSV")
    parser.add_argument("--ids", type=Path, default=IDS,
                        help="the storefront's /products.json, saved to a file")
    parser.add_argument("--users", type=int, default=600)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.api_url and not args.api_key:
        parser.error("--api-url needs --api-key (or SEED_API_KEY)")
    if not args.api_url and not args.store:
        parser.error("give --store (local database) or --api-url and --api-key")

    groups_by_handle = read_export(args.export)
    ids = product_ids_by_handle(args.ids)

    items = {ids[h]: g for h, g in groups_by_handle.items() if h in ids}
    missing = sorted(set(groups_by_handle) - set(ids))
    print(f"{len(items)} products matched", f"(not in products.json: {missing})" if missing else "")
    if not items:
        raise SystemExit("No products to generate events for.")
    for item, group in sorted(items.items(), key=lambda x: x[1]):
        print(f"  {item}  {group}")

    events = generate(items, args.users, args.days, args.seed)
    inserted = duplicates = 0
    if args.api_url:
        # Through the public API, like any connector: the key decides the store.
        for start in range(0, len(events), CHUNK):
            i, d = post_events(args.api_url, args.api_key, events[start:start + CHUNK])
            inserted, duplicates = inserted + i, duplicates + d
    else:
        with get_session() as session:
            for start in range(0, len(events), CHUNK):
                i, d = save_events(session, args.store, events[start:start + CHUNK])
                inserted, duplicates = inserted + i, duplicates + d
            session.commit()

    counts = {t: sum(e.event_type == t for e in events) for t in ("view", "cart", "purchase")}
    print(f"Generated {len(events)} events {counts} -> inserted {inserted}, duplicates {duplicates}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
