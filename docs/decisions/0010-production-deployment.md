# 0010 — Production deployment on Azure, and keeping development apart from it

**Status:** Accepted, 2026-11-28
**Decided by:** Person B
**Affects:** `infra/docker`, `connectors/shopify/shpfy-rec-app`, where events and models live

## Context

Until now everything ran on a developer's laptop: Postgres in Docker, the core with
`uvicorn`, the Shopify app with `npm run dev` behind a temporary tunnel. A shop's events
stopped arriving whenever the laptop was off, and the tunnel address changed on every run.
The thesis needs one stable, always-on deployment that real shops can use, while we keep
developing on our laptops without touching its data.

## Decision

### One VM, everything in Docker Compose

The whole stack runs on a single Azure VM from `infra/docker/docker-compose.prod.yml`:

| Container | What it is | Reachable from |
| --- | --- | --- |
| `caddy` | Reverse proxy, HTTPS | The internet (ports 80, 443) |
| `core` | The FastAPI service | Other containers only |
| `shopify-app` | The Shopify connector (prod app) | Other containers only |
| `postgres` | The core's database | Other containers only |

```
internet ─▶ caddy ─┬─ /v1/*, /health ─▶ core ─▶ postgres
                   └─ everything else ─▶ shopify-app ─▶ core (http://core:8000)
```

- **Only Caddy has a public port.** The others talk to each other by service name on the
  private network Compose creates. The database is never exposed.
- **Caddy gets and renews the HTTPS certificate by itself** for the VM's DNS name. Routing is
  by path, in `infra/docker/Caddyfile`.
- **The app calls the core directly** at `http://core:8000`, not back out through the
  internet.

Redis and Prometheus/Grafana are not deployed yet.

### The core image

`infra/docker/core.Dockerfile`: Python 3.11, every package pinned
(`core-constraints.txt`), not run as root. **It runs `alembic upgrade head` before starting**,
so every deploy brings the database schema up to date with no manual step to forget.

### What lives outside the containers

- **Data** is in named volumes: `pgdata` (events, stores), `shopify_data` (the app's sessions
  and each shop's core key), and Caddy's certificates. They survive restarts, rebuilds and
  `docker compose down`. `down -v` deletes them, so it is never used in production.
- **Model files** are in a folder on the VM (`MODELS_DIR`), outside git and outside the image,
  mounted **read-only** into `core`. The API only reads models; it never writes them.
- **Secrets** are in `infra/docker/.env` on the VM only, made from `.env.prod.example`. A
  missing value stops Compose with a message instead of starting with a blank secret.

### Access to the VM

SSH with a key only. Azure's network rule allows port 22 only from listed IP addresses, so
SSH from a new network times out until its IP is added in the portal (VM → Networking).
Everything else is done on the VM with `docker compose -f infra/docker/docker-compose.prod.yml
...` (`ps`, `logs`, `exec postgres psql`, `up -d --build` to deploy).

### Two Shopify apps, two stores

The same code in `connectors/shopify/shpfy-rec-app` is registered in Shopify as two separate
apps:

| | Dev app (`shpfy-rec-app`) | Prod app (`Recommender`) |
| --- | --- | --- |
| Config | `shopify.app.toml` | `shopify.app.production.toml` |
| Server | A laptop, `npm run dev`, temporary tunnel | The VM, fixed domain |
| Core and database | Local `uvicorn` and Docker Postgres | `core` and `postgres` on the VM |
| Storefront proxy path | `/apps/recs-dev` | `/apps/recs` |
| Installed on | The dev store only | The prod store only |

**Where an event ends up is decided by three addresses**, one per hop:

1. The **web pixel** sends to `<appUrl>/pixel`. `appUrl` is a per-store setting that the app
   writes when it is opened in that store's admin: the tunnel for the dev app, the domain for
   the prod app.
2. That **app server** forwards to `CORE_API_URL`: `localhost:8000` for dev, `core:8000` in
   production.
3. That **core** writes to `DATABASE_URL`: the laptop's Postgres, or the VM's.

No component knows whether it is "dev" or "prod"; each only knows the next address. The
separation holds as long as these three settings point the right way.

**Each app is installed on its own store.** When both apps were installed on the same store,
its pages loaded both pixels and every event was written to both databases. `npm run dev`
also installs its live preview (with its pixel) on whichever store the CLI is attached to
(`.shopify/project.json`, not committed), so that must be the dev store.

The proxy paths differ because a store can route one path to only one app.

### Verified

With the dev app on the dev store and the prod app on the prod store, counting rows in both
`events` tables before and after:

| Test | Local database | Production database |
| --- | --- | --- |
| 5 events on the dev store | +5 | unchanged |
| 3 events on the prod store | unchanged | +3 |

## Considered instead

- **Kubernetes.** Rejected in CLAUDE.md: complexity beyond one VM.
- **A managed Azure database.** More cost and setup; Postgres in a container on the same VM,
  with a named volume, is enough until there is more than one VM.
- **Opening Postgres's port** to look at the data. Not needed: `docker compose exec postgres
  psql` over SSH does it without exposing the database.
- **One Shopify app for both development and production.** Its URL can point to only one
  server, so development would either break production or need its own deployment anyway.
- **Both apps on one store.** Duplicates every event, as found above.

## Consequences

- Deploying is by hand: `git pull` and `docker compose ... up -d --build` on the VM. Only
  changed containers are rebuilt; data is kept.
- The prod store's events are production data. Testing happens on the dev store.
- After every `npm run dev`, the dev app must be opened once in the dev store's admin, or its
  pixel keeps sending to the previous tunnel and events are lost.
- Retraining (0009) will need write access to the models folder, which `core` does not have.
  That is a separate job with its own mount, to be decided with the retraining schedule.

## Limits

- **One VM:** no failover. If it is down, recommendations and event collection stop.
- **No backups** of the production database yet.
- **No monitoring** and **no CI/CD** yet (`.github/workflows` is empty).
- **The API still serves one model to every store** (`MODEL_PATH`). Serving each store's own
  model from 0009 is the next change.
