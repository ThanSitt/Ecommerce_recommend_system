# 0012 — Monitoring with Prometheus and Grafana

**Status:** Accepted, 2026-12-05. Built and checked locally; first run on the VM pending (see
Limits).
**Decided by:** Person A (taken over from Person B's list)
**Affects:** `core/api` (the `/metrics` page), `infra/docker/docker-compose.prod.yml`,
`infra/monitoring/`, the VM's `.env`

## Context

0011 measures how accurate the models are, offline, on past data. It says nothing about the
running service: whether it is up, how fast it answers, how many events arrive, and how often
a shopper is shown best sellers because the model did not know the product. 0010 deployed the
service to one VM and listed "no monitoring" among its limits. CLAUDE.md names Prometheus and
Grafana as part of the stack, and `prometheus_client` was already a dependency, unused.

The thesis claims a service that stores can rely on, so it needs evidence of the service
running, not only of the model scoring well.

## Decision

```
core ── /metrics ──▶ Prometheus ──▶ Grafana ──▶ a laptop, through an SSH tunnel
         (every 15 s)   (keeps history)  (charts)
```

### What the core counts

`core/api/monitoring.py` keeps the counts; `GET /metrics` lists them in Prometheus' text
format.

| Count | Split by | What it shows |
| --- | --- | --- |
| `recsys_http_requests_total` | method, route, status code | Traffic per endpoint; refused (4xx) and failed (5xx) requests |
| `recsys_http_request_duration_seconds` | method, route | Response times, as a histogram |
| `recsys_events_received_total` | store, event type | Views, cart additions and purchases arriving, duplicates included |
| `recsys_events_duplicates_total` | store | Events discarded as repeats, usually a webhook sent again (0001) |
| `recsys_recommendations_total` | store, what answered | Answered by the model, by the fallback, or by nobody (an empty list) |

- **"What answered" is the live counterpart of 0005's fallback share.** Offline, the fallback
  answered 22% of the product page exam's users (0011). Live, the same share is measured on
  real shoppers, per store.
- **Labels only take values from small sets.** Each distinct combination of label values is a
  separate series that Prometheus stores. So a request is labelled by its route's template
  (`/v1/recommendations`), never by the address as sent, which anyone can make up; any address
  that matches no route counts as `unmatched`. The store is the one label that grows, by one
  series per count per store. User and product IDs are never labels: there are too many, and a
  user ID does not belong in monitoring.
- **Every count of a store starts at 0 the first time the store is seen.** Otherwise a count
  that has not happened yet is missing rather than 0: a store that never needed the fallback
  showed "–" instead of 0%.
- **`/metrics` is left out of its own counts,** so Prometheus' visits do not show up as
  traffic. It is not in the public API description.
- **No new dependency.** The request counting is a 20-line middleware on
  `prometheus_client`, which was already installed.

### Prometheus

`prom/prometheus:v3.16.0` in `docker-compose.prod.yml`, settings in
`infra/monitoring/prometheus.yml`. It reads `core:8000/metrics` every 15 seconds over the
private network Compose creates, and keeps 30 days of history, never more than 1 GB.

### Grafana

`grafana/grafana:13.3.2`. Its link to Prometheus and the "Recommendation service" dashboard
are loaded from `infra/monitoring/grafana/` on every start, so nothing is set up by hand.

- **Git holds the only copy of the dashboard.** Changes saved in the web page are refused; to
  change it, export it as JSON and replace the file.
- **Login:** user `admin`, password `GRAFANA_ADMIN_PASSWORD` from the VM's `.env`. Compose
  refuses to start if it is missing, rather than start Grafana with a blank password. Sign-up
  is off, and so are Grafana's usage reports and update checks.

The dashboard, with a store filter at the top:

| Section | Panels |
| --- | --- |
| At a glance | Core up or down; recommendations served; share answered by the fallback; events received; 95th-percentile response time; server errors |
| Recommendations | Per minute, by what answered; share answered by the fallback over time |
| Events | Per minute, by type; duplicates per minute |
| Stores | One row per store, whatever its platform: events, recommendations, fallback share |
| Service | Response time and requests per endpoint; refused (4xx) and failed (5xx) requests; the core's memory |

Colours follow meaning, in a fixed order, and were checked for colour-blind readers. Red and
yellow are used only for failures, always beside a label.

### Access

Prometheus and Grafana publish their ports on the VM's own address (`127.0.0.1`) only. From a
laptop they are opened through the SSH access 0010 already set up:

    ssh -L 3000:localhost:3000 <vm>    # Grafana
    ssh -L 9090:localhost:9090 <vm>    # Prometheus

No firewall rule changes. Caddy forwards only `/v1/*` and `/health` to the core, so
`/metrics` cannot be reached from the internet either.

### Not monitored, on purpose

- **The retraining job.** It runs and exits, so Prometheus cannot read it at a fixed address.
  Each run's gate decision is already kept in its `report.json` (0009).
- **The Shopify app and the database.** Each would need its own exporter. The core's counts
  already show what the stores send and receive.
- **Alerts.** Nobody is on call for a thesis project. The dashboard is looked at, not watched.

## How it was checked

- **28 tests.** 16 cover the counts: what each request adds and under which labels, that a
  rejected batch counts nothing, and that `/metrics` is not counted.
  12 read the setup files and fail if:
  - anything but Caddy is reachable from the internet;
  - Caddy forwards `/metrics`;
  - Prometheus' target or Grafana's data source does not match a service and its port;
  - a mounted file is not where Compose expects it;
  - an image is not pinned to a version;
  - a dashboard query names a count the core does not publish. A deliberately misspelt name
    was used to confirm the test fails.
- **Prometheus' own checker** (`promtool`, from the official v3.16.0 release) accepted the
  settings file and all 19 dashboard queries.
- **A live run on a laptop:**
  - **Setup:** the real core, with its database and models faked; a real Prometheus reading
    it every 2 seconds; two rounds of made-up traffic from two stores, one with a model and one
    without.
  - **Result:** every dashboard query then ran against Prometheus without an error, and the
    numbers matched what was sent. For example, events came out at 10 views : 2 carts : 1
    purchase per round, and the fallback answered 4 of 19 recommendation requests.
  - **Found and fixed:** the store without fallback answers showed "–" instead of 0%. Hence
    the rule that a store's counts all start at 0.

## Considered instead

- **A ready-made FastAPI instrumentation library.** One more dependency for the 20 lines of
  request counting, and the counts that matter here (events, what answered) would still have to
  be written by hand.
- **Grafana reachable through Caddy, behind its login.** One more public login page to attack,
  for two people who already have SSH.
- **A hosted service (Grafana Cloud, Azure Monitor).** The data would leave the VM, and it
  needs accounts and possibly costs. Self-hosting is part of what the thesis claims.
- **Logs only** (`docker compose logs`). No history and no charts: a slow afternoon cannot be
  told from a broken one.
- **A Pushgateway for the retraining job.** Another service to run, for a job that already
  writes a report.

## Consequences

- **Deploying (Person B, on the VM):**
  1. Add `GRAFANA_ADMIN_PASSWORD` to `infra/docker/.env` **before** the first deploy that
     includes this change. Without it Compose stops with a message; the running stack is not
     touched.
  2. Check there is room: about 300 MB of memory for both, and up to 1 GB of disk.
  3. `docker compose -f infra/docker/docker-compose.prod.yml up -d --build`.
  4. In Prometheus, under Status → Targets, `core` should be **UP**. Grafana should show the
     dashboard.
- **The dashboard is the thesis's evidence of the running service.** A load test (Locust)
  against the VM, with the response-time panel captured during it, gives the performance
  figure.

## Limits

- **Not yet seen on the VM.** The checks above ran on a laptop. The Grafana view itself, and
  the memory panel, which exists only on Linux, are confirmed at the first deploy.
- **Counts restart at 0 when the core restarts**, which every deploy does. The charts measure
  growth and cope with that.
- **The first seconds after a restart are missing from the totals.** Prometheus measures growth
  from the first value it reads. Whatever a store does after a restart, before Prometheus next
  reads the core (at most 15 seconds), is not in the tiles. In the live check, the first of
  two rounds of traffic was missed this way.
- **The tiles are estimates.** Prometheus extrapolates growth to the edges of the time range,
  so totals are approximate (19 real requests showed as about 23 over a very short period).
  Exact totals come from the database.
- **One VM.** If it goes down, so does its monitoring, and nothing outside notices. An outside
  uptime check would cover that, and is not set up.
