"""The monitoring settings agree with the rest of the stack.

No Docker needed: these read the files. They catch the mistakes that would otherwise show up
only on the VM: a renamed service or port, a settings file that is not where the compose
file mounts it from, or a monitoring page opened to the internet.
"""

import json
import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from core.api.main import app

ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / "infra" / "docker"
COMPOSE = DOCKER / "docker-compose.prod.yml"
MONITORING = ROOT / "infra" / "monitoring"
PROMETHEUS = MONITORING / "prometheus.yml"
GRAFANA = MONITORING / "grafana"
DASHBOARD = GRAFANA / "dashboards" / "recommendation-service.json"


@pytest.fixture(scope="module")
def services() -> dict:
    return yaml.safe_load(COMPOSE.read_text())["services"]


@pytest.fixture(scope="module")
def scrape() -> dict:
    (job,) = yaml.safe_load(PROMETHEUS.read_text())["scrape_configs"]
    return job


def test_prometheus_reads_the_cores_metrics_page(services, scrape):
    (target,) = scrape["static_configs"][0]["targets"]
    host, port = target.split(":")

    assert host in services
    assert f"--port {port}" in (DOCKER / "core.Dockerfile").read_text()
    path = scrape.get("metrics_path", "/metrics")  # Prometheus' default
    assert TestClient(app).get(path).status_code == 200


def mounted_from(service: dict, destination: str) -> Path:
    """The folder or file in the repo that a service sees at `destination`."""
    mounts = [volume.split(":") for volume in service["volumes"]]
    (source,) = [src for src, dest, *_ in mounts if dest == destination]
    return (DOCKER / source).resolve()


def test_the_mounted_settings_file_is_the_one_in_the_repo(services):
    assert mounted_from(services["prometheus"], "/etc/prometheus/prometheus.yml") == PROMETHEUS


def test_only_caddy_is_reachable_from_the_internet(services):
    for name, service in services.items():
        if name == "caddy":
            continue
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} publicly"


def test_caddy_never_forwards_metrics(services):
    caddyfile = (DOCKER / "Caddyfile").read_text()
    (core_paths,) = re.findall(r"@core path (.+)", caddyfile)

    assert "/metrics" not in core_paths.split()
    assert "/*" not in core_paths.split()


@pytest.mark.parametrize(
    ("service", "pattern"),
    [
        ("prometheus", r"prom/prometheus:v\d+\.\d+\.\d+"),
        ("grafana", r"grafana/grafana:\d+\.\d+\.\d+"),
    ],
)
def test_monitoring_images_are_pinned_to_a_version(services, service, pattern):
    assert re.fullmatch(pattern, services[service]["image"])


# ---- Grafana ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def datasource() -> dict:
    path = GRAFANA / "provisioning" / "datasources" / "prometheus.yml"
    (source,) = yaml.safe_load(path.read_text())["datasources"]
    return source


@pytest.fixture(scope="module")
def dashboard() -> dict:
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


def test_grafana_reads_prometheus_by_service_name_and_port(services, datasource):
    host, port = datasource["url"].removeprefix("http://").split(":")

    assert host in services
    container_ports = {str(p).rsplit(":", 1)[-1] for p in services[host]["ports"]}
    assert port in container_ports


def test_grafana_finds_its_settings_and_dashboard_where_they_are_mounted(services):
    grafana = services["grafana"]
    provider_file = GRAFANA / "provisioning" / "dashboards" / "dashboards.yml"
    (provider,) = yaml.safe_load(provider_file.read_text())["providers"]

    assert mounted_from(grafana, "/etc/grafana/provisioning") == GRAFANA / "provisioning"
    assert mounted_from(grafana, provider["options"]["path"]) == DASHBOARD.parent


def test_grafana_password_must_be_set_and_is_documented(services):
    password = services["grafana"]["environment"]["GF_SECURITY_ADMIN_PASSWORD"]

    # ":?" stops compose with a message instead of starting Grafana with a blank password.
    assert password.startswith("${GRAFANA_ADMIN_PASSWORD:?")
    assert "GRAFANA_ADMIN_PASSWORD=" in (DOCKER / ".env.prod.example").read_text()


def panels(dashboard: dict) -> list[dict]:
    return [panel for panel in dashboard["panels"] if panel["type"] != "row"]


def test_every_panel_uses_the_provisioned_data_source(dashboard, datasource):
    for panel in panels(dashboard):
        assert panel["datasource"]["uid"] == datasource["uid"], panel["title"]
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == datasource["uid"], panel["title"]


def test_dashboard_only_asks_for_counts_the_core_publishes(dashboard):
    # A misspelt name would not fail anywhere else: the panel would just stay empty.
    published = set()
    for family in REGISTRY.collect():
        if family.type == "counter":
            published.add(family.name + "_total")
        elif family.type == "histogram":
            published.update(family.name + suffix for suffix in ("_bucket", "_count", "_sum"))

    queries = [(panel["title"], t["expr"]) for panel in panels(dashboard) for t in panel["targets"]]
    # The store filter above the charts asks Prometheus too.
    queries += [(v["name"], v["definition"]) for v in dashboard["templating"]["list"]]
    for where, query in queries:
        for name in re.findall(r"recsys_\w+", query):
            assert name in published, f"{where}: {name}"


def test_dashboard_panels_have_unique_ids_and_fit_the_grid(dashboard):
    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids))
    for panel in dashboard["panels"]:
        position = panel["gridPos"]
        assert position["x"] + position["w"] <= 24, panel["title"]
