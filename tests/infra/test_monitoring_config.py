"""The monitoring settings agree with the rest of the stack.

No Docker needed: these read the files. They catch the mistakes that would otherwise show up
only on the VM: a renamed service or port, a settings file that is not where the compose
file mounts it from, or a monitoring page opened to the internet.
"""

import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from core.api.main import app

ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / "infra" / "docker"
COMPOSE = DOCKER / "docker-compose.prod.yml"
PROMETHEUS = ROOT / "infra" / "monitoring" / "prometheus.yml"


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


def test_the_mounted_settings_file_is_the_one_in_the_repo(services):
    mounts = [v.split(":") for v in services["prometheus"]["volumes"]]
    (source,) = [src for src, dest, *_ in mounts if dest == "/etc/prometheus/prometheus.yml"]

    assert (DOCKER / source).resolve() == PROMETHEUS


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


def test_prometheus_image_is_pinned_to_a_version(services):
    image = services["prometheus"]["image"]

    assert re.fullmatch(r"prom/prometheus:v\d+\.\d+\.\d+", image)
