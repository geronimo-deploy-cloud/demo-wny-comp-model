"""Integration tests for the /comps REST endpoint and find_comps MCP tool.

Builds a synthetic comp-vector index in a temp ArtifactStore (mirroring
tests/test_finder.py), injects a CompFinderEndpoint pointed at that store,
and exercises the HTTP route and the MCP tool end-to-end.
"""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Add src to path for test imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import comp_finder.app as app_module
import comp_finder.agent as agent_module
from comp_finder.sdk.endpoint import CompFinderEndpoint
from comp_finder.sdk.features import CompFinderFeatures, GEO_VELOCITY_FEATURES

from tests.test_finder import _random_property, _publish_index


def _plain(value):
    """Recursively convert numpy scalars to plain Python types so the
    request body is JSON-serializable by httpx."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


@pytest.fixture
def geo_passthrough(monkeypatch):
    """Make the geo velocity derived features pass their input column
    through unchanged (deterministic in both environments)."""
    for name in GEO_VELOCITY_FEATURES:
        feature = CompFinderFeatures.__dict__[name]
        fn = (lambda name: (lambda df: df[name]))(name)
        monkeypatch.setattr(feature, "_derived_feature_fn", fn)


@pytest.fixture
def indexed_endpoint(tmp_path, geo_passthrough):
    """A CompFinderEndpoint pointed at a freshly-published 50-sale index."""
    base_path = str(tmp_path)
    _publish_index(50, base_path)
    return CompFinderEndpoint(base_path=base_path)


@pytest.fixture
def client(indexed_endpoint, monkeypatch):
    """TestClient with the app's lazy endpoint replaced by the injected one."""
    monkeypatch.setattr(app_module, "_endpoint", indexed_endpoint)
    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture
def mcp_endpoint(indexed_endpoint, monkeypatch):
    """Same injected endpoint, wired into the MCP server's lazy loader."""
    monkeypatch.setattr(agent_module, "_endpoint", indexed_endpoint)
    return indexed_endpoint


# =============================================================================
# REST /comps
# =============================================================================


class TestCompsRoute:
    """POST /comps — valid round-trip and malformed-input handling."""

    def test_valid_round_trip(self, client):
        rng = np.random.RandomState(0)
        prop = _plain(_random_property(rng))
        resp = client.post("/comps", json={"features": prop, "k": 3})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert len(data["comps"]) == 3
        for comp in data["comps"]:
            assert set(comp) == {"address", "sale_price", "sale_date", "similarity"}
            assert 0 < comp["similarity"] <= 1.0
            assert isinstance(comp["sale_date"], str)

    def test_default_k_is_five(self, client):
        rng = np.random.RandomState(0)
        prop = _plain(_random_property(rng))
        resp = client.post("/comps", json={"features": prop})
        assert resp.status_code == 200
        assert len(resp.json()["comps"]) == 5

    def test_k_larger_than_population_returns_full_population(self, client):
        rng = np.random.RandomState(0)
        prop = _plain(_random_property(rng))
        resp = client.post("/comps", json={"features": prop, "k": 100})
        assert resp.status_code == 200
        assert len(resp.json()["comps"]) == 50

    def test_missing_features_422(self, client):
        resp = client.post("/comps", json={"k": 3})
        assert resp.status_code == 422

    def test_empty_features_400(self, client):
        resp = client.post("/comps", json={"features": {}})
        assert resp.status_code == 400

    def test_invalid_k_400(self, client):
        rng = np.random.RandomState(0)
        prop = _plain(_random_property(rng))
        for bad_k in (0, -1):
            resp = client.post("/comps", json={"features": prop, "k": bad_k})
            assert resp.status_code == 400

    def test_missing_required_features_400(self, client):
        rng = np.random.RandomState(0)
        prop = _plain(_random_property(rng))
        del prop["beds"]
        resp = client.post("/comps", json={"features": prop})
        assert resp.status_code == 400

    def test_health_still_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


# =============================================================================
# MCP find_comps tool
# =============================================================================


class TestFindCompsTool:
    """find_comps MCP tool — valid round-trip and malformed-input handling."""

    def test_valid_round_trip(self, mcp_endpoint):
        rng = np.random.RandomState(0)
        prop = _random_property(rng)
        result = asyncio.run(agent_module.find_comps(prop, k=3))
        data = json.loads(result)
        assert data["status"] == "ok"
        assert len(data["comps"]) == 3
        for comp in data["comps"]:
            assert set(comp) == {"address", "sale_price", "sale_date", "similarity"}

    def test_default_k_is_five(self, mcp_endpoint):
        rng = np.random.RandomState(0)
        prop = _random_property(rng)
        result = asyncio.run(agent_module.find_comps(prop))
        data = json.loads(result)
        assert len(data["comps"]) == 5

    def test_invalid_k_returns_error_string(self, mcp_endpoint):
        rng = np.random.RandomState(0)
        prop = _random_property(rng)
        result = asyncio.run(agent_module.find_comps(prop, k=0))
        assert "Invalid input" in result

    def test_missing_features_returns_error_string(self, mcp_endpoint):
        result = asyncio.run(agent_module.find_comps({}))
        assert "Invalid input" in result

    def test_missing_required_features_returns_error_string(self, mcp_endpoint):
        rng = np.random.RandomState(0)
        prop = _plain(_random_property(rng))
        del prop["beds"]
        result = asyncio.run(agent_module.find_comps(prop))
        assert "Invalid input" in result

    def test_tool_registered_on_mcp_server(self):
        tools = asyncio.run(agent_module.mcp.list_tools())
        names = [t.name for t in tools]
        assert "find_comps" in names
        assert "predict" in names
        assert "get_model_info" in names
