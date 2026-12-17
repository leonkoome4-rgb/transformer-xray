"""API tests. A fake engine stands in for the real model, so these run in
seconds with no torch and no model download."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.projection import project_layers


class FakeEngine:
    def scan(self, text: str) -> dict:
        words = ["[CLS]", *text.lower().split(), "[SEP]"]
        n, layers, heads = len(words), 2, 3
        rng = np.random.default_rng(0)
        att = rng.random((layers, heads, n, n))
        att = att / att.sum(-1, keepdims=True)
        hidden = [rng.normal(size=(n, 16)) for _ in range(layers + 1)]
        masks = []
        if "[mask]" in words:
            masks.append({"position": words.index("[mask]"), "guesses": [{"token": "nairobi", "score": 0.9}]})
        return {
            "model": "fake",
            "tokens": words,
            "special": [w in ("[CLS]", "[SEP]") for w in words],
            "num_layers": layers,
            "num_heads": heads,
            "attention": att.round(4).tolist(),
            "embeddings": project_layers(hidden),
            "masks": masks,
            "truncated": False,
        }


@pytest.fixture
def client():
    app = create_app(loader=FakeEngine, model_name="fake", background=False)
    with TestClient(app) as c:
        yield c


def test_health_ready(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "model": "fake", "detail": None}


def test_health_while_loading():
    app = create_app(loader=FakeEngine, model_name="fake", background=False)
    # No `with`: the lifespan never runs, so the model never loads.
    c = TestClient(app)
    r = c.get("/api/health")
    assert r.status_code == 503
    assert r.json()["status"] == "loading"
    assert c.post("/api/scan", json={"text": "hi"}).status_code == 503


def test_health_reports_load_failure():
    def broken():
        raise OSError("model not found")

    app = create_app(loader=broken, model_name="nope", background=False)
    with TestClient(app) as c:
        r = c.get("/api/health")
    assert r.status_code == 503
    assert r.json()["status"] == "error"
    assert "model not found" in r.json()["detail"]


def test_scan_shapes(client):
    r = client.post("/api/scan", json={"text": "The cat sat"})
    assert r.status_code == 200
    body = r.json()
    n = len(body["tokens"])
    assert body["tokens"] == ["[CLS]", "the", "cat", "sat", "[SEP]"]
    assert body["special"] == [True, False, False, False, True]
    assert len(body["attention"]) == body["num_layers"]
    assert len(body["attention"][0]) == body["num_heads"]
    assert len(body["attention"][0][0]) == n and len(body["attention"][0][0][0]) == n
    assert len(body["embeddings"]) == body["num_layers"] + 1
    assert all(len(layer) == n and all(len(p) == 2 for p in layer) for layer in body["embeddings"])


def test_scan_attention_rows_sum_to_one(client):
    att = np.array(client.post("/api/scan", json={"text": "one two three"}).json()["attention"])
    assert np.allclose(att.sum(-1), 1, atol=1e-2)


def test_scan_mask_guesses(client):
    body = client.post("/api/scan", json={"text": "Nairobi is the capital of [MASK]"}).json()
    assert body["masks"][0]["guesses"][0]["token"] == "nairobi"


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {"text": "x" * 501}, {}])
def test_scan_rejects_bad_input(client, payload):
    assert client.post("/api/scan", json=payload).status_code == 422
