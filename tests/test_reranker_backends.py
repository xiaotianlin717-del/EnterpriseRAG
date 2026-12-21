import sys
import types

import pytest

from backend.app.reranker import client


class FakeBackend:

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs

    def compute_score(self, pairs, **kwargs):
        return [0.5] * len(pairs)


@pytest.fixture
def fake_openvino(monkeypatch):

    module = types.ModuleType(
        "backend.app.reranker.openvino_backend"
    )

    module.OpenVINOReranker = FakeBackend

    monkeypatch.setitem(
        sys.modules,
        module.__name__,
        module,
    )


def test_pytorch_backend(monkeypatch):

    monkeypatch.setattr(
        client, "FlagReranker", FakeBackend
    )

    instance = client.RerankerClient(
        backend="pytorch",
        device="cpu",
    )

    assert instance.backend == "pytorch"
    assert instance.compute_scores("query", ["doc"]) == [0.5]


def test_openvino_backend(fake_openvino):

    instance = client.RerankerClient(
        backend="openvino",
        device="GPU",
        precision_hint="f32",
    )

    assert instance.backend == "openvino"
    assert instance.device == "GPU"
    assert instance.model.kwargs["precision_hint"] == "f32"


def test_openvino_scores(fake_openvino):

    instance = client.RerankerClient(
        backend="openvino",
        device="GPU",
    )

    assert instance.compute_scores(
        "query", ["a", "b", "c"]
    ) == [0.5, 0.5, 0.5]


def test_env_backend(monkeypatch, fake_openvino):

    monkeypatch.setenv(
        "BGE_RERANKER_BACKEND", "openvino"
    )

    instance = client.RerankerClient()

    assert instance.backend == "openvino"


def test_invalid_backend():

    with pytest.raises(ValueError):
        client.RerankerClient(backend="invalid")


def test_invalid_precision(fake_openvino):

    with pytest.raises(ValueError):
        client.RerankerClient(
            backend="openvino",
            precision_hint="invalid",
        )

