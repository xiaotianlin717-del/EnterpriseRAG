import pytest

from backend.app.reranker.client import (
    RerankerClient,
    RerankerClientError,
)


class FakeModel:

    def __init__(self, scores=None):
        self.calls = []
        self.scores = scores

    def compute_score(self, pairs, **kwargs):
        self.calls.append((pairs, kwargs))

        if self.scores is not None:
            return self.scores

        return [i / 100 for i in range(len(pairs))]


def make_client(model):
    client = RerankerClient.__new__(RerankerClient)
    client.model = model
    client.batch_size = 4
    client.max_length = 256
    client.device = "cpu"
    return client


def test_fifteen_candidates_single_call():
    model = FakeModel()
    client = make_client(model)

    documents = [f"document {i}" for i in range(15)]

    scores = client.compute_scores("query", documents)

    assert len(model.calls) == 1
    assert len(scores) == 15

    pairs, kwargs = model.calls[0]

    assert pairs == [["query", doc] for doc in documents]
    assert kwargs["batch_size"] == 4
    assert kwargs["max_length"] == 256
    assert kwargs["normalize"] is True
    assert scores == [i / 100 for i in range(15)]


def test_scalar_score():
    client = make_client(FakeModel(0.8))
    assert client.compute_scores("query", ["doc"]) == [0.8]


def test_empty_documents():
    model = FakeModel()
    client = make_client(model)
    assert client.compute_scores("query", []) == []
    assert model.calls == []


def test_invalid_score_count():
    client = make_client(FakeModel([0.5]))
    with pytest.raises(RerankerClientError):
        client.compute_scores("query", ["a", "b"])


@pytest.mark.parametrize(
    "score",
    [float("nan"), float("inf"), float("-inf")],
)
def test_invalid_scores(score):
    client = make_client(FakeModel([score]))
    with pytest.raises(RerankerClientError):
        client.compute_scores("query", ["doc"])


def test_empty_query():
    client = make_client(FakeModel())
    with pytest.raises(ValueError):
        client.compute_scores("", ["doc"])

