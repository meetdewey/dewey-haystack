"""Tests for DeweyRetriever."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from haystack import Document
from haystack.utils import Secret

from haystack_integrations.document_stores.dewey import DeweyDocumentStore
from haystack_integrations.components.retrievers.dewey import DeweyRetriever


@pytest.fixture()
def mock_client():
    with patch("dewey.DeweyClient") as cls:
        client = MagicMock()
        cls.return_value = client
        yield client


@pytest.fixture()
def store(mock_client):
    s = DeweyDocumentStore(
        api_key=Secret.from_token("dwy_test_key"),
        collection_id="col-1",
    )
    s._get_client()
    return s


def _make_result(content: str, filename: str, score: float = 0.9) -> SimpleNamespace:
    return SimpleNamespace(
        score=score,
        chunk=SimpleNamespace(content=content),
        section=SimpleNamespace(id="s-1", title="Section A", level=2),
        document=SimpleNamespace(id="d-1", filename=filename),
    )


def test_run_returns_documents(store, mock_client):
    mock_client.retrieval.query.return_value = [
        _make_result("Backprop computes gradients.", "neural.pdf", score=0.95),
        _make_result("Adam optimizer adapts learning rates.", "neural.pdf", score=0.82),
    ]

    retriever = DeweyRetriever(document_store=store, top_k=10)
    result = retriever.run(query="how does backpropagation work")

    docs = result["documents"]
    assert len(docs) == 2
    assert docs[0].content == "Backprop computes gradients."
    assert docs[1].content == "Adam optimizer adapts learning rates."


def test_metadata_mapping(store, mock_client):
    mock_client.retrieval.query.return_value = [
        _make_result("Some content.", "report.pdf", score=0.77),
    ]

    retriever = DeweyRetriever(document_store=store)
    result = retriever.run(query="test query")

    meta = result["documents"][0].meta
    assert meta["score"] == pytest.approx(0.77)
    assert meta["filename"] == "report.pdf"
    assert meta["document_id"] == "d-1"
    assert meta["section_title"] == "Section A"
    assert meta["section_id"] == "s-1"
    assert meta["section_level"] == 2


def test_passes_top_k(store, mock_client):
    mock_client.retrieval.query.return_value = []

    retriever = DeweyRetriever(document_store=store, top_k=5)
    retriever.run(query="anything")

    mock_client.retrieval.query.assert_called_once_with("col-1", "anything", limit=5)


def test_run_top_k_override(store, mock_client):
    mock_client.retrieval.query.return_value = []

    retriever = DeweyRetriever(document_store=store, top_k=10)
    retriever.run(query="anything", top_k=3)

    mock_client.retrieval.query.assert_called_once_with("col-1", "anything", limit=3)


def test_empty_results(store, mock_client):
    mock_client.retrieval.query.return_value = []

    retriever = DeweyRetriever(document_store=store)
    result = retriever.run(query="obscure query")

    assert result["documents"] == []


def test_serialization_roundtrip(monkeypatch):
    monkeypatch.setenv("DEWEY_API_KEY", "dwy_test_key")
    s = DeweyDocumentStore(
        api_key=Secret.from_env_var("DEWEY_API_KEY"),
        collection_id="col-1",
    )
    retriever = DeweyRetriever(document_store=s, top_k=7)
    data = retriever.to_dict()
    restored = DeweyRetriever.from_dict(data)
    assert restored.top_k == 7
    assert restored.document_store.collection_id == "col-1"
