"""Tests for DeweyDocumentStore."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from haystack import Document
from haystack.utils import Secret

from haystack_integrations.document_stores.dewey import DeweyDocumentStore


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
    # Prime the lazy client
    s._get_client()
    return s


def test_count_documents(store, mock_client):
    mock_client.documents.list.return_value = [object(), object(), object()]
    assert store.count_documents() == 3
    mock_client.documents.list.assert_called_once_with("col-1")


def test_filter_documents_none_returns_empty(store):
    assert store.filter_documents() == []


def test_filter_documents_with_filters_raises(store):
    with pytest.raises(NotImplementedError, match="DeweyRetriever"):
        store.filter_documents(filters={"field": "content", "operator": "contains", "value": "x"})


def test_write_documents_uploads_and_waits(store, mock_client):
    uploaded_doc = SimpleNamespace(id="dewey-doc-1", status="ready")
    mock_client.documents.upload.return_value = uploaded_doc
    mock_client.documents.get.return_value = SimpleNamespace(id="dewey-doc-1", status="ready")

    docs = [
        Document(content="Hello world", meta={"source": "hello.txt"}),
        Document(content="Second doc", meta={}),
    ]
    written = store.write_documents(docs)

    assert written == 2
    assert mock_client.documents.upload.call_count == 2

    first_call = mock_client.documents.upload.call_args_list[0]
    assert first_call.args[0] == "col-1"
    assert first_call.kwargs["filename"] == "hello.txt"
    assert first_call.kwargs["content_type"] == "text/plain"


def test_write_documents_skips_empty_content(store, mock_client):
    docs = [Document(content="", meta={}), Document(content=None, meta={})]
    written = store.write_documents(docs)
    assert written == 0
    mock_client.documents.upload.assert_not_called()


def test_delete_documents(store, mock_client):
    store.delete_documents(["id-1", "id-2"])
    assert mock_client.documents.delete.call_count == 2
    mock_client.documents.delete.assert_any_call("col-1", "id-1")
    mock_client.documents.delete.assert_any_call("col-1", "id-2")


def test_search_returns_documents(store, mock_client):
    mock_client.retrieval.query.return_value = [
        SimpleNamespace(
            score=0.92,
            chunk=SimpleNamespace(content="Backprop computes gradients."),
            section=SimpleNamespace(id="s-1", title="Training", level=2),
            document=SimpleNamespace(id="d-1", filename="ml.pdf"),
        )
    ]
    docs = store._search("backpropagation", top_k=5)

    assert len(docs) == 1
    assert docs[0].content == "Backprop computes gradients."
    assert docs[0].meta["score"] == pytest.approx(0.92)
    assert docs[0].meta["filename"] == "ml.pdf"
    mock_client.retrieval.query.assert_called_once_with("col-1", "backpropagation", limit=5)


def test_serialization_roundtrip(monkeypatch):
    monkeypatch.setenv("DEWEY_API_KEY", "dwy_test")
    store = DeweyDocumentStore(
        api_key=Secret.from_env_var("DEWEY_API_KEY"),
        collection_id="col-abc",
        base_url="https://api.meetdewey.com/v1",
    )
    data = store.to_dict()
    restored = DeweyDocumentStore.from_dict(data)
    assert restored.collection_id == "col-abc"
    assert restored.base_url == "https://api.meetdewey.com/v1"
