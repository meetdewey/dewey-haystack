"""Tests for DeweyResearchComponent."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from haystack.utils import Secret

from haystack_integrations.components.retrievers.dewey import DeweyResearchComponent


@pytest.fixture()
def mock_client():
    with patch("dewey.DeweyClient") as cls:
        client = MagicMock()
        cls.return_value = client
        yield client


@pytest.fixture()
def component(mock_client):
    c = DeweyResearchComponent(
        api_key=Secret.from_token("dwy_test_key"),
        collection_id="col-1",
        depth="balanced",
    )
    c._get_client()
    return c


def _make_stream(*events):
    return iter(events)


def test_assembles_answer_from_chunks(component, mock_client):
    mock_client.research.stream.return_value = _make_stream(
        SimpleNamespace(type="chunk", content="The answer "),
        SimpleNamespace(type="chunk", content="is 42."),
        SimpleNamespace(type="done", sources=[]),
    )

    result = component.run(query="What is the answer?")

    assert result["answer"] == "The answer is 42."
    assert result["sources"] == []


def test_returns_sources(component, mock_client):
    source = SimpleNamespace(
        content="Relevant excerpt.",
        documentId="d-1",
        filename="report.pdf",
        sectionId="s-1",
        sectionTitle="Results",
        sectionLevel=2,
    )
    mock_client.research.stream.return_value = _make_stream(
        SimpleNamespace(type="chunk", content="Answer."),
        SimpleNamespace(type="done", sources=[source]),
    )

    result = component.run(query="summarise findings")

    assert len(result["sources"]) == 1
    src = result["sources"][0]
    assert src.content == "Relevant excerpt."
    assert src.meta["filename"] == "report.pdf"
    assert src.meta["section_title"] == "Results"
    assert src.meta["section_level"] == 2


def test_raises_on_error_event(component, mock_client):
    mock_client.research.stream.return_value = _make_stream(
        SimpleNamespace(type="error", message="rate limit exceeded"),
    )

    with pytest.raises(RuntimeError, match="rate limit exceeded"):
        component.run(query="anything")


def test_passes_depth_and_model_to_client(mock_client):
    c = DeweyResearchComponent(
        api_key=Secret.from_token("dwy_test_key"),
        collection_id="col-1",
        depth="deep",
        model="gpt-4o",
    )
    c._get_client()
    mock_client.research.stream.return_value = _make_stream(
        SimpleNamespace(type="done", sources=[]),
    )

    c.run(query="deep question")

    mock_client.research.stream.assert_called_once_with(
        "col-1", "deep question", depth="deep", model="gpt-4o"
    )


def test_invalid_depth_raises():
    with pytest.raises(ValueError, match="Invalid depth"):
        DeweyResearchComponent(
            api_key=Secret.from_token("key"),
            collection_id="col-1",
            depth="turbo",
        )


def test_serialization_roundtrip(monkeypatch):
    monkeypatch.setenv("DEWEY_API_KEY", "dwy_test")
    c = DeweyResearchComponent(
        api_key=Secret.from_env_var("DEWEY_API_KEY"),
        collection_id="col-abc",
        depth="quick",
        model="gpt-4o-mini",
    )
    data = c.to_dict()
    restored = DeweyResearchComponent.from_dict(data)
    assert restored.collection_id == "col-abc"
    assert restored.depth == "quick"
    assert restored.model == "gpt-4o-mini"
