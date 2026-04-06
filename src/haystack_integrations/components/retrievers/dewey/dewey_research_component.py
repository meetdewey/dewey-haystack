"""DeweyResearchComponent — Haystack component that runs a full Dewey research query."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.utils import Secret, deserialize_secrets_inplace


@component
class DeweyResearchComponent:
    """Haystack component that performs agentic research over a Dewey collection.

    Unlike :class:`DeweyRetriever` (single-shot search), this component runs
    Dewey's full multi-step research loop: it searches, reads, and synthesises
    content across multiple documents, returning a grounded Markdown answer and
    the source chunks it cited.

    This component is a drop-in replacement for an LLM generator in a Haystack
    pipeline when you want Dewey to handle both retrieval *and* generation.

    Example — research pipeline::

        from haystack import Pipeline
        from haystack_integrations.components.retrievers.dewey import DeweyResearchComponent
        from haystack.utils import Secret

        pipeline = Pipeline()
        pipeline.add_component(
            "research",
            DeweyResearchComponent(
                api_key=Secret.from_env_var("DEWEY_API_KEY"),
                collection_id="3f7a1b2c-...",
                depth="balanced",
            ),
        )

        result = pipeline.run({"research": {"query": "What were the key findings?"}})
        print(result["research"]["answer"])
        for source in result["research"]["sources"]:
            print(f"  [{source.meta['filename']}] {source.content[:80]}...")

    Research depths:

    +-------------+------+-------+-------+
    | depth       | fast | tools | BYOK  |
    +=============+======+=======+=======+
    | quick       | yes  | basic | no    |
    +-------------+------+-------+-------+
    | balanced    | yes  | basic | no    |
    +-------------+------+-------+-------+
    | deep        | no   | full  | yes   |
    +-------------+------+-------+-------+
    | exhaustive  | no   | full  | yes   |
    +-------------+------+-------+-------+

    ``deep`` and ``exhaustive`` depths require a Pro plan and a BYOK API key
    configured on your Dewey project.
    """

    def __init__(
        self,
        api_key: Secret = Secret.from_env_var("DEWEY_API_KEY"),  # noqa: B008
        collection_id: str = "",
        depth: str = "balanced",
        model: Optional[str] = None,
        base_url: str = "https://api.meetdewey.com/v1",
    ) -> None:
        """
        Args:
            api_key: Dewey project API key. Defaults to the ``DEWEY_API_KEY``
                environment variable.
            collection_id: ID of the Dewey collection to research.
            depth: Research depth — ``"quick"``, ``"balanced"`` (default),
                ``"deep"``, or ``"exhaustive"``.
            model: Optional model override (e.g. ``"gpt-4o"``,
                ``"claude-sonnet-4-6"``). Defaults to Dewey's server-side
                default for the chosen depth.
            base_url: Dewey API base URL. Override for local development.
        """
        if depth not in ("quick", "balanced", "deep", "exhaustive"):
            raise ValueError(
                f"Invalid depth {depth!r}. Must be one of: quick, balanced, deep, exhaustive"
            )
        self.api_key = api_key
        self.collection_id = collection_id
        self.depth = depth
        self.model = model
        self.base_url = base_url
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from dewey import DeweyClient

            self._client = DeweyClient(
                api_key=self.api_key.resolve_value(), base_url=self.base_url
            )
        return self._client

    @component.output_types(answer=str, sources=List[Document])
    def run(self, query: str) -> Dict[str, Any]:
        """Run a research query against the collection.

        Streams the Dewey research SSE endpoint internally and returns the
        completed answer once the stream closes.

        Args:
            query: The research question.

        Returns:
            A dict with:
            - ``"answer"`` (``str``): The synthesised Markdown answer.
            - ``"sources"`` (``list[Document]``): Source chunks cited, each
              with ``content`` and metadata (``filename``, ``document_id``,
              ``section_id``, ``section_title``, ``section_level``).
        """
        client = self._get_client()
        kwargs: Dict[str, Any] = {"depth": self.depth}
        if self.model:
            kwargs["model"] = self.model

        answer_parts: List[str] = []
        sources: List[Document] = []

        for event in client.research.stream(self.collection_id, query, **kwargs):
            if event.type == "chunk":
                answer_parts.append(event.content)
            elif event.type == "done":
                sources = [
                    Document(
                        content=s.content,
                        meta={
                            "document_id": s.documentId,
                            "filename": s.filename,
                            "section_id": s.sectionId,
                            "section_title": s.sectionTitle,
                            "section_level": s.sectionLevel,
                        },
                    )
                    for s in (getattr(event, "sources", None) or [])
                ]
            elif event.type == "error":
                raise RuntimeError(f"Dewey research error: {event.message}")

        return {"answer": "".join(answer_parts), "sources": sources}

    def to_dict(self) -> Dict[str, Any]:
        return default_to_dict(
            self,
            api_key=self.api_key.to_dict(),
            collection_id=self.collection_id,
            depth=self.depth,
            model=self.model,
            base_url=self.base_url,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeweyResearchComponent":
        deserialize_secrets_inplace(data["init_parameters"], keys=["api_key"])
        return default_from_dict(cls, data)
