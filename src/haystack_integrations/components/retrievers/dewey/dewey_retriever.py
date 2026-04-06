"""DeweyRetriever — Haystack component backed by Dewey hybrid search."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from haystack import Document, component, default_from_dict, default_to_dict

from haystack_integrations.document_stores.dewey import DeweyDocumentStore


@component
class DeweyRetriever:
    """Haystack retriever that queries a Dewey collection.

    Uses Dewey's hybrid semantic + BM25 search and returns chunks as Haystack
    ``Document`` objects with full citation metadata.

    Must be paired with a :class:`~haystack_integrations.document_stores.dewey.DeweyDocumentStore`.

    Example — standalone retrieval pipeline::

        from haystack import Pipeline
        from haystack_integrations.document_stores.dewey import DeweyDocumentStore
        from haystack_integrations.components.retrievers.dewey import DeweyRetriever
        from haystack.utils import Secret

        store = DeweyDocumentStore(
            api_key=Secret.from_env_var("DEWEY_API_KEY"),
            collection_id="3f7a1b2c-...",
        )

        pipeline = Pipeline()
        pipeline.add_component("retriever", DeweyRetriever(document_store=store, top_k=8))

        result = pipeline.run({"retriever": {"query": "What are the key findings?"}})
        for doc in result["retriever"]["documents"]:
            print(doc.content, doc.meta["score"])

    Example — RAG pipeline with an LLM::

        from haystack.components.builders import PromptBuilder
        from haystack.components.generators import OpenAIGenerator

        prompt_template = \"\"\"
        Answer the question using the provided context.
        Context:
        {% for doc in documents %}{{ doc.content }}{% endfor %}
        Question: {{ query }}
        \"\"\"

        pipeline = Pipeline()
        pipeline.add_component("retriever", DeweyRetriever(document_store=store, top_k=5))
        pipeline.add_component("prompt", PromptBuilder(template=prompt_template))
        pipeline.add_component("llm", OpenAIGenerator(model="gpt-4o-mini"))

        pipeline.connect("retriever.documents", "prompt.documents")
        pipeline.connect("prompt.prompt", "llm.prompt")

        result = pipeline.run({
            "retriever": {"query": "summarise the main themes"},
            "prompt": {"query": "summarise the main themes"},
        })
        print(result["llm"]["replies"][0])
    """

    def __init__(
        self,
        document_store: DeweyDocumentStore,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Args:
            document_store: A :class:`DeweyDocumentStore` instance.
            top_k: Maximum number of chunks to return (1–50).
            filters: Unused — present for interface compatibility. Dewey does
                not support metadata filtering at retrieval time.
        """
        self.document_store = document_store
        self.top_k = top_k
        self.filters = filters

    @component.output_types(documents=List[Document])
    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> Dict[str, List[Document]]:
        """Run the retriever.

        Args:
            query: The search query.
            top_k: Override the instance-level ``top_k`` for this call.

        Returns:
            A dict with a single key ``"documents"`` containing a list of
            :class:`~haystack.Document` objects ordered by relevance score.
        """
        k = top_k if top_k is not None else self.top_k
        documents = self.document_store._search(query, k)
        return {"documents": documents}

    def to_dict(self) -> Dict[str, Any]:
        return default_to_dict(
            self,
            document_store=self.document_store.to_dict(),
            top_k=self.top_k,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeweyRetriever":
        data["init_parameters"]["document_store"] = DeweyDocumentStore.from_dict(
            data["init_parameters"]["document_store"]
        )
        return default_from_dict(cls, data)
