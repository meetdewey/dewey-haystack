"""DeweyDocumentStore — Haystack DocumentStore backed by a Dewey collection."""

from __future__ import annotations

import io
import time
from typing import Any, Dict, List, Optional

from haystack import Document, default_from_dict, default_to_dict
from haystack.document_stores.types import DocumentStore, DuplicatePolicy
from haystack.utils import Secret, deserialize_secrets_inplace


class DeweyDocumentStore:
    """Haystack DocumentStore backed by a Dewey collection.

    Dewey manages its own chunking and embeddings. Each Haystack ``Document``
    written to the store is uploaded as a plain-text file and processed by
    Dewey's ingestion pipeline. Use :class:`DeweyRetriever` to query the
    store — ``filter_documents`` is intentionally limited (see below).

    Example::

        from haystack_integrations.document_stores.dewey import DeweyDocumentStore
        from haystack_integrations.components.retrievers.dewey import DeweyRetriever
        from haystack.utils import Secret

        store = DeweyDocumentStore(
            api_key=Secret.from_env_var("DEWEY_API_KEY"),
            collection_id="3f7a1b2c-...",
        )
        retriever = DeweyRetriever(document_store=store, top_k=8)
    """

    def __init__(
        self,
        api_key: Secret = Secret.from_env_var("DEWEY_API_KEY"),  # noqa: B008
        collection_id: str = "",
        base_url: str = "https://api.meetdewey.com/v1",
        poll_interval: float = 2.0,
        poll_timeout: float = 300.0,
    ) -> None:
        """
        Args:
            api_key: Dewey project API key. Defaults to the ``DEWEY_API_KEY``
                environment variable.
            collection_id: ID of the Dewey collection to use.
            base_url: Dewey API base URL. Override for local development.
            poll_interval: Seconds between status polls in ``write_documents``.
            poll_timeout: Maximum seconds to wait for documents to be ready.
        """
        self.api_key = api_key
        self.collection_id = collection_id
        self.base_url = base_url
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from dewey import DeweyClient

            self._client = DeweyClient(
                api_key=self.api_key.resolve_value(), base_url=self.base_url
            )
        return self._client

    # ── DocumentStore protocol ────────────────────────────────────────────────

    def count_documents(self) -> int:
        """Return the number of documents (files) in the collection."""
        client = self._get_client()
        docs = client.documents.list(self.collection_id)
        return len(docs)

    def filter_documents(self, filters: Optional[Dict[str, Any]] = None) -> List[Document]:
        """Return documents matching ``filters``.

        Dewey does not support arbitrary metadata filtering. Passing ``filters``
        will raise ``NotImplementedError``. Use :class:`DeweyRetriever` for
        semantic search instead.

        Calling with ``filters=None`` returns an empty list — use
        ``count_documents`` to check collection size, and ``DeweyRetriever``
        to retrieve content.
        """
        if filters is not None:
            raise NotImplementedError(
                "DeweyDocumentStore does not support metadata filters. "
                "Use DeweyRetriever for semantic search."
            )
        return []

    def write_documents(
        self,
        documents: List[Document],
        policy: DuplicatePolicy = DuplicatePolicy.NONE,
    ) -> int:
        """Upload documents to the Dewey collection and wait for them to be ready.

        Each Haystack ``Document`` is uploaded as a ``.txt`` file. The document's
        ``id`` is used as the filename when no ``"source"`` key is present in
        ``meta``. Dewey handles chunking and embedding automatically.

        Args:
            documents: Haystack Documents to upload. Each must have non-empty
                ``content``.
            policy: Duplicate handling policy. Only ``NONE`` and ``OVERWRITE``
                are meaningful — Dewey deduplicates by content hash.

        Returns:
            Number of documents successfully submitted for ingestion.
        """
        client = self._get_client()
        uploaded_ids: List[str] = []

        for doc in documents:
            if not doc.content:
                continue
            source = doc.meta.get("source") or doc.meta.get("filename") or f"{doc.id}.txt"
            if "." not in source.split("/")[-1]:
                source = f"{source}.txt"

            uploaded = client.documents.upload(
                self.collection_id,
                io.BytesIO(doc.content.encode("utf-8")),
                filename=source,
                content_type="text/plain",
            )
            uploaded_ids.append(uploaded.id)

        self._wait_for_ready(uploaded_ids)
        return len(uploaded_ids)

    def delete_documents(self, document_ids: List[str]) -> None:
        """Delete documents from the collection by their Dewey document IDs."""
        client = self._get_client()
        for doc_id in document_ids:
            client.documents.delete(self.collection_id, doc_id)

    # ── Search (used by DeweyRetriever) ───────────────────────────────────────

    def _wait_for_ready(self, ids: List[str]) -> None:
        """Poll until all documents in ``ids`` reach ``ready`` status."""
        client = self._get_client()
        pending = set(ids)
        deadline = time.monotonic() + self.poll_timeout

        while pending and time.monotonic() < deadline:
            still_pending: set[str] = set()
            for doc_id in pending:
                doc = client.documents.get(self.collection_id, doc_id)
                if doc.status == "error":
                    raise RuntimeError(
                        f"Document {doc_id} failed to process: {getattr(doc, 'errorMessage', 'unknown error')}"
                    )
                if doc.status != "ready":
                    still_pending.add(doc_id)
            pending = still_pending
            if pending:
                time.sleep(self.poll_interval)

        if pending:
            raise TimeoutError(
                f"{len(pending)} document(s) not ready after {self.poll_timeout}s"
            )

    def _search(self, query: str, top_k: int) -> List[Document]:
        """Run a hybrid search and return Haystack Documents with metadata."""
        client = self._get_client()
        results = client.retrieval.query(self.collection_id, query, limit=top_k)
        return [_result_to_document(r) for r in results]

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return default_to_dict(
            self,
            api_key=self.api_key.to_dict(),
            collection_id=self.collection_id,
            base_url=self.base_url,
            poll_interval=self.poll_interval,
            poll_timeout=self.poll_timeout,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeweyDocumentStore":
        deserialize_secrets_inplace(data["init_parameters"], keys=["api_key"])
        return default_from_dict(cls, data)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _result_to_document(r: Any) -> Document:
    return Document(
        content=r.chunk.content,
        meta={
            "score": r.score,
            "document_id": r.document.id,
            "filename": r.document.filename,
            "section_id": r.section.id,
            "section_title": r.section.title,
            "section_level": r.section.level,
        },
    )


# Register the protocol compliance check at import time
DocumentStore.register(DeweyDocumentStore)  # type: ignore[attr-defined]
