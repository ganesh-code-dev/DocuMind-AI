"""Orchestrate document processing and extractive VSM question answering.

``DocuMindAgent`` is intentionally not a generative AI agent. It coordinates
the existing loader, preprocessor, chunker, and TF-IDF retriever, then returns
the highest-scoring document passages as the answer. Every answer is therefore
grounded in text that came from an uploaded document.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any
from collections.abc import Iterable

from .answer_extractor import extract_relevant_passage
from .chunker import split_into_chunks
from .document_loader import (
    DocumentLoaderError,
    DocumentSource,
    load_document,
)
from .models import DocumentChunk, RetrievalResult, TextDocument
from .retriever import VectorSpaceRetriever
from .text_preprocessor import preprocess_text


NO_INFORMATION_MESSAGE = (
    "The uploaded documents do not contain sufficient information "
    "to answer this question."
)
DEFAULT_SIMILARITY_THRESHOLD = 0.05
DEFAULT_CHUNK_SIZE = 120
DEFAULT_CHUNK_OVERLAP = 20


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentResponse:
    """Structured response returned by :meth:`DocuMindAgent.ask`."""

    question: str
    answer: str
    sources: list[str]
    scores: list[float]
    relevant_passages: list[RetrievalResult]
    has_sufficient_information: bool
    processing_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/Streamlit-friendly representation of the response."""
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": list(self.sources),
            "scores": list(self.scores),
            "relevant_passages": [
                {
                    "passage": result.passage,
                    "source": result.source,
                    "chunk_index": result.chunk_index,
                    "score": result.score,
                }
                for result in self.relevant_passages
            ],
            "has_sufficient_information": self.has_sufficient_information,
            "processing_errors": list(self.processing_errors),
        }

    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access while retaining typed attributes."""
        return self.to_dict()[key]


class DocuMindAgent:
    """Coordinate document ingestion and extractive VSM question answering."""

    TOP_K = 3

    def __init__(
        self,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        """Create an agent with configurable retrieval and chunking settings."""
        if isinstance(similarity_threshold, bool) or not isinstance(
            similarity_threshold, (int, float)
        ):
            raise TypeError("similarity_threshold must be a number")
        if not 0.0 <= float(similarity_threshold) <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")

        self.similarity_threshold = float(similarity_threshold)
        self.chunk_size = chunk_size
        self.overlap = overlap

        self.retriever = VectorSpaceRetriever()
        self._documents: dict[str, TextDocument] = {}
        self._processed_chunks: list[DocumentChunk] = []
        self._original_chunks: dict[tuple[str, int], DocumentChunk] = {}
        self._processing_errors: list[str] = []

    @property
    def documents(self) -> tuple[TextDocument, ...]:
        """Return the successfully loaded documents in insertion order."""
        return tuple(self._documents.values())

    @property
    def document_count(self) -> int:
        """Return the number of successfully loaded source documents."""
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        """Return the number of chunks currently indexed by the retriever."""
        return len(self._processed_chunks)

    @property
    def processing_errors(self) -> tuple[str, ...]:
        """Return errors recorded while processing the most recent batch."""
        return tuple(self._processing_errors)

    @staticmethod
    def _as_sources(
        sources: DocumentSource | Iterable[DocumentSource],
    ) -> Iterable[DocumentSource]:
        """Treat one path/upload and a collection of paths/uploads uniformly."""
        if isinstance(sources, (str, Path)) or hasattr(sources, "read"):
            return (sources,)  # type: ignore[return-value]
        return sources

    def _rebuild_retriever(self) -> None:
        """Refit the VSM index after the collection of chunks changes."""
        self.retriever.fit(self._processed_chunks)

    def upload_and_process_documents(
        self,
        sources: DocumentSource | Iterable[DocumentSource],
    ) -> list[str]:
        """Load, preprocess, and index multiple PDF or TXT documents.

        Invalid documents are skipped and recorded in ``processing_errors`` so
        the rest of a valid batch can still be added. Raw chunks are retained
        separately from their processed retrieval text for readable answers.

        Returns:
            Source filenames successfully added during this call.
        """
        self._processing_errors = []
        added_sources: list[str] = []

        for source in self._as_sources(sources):
            try:
                document = load_document(source)
                original_chunks = split_into_chunks(
                    document,
                    chunk_size=self.chunk_size,
                    overlap=self.overlap,
                )

                processed_chunks: list[DocumentChunk] = []
                for original_chunk in original_chunks:
                    processed_chunks.append(
                        DocumentChunk(
                            source=original_chunk.source,
                            text=preprocess_text(original_chunk.text),
                            index=original_chunk.index,
                        )
                    )

                self._documents[document.source] = document
                self._processed_chunks.extend(processed_chunks)
                self._original_chunks.update(
                    {
                        (chunk.source, chunk.index): chunk
                        for chunk in original_chunks
                    }
                )
                added_sources.append(document.source)
            except DocumentLoaderError as exc:
                self._processing_errors.append(str(exc))
            except (TypeError, ValueError) as exc:
                self._processing_errors.append(f"Could not process document: {exc}")

        self._rebuild_retriever()
        return added_sources

    def add_documents(
        self,
        sources: DocumentSource | Iterable[DocumentSource],
    ) -> list[str]:
        """Alias for :meth:`upload_and_process_documents` for incremental use."""
        return self.upload_and_process_documents(sources)

    def _original_result(self, result: RetrievalResult) -> RetrievalResult:
        """Replace a processed passage with its original text for display."""
        original = self._original_chunks.get((result.source, result.chunk_index))
        if original is None:
            return result

        return RetrievalResult(
            source=original.source,
            passage=original.text,
            score=result.score,
            chunk_index=original.index,
        )

    @staticmethod
    def _concise_result(
        result: RetrievalResult,
        question: str,
    ) -> RetrievalResult:
        """Keep retrieval metadata while narrowing the displayed passage."""
        return RetrievalResult(
            source=result.source,
            passage=extract_relevant_passage(result.passage, question),
            score=result.score,
            chunk_index=result.chunk_index,
        )

    @staticmethod
    def _build_answer(results: Iterable[RetrievalResult]) -> str:
        """Build an extractive answer using only retrieved passage text."""
        formatted_passages = [
            f"[{result.source} | similarity={result.score:.3f}]\n{result.passage}"
            for result in results
        ]
        return "Relevant information found in the uploaded documents:\n\n" + "\n\n".join(
            formatted_passages
        )

    def _empty_response(self, question: str, answer: str) -> AgentResponse:
        """Create a consistent response when no answer can be supported."""
        return AgentResponse(
            question=question,
            answer=answer,
            sources=[],
            scores=[],
            relevant_passages=[],
            has_sufficient_information=False,
            processing_errors=list(self._processing_errors),
        )

    def ask(self, question: str) -> AgentResponse:
        """Answer a question using at most three threshold-qualified passages.

        The question is preprocessed with the same rules used for document
        chunks. The returned answer is extractive: it contains only the
        original text of passages whose similarity reaches the configured
        threshold, so the agent does not invent unsupported facts.
        """
        original_question = question if isinstance(question, str) else ""
        clean_question = original_question.strip()
        if not clean_question:
            return self._empty_response(
                original_question,
                "Please enter a non-empty question.",
            )

        processed_question = preprocess_text(clean_question)
        if not processed_question:
            return self._empty_response(original_question, NO_INFORMATION_MESSAGE)

        retrieved_results = self.retriever.retrieve(
            processed_question,
            top_k=self.TOP_K,
        )
        logger.info(
            "Applying similarity threshold %.3f to top retrieval scores: %s",
            self.similarity_threshold,
            [round(result.score, 6) for result in retrieved_results],
        )
        original_results = [
            self._original_result(result) for result in retrieved_results
        ]
        relevant_results = [
            result
            for result in original_results
            if result.score >= self.similarity_threshold
        ]

        if not relevant_results:
            return self._empty_response(original_question, NO_INFORMATION_MESSAGE)

        concise_results = [
            self._concise_result(result, clean_question)
            for result in relevant_results
        ]

        return AgentResponse(
            question=original_question,
            answer=self._build_answer(concise_results),
            sources=list(dict.fromkeys(result.source for result in concise_results)),
            scores=[result.score for result in concise_results],
            relevant_passages=concise_results,
            has_sufficient_information=True,
            processing_errors=list(self._processing_errors),
        )
