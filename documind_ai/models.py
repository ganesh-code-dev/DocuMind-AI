"""Shared data models used by the document processing and retrieval pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TextDocument:
    """Text extracted from one source document."""

    source: str
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    """A searchable passage belonging to a source document."""

    source: str
    text: str
    index: int


@dataclass(frozen=True)
class RetrievalResult:
    """A ranked passage returned for a user query.

    ``passage`` contains the original chunk text, while ``chunk_index`` keeps
    the location assigned during document chunking. The default index keeps
    this model backward-compatible with the initial scaffold tests.
    """

    source: str
    passage: str
    score: float
    chunk_index: int = 0

    @property
    def text(self) -> str:
        """Return the original chunk text using a document-like name."""
        return self.passage

    @property
    def index(self) -> int:
        """Return the chunk index using the same name as ``DocumentChunk``."""
        return self.chunk_index
