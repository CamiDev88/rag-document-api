"""Domain-level errors.

These carry no HTTP or transport semantics — inbound adapters (REST, MCP)
translate them into their own error formats (e.g. HTTP status codes).
"""

from __future__ import annotations


class DomainError(Exception):
    """Base class for all domain/application errors."""


class DocumentNotFoundError(DomainError):
    def __init__(self, document_id: str) -> None:
        super().__init__(f"Document '{document_id}' was not found")
        self.document_id = document_id


class DocumentNotReadyError(DomainError):
    def __init__(self, document_id: str, status: str) -> None:
        super().__init__(f"Document '{document_id}' is not ready yet (status={status})")
        self.document_id = document_id
        self.status = status


class UnsupportedFileTypeError(DomainError):
    def __init__(self, filename: str) -> None:
        super().__init__(f"Unsupported file type for '{filename}'; only PDF is accepted")
        self.filename = filename


class IngestionError(DomainError):
    """Raised when extracting, chunking, embedding, or indexing a document fails."""


class InvalidTopKError(DomainError):
    def __init__(self, top_k: int, minimum: int, maximum: int) -> None:
        super().__init__(f"top_k must be between {minimum} and {maximum}, got {top_k}")
        self.top_k = top_k
