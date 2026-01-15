"""Exceptions for pure Python zstd decompressor."""


class ZstdError(Exception):
    """Base exception for zstd operations."""

    pass


class CompressionError(ZstdError):
    """Error decompressing zstd data."""

    def __init__(self, message: str, algorithm: str | None = None):
        super().__init__(message)
        self.algorithm = algorithm
