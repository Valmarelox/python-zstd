"""Pure Python Zstandard decompression library.

This module provides a pure Python implementation of the Zstandard (zstd)
decompression algorithm following RFC 8878.
"""

from .exceptions import CompressionError, ZstdError
from .zstd import decompress

__all__ = ["decompress", "CompressionError", "ZstdError"]
__version__ = "0.1.0"
