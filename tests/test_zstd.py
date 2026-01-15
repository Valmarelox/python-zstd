"""
Unit tests for pure Python zstd decompression.

These tests verify that the pure Python decompression implementation
produces output identical to the standard zstandard library.
"""

import pytest


class TestZstdDecompression:
    """Test pure Python zstd decompression against zstandard library."""

    @pytest.fixture
    def zstd_lib(self):
        """Get the standard zstandard library, skip if not available."""
        try:
            import zstandard

            return zstandard
        except ImportError:
            pytest.skip("zstandard not installed")

    @pytest.fixture
    def custom_zstd(self):
        """Get the custom zstd decompression function."""
        from python_zstd import decompress

        return decompress

    def _compress(self, zstd_lib, data: bytes, level: int = 3) -> bytes:
        """Compress data using zstandard library."""
        cctx = zstd_lib.ZstdCompressor(level=level)
        return cctx.compress(data)

    def test_simple_literal(self, zstd_lib, custom_zstd):
        """Test decompression of simple literal data."""
        original = b"Hello, World!"
        compressed = self._compress(zstd_lib, original)
        assert custom_zstd(compressed) == original

    def test_empty_data(self, zstd_lib, custom_zstd):
        """Test decompression of empty data."""
        original = b""
        compressed = self._compress(zstd_lib, original)
        assert custom_zstd(compressed) == original

    def test_single_byte(self, zstd_lib, custom_zstd):
        """Test decompression of single byte."""
        original = b"X"
        compressed = self._compress(zstd_lib, original)
        assert custom_zstd(compressed) == original

    def test_rle_data(self, zstd_lib, custom_zstd):
        """Test decompression of RLE-friendly data."""
        original = b"\x00" * 1000
        compressed = self._compress(zstd_lib, original)
        assert custom_zstd(compressed) == original

    def test_repeated_pattern(self, zstd_lib, custom_zstd):
        """Test decompression of repeated pattern data."""
        original = b"ABCD" * 250
        compressed = self._compress(zstd_lib, original)
        assert custom_zstd(compressed) == original

    def test_binary_data(self, zstd_lib, custom_zstd):
        """Test decompression of binary data with all byte values."""
        original = bytes(range(256)) * 4
        compressed = self._compress(zstd_lib, original)
        assert custom_zstd(compressed) == original

    def test_json_like_data(self, zstd_lib, custom_zstd):
        """Test decompression of JSON-like data."""
        original = b'{"_id": 1, "name": "test", "values": [1, 2, 3]}' * 50
        compressed = self._compress(zstd_lib, original)
        assert custom_zstd(compressed) == original

    def test_compression_level_1(self, zstd_lib, custom_zstd):
        """Test decompression of data compressed at level 1 (fastest)."""
        original = b"Test data " * 100
        compressed = self._compress(zstd_lib, original, level=1)
        assert custom_zstd(compressed) == original

    def test_compression_level_10(self, zstd_lib, custom_zstd):
        """Test decompression of data compressed at higher level."""
        original = b"Test data " * 100
        compressed = self._compress(zstd_lib, original, level=10)
        assert custom_zstd(compressed) == original


class TestZstdEdgeCases:
    """Test edge cases in zstd decompression."""

    @pytest.fixture
    def zstd_lib(self):
        try:
            import zstandard

            return zstandard
        except ImportError:
            pytest.skip("zstandard not installed")

    @pytest.fixture
    def custom_zstd(self):
        from python_zstd import decompress

        return decompress

    def _compress(self, zstd_lib, data: bytes, level: int = 3) -> bytes:
        cctx = zstd_lib.ZstdCompressor(level=level)
        return cctx.compress(data)

    def test_many_sequences(self, zstd_lib, custom_zstd):
        """Test data that produces many sequences."""
        # Create data with many small repeated patterns
        original = b"".join(bytes([i % 256]) * 10 + b"SEP" for i in range(100))
        compressed = self._compress(zstd_lib, original)
        result = custom_zstd(compressed)
        assert result == original

    def test_large_match_length(self, zstd_lib, custom_zstd):
        """Test data with long match copies."""
        # Large repeated pattern should produce long matches
        original = bytes(range(256)) * 100  # 25600 bytes, repeating pattern
        compressed = self._compress(zstd_lib, original)
        result = custom_zstd(compressed)
        assert result == original

    def test_various_offset_values(self, zstd_lib, custom_zstd):
        """Test data that produces various offset values."""
        # Create nested repetition at different distances
        chunk = bytes(range(128))
        original = chunk + b"A" * 50 + chunk + b"B" * 100 + chunk + b"C" * 200 + chunk
        compressed = self._compress(zstd_lib, original)
        result = custom_zstd(compressed)
        assert result == original

    def test_repeated_offset_patterns(self, zstd_lib, custom_zstd):
        """Test data that exercises repeated offset handling."""
        # Pattern that should trigger repeated offsets
        pattern = b"ABCD" * 10
        original = pattern + pattern + pattern + b"X" + pattern + pattern
        compressed = self._compress(zstd_lib, original)
        result = custom_zstd(compressed)
        assert result == original

    def test_level_1_compression(self, zstd_lib, custom_zstd):
        """Test decompression of level 1 (fastest) compression."""
        original = b"The quick brown fox " * 100
        compressed = self._compress(zstd_lib, original, level=1)
        result = custom_zstd(compressed)
        assert result == original

    def test_level_19_compression(self, zstd_lib, custom_zstd):
        """Test decompression of level 19 (high) compression."""
        original = b"The quick brown fox " * 100
        compressed = self._compress(zstd_lib, original, level=19)
        result = custom_zstd(compressed)
        assert result == original

    def test_incompressible_data(self, zstd_lib, custom_zstd):
        """Test decompression of data that doesn't compress well."""
        import hashlib

        # Generate pseudo-random incompressible data
        original = b"".join(hashlib.sha256(str(i).encode()).digest() for i in range(50))
        compressed = self._compress(zstd_lib, original)
        result = custom_zstd(compressed)
        assert result == original

    def test_near_window_size_data(self, zstd_lib, custom_zstd):
        """Test data close to default window size boundaries."""
        # Create data with patterns at different distances
        base = bytes(range(256))
        original = base * 200  # 51200 bytes
        compressed = self._compress(zstd_lib, original)
        result = custom_zstd(compressed)
        assert result == original

    def test_alternating_patterns(self, zstd_lib, custom_zstd):
        """Test rapidly alternating between different patterns."""
        original = b"".join(
            (b"AAAA" if i % 2 == 0 else b"BBBB") + bytes([i % 256]) for i in range(500)
        )
        compressed = self._compress(zstd_lib, original)
        result = custom_zstd(compressed)
        assert result == original

    def test_long_literal_run(self, zstd_lib, custom_zstd):
        """Test data with long literal runs (no good matches)."""
        # Unique bytes that can't be matched
        original = bytes([(i * 7 + i // 10) % 256 for i in range(2000)])
        compressed = self._compress(zstd_lib, original)
        result = custom_zstd(compressed)
        assert result == original


class TestZstdErrorHandling:
    """Test error handling in zstd decompression."""

    @pytest.fixture
    def custom_zstd(self):
        from python_zstd import decompress

        return decompress

    def test_invalid_magic(self, custom_zstd):
        """Test handling of invalid magic number."""
        from python_zstd import CompressionError

        with pytest.raises(CompressionError, match="Invalid zstd magic"):
            custom_zstd(b"\x00\x00\x00\x00")

    def test_truncated_header(self, custom_zstd):
        """Test handling of truncated data."""
        from python_zstd import CompressionError

        with pytest.raises(CompressionError):
            custom_zstd(b"\x28\xb5")  # Partial magic

    def test_data_too_short(self, custom_zstd):
        """Test handling of data shorter than minimum frame size."""
        from python_zstd import CompressionError

        with pytest.raises(CompressionError):
            custom_zstd(b"\x28")
