# python-zstd

Pure Python Zstandard (zstd) decompression library.

## Features

- Pure Python implementation - no C dependencies required
- Follows RFC 8878 specification
- Supports all block types: raw, RLE, and compressed
- Handles FSE and Huffman coding for compressed blocks

## Installation

```bash
uv add python-zstd
```

Or with pip:
```bash
pip install python-zstd
```

## Usage

```python
from python_zstd import decompress

# Decompress zstd data
compressed_data = b'...'  # Your zstd compressed data
decompressed = decompress(compressed_data)
```

## Limitations

- Decompression only (no compression support)
- Dictionary support not implemented
- Performance is slower than C-based implementations

For production use with large data, consider using the `zstandard` package which wraps the C library.

## Development

```bash
uv sync --extra test
uv run pytest
```

## License

MIT
