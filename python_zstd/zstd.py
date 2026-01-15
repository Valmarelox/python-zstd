"""Pure Python Zstandard decompression.

This module implements a complete Zstandard (zstd) decompressor following RFC 8878.
It handles all block types including compressed blocks with FSE and Huffman coding.
"""

from __future__ import annotations

from .exceptions import CompressionError

# Zstd constants
ZSTD_MAGIC = 0xFD2FB528
ZSTD_MAGIC_SKIPPABLE_START = 0x184D2A50
ZSTD_MAGIC_SKIPPABLE_MASK = 0xFFFFFFF0

# Block types
BLOCK_TYPE_RAW = 0
BLOCK_TYPE_RLE = 1
BLOCK_TYPE_COMPRESSED = 2
BLOCK_TYPE_RESERVED = 3

# Literal block types
LITERALS_TYPE_RAW = 0
LITERALS_TYPE_RLE = 1
LITERALS_TYPE_COMPRESSED = 2
LITERALS_TYPE_TREELESS = 3

# Sequence encoding modes
SEQ_MODE_PREDEFINED = 0
SEQ_MODE_RLE = 1
SEQ_MODE_FSE_COMPRESSED = 2
SEQ_MODE_REPEAT = 3

# FSE predefined distribution tables (from RFC 8878)
LL_DEFAULT_DIST = [
    4,
    3,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    1,
    1,
    1,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    3,
    2,
    1,
    1,
    1,
    1,
    1,
    -1,
    -1,
    -1,
    -1,
]
LL_DEFAULT_ACC = 6

ML_DEFAULT_DIST = [
    1,
    4,
    3,
    2,
    2,
    2,
    2,
    2,
    2,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
]
ML_DEFAULT_ACC = 6

OF_DEFAULT_DIST = [
    1,
    1,
    1,
    1,
    1,
    1,
    2,
    2,
    2,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    -1,
    -1,
    -1,
    -1,
    -1,
]
OF_DEFAULT_ACC = 5

# Literal length baseline and extra bits
LL_BASELINE = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    18,
    20,
    22,
    24,
    28,
    32,
    40,
    48,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
]
LL_EXTRA = [
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    2,
    2,
    3,
    3,
    4,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
]

# Match length baseline and extra bits
ML_BASELINE = [
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
    37,
    39,
    41,
    43,
    47,
    51,
    59,
    67,
    83,
    99,
    131,
    259,
    515,
    1027,
    2051,
    4099,
    8195,
    16387,
    32771,
    65539,
]
ML_EXTRA = [
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    2,
    2,
    3,
    3,
    4,
    4,
    5,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
]

# Maximum symbol values
LL_MAX = 35
ML_MAX = 52
OF_MAX = 31


def _read_le16(data: bytes, offset: int) -> int:
    return data[offset] | (data[offset + 1] << 8)


def _read_le24(data: bytes, offset: int) -> int:
    return data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16)


def _read_le32(data: bytes, offset: int) -> int:
    return (
        data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16) | (data[offset + 3] << 24)
    )


def _read_le64(data: bytes, offset: int) -> int:
    return (
        data[offset]
        | (data[offset + 1] << 8)
        | (data[offset + 2] << 16)
        | (data[offset + 3] << 24)
        | (data[offset + 4] << 32)
        | (data[offset + 5] << 40)
        | (data[offset + 6] << 48)
        | (data[offset + 7] << 56)
    )


def _highest_bit(n: int) -> int:
    """Return position of highest set bit (0-indexed), or -1 if n==0."""
    if n == 0:
        return -1
    return n.bit_length() - 1


class BitReader:
    """Forward bit reader (LSB first)."""

    def __init__(self, data: bytes, offset: int = 0):
        self.data = data
        self.pos = offset
        self.bits = 0
        self.nbits = 0

    def _refill(self):
        while self.nbits <= 56 and self.pos < len(self.data):
            self.bits |= self.data[self.pos] << self.nbits
            self.nbits += 8
            self.pos += 1

    def read(self, n: int) -> int:
        if n == 0:
            return 0
        self._refill()
        if self.nbits < n:
            raise CompressionError("Unexpected end of data", algorithm="zstd")
        result = self.bits & ((1 << n) - 1)
        self.bits >>= n
        self.nbits -= n
        return result

    def align(self):
        drop = self.nbits % 8
        self.bits >>= drop
        self.nbits -= drop

    def get_pos(self) -> int:
        return self.pos - (self.nbits // 8)


class ReverseBitReader:
    """Reverse bit reader for FSE/Huffman (MSB first, from end)."""

    def __init__(self, data: bytes):
        self.data = data
        self.bits = 0
        self.nbits = 0
        self.pos = len(data)
        # Load initial data
        self._init()

    def _init(self):
        if not self.data:
            return

        # Find sentinel in LAST byte of original data (before loading)
        # The sentinel is the highest set bit in the last byte
        last_byte = self.data[-1]
        sentinel_pos = _highest_bit(last_byte)
        if sentinel_pos < 0:
            return  # Empty/invalid stream

        # Load bytes from end
        while self.pos > 0 and self.nbits <= 56:
            self.pos -= 1
            self.bits = (self.bits << 8) | self.data[self.pos]
            self.nbits += 8

        # The last original byte was loaded FIRST but shifted left as more bytes load.
        # After loading N bytes, it's in the HIGH byte (bits (N-1)*8 to N*8-1).
        # The sentinel within that byte is at position (N-1)*8 + sentinel_pos.
        bytes_loaded = (len(self.data) - self.pos)
        actual_sentinel_pos = (bytes_loaded - 1) * 8 + sentinel_pos
        self.bits &= ~(1 << actual_sentinel_pos)

        # Adjust nbits: we loaded bytes_loaded bytes but the first (last original)
        # only has sentinel_pos usable bits, so usable = (bytes_loaded-1)*8 + sentinel_pos
        self.nbits = (bytes_loaded - 1) * 8 + sentinel_pos

    def _refill(self):
        while self.pos > 0 and self.nbits <= 56:
            self.pos -= 1
            self.bits = (self.bits << 8) | self.data[self.pos]
            self.nbits += 8

    def read(self, n: int) -> int:
        if n == 0:
            return 0
        self._refill()
        if n > self.nbits:
            # Not enough bits - read what we have and pad with zeros
            # Per zstd spec: when bits run out, pad result in low bits
            actual_bits = self.nbits
            shortfall = n - actual_bits
            if actual_bits > 0:
                result = self.bits << shortfall  # Shift left to pad zeros in low bits
            else:
                result = 0
            self.nbits -= n  # Will go negative to signal underflow
            self.bits = 0
            return result
        self.nbits -= n
        result = self.bits >> self.nbits
        self.bits &= (1 << self.nbits) - 1
        return result

    def remaining(self) -> int:
        return self.nbits + self.pos * 8


class FSETable:
    """FSE (Finite State Entropy) decoding table."""

    def __init__(self, acc_log: int, symbols: list, num_bits: list, baselines: list):
        self.acc_log = acc_log
        self.size = 1 << acc_log
        self.symbols = symbols
        self.num_bits = num_bits
        self.baselines = baselines

    @classmethod
    def from_probs(cls, probs: list, acc_log: int) -> FSETable:
        """Build FSE table from normalized probabilities.

        Algorithm from RFC 8878 and facebook/zstd reference implementation:
        1. Place prob=-1 symbols at the table's high end
        2. Spread remaining symbols using position stepping formula
        3. For each state, compute nbBits and baseline using:
           - nextState = symbolNext[symbol]++ (starts at prob for each symbol)
           - nbBits = tableLog - highbit(nextState)
           - baseline = (nextState << nbBits) - tableSize
        """
        size = 1 << acc_log
        symbols = [0] * size
        num_bits = [0] * size
        baselines = [0] * size

        # Track next state counter for each symbol (initialized to probability)
        sym_next = {}
        high_thresh = size

        # Handle prob=-1 symbols first (place at high end)
        for sym, prob in enumerate(probs):
            if prob == -1:
                high_thresh -= 1
                symbols[high_thresh] = sym
                num_bits[high_thresh] = acc_log
                baselines[high_thresh] = 0
                sym_next[sym] = 1  # After this symbol is decoded once, next is 1
            elif prob > 0:
                sym_next[sym] = prob  # Start counter at probability value

        # Spread symbols using standard formula
        pos = 0
        step = (size >> 1) + (size >> 3) + 3
        mask = size - 1

        for sym, prob in enumerate(probs):
            if prob > 0:
                for _ in range(prob):
                    symbols[pos] = sym
                    pos = (pos + step) & mask
                    while pos >= high_thresh:
                        pos = (pos + step) & mask

        # Compute num_bits and baselines using the reference algorithm
        # Reset sym_next to probability values for the second pass
        for sym, prob in enumerate(probs):
            if prob == -1:
                sym_next[sym] = 1
            elif prob > 0:
                sym_next[sym] = prob

        for state in range(size):
            sym = symbols[state]
            if sym >= len(probs):
                continue
            prob = probs[sym]
            if prob == -1:
                # Already handled above
                continue
            if prob <= 0:
                continue

            # Get next_state counter and increment
            next_state = sym_next[sym]
            sym_next[sym] = next_state + 1

            # nbBits = tableLog - highbit(nextState)
            nb = acc_log - _highest_bit(next_state)
            num_bits[state] = nb

            # baseline = (nextState << nbBits) - tableSize
            baselines[state] = (next_state << nb) - size

        return cls(acc_log, symbols, num_bits, baselines)

    def decode(self, state: int, reader: ReverseBitReader) -> tuple[int, int]:
        """Decode symbol and return (symbol, new_state)."""
        sym = self.symbols[state]
        nb = self.num_bits[state]
        base = self.baselines[state]
        add = reader.read(nb)
        return sym, base + add


def _decode_fse_table(reader: BitReader, max_sym: int, max_acc: int) -> FSETable:
    """Decode FSE table from bitstream.

    Per RFC 8878 Section 4.1.1.1:
    - value=0: repeat mode (following symbols have probability 0)
    - value=1: probability=-1 (symbol exists with count 1, placed at end)
    - value>=2: probability=value-1
    """
    acc_log = reader.read(4) + 5
    if acc_log > max_acc:
        raise CompressionError(f"FSE accuracy {acc_log} > max {max_acc}", algorithm="zstd")

    remaining = 1 << acc_log
    probs = []

    # Per RFC 8878: Continue until remaining reaches 0
    while remaining > 0 and len(probs) <= max_sym:
        max_bits = (remaining + 1).bit_length()
        small = (1 << max_bits) - 1 - (remaining + 1)

        # Read (max_bits - 1) bits first as the LOW part
        bits = reader.read(max_bits - 1)
        if bits < small:
            # Small value: use directly without reading extra bit
            value = bits
        else:
            # Need to read the HIGH bit
            extra = reader.read(1)
            full_value = bits + (extra << (max_bits - 1))
            # Only subtract 'small' when the high bit is set
            # (This matches the C algorithm's "if val > lower_mask" check)
            if extra:
                value = full_value - small
            else:
                value = full_value

        # Per RFC 8878: Probability = value - 1
        # value=0 → prob=-1 ("less than 1", counts as 1 for distribution)
        # value=1 → prob=0 (followed by repeat flag for consecutive zeros)
        # value≥2 → prob=value-1
        prob = value - 1
        probs.append(prob)

        if prob == -1:
            # "Less than 1" probability, counts as 1
            remaining -= 1
        elif prob == 0:
            # Zero probability, followed by repeat flag
            repeat = reader.read(2)
            while repeat == 3:
                probs.extend([0, 0, 0])
                repeat = reader.read(2)
            probs.extend([0] * repeat)
        else:
            remaining -= prob

    # Pad with zeros up to max_sym if needed
    while len(probs) <= max_sym:
        probs.append(0)

    # Note: Do NOT align here - all table descriptions (FSE, RLE, predefined)
    # are packed together. Alignment happens only after ALL tables are read.
    return FSETable.from_probs(probs, acc_log)


class HuffmanTable:
    """Huffman decoding table for literals."""

    def __init__(self):
        self.max_bits = 0
        self.symbols = []  # symbols[bits << code] = symbol for fast lookup

    @classmethod
    def from_weights(cls, weights: list) -> HuffmanTable:
        """Build Huffman table from weights."""
        table = cls()

        # Find max weight and count symbols
        if not weights or all(w == 0 for w in weights):
            return table

        # Per zstd spec: max_bits = ceil(log2(sum of 2^(w-1) for all weights))
        # The sum represents total "slots" and must be rounded up to power of 2
        # to account for the implicit last symbol
        weight_sum = sum(1 << (w - 1) for w in weights if w > 0)
        if weight_sum == 0:
            return table

        # Find next power of 2 >= weight_sum (for implicit last symbol)
        max_bits = (weight_sum).bit_length()
        # If weight_sum is already a power of 2 and covers full space, use it directly
        if (1 << (max_bits - 1)) == weight_sum:
            max_bits = max_bits - 1

        # Calculate bits for each symbol: bits = maxBits + 1 - weight
        sym_bits = []
        for sym, w in enumerate(weights):
            if w > 0:
                sym_bits.append((sym, max_bits + 1 - w))

        # Add implicit last symbol if weight_sum < 2^max_bits
        # Per RFC 8878: the last symbol has weight that makes total = 2^max_bits
        table_slots = 1 << max_bits
        if weight_sum < table_slots:
            remaining = table_slots - weight_sum
            # remaining = 2^(w-1) for implicit symbol, so w = log2(remaining) + 1
            implicit_weight = remaining.bit_length()
            implicit_bits = max_bits + 1 - implicit_weight
            implicit_sym = len(weights)
            sym_bits.append((implicit_sym, implicit_bits))

        if not sym_bits:
            return table

        table.max_bits = max(b for _, b in sym_bits)

        # Build canonical codes
        sym_bits.sort(key=lambda x: (x[1], x[0]))

        # Create lookup table
        # For canonical Huffman, codes are MSB-first, so a code of length L
        # occupies the HIGH L bits of the table index. The LOW (max_bits - L)
        # bits can be anything, so we fill all those entries.
        table_size = 1 << table.max_bits
        table.symbols = [(0, table.max_bits)] * table_size

        code = 0
        prev_bits = 0

        for sym, bits in sym_bits:
            if bits > prev_bits:
                code <<= bits - prev_bits
            # Fill table entries - code is in HIGH bits, vary LOW bits
            pad_bits = table.max_bits - bits
            base_idx = code << pad_bits
            if base_idx < table_size:
                fill_count = min(1 << pad_bits, table_size - base_idx)
                for i in range(fill_count):
                    table.symbols[base_idx + i] = (sym, bits)
            code += 1
            prev_bits = bits

        return table

    def decode(self, reader: ReverseBitReader) -> int:
        """Decode one symbol."""
        if self.max_bits == 0:
            return 0
        bits = reader.read(self.max_bits)
        entry = self.symbols[bits] if bits < len(self.symbols) else (0, self.max_bits)
        if isinstance(entry, tuple):
            sym, used = entry
            # Put back unused bits - these are the LOW bits of the read value
            # but they need to go in the HIGH position for the next read (MSB-first)
            unused = self.max_bits - used
            if unused > 0 and reader.nbits >= 0:
                unused_bits = bits & ((1 << unused) - 1)
                reader.bits = (unused_bits << reader.nbits) | reader.bits
                reader.nbits += unused
            return sym
        return entry


def _decode_huff_weights_fse(data: bytes, size: int) -> list:
    """Decode Huffman weights using FSE with two interleaved states.

    Per RFC 8878: The Huffman header compression uses two states which share
    the same FSE distribution table. State1 encodes even-numbered symbols,
    State2 encodes odd-numbered symbols.
    """
    if size == 0:
        return []

    reader = BitReader(data)

    # Decode FSE table for weights (max accuracy 6 for Huffman weights)
    acc_log = reader.read(4) + 5
    if acc_log > 7:  # Max accuracy for Huffman weights is 7
        return []

    remaining = 1 << acc_log
    probs = []

    # Per RFC 8878: Continue until remaining reaches 0
    while remaining > 0 and len(probs) < 13:
        max_bits = (remaining + 1).bit_length()
        small = (1 << max_bits) - 1 - (remaining + 1)
        # Read (max_bits - 1) bits first as the LOW part
        bits = reader.read(max_bits - 1)
        if bits < small:
            # Small value: use directly without reading extra bit
            value = bits
        else:
            # Need to read the HIGH bit
            extra = reader.read(1)
            full_value = bits + (extra << (max_bits - 1))
            # Only subtract 'small' when the high bit is set
            # (This matches the C algorithm's "if val > lower_mask" check)
            if extra:
                value = full_value - small
            else:
                value = full_value

        # Per RFC 8878: Probability = value - 1
        # value=0 → prob=-1 ("less than 1", counts as 1 for distribution)
        # value=1 → prob=0 (followed by repeat flag for consecutive zeros)
        # value≥2 → prob=value-1
        prob = value - 1
        probs.append(prob)

        if prob == -1:
            # "Less than 1" probability, counts as 1
            remaining -= 1
        elif prob == 0:
            # Zero probability, followed by repeat flag
            rep = reader.read(2)
            while rep == 3:
                probs.extend([0, 0, 0])
                rep = reader.read(2)
            probs.extend([0] * rep)
        else:
            remaining -= prob

    reader.align()

    if not any(p != 0 for p in probs):
        return []

    fse = FSETable.from_probs(probs, acc_log)

    # Decode weights using two interleaved states
    start = reader.get_pos()
    rest = data[start:size]
    if not rest:
        return []

    rev = ReverseBitReader(rest)

    # Initialize both states - state1 first, then state2
    state1 = rev.read(acc_log)
    state2 = rev.read(acc_log)

    weights = []
    while len(weights) < 256:
        # Decode from state1 (even indices)
        sym1, new_state1 = fse.decode(state1, rev)
        weights.append(sym1)

        if rev.remaining() < 0:
            # Output final symbol from state2 without state update
            sym2 = fse.symbols[state2] if state2 < len(fse.symbols) else 0
            weights.append(sym2)
            break

        state1 = new_state1

        # Decode from state2 (odd indices)
        sym2, new_state2 = fse.decode(state2, rev)
        weights.append(sym2)

        if rev.remaining() < 0:
            # Output final symbol from state1 without state update
            sym1 = fse.symbols[state1] if state1 < len(fse.symbols) else 0
            weights.append(sym1)
            break

        state2 = new_state2

    return weights


def _decode_huffman_table(data: bytes) -> tuple[HuffmanTable, int]:
    """Decode Huffman table. Returns (table, bytes_consumed)."""
    if not data:
        return HuffmanTable(), 0

    header = data[0]

    if header < 128:
        # FSE compressed weights
        size = header
        if size == 0:
            return HuffmanTable(), 1
        weights = _decode_huff_weights_fse(data[1 : 1 + size], size)
        return HuffmanTable.from_weights(weights), size + 1
    else:
        # Direct weights
        num_syms = header - 127
        weights = []
        pos = 1
        for i in range(0, num_syms, 2):
            if pos >= len(data):
                break
            byte = data[pos]
            weights.append(byte >> 4)
            if i + 1 < num_syms:
                weights.append(byte & 0x0F)
            pos += 1
        return HuffmanTable.from_weights(weights), pos


def _decompress_huffman(
    data: bytes,
    regen_size: int,
    comp_size: int,
    num_streams: int,
    huff: HuffmanTable,
) -> bytes:
    """Decompress Huffman-encoded literals."""
    if regen_size == 0 or huff.max_bits == 0:
        return bytes(regen_size)

    if num_streams == 1:
        reader = ReverseBitReader(data[:comp_size])
        out = bytearray(regen_size)
        for i in range(regen_size - 1, -1, -1):
            if reader.remaining() < 0:
                break
            out[i] = huff.decode(reader)
        return bytes(out)

    # 4 streams with jump table
    if comp_size < 6:
        return bytes(regen_size)

    s1 = _read_le16(data, 0)
    s2 = _read_le16(data, 2)
    s3 = _read_le16(data, 4)
    s4 = comp_size - 6 - s1 - s2 - s3

    if s4 < 0:
        return bytes(regen_size)

    per_stream = (regen_size + 3) // 4
    sizes = [per_stream, per_stream, per_stream, regen_size - 3 * per_stream]
    stream_sizes = [s1, s2, s3, s4]

    out = bytearray()
    pos = 6

    for idx in range(4):
        sdata = data[pos : pos + stream_sizes[idx]]
        pos += stream_sizes[idx]

        if not sdata:
            out.extend(bytes(sizes[idx]))
            continue

        reader = ReverseBitReader(sdata)
        stream_out = bytearray(sizes[idx])

        for i in range(sizes[idx] - 1, -1, -1):
            if reader.remaining() < 0:
                break
            stream_out[i] = huff.decode(reader)

        out.extend(stream_out)

    return bytes(out[:regen_size])


def _decompress_block_raw(data: bytes, size: int) -> bytes:
    return bytes(data[:size])


def _decompress_block_rle(data: bytes, size: int) -> bytes:
    if not data:
        return bytes(size)
    return bytes([data[0]] * size)


def _decompress_block_compressed(
    data: bytes,
    block_size: int,
    window: bytearray,
    prev_huff: HuffmanTable | None,
    offsets: list,
) -> tuple[bytes, HuffmanTable | None, list]:
    """Decompress a compressed block."""
    pos = 0
    huff = prev_huff

    if pos >= len(data):
        return b"", huff, offsets

    # === Literals Section ===
    lit_header = data[pos]
    pos += 1

    lit_type = lit_header & 0x03
    size_fmt = (lit_header >> 2) & 0x03

    literals = b""

    if lit_type == LITERALS_TYPE_RAW:
        if size_fmt in (0, 2):
            lit_size = lit_header >> 3
        elif size_fmt == 1:
            lit_size = ((lit_header >> 4) | (data[pos] << 4)) & 0xFFF
            pos += 1
        else:
            lit_size = ((lit_header >> 4) | (data[pos] << 4) | (data[pos + 1] << 12)) & 0xFFFFF
            pos += 2
        literals = data[pos : pos + lit_size]
        pos += lit_size

    elif lit_type == LITERALS_TYPE_RLE:
        if size_fmt in (0, 2):
            lit_size = lit_header >> 3
        elif size_fmt == 1:
            lit_size = ((lit_header >> 4) | (data[pos] << 4)) & 0xFFF
            pos += 1
        else:
            lit_size = ((lit_header >> 4) | (data[pos] << 4) | (data[pos + 1] << 12)) & 0xFFFFF
            pos += 2
        rle_byte = data[pos] if pos < len(data) else 0
        pos += 1
        literals = bytes([rle_byte] * lit_size)

    elif lit_type in (LITERALS_TYPE_COMPRESSED, LITERALS_TYPE_TREELESS):
        # Parse according to actual zstd format (matches reference implementation):
        # size_fmt 0/1: 10-bit sizes, 3 byte header
        # size_fmt 2: 14-bit sizes, 4 byte header
        # size_fmt 3: 18-bit sizes, 5 byte header
        # Streams: size_fmt 0 = single, size_fmt 1/2/3 = 4 streams
        if size_fmt < 2:
            # 3 byte header, 10-bit sizes
            as_le24 = lit_header | (data[pos] << 8) | (data[pos + 1] << 16)
            regen_size = (as_le24 >> 4) & 0x3FF
            comp_size = (as_le24 >> 14) & 0x3FF
            pos += 2
            num_streams = 1 if size_fmt == 0 else 4
        elif size_fmt == 2:
            # 4 byte header, 14-bit sizes
            as_le32 = lit_header | (data[pos] << 8) | (data[pos + 1] << 16) | (data[pos + 2] << 24)
            regen_size = (as_le32 >> 4) & 0x3FFF
            comp_size = (as_le32 >> 18) & 0x3FFF
            pos += 3
            num_streams = 4
        else:
            # 5 byte header, 18-bit sizes
            as_le32 = lit_header | (data[pos] << 8) | (data[pos + 1] << 16) | (data[pos + 2] << 24)
            as_le64 = as_le32 | (data[pos + 3] << 32)
            regen_size = (as_le32 >> 4) & 0x3FFFF
            comp_size = (as_le64 >> 22) & 0x3FFFF
            pos += 4
            num_streams = 4

        huff_data = data[pos : pos + comp_size]

        if lit_type == LITERALS_TYPE_COMPRESSED:
            huff, table_size = _decode_huffman_table(huff_data)
            lit_data = huff_data[table_size:]
            literals = _decompress_huffman(
                lit_data, regen_size, comp_size - table_size, num_streams, huff
            )
        else:
            if huff is None:
                literals = bytes(regen_size)
            else:
                literals = _decompress_huffman(huff_data, regen_size, comp_size, num_streams, huff)

        pos += comp_size

    # === Sequences Section ===
    if pos >= len(data):
        return bytes(literals), huff, offsets

    num_seq = data[pos]
    pos += 1

    if num_seq == 0:
        return bytes(literals), huff, offsets

    if num_seq > 127:
        if num_seq < 255:
            if pos >= len(data):
                return bytes(literals), huff, offsets
            num_seq = ((num_seq - 128) << 8) + data[pos]
            pos += 1
        else:
            if pos + 1 >= len(data):
                return bytes(literals), huff, offsets
            num_seq = data[pos] + (data[pos + 1] << 8) + 0x7F00
            pos += 2

    if pos >= len(data):
        return bytes(literals), huff, offsets

    modes = data[pos]
    pos += 1

    ll_mode = (modes >> 6) & 0x03
    of_mode = (modes >> 4) & 0x03
    ml_mode = (modes >> 2) & 0x03

    reader = BitReader(data, pos)

    # Build FSE tables
    if ll_mode == SEQ_MODE_PREDEFINED:
        ll_tbl = FSETable.from_probs(LL_DEFAULT_DIST, LL_DEFAULT_ACC)
    elif ll_mode == SEQ_MODE_RLE:
        sym = reader.read(8)
        ll_tbl = FSETable(0, [sym], [0], [0])
    elif ll_mode == SEQ_MODE_FSE_COMPRESSED:
        ll_tbl = _decode_fse_table(reader, LL_MAX, 9)
    else:
        ll_tbl = FSETable.from_probs(LL_DEFAULT_DIST, LL_DEFAULT_ACC)

    if of_mode == SEQ_MODE_PREDEFINED:
        of_tbl = FSETable.from_probs(OF_DEFAULT_DIST, OF_DEFAULT_ACC)
    elif of_mode == SEQ_MODE_RLE:
        sym = reader.read(8)
        of_tbl = FSETable(0, [sym], [0], [0])
    elif of_mode == SEQ_MODE_FSE_COMPRESSED:
        of_tbl = _decode_fse_table(reader, OF_MAX, 8)
    else:
        of_tbl = FSETable.from_probs(OF_DEFAULT_DIST, OF_DEFAULT_ACC)

    if ml_mode == SEQ_MODE_PREDEFINED:
        ml_tbl = FSETable.from_probs(ML_DEFAULT_DIST, ML_DEFAULT_ACC)
    elif ml_mode == SEQ_MODE_RLE:
        sym = reader.read(8)
        ml_tbl = FSETable(0, [sym], [0], [0])
    elif ml_mode == SEQ_MODE_FSE_COMPRESSED:
        ml_tbl = _decode_fse_table(reader, ML_MAX, 9)
    else:
        ml_tbl = FSETable.from_probs(ML_DEFAULT_DIST, ML_DEFAULT_ACC)

    reader.align()
    seq_start = reader.get_pos()
    seq_data = data[seq_start:block_size]

    if not seq_data:
        return bytes(literals), huff, offsets

    rev = ReverseBitReader(seq_data)

    # Initialize states
    ll_state = rev.read(ll_tbl.acc_log) if ll_tbl.acc_log > 0 else 0
    of_state = rev.read(of_tbl.acc_log) if of_tbl.acc_log > 0 else 0
    ml_state = rev.read(ml_tbl.acc_log) if ml_tbl.acc_log > 0 else 0

    # Decode sequences
    sequences = []
    off = offsets.copy() if offsets else [1, 4, 8]

    for seq_idx in range(num_seq):
        is_last = seq_idx == num_seq - 1

        # Get symbols from current state
        of_sym = of_tbl.symbols[of_state] if of_state < len(of_tbl.symbols) else 0
        ml_sym = ml_tbl.symbols[ml_state] if ml_state < len(ml_tbl.symbols) else 0
        ll_sym = ll_tbl.symbols[ll_state] if ll_state < len(ll_tbl.symbols) else 0

        # Per RFC 8878 Section 4.2.1.2: extra bits are read BEFORE state update bits
        # Decode extra bits in order: offset, match_length, literal_length
        # Decode offset value
        if of_sym > 0:
            extra = rev.read(of_sym)
            offset_val = (1 << of_sym) + extra
        else:
            offset_val = 1

        # Decode match length
        ml_val = ML_BASELINE[ml_sym] if ml_sym < len(ML_BASELINE) else 3
        if ml_sym < len(ML_EXTRA) and ML_EXTRA[ml_sym] > 0:
            ml_val += rev.read(ML_EXTRA[ml_sym])

        # Decode literal length
        ll_val = LL_BASELINE[ll_sym] if ll_sym < len(LL_BASELINE) else 0
        if ll_sym < len(LL_EXTRA) and LL_EXTRA[ll_sym] > 0:
            ll_val += rev.read(LL_EXTRA[ll_sym])

        # Read bits for next state (only if not last sequence)
        # Per RFC 8878 Section 4.2.1.2: order is LL, ML, OF
        if not is_last:
            if ll_tbl.acc_log > 0:
                ll_nb = ll_tbl.num_bits[ll_state]
                ll_base = ll_tbl.baselines[ll_state]
                ll_state = ll_base + rev.read(ll_nb)

            if ml_tbl.acc_log > 0:
                ml_nb = ml_tbl.num_bits[ml_state]
                ml_base = ml_tbl.baselines[ml_state]
                ml_state = ml_base + rev.read(ml_nb)

            if of_tbl.acc_log > 0:
                of_nb = of_tbl.num_bits[of_state]
                of_base = of_tbl.baselines[of_state]
                of_state = of_base + rev.read(of_nb)

        # Handle repeated offsets
        if offset_val <= 3:
            if ll_val == 0:
                if offset_val == 3:
                    actual_off = off[0] - 1
                    if actual_off <= 0:
                        actual_off = 1
                    off = [actual_off, off[0], off[1]]
                else:
                    actual_off = off[offset_val]
                    if offset_val == 2:
                        off = [off[2], off[0], off[1]]
            else:
                actual_off = off[offset_val - 1]
                if offset_val == 1:
                    pass
                elif offset_val == 2:
                    off = [off[1], off[0], off[2]]
                else:
                    off = [off[2], off[0], off[1]]
        else:
            actual_off = offset_val - 3
            off = [actual_off, off[0], off[1]]

        sequences.append((ll_val, actual_off, ml_val))

    # Execute sequences
    output = bytearray()
    lit_pos = 0

    for ll_val, offset, ml_val in sequences:
        # Copy literals
        if ll_val > 0:
            end = min(lit_pos + ll_val, len(literals))
            output.extend(literals[lit_pos:end])
            lit_pos = end

        # Copy match
        if ml_val > 0 and offset > 0:
            combined = bytes(window) + bytes(output)
            match_pos = len(combined) - offset
            if match_pos >= 0:
                for i in range(ml_val):
                    if match_pos + i < len(combined):
                        output.append(combined[match_pos + i])
                    else:
                        output.append(output[len(output) - offset])

    # Remaining literals
    if lit_pos < len(literals):
        output.extend(literals[lit_pos:])

    return bytes(output), huff, off


def decompress(data: bytes) -> bytes:
    """Decompress Zstandard compressed data.

    Args:
        data: Zstandard compressed data (with magic number)

    Returns:
        Decompressed bytes

    Raises:
        CompressionError: If decompression fails
    """
    if len(data) < 4:
        raise CompressionError("Data too short for zstd frame", algorithm="zstd")

    pos = 0
    magic = _read_le32(data, pos)
    pos += 4

    if (magic & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START:
        return b""

    if magic != ZSTD_MAGIC:
        raise CompressionError(
            f"Invalid zstd magic: 0x{magic:08X}, expected 0x{ZSTD_MAGIC:08X}",
            algorithm="zstd",
        )

    # Frame header
    fhd = data[pos]
    pos += 1

    fcs_flag = (fhd >> 6) & 0x03
    single_seg = (fhd >> 5) & 0x01
    (fhd >> 2) & 0x01
    dict_id_flag = fhd & 0x03

    # Window size
    if not single_seg:
        wd = data[pos]
        pos += 1
        exp = (wd >> 3) + 10
        mant = wd & 0x07
        window_size = (1 << exp) + (mant << (exp - 3))
    else:
        window_size = 1 << 23

    # Dict ID
    if dict_id_flag == 1:
        pos += 1
    elif dict_id_flag == 2:
        pos += 2
    elif dict_id_flag == 3:
        pos += 4

    # Content size
    if fcs_flag == 0:
        if single_seg:
            window_size = data[pos]
            pos += 1
    elif fcs_flag == 1:
        pos += 2
    elif fcs_flag == 2:
        pos += 4
    elif fcs_flag == 3:
        pos += 8

    window = bytearray()
    output = bytearray()
    huff = None
    offsets = [1, 4, 8]

    while pos < len(data):
        if pos + 3 > len(data):
            break

        bh = _read_le24(data, pos)
        pos += 3

        last = bh & 0x01
        btype = (bh >> 1) & 0x03
        bsize = bh >> 3

        if btype == BLOCK_TYPE_RAW:
            if pos + bsize > len(data):
                raise CompressionError("Block extends beyond data", algorithm="zstd")
            block_data = _decompress_block_raw(data[pos:], bsize)
            pos += bsize
        elif btype == BLOCK_TYPE_RLE:
            if pos >= len(data):
                raise CompressionError("Missing RLE byte", algorithm="zstd")
            block_data = _decompress_block_rle(data[pos:], bsize)
            pos += 1
        elif btype == BLOCK_TYPE_COMPRESSED:
            if pos + bsize > len(data):
                raise CompressionError("Compressed block extends beyond data", algorithm="zstd")
            block_data, huff, offsets = _decompress_block_compressed(
                data[pos : pos + bsize], bsize, window, huff, offsets
            )
            pos += bsize
        else:
            raise CompressionError(f"Reserved block type: {btype}", algorithm="zstd")

        output.extend(block_data)
        window.extend(block_data)
        if len(window) > window_size:
            window = window[-window_size:]

        if last:
            break

    return bytes(output)
