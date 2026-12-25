"""Token-sampling window geometry and unique-coverage tracking."""

import numpy as np
import torch


def count_strided_windows(num_tokens: int, seq_len: int, stride: int) -> int:
    """Return the number of valid (src, tgt) windows of length ``seq_len`` with step ``stride``."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if num_tokens < seq_len + 1:
        return 0
    return (num_tokens - seq_len - 1) // stride + 1


def count_unique_targets(num_sequences: int, seq_len: int, stride: int) -> int:
    """Return distinct target token positions covered by ``num_sequences`` strided windows."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if num_sequences <= 0:
        return 0
    return (num_sequences - 1) * min(stride, seq_len) + seq_len


def count_dropped_tail_targets(num_tokens: int, num_sequences: int, seq_len: int, stride: int) -> int:
    """Return trailing corpus target positions after the final window."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    corpus_targets = max(0, num_tokens - 1)
    if num_sequences <= 0:
        return corpus_targets
    last_covered = (num_sequences - 1) * stride + seq_len
    return max(0, corpus_targets - last_covered)


class BitsetTracker:
    """Compact bitset tracking distinct seen positions in ``[0, total_items)``."""

    def __init__(self, total_items: int, bits: torch.Tensor | None = None):
        if total_items < 0:
            raise ValueError(f"total_items must be non-negative, got {total_items}")
        self.total_items = total_items
        num_bytes = (total_items + 7) // 8
        if bits is not None:
            if not isinstance(bits, torch.Tensor) or bits.dtype != torch.uint8:
                raise ValueError("Expected uint8 torch.Tensor for bitset state")
            raw = bits.detach().cpu().numpy().copy()
            if raw.ndim != 1 or raw.size != num_bytes:
                raise ValueError(f"Expected bitset of length {num_bytes}, got shape {raw.shape}")
            self._bits = raw
            self.seen_count = int(np.unpackbits(self._bits)[:total_items].sum()) if total_items else 0
        else:
            self._bits = np.zeros(num_bytes, dtype=np.uint8)
            self.seen_count = 0

    def mark_indices(self, indices) -> int:
        """Mark individual indices as seen and return the count of newly seen indices."""
        validated = [int(raw_idx) for raw_idx in indices]
        for idx in validated:
            if not 0 <= idx < self.total_items:
                raise IndexError(f"Index {idx} out of range for {self.total_items} items")
        added = 0
        for idx in validated:
            byte_idx = idx >> 3
            mask = np.uint8(1 << (7 - (idx & 7)))
            if not (self._bits[byte_idx] & mask):
                self._bits[byte_idx] |= mask
                added += 1
        self.seen_count += added
        return added

    def mark_range(self, start: int, length: int) -> int:
        """Mark contiguous indices ``[start, start + length)`` and return newly seen count."""
        if length <= 0:
            return 0
        end = start + length
        if start < 0 or end > self.total_items:
            raise IndexError(f"Range [{start}, {end}) out of range for {self.total_items} items")
        first_byte = start >> 3
        last_byte = (end - 1) >> 3
        unpacked = np.unpackbits(self._bits[first_byte : last_byte + 1])
        local_start = start - (first_byte << 3)
        local_end = local_start + length
        window = unpacked[local_start:local_end]
        added = int(length - int(window.sum()))
        if added:
            window[:] = 1
            self._bits[first_byte : last_byte + 1] = np.packbits(unpacked)
            self.seen_count += added
        return added

    def state_tensor(self) -> torch.Tensor:
        """Return a detached uint8 tensor copy compatible with ``weights_only=True`` checkpoints."""
        return torch.from_numpy(self._bits.copy())
