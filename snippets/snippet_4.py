"""
F_NOCACHE + os.pread: a byte-slice primitive that keeps shard pages
out of the unified buffer cache on Apple Silicon.

Context
-------
On a 16 GB Mac mini, mmap'ing model shards with `mlx.load(..., lazy=True)`
looks harmless, but every touched page becomes resident in the unified
buffer cache. Because the file cache shares the 16 GB with "real" RAM
(and Apple's wired-memory cap limits the GPU to a slice of that), RSS
quickly climbs past the safe threshold (~12.5 GB) and paging begins.

By opening the shard with F_NOCACHE and pulling bytes with os.pread,
the kernel satisfies reads straight from the NVMe device without
populating the page cache. The trade-off: each read is a real I/O
(plan accordingly with a small LRU on hot expert slices), but you
reclaim several GB of RSS that you'd otherwise hand to the OS.
"""

from __future__ import annotations

import ctypes
import errno
import os
import resource
import sys
from dataclasses import dataclass
from typing import Iterator

import psutil  # pip install psutil

# Apple-specific: only meaningful on macOS, harmless elsewhere.
try:
    import fcntl  # noqa: F401  (already exposed on macOS, here for clarity)
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

# MLX is the consumer: we copy raw bytes into a Metal buffer.
# Lazy import so the snippet still runs without a Metal device.
try:
    import mlx.core as mx  # type: ignore
    _HAS_MLX = True
except Exception:  # pragma: no cover
    _HAS_MLX = False


# ---------------------------------------------------------------------------
# 1. The "open with F_NOCACHE" trick
# ---------------------------------------------------------------------------

def open_nocache(path: str) -> int:
    """Open a file such that reads bypass the unified buffer cache.

    On macOS, O_NOCACHE / F_NOCACHE is per-file-descriptor: pages read
    from `path` are not inserted into the file cache, so they don't
    count against the RAM budget that the GPU wired-memory cap shares.
    """
    # O_NOCACHE is non-portable; guard it for the Apple Silicon target.
    if not hasattr(os, "O_NOCACHE"):
        raise RuntimeError("O_NOCACHE not available; macOS required.")
    fd = os.open(path, os.O_RDONLY | os.O_NOCACHE)
    return fd


# ---------------------------------------------------------------------------
# 2. The byte-slice primitive: pread with explicit offset/length
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class ShardSlice:
    """A typed view onto a contiguous byte range inside a shard file."""
    fd: int
    offset: int
    length: int
    dtype: str = "bf16"   # e.g. "bf16", "fp4", "uint8"
    shape: tuple[int, ...] = ()


def read_slice(s: ShardSlice) -> bytes:
    """Read `s.length` bytes at `s.offset` from the cached-out shard."""
    # os.pread is the only safe way to seek+read on a non-mmap'd fd
    # without affecting any shared file offset. Crucially, because the
    # fd was opened with F_NOCACHE, this does not touch the page cache.
    try:
        buf = os.pread(s.fd, s.length, s.offset)
    except OSError as e:
        if e.errno == errno.EIO:
            # NVMe hiccup; surface it for the expert-cache to retry.
            raise IOError("disk read failed (EIO) — NVMe paging path") from e
        raise
    if len(buf) != s.length:
        raise ValueError(f"short read: wanted {s.length}, got {len(buf)}")
    return buf


def iter_slices(fd: int, total: int, chunk: int = 1 << 20) -> Iterator[ShardSlice]:
    """Yield ShardSlice chunks covering the whole shard (alignment = chunk)."""
    off = 0
    while off < total:
        n = min(chunk, total - off)
        yield ShardSlice(fd=fd, offset=off, length=n)
        off += n


# ---------------------------------------------------------------------------
# 3. Optional: hand the bytes to MLX as a Metal buffer
# ---------------------------------------------------------------------------

def to_metal_buffer(s: ShardSlice) -> "mx.array":
    """Copy a slice into an MLX Metal buffer (no page cache pollution)."""
    if not _HAS_MLX:
        raise RuntimeError("mlx.core not importable in this environment.")
    raw = read_slice(s)
    # mx.array on bytes is the supported path for raw->Metal.
    # We don't try to be clever about dtype here; the caller knows.
    return mx.array(mx.frombuffer(raw, dtype=mx.uint8))


# ---------------------------------------------------------------------------
# 4. Diagnostics: prove RSS is actually lower
# ---------------------------------------------------------------------------

def rss_mib() -> float:
    """Current resident set size of this process, in MiB."""
    # macOS doesn't expose /proc/self/status; resource.getrusage gives
    # ru_maxrss in bytes on Linux but in KiB on macOS — handle both.
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / 1024.0          # KiB -> MiB
    return ru / (1024.0 * 1024.0)   # bytes -> MiB


def cached_mib() -> float:
    """System-wide file cache / unified buffer cache usage (MiB).

    `psutil.virtual_memory().cached` reports the OS page cache on macOS.
    On Apple Silicon this is *unified* with "RAM available to apps", so
    a high value here is exactly what hurts your wired-memory budget.
    """
    return psutil.virtual_memory().cached / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# 5. Demo: load one expert tensor the lazy way, then the F_NOCACHE way
# ---------------------------------------------------------------------------

def demo(shard_path: str, n_passes: int = 3) -> None:
    if not os.path.exists(shard_path):
        print(f"[skip] {shard_path} not found — run with a real shard path.")
        return

    size = os.path.getsize(shard_path)

    # --- (a) naive mmap-style: open plain, read with pread, but CACHED ---
    cached_fd = os.open(shard_path, os.O_RDONLY)
    # Force the kernel to pull pages into the buffer cache by touching
    # the whole file once (this is what mlx.load(lazy=True) effectively
    # does as soon as you reference any tensor in the shard).
    while os.pread(cached_fd, 1 << 20, off := 0) and off < size:
        pass  # noqa: E501  (illustrative; real drivers use readahead)

    # --- (b) F_NOCACHE path ---
    nocache_fd = open_nocache(shard_path)

    print(f"{'phase':<18} {'RSS MiB':>10} {'cache MiB':>12}")
    for label, fd in (("cached", cached_fd), ("F_NOCACHE", nocache_fd)):
        # Re-walk to refresh measurements deterministically.
        _ = [read_slice(ShardSlice(fd, o, min(1 << 20, size - o)))
             for o in range(0, size, 1 << 20)]
        print(f"{label:<18} {rss_mib():>10.1f} {cached_mib():>12.1f}")

    # Clean up: dropping the FDs lets the OS reclaim cached pages.
    os.close(cached_fd)
    os.close(nocache_fd)


if __name__ == "__main__":
    # Usage:
    #   python f_nocache_pread.py /path/to/qwen3.5-122b-shard-00.safetensors
    if len(sys.argv) != 2:
        print("usage: f_nocache_pread.py <shard_path>", file=sys.stderr)
        sys.exit(2)
    demo(sys.argv[1])