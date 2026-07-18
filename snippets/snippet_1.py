"""
moe_sparsity_memory.py
----------------------
Ilustra la idea central del artículo:
"En un MoE, el coste de memoria por token es proporcional a los parámetros
ACTIVOS, no al total." + loader MLX con mmap + caché de expertos por
presupuesto de bytes para ejecutarse en un Mac mini de 16 GB.

Requisitos:
    pip install mlx safetensors psutil
"""

from __future__ import annotations

import os
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

# ----------------------------------------------------------------------
# 1. Contabilidad de memoria: el "memory wall" en función de active/total
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class MoESpec:
    """Especificación compacta de un MoE estilo Qwen3.5."""
    name: str
    total_params_b: float     # parámetros totales (en miles de millones)
    active_params_b: float    # parámetros activos por token (top-k expertos)
    bytes_per_param: int = 2  # BF16 por defecto; 1 para INT4, 4 para FP32
    num_experts: int = 0
    top_k: int = 0

    @property
    def total_bytes(self) -> int:
        return int(self.total_params_b * 1e9 * self.bytes_per_param)

    @property
    def active_bytes(self) -> int:
        return int(self.active_params_b * 1e9 * self.bytes_per_param)


# Catálogo reducido para el artículo
CATALOG: dict[str, MoESpec] = {
    "Qwen3.5-122B-A10B": MoESpec("Qwen3.5-122B-A10B", 122, 10, 2, 256, 8),
    "Qwen3.5-35B-A3B":   MoESpec("Qwen3.5-35B-A3B",     35,  3, 2,  64, 4),
    "Qwen3.5-7B":        MoESpec("Qwen3.5-7B",           7,  7, 2,   0, 0),  # denso
}


def memory_wall_table(device_budget_gb: float = 16.0) -> str:
    """Imprime qué modelos caben en VRAM si cargamos TODO vs sólo activos."""
    budget = device_budget_gb * 1024**3
    rows = ["model | total GB | active GB | fits-all? | fits-active?"]
    rows.append("-" * 64)
    for spec in CATALOG.values():
        fits_all = "✅" if spec.total_bytes <= budget else "❌"
        fits_act = "✅" if spec.active_bytes <= budget else "❌"
        rows.append(
            f"{spec.name:20s} | {spec.total_bytes/1024**3:7.1f} | "
            f"{spec.active_bytes/1024**3:8.1f} | {fits_all:9s} | {fits_act}"
        )
    return "\n".join(rows)


# ----------------------------------------------------------------------
# 2. Loader estilo MLX: mmap + byte-slice + caché de expertos por bytes
# ----------------------------------------------------------------------

@dataclass
class ExpertCache:
    """Caché LRU con presupuesto en bytes (no en número de expertos)."""
    budget_bytes: int
    _items: "OrderedDict[int, np.ndarray]" = field(default_factory=OrderedDict)
    _current_bytes: int = 0

    def get_or_load(self, expert_id: int, disk_source: "ExpertShard") -> np.ndarray:
        if expert_id in self._items:
            arr = self._items.pop(expert_id)
            self._items[expert_id] = arr            # marca como recién usado
            return arr
        arr = disk_source.read_expert(expert_id)
        self._items[expert_id] = arr
        self._current_bytes += arr.nbytes
        while self._current_bytes > self.budget_bytes and self._items:
            _, old = self._items.popitem(last=False)
            self._current_bytes -= old.nbytes
        return arr


class ExpertShard:
    """
    Simula un safetensors shard por capa de expertos, almacenado en disco.
    En producción usaríamos `safetensors.safe_open(..., framework="mlx")`
    con un file handle mantenido vivo para que el Unified Buffer Cache de
    macOS lo pagee sin copias extra.
    """

    def __init__(self, path: str, num_experts: int, bytes_per_expert: int):
        self.path = path
        self.num_experts = num_experts
        self.bytes_per_expert = bytes_per_expert
        # Layout: [header u64 count][count * u64 offset][count * u64 size][data]
        self._offsets = np.arange(num_experts, dtype=np.uint64) * bytes_per_expert
        self._sizes = np.full(num_experts, bytes_per_expert, dtype=np.uint64)

    def read_expert(self, expert_id: int) -> np.ndarray:
        with open(self.path, "rb") as f:
            os.pread(f.fileno(), self.bytes_per_expert,
                     int(self._offsets[expert_id]))
        # Devolvemos vista numpy mmap-zero-copy del page cache
        return np.memmap(self.path, dtype=np.uint8, mode="r",
                         offset=int(self._offsets[expert_id]),
                         shape=(self.bytes_per_expert,))


# ----------------------------------------------------------------------
# 3. Inferencia token-stream: activa sólo los expertos del top-k
# ----------------------------------------------------------------------

def forward_token_stream(
    spec: MoESpec,
    cache: ExpertCache,
    shard: ExpertShard,
    routing_signal: Iterator[int],
    n_tokens: int,
) -> Iterator[float]:
    """
    Generador que simula el decode loop: por cada token consulta los
    expertos activos, los trae de caché/disco, y mide latencia.
    Yield: tokens/s estimados en una ventana móvil.
    """
    window: list[float] = []
    t0 = time.perf_counter()
    for _ in range(n_tokens):
        active_ids = [next(routing_signal) for _ in range(spec.top_k)]
        # 'warm' al backbone desde RAM (no medido)
        for eid in active_ids:
            cache.get_or_load(eid, shard)
        dt = time.perf_counter() - t0
        tps = 1.0 / max(dt, 1e-9)
        window.append(tps)
        t0 = time.perf_counter()
        yield sum(window[-32:]) / len(window[-32:])


# ----------------------------------------------------------------------
# 4. Demo ejecutable
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Memory wall en un Mac mini de 16 GB (BF16) ===")
    print(memory_wall_table(device_budget_gb=16.0))
    print()

    # Simulamos el shard de expertos de una capa del Qwen3.5-122B-A10B
    # (256 expertos × ~40 MB cada uno en BF16 ≈ 10 GB de disco).
    spec = CATALOG["Qwen3.5-122B-A10B"]
    bytes_per_expert = 40 * 1024 * 1024  # 40 MB / experto, valor típico
    shard_path = f"/tmp/{spec.name}_experts.bin"
    if not os.path.exists(shard_path):
        with open(shard_path, "wb") as f:
            f.truncate(spec.num_experts * bytes_per_expert)

    # cache-budget-gb = 4 GB → mantiene ~100 expertos residentes, el resto
    # se pagea desde SSD a ~3 GB/s en M4. El backbone de 10 GB vive en RAM.
    cache = ExpertCache(budget_bytes=4 * 1024**3)
    shard = ExpertShard(shard_path, spec.num_experts, bytes_per_expert)

    # Routing determinista para reproducibilidad (token-level sparsity).
    rng = np.random.default_rng(0)
    routing = (rng.integers(0, spec.num_experts) for _ in range(10**6))

    print("=== Streaming decode (122B-A10B, 16 GB, cache 4 GB) ===")
    for i, tps in enumerate(forward_token_stream(spec, cache, shard, routing,
                                                  n_tokens=2048)):
        if i % 256 == 0:
            print(f"  token {i:5d}  |  {tps:6.2f} tok/s  |  "
                  f"cache={cache._current_bytes/1024**3:.2f} GB / "
                  f"{cache.budget_bytes/1024**3:.0f} GB")
        if i >= 2047:
            break