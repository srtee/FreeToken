"""QSA compressed-block sparse KV pool: paged GQA K/V + compressed index keys + pending ring.

Qwen3.8-Flash-Next scores whole ``index_ratio``-token groups instead of single tokens, so
its indexer slab holds ONE compressed key row per group, addressed by ``slot //
index_ratio``. Because ``page_size % index_ratio == 0``, a group's tokens always live in one
page at consecutive slots, which makes that division well-defined: the compressed rows are a
1/ratio shadow of the K/V pages and follow page sharing and eviction for free -- no
allocator, no free, no clear (SGLang qsa_kv_pool / vLLM compressed-region precedent).

Two tiers ride alongside the shadow slab and are NOT per-token:
- ``pending_ring``: the last ``ring_capacity`` pre-RoPE index keys of each running request (sized by ``ring_capacity_for``), indexed by ``Req.table_idx``. A group that straddles two forwards (chunked prefill, and
  every decode step) reads its already-consumed members from here. Never cleared: a new
  tenant of a table_idx starts at a group boundary (cached_len is 0 or a page multiple), so
  its first closing group takes every member from its own forward.
- scratch rows at ``cmp_scratch_base``: one row per request slot, the write target for rows
  whose group does not close in this forward, so the compress kernel scatters unconditionally
  with no negative index and no cross-row conflict (DSV4 precedent).

The slab is amortized into the per-token KV price (``unit_bytes``); the ring and scratch are
fixed and priced through ``kv_cost``'s ``fixed_cache_size``.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from .format import NONE, QSA_KV_FORMATS, KVFormat
from .mha_pool import MHAKVCache
from .turbo_pool import TurboKVCache

# The pending ring is always 2-byte (compute dtype); the compressed slab is 2-byte or e4m3 (qsa_index_bytes).
_INDEX_DTYPE_BYTES = 2
# t/h/w int32 rope position kept per KV slot on mrope models
_ROPE_POS_BYTES = 3 * 4


class QSAKVCache(MHAKVCache):
    """MHA paged pool + the compressed index-key slab + the per-request pending ring.

    ``cmp_k_cache(slot)`` is row-flat ``[num_pages * page_size // index_ratio + num_req_slots,
    index_head_dim]``: row ``r < cmp_scratch_base`` holds the compressed key of the token group
    whose K/V slots are ``[r * index_ratio, (r + 1) * index_ratio)``, and the rows from
    ``cmp_scratch_base`` on are the per-request-slot scratch sinks. ``slot`` is the sparse
    layer's order in the attention backend, same convention as BSAKVCache/DSAKVCache.
    """

    kv_formats = QSA_KV_FORMATS

    @classmethod
    def ring_capacity_for(cls, index_ratio: int, num_speculative_tokens: int = 0) -> int:
        """Ring depth: one row per pending position, keyed ``position % capacity``; spec decode widens by the draft depth (vLLM sizing)."""
        return index_ratio * math.ceil((index_ratio + num_speculative_tokens) / index_ratio)

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        index_head_dim: int,
        num_index_layers: int,
        index_ratio: int,
        num_req_slots: int,
        ring_capacity: int | None = None,
        layer_ids: Sequence[int] | None = None,
        mrope: bool = False,
        kv_format: KVFormat = NONE,
        index_fp8: bool = False,
    ) -> None:
        if index_ratio < 1 or page_size % index_ratio != 0:
            # slot // index_ratio only names one group when a group never straddles a page.
            raise ValueError(
                f"QSA needs page_size ({page_size}) divisible by index_ratio ({index_ratio})"
            )
        if ring_capacity is None:
            ring_capacity = self.ring_capacity_for(index_ratio)
        if ring_capacity < index_ratio:
            # A closing group reads up to index_ratio - 1 past members plus this forward's.
            raise ValueError(
                f"QSA needs ring_capacity ({ring_capacity}) >= index_ratio ({index_ratio})"
            )
        # The pending ring rides the compute dtype (the model's index_k is engine-dtype). The KV cost
        # model budgets 2 bytes per ring element (kv_cost); keep the two in lockstep.
        assert dtype.itemsize == _INDEX_DTYPE_BYTES, (
            f"QSA pending ring budgets 2 bytes per element (kv_cost); got {dtype}"
        )
        self._index_head_dim = index_head_dim
        self._num_index_layers = num_index_layers
        self._index_ratio = index_ratio
        self._num_req_slots = num_req_slots
        self._ring_capacity = ring_capacity
        self._index_dtype = dtype
        self._index_fp8 = index_fp8
        self._page_size = page_size
        self._mrope = mrope
        super().__init__(
            num_kv_heads=num_kv_heads,
            num_layers=num_layers,
            head_dim=head_dim,
            num_pages=num_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
            layer_ids=layer_ids,
            kv_format=kv_format,
        )
        self._zero_kv_slabs()
        self._alloc_index_tiers(num_pages)

    def _zero_kv_slabs(self) -> None:
        # Defense-in-depth: the attend kernels pos-mask every K/V load (the real fix for
        # torch.empty's recycled NaN/Inf bit patterns), but a zeroed slab keeps any future
        # unmasked read finite instead of model-poisoning. One memset per (re)allocation.
        self._kv_buffer.zero_()

    def _alloc_index_tiers(self, num_pages: int) -> None:
        # ZERO-initialized: the score kernel reads whole rows of blocks unmasked and relies on
        # never-written tail rows dotting to a finite 0. Written rows are never cleared again,
        # so the kernel must clamp visible blocks to kvlen // index_ratio.
        self._cmp_scratch_base = num_pages * self._page_size // self._index_ratio
        self._cmp_k_buffer = torch.zeros(
            self._num_index_layers,
            self._cmp_scratch_base + self._num_req_slots,
            self._index_head_dim,
            dtype=torch.uint8 if self._index_fp8 else self._index_dtype,
            device=self._device,
        )
        self._pending_ring = torch.zeros(
            self._num_req_slots,
            self._num_index_layers,
            self._ring_capacity,
            self._index_head_dim,
            dtype=self._index_dtype,
            device=self._device,
        )
        # 3-axis rope position of every stored token: a compressed group ropes at its first token, which under mrope is not derivable from the logical position
        self._rope_positions = (
            torch.zeros(num_pages * self._page_size, 3, dtype=torch.int32, device=self._device)
            if self._mrope
            else None
        )

    def rebuild(self, num_pages: int) -> None:
        # Free the index tiers BEFORE the K/V realloc (super().rebuild frees + syncs +
        # empty_cache), then re-derive them at the new page count. If the index alloc itself
        # fails (OOM), null the K/V slab too and re-raise: a pool with a grown K/V slab and no
        # index slab would mis-serve silently. Rebuild is idle-only, so zeroing the ring here
        # cannot drop a live request's pending members.
        self._cmp_k_buffer = None
        self._pending_ring = None
        self._rope_positions = None
        super().rebuild(num_pages)
        self._zero_kv_slabs()
        try:
            self._alloc_index_tiers(num_pages)
        except Exception:
            self._kv_buffer = None
            self._k_buffer = None
            self._v_buffer = None
            self._scale_buffer = None
            raise

    @classmethod
    def kv_cost(cls, config) -> tuple[int, int, int, int]:
        from .base import spec_kv_bytes_per_token
        from freetoken.attention import AttnType

        num_req_slots = config.max_running_req + 1
        per_token = 0
        fixed = 0
        for spec in config.model_config.kv_cache_group_specs():
            if spec.is_swa:
                continue
            per_token += spec_kv_bytes_per_token(spec, config, getattr(config, "kv_format", NONE))
            if spec.attn_type is AttnType.QSA:
                # One index-key row = all index layers at one position; a request slot holds a ring and one scratch slab row.
                row = spec.index_head_dim * spec.num_index_layers
                ring = cls.ring_capacity_for(spec.index_ratio, getattr(config, "decode_rows_per_req", 1) - 1)
                fixed += num_req_slots * row * (ring * _INDEX_DTYPE_BYTES + qsa_index_bytes(config))
                if config.model_config.model_is_mrope:
                    per_token += _ROPE_POS_BYTES
        return per_token * config.page_size, fixed, config.page_size, 0

    def unit_bytes(self) -> tuple[int, int]:
        # Only the shadow slab scales with pages, and only its non-scratch rows; the ring and
        # the scratch rows are the fixed term kv_cost reports separately.
        kv, swa = super().unit_bytes()
        tokens = int(self._kv_buffer.shape[2]) * int(self._kv_buffer.shape[3])
        slab = (
            self._num_index_layers
            * self._cmp_scratch_base
            * self._index_head_dim
            * self._cmp_k_buffer.element_size()
        )
        return kv + slab // tokens + (_ROPE_POS_BYTES if self._mrope else 0), swa

    def cmp_k_cache(self, slot: int) -> torch.Tensor:
        """Compressed index keys of one sparse layer: ``[rows, index_head_dim]``, e4m3 codes in uint8 when ``index_fp8``."""
        return self._cmp_k_buffer[slot]

    @property
    def index_fp8(self) -> bool:
        return self._index_fp8

    def pending_ring(self, slot: int) -> torch.Tensor:
        """One sparse layer's pending ring: ``[num_req_slots, ring_capacity, index_head_dim]``."""
        return self._pending_ring[:, slot]

    @property
    def rope_positions(self) -> torch.Tensor:
        """``[num_tokens, 3]`` int32 t/h/w rope position per KV slot (written by the QSA backend)."""
        assert self._rope_positions is not None, "rope positions are only kept on mrope models"
        return self._rope_positions

    @property
    def cmp_scratch_base(self) -> int:
        """First scratch row of ``cmp_k_cache``; row ``cmp_scratch_base + table_idx`` sinks a
        forward whose group does not close."""
        return self._cmp_scratch_base

    @property
    def index_ratio(self) -> int:
        return self._index_ratio

    @property
    def index_head_dim(self) -> int:
        return self._index_head_dim

    @property
    def ring_capacity(self) -> int:
        return self._ring_capacity

    @property
    def num_req_slots(self) -> int:
        return self._num_req_slots


class TurboQSAPool(TurboKVCache, QSAKVCache):
    """QSA pool whose paged GQA K/V slabs are turbo-coded; the index slab and ring stay f16/e4m3.

    MRO puts TurboKVCache's codec mechanics (``_alloc_packed`` / ``store_kv`` /
    ``materialize`` / ``decode_aux``) ahead of QSAKVCache's index-slab surface;
    ``__init__`` skips TurboKVCache's and chains QSAKVCache -> MHAKVCache directly.
    Quantize in ``store_kv`` (the backend stores via the landing-buffer contract instead of
    the fused prepare kernel) and dequantize on read: ``gather_rows`` decodes only the rows a
    forward's selection actually touches (static scratch, graph-capturable), while
    ``materialize`` decodes whole pages for the radix/flush paths.

    Costs the packed K/V and the f16 slab/ring separately: turbo's blanket
    ``bb // 256`` scaling must not compress the index slab (it is not codec data).
    """

    ALLOWS_PAGED = True

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        codec: str,
        index_head_dim: int,
        num_index_layers: int,
        index_ratio: int,
        num_req_slots: int,
        ring_capacity: int | None = None,
        layer_ids: Sequence[int] | None = None,
        mrope: bool = False,
        index_fp8: bool = False,
    ) -> None:
        from .turbo_pool import CODEC_SPECS, block_bytes

        if codec not in CODEC_SPECS:
            raise ValueError(f"unknown kv codec {codec!r}")
        if head_dim % 128 != 0:
            raise ValueError(
                f"turbo KV codecs require head_dim to be a multiple of the "
                f"128-element rotation group, got {head_dim}"
            )
        self._codec = codec
        self._input_dtype = dtype
        self._bb = block_bytes(codec)
        self._groups = head_dim // 128
        # The base allocates the f16 paged slabs; _alloc_packed replaces them
        # with the codec-sized ones. Same bookkeeping patch as TurboKVCache.
        self._num_pages = num_pages
        self._page_size = page_size
        # Skip TurboKVCache.__init__: QSAKVCache chains MHAKVCache with the
        # index-tier fields TurboKVCache's signature does not carry.
        QSAKVCache.__init__(
            self,
            num_kv_heads=num_kv_heads,
            num_layers=num_layers,
            head_dim=head_dim,
            num_pages=num_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
            index_head_dim=index_head_dim,
            num_index_layers=num_index_layers,
            index_ratio=index_ratio,
            num_req_slots=num_req_slots,
            ring_capacity=ring_capacity,
            layer_ids=layer_ids,
            mrope=mrope,
            index_fp8=index_fp8,
        )
        self._alloc_packed()

    def rebuild(self, num_pages: int) -> None:
        """QSA rebuild: f16 paged slabs + index tiers, then re-pack the K/V."""
        QSAKVCache.rebuild(self, num_pages)
        self._num_pages = num_pages
        for attr in ("_k_scratch", "_v_scratch", "_g_scratch", "_gv_scratch"):
            if hasattr(self, attr):
                delattr(self, attr)
        self._alloc_packed()

    def rebuild_from_config(
        self, config, num_pages: int, *, num_swa_pages: int | None = None
    ) -> None:
        # The index tiers are concurrency-sized but the slab geometry is
        # page-count-dependent — do the full QSA rebuild.
        self.rebuild(num_pages)

    @classmethod
    def kv_cost(cls, config) -> tuple[int, int, int, int]:
        from .turbo_pool import CODEC_SPECS
        from .base import spec_kv_bytes_per_token
        from freetoken.attention import AttnType
        from freetoken.utils import div_even

        codec = getattr(config, "kv_codec", "f16")
        if codec == "f16":
            return super().kv_cost(config)
        bb = CODEC_SPECS[codec][1]
        num_req_slots = config.max_running_req + 1
        per_token = 0
        fixed = 0
        for spec in config.model_config.kv_cache_group_specs():
            if spec.is_swa:
                continue
            if spec.attn_type is AttnType.QSA:
                # paged K/V is turbo-coded (bb bytes per 128 channels per K/V tensor);
                # the index slab and ring are NOT codec data — keep their f16/e4m3 price
                per_token += (
                    2  # K and V
                    * spec.head_dim
                    * bb
                    // 128
                    * div_even(spec.num_kv_heads, config.tp_info.size, allow_replicate=True)
                    * spec.num_layers
                )
                index_bytes = qsa_index_bytes(config)
                per_token += spec.index_head_dim * spec.num_index_layers * index_bytes // spec.index_ratio
                row = spec.index_head_dim * spec.num_index_layers
                ring = cls.ring_capacity_for(spec.index_ratio, getattr(config, "decode_rows_per_req", 1) - 1)
                fixed += num_req_slots * row * (ring * _INDEX_DTYPE_BYTES + index_bytes)
                if config.model_config.model_is_mrope:
                    per_token += _ROPE_POS_BYTES
            else:
                per_token += spec_kv_bytes_per_token(spec, config, getattr(config, "kv_format", NONE))
        return per_token * config.page_size, fixed, config.page_size, 0

    def unit_bytes(self) -> tuple[int, int]:
        from .turbo_pool import CODEC_SPECS

        bb = CODEC_SPECS[self._codec][1]
        tokens = int(self._k_packed.shape[1])
        kv = (self._k_packed.numel() + self._v_packed.numel()) // max(tokens, 1)
        slab = (
            self._num_index_layers
            * self._cmp_scratch_base
            * self._index_head_dim
            * self._cmp_k_buffer.element_size()
        ) // max(tokens, 1)
        return kv + slab + (_ROPE_POS_BYTES if self._mrope else 0), 0

    def materialize(
        self,
        layer_id: int,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Paged materialize: TurboKVCache's assumes page ids == token rows (page_size=1
        fused decode); here a page id ``p`` covers slab rows ``[p*page_size, (p+1)*page_size)``.
        Compact-dequant those rows in flat order and return the dense views shaped for the
        FA/FI backends: ``(bs, width * page_size, kv_heads, head_dim)``."""
        from freetoken.kernel import turbo_kv

        dense = self._dense(layer_id)
        flat = page_table.reshape(-1).clamp_(min=0)
        rows = int(flat.numel()) * self._page_size
        heads = self._k_packed.shape[2]
        k_m = self._scratch(rows, heads)
        v_m = self._scratch_v(rows, heads)
        if rows:
            locs = (flat[:, None] * self._page_size + torch.arange(self._page_size, device=self.device, dtype=flat.dtype).to(torch.int32)).reshape(-1)
            turbo_kv.turbo_dequantize(self._codec, self._k_packed[dense], k_m, locs, is_v=False)
            turbo_kv.turbo_dequantize(self._codec, self._v_packed[dense], v_m, locs, is_v=True)
        local_kv_heads = heads // self._groups
        return (
            k_m.view(page_table.shape[0], -1, local_kv_heads, self._head_dim),
            v_m.view(page_table.shape[0], -1, local_kv_heads, self._head_dim),
        )

    def gather_chunk_rows(self, width: int) -> int:
        """Rows a single gather+attend call may process: bounds the gather scratch
        (rows * width rotation-group rows) to ~2 GiB so a long prefill — where every
        row gathers the full top-k — cannot OOM the card."""
        heads = self._k_packed.shape[2]
        per_row_bytes = width * heads * 128 * self._input_dtype.itemsize * 2  # K + V
        return max(1, min(self._num_pages * self._page_size, (2 << 30) // max(per_row_bytes, 1)))

    def gather_rows(
        self, layer_id: int, indices: torch.Tensor, width: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize each row's selected tokens into positional gather scratch.

        ``indices`` is the selection ``[rows, width]`` int32 logical positions (duplicates
        allowed); returns dense ``(k, v)`` ``[rows, width, kv_heads, head_dim]`` views of the
        persistent scratch, i.e. the fake ``PAGE_SIZE=1`` paged cache the gather-mode
        attend kernel reads. Padded columns (``indices == -1``) decode row 0 — masked out
        downstream by the kernel's validity flag.
        """
        from freetoken.kernel import turbo_kv

        dense = self._dense(layer_id)
        safe = torch.where(indices < 0, torch.zeros_like(indices), indices)
        n = int(safe.numel())
        rows = int(indices.shape[0])
        heads = self._k_packed.shape[2]  # local kv_heads * rotation groups
        # Dedicated gather scratch: rows * width can exceed the full page width
        # at long prefill, so TurboKVCache's full-width materializer scratch
        # does not bound it. Lazy realloc is safe: decode captures a fixed
        # (bs, width) plan; prefill runs eager.
        if not hasattr(self, "_g_scratch") or self._g_scratch.shape[0] < n:
            self._g_scratch = torch.empty(
                (n, heads, 128), dtype=self._input_dtype, device=self._device
            )
            self._gv_scratch = torch.empty_like(self._g_scratch)
        k_m = self._g_scratch[:n]
        v_m = self._gv_scratch[:n]
        if n:
            # compact dequant: dst row i decodes slab row safe.flat[i] — exactly
            # the positional gather layout the attend kernel reads. dst rows are
            # 128-element rotation groups (the slab's row geometry).
            turbo_kv.turbo_dequantize(
                self._codec,
                self._k_packed[dense],
                k_m,
                safe.reshape(-1),
                is_v=False,
            )
            turbo_kv.turbo_dequantize(
                self._codec,
                self._v_packed[dense],
                v_m,
                safe.reshape(-1),
                is_v=True,
            )
        # The packed slab is (tokens, local_kv_heads * groups, bb) with each head's
        # rotation groups contiguous: dequant rows reshape to (rows, width,
        # local_kv_heads, head_dim) — the fake PAGE_SIZE=1 paged cache the gather-mode
        # attend kernel reads.
        local_kv_heads = heads // self._groups
        return (
            k_m.view(rows, width, local_kv_heads, self._head_dim),
            v_m.view(rows, width, local_kv_heads, self._head_dim),
        )

    @property
    def codec(self) -> str:
        return self._codec


def qsa_index_bytes(config) -> int:
    """Bytes per element of the compressed index-key slab."""
    return 1 if getattr(config, "indexer_kv_dtype", "auto") == "fp8" else _INDEX_DTYPE_BYTES


__all__ = ["QSAKVCache", "TurboQSAPool", "qsa_index_bytes"]
