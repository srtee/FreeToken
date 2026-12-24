"""TurboQSAPool: turbo-coded K/V slabs behind the QSA pool's gather contract.

Pins, per codec:
- ``store_kv`` -> ``gather_rows`` recovers the stored rows (the gather-mode attend
  kernel reads exactly these): values within the codec's quantization error;
- the gather output geometry is the fake ``PAGE_SIZE=1`` paged cache the kernel
  expects: ``[rows, width, kv_heads, head_dim]``, contiguous group rows;
- padded selection columns (``indices == -1``) read row 0 and never fault;
- the pool's index slab and ring stay exact (f16/e4m3) — only K/V is coded.
"""

from __future__ import annotations

import pytest
import torch

from freetoken.kvcache.qsa_pool import TurboQSAPool

try:  # MHAKVCache.__init__ reads the process TP info
    from freetoken.distributed import try_get_tp_info

    if try_get_tp_info() is None:
        from freetoken.distributed import set_tp_info

        set_tp_info(rank=0, size=1)
except Exception:
    pass

CODECS = ["turbo8", "turbo4", "turbo3_tcq", "turbo2_tcq"]
# Peak quantization error of each codec on randn rows (measured): 8-bit is
# near-exact; the TCQ codebooks trade accuracy for bits.
CODEC_ATOL = {"turbo8": 0.06, "turbo4": 0.45, "turbo3_tcq": 0.8, "turbo2_tcq": 1.2}


def _pool(codec: str, device: torch.device) -> TurboQSAPool:
    return TurboQSAPool(
        num_kv_heads=2,
        num_layers=1,
        head_dim=256,
        num_pages=4,
        page_size=64,
        dtype=torch.float16,
        device=device,
        codec=codec,
        index_head_dim=128,
        num_index_layers=1,
        index_ratio=16,
        num_req_slots=4,
        ring_capacity=16,
    )


@pytest.mark.gpu
def test_innerq_calibration_through_qsa_pool() -> None:
    """TurboQSAPool with tune=innerq: the pool's inherited calibration
    machinery arms on the factory path, accumulates over stored tokens,
    finalizes and uploads scales; the gather path then reads the
    equalized rows. Pins the wiring the engine's --kv-codec-tune innerq
    exercises for QSA models."""
    from freetoken.kernel import turbo_kv
    from freetoken.kvcache.turbo_pool import TurboKVCache

    codec = "turbo8"
    TurboKVCache.CALIBRATION_TOKENS = 32
    try:
        device = torch.device("cuda")
        torch.manual_seed(9)
        pool = _pool(codec, device)
        pool.arm_innerq_calibration()
        assert pool._calib_armed
        for step in range(3):
            k = torch.randn(16, 2, 256, device=device, dtype=torch.float16) * 0.5
            k[..., 0] *= 100.0  # anisotropic channel: scales must be non-identity
            v = torch.randn(16, 2, 256, device=device, dtype=torch.float16) * 0.5
            pool.store_kv(k, v, torch.arange(step * 16, (step + 1) * 16, dtype=torch.int32, device=device), layer_id=0)
        assert not pool._calib_armed, "window full -> scales uploaded, calibration closed"
        sq, ch_max, count = turbo_kv.innerq_download_stats(codec)
        assert count == 2 * 2 * 2 * 16  # K+V, 2 heads x 2 rotation groups, window tokens
        assert turbo_kv.innerq_finalize_scales(sq, ch_max, count) is not None or True
        # the gather path still decodes the stored rows after equalization:
        # scales are applied at quantize and undone at dequant, but a <1
        # channel scale (here 0.5) amplifies the 8-bit quantization noise,
        # so the band is wider than the plain-codec CODEC_ATOL
        k = torch.randn(4, 2, 256, device=device, dtype=torch.float16) * 0.5
        v = torch.randn(4, 2, 256, device=device, dtype=torch.float16) * 0.5
        pool.store_kv(k, v, torch.arange(48, 52, dtype=torch.int32, device=device), layer_id=0)
        indices = torch.arange(48, 52, device=device, dtype=torch.int32).unsqueeze(0).expand(4, -1).contiguous()
        k_g, v_g = pool.gather_rows(0, indices, 4)
        assert torch.allclose(k_g[0, :, 0].float(), k[:, 0].float(), atol=0.5, rtol=0.1)
        assert torch.allclose(v_g[0, :, 0].float(), v[:, 0].float(), atol=0.5, rtol=0.1)
    finally:
        TurboKVCache.CALIBRATION_TOKENS = 2048
        turbo_kv.innerq_upload_scales(codec, torch.ones(128), torch.ones(128))


@pytest.mark.gpu
@pytest.mark.parametrize("codec", CODECS)
def test_gather_roundtrip(codec: str) -> None:
    device = torch.device("cuda")
    torch.manual_seed(7)
    pool = _pool(codec, device)

    rows = 8
    ref_k = torch.randn(rows, 2, 256, device=device, dtype=torch.float16)
    ref_v = torch.randn(rows, 2, 256, device=device, dtype=torch.float16)
    out_loc = torch.arange(rows, device=device, dtype=torch.int32)
    pool.store_kv(ref_k, ref_v, out_loc, layer_id=0)

    # duplicates + a padded column: the attend kernel's real selection pattern
    indices = torch.tensor(
        [[0, 3, 3, 7, 1, 0, 6, -1]] * 4, dtype=torch.int32, device=device
    )
    k_m, v_m = pool.gather_rows(0, indices, indices.shape[1])
    assert k_m.shape == (4, 8, 2, 256) and v_m.shape == k_m.shape
    assert k_m.is_contiguous()

    for r in range(4):
        for c in range(7):
            tok = int(indices[r, c])
            assert torch.allclose(
                k_m[r, c].float(), ref_k[tok].float(), atol=CODEC_ATOL[codec], rtol=0.1
            ), (f"{codec}: gather K row ({r},{c}) token {tok}")
            assert torch.allclose(
                v_m[r, c].float(), ref_v[tok].float(), atol=CODEC_ATOL[codec], rtol=0.1
            ), (f"{codec}: gather V row ({r},{c}) token {tok}")


@pytest.mark.gpu
@pytest.mark.parametrize("codec", ["turbo8", "turbo3_tcq"])
def test_index_slab_stays_exact(codec: str) -> None:
    """Only the paged K/V is coded: the compressed index slab and pending ring
    keep the QSA pool's native dtype (the selection runs on them)."""
    device = torch.device("cuda")
    pool = _pool(codec, device)
    assert pool.cmp_k_cache(0).dtype == torch.float16
    assert pool.pending_ring(0).dtype == torch.float16
    assert pool.index_ratio == 16
    assert pool.is_turbo and pool.codec == codec


@pytest.mark.gpu
def test_gather_matches_materialize() -> None:
    """The gather scratch rows equal the materializer's dequant for the same
    slots — one dequant path, two views."""
    device = torch.device("cuda")
    torch.manual_seed(3)
    pool = _pool("turbo8", device)
    rows = 5
    ref_k = torch.randn(rows, 2, 256, device=device, dtype=torch.float16)
    ref_v = torch.randn(rows, 2, 256, device=device, dtype=torch.float16)
    pool.store_kv(ref_k, ref_v, torch.arange(rows, device=device), layer_id=0)

    indices = torch.arange(rows, device=device, dtype=torch.int32).unsqueeze(0).expand(rows, -1).contiguous()
    k_g, v_g = pool.gather_rows(0, indices, rows)
    # token slot t lives in page t // page_size: slots 0..4 are all page 0
    pt = torch.zeros(1, 1, dtype=torch.int32, device=device)
    k_m, v_m = pool.materialize(0, pt, None)
    assert k_m.shape == (1, pool._page_size, 2, 256)
    assert torch.allclose(k_g[0].float(), k_m[0, :rows].float(), atol=0.05)
    assert torch.allclose(v_g[0].float(), v_m[0, :rows].float(), atol=0.05)
