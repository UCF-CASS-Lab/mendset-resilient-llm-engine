"""CPU unit tests for the full-content weight digest upgrade in
ghostserve/weight_evict.py
: the position-weighted polynomial fold over little-endian u64 words
mod p = 2^61 - 1 with a per-launch /dev/urandom r, sha256 metadata binding,
and the verify-ALL-storages gate. Pure torch CPU -- no GPU, no model, no
server (the digest math is device-agnostic; EvictState is built by hand
with CPU storages).
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ghostserve import weight_evict as we  # noqa: E402

P = we.P_MERSENNE_61


# ------------------------------------------------------------ reference

def ref_poly(data: bytes, r: int) -> int:
    """Independent pure-python reference of the design-verbatim definition:
    sum(w_i * r^(i+1)) mod p over little-endian u64 words, zero-padded tail."""
    n8 = len(data) // 8
    tot = 0
    for i in range(n8):
        w = int.from_bytes(data[i * 8:(i + 1) * 8], "little")
        tot = (tot + (w % P) * pow(r, i + 1, P)) % P
    tail = data[n8 * 8:]
    if tail:
        w = int.from_bytes(tail + b"\x00" * (8 - len(tail)), "little")
        tot = (tot + (w % P) * pow(r, n8 + 1, P)) % P
    return tot


def _storage_of(data: bytes):
    t = torch.tensor(list(data), dtype=torch.uint8)
    return t, t.untyped_storage()


def _rand_bytes(n: int, seed: int) -> bytes:
    g = torch.Generator().manual_seed(seed)
    return bytes(torch.randint(0, 256, (n,), dtype=torch.uint8,
                               generator=g).tolist())


FIXED_R = 0x123456789ABCDEF  # in [2, p-2]


# ------------------------------------------------- known-vector determinism

@pytest.mark.parametrize("n", [8, 16, 24, 4096, 4104])
def test_known_vector_matches_reference(n):
    data = _rand_bytes(n, seed=n)
    t, st = _storage_of(data)
    got = we.poly_storage_digest(st, n, FIXED_R)
    assert got == ref_poly(data, FIXED_R)


@pytest.mark.parametrize("n", [7, 9, 15, 4097])
def test_tail_bytes_zero_padded(n):
    # nbytes not a multiple of 8: the tail word is zero-padded, length is
    # carried by the sha256 binding.
    data = _rand_bytes(n, seed=1000 + n)
    t, st = _storage_of(data)
    assert we.poly_storage_digest(st, n, FIXED_R) == ref_poly(data, FIXED_R)


def test_deterministic_given_fixed_r():
    data = _rand_bytes(2048, seed=7)
    t, st = _storage_of(data)
    a = we.poly_storage_digest(st, 2048, FIXED_R)
    b = we.poly_storage_digest(st, 2048, FIXED_R)
    assert a == b


def test_chunked_evaluation_matches_single_chunk():
    # Force the multi-chunk path (chunk_words=8 u64 words) and compare with
    # one big chunk + the pure-python reference.
    data = _rand_bytes(8 * 64 + 3, seed=11)
    t, st = _storage_of(data)
    whole = we.poly_storage_digest(st, len(data), FIXED_R)
    chunked = we.poly_storage_digest(st, len(data), FIXED_R, chunk_words=8)
    assert whole == chunked == ref_poly(data, FIXED_R)


# --------------------------------------------------------- sensitivity

def test_order_sensitivity_swapped_words():
    # A plain content-sum collides under word permutation; the positional
    # fold must not (distinct positions carry distinct powers of r).
    data = bytearray(_rand_bytes(256, seed=21))
    swapped = bytearray(data)
    swapped[0:8], swapped[8:16] = data[8:16], data[0:8]
    assert bytes(swapped) != bytes(data)
    _, st_a = _storage_of(bytes(data))
    _, st_b = _storage_of(bytes(swapped))
    assert (we.poly_storage_digest(st_a, 256, FIXED_R)
            != we.poly_storage_digest(st_b, 256, FIXED_R))


def test_offset_sensitivity_shifted_words():
    # Same words shifted by one position (drop first word, append a zero
    # word) must change the digest.
    data = _rand_bytes(256, seed=22)
    shifted = data[8:] + b"\x00" * 8
    _, st_a = _storage_of(data)
    _, st_b = _storage_of(shifted)
    assert (we.poly_storage_digest(st_a, 256, FIXED_R)
            != we.poly_storage_digest(st_b, 256, FIXED_R))


def test_single_bit_flip_detected():
    data = bytearray(_rand_bytes(4096, seed=23))
    flipped = bytearray(data)
    flipped[-1] ^= 0x01
    _, st_a = _storage_of(bytes(data))
    _, st_b = _storage_of(bytes(flipped))
    assert (we.poly_storage_digest(st_a, 4096, FIXED_R)
            != we.poly_storage_digest(st_b, 4096, FIXED_R))


# ------------------------------------------------------- per-launch r

def test_draw_digest_r_range_and_variation():
    draws = [we.draw_digest_r() for _ in range(8)]
    for r in draws:
        assert 2 <= r <= P - 2
    # 8 draws from a ~2^61 space colliding into one value is impossible
    # without a broken sampler.
    assert len(set(draws)) >= 2


def test_digest_varies_with_r():
    data = _rand_bytes(512, seed=31)
    _, st = _storage_of(data)
    r2 = we.draw_digest_r()
    if r2 == FIXED_R:  # astronomically unlikely; keep the test honest
        r2 = FIXED_R + 1
    assert (we.poly_storage_digest(st, 512, FIXED_R)
            != we.poly_storage_digest(st, 512, r2))


# --------------------------------------------- modular arithmetic internals

def test_modmul_against_python_ints():
    g = torch.Generator().manual_seed(41)
    a = torch.randint(0, P, (257,), dtype=torch.int64, generator=g)
    b = torch.randint(0, P, (257,), dtype=torch.int64, generator=g)
    got = we._modmul_p61(a, b)
    for i in range(a.numel()):
        assert int(got[i]) == (int(a[i]) * int(b[i])) % P


def test_mod_p61_u64_bit_patterns():
    # Values with the sign bit set (u64 >= 2^63) reduce correctly through
    # the int64 bit-pattern path.
    vals = [0, 1, P - 1, P, P + 1, (1 << 63) - 1, 1 << 63,
            (1 << 64) - 1, (1 << 64) - 2]
    raw = torch.tensor([v - (1 << 64) if v >= (1 << 63) else v for v in vals],
                       dtype=torch.int64)
    got = we._mod_p61_u64(raw)
    for i, v in enumerate(vals):
        assert int(got[i]) == v % P


def test_powers_of_r():
    pw = we._powers_of_r(FIXED_R, 33, torch.device("cpu"))
    for k in range(33):
        assert int(pw[k]) == pow(FIXED_R, k + 1, P)


# ----------------------------------------- EvictState capture + verify gate

def _fake_state(sizes, seed=51):
    """Hand-built EvictState with CPU storages (the digest layer is
    device-agnostic; the CUDA-only walk in evict_model_weights is not under
    test here)."""
    state = we.EvictState()
    tensors = []
    for i, n in enumerate(sizes):
        data = _rand_bytes(n, seed=seed + i)
        t, st = _storage_of(data)
        tensors.append(t)  # keep alive
        state.entries.append((st, n, torch.tensor(list(data), dtype=torch.uint8)))
        state.total_bytes += n
    state.tile_shas = [we._tile_token(s, nb) for s, nb, _ in state.entries[:8]]
    return state, tensors


def test_capture_and_verify_all_storages_ok():
    state, keep = _fake_state([4096, 8192, 5000])
    we.capture_full_digests(state, metas=["a:(1,):u8", "b:(2,):u8", "c:(3,):u8"])
    assert state.digest_r is not None and len(state.full_digests) == 3
    ok, n, bad = we.verify_full_digests(state)
    assert ok and n == 3 and bad is None


def test_corrupt_last_byte_of_last_storage_caught():
    # Full-storage coverage: the corruption sits BEYOND the first 4 KiB tile
    # window (old fast pre-check passes) and in the LAST storage (beyond the
    # old first-8-storages horizon in spirit) -- only the full digest sees it.
    state, keep = _fake_state([4096, 8192, 3000000])
    we.capture_full_digests(state)
    u8 = we._u8_view(state.entries[-1][0])
    u8[-1] ^= 0x01
    tiles_still_ok = ([we._tile_token(s, nb) for s, nb, _ in state.entries[:8]]
                      == state.tile_shas)
    assert tiles_still_ok  # the inadequate legacy check misses it
    ok, n, bad = we.verify_full_digests(state)
    assert not ok
    assert n == 2  # first two storages verified before the bad one
    assert bad == state.digest_meta[-1]


def test_metadata_binding_detects_renamed_storage():
    state, keep = _fake_state([2048, 2048])
    we.capture_full_digests(state, metas=["w1:(256,8):bf16", "w2:(256,8):bf16"])
    state.digest_meta = ["w1:(256,8):bf16", "w2_RENAMED:(256,8):bf16"]
    ok, _n, bad = we.verify_full_digests(state)
    assert not ok and bad == "w2_RENAMED:(256,8):bf16"


def test_verify_fail_closed_without_capture_or_after_evict():
    state, keep = _fake_state([1024])
    ok, n, why = we.verify_full_digests(state)
    assert not ok and "no full digests" in why
    we.capture_full_digests(state)
    state.evicted = True
    ok, n, why = we.verify_full_digests(state)
    assert not ok and "evicted" in why


def test_content_check_helper_legacy_and_full_paths():
    # Legacy path: no full digests -> tile tokens alone decide (old shape).
    state, keep = _fake_state([4096, 8192])
    out = {}
    we._apply_content_check(state, out)
    assert out["content_ok"] is True and "full_digest_ok" not in out
    # Full path: captured digests gate content_ok.
    we.capture_full_digests(state)
    out = {}
    we._apply_content_check(state, out)
    assert out["content_ok"] is True and out["full_digest_ok"] is True
    assert out["full_digest_checked"] == 2
    u8 = we._u8_view(state.entries[-1][0])
    u8[4100] ^= 0xFF  # beyond the 4 KiB tile window
    out = {}
    we._apply_content_check(state, out)
    assert out["content_ok"] is False and out["full_digest_ok"] is False
