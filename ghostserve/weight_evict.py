"""park-time weight eviction to pinned host RAM + on-claim restore.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

MIN_EVICT_BYTES = 1 << 20  # leave small buffers (rotary inv_freq, norms' eps...) resident

# ---------------------------------------------------------------------------
# full-content per-storage digest.
# ADDITIVE and default-OFF: evict_model_weights(full_digest=True)
# opts in; every legacy caller passes nothing and
# gets byte-identical behavior (tile tokens only).
#
# Definition (design-verbatim): interpret the raw storage as little-endian u64
# words w_0..w_{n-1} (zero-padded tail); digest = sum(w_i * r^(i+1)) mod p
# with p = 2^61 - 1 (Mersenne) and r drawn PER LAUNCH from /dev/urandom
# (uniform in [2, p-2]) at park time, recorded in the EvictState alongside
# the digests. Evaluated GPU-side in chunks with precomputed powers of r
# (torch int64 ops only; the power/scratch tensors are allocated once per
# capture/verify call, no per-chunk allocs beyond views). The 61-bit digest
# is bound host-side to (name, shape, dtype, nbytes) via sha256 (metadata
# binding, not a collision-bound claim). Threat model: a corruption fault
# detector (P(collision) <= n_words/(p-3) for any fixed delta independent of
# r), NOT a MAC.
# ---------------------------------------------------------------------------

P_MERSENNE_61 = (1 << 61) - 1
_M31 = (1 << 31) - 1
_M30 = (1 << 30) - 1
DIGEST_CHUNK_WORDS = 1 << 22  # 4M u64 words = 32 MB of weight bytes per chunk


def draw_digest_r() -> int:
    """r for the polynomial fold: /dev/urandom, uniform in [2, p-2]
    (rejection sampling over u64 draws; a fixed public r would admit
    constructible collisions)."""
    span = P_MERSENNE_61 - 3  # |[2, p-2]|
    lim = (1 << 64) - ((1 << 64) % span)
    while True:
        v = int.from_bytes(os.urandom(8), "little")
        if v < lim:
            return 2 + (v % span)


def _reduce_p61(t: torch.Tensor) -> torch.Tensor:
    """Reduce values in [0, 3p) to [0, p) with two conditional subtractions."""
    t = torch.where(t >= P_MERSENNE_61, t - P_MERSENNE_61, t)
    return torch.where(t >= P_MERSENNE_61, t - P_MERSENNE_61, t)


def _mod_p61_u64(w: torch.Tensor) -> torch.Tensor:
    """int64 tensor of raw u64 bit patterns -> values in [0, p)."""
    lo = w & P_MERSENNE_61
    hi = (w >> 61) & 0x7
    return _reduce_p61(lo + hi)


def _modmul_p61(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise (a*b) mod p for a, b in [0, p); int64-safe limb split
    (31/30-bit limbs; every intermediate < 2^63)."""
    a1, a0 = a >> 31, a & _M31
    b1, b0 = b >> 31, b & _M31
    # a*b = a1*b1*2^62 + (a1*b0 + a0*b1)*2^31 + a0*b0;  2^61 == 1 (mod p)
    hh = a1 * b1  # < 2^60 < p
    t_hh = _reduce_p61(hh * 2)  # *2^62 == *2
    mid = a1 * b0 + a0 * b1  # < 2^62
    mid = _reduce_p61((mid & P_MERSENNE_61) + ((mid >> 61) & 0x1))
    m1, m0 = mid >> 30, mid & _M30
    # mid*2^31 = m1*2^61 + m0*2^31 == m1 + m0*2^31
    t_mid = _reduce_p61(m1 + (m0 << 31))
    low = a0 * b0  # < 2^62
    t_low = _reduce_p61((low & P_MERSENNE_61) + ((low >> 61) & 0x1))
    return _reduce_p61(t_hh + t_mid + t_low)


def _powers_of_r(r: int, n: int, device) -> torch.Tensor:
    """[r^1, r^2, ..., r^n] mod p as int64 on `device` (log-doubling build)."""
    pw = torch.empty(n, dtype=torch.int64, device=device)
    pw[0] = r
    m = 1
    while m < n:
        k = min(m, n - m)
        rm = torch.full((1,), pow(r, m, P_MERSENNE_61), dtype=torch.int64,
                        device=device)
        pw[m:m + k] = _modmul_p61(pw[:k], rm)
        m += k
    return pw


def poly_storage_digest(storage, nbytes: int, r: int,
                        chunk_words: int = DIGEST_CHUNK_WORDS,
                        pw: Optional[torch.Tensor] = None) -> int:
    """Position-weighted polynomial fold over the storage's little-endian u64
    words (zero-padded tail), chunked so the working set stays bounded. `pw`
    (powers of r, length >= min(chunk_words, n_words)) may be passed in to
    reuse across storages -- built once per call otherwise."""
    u8 = _u8_view(storage)
    n8 = nbytes // 8
    if pw is None and n8:
        pw = _powers_of_r(r, min(chunk_words, n8), u8.device)
    total = 0
    for c0 in range(0, n8, chunk_words):
        c1 = min(c0 + chunk_words, n8)
        w = u8[c0 * 8: c1 * 8].view(torch.int64)
        t = _modmul_p61(_mod_p61_u64(w), pw[: c1 - c0])
        # Overflow-safe reduction: split each term into 31/30-bit halves and
        # sum the halves separately (chunk_words <= 2^22 keeps both < 2^53).
        s1 = int((t >> 31).sum().item())
        s0 = int((t & _M31).sum().item())
        csum = ((s1 % P_MERSENNE_61) * (1 << 31) + s0) % P_MERSENNE_61
        total = (total + csum * pow(r, c0, P_MERSENNE_61)) % P_MERSENNE_61
    tail = nbytes - n8 * 8
    if tail:
        tb = bytes(u8[n8 * 8: nbytes].cpu().numpy().tobytes())
        w = int.from_bytes(tb + b"\x00" * (8 - tail), "little")
        total = (total + (w % P_MERSENNE_61)
                 * pow(r, n8 + 1, P_MERSENNE_61)) % P_MERSENNE_61
    return total


def bind_digest(meta: str, nbytes: int, poly: int) -> str:
    """Fold the 61-bit poly digest with (name, shape, dtype, nbytes) metadata
    under sha256 host-side (metadata binding)."""
    return hashlib.sha256(
        f"{meta}|nbytes={nbytes}|poly={poly:016x}".encode()).hexdigest()


def storage_meta_map(model: torch.nn.Module) -> Dict[int, str]:
    """data_ptr -> deterministic '(name:shape:dtype);...' string over every
    tensor viewing that storage (params + buffers)."""
    import itertools

    by_ptr: Dict[int, List[str]] = {}
    for name, t in itertools.chain(model.named_parameters(),
                                   model.named_buffers()):
        if not t.is_cuda:
            continue
        key = t.untyped_storage().data_ptr()
        by_ptr.setdefault(key, []).append(
            f"{name}:{tuple(t.shape)}:{t.dtype}")
    return {k: ";".join(sorted(v)) for k, v in by_ptr.items()}


def capture_full_digests(state: "EvictState",
                         metas: Optional[List[str]] = None,
                         r: Optional[int] = None,
                         chunk_words: int = DIGEST_CHUNK_WORDS) -> None:
    """Compute + record the full-content digest of EVERY entry in
    ``state.entries`` (device-resident storages -- call BEFORE resize_(0)).
    ``metas[i]`` is the identity string bound into entry i's digest
    (positional placeholder when absent)."""
    state.digest_r = int(r) if r is not None else draw_digest_r()
    state.digest_meta = list(metas) if metas is not None else [
        f"storage{i}" for i in range(len(state.entries))]
    if len(state.digest_meta) != len(state.entries):
        raise ValueError(
            f"capture_full_digests: {len(state.digest_meta)} metas for "
            f"{len(state.entries)} entries")
    pw = None
    if state.entries:
        max_words = max(nb // 8 for _s, nb, _p in state.entries)
        if max_words:
            dev = state.entries[0][0].device
            pw = _powers_of_r(state.digest_r, min(chunk_words, max_words), dev)
    state.full_digests = [
        bind_digest(meta, nb,
                    poly_storage_digest(st, nb, state.digest_r,
                                        chunk_words=chunk_words, pw=pw))
        for (st, nb, _pin), meta in zip(state.entries, state.digest_meta)
    ]


def verify_full_digests(state: "EvictState",
                        chunk_words: int = DIGEST_CHUNK_WORDS
                        ) -> Tuple[bool, int, Optional[str]]:
    """Recompute + compare the digest of ALL storages (ALL
    storages re-verified before the first served token). Returns
    (ok, n_checked, first_bad_meta). Fail-closed on evicted state or missing
    capture."""
    if not state.full_digests:
        return (False, 0, "no full digests captured")
    if state.evicted:
        return (False, 0, "storages evicted (verify after restore)")
    if len(state.full_digests) != len(state.entries):
        return (False, 0, "digest/entry count mismatch")
    pw = None
    if state.entries:
        max_words = max(nb // 8 for _s, nb, _p in state.entries)
        if max_words:
            dev = state.entries[0][0].device
            pw = _powers_of_r(state.digest_r, min(chunk_words, max_words), dev)
    n = 0
    for (st, nb, _pin), meta, want in zip(
            state.entries, state.digest_meta, state.full_digests):
        got = bind_digest(
            meta, nb, poly_storage_digest(st, nb, state.digest_r,
                                          chunk_words=chunk_words, pw=pw))
        if got != want:
            return (False, n, meta)
        n += 1
    return (True, n, None)


def _u8_view(storage) -> torch.Tensor:
    """A uint8 tensor viewing the whole untyped storage."""
    t = torch.empty(0, dtype=torch.uint8, device=storage.device)
    t.set_(storage)
    return t


@dataclass
class EvictState:
    """Pinned host mirrors of the evicted storages, restore bookkeeping."""

    entries: List[Tuple[Any, int, torch.Tensor]] = field(default_factory=list)
    total_bytes: int = 0
    tile_shas: List[int] = field(default_factory=list)  # content check tokens
    evicted: bool = False
    stats: Dict[str, Any] = field(default_factory=dict)
    # full-content digest record (empty unless evict_model_weights ran
    # with full_digest=True; legacy callers see the old dataclass shape plus
    # these inert defaults).
    digest_r: Optional[int] = None
    full_digests: List[str] = field(default_factory=list)
    digest_meta: List[str] = field(default_factory=list)


def _unique_cuda_storages(model: torch.nn.Module, min_bytes: int = MIN_EVICT_BYTES):
    """Yield each large CUDA storage exactly once (params sharing a storage dedup)."""
    seen = set()
    import itertools

    for _, t in itertools.chain(model.named_parameters(), model.named_buffers()):
        if not t.is_cuda:
            continue
        st = t.untyped_storage()
        nb = st.nbytes()
        if nb < min_bytes:
            continue
        key = st.data_ptr()
        if key in seen:
            continue
        seen.add(key)
        yield st, nb


def _tile_token(storage, nbytes: int) -> int:
    """Cheap content token: sum of the first 4 KB viewed as int64 (device-side)."""
    n = min(nbytes, 4096) // 8
    v = _u8_view(storage)[: n * 8].view(torch.int64)
    return int(v.sum().item())


def evict_model_weights(model: torch.nn.Module,
                        min_bytes: int = MIN_EVICT_BYTES,
                        full_digest: bool = False) -> EvictState:
    """Copy every large CUDA storage to a pinned host mirror, then free the VRAM
    (resize_(0) + empty_cache). Returns the state needed to restore, with the
    verifier numbers in ``state.stats``.

    ``full_digest=True`` (default OFF = legacy byte-identical): before
    freeing, record the per-storage full-content polynomial digest (per-launch
    random r, sha256-bound to name/shape/dtype/nbytes) so restore can verify
    ALL storages, not just the first-4KiB/first-8 tile tokens."""
    st8 = EvictState()
    dev = None
    t0 = time.time()
    torch.cuda.synchronize()
    a0 = torch.cuda.memory_allocated()
    f0, _ = torch.cuda.mem_get_info()
    for storage, nb in _unique_cuda_storages(model, min_bytes):
        dev = storage.device
        pinned = torch.empty(nb, dtype=torch.uint8, pin_memory=True)
        pinned.copy_(_u8_view(storage), non_blocking=True)
        st8.entries.append((storage, nb, pinned))
        st8.total_bytes += nb
    torch.cuda.synchronize()
    st8.tile_shas = [_tile_token(s, nb) for s, nb, _ in st8.entries[:8]]
    digest_ms = None
    if full_digest:
        # Device-side capture while the weights are still resident. Metadata
        # binding comes from the live module graph (params + buffers viewing
        # each storage).
        t_dg = time.time()
        meta_map = storage_meta_map(model)
        metas = [meta_map.get(st.data_ptr(), f"storage{i}")
                 for i, (st, _nb, _p) in enumerate(st8.entries)]
        capture_full_digests(st8, metas=metas)
        digest_ms = round((time.time() - t_dg) * 1e3, 1)
    for storage, _, _ in st8.entries:
        storage.resize_(0)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    a1 = torch.cuda.memory_allocated()
    f1, _ = torch.cuda.mem_get_info()
    st8.evicted = True
    st8.stats = {
        "n_storages": len(st8.entries),
        "bytes": st8.total_bytes,
        "evict_ms": round((time.time() - t0) * 1e3, 1),
        "alloc_before_mb": round(a0 / 1e6, 1),
        "alloc_after_mb": round(a1 / 1e6, 1),
        "alloc_drop_bytes": a0 - a1,
        "nvml_free_before_mb": round(f0 / 1e6, 1),
        "nvml_free_after_mb": round(f1 / 1e6, 1),
        "nvml_freed_bytes": f1 - f0,
        "device": str(dev),
    }
    if full_digest:
        st8.stats["digest_ms"] = digest_ms
        st8.stats["n_digests"] = len(st8.full_digests)
    return st8


def eviction_verified(state: EvictState) -> bool:
    """The design's fail-closed gate: allocated-bytes drop >= 0.95x expected AND
    driver-level free gained >= 0.9x expected. False => never publish parked_ready."""
    s = state.stats
    exp = state.total_bytes
    if exp == 0:
        return False
    return (s.get("alloc_drop_bytes", 0) >= 0.95 * exp
            and s.get("nvml_freed_bytes", 0) >= 0.9 * exp)


def restore_model_weights(state: EvictState,
                          stream: Optional[torch.cuda.Stream] = None,
                          blocking: bool = True) -> Dict[str, Any]:
    """Restore all evicted storages from their pinned mirrors on ``stream``
    (a fresh side stream when None). With ``blocking=False`` the copies are
    only ENQUEUED: the returned dict carries ``event`` (CUDA event recorded
    after the last copy) and the caller must wait on it before any forward —
    this is what lets the H2D overlap ncclCommGrow + recover_all."""
    if not state.evicted:
        return {"already_resident": True}
    s = stream or torch.cuda.Stream()
    t0 = time.time()
    for storage, nb, _ in state.entries:
        storage.resize_(nb)
    t_alloc = time.time()
    ev = torch.cuda.Event(enable_timing=True)
    ev_start = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(s):
        ev_start.record(s)
        for storage, nb, pinned in state.entries:
            _u8_view(storage).copy_(pinned, non_blocking=True)
        ev.record(s)
    t_enq = time.time()
    out = {
        "bytes": state.total_bytes,
        "weight_alloc_ms": round((t_alloc - t0) * 1e3, 1),
        "weight_enqueue_ms": round((t_enq - t_alloc) * 1e3, 1),
        "event": ev,
        "event_start": ev_start,
        "stream": s,
    }
    if blocking:
        ev.synchronize()
        out["weight_dma_ms"] = round((time.time() - t_enq) * 1e3, 1)
        out["weight_total_ms"] = round((time.time() - t0) * 1e3, 1)
        state.evicted = False
        _apply_content_check(state, out)
    return out


def _apply_content_check(state: EvictState, out: Dict[str, Any]) -> None:
    """Shared content gate: legacy tile tokens as the fast pre-check, then
    (only when captured) the full-content digest over ALL storages
    before ``content_ok`` is granted. With no full
    digests captured (every legacy caller) this is byte-for-byte the old
    tile-token check."""
    tiles_ok = (
        [_tile_token(st, nb) for st, nb, _ in state.entries[:8]]
        == state.tile_shas
    )
    if not state.full_digests:
        out["content_ok"] = tiles_ok
        return
    if not tiles_ok:
        # Fast pre-check already failed; the full scan cannot rescue it.
        out["content_ok"] = False
        out["full_digest_ok"] = False
        out["full_digest_checked"] = 0
        out["full_digest_first_bad"] = "tile pre-check failed"
        return
    t0 = time.time()
    fd_ok, n, bad = verify_full_digests(state)
    out["full_digest_ok"] = fd_ok
    out["full_digest_checked"] = n
    out["full_digest_first_bad"] = bad
    out["full_digest_verify_ms"] = round((time.time() - t0) * 1e3, 1)
    out["content_ok"] = tiles_ok and fd_ok


def finish_restore(state: EvictState, out: Dict[str, Any]) -> Dict[str, Any]:
    """Complete a non-blocking restore: wait the event, verify content tokens."""
    if out.get("already_resident") or "event" not in out:
        # a restore that was a no-op (weights were
        # already resident) has no event to wait on.
        out.setdefault("content_ok", True)
        return out
    t0 = time.time()
    out["event"].synchronize()
    out["weight_wait_ms"] = round((time.time() - t0) * 1e3, 1)
    try:
        # the true DMA duration on the ASYNC path (event pair).
        out["weight_dma_ms"] = round(
            out["event_start"].elapsed_time(out["event"]), 1)
    except Exception:  # noqa: BLE001
        pass
    state.evicted = False
    _apply_content_check(state, out)
    return out
