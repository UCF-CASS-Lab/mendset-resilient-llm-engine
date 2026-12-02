"""Commit byte-identical, rank-local KV records with one XOR erasure share."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


def put(path, data):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}")
    with tmp.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def record(path, value):
    put(path, json.dumps(value, separators=(",", ":")).encode())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fold_files(paths, output, size):
    """Hash every input and emit one parity/recovery chunk at a time."""
    sums = [hashlib.sha256() for _ in paths]
    result_hash = hashlib.sha256()
    with ExitStack() as stack:
        files = [stack.enter_context(path.open("rb")) for path in paths]
        for start in range(0, size, 1 << 20):
            count = min(1 << 20, size - start)
            merged = 0
            for stream, checksum in zip(files, sums, strict=True):
                chunk = stream.read(count)
                checksum.update(chunk)
                merged ^= int.from_bytes(chunk, "little")
            part = merged.to_bytes(count, "little")
            output.write(part)
            result_hash.update(part)
        if any(stream.read(1) for stream in files):
            raise ValueError("KV shard exceeds declared geometry")
    return [h.hexdigest() for h in sums], result_hash.hexdigest()


def commit(path, identities, tokens, computed=None):
    paths = [path / f"rank-{r}.bin" for r in range(len(identities))]
    layouts = [
        json.loads((path / f"rank-{r}.json").read_text()) for r in range(len(paths))
    ]
    per_rank = isinstance(computed, list)
    sizes = [p.stat().st_size for p in paths]
    if not per_rank and (
        any(item != layouts[0] for item in layouts) or len(set(sizes)) != 1
    ):
        raise ValueError("rank KV layouts differ")
    tmp = path / f".parity-{uuid4().hex}"
    try:
        with tmp.open("xb") as out:
            hashes, parity_hash = fold_files(paths, out, max(sizes))
            out.flush()
            os.fsync(out.fileno())
        tmp.replace(path / "parity.bin")
    finally:
        tmp.unlink(missing_ok=True)
    manifest = dict(
        tokens=list(tokens),
        computed=len(tokens) - 1 if computed is None else computed,
        ranks=identities,
        layout=layouts[0],
        layouts=layouts if per_rank else None,
        sizes=sizes,
        hashes=hashes,
        parity=parity_hash,
    )
    record(path / "commit.json", manifest)
    return manifest


def restore(path, manifest, rank):
    from io import BytesIO

    hashes = manifest["hashes"]
    others = [r for r in range(len(hashes)) if r != rank]
    files = [path / "parity.bin"] + [path / f"rank-{r}.bin" for r in others]
    size = files[0].stat().st_size
    sizes = manifest.get("sizes", [size] * len(hashes))
    if size != max(sizes):
        raise ValueError("KV digest mismatch for parity.bin")
    output = BytesIO()
    actual, _ = fold_files(files, output, size)
    expected = [manifest["parity"]] + [hashes[r] for r in others]
    for filename, received, committed in zip(files, actual, expected, strict=True):
        if received != committed:
            raise ValueError(f"KV digest mismatch for {filename.name}")
    output.truncate(sizes[rank])
    data = output.getvalue()
    if digest(data) != hashes[rank]:
        raise ValueError("rebuilt KV does not match the committed rank")
    return data


def rank_value(value, rank, multiple):
    return value[rank] if multiple else value


def local_manifest(manifest, rank):
    if manifest.get("layouts") is None:
        return manifest
    return dict(
        manifest,
        tokens=manifest["tokens"][rank],
        computed=manifest["computed"][rank],
        layout=manifest["layouts"][rank],
    )
