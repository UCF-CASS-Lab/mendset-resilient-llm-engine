import pytest
from mendset.checkpoint import commit, put, record, restore


def seed(root):
    for rank in range(4):
        put(root / f"rank-{rank}.bin", bytes([rank]) * 205)
        record(root / f"rank-{rank}.json", [["layer", "bf16", [205]]])
    return commit(root, list(range(4)), [1, 2, 3])


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_missing_rank(tmp_path, rank):
    manifest = seed(tmp_path)
    (tmp_path / f"rank-{rank}.bin").unlink()
    assert restore(tmp_path, manifest, rank) == bytes([rank]) * 205


@pytest.mark.parametrize("file", ["parity.bin", "rank-1.bin"])
def test_wrong_shard_rejected(tmp_path, file):
    manifest = seed(tmp_path)
    put(tmp_path / file, b"X" * 205)
    with pytest.raises(ValueError, match="digest mismatch"):
        restore(tmp_path, manifest, 2)


@pytest.mark.parametrize("missing", [1, 2, 3])
def test_dp_parity_with_unequal_lengths(tmp_path, missing):
    from mendset.checkpoint import local_manifest

    shares = [bytes([rank + 1]) * size for rank, size in enumerate([1, 13, 5, 8])]
    for rank, share in enumerate(shares):
        put(tmp_path / f"rank-{rank}.bin", share)
        record(tmp_path / f"rank-{rank}.json", [["layer", len(share)]])
    prompts = [[r] * (r + 2) for r in range(4)]
    manifest = commit(
        tmp_path, list(range(4)), prompts, [len(row) - 1 for row in prompts]
    )
    (tmp_path / f"rank-{missing}.bin").unlink()
    assert restore(tmp_path, manifest, missing) == shares[missing]
    frame = local_manifest(manifest, missing)
    assert frame["tokens"] == prompts[missing] and frame["layout"] == [
        ["layer", len(shares[missing])]
    ]


def test_rebuild_unequal_shards_across_chunk_boundary(tmp_path):
    raw = [b"a" * ((1 << 20) + 1), b"x" * 4, b"k" * ((1 << 20) + 5)]
    for rank, shard in enumerate(raw):
        put(tmp_path / f"rank-{rank}.bin", shard)
        record(tmp_path / f"rank-{rank}.json", [[len(shard)]])
    manifest = commit(tmp_path, [0, 1, 2], [[1], [2], [3]], [1, 1, 1])
    (tmp_path / "rank-1.bin").unlink()
    assert restore(tmp_path, manifest, 1) == raw[1]
