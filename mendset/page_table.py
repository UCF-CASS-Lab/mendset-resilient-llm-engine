"""Reclaim physical pages in vLLM allocation order on a fresh scheduler."""


def reserve_order(pool, tables):
    ids = [i for group in tables for i in group if i != 0]
    if len(set(ids)) != len(ids) or any(
        type(i) is not int or not 0 < i < len(pool.blocks) for i in ids
    ):
        raise ValueError("invalid retained physical page IDs")
    if pool.get_num_free_blocks() != len(pool.blocks) - 1:
        raise ValueError("reattachment requires a fresh idle KV pool")
    blocks = [pool.blocks[i] for i in ids]
    if any(block.ref_cnt or block.block_hash is not None for block in blocks):
        raise ValueError("retained target pages are already owned")
    for block in blocks:
        pool.free_block_queue.remove(block)
    pool.free_block_queue.prepend_n(blocks)


def verify_restart(receipt):
    before, after, reused = (
        receipt["previous"],
        receipt["replacements"],
        receipt["reused"],
    )
    if not before or not all(reused):
        raise ValueError("engine recovery used replay")
    for old, new, _ in zip(before, after, reused, strict=True):
        if (
            not new["metadata_only"]
            or (old["pid"], old["start"]) == (new["pid"], new["start"])
            or any(
                old[k] != new[k] for k in ("gpu", "rank", "host", "allocation_owner")
            )
        ):
            raise ValueError("worker or owner identity failed restart verification")
        for name in ("inputs", "weights", "pages"):
            first, second = old["banks"][name], new["banks"][name]
            if (
                not second["reused"]
                or second["bytes"] <= 0
                or any(
                    first[k] != second[k] for k in ("generation", "bytes", "storages")
                )
            ):
                raise ValueError(f"restart did not reattach the committed {name} bank")
