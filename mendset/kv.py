"""Copy the live positions of a single vLLM V1 request in logical token order."""

from contextlib import ExitStack
import hashlib
import os
from uuid import uuid4

import torch

from .checkpoint import digest, record


def layers(runner, length, allocated=None):
    batch = runner.input_batch
    if allocated is None and len(batch.req_ids) != 1:
        raise RuntimeError("KV checkpoint requires one running request")
    modules = runner.compilation_config.static_forward_context
    for idx, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        table = batch.block_table[idx]
        size = table.block_size
        if allocated is None:
            blocks = table.get_cpu_tensor()[0, : int(table.num_blocks_per_row[0])]
        else:
            blocks = torch.tensor(allocated[idx], dtype=torch.long)
            split = table.blocks_per_kv_block
            if split > 1:
                expanded = blocks[:, None] * split + torch.arange(split)
                expanded[blocks == 0] = 0
                blocks = expanded.flatten()
        for name in sorted(group.layer_names):
            tensor = modules[name].kv_cache
            if tensor.ndim == 4 and tensor.shape[2] == size:
                if len(blocks) * size < length:
                    raise ValueError(
                        "request block table shorter than committed prefix"
                    )
                positions = torch.arange(length, device="cpu")
                ids = blocks[positions // size].long()
                valid = ids != 0
                indices = (
                    ids[valid].to(tensor.device),
                    slice(None),
                    (positions[valid] % size).to(tensor.device),
                )
            else:
                raise ValueError(f"unsupported KV layout {name}: {tensor.shape}")
            yield name, tensor, indices, valid


def transfer(
    runner, length, *, path=None, rank=None, data=None, layout=None, allocated=None
):
    records, offset = [], 0
    checksum = hashlib.sha256()
    source = memoryview(data) if data is not None else None
    with ExitStack() as files:
        out = None
        if path is not None:
            tmp = path / f".rank-{rank}-{uuid4().hex}"
            files.callback(tmp.unlink, missing_ok=True)
            out = files.enter_context(tmp.open("xb"))
        for name, cache, indices, valid in layers(runner, length, allocated):
            value = cache[indices].contiguous()
            view = value.view(torch.uint8)
            size = view.numel()
            item = [
                name,
                str(value.dtype),
                list(value.shape),
                size,
                digest(valid.numpy().tobytes()),
            ]
            if data is not None:
                if len(records) >= len(layout) or item != layout[len(records)]:
                    raise ValueError(
                        f"KV geometry changed at {name}: expected {layout[len(records) : len(records) + 1]}, got {item}"
                    )
                if not size:
                    records.append(item)
                    continue
                src = torch.frombuffer(
                    bytearray(source[offset : offset + size]), dtype=torch.uint8
                )
                cache[indices] = (
                    src.view(value.dtype).reshape(value.shape).to(cache.device)
                )
                # Read back the destination used by the next attention step.
                view = cache[indices].contiguous().view(torch.uint8)
            raw = view.cpu().numpy().tobytes()
            if source is not None and raw != source[offset : offset + size]:
                raise ValueError(f"restored KV readback mismatch at {name}")
            checksum.update(raw)
            if out is not None:
                out.write(raw)
            records.append(item)
            offset += size
        if not records or not offset:
            raise ValueError("empty KV checkpoint")
        if source is not None and (layout != records or len(source) != offset):
            raise ValueError("restored KV readback mismatch")
        if out is not None:
            out.flush()
            os.fsync(out.fileno())
            out.close()
            tmp.replace(path / f"rank-{rank}.bin")
            record(path / f"rank-{rank}.json", records)
    return checksum.hexdigest()
