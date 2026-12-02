from types import SimpleNamespace
import pytest
import torch
from mendset import kv


def runner(blocks):
    cache = torch.randn(5, 2, 4, 6, dtype=torch.bfloat16)
    table = SimpleNamespace(
        block_size=4,
        get_cpu_tensor=lambda: torch.tensor([blocks]),
        num_blocks_per_row=[len(blocks)],
    )
    return SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["a"], block_table=[table]),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["a"])]
        ),
        compilation_config=SimpleNamespace(
            static_forward_context={"a": SimpleNamespace(kv_cache=cache)}
        ),
    )


def test_install_into_different_physical_blocks(tmp_path):
    import json

    src, dst = runner([2, 1]), runner([4, 3])
    checksum = kv.transfer(src, 7, path=tmp_path, rank=1)
    data = (tmp_path / "rank-1.bin").read_bytes()
    layout = json.loads((tmp_path / "rank-1.json").read_text())
    assert kv.transfer(dst, 7, data=data, layout=layout) == checksum
    with pytest.raises(ValueError, match="geometry"):
        kv.transfer(dst, 6, data=data, layout=layout)
