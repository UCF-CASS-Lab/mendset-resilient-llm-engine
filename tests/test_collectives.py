from types import SimpleNamespace

import torch

from mendset.collectives import ordered_reduce_scatter


def test_ordered_scatter_handles_different_dp_token_counts(monkeypatch):
    local = torch.tensor([[3.0], [7.0], [-2.0]], dtype=torch.bfloat16)
    peer = torch.tensor([[1.0], [2.0], [5.0]], dtype=torch.bfloat16)

    def gather(out, flat, group):
        assert group == "group" and torch.equal(flat, local.flatten())
        out.copy_(torch.cat([local.flatten(), peer.flatten()]))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    comm = SimpleNamespace(world_size=2, device_group="group", rank_in_group=1)
    result = ordered_reduce_scatter(comm, local, dim=0, sizes=[1, 2])
    assert torch.equal(result, torch.tensor([[9.0], [3.0]], dtype=local.dtype))
