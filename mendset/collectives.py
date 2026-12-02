"""Keep floating-point summation order stable when logical ranks move between hosts."""

from types import MethodType

import torch
from vllm.distributed.parallel_state import get_dp_group, get_ep_group, get_tp_group


def ordered_sum(comm, value):
    flat = value.contiguous().view(-1)
    gathered = torch.empty(
        comm.world_size * flat.numel(), device=value.device, dtype=value.dtype
    )
    torch.distributed.all_gather_into_tensor(gathered, flat, group=comm.device_group)
    ranks = gathered.view(comm.world_size, *value.shape)
    dtype = (
        torch.float32 if value.dtype in (torch.float16, torch.bfloat16) else value.dtype
    )
    total = ranks[0].to(dtype, copy=True)
    for shard in ranks[1:]:
        total.add_(shard)
    return total.to(value.dtype)


def ordered_reduce_scatter(comm, input_, dim=-1, sizes=None):
    # DP expert dispatch returns one shard per origin rank. NCCL's ring and
    # tree perform these additions in different orders after a host change.
    total = ordered_sum(comm, input_)
    if sizes is None:
        if total.size(dim) % comm.world_size:
            raise ValueError("uneven reduce-scatter requires explicit sizes")
        sizes = [total.size(dim) // comm.world_size] * comm.world_size
    return total.split(sizes, dim=dim)[comm.rank_in_group].contiguous()


def bind(expert_parallel):
    groups = [get_tp_group(), get_dp_group()]
    if expert_parallel:
        groups.append(get_ep_group())
    for group in groups:
        comm = group.device_communicator
        if comm is not None and comm.world_size > 1:
            comm.all_reduce = MethodType(ordered_sum, comm)
            comm.reduce_scatterv = MethodType(ordered_reduce_scatter, comm)
