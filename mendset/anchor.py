"""Rank-local CUDA IPC allocation binding for the pinned vLLM V1 eager runner."""

import copy
from pathlib import Path

import torch

from ghostserve.device_health import canonical_uuid


def metadata_view(model, directory):
    """Give warm vLLM startup only config/tokenizer files, with no weight shard paths."""
    from shutil import copyfile

    directory.mkdir(mode=0o700, exist_ok=True)
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        source = Path(model) / name
        if source.is_file():
            copyfile(source, directory / name)
    return str(directory)


def model_tensors(model):
    tensors = {}
    for name, value in model.named_parameters(remove_duplicate=False):
        if value.numel() and not value.is_cuda:
            raise RuntimeError(f"weight {name} is not CUDA resident")
        if value.numel():
            tensors["parameter/" + name] = value
    for name, value in model.named_buffers(remove_duplicate=False):
        if value.is_cuda and value.numel():
            tensors["buffer/" + name] = value
    return tensors


def storage_layout(tensors):
    """Describe exact storage aliases, including offsets of noncontiguous views."""
    groups, views, raw = {}, [], []
    for name, tensor in sorted(tensors.items()):
        storage = tensor.untyped_storage()
        key = storage._cdata
        if key not in groups:
            groups[key] = len(raw)
            raw.append(
                torch.empty(0, device=tensor.device, dtype=torch.uint8).set_(
                    storage, 0, (storage.nbytes(),), (1,)
                )
            )
        views.append(
            (
                name,
                groups[key],
                str(tensor.dtype),
                tuple(tensor.shape),
                tuple(tensor.stride()),
                tensor.storage_offset(),
            )
        )
    if not raw:
        raise ValueError("cannot publish an empty CUDA bank")
    return views, raw


class AllocationOwner:
    def __init__(self, directory, rank, launch, config):
        from ghostserve import rank_memory

        self.socket = rank_memory.ensure_owner(
            Path(directory) / "anchor", rank, rank, launch
        )
        self.identity = rank_memory.exchange(self.socket, {"op": "info"})
        gpu = canonical_uuid(torch.cuda.get_device_properties(rank).uuid)
        if (self.identity["launch"], self.identity["rank"], self.identity["gpu"]) != (
            launch,
            rank,
            gpu,
        ):
            raise RuntimeError("allocation owner does not match this worker")
        self.directory = Path(directory)
        self.rank = rank
        self.config = config
        self.receipts = {}

    def request(self, op, bank, **fields):
        from ghostserve import rank_memory

        return rank_memory.exchange(
            self.socket,
            dict(op=op, identity=self.identity, bank=bank, **fields),
            timeout=120,
        )

    def startup_model(self, model):
        if "inputs" not in self.request("bank_status", "inputs"):
            return model
        return metadata_view(model, self.directory / f"metadata-{self.rank}")

    def map_handles(self, handles):
        from ghostserve.rank_memory import rebuild_handles

        return rebuild_handles(self.identity, handles)

    @torch.inference_mode()
    def attach(self, name, tensors, seed=None):
        views, raw = storage_layout(tensors)
        sizes = [v.numel() for v in raw]
        schema = (self.config, views, sizes)
        result = self.request("lookup_bank", name, schema=schema)
        reused = not result.get("missing", False)
        if not reused:
            if seed is not None:
                tensors = seed()
                after, raw = storage_layout(tensors)
                if after != views or [v.numel() for v in raw] != sizes:
                    raise ValueError("checkpoint loading changed tensor geometry")
            result = self.request("create_bank", name, schema=schema, sizes=sizes)
        shared = self.map_handles(result["handles"])
        if len(shared) != len(raw):
            raise ValueError("incomplete bank mapping")
        if not reused:
            for dest, source in zip(shared, raw, strict=True):
                dest.copy_(source)
            torch.cuda.synchronize()
            self.request("commit_bank", name, token=result["token"])
        if name == "inputs":
            # Quantization setup can mutate or replace the loader tensors.
            # Keep the canonical pre-conversion image immutable across incarnations.
            if reused:
                for dest, source in zip(raw, shared, strict=True):
                    dest.copy_(source)
                torch.cuda.synchronize()
        else:
            for key, group, _, shape, stride, offset in views:
                tensors[key].set_(
                    shared[group].untyped_storage(), offset, shape, stride
                )
        self.receipts[name] = dict(
            reused=reused,
            generation=result["token"],
            bytes=sum(sizes),
            storages=len(sizes),
        )


def install_loader(owner):
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    @register_model_loader("mendset_ipc")
    class ResidentLoader(DefaultModelLoader):
        def __init__(self, config):
            config = copy.copy(config)
            config.load_format = "safetensors"
            super().__init__(config)

        def load_weights(self, model, model_config):
            load = super().load_weights

            def seed():
                load(model, model_config)
                return model_tensors(model)

            owner.attach("inputs", model_tensors(model), seed=seed)

        def load_model(self, *args, **kwargs):
            model = super().load_model(*args, **kwargs)
            owner.attach("weights", model_tensors(model))
            return model


def attach_pages(owner, runner):
    # Bind after engine profiling and dummy warmup have used private scratch
    # pages. No recovery-time warmup kernel may overwrite retained live KV.
    cache = {}
    for group in runner.kv_cache_config.kv_cache_groups:
        for name in group.layer_names:
            cache[name] = runner.compilation_config.static_forward_context[
                name
            ].kv_cache
    for index, tensor in enumerate(runner.kv_caches):
        cache[f"runner/{index}"] = tensor
    owner.attach("pages", cache)
