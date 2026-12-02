import os
from pathlib import Path
import socket
import uuid

from .checkpoint import local_manifest, restore
from ghostserve import rank_memory
from ghostserve.device_health import canonical_uuid
from ghostserve.fast_death import read_pid_stat


class Worker:
    def __init__(self, model, width, rank, directory, host, port, context, ep):
        from .models import approved_model

        model = approved_model(model)
        # Mixed-node recovery cannot use single-host symmetric-memory rendezvous.
        os.environ.update(
            VLLM_ALLREDUCE_USE_SYMM_MEM="0",
            VLLM_ALLREDUCE_USE_FLASHINFER="0",
            VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="0",
            VLLM_USE_V2_MODEL_RUNNER="0",
        )
        import torch
        from vllm import EngineArgs, LLMEngine

        os.environ.update(
            RANK=str(rank),
            LOCAL_RANK=str(rank),
            WORLD_SIZE=str(width),
            MASTER_ADDR=host,
            MASTER_PORT=str(port),
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
        )
        parallel_mode = os.environ.get("MENDSET_PARALLEL", "tp")
        if parallel_mode not in ("dp", "tp"):
            raise ValueError("MENDSET_PARALLEL must be dp or tp")
        self.data_parallel = parallel_mode == "dp"
        cache_options = dict(
            num_gpu_blocks_override=max(513, (context + 15) // 16 + 8),
            block_size=16,
            disable_hybrid_kv_cache_manager=True,
        )
        self.graphs = os.environ.get("MENDSET_CUDA_GRAPHS") == "1"
        if self.graphs:
            cache_options["compilation_config"] = dict(
                mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1]
            )
        self.keep_prefix = os.environ.get("MENDSET_KEEP_PREFIX") == "1"
        self.invalidate_prefix = False
        self.cached_tokens = 0
        self.rank = rank
        self.root = Path(directory)
        self.owner = None
        startup_model = model
        mode = os.environ.get("MENDSET_RESTART", "auto")
        if mode not in ("auto", "anchor", "legacy"):
            raise ValueError("MENDSET_RESTART must be auto, anchor or legacy")
        compatible = not (
            self.graphs
            or self.keep_prefix
            or os.environ.get("MENDSET_SPARE_TIER") == "parked"
        )
        if mode == "anchor" and not compatible:
            raise ValueError(
                "anchor mode requires eager execution, hot/cold spares and prefix caching off"
            )
        if mode == "anchor" or (mode == "auto" and compatible):
            from .anchor import AllocationOwner, install_loader

            self.owner = AllocationOwner(
                os.environ["MENDSET_OWNER_DIR"],
                rank,
                self.root.name,
                (model, width, parallel_mode, ep, context),
            )
            startup_model = self.owner.startup_model(model)
            install_loader(self.owner)
            cache_options["load_format"] = "mendset_ipc"
            # vLLM checks free VRAM before loading. Budget for a second
            # process already owning the rank's weights and cache.
            cache_options["gpu_memory_utilization"] = float(
                os.environ.get("MENDSET_WORKER_MEMORY_FRACTION", "0.5")
            )
        self.engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=startup_model,
                tensor_parallel_size=1 if self.data_parallel else width,
                data_parallel_size=width if self.data_parallel else 1,
                enable_expert_parallel=ep,
                distributed_executor_backend="external_launcher",
                enforce_eager=not self.graphs,
                disable_custom_all_reduce=True,
                enable_prefix_caching=self.keep_prefix,
                async_scheduling=False,
                max_num_seqs=1,
                max_model_len=context,
                max_num_batched_tokens=min(
                    context, int(os.environ.get("MENDSET_PREFILL_CHUNK", "2048"))
                ),
                **cache_options,
                distributed_timeout_seconds=90,
                disable_log_stats=True,
            )
        )
        self.runner = self.engine.model_executor.driver_worker.model_runner
        from .collectives import bind

        self.ep = ep
        bind(ep)
        self.rank = rank
        self.root = Path(directory)
        gpu = canonical_uuid(torch.cuda.get_device_properties(rank).uuid)
        self.identity = dict(
            host=socket.gethostname(),
            dp=self.data_parallel,
            pid=os.getpid(),
            rank=rank,
            start=read_pid_stat(os.getpid())[1],
            gpu=gpu,
        )
        if self.owner:
            from .anchor import attach_pages

            attach_pages(self.owner, self.runner)
            self.identity.update(
                allocation_owner=self.owner.identity["owner"],
                banks=self.owner.receipts,
                metadata_only=startup_model != model,
            )
        elif self.engine.vllm_config.model_config.hf_config.model_type == "gpt_oss":
            self.bind_weight()
        if self.graphs:
            self.clear_graphs()
            self.capture_graphs()

    def attest(self):
        state = read_pid_stat(os.getpid())
        if os.getpid() != self.identity["pid"] or state[1] != self.identity["start"]:
            raise RuntimeError("worker identity changed")
        return self.identity

    def bind_weight(self):
        import torch

        weight = self.runner.get_model().model.norm.weight
        # Owners are node local, scoped to this service instance.
        local = os.environ["MENDSET_OWNER_DIR"]
        launch = self.root.name
        path = rank_memory.ensure_owner(local, self.rank, self.rank, launch)
        owner = rank_memory.exchange(path, {"op": "info"})
        if (owner["gpu"], owner["launch"], owner["rank"]) != (
            self.identity["gpu"],
            launch,
            self.rank,
        ):
            raise RuntimeError("GPU owner identity mismatch")
        try:
            (shared,) = rank_memory.mapped(path, owner, 0, "read")
        except ValueError as exc:
            if str(exc) != "0":
                raise
            rank_memory.publish(path, owner, 0, [weight])
            (shared,) = rank_memory.mapped(path, owner, 0, "read")
            reused = False
        else:
            reused = True
        shared = shared.view(weight.dtype)
        if shared.shape != weight.shape or not torch.equal(weight, shared):
            raise ValueError("retained normalization weight failed validation")
        with torch.no_grad():
            weight.set_(shared)
        self.identity.update(weight_owner=owner["owner"], reused_norm=reused)

    def begin(self, tokens, budget):
        from vllm import SamplingParams

        if self.invalidate_prefix:
            if not self.engine.reset_prefix_cache():
                raise RuntimeError(
                    "vLLM could not invalidate prefix hashes after rank replacement"
                )
            self.invalidate_prefix = False
        self.cached_tokens = 0
        self.output = []
        self.external_id = uuid.uuid4().hex
        self.internal_id = self.engine.add_request(
            self.external_id,
            {"prompt_token_ids": tokens},
            SamplingParams(
                temperature=0, max_tokens=budget, ignore_eos=True, detokenize=False
            ),
        )

    def prefill(self):
        for item in self.engine.step():
            self.cached_tokens = item.num_cached_tokens or 0
            self.output = list(item.outputs[0].token_ids)
        req = self.engine.engine_core.engine_core.scheduler.requests.get(
            self.internal_id
        )
        return self.output, req.num_computed_tokens if req else None

    def advance(self, count):
        target = len(self.output) + count
        while len(self.output) < target:
            if not self.engine.has_unfinished_requests():
                raise RuntimeError("vLLM exhausted the request before its token budget")
            for item in self.engine.step():
                self.cached_tokens = item.num_cached_tokens or 0
                self.output = list(item.outputs[0].token_ids)
        return self.output[-count:]

    def live_blocks(self, length):
        manager = self.engine.engine_core.engine_core.scheduler.kv_cache_manager
        tables = manager.get_block_ids(self.internal_id)
        # A runner's old row can still contain IDs for pages outside a sliding
        # window. Those pages no longer participate in the next attention step.
        live = []
        for table, group in zip(
            tables, manager.coordinator.single_type_managers, strict=True
        ):
            skipped = group.get_num_skipped_tokens(length) // group.block_size
            live.append(
                [0 if pos < skipped else block for pos, block in enumerate(table)]
            )
        return live

    def prefix_hit(self):
        return self.cached_tokens

    def capture(self, epoch, length):
        from .kv import transfer

        path = self.root / epoch
        checksum = transfer(
            self.runner,
            length,
            path=path,
            rank=self.rank,
            allocated=self.live_blocks(length),
        )
        import torch
        from .checkpoint import record

        if self.owner:
            manager = self.engine.engine_core.engine_core.scheduler.kv_cache_manager
            record(
                path / f"anchor-{self.rank}.json",
                dict(
                    owner=self.owner.identity,
                    pages=self.owner.receipts["pages"]["generation"],
                    blocks=manager.get_block_ids(self.internal_id),
                    length=length,
                    sha256=checksum,
                ),
            )
            return checksum
        raw = path / f"rank-{self.rank}.bin"
        if raw.stat().st_size <= int(
            os.environ.get("MENDSET_IMAGE_MAX_BYTES", 64 << 20)
        ):
            directory = Path(os.environ["MENDSET_OWNER_DIR"]) / "kv"
            try:
                sock = rank_memory.ensure_owner(
                    directory, self.rank, self.rank, self.root.name
                )
                ident = rank_memory.exchange(sock, {"op": "info"})
                if (ident["gpu"], ident["launch"], ident["rank"]) != (
                    self.identity["gpu"],
                    self.root.name,
                    self.rank,
                ):
                    raise ValueError("KV owner identity differs")
                data = torch.frombuffer(bytearray(raw.read_bytes()), dtype=torch.uint8)
                rank_memory.publish(
                    sock, ident, int(epoch), [data.to(self.runner.device)]
                )
                record(path / f"owner-{self.rank}.json", ident)
            except (OSError, EOFError, TimeoutError, ValueError, RuntimeError) as exc:
                print(
                    f"rank {self.rank}: optional IPC checkpoint unavailable: {exc}",
                    flush=True,
                )
        return checksum

    def discard_request(self):
        if self.engine.get_num_unfinished_requests():
            self.engine.abort_request([self.external_id])

    def install_request(self, manifest, remaining, data, retained=None):
        """Reserve a vLLM request's real pages and resume at the first uncomputed token."""
        from .kv import transfer

        manifest = local_manifest(manifest, self.rank)
        tokens = manifest["tokens"]
        length = manifest.get("computed", len(tokens) - 1)
        self.begin(tokens, remaining)
        scheduler = self.engine.engine_core.engine_core.scheduler
        req = scheduler.requests[self.internal_id]
        manager = scheduler.kv_cache_manager
        if retained is not None:
            from .page_table import reserve_order

            reserve_order(manager.block_pool, retained)
        blocks = manager.allocate_slots(
            req,
            num_new_tokens=0,
            num_external_computed_tokens=length,
            delay_cache_blocks=True,
        )
        if blocks is None:
            raise RuntimeError("vLLM could not reserve the restored prefix")
        actual = manager.get_block_ids(self.internal_id)
        if retained is not None and [list(row) for row in actual] != retained:
            raise ValueError(
                "scheduler did not reclaim the committed physical KV pages"
            )
        result = transfer(
            self.runner,
            length,
            data=data,
            layout=manifest["layout"],
            allocated=manager.get_block_ids(self.internal_id),
        )
        if retained is not None and result != manifest["hashes"][self.rank]:
            raise ValueError("retained live KV changed after commit")
        if scheduler.needs_kv_cache_zeroing:
            scheduler._skip_zero_block_ids.update(
                manager.get_zeroing_block_ids_in_range(self.internal_id, 0, length)
            )
        # This is the same waiting-request cursor that vLLM uses after an
        # asynchronous external KV load. Publish it only after GPU readback.
        req.num_computed_tokens = length
        return result

    def reuse(self, epoch, manifest, remaining):
        import json
        from .checkpoint import digest

        path = self.root / epoch
        directory = Path(os.environ["MENDSET_OWNER_DIR"]) / "kv"
        try:
            if self.owner:
                receipt = json.loads((path / f"anchor-{self.rank}.json").read_text())
                local = local_manifest(manifest, self.rank)
                if (
                    not all(
                        self.owner.receipts[k]["reused"]
                        for k in ("inputs", "weights", "pages")
                    )
                    or receipt["owner"] != self.owner.identity
                    or receipt["pages"] != self.owner.receipts["pages"]["generation"]
                    or receipt["length"] != local["computed"]
                    or receipt["sha256"] != manifest["hashes"][self.rank]
                ):
                    return False
                self.install_request(
                    manifest, remaining, None, retained=receipt["blocks"]
                )
                return True
            identity = json.loads((path / f"owner-{self.rank}.json").read_text())
            if (identity["gpu"], identity["rank"], identity["launch"]) != (
                self.identity["gpu"],
                self.rank,
                self.root.name,
            ):
                return False
            sock = rank_memory.location(directory, self.rank)
            (shared,) = rank_memory.mapped(sock, identity, int(epoch), "read")
            data = shared.cpu().numpy().tobytes()
            if digest(data) != manifest["hashes"][self.rank]:
                return False
            self.install_request(manifest, remaining, data)
            return True
        except (OSError, ValueError, EOFError, RuntimeError, KeyError) as exc:
            print(
                f"rank {self.rank}: replaying after IPC reuse failed: {exc}", flush=True
            )
            return False

    def idle_pool(self):
        scheduler = self.engine.engine_core.engine_core.scheduler
        pool = scheduler.kv_cache_manager.block_pool
        available = pool.get_num_free_blocks()
        pending = self.engine.get_num_unfinished_requests()
        if pending or scheduler.requests or available != pool.num_gpu_blocks - 1:
            raise RuntimeError(
                f"idle pool has {available}/{pool.num_gpu_blocks - 1} free blocks, "
                f"{pending} client requests and {len(scheduler.requests)} scheduler requests"
            )
        return available

    def export_survivor(self, epoch, length):
        from .kv import transfer

        return transfer(
            self.runner,
            length,
            path=self.root / epoch,
            rank=self.rank,
            allocated=self.live_blocks(length),
        )

    def install(self, epoch, manifest, remaining, missing=None):
        from .checkpoint import digest

        if missing is None or missing == self.rank:
            data = restore(self.root / epoch, manifest, self.rank)
        else:
            data = (self.root / epoch / f"rank-{self.rank}.bin").read_bytes()
            if digest(data) != manifest["hashes"][self.rank]:
                raise ValueError("corrupt surviving share during standby takeover")
        return self.install_request(manifest, remaining, data)

    def park(self):
        from ghostserve.weight_evict import eviction_verified, evict_model_weights

        if self.graphs:
            self.clear_graphs()
        self.parked_weights = evict_model_weights(
            self.runner.get_model(), full_digest=True
        )
        if not eviction_verified(self.parked_weights):
            raise RuntimeError(
                "standby weight eviction failed its memory accounting check"
            )
        return self.parked_weights.stats

    def unpark(self):
        from ghostserve.weight_evict import restore_model_weights

        receipt = restore_model_weights(self.parked_weights)
        if not receipt.get("full_digest_ok") or not receipt.get("content_ok"):
            raise RuntimeError("standby weight restore failed its content check")
        self.parked_weights = None
        if self.graphs:
            self.capture_graphs()
        return {
            key: receipt[key]
            for key in ("bytes", "weight_total_ms", "full_digest_checked")
        }

    def clear_graphs(self):
        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper

        CUDAGraphWrapper.clear_all_graphs()
        BreakableCUDAGraphWrapper.clear_all_graphs()

    def capture_graphs(self):
        from vllm.config import set_current_vllm_config
        import torch

        with set_current_vllm_config(self.engine.vllm_config), torch.inference_mode():
            self.runner.capture_model()

    def detach(self):
        from vllm.config import set_current_vllm_config
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )
        import torch

        if getattr(self, "detached", False):
            return
        torch.cuda.synchronize()
        with set_current_vllm_config(self.engine.vllm_config):
            if self.graphs:
                self.clear_graphs()
            destroy_model_parallel()
            destroy_distributed_environment()
        self.detached = True

    def regroup(self, host, port, epoch=None, manifest=None, missing=None):
        from vllm.config import set_current_vllm_config
        from vllm.v1.worker.gpu_worker import init_worker_distributed_environment

        self.detach()
        config = self.engine.vllm_config
        with set_current_vllm_config(config):
            os.environ.update(MASTER_ADDR=host, MASTER_PORT=str(port))
            init_worker_distributed_environment(config, self.rank, "env://", self.rank)
            if self.data_parallel:
                from vllm.distributed.parallel_state import get_dp_group

                self.engine.dp_group = get_dp_group().cpu_group
            from .collectives import bind

            bind(self.ep)
            self.detached = False
            self.invalidate_prefix = self.keep_prefix
        if self.graphs:
            from .kv import transfer
            from .checkpoint import digest

            self.capture_graphs()
            # Dummy capture may write attention buffers. Reinstall and read back
            # the committed bytes in the actual request pages before next decode.
            path = self.root / epoch
            if self.rank == missing:
                data = restore(path, manifest, missing)
            else:
                data = (path / f"rank-{self.rank}.bin").read_bytes()
            if digest(data) != manifest["hashes"][self.rank]:
                raise ValueError("cache image changed during graph recapture")
            manager = self.engine.engine_core.engine_core.scheduler.kv_cache_manager
            manifest = local_manifest(manifest, self.rank)
            transfer(
                self.runner,
                manifest["computed"],
                data=data,
                layout=manifest["layout"],
                allocated=manager.get_block_ids(self.internal_id),
            )
        return self.identity
