"""Stream across loss of the single process hosting vLLM EngineCore and its MP executor."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

from .checkpoint import record
from .models import approved_model
from .page_table import reserve_order
from ghostserve.fast_death import parse_proc_stat


def core(channel, model, warm_model, mode):
    from vllm import EngineArgs, LLMEngine
    from .worker import Worker

    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=warm_model or model,
            distributed_executor_backend="mp",
            worker_cls=("mendset.native_worker.ResidentWorker" if mode == "reuse"
                        else "mendset.native_worker.ReloadWorker"),
            tensor_parallel_size=4,
            enable_expert_parallel=True,
            enforce_eager=True,
            disable_custom_all_reduce=True,
            enable_prefix_caching=False,
            async_scheduling=False,
            max_num_seqs=1,
            max_model_len=512,
            max_num_batched_tokens=512,
            block_size=16,
            disable_hybrid_kv_cache_manager=True,
            num_gpu_blocks_override=513,
            gpu_memory_utilization=0.5,
            disable_log_stats=True,
        )
    )
    native = engine.engine_core.engine_core
    executor = native.model_executor
    scheduler = native.scheduler
    manager = scheduler.kv_cache_manager
    cursor = Worker.__new__(Worker)
    cursor.engine = engine
    cursor.invalidate_prefix = False
    channel.send(executor.collective_rpc("bind_resident_pages" if mode == "reuse" else "rank_identity"))
    while True:
        op, args = channel.recv()
        if op == "close":
            return
        if op == "begin":
            cursor.begin(*args)
        elif op == "step":
            channel.send(cursor.advance(1)[0])
            continue
        elif op == "progress":
            req = scheduler.requests[cursor.internal_id]
            channel.send((req.num_computed_tokens, cursor.cached_tokens))
            continue
        elif op == "checkpoint":
            length = scheduler.requests[cursor.internal_id].num_computed_tokens
            blocks = [list(row) for row in manager.get_block_ids(cursor.internal_id)]
            hashes = executor.collective_rpc("live_digest", args=(length, blocks))
            channel.send((length, blocks, hashes))
            continue
        elif op == "resume":
            tokens, remaining, (length, blocks, hashes) = args
            cursor.begin(tokens, remaining)
            req = scheduler.requests[cursor.internal_id]
            reserve_order(manager.block_pool, blocks)
            reserved = manager.allocate_slots(
                req,
                num_new_tokens=0,
                num_external_computed_tokens=length,
                delay_cache_blocks=True,
            )
            assert reserved is not None
            assert [
                list(row) for row in manager.get_block_ids(cursor.internal_id)
            ] == blocks
            assert (
                executor.collective_rpc("live_digest", args=(length, blocks)) == hashes
            )
            if scheduler.needs_kv_cache_zeroing:
                scheduler._skip_zero_block_ids.update(
                    manager.get_zeroing_block_ids_in_range(
                        cursor.internal_id, 0, length
                    )
                )
            req.num_computed_tokens = length
        else:
            raise ValueError(op)
        channel.send(True)


def launch(model, mode, warm=None):
    ctx = mp.get_context("spawn")
    client, child = ctx.Pipe()
    proc = ctx.Process(target=core, args=(child, model, warm, mode))
    proc.start()
    child.close()
    ranks = client.recv()
    assert sorted(r["rank"] for r in ranks) == list(range(4))
    assert all(r["parent"] == proc.pid for r in ranks)
    return proc, client, sorted(ranks, key=lambda r: r["rank"])


def rpc(client, op, *args):
    client.send((op, args))
    return client.recv()


def identity(pid):
    try:
        state, start = parse_proc_stat(Path(f"/proc/{pid}/stat").read_text())
        return None if state in ("Z", "X") else start
    except FileNotFoundError:
        return None


def main():
    from transformers import AutoTokenizer
    from .anchor import metadata_view

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("reuse", "reload"), default="reuse")
    mode = parser.parse_args().mode
    model = approved_model(os.environ["MODEL"])
    path = Path(os.environ["ROOT"]) / ("core-crash.json" if mode == "reuse" else "core-crash-reload.json")
    prompt = AutoTokenizer.from_pretrained(model, local_files_only=True).encode(
        "The capital of France is"
    )
    proc, client, old = launch(model, mode)
    rpc(client, "begin", prompt, 128)
    baseline = [rpc(client, "step") for _ in range(128)]
    rpc(client, "begin", prompt, 128)
    received = [rpc(client, "step") for _ in range(4)]
    before = time.monotonic()
    snapshot = rpc(client, "checkpoint") if mode == "reuse" else None
    pids = {r["pid"]: identity(r["pid"]) for r in old}
    assert len(pids) == 4 and all(pids.values())
    signaled = time.monotonic()
    os.kill(proc.pid, signal.SIGKILL)
    proc.join(10)
    assert proc.exitcode == -signal.SIGKILL
    client.close()
    killed = time.monotonic()
    while (
        any(identity(pid) == birth for pid, birth in pids.items())
        and time.monotonic() - killed < 60
    ):
        time.sleep(0.05)
    result = dict(
        mode=mode,
        job=os.environ["SLURM_JOB_ID"],
        core_pid=proc.pid,
        worker_pids=list(pids),
        surviving_workers=[
            pid for pid, birth in pids.items() if identity(pid) == birth
        ],
        exit_observation_s=time.monotonic() - killed,
    )
    record(path, result)
    assert not result["surviving_workers"], result
    warm = metadata_view(model, Path(os.environ["MENDSET_OWNER_DIR"]) / "metadata") if mode == "reuse" else None
    launch_start = time.monotonic()
    new, client, ranks = launch(model, mode, warm)
    ready = time.monotonic()
    assert all(a["pid"] != b["pid"] for a, b in zip(old, ranks, strict=True))
    if mode == "reuse":
        for a, b in zip(old, ranks, strict=True):
            assert a["owner"] == b["owner"]
            for bank in ("inputs", "weights", "pages"):
                assert b["banks"][bank]["reused"]
                assert a["banks"][bank]["generation"] == b["banks"][bank]["generation"]
        rpc(client, "resume", prompt + received, 124, snapshot)
        result["kv_sha256"] = snapshot[2]
    else:
        rpc(client, "begin", prompt + received, 124)
        computed, _ = rpc(client, "progress")
        assert computed == 0
    restored = time.monotonic()
    received.append(rpc(client, "step"))
    gap = time.monotonic() - before
    if mode == "reload":
        computed, cached = rpc(client, "progress")
        assert computed == len(prompt) + 4 and cached == 0, (computed, cached)
        result.update(recomputed_prefix_tokens=computed, cached_prefix_tokens=cached)
    received.extend(rpc(client, "step") for _ in range(123))
    matches = [a == b for a, b in zip(baseline, received, strict=True)]
    first_difference = next((i for i, equal in enumerate(matches) if not equal), None)
    result.update(
        replacement_core_pid=new.pid,
        replacement_worker_pids=[r["pid"] for r in ranks],
        checkpoint_to_signal_s=signaled - before,
        replacement_launch_s=ready - launch_start,
        request_setup_s=restored - ready,
        first_step_s=before + gap - restored,
        total_tokens=len(received),
        matching_tokens=sum(matches),
        matching_prefix_tokens=len(received) if first_difference is None else first_difference,
        first_difference=None if first_difference is None else dict(
            token_number=first_difference + 1,
            expected=baseline[first_difference],
            received=received[first_difference],
        ),
        reference_sha256=hashlib.sha256(json.dumps(baseline).encode()).hexdigest(),
        delivery_gap_s=gap,
        output_sha256=hashlib.sha256(json.dumps(received).encode()).hexdigest(),
    )
    if mode == "reuse":
        result["cursor_and_hash_verification_s"] = restored - ready
    record(path, result)
    print(json.dumps(result), flush=True)
    client.send(("close", ()))
    new.join(60)
    assert new.exitcode == 0
    if mode == "reuse":
        assert all(matches), result["first_difference"]


if __name__ == "__main__":
    main()
