"""Private, per-device owner for immutable committed CUDA snapshots.

The caller publishes immutable versions; a worker receives a CUDA IPC mapping.
Only a matching device, logical rank, launch and commit may reattach. The
second slot keeps the prior version while the next commit is in flight.
"""
import os
from multiprocessing.connection import Client, Listener
from pathlib import Path
import stat
import subprocess
import sys
import time
import uuid

from ghostserve.device_health import canonical_uuid


def location(directory, rank):
    directory = Path(directory)
    info = directory.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise PermissionError("owner sockets need a private, user-owned directory")
    return str(directory / f"rank-{rank}.sock")


def ensure_owner(directory, rank, device, launch):
    import fcntl

    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = location(directory, rank)
    with (directory / f"rank-{rank}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.exists(path):
            with (directory / f"rank-{rank}.log").open("ab") as log:
                proc = subprocess.Popen([sys.executable, "-m", "ghostserve.rank_memory",
                                         str(directory), str(rank), str(device), launch],
                                        start_new_session=True, stdout=log, stderr=log)
            until = time.monotonic() + 30
            while not os.path.exists(path):
                if proc.poll() is not None or time.monotonic() >= until:
                    raise TimeoutError("rank owner failed to start")
                time.sleep(0.05)
    return path


def exchange(path, message, timeout=5):
    with Client(path, family="AF_UNIX") as conn:
        conn.send(message)
        if not conn.poll(timeout):
            raise TimeoutError("rank memory owner did not reply")
        response = conn.recv()
    if "error" in response:
        raise ValueError(response["error"])
    return response


def serve(directory, rank, device, launch):
    import torch
    from torch.multiprocessing.reductions import reduce_tensor
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    identity = dict(launch=launch, rank=rank, gpu=canonical_uuid(props.uuid),
                    owner=uuid.uuid4().hex)
    banks = {}
    creating = {}
    slots = {}
    last_commit = -1
    pending = None
    path = location(directory, rank)
    with Listener(path, family="AF_UNIX") as listener:
        while True:
            with listener.accept() as conn:
                try:
                    msg = conn.recv()
                    op = msg["op"]
                    if op == "info":
                        conn.send(identity)
                        continue
                    if msg["identity"] != identity:
                        raise ValueError("owner identity changed")
                    if op == "shutdown":
                        conn.send({"ok": True})
                        return
                    if op == "bank_status":
                        conn.send({name: value[0] for name, value in banks.items()})
                        continue
                    if op in ("lookup_bank", "create_bank", "commit_bank"):
                        name = msg["bank"]
                        if name not in ("inputs", "weights", "pages"):
                            raise ValueError("unknown IPC bank")
                        if op == "commit_bank":
                            token, schema, buffers = creating[name]
                            if token != msg["token"]:
                                raise ValueError("obsolete IPC transaction")
                            banks[name] = creating.pop(name)
                            conn.send({"ok": True})
                            continue
                        if op == "create_bank":
                            if name in banks:
                                raise ValueError("IPC bank already sealed")
                            creating.pop(name, None)
                            buffers = [torch.empty(n, dtype=torch.uint8, device=device)
                                       for n in msg["sizes"]]
                            creating[name] = (uuid.uuid4().hex, msg["schema"], buffers)
                            token, schema, buffers = creating[name]
                        elif name in banks:
                            token, schema, buffers = banks[name]
                        else:
                            conn.send({"missing": True})
                            continue
                        if schema != msg["schema"]:
                            raise ValueError("IPC bank layout or configuration changed")
                        conn.send({"token": token, "handles": [reduce_tensor(t) for t in buffers]})
                        continue
                    epoch = msg["epoch"]
                    if type(epoch) is not int or epoch < 0:
                        raise ValueError("invalid epoch")
                    if op == "begin":
                        if epoch <= last_commit or (pending is not None and epoch <= pending[0]):
                            raise ValueError("out-of-order or overlapping snapshot")
                        shapes = msg["shapes"]
                        buffers = [torch.empty(shape, dtype=torch.uint8, device=device)
                                   for shape in shapes]
                        pending = (epoch, msg["transaction"], buffers)
                    elif op == "seal":
                        if pending is None or pending[:2] != (epoch, msg["transaction"]):
                            raise ValueError("no matching pending snapshot")
                        slots[epoch] = pending[2]
                        last_commit, pending = epoch, None
                        for old in sorted(slots)[:-2]:
                            del slots[old]
                        conn.send({"ok": True})
                        continue
                    elif op == "read":
                        buffers = slots[epoch]
                    else:
                        raise ValueError("unknown operation")
                    conn.send({"handles": [reduce_tensor(t) for t in buffers]})
                except (KeyError, TypeError, RuntimeError, ValueError) as exc:
                    try:
                        conn.send({"error": str(exc)})
                    except (BrokenPipeError, EOFError):
                        pass
                except (BrokenPipeError, ConnectionResetError, EOFError):
                    continue


def mapped(path, identity, epoch, op, **fields):
    payload = exchange(path, dict(op=op, identity=identity, epoch=epoch, **fields))
    return rebuild_handles(identity, payload["handles"])


def rebuild_handles(identity, handles):
    import torch
    from torch.multiprocessing.reductions import rebuild_cuda_tensor
    ordinal = next((i for i in range(torch.cuda.device_count())
                    if canonical_uuid(torch.cuda.get_device_properties(i).uuid) == identity["gpu"]), None)
    if ordinal is None:
        raise ValueError("owner GPU is not visible to this worker")
    buffers = []
    for rebuild, args in handles:
        if rebuild is not rebuild_cuda_tensor:
            raise ValueError("expected a CUDA IPC handle")
        # CUDA IPC encodes the producer's device ordinal. Slurm can assign
        # a different ordinal to the same UUID in a replacement process.
        args = list(args)
        args[6] = ordinal
        buffers.append(rebuild(*args))
    return buffers


def publish(path, identity, epoch, tensors):
    import torch
    views = [t.detach().contiguous().view(torch.uint8) for t in tensors]
    transaction = uuid.uuid4().hex
    buffers = mapped(path, identity, epoch, "begin", transaction=transaction,
                     shapes=[tuple(t.shape) for t in views])
    for dst, src in zip(buffers, views, strict=True):
        dst.copy_(src)
    torch.cuda.synchronize()
    exchange(path, dict(op="seal", identity=identity, epoch=epoch, transaction=transaction))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("rank", type=int)
    p.add_argument("device", type=int)
    p.add_argument("launch")
    args = p.parse_args()
    serve(args.directory, args.rank, args.device, args.launch)
