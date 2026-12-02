"""Own the rank subprocess on its host and keep fault detection outside CUDA."""

import json
import multiprocessing as mp
from multiprocessing.connection import Client, wait
import os
from pathlib import Path
import socket
import sys
import subprocess
import time
import traceback


def engine(pipe):
    from .worker import Worker

    worker = None
    try:
        while True:
            ident, op, args = pipe.recv()
            if op == "init":
                worker = Worker(*args)
                result = worker.identity
            else:
                result = getattr(worker, op)(*args)
            pipe.send((ident, True, result))
    except BaseException:
        pipe.send((ident, False, traceback.format_exc()))
    finally:
        pipe.close()


def device_status(identity):
    if "gpu" not in identity:
        return "unknown"
    try:
        report = subprocess.run(
            [sys.executable, "-m", "ghostserve.device_health", identity["gpu"]],
            capture_output=True,
            timeout=3,
            check=True,
            text=True,
        )
        return json.loads(report.stdout)[identity["gpu"]]
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return "unknown"


def release_owner(root, rank, directory):
    from ghostserve.rank_memory import exchange, location

    if not directory.is_dir():
        return
    sock = location(directory, rank)
    if not os.path.exists(sock):
        return
    owner = exchange(sock, {"op": "info"})
    if owner["launch"] != root.name or owner["rank"] != rank:
        raise ValueError("owner incarnation changed")
    exchange(sock, {"op": "shutdown", "identity": owner})


def agent(root, group, rank):
    config = json.loads((root / "listener.json").read_text())
    with Client(
        (config["host"], config["port"]), authkey=bytes.fromhex(config["key"])
    ) as conn:
        conn.send((group, rank, socket.gethostbyname(socket.gethostname())))
        proc = pipe = None
        identity = {}
        owners = Path(os.environ["MENDSET_OWNER_DIR"])
        monitor = os.environ.get("MENDSET_FENCE_LOST_GPU", "0") == "1"
        next_probe = time.monotonic() + 5
        try:
            while True:
                events = wait(
                    [conn] + ([pipe] if pipe else []), timeout=1 if monitor else None
                )
                if monitor and time.monotonic() >= next_probe:
                    next_probe = time.monotonic() + 5
                    if proc and identity.get("pid") == proc.pid and proc.is_alive():
                        from ghostserve.device_health import fence_lost_worker
                        from ghostserve.fast_death import attest_member

                        meta = dict(
                            pid=proc.pid, starttime=identity["start"], role="active"
                        )
                        fence_lost_worker(
                            meta,
                            device_status(identity),
                            lambda item: attest_member(item, require_tag=""),
                        )

                if conn in events:
                    ident, op, args = conn.recv()
                    if op == "probe":
                        status = device_status(identity)
                        conn.send(
                            (
                                ident,
                                True,
                                dict(
                                    identity=identity,
                                    device=status,
                                    alive=bool(proc and proc.is_alive()),
                                ),
                            )
                        )
                        continue
                    if op == "inject":
                        if not proc or not proc.is_alive() or args[0] != identity:
                            raise RuntimeError("fault target incarnation changed")
                        proc.kill()
                        proc.join()
                        release_owner(root, rank, owners / "kv")
                        release_owner(root, rank, owners / "anchor")
                        conn.send((ident, True, identity))
                        continue
                    if op in ("stop", "kill"):
                        if proc and proc.is_alive():
                            proc.kill()
                        if proc:
                            proc.join()
                        if pipe:
                            pipe.close()
                        proc = pipe = None
                        conn.send((ident, True, identity))
                        if op == "stop":
                            break
                        continue
                    if op == "init" and proc is None:
                        ctx = mp.get_context("spawn")
                        pipe, child = ctx.Pipe()
                        proc = ctx.Process(target=engine, args=(child,))
                        proc.start()
                        child.close()
                    if pipe is None:
                        conn.send((ident, False, "worker exited"))
                        continue
                    try:
                        pipe.send((ident, op, args))
                    except (OSError, EOFError):
                        conn.send((ident, False, "worker command pipe closed"))
                if pipe and pipe in events:
                    try:
                        response = pipe.recv()
                    except EOFError:
                        proc.join()
                        conn.send(
                            (
                                None,
                                False,
                                f"rank {rank} exited with {proc.exitcode}: {identity}",
                            )
                        )
                        pipe.close()
                        proc = pipe = None
                    else:
                        if (
                            response[1]
                            and isinstance(response[2], dict)
                            and "gpu" in response[2]
                        ):
                            identity = response[2]
                        conn.send(response)
        finally:
            if proc:
                proc.kill()
                proc.join()
            if pipe:
                pipe.close()
            for directory in (owners, owners / "kv", owners / "anchor"):
                try:
                    release_owner(root, rank, directory)
                except (OSError, ValueError, EOFError):
                    pass


def main():
    root, group, width = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    until = time.monotonic() + 600
    while not (root / "listener.json").exists():
        if time.monotonic() > until:
            raise TimeoutError("controller did not start")
        time.sleep(0.1)
    children = [
        mp.Process(target=agent, args=(root, group, rank)) for rank in range(width)
    ]
    for child in children:
        child.start()
    for child in children:
        child.join()
    if any(p.exitcode for p in children):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
