"""Mendset two-plane control plane.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import timedelta
from typing import Any, Dict, Optional

DEFAULT_PORT = int(os.environ.get("GHOSTSERVE_CP_PORT", "29800"))
BEAT_SECONDS = 0.5


def connect_store(host: str, port: int, is_master: bool, timeout: float = 30.0,
                  connect_retries: int = 60):
    """Open a TCPStore. Non-master retries until the coordinator is up."""
    import torch.distributed as dist

    last_err: Optional[Exception] = None
    attempts = 1 if is_master else connect_retries
    for _ in range(attempts):
        try:
            return dist.TCPStore(
                host, int(port), is_master=is_master,
                wait_for_workers=False, timeout=timedelta(seconds=timeout),
            )
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(0.5)
    raise RuntimeError(f"TCPStore connect failed (is_master={is_master}): {last_err}")


def _has(store, key: str) -> bool:
    # get() blocks on a missing key; check() is the non-blocking existence test.
    return store.check([key])


class Heartbeat:
    """Per-process control-plane heartbeat publisher (CPU/TCP only).

    Publishes ``meta:{cp_rank}`` once (atomic JSON) and a monotonic
    ``hb:{cp_rank}`` counter every ``beat`` seconds on a daemon thread. Robust
    to NCCL being revoked/aborted (independent of the device transport).
    """

    def __init__(self, host: str, port: int, cp_rank: int, meta: Dict[str, Any],
                 beat: float = BEAT_SECONDS):
        if os.environ.get("MENDSET_DEVICE_HEALTH") == "1" and "local_gpu" in meta:
            from ghostserve.device_health import canonical_uuid
            import torch
            meta = dict(meta)
            try:
                meta["gpu_uuid"] = canonical_uuid(torch.cuda.get_device_properties(meta["local_gpu"]).uuid)
            except (RuntimeError, ValueError, AttributeError):
                meta["gpu_uuid"] = None
        self.cp_rank = int(cp_rank)
        self.beat = beat
        self.store = connect_store(host, port, is_master=False)
        self.store.set(f"meta:{self.cp_rank}", json.dumps(meta))
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True,
                                   name=f"gs-heartbeat-{self.cp_rank}")
        self._t.start()

    def _loop(self) -> None:
        cnt = 0
        while not self._stop.is_set():
            # real-fault: test-only beat suppression (the
            # false-positive guard pauses the publisher just UNDER the
            # detector's debounce). 0 = no pause.
            if time.time() < getattr(self, "_pause_until", 0.0):
                self._stop.wait(0.05)
                continue
            try:
                self.store.set(f"hb:{self.cp_rank}", str(cnt))
                cnt += 1
            except Exception:  # noqa: BLE001
                return
            self._stop.wait(self.beat)

    def pause(self, ms: int) -> None:
        """Suppress beats for `ms` milliseconds (test-only; the counter
        stalls but the thread stays alive)."""
        self._pause_until = time.time() + ms / 1000.0

    def update_meta(self, patch: Dict[str, Any]) -> None:
        """merge `patch` into this member's meta and atomically republish
        `meta:{cp_rank}` (the coordinator re-reads metas every poll). Used by
        parked spares to flip parked_ready/weights_resident/tier/park_ts after
        warmup + eviction complete."""
        try:
            cur = json.loads(self.store.get(f"meta:{self.cp_rank}").decode())
        except Exception:  # noqa: BLE001
            cur = {}
        cur.update(patch)
        self.store.set(f"meta:{self.cp_rank}", json.dumps(cur))

    def stop(self) -> None:
        self._stop.set()

    # --- generic point-to-point directive channel (reform / recover / etc.) ---
    def publish(self, key: str, obj: Any) -> None:
        """Publish an atomic JSON value to the control plane (e.g. the reform
        directive: uid + missing_rank + appended spare slot + generation)."""
        self.store.set(key, json.dumps(obj))

    def get_json(self, key: str) -> Optional[Dict[str, Any]]:
        """Non-blocking read of a JSON value, or None if absent (check first)."""
        if not self.store.check([key]):
            return None
        try:
            return json.loads(self.store.get(key).decode())
        except Exception:  # noqa: BLE001
            return None

    # --- bulk blob channel ---
    def publish_blob(self, key: str, blob: bytes) -> None:
        """Publish raw bytes (e.g. the dead rank's serialized parity/reference)."""
        self.store.set(key, blob)

    def get_blob(self, key: str, timeout: float = 90.0) -> Optional[bytes]:
        """Block up to `timeout` for a blob key, then return its bytes (or None)."""
        t0 = time.time()
        while not self.store.check([key]):
            if time.time() - t0 > timeout:
                return None
            time.sleep(0.05)
        return self.store.get(key)


class Coordinator:
    """Hosts the TCPStore master; reads heartbeats + metas; world map + assertions."""

    def __init__(self, host: str, port: int, world: int):
        self.host, self.port, self.world = host, int(port), int(world)
        self.store = connect_store(host, port, is_master=True)

    def _get(self, key: str) -> Optional[str]:
        return self.store.get(key).decode() if _has(self.store, key) else None

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        members: Dict[str, Dict[str, Any]] = {}
        for r in range(self.world):
            mb = self._get(f"meta:{r}")
            if mb is None:
                continue
            m = json.loads(mb)
            hb = self._get(f"hb:{r}")
            m["last_beat"] = int(hb) if hb is not None else None
            members[str(r)] = m
        return members

    def wait_all(self, timeout: float = 900.0) -> Dict[str, Dict[str, Any]]:
        t0 = time.time()
        while True:
            members = self.snapshot()
            ready = len(members) == self.world and all(
                m.get("last_beat") is not None for m in members.values()
            )
            if ready or time.time() - t0 > timeout:
                return members
            time.sleep(0.5)

    @staticmethod
    def format_world_map(members: Dict[str, Dict[str, Any]]) -> str:
        lines = ["  cp gpu  role   tp shadow  pid       weight_hash   beat"]
        for k in sorted(members, key=lambda x: int(x)):
            m = members[k]
            lines.append(
                f"  {k:>2} {str(m.get('phys_gpu')):>3}  {str(m.get('role')):>6} "
                f"{str(m.get('tp_rank')):>2} {str(m.get('shadow_rank')):>6}  "
                f"{str(m.get('pid')):>8}  {str(m.get('weight_hash'))[:12]:>12}  "
                f"{m.get('last_beat')}"
            )
        return "\n".join(lines)

    def write_world_map(self, path: str, timeout: float = 900.0,
                        skip_if_partial: bool = False,
                        dead: Optional[set] = None) -> Dict[str, Any]:
        members = self.wait_all(timeout=timeout)
        if dead:
            for k, m in members.items():
                if int(k) in dead:
                    m["dead"] = True
        out = {
            "coordinator": {"host": self.host, "port": self.port},
            "world": self.world,
            "generated_at": time.time(),  # freshness stamp (harness rejects stale maps)
            "members": members,
        }
        # On refresh, never clobber a complete map with a partial snapshot - a
        # momentarily-slow heartbeat could otherwise drop a member.
        if skip_if_partial and len(members) < self.world:
            return out
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, path)
        return out


def _smoke():
    """CPU-only smoke: 4 fake publishers + a coordinator, no GPU, no NCCL."""
    import multiprocessing as mp

    host, port, world = "127.0.0.1", 29899, 4

    def pub(rank):
        meta = {
            "cp_rank": rank, "phys_gpu": rank,
            "role": "active" if rank < 2 else "spare",
            "tp_rank": rank % 2,
            "shadow_rank": (rank % 2) if rank >= 2 else None,
            "pid": os.getpid(), "hostname": "smoke",
            "weight_hash": f"hash{rank % 2}",  # shard0/shard1 signatures
            "kv_geometry": {"layer_num": 32, "head_num": 4, "head_dim": 128,
                            "v_head_dim": 128, "dtype": "torch.bfloat16"},
        }
        hb = Heartbeat(host, port, rank, meta, beat=0.2)
        time.sleep(4)
        hb.stop()

    coord = Coordinator(host, port, world)
    procs = [mp.Process(target=pub, args=(r,)) for r in range(world)]
    for p in procs:
        p.start()
    out = coord.write_world_map("logs/smoke_world_map.json", timeout=20)
    print(Coordinator.format_world_map(out["members"]))
    members = out["members"]
    ok = (
        len(members) == world
        and members["2"]["weight_hash"] == members["0"]["weight_hash"]  # shadow0 == rank0
        and members["3"]["weight_hash"] == members["1"]["weight_hash"]  # shadow1 == rank1
        and members["2"]["weight_hash"] != members["3"]["weight_hash"]  # shards differ
    )
    for p in procs:
        p.join(timeout=8)
    print(f"\nCONTROL_PLANE SMOKE: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _smoke() else 1)
