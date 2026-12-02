"""fast process-death detection — pure logic."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, Optional, Tuple

REPORT_STATES = ("gone", "zombie", "reused")
DEFAULT_POLL_S = 0.05
DEFAULT_CMD_TAG = "vllm"


def short_host(h: Optional[str]) -> str:
    """FQDN-safe hostname compare key."""
    return (h or "").split(".", 1)[0]


def parse_proc_stat(text: str) -> Tuple[str, int]:
    """(state, starttime) from /proc/<pid>/stat, comm-safe (rsplit past the
    last ')'; comm may contain spaces/parens). starttime is field 22."""
    rest = text[text.rindex(")") + 2:].split()
    return rest[0], int(rest[19])


def read_pid_stat(pid: int, proc_root: str = "/proc"):
    """('gone', None) if the pid vanished; (state, starttime) if readable;
    None on a transient/unknown read error (skip this poll, no evidence)."""
    try:
        with open(f"{proc_root}/{pid}/stat") as f:
            return parse_proc_stat(f.read())
    except FileNotFoundError:
        return ("gone", None)
    except ProcessLookupError:
        return ("gone", None)
    except Exception:  # noqa: BLE001
        return None


def all_tasks_zombie(pid: int, proc_root: str = "/proc") -> bool:
    tdir = f"{proc_root}/{pid}/task"
    try:
        tids = os.listdir(tdir)
    except FileNotFoundError:
        return True
    except Exception:  # noqa: BLE001
        return False
    for t in tids:
        try:
            with open(f"{tdir}/{t}/stat") as f:
                st, _ = parse_proc_stat(f.read())
        except FileNotFoundError:
            continue
        except Exception:  # noqa: BLE001
            return False
        if st != "Z":
            return False
    return True


def read_cmdline(pid: int, proc_root: str = "/proc") -> Optional[str]:
    try:
        with open(f"{proc_root}/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return None


def select_local_members(metas: Dict[int, dict], local_host: str) -> Dict[int, dict]:
    """cp_rank -> meta for members whose meta hostname short-matches ours."""
    lh = short_host(local_host)
    return {r: m for r, m in metas.items()
            if short_host(m.get("hostname")) == lh}


def attest_member(meta: dict, proc_root: str = "/proc",
                  require_tag: str = DEFAULT_CMD_TAG) -> Tuple[bool, str]:
    pid = meta.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return False, "no-pid"
    st = read_pid_stat(pid, proc_root)
    if st is None:
        return False, "stat-unreadable"
    state, starttime = st
    if state == "gone" or starttime is None:
        return False, "not-alive-at-registration"
    m_start = meta.get("starttime")
    if m_start is None:
        return False, "meta-missing-starttime"
    if int(m_start) != int(starttime):
        return False, f"starttime-mismatch meta={m_start} proc={starttime}"
    if require_tag:
        cmd = read_cmdline(pid, proc_root) or ""
        if require_tag not in cmd:
            return False, f"cmdline-tag-missing ({cmd[:60]!r})"
    return True, "ok"


def classify(pid: int, reg_starttime: int,
             proc_root: str = "/proc") -> Tuple[str, dict]:
    """Per-poll classification of an ATTESTED (seen-alive) member.
    -> ('alive'|'dead_gone'|'dead_zombie'|'dead_reused'|'unknown', evidence)."""
    st = read_pid_stat(pid, proc_root)
    if st is None:
        return "unknown", {}
    state, starttime = st
    if state == "gone":
        return "dead_gone", {"observed_state": "gone"}
    if int(starttime) != int(reg_starttime):
        # A recycled pid number proves the ORIGINAL process exited.
        return "dead_reused", {"observed_state": "reused",
                               "new_starttime": int(starttime)}
    if state == "Z":
        if all_tasks_zombie(pid, proc_root):
            return "dead_zombie", {"observed_state": "zombie"}
        return "alive", {"leader_z_tasks_live": True}
    return "alive", {}


def build_death_report(launch_id: str, cp_rank: int, meta: dict,
                       evidence: dict, watcher_host: str, watcher_pid: int,
                       t_registered: float) -> dict:
    return {
        "launch_id": str(launch_id),
        "cp_rank": int(cp_rank),
        "pid": int(meta["pid"]),
        "starttime": int(meta["starttime"]),
        "observed_state": evidence.get("observed_state"),
        "evidence": evidence,
        "watcher_host": watcher_host,
        "watcher_pid": int(watcher_pid),
        "t_registered_wall": t_registered,
        "t_death_wall": time.time(),
    }


def validate_death_report(report: Any, fresh_meta: Optional[dict],
                          launch_id: str) -> Tuple[bool, str]:
    """Coordinator-side PURE gates (the loop adds: FAST_DEATH env, detector
    armed, cp not in dead_already, and beat-corroboration). Fail-closed:
    any defect -> (False, reason) -> debounce fallback, NEVER a park."""
    if not isinstance(report, dict):
        return False, "not-dict"
    for k in ("launch_id", "cp_rank", "pid", "starttime",
              "observed_state", "watcher_host"):
        if k not in report:
            return False, f"missing-{k}"
    if str(report["launch_id"]) != str(launch_id):
        return False, "launch-id-mismatch"
    if report["observed_state"] not in REPORT_STATES:
        return False, "bad-observed-state"
    if not isinstance(fresh_meta, dict):
        return False, "no-fresh-meta"
    try:
        if int(report["pid"]) != int(fresh_meta.get("pid", -1)):
            return False, "pid-mismatch-vs-fresh-meta"
        ms = fresh_meta.get("starttime")
        if ms is None or int(report["starttime"]) != int(ms):
            return False, "starttime-mismatch-vs-fresh-meta"
    except (TypeError, ValueError):
        return False, "non-numeric-identity"
    if short_host(str(report["watcher_host"])) != \
            short_host(fresh_meta.get("hostname")):
        return False, "host-mismatch"
    return True, "ok"


class WatcherLoop:
    """Per-node watcher: enumerate -> attest -> poll -> report (once per
    member). Store, proc filesystem, and clock are injectable for tests."""

    def __init__(self, store, local_host: str, launch_id: str, world: int,
                 proc_root: str = "/proc", poll_s: float = DEFAULT_POLL_S,
                 require_tag: str = DEFAULT_CMD_TAG,
                 rescan_s: float = 2.0,
                 log: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.monotonic):
        self.store = store
        self.local_host = local_host
        self.launch_id = str(launch_id)
        self.world = int(world)
        self.proc_root = proc_root
        self.poll_s = poll_s
        self.require_tag = require_tag
        self.rescan_s = rescan_s
        self.log = log
        self.clock = clock
        self.armed: Dict[int, dict] = {}      # cp -> {meta, t_registered}
        self.refused: Dict[int, str] = {}
        self.reported: set = set()
        self._last_scan = 0.0

    # -- store helpers (check before get) --------------------------------
    def _get_json(self, key: str) -> Optional[dict]:
        try:
            if not self.store.check([key]):
                return None
            return json.loads(self.store.get(key).decode())
        except Exception:  # noqa: BLE001
            return None

    def scan_and_attest(self) -> None:
        metas = {}
        for r in range(self.world):
            if r in self.armed or r in self.refused:
                continue
            m = self._get_json(f"meta:{r}")
            if m is not None:
                metas[r] = m
        for r, m in select_local_members(metas, self.local_host).items():
            ok, reason = attest_member(m, self.proc_root, self.require_tag)
            if ok:
                self.armed[r] = {"meta": m, "t_registered": time.time()}
                self.log(f"[fast_death] armed cp={r} pid={m['pid']} "
                         f"starttime={m['starttime']}")
            else:
                self.refused[r] = reason
                self.log(f"[fast_death] REFUSED cp={r}: {reason} "
                         f"(member falls back to debounce)")
        self.publish_armed()

    def publish_armed(self) -> None:
        try:
            self.store.set(
                f"fastdeath_armed:{short_host(self.local_host)}",
                json.dumps({"launch_id": self.launch_id,
                            "n_watched": len(self.armed),
                            "cp_ranks": sorted(self.armed),
                            "refused": self.refused,
                            "watcher_pid": os.getpid()}))
        except Exception as e:  # noqa: BLE001
            self.log(f"[fast_death] armed-key publish failed: {e}")

    def poll_once(self) -> None:
        for r, rec in list(self.armed.items()):
            if r in self.reported:
                continue
            meta = rec["meta"]
            verdict, evidence = classify(meta["pid"], meta["starttime"],
                                         self.proc_root)
            if verdict.startswith("dead_"):
                report = build_death_report(
                    self.launch_id, r, meta, evidence,
                    short_host(self.local_host), os.getpid(),
                    rec["t_registered"])
                try:
                    self.store.set(f"death_report:{r}", json.dumps(report))
                    self.reported.add(r)
                    self.log(f"[fast_death] DEATH REPORT cp={r} "
                             f"pid={meta['pid']} {verdict} {evidence}")
                except Exception as e:  # noqa: BLE001
                    self.log(f"[fast_death] report publish failed cp={r}: "
                             f"{e} (will retry next poll)")

    def run_forever(self) -> None:
        while True:
            now = self.clock()
            if now - self._last_scan >= self.rescan_s and \
                    len(self.armed) + len(self.refused) < self.world:
                self._last_scan = now
                self.scan_and_attest()
            self.poll_once()
            time.sleep(self.poll_s)
