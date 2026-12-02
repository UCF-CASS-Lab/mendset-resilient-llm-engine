"""unit tests: fast-death watcher decision logic + coordinator-side
report validation (CPU-only).
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ghostserve.fast_death import (  # noqa: E402
    WatcherLoop, all_tasks_zombie, attest_member, build_death_report,
    classify, parse_proc_stat, read_pid_stat, select_local_members,
    short_host, validate_death_report,
)

STAT_FMT = "{pid} ({comm}) {state} 1 1 1 0 -1 4194304 0 0 0 0 0 0 0 0 20 0 " \
           "{nthreads} 0 {starttime} 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"


def mkproc(root, pid, state="R", starttime=12345, comm="vllm::worker_TP1",
           tasks=None, cmdline="vllm::worker_TP1"):
    d = root / str(pid)
    (d / "task").mkdir(parents=True, exist_ok=True)
    (d / "stat").write_text(STAT_FMT.format(
        pid=pid, comm=comm, state=state, nthreads=len(tasks or [state]),
        starttime=starttime))
    (d / "cmdline").write_bytes(cmdline.replace(" ", "\0").encode() + b"\0")
    for i, tstate in enumerate(tasks if tasks is not None else [state]):
        td = d / "task" / str(pid + i)
        td.mkdir(parents=True, exist_ok=True)
        (td / "stat").write_text(STAT_FMT.format(
            pid=pid + i, comm=comm, state=tstate, nthreads=1,
            starttime=starttime))
    return d


class FakeStore:
    def __init__(self):
        self.d = {}

    def set(self, k, v):
        self.d[k] = v.encode() if isinstance(v, str) else v

    def get(self, k):
        return self.d[k]

    def check(self, keys):
        return all(k in self.d for k in keys)


META = {"cp_rank": 1, "pid": 4001, "starttime": 12345, "tp_rank": 1,
        "role": "active", "hostname": "node013.hsn.example.org"}


# ----------------------------------------------------------- parsing basics

def test_parse_proc_stat_comm_with_spaces_and_parens():
    txt = "99 (weird (comm) x) Z 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 777 " \
          "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
    state, starttime = parse_proc_stat(txt)
    assert state == "Z" and starttime == 777


def test_read_pid_stat_gone(tmp_path):
    assert read_pid_stat(31337, str(tmp_path)) == ("gone", None)


def test_short_host_fqdn():
    assert short_host("node013.hsn.example.org") == "node013"
    assert short_host("node013") == "node013"
    assert short_host(None) == ""


# ------------------------------------------------------- attestation gates

def test_attest_ok(tmp_path):
    mkproc(tmp_path, 4001)
    ok, why = attest_member(META, str(tmp_path))
    assert ok, why


def test_attest_refuses_missing_meta_starttime(tmp_path):
    mkproc(tmp_path, 4001)
    m = dict(META); del m["starttime"]
    ok, why = attest_member(m, str(tmp_path))
    assert not ok and why == "meta-missing-starttime"


def test_attest_refuses_starttime_mismatch_recycled_pid(tmp_path):
    mkproc(tmp_path, 4001, starttime=99999)
    ok, why = attest_member(META, str(tmp_path))
    assert not ok and "starttime-mismatch" in why


def test_attest_refuses_wrong_cmdline(tmp_path):
    # imposter process at the meta pid with matching starttime but not sglang
    mkproc(tmp_path, 4001, cmdline="/usr/bin/rsync -a x y")
    ok, why = attest_member(META, str(tmp_path))
    assert not ok and "cmdline-tag-missing" in why


def test_attest_refuses_never_seen_alive(tmp_path):
    ok, why = attest_member(META, str(tmp_path))
    assert not ok and why == "not-alive-at-registration"


# ----------------------------------------------------- classification gates

def test_classify_alive(tmp_path):
    mkproc(tmp_path, 4001)
    assert classify(4001, 12345, str(tmp_path))[0] == "alive"


def test_classify_gone_after_seen(tmp_path):
    mkproc(tmp_path, 4001)
    assert classify(4001, 12345, str(tmp_path))[0] == "alive"
    import shutil
    shutil.rmtree(tmp_path / "4001")
    assert classify(4001, 12345, str(tmp_path))[0] == "dead_gone"


def test_classify_zombie_all_tasks(tmp_path):
    mkproc(tmp_path, 4001, state="Z", tasks=["Z", "Z"])
    v, ev = classify(4001, 12345, str(tmp_path))
    assert v == "dead_zombie" and ev["observed_state"] == "zombie"


def test_classify_leader_z_with_live_thread_is_alive(tmp_path):
    # Residue: pthread_exit'd leader shows Z while a worker runs
    mkproc(tmp_path, 4001, state="Z", tasks=["Z", "R"])
    assert classify(4001, 12345, str(tmp_path))[0] == "alive"


def test_classify_reused_starttime_is_death_of_original(tmp_path):
    mkproc(tmp_path, 4001, starttime=55555)
    v, ev = classify(4001, 12345, str(tmp_path))
    assert v == "dead_reused" and ev["new_starttime"] == 55555


def test_all_tasks_zombie_empty_taskdir_counts_dead(tmp_path):
    d = tmp_path / "4001" / "task"
    d.mkdir(parents=True)
    (tmp_path / "4001" / "stat").write_text(STAT_FMT.format(
        pid=4001, comm="x", state="Z", nthreads=0, starttime=1))
    assert all_tasks_zombie(4001, str(tmp_path))


# ------------------------------------------------- local-member selection

def test_select_local_members_short_name_matching():
    metas = {0: dict(META), 4: {**META, "cp_rank": 4,
                                "hostname": "node024.hsn.cm.x"}}
    local = select_local_members(metas, "node013")
    assert list(local) == [0]
    # FQDN local hostname also matches
    local2 = select_local_members(metas, "node013.hsn.example.org")
    assert list(local2) == [0]


# ------------------------------------- coordinator-side report validation

def _report(**over):
    r = build_death_report("L123", 1, META, {"observed_state": "zombie"},
                           "node013", 777, 1000.0)
    r.update(over)
    return r


def test_validate_ok():
    ok, why = validate_death_report(_report(), META, "L123")
    assert ok, why


def test_validate_launch_id_mismatch_S1():
    ok, why = validate_death_report(_report(launch_id="OLD"), META, "L123")
    assert not ok and why == "launch-id-mismatch"


def test_validate_cross_host_S11():
    # node024's watcher reporting a node013 member: discarded regardless
    ok, why = validate_death_report(_report(watcher_host="node024"), META, "L123")
    assert not ok and why == "host-mismatch"


def test_validate_stale_meta_pid_S4():
    fresh = {**META, "pid": 9999, "starttime": 88888}
    ok, why = validate_death_report(_report(), fresh, "L123")
    assert not ok and "pid-mismatch" in why


def test_validate_malformed_never_raises_S5():
    for bad in (None, "garbage", 42, {}, {"launch_id": "L123"},
                _report(observed_state="sleepy"),
                _report(pid="not-a-number")):
        ok, why = validate_death_report(bad, META, "L123")
        assert not ok and isinstance(why, str)


def test_validate_meta_without_starttime_rejected():
    fresh = {k: v for k, v in META.items() if k != "starttime"}
    ok, why = validate_death_report(_report(), fresh, "L123")
    assert not ok and "starttime-mismatch" in why


# ------------------------------------------------------- watcher loop e2e

def test_watcher_loop_report_once_and_armed_key(tmp_path):
    store = FakeStore()
    store.set("meta:1", json.dumps({**META, "pid": 4001}))
    store.set("meta:4", json.dumps({**META, "cp_rank": 4, "pid": 5001,
                                    "hostname": "node024.x"}))
    mkproc(tmp_path, 4001)
    loop = WatcherLoop(store, "node013", "L123", world=8,
                       proc_root=str(tmp_path), log=lambda s: None)
    loop.scan_and_attest()
    assert 1 in loop.armed and 4 not in loop.armed
    armed = json.loads(store.get("fastdeath_armed:node013").decode())
    assert armed["n_watched"] == 1 and armed["cp_ranks"] == [1] \
        and armed["launch_id"] == "L123"
    # kill it (zombie), poll -> exactly one report, twice polled stays one
    mkproc(tmp_path, 4001, state="Z", tasks=["Z"])
    loop.poll_once()
    loop.poll_once()
    rep = json.loads(store.get("death_report:1").decode())
    assert rep["observed_state"] == "zombie" and rep["launch_id"] == "L123"
    ok, why = validate_death_report(rep, {**META, "pid": 4001}, "L123")
    assert ok, why


def test_watcher_never_reports_alive_member(tmp_path):
    store = FakeStore()
    store.set("meta:1", json.dumps({**META, "pid": 4001}))
    mkproc(tmp_path, 4001)
    loop = WatcherLoop(store, "node013", "L123", world=8,
                       proc_root=str(tmp_path), log=lambda s: None)
    loop.scan_and_attest()
    for _ in range(5):
        loop.poll_once()
    assert not store.check(["death_report:1"])



def test_module_is_report_only_static():
    src_dir = os.path.join(os.path.dirname(__file__), "..", "..")
    for rel in ("ghostserve/fast_death.py", "harness/start/ghostserve_node_watcher.py"):
        with open(os.path.join(src_dir, rel)) as f:
            src = f.read()
        for forbidden in ("os.kill", "pidfd_send_signal", "signal.SIG",
                          "subprocess", "Popen"):
            assert forbidden not in src, f"{rel} contains {forbidden}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
