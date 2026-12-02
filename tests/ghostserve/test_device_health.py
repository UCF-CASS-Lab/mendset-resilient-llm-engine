import subprocess

import pytest

from ghostserve.device_health import current_status, device_report, fence_lost_worker
from ghostserve.fast_death import read_pid_stat


META = dict(hostname="node", pid=32, starttime=17, gpu_uuid="gpu1", role="active")


@pytest.mark.parametrize("status", ["lost", "reachable", "unknown"])
def test_current_observation(status):
    report = device_report(META, 2, "run", status, 100)
    assert current_status(report, META, 2, "run", 101) == status


@pytest.mark.parametrize("field,value", [
    ("pid", 0), ("starttime", 18), ("gpu_uuid", "gpu2"), ("rank", 3), ("launch", "old"),
    ("hostname", "other"), ("observed_at", 30), ("observed_at", 102), ("observed_at", float("nan")),
])
def test_stale_evidence_is_unknown(field, value):
    report = device_report(META, 2, "run", "lost", 100)
    report[field] = value
    assert current_status(report, META, 2, "run", 101) == "unknown"


def test_only_explicit_device_loss_fences_attested_test_child():
    from ghostserve.fast_death import attest_member
    with subprocess.Popen(["sleep", "10"]) as child:
        try:
            start = read_pid_stat(child.pid)[1]
            meta = dict(META, pid=child.pid, starttime=start)
            def attest(member):
                return attest_member(member, require_tag="sleep")
            assert not fence_lost_worker(meta, "unknown", attest)
            assert not fence_lost_worker(meta, "reachable", attest)
            assert not fence_lost_worker(dict(meta, starttime=start+1), "lost", attest)
            assert child.poll() is None
            assert fence_lost_worker(meta, "lost", attest)
            assert child.wait(timeout=2) == -9
        finally:
            if child.poll() is None:
                child.terminate()


def test_probe_recognizes_explicit_nvml_loss(monkeypatch):
    import pynvml
    from ghostserve.device_health import sample_device
    calls = []
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: calls.append("closed"))
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByUUID", lambda uid: uid)
    def probe(handle):
        raise pynvml.NVMLError_GpuIsLost()
    monkeypatch.setattr(pynvml, "nvmlDeviceGetMemoryInfo", probe)
    assert sample_device("GPU-00000000-0000-0000-0000-000000000001") == "lost"
    assert calls == ["closed"]


@pytest.mark.parametrize("probe,expected", [("lost", "lost"), ("denied", "unknown"),
                                             ("ok", "reachable")])
def test_watch_device_and_fence_only_on_explicit_loss(tmp_path, monkeypatch, probe, expected):
    """Drive the real NVML subprocess, report decoder, identity guard and pidfd fence."""
    import json
    import os
    import socket
    import sys
    import time
    from types import SimpleNamespace
    from ghostserve import device_health as health
    from ghostserve.fast_death import attest_member, classify

    gpu = "GPU-00000000-0000-0000-0000-000000000002"
    (tmp_path / "pynvml.py").write_text(
        "import os\n"
        "class NVMLError_GpuIsLost(Exception): pass\n"
        "def nvmlInit(): pass\n"
        "def nvmlShutdown(): pass\n"
        "def nvmlDeviceGetHandleByUUID(uid): return uid\n"
        "def nvmlDeviceGetMemoryInfo(handle):\n"
        "    mode = os.environ['TEST_NVML_RESULT']\n"
        "    if mode == 'lost': raise NVMLError_GpuIsLost()\n"
        "    if mode == 'denied': raise PermissionError()\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.getenv("PYTHONPATH", ""))
    monkeypatch.setenv("TEST_NVML_RESULT", probe)
    monkeypatch.setenv("MENDSET_FENCE_LOST_GPU", "1")
    records = {}
    class EndPoll(Exception):
        pass
    def finish(_):
        raise EndPoll()
    monkeypatch.setattr(health, "time", SimpleNamespace(time=time.time, sleep=finish))
    code = "import time; print('ready', flush=True); time.sleep(30)"
    with subprocess.Popen([sys.executable, "-c", code, "vllm-test"],
                          stdout=subprocess.PIPE, text=True) as child:
        try:
            assert child.stdout.readline().strip() == "ready"
            meta = dict(hostname=socket.gethostname(), pid=child.pid,
                        starttime=read_pid_stat(child.pid)[1], gpu_uuid=gpu, role="active")
            assert attest_member(meta)[0]
            loop = SimpleNamespace(armed={2: {"meta": meta}}, launch_id="test-run",
                                   store=SimpleNamespace(set=lambda k,v: records.update({k:v})))
            with pytest.raises(EndPoll):
                health.watch_devices(loop)
            report = json.loads(records["device_health:2"])
            assert health.current_status(report, meta, 2, "test-run", time.time()) == expected
            if expected == "lost":
                assert child.wait(timeout=3) == -9
                assert classify(child.pid, meta["starttime"])[0].startswith("dead_")
            else:
                assert child.poll() is None
        finally:
            if child.poll() is None:
                child.terminate()
