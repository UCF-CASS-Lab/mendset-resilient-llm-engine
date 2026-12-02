"""Node-local NVML evidence. A successful memory query is not a CUDA/KV probe."""
import json
import os
import signal
import subprocess
import sys
import time
import uuid


def canonical_uuid(value):
    return "GPU-" + str(uuid.UUID(str(value).removeprefix("GPU-")))


def sample_device(device_uuid):
    from pynvml import (NVMLError_GpuIsLost, nvmlInit, nvmlShutdown,
                        nvmlDeviceGetHandleByUUID, nvmlDeviceGetMemoryInfo)
    device_uuid = canonical_uuid(device_uuid)
    nvmlInit()
    try:
        handle = nvmlDeviceGetHandleByUUID(device_uuid)
        nvmlDeviceGetMemoryInfo(handle)
        return "reachable"
    except NVMLError_GpuIsLost:
        return "lost"
    finally:
        nvmlShutdown()


def device_report(meta, rank, launch, status, observed_at):
    return dict(launch=launch, rank=rank, hostname=meta["hostname"], pid=meta["pid"],
                starttime=meta["starttime"], gpu_uuid=meta["gpu_uuid"],
                observed_at=observed_at, status=status)


def current_status(report, meta, rank, launch, now, max_age=5):
    if not isinstance(report, dict) or not launch or not isinstance(meta, dict):
        return "unknown"
    for key in ("hostname", "pid", "starttime", "gpu_uuid"):
        if meta.get(key) is None or report.get(key) != meta[key]:
            return "unknown"
    if report.get("launch") != launch or report.get("rank") != rank:
        return "unknown"
    stamp = report.get("observed_at")
    if not isinstance(stamp, (int, float)) or not 0 <= now - stamp <= max_age:
        return "unknown"
    status = report.get("status")
    return status if status in ("reachable", "lost") else "unknown"


def fence_lost_worker(meta, status, attest):
    """Signal only the still-attested process bound to the lost physical device."""
    if status != "lost" or meta.get("role") != "active":
        return False
    try:
        from ghostserve import pidfd
        fd = pidfd.open_pid(meta["pid"])
        try:
            if not attest(meta)[0]:
                return False
            pidfd.send(fd, signal.SIGKILL)
            return True
        finally:
            os.close(fd)
    except (AttributeError, OSError):
        return False


def watch_devices(loop):
    """Bound probes outside the PID watcher. Never turn a probe timeout into GPU loss."""
    from ghostserve.fast_death import attest_member
    while True:
        members = list(loop.armed.items())
        groups = {}
        for rank, member in members:
            meta = member["meta"]
            if meta.get("gpu_uuid"):
                groups.setdefault(meta["gpu_uuid"], []).append((rank, meta))
        if groups:
            started = time.time()
            try:
                proc = subprocess.run([sys.executable, "-m", "ghostserve.device_health", *groups],
                                      capture_output=True, timeout=2, text=True, check=True)
                results = json.loads(proc.stdout)
            except (OSError, ValueError, subprocess.SubprocessError):
                results = {}
            for gpu, entries in groups.items():
                for rank, meta in entries:
                    report = device_report(meta, rank, loop.launch_id,
                                           results.get(gpu, "unknown"), started)
                    try:
                        loop.store.set(f"device_health:{rank}", json.dumps(report))
                        if os.environ.get("MENDSET_FENCE_LOST_GPU") == "1":
                            fence_lost_worker(meta, report["status"], attest_member)
                    except RuntimeError:
                        pass
        time.sleep(0.5)


if __name__ == "__main__":
    statuses = {}
    for device in sys.argv[1:]:
        try:
            statuses[device] = sample_device(device)
        except Exception:
            statuses[device] = "unknown"
    print(json.dumps(statuses))
