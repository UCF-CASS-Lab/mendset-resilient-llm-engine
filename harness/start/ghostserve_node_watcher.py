#!/usr/bin/env python3
"""per-node fast-death watcher runner (REPORT-ONLY).

Env: GHOSTSERVE_CP_HOST, GHOSTSERVE_CP_PORT, GHOSTSERVE_CP_WORLD,
GHOSTSERVE_LAUNCH_ID (coordinator rejects other-launch reports),
GHOSTSERVE_FAST_DEATH_POLL_S (default 0.05),
GHOSTSERVE_FAST_DEATH_CMDTAG (default 'sglang').
"""
import os
import socket
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ghostserve.control_plane import connect_store  # noqa: E402
from ghostserve.fast_death import DEFAULT_CMD_TAG, WatcherLoop  # noqa: E402


def main() -> int:
    host = os.environ["GHOSTSERVE_CP_HOST"]
    port = int(os.environ.get("GHOSTSERVE_CP_PORT", "29800"))
    world = int(os.environ["GHOSTSERVE_CP_WORLD"])
    launch_id = os.environ.get("GHOSTSERVE_LAUNCH_ID", "")
    if not launch_id:
        print("[fast_death] FATAL: GHOSTSERVE_LAUNCH_ID unset — refusing to "
              "run (reports would be unstampable)", flush=True)
        return 2
    poll_s = float(os.environ.get("GHOSTSERVE_FAST_DEATH_POLL_S", "0.05"))
    tag = os.environ.get("GHOSTSERVE_FAST_DEATH_CMDTAG", DEFAULT_CMD_TAG)
    store = connect_store(host, port, is_master=False)
    print(f"[fast_death] watcher up host={socket.gethostname()} "
          f"store={host}:{port} world={world} launch_id={launch_id} "
          f"poll={poll_s}s tag={tag!r}", flush=True)
    loop = WatcherLoop(store, socket.gethostname(), launch_id, world,
                       poll_s=poll_s, require_tag=tag,
                       log=lambda s: print(s, flush=True))
    if os.environ.get("MENDSET_DEVICE_HEALTH") == "1":
        import threading
        from ghostserve.device_health import watch_devices
        threading.Thread(target=watch_devices, args=(loop,), daemon=True).start()
    loop.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
