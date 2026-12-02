"""Validate external-page installation before there is a model-runner batch."""

from types import SimpleNamespace

import pytest

from mendset import kv
from mendset.worker import Worker


def test_restore_cursor_committed_after_readback(monkeypatch):
    req = SimpleNamespace(num_computed_tokens=0)
    manager = SimpleNamespace(
        allocate_slots=lambda *a, **kw: object(), get_block_ids=lambda _: ([2],)
    )
    sched = SimpleNamespace(
        requests={"replay": req}, kv_cache_manager=manager, needs_kv_cache_zeroing=False
    )
    worker = Worker.__new__(Worker)
    worker.rank = 0
    worker.engine = SimpleNamespace(
        engine_core=SimpleNamespace(engine_core=SimpleNamespace(scheduler=sched))
    )
    worker.begin = lambda tokens, remaining: None
    worker.internal_id = "replay"
    worker.runner = object()
    manifest = dict(tokens=list(range(32)), computed=16, layout=[])

    def fail(*a, **kw):
        raise ValueError("readback")

    monkeypatch.setattr(kv, "transfer", fail)
    with pytest.raises(ValueError, match="readback"):
        worker.install_request(manifest, 3, b"x")
    assert req.num_computed_tokens == 0
    monkeypatch.setattr(kv, "transfer", lambda *a, **kw: "ok")
    assert worker.install_request(manifest, 3, b"x") == "ok"
    assert req.num_computed_tokens == 16


def test_checkpoint_skips_retired_sliding_window_pages():
    worker = Worker.__new__(Worker)
    worker.internal_id = "req"
    sliding = SimpleNamespace(
        block_size=4, get_num_skipped_tokens=lambda length: length - 4
    )
    full = SimpleNamespace(block_size=4, get_num_skipped_tokens=lambda length: 0)
    manager = SimpleNamespace(
        get_block_ids=lambda _: ([3, 5, 2], [4, 1, 8]),
        coordinator=SimpleNamespace(single_type_managers=[sliding, full]),
    )
    scheduler = SimpleNamespace(kv_cache_manager=manager)
    worker.engine = SimpleNamespace(
        engine_core=SimpleNamespace(engine_core=SimpleNamespace(scheduler=scheduler))
    )
    assert worker.live_blocks(12) == [[0, 0, 2], [4, 1, 8]]
