from pathlib import Path

from mendset.service import Service


def test_multichunk_dp_checkpoint_preserves_local_histories(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("MENDSET_PREFILL_CHUNK", "4")
    service = Service.__new__(Service)
    service.width = 2
    service.context = 32
    service.root = tmp_path
    service.active = [(0, 0), (0, 1)]
    service.identities = {member: {"dp": True} for member in service.active}
    service.check_exits = lambda: None
    prefill = iter([[([], 4), ([], 4)], [([10], 5), ([20], 6)]])
    checkpoints = []

    def call(members, operation, args=lambda m: ()):
        if operation == "begin":
            assert [args(m) for m in members] == [([1] * 5, 3), ([2] * 6, 3)]
            return
        assert operation == "prefill"
        return next(prefill)

    def checkpoint(tokens, computed):
        checkpoints.append((tokens, computed))
        return "epoch", {}

    service.call = call
    service.checkpoint = checkpoint
    service.advance = lambda count, multiple: [(11, 21), (12, 22)]
    assert list(service.stream([[1] * 5, [2] * 6], 3)) == [(10, 20), (11, 21), (12, 22)]
    assert checkpoints == [
        ([[1] * 5, [2] * 6], [4, 4]),
        ([[1] * 5 + [10], [2] * 6 + [20]], [5, 6]),
    ]
