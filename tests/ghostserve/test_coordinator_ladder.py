"""coordinator gate-ladder unit harness."""
import importlib.util
import json
import os
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from ghostserve.fast_death import build_death_report  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "e37_coordinator_under_test",
    os.path.join(REPO, "harness", "start", "ghostserve_coordinator.py"))
coord_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(coord_mod)


# ------------------------------------------------------------ harness fakes

class StopLoop(Exception):
    """Raised from FakeTime.sleep to end the (infinite) detection_loop."""


class FakeTime:
    """Stand-in for the coordinator module's `time` global. sleep() first
    runs the test script (mutate the store / observe verdicts; return truthy
    to stop), then advances the clock by the loop's own poll_s — so scan i
    executes at start + (i-1)*poll_s and a script observation at iteration i
    sees exactly the state scan i produced (fake.t == that scan's `now`)."""

    def __init__(self, start=1000.0, script=None, max_iters=800):
        self.t = start
        self.start = start
        self.iters = 0
        self.script = script
        self.max_iters = max_iters

    def monotonic(self):
        return self.t

    def time(self):  # wall stamps are ledger-only in the loop
        return self.t

    def sleep(self, s):
        self.iters += 1
        if self.script is not None and self.script(self):
            raise StopLoop
        if self.iters >= self.max_iters:
            raise StopLoop
        self.t += s


class FakeStore:
    """Dict-backed stub of the TCPStore surface detection_loop uses
    (check/get/set, check-before-get, values are bytes)."""

    def __init__(self):
        self.d = {}

    def set(self, k, v):
        self.d[k] = v.encode() if isinstance(v, str) else v

    def get(self, k):
        return self.d[k]

    def check(self, keys):
        return all(k in self.d for k in keys)


class FakeCoord:
    def __init__(self, store):
        self.store = store


HOST = "node013.hsn.example.org"

# every env knob detection_loop reads at call time - cleared per test
ENV_KEYS = (
    "GHOSTSERVE_FAST_DEATH", "GHOSTSERVE_MULTIMODEL", "GHOSTSERVE_MULTIFAULT",
    "GHOSTSERVE_LAUNCH_ID", "GHOSTSERVE_FASTDEATH_CORROBORATE_S",
    "GHOSTSERVE_HB_DEBOUNCE_STEADY_S", "GHOSTSERVE_HB_DEBOUNCE_GRACE_S",
    "GHOSTSERVE_SERVING_HEADROOM_MB", "GHOSTSERVE_E37",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


def mk_meta(r, role="active", host=HOST, **over):
    m = {"cp_rank": r, "pid": 4000 + r, "starttime": 12000 + r,
         "tp_rank": r, "role": role, "hostname": host}
    m.update(over)
    return m


def seed(store, metas):
    """hb:r = 3 for every rank (the loop arms on its very first scan; the
    ladder branch therefore starts at scan 2 = start + poll_s) + meta:r."""
    for r, m in metas.items():
        store.set(f"hb:{r}", "3")
        store.set(f"meta:{r}", json.dumps(m))


def beat(store, r):
    store.set(f"hb:{r}", str(int(store.get(f"hb:{r}").decode()) + 1))


def mk_report(r, meta, launch_id="L123", watcher_host="node013",
              observed="zombie", **over):
    rep = build_death_report(launch_id, r, meta, {"observed_state": observed},
                             watcher_host, 777, 999.0)
    rep.update(over)
    return rep


def verdicts(store):
    return {k: json.loads(v.decode()) for k, v in store.d.items()
            if k.startswith("death_verdict")}


def drive(monkeypatch, store, world, script, *, debounce=8.0, poll_s=0.15,
          dead_shared=None, start=1000.0, max_iters=800):
    fake = FakeTime(start, script=script, max_iters=max_iters)
    monkeypatch.setattr(coord_mod, "time", fake)
    try:
        coord_mod.detection_loop(FakeCoord(store), world, debounce,
                                 poll_s=poll_s, dead_shared=dead_shared)
    except StopLoop:
        pass
    return fake


# ------------------------------------------------- baseline (non-vacuity)

def test_healthy_cluster_never_verdicts(monkeypatch, capsys):
    """Attack 0 (baseline): a fully healthy beating cluster with no reports
    must never mint any verdict key — proves the harness arms the detector
    and that the silence of the other tests is not a harness artifact."""
    store = FakeStore()
    seed(store, {0: mk_meta(0), 1: mk_meta(1)})

    def script(fake):
        beat(store, 0)
        beat(store, 1)
        return fake.t >= fake.start + 60.0

    drive(monkeypatch, store, 2, script, poll_s=0.5)
    assert verdicts(store) == {}
    assert "detection armed" in capsys.readouterr().out


def test_unarmed_detector_never_consumes_reports(monkeypatch, capsys):
    """Ladder (armed): with any rank short of 3 beats the detector
    never arms — a planted VALID report + total silence mints nothing."""
    store = FakeStore()
    m1 = mk_meta(1)
    store.set("hb:0", "3")
    store.set("meta:0", json.dumps(mk_meta(0)))
    store.set("hb:1", "2")  # one beat short of the arming threshold
    store.set("meta:1", json.dumps(m1))
    monkeypatch.setenv("GHOSTSERVE_FAST_DEATH", "1")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "L123")
    store.set("death_report:1", json.dumps(mk_report(1, m1)))

    def script(fake):
        return fake.t >= fake.start + 20.0

    drive(monkeypatch, store, 2, script, poll_s=0.5)
    assert "detection armed" not in capsys.readouterr().out
    assert verdicts(store) == {}


# ------------------------------------------ fast-death gate-ladder attacks

def test_beat_after_report_is_rejected_forever(monkeypatch, capsys):
    """Attack (1): a forged/stale death report for a rank that keeps beating
    — any beat-advance during the corroboration window must REJECT the
    report (once, latched) and no verdict of any kind may ever appear."""
    store = FakeStore()
    m1 = mk_meta(1)
    seed(store, {0: mk_meta(0), 1: m1})
    monkeypatch.setenv("GHOSTSERVE_FAST_DEATH", "1")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "L123")
    # perfectly VALID report content - the ONLY defect is that rank 1 lives
    store.set("death_report:1", json.dumps(mk_report(1, m1)))

    def script(fake):
        beat(store, 0)
        beat(store, 1)  # rank 1 is alive and says so
        return fake.t >= fake.start + 30.0

    drive(monkeypatch, store, 2, script)
    out = capsys.readouterr().out
    assert verdicts(store) == {}
    # exactly one REJECT: fast_dropped latches; the lingering report is
    # never reconsidered
    assert out.count("REJECT cp=1: member beat AFTER the report") == 1


def _fast_happy_setup(monkeypatch):
    store = FakeStore()
    m1 = mk_meta(1)
    seed(store, {0: mk_meta(0), 1: m1})
    monkeypatch.setenv("GHOSTSERVE_FAST_DEATH", "1")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "L123")
    rep = mk_report(1, m1)
    store.set("death_report:1", json.dumps(rep))
    return store, rep


def test_report_never_fires_inside_corroboration_window(monkeypatch):
    """Attack (2): window arithmetic. The pending entry is minted on the
    first ARMED scan (start + poll_s); any verdict younger than pend +
    GHOSTSERVE_FASTDEATH_CORROBORATE_S (default 0.85 s) is a corroboration
    bypass. The verdict must land at report-age >= 0.85 s, never before."""
    store, _rep = _fast_happy_setup(monkeypatch)
    state = {}
    poll = 0.15

    def script(fake):
        beat(store, 0)
        if store.check(["death_verdict"]) and "fired_t" not in state:
            state["fired_t"] = fake.t  # == the firing scan's `now`
            state["payload"] = json.loads(store.get("death_verdict").decode())
            return True
        return fake.t >= fake.start + 5.0

    fake = drive(monkeypatch, store, 2, script, poll_s=poll)
    assert "fired_t" in state, "fast path never fired (harness defect)"
    pend_created_t = fake.start + poll  # scan 1 only arms; ladder starts scan 2
    assert state["fired_t"] - pend_created_t >= 0.85 - 1e-9
    assert state["payload"].get("via") == "fast_death"


def test_fast_verdict_payload_carries_evidence(monkeypatch, capsys):
    """Class (8) positive control (proves the REJECT tests non-vacuous): a
    valid report + genuine silence passes the whole ladder and the verdict
    carries via="fast_death" + the report as evidence + detect_ms, beating
    the 8 s debounce."""
    store, rep = _fast_happy_setup(monkeypatch)
    state = {}

    def script(fake):
        beat(store, 0)
        if store.check(["death_verdict"]):
            state["payload"] = json.loads(store.get("death_verdict").decode())
            return True
        return fake.t >= fake.start + 5.0

    drive(monkeypatch, store, 2, script)
    p = state.get("payload")
    assert p is not None, "fast path never fired"
    assert p["via"] == "fast_death"
    assert p["report_evidence"] == rep
    assert p["dead_cp_rank"] == 1 and p["dead_tp_rank"] == 1
    assert p["role"] == "active" and p["phase"] == 1 and p["gen"] == 1
    assert p["pid"] == 4001 and p["hostname"] == HOST
    assert 0.0 < p["detect_ms"] < 8000.0  # beat the debounce
    assert "death_verdict_p2" not in store.d
    assert "[E37_FASTDEATH] fast verdict cp=1" in capsys.readouterr().out


@pytest.mark.parametrize("mutate,expected_reason", [
    # (3) stale relaunch: the report echoes a PREVIOUS launch id
    (lambda store, m1, rep: rep.update(launch_id="L-OLD"),
     "launch-id-mismatch"),
    # (5) fresh-meta identity: the rank re-registered; store meta now carries
    #     a new (pid, starttime) - the report describes a dead INCARNATION,
    #     not the living member
    (lambda store, m1, rep: store.set(
        "meta:1", json.dumps({**m1, "pid": 9999, "starttime": 77777})),
     "pid-mismatch-vs-fresh-meta"),
    # (6) cross-host pid collision: a node024 watcher reporting a node013 member
    (lambda store, m1, rep: rep.update(watcher_host="node024"),
     "host-mismatch"),
], ids=["launch_id_mismatch", "fresh_meta_pid_mismatch", "cross_host"])
def test_ladder_reject_falls_back_to_debounce(monkeypatch, capsys,
                                              mutate, expected_reason):
    """Attacks (3)/(5)/(6): an identity-defective report must be REJECTED at
    its named gate and the rank handled by the debounce path only — the
    eventual verdict carries NO via/report_evidence and detect_ms >= the
    full 8 s debounce (i.e. the fast path contributed nothing)."""
    store = FakeStore()
    m1 = mk_meta(1)
    seed(store, {0: mk_meta(0), 1: m1})
    monkeypatch.setenv("GHOSTSERVE_FAST_DEATH", "1")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "L123")
    rep = mk_report(1, m1)
    mutate(store, m1, rep)
    store.set("death_report:1", json.dumps(rep))
    state = {}

    def script(fake):
        beat(store, 0)  # rank 1 silent - but the report is untrustworthy
        if store.check(["death_verdict"]):
            state["payload"] = json.loads(store.get("death_verdict").decode())
            return True
        return fake.t >= fake.start + 20.0

    drive(monkeypatch, store, 2, script)
    out = capsys.readouterr().out
    assert f"REJECT cp=1: {expected_reason}" in out
    p = state.get("payload")
    assert p is not None, "debounce fallback verdict never fired"
    assert "via" not in p and "report_evidence" not in p
    assert p["detect_ms"] >= 7999.0


def test_corrupt_report_is_ignored_not_fatal(monkeypatch, capsys):
    """Robustness attack on the same surface: a garbage (non-JSON) report
    must neither crash the loop nor engage the fast ladder — the rank still
    gets its honest debounce verdict, without via."""
    store = FakeStore()
    seed(store, {0: mk_meta(0), 1: mk_meta(1)})
    monkeypatch.setenv("GHOSTSERVE_FAST_DEATH", "1")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "L123")
    store.set("death_report:1", b"\x00not-json{{{")
    state = {}

    def script(fake):
        beat(store, 0)  # rank 1 silent
        if store.check(["death_verdict"]):
            state["payload"] = json.loads(store.get("death_verdict").decode())
            return True
        return fake.t >= fake.start + 20.0

    drive(monkeypatch, store, 2, script)
    out = capsys.readouterr().out
    assert "REJECT" not in out  # the ladder never even pended it
    p = state.get("payload")
    assert p is not None and "via" not in p
    assert p["detect_ms"] >= 7999.0


def test_dead_already_rank_never_minted_second_verdict(monkeypatch, capsys):
    """Attack (4): — a rank already in dead_shared (e.g. an excluded
    promoted spare) is untouchable: total silence + a VALID death report +
    elapsed debounce must mint NOTHING (its silence is EXPECTED)."""
    store = FakeStore()
    m2 = mk_meta(2)
    seed(store, {0: mk_meta(0), 1: mk_meta(1), 2: m2})
    monkeypatch.setenv("GHOSTSERVE_FAST_DEATH", "1")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "L123")
    store.set("death_report:2", json.dumps(mk_report(2, m2)))

    def script(fake):
        beat(store, 0)
        beat(store, 1)  # rank 2 silent forever
        return fake.t >= fake.start + 20.0

    drive(monkeypatch, store, 3, script, dead_shared={2}, poll_s=0.5)
    out = capsys.readouterr().out
    assert verdicts(store) == {}
    assert "REJECT cp=2" not in out  # the ladder never even considered it


def test_promoted_spare_exclusion_then_forged_report(monkeypatch, capsys):
    """Attack (4) end-to-end under GHOSTSERVE_E37=1: after the phase-1 fast
    verdict, the spare shadowing the dead rank is excluded (— its
    HB-starvation while serving is expected silence); a forged report + total
    silence on that promoted spare must mint NO p2 verdict."""
    store = FakeStore()
    m1 = mk_meta(1)
    m2 = mk_meta(2, role="spare", tp_rank=1)  # shadows the dying active
    seed(store, {0: mk_meta(0), 1: m1, 2: m2})
    monkeypatch.setenv("GHOSTSERVE_FAST_DEATH", "1")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "L123")
    monkeypatch.setenv("GHOSTSERVE_E37", "1")
    store.set("death_report:1", json.dumps(mk_report(1, m1)))
    state = {}

    def script(fake):
        beat(store, 0)
        if "promoted_t" not in state:
            beat(store, 2)  # the spare beats until its promotion
        if store.check(["death_verdict"]) and "promoted_t" not in state:
            state["promoted_t"] = fake.t
            # the attack: forge a report for the (silent) promoted spare
            store.set("death_report:2", json.dumps(mk_report(2, m2)))
        if "promoted_t" in state and fake.t - state["promoted_t"] >= 15.0:
            return True  # well past corroborate + debounce
        return fake.t >= fake.start + 40.0

    drive(monkeypatch, store, 3, script)
    out = capsys.readouterr().out
    assert "promoted_t" in state, "phase-1 fast verdict never fired"
    assert "excluding spare cp_rank=2" in out
    v = verdicts(store)
    assert set(v) == {"death_verdict"}
    assert v["death_verdict"]["dead_cp_rank"] == 1
    assert "death_verdict_p2" not in store.d


def test_multifault_self_disables_fast_death(monkeypatch, capsys):
    """Attack (9): GHOSTSERVE_MULTIFAULT=1 (with MULTIMODEL=1) must LOUDLY
    self-disable fast-death consumption — a VALID report + genuine silence
    mints nothing before the debounce, and the ladder never engages."""
    store = FakeStore()
    m0 = mk_meta(0, instance="llama", serves_model="llama")
    m1 = mk_meta(1, instance="llama", serves_model="llama")
    seed(store, {0: m0, 1: m1})
    monkeypatch.setenv("GHOSTSERVE_FAST_DEATH", "1")
    monkeypatch.setenv("GHOSTSERVE_MULTIMODEL", "1")
    monkeypatch.setenv("GHOSTSERVE_MULTIFAULT", "1")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "L123")
    store.set("death_report:1", json.dumps(mk_report(1, m1)))

    def script(fake):
        beat(store, 0)  # rank 1 dead-silent with a perfectly VALID report
        return fake.t >= fake.start + 4.0  # < the 8 s debounce

    drive(monkeypatch, store, 2, script)
    out = capsys.readouterr().out
    assert "[E37_FASTDEATH] DISABLED: multifault" in out
    assert "consumption armed" not in out
    assert "REJECT" not in out and "fast verdict" not in out
    assert verdicts(store) == {}


# ------------------------------------------- _eff_debounce tier machine (7)

def _tier_run(monkeypatch, *, steady, warmup, silent_from, stop_after=25.0,
              poll_s=0.5):
    """Arm at t0 (all ranks pre-beat to 3); every rank beats until
    t0+silent_from, then rank 1 goes silent (rank 0 keeps beating). Returns
    the death_verdict payload (or None). Grace stays at the default 120 s."""
    store = FakeStore()
    seed(store, {0: mk_meta(0), 1: mk_meta(1)})
    if steady is not None:
        monkeypatch.setenv("GHOSTSERVE_HB_DEBOUNCE_STEADY_S", steady)
    if warmup:
        store.set("warmup_done", "1")
    state = {}

    def script(fake):
        beat(store, 0)
        if fake.t < fake.start + silent_from:
            beat(store, 1)
        if store.check(["death_verdict"]) and "payload" not in state:
            state["payload"] = json.loads(store.get("death_verdict").decode())
            return True
        return fake.t >= fake.start + silent_from + stop_after

    drive(monkeypatch, store, 2, script, poll_s=poll_s, max_iters=2000)
    return state.get("payload")


def test_steady_tier_locked_out_before_grace(monkeypatch):
    """(7) grace attack: steady opted in AND warmup_done present, but the
    120 s post-arming grace has NOT elapsed -> the base 8.0 s must hold (a
    5.5-8.0 s verdict here would be a premature-tier false-verdict path)."""
    p = _tier_run(monkeypatch, steady="5.5", warmup=True, silent_from=1.0)
    assert p is not None, "debounce verdict never fired"
    assert p["detect_ms"] >= 7999.0
    assert "via" not in p


def test_steady_tier_locked_out_without_warmup_latch(monkeypatch):
    """(7) warmup attack: grace elapsed but the SEMANTIC warmup_done key was
    never published -> base 8.0 s must hold (a timer is not a warmup latch)."""
    p = _tier_run(monkeypatch, steady="5.5", warmup=False, silent_from=125.0)
    assert p is not None, "debounce verdict never fired"
    assert p["detect_ms"] >= 7999.0


def test_steady_tier_is_opt_in_only(monkeypatch):
    """(7) opt-in attack: STEADY_S unset -> even with warmup + grace the
    effective debounce stays the proven base 8.0 s."""
    p = _tier_run(monkeypatch, steady=None, warmup=True, silent_from=125.0)
    assert p is not None, "debounce verdict never fired"
    assert p["detect_ms"] >= 7999.0


def test_steady_tier_engages_only_with_all_conditions(monkeypatch, capsys):
    """(7) positive control (proves the three lock-out tests non-vacuous):
    phase 1 + grace elapsed + warmup_done + opt-in -> the 5.5 s tier fires
    (detect_ms in [5.5 s, 8.0 s)), still without any fast-death `via`."""
    p = _tier_run(monkeypatch, steady="5.5", warmup=True, silent_from=125.0)
    assert p is not None, "steady-tier verdict never fired"
    assert 5499.0 <= p["detect_ms"] < 7500.0
    assert "via" not in p
    assert "semantic latch satisfied" in capsys.readouterr().out


def test_verdict_reelevates_debounce_same_iteration(monkeypatch):
    """(7) atomicity: two ranks cross the 5.5 s steady threshold on the SAME
    scan. The first (lower cp) mints the phase-1 verdict; the second,
    evaluated later in the SAME iteration, must already see base 8.0
    (phase==2) — so no p2 key exists on the firing scan, and the eventual p2
    verdict carries detect_ms >= 8.0 s."""
    store = FakeStore()
    seed(store, {r: mk_meta(r) for r in range(3)})
    monkeypatch.setenv("GHOSTSERVE_HB_DEBOUNCE_STEADY_S", "5.5")
    store.set("warmup_done", "1")
    state = {}

    def script(fake):
        beat(store, 0)
        if fake.t < fake.start + 125.0:
            beat(store, 1)
            beat(store, 2)  # ranks 1+2 go silent on the same scan
        if store.check(["death_verdict"]) and "p2_at_first_fire" not in state:
            state["p2_at_first_fire"] = store.check(["death_verdict_p2"])
        if store.check(["death_verdict_p2"]):
            state["p2"] = json.loads(store.get("death_verdict_p2").decode())
            return True
        return fake.t >= fake.start + 160.0

    drive(monkeypatch, store, 3, script, poll_s=0.5, max_iters=2000)
    assert state.get("p2_at_first_fire") is False, \
        "rank 2 fired on the same scan as rank 1 — tier not re-elevated"
    p2 = state.get("p2")
    assert p2 is not None, "rank 2 debounce verdict never fired"
    assert p2["phase"] == 2 and p2["dead_cp_rank"] == 2
    assert p2["detect_ms"] >= 7999.0
    v1 = verdicts(store)["death_verdict"]
    assert v1["dead_cp_rank"] == 1 and 5499.0 <= v1["detect_ms"] < 7500.0


def test_global_pause_never_verdicts_without_report(monkeypatch):
    store = FakeStore()
    seed(store, {0: mk_meta(0), 1: mk_meta(1)})

    def script(fake):
        return fake.t >= fake.start + 40.0  # nobody beats at all

    drive(monkeypatch, store, 2, script, poll_s=0.5)
    assert verdicts(store) == {}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
