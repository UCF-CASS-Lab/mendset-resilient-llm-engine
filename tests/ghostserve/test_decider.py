"""unit tests: the multi-model spare decider (ghostserve/decider.py).
"""
import pytest

from ghostserve.decider import decide_spare, format_audit_line


def _meta(cp, role, tp, instance, serves, tier="hot", parked=True,
          evict_failed=False):
    return {
        "cp_rank": cp, "role": role, "tp_rank": tp,
        "shadow_rank": tp if role == "spare" else None,
        "instance": instance, "serves_model": serves, "tier": tier,
        "parked_ready": parked if role == "spare" else None,
        "evict_failed": evict_failed, "hostname": "gpuc",
    }


def registry(sx_tier="hot", sy_tier="hot", sx_parked=True, sy_parked=True):
    metas = {}
    for tp in range(4):
        metas[tp] = _meta(tp, "active", tp, "X", "X")
        metas[4 + tp] = _meta(4 + tp, "active", tp, "Y", "Y")
        metas[8 + tp] = _meta(8 + tp, "spare", tp, "SX", "X", sx_tier, sx_parked)
        metas[12 + tp] = _meta(12 + tp, "spare", tp, "SY", "Y", sy_tier, sy_parked)
    return metas


def all_fresh(metas, except_for=()):
    return {cp: cp not in except_for for cp in metas}


def test_x_death_chooses_sx_and_rejects_sy_wrong_model():
    metas = registry()
    v = decide_spare(metas, set(), all_fresh(metas), dead_cp=1, dead_tp=1,
                     dead_model="X", dead_instance="X")
    assert v["chosen_instance"] == "SX"
    assert v["chosen_cp_rank"] == 9          # SX base 8 + dead_tp 1
    assert v["model_to_load"] == "X"
    assert any("wrong model" in r and "SY" in r for r in v["rejected"])


def test_y_death_chooses_sy_loads_y_not_x():
    metas = registry()
    v = decide_spare(metas, set(), all_fresh(metas), dead_cp=7, dead_tp=3,
                     dead_model="Y", dead_instance="Y")
    assert v["chosen_instance"] == "SY"
    assert v["chosen_cp_rank"] == 15         # SY base 12 + dead_tp 3
    assert v["model_to_load"] == "Y"
    assert any("SX: wrong model" in r for r in v["rejected"])


def test_joining_member_dead_fails_closed():
    metas = registry()
    v = decide_spare(metas, {9}, all_fresh(metas), dead_cp=1, dead_tp=1,
                     dead_model="X", dead_instance="X")
    assert v["chosen_cp_rank"] == -1
    assert "pool exhausted" in v["reason"]
    assert any("cp9 dead" in r for r in v["rejected"])


def test_stale_joining_member_fails_closed():
    metas = registry()
    v = decide_spare(metas, set(), all_fresh(metas, except_for={9}),
                     dead_cp=1, dead_tp=1, dead_model="X", dead_instance="X")
    assert v["chosen_cp_rank"] == -1
    assert any("heartbeat stale" in r for r in v["rejected"])


def test_not_parked_ready_fails_closed():
    metas = registry(sx_parked=False)
    v = decide_spare(metas, set(), all_fresh(metas), dead_cp=1, dead_tp=1,
                     dead_model="X", dead_instance="X")
    assert v["chosen_cp_rank"] == -1
    assert any("not parked_ready" in r for r in v["rejected"])


def test_evict_failed_never_chosen():
    metas = registry()
    metas[9]["evict_failed"] = True
    v = decide_spare(metas, set(), all_fresh(metas), dead_cp=1, dead_tp=1,
                     dead_model="X", dead_instance="X")
    assert v["chosen_cp_rank"] == -1
    assert any("evict_failed" in r for r in v["rejected"])


def test_stale_sibling_rejects_instance():
    metas = registry()
    v = decide_spare(metas, set(), all_fresh(metas, except_for={10}),
                     dead_cp=1, dead_tp=1, dead_model="X", dead_instance="X")
    assert v["chosen_cp_rank"] == -1
    assert any("sibling" in r for r in v["rejected"])


def test_deterministic_same_inputs_same_choice():
    metas = registry()
    vs = [decide_spare(metas, set(), all_fresh(metas), 1, 1, "X", "X")
          for _ in range(5)]
    assert all(v == vs[0] for v in vs)


def test_two_eligible_same_model_prefers_hot_then_cp():
    # A second X-capable pool instance (cp 16-19, warm): hot SX wins.
    metas = registry()
    for tp in range(4):
        metas[16 + tp] = _meta(16 + tp, "spare", tp, "SX2", "X", "warm")
    fresh = all_fresh(metas)
    v = decide_spare(metas, set(), fresh, 1, 1, "X", "X")
    assert v["chosen_instance"] == "SX"
    assert any("SX2" in r and "lost tiebreak" in r for r in v["rejected"])
    # With SX gone, SX2 is chosen even though warm.
    v2 = decide_spare(metas, {9}, fresh, 1, 1, "X", "X")
    assert v2["chosen_instance"] == "SX2"
    assert v2["chosen_cp_rank"] == 17


def test_audit_line_names_model_and_rejections():
    metas = registry()
    v = decide_spare(metas, set(), all_fresh(metas), 1, 1, "X", "X")
    line = format_audit_line("X", 1, "X", v, {9: "gpuc"})
    assert line.startswith("[E28_DECIDER]")
    assert "model_to_load=X" in line
    assert "wrong model" in line


def test_audit_line_pool_exhausted():
    metas = registry(sx_parked=False)
    v = decide_spare(metas, set(), all_fresh(metas), 1, 1, "X", "X")
    line = format_audit_line("X", 1, "X", v)
    assert "chose=NONE (pool exhausted)" in line


def test_weights_resident_attested_twin_accepted():
    metas = registry()
    metas[9]["weights_resident"] = True
    metas[9]["resident_park_ok"] = True
    v = decide_spare(metas, set(), all_fresh(metas), 1, 1, "X", "X")
    assert v["chosen_cp_rank"] == 9


def test_weights_resident_unattested_rejected_p2_10():
    metas = registry()
    metas[9]["weights_resident"] = True
    v = decide_spare(metas, set(), all_fresh(metas), 1, 1, "X", "X")
    assert v["chosen_cp_rank"] == -1
    assert any("weights resident" in r for r in v["rejected"])


def test_weights_resident_not_parked_still_rejected():
    metas = registry(sx_parked=False)
    metas[9]["weights_resident"] = True
    v = decide_spare(metas, set(), all_fresh(metas), 1, 1, "X", "X")
    assert v["chosen_cp_rank"] == -1
    assert any("not parked_ready" in r for r in v["rejected"])


def test_weights_resident_evict_failed_still_rejected():
    metas = registry()
    metas[9]["weights_resident"] = True
    metas[9]["evict_failed"] = True
    v = decide_spare(metas, set(), all_fresh(metas), 1, 1, "X", "X")
    assert v["chosen_cp_rank"] == -1
    assert any("evict_failed" in r for r in v["rejected"])


def test_dead_sibling_rejects_instance():
    metas = registry()
    v = decide_spare(metas, {10}, all_fresh(metas), 1, 1, "X", "X")
    assert v["chosen_cp_rank"] == -1
    assert any("sibling" in r for r in v["rejected"])


def test_legacy_members_without_instance_grouped_separately():
    # Members lacking the instance field must not crash the decider (they are
    # grouped as legacy singletons and rejected on model mismatch).
    metas = registry()
    metas[20] = {"cp_rank": 20, "role": "spare", "tp_rank": 1, "shadow_rank": 1,
                 "hostname": "gpuc"}
    v = decide_spare(metas, set(), all_fresh(metas), 1, 1, "X", "X")
    assert v["chosen_instance"] == "SX"
