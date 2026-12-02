"""multi-model spare decider.

A pure function over fresh registry metas so it is CPU-unit-testable and the
coordinator script stays a thin caller. Given an ACTIVE death (instance I,
model M, dead tp d), pick the spare INSTANCE + the MODEL to load:

  eligibility per spare instance, every rejection logged with its reason:
    - serves_model != M            -> "wrong model" (the money-shot rejection)
    - joining member (base + d) dead / heartbeat-stale / not parked_ready /
      evict_failed                 -> rejected
    - any sibling member heartbeat-stale or dead -> rejected
  score = (tier_rank, cp_rank), deterministic min wins; locality is degenerate
  on a dedicated spare node and intentionally absent.

Returns a verdict-augment dict; chosen_cp_rank == -1 => pool exhausted =>
the survivors refuse fail-closed BEFORE any comm surgery.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

TIER_RANK = {"hot": 0, "warm": 1, "cold": 2}


def group_spares(metas: Dict[int, Dict[str, Any]]) -> Dict[str, List[Tuple[int, Dict[str, Any]]]]:
    """Group spare members by instance name -> [(cp_rank, meta), ...]."""
    groups: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for cp, m in sorted(metas.items()):
        if m.get("role") != "spare":
            continue
        inst = m.get("instance") or f"legacy{cp}"
        groups.setdefault(inst, []).append((cp, m))
    return groups


def decide_spare(
    metas: Dict[int, Dict[str, Any]],
    dead_set: set,
    fresh: Dict[int, bool],
    dead_cp: int,
    dead_tp: int,
    dead_model: str,
    dead_instance: str,
    consumed: Any = frozenset(),
    contended: Optional[Dict[int, str]] = None,
    promoted: Any = frozenset(), recovery_evidence: Optional[dict] = None,
) -> Dict[str, Any]:
    """Pick (spare instance, joining cp, model to load) for an active death.

    ``fresh[cp]`` is the caller-computed heartbeat freshness (advanced within
    the debounce window). Deterministic: same inputs -> same verdict.

    multifault kwargs:
    ``consumed`` cp ranks were allocated to earlier verdicts this launch and
    are never re-chosen (a repeat death of the same logical rank therefore
    rejects with "shadow shard consumed" — fixed-rank shadowing has no other
    home for that shard); ``contended[cp]`` carries the coordinator's
    pure-bookkeeping VRAM refusal reason; ``promoted``/``consumed`` members
    are EXEMPT from the sibling-health scan (they are no longer parked
    siblings — a promoted member's later death must not poison its
    instance's remaining spares)."""
    rejected: List[str] = []
    candidates: List[Tuple[Tuple[int, ...], Dict[str, Any]]] = []
    contended = contended or {}
    consumed = set(consumed)
    promoted = set(promoted)

    for inst, members in sorted(group_spares(metas).items()):
        serves = members[0][1].get("serves_model") or ""
        if serves != dead_model:
            rejected.append(
                f"{inst}: wrong model (serves {serves or '?'}, dead instance is "
                f"{dead_model})"
            )
            continue
        joining = next(((cp, m) for cp, m in members
                        if int(m.get("shadow_rank", -1)) == int(dead_tp)), None)
        if joining is None:
            rejected.append(f"{inst}: no shard match for tp{dead_tp}")
            continue
        jcp, jm = joining
        if jcp in consumed:
            rejected.append(
                f"{inst}: cp{jcp} shadow shard consumed (already "
                f"allocated/promoted this launch)")
            continue
        if jcp in dead_set:
            rejected.append(f"{inst}: joining member cp{jcp} dead")
            continue
        if not fresh.get(jcp, False):
            rejected.append(f"{inst}: joining member cp{jcp} heartbeat stale")
            continue
        if not jm.get("parked_ready", False):
            rejected.append(f"{inst}: cp{jcp} not parked_ready")
            continue
        if jm.get("evict_failed", False):
            rejected.append(f"{inst}: cp{jcp} evict_failed (weights resident)")
            continue
        if jm.get("weights_resident", False):
            if not (jm.get("resident_park_ok", False)
                    and jm.get("parked_ready", False)
                    and not jm.get("evict_failed", False)):
                rejected.append(
                    f"{inst}: cp{jcp} weights resident (evict required)")
                continue
            # attested resident twin - eligible; fall through to candidacy
        if jcp in contended:
            rejected.append(f"{inst}: {contended[jcp]}")
            continue
        stale_sib = [cp for cp, _ in members
                     if cp != jcp and cp not in consumed and cp not in promoted
                     and (cp in dead_set or not fresh.get(cp, False))]
        if stale_sib:
            rejected.append(f"{inst}: sibling member(s) {stale_sib} dead/stale")
            continue
        tier = jm.get("tier", "warm")
        score = (TIER_RANK.get(tier, 1), jcp)
        if recovery_evidence is not None:
            source = recovery_evidence.get("gpu_uuid")
            target = jm.get("gpu_uuid")
            same_host = (jm.get("hostname") or "").split(".")[0] == (
                recovery_evidence.get("hostname") or "").split(".")[0]
            local = bool(source and source == target and same_host)
            confirmed = (recovery_evidence.get("device_status") == "reachable"
                         and recovery_evidence.get("worker_status") == "exited")
            if same_host and (not source or not target or (local and not confirmed)):
                rejected.append(f"{inst}: source GPU or local fencing unverified")
                continue
            score = (0 if local else 1, *score)
        candidates.append((score, {
            "chosen_instance": inst,
            "chosen_cp_rank": jcp,
            "model_to_load": serves,
            "chosen_tier": tier,
        }))

    if not candidates:
        return {
            "chosen_cp_rank": -1,
            "chosen_instance": None,
            "model_to_load": None,
            "chosen_tier": None,
            "reason": f"pool exhausted: {rejected}",
            "rejected": rejected,
        }
    score, best = min(candidates, key=lambda c: c[0])
    for sc, cand in candidates:
        if cand is not best:
            rejected.append(
                f"{cand['chosen_instance']}(cp{cand['chosen_cp_rank']}): "
                f"eligible, lost tiebreak {sc}"
            )
    best["reason"] = (
        f"model match ({best['model_to_load']}); parked_ready; weights pinned; "
        f"tier {best['chosen_tier']}"
    )
    best["rejected"] = rejected
    return best


def format_audit_line(dead_instance: str, dead_tp: int, dead_model: str,
                      verdict: Dict[str, Any],
                      host_of: Optional[Dict[int, str]] = None) -> str:
    """The [E28_DECIDER] audit line (coordinator log -> monitor -> dashboard)."""
    if verdict.get("chosen_cp_rank", -1) < 0:
        return (f"[E28_DECIDER] dead={dead_instance}:tp{dead_tp} (model {dead_model}) "
                f"chose=NONE (pool exhausted) rejected={verdict.get('rejected')}")
    cp = verdict["chosen_cp_rank"]
    host = (host_of or {}).get(cp, "?")
    return (f"[E28_DECIDER] dead={dead_instance}:tp{dead_tp} (model {dead_model}) "
            f"chose={verdict['chosen_instance']}(cp{cp},{host}) "
            f"model_to_load={verdict['model_to_load']} tier={verdict['chosen_tier']} "
            f"reason=\"{verdict['reason']}\" rejected={verdict.get('rejected')}")
