#!/usr/bin/env python3
"""control-plane coordinator.

Hosts the c10d TCPStore master, reads the scheduler heartbeats (active + spare
instances), prints the world map, writes once all
members report, and stays up as the control-plane host for the rest of the session
(the TCPStore master must outlive the workers).

Launched by the start script BEFORE the SGLang
instances (so the workers can connect as it comes up).
"""
import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ghostserve.control_plane import Coordinator  # noqa: E402
from ghostserve.fast_death import validate_death_report  # noqa: E402

# optional per-model shard-size table for the decider's
# VRAM headroom bookkeeping - GHOSTSERVE_SHARD_BYTES_JSON points at a JSON
# object {instance_or_model_name: bytes} written by the launcher from the
# topology config. Unset/unreadable => empty table => the 8B-scale literal
# 4_300_000_000 stays the fallback (byte-identical legacy behavior).
_SHARD_BYTES_TABLE: dict = {}
try:
    _sp = os.environ.get("GHOSTSERVE_SHARD_BYTES_JSON", "")
    if _sp and os.path.exists(_sp):
        with open(_sp) as _f:
            _SHARD_BYTES_TABLE = {str(k): int(v)
                                  for k, v in json.load(_f).items()}
except Exception:  # noqa: BLE001
    _SHARD_BYTES_TABLE = {}


def _read_json_key(store, key: str):
    """Non-blocking guarded JSON read (check before get; any store or
    parse defect returns None — the caller falls back, never raises)."""
    try:
        if not store.check([key]):
            return None
        return json.loads(store.get(key).decode())
    except Exception:  # noqa: BLE001
        return None


def _shard_bytes_fallback(m: dict) -> int:
    """Shard-size fallback when a member's meta carries no shard_bytes:
    look up its instance / serves_model / model in the launcher-provided
    table, else the historical 8B-scale literal."""
    for k in ((m or {}).get("instance"), (m or {}).get("serves_model"),
              (m or {}).get("model")):
        if k and k in _SHARD_BYTES_TABLE:
            return _SHARD_BYTES_TABLE[k]
    return 4_300_000_000


def detection_loop(coord: Coordinator, world: int, debounce_s: float,
                   poll_s: float = 0.15, dead_shared: set | None = None) -> None:
    """counter-stall death detection with arming,
    debounce, and the global-pause guard (a verdict commits only if >=1
    OTHER member advanced in the same window).

    Phase 1 (one-shot): the FIRST verdict for an ACTIVE member is published
    as the atomic JSON key `death_verdict` — the survivor's trigger consumes
    it and fires the reform. Afterwards the detector stays armed in
    ABORT-ONLY phase 2: further deaths (e.g. the spare during recovery) are
    published as `death_verdict_p2` for the comm watchdog, never a reform.
    """
    store = coord.store
    last_cnt = {r: None for r in range(world)}
    last_adv = {r: None for r in range(world)}
    meta = {}
    armed = False
    phase = 1
    dead_already = dead_shared if dead_shared is not None else set()
    gen = 0
    # multi-model pool mode: the verdict carries instance/model identity and
    # the decider's choice (or -1 = pool exhausted, fail-closed). Default OFF =>
    # verdict payload unchanged.
    multimodel = os.environ.get("GHOSTSERVE_MULTIMODEL", "0") == "1"
    # multifault: per-instance phase
    # machines with re-arm on reform_done, instance-scoped verdict keys,
    # pool bookkeeping (consumed spares + promotions as the classification
    # authority + pure-bookkeeping VRAM reservations). Default OFF => the
    # one-shot global phase gate above is byte-identical.
    multifault = multimodel and os.environ.get(
        "GHOSTSERVE_MULTIFAULT", "0") == "1"
    inst_state = {}     # instance -> "ARMED" | "IN_RECOVERY"
    inst_gen = {}       # instance -> gen of the in-flight recovery
    consumed = set()    # cp ranks allocated to a verdict this launch
    promotions = {}     # cp -> {"instance","logical_rank","gen","model"}
    reserved = {}       # phys_gpu -> reserved bytes (shard + headroom)
    headroom = int(os.environ.get(
        "GHOSTSERVE_SERVING_HEADROOM_MB", "4096")) * 1024 * 1024
    fast_death = os.environ.get("GHOSTSERVE_FAST_DEATH", "0") == "1"
    if fast_death and multifault:
        # The promoted-spare
        # exclusion is applied in the SINGLE-mode verdict branch; the
        # multifault branch returns before it. Fast-death v1 is therefore
        # SCOPED to MULTIFAULT=0 - under multifault it disables itself
        # loudly rather than run without the exclusion.
        fast_death = False
        print("[coordinator] [E37_FASTDEATH] DISABLED: multifault mode is "
              "out of fast-death v1 scope (the exclusion is not centralized "
              "in the multifault branch) — debounce path only", flush=True)
    fd_launch_id = os.environ.get("GHOSTSERVE_LAUNCH_ID", "")
    # Beat-corroboration must span >= one full heartbeat
    # period (BEAT_SECONDS 0.5) + poll tolerance, else an alive-but-quiet
    # 0.15 s window corroborates nothing. Default 0.85 s.
    fd_corroborate_s = float(os.environ.get(
        "GHOSTSERVE_FASTDEATH_CORROBORATE_S", "0.85"))
    _steady_env = os.environ.get("GHOSTSERVE_HB_DEBOUNCE_STEADY_S", "")
    steady_s = float(_steady_env) if _steady_env else None
    grace_s = float(os.environ.get("GHOSTSERVE_HB_DEBOUNCE_GRACE_S", "120"))
    armed_at = None          # monotonic stamp at arming (warmup latch)
    fast_pending: dict = {}  # cp -> {"rep","t","cnt"} awaiting corroboration
    fast_dropped: set = set()  # cp with a rejected report (debounce fallback)
    warmup_done = {"v": False}  # semantic latch cache

    def _warmup_done():
        """The steady tier additionally requires the
        SEMANTIC warmup condition — the launcher controller publishes
        `warmup_done` to the store only after every instance reached
        readiness (/health 200 + ready line, i.e. the engine completed its
        warmup generation). A timer alone is not a warmup latch."""
        if warmup_done["v"]:
            return True
        try:
            if store.check(["warmup_done"]):
                warmup_done["v"] = True
                print("[coordinator] [E37_DEBOUNCE] warmup_done observed — "
                      "semantic latch satisfied", flush=True)
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    def _eff_debounce(now_):
        """Tiered debounce: the steady LOWER tier applies
        ONLY when opted in (GHOSTSERVE_HB_DEBOUNCE_STEADY_S set), pre-fault
        (phase 1, and in multifault no instance IN_RECOVERY, the GLOBAL
        tier rule), past the post-arming grace, AND past
        the semantic warmup latch. Every other regime keeps the base
        (proven 8.0 s) value. Atomicity holds by
        construction: `phase = 2` / inst_state=IN_RECOVERY are assigned
        inside the verdict emission BEFORE the loop scans the next rank,
        so every later rank in the SAME poll iteration already sees the
        elevated value; the tier lowers again only when phase==1 and (in
        multifault) NO instance remains IN_RECOVERY."""
        if steady_s is None or phase != 1:
            return debounce_s
        if multifault and any(v == "IN_RECOVERY" for v in inst_state.values()):
            return debounce_s
        if armed_at is None or now_ - armed_at < grace_s:
            return debounce_s
        if not _warmup_done():
            return debounce_s
        return steady_s

    def _vkey(model, p2=False):
        base = "death_verdict_p2" if p2 else "death_verdict"
        return f"{base}:{model}" if multifault else base

    while True:
        now = time.monotonic()
        for r in range(world):
            k = f"hb:{r}"
            if not store.check([k]):
                continue
            c = int(store.get(k).decode())
            if last_cnt[r] is None or c != last_cnt[r]:
                last_cnt[r] = c
                last_adv[r] = now
            mk = f"meta:{r}"
            if r not in meta and store.check([mk]):
                meta[r] = json.loads(store.get(mk).decode())
        if multifault:
            # Consume reform_done:{model} - the leader's re-arm signal.
            for inst, st in list(inst_state.items()):
                if st != "IN_RECOVERY":
                    continue
                model = inst  # instance name == its model tag for actives
                dk = f"reform_done:{model}"
                try:
                    if not store.check([dk]):
                        continue
                    d = json.loads(store.get(dk).decode())
                except Exception:  # noqa: BLE001
                    continue
                if int(d.get("gen", -1)) != int(inst_gen.get(inst, -2)):
                    continue
                pcp = d.get("promoted_cp")
                if pcp is not None:
                    promotions[int(pcp)] = {
                        "instance": inst,
                        "logical_rank": int(d.get("logical_rank", -1)),
                        "gen": int(d.get("gen", -1)),
                        "model": (meta.get(int(pcp), {}) or {}).get(
                            "serves_model"),
                    }
                inst_state[inst] = "ARMED"
                print(f"[coordinator] [E29_REARM] instance={inst} "
                      f"gen={d.get('gen')} promoted_cp={pcp} — re-armed",
                      flush=True)
        if not armed:
            if all(last_cnt[r] is not None and last_cnt[r] >= 3
                   for r in range(world)):
                armed = True
                armed_at = now  # the warmup-grace latch starts here
                print(f"[coordinator] [E22_HB] detection armed "
                      f"(world={world}, debounce={debounce_s}s)", flush=True)
                if steady_s is not None:
                    print(f"[coordinator] [E37_DEBOUNCE] steady tier "
                          f"{steady_s}s engages {grace_s:.0f}s post-arming "
                          f"(phase-1 only; base {debounce_s}s elsewhere)",
                          flush=True)
                if fast_death:
                    print(f"[coordinator] [E37_FASTDEATH] consumption armed "
                          f"(launch_id={fd_launch_id or 'UNSET'})", flush=True)
        else:
            for r in range(world):
                if r in dead_already or last_adv[r] is None:
                    continue
                fast_fire = None
                if fast_death and r not in fast_dropped:
                    rep = _read_json_key(store, f"death_report:{r}")
                    if rep is not None:
                        pend = fast_pending.get(r)
                        if pend is None:
                            fast_pending[r] = {"rep": rep, "t": now,
                                               "cnt": last_cnt[r]}
                        elif last_cnt[r] != pend["cnt"]:
                            fast_dropped.add(r)
                            fast_pending.pop(r, None)
                            print(f"[coordinator] [E37_FASTDEATH] REJECT "
                                  f"cp={r}: member beat AFTER the report "
                                  f"(stale/contradicted) — debounce fallback",
                                  flush=True)
                        elif now - pend["t"] >= fd_corroborate_s:
                            fresh = _read_json_key(store, f"meta:{r}")
                            ok, why = validate_death_report(
                                pend["rep"], fresh, fd_launch_id)
                            if ok:
                                fast_fire = pend["rep"]
                            else:
                                fast_dropped.add(r)
                                fast_pending.pop(r, None)
                                print(f"[coordinator] [E37_FASTDEATH] "
                                      f"REJECT cp={r}: {why} — debounce "
                                      f"fallback", flush=True)
                stalled = now - last_adv[r]
                if fast_fire is None:
                    if stalled < _eff_debounce(now):
                        continue
                    # global-pause guard: someone ELSE must still be
                    # advancing (silence-inference only; a validated death
                    # report is direct evidence and skips it by design)
                    others_live = any(
                        o != r and o not in dead_already
                        and last_adv[o] is not None
                        and now - last_adv[o] < debounce_s
                        for o in range(world)
                    )
                    if not others_live:
                        continue
                dead_already.add(r)
                m = meta.get(r, {})
                role = m.get("role", "?")
                tp = m.get("tp_rank", r)
                # the promotions table - NOT the
                # read-once meta cache - is the classification authority: a
                # promoted pool member's death is a phase-1 ACTIVE death of
                # its instance at its logical rank.
                promo = promotions.get(r) if multifault else None
                if promo is not None:
                    role = "active"
                    tp = promo["logical_rank"]
                gen += 1
                payload = {
                    "gen": gen,
                    "phase": phase if role == "active" else 2,
                    "dead_cp_rank": r,
                    "dead_tp_rank": int(tp) if tp is not None else r,
                    "role": role,
                    "pid": m.get("pid"),
                    # carry the dead peer's host so a
                    # survivor's watchdog only trusts a LOCAL /proc liveness
                    # probe (a remote pid is unprobeable -> stays fail-closed).
                    "hostname": m.get("hostname"),
                    "t_verdict_ms": time.time() * 1000.0,
                    "detect_ms": stalled * 1000.0,
                }
                if os.environ.get("MENDSET_DEVICE_HEALTH") == "1":
                    from ghostserve.device_health import current_status
                    observation = _read_json_key(store, f"device_health:{r}")
                    device = current_status(observation, m, r, fd_launch_id, time.time())
                    payload["device_status"] = device
                    payload["worker_status"] = "exited" if fast_fire is not None else "heartbeat_stall"
                    payload["gpu_uuid"] = m.get("gpu_uuid")
                if fast_fire is not None:
                    payload["via"] = "fast_death"
                    payload["report_evidence"] = fast_fire
                    fast_pending.pop(r, None)
                    print(f"[coordinator] [E37_FASTDEATH] fast verdict "
                          f"cp={r} observed="
                          f"{fast_fire.get('observed_state')} "
                          f"hb_stall_ms={stalled * 1000:.0f}", flush=True)
                if multimodel:
                    payload["instance"] = (
                        promo["instance"] if promo is not None
                        else m.get("instance"))
                    payload["model"] = m.get("serves_model")
                if multifault:
                    _publish_multifault_verdict(
                        store, meta, world, last_adv, now, debounce_s,
                        dead_already, r, payload, m, promo,
                        inst_state, inst_gen, consumed, promotions,
                        reserved, headroom, gen, _vkey)
                    continue
                if role == "active" and phase == 1:
                    if multimodel:
                        # the decider must NEVER
                        # kill the detector thread - any failure publishes a
                        # fail-closed verdict (chosen_cp_rank=-1) instead.
                        try:
                            _decide_and_augment(store, meta, world, last_adv,
                                                now, debounce_s, dead_already,
                                                r, payload, m)
                        except Exception as e:  # noqa: BLE001
                            payload.update({
                                "chosen_cp_rank": -1,
                                "chosen_instance": None,
                                "model_to_load": None,
                                "reason": f"decider error: {e}",
                                "rejected": [],
                            })
                            print(f"[coordinator] [E28_DECIDER] ERROR "
                                  f"(fail-closed -1): {e}", flush=True)
                    store.set("death_verdict", json.dumps(payload))
                    phase = 2
                    # the spare shard that grows in to replace
                    # this dead active rank is EXPECTED to go heartbeat-silent
                    # (its beats are GIL-starved by the reform/resume/serve work
                    # - and STAY starved for the rest of the launch once it
                    # serves), so it cannot be reliably HB-monitored. Exclude it
                    # from death detection so that expected silence is never
                    # misread as a second fault. A genuine promoted-spare death
                    # is caught IN-BAND (resume per-step ack timeout + NCCL
                    # rendezvous); the recovery collectives' async-error abort
                    # is the pre-existing residual (documented). Rules:
                    #  - gate on mode (passed by the launcher) and
                    #    NEVER suppress a candidate when the decider fail-closed
                    #    (chosen_cp_rank < 0); exclude EXACTLY the promoted spare
                    #    (the decider's chosen_cp_rank if present, else the
                    #    spare shadowing the dead active's tp_rank), so
                    #    a co-located other-model/other-instance spare is never
                    #    silenced.
                    # Gate default-OFF: EXPLICITLY require mode
                    # (GHOSTSERVE_E37=1, inherited from the step env that
                    # ghostserve_start_singlestep.sh emits for topologies),
                    # so a legacy armed deployment never receives this
                    # exclusion. Never
                    # suppress a candidate when the decider fail-closed
                    # (chosen_cp_rank < 0); exclude EXACTLY the promoted spare
                    # (the decider's chosen_cp_rank if present, else the
                    # spare shadowing the dead active's tp_rank +
                    # serves_model). The promoted spare stays HB-starved once it
                    # serves, so it cannot be HB-monitored; a real death is
                    # caught in-band (resume ack timeout) - the recovery-
                    # collective async-error abort is the residual.
                    _chosen = payload.get("chosen_cp_rank", None)
                    if (os.environ.get("GHOSTSERVE_E37") == "1"
                            and not (_chosen is not None and int(_chosen) < 0)):
                        if _chosen is not None:
                            _excl = [int(_chosen)]
                        else:
                            _dtp = int(payload.get("dead_tp_rank", -1))
                            _dmodel = (meta.get(r, {}) or {}).get("serves_model")
                            _excl = [c for c, mm in meta.items()
                                     if mm.get("role") == "spare"
                                     and int(mm.get("tp_rank", -99)) == _dtp
                                     and mm.get("serves_model") == _dmodel]
                        for _cp in _excl:
                            if _cp not in dead_already:
                                dead_already.add(_cp)
                                print(f"[coordinator] [E37_PROMO] excluding "
                                      f"spare cp_rank={_cp} from death detection"
                                      f" — promoted into the grown comm "
                                      f"(perpetually HB-starved while serving; "
                                      f"a real death is caught in-band)",
                                      flush=True)
                else:
                    store.set("death_verdict_p2", json.dumps(payload))
                print(f"[coordinator] [E22_HB] DEATH VERDICT gen={gen} "
                      f"dead_cp_rank={r} dead_tp_rank={tp} role={role} "
                      f"phase={payload['phase']} detect_ms={stalled * 1000:.0f}",
                      flush=True)
        time.sleep(poll_s)


def _publish_multifault_verdict(store, meta, world, last_adv, now, debounce_s,
                                dead_already, r, payload, m, promo,
                                inst_state, inst_gen, consumed, promotions,
                                reserved, headroom, gen, _vkey):
    """route one death through the per-instance phase machine.

    ACTIVE (or promoted) death of instance I:
      ARMED       -> decider (with pool bookkeeping) -> phase-1 verdict on
                     death_verdict:{model}; latch IN_RECOVERY; reserve VRAM.
      IN_RECOVERY -> fail-closed -1 verdict (same-instance double erasure —
                     the survivors abort explicitly, fixing the wedge).
    Non-active (true parked bystander) -> scoped p2 (record-only downstream).
    """
    role = payload["role"]
    model = payload.get("model") or m.get("serves_model") or "?"
    inst = payload.get("instance") or "?"
    if role != "active":
        store.set(_vkey(model, p2=True), json.dumps(payload))
        print(f"[coordinator] [E22_HB] DEATH VERDICT gen={gen} "
              f"dead_cp_rank={r} role={role} phase=2 (scoped p2 {model})",
              flush=True)
        return
    if inst_state.get(inst, "ARMED") == "IN_RECOVERY":
        payload.update({
            "chosen_cp_rank": -1,
            "chosen_instance": None,
            "model_to_load": None,
            "reason": (f"in_recovery (same-instance double erasure, "
                       f"fail-closed; instance {inst} gen "
                       f"{inst_gen.get(inst)})"),
            "rejected": [],
        })
        store.set(_vkey(model), json.dumps(payload))
        print(f"[coordinator] [E29_LATCH] gen={gen} instance={inst} second "
              f"death while IN_RECOVERY — fail-closed -1 verdict", flush=True)
        return
    # a REPEAT death of the same logical rank has no parked shard left
    # (fixed-rank shadowing; the shadow was consumed by the earlier
    # promotion) - the decider discovers this via `consumed`. For a promoted
    # member's death, the audit line must name the ACTIVE identity it served
    # (dead=X:tpN), not its stale pool identity - pass a promo-corrected meta.
    m_eff = m
    if promo is not None:
        m_eff = dict(m)
        m_eff["instance"] = promo["instance"]
        m_eff["serves_model"] = payload.get("model") or m.get("serves_model")
    try:
        _decide_and_augment(store, meta, world, last_adv, now, debounce_s,
                            dead_already, r, payload, m_eff,
                            consumed=consumed, reserved=reserved,
                            headroom=headroom, promotions=promotions)
    except Exception as e:  # noqa: BLE001
        payload.update({
            "chosen_cp_rank": -1, "chosen_instance": None,
            "model_to_load": None, "reason": f"decider error: {e}",
            "rejected": [],
        })
        print(f"[coordinator] [E28_DECIDER] ERROR (fail-closed -1): {e}",
              flush=True)
    store.set(_vkey(model), json.dumps(payload))
    chosen = int(payload.get("chosen_cp_rank", -1))
    if chosen >= 0:
        inst_state[inst] = "IN_RECOVERY"
        inst_gen[inst] = gen
        consumed.add(chosen)
        cm = meta.get(chosen, {}) or {}
        g_phys = cm.get("phys_gpu")
        if g_phys is not None:
            shard = int(cm.get("shard_bytes") or _shard_bytes_fallback(cm))
            reserved[int(g_phys)] = (
                reserved.get(int(g_phys), 0) + shard + headroom)
    print(f"[coordinator] [E22_HB] DEATH VERDICT gen={gen} "
          f"dead_cp_rank={r} dead_tp_rank={payload['dead_tp_rank']} "
          f"role=active phase=1 instance={inst} chosen={chosen} "
          f"detect_ms={payload['detect_ms']:.0f} (scoped {model})",
          flush=True)


def _decide_and_augment(store, meta, world, last_adv, now, debounce_s,
                        dead_already, r, payload, m,
                        consumed=None, reserved=None, headroom=0,
                        promotions=None):
    """run the decider over FRESH meta re-reads and merge the choice into
    the verdict payload (the loop's meta{} cache is
    read-once, but spares REPUBLISH meta — parked_ready/tier/evict_failed —
    after warmup+eviction; decide from fresh store reads, check-then-get,
    falling back to the cache).

    multifault kwargs: `consumed` cp ranks are ineligible (already
    allocated/promoted this launch); `reserved`/`headroom` implement the
    pure-bookkeeping VRAM check (never a live NVML
    re-query) — a candidate whose physical GPU has insufficient
    park_free - reserved for its shard + serving headroom is `contended`;
    `promotions` exempts promoted members from sibling-health scans."""
    from ghostserve.decider import decide_spare, format_audit_line
    metas_int = {}
    for rr in range(world):
        mk = f"meta:{rr}"
        try:
            if store.check([mk]):
                metas_int[rr] = json.loads(store.get(mk).decode())
            elif rr in meta:
                metas_int[rr] = meta[rr]
        except Exception:  # noqa: BLE001
            if rr in meta:
                metas_int[rr] = meta[rr]
    freshness = {
        rr: (last_adv.get(rr) is not None and now - last_adv[rr] < debounce_s)
        for rr in range(world)
    }
    contended = {}
    if consumed is not None and reserved is not None:
        for rr, mm in metas_int.items():
            if (mm or {}).get("role") != "spare" or rr in consumed:
                continue
            g_phys = mm.get("phys_gpu")
            if g_phys is None:
                continue
            free = mm.get("park_free_bytes")
            shard = int(mm.get("shard_bytes") or _shard_bytes_fallback(mm))
            need = shard + int(headroom)
            rsv = int(reserved.get(int(g_phys), 0))
            if free is None:
                # FAIL CLOSED on missing headroom data - 
                # a co-promotion must never be admitted blind. Only bites
                # when the GPU already carries a reservation.
                if rsv > 0:
                    contended[rr] = (
                        f"pool GPU {g_phys} contended (no park_free_bytes "
                        f"published; refusing blind co-promotion)")
                continue
            avail = int(free) - rsv
            if avail < need:
                contended[rr] = (
                    f"pool GPU {g_phys} contended (VRAM bookkeeping: "
                    f"avail {avail // (1 << 20)}MB < need "
                    f"{need // (1 << 20)}MB)")
            elif rsv > 0:
                # make ADMITTED co-promotions auditable too.
                print(f"[coordinator] [E29_HEADROOM] cp{rr} gpu{g_phys} "
                      f"co-promotion admitted: avail {avail // (1 << 20)}MB "
                      f">= need {need // (1 << 20)}MB "
                      f"(park_free {int(free) // (1 << 20)}MB - reserved "
                      f"{rsv // (1 << 20)}MB)", flush=True)
    choice = decide_spare(
        metas_int, set(dead_already), freshness,
        dead_cp=r, dead_tp=payload["dead_tp_rank"],
        dead_model=m.get("serves_model") or "",
        dead_instance=m.get("instance") or "",
        consumed=(consumed or frozenset()),
        contended=contended,
        recovery_evidence=(payload if "device_status" in payload else None),
        promoted=(set(promotions.keys()) if promotions else frozenset()),
    )
    payload.update(choice)
    host_of = {rr: str(v.get("hostname", "?")).split(".")[0]
               for rr, v in metas_int.items()}
    print(format_audit_line(
        m.get("instance") or "?", payload["dead_tp_rank"],
        m.get("serves_model") or "?", choice, host_of,
    ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("GHOSTSERVE_CP_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("GHOSTSERVE_CP_PORT", "29800")))
    ap.add_argument("--world", type=int,
                    default=int(os.environ.get("GHOSTSERVE_CP_WORLD", "4")))
    ap.add_argument("--out", default="logs/E22_D2step1/world_map.json")
    ap.add_argument("--refresh", type=float, default=2.0)
    args = ap.parse_args()

    print(f"[coordinator] TCPStore master {args.host}:{args.port} world={args.world}",
          flush=True)
    coord = Coordinator(args.host, args.port, args.world)

    # Blocks until all `world` members have reported a heartbeat, then writes.
    out = coord.write_world_map(args.out)
    print("[coordinator] WORLD MAP:", flush=True)
    print(Coordinator.format_world_map(out["members"]), flush=True)
    print(f"[coordinator] wrote {args.out} "
          f"({len(out['members'])}/{args.world} members)", flush=True)

    # real-fault: heartbeat death detection (env-gated; default
    # OFF so the proven cooperative stack is unchanged when unset).
    dead_shared: set = set()
    if os.environ.get("GHOSTSERVE_HB_AUTOTRIGGER", "0") == "1":
        debounce = float(os.environ.get("GHOSTSERVE_HB_DEBOUNCE_S", "1.5"))
        t = threading.Thread(
            target=detection_loop, args=(coord, args.world, debounce),
            kwargs={"dead_shared": dead_shared},
            daemon=True, name="gs-hb-detector",
        )
        t.start()

    multimodel = os.environ.get("GHOSTSERVE_MULTIMODEL", "0") == "1"
    while True:
        time.sleep(args.refresh)
        try:
            coord.write_world_map(args.out, timeout=1.0, skip_if_partial=True,
                                  dead=dead_shared if multimodel else None)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
