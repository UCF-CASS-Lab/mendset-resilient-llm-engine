"""One controller owns the stream cursor across vLLM process incarnations."""

from multiprocessing.connection import Listener, wait
import os
from pathlib import Path
import secrets
import socket
import shutil
import time

from .checkpoint import commit, put, rank_value, record


class RankFault(RuntimeError):
    def __init__(self, message, member=None):
        super().__init__(message)
        self.member = member


class Service:
    def __init__(self, root, width, groups, model, context=512, ep=True, port=29500):
        from .models import approved_model

        model = approved_model(model)
        self.root = Path(root)
        self.width, self.model, self.context, self.ep = width, model, context, ep
        self.recovery_mode = os.environ.get("MENDSET_RECOVERY", "rank")
        if self.recovery_mode not in ("rank", "standby", "replay"):
            raise ValueError("MENDSET_RECOVERY must be rank, standby or replay")
        self.spare_tier = os.environ.get("MENDSET_SPARE_TIER", "hot")
        if self.spare_tier not in ("hot", "parked", "cold"):
            raise ValueError("MENDSET_SPARE_TIER must be hot, parked or cold")
        self.previous_epoch = None
        self.parity = None
        self.seq, self.port = 0, port
        self.peers, self.hosts, self.identities = {}, {}, {}
        self.active = [(0, r) for r in range(width)]
        self.spare = [(1, r) for r in range(width)] if groups == 2 else []
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        key = secrets.token_bytes(32)
        host = socket.gethostbyname(socket.gethostname())
        with Listener((host, 0), authkey=key, backlog=width * groups) as listener:
            record(
                self.root / "listener.json",
                dict(host=host, port=listener.address[1], key=key.hex()),
            )
            while len(self.peers) < width * groups:
                peer = listener.accept()
                group, rank, node = peer.recv()
                member = (group, rank)
                if member not in self.active + self.spare or member in self.peers:
                    peer.close()
                    raise ValueError("unexpected rank registration")
                self.peers[member], self.hosts[member] = peer, node
        members = self.active + (self.spare if self.spare_tier != "cold" else [])
        ports = {0: self.port + 1, 1: self.port + 2}
        self.port += 2
        try:
            ids = self.call(
                members,
                "init",
                lambda m: (
                    self.model,
                    self.width,
                    m[1],
                    str(self.root),
                    self.hosts[(m[0], 0)],
                    ports[m[0]],
                    self.context,
                    self.ep,
                ),
                timeout=900,
            )
            self.identities.update(zip(members, ids, strict=True))
            if self.spare and self.spare_tier == "parked":
                self.park_spares()
        except BaseException:
            self.close()
            raise

    def call(self, cohort, op, args=lambda member: (), timeout=300):
        self.seq += 1
        pending = {}
        for member in cohort:
            peer = self.peers[member]
            peer.send((self.seq, op, args(member)))
            pending[peer] = member
        deadline = time.monotonic() + timeout
        results = {}
        while pending:
            ready = wait(pending, timeout=max(0, deadline - time.monotonic()))
            if not ready:
                raise RankFault(f"{op} timed out on {list(pending.values())}")
            for peer in ready:
                ident, ok, value = peer.recv()
                if ident is None:
                    if op in ("probe", "kill", "stop", "init"):
                        continue
                    raise RankFault(value, pending[peer])
                if ident != self.seq:
                    continue
                member = pending.pop(peer)
                if not ok:
                    raise RankFault(f"{member} {op}: {value}", member)
                results[member] = value
        return [results[m] for m in cohort]

    def start(self, cohort):
        self.port += 1
        ids = self.call(
            cohort,
            "init",
            lambda m: (
                self.model,
                self.width,
                m[1],
                str(self.root),
                self.hosts[cohort[0]],
                self.port,
                self.context,
                self.ep,
            ),
            timeout=900,
        )
        self.identities.update(zip(cohort, ids, strict=True))

    def park_spares(self):
        receipts = self.call(self.spare, "park", timeout=900)
        record(self.root / "parked.json", receipts)

    def ready_spares(self):
        if self.spare_tier == "cold":
            self.start(self.spare)
        elif self.spare_tier == "parked":
            receipts = self.call(self.spare, "unpark", timeout=900)
            record(self.root / "unparked.json", receipts)

    def rearm(self):
        self.spare = self.retired
        if self.spare_tier != "cold":
            self.start(self.spare)
            if self.spare_tier == "parked":
                self.park_spares()

    def check_exits(self):
        for member in self.active:
            peer = self.peers[member]
            if peer.poll(0):
                ident, ok, value = peer.recv()
                if ident is None and not ok:
                    raise RankFault(value, member)

    def advance(self, n, multiple=False):
        self.check_exits()
        results = self.call(self.active, "advance", lambda m: (n,))
        if multiple:
            if any(len(row) != n for row in results):
                raise ValueError("DP ranks returned different token counts")
            return list(zip(*results, strict=True))
        if any(other != results[0] for other in results[1:]) or len(results[0]) != n:
            raise RuntimeError("tensor-parallel ranks disagree on the token stream")
        return results[0]

    def checkpoint(self, tokens, computed):
        epoch = str(time.time_ns())
        path = self.root / epoch
        path.mkdir()
        hashes = self.call(
            self.active,
            "capture",
            lambda m: (epoch, rank_value(computed, m[1], isinstance(computed, list))),
        )
        manifest = commit(
            path, [self.identities[m] for m in self.active], tokens, computed
        )
        if manifest["hashes"] != hashes:
            raise ValueError("checkpoint differs from worker digests")
        # Keep the parity in controller RAM and release transient transfer files.
        # The survivors must supply their actual live KV if a share disappears.
        self.parity = (path / "parity.bin").read_bytes()
        (path / "parity.bin").unlink()
        for rank in range(self.width):
            (path / f"rank-{rank}.bin").unlink()
        if self.previous_epoch:
            shutil.rmtree(self.root / self.previous_epoch)
        self.previous_epoch = epoch
        return epoch, manifest

    def release_recovery_files(self, epoch):
        path = self.root / epoch
        for rank in range(self.width):
            (path / f"rank-{rank}.bin").unlink(missing_ok=True)
        (path / "parity.bin").unlink(missing_ok=True)

    def stage_survivors(self, rank, epoch, manifest):
        survivors = [m for m in self.active if m[1] != rank]
        hashes = self.call(
            survivors,
            "export_survivor",
            lambda m: (
                epoch,
                rank_value(
                    manifest["computed"], m[1], manifest.get("layouts") is not None
                ),
            ),
        )
        if hashes != [manifest["hashes"][m[1]] for m in survivors]:
            raise ValueError("surviving KV changed since checkpoint")
        if self.previous_epoch != epoch or self.parity is None:
            raise ValueError("parity epoch differs from requested recovery")
        put(self.root / epoch / "parity.bin", self.parity)

    def take_over(self, missing, epoch, manifest, remaining):
        self.ready_spares()
        self.stage_survivors(missing, epoch, manifest)
        hashes = self.call(
            self.spare, "install", lambda m: (epoch, manifest, remaining, missing)
        )
        if hashes != manifest["hashes"]:
            raise ValueError("standby KV readback failed")
        retired = self.active
        self.call(retired, "kill")
        self.active, self.spare = self.spare, []
        record(
            self.root / "takeover.json",
            dict(
                epoch=epoch,
                missing=missing,
                members=[self.identities[m] for m in self.active],
                hashes=hashes,
                computed=manifest["computed"],
            ),
        )
        self.release_recovery_files(epoch)
        return retired

    def replace(self, rank, epoch, manifest, remaining):
        self.ready_spares()
        self.stage_survivors(rank, epoch, manifest)
        spare = self.spare[rank]
        (restored,) = self.call(
            [spare], "install", lambda m: (epoch, manifest, remaining)
        )
        if restored != manifest["hashes"][rank]:
            raise ValueError("replacement rejected the committed KV")
        # A healthy spare communicator may need every peer to release CUDA
        # graph registrations before its selected rank can join a new group.
        self.call(self.spare, "detach")
        next_group = list(self.active)
        next_group[rank] = spare
        self.port += 1
        self.call(
            next_group,
            "regroup",
            lambda m: (self.hosts[next_group[0]], self.port, epoch, manifest, rank),
        )
        observed = self.call(next_group, "attest")
        if observed != [self.identities[m] for m in next_group]:
            raise ValueError("regrouped workers differ from the committed participants")
        self.active = next_group
        self.spare = []
        self.release_recovery_files(epoch)
        return self.identities[spare]

    def restart(self, tokens, remaining, checkpoint=None):
        old_workers = [self.identities[m] for m in self.active]
        started = time.monotonic()
        self.call(self.active, "kill")
        self.start(self.active)
        initialized = time.monotonic()
        if checkpoint:
            epoch, manifest = checkpoint
            reused = self.call(
                self.active, "reuse", lambda m: (epoch, manifest, remaining)
            )
            record(
                self.root / "reuse.json",
                dict(
                    epoch=epoch,
                    reused=reused,
                    previous=old_workers,
                    replacements=[self.identities[m] for m in self.active],
                    kill_and_initialize_s=initialized - started,
                    restore_cursor_s=time.monotonic() - initialized,
                ),
            )
            if all(reused):
                return
            self.call(self.active, "discard_request")
        self.call(
            self.active,
            "begin",
            lambda m: (
                rank_value(tokens, m[1], isinstance(tokens[0], list)),
                remaining,
            ),
        )

    def stream(
        self,
        prompt,
        budget,
        interval=4,
        fault=None,
        rank=2,
        protected=True,
        stop_ids=(),
        fault_after=0,
    ):
        multiple = bool(prompt) and isinstance(prompt[0], list)
        # Each DP attention replica owns its own request and sampled tokens.
        # Keep all histories for recovery; a scalar client observes rank zero.
        if not multiple and all(self.identities[m].get("dp") for m in self.active):
            rows = [list(prompt) for _ in self.active]
            for column in self.stream(
                rows, budget, interval, fault, rank, protected, fault_after=fault_after
            ):
                token = column[0]
                yield token
                if token in stop_ids:
                    self.call(self.active, "discard_request")
                    break
            return
        prompts = prompt if multiple else [prompt]
        chunk = int(os.environ.get("MENDSET_PREFILL_CHUNK", "2048"))
        if (
            not prompts
            or any(not row or len(row) + budget > self.context for row in prompts)
            or budget < 1
            or interval < 1
            or (fault is not None and not 0 <= fault_after < budget)
        ):
            raise ValueError("invalid prompt, generation length or checkpoint interval")
        if multiple:
            if not all(self.identities[m].get("dp") for m in self.active):
                raise ValueError(
                    "per-rank prompts require a data-parallel attention group"
                )
            if (
                len(prompts) != self.width
                or len({(len(row) - 1) // chunk for row in prompts}) != 1
                or stop_ids
            ):
                raise ValueError(
                    "DP prompts must finish prefill in the same step and use ignore_eos=true"
                )
        if fault in ("rank", "standby") and (
            not self.spare or not 0 < rank < self.width
        ):
            raise ValueError("rank drill requires a warm cohort and a protected rank")
        ids = [list(row) for row in prompts] if multiple else list(prompt)
        remaining = budget
        try:
            self.call(
                self.active,
                "begin",
                lambda m: (rank_value(prompt, m[1], multiple), budget),
            )
        except RankFault:
            self.restart(ids, budget)
        prefilling = max(map(len, prompts)) > chunk
        retries = 0
        checkpoint = None
        prefill_spacing = int(
            os.environ.get("MENDSET_PREFILL_CHECKPOINT_TOKENS", chunk)
        )
        if prefill_spacing < 1:
            raise ValueError("prefill checkpoint spacing must be positive")
        last_prefill_checkpoint = None
        while remaining:
            try:
                count = min(remaining, interval)
                until_fault = fault_after - (budget - remaining)
                if fault and until_fault > 0:
                    count = min(count, until_fault)
                if prefilling:
                    self.check_exits()
                    progress = self.call(self.active, "prefill")
                    if multiple:
                        rows, computed = zip(*progress, strict=True)
                        if len({len(row) for row in rows}) != 1:
                            raise ValueError(
                                "DP prompts finished prefill at different steps"
                            )
                        step = list(zip(*rows, strict=True))
                        computed = list(computed)
                    else:
                        if any(item != progress[0] for item in progress[1:]):
                            raise ValueError("ranks disagree during prefill")
                        step, computed = progress[0]
                    count = len(step)
                else:
                    step = self.advance(count, multiple)
                    computed = (
                        [len(row) + count - 1 for row in ids]
                        if multiple
                        else len(ids) + count - 1
                    )
                ended = next(
                    (i for i, token in enumerate(step) if token in stop_ids), None
                )
                if ended is not None:
                    step = step[: ended + 1]
                    self.call(self.active, "discard_request")
                next_checkpoint = checkpoint
                pending_ids = (
                    [row + [column[r] for column in step] for r, row in enumerate(ids)]
                    if multiple
                    else ids + step
                )
                if ended is None and remaining > count and protected:
                    position = min(computed) if isinstance(computed, list) else computed
                    if (
                        step
                        or last_prefill_checkpoint is None
                        or position - last_prefill_checkpoint >= prefill_spacing
                    ):
                        next_checkpoint = self.checkpoint(pending_ids, computed)
                        last_prefill_checkpoint = position
            except RankFault as failure:
                if retries >= 2:
                    raise
                retries += 1
                member = failure.member
                promoted = False
                if (
                    self.spare
                    and member
                    and member[1] != 0
                    and checkpoint
                    and (
                        self.recovery_mode != "replay"
                        or fault in ("verify-rank", "verify-standby")
                    )
                ):
                    (verdict,) = self.call([member], "probe")
                    epoch, manifest = checkpoint
                    if (
                        not verdict["alive"]
                        and verdict["identity"] == self.identities[member]
                    ):
                        if fault == "verify-standby" or (
                            fault != "verify-rank" and self.recovery_mode == "standby"
                        ):
                            try:
                                self.retired = self.take_over(
                                    member[1], epoch, manifest, remaining
                                )
                                promoted = True
                            except (RankFault, ValueError):
                                if fault == "verify-standby":
                                    raise
                        else:
                            try:
                                new = self.replace(
                                    member[1], epoch, manifest, remaining
                                )
                            except (RankFault, ValueError):
                                if fault in ("verify-rank", "verify-standby"):
                                    raise
                            else:
                                record(
                                    self.root / "replacement.json",
                                    dict(
                                        retired=verdict,
                                        joined=new,
                                        survivors=[
                                            self.identities[m]
                                            for m in self.active
                                            if m != self.active[member[1]]
                                        ],
                                        hashes=manifest["hashes"],
                                        records=len(manifest["layout"]),
                                    ),
                                )
                                promoted = True
                if not promoted:
                    if fault in ("verify-rank", "verify-standby"):
                        raise RuntimeError(
                            "injected rank could not be replaced"
                        ) from failure
                    try:
                        self.restart(ids, remaining, checkpoint)
                    except (RankFault, ValueError):
                        if not self.spare:
                            raise
                        # If the original device cannot restart, use the remote
                        # cohort. Fence the old request before resuming its cursor.
                        self.call(self.active, "kill")
                        self.active, self.spare = self.spare, []
                        self.restart(ids, remaining)
                checkpoint = None
                last_prefill_checkpoint = None
                fault = None
                continue
            if step:
                prefilling = False
            ids = pending_ids
            remaining = 0 if ended is not None else remaining - count
            checkpoint = next_checkpoint
            record(
                self.root / "cursor.json", dict(prompt_length=len(prompt), tokens=ids)
            )
            yield from step
            if budget - remaining < fault_after:
                continue
            if remaining and fault == "engine":
                self.restart(ids, remaining, checkpoint)
                fault = None
            elif remaining and fault in ("rank", "standby"):
                epoch, manifest = checkpoint
                old = self.active[rank]
                self.call([old], "inject", lambda m: (self.identities[m],))
                if (self.root / epoch / f"rank-{rank}.bin").exists():
                    raise RuntimeError(
                        "a full copy of the missing share survived the drill"
                    )
                if not self.peers[old].poll(10):
                    raise TimeoutError(
                        "supervisor did not report injected worker death"
                    )
                fault = f"verify-{fault}"
        return

    def close(self):
        try:
            self.call(list(self.peers), "stop", timeout=20)
        finally:
            for peer in self.peers.values():
                peer.close()
