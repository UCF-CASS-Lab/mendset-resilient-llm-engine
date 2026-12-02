"""GPU worker for the native multiprocess EngineCore recovery drill."""

import os

from vllm.v1.worker.gpu_worker import Worker

from .anchor import AllocationOwner, attach_pages, install_loader
from .kv import transfer


class ReloadWorker(Worker):
    """Use the standard checkpoint loader and fresh private KV allocations."""

    def rank_identity(self):
        return dict(rank=self.rank, pid=os.getpid(), parent=os.getppid())


class ResidentWorker(ReloadWorker):
    def load_model(self, **kwargs):
        model = os.environ["MODEL"]
        self.owner = AllocationOwner(
            os.environ["MENDSET_OWNER_DIR"],
            self.rank,
            os.environ["SLURM_JOB_ID"],
            (model, 4, "tp", True, 512),
        )
        install_loader(self.owner)
        self.vllm_config.load_config.load_format = "mendset_ipc"
        return super().load_model(**kwargs)

    def bind_resident_pages(self):
        attach_pages(self.owner, self.model_runner)
        return dict(
            rank=self.rank,
            pid=os.getpid(),
            parent=os.getppid(),
            owner=self.owner.identity,
            banks=self.owner.receipts,
        )

    def live_digest(self, length, blocks):
        return transfer(self.model_runner, length, allocated=blocks)
