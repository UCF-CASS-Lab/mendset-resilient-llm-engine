"""Exercise allocation lifetime and restart acceptance without loading a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mendset.anchor import AllocationOwner, metadata_view
from mendset.page_table import reserve_order, verify_restart


class LocalOwner(AllocationOwner):
    """CPU stand-in for the owner transport; run the production storage binding."""

    def __init__(self):
        self.banks = {}
        self.config = ("test",)
        self.receipts = {}

    def request(self, op, bank, **fields):
        if op == "commit_bank":
            return {}
        if op == "create_bank":
            self.banks[bank] = (
                fields["schema"],
                [torch.empty(n, dtype=torch.uint8) for n in fields["sizes"]],
            )
        if bank not in self.banks:
            return {"missing": True}
        schema, buffers = self.banks[bank]
        if schema != fields["schema"]:
            raise ValueError("layout changed")
        return {"handles": buffers, "token": bank}

    def map_handles(self, handles):
        return handles


class RestartTests(unittest.TestCase):
    def test_metadata_view_excludes_shards(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in (
                "config.json",
                "tokenizer.json",
                "model-01.safetensors",
                "weights.bin",
            ):
                (root / name).write_bytes(b"fixture")
            view = Path(metadata_view(root, root / "metadata"))
            self.assertEqual(
                {p.name for p in view.iterdir()}, {"config.json", "tokenizer.json"}
            )

    @patch("torch.cuda.synchronize")
    def test_seed_then_reopen_without_checkpoint_loader(self, synchronize):
        owner = LocalOwner()
        data = torch.zeros(10)
        views = {"base": data, "slice": data[2::2]}

        def load():
            data.copy_(torch.arange(10))
            return views

        owner.attach("inputs", views, seed=load)
        owner.attach("weights", views)
        replacement = torch.zeros_like(data)
        new = {"base": replacement, "slice": replacement[2::2]}
        owner.attach("inputs", new, seed=lambda: self.fail("read checkpoint twice"))
        self.assertEqual(new["base"].tolist(), list(range(10)))
        owner.attach("weights", new)
        self.assertEqual(new["base"].data_ptr(), data.data_ptr())
        self.assertEqual(new["slice"].data_ptr(), views["slice"].data_ptr())
        self.assertEqual(owner.receipts["weights"]["storages"], 1)
        self.assertTrue(owner.receipts["weights"]["reused"])

    @patch("torch.cuda.synchronize")
    def test_live_pages_survive_and_reject_layout_change(self, synchronize):
        owner = LocalOwner()
        first = torch.zeros(10)
        owner.attach("pages", {"layer": first})
        first[5] = 91
        second = torch.zeros_like(first)
        owner.attach("pages", {"layer": second})
        self.assertEqual(second[5].item(), 91)
        self.assertEqual(first.data_ptr(), second.data_ptr())
        with self.assertRaises(ValueError):
            owner.attach("pages", {"layer": second[:3]})

    def test_restart_receipt_requires_same_bank_generations_and_new_worker(self):
        from copy import deepcopy

        old = dict(
            pid=10,
            start=1,
            gpu="gpu",
            rank=0,
            host="node",
            allocation_owner="owner",
            banks={
                k: dict(reused=False, bytes=16, storages=1, generation=k)
                for k in ("inputs", "weights", "pages")
            },
        )
        new = deepcopy(old)
        new.update(pid=11, start=2, metadata_only=True)
        for bank in new["banks"].values():
            bank["reused"] = True
        receipt = dict(previous=[old], replacements=[new], reused=[True])
        verify_restart(receipt)
        new["banks"]["pages"]["generation"] = "other allocation"
        with self.assertRaises(ValueError):
            verify_restart(receipt)

    def test_physical_page_order_and_invalid_receipt(self):
        class Queue(list):
            def prepend_n(self, pages):
                self[:0] = pages

        blocks = [SimpleNamespace(id=i, ref_cnt=0, block_hash=None) for i in range(6)]
        q = Queue(blocks[1:])
        pool = SimpleNamespace(
            blocks=blocks, free_block_queue=q, get_num_free_blocks=lambda: len(q)
        )
        reserve_order(pool, [[3, 1], [5]])
        self.assertEqual([b.id for b in q], [3, 1, 5, 2, 4])
        for ids in ([[2, 2]], [[9]]):
            with self.assertRaises(ValueError):
                reserve_order(pool, ids)
        with self.assertRaises(ValueError):
            verify_restart({"previous": [{}], "replacements": [{}], "reused": [False]})


if __name__ == "__main__":
    unittest.main()
