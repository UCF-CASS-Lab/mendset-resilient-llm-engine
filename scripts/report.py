"""Summarize a completed drill from its private results directory."""

import argparse
import hashlib
import json
from pathlib import Path


def summarize(root):
    def read(name):
        return json.loads((root / f"{name}.json").read_text())

    out = {"run": root.name, "trials": {}}
    baseline = (
        read("baseline")["output_ids"] if (root / "baseline.json").exists() else None
    )
    for fault in ("engine", "standby", "rank"):
        if not (root / f"{fault}-result.json").exists():
            continue
        result = read(f"{fault}-result")
        sample = result["sample"]
        ids = sample["output_ids"]
        if baseline is None:
            baseline = ids
        if ids != baseline or len(ids) != sample["tokens"]:
            raise ValueError(f"{fault} output IDs differ from reference")
        out["trials"][fault] = {
            "tokens": len(ids),
            "output_ids_sha256": hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest(),
            "ttft_s": round(sample["ttft_s"], 4),
            "free_blocks_per_rank": result["idle_blocks"],
        }
    if not out["trials"]:
        raise ValueError("no completed recovery trials found")
    if (root / "reuse.json").exists():
        out["reused_kv_on_restart"] = read("reuse")["reused"]
    if (root / "replacement.json").exists() and "rank" in out["trials"]:
        r = read("replacement")
        out["replacement"] = {
            "rank": r["joined"]["rank"],
            "cross_host": r["joined"]["host"] != r["retired"]["identity"]["host"],
            "survivors": len(r["survivors"]),
            "layer_records": r["records"],
        }
    for name in ("prefix-result", "unparked"):
        if (root / f"{name}.json").exists():
            out[name] = read(name)
    if (root / "dp-result.json").exists():
        batch = read("dp-result")
        out["distinct_dp_batch"] = {
            "prompt_lengths": list(map(len, batch["prompts"])),
            "generated_per_request": len(batch["steps"]),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
