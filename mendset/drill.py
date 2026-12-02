import argparse
import json
import os
from http.server import HTTPServer
from pathlib import Path
from threading import Thread

from harness.drill.rank_memory.benchmark import measure, steady
from .checkpoint import record
from .serve import handler_for
from .service import Service


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("model")
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--groups", type=int, choices=[1, 2], default=2)
    p.add_argument("--port", type=int, default=29500)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--prompt-tokens", type=int)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--faults", nargs="+", choices=("engine", "standby", "rank"))
    p.add_argument("--fault-after", type=int, default=0)
    p.add_argument("--interval", type=int, default=4)
    a = p.parse_args()
    faults = a.faults or (
        ["engine", "standby", "rank"] if a.groups == 2 else ["engine"]
    )
    if len(faults) != len(set(faults)) or ("rank" in faults and faults[-1] != "rank"):
        p.error("choose distinct faults and run rank replacement last")
    if a.groups == 1 and faults != ["engine"]:
        p.error("remote recovery requires two hosts")
    from .models import approved_model

    a.model = approved_model(a.model)
    from transformers import AutoTokenizer

    prompt = AutoTokenizer.from_pretrained(a.model, local_files_only=True).encode(
        "The capital of France is"
    )
    if a.prompt_tokens:
        prompt = (prompt * ((a.prompt_tokens + len(prompt) - 1) // len(prompt)))[
            : a.prompt_tokens
        ]
    engine = Service(
        a.directory, a.width, a.groups, a.model, context=a.context, port=a.port
    )
    options = {"protected": False, "interval": a.interval}
    server = HTTPServer(
        ("127.0.0.1", 0), handler_for(engine, engine.context, options.copy)
    )
    thread = Thread(target=server.serve_forever)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        import requests

        health = requests.get(url + "/health", timeout=5)
        health.raise_for_status()
        response = requests.post(
            url + "/generate",
            json={
                "text": "Name one planet.",
                "sampling_params": {"max_new_tokens": 8, "temperature": 0},
            },
            timeout=180,
        )
        response.raise_for_status()
        text_result = response.json()
        if not 0 < text_result["meta_info"]["completion_tokens"] <= 8:
            raise AssertionError("text completion did not generate tokens")
        record(a.directory / "text-result.json", text_result)
        baseline = measure(url, prompt, a.tokens)["output_ids"]
        record(
            a.directory / "baseline.json", {"prompt": prompt, "output_ids": baseline}
        )
        if os.environ.get("MENDSET_KEEP_PREFIX") == "1":
            repeated = measure(url, prompt, a.tokens)["output_ids"]
            hits = engine.call(engine.active, "prefix_hit")
            if repeated != baseline or min(hits) <= 0:
                raise AssertionError(f"repeat request did not reuse its prefix: {hits}")
            record(a.directory / "prefix-result.json", {"cached_tokens": hits})
        if a.benchmark:
            metrics = {"ordinary": steady(url)}
            options["protected"] = True
            metrics["protected"] = steady(url)
            record(a.directory / "benchmark.json", metrics)
        options["protected"] = True
        if all(engine.identities[m].get("dp") for m in engine.active):
            # Send a distinct request to each DP attention rank. This also
            # checks zero-padded XOR coding across different local KV sizes.
            prompts = [prompt + prompt[:r] for r in range(a.width)]
            reference = list(engine.stream(prompts, 12, protected=False))
            restored = list(engine.stream(prompts, 12, fault="engine"))
            if restored != reference:
                raise AssertionError("DP batch recovery changed an output stream")
            record(
                a.directory / "dp-result.json", dict(prompts=prompts, steps=restored)
            )
        for fault in faults:
            options["fault"] = fault
            options["fault_after"] = a.fault_after
            options["rank"] = min(2, a.width - 1)
            sample = measure(url, prompt, a.tokens)
            if sample["output_ids"] != baseline:
                raise AssertionError(f"{fault} recovery changed output")
            if fault == "engine" and any(
                "banks" in engine.identities[m] for m in engine.active
            ):
                from .page_table import verify_restart

                verify_restart(json.loads((a.directory / "reuse.json").read_text()))
            pools = engine.call(engine.active, "idle_pool")
            record(
                a.directory / f"{fault}-result.json",
                dict(
                    sample=sample,
                    idle_blocks=pools,
                    members=[engine.identities[m] for m in engine.active],
                ),
            )
            if fault == "standby" and fault != faults[-1]:
                # The failed device was simulated; restart the retired cohort
                # between test requests to provide the next trial's warm spare.
                engine.rearm()
            print(f"PASS {fault} recovery, {len(baseline)} matching tokens", flush=True)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
