"""Small GPT-OSS client benchmark. One client and cumulative token streams."""
import json
import os
import statistics
import time

import requests


def measure(url, prompt, count, progress=None):
    payload = dict(input_ids=prompt, stream=True,
                   sampling_params=dict(temperature=0, max_new_tokens=count, ignore_eos=True))
    ids, arrivals = [], []
    start = time.perf_counter()
    done = False
    with requests.post(url + "/generate", json=payload, stream=True, timeout=(10, int(os.environ.get("MENDSET_CLIENT_TIMEOUT", "300")))) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if line == b"data: [DONE]":
                done = True
                break
            if not line.startswith(b"data: "):
                continue
            row = json.loads(line[6:])
            current = row["output_ids"]
            if current[:len(ids)] != ids or len(current) > count:
                raise ValueError("stream rewrote acknowledged token positions")
            if len(current) > len(ids):
                now = time.perf_counter()
                arrivals.append(dict(tokens=len(current), elapsed_s=now-start, wall_s=time.time()))
                ids = current
                if progress:
                    progress(len(ids))
    if not done or len(ids) != count:
        raise RuntimeError(f"incomplete stream: {len(ids)}/{count}, done={done}")
    elapsed = time.perf_counter() - start
    return dict(tokens=len(ids), output_ids=ids, elapsed_s=elapsed, ttft_s=arrivals[0]["elapsed_s"],
                arrivals=arrivals)


def steady(url):
    prompt = [976, 9029, 328, 10128, 382]
    measure(url, prompt, 128)
    samples = [measure(url, prompt, 128) for _ in range(3)]
    return dict(requests=samples,
                output_tokens_per_s=sum(s["tokens"] for s in samples)/sum(s["elapsed_s"] for s in samples),
                median_ttft_ms=1000*statistics.median(s["ttft_s"] for s in samples))
