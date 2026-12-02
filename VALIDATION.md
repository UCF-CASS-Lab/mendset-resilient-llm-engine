# vLLM parity and validation

The target is vLLM 0.30.0, Linux and NVIDIA B200. The legacy measurements in the first table came from HiPerGator on December 1, 2026. They predate full-weight and live-KV daemon reattachment. The 39.83-second whole-engine result is the legacy baseline.

| Model and placement | Whole-engine restart | Whole standby takeover | Single-rank replacement |
| --- | --- | --- | --- |
| GPT-OSS-120B, TP4/EP4, two hosts | 128/128, 39.83 s | 128/128, 6.58 s | 128/128, 6.94 s |
| GPT-OSS-120B, TP2/EP2, two hosts | 128/128, 41.05 s | Omitted from this run | 128/128, 5.54 s |

Each passing trial used greedy decoding and compared every output ID received by the source HTTP streaming client to uninterrupted vLLM inference. The times measure the delivery gap between tokens four and five in a single run per case. For TP4 replacement, three original worker processes survived and one worker on the other host reconstructed the missing share. All four workers returned all 512 allocatable KV blocks (8,192 token slots per rank). Original per-job artifacts are in `work/run-<job>/` on HiPerGator. [Machine-readable measurements](validation/b200.json)

For GPT-OSS-120B TP4, three warm requests per mode averaged 27.06 output tokens/s with protection off and 16.39 with protection on. Median time to first token was 147.02 ms and 190.94 ms, respectively. Both paths use the Mendset controller. These figures cover a single client and short prompts. The SGLang release reports higher throughput on its reference workload.

Both Kubernetes overlays render. The packaged GPT-OSS TP2/EP2 engine passed all three 128-token recovery paths on two B200 hosts under Apptainer. This validates the image built in that job. Subsequent source changes require rebuilding the image.

## Daemon restart checks

The daemon restart drill completed on one HiPerGator node with four B200 GPUs. After the client received token four, the drill killed all four active GPT-OSS-120B workers. Each replacement attached to its surviving daemon's weight and live KV allocations on the same GPU. All 128 streamed token IDs matched uninterrupted greedy decoding. The client waited **45.0529 seconds** between tokens four and five. [Machine-readable result](validation/anchor-b200.json)

Stopping and initializing the replacement workers took 43.6020 seconds. Within initialization, vLLM reported 16.59 seconds for profiling, cache setup and model warmup. Restoring the request cursor took 0.0999 seconds. The legacy TP4 whole-engine trial recorded 39.8283 seconds on a different allocation. Each result represents one trial.

The HiPerGator CPU suite passed all 123 tests. A separate NVIDIA L4 component test allocated three 1,028-byte CUDA buffers in the per-rank owner. After the first worker was killed with SIGKILL, a new worker on the same device reopened the input, weight and page banks with the same owner and generation IDs, skipped its seed callback, and read the original page value. This test used synthetic tensors and measured no LLM output latency.

## Native EngineCore crash

On December 1, 2026, the HiPerGator drill ran the approved local GPT-OSS-120B in eager TP4/EP4 on four B200s. A dedicated process hosted vLLM's EngineCore and native multiprocess executor. After the fourth token, the Python streaming client saved the scheduler cursor and signaled only that process with SIGKILL. All four child workers exited. A replacement core launched four new workers, reopened all three daemon-owned CUDA banks on every rank, reclaimed the same physical KV blocks, and verified each rank's live KV digest before decode. All 128 token IDs matched uninterrupted greedy generation.

The client observed **55.5676 seconds** between tokens four and five over the local process pipe. Launching the replacement core through worker readiness took 52.3691 seconds, including 15.41 seconds of vLLM profiling, cache setup and warmup. Request restoration and KV verification took 0.0565 seconds. This single trial exercises the dedicated native drill. The HTTP service uses its existing external-launcher topology. Python's resource tracker reported five shared-memory objects for cleanup at job shutdown.

Run from the repository root with `sbatch scripts/core-crash.sbatch`. [Recorded measurement and worker PIDs](validation/native-core-b200.json)

### Same-allocation reload versus reuse

One allocation hosted both native core-crash trials on the same four B200s, using the same GPT-OSS-120B prompt, greedy settings, client and injection point. The reload trial ran first with the standard vLLM checkpoint loader, fresh private KV allocations and prefix caching disabled. Filesystem caches were left intact. Both modes generated identical uninterrupted reference token IDs.

| Native recovery path | Matching IDs | First differing output token | Replacement launch | Client gap from token 4 to 5 |
| --- | ---: | ---: | ---: | ---: |
| Reload checkpoint and recompute KV | 117/128 | 118 | 50.69 s | 53.31 s |
| Reattach daemon weights and KV | 128/128 | None | 48.91 s | 51.83 s |

The baseline verified that all nine input tokens were computed on the replacement with zero cached tokens. It delivered all 128 tokens. The last eleven differed from the uninterrupted reference. The trial does not isolate the numerical cause of divergence. Reuse verified all four live KV hashes before continuing. The 1.49 s difference is a single paired observation with a short prefix. An earlier baseline attempt stopped at a token-equality assertion before saving latency.

Run the pair with `sbatch --export=ALL,MENDSET_CORE_COMPARE=1 scripts/core-crash.sbatch`. The job writes `core-crash-reload.json` and `core-crash.json` under `work/core-<job>/`. [Timings, PIDs and output hashes](validation/native-core-comparison-b200.json)

## Coverage outside the primary release drill

- Optional decode CUDA graphs with chunked prefill passed all three GPT-OSS TP2/EP2 drills. Each recovered from an interruption during prefill of a 192-token prompt and matched all 128 generated tokens. Full-cohort communicator teardown resolved an earlier rank-regroup timeout. Eager mode is the default.
- The source process-monitor and memory-owner mechanisms are integrated. Physical GPU failure, loss of a whole source node, multiple simultaneous missing shares, and controller failure have no passing end-to-end test here.
- The serving endpoint accepts concurrent clients and can group compatible requests across DP attention ranks. Native continuous batching within a TP group, shared multi-model spare scheduling, and the original 512K/1M workload and paper baseline matrix still need engineering and validation.
- The port includes container and Kubernetes launchers. A live GPU-enabled Kubernetes run requires a configured cluster. GPT-OSS TP2 with a cold standby passed all three recovery paths. Both ranks reported 48 cached tokens on a repeated 64-token prompt. [Additional B200 results](validation/additional-b200.json)
