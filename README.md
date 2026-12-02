# Mendset Resilient LLM Engine

Mendset serves GPT-OSS-120B with vLLM and keeps a client's generation request alive across GPU worker crashes. The HTTP controller owns the connection and tracks which tokens the client has received. A replacement worker can reopen weights and live key-value (KV) cache on a healthy GPU. With a second host, Mendset can also replace a failed rank or move the request to a warm standby group.

## Quick start

Use a Linux host with Python 3.12, a CUDA environment compatible with vLLM 0.30.0, and a locally provisioned GPT-OSS-120B checkpoint matching the [model configuration check](mendset/models.py). The single-host example uses four visible GPUs in logical rank order. The verified hardware is NVIDIA B200.

From the repository root, install the package and start the server. Set `MODEL` to your checkpoint directory.

```bash
python3 -m pip install -e '.[test]'
export MODEL=/path/to/gpt-oss-120b
export MENDSET_RESULTS="$PWD/work"
export MENDSET_RUN_ID="serve-$(date +%s)"
mkdir -p "$MENDSET_RESULTS"
MENDSET_GROUPS=1 MENDSET_GROUP=0 bash deploy/launch.sh serve
```

From a second terminal, check readiness and stream a request.

```bash
curl --fail http://localhost:30000/health
curl -N http://localhost:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":32},"stream":true}'
```

`POST /generate` accepts either `text` or `input_ids` and uses greedy decoding. Each server-sent event carries cumulative `output_ids`. Text requests also return decoded text. The stream ends with `data: [DONE]`. Omit `stream` to receive one JSON response.

## Recovery modes

| Mode | What happens to an interrupted request |
| --- | --- |
| Same-device restart | A daemon on each rank keeps the model weights and live KV pages allocated. Replacement workers reconnect through CUDA IPC, reclaim the committed page IDs, and verify the KV contents before resuming. |
| Single-rank replacement | Healthy ranks keep running in the group. A spare rank reconstructs the missing KV share from the surviving shares and XOR parity, verifies it, and joins the group. |
| Full standby takeover | A second group with the model already loaded restores the committed request and continues generation. |
| Replay | The controller can reconstruct the request from its prompt and acknowledged output when the retained state cannot be verified. |

Same-device reuse requires eager execution with prefix retention disabled and either hot or cold spares. Each owner retains both the loader inputs and the weights prepared for inference, which costs GPU memory. A new worker still initializes vLLM and warms its kernels before attaching the live KV pages.

For cross-host recovery, install the package on both hosts and expose the same model path, shared results directory and fresh run ID to both. Allow network connectivity between the hosts. Run the following commands on their respective hosts with the same rank count. The launcher creates a private node-local directory for each host's CUDA owner sockets.

```bash
# Active host
MENDSET_GROUPS=2 MENDSET_GROUP=0 bash deploy/launch.sh serve

# Standby host
MENDSET_GROUPS=2 MENDSET_GROUP=1 bash deploy/launch.sh serve
```

## Configuration

| Setting | Purpose |
| --- | --- |
| `MENDSET_WIDTH`, `MENDSET_PARALLEL` | Ranks per host (default 4) and parallel mode. The GPU measurements use `tp`. |
| `MENDSET_CONTEXT`, `MENDSET_PREFILL_CHUNK` | Maximum context length and maximum tokens per prefill step. The launcher defaults to a 512-token context. |
| `MENDSET_RECOVERY` | Prefer `rank` (default), `standby`, or `replay` after a protected rank exits. |
| `MENDSET_SPARE_TIER` | Use a loaded `hot` standby (default), load a `cold` standby on demand, or use experimental host-`parked` weights. |
| `MENDSET_RESTART` | `auto` selects compatible same-device reuse. Set `legacy` to exercise the earlier restart path. |
| `MENDSET_CUDA_GRAPHS`, `MENDSET_KEEP_PREFIX` | Enable experimental decode graphs or idle prefix retention. Either option selects the legacy restart path in auto mode. |

The HTTP endpoint accepts concurrent clients. A tensor-parallel group serves one generation at a time. In data-parallel mode, compatible requests can be grouped across attention ranks. An explicit batch uses one token-ID list per rank, equal generation budgets, and `ignore_eos: true`. Its prompts must finish prefill on the same step.

## Testing and deployment

Run the CPU suite from the installed checkout with `python3 -m pytest -q`. The [Slurm scripts](scripts) provide example partitions and GPU requests. Activate your vLLM environment, export `MODEL` as an absolute path, and configure your cluster account and QoS through Slurm. Set `MENDSET_PY` to select a specific Python interpreter and `CUDA_HOME` if your environment requires it.

```bash
mkdir -p work

# HTTP restart, standby takeover, and single-rank replacement on two hosts
sbatch scripts/hpg.sbatch

# Native core crash with paired reload and reuse trials on one host
sbatch --export=ALL,MENDSET_CORE_COMPARE=1 scripts/core-crash.sbatch
```

HTTP trials write to `work/run-<job>/`. Run `python3 scripts/report.py work/run-<job>` for a summary. Paired native trials write `core-crash-reload.json` and `core-crash.json` under `work/core-<job>/`.

Build the container with `docker build -t mendset-vllm:0.1.0 .`. The [Kubernetes manifests](deploy/kubernetes) include serving and drill overlays for two GPU hosts. Both overlays render, and an earlier TP2 image passed the recovery drills under Apptainer. Live GPU Kubernetes deployment remains unverified.

## Tested scope

The validation suite covers same-device process recovery, two-host failover, chunked-prefill interruptions, and selected TP2 decode-graph and cold-standby configurations. Physical GPU failure, whole-node loss, simultaneous loss of multiple KV shares, and controller failure remain unverified. Continuous batching within a tensor-parallel group and 512K/1M-token workloads remain outside the tested scope. [Validation details](VALIDATION.md)

## License

Mendset is distributed under the Business Source License 1.1. The license specifies a change to Apache License 2.0 on November 30, 2030. [License](LICENSE) · [Notices](NOTICE)
