# LLM Kernel Replay Benchmark

This benchmark is a lightweight LLM/Transformer communication replay for
LEGOSIM_MICRO. It is not a full LLaMA/BERT runtime. The goal is to exercise the
gem5/Sniper-side control path and InterChiplet communication pattern for LLM
prefill/decode workloads without depending on PyTorch, CUDA, or a full model
checkpoint.

## Model

The benchmark runs one controller chiplet and three worker chiplets:

```text
(0,0): controller / runtime
(0,1): QKV projection worker
(1,0): attention + KV-cache worker
(1,1): MLP worker
```

The controller replays this simplified per-layer flow:

```text
prefill:
  QKV projection -> attention -> MLP

decode:
  QKV projection -> attention over growing KV cache -> MLP
```

Each operation sends a metadata header plus a synthetic payload to the selected
worker. The worker touches the payload to model local work and sends a synthetic
activation response back to the controller.

## Build

From `benchmark/llm_kernel_test`:

```bash
CONDA_PREFIX=/proj/xcohdstaff5/huji/conda_envs/legosim \
make SIMULATOR_ROOT=/proj/xcohdstaff5/huji/LEGOSIM_MICRO
```

The build uses `libinterchiplet_c.a` and does not require libtorch.

Compile-time parameters:

```bash
make LLM_LAYERS=4 PREFILL_TOKENS=16 DECODE_TOKENS=8 HIDDEN_SIZE=256 NUM_HEADS=8
```

Parameters:

- `LLM_LAYERS`: number of Transformer layers to replay.
- `PREFILL_TOKENS`: prompt tokens used by the prefill phase.
- `DECODE_TOKENS`: generated tokens used by the decode phase.
- `HIDDEN_SIZE`: hidden dimension used to size synthetic activations.
- `NUM_HEADS`: attention head count used to size synthetic attention traffic.
- `BYTES_PER_ELEM`: payload precision in bytes, defaulting to FP16-like `2`.

## Run

```bash
CONDA_PREFIX=/proj/xcohdstaff5/huji/conda_envs/legosim \
make SIMULATOR_ROOT=/proj/xcohdstaff5/huji/LEGOSIM_MICRO run
```

This launches `interchiplet` with `llm_kernel.yml`, which starts four Sniper
processes and then replays the resulting `bench.txt` through Popnet.

`snipersim/run-sniper` is a Python 2 script, while the `legosim` conda
environment uses Python 3.9. The YAML therefore launches Sniper through
`run_sniper_py27.sh`, which defaults to:

```text
SNIPER_PY27_ROOT=/proj/xcohdstaff5/huji/conda_envs/gem5_chips_py27
CONDA_PREFIX=/proj/xcohdstaff5/huji/conda_envs/legosim
```

Set `SNIPER_PY27_ROOT` if Sniper should use another Python 2.7 environment.

## Trace-Driven Replay

`llm_kernel` also supports a replay CSV:

```bash
./bin/llm_kernel controller 0 0 --trace sample_llm_replay.csv
```

Required replay CSV fields:

```text
layer,token,phase,op,dst_x,dst_y,payload_bytes,response_bytes
```

Optional sparse-aware fields:

```text
compressed_payload_bytes,activation_sparsity,weight_sparsity,effective_macs,compute_iterations
```

Where:

- `phase` is `prefill` or `decode`.
- `op` is `qkv`, `attention`, or `mlp`.
- `dst_x,dst_y` select the worker chiplet.
- `payload_bytes` is the dense traffic size.
- `compressed_payload_bytes` is the actual sparse payload sent over InterChiplet.
- `response_bytes` sizes the synthetic activation response.
- `effective_macs` or `compute_iterations` controls bounded dummy compute in the worker.

This is a sparse accelerator proxy, not a full sparse gem5 device model. It
captures the first-order effects needed by scheduler experiments:

```text
sparsity -> compressed traffic -> NoC records
sparsity -> effective MACs -> Sniper instruction proxy
```

Run the provided trace-driven YAML:

```bash
CONDA_PREFIX=/proj/xcohdstaff5/huji/conda_envs/legosim \
make SIMULATOR_ROOT=/proj/xcohdstaff5/huji/LEGOSIM_MICRO run_trace
```

Convert a Sparse-Multi-DNN scheduler trace into replay format:

```bash
python3 trace_to_llm_replay.py \
  --schedule_trace /path/to/schedule_trace.csv \
  --output /path/to/llm_replay.csv \
  --chiplet_map "0:0,1;1:1,0;2:1,1" \
  --min_density 0.05
```

Then point `llm_kernel_trace.yml` at the generated replay CSV, or pass it to the
controller as `--trace`.

The converter propagates sparse fields when present:

```text
overall-sparsity, overall_sparsity, sparsity,
activation_sparsity, weight_sparsity,
compressed_payload_bytes, effective_macs, compute_iterations
```

If the scheduler trace has no sparsity columns, the converter falls back to dense
traffic and a small proxy compute estimate.

Generated outputs follow the same convention as `matmul_test`:

```text
proc_r*_p*_t*/:
  per-process logs

bench.txt:
  InterChiplet traffic records

delayInfo.txt:
  Popnet delay output
```

## Feedback CSV

After `run_trace`, generate per-event and grouped feedback:

```bash
make feedback
```

This writes:

```text
llm_feedback_events.csv:
  per replay event NoC delay, sparse compression ratio, effective MACs

llm_feedback_summary.csv:
  grouped by op, phase, dst_x, dst_y for scheduler feedback
```

The summary CSV is intended to be consumed by a future scheduler flag such as:

```text
--noc_feedback_csv /path/to/llm_feedback_summary.csv
```

Important columns:

```text
op,phase,dst_x,dst_y,
avg_total_noc_delay,avg_payload_delay,avg_response_delay,
traffic_compression_ratio,sum_effective_macs,sum_compute_iterations
```

## Why This Exists

Running a complete LLM inside gem5 is too slow for early chiplet experiments.
This benchmark keeps only the parts needed for architecture exploration:

```text
control flow + token phases + KV-cache-like traffic + chiplet messages
```

It is intended to bridge the scheduler work and LEGOSIM:

```text
Sparse-Multi-DNN-Scheduling LLM trace
  -> selected layer/token/chiplet events
  -> llm_kernel_test replay or future trace-driven runner
  -> InterChiplet/Popnet timing
```

## Next Step

The next useful extension is an automated feedback loop that parses Popnet
`delayInfo.txt` and updates the scheduler's NoC cost model.
