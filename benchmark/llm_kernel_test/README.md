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

The summary CSV can be consumed by the Sparse-Multi-DNN scheduler feedback path:

```text
--llm_feedback_csv /path/to/llm_feedback_summary.csv
```

Important columns:

```text
op,phase,dst_x,dst_y,
avg_total_noc_delay,avg_payload_delay,avg_response_delay,
traffic_compression_ratio,sum_effective_macs,sum_compute_iterations
```

## Current Validation Results

The following runs were used to validate the benchmark integration on this
workspace.

`make run_trace` with `sample_llm_replay.csv` completed successfully:

```text
Replay events: 6
Bench records: 21
Delay records: 21
Convergence rounds: 2
Final benchmark cycles: 3,009,873
Simulation wall time: 29 seconds
```

The generated `llm_feedback_summary.csv` grouped the measured NoC feedback as:

```text
qkv,prefill        total=184 payload=90  response=62  compression=0.3104
attention,prefill  total=48  payload=20  response=21  compression=0.9238
mlp,prefill        total=218 payload=114 response=67  compression=0.3077
qkv,decode         total=107 payload=37  response=38  compression=0.2839
attention,decode   total=107 payload=79  response=21  compression=0.5139
mlp,decode         total=124 payload=44  response=43  compression=0.2617
```

A generated scheduler trace replay from Sparse-Multi-DNN-Scheduling also ran
through the same path:

```text
Replay events: 84
Bench records: 255
Delay records: 255
Convergence rounds: 2
Final benchmark cycles: 16,578,521
Simulation wall time: 1 minute 35 seconds
```

The corresponding grouped feedback had one group per operation, all mapped to
chiplet `(0,1)` in that generated trace:

```text
qkv,prefill        events=28 avg_total_noc_delay=255
attention,prefill  events=28 avg_total_noc_delay=255
mlp,prefill        events=28 avg_total_noc_delay=255
```

## Figures

This benchmark directory does not currently generate figures directly. It emits
CSV feedback files for downstream analysis. The end-to-end scheduler feedback
loop and plotting utilities live in the Sparse-Multi-DNN-Scheduling repository,
for example `dysta_scheduler/run_llm_feedback_loop.py` and
`dysta_scheduler/plot_llm_feedback_loop_results.py`.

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

The scheduler-side feedback loop is already available in the companion
Sparse-Multi-DNN-Scheduling repository. The next useful extension inside
LEGOSIM_MICRO is to keep the generated trace YAML and Popnet topology parameters
fully configurable from benchmark input files.
