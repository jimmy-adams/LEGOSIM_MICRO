#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


REPLAY_FIELDS = [
    "layer",
    "token",
    "phase",
    "op",
    "dst_x",
    "dst_y",
    "payload_bytes",
    "compressed_payload_bytes",
    "response_bytes",
    "activation_sparsity",
    "weight_sparsity",
    "effective_macs",
    "compute_iterations",
    "source_task_id",
    "source_model",
    "source_chiplet_id",
    "source_dataflow",
    "source_start_time",
    "source_end_time",
]

DEFAULT_OP_CYCLE = ["qkv", "attention", "mlp"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Sparse-Multi-DNN scheduler traces to llm_kernel replay CSV.")
    parser.add_argument("--schedule_trace", required=True, type=str,
                        help="Input CSV produced by simulator.py --export_schedule_trace.")
    parser.add_argument("--output", required=True, type=str,
                        help="Output replay CSV consumed by llm_kernel --trace.")
    parser.add_argument("--chiplet_map", default="0:0,1;1:1,0;2:1,1", type=str,
                        help="Chiplet placement map, e.g. '0:0,1;1:1,0;2:1,1'.")
    parser.add_argument("--op_cycle", default=",".join(DEFAULT_OP_CYCLE), type=str,
                        help="Operation cycle for rows without an op column.")
    parser.add_argument("--default_payload_bytes", default=4096, type=int,
                        help="Fallback payload size if trace traffic fields are empty.")
    parser.add_argument("--default_response_bytes", default=1024, type=int,
                        help="Fallback response activation bytes.")
    parser.add_argument("--response_scale", default=0.25, type=float,
                        help="Response bytes as a fraction of payload bytes.")
    parser.add_argument("--min_density", default=0.05, type=float,
                        help="Lower bound for sparse traffic/compute density.")
    parser.add_argument("--metadata_bytes", default=64, type=int,
                        help="Metadata bytes added to compressed sparse payloads.")
    parser.add_argument("--dense_macs_per_byte", default=16.0, type=float,
                        help="Fallback dense MAC estimate per payload byte.")
    parser.add_argument("--macs_per_proxy_iter", default=1024.0, type=float,
                        help="MACs represented by one llm_kernel proxy compute iteration.")
    parser.add_argument("--prefill_token", default=-1, type=int,
                        help="Token id used for rows inferred as prefill.")
    parser.add_argument("--decode_after_layer", default=None, type=int,
                        help="Infer rows with layer_idx greater than this value as decode.")
    return parser.parse_args()


def to_int(value, default=0):
    if value is None:
        return default
    value = str(value).strip()
    if value == "":
        return default
    return int(float(value))


def to_float(value, default=0.0):
    if value is None:
        return default
    value = str(value).strip()
    if value == "":
        return default
    return float(value)


def parse_chiplet_map(spec):
    mapping = {}
    for item in spec.split(";"):
        item = item.strip()
        if item == "":
            continue
        chiplet, coord = item.split(":", 1)
        x_str, y_str = coord.split(",", 1)
        mapping[str(to_int(chiplet))] = (to_int(x_str), to_int(y_str))
    if not mapping:
        raise ValueError("chiplet_map cannot be empty")
    return mapping


def normalize_op(value, fallback):
    value = str(value or "").strip().lower()
    if value in ("qkv", "attention", "attn", "mlp"):
        return "attention" if value == "attn" else value
    if value in ("1", "2", "3"):
        return {"1": "qkv", "2": "attention", "3": "mlp"}[value]
    return fallback


def pick_payload_bytes(row, default_payload_bytes):
    for key in (
        "payload_bytes",
        "noc_traffic_bytes",
        "total_traffic_bytes",
        "activation_bytes",
        "nop_bytes",
        "weight_bytes",
    ):
        value = row.get(key, "")
        if str(value).strip() != "":
            num_bytes = to_int(value, default_payload_bytes)
            if num_bytes > 0:
                return num_bytes
    return default_payload_bytes


def first_float(row, keys, default=0.0):
    for key in keys:
        value = row.get(key, "")
        if str(value).strip() != "":
            return max(0.0, min(1.0, to_float(value, default)))
    return default


def infer_sparsity(row):
    overall = first_float(row, ("overall-sparsity", "overall_sparsity", "sparsity"), 0.0)
    activation = first_float(
        row,
        ("activation_sparsity", "activation-sparsity", "act_sparsity", "input_sparsity"),
        overall)
    weight = first_float(
        row,
        ("weight_sparsity", "weight-sparsity", "w_sparsity"),
        overall)
    return activation, weight


def density_for_op(op, activation_sparsity, weight_sparsity, min_density):
    if op in ("qkv", "mlp"):
        density = 1.0 - weight_sparsity
    elif op == "attention":
        density = 1.0 - activation_sparsity
    else:
        density = 1.0 - max(activation_sparsity, weight_sparsity)
    return max(min_density, min(1.0, density))


def infer_phase_and_token(row, layer_idx, args):
    phase = str(row.get("phase", "")).strip().lower()
    if phase in ("prefill", "decode"):
        token = to_int(row.get("token", ""), args.prefill_token if phase == "prefill" else 0)
        return phase, token

    token_value = str(row.get("token", "")).strip()
    if token_value != "":
        token = to_int(token_value)
        return ("decode" if token >= 0 else "prefill"), token

    if args.decode_after_layer is not None and layer_idx > args.decode_after_layer:
        return "decode", max(0, layer_idx - args.decode_after_layer - 1)
    return "prefill", args.prefill_token


def row_to_replay(row, row_index, chiplet_map, op_cycle, args):
    layer_idx = to_int(row.get("layer", row.get("layer_idx", row_index)), row_index)
    fallback_op = op_cycle[row_index % len(op_cycle)]
    op = normalize_op(row.get("op", row.get("kernel", "")), fallback_op)
    phase, token = infer_phase_and_token(row, layer_idx, args)

    chiplet_id = str(to_int(row.get("chiplet_id", row_index % len(chiplet_map))))
    default_coord = list(chiplet_map.values())[row_index % len(chiplet_map)]
    dst_x, dst_y = chiplet_map.get(chiplet_id, default_coord)
    payload_bytes = pick_payload_bytes(row, args.default_payload_bytes)
    activation_sparsity, weight_sparsity = infer_sparsity(row)
    density = density_for_op(op, activation_sparsity, weight_sparsity, args.min_density)
    compressed_payload_bytes = to_int(
        row.get("compressed_payload_bytes", row.get("compressed_bytes", "")),
        max(1, int(payload_bytes * density) + args.metadata_bytes))
    response_bytes = to_int(
        row.get("response_bytes", ""),
        max(args.default_response_bytes, int(compressed_payload_bytes * args.response_scale)))
    effective_macs = to_int(
        row.get("effective_macs", ""),
        max(1, int(payload_bytes * args.dense_macs_per_byte * density)))
    compute_iterations = to_int(
        row.get("compute_iterations", ""),
        max(1, int(effective_macs / args.macs_per_proxy_iter)))

    return {
        "layer": layer_idx,
        "token": token,
        "phase": phase,
        "op": op,
        "dst_x": dst_x,
        "dst_y": dst_y,
        "payload_bytes": payload_bytes,
        "compressed_payload_bytes": compressed_payload_bytes,
        "response_bytes": response_bytes,
        "activation_sparsity": "%.6f" % activation_sparsity,
        "weight_sparsity": "%.6f" % weight_sparsity,
        "effective_macs": effective_macs,
        "compute_iterations": compute_iterations,
        "source_task_id": row.get("task_id", ""),
        "source_model": row.get("model", ""),
        "source_chiplet_id": row.get("chiplet_id", ""),
        "source_dataflow": row.get("dataflow", ""),
        "source_start_time": row.get("start_time", ""),
        "source_end_time": row.get("end_time", ""),
    }


def convert(args):
    chiplet_map = parse_chiplet_map(args.chiplet_map)
    op_cycle = [op.strip() for op in args.op_cycle.split(",") if op.strip()]
    if not op_cycle:
        op_cycle = DEFAULT_OP_CYCLE

    with open(args.schedule_trace, newline="") as input_file:
        rows = list(csv.DictReader(input_file))

    replay_rows = [
        row_to_replay(row, row_index, chiplet_map, op_cycle, args)
        for row_index, row in enumerate(rows)
    ]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=REPLAY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(replay_rows)

    return len(rows), len(replay_rows)


def main():
    args = parse_args()
    input_rows, output_rows = convert(args)
    print("Read %d scheduler trace rows" % input_rows)
    print("Wrote %d LLM replay events to %s" % (output_rows, args.output))


if __name__ == "__main__":
    main()
