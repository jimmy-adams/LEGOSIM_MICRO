#!/usr/bin/env python3
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


EVENT_FIELDS = [
    "event_index",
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
    "compression_ratio",
    "header_delay",
    "payload_delay",
    "response_delay",
    "total_noc_delay",
    "payload_src",
    "payload_dst",
    "response_src",
    "response_dst",
]

SUMMARY_FIELDS = [
    "op",
    "phase",
    "dst_x",
    "dst_y",
    "num_events",
    "avg_total_noc_delay",
    "avg_payload_delay",
    "avg_response_delay",
    "sum_dense_payload_bytes",
    "sum_compressed_payload_bytes",
    "traffic_compression_ratio",
    "sum_response_bytes",
    "sum_effective_macs",
    "sum_compute_iterations",
    "avg_activation_sparsity",
    "avg_weight_sparsity",
]

DELAY_FIELDS = [
    "start_time",
    "src",
    "dst",
    "vc",
    "flit_size",
    "flits",
    "delay",
]


DISPATCH_RE = re.compile(
    r"LLM dispatch layer=(?P<layer>-?\d+) token=(?P<token>-?\d+) "
    r"phase=(?P<phase>\w+) op=(?P<op>\w+) dst=\((?P<dst_x>-?\d+),(?P<dst_y>-?\d+)\) "
    r"payload=(?P<payload_bytes>\d+) response=(?P<response_bytes>\d+) "
    r"compute_iters=(?P<compute_iterations>\d+)")

SPARSE_RE = re.compile(
    r"LLM sparse metadata dense_payload=(?P<payload_bytes>\d+) "
    r"compressed_payload=(?P<compressed_payload_bytes>\d+) "
    r"effective_macs=(?P<effective_macs>\d+) "
    r"activation_sparsity_ppm=(?P<activation_sparsity_ppm>\d+) "
    r"weight_sparsity_ppm=(?P<weight_sparsity_ppm>\d+)")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize sparse LLM replay feedback from LEGOSIM/Popnet outputs.")
    parser.add_argument("--replay_csv", default="sample_llm_replay.csv", type=str,
                        help="Replay CSV passed to llm_kernel --trace.")
    parser.add_argument("--delay_info", default="delayInfo.txt", type=str,
                        help="Popnet delayInfo.txt output.")
    parser.add_argument("--bench", default="bench.txt", type=str,
                        help="InterChiplet bench.txt output. Used for diagnostics.")
    parser.add_argument("--controller_log", default=None, type=str,
                        help="Optional Sniper controller log for sparse metadata fallback.")
    parser.add_argument("--output_event_csv", default="llm_feedback_events.csv", type=str,
                        help="Per-event feedback CSV.")
    parser.add_argument("--output_summary_csv", default="llm_feedback_summary.csv", type=str,
                        help="Grouped scheduler feedback CSV.")
    parser.add_argument("--transactions_per_event", default=3, type=int,
                        help="Expected transactions per replay event: header, payload, response.")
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


def read_csv_rows(path):
    with open(path, newline="") as input_file:
        return list(csv.DictReader(input_file))


def read_delay_records(path):
    records = []
    delay_path = Path(path)
    if not delay_path.exists():
        return records
    with delay_path.open() as input_file:
        for line in input_file:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            records.append({
                "start_time": to_int(parts[0]),
                "src": to_int(parts[1]),
                "dst": to_int(parts[2]),
                "vc": to_int(parts[3]),
                "flit_size": to_int(parts[4]),
                "flits": to_int(parts[5]),
                "delay": to_int(parts[6]),
            })
    return records


def count_bench_records(path):
    bench_path = Path(path)
    if not bench_path.exists():
        return 0
    with bench_path.open() as input_file:
        return sum(1 for line in input_file if line.strip())


def parse_controller_log(path):
    if path is None or not Path(path).exists():
        return []
    events = []
    pending_dispatch = None
    with open(path) as log_file:
        for line in log_file:
            dispatch = DISPATCH_RE.search(line)
            if dispatch:
                pending_dispatch = dict(dispatch.groupdict())
                continue
            sparse = SPARSE_RE.search(line)
            if sparse and pending_dispatch is not None:
                merged = dict(pending_dispatch)
                merged.update(sparse.groupdict())
                merged["activation_sparsity"] = to_float(
                    merged.pop("activation_sparsity_ppm"), 0.0) / 1000000.0
                merged["weight_sparsity"] = to_float(
                    merged.pop("weight_sparsity_ppm"), 0.0) / 1000000.0
                events.append(merged)
                pending_dispatch = None
    return events


def normalize_replay_rows(replay_rows, controller_events):
    rows = []
    for index, row in enumerate(replay_rows):
        fallback = controller_events[index] if index < len(controller_events) else {}
        payload = to_int(row.get("payload_bytes", fallback.get("payload_bytes", 0)))
        compressed = to_int(
            row.get("compressed_payload_bytes", fallback.get("compressed_payload_bytes", "")),
            payload)
        response = to_int(row.get("response_bytes", fallback.get("response_bytes", 0)))
        rows.append({
            "event_index": index,
            "layer": to_int(row.get("layer", fallback.get("layer", 0))),
            "token": to_int(row.get("token", fallback.get("token", -1)), -1),
            "phase": row.get("phase", fallback.get("phase", "")),
            "op": row.get("op", fallback.get("op", "")),
            "dst_x": to_int(row.get("dst_x", fallback.get("dst_x", 0))),
            "dst_y": to_int(row.get("dst_y", fallback.get("dst_y", 0))),
            "payload_bytes": payload,
            "compressed_payload_bytes": compressed,
            "response_bytes": response,
            "activation_sparsity": to_float(
                row.get("activation_sparsity", fallback.get("activation_sparsity", 0.0))),
            "weight_sparsity": to_float(
                row.get("weight_sparsity", fallback.get("weight_sparsity", 0.0))),
            "effective_macs": to_int(row.get("effective_macs", fallback.get("effective_macs", 0))),
            "compute_iterations": to_int(
                row.get("compute_iterations", fallback.get("compute_iterations", 0))),
        })
    return rows


def attach_delays(events, delay_records, transactions_per_event):
    feedback_rows = []
    for event in events:
        base = event["event_index"] * transactions_per_event
        txns = delay_records[base:base + transactions_per_event]
        header = txns[0] if len(txns) > 0 else {}
        payload = txns[1] if len(txns) > 1 else {}
        response = txns[2] if len(txns) > 2 else {}
        header_delay = to_int(header.get("delay", 0))
        payload_delay = to_int(payload.get("delay", 0))
        response_delay = to_int(response.get("delay", 0))
        dense_payload = max(1, to_int(event["payload_bytes"], 1))
        compressed_payload = to_int(event["compressed_payload_bytes"], dense_payload)
        row = dict(event)
        row.update({
            "compression_ratio": float(compressed_payload) / float(dense_payload),
            "header_delay": header_delay,
            "payload_delay": payload_delay,
            "response_delay": response_delay,
            "total_noc_delay": header_delay + payload_delay + response_delay,
            "payload_src": payload.get("src", ""),
            "payload_dst": payload.get("dst", ""),
            "response_src": response.get("src", ""),
            "response_dst": response.get("dst", ""),
        })
        feedback_rows.append(row)
    return feedback_rows


def summarize(feedback_rows):
    groups = defaultdict(list)
    for row in feedback_rows:
        key = (row["op"], row["phase"], row["dst_x"], row["dst_y"])
        groups[key].append(row)

    summary_rows = []
    for key, rows in sorted(groups.items()):
        num_events = len(rows)
        dense = sum(to_int(row["payload_bytes"]) for row in rows)
        compressed = sum(to_int(row["compressed_payload_bytes"]) for row in rows)
        summary_rows.append({
            "op": key[0],
            "phase": key[1],
            "dst_x": key[2],
            "dst_y": key[3],
            "num_events": num_events,
            "avg_total_noc_delay": sum(to_float(row["total_noc_delay"]) for row in rows) / num_events,
            "avg_payload_delay": sum(to_float(row["payload_delay"]) for row in rows) / num_events,
            "avg_response_delay": sum(to_float(row["response_delay"]) for row in rows) / num_events,
            "sum_dense_payload_bytes": dense,
            "sum_compressed_payload_bytes": compressed,
            "traffic_compression_ratio": float(compressed) / float(max(1, dense)),
            "sum_response_bytes": sum(to_int(row["response_bytes"]) for row in rows),
            "sum_effective_macs": sum(to_int(row["effective_macs"]) for row in rows),
            "sum_compute_iterations": sum(to_int(row["compute_iterations"]) for row in rows),
            "avg_activation_sparsity": sum(to_float(row["activation_sparsity"]) for row in rows) / num_events,
            "avg_weight_sparsity": sum(to_float(row["weight_sparsity"]) for row in rows) / num_events,
        })
    return summary_rows


def write_csv(path, rows, fields):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    replay_rows = read_csv_rows(args.replay_csv)
    controller_events = parse_controller_log(args.controller_log)
    events = normalize_replay_rows(replay_rows, controller_events)
    delay_records = read_delay_records(args.delay_info)
    feedback_rows = attach_delays(events, delay_records, args.transactions_per_event)
    summary_rows = summarize(feedback_rows)

    write_csv(args.output_event_csv, feedback_rows, EVENT_FIELDS)
    write_csv(args.output_summary_csv, summary_rows, SUMMARY_FIELDS)

    bench_count = count_bench_records(args.bench)
    print("Read %d replay events" % len(events))
    print("Read %d delay records and %d bench records" % (len(delay_records), bench_count))
    print("Wrote event feedback to %s" % args.output_event_csv)
    print("Wrote summary feedback to %s" % args.output_summary_csv)


if __name__ == "__main__":
    main()
