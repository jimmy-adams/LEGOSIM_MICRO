#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "apis_c.h"

#ifndef LLM_LAYERS
#define LLM_LAYERS 2
#endif

#ifndef PREFILL_TOKENS
#define PREFILL_TOKENS 8
#endif

#ifndef DECODE_TOKENS
#define DECODE_TOKENS 4
#endif

#ifndef HIDDEN_SIZE
#define HIDDEN_SIZE 128
#endif

#ifndef NUM_HEADS
#define NUM_HEADS 4
#endif

#ifndef BYTES_PER_ELEM
#define BYTES_PER_ELEM 2
#endif

#ifndef MACS_PER_PROXY_ITER
#define MACS_PER_PROXY_ITER 1024
#endif

#ifndef MAX_PROXY_COMPUTE_ITERS
#define MAX_PROXY_COMPUTE_ITERS 1000000
#endif

namespace {

constexpr int64_t kControllerX = 0;
constexpr int64_t kControllerY = 0;

enum OpType : int64_t {
    OP_QKV = 1,
    OP_ATTN = 2,
    OP_MLP = 3,
};

struct WorkerCoord {
    int64_t x;
    int64_t y;
};

struct KernelMsg {
    int64_t is_end;
    int64_t layer;
    int64_t token;
    int64_t phase;
    int64_t op;
    int64_t payload_bytes;
    int64_t response_bytes;
    int64_t compute_iterations;
};

struct TraceEvent {
    int64_t layer;
    int64_t token;
    int64_t phase;
    int64_t op;
    WorkerCoord dst;
    int64_t payload_bytes;
    int64_t response_bytes;
    int64_t compute_iterations;
    int64_t effective_macs;
    int64_t dense_payload_bytes;
    int64_t activation_sparsity_ppm;
    int64_t weight_sparsity_ppm;
};

constexpr WorkerCoord kQkvWorker = {0, 1};
constexpr WorkerCoord kAttnWorker = {1, 0};
constexpr WorkerCoord kMlpWorker = {1, 1};
constexpr WorkerCoord kWorkers[] = {kQkvWorker, kAttnWorker, kMlpWorker};

int64_t hidden_bytes() {
    return static_cast<int64_t>(HIDDEN_SIZE) * BYTES_PER_ELEM;
}

void fill_payload(std::vector<uint8_t>& payload, int64_t seed) {
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i + seed) & 0xff);
    }
}

uint64_t touch_payload(const std::vector<uint8_t>& payload) {
    uint64_t checksum = 0;
    for (size_t i = 0; i < payload.size(); i += 64) {
        checksum += payload[i];
    }
    return checksum;
}

uint64_t run_proxy_compute(int64_t iterations, uint64_t seed) {
    volatile uint64_t acc = seed;
    const int64_t bounded_iters = std::max<int64_t>(
        0, std::min<int64_t>(iterations, MAX_PROXY_COMPUTE_ITERS));
    for (int64_t i = 0; i < bounded_iters; ++i) {
        acc = (acc * 1664525ULL) + 1013904223ULL + static_cast<uint64_t>(i);
    }
    return acc;
}

std::string trim(const std::string& value) {
    const size_t begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return "";
    }
    const size_t end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (ch == '"') {
            in_quotes = !in_quotes;
        } else if (ch == ',' && !in_quotes) {
            fields.push_back(trim(current));
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    fields.push_back(trim(current));
    return fields;
}

int64_t parse_int64(const std::map<std::string, std::string>& row,
                    const std::string& key, int64_t default_value) {
    const std::map<std::string, std::string>::const_iterator it = row.find(key);
    if (it == row.end() || trim(it->second).empty()) {
        return default_value;
    }
    return std::atoll(it->second.c_str());
}

double parse_double(const std::map<std::string, std::string>& row,
                    const std::string& key, double default_value) {
    const std::map<std::string, std::string>::const_iterator it = row.find(key);
    if (it == row.end() || trim(it->second).empty()) {
        return default_value;
    }
    return std::atof(it->second.c_str());
}

int64_t sparsity_to_ppm(double sparsity) {
    const double clamped = std::max(0.0, std::min(1.0, sparsity));
    return static_cast<int64_t>(clamped * 1000000.0);
}

int64_t parse_phase(const std::string& value) {
    const std::string phase = trim(value);
    if (phase == "decode" || phase == "1") {
        return 1;
    }
    return 0;
}

int64_t parse_op(const std::string& value) {
    const std::string op = trim(value);
    if (op == "1" || op == "qkv" || op == "QKV") {
        return OP_QKV;
    }
    if (op == "2" || op == "attention" || op == "attn" || op == "ATTN") {
        return OP_ATTN;
    }
    if (op == "3" || op == "mlp" || op == "MLP") {
        return OP_MLP;
    }
    return OP_MLP;
}

WorkerCoord worker_for_op(int64_t op) {
    if (op == OP_QKV) {
        return kQkvWorker;
    }
    if (op == OP_ATTN) {
        return kAttnWorker;
    }
    return kMlpWorker;
}

const char* op_name(int64_t op) {
    if (op == OP_QKV) {
        return "qkv";
    }
    if (op == OP_ATTN) {
        return "attention";
    }
    if (op == OP_MLP) {
        return "mlp";
    }
    return "unknown";
}

bool same_coord(const WorkerCoord& lhs, const WorkerCoord& rhs) {
    return lhs.x == rhs.x && lhs.y == rhs.y;
}

void add_unique_worker(std::vector<WorkerCoord>& workers, const WorkerCoord& worker) {
    for (const WorkerCoord& existing : workers) {
        if (same_coord(existing, worker)) {
            return;
        }
    }
    workers.push_back(worker);
}

void send_kernel(int64_t src_x, int64_t src_y, int64_t layer, int64_t token,
                 int64_t phase, int64_t op, int64_t payload_bytes,
                 int64_t response_bytes, uint64_t& total_sent,
                 uint64_t& total_recv, WorkerCoord dst,
                 int64_t compute_iterations) {
    KernelMsg msg = {0, layer, token, phase, op, payload_bytes, response_bytes,
                     compute_iterations};
    std::vector<uint8_t> payload(payload_bytes);
    std::vector<uint8_t> response(response_bytes);
    fill_payload(payload, layer * 131 + token * 17 + op);

    InterChiplet::sendMessage(dst.x, dst.y, src_x, src_y, &msg, sizeof(KernelMsg));
    if (payload_bytes > 0) {
        InterChiplet::sendMessage(dst.x, dst.y, src_x, src_y, payload.data(), payload_bytes);
    }
    if (response_bytes > 0) {
        InterChiplet::receiveMessage(src_x, src_y, dst.x, dst.y, response.data(), response_bytes);
    }

    total_sent += sizeof(KernelMsg) + payload_bytes;
    total_recv += response_bytes;
    std::cout << "LLM dispatch layer=" << layer << " token=" << token
              << " phase=" << (phase == 0 ? "prefill" : "decode")
              << " op=" << op_name(op) << " dst=(" << dst.x << "," << dst.y
              << ") payload=" << payload_bytes << " response=" << response_bytes
              << " compute_iters=" << compute_iterations
              << std::endl;
}

int64_t default_compute_iterations(int64_t payload_bytes) {
    return std::max<int64_t>(1, payload_bytes / 64);
}

void send_kernel(int64_t src_x, int64_t src_y, int64_t layer, int64_t token,
                 int64_t phase, int64_t op, int64_t payload_bytes,
                 int64_t response_bytes, uint64_t& total_sent,
                 uint64_t& total_recv) {
    send_kernel(src_x, src_y, layer, token, phase, op, payload_bytes,
                response_bytes, total_sent, total_recv, worker_for_op(op),
                default_compute_iterations(payload_bytes));
}

void send_end(int64_t src_x, int64_t src_y, const std::vector<WorkerCoord>& workers) {
    KernelMsg msg = {1, 0, 0, 0, 0, 0, 0, 0};
    for (const WorkerCoord& worker : workers) {
        InterChiplet::sendMessage(worker.x, worker.y, src_x, src_y, &msg, sizeof(KernelMsg));
    }
}

void send_end(int64_t src_x, int64_t src_y) {
    std::vector<WorkerCoord> workers(kWorkers, kWorkers + 3);
    send_end(src_x, src_y, workers);
}

std::vector<TraceEvent> read_trace_events(const std::string& trace_path) {
    std::ifstream input(trace_path.c_str());
    if (!input) {
        std::cerr << "Failed to open trace file: " << trace_path << std::endl;
        std::exit(1);
    }

    std::string line;
    if (!std::getline(input, line)) {
        std::cerr << "Trace file is empty: " << trace_path << std::endl;
        std::exit(1);
    }

    const std::vector<std::string> headers = split_csv_line(line);
    std::vector<TraceEvent> events;
    while (std::getline(input, line)) {
        if (trim(line).empty()) {
            continue;
        }
        const std::vector<std::string> values = split_csv_line(line);
        std::map<std::string, std::string> row;
        for (size_t i = 0; i < headers.size() && i < values.size(); ++i) {
            row[headers[i]] = values[i];
        }

        TraceEvent event;
        event.layer = parse_int64(row, "layer", parse_int64(row, "layer_idx", 0));
        event.token = parse_int64(row, "token", -1);
        event.phase = parse_phase(row["phase"]);
        event.op = parse_op(row["op"]);
        event.dst.x = parse_int64(row, "dst_x", worker_for_op(event.op).x);
        event.dst.y = parse_int64(row, "dst_y", worker_for_op(event.op).y);
        event.dense_payload_bytes = parse_int64(row, "payload_bytes", hidden_bytes());
        event.payload_bytes = parse_int64(row, "compressed_payload_bytes", event.dense_payload_bytes);
        event.response_bytes = parse_int64(row, "response_bytes", hidden_bytes());
        event.effective_macs = parse_int64(row, "effective_macs", 0);
        event.compute_iterations = parse_int64(
            row,
            "compute_iterations",
            event.effective_macs > 0
                ? std::max<int64_t>(1, event.effective_macs / MACS_PER_PROXY_ITER)
                : default_compute_iterations(event.payload_bytes));
        event.activation_sparsity_ppm = sparsity_to_ppm(
            parse_double(row, "activation_sparsity", 0.0));
        event.weight_sparsity_ppm = sparsity_to_ppm(
            parse_double(row, "weight_sparsity", 0.0));
        events.push_back(event);
    }

    if (events.empty()) {
        std::cerr << "Trace file contains no replay events: " << trace_path << std::endl;
        std::exit(1);
    }
    return events;
}

int run_trace_controller(int64_t src_x, int64_t src_y, const std::string& trace_path) {
    const std::vector<TraceEvent> events = read_trace_events(trace_path);
    std::vector<WorkerCoord> workers(kWorkers, kWorkers + 3);
    uint64_t total_sent = 0;
    uint64_t total_recv = 0;

    for (const TraceEvent& event : events) {
        add_unique_worker(workers, event.dst);
        send_kernel(src_x, src_y, event.layer, event.token, event.phase, event.op,
                    event.payload_bytes, event.response_bytes, total_sent, total_recv,
                    event.dst, event.compute_iterations);
        std::cout << "LLM sparse metadata dense_payload=" << event.dense_payload_bytes
                  << " compressed_payload=" << event.payload_bytes
                  << " effective_macs=" << event.effective_macs
                  << " activation_sparsity_ppm=" << event.activation_sparsity_ppm
                  << " weight_sparsity_ppm=" << event.weight_sparsity_ppm
                  << std::endl;
    }

    send_end(src_x, src_y, workers);
    std::cout << "LLM trace replay complete, events=" << events.size()
              << ", trace=" << trace_path
              << ", bytes_sent=" << total_sent
              << ", bytes_received=" << total_recv << std::endl;
    return 0;
}

int run_controller(int64_t src_x, int64_t src_y) {
    uint64_t total_sent = 0;
    uint64_t total_recv = 0;
    const int64_t hbytes = hidden_bytes();

    for (int64_t layer = 0; layer < LLM_LAYERS; ++layer) {
        const int64_t prefill_activation = PREFILL_TOKENS * hbytes;
        send_kernel(src_x, src_y, layer, -1, 0, OP_QKV,
                    3 * prefill_activation, prefill_activation, total_sent, total_recv);
        send_kernel(src_x, src_y, layer, -1, 0, OP_ATTN,
                    PREFILL_TOKENS * PREFILL_TOKENS * NUM_HEADS * BYTES_PER_ELEM,
                    prefill_activation, total_sent, total_recv);
        send_kernel(src_x, src_y, layer, -1, 0, OP_MLP,
                    4 * prefill_activation, prefill_activation, total_sent, total_recv);
    }

    for (int64_t token = 0; token < DECODE_TOKENS; ++token) {
        for (int64_t layer = 0; layer < LLM_LAYERS; ++layer) {
            const int64_t kv_tokens = PREFILL_TOKENS + token + 1;
            send_kernel(src_x, src_y, layer, token, 1, OP_QKV,
                        3 * hbytes, hbytes, total_sent, total_recv);
            send_kernel(src_x, src_y, layer, token, 1, OP_ATTN,
                        2 * kv_tokens * hbytes, hbytes, total_sent, total_recv);
            send_kernel(src_x, src_y, layer, token, 1, OP_MLP,
                        4 * hbytes, hbytes, total_sent, total_recv);
        }
    }

    send_end(src_x, src_y);
    std::cout << "LLM kernel replay complete, layers=" << LLM_LAYERS
              << ", prefill_tokens=" << PREFILL_TOKENS
              << ", decode_tokens=" << DECODE_TOKENS
              << ", hidden_size=" << HIDDEN_SIZE
              << ", bytes_sent=" << total_sent
              << ", bytes_received=" << total_recv << std::endl;
    return 0;
}

int run_worker(int64_t id_x, int64_t id_y) {
    uint64_t total_recv = 0;
    uint64_t total_sent = 0;
    uint64_t checksum = 0;

    while (true) {
        KernelMsg msg;
        std::memset(&msg, 0, sizeof(msg));
        InterChiplet::receiveMessage(id_x, id_y, kControllerX, kControllerY, &msg, sizeof(KernelMsg));
        if (msg.is_end) {
            break;
        }

        std::vector<uint8_t> payload(std::max<int64_t>(msg.payload_bytes, 0));
        std::vector<uint8_t> response(std::max<int64_t>(msg.response_bytes, 0));
        if (msg.payload_bytes > 0) {
            InterChiplet::receiveMessage(id_x, id_y, kControllerX, kControllerY,
                                         payload.data(), msg.payload_bytes);
        }

        checksum += touch_payload(payload);
        checksum += run_proxy_compute(msg.compute_iterations, checksum + msg.op);
        fill_payload(response, checksum + msg.op + msg.layer);
        if (msg.response_bytes > 0) {
            InterChiplet::sendMessage(kControllerX, kControllerY, id_x, id_y,
                                      response.data(), msg.response_bytes);
        }

        total_recv += sizeof(KernelMsg) + msg.payload_bytes;
        total_sent += msg.response_bytes;
        std::cout << "LLM worker (" << id_x << "," << id_y << ") op="
                  << op_name(msg.op) << " layer=" << msg.layer
                  << " token=" << msg.token << " recv=" << msg.payload_bytes
                  << " response=" << msg.response_bytes
                  << " compute_iters=" << msg.compute_iterations << std::endl;
    }

    std::cout << "LLM worker (" << id_x << "," << id_y << ") complete, bytes_recv="
              << total_recv << ", bytes_sent=" << total_sent
              << ", checksum=" << checksum << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <controller|worker> <idX> <idY>" << std::endl;
        return 1;
    }

    const std::string role = argv[1];
    const int64_t id_x = std::atoll(argv[2]);
    const int64_t id_y = std::atoll(argv[3]);
    std::string trace_path;
    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--trace" && i + 1 < argc) {
            trace_path = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            return 1;
        }
    }

    if (role == "controller") {
        if (!trace_path.empty()) {
            return run_trace_controller(id_x, id_y, trace_path);
        }
        return run_controller(id_x, id_y);
    }
    if (role == "worker") {
        return run_worker(id_x, id_y);
    }

    std::cerr << "Unknown role: " << role << std::endl;
    return 1;
}
