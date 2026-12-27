#!/usr/bin/env python3
"""Convert a mini-llama model manifest into an operator-graph DAG (M4).

Reads a model.json manifest (config fields: vocab_size, dim, hidden_dim,
n_layers, n_heads, n_kv_heads, head_dim, max_seq_len) and writes a DAG JSON
reflecting the Transformer inference ops: embed -> per-layer rmsnorm ->
qkv linear -> rope -> attention -> residual -> ffn swiglu/linear -> final
norm -> lm_head. Each node carries op, inputs (node ids), and output shape/dtype.

Pure stdlib; no engine dependency. Output is a portable graph definition that
scripts/check_backends.py / future graph mapping can consume.
"""

import json
import sys


def int64(v):
    return int(v)


def build_graph(config):
    nodes = []
    edges = []

    def add(node_id, op, input_ids, shape, dtype="f32"):
        nodes.append(
            {
                "id": node_id,
                "op": op,
                "inputs": input_ids,
                "output_shape": list(shape),
                "dtype": dtype,
            }
        )
        for i in input_ids:
            edges.append({"from": i, "to": node_id})

    vocab, dim = int64(config["vocab_size"]), int64(config["dim"])
    heads, kv_heads, head_dim = (
        int64(config["n_heads"]),
        int64(config["n_kv_heads"]),
        int64(config.get("head_dim", 8)),
    )
    hidden = int64(config["hidden_dim"])
    layers = int64(config["n_layers"])

    # Embedding lookup: [vocab_size, dim]
    add("embed", "linear", [], [vocab, dim])

    prev = ["embed"]
    for layer in range(layers):
        base = "layer%d" % layer

        # Layer norm
        add(base + "_rmsnorm", "rmsnorm", prev, [dim], "f32")

        # QKV projections (single fused linear path)
        qkvd = heads * head_dim + kv_heads * head_dim
        add(base + "_qkv", "linear", [base + "_rmsnorm"], [qkvd, dim], "f32")

        # RoPE applied to q/k heads
        add(base + "_rope", "rope", [base + "_qkv"],
            [heads, head_dim, kv_heads, head_dim], "f32")

        # Attention (KV cache aware)
        add(base + "_attention", "attention", [base + "_qkv"], [vocab], "f32")

        # Residual
        add(base + "_residual1", "elementwise_mul", prev, [dim], "f32")

        # FFN: gate/up swiglu + down
        ffn_out = hidden
        add(base + "_ffn", "swiglu", prev, [dim], "f32")
        add(base + "_wo", "linear", [base + "_ffn"], [dim, ffn_out], "f32")

        # Second residual
        add(base + "_residual2", "elementwise_mul", prev, [dim], "f32")
        prev = [base + "_residual2"]

    # Final norm
    final_norm = "final_norm"
    add(final_norm, "rmsnorm", prev, [dim], "f32")
    # LM head: [vocab_size, dim]
    add("lm_head", "linear", [final_norm], [vocab, dim], "f32")
    return {"nodes": nodes, "edges": edges}


def main(argv):
    if len(argv) < 2:
        print("usage: convert_model_to_graph.py <model.json>", file=sys.stderr)
        return 2
    with open(argv[1], "r", encoding="utf-8") as f:
        raw = json.load(f)
    config = raw.get("config", raw)
    graph = build_graph(config)
    out = argv[2] if len(argv) > 2 else "model_graph.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(graph, f, indent=2, ensure_ascii=False)
    print("wrote operator graph DAG to %s (%d nodes, %d edges)" % (
        out, len(graph["nodes"]), len(graph["edges"])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
