// include/strata/core/geometries/qwen4_35b.hpp - the shape of Qwen4-35B-A3B (GGUF arch qwen4exp).
//
// Written from /data/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf with
// tools/q4geo_synth.py --from-gguf, then corrected for this engine's conventions:
//   * n_layers is the TRUNK (block_count 41 minus the one in-file nextn/MTP block), which is 40; the MTP block
//     is counted in n_mtp_layers, as read_geometry does for Flash-Next.
// Built with -DSTRATA_GEOMETRY=qwen4_35b (or -DSTRATA_GEOMETRY_FILE=<this file>).
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "qwen4_35b";

inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;              // embedding_length
    g.n_layers = 40;              // block_count 41 - nextn_predict_layers 1
    g.n_mtp_layers = 1;           // nextn_predict_layers
    g.ple_head_dim = 128;         // embedding_length_per_layer_input
    g.qsa_interval = 4;           // full_attention_interval
    g.n_vocab = 248320;           // tokenizer.ggml.tokens
    g.n_head = 16;                // attention.head_count
    g.n_head_kv = 2;              // attention.head_count_kv
    g.head_dim = 256;             // attention.key_length / value_length
    g.n_rot = 64;                 // rope.dimension_count
    g.ssm_state_size = 128;       // ssm.state_size
    g.ssm_k_heads = 16;           // ssm.group_count
    g.ssm_v_heads = 32;           // ssm.time_step_rank
    g.ssm_d_conv = 4;             // ssm.conv_kernel
    g.idx_q_heads = 4;            // attention.indexer.head_count
    g.idx_key_dim = 128;          // attention.indexer.key_length
    g.idx_block = 4;
    g.idx_top_k = 2048;           // attention.indexer.top_k
    g.hc = 4;                     // hyper_connection.count
    g.hc_lr = 256;                // hyper_connection.low_rank
    g.n_expert = 256;             // expert_count
    g.n_expert_used = 8;          // expert_used_count
    g.n_ff = 512;                 // expert_feed_forward_length
    g.n_ff_shexp = 512;           // expert_shared_feed_forward_length
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;   // 8192
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;                                            // 4096
    return g;
}();

}  // namespace strata::core
