// src/core/weights.cpp - the dense-weight loader.  See the header for the engine-vs-pack distinction.
#include "strata/core/weights.hpp"
#include <vector>
#include <cmath>

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <memory>

#include <cinttypes>
#include <cuda_runtime.h>

#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace strata::core {
namespace {

constexpr uint64_t CHUNK = 8ull << 20;   // 8 MiB of SOURCE per staging round

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct IndexRow {
    std::string name;
    int file = 0;
    WeightKind kind = WeightKind::Verbatim;
    uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    int64_t ne0 = 0, ne1 = 0;
    int code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
    uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
    int scales_fp16 = 0;
    int act_kind = 0;
    bool raw16 = false;   ///< plan v0.3 P6: already 16-bit in the file (kinds 4/5)
};

/// How a segment's bytes must be transformed on the way from the pack to the arena.
enum class Conv : int {
    Copy = 0,      ///< the bytes are already the engine form
    Bf16High = 1,  ///< f32 container holding a bf16 value: take the high 16 bits
    ToF16 = 2,     ///< f32 container holding an f16 value: a real round-to-nearest-even conversion
    WidenF16 = 3,  ///< fp16 bits to be held as f32: EXACT, and the reason this path exists at all
};

/// One contiguous run of a tensor's source span with a single destination range and one transform.
///
/// THE SEGMENT LIST IS WHY THIS LOADER CAN CHANGE WIDTHS PLANE BY PLANE.  A quantized tensor used to be one
/// verbatim span, which is only correct when every plane is already in engine form - and for 90 of the 303
/// quantized tensors the scale plane is fp16 in the pack and must be f32 in the arena.
struct Seg {
    uint64_t src_off = 0;   ///< relative to the row's src_off
    uint64_t src_bytes = 0;
    uint64_t dst_off = 0;   ///< relative to the row's dst_off
    uint64_t dst_bytes = 0;
    Conv conv = Conv::Copy;
};

const char* file_name(int id) {
    switch (id) {
        case 0: return "dense.bin";
        case 1: return "embd.bin";
        case 2: return "experts.bin";
        case 3: return "extra.bin";   // plan v0.3 P6: a native pack's float tensors that the base pack quantized
        default: return nullptr;
    }
}

/// UTF-16 path for CreateFile-free portability: the loader uses `std::fopen`, which on Windows takes an ANSI
/// path.  The pack lives beside the executable in practice, but a pack under a user directory with a
/// non-ASCII name would silently fail to open, so the caller gets the errno rather than a null pointer.
bool read_at(std::FILE* f, uint64_t off, void* dst, size_t n, std::string& err, const char* what) {
#if defined(_WIN32)
    if (_fseeki64(f, (long long) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#else
    if (fseeko(f, (off_t) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#endif
    if (std::fread(dst, 1, n, f) != n) { err = std::string(what) + ": short read"; return false; }
    return true;
}


/// The four fused pairs of a qwen4exp layer (Qwen4-35B-A3B).  `lead` is the name of the LEADING rows of the fused
/// tensor and `trail` the name of the trailing rows - the order llama.cpp's graph reads them.
struct FusedPair {
    const char* fused;   ///< the name the GGUF and the pack carry
    const char* lead;
    const char* trail;
    int shape;           ///< which geometry fields give the width and the row split (see fused_shape)
    bool bf16;           ///< the consumers read these halves as BF16 `data`, not as native GGUF blocks
};

constexpr FusedPair kFusedPairs[] = {
    {"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", 0, false},
    {"ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", 1, true},
    {"hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", 2, true},
    {"hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", 2, true},
};

/// The contiguous width and the row split of one fused pair, from the geometry the file declares.
bool fused_shape(const ModelGeometry& g, int shape, int64_t& ne0, int64_t& rows_lead, int64_t& rows_trail) {
    switch (shape) {
    case 0:   // attn_qkv (the conv channels) then attn_gate (the value dim)
        ne0 = g.n_embd;
        rows_lead = g.ssm_conv_channels;
        rows_trail = g.ssm_value_dim;
        return true;
    case 1:   // ssm_beta then ssm_alpha, one column per value head
        ne0 = g.n_embd;
        rows_lead = rows_trail = g.ssm_v_heads;
        return true;
    case 2:   // the hyper-connection low-rank read, then the inject rows
        if (!g.has_hyper_connections()) return false;
        ne0 = g.hc_dim();
        rows_lead = g.hc_lr;
        rows_trail = g.hc;
        return true;
    default:
        return false;
    }
}

/// f32 -> bf16, ggml's round-to-nearest-even (`ggml_compute_fp32_to_bf16`): a NaN stays a quiet NaN, everything
/// else rounds the top 16 bits.  The fused beta/alpha and hyper-connection halves are read as BF16.
uint16_t bf16_of(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((x >> 16) | 0x0040u);
    return (uint16_t) ((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

/// One GGUF block -> `block_elems` f32 values, for the encodings `strata/artifact/dequant.hpp` transcribes from
/// ggml.  False for a type it has no reference dequantizer for: the caller refuses rather than guessing.
bool dequant_block(uint32_t type, const uint8_t* block, float* out, int block_elems) {
    switch (type) {
    case 0: strata::dequantize_f32(block, out, block_elems); return true;
    case 1: strata::dequantize_f16(block, out, block_elems); return true;
    case 30: strata::dequantize_bf16(block, out, block_elems); return true;
    case 2: strata::dequantize_q4_0(block, out); return true;
    case 6: strata::dequantize_q5_0(block, out); return true;
    case 7: strata::dequantize_q5_1(block, out); return true;
    case 8: strata::dequantize_q8_0(block, out); return true;
    case 11: strata::dequantize_q3_K(block, out); return true;
    case 12: strata::dequantize_q4_K(block, out); return true;
    case 13: strata::dequantize_q5_K(block, out); return true;
    case 14: strata::dequantize_q6_K(block, out); return true;
    case 20: strata::dequantize_iq4_nl(block, out); return true;
    case 23: strata::dequantize_iq4_xs(block, out); return true;
    case 42: strata::dequantize_q2_0(block, out); return true;
    default: return false;
    }
}

/// The two views' `data` and plane distances for a fused row that is RESIDENT in the arena.
///
/// THE PLANES ARE ADDRESSED AS `data`, `data + codes_bytes`, `data + codes_bytes + scales_bytes` (see
/// `plane_ptrs` in src/core/layer.cpp), so for a view the two sizes are DISTANCES from that view's own codes -
/// not the sizes of its planes.  The split is along `ne1`, and each plane of the fused row is `rows` copies of one
/// row's worth, so:
///   * the LEADING view keeps the base pointer: its scale plane is the fused row's own scale plane (the distance
///     is the fused `codes_bytes`) and its offset plane follows the WHOLE fused scale plane;
///   * the TRAILING view's codes start `rows_lead * ne0 * code_bits / 8` bytes in, its scale plane at
///     `codes_total + rows_lead * (ne0 / group_elems) * 4` and its offset plane after the whole scale plane.
/// The block arithmetic is checked against the row's OWN recorded plane sizes and against the group / code-block
/// sizes, so a file whose halves are not whole blocks is refused instead of read at a wrong offset.
bool split_resident(const WeightRef& fused, const std::string& name, int64_t ne0, int64_t rows_lead,
                    int64_t rows_trail, WeightRef& a, WeightRef& b, std::string& err) {
    const uint64_t rows_total = (uint64_t) (rows_lead + rows_trail);
    if (!fused.quantized()) {
        // a plain row: the halves are contiguous, so the trailing view is one pointer offset
        const uint64_t elem = fused.kind == WeightKind::Bf16InF32 ? 2u : fused.kind == WeightKind::F32 ? 4u : 0u;
        if (elem == 0 || fused.bytes != (uint64_t) fused.elements * elem) {
            err = name + ": not a BF16 or F32 row the fused halves can be cut from";
            return false;
        }
        a.data = fused.data;
        b.data = (const uint8_t*) fused.data + (uint64_t) rows_lead * (uint64_t) ne0 * elem;
        a.bytes = (uint64_t) a.elements * elem;
        b.bytes = (uint64_t) b.elements * elem;
        a.codes_bytes = a.scales_bytes = a.offset_bytes = 0;
        b.codes_bytes = b.scales_bytes = b.offset_bytes = 0;
        return true;
    }
    const uint64_t codes_row = (uint64_t) ne0 * (uint64_t) fused.code_bits / 8;
    const uint64_t groups_row = (uint64_t) ne0 / (uint64_t) fused.group_elems;
    const uint64_t scale_row = groups_row * 4;                          // engine form: always 4 B per scale
    const uint64_t offset_row = fused.has_offset ? groups_row * 4 : 0;
    const uint64_t codes_total = codes_row * rows_total;
    const uint64_t scale_total = scale_row * rows_total;
    const uint64_t offset_total = offset_row * rows_total;
    // every half must be whole code bytes AND whole groups, and the trailing codes must start 4-byte aligned so
    // the float plane that follows them is aligned
    if ((fused.code_bits != 2 && fused.code_bits != 4 && fused.code_bits != 8) || fused.group_elems <= 0 ||
        ne0 % (8 / fused.code_bits) != 0 || ne0 % fused.group_elems != 0 ||
        ((uint64_t) rows_lead * (uint64_t) ne0) % (uint64_t) fused.group_elems != 0 ||
        ((uint64_t) rows_trail * (uint64_t) ne0) % (uint64_t) fused.group_elems != 0 ||
        ((uint64_t) rows_lead * codes_row) % 4 != 0 || fused.codes_bytes != codes_total ||
        fused.scales_bytes != scale_total || fused.offset_bytes != offset_total ||
        fused.bytes != codes_total + scale_total + offset_total) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "%s: the recorded planes (codes %llu, scales %llu, offsets %llu of %llu B) are not the layout "
                      "a split at %lld + %lld rows of %lld needs",
                      name.c_str(), (unsigned long long) fused.codes_bytes, (unsigned long long) fused.scales_bytes,
                      (unsigned long long) fused.offset_bytes, (unsigned long long) fused.bytes,
                      (long long) rows_lead, (long long) rows_trail, (long long) ne0);
        err = buf;
        return false;
    }
    a.data = fused.data;
    a.codes_bytes = codes_total;
    a.scales_bytes = scale_total;
    a.offset_bytes = (uint64_t) rows_lead * offset_row;
    a.bytes = a.codes_bytes + a.scales_bytes + a.offset_bytes;
    b.data = (const uint8_t*) fused.data + (uint64_t) rows_lead * codes_row;
    b.codes_bytes = (uint64_t) rows_trail * codes_row + (uint64_t) rows_lead * scale_row;
    b.scales_bytes = (uint64_t) rows_trail * scale_row + (uint64_t) rows_lead * offset_row;
    b.offset_bytes = (uint64_t) rows_trail * offset_row;
    b.bytes = b.codes_bytes + b.scales_bytes + b.offset_bytes;
    return true;
}

}  // namespace

bool WeightTable::pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err,
                             const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    out = 0;
    uint64_t pool = 0, compact = 0;
    int align = 0;
    const bool compacting = skip != nullptr;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, tensors = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &tensors) == 3) { pool = p; align = a; }
            continue;
        }
        if (!compacting) continue;
        char name[256] = {0};
        unsigned long long dst_bytes = 0, dummy = 0;
        int i1 = 0, i2 = 0;
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu", name, &i1, &i2, &dummy, &dummy, &dummy, &dst_bytes) != 7)
            continue;
        if (skip != nullptr && skip->count(name)) continue;
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        compact += (dst_bytes + a - 1) / a * a;
    }
    std::fclose(f);
    if (pool == 0) { err = "no '# align ... pool ...' header in " + path; return false; }
    out = compacting ? compact : pool;
    return true;
}

bool WeightTable::index_code_bits(const std::string& pack_dir, const std::string& name, int& code_bits,
                                  std::string& err) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    code_bits = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        char row[256] = {0};
        unsigned long long dummy = 0;
        long long ne = 0;
        int i1 = 0, i2 = 0, bits = 0;
        // the first ten fields of the row `load` parses: name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu %lld %lld %d", row, &i1, &i2, &dummy, &dummy, &dummy,
                        &dummy, &ne, &ne, &bits) != 10)
            continue;
        if (name == row) { code_bits = bits; break; }
    }
    std::fclose(f);
    return true;
}

bool WeightTable::read_bf16_host(const std::string& name, std::vector<uint16_t>& out, std::string& err) const {
    const auto it = table_.find(name);
    if (it == table_.end()) { err = name + ": no such tensor"; return false; }
    const WeightRef& r = it->second;
    const char* fn = file_name(r.file_id);
    if (fn == nullptr || r.kind != WeightKind::Bf16InF32) { err = name + ": not a bf16 row of a pack file"; return false; }
    const uint64_t elems = (uint64_t) r.elements;
    const bool raw16 = r.src_bytes == elems * 2;
    if (!raw16 && r.src_bytes != elems * 4) { err = name + ": unexpected source size"; return false; }
    std::FILE* f = std::fopen((pack_dir_ + "/" + fn).c_str(), "rb");
    if (!f) { err = "cannot open " + pack_dir_ + "/" + fn; return false; }
    out.resize((size_t) elems);
    bool ok = true;
    if (raw16) {
        ok = read_at(f, r.src_off, out.data(), (size_t) (elems * 2), err, name.c_str());
    } else {
        std::vector<uint32_t> tmp((size_t) std::min<uint64_t>(elems, 1u << 22));
        for (uint64_t done = 0; ok && done < elems;) {
            const uint64_t n = std::min<uint64_t>(tmp.size(), elems - done);
            ok = read_at(f, r.src_off + done * 4, tmp.data(), (size_t) (n * 4), err, name.c_str());
            for (uint64_t i = 0; ok && i < n; ++i) out[(size_t) (done + i)] = (uint16_t) (tmp[(size_t) i] >> 16);
            done += n;
        }
    }
    std::fclose(f);
    return ok;
}

bool WeightTable::load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
                       const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* idx = std::fopen(path.c_str(), "rb");
    if (!idx) { err = "cannot open " + path + " (run tools/pack_index.py)"; return false; }

    uint64_t pool = 0;
    int align = 0;
    std::vector<IndexRow> rows;
    char line[1024];
    while (std::fgets(line, sizeof line, idx)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, t = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &t) == 3) { pool = p; align = a; }
            continue;
        }
        IndexRow r;
        char name[256] = {0};
        int kind = 0;
        // The format is written by tools/pack_index.py and is space-separated with no quoting; a name with a
        // space in it would break the parse, which is why the parser REFUSES rather than taking what it got.
        const int n = std::sscanf(line,
                                  "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNd64 " %" SCNd64 " %d %d %d %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
                                  name, &r.file, &kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes,
                                  &r.ne0, &r.ne1, &r.code_bits, &r.code_bias, &r.group_elems, &r.codebook,
                                  &r.has_offset, &r.codes_bytes, &r.scales_bytes, &r.offset_bytes,
                                  &r.scales_fp16, &r.act_kind);
        if (n != 19) {
            // A malformed index line is a WRONG BYTE OFFSET waiting to happen, and a wrong offset decodes to
            // a plausible weight.  Refuse loudly instead of loading the rows that happened to parse.
            err = "index.txt: could not parse a row (" + std::to_string(n) + " of 19 fields)";
            std::fclose(idx);
            return false;
        }
        r.name = name;
        // plan v0.3 P6: a standalone native pack (tools/iq_pack.py) stores 16-bit floats as they are in the GGUF:
        // index kinds 4 (BF16) and 5 (F16) are copied and take the engine forms of kinds 1 and 3
        if (kind == 4 || kind == 5) {
            r.raw16 = true;
            kind = kind == 4 ? (int) WeightKind::Bf16InF32 : (int) WeightKind::F16InF32;
        }
        r.kind = (WeightKind) kind;
        rows.push_back(r);
    }
    std::fclose(idx);

    if (pool == 0 || rows.empty()) { err = "index.txt has no header or no rows"; return false; }
    // Plan v0.3 P1: a skip set compacts the arena.  Kept rows are re-placed in index order at the index's
    // alignment; skipped rows keep their metadata and get no bytes.
    std::vector<bool> skipped(rows.size(), false);
    const bool compacting = skip != nullptr;
    if (compacting) {
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        uint64_t at = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (skip != nullptr && skip->count(rows[i].name)) { skipped[i] = true; continue; }
            rows[i].dst_off = at;
            at += (rows[i].dst_bytes + a - 1) / a * a;
        }
        pool = at;
    }
    if (arena_bytes < pool) {
        err = "arena is " + std::to_string(arena_bytes) + " B but the index needs " + std::to_string(pool);
        return false;
    }

    // Two pinned staging buffers, both reused.  Pinned because a 5 GB pageable upload spends its time in the
    // driver copying through a bounce buffer, and bounded by CHUNK rather than by the largest tensor.
    //
    // STAGE_OUT IS NOT OPTIONAL.  The first version of this loop converted the values straight into the
    // destination pointer - which is DEVICE memory - from host code.  A host write to a device address is
    // undefined behaviour, and on this driver it does not fault: it corrupts whatever the address maps to in
    // the host's own space, which is nothing at all, so the tensor would have loaded as the UNCONVERTED pack
    // bytes and every BF16 weight would have been read as 32-bit garbage.  Converted data goes to a host
    // buffer and crosses the bus once.
    //
    // STAGE_OUT IS TWICE STAGE_IN because a conversion can now GROW: widening an fp16 scale plane to f32
    // doubles it.  Sized at CHUNK it would have written 8 MiB past the end of a pinned allocation for every
    // one of the 90 widened tensors - a heap corruption that would have been blamed on whatever ran next.
    void* stage_in = nullptr;
    void* stage_out = nullptr;
    if (cudaHostAlloc(&stage_in, CHUNK, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&stage_out, CHUNK * 2, cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc for the staging buffers failed";
        if (stage_in) cudaFreeHost(stage_in);
        if (stage_out) cudaFreeHost(stage_out);
        return false;
    }

    uint8_t* dst_base = (uint8_t*) arena_base;
    std::FILE* cur = nullptr;
    int cur_file = -1;
    table_.clear();
    report_ = LoadReport{};
    pack_dir_ = pack_dir;

    const double t_read0 = now_ms();
    double upload_ms = 0;
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        const IndexRow& r = rows[row_i];
        if (skipped[row_i]) {
            WeightRef wr;
            wr.data = nullptr;
            wr.resident = false;
            wr.bytes = r.dst_bytes;
            wr.ne0 = r.ne0;
            wr.ne1 = r.ne1;
            wr.elements = r.ne0 * (r.ne1 > 0 ? r.ne1 : 1);
            wr.kind = r.kind;
            wr.code_bits = r.code_bits;
            wr.code_bias = r.code_bias;
            wr.group_elems = r.group_elems;
            wr.codebook_iq4nl = r.codebook != 0;
            wr.has_offset = r.has_offset != 0;
            wr.codes_bytes = r.codes_bytes;
            wr.scales_bytes = r.scales_bytes;
            wr.offset_bytes = r.offset_bytes;
            wr.src_off = r.src_off;
            wr.src_bytes = r.src_bytes;
            wr.file_id = r.file;
            wr.scales_fp16 = r.scales_fp16 != 0;
            wr.act_kind = r.act_kind;
            table_[r.name] = wr;
            ++report_.tensors;
            continue;
        }
        if (r.code_bits != 0 && r.dst_bytes == 0) {
            // plan v0.3 P6: a native pack's row that carries a shape only - the GGUF form must serve it
            err = r.name + ": this pack holds the tensor only in its GGUF form (run with --native SHARD1)";
            cudaFreeHost(stage_in); cudaFreeHost(stage_out);
            return false;
        }
        if (r.file != cur_file) {
            if (cur) std::fclose(cur);
            const char* fn = file_name(r.file);
            const std::string p = pack_dir + "/" + (fn ? fn : "?");
            cur = std::fopen(p.c_str(), "rb");
            if (!cur) { err = "cannot open " + p; cudaFreeHost(stage_in); cudaFreeHost(stage_out); return false; }
            cur_file = r.file;
#if !defined(_WIN32)
            // ask for this file's remaining rows up front so their reads overlap
            for (size_t j = row_i; j < rows.size(); ++j)
                if (rows[j].file == r.file && !skipped[j])
                    strata::platform::advise_willneed(fileno(cur), rows[j].src_off, rows[j].src_bytes);
#endif
        }

        // ---- the segment list: what this tensor's bytes are, plane by plane, in both forms
        Seg segs[3];
        int n_segs = 0;
        bool bad = false;
        uint64_t sum_src = 0, sum_dst = 0;
        if (r.codes_bytes != 0) {
            // A quantized tensor: codes, then scales, then the optional offset plane, each contiguous in the
            // source span in that order (pack_index.py verifies the contiguity and refuses otherwise).
            segs[n_segs++] = Seg{0, r.codes_bytes, 0, r.codes_bytes, Conv::Copy};
            if (r.scales_bytes) {
                const uint64_t src_scale_bytes = r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes;
                if (r.scales_fp16 && (r.scales_bytes % 2 || src_scale_bytes * 2 != r.scales_bytes)) {
                    err = r.name + ": an fp16 scale plane of an odd byte count";
                    bad = true;
                }
                segs[n_segs++] = Seg{r.codes_bytes, src_scale_bytes, r.codes_bytes, r.scales_bytes,
                                     r.scales_fp16 ? Conv::WidenF16 : Conv::Copy};
            }
            if (r.offset_bytes) {
                const uint64_t after = r.codes_bytes + (r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes);
                segs[n_segs++] = Seg{after, r.offset_bytes, r.codes_bytes + r.scales_bytes, r.offset_bytes,
                                     Conv::Copy};
            }
        } else {
            // Everything else is one run whose transform is the row's kind.  The two promoted types shrink
            // 4 B/elem to 2; the rest are already the engine form.
            Conv c = Conv::Copy;
            if (r.raw16) c = Conv::Copy;
            else if (r.kind == WeightKind::Bf16InF32) c = Conv::Bf16High;
            else if (r.kind == WeightKind::F16InF32) c = Conv::ToF16;
            const uint64_t elems = (uint64_t) r.ne0 * (uint64_t) (r.ne1 > 0 ? r.ne1 : 1);
            if (c != Conv::Copy && (r.src_bytes != elems * 4 || r.dst_bytes != elems * 2)) {
                // A promoted type is 4 B/elem in and 2 B/elem out, and nothing else.  If those two numbers do
                // not say so, the shape and the byte counts disagree and the element count this loop would
                // use to walk the source is not the element count the pack wrote.
                char buf[320];
                std::snprintf(buf, sizeof buf,
                              "%s: a promoted tensor of %llu elements is %llu B in and %llu B out, not %llu/%llu",
                              r.name.c_str(), (unsigned long long) elems, (unsigned long long) r.src_bytes,
                              (unsigned long long) r.dst_bytes, (unsigned long long) (elems * 4),
                              (unsigned long long) (elems * 2));
                err = buf;
                bad = true;
            }
            segs[n_segs++] = Seg{0, r.src_bytes, 0, r.dst_bytes, c};
        }
        for (int i = 0; i < n_segs; ++i) { sum_src += segs[i].src_bytes; sum_dst += segs[i].dst_bytes; }
        // The segment list is this loop's own idea of the layout, and it is the ONLY thing standing between a
        // mis-sized plane and a wrong byte offset.  It is checked against both recorded totals, not trusted.
        if (!bad && (sum_src != r.src_bytes || sum_dst != r.dst_bytes)) {
            char buf[360];
            std::snprintf(buf, sizeof buf,
                          "%s: the segments cover %llu/%llu B but the index says %llu/%llu - the plane layout "
                          "this loader built is not the one the index describes",
                          r.name.c_str(), (unsigned long long) sum_src, (unsigned long long) sum_dst,
                          (unsigned long long) r.src_bytes, (unsigned long long) r.dst_bytes);
            err = buf;
            bad = true;
        }
        if (bad) { cudaFreeHost(stage_in); cudaFreeHost(stage_out); return false; }

        for (int si = 0; si < n_segs; ++si) {
            const Seg& s = segs[si];
            const bool widening = (s.conv == Conv::WidenF16);
            if (widening && (s.src_bytes & 1ull)) {
                err = r.name + ": an fp16 plane with an odd source byte count";
                cudaFreeHost(stage_in); cudaFreeHost(stage_out);
                return false;
            }
            uint64_t done = 0;
            while (done < s.src_bytes) {
                uint64_t n = std::min(CHUNK, s.src_bytes - done);
                // WIDENING NEVER SPLITS AN ELEMENT.  CHUNK is even, so a full chunk cannot, but the tail of a
                // plane whose length is odd would - and half an fp16 is a plausible-looking scale.
                if (widening && (n & 1ull)) {
                    if (n == 1) { err = r.name + ": an fp16 plane ending on a half element"; cudaFreeHost(stage_in); cudaFreeHost(stage_out); return false; }
                    n -= 1;
                }
                if (!read_at(cur, r.src_off + s.src_off + done, stage_in, (size_t) n, err, r.name.c_str())) {
                    cudaFreeHost(stage_in); cudaFreeHost(stage_out);
                    return false;
                }
                const uint8_t* src = (const uint8_t*) stage_in;
                const void* host_src = src;
                uint64_t out_bytes = n;
                uint64_t out_at = s.dst_off + done;

                switch (s.conv) {
                    case Conv::Copy:
                        break;
                    case Conv::Bf16High: {
                        // THE HIGH 16 BITS ARE THE BF16 ENCODING, exactly - not a rounding.  A bf16 value is
                        // the top half of its f32 image, and the pack promoted it without changing it, so
                        // this is a copy with a stride.
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        uint8_t* o = (uint8_t*) stage_out;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint32_t v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = (uint16_t) (v >> 16);
                            std::memcpy(o + i * 2, &h, 2);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::ToF16: {
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        uint8_t* o = (uint8_t*) stage_out;
                        for (uint64_t i = 0; i < elems; ++i) {
                            float v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = strata::kernels::f16_from_f32(v);
                            std::memcpy(o + i * 2, &h, 2);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::WidenF16: {
                        // fp16 bits -> f32.  EXACT: every fp16 value is an f32 value, including the
                        // subnormals, so this cannot change a single weight - which is why the engine may do
                        // it at all, and why doing it costs 10.88 MiB rather than a second kernel family.
                        const uint64_t elems = n / 2;
                        out_bytes = elems * 4;
                        float* o = (float*) stage_out;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint16_t h;
                            std::memcpy(&h, src + i * 2, 2);
                            o[i] = strata::kernels::f32_from_f16(h);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done * 2;
                        break;
                    }
                }

                const double u0 = now_ms();
                if (cudaMemcpy(dst_base + r.dst_off + out_at, host_src, out_bytes, cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                    err = "cudaMemcpy failed for " + r.name;
                    cudaFreeHost(stage_in); cudaFreeHost(stage_out);
                    return false;
                }
                upload_ms += now_ms() - u0;
                done += n;
            }
        }

        WeightRef wr;
        wr.data = dst_base + r.dst_off;
        wr.bytes = r.dst_bytes;
        wr.ne0 = r.ne0;
        wr.ne1 = r.ne1;
        wr.elements = r.ne0 * (r.ne1 > 0 ? r.ne1 : 1);
        wr.kind = r.kind;
        wr.code_bits = r.code_bits;
        wr.code_bias = r.code_bias;
        wr.group_elems = r.group_elems;
        wr.codebook_iq4nl = r.codebook != 0;
        wr.has_offset = r.has_offset != 0;
        wr.codes_bytes = r.codes_bytes;
        wr.scales_bytes = r.scales_bytes;
        wr.offset_bytes = r.offset_bytes;
        wr.src_off = r.src_off;
        wr.src_bytes = r.src_bytes;
        wr.file_id = r.file;
        wr.scales_fp16 = r.scales_fp16 != 0;
        wr.act_kind = r.act_kind;
        table_[r.name] = wr;

        ++report_.tensors;
        if ((r.kind == WeightKind::Bf16InF32 || r.kind == WeightKind::F16InF32) && !r.raw16) {
            ++report_.re_rounded;
            report_.bytes_saved += r.src_bytes - r.dst_bytes;
        }
    }
    if (cur) std::fclose(cur);
    cudaFreeHost(stage_in);
    cudaFreeHost(stage_out);

    report_.arena_bytes = pool;
    report_.read_ms = now_ms() - t_read0 - upload_ms;
    report_.upload_ms = upload_ms;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "cudaDeviceSynchronize after the load failed"; return false; }
    return true;
}

const WeightRef* WeightTable::find(const std::string& name) const {
    const auto it = table_.find(name);
    return it == table_.end() ? nullptr : &it->second;
}

void WeightTable::hc_q8_names(int64_t n_layers, std::set<std::string>& out) {
    for (int64_t l = 0; l < n_layers; ++l)
        for (const char* h : {"hc_attn_", "hc_ffn_"})
            for (const char* m : {"down", "up"})
                out.insert("blk." + std::to_string(l) + "." + h + m + ".weight");
}

bool WeightTable::load_hc_q8(const std::string& pack_dir, uint64_t& bytes, std::string& err) {
    bytes = 0;
    std::vector<WeightRef*> todo;
    for (auto& [name, w] : table_) {
        const bool hc = name.find(".hc_attn_down.") != std::string::npos || name.find(".hc_attn_up.") != std::string::npos ||
                        name.find(".hc_ffn_down.") != std::string::npos || name.find(".hc_ffn_up.") != std::string::npos;
        if (!hc || w.resident) continue;
        // the pack holds BF16 either promoted to f32 (4 B/elem) or as it is in the GGUF (a native pack, 2 B/elem)
        if (w.kind != WeightKind::Bf16InF32 || w.ne0 % 32 != 0 ||
            (w.src_bytes != (uint64_t) w.elements * 4 && w.src_bytes != (uint64_t) w.elements * 2)) {
            err = "STRATA_HC_REQ8: " + name + " is not a BF16 tensor of whole 32-value blocks";
            return false;
        }
        todo.push_back(&w);
    }
    if (todo.empty()) return true;
    auto al = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    uint64_t total = 0;
    for (const WeightRef* w : todo) total += al((uint64_t) w->elements) + al((uint64_t) w->elements / 32 * 4);
    uint8_t* dev = nullptr;
    if (cudaMalloc((void**) &dev, total) != cudaSuccess) { err = "STRATA_HC_REQ8: cudaMalloc failed"; return false; }
    std::vector<float> src;
    std::vector<int8_t> q;
    std::vector<float> sc;
    uint64_t at = 0;
    for (WeightRef* w : todo) {
        const char* fn = file_name(w->file_id);
        const std::string path = pack_dir + "/" + (fn ? fn : "?");
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "STRATA_HC_REQ8: cannot open " + path; return false; }
        src.resize((size_t) w->elements);
        const bool raw16 = w->src_bytes == (uint64_t) w->elements * 2;
#if defined(_WIN32)
        bool ok = _fseeki64(f, (long long) w->src_off, SEEK_SET) == 0;
#else
        bool ok = fseeko(f, (off_t) w->src_off, SEEK_SET) == 0;   // 64-bit: a pack's dense file can pass 2 GiB
#endif
        if (ok && raw16) {
            std::vector<uint16_t> h(src.size());
            ok = std::fread(h.data(), 2, h.size(), f) == h.size();
            for (size_t i = 0; ok && i < h.size(); ++i) {
                const uint32_t b = (uint32_t) h[i] << 16;   // bf16 -> f32 is exact
                std::memcpy(&src[i], &b, 4);
            }
        } else if (ok) {
            ok = std::fread(src.data(), 4, src.size(), f) == src.size();
        }
        std::fclose(f);
        if (!ok) { err = "STRATA_HC_REQ8: cannot read the source bytes"; return false; }
        const size_t nb = src.size() / 32;
        q.resize(src.size());
        sc.resize(nb);
        for (size_t b = 0; b < nb; ++b) {   // Q8_0's rule: d = amax / 127, q = round-to-nearest-even(x / d)
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
            const float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
            sc[b] = d;
            for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::nearbyint(src[b * 32 + j] * id);
        }
        uint8_t* codes = dev + at;
        at += al(q.size());
        float* scales = (float*) (dev + at);
        at += al(sc.size() * 4);
        if (cudaMemcpy(codes, q.data(), q.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(scales, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "STRATA_HC_REQ8: upload failed";
            return false;
        }
        w->data = codes;
        w->q8_scale = scales;
        w->resident = true;
        w->bytes = q.size() + sc.size() * 4;
    }
    bytes = total;
    return true;
}

WeightTable::~WeightTable() {
    for (void* p : owned_)
        if (p != nullptr) cudaFree(p);
}

bool WeightTable::split_fused(const std::vector<std::string>& shards, const ModelGeometry& g, std::string& err,
                              int64_t layer_begin, int64_t layer_end) {
    struct Work {
        std::string name, prefix;
        const FusedPair* pair = nullptr;
        int64_t ne0 = 0, rows_lead = 0, rows_trail = 0;
        bool from_gguf = false;   // read as BF16, and the pack holds no BF16 bytes to cut the halves from
        uint64_t slice = 0;       // where its BF16 copy starts inside the one allocation
    };
    std::vector<Work> todo;
    uint64_t pool = 0;
    for (const auto& row : table_) {
        const std::string& name = row.first;
        if (name.rfind("blk.", 0) != 0) continue;
        for (const FusedPair& p : kFusedPairs) {
            if (!name.ends_with(p.fused)) continue;
            const std::string prefix = name.substr(0, name.size() - std::strlen(p.fused));
            // A file that carries the split names needs nothing here: its rows already ARE the two tensors.  This
            // is the whole of the "no behaviour change without the fused names" guarantee.
            if (table_.count(prefix + p.lead) != 0 || table_.count(prefix + p.trail) != 0) break;
            if (layer_begin >= 0) {
                const long long layer = std::strtoll(name.c_str() + 4, nullptr, 10);
                if (layer < layer_begin || layer >= layer_end) break;
            }
            Work w;
            w.name = name;
            w.prefix = prefix;
            w.pair = &p;
            if (!fused_shape(g, p.shape, w.ne0, w.rows_lead, w.rows_trail)) {
                err = name + ": this geometry has no shape for the fused pair";
                return false;
            }
            const WeightRef& fused = row.second;
            if (fused.ne0 != w.ne0 || fused.ne1 != w.rows_lead + w.rows_trail) {
                char buf[320];
                std::snprintf(buf, sizeof buf, "%s is [%lld, %lld]; the fused pair wants [%lld, %lld + %lld]",
                              name.c_str(), (long long) fused.ne0, (long long) fused.ne1, (long long) w.ne0,
                              (long long) w.rows_lead, (long long) w.rows_trail);
                err = buf;
                return false;
            }
            if (p.bf16) {
                // The halves are read as BF16.  The arena's own bytes serve them when the fused row is a plain
                // BF16 / F32 row; otherwise (the live pack: a shape-only row, the tensor quantized in the GGUF)
                // the GGUF's blocks are dequantized into the copy below.
                const uint64_t elem = (!fused.quantized() && fused.data != nullptr)
                                          ? (fused.kind == WeightKind::Bf16InF32 ? 2u
                                             : fused.kind == WeightKind::F32 ? 4u : 0u)
                                          : 0u;
                if (elem != 0 && fused.bytes != (uint64_t) fused.elements * elem) {
                    err = name + ": the arena bytes do not match the row's element count";
                    return false;
                }
                if (elem == 0) {
                    w.from_gguf = true;
                    w.slice = (pool + 255) & ~(uint64_t) 255;
                    pool = w.slice + (uint64_t) w.ne0 * (uint64_t) (w.rows_lead + w.rows_trail) * 2;
                }
            }
            todo.push_back(std::move(w));
            break;
        }
    }
    if (todo.empty()) return true;

    // STRATA_HC_REQ8 (`load_hc_q8`) reads a SKIPPED row's values back out of the pack file by that row's own span,
    // and a fused view has none: it would quantize a row whose source is not there.  Refuse rather than run the
    // experiment on something it cannot see.  (STRATA_HC_Q8 - NativeDense's Q8_0 read - needs nothing here: it
    // quantizes the resident BF16 `down` views per row, exactly as it does the split names.)
    if (const char* e = std::getenv("STRATA_HC_REQ8"); e != nullptr && std::atoi(e) != 0) {
        err = "STRATA_HC_REQ8 is not supported with a fused pack (" + todo.front().name +
              " and the other fused tensors): the experiment reads its source bytes from the pack file";
        return false;
    }

    // ONE allocation for every BF16 copy: `load` makes one cudaMalloc per matrix and the driver backs each with a
    // 2 MiB granule (see src/core/native_dense.cpp), which for the ~82 hyper-connection copies of 4.26 MiB would
    // cost ~140 MiB of slack.
    uint8_t* copies = nullptr;
    if (pool != 0) {
        if (cudaMalloc((void**) &copies, pool) != cudaSuccess) {
            cudaGetLastError();
            err = "fused views: cudaMalloc of " + std::to_string(pool) + " B for the BF16 copies failed";
            return false;
        }
        owned_.push_back(copies);
    }
    // the shards, opened once and only when a fused row has to be dequantized from the GGUF
    std::vector<std::unique_ptr<strata::GgufFile>> files(shards.size());
    auto gguf_tensor = [&](const std::string& name, const strata::GgufFile*& file) -> const strata::TensorInfo* {
        for (size_t i = 0; i < shards.size(); ++i) {
            if (!files[i]) {
                try {
                    files[i] = std::make_unique<strata::GgufFile>(shards[i]);
                } catch (const std::exception& error) {
                    err = std::string("fused views: ") + error.what();
                    return nullptr;
                }
            }
            if (const strata::TensorInfo* t = files[i]->find(name)) {
                file = files[i].get();
                return t;
            }
        }
        return nullptr;
    };

    for (const Work& w : todo) {
        const WeightRef fused = table_.at(w.name);
        WeightRef a = fused, b = fused;   // everything the fused row carries; the shape and the planes follow
        a.ne1 = w.rows_lead;
        b.ne1 = w.rows_trail;
        a.elements = w.ne0 * w.rows_lead;
        b.elements = w.ne0 * w.rows_trail;
        // a view has no span of its own in the pack file: the two readers of `src_off` (`read_bf16_host` and
        // `load_hc_q8`) are refused for the fused case
        a.src_off = 0;
        a.src_bytes = 0;
        b.src_off = 0;
        b.src_bytes = 0;

        if (w.pair->bf16 && !w.from_gguf) {
            if (!split_resident(fused, w.name, w.ne0, w.rows_lead, w.rows_trail, a, b, err)) return false;
            a.resident = b.resident = true;
        } else if (w.pair->bf16) {
            // ---- the halves the kernels read as BF16 (`gdn_ab_multi`, `gr_read`, the prompt path's `bf16_proj`):
            //      the fused row is Q8_0 / Q5_K in the file and shape-only in the pack, so dequantize it once and
            //      let the two views be the two halves of that one copy
            if (shards.empty()) {
                err = w.name + ": the fused halves are read as BF16 and the pack holds no bytes for them - pass the "
                               "GGUF shards (--native)";
                return false;
            }
            const strata::GgufFile* file = nullptr;
            const strata::TensorInfo* t = gguf_tensor(w.name, file);
            if (t == nullptr) {
                if (err.empty()) err = w.name + ": not in the GGUF shards, so its halves cannot be dequantized";
                return false;
            }
            const uint64_t rows_total = (uint64_t) (w.rows_lead + w.rows_trail);
            int block_elems = 0, block_bytes = 0;
            if (t->shape.size() != 2 || t->shape[0] != (uint64_t) w.ne0 || t->shape[1] != rows_total ||
                !strata::block_geometry(t->type, block_elems, block_bytes) || block_elems <= 0 || block_bytes <= 0 ||
                w.ne0 % block_elems != 0) {
                err = w.name + ": the GGUF tensor is not the fused shape of whole blocks";
                return false;
            }
            const uint64_t blocks = (uint64_t) w.ne0 / (uint64_t) block_elems * rows_total;
            const uint64_t need = blocks * (uint64_t) block_bytes;
            const uint64_t payload = file->file_size() - file->data_start();
            if (t->offset > payload || need > payload - t->offset) {
                err = w.name + ": the GGUF payload is truncated";
                return false;
            }
            const uint8_t* src = file->tensor_data(*t);
            std::vector<float> values((size_t) ((uint64_t) w.ne0 * rows_total));
            for (uint64_t blk = 0; blk < blocks; ++blk) {
                if (!dequant_block(t->type, src + blk * (uint64_t) block_bytes,
                                   values.data() + blk * (uint64_t) block_elems, block_elems)) {
                    err = w.name + ": no reference dequantizer for GGUF type " + t->type_name();
                    return false;
                }
            }
            std::vector<uint16_t> bf16(values.size());
            for (size_t i = 0; i < values.size(); ++i) bf16[i] = bf16_of(values[i]);
            uint8_t* dst = copies + w.slice;
            if (cudaMemcpy(dst, bf16.data(), bf16.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "fused views: cudaMemcpy of the BF16 copy of " + w.name + " failed";
                return false;
            }
            for (WeightRef* v : {&a, &b}) {
                v->kind = WeightKind::Bf16InF32;
                v->bytes = (uint64_t) v->elements * 2;
                v->code_bits = 0;
                v->code_bias = 0;
                v->group_elems = 0;
                v->codebook_iq4nl = false;
                v->has_offset = false;
                v->codes_bytes = 0;
                v->scales_bytes = 0;
                v->offset_bytes = 0;
                v->scales_fp16 = false;
                v->act_kind = 0;
                v->resident = true;
            }
            a.data = dst;
            b.data = dst + (uint64_t) w.rows_lead * (uint64_t) w.ne0 * 2;
        } else {
            // ---- the halves the GDN kernels read natively.  `native_mmvq` / `native_proj` take (type, data, n_in,
            //      n_out) with no weight stride, so a trailing view is a pointer offset by the leading rows' bytes
            //      in THAT type's block layout.
            if (fused.native_data == nullptr && fused.data == nullptr) {
                err = w.name + ": neither a native GGUF projection nor arena bytes (run with --native)";
                return false;
            }
            if (fused.native_data != nullptr) {
                int block_elems = 0, block_bytes = 0;
                if (!strata::kernels::native_mmvq_supported(fused.native_type) ||
                    !strata::block_geometry((uint32_t) fused.native_type, block_elems, block_bytes) ||
                    block_elems <= 0 || block_bytes <= 0 || w.ne0 % block_elems != 0) {
                    err = w.name + ": the native type has no block geometry that divides the row width";
                    return false;
                }
                const uint64_t row_bytes = (uint64_t) w.ne0 / (uint64_t) block_elems * (uint64_t) block_bytes;
                // the block arithmetic against the kernel's own size for the whole matrix and for each half
                const uint64_t total = strata::kernels::native_mmvq_weight_bytes(
                    fused.native_type, (int) w.ne0, (int) (w.rows_lead + w.rows_trail));
                const uint64_t lead = strata::kernels::native_mmvq_weight_bytes(fused.native_type, (int) w.ne0,
                                                                               (int) w.rows_lead);
                const uint64_t trail = strata::kernels::native_mmvq_weight_bytes(fused.native_type, (int) w.ne0,
                                                                                (int) w.rows_trail);
                if (total != row_bytes * (uint64_t) (w.rows_lead + w.rows_trail) ||
                    lead != row_bytes * (uint64_t) w.rows_lead || lead + trail != total) {
                    err = w.name + ": the native block layout does not split at this row count";
                    return false;
                }
                a.native_data = fused.native_data;
                b.native_data = (const uint8_t*) fused.native_data + lead;
            }
            if (fused.data != nullptr && !split_resident(fused, w.name, w.ne0, w.rows_lead, w.rows_trail, a, b, err))
                return false;
        }
        table_[w.prefix + w.pair->lead] = a;
        table_[w.prefix + w.pair->trail] = b;
    }
    if (copies != nullptr && cudaDeviceSynchronize() != cudaSuccess) {
        err = "fused views: cudaDeviceSynchronize after the BF16 copies failed";
        return false;
    }
    std::fprintf(stderr, "strata: fused projections: %zu tensors split into their two halves (%.1f MiB of BF16 "
                         "copies)\n",
                 todo.size(), (double) pool / 1048576.0);
    return true;
}

}  // namespace strata::core
