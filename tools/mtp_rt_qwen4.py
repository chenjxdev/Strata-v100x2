"""tools/mtp_rt_qwen4.py - the IN-FILE nextn block of a qwen4exp model as the engine's MTP draft layer.

    python tools/mtp_rt_qwen4.py --gguf <model>-00001-of-00002.gguf --blk 40 \
        --out /data/models/qwen4-35b-a3b-ud-q4-k-xl/mtp-rt

tools/mtp_rt.py cannot do this model: it wants a separate `mtp.*` BF16 GGUF (Flash-Next's MTP block, 512 Q2_0
experts).  Qwen4-35B-A3B keeps its one nextn block INSIDE the trunk shards as `blk.40.*`, quantized like the rest
of the file (Q5_K), with llama.cpp's qwen4exp names (`nextn.eh_proj` / `nextn.enorm` / `nextn.hnorm` /
`nextn.hc_head_*`) instead of the checkpoint's `fc_*` / `hyper_connection_mixer.*` / `attn_hyper_connection.*`.

What this writes, in the layout src/core/mtp.cpp reads (dense.txt: `name kind rows cols offset bytes`, rows = the
output axis, cols = the input axis):

  experts.bin   the block's 256 routed experts in the engine's blob layout (`include/strata/kernels/cpu/expert.hpp`):
                gate/up rows interleaved (2r = gate r, 2r+1 = up r), then down rows; the Q2_0 codes in one plane and
                the fp16 scales in another.  The file's Q5_K experts are dequantized and requantized to Q2_0 with a
                per-block scale search (the same grid {-1,0,1,2} x d the blob decodes, tools/mtp_pack.py's q2_0).
  dense.bin     every other tensor: the projections as Q8_0 (ggml's reference rounding, the engine's multi-column
                MMVQ), the hyper-connection / router weights as BF16, the RMSNorm weights as F32.
  dense.txt     the index.

Two things differ from the Flash-Next conversion and are deliberate:

  * `nextn.eh_proj` [2*n_embd, n_embd] consumes concat(enorm(e), hnorm(h)) along the input axis, so it is split
    into `fc_embedding.weight` (the first n_embd input columns) and `fc_hidden.weight` (the last n_embd) - what
    the engine's two MMVQs and `add_streams_broadcast` compute is the same vector.
  * no "+1" is folded into the norms: llama.cpp's qwen4exp graph multiplies by the stored gamma
    (`build_norm(..., LLM_NORM_RMS)`), and its converter already folded (1 + w) into the hyper-connection gammas.

The hidden-input norm is per hyper-connection stream in this model (llama.cpp reshapes h to [n_embd, hc, T] and
RMSes each stream with its slice of the [n_embd, hc] gamma), so the engine must be started with
`--mtp-hnorm stream`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

# the geometry this script is written for (include/strata/core/geometries/qwen4_35b.hpp)
N_EMBD, HC, HC_LR = 2048, 4, 256
N_HEAD, N_HEAD_KV, HEAD_DIM = 16, 2, 256
N_EXPERT, N_FF, N_FF_SHEXP = 256, 512, 512
QK, BB = 64, 18
BLOB = 3 * (N_EMBD * N_FF * BB // QK)          # 884,736
ROW_GU, ROW_D = N_EMBD * 2 // 8, N_FF * 2 // 8  # 512, 128
SC_GU, SC_D = N_EMBD // QK, N_FF // QK          # 32, 8

Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
      "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q2_0(x: np.ndarray) -> np.ndarray:
    """[..., n] float32 -> bytes of Q2_0 blocks (fp16 d, 16 bytes of 2-bit codes, code = q + 1, 4 per byte).

    The grid the blob decodes is {-1, 0, 1, 2} x d; d is searched per block for the least squared error over that
    grid (the ggml reference sets d = max|w| and never reaches the +2 level).
    """
    b = x.reshape(-1, QK).astype(np.float32)
    amax = np.abs(b).max(axis=1, keepdims=True)
    best_err = np.full((b.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(b * inv), -1, 2)
        err = ((q * d - b) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)                      # quantize against the STORED scale
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(b * inv), -1, 2) + 1).astype(np.uint8)      # 0..3
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((b.shape[0], BB), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out


def deq_q2_0(blob: np.ndarray) -> np.ndarray:
    b = blob.reshape(-1, BB)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    qs = b[:, 2:]
    codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, QK).astype(np.float32)
    return ((codes - 1.0) * d).reshape(-1)


def blob_of(gu: np.ndarray, dn: np.ndarray) -> bytes:
    """gu: (2*N_FF, N_EMBD) float32 rows (gate rows first, then up rows); dn: (N_EMBD, N_FF)."""
    gub = q2_0(gu).reshape(2 * N_FF, SC_GU, BB)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:N_FF]          # gate r at row 2r
    inter[1::2] = gub[N_FF:]          # up r at row 2r+1
    dnb = q2_0(dn).reshape(N_EMBD, SC_D, BB)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    assert len(out) == BLOB, (len(out), BLOB)
    return out


def to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> the uint16 high half (round to nearest even), the engine's BF16 image."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


class Reader:
    def __init__(self, path: str):
        self.r = gguf.GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}

    def f32(self, name: str) -> np.ndarray:
        """float32, rows = the output axis (ne1), cols = the input axis (ne0); 1-D tensors stay 1-D."""
        t = self.t[name]
        ty = int(t.tensor_type)
        d = np.asarray(t.data)
        if ty == 0:
            return np.asarray(d, dtype=np.float32)
        if ty == 30:                                  # BF16
            return (np.ascontiguousarray(d).view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)
        return np.asarray(quants.dequantize(d, gguf.GGMLQuantizationType(ty)), dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the shard holding the nextn block")
    ap.add_argument("--blk", type=int, default=40, help="the nextn block's index (block_count - 1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-experts", type=int, default=4, help="experts whose requantization error is reported")
    ap.add_argument("--native-experts", action="store_true",
                    help="keep the block's experts in the file's own GGUF formats (no requantization): experts.bin "
                         "becomes [gate rows | up rows | down rows] per expert and experts_native.txt says "
                         "`gu_type d_type`, which the engine's native grouped kernel reads.  Costs ~2.4x the VRAM "
                         "of the Q2_0 blob and buys a much closer draft layer.")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = Reader(a.gguf)
    p = "blk.%d." % a.blk
    n = "blk.%d.nextn." % a.blk

    def need(name: str) -> np.ndarray:
        if name not in R.t:
            sys.exit("missing tensor " + name)
        return R.f32(name)

    # ---- the routed experts
    gate = np.asarray(R.t[p + "ffn_gate_exps.weight"].data)
    up = np.asarray(R.t[p + "ffn_up_exps.weight"].data)
    down = np.asarray(R.t[p + "ffn_down_exps.weight"].data)
    assert gate.shape == (N_EXPERT, N_FF, N_EMBD // 256 * 176) and down.shape == (N_EXPERT, N_EMBD, N_FF // 256 * 176), \
        (gate.shape, up.shape, down.shape)
    errs = []
    if a.native_experts:
        # [gate rows | up rows | down rows] per expert, the file's own blocks: a byte copy, nothing requantized.
        gu_type = int(R.t[p + "ffn_gate_exps.weight"].tensor_type)
        d_type = int(R.t[p + "ffn_down_exps.weight"].tensor_type)
        assert int(R.t[p + "ffn_up_exps.weight"].tensor_type) == gu_type
        blob = gate.shape[1] * gate.shape[2] * 2 + down.shape[1] * down.shape[2]
        with open(out / "experts.bin", "wb") as f:
            for e in range(N_EXPERT):
                f.write(gate[e].tobytes())
                f.write(up[e].tobytes())
                f.write(down[e].tobytes())
        (out / "experts_native.txt").write_text("%d %d\n" % (gu_type, d_type), encoding="utf-8")
        print("experts.bin %d B (%d x %d, native gu_type %d d_type %d) -> %s" %
              (N_EXPERT * blob, N_EXPERT, blob, gu_type, d_type, out))
        del gate, up, down
        return write_dense(out, R, p, n, need)
    with open(out / "experts.bin", "wb") as f:
        for e in range(N_EXPERT):
            g = np.asarray(quants.dequantize(gate[e], gguf.GGMLQuantizationType.Q5_K), dtype=np.float32)
            u = np.asarray(quants.dequantize(up[e], gguf.GGMLQuantizationType.Q5_K), dtype=np.float32)
            d = np.asarray(quants.dequantize(down[e], gguf.GGMLQuantizationType.Q5_K), dtype=np.float32)
            assert g.shape == (N_FF, N_EMBD) and d.shape == (N_EMBD, N_FF), (g.shape, d.shape)
            blob = blob_of(np.concatenate([g, u], axis=0), d)
            f.write(blob)
            if e < a.check_experts:
                # the blob keeps the codes and the scales in two planes; decode them back from there
                codes = np.frombuffer(blob[:2 * N_FF * ROW_GU + N_EMBD * ROW_D], dtype=np.uint8)
                sc = np.frombuffer(blob[2 * N_FF * ROW_GU + N_EMBD * ROW_D:], dtype=np.uint8)
                gu_c = codes[:2 * N_FF * ROW_GU].reshape(2 * N_FF, SC_GU, 16)
                dn_c = codes[2 * N_FF * ROW_GU:].reshape(N_EMBD, SC_D, 16)
                gu_s = sc[:2 * N_FF * SC_GU * 2].reshape(2 * N_FF, SC_GU, 2)
                dn_s = sc[2 * N_FF * SC_GU * 2:].reshape(N_EMBD, SC_D, 2)
                back_gu = deq_q2_0(np.concatenate([gu_s, gu_c], axis=2).reshape(-1, BB)).reshape(2 * N_FF, N_EMBD)
                back_dn = deq_q2_0(np.concatenate([dn_s, dn_c], axis=2).reshape(-1, BB)).reshape(N_EMBD, N_FF)
                ref_gu = np.concatenate([g, u], axis=0)
                for ref, got2 in ((ref_gu, back_gu), (d, back_dn)):
                    errs.append(float(np.sqrt(((got2 - ref) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-12)))
            if (e + 1) % 32 == 0:
                print("  experts %d/%d" % (e + 1, N_EXPERT), flush=True)
    del gate, up, down
    print("experts.bin %d B (%d x %d, Q2_0 blob)" % (N_EXPERT * BLOB, N_EXPERT, BLOB))
    return write_dense(out, R, p, n, need, errs, a.check_experts)


def write_dense(out, R, p, n, need, errs=(), check_experts=0) -> int:
    # ---- the dense tensors, under the names src/core/mtp.cpp reads
    eh = need(n + "eh_proj.weight")                     # (n_embd, 2*n_embd): concat(enorm(e), hnorm(h))
    assert eh.shape == (N_EMBD, 2 * N_EMBD), eh.shape
    hc_attn_di = need(p + "hc_attn_down_inject.weight")  # (hc_lr + hc, hc*n_embd)
    hc_ffn_di = need(p + "hc_ffn_down_inject.weight")
    hc_head_down = need(n + "hc_head_down.weight")       # (hc_lr, hc*n_embd)
    assert hc_attn_di.shape == (HC_LR + HC, HC * N_EMBD) and hc_head_down.shape == (HC_LR, HC * N_EMBD), \
        (hc_attn_di.shape, hc_head_down.shape)
    tensors: list[tuple[str, str, np.ndarray]] = [
        ("fc_embedding.weight", "q8_0", eh[:, :N_EMBD]),
        ("fc_hidden.weight", "q8_0", eh[:, N_EMBD:]),
        ("pre_fc_norm_embedding.weight", "f32", need(n + "enorm.weight").reshape(1, -1)),
        ("pre_fc_norm_hidden.weight", "f32", need(n + "hnorm.weight").reshape(1, -1)),
        ("self_attn.q_proj.weight", "q8_0", need(p + "attn_q.weight")),
        ("self_attn.k_proj.weight", "q8_0", need(p + "attn_k.weight")),
        ("self_attn.v_proj.weight", "q8_0", need(p + "attn_v.weight")),
        ("self_attn.o_proj.weight", "q8_0", need(p + "attn_output.weight")),
        ("self_attn.q_norm.weight", "f32", need(p + "attn_q_norm.weight").reshape(1, -1)),
        ("self_attn.k_norm.weight", "f32", need(p + "attn_k_norm.weight").reshape(1, -1)),
        ("attn_hyper_connection.hc_norm.weight", "f32", need(p + "hc_attn_norm.weight").reshape(1, -1)),
        ("attn_hyper_connection.input_mix_weight_down.weight", "bf16", hc_attn_di[:HC_LR]),
        ("attn_hyper_connection.block_inject_weight.weight", "bf16", hc_attn_di[HC_LR:]),
        ("attn_hyper_connection.input_mix_weight_up.weight", "bf16", need(p + "hc_attn_up.weight")),
        ("mlp_hyper_connection.hc_norm.weight", "f32", need(p + "hc_ffn_norm.weight").reshape(1, -1)),
        ("mlp_hyper_connection.input_mix_weight_down.weight", "bf16", hc_ffn_di[:HC_LR]),
        ("mlp_hyper_connection.block_inject_weight.weight", "bf16", hc_ffn_di[HC_LR:]),
        ("mlp_hyper_connection.input_mix_weight_up.weight", "bf16", need(p + "hc_ffn_up.weight")),
        ("hyper_connection_mixer.hc_norm.weight", "f32", need(n + "hc_head_norm.weight").reshape(1, -1)),
        ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hc_head_down),
        ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", need(n + "hc_head_up.weight")),
        ("mlp.gate.weight", "bf16", need(p + "ffn_gate_inp.weight")),
        ("mlp.shared_expert.gate_proj.weight", "q8_0", need(p + "ffn_gate_shexp.weight")),
        ("mlp.shared_expert.up_proj.weight", "q8_0", need(p + "ffn_up_shexp.weight")),
        ("mlp.shared_expert.down_proj.weight", "q8_0", need(p + "ffn_down_shexp.weight")),
        ("mlp.shared_expert_gate.weight", "bf16", need(p + "ffn_gate_inp_shexp.weight").reshape(1, -1)),
    ]
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, arr in tensors:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            if kind == "q8_0":
                assert name in Q8 and arr.ndim == 2 and arr.shape[1] % 32 == 0, (name, arr.shape)
                raw, rows, cols = q8_0(arr), arr.shape[0], arr.shape[1]
            elif kind == "bf16":
                raw, rows, cols = to_bf16(arr).tobytes(), arr.shape[0], arr.shape[1]
            else:
                raw, rows, cols = arr.tobytes(), arr.shape[0], arr.shape[1]
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("dense.bin %d B, %d tensors -> %s" % (off, len(lines), out))
    if errs:
        print("requantization error (Q5_K -> Q2_0, relative RMS over %d experts): %.4f" %
              (check_experts, float(np.mean(errs))))
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
