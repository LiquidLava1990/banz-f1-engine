#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Precompute exact DSpine2 TG [V, 512] and TSV [V, 1024] BF16 serial-table file.

Output binary format (`dspine2_tables.bin`, 256-byte aligned header + payloads):
  Header (256 bytes, little-endian):
    [0:8]    magic          = b"DSP2TBL1"
    [8:12]   version        = 1 (uint32)
    [12:16]  vocab_size     = 154880 (uint32)
    [16:20]  msg_size       = 512 (uint32, R)
    [20:24]  transfer_rank  = 1024 (uint32, C)
    [24:28]  dtype_code     = 6 (uint32, kTpcDtBf16)
    [28:32]  flags          = 0 (uint32)
    [32:40]  tg_offset      = 256 (uint64)
    [40:48]  tg_bytes       = V * R * 2 (uint64, 158,597,120 B)
    [48:56]  tsv_offset     = 256 + tg_bytes (uint64)
    [56:64]  tsv_bytes      = V * 2 * R * 2 (uint64, 317,194,240 B)
    [64:68]  tg_crc32       = IEEE CRC-32 of TG payload (uint32)
    [68:72]  tsv_crc32      = IEEE CRC-32 of TSV payload (uint32)
    [72:76]  sqrt_c_f32     = float32(sqrt(C)) = 32.0f
    [76:80]  norm_eps_f32   = float32(1e-5f)
    [80:256] reserved zeros

Exact equations (GLM53_EXACT_MATH_CONTRACT.md Section 7.3):
  TG[v]  = bf16_rne((lm_head[v].f32 * norm.weight.f32) @ injection.writes.4.weight.f32)
  TSV[v] = bf16_rne((sqrt(C) * transfer_codes[v].f32) @
                    cat([injection.predecessor_gate.weight,
                         injection.message.weight], dim=0).f32.T)

Synapse tensor views (dim0 fastest):
  TG:  BF16 [512, 154880]  (row-major [154880, 512])
  TSV: BF16 [1024, 154880] (row-major [154880, 1024], cols 0..511=s_g, 512..1023=v_m)
"""

import argparse
import json
import math
import os
import struct
import time
import zlib

import numpy as np
import torch


MAGIC = b"DSP2TBL1"
VERSION = 1
HEADER_BYTES = 256
TPC_DT_BF16 = 6


def _require(cond: object, msg: object = "invariant check failed") -> None:
    """Enforce a runtime invariant unconditionally (never stripped by python -O)."""
    if not cond:
        raise ValueError(str(msg))


def read_safetensors_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return 8 + hdr_len, hdr


def load_st_tensor_bf16(path: str, data_base: int, hdr: dict, name: str) -> torch.Tensor:
    meta = hdr[name]
    dt = meta["dtype"]
    shape = meta["shape"]
    off0, off1 = meta["data_offsets"]
    nbytes = off1 - off0
    with open(path, "rb") as f:
        f.seek(data_base + off0)
        raw = f.read(nbytes)
    if dt == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(u16).view(torch.bfloat16).reshape(shape)
    if dt == "F32":
        f32 = np.frombuffer(raw, dtype=np.float32).copy()
        return torch.from_numpy(f32).reshape(shape).to(torch.bfloat16)
    raise ValueError(f"Unsupported dtype {dt} for tensor {name}")


def load_lm_head_from_bnzw(pack_dir: str, world_size: int = 4) -> torch.Tensor:
    shards = []
    for r in range(world_size):
        p = os.path.join(pack_dir, f"rank{r}.bnzw")
        with open(p, "rb") as f:
            hdr = struct.unpack("<8sIIIIIIQQQQ", f.read(64))
            toc_off, toc_len, data_off = hdr[7], hdr[8], hdr[9]
            f.seek(toc_off)
            toc = json.loads(f.read(toc_len))
            entry = None
            for t in toc["tensors"]:
                if t["name"] == "lm_head.weight":
                    entry = t
                    break
            if entry is None:
                raise RuntimeError(f"lm_head.weight not found in {p}")
            if entry["dtype"] != "BF16":
                raise RuntimeError(f"Expected BF16 lm_head.weight, got {entry['dtype']}")
            f.seek(data_off + entry["offset"])
            raw = f.read(entry["nbytes"])
            u16 = np.frombuffer(raw, dtype=np.uint16).copy()
            shards.append(torch.from_numpy(u16).view(torch.bfloat16).reshape(entry["shape"]))
    return torch.cat(shards, dim=0).contiguous()


def load_embed_rows_from_bnzw(pack_dir: str, ids: list[int]) -> torch.Tensor:
    p = os.path.join(pack_dir, "rank0.bnzw")
    with open(p, "rb") as f:
        hdr = struct.unpack("<8sIIIIIIQQQQ", f.read(64))
        toc_off, toc_len, data_off = hdr[7], hdr[8], hdr[9]
        f.seek(toc_off)
        toc = json.loads(f.read(toc_len))
        entry = None
        for t in toc["tensors"]:
            if t["name"] == "model.language_model.embed_tokens.weight":
                entry = t
                break
        if entry is None:
            raise RuntimeError(f"embed_tokens.weight not found in {p}")
        hdim = entry["shape"][1]
        row_bytes = hdim * 2
        out = []
        for tid in ids:
            f.seek(data_off + entry["offset"] + tid * row_bytes)
            u16 = np.frombuffer(f.read(row_bytes), dtype=np.uint16).copy()
            out.append(torch.from_numpy(u16).view(torch.bfloat16))
        return torch.stack(out, dim=0)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return xf * inv * w.float()


def apply_rope_neox_128(x: torch.Tensor, pos: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    half = x.shape[-1] // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    ang = pos.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    c = torch.cos(ang).unsqueeze(1)
    s = torch.sin(ang).unsqueeze(1)
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def grouped_conv2(h: torch.Tensor, delta: torch.Tensor, base_k: torch.Tensor) -> torch.Tensor:
    # h: [B, 4096], delta: [B, 2, 256], base_k: [2, 4096]
    b_len = h.shape[0]
    coef = base_k.float().view(1, 2, 256, 16) + delta.float().unsqueeze(-1)
    coef = coef.reshape(b_len, 2, 4096)
    hf = h.float()
    y = coef[:, 0] * hf
    if b_len > 1:
        y[1:] = y[1:] + coef[1:, 1] * hf[:-1]
    return y


def verify_against_oracle(
    st_path: str,
    data_base: int,
    st_hdr: dict,
    pack_dir: str,
    oracle_dir: str,
    out_path: str,
    lm_head: torch.Tensor,
) -> None:
    print(f"[VERIFY] Checking serialized {out_path} against oracle {oracle_dir}...", flush=True)
    with open(out_path, "rb") as f:
        hb = f.read(HEADER_BYTES)
        magic, ver, vocab, msg_r, tr_c, dt_code, flags, tg_off, tg_nb, tsv_off, tsv_nb, tg_crc, tsv_crc, sc_f, eps_f = struct.unpack(
            "<8sIIIIIIQQQQIIff", hb[:80]
        )
        _require(magic == MAGIC and ver == VERSION and dt_code == TPC_DT_BF16, "Invalid DSpine2 table header")
        _require(vocab == 154880 and msg_r == 512 and tr_c == 1024, "Unexpected DSpine2 table dimensions")
        f.seek(tg_off)
        tg_raw = f.read(tg_nb)
        f.seek(tsv_off)
        tsv_raw = f.read(tsv_nb)
    _require((zlib.crc32(tg_raw) & 0xFFFFFFFF) == tg_crc, "TG CRC32 mismatch")
    _require((zlib.crc32(tsv_raw) & 0xFFFFFFFF) == tsv_crc, "TSV CRC32 mismatch")

    tg_bf16 = torch.from_numpy(np.frombuffer(tg_raw, dtype=np.uint16).copy()).view(torch.bfloat16).reshape(vocab, msg_r)
    tsv_bf16 = torch.from_numpy(np.frombuffer(tsv_raw, dtype=np.uint16).copy()).view(torch.bfloat16).reshape(vocab, 2 * msg_r)

    # Load all DSpine2 backbone tensors and oracle taps [5, 14, 24, 33, 42]
    w = {}
    for k, meta in st_hdr.items():
        if k == "__metadata__" or meta["dtype"] == "BOOL":
            continue
        w[k] = load_st_tensor_bf16(st_path, data_base, st_hdr, k)

    taps = []
    for lid in (5, 14, 24, 33, 42):
        tp = os.path.join(oracle_dir, f"tap_post_l{lid}_4stream.f32")
        arr = np.fromfile(tp, dtype=np.float32).reshape(5, 4, 4096)
        taps.append(torch.from_numpy(arr.mean(axis=1)))
    target_cat = torch.cat(taps, dim=-1)  # [5, 20480]

    anchor_id = 12089
    mask_id = 154856
    emb_pair = load_embed_rows_from_bnzw(pack_dir, [anchor_id, mask_id])
    blk_emb = torch.cat([emb_pair[0:1], emb_pair[1:2].expand(15, -1)], dim=0)

    t_ctx, b_len = 5, 16
    pos_ctx = torch.arange(t_ctx, dtype=torch.int64)
    pos_blk = torch.arange(t_ctx, t_ctx + b_len, dtype=torch.int64)
    ctx = rms_norm_f32(target_cat @ w["fc.weight"].float().t(), w["hidden_norm.weight"], 1e-5)
    hidden = blk_emb.float().clone()
    pre_last = rms_last = feat_last = None
    for l in range(5):
        p = f"layers.{l}"
        res = hidden
        h = rms_norm_f32(hidden, w[f"{p}.input_layernorm.weight"], 1e-5)
        ac = (h @ w[f"{p}.attention_conv.kernel_projection.weight"].float().t()).view(b_len, 2, 2, 256)
        ab = w[f"{p}.attention_conv.base_kernel"]
        h = grouped_conv2(h, ac[:, 0], ab[0])
        q = apply_rope_neox_128(
            rms_norm_f32((h @ w[f"{p}.self_attn.q_proj.weight"].float().t()).view(b_len, 32, 128), w[f"{p}.self_attn.q_norm.weight"], 1e-5),
            pos_blk,
        )
        kb = apply_rope_neox_128(
            rms_norm_f32((h @ w[f"{p}.self_attn.k_proj.weight"].float().t()).view(b_len, 8, 128), w[f"{p}.self_attn.k_norm.weight"], 1e-5),
            pos_blk,
        )
        vb = (h @ w[f"{p}.self_attn.v_proj.weight"].float().t()).view(b_len, 8, 128)
        kc = apply_rope_neox_128(
            rms_norm_f32((ctx @ w[f"{p}.self_attn.k_proj.weight"].float().t()).view(t_ctx, 8, 128), w[f"{p}.self_attn.k_norm.weight"], 1e-5),
            pos_ctx,
        )
        vc = (ctx @ w[f"{p}.self_attn.v_proj.weight"].float().t()).view(t_ctx, 8, 128)
        kk = torch.cat([kc, kb], dim=0).repeat_interleave(4, dim=1)
        vv = torch.cat([vc, vb], dim=0).repeat_interleave(4, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, kk) * (128.0 ** -0.5)
        ao = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), vv).reshape(b_len, 4096)
        hidden = res + grouped_conv2(ao @ w[f"{p}.self_attn.o_proj.weight"].float().t(), ac[:, 1], ab[1])

        res = hidden
        h = rms_norm_f32(hidden, w[f"{p}.post_attention_layernorm.weight"], 1e-5)
        mc = (h @ w[f"{p}.mlp_conv.kernel_projection.weight"].float().t()).view(b_len, 2, 2, 256)
        mb = w[f"{p}.mlp_conv.base_kernel"]
        h = grouped_conv2(h, mc[:, 0], mb[0])
        gg = h @ w[f"{p}.mlp.gate_proj.weight"].float().t()
        uu = h @ w[f"{p}.mlp.up_proj.weight"].float().t()
        h = (torch.nn.functional.silu(gg) * uu) @ w[f"{p}.mlp.down_proj.weight"].float().t()
        hidden = res + grouped_conv2(h, mc[:, 1], mb[1])

        pre_inj = hidden.clone()
        rms = torch.sqrt(torch.clamp(pre_inj.square().mean(dim=-1, keepdim=True), min=1.17549435e-38))
        n = pre_inj / (rms + 1e-6)
        z = n @ w[f"injection.readouts.{l}.weight"].float().t()
        feat = 32.0 * z / (z.norm(dim=-1, keepdim=True) + 1e-6)
        codes = feat.clone()
        codes[0] = 32.0 * w["transfer_codes"][anchor_id].float()
        qg = feat @ w["injection.receiver_gate.weight"].float().t()
        sg = codes @ w["injection.predecessor_gate.weight"].float().t()
        vm = codes @ w["injection.message.weight"].float().t()
        msg = torch.zeros_like(qg)
        msg[1:] = torch.sigmoid(qg[1:] + sg[:-1] + w["injection.bias"].float()) * vm[:-1]
        hidden = pre_inj + rms * (msg @ w[f"injection.writes.{l}.weight"].float().t())
        if l == 4:
            pre_last, rms_last, feat_last = pre_inj, rms, feat

    final_norm = rms_norm_f32(hidden, w["norm.weight"], 1e-5)
    ref_norm = torch.from_numpy(
        np.fromfile(os.path.join(oracle_dir, "dspine2_b16_final_norm.f32"), dtype=np.float32).reshape(16, 4096)
    )
    norm_diff = float((final_norm - ref_norm).abs().max())
    norm_cos = float(
        torch.nn.functional.cosine_similarity(final_norm.flatten().unsqueeze(0), ref_norm.flatten().unsqueeze(0))
    )
    print(f"[VERIFY] final_norm vs oracle: cos={norm_cos:.7f} max_abs_diff={norm_diff:.3e}", flush=True)

    cand = np.fromfile(os.path.join(oracle_dir, "dspine2_b16_cand_top16.i32"), dtype=np.int32).reshape(15, 16)
    qg_all = feat_last @ w["injection.receiver_gate.weight"].float().t()
    pg_w = w["injection.predecessor_gate.weight"].float()
    msg_w = w["injection.message.weight"].float()
    wr_w = w["injection.writes.4.weight"].float()
    bias = w["injection.bias"].float()
    nw = w["norm.weight"].float()
    tc = w["transfer_codes"]

    total_edges = 0
    match_f32 = 0
    match_bf16 = 0
    max_diff_f32 = 0.0
    max_diff_bf16 = 0.0

    for pos in range(15):
        t = pos + 1
        cids = cand[pos].tolist()
        lm_rows = lm_head[cids].float()  # [16, 4096]
        base = lm_rows @ (pre_last[t] * nw)  # [16]
        tg_ref_sub = (lm_rows * nw.unsqueeze(0)) @ wr_w  # [16, 512]
        tg_bf_sub = tg_bf16[cids].float()  # [16, 512]

        prev_list = [anchor_id] if pos == 0 else cand[pos - 1].tolist()
        for prev in prev_list:
            total_edges += 1
            pcode = 32.0 * tc[prev].float()
            sg_ref = pcode @ pg_w.t()
            vm_ref = pcode @ msg_w.t()
            m_ref = torch.sigmoid(qg_all[t] + sg_ref + bias) * vm_ref
            h_pre_norm = pre_last[t] + rms_last[t] * (m_ref @ wr_w.t())
            inv_rms = torch.rsqrt(h_pre_norm.square().mean() + 1e-5)
            exact_logits = lm_rows @ (h_pre_norm * inv_rms * nw)
            exact_pick = int(torch.argmax(exact_logits))

            sc_f32 = base + rms_last[t] * (tg_ref_sub @ m_ref)
            diff_f32 = float((sc_f32 * inv_rms - exact_logits).abs().max())
            max_diff_f32 = max(max_diff_f32, diff_f32)
            if int(torch.argmax(sc_f32)) == exact_pick:
                match_f32 += 1

            tsv_row = tsv_bf16[prev].float()
            m_bf = torch.sigmoid(qg_all[t] + tsv_row[:512] + bias) * tsv_row[512:]
            sc_bf = base + rms_last[t] * (tg_bf_sub @ m_bf)
            diff_bf = float((sc_bf * inv_rms - exact_logits).abs().max())
            max_diff_bf16 = max(max_diff_bf16, diff_bf)
            if int(torch.argmax(sc_bf)) == exact_pick:
                match_bf16 += 1

    # Also verify exact 15-token greedy walk matches
    walk_exact = []
    walk_bf16 = []
    pe = anchor_id
    pb = anchor_id
    for pos in range(15):
        t = pos + 1
        cids = cand[pos].tolist()
        lm_rows = lm_head[cids].float()
        base = lm_rows @ (pre_last[t] * nw)
        pcode = 32.0 * tc[pe].float()
        m_e = torch.sigmoid(qg_all[t] + (pcode @ pg_w.t()) + bias) * (pcode @ msg_w.t())
        h_e = rms_norm_f32(pre_last[t] + rms_last[t] * (m_e @ wr_w.t()), nw, 1e-5)
        pe = cids[int(torch.argmax(lm_rows @ h_e))]
        walk_exact.append(pe)

        tr = tsv_bf16[pb].float()
        m_b = torch.sigmoid(qg_all[t] + tr[:512] + bias) * tr[512:]
        sc_b = base + rms_last[t] * (tg_bf16[cids].float() @ m_b)
        pb = cids[int(torch.argmax(sc_b))]
        walk_bf16.append(pb)

    print(
        f"[VERIFY] edges={total_edges} "
        f"fp32_argmax={match_f32}/{total_edges} (max_diff={max_diff_f32:.3e}) "
        f"bf16_table_argmax={match_bf16}/{total_edges} (max_diff={max_diff_bf16:.3e})",
        flush=True,
    )
    print(f"[VERIFY] walk_exact={walk_exact}", flush=True)
    print(f"[VERIFY] walk_bf16 ={walk_bf16} (match={walk_exact == walk_bf16})", flush=True)
    if match_f32 != total_edges:
        raise RuntimeError(f"FP32 serial-table argmax mismatch: {match_f32}/{total_edges}")
    if match_bf16 != total_edges:
        raise RuntimeError(f"BF16 serial-table argmax mismatch: {match_bf16}/{total_edges}")
    if walk_exact != walk_bf16:
        raise RuntimeError("15-token greedy walk mismatch between exact refine() and BF16 tables")
    print(f"[PASS] DSpine2 TG/TSV BF16 tables verified {match_bf16}/{total_edges} exact argmax!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build precomputed DSpine2 TG/TSV BF16 tables.")
    ap.add_argument("--pack-dir", default="/mnt/fastmodels/banz-packs/glm53_flash_tp4")
    ap.add_argument("--dspine-dir", default="/mnt/fastmodels/GLM-5.3-Flash-DSpine")
    ap.add_argument("--out", default="/mnt/fastmodels/banz-packs/glm53_flash_tp4/dspine2_tables.bin")
    ap.add_argument("--oracle-dir", default="/mnt/data2/Deletable Test/gemini/glm53_oracle")
    ap.add_argument("--world-size", type=int, default=4)
    ap.add_argument("--chunk-rows", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(max(1, min(8, args.threads)))
    t0 = time.time()

    st_path = os.path.join(args.dspine_dir, "model.safetensors")
    data_base, st_hdr = read_safetensors_header(st_path)

    print(f"[INFO] Loading DSpine2 projection matrices from {st_path}...", flush=True)
    norm_w = load_st_tensor_bf16(st_path, data_base, st_hdr, "norm.weight").float()
    writes4 = load_st_tensor_bf16(st_path, data_base, st_hdr, "injection.writes.4.weight").float()
    pred_gate = load_st_tensor_bf16(st_path, data_base, st_hdr, "injection.predecessor_gate.weight").float()
    msg_w = load_st_tensor_bf16(st_path, data_base, st_hdr, "injection.message.weight").float()
    transfer_codes = load_st_tensor_bf16(st_path, data_base, st_hdr, "transfer_codes")

    vocab, tr_c = transfer_codes.shape
    h_dim, msg_r = writes4.shape
    _require(pred_gate.shape == (msg_r, tr_c), f"Bad pred_gate shape {pred_gate.shape}")
    _require(msg_w.shape == (msg_r, tr_c), f"Bad msg_w shape {msg_w.shape}")
    _require(norm_w.shape == (h_dim,), f"Bad norm_w shape {norm_w.shape}")
    sqrt_c = float(math.sqrt(float(tr_c)))

    print(f"[INFO] Loading sharded lm_head.weight (world_size={args.world_size}) from {args.pack_dir}...", flush=True)
    lm_head = load_lm_head_from_bnzw(args.pack_dir, args.world_size)
    _require(lm_head.shape == (vocab, h_dim), f"lm_head shape {lm_head.shape} != {(vocab, h_dim)}")

    # Fold norm.weight into writes4 so TG[v] = lm_head[v] @ (norm_w[:, None] * writes4)
    nw_writes4 = (norm_w.unsqueeze(1) * writes4).contiguous()  # [4096, 512]
    pg_msg_t = torch.cat([pred_gate, msg_w], dim=0).t().contiguous()  # [1024, 1024]

    tg_bytes = vocab * msg_r * 2
    tsv_bytes = vocab * (2 * msg_r) * 2
    tg_offset = HEADER_BYTES
    tsv_offset = HEADER_BYTES + tg_bytes
    _require((tg_offset % 256) == 0 and (tsv_offset % 256) == 0, "Table offsets must be 256B-aligned")

    tmp_out = args.out + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tg_crc = 0
    tsv_crc = 0

    with open(tmp_out, "wb") as f:
        f.write(b"\x00" * HEADER_BYTES)

        print(f"[INFO] Computing TG [{vocab}, {msg_r}] BF16 ({tg_bytes / (1024**3):.4f} GiB)...", flush=True)
        for v0 in range(0, vocab, args.chunk_rows):
            v1 = min(vocab, v0 + args.chunk_rows)
            blk = (lm_head[v0:v1].float() @ nw_writes4).to(torch.bfloat16).contiguous()
            raw = blk.view(torch.uint16).numpy().tobytes()
            tg_crc = zlib.crc32(raw, tg_crc)
            f.write(raw)

        print(f"[INFO] Computing TSV [{vocab}, {2 * msg_r}] BF16 ({tsv_bytes / (1024**3):.4f} GiB)...", flush=True)
        for v0 in range(0, vocab, args.chunk_rows):
            v1 = min(vocab, v0 + args.chunk_rows)
            blk = ((sqrt_c * transfer_codes[v0:v1].float()) @ pg_msg_t).to(torch.bfloat16).contiguous()
            raw = blk.view(torch.uint16).numpy().tobytes()
            tsv_crc = zlib.crc32(raw, tsv_crc)
            f.write(raw)

        tg_crc &= 0xFFFFFFFF
        tsv_crc &= 0xFFFFFFFF
        hdr_pack = struct.pack(
            "<8sIIIIIIQQQQIIff",
            MAGIC,
            VERSION,
            vocab,
            msg_r,
            tr_c,
            TPC_DT_BF16,
            0,
            tg_offset,
            tg_bytes,
            tsv_offset,
            tsv_bytes,
            tg_crc,
            tsv_crc,
            sqrt_c,
            1e-5,
        )
        f.seek(0)
        f.write(hdr_pack + b"\x00" * (HEADER_BYTES - len(hdr_pack)))
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_out, args.out)
    total_b = os.path.getsize(args.out)
    elapsed = time.time() - t0
    print(
        f"[DONE] Wrote {args.out}: {total_b:,} B ({total_b / (1024**3):.4f} GiB) "
        f"tg_crc=0x{tg_crc:08x} tsv_crc=0x{tsv_crc:08x} in {elapsed:.2f}s",
        flush=True,
    )

    if not args.skip_verify and args.oracle_dir and os.path.isdir(args.oracle_dir):
        verify_against_oracle(st_path, data_base, st_hdr, args.pack_dir, args.oracle_dir, args.out, lm_head)


if __name__ == "__main__":
    main()
