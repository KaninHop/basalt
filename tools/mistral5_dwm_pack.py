#!/usr/bin/env python3
"""Pack Blackfrost NemoChonk-Nano-95B-A7B DWM direction bank into a compact .dwm binary for Basalt.

Matches DWM_RECIPE/scripts/bake_nano95b_dwm.py (FP64 Gram-Schmidt + double-orthogonalization)
and DWM_RECIPE/run-config.json (Arm 2 parameters by default).

Binary layout (little-endian):
  Header (24 bytes):
    char[8]  magic    = b"M5DWM001"
    uint32   version  = 1
    uint32   n_embd   (3072)
    uint32   n_blocks (40)
    uint32   n_vecs   (35 for Arm 2 B12..B37)
  Block table (n_blocks * 20 bytes):
    float32  wo_alpha
    float32  sh_alpha
    float32  routed_alpha
    int32    r1_idx   (-1 if none)
    int32    r2_idx   (-1 if none)
  Vectors (n_vecs * n_embd * 4 bytes):
    float32[n_vecs][n_embd] (unit-norm orthonormal vectors)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np

HF_BASE = "https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked/resolve/main/"
DEFAULT_NPZ = HF_BASE + "DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-direction-bank-b0-b39.npz"
DEFAULT_META = HF_BASE + "DWM_RECIPE/direction-bank/nano-95b-a7b-hard32-directions-metadata.json"
DEFAULT_RUN_CONFIG = HF_BASE + "DWM_RECIPE/run-config.json"

MAGIC = b"M5DWM001"
VERSION = 1


def fetch_bytes(src: str) -> bytes:
    if src.startswith("http://") or src.startswith("https://"):
        with urllib.request.urlopen(src, timeout=120) as r:
            return r.read()
    return Path(src).read_bytes()


def gram_schmidt_fp64(vecs: list[np.ndarray], tol: float = 1e-12) -> np.ndarray:
    basis: list[np.ndarray] = []
    for v in vecs:
        u = v.astype(np.float64, copy=True)
        for b in basis:
            u -= np.dot(u, b) * b
        n = np.linalg.norm(u)
        if n > tol:
            basis.append(u / n)
    return np.stack(basis, axis=0) if basis else np.zeros((0, vecs[0].shape[0]), dtype=np.float64)


def project_out_basis(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
    u = vec.astype(np.float64, copy=True)
    if basis.shape[0] > 0:
        for _ in range(2):
            u -= (basis @ u) @ basis
    n = np.linalg.norm(u)
    return u / n if n > 1e-12 else u


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Blackfrost DWM direction bank into Basalt .dwm format.")
    ap.add_argument("--npz", default=DEFAULT_NPZ, help="Path or URL to direction-bank .npz")
    ap.add_argument("--metadata", default=DEFAULT_META, help="Path or URL to directions metadata JSON")
    ap.add_argument("--run-config", default=DEFAULT_RUN_CONFIG, help="Path or URL to run-config.json (optional)")
    ap.add_argument("--out", type=Path, required=True, help="Output .dwm file path")
    ap.add_argument("--block-start", type=int, default=None)
    ap.add_argument("--block-end", type=int, default=None)
    ap.add_argument("--alpha-wo", type=float, default=None)
    ap.add_argument("--alpha-shared", type=float, default=None)
    ap.add_argument("--alpha-routed", type=float, default=None)
    ap.add_argument("--rank2-cos-thresh", type=float, default=0.25)
    ap.add_argument("--skip-sha256", action="store_true")
    args = ap.parse_args()

    rc = None
    if args.run_config:
        rc = json.loads(fetch_bytes(args.run_config).decode("utf-8"))

    # Defaults from run-config.json (Arm 2: B12..B37, wo=1.00, shared=1.15, routed=1.20)
    win = rc["intervention"]["edit_window_blocks"] if rc else [12, 37]
    block_start = args.block_start if args.block_start is not None else int(win[0])
    block_end = args.block_end if args.block_end is not None else int(win[1])
    alpha_wo = args.alpha_wo if args.alpha_wo is not None else (
        float(rc["intervention"]["gdp_attention_wo_bf16"]["alpha"]) if rc else 1.00
    )
    alpha_shared = args.alpha_shared if args.alpha_shared is not None else (
        float(rc["intervention"]["shared_experts_w2_mxfp8"]["alpha"]) if rc else 1.15
    )
    alpha_routed = args.alpha_routed if args.alpha_routed is not None else (
        float(rc["intervention"]["routed_expert_up_proj_bf16"]["alpha"]) if rc else 1.20
    )

    npz_bytes = fetch_bytes(args.npz)
    npz_sha = hashlib.sha256(npz_bytes).hexdigest()
    expected_sha = rc["direction_bank"]["sha256"] if rc and "direction_bank" in rc else None
    if expected_sha and not args.skip_sha256 and args.npz == DEFAULT_NPZ:
        if npz_sha != expected_sha:
            print(f"ERROR: SHA-256 mismatch for {args.npz}: got {npz_sha}, expected {expected_sha}", file=sys.stderr)
            return 1

    s2 = json.loads(fetch_bytes(args.metadata).decode("utf-8"))
    npz = np.load(io.BytesIO(npz_bytes))

    clean_h = npz["clean_h_readout"].astype(np.float64)
    clean_attn = npz["clean_attn_out"].astype(np.float64)
    u_ctrl = npz["u_ctrl_basis"].astype(np.float64)
    u_lang_voc = npz["u_lang_vocab_basis"].astype(np.float64)
    u_lang_act = npz["u_lang_act"].astype(np.float64)

    n_blocks, n_embd = clean_h.shape
    block_diag = s2["block_diag"]
    if len(block_diag) != n_blocks:
        print(f"ERROR: metadata block_diag len {len(block_diag)} != npz n_blocks {n_blocks}", file=sys.stderr)
        return 1

    table: list[tuple[float, float, float, int, int]] = []
    vecs: list[np.ndarray] = []

    prot_max_lang = 0.0
    prot_max_ctrl = 0.0
    max_r1_r2_dot = 0.0
    max_norm_err = 0.0

    wo_r1_cnt = 0
    wo_r2_cnt = 0
    sh_cnt = 0
    routed_cnt = 0

    for b in range(n_blocks):
        if b < block_start or b > block_end:
            table.append((0.0, 0.0, 0.0, -1, -1))
            continue

        prot_b = gram_schmidt_fp64(list(u_ctrl) + list(u_lang_voc) + [u_lang_act[b]])
        lang_b = gram_schmidt_fp64(list(u_lang_voc) + [u_lang_act[b]])

        r1 = project_out_basis(clean_h[b], prot_b)
        prot_max_lang = max(prot_max_lang, float(np.max(np.abs(lang_b @ r1))))
        prot_max_ctrl = max(prot_max_ctrl, float(np.max(np.abs(u_ctrl @ r1))))
        max_norm_err = max(max_norm_err, abs(float(np.linalg.norm(r1)) - 1.0))

        r1_idx = len(vecs)
        vecs.append(r1)
        r2_idx = -1

        cos_a = float(block_diag[b]["cos_attn"])
        if cos_a < args.rank2_cos_thresh:
            r2_raw = project_out_basis(clean_attn[b], np.vstack([prot_b, r1[None, :]]))
            if np.linalg.norm(r2_raw) > 1e-6:
                prot_max_lang = max(prot_max_lang, float(np.max(np.abs(lang_b @ r2_raw))))
                prot_max_ctrl = max(prot_max_ctrl, float(np.max(np.abs(u_ctrl @ r2_raw))))
                max_r1_r2_dot = max(max_r1_r2_dot, abs(float(np.dot(r1, r2_raw))))
                max_norm_err = max(max_norm_err, abs(float(np.linalg.norm(r2_raw)) - 1.0))
                r2_idx = len(vecs)
                vecs.append(r2_raw)
                wo_r2_cnt += 1
            else:
                wo_r1_cnt += 1
        else:
            wo_r1_cnt += 1

        is_moe = block_diag[b]["ffn"] == "moe"
        sh_a = alpha_shared if is_moe else 0.0
        rt_a = alpha_routed if is_moe else 0.0
        if is_moe:
            sh_cnt += 1
            routed_cnt += 1

        table.append((alpha_wo, sh_a, rt_a, r1_idx, r2_idx))

    assert prot_max_lang < 1e-14, f"prot_max_lang too large: {prot_max_lang}"
    assert prot_max_ctrl < 1e-14, f"prot_max_ctrl too large: {prot_max_ctrl}"
    assert max_r1_r2_dot < 1e-14, f"max_r1_r2_dot too large: {max_r1_r2_dot}"
    assert max_norm_err < 1e-14, f"max_norm_err too large: {max_norm_err}"

    n_vecs = len(vecs)
    buf = bytearray()
    buf += struct.pack("<8sIIII", MAGIC, VERSION, n_embd, n_blocks, n_vecs)
    for row in table:
        buf += struct.pack("<fffii", *row)
    mat = np.stack(vecs, axis=0).astype("<f4")
    buf += mat.tobytes()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(buf)

    wo_cnt = wo_r1_cnt + wo_r2_cnt
    total_targets = wo_cnt + sh_cnt + routed_cnt
    print(
        f"Wrote {args.out}: {total_targets} targets "
        f"({wo_cnt} wo [{wo_r2_cnt} rank-2, {wo_r1_cnt} rank-1], {sh_cnt} sh_down, {routed_cnt} lat_up); "
        f"{n_vecs} vecs, {len(buf)} bytes"
    )
    print(
        f"Params: blocks={block_start}..{block_end}, alpha_wo={alpha_wo:.2f}, "
        f"alpha_shared={alpha_shared:.2f}, alpha_routed={alpha_routed:.2f}, "
        f"rank2_cos_thresh={args.rank2_cos_thresh:.2f}, npz_sha256={npz_sha}"
    )
    print(
        f"Orth checks: prot_max_lang={prot_max_lang:.3e}, prot_max_ctrl={prot_max_ctrl:.3e}, "
        f"max_r1_r2_dot={max_r1_r2_dot:.3e}, max_norm_err={max_norm_err:.3e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
