#!/usr/bin/env python3
"""Pack generic FITQ 2.0 Hugging Face checkpoints into Snapdragon FTQ2/FTQG GGUFs.

Supports:
  - qwen35        (Qwen3.8-27B-Heretic 3.5bpw / 2.5bpw, with lossless 128-row/col V-head reorder & MTP blk.64)
  - gemma4        (Gemma-4-12B-it 3.5bpw / 2.5bpw from SNAP-GGUF template, or Gemma-4-31B-it-Heretic 3.0bpw
                   standalone via gguf-py tokenizer + pure-NumPy ExL3 ngram_dequant CPU embed_tokens decode)
  - inkling2_loop (Inkling-2-Mini 3.5bpw from SNAP-GGUF template, native FTQG separate gate/up/down experts,
                   keeping template Q8_0 output.weight because 201024 % 128 != 0)

Pure NumPy (no PyTorch or GPU required). Runs a mandatory 1-layer cosine > 0.999 check against
the template Q8_0 weights (or Gemma-4-12B token_embd for standalone Gemma-4-31B).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import mmap
import multiprocessing
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

PAGE = 4096
MAGIC = b"GGUF"

CODE: dict[int, tuple[int, int, int]] = {
    20050: (2, 3, 0x3F40BFF2),
    20075: (3, 2, 0x3FA43882),
    20100: (4, 15, 0x3E56958A),
    20125: (5, 30, 0x3E18AD25),
    20150: (6, 30, 0x3E19EED5),
    20175: (7, 30, 0x3E24ED9B),
    2020: (8, 45, 0x3E004030),
    10325: (10, 45, 0x3E05617A),
    2030: (12, 38, 0x3E18A01C),
    10235: (14, 42, 0x3E14F4B8),
    4: (16, 57, 0x3DF62ACF),
    10345: (18, 57, 0x3DFCE181),
    1035: (20, 229, 0x3D073D59),
    10355: (22, 195, 0x3D1DDC2B),
    1046: (24, 240, 0x3D116618),
    8: (32, 256, 0x3F800000),
}

K0_MUL = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint32)
K1_MUL = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint32)
SPLIT_PARAMS = {
    20175: (32, 7, 0, 2, 1, 0),
    2020: (32, 8, 0, 3, 1, 0),
    10325: (32, 10, 0, 3, 1, 0),
    2030: (32, 8, 1, 2, 1, 8),
    10235: (24, 6, 2, 2, 1, 4),
    4: (32, 8, 2, 3, 1, 4),
    10345: (32, 10, 2, 3, 1, 4),
    1035: (32, 8, 3, 3, 4, 7),
    10355: (24, 6, 4, 3, 3, 4),
    1046: (32, 8, 4, 4, 3, 4),
}
TRELLIS8_PARAMS = {20100: (8, False), 20125: (10, True), 20150: (12, True)}
TRELLIS16_PARAMS = {20050: (8, False), 20075: (12, True)}

# (ggml_type_id, bytes_per_256_elems, block_size)
ENVELOPES: list[tuple[int, int, int]] = [
    (19, 50, 256),   # IQ1_S
    (29, 56, 256),   # IQ1_M
    (16, 66, 256),   # IQ2_XXS
    (17, 74, 256),   # IQ2_XS
    (22, 82, 256),   # IQ2_S
    (10, 84, 256),   # Q2_K
    (18, 98, 256),   # IQ3_XXS
    (21, 110, 256),  # IQ3_S
    (23, 136, 256),  # IQ4_XS
    (39, 136, 32),   # MXFP4
    (3, 160, 32),    # Q4_1
    (6, 176, 32),    # Q5_0
    (7, 192, 32),    # Q5_1
    (14, 210, 256),  # Q6_K
    (8, 272, 32),    # Q8_0
    (1, 512, 32),    # F16
]


def align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def mask_bits(v: np.ndarray) -> bytes:
    raw = np.packbits(np.asarray(v, dtype=bool).reshape(-1), bitorder="little").tobytes()
    return raw.ljust(align(len(raw), 4), b"\0")


class SF:
    def __init__(self, path: Path):
        self.path = path
        self.fp = path.open("rb")
        self.mm = mmap.mmap(self.fp.fileno(), 0, access=mmap.ACCESS_READ)
        n = struct.unpack_from("<Q", self.mm, 0)[0]
        self.h = json.loads(self.mm[8 : 8 + n])
        self.base = 8 + n

    def keys(self) -> list[str]:
        return [k for k in self.h if k != "__metadata__"]

    def meta(self, k: str) -> tuple[str, list[int], int, int]:
        x = self.h[k]
        a, b = x["data_offsets"]
        return x["dtype"], x["shape"], self.base + a, self.base + b

    def arr(self, k: str) -> np.ndarray:
        dt, sh, a, b = self.meta(k)
        mp = {
            "F32": np.float32,
            "F16": np.float16,
            "BF16": np.uint16,
            "I32": np.int32,
            "U32": np.uint32,
            "U8": np.uint8,
            "I8": np.int8,
            "I16": np.int16,
            "U16": np.uint16,
        }
        if dt not in mp:
            raise ValueError(f"{self.path}: unsupported {dt} tensor {k}")
        return np.frombuffer(self.mm, offset=a, count=(b - a) // np.dtype(mp[dt]).itemsize, dtype=mp[dt]).reshape(sh)

    def f32(self, k: str) -> np.ndarray:
        dt, *_ = self.meta(k)
        a = self.arr(k)
        if dt == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return np.asarray(a, dtype=np.float32)

    def close(self) -> None:
        gc.collect()
        try:
            self.mm.close()
        except BufferError:
            pass
        self.fp.close()


class GGUFReader:
    def __init__(self, d: Path):
        self.files = sorted(d.glob("*.gguf"))
        if not self.files:
            raise FileNotFoundError(f"No .gguf files in {d}")
        self.meta_bytes = b""
        self.meta_kvs: list[tuple[str, int, bytes]] = []
        self.tmap: dict[str, tuple[Path, list[int], int, int, int]] = {}  # name -> (path, shape, typ, abs_off, nbytes)
        self.torder: list[str] = []
        self._mmaps: list[tuple[Any, mmap.mmap]] = []
        for idx, p in enumerate(self.files):
            fp = p.open("rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmaps.append((fp, mm))
            if mm[:4] != MAGIC:
                raise ValueError(f"{p}: not GGUF")
            _ver, nt, nkv = struct.unpack_from("<IQQ", mm, 4)
            pos = 24
            alignment = 32

            def skip(t: int) -> None:
                nonlocal pos
                sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if t in sizes:
                    pos += sizes[t]
                elif t == 8:
                    ln = struct.unpack_from("<Q", mm, pos)[0]
                    pos += 8 + ln
                elif t == 9:
                    et, ln = struct.unpack_from("<IQ", mm, pos)
                    pos += 12
                    for _ in range(ln):
                        skip(et)
                else:
                    raise ValueError(f"Unsupported GGUF metadata type {t}")

            for _ in range(nkv):
                start = pos
                kl = struct.unpack_from("<Q", mm, pos)[0]
                key = bytes(mm[pos + 8 : pos + 8 + kl]).decode()
                pos += 8 + kl
                t = struct.unpack_from("<I", mm, pos)[0]
                pos += 4
                if key == "general.alignment" and t == 4:
                    alignment = struct.unpack_from("<I", mm, pos)[0]
                skip(t)
                if idx == 0:
                    self.meta_kvs.append((key, t, bytes(mm[start:pos])))

            local = []
            for _ in range(nt):
                nl = struct.unpack_from("<Q", mm, pos)[0]
                nm = bytes(mm[pos + 8 : pos + 8 + nl]).decode()
                pos += 8 + nl
                nd = struct.unpack_from("<I", mm, pos)[0]
                pos += 4
                sh = list(reversed(struct.unpack_from(f"<{nd}Q", mm, pos)))
                pos += 8 * nd
                typ, off = struct.unpack_from("<IQ", mm, pos)
                pos += 12
                local.append((nm, sh, typ, off))

            data_start = align(pos, alignment)
            for i, (nm, sh, typ, off) in enumerate(local):
                if i + 1 < len(local):
                    raw_span = local[i + 1][3] - off
                else:
                    raw_span = len(mm) - (data_start + off)
                exact_nb = tensor_nbytes(sh, typ)
                nb = exact_nb if exact_nb is not None else raw_span
                self.tmap[nm] = (p, sh, typ, data_start + off, nb)
                self.torder.append(nm)

    def read_raw(self, name: str) -> bytes:
        p, _sh, _typ, off, nb = self.tmap[name]
        with p.open("rb") as f:
            f.seek(off)
            return f.read(nb)

    def read_f32(self, name: str) -> np.ndarray:
        _p, sh, typ, _off, _nb = self.tmap[name]
        raw = self.read_raw(name)
        if typ == 0:
            return np.frombuffer(raw, dtype=np.float32).reshape(sh)
        if typ == 8:
            rows = int(np.prod(sh[:-1])) if len(sh) > 1 else 1
            cols = sh[-1]
            blk = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols // 32, 34)
            d = blk[:, :, :2].copy().view(np.float16).astype(np.float32)
            q = blk[:, :, 2:].view(np.int8).astype(np.float32)
            return (d * q).reshape(sh)
        raise ValueError(f"read_f32 unsupported type {typ} for {name}")

    def close(self) -> None:
        for fp, mm in self._mmaps:
            mm.close()
            fp.close()


def tensor_nbytes(shape: list[int], typ: int) -> int | None:
    ne = int(np.prod(shape))
    if typ == 0:
        return ne * 4
    if typ == 1:
        return ne * 2
    if typ == 30:
        return ne * 2
    for tid, b256, blk in ENVELOPES:
        if typ == tid and shape[-1] % blk == 0:
            return (ne * b256) // 256
    return None


def fshl32(hi: np.ndarray, lo: np.ndarray, r: int) -> np.ndarray:
    if r == 0:
        return hi
    return ((hi << np.uint32(r)) | (lo >> np.uint32(32 - r))).astype(np.uint32)


def decode_tiles_u8(cid: int, tiles_u32: np.ndarray) -> np.ndarray:
    m = tiles_u32.shape[0]
    out = np.zeros((m, 16, 16), dtype=np.uint8)
    if cid == 8:
        return tiles_u32.view(np.uint8).reshape(m, 16, 16)
    if cid in SPLIT_PARAMS:
        l_bits, ksc, fb, nn, sc, delta = SPLIT_PARAMS[cid]
        wc = 2 * ksc
        mask_l = np.uint32((1 << l_bits) - 1) if l_bits < 32 else np.uint32(0xFFFFFFFF)
        for f in range(16):
            for i in range(4):
                t = 4 * f + i
                b = (((t + 1) * ksc - 32) % (32 * wc) + 32 * wc) % (32 * wc)
                i0, i1, r = b >> 5, ((b >> 5) + 1) % wc, b & 31
                x = fshl32(tiles_u32[:, i0], tiles_u32[:, i1], r) & mask_l
                a = (x * K0_MUL[t & 3]).astype(np.uint32)
                c = (a - np.uint32(15) * ((a >> np.uint32(4)) & np.uint32(0x0F0F0F0F))).astype(np.uint32)
                if nn == 3:
                    bv = (x * K1_MUL[t & 3]).astype(np.uint32)
                    c = (c + (bv & np.uint32(0x0F0F0F0F))).astype(np.uint32)
                elif nn == 4:
                    bv = (x * K1_MUL[t & 3]).astype(np.uint32)
                    c = (c + bv - np.uint32(15) * ((bv >> np.uint32(4)) & np.uint32(0x0F0F0F0F))).astype(np.uint32)
                if fb == 0:
                    val = c if sc == 1 else (c * np.uint32(sc))
                else:
                    if fb == 1:
                        fv = (tiles_u32[:, wc + (t >> 3)] >> np.uint32(t & 7)) & np.uint32(0x01010101)
                    elif fb == 2:
                        fv = (tiles_u32[:, wc + (t >> 2)] >> np.uint32(2 * (t & 3))) & np.uint32(0x03030303)
                    elif fb == 3:
                        g, s = t >> 3, t & 7
                        u0, u1, u2 = tiles_u32[:, wc + 3 * g], tiles_u32[:, wc + 3 * g + 1], tiles_u32[:, wc + 3 * g + 2]
                        if s == 0:
                            fv = u0 & np.uint32(0x07070707)
                        elif s == 1:
                            fv = (u0 >> np.uint32(3)) & np.uint32(0x07070707)
                        elif s == 2:
                            fv = u1 & np.uint32(0x07070707)
                        elif s == 3:
                            fv = (u1 >> np.uint32(3)) & np.uint32(0x07070707)
                        elif s == 4:
                            fv = u2 & np.uint32(0x07070707)
                        elif s == 5:
                            fv = (u2 >> np.uint32(3)) & np.uint32(0x07070707)
                        elif s == 6:
                            fv = ((u0 >> np.uint32(6)) & np.uint32(0x03030303)) | ((u1 >> np.uint32(4)) & np.uint32(0x04040404))
                        else:
                            fv = ((u1 >> np.uint32(7)) & np.uint32(0x01010101)) | ((u2 >> np.uint32(5)) & np.uint32(0x06060606))
                    else:
                        wf = tiles_u32[:, wc + (t >> 1)]
                        fv = ((wf >> np.uint32(4)) if (t & 1) else wf) & np.uint32(0x0F0F0F0F)
                    val = (c + np.uint32(delta) * fv) if sc == 1 else (np.uint32(sc) * c + np.uint32(delta) * fv)
                out[:, f, 4 * i : 4 * i + 4] = val.view(np.uint8).reshape(m, 4)
        return out
    if cid in TRELLIS8_PARAMS:
        ks, q2 = TRELLIS8_PARAMS[cid]
        for f in range(16):
            for h in range(2):
                t = 2 * f + h
                b = (((t + 1) * ks - 32) % (32 * ks) + 32 * ks) % (32 * ks)
                i0, i1, r = b >> 5, ((b >> 5) + 1) % ks, b & 31
                x = fshl32(tiles_u32[:, i0], tiles_u32[:, i1], r)
                a = (x * K0_MUL[t & 3]).astype(np.uint32)
                if q2:
                    bv = (x * K1_MUL[t & 3]).astype(np.uint32)
                    w0 = (a - np.uint32(15) * ((a >> np.uint32(4)) & np.uint32(0x0F0F0F0F))).astype(np.uint32)
                    w1 = (bv - np.uint32(15) * ((bv >> np.uint32(4)) & np.uint32(0x0F0F0F0F))).astype(np.uint32)
                else:
                    w0 = a & np.uint32(0x0F0F0F0F)
                    w1 = (a >> np.uint32(4)) & np.uint32(0x0F0F0F0F)
                out[:, f, 8 * h : 8 * h + 4] = w0.view(np.uint8).reshape(m, 4)
                out[:, f, 8 * h + 4 : 8 * h + 8] = w1.view(np.uint8).reshape(m, 4)
        return out
    if cid in TRELLIS16_PARAMS:
        ks, tern = TRELLIS16_PARAMS[cid]
        words = ks // 2
        for f in range(16):
            b = (((f + 1) * ks - 32) % (32 * words) + 32 * words) % (32 * words)
            i0, i1, r = b >> 5, ((b >> 5) + 1) % words, b & 31
            x = fshl32(tiles_u32[:, i0], tiles_u32[:, i1], r)
            a = (x * K0_MUL[f & 3]).astype(np.uint32)
            sv = (a - ((a >> np.uint32(1)) & np.uint32(0x55555555))).astype(np.uint32) if tern else a
            for q in range(4):
                w = (sv >> np.uint32(2 * q)) & np.uint32(0x03030303)
                out[:, f, 4 * q : 4 * q + 4] = w.view(np.uint8).reshape(m, 4)
        return out
    raise ValueError(f"Unsupported FITQ2 code_id {cid}")


def hadamard_last(x: np.ndarray, bsz: int) -> np.ndarray:
    orig = x.shape
    y = x.reshape(-1, bsz).copy()
    h = 1
    while h < bsz:
        z = y.reshape(-1, bsz // (2 * h), 2, h)
        a, b = z[:, :, 0, :], z[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2).reshape(-1, bsz)
        h *= 2
    return (y * (bsz ** -0.5)).reshape(orig)


def dequant_fitq2_sf(sf: SF, prefix: str) -> tuple[np.ndarray, int]:
    q = lambda s: f"{prefix}.{s}"
    cid = int(sf.arr(q("fitq")).reshape(-1)[0])
    kx4, centre_x2, unit_bits = CODE[cid]
    unit = float(np.uint32(unit_bits).view(np.float32))
    centre = 0.5 * centre_x2
    suh = sf.arr(q("suh")).astype(np.float32).reshape(-1)
    svh = sf.arr(q("svh")).astype(np.float32).reshape(-1)
    srow = sf.arr(q("fitq_srow")).astype(np.float32).reshape(-1)
    trel = sf.arr(q("trellis"))
    n, k = len(svh), len(suh)
    trel_u32 = np.ascontiguousarray(trel).view(np.uint32).reshape(k // 16, n // 16, 2 * kx4)
    nt_kt = np.ascontiguousarray(trel_u32.transpose(1, 0, 2)).reshape((n // 16) * (k // 16), 2 * kx4)
    vals = decode_tiles_u8(cid, nt_kt).reshape(n // 16, k // 16, 16, 16).transpose(0, 2, 1, 3).reshape(n, k).astype(np.float64)
    w = (vals - centre) * (unit * srow[:, None])
    w = hadamard_last(w, 128) * suh[None, :]
    w = hadamard_last(w.T, 128).T * svh[:, None]
    return w.astype(np.float32), cid


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.reshape(-1).astype(np.float64)
    b64 = b.reshape(-1).astype(np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))


def v_head_group_perm(nk: int, nv_per_k: int) -> np.ndarray:
    """Return old_group_idx[new_group_idx] matching conversion/qwen.py _reorder_v_heads."""
    return np.arange(nk * nv_per_k, dtype=np.int64).reshape(nk, nv_per_k).transpose(1, 0).reshape(-1)


def matrix_blob(
    sf: SF,
    prefix: str,
    *,
    reorder_qwen_v_rows: tuple[int, int, int] | None = None,  # (qk_rows, nk, nv_per_k)
    reorder_qwen_v_cols: tuple[int, int] | None = None,        # (nk, nv_per_k)
    flags: int = 0,
) -> tuple[bytes, int, int, int]:
    q = lambda s: f"{prefix}.{s}"
    cid = int(sf.arr(q("fitq")).reshape(-1)[0])
    if cid not in CODE:
        raise ValueError(f"{prefix}: unknown FITQ2 code {cid}")
    kx4, centre, unit = CODE[cid]
    suh = np.asarray(sf.arr(q("suh"))).reshape(-1).copy()
    svh = np.asarray(sf.arr(q("svh"))).reshape(-1).copy()
    srow = np.asarray(sf.arr(q("fitq_srow")), dtype=np.float32).reshape(-1).copy()
    n, k = len(svh), len(suh)
    if n % 128 or k % 128:
        raise ValueError(f"{prefix}: shape {n}x{k} not 128-aligned")
    if not (np.all(np.abs(suh) == 1) and np.isin(svh, (-1, 0, 1)).all() and np.isfinite(srow).all() and (srow > 0).all()):
        raise ValueError(f"{prefix}: invalid signs or scales")
    trel = sf.arr(q("trellis"))
    dt, shape, *_ = sf.meta(q("trellis"))
    words = 2 * kx4
    if cid == 8 and dt == "U8" and list(shape) == [n, k]:
        tiles = np.ascontiguousarray(trel.reshape(n // 16, 16, k // 16, 16).transpose(0, 2, 1, 3)).view(np.uint32).reshape(n // 16, k // 16, 64)
    elif list(shape) == [k // 16, n // 16, words * 2] and dt == "I16":
        trel_u32 = np.ascontiguousarray(trel).view(np.uint32).reshape(k // 16, n // 16, words)
        tiles = np.ascontiguousarray(trel_u32.transpose(1, 0, 2)).reshape(n // 16, k // 16, words)
    elif list(shape) == [k // 16, n // 16, words]:
        trel_u32 = np.ascontiguousarray(trel).view(np.uint32).reshape(k // 16, n // 16, words)
        tiles = np.ascontiguousarray(trel_u32.transpose(1, 0, 2)).reshape(n // 16, k // 16, words)
    else:
        raise ValueError(f"{prefix}: unexpected trellis shape {shape} dtype={dt}")

    # Lossless 128-row / 128-col V-head permutation commutes identically with H_128!
    if reorder_qwen_v_rows is not None:
        qk_rows, nk, nv_per_k = reorder_qwen_v_rows
        if qk_rows % 128 != 0 or (n - qk_rows) != nk * nv_per_k * 128:
            raise ValueError(f"{prefix}: bad row reorder spec {reorder_qwen_v_rows} for n={n}")
        g_qk = qk_rows // 128
        g_v = nk * nv_per_k
        perm_v = v_head_group_perm(nk, nv_per_k)
        full_g = np.concatenate([np.arange(g_qk, dtype=np.int64), g_qk + perm_v])
        tiles = np.ascontiguousarray(tiles.reshape(n // 128, 8, k // 16, words)[full_g].reshape(n // 16, k // 16, words))
        svh = np.ascontiguousarray(svh.reshape(n // 128, 128)[full_g].reshape(n))
        srow = np.ascontiguousarray(srow.reshape(n // 128, 128)[full_g].reshape(n))

    if reorder_qwen_v_cols is not None:
        nk, nv_per_k = reorder_qwen_v_cols
        if k != nk * nv_per_k * 128:
            raise ValueError(f"{prefix}: bad col reorder spec {reorder_qwen_v_cols} for k={k}")
        perm_v = v_head_group_perm(nk, nv_per_k)
        tiles = np.ascontiguousarray(tiles.reshape(n // 16, k // 128, 8, words)[:, perm_v, :, :].reshape(n // 16, k // 16, words))
        suh = np.ascontiguousarray(suh.reshape(k // 128, 128)[perm_v].reshape(k))

    raw = bytearray(64)
    pos = 64

    def put(data: bytes, a: int = 4) -> int:
        nonlocal pos
        p = align(pos, a)
        raw.extend(b"\0" * (p - pos))
        raw.extend(data)
        pos = p + len(data)
        return p

    off_suh = put(mask_bits(suh < 0))
    off_svh = put(mask_bits(svh < 0))
    zero = np.abs(svh) == 0
    off_zero = put(mask_bits(zero)) if np.any(zero) else 0
    off_srow = put(np.ascontiguousarray(srow).tobytes())
    off_tiles = put(tiles.tobytes(), 64)
    total = len(raw)
    raw[:64] = struct.pack(
        "<IHHiIIHhIHHIIIIIIII",
        0x32515446, 2, 1, cid, n, k, words, centre, unit, 128, 128,
        off_suh, off_svh, off_zero, off_srow, off_tiles, total, 0, flags,
    )
    return bytes(raw), cid, n, k


def wrap_dense_fitq2(blob: bytes, n: int, k: int) -> tuple[int, bytes]:
    for tid, b256, blk in ENVELOPES:
        if k % blk == 0:
            env = (n * k * b256) // 256
            if env >= len(blob):
                return tid, blob + b"\0" * (env - len(blob))
    raise ValueError(f"No GGML envelope fits FITQ2 matrix ({n}x{k}, {len(blob)} B)")


def pack_ftqg(blobs: list[bytes], n: int, k: int) -> tuple[list[int], int, bytes]:
    count = len(blobs)
    offsets = [PAGE]
    for b in blobs:
        offsets.append(offsets[-1] + align(len(b), PAGE))
    for tid, b256, blk in ENVELOPES:
        if k % blk == 0:
            env = (n * k * count * b256) // 256
            if env >= offsets[-1]:
                packed = bytearray(env)
                struct.pack_into("<4sII", packed, 0, b"FTQG", 1, count)
                struct.pack_into(f"<{count + 1}I", packed, 12, *offsets)
                for eid, b in enumerate(blobs):
                    off = offsets[eid]
                    packed[off : off + len(b)] = b
                return [count, n, k], tid, bytes(packed)
    raise ValueError(f"No GGML envelope fits FTQG ({count}x{n}x{k}, need {offsets[-1]} B)")


def quantize_q8_0_rows(arr_f32: np.ndarray) -> bytes:
    """Fast vectorized GGML Q8_0 (34 bytes per 32 floats: fp16 d + 32 int8)."""
    a = np.asarray(arr_f32, dtype=np.float32)
    rows = int(np.prod(a.shape[:-1])) if a.ndim > 1 else 1
    cols = a.shape[-1]
    assert cols % 32 == 0
    x = a.reshape(rows * (cols // 32), 32)
    amax = np.max(np.abs(x), axis=1)
    d = amax / np.float32(127.0)
    id_ = np.where(d != 0.0, np.float32(1.0) / d, np.float32(0.0))
    q = np.clip(np.rint(x * id_[:, None]), -128, 127).astype(np.int8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def build_mul1_codebook() -> np.ndarray:
    mul1 = np.uint64(0x83DCD12D)
    s = np.arange(65536, dtype=np.uint64)
    prod = (s * mul1) & np.uint64(0xFFFFFFFF)
    bsum = ((prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)).astype(np.float32)
    k_inv = float(np.uint16(0x1EEE).view(np.float16))
    k_bias = float(np.uint16(0xC931).view(np.float16))
    return ((1024.0 + bsum) * np.float32(k_inv) + np.float32(k_bias)).astype(np.float16).astype(np.float32)


def decode_ngram_embed_to_q8_0(sf_trel: SF, key_trel: str, sf_signs: SF, key_signs: str, hidden: int) -> bytes:
    cb = build_mul1_codebook()
    signs = sf_signs.arr(key_signs).astype(np.float32)  # [G, 256]
    g, dim = signs.shape
    _dt, sh, a_off, _b_off = sf_trel.meta(key_trel)
    vocab, row_words = sh
    k_bits = (row_words // g - 1) // 16
    if row_words != g * (1 + 16 * k_bits):
        raise ValueError(f"Unexpected ngram trellis shape {sh} for groups={g}, K={k_bits}")
    ring_words = 1 + 16 * k_bits
    words = ring_words - 1
    bit = np.arange(dim, dtype=np.uint32) * k_bits
    w0 = bit >> 4
    w1 = (w0 + 1) % words
    sh_amt = (bit & 15).astype(np.uint32)
    mask = np.uint32((1 << k_bits) - 1)
    n_j = (15 + k_bits) // k_bits
    out_bytes = bytearray()
    chunk = 2048
    trel_all = sf_trel.arr(key_trel)
    for start in range(0, vocab, chunk):
        end = min(vocab, start + chunk)
        u = end - start
        rings = np.ascontiguousarray(trel_all[start:end]).reshape(u * g, ring_words)
        scales = rings[:, 0].copy().view(np.float16).astype(np.float32)
        stream = rings[:, 1:].copy().view(np.uint16).astype(np.uint32)
        win = stream[:, w0] | (stream[:, w1] << np.uint32(16))
        sym = (win >> sh_amt[None, :]) & mask
        states = np.zeros_like(sym)
        for j in range(n_j):
            states |= np.roll(sym, j, axis=1) << np.uint32(j * k_bits)
        states &= np.uint32(0xFFFF)
        dec = cb[states] * scales[:, None]
        dec = hadamard_last(dec, dim).reshape(u, g, dim) * signs[None, :, :]
        dec = dec.reshape(u, g * dim)[:, :hidden]
        out_bytes.extend(quantize_q8_0_rows(dec))
    return bytes(out_bytes)


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv(key: str, typ: int, val: Any) -> bytes:
    out = gguf_str(key) + struct.pack("<I", typ)
    if typ == 8:
        return out + gguf_str(val)
    if typ == 4:
        return out + struct.pack("<I", val)
    if typ == 5:
        return out + struct.pack("<i", val)
    if typ == 6:
        return out + struct.pack("<f", val)
    if typ == 7:
        return out + struct.pack("<?", bool(val))
    raise ValueError(typ)


def kv_arr(key: str, et: int, vals: list[Any]) -> bytes:
    out = gguf_str(key) + struct.pack("<IIQ", 9, et, len(vals))
    if et == 4:
        return out + struct.pack(f"<{len(vals)}I", *vals)
    if et == 7:
        return out + struct.pack(f"<{len(vals)}B", *(1 if v else 0 for v in vals))
    raise ValueError(et)


def write_gguf_streaming(
    out_path: Path,
    kv_chunks: list[bytes],
    tensor_entries: list[tuple[str, list[int], int, int]],  # (name, shape, typ, nbytes)
    writer_fn,
) -> None:
    """Write a 4096-aligned GGUF v3 file streaming tensor payloads without holding the whole model in RAM."""
    with out_path.open("wb") as f:
        f.write(MAGIC + struct.pack("<IQQ", 3, len(tensor_entries), len(kv_chunks)))
        for c in kv_chunks:
            f.write(c)
        pos = 0
        offsets = []
        for name, shape, typ, nbytes in tensor_entries:
            pos = align(pos, PAGE)
            offsets.append((pos, nbytes))
            f.write(gguf_str(name) + struct.pack("<I", len(shape)))
            for d in reversed(shape):
                f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<IQ", typ, pos))
            pos += nbytes
        data_start = align(f.tell(), PAGE)
        f.write(b"\0" * (data_start - f.tell()))
        for idx, (name, shape, typ, nbytes) in enumerate(tensor_entries):
            target = data_start + offsets[idx][0]
            cur = f.tell()
            if target > cur:
                f.write(b"\0" * (target - cur))
            data = writer_fn(idx, name, shape, typ, nbytes)
            if len(data) != nbytes:
                raise ValueError(f"{name}: payload length {len(data)} != expected {nbytes}")
            f.write(data)


def open_ckpt(ckpt_dir: Path) -> tuple[dict[str, str], dict[Path, SF], dict[str, Any]]:
    cfg_p = ckpt_dir / "config.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    idx_p = ckpt_dir / "model.safetensors.index.json"
    if idx_p.exists():
        wm = json.loads(idx_p.read_text())["weight_map"]
    else:
        p = ckpt_dir / "model.safetensors"
        sf = SF(p)
        wm = {k: p.name for k in sf.keys()}
        sf.close()
    files = {ckpt_dir / fn: SF(ckpt_dir / fn) for fn in sorted(set(wm.values()))}
    return wm, files, cfg


def filter_template_kvs(reader: GGUFReader, extra: list[bytes]) -> list[bytes]:
    drop = {"general.alignment", "general.name", "general.file_type", "split.no", "split.count", "split.tensors.count"}
    out = [raw for k, _t, raw in reader.meta_kvs if k not in drop and not k.startswith("snap.fitq2.")]
    out.append(kv("general.alignment", 4, PAGE))
    out.extend(extra)
    return out


# ---------------------------------------------------------------------------
# Architecture packers
# ---------------------------------------------------------------------------
def pack_qwen35(ckpt_dir: Path, template_dir: Path, out_path: Path, workers: int) -> dict[str, Any]:
    wm, files, cfg = open_ckpt(ckpt_dir)
    tcfg = cfg.get("text_config", cfg)
    nk = int(tcfg["linear_num_key_heads"])
    nv = int(tcfg["linear_num_value_heads"])
    nv_per_k = nv // nk
    qk_rows = int(tcfg["linear_key_head_dim"]) * nk * 2
    n_layers = int(tcfg["num_hidden_layers"])
    tmpl = GGUFReader(template_dir)

    fitq_map: dict[str, tuple[str, dict[str, Any]]] = {"output.weight": ("lm_head", {})}
    for l in range(n_layers):
        p = f"model.language_model.layers.{l}"
        if f"{p}.linear_attn.in_proj_qkv.fitq" in wm:
            fitq_map[f"blk.{l}.attn_qkv.weight"] = (f"{p}.linear_attn.in_proj_qkv", {"reorder_qwen_v_rows": (qk_rows, nk, nv_per_k)})
            fitq_map[f"blk.{l}.attn_gate.weight"] = (f"{p}.linear_attn.in_proj_z", {"reorder_qwen_v_rows": (0, nk, nv_per_k)})
            fitq_map[f"blk.{l}.ssm_out.weight"] = (f"{p}.linear_attn.out_proj", {"reorder_qwen_v_cols": (nk, nv_per_k)})
        else:
            fitq_map[f"blk.{l}.attn_q.weight"] = (f"{p}.self_attn.q_proj", {})
            fitq_map[f"blk.{l}.attn_k.weight"] = (f"{p}.self_attn.k_proj", {})
            fitq_map[f"blk.{l}.attn_v.weight"] = (f"{p}.self_attn.v_proj", {})
            fitq_map[f"blk.{l}.attn_output.weight"] = (f"{p}.self_attn.o_proj", {})
        fitq_map[f"blk.{l}.ffn_gate.weight"] = (f"{p}.mlp.gate_proj", {})
        fitq_map[f"blk.{l}.ffn_up.weight"] = (f"{p}.mlp.up_proj", {})
        fitq_map[f"blk.{l}.ffn_down.weight"] = (f"{p}.mlp.down_proj", {})
    if "mtp.fc.fitq" in wm:
        lm = n_layers
        fitq_map[f"blk.{lm}.nextn.eh_proj.weight"] = ("mtp.fc", {})
        fitq_map[f"blk.{lm}.attn_q.weight"] = ("mtp.layers.0.self_attn.q_proj", {})
        fitq_map[f"blk.{lm}.attn_k.weight"] = ("mtp.layers.0.self_attn.k_proj", {})
        fitq_map[f"blk.{lm}.attn_v.weight"] = ("mtp.layers.0.self_attn.v_proj", {})
        fitq_map[f"blk.{lm}.attn_output.weight"] = ("mtp.layers.0.self_attn.o_proj", {})
        fitq_map[f"blk.{lm}.ffn_gate.weight"] = ("mtp.layers.0.mlp.gate_proj", {})
        fitq_map[f"blk.{lm}.ffn_up.weight"] = ("mtp.layers.0.mlp.up_proj", {})
        fitq_map[f"blk.{lm}.ffn_down.weight"] = ("mtp.layers.0.mlp.down_proj", {})

    # Mandatory 1-layer cosine check (> 0.999)
    checks = []
    qkvz_ref = tmpl.read_f32("blk.0.attn_qkv_gate.weight")
    for dst, ref_arr in [
        ("blk.0.attn_qkv.weight", qkvz_ref[:10240]),
        ("blk.0.attn_gate.weight", qkvz_ref[10240:]),
        ("blk.0.ssm_out.weight", tmpl.read_f32("blk.0.ssm_out.weight")),
        ("blk.0.ffn_gate.weight", tmpl.read_f32("blk.0.ffn_gate.weight")),
        ("blk.3.attn_q.weight", tmpl.read_f32("blk.3.attn_q.weight")),
    ]:
        pref, kw = fitq_map[dst]
        W, cid = dequant_fitq2_sf(files[ckpt_dir / wm[f"{pref}.fitq"]], pref)
        if "reorder_qwen_v_rows" in kw:
            qr, _nk, _nvk = kw["reorder_qwen_v_rows"]
            perm = v_head_group_perm(_nk, _nvk)
            v = W[qr:].reshape(_nk * _nvk, 128, W.shape[1])[perm].reshape(-1, W.shape[1])
            W = np.concatenate([W[:qr], v], axis=0) if qr else v
        if "reorder_qwen_v_cols" in kw:
            _nk, _nvk = kw["reorder_qwen_v_cols"]
            perm = v_head_group_perm(_nk, _nvk)
            W = W.reshape(W.shape[0], _nk * _nvk, 128)[:, perm, :].reshape(W.shape)
        c = cos_sim(W, ref_arr)
        checks.append((dst, cid, round(c, 6)))
        if c < 0.999:
            raise RuntimeError(f"Qwen3.8 cosine check failed on {dst}: {c:.6f} < 0.999")
    print("qwen35 cosine checks PASS:", checks, flush=True)

    # Pre-pack FTQ2 metadata list & count histogram
    hist: dict[str, int] = {}
    tensor_entries: list[tuple[str, list[int], int, int]] = []
    plan: list[tuple[str, str, Any]] = []  # (kind, src_key, extra)
    for name in tmpl.torder:
        if name.endswith(".attn_qkv_gate.weight"):
            l = name.split(".")[1]
            for sub in (f"blk.{l}.attn_qkv.weight", f"blk.{l}.attn_gate.weight"):
                pref, kw = fitq_map[sub]
                blob, cid, n, k = matrix_blob(files[ckpt_dir / wm[f"{pref}.fitq"]], pref, **kw)
                tid, env_len = next((t, (n * k * b) // 256) for t, b, blk in ENVELOPES if k % blk == 0 and (n * k * b) // 256 >= len(blob))
                hist[str(cid)] = hist.get(str(cid), 0) + 1
                tensor_entries.append((sub, [n, k], tid, env_len))
                plan.append(("fitq", pref, (kw, n, k, tid, env_len)))
        elif name in fitq_map:
            pref, kw = fitq_map[name]
            sf_p = files[ckpt_dir / wm[f"{pref}.fitq"]]
            cid = int(sf_p.arr(f"{pref}.fitq").reshape(-1)[0])
            n = len(sf_p.arr(f"{pref}.svh").reshape(-1))
            k = len(sf_p.arr(f"{pref}.suh").reshape(-1))
            words = 2 * CODE[cid][0]
            est = 64 + align((k + 31) // 32 * 4, 4) + align((n + 31) // 32 * 4, 4) + align((n + 31) // 32 * 4, 4) + n * 4 + 64 + (n // 16) * (k // 16) * words * 4
            # Check exact zero-mask presence cleanly by building header size only
            zero_any = bool(np.any(np.abs(sf_p.arr(f"{pref}.svh").reshape(-1)) == 0))
            pos = 64
            pos = align(pos, 4) + align(((k + 7) // 8), 4)
            pos = align(pos, 4) + align(((n + 7) // 8), 4)
            if zero_any:
                pos = align(pos, 4) + align(((n + 7) // 8), 4)
            pos = align(pos, 4) + n * 4
            pos = align(pos, 64) + (n // 16) * (k // 16) * words * 4
            tid, env_len = next((t, (n * k * b) // 256) for t, b, blk in ENVELOPES if k % blk == 0 and (n * k * b) // 256 >= pos)
            hist[str(cid)] = hist.get(str(cid), 0) + 1
            tensor_entries.append((name, [n, k], tid, env_len))
            plan.append(("fitq", pref, (kw, n, k, tid, env_len)))
        else:
            _p, sh, typ, _off, nb = tmpl.tmap[name]
            tensor_entries.append((name, sh, typ, nb))
            plan.append(("tmpl", name, None))

    extra_kvs = [
        kv("general.name", 8, out_path.name),
        kv("snap.fitq2.version", 4, 2),
        kv("snap.fitq2.swizzle", 8, "oryon_nt_kt_v1"),
        kv("snap.fitq2.dense_native", 4, 1),
        kv("snap.fitq2.code_histogram", 8, json.dumps(hist, separators=(",", ":"))),
    ]
    kv_chunks = filter_template_kvs(tmpl, extra_kvs)

    def writer(idx, name, shape, typ, nbytes):
        kind, key, extra = plan[idx]
        if kind == "tmpl":
            return tmpl.read_raw(key)
        kw, n, k, tid, env_len = extra
        blob, _cid, rn, rk = matrix_blob(files[ckpt_dir / wm[f"{key}.fitq"]], key, **kw)
        assert (rn, rk) == (n, k) and len(blob) <= env_len
        return blob + b"\0" * (env_len - len(blob))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_gguf_streaming(out_path, kv_chunks, tensor_entries, writer)
    tmpl.close()
    for s in files.values():
        s.close()
    return {"arch": "qwen35", "checks": checks, "code_histogram": hist, "n_tensors": len(tensor_entries)}


def pack_gemma4(ckpt_dir: Path, template_dir: Path | None, out_path: Path, ref_12b_dir: Path | None) -> dict[str, Any]:
    wm, files, cfg = open_ckpt(ckpt_dir)
    tcfg = cfg.get("text_config", cfg)
    n_layers = int(tcfg["num_hidden_layers"])
    hidden = int(tcfg["hidden_size"])
    vocab_size = int(tcfg["vocab_size"])
    layer_types = tcfg["layer_types"]

    fitq_map: dict[str, str] = {"output.weight": "lm_head"}
    for l in range(n_layers):
        p = f"model.language_model.layers.{l}"
        fitq_map[f"blk.{l}.attn_q.weight"] = f"{p}.self_attn.q_proj"
        fitq_map[f"blk.{l}.attn_k.weight"] = f"{p}.self_attn.k_proj"
        if f"{p}.self_attn.v_proj.fitq" in wm:
            fitq_map[f"blk.{l}.attn_v.weight"] = f"{p}.self_attn.v_proj"
        fitq_map[f"blk.{l}.attn_output.weight"] = f"{p}.self_attn.o_proj"
        fitq_map[f"blk.{l}.ffn_gate.weight"] = f"{p}.mlp.gate_proj"
        fitq_map[f"blk.{l}.ffn_up.weight"] = f"{p}.mlp.up_proj"
        fitq_map[f"blk.{l}.ffn_down.weight"] = f"{p}.mlp.down_proj"

    checks = []
    hist: dict[str, int] = {}

    if template_dir is not None:
        tmpl = GGUFReader(template_dir)
        # Mandatory 1-layer cosine check
        for dst in ("blk.0.attn_q.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"):
            pref = fitq_map[dst]
            W, cid = dequant_fitq2_sf(files[ckpt_dir / wm[f"{pref}.fitq"]], pref)
            c = cos_sim(W, tmpl.read_f32(dst))
            checks.append((dst, cid, round(c, 6)))
            if c < 0.999:
                raise RuntimeError(f"Gemma4 cosine check failed on {dst}: {c:.6f} < 0.999")
        print("gemma4 cosine checks PASS:", checks, flush=True)

        tensor_entries = []
        plan = []
        for name in tmpl.torder:
            if name in fitq_map:
                pref = fitq_map[name]
                sf_p = files[ckpt_dir / wm[f"{pref}.fitq"]]
                cid = int(sf_p.arr(f"{pref}.fitq").reshape(-1)[0])
                n = len(sf_p.arr(f"{pref}.svh").reshape(-1))
                k = len(sf_p.arr(f"{pref}.suh").reshape(-1))
                words = 2 * CODE[cid][0]
                zero_any = bool(np.any(np.abs(sf_p.arr(f"{pref}.svh").reshape(-1)) == 0))
                pos = 64
                pos = align(pos, 4) + align(((k + 7) // 8), 4)
                pos = align(pos, 4) + align(((n + 7) // 8), 4)
                if zero_any:
                    pos = align(pos, 4) + align(((n + 7) // 8), 4)
                pos = align(pos, 4) + n * 4
                pos = align(pos, 64) + (n // 16) * (k // 16) * words * 4
                tid, env_len = next((t, (n * k * b) // 256) for t, b, blk in ENVELOPES if k % blk == 0 and (n * k * b) // 256 >= pos)
                hist[str(cid)] = hist.get(str(cid), 0) + 1
                tensor_entries.append((name, [n, k], tid, env_len))
                plan.append(("fitq", pref, (n, k, tid, env_len)))
            else:
                _p, sh, typ, _off, nb = tmpl.tmap[name]
                tensor_entries.append((name, sh, typ, nb))
                plan.append(("tmpl", name, None))

        extra_kvs = [
            kv("general.name", 8, out_path.name),
            kv("snap.fitq2.version", 4, 2),
            kv("snap.fitq2.swizzle", 8, "oryon_nt_kt_v1"),
            kv("snap.fitq2.dense_native", 4, 1),
            kv("snap.fitq2.code_histogram", 8, json.dumps(hist, separators=(",", ":"))),
        ]
        kv_chunks = filter_template_kvs(tmpl, extra_kvs)

        def writer(idx, name, shape, typ, nbytes):
            kind, key, extra = plan[idx]
            if kind == "tmpl":
                return tmpl.read_raw(key)
            n, k, _tid, env_len = extra
            blob, _cid, rn, rk = matrix_blob(files[ckpt_dir / wm[f"{key}.fitq"]], key)
            assert (rn, rk) == (n, k) and len(blob) <= env_len
            return blob + b"\0" * (env_len - len(blob))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_gguf_streaming(out_path, kv_chunks, tensor_entries, writer)
        tmpl.close()
    else:
        # Standalone Gemma-4-31B: build tokenizer via gguf-py (copied to /tmp/gguf-py on ultra)
        # First verify ngram_dequant against Gemma-4-12B template if provided
        if ref_12b_dir is not None:
            r_tmpl = GGUFReader(ref_12b_dir)
            r_12_sf_dir = ref_12b_dir.parent / "abliter8-ai__Gemma-4-12B-it-FITQ2-3.5bpw"
            wm12, f12, _ = open_ckpt(r_12_sf_dir)
            cb = build_mul1_codebook()
            signs12 = f12[r_12_sf_dir / wm12["model.language_model.embed_tokens.signs"]].arr("model.language_model.embed_tokens.signs").astype(np.float32).copy()
            trel12 = f12[r_12_sf_dir / wm12["model.language_model.embed_tokens.trellis"]].arr("model.language_model.embed_tokens.trellis")[:16].copy()
            g, dim = signs12.shape
            rings = np.ascontiguousarray(trel12).reshape(16 * g, 129)
            scales = rings[:, 0].copy().view(np.float16).astype(np.float32)
            stream = rings[:, 1:].copy().view(np.uint16).astype(np.uint32)
            bit = np.arange(dim, dtype=np.uint32) * 8
            win = stream[:, bit >> 4] | (stream[:, ((bit >> 4) + 1) % 128] << np.uint32(16))
            sym = (win >> (bit & 15)) & np.uint32(255)
            states = sym | (np.roll(sym, 1, axis=1) << np.uint32(8))
            dec16 = hadamard_last(cb[states] * scales[:, None], dim).reshape(16, g * dim)
            p_te, sh_te, _ty_te, off_te, _nb_te = r_tmpl.tmap["token_embd.weight"]
            with p_te.open("rb") as f:
                rb = (sh_te[1] // 32) * 34
                f.seek(off_te)
                raw = np.frombuffer(f.read(16 * rb), dtype=np.uint8).reshape(16, sh_te[1] // 32, 34)
                ref16 = (raw[:, :, :2].copy().view(np.float16).astype(np.float32) * raw[:, :, 2:].view(np.int8).astype(np.float32)).reshape(16, sh_te[1])
            dec16 = (dec16.reshape(16, g, dim) * signs12[None, :, :]).reshape(16, g * dim)
            c_emb = cos_sim(dec16, ref16)
            checks.append(("ngram_dequant_12b_check", 0, round(c_emb, 6)))
            del trel12, signs12, rings, scales, stream, win, sym, states, dec16, ref16
            gc.collect()
            for s in f12.values():
                s.close()
            r_tmpl.close()
            if c_emb < 0.999:
                raise RuntimeError(f"ngram_dequant parity failed vs Gemma-4-12B: {c_emb:.6f} < 0.999")
            print(f"gemma4-31b ngram_dequant check vs 12B PASS: cos={c_emb:.6f}", flush=True)

        # Build tokenizer KV bytes using gguf-py
        sys.path.insert(0, "/tmp/gguf-py")
        import gguf  # type: ignore

        tmp_tok = out_path.parent / ".tmp_gemma31_tok.gguf"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        gw = gguf.GGUFWriter(str(tmp_tok), "gemma4")
        vocab = gguf.LlamaHfVocab(ckpt_dir)
        visible = {"<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", '<|"|>'}
        toks, scores, ttypes = [], [], []
        for text, score, ttype in vocab.all_tokens():
            toks.append(text)
            scores.append(score)
            ttypes.append(gguf.TokenType.USER_DEFINED if text.decode("utf-8", "ignore") in visible else ttype)
        gw.add_tokenizer_model("gemma4")
        gw.add_token_list(toks)
        gw.add_token_scores(scores)
        gw.add_token_types(ttypes)
        sv = gguf.SpecialVocab(ckpt_dir, load_merges=True)
        sv.add_to_gguf(gw)
        gw.add_add_space_prefix(False)
        gw.add_add_bos_token(True)
        gw.write_header_to_file()
        gw.write_kv_data_to_file()
        gw.close()
        # Re-read only tmp_tok directly via single-file scan
        with tmp_tok.open("rb") as tf:
            tmm = mmap.mmap(tf.fileno(), 0, access=mmap.ACCESS_READ)
            _v, _nt, nkv = struct.unpack_from("<IQQ", tmm, 4)
            pos = 24
            tok_kvs = []
            def skip_t(t: int) -> None:
                nonlocal pos
                sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if t in sizes:
                    pos += sizes[t]
                elif t == 8:
                    ln = struct.unpack_from("<Q", tmm, pos)[0]; pos += 8 + ln
                elif t == 9:
                    et, ln = struct.unpack_from("<IQ", tmm, pos); pos += 12
                    for _ in range(ln):
                        skip_t(et)
            for _ in range(nkv):
                st = pos
                kl = struct.unpack_from("<Q", tmm, pos)[0]
                key = bytes(tmm[pos + 8 : pos + 8 + kl]).decode()
                pos += 8 + kl
                t = struct.unpack_from("<I", tmm, pos)[0]
                pos += 4
                skip_t(t)
                if key.startswith("tokenizer."):
                    tok_kvs.append(bytes(tmm[st:pos]))
            tmm.close()
        tmp_tok.unlink(missing_ok=True)

        # Pre-compute rope_freqs.weight
        hd_full = int(tcfg["global_head_dim"])
        hd_swa = int(tcfg["head_dim"])
        prf_full = float(tcfg["rope_parameters"]["full_attention"]["partial_rotary_factor"])
        n_rot = int(hd_full * prf_full / 2)
        rope_freqs = np.array([1.0] * n_rot + [1e30] * (hd_full // 2 - n_rot), dtype=np.float32)

        swa_flags = [lt == "sliding_attention" for lt in layer_types]
        n_kv_swa = int(tcfg["num_key_value_heads"])
        n_kv_full = int(tcfg["num_global_key_value_heads"])
        kv_heads_arr = [n_kv_swa if s else n_kv_full for s in swa_flags]

        # Build tensor list
        tensor_entries = []
        plan = []
        # 1. rope_freqs, token_embd, output_norm, output
        tensor_entries.append(("rope_freqs.weight", [hd_full // 2], 0, (hd_full // 2) * 4))
        plan.append(("bytes", rope_freqs.tobytes(), None))

        # Decode embed_tokens later inside writer (streaming) — size is known
        emb_nb = (vocab_size * hidden * 34) // 32
        tensor_entries.append(("token_embd.weight", [vocab_size, hidden], 8, emb_nb))
        plan.append(("ngram_embed", "model.language_model.embed_tokens", None))

        tensor_entries.append(("output_norm.weight", [hidden], 0, hidden * 4))
        plan.append(("f32", "model.language_model.norm.weight", None))

        def add_fitq(gguf_name: str, pref: str) -> None:
            sf_p = files[ckpt_dir / wm[f"{pref}.fitq"]]
            cid = int(sf_p.arr(f"{pref}.fitq").reshape(-1)[0])
            n = len(sf_p.arr(f"{pref}.svh").reshape(-1))
            k = len(sf_p.arr(f"{pref}.suh").reshape(-1))
            words = 2 * CODE[cid][0]
            zero_any = bool(np.any(np.abs(sf_p.arr(f"{pref}.svh").reshape(-1)) == 0))
            pos = 64
            pos = align(pos, 4) + align(((k + 7) // 8), 4)
            pos = align(pos, 4) + align(((n + 7) // 8), 4)
            if zero_any:
                pos = align(pos, 4) + align(((n + 7) // 8), 4)
            pos = align(pos, 4) + n * 4
            pos = align(pos, 64) + (n // 16) * (k // 16) * words * 4
            tid, env_len = next((t, (n * k * b) // 256) for t, b, blk in ENVELOPES if k % blk == 0 and (n * k * b) // 256 >= pos)
            hist[str(cid)] = hist.get(str(cid), 0) + 1
            tensor_entries.append((gguf_name, [n, k], tid, env_len))
            plan.append(("fitq", pref, (n, k, tid, env_len)))

        def add_f32(gguf_name: str, key: str) -> None:
            sf_p = files[ckpt_dir / wm[key]]
            _dt, sh, *_ = sf_p.meta(key)
            ne = int(np.prod(sh))
            tensor_entries.append((gguf_name, sh, 0, ne * 4))
            plan.append(("f32", key, None))

        add_fitq("output.weight", "lm_head")
        for l in range(n_layers):
            p = f"model.language_model.layers.{l}"
            add_f32(f"blk.{l}.attn_norm.weight", f"{p}.input_layernorm.weight")
            add_f32(f"blk.{l}.post_attention_norm.weight", f"{p}.post_attention_layernorm.weight")
            add_f32(f"blk.{l}.ffn_norm.weight", f"{p}.pre_feedforward_layernorm.weight")
            add_f32(f"blk.{l}.post_ffw_norm.weight", f"{p}.post_feedforward_layernorm.weight")
            add_f32(f"blk.{l}.layer_output_scale.weight", f"{p}.layer_scalar")
            add_f32(f"blk.{l}.attn_q_norm.weight", f"{p}.self_attn.q_norm.weight")
            add_f32(f"blk.{l}.attn_k_norm.weight", f"{p}.self_attn.k_norm.weight")
            add_fitq(f"blk.{l}.attn_q.weight", f"{p}.self_attn.q_proj")
            add_fitq(f"blk.{l}.attn_k.weight", f"{p}.self_attn.k_proj")
            if f"{p}.self_attn.v_proj.fitq" in wm:
                add_fitq(f"blk.{l}.attn_v.weight", f"{p}.self_attn.v_proj")
            add_fitq(f"blk.{l}.attn_output.weight", f"{p}.self_attn.o_proj")
            add_fitq(f"blk.{l}.ffn_gate.weight", f"{p}.mlp.gate_proj")
            add_fitq(f"blk.{l}.ffn_up.weight", f"{p}.mlp.up_proj")
            add_fitq(f"blk.{l}.ffn_down.weight", f"{p}.mlp.down_proj")

        kv_chunks = [
            kv("general.architecture", 8, "gemma4"),
            kv("general.type", 8, "model"),
            kv("general.name", 8, out_path.name),
            kv("general.size_label", 8, "31B"),
            kv("general.alignment", 4, PAGE),
            kv("general.file_type", 4, 7),
            kv("general.quantization_version", 4, 2),
            kv("general.sampling.top_k", 5, 64),
            kv("general.sampling.top_p", 6, 0.95),
            kv("general.sampling.temp", 6, 1.0),
            kv("gemma4.block_count", 4, n_layers),
            kv("gemma4.context_length", 4, int(tcfg.get("max_position_embeddings", 262144))),
            kv("gemma4.embedding_length", 4, hidden),
            kv("gemma4.feed_forward_length", 4, int(tcfg["intermediate_size"])),
            kv("gemma4.attention.head_count", 4, int(tcfg["num_attention_heads"])),
            kv_arr("gemma4.attention.head_count_kv", 4, kv_heads_arr),
            kv("gemma4.rope.freq_base", 6, float(tcfg["rope_parameters"]["full_attention"]["rope_theta"])),
            kv("gemma4.rope.freq_base_swa", 6, float(tcfg["rope_parameters"]["sliding_attention"]["rope_theta"])),
            kv("gemma4.attention.layer_norm_rms_epsilon", 6, float(tcfg.get("rms_norm_eps", 1e-6))),
            kv("gemma4.attention.key_length", 4, hd_full),
            kv("gemma4.attention.value_length", 4, hd_full),
            kv("gemma4.attention.key_length_swa", 4, hd_swa),
            kv("gemma4.attention.value_length_swa", 4, hd_swa),
            kv("gemma4.rope.dimension_count", 4, hd_full),
            kv("gemma4.rope.dimension_count_swa", 4, hd_swa),
            kv("gemma4.final_logit_softcapping", 6, float(tcfg.get("final_logit_softcapping", 30.0))),
            kv("gemma4.attention.sliding_window", 4, int(tcfg["sliding_window"])),
            kv("gemma4.attention.shared_kv_layers", 4, int(tcfg.get("num_kv_shared_layers", 0))),
            kv("gemma4.embedding_length_per_layer_input", 4, int(tcfg.get("hidden_size_per_layer_input", 0))),
            kv_arr("gemma4.attention.sliding_window_pattern", 7, swa_flags),
            kv("snap.fitq2.version", 4, 2),
            kv("snap.fitq2.swizzle", 8, "oryon_nt_kt_v1"),
            kv("snap.fitq2.dense_native", 4, 1),
            kv("snap.fitq2.code_histogram", 8, json.dumps(hist, separators=(",", ":"))),
        ] + tok_kvs

        def writer_31b(idx, name, shape, typ, nbytes):
            kind, key, extra = plan[idx]
            if kind == "bytes":
                return key
            if kind == "f32":
                return np.ascontiguousarray(files[ckpt_dir / wm[key]].f32(key), dtype="<f4").tobytes()
            if kind == "ngram_embed":
                print("decoding Gemma-4-31B token_embd.weight via CPU ngram_dequant...", flush=True)
                return decode_ngram_embed_to_q8_0(
                    files[ckpt_dir / wm[f"{key}.trellis"]], f"{key}.trellis",
                    files[ckpt_dir / wm[f"{key}.signs"]], f"{key}.signs",
                    hidden,
                )
            n, k, _tid, env_len = extra
            blob, _cid, rn, rk = matrix_blob(files[ckpt_dir / wm[f"{key}.fitq"]], key)
            assert (rn, rk) == (n, k) and len(blob) <= env_len
            return blob + b"\0" * (env_len - len(blob))

        write_gguf_streaming(out_path, kv_chunks, tensor_entries, writer_31b)

    for s in files.values():
        s.close()
    return {"arch": "gemma4", "checks": checks, "code_histogram": hist, "n_tensors": len(tensor_entries)}


def _pack_inkling_expert_layer(args):
    ckpt_dir, layer, role, stems, wm_sub = args
    local_sfs: dict[Path, SF] = {}
    blobs = []
    hist_l: dict[str, int] = {}
    dims = set()
    try:
        for eid in range(len(stems)):
            pref = stems[eid]
            p = ckpt_dir / wm_sub[f"{pref}.fitq"]
            if p not in local_sfs:
                local_sfs[p] = SF(p)
            blob, cid, n, k = matrix_blob(local_sfs[p], pref)
            blobs.append(blob)
            dims.add((n, k))
            hist_l[str(cid)] = hist_l.get(str(cid), 0) + 1
    finally:
        for s in local_sfs.values():
            s.close()
    assert len(dims) == 1
    n, k = next(iter(dims))
    shape, tid, packed = pack_ftqg(blobs, n, k)
    return f"blk.{layer}.ffn_{role}_exps.weight", shape, tid, packed, hist_l


def pack_inkling2_loop(ckpt_dir: Path, template_dir: Path, out_path: Path, workers: int) -> dict[str, Any]:
    wm, files, cfg = open_ckpt(ckpt_dir)
    tcfg = cfg.get("text_config", cfg)
    n_layers = int(tcfg["num_hidden_layers"])
    tmpl = GGUFReader(template_dir)

    dense_map: dict[str, str] = {}
    for l in range(n_layers):
        p = f"model.llm.layers.{l}"
        dense_map[f"blk.{l}.attn_q.weight"] = f"{p}.attn.wq_du"
        dense_map[f"blk.{l}.attn_k.weight"] = f"{p}.attn.wk_dv"
        dense_map[f"blk.{l}.attn_v.weight"] = f"{p}.attn.wv_dv"
        dense_map[f"blk.{l}.attn_gate.weight"] = f"{p}.attn.gate_attn"
        dense_map[f"blk.{l}.attn_output.weight"] = f"{p}.attn.wo_ud"

    # Mandatory 1-layer cosine checks (dense + expert 0 gate/up/down)
    checks = []
    for dst in ("blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_gate.weight", "blk.0.attn_output.weight"):
        pref = dense_map[dst]
        W, cid = dequant_fitq2_sf(files[ckpt_dir / wm[f"{pref}.fitq"]], pref)
        c = cos_sim(W, tmpl.read_f32(dst))
        checks.append((dst, cid, round(c, 6)))
        if c < 0.999:
            raise RuntimeError(f"Inkling cosine check failed on {dst}: {c:.6f} < 0.999")
    # Expert 0 check against blk.0.ffn_gate_up_exps.weight and ffn_down_exps.weight
    p_gu, _sh_gu, _ty_gu, off_gu, _nb_gu = tmpl.tmap["blk.0.ffn_gate_up_exps.weight"]
    with p_gu.open("rb") as f:
        rb = (2304 // 32) * 34
        f.seek(off_gu)
        raw = np.frombuffer(f.read(2304 * rb), dtype=np.uint8).reshape(2304, 72, 34)
        R_gu = (raw[:, :, :2].copy().view(np.float16).astype(np.float32) * raw[:, :, 2:].view(np.int8).astype(np.float32)).reshape(2304, 2304)
    p_dn, _sh_dn, _ty_dn, off_dn, _nb_dn = tmpl.tmap["blk.0.ffn_down_exps.weight"]
    with p_dn.open("rb") as f:
        rb = (1152 // 32) * 34
        f.seek(off_dn)
        raw = np.frombuffer(f.read(2304 * rb), dtype=np.uint8).reshape(2304, 36, 34)
        R_dn = (raw[:, :, :2].copy().view(np.float16).astype(np.float32) * raw[:, :, 2:].view(np.int8).astype(np.float32)).reshape(2304, 1152)
    for role, ref_e in [("gate_proj", R_gu[:1152]), ("up_proj", R_gu[1152:]), ("down_proj", R_dn)]:
        pref = f"model.llm.layers.0.mlp.experts.0.{role}"
        W, cid = dequant_fitq2_sf(files[ckpt_dir / wm[f"{pref}.fitq"]], pref)
        c = cos_sim(W, ref_e)
        checks.append((f"blk.0.exp0.{role}", cid, round(c, 6)))
        if c < 0.999:
            raise RuntimeError(f"Inkling expert0 cosine check failed on {role}: {c:.6f} < 0.999")
    print("inkling2_loop cosine checks PASS:", checks, flush=True)

    # Pre-check n_experts
    n_exp = 128
    hist: dict[str, int] = {}
    tensor_entries: list[tuple[str, list[int], int, int]] = []
    plan: list[tuple[str, str, Any]] = []

    def est_ftqg_size(layer: int, role: str) -> tuple[int, int, int, int]:
        n_rows, k_cols = (2304, 1152) if role == "down" else (1152, 2304)
        off_end = PAGE
        for e in range(n_exp):
            pref = f"model.llm.layers.{layer}.mlp.experts.{e}.{role}_proj"
            sf_p = files[ckpt_dir / wm[f"{pref}.fitq"]]
            cid = int(sf_p.arr(f"{pref}.fitq").reshape(-1)[0])
            words = 2 * CODE[cid][0]
            zero_any = bool(np.any(np.abs(sf_p.arr(f"{pref}.svh").reshape(-1)) == 0))
            pos = 64
            pos = align(pos, 4) + align(((k_cols + 7) // 8), 4)
            pos = align(pos, 4) + align(((n_rows + 7) // 8), 4)
            if zero_any:
                pos = align(pos, 4) + align(((n_rows + 7) // 8), 4)
            pos = align(pos, 4) + n_rows * 4
            pos = align(pos, 64) + (n_rows // 16) * (k_cols // 16) * words * 4
            off_end += align(pos, PAGE)
        tid, env_len = next((t, (n_rows * k_cols * n_exp * b) // 256) for t, b, blk in ENVELOPES if k_cols % blk == 0 and (n_rows * k_cols * n_exp * b) // 256 >= off_end)
        return n_rows, k_cols, tid, env_len

    for name in tmpl.torder:
        if name.endswith(".ffn_gate_up_exps.weight"):
            l = int(name.split(".")[1])
            for role in ("gate", "up"):
                n_r, k_c, tid, env_len = est_ftqg_size(l, role)
                tensor_entries.append((f"blk.{l}.ffn_{role}_exps.weight", [n_exp, n_r, k_c], tid, env_len))
                plan.append(("ftqg", f"{l}:{role}", (l, role, n_r, k_c, tid, env_len)))
        elif name.endswith(".ffn_down_exps.weight"):
            l = int(name.split(".")[1])
            n_r, k_c, tid, env_len = est_ftqg_size(l, "down")
            tensor_entries.append((name, [n_exp, n_r, k_c], tid, env_len))
            plan.append(("ftqg", f"{l}:down", (l, "down", n_r, k_c, tid, env_len)))
        elif name in dense_map:
            pref = dense_map[name]
            sf_p = files[ckpt_dir / wm[f"{pref}.fitq"]]
            cid = int(sf_p.arr(f"{pref}.fitq").reshape(-1)[0])
            n = len(sf_p.arr(f"{pref}.svh").reshape(-1))
            k = len(sf_p.arr(f"{pref}.suh").reshape(-1))
            words = 2 * CODE[cid][0]
            zero_any = bool(np.any(np.abs(sf_p.arr(f"{pref}.svh").reshape(-1)) == 0))
            pos = 64
            pos = align(pos, 4) + align(((k + 7) // 8), 4)
            pos = align(pos, 4) + align(((n + 7) // 8), 4)
            if zero_any:
                pos = align(pos, 4) + align(((n + 7) // 8), 4)
            pos = align(pos, 4) + n * 4
            pos = align(pos, 64) + (n // 16) * (k // 16) * words * 4
            tid, env_len = next((t, (n * k * b) // 256) for t, b, blk in ENVELOPES if k % blk == 0 and (n * k * b) // 256 >= pos)
            hist[str(cid)] = hist.get(str(cid), 0) + 1
            tensor_entries.append((name, [n, k], tid, env_len))
            plan.append(("fitq", pref, (n, k, tid, env_len)))
        else:
            # Includes output.weight (Q8_0 kept verbatim because 201024 % 128 != 0)
            _p, sh, typ, _off, nb = tmpl.tmap[name]
            tensor_entries.append((name, sh, typ, nb))
            plan.append(("tmpl", name, None))

    # Count expert code histogram upfront? Build inside writer & rewrite? Simpler: count directly
    for l in range(n_layers):
        for role in ("gate", "up", "down"):
            for e in range(n_exp):
                k = f"model.llm.layers.{l}.mlp.experts.{e}.{role}_proj.fitq"
                cid = int(files[ckpt_dir / wm[k]].arr(k).reshape(-1)[0])
                hist[str(cid)] = hist.get(str(cid), 0) + 1

    extra_kvs = [
        kv("general.name", 8, out_path.name),
        kv("snap.fitq2.version", 4, 2),
        kv("snap.fitq2.swizzle", 8, "oryon_nt_kt_v1"),
        kv("snap.fitq2.group_offsets", 4, 1),
        kv("snap.fitq2.dense_native", 4, 1),
        kv("snap.fitq2.code_histogram", 8, json.dumps(hist, separators=(",", ":"))),
    ]
    kv_chunks = filter_template_kvs(tmpl, extra_kvs)

    def writer(idx, name, shape, typ, nbytes):
        kind, key, extra = plan[idx]
        if kind == "tmpl":
            return tmpl.read_raw(key)
        if kind == "fitq":
            n, k, _tid, env_len = extra
            blob, _cid, rn, rk = matrix_blob(files[ckpt_dir / wm[f"{key}.fitq"]], key)
            assert (rn, rk) == (n, k) and len(blob) <= env_len
            return blob + b"\0" * (env_len - len(blob))
        l, role, n_r, k_c, tid, env_len = extra
        blobs = []
        for e in range(n_exp):
            pref = f"model.llm.layers.{l}.mlp.experts.{e}.{role}_proj"
            blob, _cid, rn, rk = matrix_blob(files[ckpt_dir / wm[f"{pref}.fitq"]], pref)
            assert (rn, rk) == (n_r, k_c)
            blobs.append(blob)
        offsets = [PAGE]
        for b in blobs:
            offsets.append(offsets[-1] + align(len(b), PAGE))
        assert offsets[-1] <= env_len, f"{name}: {offsets[-1]} > {env_len}"
        packed = bytearray(env_len)
        struct.pack_into("<4sII", packed, 0, b"FTQG", 1, n_exp)
        struct.pack_into(f"<{n_exp + 1}I", packed, 12, *offsets)
        for eid, b in enumerate(blobs):
            off = offsets[eid]
            packed[off : off + len(b)] = b
        return bytes(packed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_gguf_streaming(out_path, kv_chunks, tensor_entries, writer)
    tmpl.close()
    for s in files.values():
        s.close()
    return {"arch": "inkling2_loop", "checks": checks, "code_histogram": hist, "n_tensors": len(tensor_entries)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=("qwen35", "gemma4", "inkling2_loop"))
    ap.add_argument("--ckpt-dir", required=True, type=Path)
    ap.add_argument("--template-dir", type=Path, default=None)
    ap.add_argument("--ref-12b-dir", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    if args.arch == "qwen35":
        res = pack_qwen35(args.ckpt_dir, args.template_dir, args.out, args.workers)
    elif args.arch == "gemma4":
        res = pack_gemma4(args.ckpt_dir, args.template_dir, args.out, args.ref_12b_dir)
    else:
        res = pack_inkling2_loop(args.ckpt_dir, args.template_dir, args.out, args.workers)

    with args.out.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    res.update({"path": str(args.out), "bytes": args.out.stat().st_size, "sha256": sha})
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
