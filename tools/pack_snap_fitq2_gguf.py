#!/usr/bin/env python3
"""Pack an IP-609 FITQ 2.0 checkpoint into the Snapdragon GGUF envelope.

Use one 4 KiB offset table per group of routed experts. Each entry points at
a native Oryon FTQ2 slab with its own code and byte length. Requires the
IP-609 llama.cpp CPU dispatch patch and --no-repack.
"""
from __future__ import annotations

import multiprocessing
import argparse, hashlib, json, mmap, os, re, struct, sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'basalt'))
    from mistral5_fitq2 import fitq2_dequant_fp64, quantize_ggml
except ImportError:
    fitq2_dequant_fp64 = None
    quantize_ggml = None

PAGE = 4096
ALIGN = PAGE
MAGIC = b"GGUF"
CODE = {
    20050:(2,3,0x3F40BFF2), 20075:(3,2,0x3FA43882), 20100:(4,15,0x3E56958A),
    20125:(5,30,0x3E18AD25), 20150:(6,30,0x3E19EED5), 20175:(7,30,0x3E24ED9B),
    2020:(8,45,0x3E004030), 10325:(10,45,0x3E05617A), 2030:(12,38,0x3E18A01C),
    10235:(14,42,0x3E14F4B8), 4:(16,57,0x3DF62ACF), 10345:(18,57,0x3DFCE181),
    1035:(20,229,0x3D073D59), 10355:(22,195,0x3D1DDC2B), 1046:(24,240,0x3D116618),
    8:(32,256,0x3F800000),
}

class SF:
    def __init__(self, path: Path):
        self.path=path; self.fp=path.open('rb'); self.mm=mmap.mmap(self.fp.fileno(),0,access=mmap.ACCESS_READ)
        n=struct.unpack_from('<Q',self.mm,0)[0]; self.h=json.loads(self.mm[8:8+n]); self.base=8+n
    def keys(self): return [k for k in self.h if k != '__metadata__']
    def meta(self,k):
        x=self.h[k]; a,b=x['data_offsets']; return x['dtype'],x['shape'],self.base+a,self.base+b
    def raw(self,k):
        _,_,a,b=self.meta(k); return bytes(self.mm[a:b])
    def arr(self,k):
        dt,sh,a,b=self.meta(k); mp={'F32':np.float32,'F16':np.float16,'BF16':np.uint16,'I32':np.int32,'U32':np.uint32,'U8':np.uint8,'I8':np.int8,'I16':np.int16,'U16':np.uint16}
        if dt not in mp: raise ValueError(f'{self.path}: unsupported {dt} tensor {k}')
        return np.frombuffer(self.mm, offset=a, count=(b-a)//np.dtype(mp[dt]).itemsize, dtype=mp[dt]).reshape(sh)
    def close(self): self.mm.close(); self.fp.close()

def align(n,a): return (n+a-1)//a*a
def bits(v):
    return mask_bits(np.asarray(v) < 0)

def mask_bits(v):
    raw = np.packbits(np.asarray(v).reshape(-1), bitorder="little").tobytes()
    return raw.ljust(align(len(raw), 4), b"\0")

def matrix_blob(sf: SF, prefix: str, flags: int = 0) -> tuple[bytes,int,int,int,int]:
    q=lambda suffix: f'{prefix}.{suffix}' if prefix else suffix
    cid=int(sf.arr(q('fitq')).reshape(-1)[0]);
    if cid not in CODE: raise ValueError(f'{prefix}: unknown FITQ code {cid}')
    kx4,centre,unit=CODE[cid]; suh=np.asarray(sf.arr(q('suh'))).reshape(-1); svh=np.asarray(sf.arr(q('svh'))).reshape(-1)
    srow=np.asarray(sf.arr(q('fitq_srow')),dtype=np.float32).reshape(-1)
    n,k=len(svh),len(suh)
    if not (np.all(np.abs(suh) == 1) and np.isin(svh, (-1, 0, 1)).all()
            and len(srow) == n and np.isfinite(srow).all() and (srow > 0).all()):
        raise ValueError(f"{prefix}: invalid signs or scales")
    if n%16 or k%16 or n%128 or k%128: raise ValueError(f'{prefix}: shape {n}x{k} is not 128-aligned')
    trel=sf.arr(q('trellis')); dt,shape,_,_=sf.meta(q('trellis'))
    words=2*kx4
    if cid==8 and dt=='U8' and list(shape)==[n,k]:
        tiles=np.ascontiguousarray(trel.reshape(n//16,16,k//16,16).transpose(0,2,1,3)).view(np.uint32).reshape(n//16,k//16,64)
    else:
        if list(shape) == [k//16,n//16,words*2] and dt == 'I16':
            trel_u32=np.ascontiguousarray(trel).view(np.uint32).reshape(k//16,n//16,words)
        elif list(shape) == [k//16,n//16,words]:
            trel_u32=np.ascontiguousarray(trel).view(np.uint32).reshape(k//16,n//16,words)
        else: raise ValueError(f'{prefix}: unexpected trellis shape {shape} dtype={dt}')
        # FITQ safetensors are K-tile,N-tile; Oryon reads N-tile,K-tile.
        tiles=np.ascontiguousarray(trel_u32.transpose(1,0,2)).reshape(n//16,k//16,words)
    raw=bytearray(64); pos=64
    def put(data, a=4):
        nonlocal pos
        q=align(pos,a); raw.extend(b'\0'*(q-pos)); raw.extend(data); pos=q+len(data); return q
    off_suh=put(bits(suh)); off_svh=put(bits(svh))
    # ``svh == 0`` marks dead rows; the header allows omitting this section.
    zero=np.asarray(np.abs(svh)==0)
    off_zero=put(mask_bits(zero)) if np.any(zero) else 0
    off_srow=put(np.ascontiguousarray(srow).tobytes())
    off_tiles=put(tiles.tobytes(),64)
    total=len(raw); hdr=struct.pack('<IHH iIIHhIHHIIIIIIII',0x32515446,2,1,cid,n,k,words,centre,unit,128,128,off_suh,off_svh,off_zero,off_srow,off_tiles,total,0,flags)
    raw[:64]=hdr
    return bytes(raw),cid,n,k

def native_expert_key(prefix: str) -> tuple[int,str,int] | None:
    """Resolve HF FITQ expert names to llama.cpp's merged MoE tensor names."""
    lm = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
    em = re.search(r"(?:^|\.)(?:experts|expert)\.(\d+)(?:\.|$)", prefix)
    if not lm or not em:
        return None
    role = ""
    low = prefix.lower()
    # NemoChonk's native llama.cpp graph calls these slabs ``up_exps`` and
    # ``down_exps``.  HF ``w1`` is the up/gate projection; ``w2`` is down.
    if any(x in low for x in ("w1", "up_proj", "up_projection", "gate_up", "gate")):
        role = "up"
    elif any(x in low for x in ("w2", "down_proj", "down_projection", "down")):
        role = "down"
    if not role:
        return None
    return int(lm.group(1)), role, int(em.group(1))

DENSE = {
    "attention_norm": "attn_norm", "ffn_norm": "ffn_norm", "ffn.w1": "ffn_up", "ffn.w2": "ffn_down",
    "ffn.shared_w1": "ffn_up_shexp", "ffn.shared_w2": "ffn_down_shexp", "ffn.gate": "ffn_gate_inp",
    "ffn.routed_expert_up_proj": "ffn_latent_up", "ffn.routed_expert_down_proj": "ffn_latent_down",
    "ffn.routed_expert_norm": "ffn_routed_norm", "ffn.router_biases": "exp_probs_b",
    "ffn.shortcut_moe_pre_norm": "ffn_pre_exp_norm", "ffn.shortcut_moe_reader.read_logit": "hc_moe_read",
    "mixer.q_proj": "attn_q", "mixer.k_proj": "attn_k", "mixer.v_proj": "attn_v",
    "mixer.o_proj": "attn_output", "mixer.o_gate_proj": "attn_gate", "mixer.A_log": "ssm_a",
    "mixer.beta_proj": "ssm_beta", "mixer.decay_proj": "ssm_alpha", "mixer.conv1d": "ssm_conv1d",
    "mixer.o_norm": "ssm_norm", "mixer.dt_bias": "ssm_dt", "mixer.indexer_k_norm": "indexer.k_norm",
    "mixer.indexer_q_input_norm": "indexer.q_norm", "mixer.indexer_weights_proj": "indexer.proj",
    "mixer.indexer_wk": "indexer.attn_k", "mixer.indexer_wq_b": "indexer.attn_q_b",
}
for src, dst in (("attention", "attn"), ("ffn", "ffn")):
    for logit, kind in (("reader.read", "read"), ("writer.retention", "mix"), ("writer.write", "write")):
        DENSE[f"{src}_connection.{logit}_logit"] = f"hc_{dst}_{kind}"


def native_dense_key(key):
    short = key.removeprefix("model.language_model.").removesuffix(".weight").removesuffix(".bias")
    if short.startswith("layers."):
        _, layer, role = short.split(".", 2)
        suffix = "bias" if key.endswith(".bias") or role in ("ffn.router_biases", "mixer.dt_bias") else "weight"
        return f"blk.{layer}.{DENSE[role]}.{suffix}"
    return {"embed_tokens":"token_embd", "norm":"output_norm", "lm_head":"output",
            "wide_residual_readout.read_logit":"hc_head_read"}[short] + ".weight"


def reorder_updates(a):
    # The GGML delta-net graph groups updates first, then the 24 heads.
    return a.reshape(24, 3, -1, a.shape[1]).transpose(1, 0, 2, 3).reshape(a.shape)


def dense_plain(sf, key, cfg):
    name = native_dense_key(key)
    dt, shape, *_ = sf.meta(key)
    raw = sf.arr(key)
    if name == "token_embd.weight":
        if dt != "BF16": raise ValueError(f"Unexpected embedding format {dt}")
        data = bytearray()
        for start in range(0, shape[0], 1024):
            chunk = (raw[start:start+1024].astype(np.uint32) << 16).view(np.float32)
            data.extend(quantize_ggml("Q8_0", chunk))
        return name, shape, 8, data
    a = (raw.astype(np.uint32) << 16).view(np.float32) if dt == "BF16" else raw.astype(np.float32)
    if key.endswith(".read_logit"):
        a = 1 / (1 + np.exp(-a))
    elif key.endswith(".write_logit"):
        a = 2 / (1 + np.exp(-a))
    elif key.endswith(".retention_logit"):
        a = np.diag(1 - cfg["wide_residual_max_forget"] / (1 + np.exp(a)))
    elif key.endswith(".A_log"):
        a = -np.exp(a)
    elif key.endswith(".beta_proj.weight"):
        a = reorder_updates(a)
    elif key.endswith(".conv1d.weight"):
        a = a.reshape(-1, 4)
        q,k,v = np.split(a, (3072, 12288))
        a = np.concatenate((q, reorder_updates(k), reorder_updates(v)))
    if not np.isfinite(a).all(): raise ValueError(key)
    if a.ndim == 2 and a.shape[1] >= 128:
        return name, list(a.shape), 8, quantize_ggml("Q8_0", a)
    return name, list(a.shape), 0, a.astype("<f4").tobytes()


DEFAULT_S125_SHA256 = "f592a88a876e62ede9e4c6746e5d4e63eb07b89de5059cea25d99f399231c488"

S125_TO_HF_OVERLAY: dict[str, str] = {
    "mtp_norm_e.weight": "mtp.pre_fc_norm_embedding.weight",
    "mtp_norm_h.weight": "mtp.pre_fc_norm_hidden.weight",
    "mtp_linear.weight": "mtp.fc.weight",
    "mtp_norm.weight": "mtp.norm.weight",
    "mtp_layers.0.attention_norm.weight": "mtp.layers.0.attention_norm.weight",
    "mtp_layers.0.attention.wq.weight": "mtp.layers.0.mixer.q_proj.weight",
    "mtp_layers.0.attention.wk.weight": "mtp.layers.0.mixer.k_proj.weight",
    "mtp_layers.0.attention.wv.weight": "mtp.layers.0.mixer.v_proj.weight",
    "mtp_layers.0.attention.wo.weight": "mtp.layers.0.mixer.o_proj.weight",
    "mtp_layers.0.ffn_norm.weight": "mtp.layers.0.ffn_norm.weight",
    "mtp_layers.0.shortcut_moe_pre_norm.weight": "mtp.layers.0.ffn.shortcut_moe_pre_norm.weight",
    "mtp_layers.0.gate.weight": "mtp.layers.0.ffn.gate.weight",
    "mtp_layers.0.router_biases": "mtp.layers.0.ffn.router_biases",
    "mtp_layers.0.routed_expert_down_proj.weight": "mtp.layers.0.ffn.routed_expert_down_proj.weight",
    "mtp_layers.0.routed_expert_norm.weight": "mtp.layers.0.ffn.routed_expert_norm.weight",
    "mtp_layers.0.routed_expert_up_proj.weight": "mtp.layers.0.ffn.routed_expert_up_proj.weight",
    "mtp_layers.0.shared_experts.w1.weight": "mtp.layers.0.ffn.shared_w1.weight",
    "mtp_layers.0.shared_experts.w2.weight": "mtp.layers.0.ffn.shared_w2.weight",
}

MTP_DENSE_SPECS: dict[str, tuple[str, str]] = {
    "mtp.pre_fc_norm_embedding.weight": ("blk.40.nextn.enorm.weight", "F32"),
    "mtp.pre_fc_norm_hidden.weight": ("blk.40.nextn.hnorm.weight", "F32"),
    "mtp.fc.weight": ("blk.40.nextn.eh_proj.weight", "Q8_0"),
    "mtp.norm.weight": ("blk.40.nextn.shared_head_norm.weight", "F32"),
    "mtp.layers.0.attention_norm.weight": ("blk.40.attn_norm.weight", "F32"),
    "mtp.layers.0.mixer.q_proj.weight": ("blk.40.attn_q.weight", "Q8_0"),
    "mtp.layers.0.mixer.k_proj.weight": ("blk.40.attn_k.weight", "Q8_0"),
    "mtp.layers.0.mixer.v_proj.weight": ("blk.40.attn_v.weight", "Q8_0"),
    "mtp.layers.0.mixer.o_proj.weight": ("blk.40.attn_output.weight", "Q8_0"),
    "mtp.layers.0.mixer.indexer_k_norm.weight": ("blk.40.indexer.k_norm.weight", "F32"),
    "mtp.layers.0.mixer.indexer_k_norm.bias": ("blk.40.indexer.k_norm.bias", "F32"),
    "mtp.layers.0.mixer.indexer_q_input_norm.weight": ("blk.40.indexer.q_norm.weight", "F32"),
    "mtp.layers.0.mixer.indexer_q_input_norm.bias": ("blk.40.indexer.q_norm.bias", "F32"),
    "mtp.layers.0.mixer.indexer_weights_proj.weight": ("blk.40.indexer.proj.weight", "F32"),
    "mtp.layers.0.mixer.indexer_wk.weight": ("blk.40.indexer.attn_k.weight", "Q8_0"),
    "mtp.layers.0.mixer.indexer_wq_b.weight": ("blk.40.indexer.attn_q_b.weight", "Q8_0"),
    "mtp.layers.0.ffn_norm.weight": ("blk.40.ffn_norm.weight", "F32"),
    "mtp.layers.0.ffn.shortcut_moe_pre_norm.weight": ("blk.40.ffn_pre_exp_norm.weight", "F32"),
    "mtp.layers.0.ffn.gate.weight": ("blk.40.ffn_gate_inp.weight", "F32"),
    "mtp.layers.0.ffn.routed_expert_down_proj.weight": ("blk.40.ffn_latent_down.weight", "Q8_0"),
    "mtp.layers.0.ffn.routed_expert_norm.weight": ("blk.40.ffn_routed_norm.weight", "F32"),
    "mtp.layers.0.ffn.routed_expert_up_proj.weight": ("blk.40.ffn_latent_up.weight", "Q8_0"),
    "mtp.layers.0.ffn.router_biases": ("blk.40.exp_probs_b.bias", "F32"),
    "mtp.layers.0.ffn.shared_w1.weight": ("blk.40.ffn_up_shexp.weight", "Q8_0"),
    "mtp.layers.0.ffn.shared_w2.weight": ("blk.40.ffn_down_shexp.weight", "Q8_0"),
}

DENSE_ENVELOPES = [
    (19, 50),  # IQ1_S
    (29, 56),  # IQ1_M
    (16, 66),  # IQ2_XXS
    (17, 74),  # IQ2_XS
    (22, 82),  # IQ2_S
    (18, 98),  # IQ3_XXS
    (21, 110), # IQ3_S
    (23, 136), # IQ4_XS
    (3, 160),  # Q4_1
    (6, 176),  # Q5_0
    (7, 192),  # Q5_1
    (14, 210), # Q6_K
    (8, 272),  # Q8_0
    (1, 512),  # F16
]

def pack_dense_fitq2(blob: bytes, n: int, k: int) -> tuple[int, bytes]:
    for tid, b in DENSE_ENVELOPES:
        blk = 32 if tid in (3, 6, 7, 39, 8, 1) else 256
        if k % blk == 0:
            env_bytes = (n * k * b) // 256
            if env_bytes >= len(blob):
                return tid, blob + b"\0" * (env_bytes - len(blob))
    raise ValueError(f"No GGML envelope fits FITQ2 matrix ({n}x{k}, {len(blob)} B)")


def dense_job(args):
    folder, source, prefix, native_dense = args
    sf = SF(folder / source)
    if native_dense:
        n_rows = len(sf.arr(prefix + ".svh").reshape(-1))
        flags = 1 if (prefix.endswith(("mixer.k_proj", "mixer.v_proj")) and n_rows in (9216, 4608)) else 0
        blob, cid, n, k = matrix_blob(sf, prefix, flags=flags)
        sf.close()
        typ, packed = pack_dense_fitq2(blob, n, k)
        return native_dense_key(prefix + ".weight"), [n, k], typ, packed
    def read(suffix):
        return sf.arr(prefix + "." + suffix)
    cid = int(read("fitq").item())
    su, sv, sr = (read(x).reshape(-1) for x in ("suh", "svh", "fitq_srow"))
    n,k = len(sv),len(su)
    trellis = read("trellis")
    name = native_dense_key(prefix + ".weight")
    codec = "Q8_0" if prefix == "lm_head" or k % 256 else "Q6_K"
    data = bytearray()
    gdp = prefix.endswith(("mixer.k_proj", "mixer.v_proj")) and n in (9216,4608)
    # A full LM head would require many GiB of intermediate doubles.
    chunk = n if gdp else 1024
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        codes = trellis[start:end] if cid == 8 else trellis[:,start//16:end//16]
        a = fitq2_dequant_fp64(cid, codes, su, sv[start:end], sr[start:end], end-start, k)
        data.extend(quantize_ggml(codec, reorder_updates(a) if gdp else a))
    del su, sv, sr, trellis, codes
    sf.close()
    return name, [n,k], 8 if codec == "Q8_0" else 14, data


def sf_to_f32(sf: SF, key: str) -> tuple[list[int], np.ndarray]:
    dt, shape, *_ = sf.meta(key)
    raw = sf.arr(key)
    a = (raw.astype(np.uint32) << 16).view(np.float32) if dt == "BF16" else raw.astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError(f"Non-finite values in {key}")
    return list(shape), np.ascontiguousarray(a, dtype=np.float32)


def pack_mtp_dense_tensor(sf_src: SF, src_key: str, out_name: str, target_codec: str) -> tuple[str, list[int], int, bytes]:
    shape, arr = sf_to_f32(sf_src, src_key)
    if target_codec == "Q8_0":
        return out_name, shape, 8, quantize_ggml("Q8_0", arr)
    if target_codec == "F32":
        return out_name, shape, 0, arr.astype("<f4").tobytes()
    raise ValueError(f"Unsupported MTP dense codec {target_codec}")


def verify_and_resolve_s125(
    files: dict[Path, SF],
    ckpt_dir: Path,
    wm: dict[str, str],
    s125_overlay_path: Path | None,
    skip_sha256: bool,
    apply_overlay: bool,
) -> tuple[SF | None, dict[str, str], bool]:
    overlay_sf: SF | None = None
    overlay_map: dict[str, str] = {}
    verified = False
    if s125_overlay_path is None:
        cand = ckpt_dir / "mtp-s125-bf16-overlay.safetensors"
        if cand.is_file():
            s125_overlay_path = cand
    if s125_overlay_path is not None:
        if not s125_overlay_path.is_file():
            raise FileNotFoundError(f"Missing s125 overlay: {s125_overlay_path}")
        with s125_overlay_path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if not skip_sha256 and sha != DEFAULT_S125_SHA256:
            raise ValueError(f"s125 overlay sha256 mismatch: {sha} != {DEFAULT_S125_SHA256}")
        overlay_sf = SF(s125_overlay_path)
        ov_keys = set(overlay_sf.keys())
        for src_k, hf_k in S125_TO_HF_OVERLAY.items():
            ov_k = hf_k if hf_k in ov_keys else src_k
            if ov_k not in ov_keys:
                raise KeyError(f"Missing {hf_k} / {src_k} in {s125_overlay_path}")
            overlay_map[hf_k] = ov_k
            if not apply_overlay:
                if hf_k not in wm:
                    raise KeyError(f"Missing {hf_k} in checkpoint; pass --apply-s125-overlay")
                ckpt_sf = files[ckpt_dir / wm[hf_k]]
                dt_a, sh_a, *_ = ckpt_sf.meta(hf_k)
                dt_b, sh_b, *_ = overlay_sf.meta(ov_k)
                if dt_a != dt_b or sh_a != sh_b or ckpt_sf.raw(hf_k) != overlay_sf.raw(ov_k):
                    raise ValueError(f"s125 mismatch on {hf_k} ({dt_a}/{sh_a} vs {dt_b}/{sh_b})")
        verified = True
    return overlay_sf, overlay_map, verified


def pack_group(group):
    n,k = next(iter({(x[2], x[3]) for x in group.values()}))
    count = max(group)+1
    offsets = [PAGE]
    for e in range(count):
        size = len(group[e][0]) if e in group else PAGE
        offsets.append(offsets[-1] + align(size, PAGE))
    # GGML sizes each tensor from the logical shape and the block type.
    # Choose the smallest compatible buffer. Only the FTQG dispatch reads it.
    blocks = [(19,50), (29,56), (16,66), (17,74), (22,82), (10,84), (18,98),
              (21,110), (11,110), (39,136), (14,210), (8,272), (1,512)]
    typ,size = next((t, n*k*count*b//256) for t,b in blocks
                    if k % (256 if t not in (39,8,1) else 32) == 0 and n*k*count*b//256 >= offsets[-1])
    packed = bytearray(size)
    struct.pack_into("<4sII", packed, 0, b"FTQG", 1, count)
    struct.pack_into(f"<{count+1}I", packed, 12, *offsets)
    for eid,(blob,*_) in group.items():
        off=offsets[eid]
        packed[off:off+len(blob)]=blob
    return [count,n,k], typ, packed


def u8(s: bytes): return struct.pack('<Q',len(s))+s
def gguf_str(s): return u8(s.encode())
def kv(key,typ,val):
    out=gguf_str(key)+struct.pack('<I',typ)
    if typ==8: return out+gguf_str(val)
    if typ==4: return out+struct.pack('<I',val)
    if typ==5: return out+struct.pack('<i',val)
    if typ==6: return out+struct.pack('<Q',val)
    if typ==7: return out+struct.pack('<q',val)
    if typ==0: return out+struct.pack('<B',val)
    if typ==10: return out+struct.pack('<f',val)
    raise ValueError(typ)

def kv_int_arr(key: str, et: int, vals: list[int]) -> bytes:
    fmt = "<i" if et == 5 else "<I"
    return gguf_str(key) + struct.pack("<IIQ", 9, et, len(vals)) + struct.pack(f"<{len(vals)}{fmt[1]}", *vals)


def gguf_template_meta(path: Path, *, include_mtp: bool = False) -> tuple[bytes, int, dict[str, list[int]]]:
    """Copy the complete native metadata block, optionally bumping block_count 40->41 for embedded MTP."""
    fp=path.open('rb'); mm=mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ)
    if mm[:4] != MAGIC: raise ValueError(f'{path}: not GGUF')
    nkv=struct.unpack_from('<Q',mm,16)[0]; pos=24
    def skip(t):
        nonlocal pos
        sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        if t in sizes: pos += sizes[t]
        elif t==8:
            n=struct.unpack_from('<Q',mm,pos)[0]; pos += 8+n
        elif t==9:
            et=struct.unpack_from('<I',mm,pos)[0]; pos += 4; n=struct.unpack_from('<Q',mm,pos)[0]; pos += 8
            for _ in range(n): skip(et)
        else: raise ValueError(f'unsupported GGUF metadata type {t}')
    fields = []
    append_arrs = {"nemochonk.feed_forward_length": 0, "nemochonk.attention.head_count_kv": 1, "nemochonk.expert_feed_forward_length": 4096}
    for _ in range(nkv):
        start = pos
        n=struct.unpack_from('<Q',mm,pos)[0]
        key=bytes(mm[pos+8:pos+8+n]).decode()
        pos += 8+n
        val_start = pos
        t=struct.unpack_from('<I',mm,pos)[0]; pos += 4; skip(t)
        if key == "nemochonk.nextn_predict_layers" and include_mtp:
            continue
        if key.startswith(("nemochonk.", "tokenizer.")) or key == "general.architecture":
            if include_mtp and key == "nemochonk.block_count" and t in (4, 5):
                fmt = "<i" if t == 5 else "<I"
                cur = struct.unpack_from(fmt, mm, val_start + 4)[0]
                if cur != 40:
                    raise ValueError(f"Expected template block_count=40, got {cur}")
                fields.append(kv(key, t, 41))
            elif include_mtp and key in append_arrs and t == 9:
                et, cnt = struct.unpack_from('<IQ', mm, val_start + 4)
                if et not in (4, 5) or cnt != 40:
                    raise ValueError(f"Expected int32/uint32[40] for {key}, got et={et} len={cnt}")
                elem = "i" if et == 5 else "I"
                arr = list(struct.unpack_from(f'<{cnt}{elem}', mm, val_start + 16))
                arr.append(append_arrs[key])
                fields.append(kv_int_arr(key, et, arr))
            else:
                fields.append(bytes(mm[start:pos]))
    layout = {}
    for _ in range(struct.unpack_from('<Q',mm,8)[0]):
        n=struct.unpack_from('<Q',mm,pos)[0]
        name=bytes(mm[pos+8:pos+8+n]).decode(); pos+=8+n
        nd=struct.unpack_from('<I',mm,pos)[0];pos+=4
        layout[name]=list(reversed(struct.unpack_from(f'<{nd}Q',mm,pos)))
        pos+=8*nd+12
    mm.close();fp.close()
    return b"".join(fields),len(fields),layout

def write_gguf(out: Path, meta: dict[str,tuple[int,Any]], tensors: list[tuple[str,list[int],int,bytes]], template_meta: tuple[bytes,int] | None = None):
    # GGUF v3; tensor type 24 is GGML_TYPE_I8, 30 is BF16, 0 is F32.
    with out.open('wb') as f:
        nkv=len(meta) + (template_meta[1] if template_meta else 0)
        f.write(MAGIC+struct.pack('<IQQ',3,len(tensors),nkv))
        for k,(t,v) in meta.items(): f.write(kv(k,t,v))
        if template_meta: f.write(template_meta[0])
        desc=[]; pos=0
        for name,shape,typ,data in tensors:
            pos=align(pos,ALIGN); desc.append((name,shape,typ,pos,len(data))); pos+=len(data)
        for name,shape,typ,off,size in desc:
            f.write(gguf_str(name)+struct.pack('<I',len(shape)))
            for d in reversed(shape): f.write(struct.pack('<Q',int(d)))
            f.write(struct.pack('<IQ',typ,off))
        data_start=align(f.tell(),PAGE); f.write(b'\0'*(data_start-f.tell()))
        for name,shape,typ,data in tensors:
            f.write(b'\0'*(align(f.tell()-data_start,ALIGN)-(f.tell()-data_start))); f.write(data)

def main():
    ap=argparse.ArgumentParser(description='Pack FITQ2 checkpoint as Snapdragon GGUF')
    ap.add_argument('--ckpt-dir',required=True,type=Path); ap.add_argument('--out-dir',required=True,type=Path)
    ap.add_argument('--name',default='nemochonk-nano-fitq2-1.90bpw-snap.gguf')
    ap.add_argument('--allow-sparse-experts',action='store_true',help='permit incomplete fixture expert ids; never use for a release pack')
    ap.add_argument('--template-gguf',type=Path,help='native NemoChonk GGUF whose metadata/tokenizer block is copied verbatim')
    ap.add_argument('--workers', type=int, default=min(24,os.cpu_count() or 1))
    ap.add_argument('--native-dense', dest='native_dense', action='store_true', default=True)
    ap.add_argument('--legacy-q6k-dense', dest='native_dense', action='store_false')
    ap.add_argument('--include-mtp', dest='include_mtp', action='store_true', default=True)
    ap.add_argument('--no-mtp', dest='include_mtp', action='store_false')
    ap.add_argument('--s125-overlay', type=Path, default=None)
    ap.add_argument('--apply-s125-overlay', action='store_true')
    ap.add_argument('--skip-s125-sha256', action='store_true')
    args=ap.parse_args()
    if not args.allow_sparse_experts and not args.template_gguf:
        ap.error("A native NemoChonk GGUF header is required for the release pack")
    cfg_path=args.ckpt_dir/'config.json'
    cfg=json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg=cfg.get('text_config',cfg)
    idx=args.ckpt_dir/'model.safetensors.index.json'; wm=json.loads(idx.read_text())['weight_map'] if idx.exists() else {}
    if not wm:
        p=args.ckpt_dir/'model.safetensors'; sf=SF(p); wm={k:p.name for k in sf.keys()}; sf.close()
    files={args.ckpt_dir/v:SF(args.ckpt_dir/v) for v in sorted(set(wm.values()))}
    get=lambda k: files[args.ckpt_dir/wm[k]]
    text = {key for key in wm if key.startswith(("model.language_model.", "model.layers.", "lm_head."))}
    prefixes = sorted(k[:-5] for k in text if k.endswith(".fitq"))
    if not prefixes:
        raise ValueError("No text FITQ tensors")
    fitq_keys = {p+"."+x for p in prefixes for x in ("fitq","trellis","suh","svh","fitq_srow")}
    groups, dense, hist, tensors = {}, [], {}, []
    for p in prefixes:
        resolved = native_expert_key(p)
        if resolved:
            layer,role,eid = resolved
            groups.setdefault((layer,role),{})[eid] = p
        else:
            dense.append((args.ckpt_dir,wm[p+".fitq"],p,args.native_dense))
        cid = str(get(p+".fitq").arr(p+".fitq").item())
        hist[cid] = hist.get(cid,0)+1
    if not args.allow_sparse_experts and (len(groups) != 56 or len({l for l,_ in groups}) != 28):
        raise ValueError("Expected 28 MoE layers with up and down projections")
    for (layer,role),stems in sorted(groups.items()):
        if not args.allow_sparse_experts and set(stems) != set(range(512)):
            raise ValueError(f"Layer {layer} {role}: incomplete expert coverage")
        group = {e:matrix_blob(get(p+".fitq"),p) for e,p in stems.items()}
        if len({(x[2],x[3]) for x in group.values()}) != 1:
            raise ValueError("Inconsistent matrix dimensions")
        tensors.append((f"blk.{layer}.ffn_{role}_exps.weight", *pack_group(group)))
        del group
    if dense:
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            tensors.extend(pool.imap(dense_job, dense))
    for k in sorted(text - fitq_keys):
        tensors.append(dense_plain(get(k),k,cfg))

    include_mtp = bool(args.include_mtp and ("mtp.fc.weight" in wm or args.apply_s125_overlay))
    mtp_s125_verified = False
    overlay_sf = None
    if include_mtp:
        overlay_sf, overlay_map, mtp_s125_verified = verify_and_resolve_s125(
            files, args.ckpt_dir, wm, args.s125_overlay, args.skip_s125_sha256, args.apply_s125_overlay
        )
        mtp_exp_groups: dict[str, dict[int, str]] = {"up": {}, "down": {}}
        for role, proj in (("up", "w1"), ("down", "w2")):
            pat = re.compile(rf"^mtp\.layers\.0\.ffn\.experts\.(\d+)\.{proj}\.fitq$")
            for k in wm:
                m = pat.match(k)
                if m:
                    eid = int(m.group(1))
                    pref = k[:-5]
                    mtp_exp_groups[role][eid] = pref
                    cid = str(get(k).arr(k).item())
                    hist[cid] = hist.get(cid, 0) + 1
            if set(mtp_exp_groups[role]) != set(range(512)):
                raise ValueError(f"MTP blk.40 {role}: incomplete experts ({len(mtp_exp_groups[role])})")
            grp = {e: matrix_blob(get(p + ".fitq"), p) for e, p in mtp_exp_groups[role].items()}
            if len({(x[2], x[3]) for x in grp.values()}) != 1:
                raise ValueError(f"MTP blk.40 {role}: inconsistent expert matrix dims")
            tensors.append((f"blk.40.ffn_{role}_exps.weight", *pack_group(grp)))
            del grp
        for hf_k, (gguf_name, target_codec) in sorted(MTP_DENSE_SPECS.items()):
            if args.apply_s125_overlay and hf_k in overlay_map and overlay_sf is not None:
                src_sf, src_k = overlay_sf, overlay_map[hf_k]
            else:
                if hf_k not in wm:
                    raise KeyError(f"Missing MTP tensor {hf_k}")
                src_sf, src_k = get(hf_k), hf_k
            tensors.append(pack_mtp_dense_tensor(src_sf, src_k, gguf_name, target_codec))

    meta = {"general.alignment":(4,PAGE),"general.name":(8,args.name),"snap.fitq2.version":(4,2),
            "snap.fitq2.swizzle":(8,"oryon_nt_kt_v1"),"snap.fitq2.group_offsets":(4,1),
            "snap.fitq2.dense_native":(4,1 if args.native_dense else 0),
            "snap.fitq2.mtp_s125":(4,1 if include_mtp else 0),
            "snap.fitq2.code_histogram":(8,json.dumps(hist,separators=(",",":")))}
    if include_mtp:
        meta["nemochonk.nextn_predict_layers"] = (4, 1)
    if not args.template_gguf:
        meta["general.architecture"] = (8,"nemochonk")
    args.out_dir.mkdir(parents=True,exist_ok=True); out=args.out_dir/args.name
    template_meta=gguf_template_meta(args.template_gguf, include_mtp=include_mtp) if args.template_gguf else None
    got={name:shape for name,shape,_,_ in tensors}
    if len(got)!=len(tensors): raise ValueError("Duplicate GGUF tensor name")
    if template_meta:
        expect=template_meta[2]
        bad = [name for name,shape in got.items() if name in expect and expect[name]!=shape]
        extra_non_mtp = [name for name in got if name not in expect and not name.startswith("blk.40.")]
        missing = expect.keys()-got.keys()
        if bad or extra_non_mtp or (missing and not args.allow_sparse_experts):
            raise ValueError(f"GGUF geometry mismatch: bad={bad[:5]} extra={extra_non_mtp[:5]} missing={sorted(missing)[:5]}")
    write_gguf(out,meta,tensors,template_meta)
    if overlay_sf is not None:
        overlay_sf.close()
    with out.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
    (args.out_dir/'SHA256SUMS').write_text(f'{sha}  {out.name}\n')
    (args.out_dir/'snap_fitq2_manifest.json').write_text(json.dumps({
        'format':'GGUF','ip609_fitq2':True,'native_dense':bool(args.native_dense),
        'include_mtp':include_mtp,'mtp_s125_verified':mtp_s125_verified,
        'file':out.name,'sha256':sha,'fitq_tensors':len(prefixes) + (1024 if include_mtp else 0),
        'code_histogram':hist},indent=2)+'\n')
    for s in files.values(): s.close()
    print(json.dumps({'path':str(out),'bytes':out.stat().st_size,'native_dense':bool(args.native_dense),
                      'include_mtp':include_mtp,'mtp_s125_verified':mtp_s125_verified,
                      'fitq_tensors':len(prefixes) + (1024 if include_mtp else 0),'code_histogram':hist},indent=2))
if __name__=='__main__': main()
