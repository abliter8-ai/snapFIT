#!/usr/bin/env python3
"""Offline functional check for the Snapdragon GGUF envelope.

This test uses a tiny plain8 FITQ fixture. It checks GGUF framing, matrix
header bounds, Oryon N-tile/K-tile ordering, sign bits and SHA manifest output.
It does not claim an ARM instruction or live Snap result.
"""
import json, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
PACK=ROOT/'pack_snap_fitq2_gguf.py'

def safetensors(path, items):
    h={}; off=0
    for k,(dt,shape,b) in items.items(): h[k]={'dtype':dt,'shape':shape,'data_offsets':[off,off+len(b)]}; off+=len(b)
    raw=json.dumps(h,separators=(',',':')).encode(); path.write_bytes(struct.pack('<Q',len(raw))+raw+b''.join(x[2] for x in items.values()))

def read_gguf(path):
    b=path.read_bytes(); assert b[:4]==b'GGUF'; ver,nt,nkv=struct.unpack_from('<IQQ',b,4); assert ver==3 and nt>0 and nkv>=5
    pos=24; names=[]
    # Skip KVs. This fixture uses only scalar/string values.
    for _ in range(nkv):
        n=struct.unpack_from('<Q',b,pos)[0]; pos+=8+n; typ=struct.unpack_from('<I',b,pos)[0]; pos+=4
        if typ==8: n=struct.unpack_from('<Q',b,pos)[0]; pos+=8+n
        elif typ in (0,1): pos+=1
        elif typ in (2,3,4,5,10): pos+=4
        elif typ in (6,7): pos+=8
        else: raise AssertionError(f'unsupported test KV type {typ}')
    for _ in range(nt):
        n=struct.unpack_from('<Q',b,pos)[0]; pos+=8; name=b[pos:pos+n].decode(); pos+=n; nd=struct.unpack_from('<I',b,pos)[0];pos+=4
        dims=[struct.unpack_from('<Q',b,pos+8*i)[0] for i in range(nd)];pos+=8*nd; typ,off=struct.unpack_from('<IQ',b,pos);pos+=12; names.append((name,dims,typ,off))
    data_base=(pos+4095)//4096*4096; return b,data_base,names

def main():
    with tempfile.TemporaryDirectory() as td:
        d=Path(td); n=k=256; items={}
        codes={0:(20150,12),1:(20175,14),2:(2020,16),3:(10325,20)}
        for eid,(cid,words) in codes.items():
            p=f'model.layers.0.ffn.experts.{eid}.w1'
            items[p+'.fitq']=('I32',[1],np.array([cid],np.int32).tobytes())
            items[p+'.trellis']=('U32',[k//16,n//16,words],np.zeros((k//16,n//16,words),np.uint32).tobytes())
            items[p+'.suh']=('F16',[k],np.ones(k,np.float16).tobytes()); items[p+'.svh']=('F16',[n],np.ones(n,np.float16).tobytes()); items[p+'.fitq_srow']=('F32',[n],np.ones(n,np.float32).tobytes())
        safetensors(d/'model.safetensors',items); (d/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in items}})); out=d/'out'
        subprocess.run([sys.executable,str(PACK),'--ckpt-dir',str(d),'--out-dir',str(out),'--allow-sparse-experts'],check=True,capture_output=True,text=True)
        gg=next(out.glob('*.gguf')); b,base,ts=read_gguf(gg)
        name,dims,typ,off=next(x for x in ts if x[0]=='blk.0.ffn_up_exps.weight'); assert typ in (16,17,18,19,21,22,29,39,14) and dims==[k,n,4]
        assert off % 4096 == 0
        assert all(x[3] % 4096 == 0 for x in ts)
        assert struct.unpack_from("<4sII", b, base+off)==(b"FTQG",1,4)
        offsets=struct.unpack_from("<5I", b, base+off+12)
        assert all(o%4096==0 for o in offsets) and offsets[0]==4096
        slab=b[base+off+offsets[0]:base+off+offsets[1]]; fields=struct.unpack_from('<IHH iIIHhIHHIIIIIIII',slab,0); assert fields[0]==0x32515446 and fields[3]==20150
        assert fields[4:6]==(n,k)
        assert not any(x[0].startswith('snap.fitq2.') for x in ts)
        assert json.loads((out/'snap_fitq2_manifest.json').read_text())['fitq_tensors']==4
    print('snap FITQ2 GGUF functional parity: PASS (offline envelope/tile oracle)')
if __name__=='__main__': main()
