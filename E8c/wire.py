"""Fixed length byte protocol. One contiguous payload per graph, network byte order."""
import hashlib
import json
import struct
from pathlib import Path
import numpy as np

HEADER=struct.Struct('>2sBBBBH')
MAGIC=b'GS'
VERSION=1

def check(value,message):
    if not value:
        raise ValueError(message)

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def public(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode('ascii')

def header(n,w,bits):
    check(1<=n<=255 and 1<=w<=255 and (0<=bits<=16 or bits==64),'bad packet dimensions')
    size=(n*w*bits+7)//8
    check(size<65536,'payload too large')
    return HEADER.pack(MAGIC,VERSION,n,w,bits,size)

def send(values,bits):
    """The only private arguments are numeric values. There is no query parameter."""
    a=np.asarray(values)
    check(a.ndim==3 and len(a)>0,'expected a batch of local values')
    batch,n,w=a.shape
    h=header(n,w,bits)
    if bits==64:
        check(a.dtype.kind=='f' and np.isfinite(a).all(),'expected finite floats')
        payload=np.ascontiguousarray(a,dtype='>f8').view(np.uint8).reshape(batch,-1)
    else:
        check(a.dtype.kind in 'iub' and a.min()>=0 and a.max()<2**bits,'symbol overflow')
        if bits:
            words=a.astype(np.uint16,copy=False)
            binary=(words[...,None] >> np.arange(bits-1,-1,-1,dtype=np.uint16)) & 1
            payload=np.packbits(binary.reshape(batch,-1).astype(np.uint8),axis=1,bitorder='big')
        else:
            payload=np.empty((batch,0),dtype=np.uint8)
    hrows=np.broadcast_to(np.frombuffer(h,dtype=np.uint8),(batch,HEADER.size))
    return np.concatenate((hrows,payload),axis=1).tobytes('C')

def receive(blob,n,w,bits):
    """Read only actual packet bytes and a public shape. Validate every header and pad."""
    h=header(n,w,bits)
    size=HEADER.size+(n*w*bits+7)//8
    check(isinstance(blob,bytes) and len(blob)>0 and len(blob)%size==0,'truncated byte stream')
    frames=np.frombuffer(blob,dtype=np.uint8).reshape(-1,size)
    check((frames[:,:HEADER.size]==np.frombuffer(h,dtype=np.uint8)).all(),'header mismatch')
    raw=frames[:,HEADER.size:].copy()
    if bits==64:
        values=raw.view('>f8').astype(np.float64).reshape(len(frames),n,w)
        check(np.isfinite(values).all(),'nonfinite float')
        return values
    if bits==0:
        return np.zeros((len(frames),n,w),dtype=np.uint16)
    raw=np.unpackbits(raw,axis=1,bitorder='big')
    check(not raw[:,n*w*bits:].any(),'non-zero padding')
    bits4=raw[:,:n*w*bits].reshape(len(frames),n,w,bits)
    weights=1 << np.arange(bits-1,-1,-1,dtype=np.uint16)
    return (bits4*weights).sum(-1,dtype=np.uint16)

def cost(blob,batch,n,width,bits,setup):
    length=n*width*bits
    frame=HEADER.size+(length+7)//8
    check(len(blob)==batch*frame,'bad serialized length')
    check(isinstance(setup,bytes),'need actual public setup bytes')
    return dict(blocks=n,components=width,bits_per_component=bits,bits_per_block=bits*width,
                valid_bits_per_graph=length,pad_bits_per_graph=(-length)%8,
                header_bytes=HEADER.size,bytes_per_graph=frame,graphs=batch,
                wire_bytes=len(blob),setup_bytes=len(setup),total_bytes=len(blob)+len(setup),
                packet_sha256=digest(blob),setup_sha256=digest(setup))

def save_profile(folder,profile):
    blob=public(profile)
    key=digest(blob)
    p=Path(folder)/'profiles'/(key+'.json')
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with p.open('xb') as f:f.write(blob)
    data=p.read_bytes()
    check(data==blob,'public protocol changed')
    return data

def sample(blob,row,info):
    i=info['bytes_per_graph']
    n,w,b=[info[k] for k in ('blocks','components','bits_per_component')]
    check(0<=row<info['graphs'],'sample index out of bounds')
    piece=blob[i*row:i*(row+1)]
    return dict(row=row,frame_hex=piece.hex(),blocks=receive(piece,n,w,b)[0].tolist(),
                block_bit_offsets=[j*w*b for j in range(n)])
