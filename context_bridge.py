"""Context Bridge 0.1. Python 3.9+, standard library. Run on Studio.
python3 context_bridge.py --local
python3 context_bridge.py --mini
Synthetic KV block transport only. No model, no disk writes on the Mini.
The SSH child runs a private in-memory worker until stdin closes.
"""
import argparse, json, random, shlex, statistics, struct, subprocess, sys, time
from pathlib import Path

WORKER = """
import sys, struct
r,w=sys.stdin.buffer,sys.stdout.buffer
def read(n):
    b=r.read(n)
    if len(b)!=n: raise EOFError
    return b
def reply(b):
    w.write(b)
    w.flush()
size,count=struct.unpack('!II',read(8))
if size not in (2048,4096,8192) or not 512<=count<=512*1024*1024//size:
    raise ValueError('invalid cache capacity')
import os
cache=bytearray(size*count)
for start in range(0,len(cache),1048576): cache[start:start+1048576]=os.urandom(1048576)
view=memoryview(cache)
reply(b'OK')
while True:
    header=r.read(5)
    if not header: break
    op,n=struct.unpack('!cI',header)
    if op==b'P' and n<count:
        view[n*size:(n+1)*size]=read(size)
        reply(b'OK')
    elif op==b'G' and 1<=n<=512:
        ids=struct.unpack('!%dI'%n,read(n*4))
        if max(ids)>=count: raise ValueError('bad block')
        reply(b''.join(view[i*size:(i+1)*size] for i in ids))
    elif op==b'E' and n==0: reply(b'OK')
    else: raise ValueError('invalid request')
"""

def run(a):
    if a.mini:
        cmd=['ssh','-T','-b','10.10.10.1','-o','ConnectTimeout=8',
             '-o','Compression=no','-o','ServerAliveInterval=10',
             'ronaldjoubert@10.10.10.2','python3 -u -c '+shlex.quote(WORKER)]
    else:
        cmd=[sys.executable,'-u','-c',WORKER]
    size=4*2*2*256*a.bits//8  # four tokens, K and V, two heads, 256 values
    count=a.mib*1024*1024//size
    rng=random.Random(42)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        def request(payload,length=2):
            proc.stdin.write(payload)
            proc.stdin.flush()
            data=proc.stdout.read(length)
            if len(data)!=length or (length==2 and data!=b'OK'):
                raise RuntimeError('Worker stopped or invalid response. Check SSH and remote python3.')
            return data
        request(struct.pack('!II',size,count))
        def put(i,data):
            request(struct.pack('!cI',b'P',i)+data)
        def get(ids):
            return request(struct.pack('!cI%dI'%len(ids),b'G',len(ids),*ids),len(ids)*size)
        # Worker fills all slots with random data. Exercise PUT and overwrite
        # on a deterministic subset before timing random reads.
        indices=rng.sample(range(count),32)
        samples={i:rng.randbytes(size) for i in indices}
        for i,data in samples.items(): put(i,data)
        samples[indices[0]]=rng.randbytes(size)
        put(indices[0],samples[indices[0]])
        check=indices[::-1]+indices[:2]
        if get(check)!=b''.join(samples[i] for i in check):
            raise RuntimeError('Cache readback failed')
        if a.attention:
            import numpy as np
            # Single decode step. Inputs stand in for already projected, rotated Q/K.
            def attention(query,blocks):
                kv=np.frombuffer(blocks,dtype='<f2').reshape(-1,4,2,2,256).astype('f')
                k,v=[kv[:,:,i].reshape(-1,2,256) for i in range(2)]
                scores=np.einsum('hgd,thd->hgt',query,k)/16
                weights=np.exp(scores-scores.max(axis=-1,keepdims=True))
                weights/=weights.sum(axis=-1,keepdims=True)
                return np.einsum('hgt,thd->hgd',weights,v)
            gen=np.random.default_rng(3)
            def block():
                return gen.normal(size=(4,2,2,256)).astype('<f2').tobytes()
            for layer in range(10):
                q=gen.normal(size=(2,8,256)).astype('f')
                old=[block() for _ in indices]
                for i,data in zip(indices,old): put(i,data)
                recent=block()
                ref=attention(q,b''.join(old)+recent)
                out=attention(q,get(indices)+recent)
                np.testing.assert_array_equal(ref,out)
            print('Studio CPU attention matches local reference for 10 synthetic layers',file=sys.stderr)
        results=[]
        for n in [0,1,32,128,512]:
            calls=[rng.sample(range(count),n) for _ in range(10)]
            def cycle():
                start=time.perf_counter()
                for ids in calls:
                    if n: get(ids)
                    else: request(struct.pack('!cI',b'E',0))
                return (time.perf_counter()-start)*1000
            cycle()
            times=sorted(cycle() for _ in range(a.steps))
            row=dict(remote_groups_per_layer=n,bytes_per_ten_reads=10*n*size,
                     median_ms=round(statistics.median(times),3),
                     p95_ms=round(times[(95*len(times)-1)//100],3))
            results.append(row)
            print(row,file=sys.stderr,flush=True)
        proc.stdin.close()
        if proc.wait(timeout=15): raise RuntimeError('worker exit failure')
    print(json.dumps(dict(mode='ssh' if a.mini else 'local',cache_mib=a.mib,
          bits=a.bits,steps=a.steps,attention_checked=a.attention,readback='passed',results=results),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    for name in ['local','mini']: group.add_argument('--'+name,action='store_true')
    p.add_argument('--mib',type=int,default=64,choices=[16,64,128,256,512])
    p.add_argument('--bits',type=int,default=16,choices=[4,8,16],
                   help='Simulated payload width only, no quantization metadata')
    p.add_argument('--attention',action='store_true',help='NumPy CPU grouped attention parity test on Studio, 16-bit only')
    p.add_argument('--steps',type=int,default=20)
    a=p.parse_args()
    if not 1<=a.steps<=500: p.error('steps must be 1 to 500')
    if a.attention and a.bits!=16: p.error('--attention requires 16 bits')
    run(a)
