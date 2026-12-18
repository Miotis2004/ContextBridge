"""ContextBridge E002. Python 3.9+. Synthetic data only.
python e002.py --local
python e002.py --mini > e002.json
Uses one SSH session to launch both benchmarks. Direct TCP is unencrypted.
--tcp-first reverses order. No remote installation or persistent listener.
"""
import argparse, json, random, shlex, statistics, struct, subprocess, sys, time
import socket, hashlib

WORKER = """
import socket, secrets, sys, struct, os, hmac
inp,out=sys.stdin.buffer,sys.stdout.buffer
host,peer,order=inp.readline().decode().split()
def bench(r,w):
    def read(n):
        b=r.read(n)
        if len(b)!=n: raise EOFError
        return b
    def reply(b):
        w.write(b)
        w.flush()
    while True:
        op,n=struct.unpack('!cI',read(5))
        if op==b'X':
            reply(b'OK')
            return
        if op==b'P' and n<count:
            view[n*size:(n+1)*size]=read(size)
            reply(b'OK')
        elif op==b'G' and 1<=n<=512:
            ids=struct.unpack('!%dI'%n,read(n*4))
            if max(ids)>=count: raise ValueError('bad block')
            reply(b''.join(view[i*size:(i+1)*size] for i in ids))
        elif op==b'E' and n==0: reply(b'OK')
        else: raise ValueError('invalid request')
for _ in range(4):
    size,count=struct.unpack('!II',inp.read(8))
    if size not in (2048,4096,8192) or not 512<=count<=512*1024*1024//size:
        raise ValueError('invalid cache capacity')
    cache=bytearray(size*count)
    for start in range(0,len(cache),1048576):
        cache[start:start+1048576]=os.urandom(1048576)
    view=memoryview(cache)
    out.write(b'OK')
    out.flush()
    for mode in order:
        if mode=='S':
            bench(inp,out)
            continue
        with socket.socket() as server:
            server.bind((host,0))
            server.listen(1)
            server.settimeout(30)
            key=secrets.token_bytes(32)
            out.write(struct.pack('!H',server.getsockname()[1])+key)
            out.flush()
            conn,addr=server.accept()
        with conn:
            conn.settimeout(30)
            conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            with conn.makefile('rb') as r,conn.makefile('wb') as w:
                if addr[0]!=peer or not hmac.compare_digest(r.read(32),key):
                    raise PermissionError('unexpected client')
                bench(r,w)
    del view,cache
"""

def measure(r,w,size,count,steps):
    rng=random.Random(42)
    def send(data,length=2):
        w.write(data)
        w.flush()
        result=r.read(length)
        if len(result)!=length or (length==2 and result!=b'OK'):
            raise IOError('incomplete or invalid response')
        return result
    def get(ids):
        if not ids:
            return send(struct.pack('!cI',b'E',0))
        return send(struct.pack('!cI%dI'%len(ids),b'G',len(ids),*ids),len(ids)*size)
    ids=[0,count-1]+rng.sample(range(1,count-1),30)
    expected={}
    for i in ids+[0]:
        expected[i]=rng.randbytes(size)
        send(struct.pack('!cI',b'P',i)+expected[i])
    check=ids[::-1]*16
    if get(check)!=b''.join(expected[i] for i in check):
        raise ValueError('overwrite/order/duplicate readback failed')
    rows=[]
    for n in (0,1,32,128,512):
        calls=[rng.sample(range(count),n) for _ in range(10)]
        digest=hashlib.sha256()
        for ids in calls:
            digest.update(get(ids))
        def cycle():
            start=time.perf_counter_ns()
            for ids in calls:
                get(ids)
            return (time.perf_counter_ns()-start)/1e6
        cycle()
        times=sorted(cycle() for _ in range(steps))
        med=statistics.median(times)
        rows.append(dict(groups=n,bytes_per_ten_reads=n*size*10,
                         median_ms=round(med,4),p95_ms=round(times[(95*steps-1)//100],4),
                         GB_s=round(n*size*10/med/1e6,3),digest=digest.hexdigest()))
    send(struct.pack('!cI',b'X',0))
    return rows

def run(a):
    host,peer=('10.10.10.2','10.10.10.1') if a.mini else ('127.0.0.1',)*2
    order='TS' if a.tcp_first else 'ST'
    cmd=['ssh','-T','-b',peer,'-o','Compression=no','-o','ConnectTimeout=10',
         '-o','ServerAliveInterval=10','ronaldjoubert@'+host,
         'python3 -u -c '+shlex.quote(WORKER)] if a.mini else [sys.executable,'-u','-c',WORKER]
    baseline='ssh' if a.mini else 'pipe'
    report=dict(host=host,client=peer,steps=a.steps,order=order,baseline=baseline,cases=[])
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        r,w=p.stdout,p.stdin
        w.write(f'{host} {peer} {order}\n'.encode())
        for bits,mib in [(16,64),(8,64),(4,64),(16,512)]:
            size=512*bits
            count=mib*1048576//size
            w.write(struct.pack('!II',size,count))
            w.flush()
            if r.read(2)!=b'OK': raise IOError('worker startup failed')
            case=dict(bits=bits,mib=mib)
            for mode in order:
                print(f'{bits} bits {mib} MiB {baseline if mode=="S" else "tcp"}',file=sys.stderr)
                if mode=='S':
                    case[baseline]=measure(r,w,size,count,a.steps)
                else:
                    port=struct.unpack('!H',r.read(2))[0]
                    key=r.read(32)
                    with socket.create_connection((host,port),30,(peer,0)) as s:
                        s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                        s.sendall(key)
                        with s.makefile('rb') as ri,s.makefile('wb') as wo:
                            case['tcp']=measure(ri,wo,size,count,a.steps)
            for x,y in zip(case[baseline],case['tcp']):
                if x.pop('digest')!=y.pop('digest'): raise ValueError('transport mismatch')
                print(f"{x['groups']:3d} groups: {x['median_ms']} -> {y['median_ms']} ms, TCP p95 {y['p95_ms']} ms",file=sys.stderr)
            case['readback_and_cross_transport_match']=True
            report['cases'].append(case)
        w.close()
        if p.wait(timeout=15): raise RuntimeError('worker exit failure')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    for mode in ['local','mini']: group.add_argument('--'+mode,action='store_true')
    parser.add_argument('--tcp-first',action='store_true')
    parser.add_argument('--steps',type=int,default=100)
    args=parser.parse_args()
    if not 1<=args.steps<=500: parser.error('steps must be 1 to 500')
    run(args)
