from pathlib import Path
import os,json,random,struct,math,subprocess,tempfile,sys
out=Path(__file__).resolve().parents[1]/'build'/'exact-block-checks';out.mkdir(parents=True,exist_ok=True);exe=Path(sys.argv[1]).resolve()
def f32(v):return struct.unpack('<f',struct.pack('<f',v))[0]
cases=0
for dim in (2,12,32,128,256):
 for kind in ('cluster','constant','outlier'):
  rng=random.Random(4451+dim)
  rows={i-512:[f32((i%8)*3+rng.uniform(-.001,.001)) for _ in range(dim)] for i in range(1024)}
  if kind=='constant':rows={i:[f32(-0.0 if d%2 else 1)]*dim for d,i in enumerate(rows)}
  if kind=='outlier':rows[0]=[f32(1e20)]*dim
  rows[-2**63]=list(rows[-512]);rows[2**63-1]=list(rows[511])
  with tempfile.TemporaryDirectory(prefix='box-oracle-',dir=out) as data:
   p=subprocess.Popen([str(exe),'--data-dir',data],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env={**os.environ,'MVD_SYNC':'off'})
   assert json.loads(p.stdout.readline())=={'type':'ready'}
   ident=0
   def sql(s):
    global ident
    ident+=1;p.stdin.write(json.dumps({'id':ident,'op':'execute','sql':s})+'\n');p.stdin.flush();r=json.loads(p.stdout.readline());assert r.get('ok'),r;return r
   sql(f'CREATE TABLE t(id BIGINT PRIMARY KEY,g BIGINT,e VECTOR({dim}));')
   items=list(rows.items())
   for start in range(0,len(items),100):
    sql('INSERT INTO t VALUES '+','.join(f'({i},{i%2},{json.dumps(v)})' for i,v in items[start:start+100])+';')
   sql('CREATE VECTOR INDEX ix ON t(e);')
   for stage in range(2):
    for qi in range(10):
     q=[f32(rng.uniform(-2,24)) for _ in range(dim)] if qi else list(next(iter(rows.values())))
     k=(1,7,10,63,64,65,130)[qi%7]
     def dist(v):
      total=0.
      for a,b in zip(v,q):
       delta=a-b;total+=delta*delta
      return math.sqrt(total)
     for group in (None,qi%2):
      expected=sorted((dist(v),i) for i,v in rows.items() if group is None or i%2==group)[:k]
      where='' if group is None else f' WHERE g={group}'
      query=f'SELECT id,L2_DISTANCE(e,{json.dumps(q)}) AS d FROM t{where} ORDER BY d LIMIT {k};'
      got=sql(query)['rows']
      assert [r[0] for r in got]==[i for d,i in expected],(dim,kind,stage,qi,group,got[:2],expected[:2])
      assert all(struct.pack('<d',r[1])==struct.pack('<d',d) for r,(d,i) in zip(got,expected)),(dim,kind,group,'distance bits')
      sql('BEGIN;');assert sql(query)['rows']==got;sql('ROLLBACK;')
      cases+=1
    if stage==0:
     sql('DELETE FROM t WHERE id=-512;');del rows[-512]
     sql('UPDATE t SET e='+json.dumps([f32(.125)]*dim)+' WHERE id=0;');rows[0]=[f32(.125)]*dim
   ident+=1;p.stdin.write(json.dumps({'id':ident,'op':'shutdown'})+'\n');p.stdin.flush();assert json.loads(p.stdout.readline())['ok'];p.wait(timeout=10);assert p.returncode==0 and not p.stderr.read()
   for f in (p.stdin,p.stdout,p.stderr):f.close()
  print('PASS',dim,kind,flush=True)
print('PASS total',cases,'independent scalar and transaction comparisons')
