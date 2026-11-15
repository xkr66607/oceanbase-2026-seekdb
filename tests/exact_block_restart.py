from pathlib import Path
import subprocess,json,struct,random,math,os,sys,tempfile
out=Path(__file__).resolve().parents[1]/'build'/'exact-block-checks';out.mkdir(parents=True,exist_ok=True);exe=Path(sys.argv[1]).resolve()
def f32(v):return struct.unpack('<f',struct.pack('<f',v))[0]
def bits(v):return struct.pack('<f',v)
count=0
for dims in (12,128,256):
 for scalar in (False,True):
  rng=random.Random(dims)
  rows={i:[f32((i%4)/4+rng.randrange(4)/256) for _ in range(dims)] for i in range(512)}
  for i in range(0,512,17):rows[i][0]=f32(1e-40)
  data=Path(tempfile.mkdtemp(prefix='restart-projection-',dir=out))
  env={**os.environ,'MVD_SYNC':'off'}
  if scalar:env['MVD_DISABLE_F16C_CODEC']='1'
  for stage in range(3):
   p=subprocess.Popen([str(exe),'--data-dir',str(data)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
   assert json.loads(p.stdout.readline())=={'type':'ready'};ident=0
   def sql(s):
    global ident
    ident+=1;p.stdin.write(json.dumps({'id':ident,'op':'execute','sql':s})+'\n');p.stdin.flush();r=json.loads(p.stdout.readline());assert r.get('ok'),r;return r
   if stage==0:
    sql(f'CREATE TABLE t(id BIGINT PRIMARY KEY,e VECTOR({dims}));')
    for start in range(0,512,64):sql('INSERT INTO t VALUES '+','.join(f'({i},{json.dumps(rows[i])})' for i in range(start,start+64))+';')
    sql('CREATE VECTOR INDEX ix ON t(e);')
   if stage==1:
    sql('BEGIN;');sql('DELETE FROM t WHERE id=2;');sql('ROLLBACK;')
    sql('UPDATE t SET e='+json.dumps([f32(.125)]*dims)+' WHERE id=0;');rows[0]=[f32(.125)]*dims
    sql('DELETE FROM t WHERE id=1;');del rows[1]
   q=[f32(.3)]*dims
   def dist(v):
    s=0.
    for a,b in zip(v,q):d=a-b;s+=d*d
    return math.sqrt(s)
   truth=sorted((dist(v),i) for i,v in rows.items())[:130]
   query=f'SELECT id,e,L2_DISTANCE(e,{json.dumps(q)}) AS d FROM t ORDER BY d LIMIT 130;'
   answer=sql(query)['rows']
   assert [r[0] for r in answer]==[i for d,i in truth]
   for r,(distance,i) in zip(answer,truth):
    assert list(map(bits,r[1]))==list(map(bits,rows[i]));assert struct.pack('<d',r[2])==struct.pack('<d',distance)
   sql('BEGIN;');assert sql(query)['rows']==answer;sql('ROLLBACK;')
   ident+=1;p.stdin.write(json.dumps({'id':ident,'op':'shutdown'})+'\n');p.stdin.flush();assert json.loads(p.stdout.readline())['ok'];p.wait(timeout=10);assert p.returncode==0 and not p.stderr.read()
   for stream in (p.stdin,p.stdout,p.stderr):stream.close()
   count+=1
  print('PASS',dims,'scalar' if scalar else 'default','3 stages',flush=True)
print('PASS',count,'restart/projection cases')
