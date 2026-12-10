"""Meaningful live GPU regressions: checkpoint parity, target changes, raw images."""
import json,sys,urllib.request,urllib.error
BASE=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:18767'
def get(path):return json.load(urllib.request.urlopen(BASE+path,timeout=120))
def post(payload):
 req=urllib.request.Request(BASE+'/api/infer',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
 try:return 200,json.load(urllib.request.urlopen(req,timeout=180))
 except urllib.error.HTTPError as e:return e.code,json.load(e)
def req(r):return {k:r[k] for k in ['id','text','target','image']}
def valid(r):
 assert r['utility_labels']==['Trust','Uncertain','Repair']
 assert abs(sum(r['utility'])-1)<1e-5
 assert abs(r['confidence']*r['utility'][2]-r['gate'])<1e-5
 assert all(abs(t+r['gate']*d-s)<1e-5 for t,d,s in zip(r['teacher'],r['raw_residual'],r['student']))
d=get('/api/datasets');r=d['social']['records'][5]
code,body=post(dict(provider='dasco_live',records=[req(r)]));assert code==200,body
o=body['results'][0]['result'];valid(o)
assert max(abs(a-b) for a,b in zip(o['student'],r['dasco_history']['student']))<1e-4
code,body=post(dict(provider='dasco_live',records=[{**req(r),'target':'cover'}]));assert code==200,body
valid(body['results'][0]['result']);assert body['results'][0]['result']['teacher']!=o['teacher']
assert post(dict(provider='dasco_live',records=[{**req(r),'target':'nonexistent-target-xyz'}]))[0]==422
for domain in ['product','hotel']:
 row=d[domain]['records'][0]
 code,body=post(dict(provider='qwen_raw',domain=domain,records=[req(row)]));assert code==200,body
 result=body['results'][0]['result'];assert result,body;valid(result)
 assert result['mode']=='live_raw_qwen' and len(result['image_sha256'])==64
 if domain=='product':
  _,changed=post(dict(provider='qwen_raw',domain=domain,records=[{**req(row),'target':'application'}]));valid(changed['results'][0]['result'])
  assert changed['results'][0]['result']['teacher']!=result['teacher']
  # Labels supplied by the caller do not influence raw inference.
  _,labeled=post(dict(provider='qwen_raw',domain=domain,records=[{**req(row),'label':2}]))
  assert labeled['results'][0]['result']['student']==result['student']
  _,blocked=post(dict(provider='qwen_raw',domain=domain,records=[{**req(row),'image':'https://127.0.0.1/private'}]))
  assert blocked['results'][0]['result'] is None and 'Private' in blocked['results'][0]['error']
print('PASS: locked-checkpoint parity, new DASCO scope, invalid target, two raw-image domains, changed target, label independence, gate equation, private URL rejection')
