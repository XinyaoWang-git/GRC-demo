"""Export direct outputs and index mapping after locked evaluation, never before."""
import json
from pathlib import Path
import re
import time
import torch
from torch.utils.data import DataLoader
from tce_utility import train
ROOT=Path(__file__).resolve().parent
assert (ROOT/'final_lock_verification.json').exists()
train._bootstrap(ROOT)
model=train.load_model(ROOT/'runs/seed1200/best.pt',ROOT/'demo_loading.json').eval()
model.requires_grad_(False)
ds=train.dataset('test')
canonical=json.loads((ROOT/'canonical.json').read_text())
normalize=lambda s:re.sub(r'\s+','',s.casefold().replace('@',''))
flat=[]
for i,record in enumerate(ds.data):
 for j,a in enumerate(record['parse_info']['aspects']):
  flat.append({'record_index':i,'aspect_index':j,'target':a['term']})
assert len(flat)==len(canonical)==1234
for item,row in zip(flat,canonical):
 assert normalize(item['target'])==normalize(row['target']),(row['id'],item['target'],row['target'])
records=[]
def capture(module,inputs,student):
 h=inputs[0]
 teacher=module.base(h)
 raw=module.up(torch.nn.functional.gelu(module.down(module.norm(h))))
 utility=module.utility_head(h).softmax(-1)
 confidence=module.gate(module.gate_norm(h)).sigmoid()
 gate=confidence*utility[:,2:3]
 assert torch.allclose(student,teacher+gate*raw,atol=1e-6)
 for i in range(len(student)):
  records.append(dict(teacher=teacher[i].tolist(),student=student[i].tolist(),utility=utility[i].tolist(),utility_labels=['Trust','Uncertain','Repair'],confidence=confidence[i].item(),gate=gate[i].item(),raw_residual=raw[i].tolist(),applied_residual=(gate[i]*raw[i]).tolist(),source='DASCO + TCE · retrained seed 1200 · 2026-12-04',mode='historical_dasco_retrained',internals_source='Direct outputs from the newly trained model',utility_note='Trust / Uncertain / Repair verifier trained on teacher errors from the training split.'))
hook=model.classifier.register_forward_hook(capture)
start=time.perf_counter()
with torch.inference_mode():
 for batch in DataLoader(ds,batch_size=16,shuffle=False,collate_fn=train.collate_fn,num_workers=0):
  model.classifier.begin_capture()
  model(train.move(batch),no_its_and_itm=True)
hook.remove()
assert len(records)==1234
previous=json.loads((ROOT/'runs/seed1200/test_predictions.json').read_text())
for i,(r,old) in enumerate(zip(records,previous['logits'])):
 assert max(abs(a-b) for a,b in zip(r['student'],old))<1e-4,(i,r['student'],old)
 assert canonical[i]['label']==previous['labels'][i]
(ROOT/'demo_outputs.json').write_text(json.dumps(records))
(ROOT/'demo_index.json').write_text(json.dumps([dict(id=c['id'],**f) for c,f in zip(canonical,flat)]))
head={k:v.cpu() for k,v in model.classifier.state_dict().items() if not k.startswith('base.')}
torch.save({'state_dict':head,'config':train.CFG,'teacher_sha256':train.sha256(ROOT/train.CFG['teacher_checkpoint']),'full_checkpoint_sha256':train.sha256(ROOT/'runs/seed1200/best.pt')},ROOT/'tce_adapter_seed1200.pt')
print(json.dumps({'exported':len(records),'elapsed_seconds':time.perf_counter()-start,'accuracy':previous['acc']}),flush=True)
