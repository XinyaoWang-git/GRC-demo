"""Twitter train/dev-only model selection; evaluate test once after SHA lock."""
import json,hashlib,random
from pathlib import Path
import torch
import torch.nn.functional as F
from architecture import Adapter
ROOT=Path(__file__).resolve().parent
CFG=dict(seed=1200,epochs=80,batch_size=256,lr=.001,weight_decay=.0001,teacher_kl_weight=.25,utility_loss_weight=.20,delta_l2_weight=.0001,gate_bias=-1.5,uncertain_margin=.20,utility_labels=['Trust','Uncertain','Repair'],training_domain='Twitter2017',class_order=['Negative','Neutral','Positive'])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def metrics(y,z):
 p=z.argmax(-1);fs=[]
 for i in range(3):
  denom=((p==i).sum()+(y==i).sum()).item();fs.append(2*((p==i)&(y==i)).sum().item()/denom if denom else 0)
 return dict(acc=(p==y).float().mean().item(),macro_f1=sum(fs)/3,n=len(y))
def load(split):
 if split=='test':assert (ROOT/'evaluation_lock.json').exists()
 d=torch.load(ROOT/'features'/split/'all.pt',weights_only=False,map_location='cpu');return d['features'].float().cuda(),d['labels'].long().cuda()
random.seed(CFG['seed']);torch.manual_seed(CFG['seed']);torch.cuda.manual_seed_all(CFG['seed']);torch.set_num_threads(2)
write(ROOT/'config.json',CFG)
write(ROOT/'input_manifest.json',{s:sha(ROOT/'features'/s/'all.pt') for s in ['train','dev']})
x,y=load('train');dx,dy=load('dev')
m=Adapter().cuda();torch.nn.init.zeros_(m.up.weight);torch.nn.init.zeros_(m.up.bias);torch.nn.init.constant_(m.gate.bias,CFG['gate_bias'])
assert torch.equal(m(x[:8])[0],m(x[:8])[1])
p=x[:,3:6].softmax(-1);top=p.topk(2,-1).values
u=torch.where(p.argmax(-1)!=y,2,torch.where((top[:,0]-top[:,1])<CFG['uncertain_margin'],1,0))
opt=torch.optim.AdamW(m.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay']);best=None;history=[]
for epoch in range(1,CFG['epochs']+1):
 m.train();order=torch.randperm(len(x),device='cuda');loss_sum=0
 for ids in order.split(CFG['batch_size']):
  t,z,utility,c,g,delta=m(x[ids]);loss=F.cross_entropy(z,y[ids])+.25*F.kl_div(z.log_softmax(-1),t.softmax(-1),reduction='batchmean')+.20*F.nll_loss(utility.clamp_min(1e-9).log(),u[ids])+.0001*delta.square().mean()
  assert torch.isfinite(loss);opt.zero_grad();loss.backward()
  if epoch==1 and loss_sum==0:
   norm=m.up.weight.grad.norm().item();assert norm>0
   write(ROOT/'smoke_result.json',dict(passed=True,zero_init_teacher_equal=True,loss=loss.item(),grad_norm=norm,gpu=torch.cuda.get_device_name(0)))
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();loss_sum+=loss.item()
 m.eval()
 with torch.no_grad():rec=dict(epoch=epoch,loss=loss_sum,**metrics(dy,m(dx)[1]))
 history.append(rec)
 if best is None or (rec['acc'],rec['macro_f1'])>(best['acc'],best['macro_f1']):
  best=rec;torch.save(dict(state_dict={k:v.cpu() for k,v in m.state_dict().items()},config=CFG,selection=rec),ROOT/'best_adapter.pt')
write(ROOT/'history.json',history)
write(ROOT/'evaluation_lock.json',dict(passed=True,test_opened=False,selection_used_test=False,selection=best,files={p:sha(ROOT/p) for p in ['config.json','train.py','architecture.py','best_adapter.pt','input_manifest.json']}))
m.load_state_dict(torch.load(ROOT/'best_adapter.pt',weights_only=True)['state_dict']);tx,ty=load('test')
with torch.no_grad():
 t,z,u,c,g,d=m(tx);report=dict(teacher=metrics(ty,t),student=metrics(ty,z),selection=best,corrected=((t.argmax(-1)!=ty)&(z.argmax(-1)==ty)).sum().item(),harmed=((t.argmax(-1)==ty)&(z.argmax(-1)!=ty)).sum().item())
write(ROOT/'test_result.json',report)
lock=json.loads((ROOT/'evaluation_lock.json').read_text());assert all(sha(ROOT/p)==v for p,v in lock['files'].items())
write(ROOT/'final_lock_verification.json',dict(passed=True,files=len(lock['files'])))
print(json.dumps(report),flush=True)
