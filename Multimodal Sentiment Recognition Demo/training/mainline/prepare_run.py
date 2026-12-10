"""Verify fixed input hashes and make local BERT resources available offline."""
import hashlib,json,os,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
reference=json.loads((ROOT/'reference_input_manifest.json').read_text())['files']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
files={}
required=['finetune_dataset/twitter17/'+s+'/'+s+'.pkl' for s in ('train','dev','test')]+['official_checkpoint/best_f1_77.537.pt','model_best/pytorch_model.bin','model_best/config.json','model_best/vocab.txt','model_best/tokenizer.json','model_best/tokenizer_config.json','model_best/special_tokens_map.json']
for rel in required:
 p=ROOT/'assets'/rel;actual=sha(p)
 expected=reference.get('assets/'+rel)
 if not expected and '/test/' in rel:expected={'sha256':'935134cbe6787324f7bb6a3ce18c104682c1ecb3444942030a887850f6d2e472'}
 if not expected and 'best_f1_' in rel:expected={'sha256':'2d0e1703c7c4c6c41b80ba2f83aff61be6a3803b1deec53f87088cc4f4387924'}
 assert expected is not None,(rel,'missing expected hash')
 assert actual==expected['sha256'],(rel,actual,expected['sha256'])
 files['assets/'+rel]={'sha256':actual,'bytes':p.stat().st_size}
 print('verified',rel,flush=True)
# BERT used only to construct modules; the complete official state replaces weights.
cache=Path('/root/.cache/huggingface/hub/models--bert-base-uncased/snapshots')
snapshot=next(p for p in cache.iterdir() if (p/'config.json').exists())
dest=ROOT/'assets/bert-base-uncased';dest.mkdir(exist_ok=True)
for p in snapshot.iterdir():
 if p.is_file():
  q=dest/p.name
  if not q.exists():shutil.copyfile(p.resolve(),q)
  files[str(q.relative_to(ROOT))]={'sha256':sha(q),'bytes':q.stat().st_size}
link=ROOT/'source/bert-base-uncased'
if not link.exists():link.symlink_to(dest,target_is_directory=True)
(ROOT/'input_manifest.json').write_text(json.dumps({'files':files},indent=2)+'\n')
print('ALL_INPUTS_VERIFIED',flush=True)
