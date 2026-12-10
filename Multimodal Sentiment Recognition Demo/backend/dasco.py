"""Full DASCO text/query/target forward on official cached image tokens.

This executes the trained teacher and TCE; it does not re-extract CLIP image
patches. Available only when DASCO_RUN_ROOT points to a validated completed run.
"""
import importlib
import copy
import re
import json
from pathlib import Path
import sys
import time
import torch

class DascoEngine:
    def __init__(self, root):
        self.root=Path(root).resolve()
        assert json.loads((self.root/'final_lock_verification.json').read_text())['passed']
        sys.path.insert(0,str(self.root))
        self.train=importlib.import_module('tce_utility.train')
        self.train._bootstrap(self.root)
        self.model=self.train.load_model(self.root/'runs/seed1200/best.pt',self.root/'demo_server_loading.json').eval()
        self.model.requires_grad_(False)
        self.dataset=self.train.dataset('test')
        self.mapping={r['id']:r for r in json.loads((self.root/'demo_index.json').read_text())}

    @staticmethod
    def normalize(value):
        return re.sub(r"\s+", " ", str(value).casefold().replace("@", "")).strip()

    def target_options(self, record_id):
        entry=self.mapping[record_id]
        record=self.dataset.data[entry['record_index']]
        annotated={self.normalize(a['term']) for a in record['parse_info']['aspects']}
        options=[{'target':a['term'],'annotated':True} for a in record['parse_info']['aspects']]
        counts={}
        for noun in record['nouns']:
            name=self.normalize(noun['term']);counts[name]=counts.get(name,0)+1
        for noun in record['nouns']:
            name=self.normalize(noun['term'])
            start,end=int(noun['from']),int(noun['to'])
            if name in annotated or counts[name]!=1 or not (0<=start<end<=len(record['parse_info']['token'])):continue
            if self.normalize(' '.join(record['parse_info']['token'][start:end]))!=name:continue
            options.append({'target':noun['term'],'annotated':False})
        return options

    def prepared_sample(self, record_id, target):
        entry=self.mapping[record_id]
        index=entry['record_index'];record=self.dataset.data[index]
        match=self.normalize(target)
        for j,aspect in enumerate(record['parse_info']['aspects']):
            if self.normalize(aspect['term'])==match:
                return self.dataset[index],len(record['parse_info']['aspects']),j
        available={self.normalize(x['target']) for x in self.target_options(record_id)}
        if match not in available:raise ValueError('Target needs a valid stored noun span and dependency scope')
        noun=next(n for n in record['nouns'] if self.normalize(n['term'])==match)
        changed=dict(record)
        changed['target']=[noun['term']] if isinstance(record['target'],list) else noun['term']
        changed['parse_info']={**record['parse_info'],'aspects':[{'term':noun['term'],'polarity':'NEU','from':noun['from'],'to':noun['to'],'scope':noun['scope']}]}
        # NEU is a loss placeholder, never a returned ground-truth label.
        temporary=copy.copy(self.dataset);temporary.data=[changed]
        return temporary[0],1,0

    @torch.inference_mode()
    def infer(self, ids, targets=None):
        if targets is None:targets=[self.mapping[i]['target'] for i in ids]
        prepared=[self.prepared_sample(i,t) for i,t in zip(ids,targets)]
        captured=[]
        def capture(module,inputs,student):
            h=inputs[0]
            teacher=module.base(h)
            raw=module.up(torch.nn.functional.gelu(module.down(module.norm(h))))
            utility=module.utility_head(h).softmax(-1)
            confidence=module.gate(module.gate_norm(h)).sigmoid()
            gate=confidence*utility[:,2:3]
            for i in range(len(student)):
                captured.append(dict(teacher=teacher[i].tolist(),student=student[i].tolist(),utility=utility[i].tolist(),utility_labels=['Trust','Uncertain','Repair'],confidence=confidence[i].item(),gate=gate[i].item(),raw_residual=raw[i].tolist(),applied_residual=(gate[i]*raw[i]).tolist(),source='DASCO + TCE · retrained seed 1200 · 2026-12-04',mode='live_dasco',internals_source='Direct model outputs; backbone and correction executed for this request',utility_note='Trust / Uncertain / Repair verifier trained on teacher errors from the training split.'))
        hook=self.model.classifier.register_forward_hook(capture)
        torch.cuda.synchronize()
        start=time.perf_counter()
        outputs=[]
        try:
            for offset in range(0,len(prepared),16):
                group=prepared[offset:offset+16]
                batch=self.train.move(self.train.collate_fn([item[0] for item in group]))
                captured.clear()
                self.model.classifier.begin_capture()
                self.model(batch,no_its_and_itm=True)
                position=0
                for _,count,aspect_index in group:
                    assert len(captured[position:position+count])==count
                    outputs.append(captured[position+aspect_index])
                    position+=count
                assert position==len(captured)
            torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            return outputs,elapsed
        finally:
            hook.remove()
