"""Isolate Qwen transformers from the released DASCO transformers environment."""
import json,os,subprocess
from pathlib import Path
class RawClient:
    def __init__(self,root):
        self.root=Path(root)
        self.process=subprocess.Popen([os.environ['QWEN_PYTHON'],str(self.root/'backend/qwen_worker.py'),'--root',str(self.root),'--backbone',os.environ['QWEN_MODEL_PATH'],'--checkpoint',str(self.root/'models/qwen_transfer_seed1200.pt')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    def infer(self,records,domain):
        if self.process.poll() is not None:raise RuntimeError('Qwen worker stopped; restart the demo server')
        self.process.stdin.write(json.dumps(dict(domain=domain,records=records))+'\n');self.process.stdin.flush()
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('Qwen worker exited; inspect server.log')
        result=json.loads(line)
        if 'error' in result:raise ValueError(result['error'])
        return result
