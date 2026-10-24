import json, numpy as np, glob, re
from tokenizers import Tokenizer
D='./data/qwen3-0.6b-base/'
tok=Tokenizer.from_file(glob.glob('~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/tokenizer.json')[0])
m=json.load(open(D+'manifest.json'))
print('E3 files', len(m['sets']['E3']['files']), sum(f['bytes'] for f in m['sets']['E3']['files']))
ids=np.load(D+'E1.npy'); c=0
for i in range(128):
    s=tok.decode(ids[i].tolist()); h=re.findall(r'\n = ([^=\n]+) = \n', s); c+=len(h)
    if i==31: print('E1 headers in first 32', c)
print('E1 headers in 128', c)
