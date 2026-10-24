import json, numpy as np, glob, re
from tokenizers import Tokenizer
D='./data/qwen3-0.6b-base/'
tok=Tokenizer.from_file(glob.glob('~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/tokenizer.json')[0])
arts=json.load(open('./data/raw/cawiki_0_200.json'))
a=arts[0]; print(type(a), (a.keys() if isinstance(a,dict) else None))
print([ (x.get('title'), len(x['text'])) for x in arts[:4]])
# WikiText C1p: count article headers " = Title = " at line start in decoded windows
ids=np.load(D+'C1p.npy')
for i in range(16):
    s=tok.decode(ids[i].tolist())
    h=re.findall(r'\n = ([^=\n]+) = \n', s)
    print(i, h)
