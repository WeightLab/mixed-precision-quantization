import json, numpy as np, sys
from tokenizers import Tokenizer
import glob
D='./data/qwen3-0.6b-base/'
tf=glob.glob('~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/tokenizer.json')[0]
tok=Tokenizer.from_file(tf)
for setname, raw in (('C2','cawiki_0_200.json'),('E2','cawiki_20000_200.json')):
    arts=json.load(open('./data/raw/'+raw))
    if isinstance(arts,dict): 
        print(list(arts.keys())[:5]); arts=arts.get('articles',arts.get('rows'))
    texts=[a['text'] if isinstance(a,dict) else a for a in arts]
    joined='\n\n'.join(texts)
    starts=np.cumsum([0]+[len(t)+2 for t in texts])
    ids=np.load(D+setname+'.npy')
    n=16 if setname=='C2' else 128
    res=[]
    for i in range(n):
        s=tok.decode(ids[i].tolist())
        pos=joined.find(s[:200])
        a0=np.searchsorted(starts,pos,side='right')-1 if pos>=0 else -1
        pos2=joined.find(s[-200:])
        a1=np.searchsorted(starts,pos2,side='right')-1 if pos2>=0 else -1
        res.append((a0,a1))
    print(setname, res[:16] if setname=='C2' else res)
    firsts=[r[0] for r in res]
    print(setname,'distinct start articles', len(set(firsts)))
