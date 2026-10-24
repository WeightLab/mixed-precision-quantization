import json, numpy as np, glob, re
from tokenizers import Tokenizer
B='./'
D=B+'data/qwen3-0.6b-base/'
tok=Tokenizer.from_file(glob.glob('~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/tokenizer.json')[0])
R={}
for line in open(B+'results/desktop/session_k/evals.jsonl'):
    r=json.loads(line); R[r['key']]=r
def merged(arm,dom):
    bl=sorted((r for k,r in R.items() if k.startswith(f'kh/{arm}/{dom}/')), key=lambda r:r['first_seq'])
    return np.concatenate([r['domains'][dom]['kl_seq_pos1'] for r in bl])
# clusters
arts=json.load(open(B+'data/raw/cawiki_20000_200.json')); texts=[a['text'] for a in arts]
joined='\n\n'.join(texts); starts=np.cumsum([0]+[len(t)+2 for t in texts])
ids=np.load(D+'E2.npy'); cE2=[]
for i in range(128):
    s=tok.decode(ids[i].tolist()); p=joined.find(s[:200]); cE2.append(int(np.searchsorted(starts,p,side='right')-1))
ids=np.load(D+'E1.npy'); cE1=[]; c=0
for i in range(128):
    s=tok.decode(ids[i].tolist()); cE1.append(c); c+=len(re.findall(r'\n = ([^=\n]+) = \n', s))
cE3=[i//6 for i in range(64)]
CL={'E1':np.array(cE1),'E2':np.array(cE2),'E3':np.array(cE3)}
print({k:len(set(v)) for k,v in CL.items()})
rng=np.random.default_rng(0)
def cboot(a,b,cl,nb=4000):
    u=np.unique(cl); groups=[np.where(cl==g)[0] for g in u]
    rs=[]
    for _ in range(nb):
        pick=rng.integers(0,len(u),len(u)); idx=np.concatenate([groups[j] for j in pick])
        rs.append(a[idx].mean()/b[idx].mean())
    return np.percentile(rs,[2.5,97.5])
def sboot(a,b,nb=4000):
    m=len(a); idx=rng.integers(0,m,(nb,m)); return np.percentile(a[idx].mean(1)/b[idx].mean(1),[2.5,97.5])
pairs=[('k/Q8_0/k-bf16','k/ref/llama/Q8_0'),('k/Q6_K/k-only','k/ref/llama/Q6_K-imat'),('k/Q5_K_M/k-exact','k/ref/llama/Q5_K_M-imat')]
for a,b in pairs:
    for dom in ('E1','E2','E3'):
        x=merged(a,dom); y=merged(b,dom)
        print(a,dom,'ratio %.3f'%(x.mean()/y.mean()),'seq-boot',np.round(sboot(x,y),3),'cluster-boot',np.round(cboot(x,y,CL[dom]),3), 'windows<1: %d/%d'%((x<y).sum(),len(x)))
# probes: per-window
for a,b in pairs:
    for dom in ('C1p','C2'):
        x=np.array(R[a]['domains'][dom]['kl_seq_pos1']); y=np.array(R[b]['domains'][dom]['kl_seq_pos1'])
        print('probe',a,dom,'ratio %.3f'%(x.mean()/y.mean()),'windows<1 %d/16'%(x<y).sum(), 'per-window ratio range %.3f-%.3f'%((x/y).min(),(x/y).max()))
