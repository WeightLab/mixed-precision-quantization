import json, sys, numpy as np
sys.path.insert(0,'.')
from mpq import alloc
B='./'
R={}
for line in open(B+'results/desktop/session_k/evals.jsonl'):
    r=json.loads(line); R[r['key']]=r
sizes=json.load(open(B+'results/devbox/idx8_sizes/qwen3-0.6b-base.json'))['matrices']
lin=list(sizes); n=np.array([sizes[m]['n'] for m in lin],float)
fplan=json.load(open(B+'results/desktop/session_f/f_plan.json'))
budgets={t:fplan['llama'][t]['linear_bpw'] for t in ('Q8_0','Q6_K','Q5_K_M')}
BITS={80:8.5,60:6.5625,50:5.5,40:4.5}
REFS={'Q8_0':'k/ref/llama/Q8_0','Q6_K':'k/ref/llama/Q6_K-imat','Q5_K_M':'k/ref/llama/Q5_K_M-imat'}
def seq(key): return np.concatenate([np.array(R[key]['domains'][d]['kl_seq_pos1']) for d in ('C1p','C2')])
base=seq('k/bg16')
tiers=(80,60,50,40)
Cps={t:np.stack([seq(f'k/bg16/{m}/{t}')-base for m in lin]) for t in tiers}  # [196,32]
C=np.stack([n*BITS[t] for t in tiers],1)
def meanprobe(x, idx):  # mean of domain means over selected indices (idx in 0..31)
    a=[i for i in idx if i<16]; b=[i for i in idx if i>=16]
    return 0.5*(x[...,a].mean(-1)+x[...,b].mean(-1))
def plan(idx, size):
    S=np.stack([meanprobe(Cps[t],idx) for t in tiers],1)
    return alloc.allocate(S,C,budgets[size]*n.sum(),tiers).tier_idx
def pred(tidx, idx):
    return meanprobe(base,idx)+sum(meanprobe(Cps[tiers[k]][i],idx) for i,k in enumerate(tidx))
rng=np.random.default_rng(1)
allidx=list(range(32))
for size in ('Q6_K','Q5_K_M'):
    ref=seq(REFS[size])
    full=plan(allidx,size)
    print(size,'full in-sample additive ratio', pred(full,allidx)/meanprobe(ref,allidx))
    rows=[]
    for rep in range(20):
        p1=rng.permutation(16); p2=rng.permutation(16)+16
        fit=list(p1[:8])+list(p2[:8]); test=list(p1[8:])+list(p2[8:])
        a=plan(fit,size)
        rin=pred(a,fit)/meanprobe(ref,fit); rout=pred(a,test)/meanprobe(ref,test)
        o=plan(test,size); rorc=pred(o,test)/meanprobe(ref,test)
        rfull=pred(full,test)/meanprobe(ref,test)
        rows.append((rin,rout,rorc,rfull))
    r=np.array(rows)
    print(size,'fit-half in-sample %.3f, same alloc on other half %.3f, other half own-optimum %.3f, (out/oracle) %.3f'%(r[:,0].mean(),r[:,1].mean(),r[:,2].mean(),(r[:,1]/r[:,2]).mean()), 'range out', r[:,1].min(), r[:,1].max())
