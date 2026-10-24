import re, numpy as np
D='./results/desktop/session_k_gguf/kld_logs/'
def chunks(f):
    m=[]
    for line in open(D+f):
        g=re.match(r'^\s*(\d+)\s+\S+\s+±\s+\S+\s+\S+\s+±\s+\S+\s+(\S+)\s+±',line)
        if g: m.append(float(g.group(2)))
    m=np.array(m); k=np.arange(1,len(m)+1)
    return k*m-np.concatenate([[0],(k[:-1])*m[:-1]])
rng=np.random.default_rng(0)
for a,b in [('k_Q6_K_k-only','llama_Q6_K-imat'),('k_Q8_0_k-bf16','llama_Q8_0'),('k_Q5_K_M_k-exact','llama_Q5_K_M-imat')]:
    for d in ('C1p','C2','E1','E2','E3'):
        x=chunks(f'{a}_{d}.log'); y=chunks(f'{b}_{d}.log')
        idx=rng.integers(0,len(x),(4000,len(x)))
        r=x[idx].mean(1)/y[idx].mean(1)
        print(a,d,len(x),'ratio %.3f'%(x.mean()/y.mean()),'paired CI',np.round(np.percentile(r,[2.5,97.5]),3),'chunks<ref %d'%(x<y).sum())
