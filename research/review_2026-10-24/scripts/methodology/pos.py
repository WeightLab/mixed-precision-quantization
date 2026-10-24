import json, numpy as np
B='./'
R={}
for line in open(B+'results/desktop/session_k/evals.jsonl'):
    r=json.loads(line); R[r['key']]=r
def get(key,dom,f):
    if key in R and dom in R[key]['domains']: return np.array(R[key]['domains'][dom][f])
    bl=sorted((r for k,r in R.items() if k.startswith(f'kh/{key}/{dom}/')), key=lambda r:r['first_seq'])
    return np.concatenate([r['domains'][dom][f] for r in bl])
pairs=[('k/Q8_0/k-exact','k/ref/llama/Q8_0'),('k/Q8_0/k-bf16','k/ref/llama/Q8_0'),('k/Q6_K/k-only','k/ref/llama/Q6_K-imat'),('k/Q5_K_M/k-exact','k/ref/llama/Q5_K_M-imat'),('k/Q4_K_M/k-exact','k/ref/llama/Q4_K_M-imat')]
for a,b in pairs:
  for dom in ('C1p','C2','E1','E2','E3'):
    try:
        out=[]
        for k in (a,b):
            p1=get(k,dom,'kl_seq_pos1'); h2=get(k,dom,'kl_seq_half2'); p0=get(k,dom,'kl_seq_pos0')
            early=(510*p1-255*h2)/255
            out.append((p0.mean(),early.mean(),h2.mean(),p1.mean()))
        x,y=out
        print(f"{a:20s} {dom}: pos0 {x[0]/y[0]:.3f}  1-255 {x[1]/y[1]:.3f}  256-510 {x[2]/y[2]:.3f}  1-510 {x[3]/y[3]:.3f}   ref early/late KL {y[1]/y[2]:.2f}")
    except Exception as e: print(a,dom,'n/a',e)
