import json, numpy as np
B='./'
R={}
for line in open(B+'results/desktop/session_k/evals.jsonl'):
    r=json.loads(line); R[r['key']]=r
def get(key,dom,f):
    bl=sorted((r for k,r in R.items() if k.startswith(f'kh/{key}/{dom}/')), key=lambda r:r['first_seq'])
    return np.concatenate([r['domains'][dom][f] for r in bl])
for a,b in [('k/Q6_K/k-only','k/ref/llama/Q6_K-imat'),('k/Q8_0/k-bf16','k/ref/llama/Q8_0'),('k/Q5_K_M/k-exact','k/ref/llama/Q5_K_M-imat')]:
    for d in ('E1','E2','E3'):
        x=get(a,d,'kl_seq_half2')[:32]; y=get(b,d,'kl_seq_half2')[:32]
        print(a,d,'harness half2 first32 %.3f'%(x.mean()/y.mean()), 'ref KL %.5f'%y.mean())
