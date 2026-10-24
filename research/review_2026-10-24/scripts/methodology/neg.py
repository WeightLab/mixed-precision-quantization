import json, numpy as np
B='./'
R={}
for line in open(B+'results/desktop/session_k/evals.jsonl'):
    r=json.loads(line); R[r['key']]=r
sizes=json.load(open(B+'results/devbox/idx8_sizes/qwen3-0.6b-base.json'))['matrices']; lin=list(sizes)
def seq(k): return np.concatenate([np.array(R[k]['domains'][d]['kl_seq_pos1']) for d in ('C1p','C2')])
base=seq('k/bg16')
for t in (80,60,50,40,7):
    d=np.stack([seq(f'k/bg16/{m}/{t}')-base for m in lin])
    c=d.reshape(196,2,16).mean(2).mean(1)
    se=np.sqrt((d.reshape(196,2,16).var(2,ddof=1)/16).sum(1))/2
    print(t,'neg',(c<0).sum(),'cost/SE median %.1f'%np.median(c/se),'n with |c|<2SE',(np.abs(c)<2*se).sum(), 'monotone violations vs next tier' )
c={t:np.array([np.mean([R[f'k/bg16/{m}/{t}']['domains'][d]['mean_kl_pos1'] for d in ('C1p','C2')]) for m in lin]) for t in (80,60,50,40)}
print('non-monotone Q8>Q6',(c[80]>c[60]).sum(),'Q6>Q5',(c[60]>c[50]).sum(),'Q5>Q4',(c[50]>c[40]).sum())
