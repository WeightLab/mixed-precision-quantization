import json,sys
f=sys.argv[1]
cost={};n={};base=None
for l in open(f):
    r=json.loads(l)
    if r['stage']!='measure': continue
    k=r['key']
    v=sum(r['domains'][d]['mean_kl_pos1'] for d in ('C1p','C2'))/2
    if k=='k/bg16': base=v; continue
    p=k.split('/')
    if len(p)==4 and p[1]=='bg16':
        m,t=p[2],int(p[3]); cost.setdefault(m,{})[t]=v
        n[m]=[w for kk,w in r['plan']['weights_per_bits'].items() if kk!='16'][0]
for m in cost:
    for t in cost[m]: cost[m][t]-=base
bits={80:8.5,60:6.5625,50:5.5,40:4.5}
ms=list(cost); N=sum(n.values())
def pred(a): return base+sum(cost[m][a[m]] for m in ms)
q6={m:60 for m in ms}; P6=pred(q6)
print('base',base,'pred Q6K pure',P6,'matrices',len(ms))
# greedy: promote by gain per bit to 80, then demote cheapest to 50 to stay within budget
up=sorted(ms,key=lambda m:-(cost[m][60]-cost[m][80])/(n[m]*2.0))
dn=sorted(ms,key=lambda m:(cost[m][50]-cost[m][60])/(n[m]*1.0625))
for K in (1,2,3,5,10,20,27):
    a=dict(q6); extra=0
    for m in up[:K]: a[m]=80; extra+=n[m]*(8.5-6.5625)
    for m in dn:
        if extra<=0: break
        if a[m]==60: a[m]=50; extra-=n[m]*1.0625
    print(K,'promoted, ratio to pure Q6_K',round(pred(a)/P6,3), [x.replace('model.layers.','') for x in up[:min(K,5)]])
top=sorted(ms,key=lambda m:-cost[m][60])[:5]
print('top single Q6K costs share',[(t.replace('model.layers.',''),round(cost[t][60]/(P6-base),3)) for t in top])
print('top single Q4K',[(t.replace('model.layers.',''),round(cost[t][40]/sum(cost[x][40] for x in ms),3)) for t in sorted(ms,key=lambda m:-cost[m][40])[:5]])
print('embedding base share of Q8_0 ref 0.0010373:',round(base/0.0010373,3),' of Q6K 0.006618:',round(base/0.006618,3))
