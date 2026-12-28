"""Held-out results of train_rule_gfn.py against uniform sampling and the exhaustive search."""
import json,glob,sys,numpy as np
D='../data/rule_gfn/'  # output of train_rule_gfn.py; run from gfn/
def rows(m,key='held',step=-1):
    out={}
    for f in glob.glob(D+m+'_[0-4]_[0-2].json'):
        j=json.load(open(f)); h=j['history'][step]
        if j['history'][-1]['step']!=j['steps']: continue
        for i,x in enumerate(h[key]):
            x=dict(x)
            if key=='held' and 'held_uniform' in h: x['u']=h['held_uniform'][i]
            out.setdefault((j['seed'],x['index']),[]).append(x)
    return {k:v[0] if len(v)==1 else {**v[0],'p':float(np.median([a['p'] for a in v]))} for k,v in out.items()}
hit=lambda p,n:1-(1-min(p,1))**n
def show(name,r,get):
    seeds=sorted({k[0] for k in r})
    for d in (1,2):
        res=[]
        for s in seeds:
            q=[x for k,x in r.items() if k[0]==s and x['depth']==d]; p=np.array([get(x) for x in q]); c=np.array([2*x['n_demos'] for x in q])
            res.append([len(q),np.median(p),*[sum(hit(a,n) for a in p) for n in (10,100,1000,10000)],
                sum(hit(a,x['cost_first']/b) for a,b,x in zip(p,c,q)),sum(hit(a,x['cost_total']/b) for a,b,x in zip(p,c,q)),
                np.mean(np.array([b/a for a,b in zip(p,c)])<[x['cost_first'] for x in q])*len(q), sum(x['top1'] for x in q)])
        r_=np.array(res); print(f"{name:22s} d{d} seeds{len(seeds)} n={r_[0,0]:.0f} medP={np.exp(np.log(r_[:,1]).mean()):.1e} solved@10/100/1k/10k="+'/'.join(f'{v:.1f}' for v in r_[:,2:6].mean(0))+f" (sd@100 {r_[:,3].std():.1f}) | at search first cost {r_[:,6].mean():.1f}, total cost {r_[:,7].mean():.1f}, expected cost< first {r_[:,8].mean():.1f}, top1 {r_[:,9].mean():.1f}")
for m in ('gfn','gfn_demo','bc'):
    r=rows(m); print(m,'runs done',len(glob.glob(D+m+'_[0-4]_[0-2].json')),'task-seeds',len(r))
    if not r: continue
    if m=='gfn': show('uniform',r,lambda x:x['u'])
    show(m+' held-out',r,lambda x:x['p'])
    for st in (0,1,2): show(f'   step {500*(st+1)}',rows(m,step=st),lambda x:x['p'])
    show(m+' train',rows(m,'train'),lambda x:x['p'])
    for d in (1,2):
        t=[x for x in rows(m,'train').values() if x['depth']==d]; print('   train d',d,'effective/number of solutions median',round(float(np.median([x['effective']/x['n_programs'] for x in t])),2))
    f=[json.load(open(g))['history'][-1] for g in glob.glob(D+m+'_[0-4]_[0-2].json')]; print('   sampled success',round(np.mean([h['sampled_success'] for h in f]),3),'train tasks found',np.mean([h['train_tasks_found'] for h in f]),'seconds',np.mean([h['seconds'] for h in f]))
