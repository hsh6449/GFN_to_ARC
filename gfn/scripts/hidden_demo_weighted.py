"""Simplicity-weighted vote (weights chosen by 5-fold cross-validation over tasks) against single rules, from hidden_demo.py."""
import glob,json,numpy as np,random
D='../data/hidden_demo/v2/'; rng=np.random.default_rng(0); L=(0,.25,.5,1,2,4,8); M=(0,.05,.1,.2,.4)
def acc(x,l,m,top=1):
    if not x['n']: return 0.
    b=np.array(x['by_cost'],float); w=np.log(b[:,3])-l*b[:,1]-m*b[:,2]; w=np.exp(w-w.max()); v=np.bincount(b[:,0].astype(int),w); c=x['correct']
    if c is None: return 0.
    t=v>=v.max()*(1-1e-9); return float(t[c])/t.sum()
def ci(d,t):
    ids=np.unique(t); s=np.array([d[t==i].sum() for i in ids]); n=np.array([(t==i).sum() for i in ids]); b=rng.integers(0,len(ids),(4000,len(ids))); return np.percentile(s[b].sum(1)/n[b].sum(1),[2.5,97.5]).round(3)
R={}
for name in('exact','both','bcboth'):
    rows=[x for f in sorted(glob.glob(D+name+'_*.json')) for x in json.load(open(f))]
    for g,keep in(('all but one',lambda x:len(x['visible'])==x['n_demos']-1 and x['n_demos']>2),('one visible',lambda x:len(x['visible'])==1)):
        q=[x for x in rows if keep(x)]; t=np.array([x['index'] for x in q]); ids=sorted(set(t)); random.Random(0).shuffle(ids); fo={i:k%5 for k,i in enumerate(ids)}; f=np.array([fo[i] for i in t])
        A={(l,m):np.array([acc(x,l,m) for x in q]) for l in L for m in M}; w=np.zeros(len(q)); ch=[]
        for k in range(5):
            best=max(A,key=lambda z:A[z][f!=k].mean()); ch.append(best); w[f==k]=A[best][f==k]
        one=lambda k:np.array([float(x['n']>0 and x[k]==x['correct']) for x in q]); v=A[0,0]; si=one('simplest')
        print(f"{name:7s}{g:12s} n={len(q)} vote {v.mean():.3f} simplest {si.mean():.3f} likeliest {one('heaviest').mean():.3f} | weighted vote (CV) {w.mean():.3f}; minus simplest {(w-si).mean():+.3f} {ci(w-si,t)}; minus vote {(w-v).mean():+.3f} {ci(w-v,t)}; chosen {ch}")
        R[name,g]={(x['index'],tuple(x['visible'])):[] for x in q}
        for x,a,b in zip(q,v,w): R[name,g][x['index'],tuple(x['visible'])].append((a,b,x['n']/200))
for g in('all but one','one visible'):
    ks=list(R['both',g]); t=np.array([k[0] for k in ks])
    for j,nm in enumerate(('vote','weighted vote')):
        d=np.array([np.mean([z[j] for z in R['both',g][k]])-np.mean([z[j] for z in R['bcboth',g][k]]) for k in ks]); print(g,nm,'GFN - BC',d.mean().round(3),ci(d,t))
