"""Run from command line: python evaluate.py PATH_TO_EXTRACTED_OUTPUTS PATH_TO_RESULTS.
Thresholds selected exclusively on validation; test opened only after lock is saved.
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['accuracy','auroc','auprc','sensitivity','specificity','balanced_accuracy']

def load_split(root, split, n):
    out={}; reference=None
    for p in sorted((root/'predictions'/split).glob('*.csv')):
        d=pd.read_csv(p).sort_values('image_index')
        assert len(d)==n and np.array_equal(d.image_index,np.arange(n)), p
        assert d.split.eq(split).all() and d.model.nunique()==1 and d.score_type.nunique()==1, p
        y=d.label.to_numpy(); s=d.score.to_numpy(float)
        assert set(y)=={0,1} and np.isfinite(s).all(),p
        if reference is None: reference=y
        assert np.array_equal(reference,y),p
        out[p.stem]=(d.model.iloc[0], None if d.seed.isna().all() else int(d.seed.iloc[0]),y,s,d.score_type.iloc[0])
    assert len(out)==16, len(out)
    return out

def weighted_metrics(y,s,pred,W):
    # Rows of W are case multiplicities. Tie-aware weighted ROC AUC and average precision.
    order=np.argsort(-s,kind='stable'); end=np.r_[np.flatnonzero(np.diff(s[order])!=0),len(s)-1]
    pos=W@y; neg=W@(1-y)
    tp=W@(y*pred); tn=W@((1-y)*(1-pred))
    cp=np.cumsum(W[:,order]*y[order],axis=1)[:,end]
    cn=np.cumsum(W[:,order]*(1-y[order]),axis=1)[:,end]
    dp=np.diff(cp,axis=1,prepend=0); dn=np.diff(cn,axis=1,prepend=0)
    auc=np.sum(dn*(cp-dp/2),axis=1)/(pos*neg)
    ap=np.sum(dp*np.divide(cp,cp+cn,out=np.zeros_like(cp,dtype=float),where=(cp+cn)>0),axis=1)/pos
    sens=tp/pos; spec=tn/neg
    return np.column_stack(((tp+tn)/(pos+neg),auc,ap,sens,spec,(sens+spec)/2))

def choose(y,s):
    # Include all distinct scores and an all-negative operating point; >= convention.
    fpr,tpr,t=roc_curve(y,s,drop_intermediate=False)
    eligible=np.where((1-fpr)>=0.8-1e-12)[0]
    # Ties: greater specificity, then higher threshold.
    i=max(eligible,key=lambda i:(tpr[i],1-fpr[i],t[i]))
    return float(t[i])

def run(root,out):
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    val=load_split(root,'validation',524); locks=[]
    for key,(model,seed,y,s,kind) in val.items():
        assert (y==0).sum()==135 and (y==1).sum()==389
        t=None if seed is None else choose(y,s)
        pred=np.ones(len(y),int) if t is None else (s>=t).astype(int)
        m=weighted_metrics(y,s,pred,np.ones((1,len(y)),int))[0]
        locks.append(dict(run=key,model=model,seed=seed,score_type=kind,threshold=t,**dict(zip(METRICS,m))))
    v=pd.DataFrame(locks); v.to_csv(out/'validation_thresholds.csv',index=False)
    rank=v.groupby('model')[['auroc','auprc']].mean().sort_values(['auroc','auprc'],ascending=False)
    winner=rank.index[0]; best=v[v.model==winner].sort_values(['auroc','auprc','seed'],ascending=[False,False,True]).iloc[0]
    lock={'rule':'maximize validation sensitivity subject to specificity >= 0.80; ties: higher specificity, then higher threshold; baseline unchanged','comparison':'mean across seeds; paired case bootstrap of mean seed metrics, fixed seeds; 2000 draws, seed 2026','model_card_model':winner,'model_card_seed':int(best.seed),'thresholds':{r['run']:('inf' if r['threshold']==float('inf') else r['threshold']) for r in locks},'validation_rank':rank.reset_index().to_dict('records')}
    (out/'locked_protocol.json').write_text(json.dumps(lock,indent=2,allow_nan=False)); print('LOCKED',winner, int(best.seed),flush=True)
    # Test phase begins only here.
    test=load_split(root,'test',624); assert set(test)==set(val)
    y=next(iter(test.values()))[2]; assert (y==0).sum()==234 and (y==1).sum()==390
    rng=np.random.default_rng(2026); W=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=2000).astype(np.int32)
    assert ((W@y)>0).all() and ((W@(1-y))>0).all()
    rows=[]; boot={}; errors=[]; curves={}; confusion={}
    for key,(model,seed,y,s,kind) in test.items():
        assert (model,seed,kind)==(val[key][0],val[key][1],val[key][4])
        t=lock['thresholds'][key]; t=float(t) if t is not None else None
        pred=np.ones(len(y),int) if t is None else (s>=t).astype(int)
        m=weighted_metrics(y,s,pred,np.ones((1,len(y)),int))[0]
        tn=int(sum((y==0)&(pred==0))); fp=int(sum((y==0)&(pred==1))); fn=int(sum((y==1)&(pred==0))); tp=int(sum((y==1)&(pred==1)))
        rows.append(dict(run=key,model=model,seed=seed,threshold=t,TN=tn,FP=fp,FN=fn,TP=tp,**dict(zip(METRICS,m))))
        boot.setdefault(model,[]).append(weighted_metrics(y,s,pred,W))
        curves.setdefault(model,[]).append((s,y)); confusion.setdefault(model,[]).append(np.array([[tn,fp],[fn,tp]]))
        for i in np.flatnonzero(pred!=y): errors.append(dict(run=key,model=model,seed=seed,image_index=i,label=y[i],prediction=pred[i],score=s[i],error='FN' if y[i] else 'FP'))
    r=pd.DataFrame(rows); r.to_csv(out/'test_by_seed.csv',index=False); pd.DataFrame(errors).to_csv(out/'misclassified_cases.csv',index=False)
    summaries=[]; distributions={}
    for model,g in r.groupby('model'):
        b=np.mean(boot[model],axis=0); distributions[model]=b
        for j,m in enumerate(METRICS):
            summaries.append(dict(model=model,metric=m,mean=g[m].mean(),sd=g[m].std(ddof=1) if len(g)>1 else np.nan,ci_low=np.quantile(b[:,j],.025),ci_high=np.quantile(b[:,j],.975),runs=len(g)))
    summary=pd.DataFrame(summaries); summary.to_csv(out/'test_summary.csv',index=False)
    import itertools
    pairs=[]
    for a,b in itertools.combinations(distributions,2):
        for j,m in enumerate(METRICS):
            diff=distributions[a][:,j]-distributions[b][:,j]
            ma=summary.query('model==@a and metric==@m')['mean'].iloc[0]; mb=summary.query('model==@b and metric==@m')['mean'].iloc[0]
            pairs.append(dict(model_a=a,model_b=b,metric=m,difference=ma-mb,ci_low=np.quantile(diff,.025),ci_high=np.quantile(diff,.975)))
    pd.DataFrame(pairs).to_csv(out/'paired_comparisons.csv',index=False)
    # Curves show each run faintly and the validation-selected representative run prominently.
    for mode in ['roc','pr']:
        fig,ax=plt.subplots(figsize=(7.5,6));
        for model,runs in curves.items():
            g=v[v.model==model].sort_values(['auroc','auprc','seed'],ascending=[False,False,True]); key=g.iloc[0].run
            _,_,yy,ss,_=test[key]
            if mode=='roc': x,z,_=roc_curve(yy,ss); label='False positive rate'; ylabel='Sensitivity'
            else: z,x,_=precision_recall_curve(yy,ss); label='Recall'; ylabel='Precision'
            line,=ax.plot(x,z,label=model,lw=2)
            for s,yy in runs:
                if mode=='roc': xx,zz,_=roc_curve(yy,s)
                else: zz,xx,_=precision_recall_curve(yy,s)
                ax.plot(xx,zz,color=line.get_color(),alpha=.13,lw=.8)
        if mode=='roc': ax.plot([0,1],[0,1],':',color='gray')
        else: ax.axhline(y.mean(),ls=':',color='gray')
        ax.set(xlabel=label,ylabel=ylabel,xlim=(0,1),ylim=(0,1.02)); ax.legend(fontsize=8,loc='lower right' if mode=='roc' else 'lower left'); fig.tight_layout(); fig.savefig(out/f'{mode}_curves.png',dpi=250); plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(11,7));
    for ax,(model,cs) in zip(axs.flat,confusion.items()):
        c=np.mean(cs,axis=0); ax.imshow(c,cmap='Blues',vmin=0,vmax=390)
        for i in range(2):
            for j in range(2): ax.text(j,i,f'{c[i,j]:.1f}' if len(cs)>1 else str(int(c[i,j])),ha='center',va='center',color='white' if c[i,j]>195 else 'black')
        ax.set(title=model,xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Pneumonia'],yticklabels=['Normal','Pneumonia'],xlabel='Predicted',ylabel='True')
    fig.tight_layout(); fig.savefig(out/'confusion_matrices.png',dpi=250); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); models=list(distributions); x=np.arange(len(models));
    for j,m in enumerate(['auroc','auprc','balanced_accuracy']):
        g=summary[summary.metric==m].set_index('model').loc[models]; z=g['mean'].to_numpy(); lo=g.ci_low.to_numpy(); hi=g.ci_high.to_numpy(); ax.errorbar(x+(j-1)*.20,z,yerr=[np.maximum(0,z-lo),np.maximum(0,hi-z)],fmt='o',capsize=3,label=m)
    ax.set_xticks(x,models,rotation=25,ha='right'); ax.set_ylim(0,1.04); ax.set_ylabel('Test performance (95% case-bootstrap CI)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'performance_comparison.png',dpi=250); plt.close(fig)
    print(summary.pivot(index='model',columns='metric',values='mean').round(4).to_string(),flush=True)

if __name__=='__main__': run(sys.argv[1],sys.argv[2])
