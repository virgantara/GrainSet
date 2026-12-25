#!/usr/bin/env python3
"""PAL57 development runner, extends PAL56 without modifying locked code."""
import argparse, json, time, fcntl, hashlib
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import train_test_split
import run_pal56 as v
import pal57_meta as meta
from al.data import Manifest
from al.purity import bag_metrics
from al.engine import classify
old,a,p,j=v.old,v.a,v.p,v.j
OUT=v.ROOT/'runs/pal57_meta_mqal'; METHODS=tuple('PAL57-'+x for x in 'ABCDEFGHIJ'); BUDGETS=(5,10,15,20,25,30,40)

def subset(m,ids):
    return Manifest(tuple(m.paths[i] for i in ids),m.labels[ids],None if m.morphology is None else m.morphology[ids])
def tensor(x,device,dtype=torch.float32): return torch.as_tensor(x,device=device,dtype=dtype)
def head_features(path,variant,manifest,ids,proto,device):
    model=a.p47.make_model(a.al,variant,proto['backend'],False).to(device)
    a.al.load_weights(model,path/'best.pt',device); model.eval()
    h,z=old.infer(path,variant,manifest,np.asarray(ids),proto,device,model)
    head=model.classifier if variant=='true_morph' else model.fc
    import copy
    head=copy.deepcopy(head).float().eval(); del model
    return h,z,head

def signals(h,z,hl,zm):
    ps=j.softmax(z); ent=-(ps*np.log(np.maximum(ps,1e-12))).sum(1)/np.log(ps.shape[1])
    hn=h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-12); ln=hl/np.maximum(np.linalg.norm(hl,axis=1,keepdims=True),1e-12)
    # nearest labeled cosine distance, chunked to limit memory
    d=np.concatenate([1-(hn[i:i+256]@ln.T).max(1) for i in range(0,len(h),256)])
    if zm is None: m=np.zeros(len(h)); q=ps[:,7]*(1-ps[:,7])
    else:
        pt=j.softmax(zm); mid=(ps+pt)/2
        m=.5*((ps*np.log(np.maximum(ps,1e-12)/np.maximum(mid,1e-12))).sum(1)+(pt*np.log(np.maximum(pt,1e-12)/np.maximum(mid,1e-12))).sum(1)); q=np.abs(ps[:,7]-pt[:,7])
    raw=np.column_stack((ent,d,m,q)); return np.column_stack([j.rank01(x) for x in raw.T]),raw

def evaluate(path,manifest,proto,device):
    _,z,_=head_features(path,'rgb',manifest,np.arange(len(manifest)),proto,device); prob=j.softmax(z)
    metrics,_=classify(manifest.labels,prob); metrics.update(bag_metrics(manifest.labels,prob,bag_sizes=proto['bag_sizes'],rates=proto['bag_rates'],repetitions=proto['bag_repetitions'],seed=2026))
    return metrics,prob

def run(seed,method,info,proto,ctx,data,meta_data,device,max_budget,args):
    initial,first,parent,shared,record=info; branch=OUT/f'seed_{seed}'/method; branch.mkdir(parents=True,exist_ok=True)
    previous=v.read(parent/'acquisition.json')['labeled_indices']; before=5; rows=[dict(first,method=method,origin='shared_PAL50_prefix')]; ema=None; net=None; opt=None
    mode={'E':'global','F':'context','G':'sample','H':'context','I':'context','J':'context'}.get(method[-1]); kind=method[-1]
    if mode:
        torch.manual_seed(seed); net=meta.WeightNet(mode).to(device); opt=torch.optim.Adam(net.parameters(),lr=args.meta_lr)
    for budget in BUDGETS[1:]:
        if budget>max_budget: break
        path=branch/f'single_{budget}pct'; path.mkdir(exist_ok=True); start=time.perf_counter(); target=parent/'target_rgb'; k=round(len(data['rgb'][0])*budget/100)-len(previous); pool=a.al.complement(len(data['rgb'][0]),previous)
        cc=dict(ctx,case=method); f=path/'acquisition.json'; statefile=path/'meta_state.pt'; teacher=None; aux=0.
        if f.exists():
            q=v.read(f); v.require(v.read(path/'acquisition_digest.json')['sha256']==v.sha(f),'acquisition digest mismatch'); v.require(q['metadata']['parent']==a.parent_binding(target),'parent mismatch'); v.require(q['metadata']['context']==cc,'context mismatch')
            v.require(v.sha(path/'acquisition_state.npz')==q['artifact_sha256'],'state mismatch')
            if mode:
                v.require(v.sha(statefile)==q['meta_sha256'],'meta state mismatch'); saved=torch.load(statefile,map_location=device,weights_only=True); net.load_state_dict(saved['net']); opt.load_state_dict(saved['optimizer'])
            ema=q.get('ema'); aux=q['aux_training_seconds']
        else:
            if kind not in ('A','I'):
                teacher=shared if before==5 else branch/f'teacher_{before}pct'
                if before!=5:
                    r=p.train(teacher,'true_morph',previous,seed,before,proto,dict(cc,role='teacher'),{'target':a.parent_binding(target)},data,device); aux=r['metrics']['training_seconds']
                v.require(v.read(teacher/'selection.json')['labeled_indices']==previous,'teacher labels mismatch')
            t=time.perf_counter(); h,z,head=head_features(target,'rgb',data['rgb'][0],pool,proto,device)
            hm=zm=None; history=[]; weights=None; score=None; cand=pool; state=None
            if kind=='A': got,diag=j.badge.select(pool,h,z,k,seed+10007*budget,device=device)
            else:
                if teacher: hm,zm,mhead=head_features(teacher,'true_morph',data['morph'][0],pool,proto,device)
                if kind=='B':
                    base,_=j.upstream_score(v.ROOT,j.softmax(z),j.softmax(zm)); got,diag,score,_,cand=j.select(j.METHODS[2],pool,h,hm,z,zm,base,k,seed+10007*budget,device)
                else:
                    hl,_,_=head_features(target,'rgb',data['rgb'][0],previous,proto,device); scores,raw=signals(h,z,hl,zm)
                    mv=meta_data['rgb']; hv,zv,_=head_features(target,'rgb',mv,np.arange(len(mv)),proto,device); pv=j.softmax(zv); y=mv.labels
                    f1=classify(y,pv)[0]['macro_f1']/100; bgs=meta.bags(y,seed+budget); err=float(np.mean([abs(pv[ix,7].mean()-(y[ix]==7).mean()) for ix in bgs])); reliability=0.
                    if teacher:
                        hmv,zmv,_=head_features(teacher,'true_morph',meta_data['morph'],np.arange(len(mv)),proto,device); ptv=j.softmax(zmv); reliability=float(np.clip(.5+(classify(y,ptv)[0]['macro_f1']/100-f1),0,1))
                    state=np.array([raw[:,0].mean(),raw[:,1].mean()/2,raw[:,2].mean(),reliability,f1,err,before/100],np.float32)
                    if kind=='C': weights=np.interp(before,[5,20,40],[.35,.25,.15]),np.interp(before,[5,20,40],[.4,.25,.15]),.2,0.; weights=np.array(weights); weights[3]=1-weights[:3].sum()
                    elif kind=='D':
                        signal=np.array([state[0],state[1],state[2]*reliability, min(1.,err/.01)]); ema=signal if ema is None else .9*np.asarray(ema)+.1*signal; weights=np.exp((ema-np.max(ema))/.5); weights/=weights.sum()
                    else:
                        rng=np.random.default_rng(seed+10007*budget); ix=np.sort(rng.choice(len(pool),min(args.candidates,len(pool)),False)); li=np.sort(rng.choice(len(previous),min(512,len(previous)),False)); mask=tensor([True,True,kind!='I',True],device,torch.bool)
                        teacher_probs=j.softmax(zm if teacher else z); heads=[(head,tensor(h[ix],device),tensor(hl[li],device),tensor(data['rgb'][0].labels[np.asarray(previous)[li]],device,torch.long),tensor(hv,device),tensor(teacher_probs[ix],device))]
                        if teacher:
                            hml,_,_=head_features(teacher,'true_morph',data['morph'][0],np.asarray(previous)[li],proto,device); heads.append((mhead,tensor(hm[ix],device),tensor(hml,device),heads[0][3],tensor(hmv,device),tensor(teacher_probs[ix],device)))
                        st=tensor(state,device); sc=tensor(scores,device); history=meta.optimize(net,st,sc[ix],heads,tensor(y,device,torch.long),[tensor(b,device,torch.long) for b in bgs],mask,steps=args.meta_steps,lr=args.meta_lr,virtual_lr=args.virtual_lr,confidence=args.confidence,cls=kind!='J',quant=kind!='H',optimizer=opt)
                        with torch.no_grad(): weights=net(st,sc,mask).cpu().numpy()
                        torch.save({'net':net.state_dict(),'optimizer':opt.state_dict()},statefile)
                    score=(scores*weights).sum(1); ci=j.shortlist(pool,score,k); cand=pool[ci]; got,diag=j.badge.select(cand,h[ci],z[ci],k,seed+10007*budget,device=device)
            got=np.asarray(got,dtype=int).tolist(); v.require(len(got)==len(set(got))==k and set(got)<=set(pool.tolist()),'invalid acquisition')
            np.savez_compressed(path/'acquisition_state.npz',pool=pool,candidates=cand,score=np.array([]) if score is None else score,weights=np.array([]) if weights is None else weights,state=np.array([]) if state is None else state)
            q=dict(metadata=dict(parent=a.parent_binding(target),context=cc,teacher=a.parent_binding(teacher) if teacher else None),initial_indices=initial,queried_indices=got,labeled_indices=previous+got,diagnostics=dict(total_acquisition_seconds=time.perf_counter()-t,**diag),aux_training_seconds=aux,ema=None if ema is None else np.asarray(ema).tolist(),meta_history=history,artifact_sha256=v.sha(path/'acquisition_state.npz'),meta_sha256=v.sha(statefile) if mode else None)
            a.al.atomic_json(v.prev.plain(q),f); a.al.atomic_json({'sha256':v.sha(f)},path/'acquisition_digest.json')
        v.require(q['labeled_indices']==previous+q['queried_indices'] and len(q['queried_indices'])==len(set(q['queried_indices']))==k and set(q['queried_indices'])<=set(pool.tolist()),'invalid lineage')
        r=p.train(path/'target_rgb','rgb',q['labeled_indices'],seed,budget,proto,cc,{'acquisition_sha256':v.sha(f)},data,device)
        row=p.row(seed,method,budget,path/'target_rgb',r,q,0.,aux,False); row['origin']='PAL57_development'; rows.append(row); v.prev.csv_write(branch/'curve.csv',rows)
        previous=q['labeled_indices']; parent=path; before=budget; print('[PAL57]',seed,method,budget,row.get('val_macro_f1'),flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',nargs='+',type=int,choices=j.SEEDS,default=list(j.SEEDS)); ap.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS)); ap.add_argument('--max-budget',type=int,choices=BUDGETS[1:],default=40); ap.add_argument('--meta-steps',type=int,default=10); ap.add_argument('--candidates',type=int,default=1024); ap.add_argument('--meta-lr',type=float,default=.001); ap.add_argument('--virtual-lr',type=float,default=.001); ap.add_argument('--confidence',type=float,default=.8); ap.add_argument('--dry-run',action='store_true'); ap.add_argument('--test-only',action='store_true'); args=ap.parse_args()
    if args.meta_steps<1 or args.candidates<1 or not 0<=args.confidence<=1 or min(args.meta_lr,args.virtual_lr)<=0: ap.error('invalid meta hyperparameters')
    proto,src,base,data,device=v.load(args.dry_run); val=data['rgb'][1]; ids=np.arange(len(val)); _,mi=train_test_split(ids,test_size=.5,random_state=5701,stratify=val.labels); mi=np.sort(mi); md={k:subset(x[1],mi) for k,x in data.items()}
    ctx=dict(base,pal57_version='1.0',pal57_budgets=list(BUDGETS),pal57_methods=list(METHODS),meta_ids=mi.tolist(),meta_config={k:getattr(args,k) for k in ('meta_steps','candidates','meta_lr','virtual_lr','confidence')},pal57_code={n:v.sha(Path(__file__).with_name(n)) for n in ('run_pal57.py','pal57_meta.py')},evaluation='development_full_val_not_independent; test separate')
    ctx=v.prev.plain(ctx)
    infos={s:old.prefix(s,proto,src,ctx,data) for s in args.seeds}; print('[PLAN]',args.seeds,args.methods,BUDGETS,'meta size',len(mi),flush=True)
    if args.dry_run:return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); f=OUT/'provenance.json'
        if f.exists():v.require(v.read(f)==ctx,'provenance mismatch')
        else:a.al.atomic_json(ctx,f)
        if args.test_only:
            _,_,_,test,_=p.setup(False); plan=[(s,m,5,infos[s][2]/'target_rgb') for s in args.seeds for m in args.methods]+[(s,m,b,OUT/f'seed_{s}'/m/f'single_{b}pct'/'target_rgb') for s in args.seeds for m in args.methods for b in BUDGETS[1:] if b<=args.max_budget]; v.require(all((x[3]/'result.json').exists() for x in plan),'complete all requested stages before test'); lockfile=OUT/'test_lock.json'; record={'plan':[[s,m,b,a.parent_binding(path)] for s,m,b,path in plan],'provenance':v.sha(f)}; v.require(not lockfile.exists() or v.read(lockfile)==record,'test plan locked'); a.al.atomic_json(record,lockfile)
            for s,m,b,path in plan:
                metrics,prob=evaluate(path,test,proto,device); dest=OUT/'test'/f'seed_{s}'/m/f'single_{b}pct'; dest.mkdir(parents=True,exist_ok=True); np.savez_compressed(dest/'test_predictions.npz',y_true=test.labels,probabilities=prob); a.al.atomic_json(metrics,dest/'test_metrics.json')
            return
        v.require(not (OUT/'test_lock.json').exists(),'test already opened; development locked')
        for s in args.seeds:
            for m in args.methods:run(s,m,infos[s],proto,ctx,data,md,device,args.max_budget,args)
if __name__=='__main__':main()
