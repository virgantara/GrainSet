#!/usr/bin/env python3
"""Add-only W&B monitoring for PAL51; training runs in the unchanged PAL51 process."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs'/'pal51_dev'
LOG=ROOT/'logs'/'pal51_wandb'
GROUPS={
    'A':('Full-FusionFirst-RMS','Full-FusionFirst-Fisher','Full-RMS','MQAL-Full'),
    'B':('Full-RMS','MQAL-Full','MQAL-Decay','MQAL-AdaptiveQ'),
    'C':('MQAL-Full','MQAL-AdaptiveQ','MQAL-AdaptiveSwitch','AMQAL'),
    'M':('Full-RMS','Full-FusionFirst-RMS','Morph-Always-RMS'),
}
BUDGETS=(5,10,20,30,40)
SEEDS=(51,52,53)
TRAIN=re.compile(r'^\[TRAIN\] (.+) (rgb|morph_only|true_morph) labels=(\d+) patience=(\d+)')
NUM=r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?'
EPOCH=re.compile(r'\bepoch\s+(\d+)/(\d+)\s+train_loss=('+NUM+r')\s+val_top1=('+NUM+r')\s+val_top2=('+NUM+r')\s+val_macro_f1=('+NUM+r')\s+best_epoch=(\d+)')
STAGE_METRICS=('val_macro_f1','val_top1','val_top2','val_balanced_accuracy','val_recall_im',
 'val_impurity_mae_pp_soft','val_impurity_mae_pp_hard','val_im_brier','val_im_ece_pp','val_multiclass_ece_pp',
 'labeled_count','best_epoch','training_seconds','training_peak_allocated_bytes','training_peak_reserved_bytes')
COST_METRICS=('warmup_seconds','aux_training_seconds','total_acquisition_seconds','training_seconds','gate_seconds')

def fingerprint():
    return hashlib.sha256(b''.join((ROOT/'scripts'/f).read_bytes() for f in
      ('run_pal51.py','pal51_policy.py','run_pal50_final.py','pal50_final_lock.json'))).hexdigest()

def load(path):
    if not path.is_file():return None
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None

def finite(value):
    if isinstance(value,bool) or value is None or value=='':return None
    try:
        v=float(value)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None

def scalars(prefix,source,keys):
    out={}
    for k in keys:
        v=finite(source.get(k))
        if v is not None:out[prefix+k]=v
    return out

def epoch_context(path,rep):
    """Use semantic stage names, never send absolute local paths to W&B."""
    p=Path(path)
    if 'warmup' in p.parts:return 'warmup_2pct_'+rep
    if p.parent.name=='initial_gate':return 'gate_2pct_'+rep
    if re.fullmatch(r'gate_\d+pct',p.parent.name):return p.parent.name+'_'+rep
    if p.name=='target_rgb':
        m=re.search(r'(\d+)pct',p.parent.name)
        return 'target_'+m.group(1)+'pct' if m else 'target_rgb'
    if 'selector' in p.name:
        m=re.search(r'(\d+)pct',p.name)
        return ('selector_'+m.group(1)+'pct_' if m else 'selector_')+rep
    return 'other_'+rep

def first_path(seed,case):
    shared=OUT/f'seed_{seed}'/'shared'
    if case in GROUPS['A'][:2]:rep='true_morph'
    elif case in ('MQAL-AdaptiveSwitch','AMQAL'):
        gate=load(shared/'initial_gate'/'gate.json')
        if not gate:return None
        rep=gate['representation']
        if rep not in ('true_morph','morph_only'):return None
    else:rep='morph_only'
    return shared/(rep+'_margin_5pct')

def stage_records(seed,case,budget):
    path=first_path(seed,case) if budget==5 else OUT/f'seed_{seed}'/case/f'single_{budget}pct'
    if path is None:return None
    r=load(path/'target_rgb'/'result.json');q=load(path/'acquisition.json')
    if not r or not q or r.get('metrics',{}).get('seed')!=seed or r['metrics'].get('label_pct')!=budget:return None
    return r,q,path

def stage_payload(seed,case,budget):
    rec=stage_records(seed,case,budget)
    if rec is None:return None
    r,q,_=rec;d=q.get('diagnostics',{});meta=q.get('metadata',{})
    ids=q.get('queried_indices',[]);nq=len(q.get('quantification_indices',[]))
    rep=meta.get('representation',meta.get('acquisition_model',''))
    payload={'budget_pct':budget,**scalars('stage/',r['metrics'],STAGE_METRICS),
       'acquisition/query_count':len(ids),'acquisition/fisher_count':nq,
       'acquisition/fisher_fraction':nq/len(ids) if ids else 0.,
       'acquisition/selected_quota':float(d.get('rho_selected',meta.get('params',{}).get('rho',0.))),
       'acquisition/representation':rep,'acquisition/representation_fusion':int(rep=='true_morph'),
       **scalars('acquisition/',d,('proxy_variance_before','proxy_variance_after_all','proxy_variance_after_classification',
           'total_acquisition_seconds','inference_seconds','labeled_inference_seconds','head_fit_seconds','quantification_seconds'))}
    for candidate in d.get('candidates',[]):
        value=finite(candidate.get('gain_vs_rms'))
        if value is not None:payload[f'acquisition/gain_q{round(100*candidate["rho"])}']=value
    if 'quota_reason' in d:payload['acquisition/quota_reason']=d['quota_reason']
    if case in ('AMQAL','MQAL-AdaptiveSwitch'):
        base=OUT/f'seed_{seed}'
        gate_path=(base/'shared'/'initial_gate') if budget==5 else (base/case/f'gate_{BUDGETS[BUDGETS.index(budget)-1]}pct')
        gate=load(gate_path/'gate.json')
        if gate:
            payload.update(scalars('gate/',gate,('morph_f1','fusion_f1','gate_seconds')))
            payload['gate/reason']=gate['reason']
    return payload

class Monitor:
    def __init__(self,run,seed,case,max_budget):
        self.run=run;self.seed=seed;self.case=case;self.max_budget=max_budget
        self.context=None;self.failed=False;self.last_poll=0.
        # Online resume stores stage keys; offline session may log all available stages.
        self.seen=set(run.summary.get('pal51_logged_budgets',[]) or [])
        self.cost_seen=set(run.summary.get('pal51_cost_budgets',[]) or [])
        self.defined=set()
        run.define_metric('budget_pct')
        for prefix in ('stage/*','acquisition/*','gate/*','cost/*'):
            run.define_metric(prefix,step_metric='budget_pct')

    def warn(self,exc):
        if not self.failed:print('[W&B WARNING] Telemetry stopped; PAL51 training continues. Local outputs remain authoritative:',type(exc).__name__,file=sys.stderr,flush=True)
        self.failed=True

    def log(self,payload):
        if self.failed:return False
        try:self.run.log(payload);return True
        except Exception as exc:self.warn(exc);return False

    def summary(self,key,value):
        try:
            if not self.failed:self.run.summary[key]=value
        except Exception as exc:self.warn(exc)

    def line(self,line):
        tr=TRAIN.match(line)
        if tr:
            self.context=epoch_context(tr.group(1),tr.group(2))
            self.labels=int(tr.group(3))
        ep=EPOCH.search(line)
        if ep and self.context and not self.failed:
            key='epoch/'+self.context
            if key not in self.defined:
                try:
                    self.run.define_metric(key+'/epoch')
                    self.run.define_metric(key+'/*',step_metric=key+'/epoch')
                    self.defined.add(key)
                except Exception as exc:self.warn(exc)
            self.log({key+'/epoch':int(ep.group(1)),key+'/max_epochs':int(ep.group(2)),key+'/train_loss':float(ep.group(3)),
                      key+'/val_top1':float(ep.group(4)),key+'/val_top2':float(ep.group(5)),
                      key+'/val_macro_f1':float(ep.group(6)),key+'/best_epoch':int(ep.group(7)),key+'/labels':self.labels})
        self.poll()

    def poll(self,force=False):
        if self.failed or (not force and time.monotonic()-self.last_poll<3.):return
        self.last_poll=time.monotonic()
        for budget in BUDGETS:
            if budget>self.max_budget or budget in self.seen:continue
            row=stage_payload(self.seed,self.case,budget)
            if row is not None and self.log(row):
                self.seen.add(budget);self.summary('pal51_logged_budgets',sorted(self.seen))

    def finalize(self,exit_code):
        self.poll(True)
        path=OUT/f'seed_{self.seed}'/self.case
        curve=path/'curve.csv'
        if curve.is_file():
            with curve.open(newline='') as f:
                for row in csv.DictReader(f):
                    n=int(row['label_pct'])
                    if n>self.max_budget or n in self.cost_seen:continue
                    vals=scalars('cost/',row,COST_METRICS)
                    if self.log({'budget_pct':n,**vals}):
                        self.cost_seen.add(n);self.summary('pal51_cost_budgets',sorted(self.cost_seen))
        integrated=OUT/'integrated.csv'
        if integrated.is_file():
            with integrated.open(newline='') as f:
                for row in csv.DictReader(f):
                    if int(row['seed'])!=self.seed or row['method']!=self.case:continue
                    if int(row['interval'].split('-')[-1])>self.max_budget:continue
                    for k,v in row.items():
                        if k.startswith('nAULC_') or k=='trajectory_seconds_excluding_cache_and_audit':
                            val=finite(v)
                            if val is not None:self.summary(row['interval']+'/'+k,val)
        completion=load(path/'completion.json')
        self.summary('completed_budgets',completion.get('completed_budgets',[]) if completion else [])
        self.summary('child_exit_code',exit_code)
        self.summary('monitor_status','completed' if exit_code==0 else 'interrupted_or_failed')

def child_env():
    env=os.environ.copy()
    # Original TAILOR/OO4AL dependencies must not create unrelated W&B runs.
    env['WANDB_MODE']='disabled';env.pop('WANDB_RUN_ID',None);env.pop('OUTPUT',None)
    for k,v in [('CUDA_VISIBLE_DEVICES','0'),('OMP_NUM_THREADS','4'),('OPENBLAS_NUM_THREADS','4'),('MKL_NUM_THREADS','4')]:env.setdefault(k,v)
    return env

def command(args,monitor=None,logpath=None):
    if monitor is None:
        return subprocess.run(args,cwd=ROOT,env=child_env()).returncode
    logpath.parent.mkdir(parents=True,exist_ok=True)
    with logpath.open('a',encoding='utf-8') as log:
        proc=subprocess.Popen(args,cwd=ROOT,env=child_env(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace',bufsize=1)
        try:
            for line in proc.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
                try:monitor.line(line)
                except Exception as exc:monitor.warn(exc)
            return proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            raise
        finally:
            proc.stdout.close()

def get_run(wandb,args,seed,case,max_budget):
    fp=fingerprint()
    # Same logical online run across pilot/full/resume. Offline sessions get distinct names/IDs
    # because offline W&B SDK resume is not supported.
    identity=f'{ROOT}|{fp}|{args.project}|{args.entity}|{seed}|{case}'
    runid=hashlib.sha256(identity.encode()).hexdigest()[:16]
    run_kwargs=dict(project=args.project,entity=args.entity,group=case,job_type='pal51-validation',mode=args.mode,
                    name=f'{case}-seed{seed}',tags=['PAL51',case,'validation'],
                    config=dict(method=case,seed=seed,initial_pct=2,planned_budgets=list(BUDGETS),protocol_sha256=fp,
                                target='RGB ResNet50',evaluation='validation-only'),
                    settings=wandb.Settings(console='off',disable_git=True),save_code=False,dir=str(LOG))
    if args.mode=='online':run_kwargs.update(id=runid,resume='allow')
    else:run_kwargs['name']+=f'-to{max_budget}-{int(time.time())}'
    return wandb.init(**run_kwargs)

def trajectory(wandb,args,seed,case,budget):
    run=get_run(wandb,args,seed,case,budget);rc=1
    try:
        monitor=Monitor(run,seed,case,budget)
        monitor.poll(True)
        if args.sync_existing:rc=0
        else:
            rc=command([sys.executable,'-u','scripts/run_pal51.py','--cases',case,'--seeds',str(seed),'--max-budget',str(budget)],
                       monitor,LOG/f'{case}_seed{seed}.log')
        try:monitor.finalize(rc)
        except Exception as exc:monitor.warn(exc)
    except KeyboardInterrupt:
        rc=130;raise
    finally:
        try:run.finish(exit_code=rc)
        except Exception as exc:print('[W&B WARNING] finish failed:',type(exc).__name__,file=sys.stderr)
    if rc:raise SystemExit(rc)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--through',choices=('A','B','C'),default='B');ap.add_argument('--groups',nargs='+',choices=GROUPS)
    ap.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS));ap.add_argument('--max-budget',choices=BUDGETS,type=int,default=40)
    ap.add_argument('--project',default=os.environ.get('WANDB_PROJECT','grainset-mqal-pal51'));ap.add_argument('--entity',default=os.environ.get('WANDB_ENTITY'))
    ap.add_argument('--mode',choices=('online','offline'),default='online')
    ap.add_argument('--skip-pilot',action='store_true');ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--sync-existing',action='store_true',help='send available stage metrics only; no training or recovered epoch history')
    args=ap.parse_args()
    if len(args.seeds)!=len(set(args.seeds)):ap.error('duplicate seeds')
    if args.sync_existing and args.dry_run:ap.error('choose sync-existing or dry-run')
    groups=args.groups or list('ABC'[:'ABC'.index(args.through)+1]);cases=list(dict.fromkeys(x for g in groups for x in GROUPS[g]))
    print('[MONITOR PLAN]',groups,cases,args.seeds,args.max_budget,'mode',args.mode,flush=True)
    if not args.sync_existing:
        rc=command([sys.executable,'-u','scripts/run_pal51.py','--groups',*groups,'--seeds',*map(str,args.seeds),'--max-budget',str(args.max_budget),'--dry-run'])
        if rc:raise SystemExit(rc)
    if args.dry_run:return
    try:import wandb
    except ImportError:raise SystemExit('Install wandb in grainset-env first: python -m pip install wandb')
    LOG.mkdir(parents=True,exist_ok=True);os.environ.setdefault('WANDB_INIT_TIMEOUT','60')
    # Additional wrapper lock; original PAL51 lock also protects each training invocation.
    import fcntl
    with (LOG/'.wrapper.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.sync_existing:
            for seed in args.seeds:
                for case in cases:
                    if (OUT/f'seed_{seed}'/case).is_dir():trajectory(wandb,args,seed,case,args.max_budget)
            return
        if not args.skip_pilot and args.max_budget>10:
            for case in cases:trajectory(wandb,args,args.seeds[0],case,10)
        done=set()
        for group in groups:
            for seed in args.seeds:
                for case in GROUPS[group]:
                    if (seed,case) not in done:
                        trajectory(wandb,args,seed,case,args.max_budget);done.add((seed,case))
            rc=command([sys.executable,'scripts/report_pal51.py','--seeds',*map(str,args.seeds)])
            if rc:raise SystemExit(rc)
    print('[DONE] W&B dashboard + original PAL51 CSV/JSON outputs')
if __name__=='__main__':main()
