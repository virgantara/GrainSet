#!/usr/bin/env python3
"""Verify uploaded-source hashes; if clones exist, also report Git provenance."""
import json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from al import tailor_upstream,upstream_geometry
repos={'uherding':'https://github.com/BorealisAI/uherding','TypiClust':'https://github.com/avihu111/TypiClust','TAILOR':'https://github.com/jifanz/TAILOR','SSAL':'https://github.com/FanSmale/SSAL'}
versions=dict(line.split() for line in (ROOT/'external/versions.txt').read_text().splitlines() if line.strip())
for name,url in repos.items():
    p=ROOT/'external'/name
    print(f'\n{name} | {url} | recorded commit={versions[name]}')
    if (p/'.git').exists():
        head=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
        origin=subprocess.check_output(['git','-C',str(p),'remote','get-url','origin'],text=True).strip()
        changes=subprocess.check_output(['git','-C',str(p),'status','--porcelain','--untracked-files=no'],text=True).strip()
        print(f'  HEAD={head} origin={origin}\n  tracked status={changes or "clean"}')
        if head!=versions[name] or changes: raise SystemExit(f'{name}: mismatch or changed tracked source')
        expected=url.split('github.com/')[1].lower()
        got=origin.replace('git@github.com:','https://github.com/').rstrip('/').removesuffix('.git').split('github.com/')[-1].lower()
        if got!=expected: raise SystemExit(f'{name}: unexpected remote origin')
    else:
        print('  .git missing: cannot independently prove Git commit; checking archived source bytes where locked.')
    if name=='TAILOR': print('  LOCK PASS',json.dumps(tailor_upstream.provenance()))
    elif name=='uherding': print('  LOCK PASS',json.dumps(upstream_geometry.provenance(upstream_geometry.UH)))
    elif name=='TypiClust': print('  LOCK PASS',json.dumps(upstream_geometry.provenance(upstream_geometry.TC)))
    else:
        cores=list(p.rglob('ssal.py')); print('  SSAL core files:',[str(x.relative_to(p)) for x in cores])
        if not cores: print('  BLOCKED: original selector not present; do not claim reproduction.')
