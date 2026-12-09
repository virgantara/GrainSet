#!/usr/bin/env python3
"""Install the supplied unchanged snapshot only if every locked file matches."""
import hashlib, json, sys, tempfile, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
lock=json.loads((ROOT/'scripts/oo4al_upstream_lock.json').read_text())
repo=ROOT/'external/OO4AL'
if repo.exists():
    sys.path.insert(0,str(ROOT/'src'))
    from al.oo4al_upstream import provenance
    print('[PASS] Existing OO4AL retained:', provenance())
else:
    repo.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(sys.argv[1]) as z, tempfile.TemporaryDirectory(dir=repo.parent) as tmp:
        stage=Path(tmp)/'OO4AL'; stage.mkdir()
        for rel, expected in lock['sha256'].items():
            data=z.read('OO4AL-main/'+rel)
            if hashlib.sha256(data).hexdigest()!=expected:
                raise RuntimeError(f'Archive hash mismatch: {rel}')
            p=stage/rel; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(data)
        stage.rename(repo)
    print(f'[PASS] Installed {len(lock["sha256"])} unchanged snapshot files at {repo}; Git commit recorded, not independently verified.')
