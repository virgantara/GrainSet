#!/usr/bin/env python3
"""Small evidence archive for sharing: no checkpoints, images or pool NPZ arrays."""
import argparse
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--experiment',choices=('pal51_dev','pal52_frozen'),default='pal51_dev');args=ap.parse_args()
    src=ROOT/'runs'/args.experiment
    if not (src/'summary.csv').is_file():raise FileNotFoundError(src/'summary.csv')
    files=[f for f in src.rglob('*') if f.is_file() and f.suffix in ('.csv','.json') and
           (not f.name.endswith('.tmp'))]
    files+=list((ROOT/'logs'/('pal51' if args.experiment=='pal51_dev' else 'pal52')).glob('*.log'))
    files+=[f for f in (ROOT/'scripts').glob('pal51_*.py')]+[ROOT/'scripts'/x for x in ('run_pal51.py','run_pal52.py','report_pal51.py','report_pal52.py','evaluate_pal52.py','run_pal51_serial.sh','pal50_final_lock.json')]
    out=ROOT/(args.experiment.upper()+'_ANALYSIS_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.zip')
    with ZipFile(out,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(set(files)):
            if f.is_file():z.write(f,f.relative_to(ROOT))
    print(out,out.stat().st_size,'bytes')
    print('Keep local original checkpoints and NPZ artifacts for audit and later evaluation.')
if __name__=='__main__':main()
