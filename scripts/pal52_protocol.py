"""Frozen PAL52 experimental design, independent of GPU dependencies."""
from pathlib import Path
import math

VERSION = "pal52_decay_confirmatory_v2"
CANDIDATE = "MQAL-Decay"
COHORTS = {"pal50": (45,46,47,48,49), "fresh": (61,62,63,64,65)}
BUDGETS = (5,10,20,30,40)
DECAY = {10:.25, 20:.10, 30:.05, 40:0.}
SOTA = ("UHerding","TypiClust","TAILOR","RMS")
COMPARISON = ("Random","Margin",*SOTA,"MQAL-Lite","MQAL-Full",CANDIDATE)
ABLATION = ("MQAL-Full","Full-RMS","Full-FusionFirst-Fisher","Full-FusionFirst-RMS",CANDIDATE)
ALL = tuple(dict.fromkeys((*COMPARISON,*ABLATION)))
REUSE_MAP = {m:m for m in ALL if m not in (CANDIDATE,"Full-FusionFirst-RMS")}
REUSE_MAP["Full-FusionFirst-Fisher"] = "Full-FusionFirst"
FRESH_PREFIX = {CANDIDATE:("MQAL-Full",10),"Full-FusionFirst-RMS":("Full-FusionFirst-Fisher",5)}
ROOT = Path(__file__).resolve().parents[1]

def output_dir(cohort, reuse):
    if reuse and cohort != "pal50":
        raise ValueError("PAL50 reuse applies exclusively to seeds 45–49.")
    return ROOT / "runs" / ("pal52_final_reuse" if reuse else
                            "pal52_final_fresh" if cohort=="fresh" else "pal52_final")

def cases(group):
    return ALL if group=="all" else COMPARISON if group=="comparison" else ABLATION

def expected_q(k, rho):
    return k-math.floor((1-rho)*k)

def requested_budget(max_budget):
    return [b for b in BUDGETS if b<=max_budget]
