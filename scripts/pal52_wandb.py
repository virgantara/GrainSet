"""Optional W&B trajectory tracking. Never affects query policy; local CSV is authoritative."""
import hashlib, os, warnings
from pathlib import Path

class Tracker:
    def __init__(self, mode, project, entity, cohort, out, seed, method, digest):
        self.run=None; self.mode=mode; self.sent=set(); self.last=-1; self.wb=None
        self.seed=seed; self.method=method
        if mode=="disabled": return
        try:
            import wandb
            self.wb=wandb
            rid=hashlib.sha256(f"{digest}:{seed}:{method}".encode()).hexdigest()[:24]
            # Offline segments are distinct; the durable CSV remains the single source of truth.
            if mode=="offline":
                import uuid
                rid += "-" + uuid.uuid4().hex[:8]
            kw=dict(project=project,mode=mode,id=rid,name=f"{method}-s{seed}",
                    group=f"{out.name}/{cohort}",job_type="trajectory",
                    dir=str(out),config=dict(seed=seed,method=method,cohort=cohort,protocol_sha256=digest))
            if entity: kw["entity"]=entity
            if mode=="online":kw["resume"]="allow"
            self.run=wandb.init(**kw)
            self.run.define_metric("budget_pct")
            self.run.define_metric("val/*",step_metric="budget_pct")
            self.run.define_metric("cost/*",step_metric="budget_pct")
            self.run.define_metric("acquisition/*",step_metric="budget_pct")
            self.last=int(self.run.summary.get("last_budget_logged", -1))
        except Exception as exc:
            warnings.warn(f"W&B unavailable; local outputs unaffected: {type(exc).__name__}: {exc}")
            self.run=None

    def log(self,row):
        if self.run is None: return
        try:
            b=int(row["label_pct"])
            if b in self.sent or b<=self.last:return
            values={"budget_pct":b}
            for k,v in row.items():
                if k.startswith("val_"):
                    try:values["val/"+k[4:]]=float(v)
                    except (ValueError,TypeError):pass
                elif k in ("training_seconds","warmup_seconds","aux_training_seconds","total_acquisition_seconds"):
                    values["cost/"+k]=float(v)
                elif k in ("query_count","quantification_count","labeled_count","rho_selected","actual_quantification_fraction"):
                    try:values["acquisition/"+k]=float(v)
                    except (ValueError,TypeError):pass
            self.run.log(values)
            self.run.summary["last_budget_logged"]=b
            self.sent.add(b); self.last=b
        except Exception as exc:
            warnings.warn(f"W&B log error; continuing local experiment: {exc}")
    def finish(self):
        if self.run:
            try:self.run.finish()
            except Exception as exc:warnings.warn(f"W&B finish error: {exc}")
