"""PAL59 / PASS-AL math (NumPy only): purity-aware audit sampling and stopping.

e(pi) = -pi*m + (1-pi)*f   signed purity error of the committee's soft impurity count at impurity rate pi
m = E[1-q | impurity], f = E[q | not impurity], q = committee probability of class IM
Audit labels are drawn WITH replacement from w ~ (1-eps)*sqrt(q(1-q)) + eps*uniform; inverse-probability
weights estimate m and f on the unlabeled pool. Stop when |e|+z*SE <= kappa*sqrt(pi(1-pi)/grains) for every pi.
"""
import numpy as np

VERSION = "pal59_pass_v1"
IM = 7
PI = np.array([.01, .02, .05, .10])
MIN_AUDIT, MIN_IM = 50, 5      # below this the normal approximation is not used and the rule cannot stop
METHODS = {"PAL59-BADGE-K1": ("coarse", 1), "PAL59-FIXED-K3": ("fixed", 3), "PAL59-PASS-K3": ("fixed", 3), "PAL59-CASC-K3": ("fixed", 3)}
PILOT = ("PAL59-FIXED-K3", "PAL59-PASS-K3", "PAL59-CASC-K3")


def error_curve(m, f):
    return -PI * np.asarray(m)[..., None] + (1 - PI) * np.asarray(f)[..., None]


def limit_curve(grains, kappa):
    return kappa * np.sqrt(PI * (1 - PI) / grains)


def true_ratio(q, is_im, limit):
    """Worst |error|/limit when all labels are known (validation diagnostic only)."""
    return float((np.abs(error_curve((1 - q[is_im]).mean(), q[~is_im].mean())) / limit).max())


def proposal(q, eps):
    base = np.sqrt(q * (1 - q)) + 1e-12
    return (1 - eps) * base / base.sum() + eps / len(q)


def certificate(q, w, draws, is_im, limit, z):
    """draws: pool positions incl. repeats; is_im: their revealed labels. Returns a JSON-ready dict."""
    q, k = np.asarray(q, np.float64), len(draws); y = np.asarray(is_im, bool); v = 1 / (len(q) * w[draws]); qi = q[draws]
    a, b = y * (1 - qi) * v, (~y) * qi * v; A, F = a.mean(), b.mean()
    n1 = float(np.clip(q.mean() + A - F, .005, .5)); n0 = 1 - n1; e = error_curve(A / n1, F / n0)
    ga = -PI * (1 / n1 - A / n1**2) + (1 - PI) * F / n0**2; gf = -PI * A / n1**2 + (1 - PI) * (1 / n0 - F / n0**2)
    var = (ga**2 * a.var(ddof=1) + gf**2 * b.var(ddof=1) + 2 * ga * gf * ((a * b).mean() - A * F)) / k if k > 1 else np.full(len(PI), np.inf)
    ub = np.abs(e) + z * np.sqrt(np.maximum(var, 0)); ratio = float((ub / limit).max())
    usable = bool(k >= MIN_AUDIT and y.sum() >= MIN_IM)
    return dict(draws=k, unique=int(len(set(np.asarray(draws).tolist()))), impurity_draws=int(y.sum()), missed_mass=float(A / n1), false_mass=float(F / n0),
                estimated_error_pp=(100 * e).tolist(), upper_bound_pp=(100 * ub).tolist(), worst_ratio=ratio if np.isfinite(ratio) else None,
                usable=usable, stop=bool(usable and ratio <= 1))


def defect_view(h, p):
    """Cascade stage 2: BADGE gradient of the damage-type decision (classes 1-6), scaled by P(damaged)."""
    s = np.asarray(p, np.float64)[:, 1:IM]; mass = s.sum(1); z = np.full((len(s), 8), -700.)
    z[:, 1:IM] = np.log(np.maximum(s / np.maximum(mass, 1e-300)[:, None], 1e-300))
    return np.asarray(h, np.float64) * mass[:, None], z
