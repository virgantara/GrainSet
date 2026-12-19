"""Pin and execute author BADGE initializer and author-endorsed Google k-center greedy."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path(__file__).with_name("pal53_upstream_lock.json")
REPOS = {
    "badge": ("JordanAsh/badge", ROOT / "external/badge"),
    "coreset": ("ozansener/active_learning_coreset", ROOT / "external/coreset"),
    "google": ("google/active-learning", ROOT / "external/google-active-learning"),
}


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def remote_name(url: str) -> str:
    cleaned = re.sub(
        r"^(https?://github\.com/|git@github\.com:|ssh://git@github\.com/)",
        "",
        url.strip(),
    )
    return re.sub(r"\.git$", "", cleaned).lower()


def badge_file(root: Path) -> Path:
    items = []
    for f in sorted((root / "query_strategies").glob("*.py")):
        tree = ast.parse(f.read_text())
        has_init_centers = any(
            isinstance(n, ast.FunctionDef) and n.name == "init_centers"
            for n in tree.body
        )
        has_badge_class = any(
            isinstance(n, ast.ClassDef) and n.name == "BadgeSampling"
            for n in tree.body
        )
        if has_init_centers and has_badge_class:
            items.append(f)

    require(
        len(items) == 1,
        "Could not uniquely locate original BadgeSampling/init_centers in author repository",
    )
    return items[0]


def snapshot() -> dict:
    result = {}
    for key, (name, root) in REPOS.items():
        require(root.is_dir(), f"Missing {root}; run install_pal53_sources.sh")
        remote = git(root, "remote", "get-url", "origin").decode().strip()
        require(remote_name(remote) == name.lower(), f"Wrong origin: {remote}")
        head = git(root, "rev-parse", "HEAD").decode().strip()

        if key == "badge":
            paths = [
                badge_file(root),
                root / "query_strategies/strategy.py",
                root / "README.md",
            ]
        elif key == "google":
            paths = [
                root / "sampling_methods/kcenter_greedy.py",
                root / "sampling_methods/sampling_def.py",
            ]
        else:
            paths = [root / "README.md"]

        files = {}
        for f in paths:
            rel = f.relative_to(root).as_posix()
            raw = f.read_bytes()
            require(raw == git(root, "show", f"HEAD:{rel}"), f"Modified source: {f}")
            files[rel] = sha(f)

        result[key] = dict(repo=name, commit=head, files=files)
    return result


def read_lock() -> dict:
    require(LOCK.exists(), "Missing source lock; run install_pal53_sources.sh")
    lock = json.loads(LOCK.read_text())
    require(
        lock == snapshot(),
        "Upstream commit or source changed; restore locked clones",
    )
    return lock


def pin() -> None:
    actual = snapshot()
    if LOCK.exists():
        require(
            json.loads(LOCK.read_text()) == actual,
            "Existing source lock differs; do not silently re-pin",
        )
    else:
        tmp = LOCK.with_suffix(".tmp")
        tmp.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        tmp.replace(LOCK)
    print(json.dumps(actual, indent=2))


def gradient_embedding(h: np.ndarray, z: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float32)
    z = np.asarray(z, dtype=np.float32)
    require(
        h.ndim == 2 and z.ndim == 2 and len(h) == len(z),
        "Invalid embeddings",
    )
    require(
        np.isfinite(h).all() and np.isfinite(z).all(),
        "Nonfinite embeddings",
    )

    exp = np.exp(z - z.max(axis=1, keepdims=True))
    p = exp / exp.sum(axis=1, keepdims=True)
    coeff = -p
    coeff[np.arange(len(z)), z.argmax(axis=1)] += 1

    out = np.empty((len(h), h.shape[1] * z.shape[1]), dtype=np.float32)
    for i in range(0, len(h), 256):
        end = min(i + 256, len(h))
        out[i:end] = (coeff[i:end, :, None] * h[i:end, None, :]).reshape(
            end - i, -1
        )
    return out


def badge_init(h: np.ndarray, z: np.ndarray, k: int) -> tuple[list[int], dict]:
    """Execute pinned author BADGE without its original training stack."""
    import scipy
    from scipy import stats
    from sklearn.metrics import pairwise_distances
    from sklearn.metrics.pairwise import euclidean_distances

    class Trap:
        @staticmethod
        def set_trace() -> None:
            raise RuntimeError("Original BADGE entered debugger; no fallback")

    f = badge_file(REPOS["badge"][1])
    tree = ast.parse(f.read_text())
    functions = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
    }
    fn = functions["init_centers"]

    ns = dict(
        np=np,
        stats=stats,
        scipy=scipy,
        pairwise_distances=pairwise_distances,
        euclidean_distances=euclidean_distances,
        math=math,
        random=random,
        pdb=Trap,
        time=time,
    )

    params = [x.arg for x in fn.args.args]

    if params == ["X1", "X2", "chosen", "chosen_list", "mu", "D2"]:
        # Current author implementation: exact factorized gradient-embedding distances.
        require("distance" in functions, "Missing upstream distance function")
        module = ast.Module(
            body=[functions["distance"], fn],
            type_ignores=[],
        )
        exec(compile(module, str(f), "exec"), ns)

        embs = np.asarray(h, dtype=np.float32)
        logits = np.asarray(z, dtype=np.float32)
        require(
            embs.ndim == 2
            and logits.ndim == 2
            and len(embs) == len(logits)
            and np.isfinite(embs).all()
            and np.isfinite(logits).all(),
            "Invalid BADGE inputs",
        )

        # Stable softmax using model predictions, not true labels.
        exp_z = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp_z / exp_z.sum(axis=1, keepdims=True)
        m = len(embs)

        # Same initialization as upstream BadgeSampling.query.
        mu = None
        D2 = None
        chosen = set()
        chosen_list = []

        emb_norms_square = np.sum(embs**2, axis=-1)
        max_inds = np.argmax(probs, axis=-1)

        probs = -1 * probs
        probs[np.arange(m), max_inds] += 1
        prob_norms_square = np.sum(probs**2, axis=-1)

        for i in range(int(k)):
            chosen, chosen_list, mu, D2 = ns["init_centers"](
                (probs, prob_norms_square),
                (embs, emb_norms_square),
                chosen,
                chosen_list,
                mu,
                D2,
            )
            require(
                len(chosen) == len(chosen_list) == i + 1,
                "Invalid BADGE selection progress",
            )

        return chosen_list, dict(
            implementation="author_factorized_upstream",
            feature_shape=list(embs.shape),
            coefficient_shape=list(probs.shape),
            virtual_gradient_shape=[m, embs.shape[1] * probs.shape[1]],
            dense_gradient_equivalent_bytes=int(
                m * embs.shape[1] * probs.shape[1] * 4
            ),
            factorized_embedding_bytes=int(
                embs.nbytes
                + probs.nbytes
                + emb_norms_square.nbytes
                + prob_norms_square.nbytes
            ),
        )

    elif len(params) == 2:
        # Compatibility with older author implementations and existing offline unit tests.
        module = ast.Module(body=[fn], type_ignores=[])
        exec(compile(module, str(f), "exec"), ns)

        g = gradient_embedding(h, z)
        ids = ns["init_centers"](g, int(k))

        return ids, dict(
            implementation="author_dense_upstream",
            gradient_shape=list(g.shape),
            gradient_bytes=int(g.nbytes),
        )

    else:
        raise RuntimeError(f"Unsupported upstream BADGE signature: {params}")


def core_init(
    h: np.ndarray, labeled: np.ndarray, k: int, seed: int
) -> tuple[list[int], dict]:
    root = REPOS["google"][1]
    sys.path.insert(0, str(root))
    mod = importlib.import_module("sampling_methods.kcenter_greedy")
    require(
        Path(mod.__file__).resolve()
        == (root / "sampling_methods/kcenter_greedy.py").resolve(),
        "Wrong Core-Set module",
    )

    class Identity:
        def transform(self, X: np.ndarray) -> np.ndarray:
            return X

    obj = mod.kCenterGreedy(h, np.zeros(len(h), dtype=np.int64), int(seed))
    ids = obj.select_batch_(Identity(), list(map(int, labeled)), int(k))
    return ids, dict(feature_shape=list(h.shape))


def select(
    method: str,
    ids: np.ndarray,
    h: np.ndarray,
    z: np.ndarray,
    labeled: np.ndarray,
    k: int,
    seed: int,
) -> tuple[list[int], dict]:
    require(
        len(ids) == len(h) == len(z) and len(set(ids.tolist())) == len(ids),
        "Bad feature rows",
    )
    require(
        np.isfinite(h).all() and np.isfinite(z).all(),
        "Nonfinite acquisition inputs",
    )
    require(
        len(set(labeled.tolist())) == len(labeled)
        and set(labeled.tolist()) <= set(ids.tolist()),
        "Invalid labeled indices",
    )

    mask = ~np.isin(ids, labeled)
    pool = ids[mask]
    require(0 < k <= len(pool), "Invalid query count")

    np.random.seed(seed)
    random.seed(seed)
    start = time.perf_counter()

    if method == "BADGE":
        idx, d = badge_init(h[mask], z[mask], k)
        source = pool
    elif method == "CoreSet":
        positions = np.flatnonzero(~mask)
        idx, d = core_init(h, positions, k, seed)
        source = ids
    else:
        raise ValueError(method)

    idx = np.asarray(idx)
    require(
        idx.ndim == 1
        and len(idx) == k
        and np.issubdtype(idx.dtype, np.integer)
        and (idx >= 0).all()
        and (idx < len(source)).all(),
        "Invalid upstream indices",
    )

    chosen = source[idx].tolist()
    require(
        len(set(chosen)) == k and set(chosen) <= set(pool.tolist()),
        "Upstream returned duplicate/labeled/out-of-pool samples; no fallback",
    )

    d.update(selector_seconds=time.perf_counter() - start, query_seed=seed)
    return chosen, d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--method", choices=("BADGE", "CoreSet"))
    ap.add_argument("--count", type=int)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    if args.pin:
        pin()
        return

    read_lock()

    if args.input is None:
        rng = np.random.default_rng(1)
        ids = np.arange(96)
        h = rng.normal(size=(96, 16)).astype(np.float32)
        z = rng.normal(size=(96, 8)).astype(np.float32)
        for method in ("BADGE", "CoreSet"):
            x, _ = select(method, ids, h, z, ids[:5], 10, 45)
            y, _ = select(method, ids, h, z, ids[:5], 10, 45)
            require(x == y, f"{method} deterministic smoke failed")
            print("[PASS]", method, x, flush=True)
        return

    with np.load(args.input, allow_pickle=False) as ar:
        q, d = select(
            args.method,
            ar["indices"],
            ar["features"],
            ar["logits"],
            ar["labeled"],
            args.count,
            args.seed,
        )
    args.output.write_text(json.dumps(dict(queried_indices=q, diagnostics=d)))


if __name__ == "__main__":
    main()
