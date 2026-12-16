"""Tiny pickle cache so re-running the notebook does not re-solve every MILP."""
import pickle

from . import config as cfg


def cached(name, fn, recompute=False):
    """Return fn(), saved to results/cache/<name>_<year>[_quick].pkl after the first run."""
    tag = f"{name}_{cfg.DELIVERY_YEAR}{'_quick' if cfg.QUICK_TEST else ''}"
    path = cfg.CACHE_DIR / f"{tag}.pkl"
    if path.exists() and not recompute:
        print(f"(loaded cached result: results/cache/{path.name} -- set RECOMPUTE = True to re-solve)")
        with open(path, "rb") as f:
            return pickle.load(f)
    out = fn()
    cfg.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out
