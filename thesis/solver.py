"""Solver factory and a day-by-day map helper shared by every MILP."""
import os

import pulp

try:
    import highspy  # noqa: F401
    HAS_HIGHS = True
except ImportError:
    HAS_HIGHS = False


def make_solver(time_limit=60, gap=1e-4):
    """In-process HiGHS if highspy is installed, otherwise single-threaded CBC."""
    if HAS_HIGHS:
        try:
            return pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=gap)
        except Exception:
            pass
    return pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit, gapRel=gap)


def map_days(fn, args, n_jobs=1):
    """Apply fn to every per-day argument tuple, in parallel when n_jobs != 1.

    Days are independent in every model here (daily SOC reset, day-chunked unit
    commitment), so this is exact, not an approximation."""
    if n_jobs == -1:
        n_jobs = max(1, (os.cpu_count() or 2) - 1)
    if n_jobs <= 1 or len(args) < 2:
        return [fn(a) for a in args]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs, prefer="processes", batch_size=8)(delayed(fn)(a) for a in args)


def day_slices(index):
    """(start, end) positions of each calendar day in a sorted DatetimeIndex."""
    import numpy as np
    days = index.normalize()
    _, starts = np.unique(days, return_index=True)
    starts = np.sort(starts)
    ends = np.append(starts[1:], len(index))
    return list(zip(starts, ends))
