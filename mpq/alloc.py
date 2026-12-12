"""Bit allocation under a byte budget (task T6 of the round-1 plan review).

Problem: units u = 1..U, a tier set ``tiers`` (bit widths), a sensitivity table ``S[u, t]`` (the predicted loss of
unit u at ``tiers[t]``, e.g. ΔKL or a proxy) and a size table ``C[u, t]`` (bits of unit u at ``tiers[t]``, scales and
zeros included; see ``size_table``). Choose one tier per unit to minimise ``sum_u S[u, b_u]`` subject to
``sum_u C[u, b_u] + map overhead <= budget``. The map overhead is ``map_bits(len(tiers))`` bits per unit stored in a
map (``map_units``), the same rule as the container (``mpq.pack``: ceil(log2(number of tiers)) bits per unit; the
container may use fewer bits when a map uses fewer tiers, so the solver's figure is an upper bound).

Methods:

* ``milp``: exact, ``scipy.optimize.milp`` (HiGHS) on binary x[u, t] with one tier per unit; used up to
  ``EXACT_LIMIT`` units by ``method="auto"``;
* ``greedy``: every unit starts at its smallest tier; upgrades along each unit's lower convex hull of (size, loss) are
  taken in decreasing order of loss reduction per bit while they fit, then single upgrades that fit are added by largest
  loss reduction until none fits. Checked against the MILP in tests/test_alloc.py.

Tier sets are lists, e.g. ``[8, 4, 2]``, ``[8, 4, 3]``, ``[6, 4, 3]``. ``allocate_n_tiers(k, candidates)`` forces k
tiers: it solves every k-subset of ``candidates`` (each with that subset's map overhead; with the MILP every tier of the
subset must be used by at least one unit) and keeps the best. "Continuous" here means every unit may take any width of
``CONTINUOUS = (2, 3, 4, 5, 6, 8)``: an allocation over that whole set, 3 map bits per unit; it is continuous over that
set only, not over real-valued rates.

Controls at the same size as a reference allocation (``|size - reference size| <= tol_bits``; for ±0.01 bpw use
``tol_bits = 0.01 * n_weights``, ``bpw_tolerance``):

* ``random_alloc(ref, C, n_weights, seed, tol_bits, S=None)``: the reference's tiers by weight count (the same number of weights at each width),
  placed on a random permutation of the units;
* ``inverted_alloc(ref, S, C, n_weights, tol_bits)``: the same tiers placed in reverse order of sensitivity per bit (the least sensitive
  units get the widest tiers);
* ``within_matrix_shuffle(ref, C, groups, seed)``: the reference's bits permuted among the units of each group (e.g.
  the rows of one matrix): the per-matrix bit budget is kept, the ranking inside the matrix is destroyed.

Each then repairs its size with one-tier moves (random units for random/shuffle; least sensitive up / most sensitive
down for inverted) until it is within ``tol_bits`` of the reference, and raises if it cannot.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from mpq.pack import map_bits

EXACT_LIMIT = 700
CONTINUOUS = (2, 3, 4, 5, 6, 8)


@dataclass
class Allocation:
    tiers: tuple[int, ...]
    tier_idx: np.ndarray  # [U] index into tiers
    objective: float
    size_bits: float  # sum of C over the chosen tiers (without map overhead)
    overhead_bits: float  # map overhead
    method: str

    @property
    def bits(self) -> np.ndarray:
        return np.asarray(self.tiers, np.int64)[self.tier_idx]

    @property
    def total_bits(self) -> float:
        return self.size_bits + self.overhead_bits

    @property
    def n_tiers_used(self) -> int:
        return int(np.unique(self.tier_idx).size)


class Infeasible(ValueError):
    pass


def unit_bits(n_weights, bits: int, group: int = 128, n_groups=None):
    """Size model of a unit: codes + (fp16 scale + b-bit zero) per group; 16 bits per weight at 16 (unchanged).

    ``n_groups`` defaults to ``n_weights / group`` (exact for row units whose length is a multiple of ``group``; for
    column units the container forms groups per tier, so the model is off by at most one partial group per row and tier).
    """
    n = np.asarray(n_weights, np.float64)
    if bits == 16:
        return 16.0 * n
    g = n / group if n_groups is None else np.asarray(n_groups, np.float64)
    return n * bits + g * (16 + bits)


def size_table(n_weights, tiers, group: int = 128, n_groups=None) -> np.ndarray:
    return np.stack([unit_bits(n_weights, b, group, n_groups) for b in tiers], axis=1)


def bpw_tolerance(n_weights_total: int, bpw: float = 0.01) -> float:
    return bpw * n_weights_total


def _evaluate(S, C, idx):
    r = np.arange(len(idx))
    return float(S[r, idx].sum()), float(C[r, idx].sum())


def _size(C, idx) -> float:
    return float(C[np.arange(len(idx)), idx].sum())


def solve_milp(S, C, budget_bits, *, lower_bits=None, require_all_tiers=False, maximise=False, time_limit=600.0):
    """Exact tier choice; returns tier indices. ``lower_bits`` adds a lower size bound."""
    S = np.asarray(S, np.float64)
    C = np.asarray(C, np.float64)
    U, T = S.shape
    c = (-S if maximise else S).ravel()
    rows = np.repeat(np.arange(U), T)
    one_hot = sparse.csr_array((np.ones(U * T), (rows, np.arange(U * T))), shape=(U, U * T))
    cons = [LinearConstraint(one_hot, 1, 1),
            LinearConstraint(C.ravel()[None, :], -np.inf if lower_bits is None else lower_bits, budget_bits)]
    if require_all_tiers:
        cols = np.arange(U * T)
        use = sparse.csr_array((np.ones(U * T), (cols % T, cols)), shape=(T, U * T))
        cons.append(LinearConstraint(use, 1, np.inf))
    res = milp(c, constraints=cons, integrality=np.ones(U * T), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": 1e-9})
    if res.x is None or res.status not in (0,):
        raise Infeasible(f"MILP: {res.message}")
    return np.argmax(res.x.reshape(U, T), axis=1)


def _hull_steps(cu, su):
    """Lower convex hull of (size, loss) of one unit from its smallest size: list of tier indices along the hull."""
    order = np.lexsort((su, cu))
    pts = []
    for t in order:
        if pts and cu[t] == cu[pts[-1]]:
            continue  # same size, higher loss
        if pts and su[t] >= su[pts[-1]]:
            continue  # bigger and not better
        while len(pts) >= 2:
            a, b = pts[-2], pts[-1]
            # drop b if it lies on or above the segment a -> t
            if (su[b] - su[a]) * (cu[t] - cu[a]) >= (su[t] - su[a]) * (cu[b] - cu[a]):
                pts.pop()
            else:
                break
        pts.append(t)
    return pts


def solve_greedy(S, C, budget_bits, max_fill: int = 100000):
    S = np.asarray(S, np.float64)
    C = np.asarray(C, np.float64)
    U, T = S.shape
    hulls = [_hull_steps(C[u], S[u]) for u in range(U)]
    idx = np.array([h[0] for h in hulls], np.int64)
    used = float(C[np.arange(U), idx].sum())
    if used > budget_bits:
        raise Infeasible(f"smallest tiers need {used:.0f} bits, budget {budget_bits:.0f}")
    su, sk, se, sc = [], [], [], []
    for u, h in enumerate(hulls):
        for k in range(1, len(h)):
            dc = C[u, h[k]] - C[u, h[k - 1]]
            su.append(u)
            sk.append(k)
            se.append((S[u, h[k - 1]] - S[u, h[k]]) / dc)
            sc.append(dc)
    pos = np.zeros(U, np.int64)
    if su:
        su, sk, se, sc = map(np.asarray, (su, sk, se, sc))
        order = np.lexsort((sk, su, -se))
        rem = budget_bits - used
        for i in order:
            u = su[i]
            if pos[u] != sk[i] - 1:
                continue  # an earlier step of this unit did not fit
            if sc[i] <= rem:
                rem -= sc[i]
                pos[u] = sk[i]
                idx[u] = hulls[u][sk[i]]
    # fill: single upgrades (any tier) that fit, largest loss reduction first
    r = np.arange(U)
    for _ in range(max_fill):
        cur_s, cur_c = S[r, idx], C[r, idx]
        rem = budget_bits - float(cur_c.sum())
        gain = cur_s[:, None] - S
        ok = (C - cur_c[:, None] <= rem) & (gain > 0)
        if not ok.any():
            break
        flat = np.where(ok, gain, -np.inf).argmax()
        idx[flat // T] = flat % T
    return idx


def allocate(S, C, budget_bits: float, tiers, *, method: str = "auto", map_units: int = 0,
             require_all_tiers: bool = False, maximise: bool = False) -> Allocation:
    """Minimise sum S[u, t_u] subject to sum C[u, t_u] + map_units * map_bits(len(tiers)) <= budget_bits."""
    tiers = tuple(int(b) for b in tiers)
    S = np.asarray(S, np.float64)
    C = np.asarray(C, np.float64)
    if S.shape != C.shape or S.shape[1] != len(tiers):
        raise ValueError("S and C must be [units, len(tiers)]")
    overhead = float(map_units * map_bits(len(tiers)))
    eff = budget_bits - overhead
    if method == "auto":
        method = "milp" if S.shape[0] <= EXACT_LIMIT else "greedy"
    if method == "milp":
        idx = solve_milp(S, C, eff, require_all_tiers=require_all_tiers, maximise=maximise)
    elif method == "greedy":
        if maximise:
            raise ValueError("greedy only minimises")
        idx = solve_greedy(S, C, eff)
    else:
        raise ValueError(f"unknown method {method!r}")
    obj, size = _evaluate(S, C, idx)
    return Allocation(tiers, idx, obj, size, overhead, method)


def allocate_n_tiers(S_full, C_full, budget_bits: float, candidates, k: int, *, method: str = "auto",
                     map_units: int = 0) -> Allocation:
    """Best allocation using k tiers chosen from ``candidates`` (the columns of S_full/C_full).

    With the MILP each of the k tiers must be used by at least one unit. The greedy cannot force that; its result may
    use fewer (``Allocation.n_tiers_used`` says how many).
    """
    candidates = tuple(int(b) for b in candidates)
    S_full = np.asarray(S_full, np.float64)
    C_full = np.asarray(C_full, np.float64)
    if method == "auto":
        method = "milp" if S_full.shape[0] <= EXACT_LIMIT else "greedy"
    best = None
    for cols in itertools.combinations(range(len(candidates)), k):
        cols = list(cols)
        try:
            a = allocate(S_full[:, cols], C_full[:, cols], budget_bits, [candidates[i] for i in cols],
                         method=method, map_units=map_units, require_all_tiers=method == "milp")
        except Infeasible:
            continue
        if best is None or a.objective < best.objective:
            best = a
    if best is None:
        raise Infeasible(f"no {k}-tier subset of {candidates} fits the budget")
    return best


# ---------------------------------------------------------------- controls at matched size


def _repair(idx, C, target, tol, pick_up, pick_down, max_iter=1000000):
    """One-tier moves (in increasing-size tier order) until |size - target| <= tol."""
    U, T = C.shape
    order = np.argsort(C, axis=1, kind="stable")  # tiers of each unit by size
    rank = np.argsort(order, axis=1)
    r = np.arange(U)
    pos = rank[r, idx]
    size = float(C[r, idx].sum())
    for _ in range(max_iter):
        d = target - size
        if abs(d) <= tol:
            return order[r, pos]
        if d > 0:
            can = np.nonzero(pos < T - 1)[0]
            delta = C[can, order[can, pos[can] + 1]] - C[can, order[can, pos[can]]]
        else:
            can = np.nonzero(pos > 0)[0]
            delta = C[can, order[can, pos[can] - 1]] - C[can, order[can, pos[can]]]
        new = np.abs(d - delta)
        good = new < abs(d)
        if not good.any():
            break
        in_band = good & (new <= tol)
        cand = can[in_band] if in_band.any() else can[good & (new == new[good].min())]
        u = (pick_up if d > 0 else pick_down)(cand)
        pos[u] += 1 if d > 0 else -1
        size = float(C[r, order[r, pos]].sum())
    raise Infeasible(f"could not reach the target size within {tol} bits (off by {target - size:.0f})")


def _place_by_order(ref: Allocation, n_weights, order):
    """Assign the reference's tiers (by weight count, widest first) to units in ``order``."""
    n = np.asarray(n_weights, np.float64)
    tiers = np.asarray(ref.tiers)
    want = {t: n[ref.tier_idx == t].sum() for t in range(len(tiers))}
    idx = np.empty(len(n), np.int64)
    t_order = list(np.argsort(-tiers, kind="stable"))
    ti, got = 0, 0.0
    for u in order:
        while ti < len(t_order) - 1 and got >= want[t_order[ti]]:
            ti, got = ti + 1, 0.0
        idx[u] = t_order[ti]
        got += n[u]
    return idx


def random_alloc(ref: Allocation, C, n_weights, seed: int, tol_bits: float, S=None) -> Allocation:
    rng = np.random.default_rng(seed)
    C = np.asarray(C, np.float64)
    idx = _place_by_order(ref, n_weights, rng.permutation(len(ref.tier_idx)))

    def pick(cand):
        return rng.choice(cand)

    idx = _repair(idx, C, ref.size_bits, tol_bits, pick, pick)
    obj = _evaluate(S, C, idx)[0] if S is not None else float("nan")
    return Allocation(ref.tiers, idx, obj, _size(C, idx), ref.overhead_bits, f"random({seed})")


def sensitivity_per_bit(S, C) -> np.ndarray:
    """Loss reduction per bit from the smallest to the largest tier of each unit."""
    S = np.asarray(S, np.float64)
    C = np.asarray(C, np.float64)
    lo, hi = C.argmin(axis=1), C.argmax(axis=1)
    r = np.arange(S.shape[0])
    return (S[r, lo] - S[r, hi]) / np.maximum(C[r, hi] - C[r, lo], 1e-300)


def inverted_alloc(ref: Allocation, S, C, n_weights, tol_bits: float) -> Allocation:
    S = np.asarray(S, np.float64)
    C = np.asarray(C, np.float64)
    d = sensitivity_per_bit(S, C)
    idx = _place_by_order(ref, n_weights, np.argsort(d, kind="stable"))  # least sensitive first -> widest tiers
    idx = _repair(idx, C, ref.size_bits, tol_bits,
                  lambda cand: cand[np.argmin(d[cand])], lambda cand: cand[np.argmax(d[cand])])
    obj, size = _evaluate(S, C, idx)
    return Allocation(ref.tiers, idx, obj, size, ref.overhead_bits, "inverted")


def within_matrix_shuffle(ref: Allocation, C, groups, seed: int, tol_bits: float, S=None) -> Allocation:
    rng = np.random.default_rng(seed)
    C = np.asarray(C, np.float64)
    groups = np.asarray(groups)
    idx = ref.tier_idx.copy()
    for g in np.unique(groups):
        m = np.nonzero(groups == g)[0]
        idx[m] = ref.tier_idx[rng.permutation(m)]

    def pick(cand):
        return rng.choice(cand)

    idx = _repair(idx, C, ref.size_bits, tol_bits, pick, pick)
    obj = _evaluate(S, C, idx)[0] if S is not None else float("nan")
    return Allocation(ref.tiers, idx, obj, _size(C, idx), ref.overhead_bits, f"within_matrix_shuffle({seed})")
