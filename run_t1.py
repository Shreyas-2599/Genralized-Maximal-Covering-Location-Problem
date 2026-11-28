"""GMCLP computational experiments: T1 hard instances.

Paper sections: 2 (formulations), 3 (valid inequalities), and 5 (algorithms and results).
"""

import os, math, time, heapq, re
from collections import defaultdict

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"]      = "1"
os.environ["NUMEXPR_NUM_THREADS"]  = "1"
os.environ["OMP_THREAD_LIMIT"]     = "1"
os.environ["MKL_THREADING_LAYER"]  = "SEQUENTIAL"

EPS                     = 1e-6
TIME_LIMIT_PER_INSTANCE = 7200
INSTANCE_FOLDER         = "TESTSET_T1_instances_hard"
OUTPUT_CSV              = "T1_instances_hard_results.csv"
LOG_FOLDER              = "T1_instances_hard_LOGFILE"

if not os.path.exists(LOG_FOLDER):
    os.makedirs(LOG_FOLDER)


PROPOSED_ROOT_CUT_ORDER       = "TCI_FIRST"
PROPOSED_ENABLE_CALLBACKS     = True
PROPOSED_CB_GS3_MODE          = "HEUR"
ROOT_CUT_VIOL_TOL       = 1e-3   
CALLBACK_CUT_VIOL_TOL   = 0.01


# Section 5.3: root cuts, disaggregation, and callback settings.
MAX_ROOT_CYCLES    = 40
ROOT_TIME_FRACTION = 0.6
GS3_CB_EVERY_K      = 4
BUDGET_CB_EVERY_K  = 2

TCI_PER_ROUND      = 400
CC_PER_ROUND       = 400
BUDGET_PER_ROUND   = 400
PRUNE_SLACK_TOL    = 1e-6
PRUNE_KEEP_RECENT  = 500


# General utilities and experiment reporting.
def remaining_time(start, limit):
    return max(0.0, limit - (time.time() - start))

def rel_gap(obj, bound):
    if not np.isfinite(obj) or not np.isfinite(bound):
        return np.nan
    return max(0.0, (bound - obj) / max(1.0, abs(obj)))

def shifted_geomean(vals, shift=1.0):
    v = np.array([x for x in vals if np.isfinite(x)], float) + shift
    return float(np.exp(np.mean(np.log(v)))) - shift if len(v) else np.nan

def _hms(seconds):
    if not np.isfinite(seconds): return "N/A"
    s = int(seconds); return f"{s//3600}:{(s%3600)//60:02d}:{s%60:02d}"

def _phase_row(label, t, n_cuts=None, n_rounds=None, lp=None):
    extra = ""
    if n_cuts  is not None: extra += f"  cuts={n_cuts}"
    if n_rounds is not None: extra += f"  rounds={n_rounds}"
    if lp is not None: 
        if np.isfinite(lp): extra += f"  LP={lp:.6f}"
        else: extra += "  LP=N/A"
    print(f"        {label:<35} {t:7.2f}s{extra}")


# Section 5.4: T1 instance input and ordering.
def parse_p_from_filename(fname):
    return int(re.search(r"-p(\d+)", os.path.basename(fname)).group(1))

def parse_r_from_filename(fname):
    m = re.search(r"T1-NU-([0-9.]+)-", os.path.basename(fname))
    return float(m.group(1)) if m else np.nan

def parse_inst_from_filename(fname):
    m = re.search(r"-inst(\d+)", os.path.basename(fname))
    return int(m.group(1)) if m else np.nan

def parse_n_from_filename(fname):
    m = re.search(r"-n(\d+)", os.path.basename(fname))
    return int(m.group(1)) if m else np.nan

def _t1_sort_key(path):
    fname = os.path.basename(path)
    return (parse_r_from_filename(fname), parse_n_from_filename(fname),
            parse_p_from_filename(fname), parse_inst_from_filename(fname), fname)

def instance_files(folder):
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Instance folder missing: {folder}")
    files = []
    for root, _, names in os.walk(folder):
        for name in names:
            if name.lower().endswith(".txt") and name.startswith("T1-NU-"):
                files.append(os.path.join(root, name))
    return sorted(files, key=_t1_sort_key)

def load_instance(path):
    points, weights, N = [], [], {}
    with open(path, "r") as f:
        lines = f.readlines()
    R = np.nan
    for ln in lines[:10]:
        mR = re.search(r"R\s*=\s*([0-9.]+)", ln)
        if mR: R = float(mR.group(1)); break
    i = 0
    while "POINTS" not in lines[i]: i += 1
    i += 2
    while lines[i].strip():
        parts = lines[i].split()
        if len(parts) < 4: break
        points.append((float(parts[1]), float(parts[2])))
        weights.append(float(parts[3]))
        i += 1
    while "COVERAGE" not in lines[i]: i += 1
    i += 1
    while i < len(lines):
        line = lines[i].strip(); i += 1
        if not line or ":" not in line: continue
        j_str, rest = line.split(":")
        N[int(j_str.strip())] = set(map(int, rest.split())) if rest.strip() else set()
    n = len(weights)
    for j in range(n): N.setdefault(j, set())
    return n, parse_p_from_filename(os.path.basename(path)), R, weights, N


# Section 2: presolving, isomorphic aggregation, and dominance reduction.
def _nonredundant_transitive_pairs(pairs):
    pairs = sorted(set(pairs))
    succ = defaultdict(set)
    for a, b in pairs:
        succ[a].add(b)

    keep = []
    for a, b in pairs:
        redundant = False
        for mid in succ.get(a, ()):
            if mid == b:
                continue
            stack = [mid]
            seen = set()
            while stack and not redundant:
                u = stack.pop()
                if u in seen:
                    continue
                seen.add(u)
                for v in succ.get(u, ()):
                    if v == b:
                        redundant = True
                        break
                    stack.append(v)
            if redundant:
                break
        if not redundant:
            keep.append((a, b))
    return keep

def cpxc_presolve_before_id(weights, N):
    n = len(weights)
    active = []
    y_bonus = np.zeros(n, dtype=float)
    stats = {
        "p1_singleton_pos_removed": 0,
        "empty_neighborhood_removed": 0,
        "p1_y_bonus_abs": 0.0,
    }

    for j in range(n):
        cov = frozenset(N.get(j, set()))
        wj = float(weights[j])
        if not cov or abs(wj) <= EPS:
            stats["empty_neighborhood_removed"] += 1
            continue
        if wj > 0 and len(cov) == 1:
            i = next(iter(cov))
            y_bonus[i] += wj
            stats["p1_singleton_pos_removed"] += 1
            stats["p1_y_bonus_abs"] += abs(wj)
            continue
        active.append(j)

    return active, y_bonus, stats

def full_reduction(weights, N):
    n = len(weights)
    active, y_bonus, pre_stats = cpxc_presolve_before_id(weights, N)

    groups = defaultdict(list)
    for j in active:
        groups[frozenset(N.get(j, set()))].append(j)

    rep_info = {}
    iso_removed = 0
    zero_weight_groups_removed = 0
    for cov_key, members in groups.items():
        members = sorted(members)
        tw = float(sum(weights[j] for j in members))
        if not cov_key or abs(tw) <= EPS:
            zero_weight_groups_removed += len(members)
            continue
        rep = min(members)
        iso_removed += max(0, len(members) - 1)
        rep_info[rep] = {
            "members": members,
            "coverage": frozenset(cov_key),
            "weight": tw,
        }

    reps = sorted(rep_info)
    pos_reps = [r for r in reps if rep_info[r]["weight"] > 0]
    neg_reps = [r for r in reps if rep_info[r]["weight"] < 0]

    p3_packs = {}
    p3_selected_total = 0
    for r in pos_reps:
        Fr = set(rep_info[r]["coverage"])
        used = set()
        chosen = []
        candidates = []
        for j in pos_reps:
            if j == r:
                continue
            Fj = set(rep_info[j]["coverage"])
            if Fj and Fj.issubset(Fr):
                candidates.append((len(Fj), abs(rep_info[j]["weight"]), j, Fj))
        candidates.sort(key=lambda z: (-z[0], -z[1], z[2]))
        for _len_f, _abs_w, j, Fj in candidates:
            if used.isdisjoint(Fj):
                chosen.append(j)
                used.update(Fj)
        if chosen:
            p3_packs[r] = (chosen, frozenset(Fr - used))
            p3_selected_total += len(chosen)

    dom_pos_neg = []
    for ip in pos_reps:
        fi = rep_info[ip]["coverage"]
        if not fi:
            continue
        for jn in neg_reps:
            if fi.issubset(rep_info[jn]["coverage"]):
                dom_pos_neg.append((ip, jn))

    neg_cover_constraints = {r: set(rep_info[r]["coverage"]) for r in neg_reps}
    neg_sorted = sorted(neg_reps, key=lambda r: (-len(rep_info[r]["coverage"]), r))
    dom_neg_neg = []
    removed_neg_cover_cons = 0
    for a, r in enumerate(neg_sorted):
        Fr = rep_info[r]["coverage"]
        remaining = neg_cover_constraints[r]
        if not remaining:
            continue
        for j in neg_sorted[a + 1:]:
            Fj = rep_info[j]["coverage"]
            if Fj.issubset(Fr):
                deletable = remaining & Fj
                if len(deletable) >= 2:
                    dom_neg_neg.append((j, r))
                    removed_neg_cover_cons += len(deletable)
                    remaining.difference_update(Fj)
                    if not remaining:
                        break

    dom_pos_neg = _nonredundant_transitive_pairs(dom_pos_neg)
    dom_neg_neg = _nonredundant_transitive_pairs(dom_neg_neg)
    dom_pairs = dom_pos_neg + dom_neg_neg

    stats = dict(pre_stats)
    stats.update({
        "active_after_cpxc_presolve": len(active),
        "iso_groups": len(rep_info),
        "iso_customers_removed": iso_removed,
        "zero_weight_groups_removed": zero_weight_groups_removed,
        "p3_positive_constraints_strengthened": len(p3_packs),
        "p3_selected_positive_subsets": p3_selected_total,
        "dom_pos_neg": len(dom_pos_neg),
        "dom_neg_neg": len(dom_neg_neg),
        "dom_total": len(dom_pairs),
        "removed_neg_cover_constraints": removed_neg_cover_cons,
    })

    return dict(
        n_original=n,
        rep_info=rep_info,
        reps=reps,
        pos_reps=pos_reps,
        neg_reps=neg_reps,
        y_bonus=y_bonus,
        dom_pairs=dom_pairs,
        dom_pos_neg=dom_pos_neg,
        dom_neg_neg=dom_neg_neg,
        p3_packs=p3_packs,
        neg_cover_constraints=neg_cover_constraints,
        stats=stats,
    )

def _fi_maps(red):
    ri = red["rep_info"]
    return ({i: frozenset(ri[i]["coverage"]) for i in red["pos_reps"]},
            {j: frozenset(ri[j]["coverage"]) for j in red["neg_reps"]})


# Section 2: disaggregate and reduced GMCLP formulations.
def build_basic_model(weights, N, p, relax=True):
    n = len(weights)
    m = gp.Model(); m.Params.OutputFlag = 0; m.Params.Threads = 1
    vt = GRB.CONTINUOUS if relax else GRB.BINARY
    y = m.addVars(n, lb=0, ub=1, vtype=vt, name="y")
    x = m.addVars(n, lb=0, ub=1, vtype=vt, name="x")
    m.addConstr(gp.quicksum(y[i] for i in range(n)) == p)
    for j in range(n):
        if weights[j] >= 0:
            m.addConstr(gp.quicksum(y[i] for i in N[j]) >= x[j])
        else:
            for i in N[j]: m.addConstr(x[j] >= y[i])
    m.setObjective(gp.quicksum(weights[j]*x[j] for j in range(n)), GRB.MAXIMIZE)
    m.update(); return m, x, y

def build_reduced_model(weights, N, p, red, relax=True,
                         disagg_threshold=None, use_packing=True):
    """Build the reduced formulation (Section 2).

    Both Lv-IDT and Proposed-B&C use P3 packing and dominance reduction.
    Proposed-B&C adds all aggregate negative-customer links and explicitly
    disaggregates negative customers with |F_i| < p.
    """
    ri = red["rep_info"]; n = red["n_original"]
    m = gp.Model(); m.Params.OutputFlag = 0; m.Params.Threads = 1
    m.Params.PreCrush = 1
    if relax: m.Params.Method = 1    
    vt = GRB.CONTINUOUS if relax else GRB.BINARY
    y = {i: m.addVar(lb=0, ub=1, vtype=vt, name=f"y{i}") for i in range(n)}
    x = {r: m.addVar(lb=0, ub=1, vtype=vt, name=f"x{r}") for r in ri}
    m.update()
    m.addConstr(gp.quicksum(y[i] for i in range(n)) == p)

    fully_disagg_reps = set()
    neg_cover_constraints = red.get("neg_cover_constraints", {})

    for r, info in ri.items():
        cov = sorted(info["coverage"])
        if info["weight"] >= 0:
            p3 = red.get("p3_packs", {}).get(r) if use_packing else None
            if p3:
                chosen_pos, residual_cov = p3
                m.addConstr(
                    gp.quicksum(x[j] for j in chosen_pos)
                    + gp.quicksum(y[i] for i in residual_cov) >= x[r]
                )
            else:
                m.addConstr(gp.quicksum(y[i] for i in cov) >= x[r])
        else:
            use_full_disagg = (disagg_threshold is None) or (len(cov) <= disagg_threshold)
            if disagg_threshold is not None:
                # Proposed-B&C: include all aggregate negative-customer links.
                m.addConstr(float(p) * x[r] >= gp.quicksum(y[i] for i in cov))
            if use_full_disagg:
                # Lv-IDT retains its original full disaggregation and row reduction.
                reduced_cov = neg_cover_constraints.get(r)
                cov_to_disagg = sorted(reduced_cov) if reduced_cov is not None else cov
                for i in cov_to_disagg:
                    m.addConstr(x[r] >= y[i])
                fully_disagg_reps.add(r)

    for left, right in red["dom_pairs"]:
        m.addConstr(x[left] <= x[right])

    obj = gp.LinExpr()
    for r, info in ri.items(): obj.addTerms(info["weight"], x[r])
    yb = red["y_bonus"]
    for i in range(n):
        if abs(yb[i]) > EPS: obj.addTerms(float(yb[i]), y[i])
    m.setObjective(obj, GRB.MAXIMIZE); m.update()
    
    red["fully_disagg_reps"] = fully_disagg_reps
    return m, {r: x[r] for r in red["pos_reps"]}, {r: x[r] for r in red["neg_reps"]}, x, y


# Sections 3 and 5.1: preprocessing and separation of valid inequalities.
def precompute_tci_pairs(red, fi_pos, fi_neg):
    pairs = []
    for i in red["pos_reps"]:
        fi = fi_pos[i]
        if not fi: continue
        for j in red["neg_reps"]:
            fj = fi_neg[j]
            if len(fi & fj) >= 2:
                diff = fi - fj
                if diff: pairs.append((i, j, diff))
    return pairs

# Budget-based inequalities (Section 3).
def separate_budget_lp(xp, xn, yv, p_val, budget_pairs, fi_neg, neg_reps, seen, tol=0.01):
    cuts = []
    for j in neg_reps:
        fj = fi_neg[j]
        if not fj: continue
        viol = sum(yv.get(r, 0.0) for r in fj) - float(p_val) * xn.get(j, 0.0)
        key = ("bud1", None, j, None, tuple(sorted(fj)))
        if viol > tol and key not in seen:
            cuts.append((viol, "bud1", None, j, None, frozenset(fj)))

    for i, j, diff in budget_pairs:
        viol = (xp.get(i, 0.0) + sum(yv.get(r, 0.0) for r in diff) - 1.0 - (float(p_val) - 1.0) * xn.get(j, 0.0))
        key = ("bud2", i, j, None, tuple(sorted(diff)))
        if viol > tol and key not in seen:
            cuts.append((viol, "bud2", i, j, None, frozenset(diff)))
    cuts.sort(key=lambda t: -t[0])
    return cuts

# Section 2: separate only violated disaggregate negative-customer links.
def separate_cc_lp(xn, yv, fi_neg, neg_reps, seen, p_val, tol=EPS, skip_reps=frozenset()):
    cuts = []
    for r in neg_reps:
        if r in skip_reps:
            continue
        xr = xn.get(r, 0.0)
        for j in fi_neg[r]:
            viol = yv.get(j, 0.0) - xr
            if viol > tol:
                key = ("cc_dis", r, j, None, None)
                if key not in seen:
                    cuts.append((viol, "cc_dis", r, j, None, frozenset({j})))
    cuts.sort(key=lambda t: -t[0])
    return cuts


def _add_cc_cuts(model, cuts, x_neg, y, p_val):
    cnts = {"cc_dis": 0}
    added_constrs = []
    for _, ctype, r, j, _, _ in cuts:
        if ctype != "cc_dis":
            continue
        c = model.addConstr(x_neg[r] >= y[j])
        cnts["cc_dis"] += 1
        added_constrs.append(c)
    model.update()
    return cnts, added_constrs


# 2-CI: one positive customer and one negative customer (Section 3).
def separate_tci_lp(xp, xn, yv, tci_pairs, seen, tol=EPS):
    cuts = []
    for i, j, diff in tci_pairs:
        viol = xp.get(i,0.) - xn.get(j,0.) - sum(yv.get(r,0.) for r in diff)
        if viol > tol:
            key = ("tci", i, j, None, tuple(sorted(diff)))
            if key not in seen:
                cuts.append((viol, "tci", i, j, None, frozenset(diff)))
    cuts.sort(key=lambda t: -t[0])
    return cuts

# 3-CI: one positive customer and two negative customers (Section 3).
def separate_gs3_lp(xp, xn, yv, fi_pos, fi_neg, pos_reps, neg_reps,
                     top_k_pos=8, top_k_neg=25, max_per_i=8,
                     gs3_seen=None, tol=EPS, min_xi=0.05):
    if gs3_seen is None: gs3_seen = set()
    cuts = []
    for i in sorted(pos_reps, key=lambda r: -xp.get(r, 0.))[:top_k_pos]:
        xi = xp.get(i, 0.)
        if xi < min_xi: break
        fi   = fi_pos[i]
        y_fi = sum(yv.get(r, 0.) for r in fi)
        base = xi - y_fi
        neg_data = []
        for j in neg_reps:
            fj_cap = fi & fi_neg[j]
            if not fj_cap: continue
            cov = sum(yv.get(r, 0.) for r in fj_cap)
            neg_data.append((j, cov - xn.get(j, 0.), fj_cap))
        neg_data.sort(key=lambda t: -t[1])
        top = neg_data[:top_k_neg]; nt = len(top)
        i_cuts = []
        for a in range(nt):
            j, gj, fj_cap = top[a]
            best_k = top[a+1][1] if a+1 < nt else -1e18
            if base + gj + best_k <= tol: break
            for b in range(a+1, nt):
                k, gk, fk_cap = top[b]
                if base + gj + gk <= tol: break
                triple = sum(yv.get(r, 0.) for r in fj_cap if r in fk_cap)
                viol   = base + gj + gk - triple
                if viol > tol:
                    key = (i, min(j, k), max(j, k))
                    if key not in gs3_seen:
                        gs3_seen.add(key)
                        uncov = frozenset(r for r in fi if r not in fj_cap and r not in fk_cap)
                        i_cuts.append((viol, "gs3", i, j, k, uncov))
        i_cuts.sort(key=lambda t: -t[0])
        cuts.extend(i_cuts[:max_per_i])
    cuts.sort(key=lambda t: -t[0])
    return cuts

def _prune_slack_constraints(model, cut_constrs, slack_tol=1e-6, keep_recent=500):
    if len(cut_constrs) <= keep_recent:
        return 0
    if model.SolCount == 0:
        return 0
        
    removable = cut_constrs[:-keep_recent] if keep_recent > 0 else cut_constrs[:]
    keep_tail = cut_constrs[-keep_recent:] if keep_recent > 0 else []
    still_here = []
    removed = 0
    for c in removable:
        try:
            if c.Slack > slack_tol:
                model.remove(c)
                removed += 1
            else:
                still_here.append(c)
        except (gp.GurobiError, AttributeError):
            still_here.append(c)
    if removed:
        model.update()
    cut_constrs[:] = still_here + keep_tail
    return removed

def _add_lp_cuts(model, cuts, x_pos, x_neg, y, p_val=None):
    cnts = {"tci": 0, "gs3": 0, "bud1": 0, "bud2": 0}
    added_constrs = []
    for _, ctype, i, j, k, uncov in cuts:
        if ctype == "tci":
            c = model.addConstr(x_pos[i] <= x_neg[j] + gp.quicksum(y[r] for r in uncov))
            cnts["tci"] += 1
        elif ctype == "gs3":
            c = model.addConstr(x_pos[i] <= x_neg[j] + x_neg[k] + gp.quicksum(y[r] for r in uncov))
            cnts["gs3"] += 1
        elif ctype == "bud1":
            c = model.addConstr(gp.quicksum(y[r] for r in uncov) <= float(p_val) * x_neg[j])
            cnts["bud1"] += 1
        elif ctype == "bud2":
            c = model.addConstr(x_pos[i] + gp.quicksum(y[r] for r in uncov) <= 1.0 + (float(p_val) - 1.0) * x_neg[j])
            cnts["bud2"] += 1
        else:
            continue
        added_constrs.append(c)
    model.update()
    return cnts, added_constrs


# Section 5.2: primal heuristic and local-search moves.
class HeuristicInstance:
    def __init__(self, weights, N, p):
        self.n = len(weights)
        self.m = len(weights)
        self.p = p
        self.w = [int(round(v)) for v in weights]
        self.Ij = [sorted(N.get(j, set())) for j in range(self.n)]
        self.Ji = [[] for _ in range(self.m)]
        for j, facs in enumerate(self.Ij):
            for i in facs:
                self.Ji[i].append(j)

class HeuristicState:
    def __init__(self, inst, facilities=None):
        self.a = inst
        self.open = []
        self.is_open = [0] * inst.m
        self.cover_count = [0] * inst.n
        self.obj = 0
        if facilities:
            for i in facilities:
                self.add(i)

    def copy(self):
        s = HeuristicState(self.a)
        s.open = list(self.open)
        s.is_open = list(self.is_open)
        s.cover_count = list(self.cover_count)
        s.obj = self.obj
        return s

    def add(self, i):
        if self.is_open[i]:
            raise RuntimeError("Trying to add an already open facility")
        self.is_open[i] = 1
        self.open.append(i)
        for j in self.a.Ji[i]:
            if self.cover_count[j] == 0:
                self.obj += self.a.w[j]
            self.cover_count[j] += 1

    def delta(self, remove, add_list):
        change = {}
        for i in remove:
            for j in self.a.Ji[i]:
                change[j] = change.get(j, 0) - 1
        for i in add_list:
            for j in self.a.Ji[i]:
                change[j] = change.get(j, 0) + 1
        gain = 0
        for j, chg in change.items():
            before = self.cover_count[j] > 0
            after = self.cover_count[j] + chg > 0
            if before != after:
                gain += self.a.w[j] if after else -self.a.w[j]
        return gain

    def apply(self, remove, add_list):
        gain = self.delta(remove, add_list)
        for i in remove:
            self.is_open[i] = 0
            for j in self.a.Ji[i]:
                self.cover_count[j] -= 1
        for i in add_list:
            self.is_open[i] = 1
            for j in self.a.Ji[i]:
                self.cover_count[j] += 1
        new_open = [i for i in self.open if self.is_open[i]]
        new_open.extend(add_list)
        self.open = new_open
        self.obj += gain

def one_exchange(s):
    a = s.a
    while True:
        best_gain = 0
        best_out = -1
        best_in = -1
        open_snapshot = list(s.open)
        for out in open_snapshot:
            for inn in range(a.m):
                if s.is_open[inn]: continue
                gain = s.delta([out], [inn])
                if gain > best_gain:
                    best_gain = gain
                    best_out = out
                    best_in = inn
        if best_gain <= 0:
            break
        s.apply([best_out], [best_in])

def _simple_marginal_gain(a, facility, covered, lambda_negative):
    gain = 0.0
    for j in a.Ji[facility]:
        if not covered[j]:
            if a.w[j] >= 0:
                gain += a.w[j]
            else:
                gain += lambda_negative * a.w[j]
    return gain

def _simple_greedy_construct(a, lambda_negative):
    selected = []
    is_selected = [0] * a.m
    covered = [0] * a.n
    while len(selected) < a.p:
        best_fac = -1
        best_gain = -1e100
        for i in range(a.m):
            if is_selected[i]: continue
            gain = _simple_marginal_gain(a, i, covered, lambda_negative)
            if gain > best_gain:
                best_gain = gain
                best_fac = i
        if best_fac == -1: raise RuntimeError("Could not select enough facilities")
        selected.append(best_fac)
        is_selected[best_fac] = 1
        for j in a.Ji[best_fac]:
            covered[j] = 1
    return selected

def run_simple_heuristic(a):
    t0 = time.time()
    lambdas = [1.0, 1.2, 1.5, 2.0, 3.0]
    best_obj = -1e100
    best_sol = []
    
    for lam in lambdas:
        sol = _simple_greedy_construct(a, lam)
        s = HeuristicState(a, sol)
        one_exchange(s)
        if s.obj > best_obj:
            best_obj = s.obj
            best_sol = list(s.open)
            
    best_sol.sort()
    return dict(
        obj=float(best_obj),
        facilities=best_sol,
        after_one=float(best_obj),
        after_two=np.nan,
        time=time.time() - t0,
        used_after2=0,
        type="SIMPLE"
    )

def apply_mip_start_from_facilities(m, x_all, y, red, open_facilities):
    open_set = set(open_facilities)
    for i, var in y.items():
        var.Start = 1.0 if i in open_set else 0.0
    for r, var in x_all.items():
        cov = red["rep_info"][r]["coverage"]
        var.Start = 1.0 if any(i in open_set for i in cov) else 0.0
    m.update()


def _build_y_list(y, n):
    return [y[i] for i in range(n)]

def make_tci_callback(y_list, x_pos, x_neg, y, tci_pairs, stats, max_per_node=None, tol=EPS):
    added = set()
    def cb(model, where):
        if where != GRB.Callback.MIPNODE: return
        if model.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL: return
        xpv = model.cbGetNodeRel(x_pos)
        xnv = model.cbGetNodeRel(x_neg)
        yv  = model.cbGetNodeRel(y_list)
        viols = []
        for i, j, diff in tci_pairs:
            v = xpv.get(i,0.) - xnv.get(j,0.) - sum(yv[r] for r in diff)
            if v > tol:
                key = (i, j, tuple(sorted(diff)))
                if key not in added: viols.append((v, i, j, diff, key))
        viols.sort(key=lambda t: -t[0])
        slice_viols = viols if max_per_node is None else viols[:max_per_node]
        for v, i, j, diff, key in slice_viols:
            added.add(key)
            model.cbCut(x_pos[i] <= x_neg[j] + gp.quicksum(y[r] for r in diff))
            stats["tci_added"] += 1
    return cb

# Sections 5.1 and 5.3: node cuts and incumbent improvement.
def make_proposed_bc_callback(n, p_val, x_pos, x_neg, y, tci_pairs, budget_pairs,
                             fi_pos, fi_neg, pos_reps, neg_reps, stats, heur_inst,
                             fully_disagg_reps=frozenset(),
                             top_k_pos=5, top_k_neg=25, tol=0.05, gs3_mode="ENUM",
                             gs3_every_k=GS3_CB_EVERY_K, budget_every_k=BUDGET_CB_EVERY_K,
                             top_k_neg_cb=None):
    added = set()
    y_list = _build_y_list(y, n)
    
    gs3_min_xi = 0.95 if gs3_mode == "HEUR" else 0.05
    gs3_limit_pos = len(pos_reps) if gs3_mode == "HEUR" else top_k_pos
    top_k_neg_cb = top_k_neg if top_k_neg_cb is None else top_k_neg_cb

    cc_neg_reps = [r for r in neg_reps if r not in fully_disagg_reps]

    gs3_cov_cache = {}
    gs3_neighbors = {i: [] for i in pos_reps}
    for i in pos_reps:
        fi = fi_pos[i]
        if not fi: continue
        for j in neg_reps:
            cap = fi & fi_neg[j]
            if cap:
                gs3_cov_cache[(i, j)] = cap
                gs3_neighbors[i].append(j)

    def cb(model, where):
        if where == GRB.Callback.MIPSOL:
            yv = model.cbGetSolution(y_list)
            facs = [idx for idx in range(n) if yv[idx] > 0.5]
            if len(facs) == p_val:
                s = HeuristicState(heur_inst, facs)
                orig_obj = s.obj
                one_exchange(s)
                if s.obj > orig_obj:
                    open_set = set(s.open)
                    for idx in range(n):
                        model.cbSetSolution(y[idx], 1.0 if idx in open_set else 0.0)
                    for r in pos_reps:
                        model.cbSetSolution(x_pos[r], 1.0 if any(idx in open_set for idx in fi_pos[r]) else 0.0)
                    for r in neg_reps:
                        model.cbSetSolution(x_neg[r], 1.0 if any(idx in open_set for idx in fi_neg[r]) else 0.0)
                    model.cbUseSolution()
                    stats.setdefault("mipsol_improved", 0)
                    stats["mipsol_improved"] += 1
            return

        if where != GRB.Callback.MIPNODE: return
        if model.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL: return

        nodecnt = int(model.cbGet(GRB.Callback.MIPNODE_NODCNT))
        run_gs3_layer = (nodecnt % gs3_every_k == 0)
        run_budget_layer = (nodecnt % budget_every_k == 0)

        xpv = model.cbGetNodeRel(x_pos)
        xnv = model.cbGetNodeRel(x_neg)
        yv  = model.cbGetNodeRel(y_list)
        viols = []


        for r in cc_neg_reps:
            xr = xnv.get(r, 0.0)
            for j in fi_neg[r]:
                yj = yv[j]
                if yj - xr > tol:
                    key = ("cc_dis", r, j)
                    if key not in added:
                        viols.append((yj - xr, "cc_dis", r, j, None, None, key))

        if viols:
            viols.sort(key=lambda z: -z[0])
            for v, ctype, r, j, _, _, key in viols[:50]:
                added.add(key)
                model.cbCut(x_neg[r] >= y[j])
                stats["cc_dis_added"] += 1
            return


        for i, j, diff in tci_pairs:
            v = xpv.get(i, 0.) - xnv.get(j, 0.) - sum(yv[r] for r in diff)
            if v > tol:
                key = ("tci", i, j, tuple(sorted(diff)))
                if key not in added:
                    viols.append((v, "tci", i, j, None, frozenset(diff), key))

        if viols:
            viols.sort(key=lambda z: -z[0])
            for v, ctype, i, j, k, diff, key in viols[:40]:
                added.add(key)
                model.cbCut(x_pos[i] <= x_neg[j] + gp.quicksum(y[r] for r in diff))
                stats["tci_added"] += 1
            return  


        if run_budget_layer:
            all_facs = set(range(n))
            for j in neg_reps:
                xj = xnv.get(j, 0.)
                if xj > 1.0 - tol: continue
                F_j = fi_neg[j]
                outside = list(all_facs - F_j)
                outside.sort(key=lambda idx: yv[idx])
                R = outside[:n - p_val]
                if len(R) < n - p_val: continue
                y_R = sum(yv[r] for r in R)
                v = 1.0 - (xj + y_R)
                if v > tol:
                    key = ("bud1_dyn", j, tuple(sorted(R)))
                    if key not in added:
                        viols.append((v, "bud1_dyn", j, None, None, frozenset(R), key))

            neg_sorted = sorted(neg_reps, key=lambda j: xnv.get(j, 0.))
            top_neg = neg_sorted[:top_k_neg_cb]
            for idx1 in range(len(top_neg)):
                j1 = top_neg[idx1]
                for idx2 in range(idx1 + 1, len(top_neg)):
                    j2 = top_neg[idx2]
                    F_int = fi_neg[j1] & fi_neg[j2]
                    if not F_int: continue
                    L = max(F_int, key=lambda idx: yv[idx])
                    y_L = yv[L]
                    xj1 = xnv.get(j1, 0.)
                    xj2 = xnv.get(j2, 0.)
                    if xj1 + xj2 > 1.0 + y_L - tol: continue
                    F_union = fi_neg[j1] | fi_neg[j2]
                    outside = list(all_facs - F_union)
                    outside.sort(key=lambda idx: yv[idx])
                    R = outside[:n - p_val]
                    if len(R) < n - p_val: continue
                    y_R = sum(yv[r] for r in R)
                    v = 1.0 + y_L - (xj1 + xj2 + y_R)
                    if v > tol:
                        key = ("bud2_dyn", j1, j2, L, tuple(sorted(R)))
                        if key not in added:
                            viols.append((v, "bud2_dyn", j1, j2, L, frozenset(R), key))

        if viols:
            viols.sort(key=lambda z: -z[0])
            for v, ctype, j1, j2, L, R, key in viols[:40]:
                added.add(key)
                if ctype == "bud1_dyn":
                    model.cbCut(x_neg[j1] + gp.quicksum(y[r] for r in R) >= 1.0)
                    stats["bud1_added"] += 1
                elif ctype == "bud2_dyn":
                    model.cbCut(x_neg[j1] + x_neg[j2] + gp.quicksum(y[r] for r in R) >= 1.0 + y[L])
                    stats["bud2_added"] += 1
            return  


        if run_gs3_layer:
            for i in sorted(pos_reps, key=lambda r: -xpv.get(r, 0.))[:gs3_limit_pos]:
                xi = xpv.get(i, 0.)
                if xi < gs3_min_xi: break
                fi = fi_pos[i]
                y_fi = sum(yv[r] for r in fi)
                base = xi - y_fi
                neg_data = []
                for j in gs3_neighbors[i]:
                    fj_cap = gs3_cov_cache[(i, j)]
                    cov = sum(yv[r] for r in fj_cap)
                    neg_data.append((j, cov - xnv.get(j, 0.), fj_cap))
                neg_data.sort(key=lambda t: -t[1])
                top = neg_data[:top_k_neg_cb]
                nt = len(top)
                for a in range(nt):
                    j, gj, fj_cap = top[a]
                    best_k = top[a+1][1] if a+1 < nt else -1e18
                    if base + gj + best_k <= tol: break
                    for b in range(a+1, nt):
                        k, gk, fk_cap = top[b]
                        if base + gj + gk <= tol: break
                        triple = sum(yv[r] for r in fj_cap if r in fk_cap)
                        v = base + gj + gk - triple
                        if v > tol:
                            key = ("gs3", i, min(j, k), max(j, k))
                            if key not in added:
                                uncov = frozenset(r for r in fi if r not in fj_cap and r not in fk_cap)
                                viols.append((v, "gs3", i, j, k, uncov, key))

        if viols:
            viols.sort(key=lambda z: -z[0])
            for v, ctype, i, j, k, diff, key in viols[:40]:
                added.add(key)
                model.cbCut(x_pos[i] <= x_neg[j] + x_neg[k] + gp.quicksum(y[r] for r in diff))
                stats["gs3_added"] += 1

    return cb


# Section 5.3: iterative root-node LP cutting-plane loops.
def _run_cc_lp_loop(m, x_neg, y, fi_neg, neg_reps, p_val, seen,
                    t0_global, time_limit, max_rounds, conv_tol, max_cuts,
                    total_ref, label="CC", tol=EPS, skip_reps=frozenset(),
                    per_round_cap=CC_PER_ROUND, cut_constrs=None):
    t_loop = time.time()
    lp_cur = m.ObjVal if m.SolCount > 0 else np.nan
    n_added = 0; n_rounds = 0

    for rnd in range(max_rounds):
        if remaining_time(t0_global, time_limit) < 2. or not m.SolCount: break
        if total_ref[0] >= max_cuts: break

        xn = {j: x_neg[j].X for j in x_neg}
        yv = {i: y[i].X for i in y}

        fresh = separate_cc_lp(xn, yv, fi_neg, neg_reps, seen, p_val, tol=tol, skip_reps=skip_reps)
        if not fresh:
            print(f"      [{label}] no new cuts at rnd {rnd+1}"); break

        remaining = max(0, max_cuts - total_ref[0])
        cap = min(per_round_cap, remaining)
        batch = fresh[:cap]
        cnts, added_constrs = _add_cc_cuts(m, batch, x_neg, y, p_val)
        if cut_constrs is not None: cut_constrs.extend(added_constrs)
        r_added = sum(cnts.values())
        n_added += r_added; total_ref[0] += r_added
        for c in batch:
            seen.add((c[1], c[2], c[3], c[4], c[5] if c[5] else None))

        prev = lp_cur
        m.Params.TimeLimit = max(1., remaining_time(t0_global, time_limit))
        m.optimize()
        lp_cur = m.ObjVal if m.SolCount > 0 else np.nan
        n_rounds += 1
        print(f"      [{label}] rnd={rnd+1:2d} +{r_added:5d} cuts "
              f"(dis={cnts.get('cc_dis',0)}, "
              f"pending={max(0,len(fresh)-cap)})  LP={lp_cur:.4f}")
        if np.isfinite(prev) and np.isfinite(lp_cur):
            if (prev - lp_cur) / max(1., abs(prev)) < conv_tol:
                print(f"      [{label}] converged"); break

    return lp_cur, n_added, n_rounds, time.time() - t_loop

def _run_budget_lp_loop(m, x_pos, x_neg, y, p_val, budget_pairs, fi_neg, neg_reps,
                        seen, t0_global, time_limit, max_rounds, conv_tol, max_cuts,
                        total_ref, label="BUD", tol=0.01,
                        per_round_cap=BUDGET_PER_ROUND, cut_constrs=None):
    t_loop = time.time()
    lp_cur = m.ObjVal if m.SolCount > 0 else np.nan
    n_added = 0; n_rounds = 0; bud1_added = 0; bud2_added = 0

    for rnd in range(max_rounds):
        if remaining_time(t0_global, time_limit) < 2. or not m.SolCount: break
        if total_ref[0] >= max_cuts: break

        xp = {i: x_pos[i].X for i in x_pos}
        xn = {j: x_neg[j].X for j in x_neg}
        yv = {i: y[i].X for i in y}

        fresh = separate_budget_lp(xp, xn, yv, p_val, budget_pairs, fi_neg,
                                   neg_reps, seen, tol=tol)
        if not fresh:
            print(f"      [{label}] no new cuts at rnd {rnd+1}"); break

        remaining = max(0, max_cuts - total_ref[0])
        cap = min(per_round_cap, remaining)
        batch = fresh[:cap]
        cnts, added_constrs = _add_lp_cuts(m, batch, x_pos, x_neg, y, p_val=p_val)
        if cut_constrs is not None: cut_constrs.extend(added_constrs)
        r_added = sum(cnts.values())
        n_added += r_added; bud1_added += cnts.get("bud1", 0)
        bud2_added += cnts.get("bud2", 0); total_ref[0] += r_added
        for c in batch:
            seen.add((c[1], c[2], c[3], c[4], tuple(sorted(c[5]))))

        prev = lp_cur
        m.Params.TimeLimit = max(1., remaining_time(t0_global, time_limit))
        m.optimize()
        lp_cur = m.ObjVal if m.SolCount > 0 else np.nan
        n_rounds += 1
        print(f"      [{label}] rnd={rnd+1:2d} +{r_added:4d} cuts "
              f"(B1={cnts.get('bud1',0)}, B2={cnts.get('bud2',0)}, "
              f"pending={max(0,len(fresh)-cap)})  LP={lp_cur:.6f}")
        if np.isfinite(prev) and np.isfinite(lp_cur):
            if (prev - lp_cur) / max(1., abs(prev)) < conv_tol:
                print(f"      [{label}] converged"); break

    return lp_cur, n_added, n_rounds, time.time() - t_loop, bud1_added, bud2_added

def _run_tci_lp_loop(m, x_pos, x_neg, y, tci_pairs, seen,
                      t0_global, time_limit, max_rounds, conv_tol, max_cuts,
                      total_ref, tol=EPS, label="TCI",
                      per_round_cap=TCI_PER_ROUND, cut_constrs=None):
    t_loop = time.time()
    lp_cur  = m.ObjVal if m.SolCount > 0 else np.nan
    n_added = 0; n_rounds = 0

    for rnd in range(max_rounds):
        if remaining_time(t0_global, time_limit) < 2. or not m.SolCount: break
        if total_ref[0] >= max_cuts: break
        xp = {i: x_pos[i].X for i in x_pos}
        xn = {j: x_neg[j].X for j in x_neg}
        yv = {i: y[i].X     for i in y}

        fresh = separate_tci_lp(xp, xn, yv, tci_pairs, seen, tol=tol)
        if not fresh:
            print(f"      [{label}] no new cuts at rnd {rnd+1}"); break

        remaining = max(0, max_cuts - total_ref[0])
        cap = min(per_round_cap, remaining)
        batch = fresh[:cap]
        cnts, added_constrs = _add_lp_cuts(m, batch, x_pos, x_neg, y)
        if cut_constrs is not None: cut_constrs.extend(added_constrs)
        r_added = sum(cnts.values())
        n_added += r_added; total_ref[0] += r_added
        for c in batch:
            seen.add((c[1], c[2], c[3], c[4], tuple(sorted(c[5]))))

        prev = lp_cur
        m.Params.TimeLimit = max(1., remaining_time(t0_global, time_limit))
        m.optimize()
        lp_cur = m.ObjVal if m.SolCount > 0 else np.nan
        n_rounds += 1
        print(f"      [{label}] rnd={rnd+1:2d} +{r_added:4d} cuts "
              f"(pending={max(0,len(fresh)-cap)})  LP={lp_cur:.6f}")
        if np.isfinite(prev) and np.isfinite(lp_cur):
            if (prev - lp_cur) / max(1., abs(prev)) < conv_tol:
                print(f"      [{label}] converged"); break

    return lp_cur, n_added, n_rounds, time.time() - t_loop

def _run_gs3_lp_loop(m, x_pos, x_neg, y, fi_pos, fi_neg, pos_reps, neg_reps,
                      seen, gs3_seen, t0_global, time_limit,
                      max_rounds, gs3_per_round, top_k_pos, top_k_neg,
                      conv_tol, max_cuts, total_ref, tol=EPS, label="GS3",
                      cut_constrs=None):
    t_loop = time.time()
    lp_cur  = m.ObjVal if m.SolCount > 0 else np.nan
    n_added = 0; n_rounds = 0

    for rnd in range(max_rounds):
        if remaining_time(t0_global, time_limit) < 2. or not m.SolCount: break
        if total_ref[0] >= max_cuts: break
        xp = {i: x_pos[i].X for i in x_pos}
        xn = {j: x_neg[j].X for j in x_neg}
        yv = {i: y[i].X     for i in y}

        cands = separate_gs3_lp(xp, xn, yv, fi_pos, fi_neg, pos_reps, neg_reps,
                                 top_k_pos=top_k_pos, top_k_neg=top_k_neg,
                                 max_per_i=gs3_per_round, gs3_seen=gs3_seen,
                                 tol=tol, min_xi=0.05)
        if not cands:
            print(f"      [{label}] no new cuts at rnd {rnd+1}"); break

        batch = cands[:gs3_per_round]
        cnts, added_constrs = _add_lp_cuts(m, batch, x_pos, x_neg, y)
        if cut_constrs is not None: cut_constrs.extend(added_constrs)
        r_added = sum(cnts.values())
        n_added += r_added; total_ref[0] += r_added
        for c in batch:
            seen.add((c[1], c[2], c[3], c[4], tuple(sorted(c[5]))))

        prev = lp_cur
        m.Params.TimeLimit = max(1., remaining_time(t0_global, time_limit))
        m.optimize()
        lp_cur = m.ObjVal if m.SolCount > 0 else np.nan
        n_rounds += 1
        print(f"      [{label}] rnd={rnd+1:2d} +{r_added:3d} cuts  LP={lp_cur:.6f}")
        if np.isfinite(prev) and np.isfinite(lp_cur):
            if (prev - lp_cur) / max(1., abs(prev)) < conv_tol:
                print(f"      [{label}] converged"); break

    return lp_cur, n_added, n_rounds, time.time() - t_loop

# Section 5.3: repeated root separation of the cut families.
def _run_proposed_root_cuts(m, x_pos, x_neg, y, p_val, tci_pairs, budget_pairs,
                              fi_pos, fi_neg, pos_reps, neg_reps, fully_disagg_reps,
                              t0_global, time_limit, max_rounds, top_k_pos,
                              top_k_neg, conv_tol, max_cuts, root_order="TCI_FIRST",
                              gs3_per_round=25, max_cycles=MAX_ROOT_CYCLES,
                              tci_per_round=TCI_PER_ROUND, cc_per_round=CC_PER_ROUND,
                              budget_per_round=BUDGET_PER_ROUND,
                              prune_slack_tol=PRUNE_SLACK_TOL,
                              prune_keep_recent=PRUNE_KEEP_RECENT):
    order = str(root_order).upper().strip()
    seen = set(); gs3_seen = set(); total_ref = [0]
    cut_constrs = []

    stats = {
        "lp_after_cc": np.nan, "lp_after_tci": np.nan, "lp_after_gs3": np.nan,
        "lp_after_budget": np.nan,
        "cc_n": 0, "cc_rnds": 0, "t_cc_loop": 0.0,
        "tci_n": 0, "tci_rnds": 0, "t_tci_loop": 0.0,
        "gs3_n": 0, "gs3_rnds": 0, "t_gs3_loop": 0.0,
        "budget_n": 0, "budget_rnds": 0, "bud1_root": 0, "bud2_root": 0,
        "t_budget_loop": 0.0, "root_order": order, "n_cycles": 0,
        "n_pruned": 0, "t_prune": 0.0, "final_model_rows": None,
    }

    def run_cc():
        return _run_cc_lp_loop(
            m, x_neg, y, fi_neg, neg_reps, p_val, seen,
            t0_global, time_limit, max_rounds=max_rounds,
            conv_tol=conv_tol, max_cuts=max_cuts, total_ref=total_ref,
            label="Proposed-B&C-root-CC", tol=ROOT_CUT_VIOL_TOL, skip_reps=fully_disagg_reps,
            per_round_cap=cc_per_round, cut_constrs=cut_constrs)

    def run_tci():
        return _run_tci_lp_loop(
            m, x_pos, x_neg, y, tci_pairs, seen, t0_global, time_limit,
            max_rounds=max_rounds, conv_tol=conv_tol, max_cuts=max_cuts,
            total_ref=total_ref, tol=ROOT_CUT_VIOL_TOL, label="Proposed-B&C-root-2-CI",
            per_round_cap=tci_per_round, cut_constrs=cut_constrs)

    def run_gs3():
        return _run_gs3_lp_loop(
            m, x_pos, x_neg, y, fi_pos, fi_neg, pos_reps, neg_reps,
            seen, gs3_seen, t0_global, time_limit,
            max_rounds=max_rounds, gs3_per_round=gs3_per_round,
            top_k_pos=top_k_pos, top_k_neg=top_k_neg,
            conv_tol=conv_tol, max_cuts=max_cuts, total_ref=total_ref,
            tol=ROOT_CUT_VIOL_TOL, label="Proposed-B&C-root-3-CI", cut_constrs=cut_constrs)

    def run_budget():
        return _run_budget_lp_loop(
            m, x_pos, x_neg, y, p_val, budget_pairs, fi_neg, neg_reps,
            seen, t0_global, time_limit, max_rounds=max_rounds,
            conv_tol=conv_tol, max_cuts=max_cuts, total_ref=total_ref,
            label="Proposed-B&C-root-budget", tol=ROOT_CUT_VIOL_TOL,
            per_round_cap=budget_per_round, cut_constrs=cut_constrs)

    for cycle in range(max_cycles):
        if remaining_time(t0_global, time_limit) < 2. or total_ref[0] >= max_cuts:
            break
        added_before = total_ref[0]
        print(f"      [Proposed-B&C-root] ── cycle {cycle+1} ── "
              f"(model rows so far: {m.NumConstrs})")

        def _set_if_finite(key, value):


            if np.isfinite(value):
                stats[key] = value

        lp_cc, n_cc, r_cc, t_cc = run_cc()
        _set_if_finite("lp_after_cc", lp_cc)
        stats["cc_n"] += n_cc; stats["cc_rnds"] += r_cc; stats["t_cc_loop"] += t_cc

        if order == "TCI_FIRST":
            lp_tci, n_tci, r_tci, t_tci = run_tci()
            _set_if_finite("lp_after_tci", lp_tci)
            stats["tci_n"] += n_tci; stats["tci_rnds"] += r_tci; stats["t_tci_loop"] += t_tci
            lp_gs3, n_gs3, r_gs3, t_gs3 = run_gs3()
            _set_if_finite("lp_after_gs3", lp_gs3)
            stats["gs3_n"] += n_gs3; stats["gs3_rnds"] += r_gs3; stats["t_gs3_loop"] += t_gs3
        else:
            lp_gs3, n_gs3, r_gs3, t_gs3 = run_gs3()
            _set_if_finite("lp_after_gs3", lp_gs3)
            stats["gs3_n"] += n_gs3; stats["gs3_rnds"] += r_gs3; stats["t_gs3_loop"] += t_gs3
            lp_tci, n_tci, r_tci, t_tci = run_tci()
            _set_if_finite("lp_after_tci", lp_tci)
            stats["tci_n"] += n_tci; stats["tci_rnds"] += r_tci; stats["t_tci_loop"] += t_tci

        lp_bud, n_bud, r_bud, t_bud, bud1, bud2 = run_budget()
        _set_if_finite("lp_after_budget", lp_bud)
        stats["budget_n"] += n_bud; stats["budget_rnds"] += r_bud
        stats["t_budget_loop"] += t_bud
        stats["bud1_root"] += bud1; stats["bud2_root"] += bud2

        t_prune_start = time.time()
        n_pruned = _prune_slack_constraints(
            m, cut_constrs, slack_tol=prune_slack_tol, keep_recent=prune_keep_recent)
        stats["n_pruned"] += n_pruned
        # Removing cuts invalidates the current LP solution; resolve before the next cycle.
        if n_pruned > 0 and remaining_time(t0_global, time_limit) > 1.0:


            m.Params.TimeLimit = max(1., remaining_time(t0_global, time_limit))
            m.optimize()
        stats["t_prune"] += time.time() - t_prune_start

        stats["n_cycles"] = cycle + 1
        cycle_added = total_ref[0] - added_before
        print(f"      [Proposed-B&C-root] cycle {cycle+1} added {cycle_added} cuts, "
              f"pruned {n_pruned} non-binding (model rows now: {m.NumConstrs})")
        if cycle_added == 0:
            print(f"      [Proposed-B&C-root] fixpoint reached after {cycle+1} cycle(s)")
            break

    stats["total_cuts"] = total_ref[0]
    stats["final_model_rows"] = m.NumConstrs
    stats["cut_constrs"] = cut_constrs
    return stats


# Section 5.5: Gurobi benchmark method.
def solve_gurobi(weights, N, p, fname, time_limit=TIME_LIMIT_PER_INSTANCE):
    t0 = time.time()
    lp_m, _, _ = build_basic_model(weights, N, p, relax=True)
    lp_m.Params.TimeLimit = max(1., remaining_time(t0, time_limit))
    lp_m.optimize()
    base_lp = lp_m.ObjVal if lp_m.SolCount > 0 else np.nan
    t_base_lp = time.time() - t0

    tp_build = time.time()
    m, x, y = build_basic_model(weights, N, p, relax=False)
    t_build_mip = time.time() - tp_build
    m.Params.Threads = 1
    m.Params.TimeLimit = max(1., remaining_time(t0, time_limit))
    m.Params.MIPGap = 0.0
    m.Params.OutputFlag = 1
    m.Params.LogFile = os.path.join(LOG_FOLDER, f"Gurobi_{fname}.log")

    tp = time.time()
    m.optimize()
    t_mip = (time.time() - tp) + t_build_mip
    t_total = time.time() - t0
    obj = m.ObjVal if m.SolCount > 0 else np.nan
    bnd = getattr(m, "ObjBound", np.nan)

    _phase_row("Base LP solve", t_base_lp, lp=base_lp)
    _phase_row("MIP B&C (incl. build)", t_mip)
    return dict(obj=obj, gap=rel_gap(obj, bnd), time=t_total, nodes=m.NodeCount, status=m.Status, base_lp=base_lp, t_base_lp=t_base_lp, t_mip=t_mip, t_total=t_total)


# Section 5.5: Lv-IDT literature benchmark.
def solve_lv_idt(weights, N, p, fname, time_limit=TIME_LIMIT_PER_INSTANCE, max_rounds=60, conv_tol=1e-4, max_cuts=800):
    """Lv-IDT baseline: presolve, full disaggregation, and 2-CI separation."""
    t0 = time.time()
    tp = time.time()
    red = full_reduction(weights, N)
    fi_pos, fi_neg = _fi_maps(red)
    tci_pairs = precompute_tci_pairs(red, fi_pos, fi_neg)
    n = red["n_original"]
    t_presolve = time.time() - tp

    tp = time.time()
    lp_m, _, _ = build_basic_model(weights, N, p, relax=True)
    lp_m.Params.TimeLimit = max(1., remaining_time(t0, time_limit))
    lp_m.optimize()
    base_lp = lp_m.ObjVal if lp_m.SolCount > 0 else np.nan
    t_base_lp = time.time() - tp

    tp = time.time()


    m, x_pos, x_neg, x_all, y = build_reduced_model(
        weights, N, p, red, relax=True,
        disagg_threshold=None, use_packing=True)
    m.Params.TimeLimit = max(1., remaining_time(t0, time_limit))
    m.optimize()
    red_lp = m.ObjVal if m.SolCount > 0 else np.nan
    t_red_lp = time.time() - tp


    n_tci_pairs = len(tci_pairs)
    seen = set(); total_ref = [0]
    lp_after_tci, tci_n, tci_rnds, t_tci_loop = _run_tci_lp_loop(
        m, x_pos, x_neg, y, tci_pairs, seen, t0, time_limit,
        max_rounds=max_rounds, conv_tol=conv_tol,
        max_cuts=max(max_cuts, n_tci_pairs), total_ref=total_ref, tol=EPS,
        label="Lv-IDT-2-CI", per_round_cap=max(n_tci_pairs, 1))

    tp = time.time()
    for v in x_all.values(): v.VType = GRB.BINARY
    for v in y.values():     v.VType = GRB.BINARY
    m.update()
    y_list = _build_y_list(y, n)
    stats  = {"tci_added": 0}
    cb     = make_tci_callback(y_list, x_pos, x_neg, y, tci_pairs, stats, max_per_node=None, tol=EPS)
    
    m.Params.TimeLimit = max(1., remaining_time(t0, time_limit))
    m.Params.MIPGap    = 0.0
    m.Params.Threads   = 1
    m.Params.Presolve  = 2
    m.Params.OutputFlag = 1
    m.Params.LogFile = os.path.join(LOG_FOLDER, f"Lv_IDT_{fname}.log")
    
    m.optimize(cb)
    t_mip = time.time() - tp
    obj = m.ObjVal if m.SolCount > 0 else np.nan
    bnd = getattr(m, "ObjBound", np.nan)
    t_total = time.time() - t0

    _phase_row("Presolve & ID (agg+dom+P3) [baseline]", t_presolve, n_cuts=len(tci_pairs))
    _phase_row("Base LP solve", t_base_lp, lp=base_lp)
    _phase_row("Reduced LP solve [full disagg, w/ packing]", t_red_lp, lp=red_lp)
    _phase_row("2-CI LP loop", t_tci_loop, n_cuts=tci_n, n_rounds=tci_rnds, lp=lp_after_tci)
    _phase_row("MIP B&C (CB Cuts)", t_mip, n_cuts=f"TCI:{stats['tci_added']}")
    _phase_row("TOTAL", t_total)

    return dict(
        obj=obj, gap=rel_gap(obj, bnd), time=t_total, nodes=m.NodeCount, status=m.Status,
        base_lp=base_lp, red_lp=red_lp, lp_after_tci=lp_after_tci, lp_after_gs3=np.nan,
        t_presolve=t_presolve, t_base_lp=t_base_lp, t_red_lp=t_red_lp,
        t_tci_loop=t_tci_loop, t_gs3_loop=0., t_mip=t_mip, t_total=t_total,
        tci_lp=tci_n, tci_lp_rounds=tci_rnds, gs3_lp=0, tci_cb=stats["tci_added"], gs3_cb=0, bud1_cb=0, bud2_cb=0,
        total_cuts=total_ref[0], n_tci_pairs=len(tci_pairs),
        baseline_disagg_threshold=None, baseline_use_packing=True,
    )


# Sections 5.2-5.3: Proposed-B&C solver.
def solve_proposed_bc(weights, N, p, fname, time_limit=TIME_LIMIT_PER_INSTANCE,
                     max_rounds=250, top_k_pos=8, top_k_neg=25,
                     conv_tol=1e-5, max_cuts=200000,
                     root_cut_order=PROPOSED_ROOT_CUT_ORDER,
                     enable_callbacks=PROPOSED_ENABLE_CALLBACKS,
                     gs3_per_round=40,
                     cb_gs3_mode=PROPOSED_CB_GS3_MODE,
                     max_root_cycles=MAX_ROOT_CYCLES,
                     root_time_fraction=ROOT_TIME_FRACTION,
                     gs3_every_k=GS3_CB_EVERY_K, budget_every_k=BUDGET_CB_EVERY_K,
                     top_k_neg_cb=12):
    """Proposed-B&C: reduced model, root cuts, heuristic, and callbacks."""
    t0 = time.time()


    tp = time.time()
    red = full_reduction(weights, N)
    fi_pos, fi_neg = _fi_maps(red)
    tci_pairs = precompute_tci_pairs(red, fi_pos, fi_neg)
    budget_pairs = []
    for i in red["pos_reps"]:
        fi = fi_pos[i]
        for j in red["neg_reps"]:
            fj = fi_neg[j]
            diff = fj - fi
            if diff: budget_pairs.append((i, j, diff))
    n = red["n_original"]
    t_presolve = time.time() - tp


    tp = time.time()
    lp_m, _, _ = build_basic_model(weights, N, p, relax=True)
    lp_m.Params.TimeLimit = max(1., remaining_time(t0, time_limit))
    lp_m.optimize()
    base_lp = lp_m.ObjVal if lp_m.SolCount > 0 else np.nan
    t_base_lp = time.time() - tp


    tp = time.time()
    m, x_pos, x_neg, x_all, y = build_reduced_model(
        weights, N, p, red, relax=True,
        disagg_threshold=p - 1, use_packing=True)
    fully_disagg_reps = red["fully_disagg_reps"]
    m.Params.TimeLimit = max(1., remaining_time(t0, time_limit))
    m.optimize()
    red_lp = m.ObjVal if m.SolCount > 0 else np.nan
    t_red_lp = time.time() - tp

    root_budget = max(10.0, root_time_fraction * time_limit)
    

    root_stats = _run_proposed_root_cuts(
        m, x_pos, x_neg, y, p, tci_pairs, budget_pairs,
        fi_pos, fi_neg, red["pos_reps"], red["neg_reps"], fully_disagg_reps,
        t0_global=t0, time_limit=root_budget, max_rounds=max_rounds,
        top_k_pos=top_k_pos, top_k_neg=top_k_neg, conv_tol=conv_tol,
        max_cuts=max_cuts, root_order=root_cut_order,
        gs3_per_round=gs3_per_round, max_cycles=max_root_cycles)

    lp_after_cc      = root_stats["lp_after_cc"]
    lp_after_tci     = root_stats["lp_after_tci"]
    lp_after_gs3     = root_stats["lp_after_gs3"]
    lp_after_budget  = root_stats["lp_after_budget"]
    cc_n             = root_stats["cc_n"]
    cc_rnds          = root_stats["cc_rnds"]
    t_cc_loop        = root_stats["t_cc_loop"]
    tci_n            = root_stats["tci_n"]
    tci_rnds         = root_stats["tci_rnds"]
    t_tci_loop       = root_stats["t_tci_loop"]
    gs3_n            = root_stats["gs3_n"]
    gs3_rnds         = root_stats["gs3_rnds"]
    t_gs3_loop       = root_stats["t_gs3_loop"]
    budget_n         = root_stats["budget_n"]
    budget_rnds      = root_stats["budget_rnds"]
    bud1_root        = root_stats["bud1_root"]
    bud2_root        = root_stats["bud2_root"]
    t_budget_loop    = root_stats["t_budget_loop"]
    total_root_cuts  = root_stats["total_cuts"]
    n_cycles         = root_stats["n_cycles"]
    n_pruned_cycles  = root_stats["n_pruned"]
    t_prune_cycles   = root_stats["t_prune"]

    tp_prune_final = time.time()
    n_pruned_final = _prune_slack_constraints(
        m, root_stats["cut_constrs"], slack_tol=PRUNE_SLACK_TOL, keep_recent=0)
    t_prune_final = time.time() - tp_prune_final
    t_prune_total = t_prune_cycles + t_prune_final


    heur_inst = HeuristicInstance(weights, N, p)
    heuristic = dict(obj=np.nan, facilities=[], after_one=np.nan,
                     after_two=np.nan, time=0.0, used_after2=0, used=0, type="NOT_RUN")

    if remaining_time(t0, time_limit) > 2.0:
        heuristic = run_simple_heuristic(heur_inst)
        heuristic["used"] = 1
        print(f"      Heuristic [{heuristic['type']}] incumbent used: obj={heuristic['obj']:.4f} "
              f"time={heuristic['time']:.2f}s")

    for r in x_neg: x_neg[r].BranchPriority = 0
    for r in x_pos: x_pos[r].BranchPriority = 0

    for i in range(n):
        neg_count = sum(1 for r in red["neg_reps"] if i in fi_neg[r])
        pos_count = sum(1 for r in red["pos_reps"] if i in fi_pos[r])
        y[i].BranchPriority = 1 + 2 * neg_count + pos_count


    tp = time.time()
    for v in x_all.values(): v.VType = GRB.BINARY
    for v in y.values():     v.VType = GRB.BINARY
    m.update()

    if heuristic.get("used", 0) == 1 and heuristic["facilities"]:
        apply_mip_start_from_facilities(m, x_all, y, red, heuristic["facilities"])


    stats = {
        "tci_added": 0, "gs3_added": 0, "bud1_added": 0, "bud2_added": 0,
        "mipsol_improved": 0, "cc_dis_added": 0,
    }
    cb = None
    if enable_callbacks:
        cb = make_proposed_bc_callback(
            n, p, x_pos, x_neg, y, tci_pairs, budget_pairs, fi_pos, fi_neg,
            red["pos_reps"], red["neg_reps"], stats, heur_inst,
            fully_disagg_reps=fully_disagg_reps,
            top_k_pos=top_k_pos, top_k_neg=top_k_neg,
            tol=CALLBACK_CUT_VIOL_TOL, gs3_mode=cb_gs3_mode,
            gs3_every_k=gs3_every_k, budget_every_k=budget_every_k,
            top_k_neg_cb=top_k_neg_cb)

    m.Params.TimeLimit  = max(1., remaining_time(t0, time_limit))
    m.Params.MIPGap     = 0.0
    m.Params.Threads    = 1
    m.Params.Presolve   = 2
    m.Params.PreCrush   = 1
    m.Params.MIPFocus   = 3  
    m.Params.NodeMethod = 1
    m.Params.Cuts       = 2
    m.Params.CoverCuts  = 2
    m.Params.MIRCuts    = 2
    m.Params.GUBCoverCuts = 2
    m.Params.CutPasses  = 4
    m.Params.OutputFlag = 1

    cb_tag = f"CBALL({cb_gs3_mode})" if enable_callbacks else "NOCB"
    m.Params.LogFile = os.path.join(
        LOG_FOLDER, f"Proposed_BnC_SIMPLE_{cb_tag}_{fname}.log")

    if enable_callbacks:
        m.optimize(cb)
    else:
        m.optimize()
    t_mip = time.time() - tp

    obj = m.ObjVal if m.SolCount > 0 else np.nan
    bnd = getattr(m, "ObjBound", np.nan)
    t_total = time.time() - t0

    return dict(
        obj=obj, gap=rel_gap(obj, bnd), time=t_total,
        nodes=m.NodeCount, status=m.Status,
        base_lp=base_lp, red_lp=red_lp,
        lp_after_cc=lp_after_cc, lp_after_tci=lp_after_tci, 
        lp_after_gs3=lp_after_gs3, lp_after_budget=lp_after_budget,
        t_presolve=t_presolve, t_base_lp=t_base_lp, t_red_lp=t_red_lp,
        t_cc_loop=t_cc_loop, t_tci_loop=t_tci_loop,
        t_gs3_loop=t_gs3_loop, t_budget_loop=t_budget_loop,
        t_prune=t_prune_total,
        t_mip=t_mip, t_total=t_total,
        t_heur=heuristic.get("time", 0.0),
        cc_lp=cc_n, cc_lp_rounds=cc_rnds,
        tci_lp=tci_n, tci_lp_rounds=tci_rnds,
        gs3_lp=gs3_n, gs3_lp_rounds=gs3_rnds,
        budget_lp=budget_n, budget_lp_rounds=budget_rnds,
        bud1_root=bud1_root, bud2_root=bud2_root,
        n_root_cycles=n_cycles,
        n_pruned_cuts=n_pruned_cycles + n_pruned_final,
        final_model_rows=m.NumConstrs,
        n_fully_disagg_reps=len(fully_disagg_reps),
        m3_cc_dis_cb=stats["cc_dis_added"],
        tci_cb=stats["tci_added"], gs3_cb=stats["gs3_added"],
        bud1_cb=stats["bud1_added"], bud2_cb=stats["bud2_added"],
        total_cuts=total_root_cuts, n_tci_pairs=len(tci_pairs),
        root_order=root_stats["root_order"],
        callbacks_enabled=int(bool(enable_callbacks)),
        cb_gs3_mode=cb_gs3_mode,
        heuristic_used=heuristic.get("used", 0),
        heuristic_type=heuristic.get("type", "NOT_RUN"),
        heuristic_obj=heuristic.get("obj", np.nan),
        heuristic_after_one=heuristic.get("after_one", np.nan),
        heuristic_after_two=heuristic.get("after_two", np.nan),
        heuristic_used_after2=heuristic.get("used_after2", 0),
        heuristic_facilities=" ".join(str(i) for i in heuristic.get("facilities", [])),
    )


# Section 5.5: comparison metrics.
def compare_proposed_vs_lv_idt(lv_idt_result, proposed_result):
    """Compare root bounds, wall-clock times, and terminal gaps (Section 5.5)."""
    m2_root_lp = lv_idt_result.get("lp_after_tci", np.nan)
    m3_root_lp = proposed_result.get("lp_after_budget", np.nan)

    lp_gap_closed = np.nan
    lp_gap_closed_pct = np.nan
    if np.isfinite(m2_root_lp) and np.isfinite(m3_root_lp):
        lp_gap_closed = m2_root_lp - m3_root_lp
        lp_gap_closed_pct = 100.0 * lp_gap_closed / max(1.0, abs(m2_root_lp))

    time_saved_s = np.nan
    time_saved_pct = np.nan
    if np.isfinite(lv_idt_result.get("t_total", np.nan)) and np.isfinite(proposed_result.get("t_total", np.nan)) and lv_idt_result["t_total"] > 0:
        time_saved_s = lv_idt_result["t_total"] - proposed_result["t_total"]
        time_saved_pct = 100.0 * time_saved_s / lv_idt_result["t_total"]

    gap_closed_pp = np.nan
    if np.isfinite(lv_idt_result.get("gap", np.nan)) and np.isfinite(proposed_result.get("gap", np.nan)):
        gap_closed_pp = (lv_idt_result["gap"] - proposed_result["gap"]) * 100.0

    both_solved = (lv_idt_result.get("status") == GRB.OPTIMAL) and (proposed_result.get("status") == GRB.OPTIMAL)

    return dict(
        m2_root_lp=m2_root_lp, m3_root_lp=m3_root_lp,
        lp_gap_closed=lp_gap_closed, lp_gap_closed_pct=lp_gap_closed_pct,
        time_saved_s=time_saved_s, time_saved_pct=time_saved_pct,
        gap_closed_pp=gap_closed_pp, both_solved=int(both_solved),
    )


def print_proposed_vs_lv_idt(cmp_):
    print("\n    -- Proposed-B&C vs Lv-IDT (literature baseline) -------------------------")
    def _f(v, suf=""):
        return f"{v:.4f}{suf}" if np.isfinite(v) else "N/A"
    print(f"      Root LP bound      Lv-IDT={_f(cmp_['m2_root_lp'])}   Proposed-B&C={_f(cmp_['m3_root_lp'])}")
    print(f"      LP bound tightened by Proposed-B&C: {_f(cmp_['lp_gap_closed'])}  ({_f(cmp_['lp_gap_closed_pct'], '%')})")
    print(f"      Time: Proposed-B&C saved {_f(cmp_['time_saved_s'], 's')}  ({_f(cmp_['time_saved_pct'], '%')})")
    if np.isfinite(cmp_['gap_closed_pp']):
        print(f"      Terminal gap closed by Proposed-B&C: {_f(cmp_['gap_closed_pp'])} percentage points")
    print(f"    {'-'*68}")


# Sections 5.4-5.5: benchmark execution and result export.
if __name__ == "__main__":
    results = []
    all_files = instance_files(INSTANCE_FOLDER)
    files = [f for f in all_files if parse_p_from_filename(f) <= 10]

    print(f"Found {len(files)} T1-format instances (with p <= 10) in '{INSTANCE_FOLDER}'")
    print(f"Time limit: {TIME_LIMIT_PER_INSTANCE}s per method per instance")
    print(f"Log Output: Enabled for B&B and saved to '{LOG_FOLDER}'")
    print("Proposed-B&C heuristic type: SIMPLE")
    print(f"Proposed-B&C root cut order: {PROPOSED_ROOT_CUT_ORDER}")
    print(f"Proposed-B&C callbacks enabled: {PROPOSED_ENABLE_CALLBACKS} (GS3 Mode: {PROPOSED_CB_GS3_MODE})")
    print(f"Lv-IDT baseline: full disaggregation, P3 packing, dominance reduction, 2-CI cuts")
    print()

    for idx, path in enumerate(files, 1):
        fname = os.path.basename(path)
        print("\n" + "="*110)
        print(f"[{idx}/{len(files)}]  {fname}")
        print("="*110)
        n, p, R, weights, N = load_instance(path)
        n_pos = sum(1 for w in weights if w > 0)
        n_neg = sum(1 for w in weights if w < 0)
        print(f"n={n}  p={p}  radius={R:.4f}  pos={n_pos}  neg={n_neg}")

        print("\n-- [Gurobi] --")
        gurobi_result = solve_gurobi(weights, N, p, fname, time_limit=TIME_LIMIT_PER_INSTANCE)

        print("\n-- [Lv-IDT] literature baseline --")
        lv_idt_result = solve_lv_idt(weights, N, p, fname, time_limit=TIME_LIMIT_PER_INSTANCE)

        print(f"\n-- [Proposed-B&C] cycled root cuts + hybrid disagg + layered CB (Heur=SIMPLE, GS3={PROPOSED_CB_GS3_MODE}) --")
        proposed_result = solve_proposed_bc(
            weights, N, p, fname, time_limit=TIME_LIMIT_PER_INSTANCE,
            root_cut_order=PROPOSED_ROOT_CUT_ORDER,
            enable_callbacks=PROPOSED_ENABLE_CALLBACKS,
            cb_gs3_mode=PROPOSED_CB_GS3_MODE)

        print(f"\n    -- Per-Instance Summary: {fname} -------------------------------")
        print(f"    {'Metric':<22} | {'Gurobi':<15} | {'Lv-IDT':<15} | {'Proposed-B&C':<20}")
        print(f"    {'-'*82}")
        print(f"    {'Status':<22} | {gurobi_result['status']:<15} | {lv_idt_result['status']:<15} | {proposed_result['status']:<20}")
        print(f"    {'Obj Value':<22} | {gurobi_result['obj']:<15.4f} | {lv_idt_result['obj']:<15.4f} | {proposed_result['obj']:<20.4f}")
        print(f"    {'MIP Gap':<22} | {gurobi_result['gap']:<15.4%} | {lv_idt_result['gap']:<15.4%} | {proposed_result['gap']:<20.4%}")
        print(f"    {'Total Time (s)':<22} | {gurobi_result['time']:<15.2f} | {lv_idt_result['time']:<15.2f} | {proposed_result['time']:<20.2f}")
        print(f"    {'Nodes':<22} | {gurobi_result['nodes']:<15.0f} | {lv_idt_result['nodes']:<15.0f} | {proposed_result['nodes']:<20.0f}")
        print(f"    {'-'*82}")

        def _fmt_lp(v): return f"{v:.4f}" if np.isfinite(v) else "N/A"
        print(f"    {'Base LP':<22} | {_fmt_lp(gurobi_result['base_lp']):<15} | {_fmt_lp(lv_idt_result['base_lp']):<15} | {_fmt_lp(proposed_result['base_lp']):<20}")
        print(f"    {'Reduced LP':<22} | {'N/A':<15} | {_fmt_lp(lv_idt_result['red_lp']):<15} | {_fmt_lp(proposed_result['red_lp']):<20}")
        print(f"    {'LP after CC':<22} | {'N/A':<15} | {'N/A':<15} | {_fmt_lp(proposed_result['lp_after_cc']):<20}")
        print(f"    {'LP after 2-CI':<22} | {'N/A':<15} | {_fmt_lp(lv_idt_result['lp_after_tci']):<15} | {_fmt_lp(proposed_result['lp_after_tci']):<20}")
        print(f"    {'LP after 3-CI':<22} | {'N/A':<15} | {'N/A':<15} | {_fmt_lp(proposed_result['lp_after_gs3']):<20}")
        print(f"    {'LP after Budget':<22} | {'N/A':<15} | {'N/A':<15} | {_fmt_lp(proposed_result['lp_after_budget']):<20}")
        print(f"    {'-'*82}")
        print(f"    {'Root Cycles Run':<22} | {'N/A':<15} | {'N/A':<15} | {proposed_result['n_root_cycles']:<20}")
        print(f"    {'Cuts Pruned':<22} | {'N/A':<15} | {'N/A':<15} | {proposed_result['n_pruned_cuts']:<20}")
        print(f"    {'Final Model Rows':<22} | {'N/A':<15} | {'N/A':<15} | {proposed_result['final_model_rows']:<20}")
        print(f"    {'Root Order':<22} | {'N/A':<15} | {'N/A':<15} | {proposed_result['root_order']:<20}")
        print(f"    {'Root CC Cuts':<22} | {'0':<15} | {'0':<15} | {proposed_result['cc_lp']:<20}")
        print(f"    {'Root 2-CI Cuts':<22} | {'0':<15} | {lv_idt_result['tci_lp']:<15} | {proposed_result['tci_lp']:<20}")
        print(f"    {'Root 3-CI Cuts':<22} | {'0':<15} | {'0':<15} | {proposed_result['gs3_lp']:<20}")
        print(f"    {'Root Bud1 Cuts':<22} | {'0':<15} | {'0':<15} | {proposed_result['bud1_root']:<20}")
        print(f"    {'Root Bud2 Cuts':<22} | {'0':<15} | {'0':<15} | {proposed_result['bud2_root']:<20}")
        print(f"    {'CB Enabled (GS3)':<22} | {'N/A':<15} | {'N/A':<15} | {str(proposed_result['callbacks_enabled']) + ' (' + proposed_result['cb_gs3_mode'] + ')':<20}")
        print(f"    {'CB CCdis Cuts':<22} | {'0':<15} | {'0':<15} | {proposed_result['m3_cc_dis_cb']:<20}")
        print(f"    {'CB 2-CI Cuts':<22} | {'0':<15} | {lv_idt_result['tci_cb']:<15} | {proposed_result['tci_cb']:<20}")
        print(f"    {'CB 3-CI Cuts':<22} | {'0':<15} | {'0':<15} | {proposed_result['gs3_cb']:<20}")
        print(f"    {'CB Bud1 Cuts':<22} | {'0':<15} | {'0':<15} | {proposed_result['bud1_cb']:<20}")
        print(f"    {'CB Bud2 Cuts':<22} | {'0':<15} | {'0':<15} | {proposed_result['bud2_cb']:<20}")
        print(f"    {'Heur Type':<22} | {'N/A':<15} | {'N/A':<15} | {proposed_result['heuristic_type']:<20}")
        print(f"    {'Heur Obj':<22} | {'N/A':<15} | {'N/A':<15} | {_fmt_lp(proposed_result['heuristic_obj']):<20}")
        print(f"    {'-'*82}")

        cmp_ = compare_proposed_vs_lv_idt(lv_idt_result, proposed_result)
        print_proposed_vs_lv_idt(cmp_)

        # Preserve legacy CSV field names for existing table-generation scripts.
        results.append(dict(
            instance=fname, n=n, p=p, radius=R, n_pos=n_pos, n_neg=n_neg,
            base_lp=lv_idt_result["base_lp"], red_lp=lv_idt_result["red_lp"],
            m2_lp_after_tci=lv_idt_result["lp_after_tci"],
            m3_lp_after_cc=proposed_result["lp_after_cc"],
            m3_lp_after_tci=proposed_result["lp_after_tci"],
            m3_lp_after_gs3=proposed_result["lp_after_gs3"],
            m3_lp_after_budget=proposed_result["lp_after_budget"],
            lp_imp_presolve_ia_dom=lv_idt_result["base_lp"] - lv_idt_result["red_lp"],
            m2_lp_imp_tci=lv_idt_result["red_lp"] - lv_idt_result["lp_after_tci"],
            m3_lp_imp_cc=proposed_result["red_lp"] - proposed_result["lp_after_cc"],
            m3_lp_imp_tci=proposed_result["lp_after_cc"] - proposed_result["lp_after_tci"] if proposed_result["root_order"] == "TCI_FIRST" else proposed_result["lp_after_gs3"] - proposed_result["lp_after_tci"],
            m3_lp_imp_gs3=proposed_result["lp_after_tci"] - proposed_result["lp_after_gs3"] if proposed_result["root_order"] == "TCI_FIRST" else proposed_result["lp_after_cc"] - proposed_result["lp_after_gs3"],
            m3_lp_imp_budget=(proposed_result["lp_after_gs3"] if proposed_result["root_order"] == "TCI_FIRST" else proposed_result["lp_after_tci"]) - proposed_result["lp_after_budget"],
            m1_obj=gurobi_result["obj"], m1_gap=gurobi_result["gap"], m1_nodes=gurobi_result["nodes"], m1_status=gurobi_result["status"], m1_solved=int(gurobi_result["status"] == GRB.OPTIMAL), m1_t_base_lp=gurobi_result["t_base_lp"], m1_t_mip=gurobi_result["t_mip"], m1_t_total=gurobi_result["t_total"],
            m2_obj=lv_idt_result["obj"], m2_gap=lv_idt_result["gap"], m2_nodes=lv_idt_result["nodes"], m2_status=lv_idt_result["status"], m2_solved=int(lv_idt_result["status"] == GRB.OPTIMAL), m2_t_presolve=lv_idt_result["t_presolve"], m2_t_base_lp=lv_idt_result["t_base_lp"], m2_t_red_lp=lv_idt_result["t_red_lp"], m2_t_tci_loop=lv_idt_result["t_tci_loop"], m2_t_mip=lv_idt_result["t_mip"], m2_t_total=lv_idt_result["t_total"], m2_tci_lp=lv_idt_result["tci_lp"], m2_tci_lp_rounds=lv_idt_result["tci_lp_rounds"], m2_tci_cb=lv_idt_result["tci_cb"], m2_n_pairs=lv_idt_result["n_tci_pairs"],
            m3_obj=proposed_result["obj"], m3_gap=proposed_result["gap"], m3_nodes=proposed_result["nodes"], m3_status=proposed_result["status"], m3_solved=int(proposed_result["status"] == GRB.OPTIMAL), m3_t_presolve=proposed_result["t_presolve"], m3_t_base_lp=proposed_result["t_base_lp"], m3_t_red_lp=proposed_result["t_red_lp"], m3_t_cc_loop=proposed_result["t_cc_loop"], m3_t_tci_loop=proposed_result["t_tci_loop"], m3_t_gs3_loop=proposed_result["t_gs3_loop"], m3_t_budget_loop=proposed_result["t_budget_loop"], m3_t_prune=proposed_result["t_prune"], m3_t_heur=proposed_result["t_heur"], m3_t_mip=proposed_result["t_mip"], m3_t_total=proposed_result["t_total"], 
            m3_cc_lp=proposed_result["cc_lp"], m3_cc_lp_rounds=proposed_result["cc_lp_rounds"], m3_tci_lp=proposed_result["tci_lp"], m3_tci_lp_rounds=proposed_result["tci_lp_rounds"], m3_gs3_lp=proposed_result["gs3_lp"], m3_gs3_lp_rounds=proposed_result["gs3_lp_rounds"], m3_budget_lp=proposed_result["budget_lp"], m3_budget_lp_rounds=proposed_result["budget_lp_rounds"], m3_bud1_root=proposed_result["bud1_root"], m3_bud2_root=proposed_result["bud2_root"], 
            m3_n_root_cycles=proposed_result["n_root_cycles"], m3_n_fully_disagg_reps=proposed_result["n_fully_disagg_reps"], m3_n_pruned_cuts=proposed_result["n_pruned_cuts"], m3_final_model_rows=proposed_result["final_model_rows"],
            m3_root_order=proposed_result["root_order"], m3_callbacks_enabled=proposed_result["callbacks_enabled"], m3_cb_gs3_mode=proposed_result["cb_gs3_mode"], m3_cc_dis_cb=proposed_result["m3_cc_dis_cb"], m3_tci_cb=proposed_result["tci_cb"], m3_gs3_cb=proposed_result["gs3_cb"], m3_bud1_cb=proposed_result["bud1_cb"], m3_bud2_cb=proposed_result["bud2_cb"], m3_total_cuts=proposed_result["total_cuts"], m3_heuristic_used=proposed_result["heuristic_used"], m3_heuristic_type=proposed_result["heuristic_type"], m3_heuristic_obj=proposed_result["heuristic_obj"], m3_heuristic_after_one=proposed_result["heuristic_after_one"], m3_heuristic_after_two=proposed_result["heuristic_after_two"], m3_heuristic_used_after2=proposed_result["heuristic_used_after2"], m3_heuristic_facilities=proposed_result["heuristic_facilities"],

            cmp_m2_root_lp=cmp_["m2_root_lp"], cmp_m3_root_lp=cmp_["m3_root_lp"],
            cmp_lp_gap_closed=cmp_["lp_gap_closed"], cmp_lp_gap_closed_pct=cmp_["lp_gap_closed_pct"],
            cmp_time_saved_s=cmp_["time_saved_s"], cmp_time_saved_pct=cmp_["time_saved_pct"],
            cmp_gap_closed_pp=cmp_["gap_closed_pp"], cmp_both_solved=cmp_["both_solved"],
        ))
        pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
        print(f"    [saved -> {OUTPUT_CSV}]")

    df = pd.DataFrame(results)
    print("\n" + "="*110)
    print(f"FINAL SUMMARY  ({len(df)} instances, TL={TIME_LIMIT_PER_INSTANCE}s)")
    print("="*110)

    print(f"\n{'Method':<22} {'Solved':>8} {'SGM_total_t':>13} {'Avg_gap%':>10}")
    print("-"*55)
    for sc, tc, gc, lbl in [
        ("m1_solved", "m1_t_total", "m1_gap", "Gurobi"),
        ("m2_solved", "m2_t_total", "m2_gap", "Lv-IDT"),
        ("m3_solved", "m3_t_total", "m3_gap", "Proposed-B&C (Heur=SIMPLE)"),
    ]:
        ns = int(df[sc].sum())
        st = shifted_geomean(df[tc])
        ag = df[gc].mean() * 100
        print(f"{lbl:<22} {ns:>5}/{len(df):<3} {st:>12.2f}s {ag:>9.4f}%")

    print(f"\n{'Phase time breakdown (mean seconds)'}")
    print(f"{'Phase':<32} {'Gurobi':>8} {'Lv-IDT':>8} {'Proposed-B&C':>8}")
    print("-"*60)
    def _avg(col): return df[col].mean() if col in df else np.nan
    def _fmt(v): return f"{v:8.2f}" if np.isfinite(v) else "     N/A"
    for phase, c1, c2, c3 in [
        ("Presolve -> IA -> dom", None, "m2_t_presolve", "m3_t_presolve"),
        ("Base LP solve", "m1_t_base_lp", "m2_t_base_lp", "m3_t_base_lp"),
        ("Reduced LP solve", None, "m2_t_red_lp", "m3_t_red_lp"),
        ("Root CC LP loop", None, None, "m3_t_cc_loop"),
        ("Root 2-CI LP loop", None, "m2_t_tci_loop", "m3_t_tci_loop"),
        ("Root 3-CI LP loop", None, None, "m3_t_gs3_loop"),
        ("Root budget LP loop", None, None, "m3_t_budget_loop"),
        ("Slack pruning", None, None, "m3_t_prune"),
        ("Heuristic", None, None, "m3_t_heur"),
        ("MIP B&C", "m1_t_mip", "m2_t_mip", "m3_t_mip"),
        ("TOTAL", "m1_t_total", "m2_t_total", "m3_t_total"),
    ]:
        v1 = _avg(c1) if c1 else np.nan
        v2 = _avg(c2) if c2 else np.nan
        v3 = _avg(c3) if c3 else np.nan
        print(f"{phase:<32}" + _fmt(v1) + _fmt(v2) + _fmt(v3))


    print(f"\n{'Phase-sum sanity check (mean, should be near 0)'}")
    df["m2_phase_sum"] = df[["m2_t_presolve","m2_t_base_lp","m2_t_red_lp","m2_t_tci_loop","m2_t_mip"]].sum(axis=1)
    df["m3_phase_sum"] = df[["m3_t_presolve","m3_t_base_lp","m3_t_red_lp","m3_t_cc_loop",
                              "m3_t_tci_loop","m3_t_gs3_loop","m3_t_budget_loop","m3_t_prune",
                              "m3_t_heur","m3_t_mip"]].sum(axis=1)
    print(f"  Lv-IDT: mean(t_total - phase_sum) = {(df['m2_t_total'] - df['m2_phase_sum']).mean():+.3f}s")
    print(f"  Proposed-B&C: mean(t_total - phase_sum) = {(df['m3_t_total'] - df['m3_phase_sum']).mean():+.3f}s")

    print(f"\n{'LP-bound tightening (mean delta over all instances)'}")
    print(f"{'Stage':<38} {'Mean delta':>12}")
    print("-"*52)
    for col, lbl in [
        ("lp_imp_presolve_ia_dom", "Base LP -> Reduced LP (CPXC+IA+dom)"),
        ("m2_lp_imp_tci",  "Lv-IDT: Reduced -> after 2-CI"),
        ("m3_lp_imp_cc",   "Proposed-B&C: Reduced -> after root CC"),
        ("m3_lp_imp_tci",  "Proposed-B&C: after CC -> after root TCI"),
        ("m3_lp_imp_gs3",  "Proposed-B&C: after 2-CI -> after root GS3"),
        ("m3_lp_imp_budget", "Proposed-B&C: after 3-CI -> after budget"),
    ]:
        print(f"{lbl:<38} {df[col].mean():>+12.4f}")


    print("\n" + "="*110)
    print("Proposed-B&C vs Lv-IDT -- AGGREGATE COMPARISON")
    print("="*110)

    both_mask = df["cmp_both_solved"] == 1
    n_both = int(both_mask.sum())
    print(f"\nInstances solved to proven optimality by BOTH Lv-IDT and Proposed-B&C: {n_both}/{len(df)}")

    if n_both > 0:
        sub = df[both_mask]
        print(f"\n  Among these {n_both} instances:")
        print(f"    Root LP bound tightened by Proposed-B&C: mean={sub['cmp_lp_gap_closed'].mean():+.4f}"
              f"  ({sub['cmp_lp_gap_closed_pct'].mean():+.2f}% of Lv-IDT's root LP bound), "
              f"median={sub['cmp_lp_gap_closed'].median():+.4f}")
        print(f"    Time saved by Proposed-B&C:               mean={sub['cmp_time_saved_s'].mean():+.2f}s"
              f"  ({sub['cmp_time_saved_pct'].mean():+.2f}%), "
              f"median={sub['cmp_time_saved_s'].median():+.2f}s "
              f"({sub['cmp_time_saved_pct'].median():+.2f}%)")
        n_m3_faster = int((sub["cmp_time_saved_s"] > 0).sum())
        print(f"    Proposed-B&C faster than Lv-IDT on {n_m3_faster}/{n_both} of these instances")


    lp_mask = df["cmp_lp_gap_closed"].notna()
    if lp_mask.any():
        print(f"\n  Root LP bound tightened by Proposed-B&C (all {int(lp_mask.sum())} instances with a valid comparison):")
        print(f"    mean={df.loc[lp_mask,'cmp_lp_gap_closed'].mean():+.4f}"
              f"  ({df.loc[lp_mask,'cmp_lp_gap_closed_pct'].mean():+.2f}%)")


    unsolved_mask = ~both_mask & df["cmp_gap_closed_pp"].notna()
    n_unsolved = int(unsolved_mask.sum())
    if n_unsolved > 0:
        sub_u = df[unsolved_mask]
        print(f"\n  Instances NOT solved by both methods within the time limit: {n_unsolved}")
        print(f"    Terminal gap closed by Proposed-B&C: mean={sub_u['cmp_gap_closed_pp'].mean():+.2f} pp"
              f"  (Lv-IDT avg gap={sub_u['m2_gap'].mean()*100:.2f}%, Proposed-B&C avg gap={sub_u['m3_gap'].mean()*100:.2f}%)")

    print(f"\nResults -> {OUTPUT_CSV}")