"""
Branch-and-Bound tree for the L0L2-regularized regression problem.

This is a self-contained, tidied version that uses:
  - lower solver : l1CD  (L1-penalized coordinate descent relaxation)
  - upper solver : SCIOPT (scipy box-constrained ridge regression)
  - branching    : maxfrac (branch on the most fractional variable)
"""
import sys
import time
from collections import namedtuple

import numpy as np

from .node import Node, NodeStatus
from .upper_solver import heuristic_solve, sci_opt_solve
from .utils import get_ratio_threshold, is_integral, preprocess


# ---------------------------------------------------------------------------
# Branching
# ---------------------------------------------------------------------------

def _max_fraction_branching(z, ones_index, zeros_index):
    p = len(z)
    relax_index = np.array(list(set(range(p)) - ones_index - zeros_index))
    if len(relax_index) == 0:
        return -1
    z_relax = z[relax_index]
    idx = np.argmin(np.abs(z_relax - 0.5))
    return relax_index[idx]


def _branch(current_node, int_tol, use_warm_start):
    branching_variable = _max_fraction_branching(
        current_node.z, current_node.ones_index, current_node.zeros_index)

    def _make_warm_start(node):
        if use_warm_start:
            return {
                'support': node.support.copy() if node.support is not None else None,
                'beta': np.copy(node.primal_beta),
            }
        return None

    if branching_variable == -1:
        left_node = Node(current_node, current_node.index * 2,
                         current_node.ones_index, current_node.zeros_index,
                         warm_start=_make_warm_start(current_node))
        right_node = None
    else:
        new_ones = current_node.ones_index.copy()
        new_ones.add(branching_variable)
        new_zeros = current_node.zeros_index.copy()
        new_zeros.add(branching_variable)

        right_node = Node(current_node, current_node.index * 2 + 1,
                          new_ones, current_node.zeros_index,
                          warm_start=_make_warm_start(current_node))
        left_node = Node(current_node, current_node.index * 2,
                         current_node.ones_index, new_zeros,
                         warm_start=_make_warm_start(current_node))

    current_node.status = NodeStatus.Branched
    return left_node, right_node


# ---------------------------------------------------------------------------
# BNBTree
# ---------------------------------------------------------------------------

class BNBTree:
    def __init__(self, X, y):
        """
        Parameters
        ----------
        X : np.ndarray, shape (n, p)
            Data matrix.
        y : np.ndarray, shape (n,)
            Response vector.
        """
        self.n, self.p, self.X, self.y, self.S_diag = preprocess(X, y)
        self.best_gap = np.inf
        self.max_level = 0
        self.node_status = {}
        self.node_gap_times = {"trace": [], "per_second": {}}

    def solve(self, l0, l2, M, gap_tol=1e-2, int_tol=1e-4,
              rel_tol=1e-4, time_limit=14400, max_nodes=10000,
              use_warm_start=True, cd_max_itr=100, kkt_max_itr=200,
              verbose=True, verbose_node=3, rel_relax=False):
        """
        Solve  min 0.5*||y - X*beta||^2 + l2*||beta||^2 + l0*||beta||_0
               s.t. |beta_j| <= M

        Parameters
        ----------
        l0 : float   – L0 penalty coefficient
        l2 : float   – L2 penalty coefficient
        M  : float   – Big-M bound on |beta_j|
        gap_tol : float – relative MIP gap tolerance
        int_tol : float – integrality tolerance for z
        rel_tol : float – relaxation solver tolerance
        time_limit : float – wall-clock time limit (seconds)
        max_nodes : int – maximum BnB nodes to explore
        use_warm_start : bool – warm-start child nodes
        cd_max_itr : int – max coordinate descent iterations per call
        kkt_max_itr : int – max KKT outer iterations
        verbose : bool
        verbose_node : int – print every N nodes
        rel_relax : bool – if True, use gap_tol directly as relaxation
            tolerance; if False (default), use 0.01 * gap_tol

        Returns
        -------
        (Solution, node_gap_times)
        where Solution is a namedtuple with fields:
            cost, beta, sol_time, lower_bound, gap,
            nodelist, timelist, ublist, lblist

        and node_gap_times is a dict with:
            {
                "trace": [(best_gap, elapsed_time), ...],
                "per_second": {
                    t: {"best_gap": ..., "nodes_solved_cum": ...}, ...
                }
            }
        """
        l0, l2, M = float(l0), float(l2), float(M)
        ratio, threshold = get_ratio_threshold(l0, l2, M)

        st = time.time()
        bnbinfo_nodes, bnbinfo_time, bnbinfo_ub, bnbinfo_lb = [], [], [], []

        self.node_gap_times = {"trace": [], "per_second": {}}

        # ---- no initial warm start (as in the original L0BnB package) ----
        # The full-support SCIOPT warm start that used to be here (backup:
        # bnb_tree.py.fullsupport_warmstart.bak) fit all p features, took over
        # an hour on the census data, gave an upper bound of about l0 * p, and
        # made the root relaxation start from a support of all p features.
        # The original L0BnB starts with UB = infinity and builds the root's
        # active set by screening, which is what happens with warm_start=None.
        upper_bound, upper_beta, support = np.inf, None, None
        warm_start = None

        if verbose:
            print(f"no initial warm start; UB=inf at {time.time() - st:.2f}s")

        # ---- root node ----
        root = Node(None, 1, set(), set(),
                    X=self.X, y=self.y, S_diag=self.S_diag,
                    l0=l0, l2=l2, M=M, ratio=ratio, threshold=threshold,
                    warm_start=warm_start)

        best_search = [[root, float('inf')]]
        primal_values, dual_values = {}, {}
        self.node_status = {root.index: root.status}
        self.max_level = 0

        best_gap = gap_tol + 1
        nodes_solved = 0
        cum_nodes_solved = 0
        max_lower_bound_value = float('inf')

        last_t_written = 0
        last_gap_written = float('inf')

        self.node_gap_times["per_second"][0] = {
            "best_gap": float("inf"),
            "nodes_solved_cum": 0,
        }

        def _ensure_up_to(t: int, current_gap: float):
            nonlocal last_t_written, last_gap_written, cum_nodes_solved
            per_sec = self.node_gap_times["per_second"]
            if t <= last_t_written:
                return
            for s in range(last_t_written + 1, t + 1):
                per_sec[s] = {
                    "best_gap": float(current_gap),
                    "nodes_solved_cum": int(cum_nodes_solved),
                }
            last_t_written = t
            last_gap_written = current_gap

        # ---- main BnB loop ----
        while len(best_search) > 0 and time.time() - st < time_limit:
            # pick node with lowest priority (best-first)
            curr_node, curr_prior, curr_idx = None, float('inf'), -1
            for i_node in range(len(best_search)):
                search_node, search_prior = best_search[i_node]
                if (curr_node is None or search_prior < curr_prior) \
                        and not NodeStatus.HasLowerSolved(search_node.status):
                    curr_prior = search_prior
                    curr_node = search_node
                    curr_idx = i_node

            del best_search[curr_idx]

            # determine relaxation gap tolerance
            rel_gap_tol = gap_tol if rel_relax else 0.01 * gap_tol

            # lower bound
            curr_primal, curr_dual = curr_node.lower_solve(
                int_tol=int_tol, rel_tol=rel_tol,
                tree_upper_bound=upper_bound, mio_gap=rel_gap_tol,
                cd_max_itr=cd_max_itr, kkt_max_itr=kkt_max_itr)

            if curr_dual is None:
                # The KKT-check cap was hit before a dual bound was computed.
                # Fall back to a valid lower bound: the parent's bound (a child's
                # relaxation is never below its parent's), or 0 at the root
                # (the objective is nonnegative).
                curr_dual = (curr_node.parent_dual
                             if curr_node.parent_dual is not None else 0.0)
                curr_node.dual_value = curr_dual
                print(f"[warn] node {curr_node.index}: no dual bound "
                      f"(KKT cap); using fallback bound {curr_dual:.4f}",
                      flush=True)

            if curr_node.parent_dual is not None:
                curr_dual = max(curr_dual, curr_node.parent_dual)
                curr_node.dual_value = curr_dual

            primal_values[curr_node.index] = curr_primal
            dual_values[curr_node.index] = curr_dual
            nodes_solved += 1
            cum_nodes_solved += 1
            self.node_status[curr_node.index] = curr_node.status
            self.max_level = max(self.max_level, curr_node.level)

            # recompute global lower bound
            max_lower_bound_value = float('inf')
            for node_index in dual_values:
                left_index = 2 * node_index
                right_index = 2 * node_index + 1
                if left_index in self.node_status and NodeStatus.HasLowerSolved(self.node_status[left_index]):
                    if (right_index not in self.node_status) or NodeStatus.HasLowerSolved(self.node_status[right_index]):
                        continue
                max_lower_bound_value = min(max_lower_bound_value, dual_values[node_index])

            # upper bound
            curr_upper_bound = curr_node.upper_solve()
            self.node_status[curr_node.index] = curr_node.status

            if curr_upper_bound < upper_bound:
                upper_bound = curr_upper_bound
                upper_beta = curr_node.upper_beta
                support = curr_node.upper_support

            best_gap = (upper_bound - max_lower_bound_value) / abs(upper_bound)
            best_gap = max(0.0, float(best_gap))
            self.best_gap = best_gap
            last_gap_written = best_gap

            elapsed_now = time.time() - st
            self.node_gap_times["trace"].append((self.best_gap, elapsed_now))
            t_bucket = max(1, int(np.ceil(elapsed_now)))
            _ensure_up_to(t_bucket, best_gap)

            if verbose and nodes_solved % verbose_node == 0:
                print(f'n: {nodes_solved}, d: {max_lower_bound_value:.4f}, '
                      f'u: {upper_bound:.4f}, g: {best_gap:.6f}, '
                      f't: {time.time() - st:.1f}s, l: {self.max_level}',
                      flush=True)

            bnbinfo_nodes.append(nodes_solved)
            bnbinfo_time.append(time.time() - st)
            bnbinfo_lb.append(max_lower_bound_value)
            bnbinfo_ub.append(upper_bound)

            # termination?
            if best_gap <= gap_tol or nodes_solved >= max_nodes:
                if best_gap <= gap_tol:
                    print('exit: gap tolerance reached')
                else:
                    print('exit: max nodes reached')

                elapsed_end = time.time() - st
                t_end = int(np.ceil(elapsed_end))
                _ensure_up_to(max(t_end, 0), last_gap_written if np.isfinite(last_gap_written) else best_gap)

                sol = self._package(upper_beta, upper_bound,
                                    max_lower_bound_value, best_gap,
                                    time.time() - st, bnbinfo_nodes,
                                    bnbinfo_time, bnbinfo_ub, bnbinfo_lb)
                return sol, self.node_gap_times

            # integral?
            if is_integral(curr_node.z, int_tol):
                curr_upper_bound = curr_primal
                if curr_upper_bound < upper_bound:
                    upper_bound = curr_upper_bound
                    upper_beta = curr_node.primal_beta
                    support = curr_node.support
                    if verbose:
                        print(f'integral solution found at node {curr_node.index}')
                best_gap = (upper_bound - max_lower_bound_value) / abs(upper_bound)
                best_gap = max(0.0, float(best_gap))
                self.best_gap = best_gap
                curr_node.status = NodeStatus.Integral
                self.node_status[curr_node.index] = curr_node.status

            # branch?
            elif curr_dual < upper_bound:
                left_node, right_node = _branch(curr_node, int_tol, use_warm_start)
                self.node_status[curr_node.index] = curr_node.status

                best_search.append([left_node, curr_dual])
                if left_node is not None:
                    self.node_status[left_node.index] = left_node.status
                if right_node is not None:
                    best_search.append([right_node, curr_dual])
                    self.node_status[right_node.index] = right_node.status

            # prune
            else:
                curr_node.status = NodeStatus.PrunedBeforeScreening
                self.node_status[curr_node.index] = curr_node.status

        if time.time() - st >= time_limit:
            print('exit: time limit')
        else:
            print('exit: all nodes visited')

        if not np.isfinite(best_gap):
            if np.isfinite(upper_bound) and np.isfinite(max_lower_bound_value):
                denom = max(abs(upper_bound), 1e-8)
                best_gap = max(0.0, float((upper_bound - max_lower_bound_value) / denom))
            else:
                best_gap = float(self.best_gap)

        elapsed_end = time.time() - st
        t_end = int(np.ceil(elapsed_end))
        _ensure_up_to(max(t_end, 0), last_gap_written if np.isfinite(last_gap_written) else best_gap)

        sol = self._package(upper_beta, upper_bound, max_lower_bound_value,
                            best_gap, time.time() - st, bnbinfo_nodes,
                            bnbinfo_time, bnbinfo_ub, bnbinfo_lb)
        return sol, self.node_gap_times

    @staticmethod
    def _package(upper_beta, upper_bound, lower_bound, gap, sol_time,
                 nodelist, timelist, ublist, lblist):
        Solution = namedtuple('Solution',
                              'cost beta sol_time lower_bound gap '
                              'nodelist timelist ublist lblist')
        return Solution(cost=upper_bound, beta=upper_beta, gap=gap,
                        lower_bound=lower_bound, sol_time=sol_time,
                        nodelist=nodelist, timelist=timelist,
                        ublist=ublist, lblist=lblist)