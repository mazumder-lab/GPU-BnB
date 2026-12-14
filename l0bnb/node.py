"""
Node in the Branch-and-Bound tree.
"""
from copy import deepcopy
import numpy as np

from .lower_solver import l0bnb_solve
from .upper_solver import heuristic_solve
from .screening import L0_screening, L0_screening_approx
from .utils import get_ratio_threshold


class NodeStatus:
    Initialized = 0
    LowerSolved = 3
    UpperSolved = 4
    Integral = 5
    PrunedBeforeScreening = 6
    L0Screened = 7
    PrunedAfterScreening = 8
    Branching = 9
    Branched = 10

    @staticmethod
    def HasLowerSolved(status):
        return status >= NodeStatus.LowerSolved


class Node:
    def __init__(self, parent, index, ones_index, zeros_index, **kwargs):
        self.X = kwargs.get('X', parent.X if parent else None)
        self.y = kwargs.get('y', parent.y if parent else None)
        self.p = self.X.shape[1]
        self.S_diag = kwargs.get('S_diag', parent.S_diag if parent else None)

        self.l0 = kwargs.get('l0', parent.l0 if parent else None)
        self.l2 = kwargs.get('l2', parent.l2 if parent else None)
        self.M = kwargs.get('M', parent.M if parent else None)

        self.ratio = kwargs.get('ratio', parent.ratio if parent else None)
        self.threshold = kwargs.get('threshold', parent.threshold if parent else None)
        if self.ratio is None or self.threshold is None:
            self.ratio, self.threshold = get_ratio_threshold(self.l0, self.l2, self.M)

        self.parent_dual = parent.dual_value if parent else None
        self.parent_primal = parent.primal_value if parent else None

        self.r = None
        self.gs_xtr = None
        self.gs_xb = None
        if parent:
            if parent.gs_xtr is not None:
                self.gs_xtr = parent.gs_xtr.copy()
            if parent.gs_xb is not None:
                self.gs_xb = parent.gs_xb.copy()
            if parent.r is not None:
                self.r = deepcopy(parent.r)

        self.warm_start = kwargs.get('warm_start', None)

        self.index = index
        self.level = parent.level + 1 if parent else 0

        self.ones_index = ones_index
        self.zeros_index = zeros_index
        self.z = None

        self.upper_bound = None
        self.primal_value = None
        self.dual_value = None

        self.support = None
        self.upper_support = None
        self.upper_beta = None
        self.primal_beta = None

        self.num_ones = {'pre-screening': len(ones_index)}
        self.num_zeros = {'pre-screening': len(zeros_index)}
        self.num_free = {'pre-screening': self.p - len(ones_index) - len(zeros_index)}

        self.status = NodeStatus.Initialized

    def lower_solve(self, int_tol=1e-4, rel_tol=1e-4,
                    tree_upper_bound=np.inf, mio_gap=1e-2,
                    cd_max_itr=100, kkt_max_itr=100):
        sol = l0bnb_solve(
            x=self.X, y=self.y, l0=self.l0, l2=self.l2, m=self.M,
            zlb=self.ones_index, zub=self.zeros_index,
            xi_norm=self.S_diag, rel_tol=rel_tol,
            warm_start=self.warm_start, r=self.r,
            tree_upper_bound=tree_upper_bound, mio_gap=mio_gap,
            gs_xtr=self.gs_xtr, gs_xb=self.gs_xb,
            cd_max_itr=cd_max_itr, kkt_max_itr=kkt_max_itr)

        self.r = sol.r
        self.gs_xtr = sol.gs_xtr
        self.gs_xb = sol.gs_xb

        self.primal_value = sol.primal_value
        self.dual_value = sol.dual_value
        self.primal_beta = sol.beta
        self.z = sol.z
        self.support = sol.support
        self.fixed_lbs = sol.lower_bounds

        self.status = NodeStatus.LowerSolved
        return self.primal_value, self.dual_value

    def upper_solve(self):
        upper_beta, upper_bound, _ = heuristic_solve(
            self.X, self.y, self.l0, self.l2, self.M,
            beta=np.copy(self.primal_beta), z=self.z)

        self.upper_bound = upper_bound
        self.upper_beta = upper_beta
        self.upper_support = set(np.nonzero(upper_beta)[0]) if upper_beta is not None else None
        self.status = NodeStatus.UpperSolved
        return upper_bound

    def L0_screening_approx_method(self, tree_upper_bound, gap_tol):
        num_fix_to_both, fix_to_one, fix_to_zero = L0_screening_approx(
            self.fixed_lbs, tree_upper_bound, gap_tol)
        self.status = NodeStatus.L0Screened
        self.ones_index = self.ones_index | fix_to_one
        self.zeros_index = self.zeros_index | fix_to_zero
        self.num_ones['post-screening'] = len(self.ones_index)
        self.num_zeros['post-screening'] = len(self.zeros_index)
        self.num_free['post-screening'] = self.p - len(self.ones_index) - len(self.zeros_index) + num_fix_to_both
        self.status = NodeStatus.Branching if num_fix_to_both == 0 else NodeStatus.PrunedAfterScreening
        return num_fix_to_both > 0

    @property
    def z_summary(self):
        return {key: getattr(self, key) for key in ['num_ones', 'num_zeros', 'num_free']}
