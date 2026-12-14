import copy
import sys
import numpy as np
import torch

from .node import Node, NodeStatus
from .solvers.relaxation._coordinate_descent import cd
from .solvers.relaxation._cost import get_dual_cost_given_loss_name, get_primal_cost
from .solvers.utils import set2arr


# ----------------------
# Fast branching helpers
# ----------------------
def _fractional_candidates(z, tol):
    return np.where((z > tol) & (z < 1.0 - tol))[0]


def _exclude_fixed(cand, ones_index, zeros_index):
    if (not ones_index) and (not zeros_index):
        return cand
    fixed = ones_index | zeros_index
    if not fixed:
        return cand
    mask = np.fromiter((i not in fixed for i in cand), dtype=bool, count=cand.size)
    return cand[mask]


def max_fraction_branching(z, ones_index, zeros_index, tol):
    """
    Pick argmin |z_i - 0.5| among fractional variables (tol < z_i < 1-tol),
    excluding fixed indices (ones_index ∪ zeros_index).
    Returns -1 if no candidates.
    """
    # dist = |z - 0.5|
    dist = np.abs(z - 0.5)

    # mask out non-fractional (<= tol or >= 1-tol)
    nonfrac = (z <= tol) | (z >= 1.0 - tol)
    if nonfrac.any():
        dist[nonfrac] = np.inf

    # mask out fixed indices
    if ones_index or zeros_index:
        fixed = ones_index | zeros_index
        if fixed:
            fixed_arr = np.fromiter(fixed, dtype=np.int64, count=len(fixed))
            dist[fixed_arr] = np.inf

    idx = int(np.argmin(dist))
    if not np.isfinite(dist[idx]):
        return -1
    return idx


def new_z(node, index):
    # slightly faster / simpler than copy+add twice
    new_ones_index = set(node.ones_index)
    new_zeros_index = set(node.zeros_index)
    new_ones_index.add(index)
    new_zeros_index.add(index)
    return new_ones_index, new_zeros_index


def max_z_branching(beta, ones_index, zeros_index, tol):
    # Avoid set(range(p)) — build candidate mask once
    p = len(beta)
    if (not ones_index) and (not zeros_index):
        cand = np.arange(p, dtype=np.int64)
    else:
        fixed = ones_index | zeros_index
        if not fixed:
            cand = np.arange(p, dtype=np.int64)
        else:
            mask = np.ones(p, dtype=bool)
            mask[list(fixed)] = False
            cand = np.nonzero(mask)[0]

    if cand.size == 0:
        return -1
    idx = np.argmax(np.abs(beta[cand]))
    return int(cand[idx])


def max_lb_branching(bounds, ones_index, zeros_index, tol):
    p = bounds.shape[0]
    if (not ones_index) and (not zeros_index):
        cand = np.arange(p, dtype=np.int64)
    else:
        fixed = ones_index | zeros_index
        if not fixed:
            cand = np.arange(p, dtype=np.int64)
        else:
            mask = np.ones(p, dtype=bool)
            mask[list(fixed)] = False
            cand = np.nonzero(mask)[0]

    if cand.size == 0:
        return -1
    maxlbs = np.max(bounds, axis=1)
    idx = np.argmax(maxlbs[cand])
    return int(cand[idx])


def min_lb_branching(bounds, ones_index, zeros_index, tol):
    p = bounds.shape[0]
    if (not ones_index) and (not zeros_index):
        cand = np.arange(p, dtype=np.int64)
    else:
        fixed = ones_index | zeros_index
        if not fixed:
            cand = np.arange(p, dtype=np.int64)
        else:
            mask = np.ones(p, dtype=bool)
            mask[list(fixed)] = False
            cand = np.nonzero(mask)[0]

    if cand.size == 0:
        return -1
    minlbs = np.min(bounds, axis=1)
    idx = np.argmin(minlbs[cand])
    return int(cand[idx])


def strong_branching(loss_name, X, y, beta, z, cost, dual_cost, l0, l2, M, ratio, threshold, S_diag,
                    ones_index, zeros_index, tol, act_set, mu=1., maxiter=3000):
    p = len(z)
    if act_set is None:
        active_set = np.array(range(p))
    else:
        active_set = np.array(list(act_set))
    relax_index = np.array(list(set(np.where((z > 0) & (z < 1))[0]) - ones_index - zeros_index))
    if len(relax_index) == 0:
        return -1
    ones_index = set2arr(ones_index)
    zeros_index = set2arr(zeros_index)
    zlb = np.zeros(p)
    zlb[ones_index] = 1
    zub = np.ones(p)
    zub[zeros_index] = 0
    new_bounds = np.full((len(relax_index), 2), cost)

    Xb_parent = X @ beta  # avoid recomputing inside the loop

    for i in range(len(relax_index)):
        zub[relax_index[i]] = 0
        beta0, cost0, Xb0, _ = cd(
            loss_name, X, y, beta, cost, l0, l2, M, ratio, threshold, S_diag, zlb, zub,
            active_set=active_set, Xb=Xb_parent, rel_tol=1e-8, maxiter=maxiter, verbose=False, delta=1.
        )
        new_bounds[i, 0] = cost0
        zub[relax_index[i]] = 1
        zlb[relax_index[i]] = 1
        beta1, cost1, Xb1, _ = cd(
            loss_name, X, y, beta, cost, l0, l2, M, ratio, threshold, S_diag, zlb, zub,
            active_set=active_set, Xb=Xb_parent, rel_tol=1e-8, maxiter=maxiter, verbose=False, delta=1.
        )
        new_bounds[i, 1] = cost1
        zlb[relax_index[i]] = 0

    avg_incr = mu * np.min(new_bounds - cost, axis=1) + (1 - mu) * np.max(new_bounds - cost, axis=1)
    idx = np.argmax(avg_incr)
    return int(relax_index[idx])


def full_strong_branching(loss_name, X, y, beta, z, cost, dual_cost, l0, l2, M, ratio, threshold, S_diag,
                         ones_index, zeros_index, tol, act_set, epsilon=1e-6, maxiter=3000):
    p = len(z)
    if act_set is None:
        active_set = np.array(range(p))
    else:
        active_set = np.array(list(act_set))
    relax_index = np.array(list(set(np.where((z > 0) & (z < 1))[0]) - ones_index - zeros_index))
    if len(relax_index) == 0:
        return -1
    ones_index = set2arr(ones_index)
    zeros_index = set2arr(zeros_index)
    zlb = np.zeros(p)
    zlb[ones_index] = 1
    zub = np.ones(p)
    zub[zeros_index] = 0
    new_bounds = np.full((len(relax_index), 2), cost)

    Xb_parent = X @ beta

    for i in range(len(relax_index)):
        zub[relax_index[i]] = 0
        beta0, cost0, Xb0, _ = cd(
            loss_name, X, y, beta, cost, l0, l2, M, ratio, threshold, S_diag, zlb, zub,
            active_set=active_set, Xb=Xb_parent, rel_tol=1e-8, maxiter=maxiter, verbose=False, delta=1.
        )
        new_bounds[i, 0] = cost0
        zub[relax_index[i]] = 1
        zlb[relax_index[i]] = 1
        beta1, cost1, Xb1, _ = cd(
            loss_name, X, y, beta, cost, l0, l2, M, ratio, threshold, S_diag, zlb, zub,
            active_set=active_set, Xb=Xb_parent, rel_tol=1e-8, maxiter=maxiter, verbose=False, delta=1.
        )
        new_bounds[i, 1] = cost1
        zlb[relax_index[i]] = 0

    prod_incr = np.maximum(new_bounds[:, 1] - dual_cost, epsilon) * np.maximum(new_bounds[:, 0] - dual_cost, epsilon)
    idx = np.argmax(prod_incr)
    return int(relax_index[idx])


def strong_branching_with_scrn_part1(loss_name, X, y, beta, z, cost, old_bounds, l0, l2, M, ratio, threshold, S_diag,
                                    ones_index, zeros_index, tol, act_set, mu=1., maxiter=3000):
    p = len(z)
    if act_set is None:
        active_set = np.array(range(p))
    else:
        active_set = np.array(list(act_set))
    relax_index = np.array(list(set(np.where((z > 0) & (z < 1))[0]) - ones_index - zeros_index))

    ones_index = set2arr(ones_index)
    zeros_index = set2arr(zeros_index)
    zlb = np.zeros(p)
    zlb[ones_index] = 1
    zub = np.ones(p)
    zub[zeros_index] = 0
    new_bounds = np.full((p, 2), cost)
    dual_bounds = old_bounds.copy()

    Xb_parent = X @ beta

    for i in range(len(relax_index)):
        zub[relax_index[i]] = 0
        beta0, cost0, Xb0, _ = cd(
            loss_name, X, y, beta, cost, l0, l2, M, ratio, threshold, S_diag, zlb, zub,
            active_set=active_set, Xb=Xb_parent, rel_tol=1e-8, maxiter=maxiter, verbose=False, delta=1.
        )
        new_bound0 = get_dual_cost_given_loss_name(
            loss_name, X, y, beta0, Xb0, l0, l2, M, ratio,
            threshold, zlb, zub, active_set=np.array(range(p)), delta=1.
        )
        new_bounds[relax_index[i], 0] = cost0
        dual_bounds[relax_index[i], 0] = max(old_bounds[relax_index[i], 0], new_bound0)
        zub[relax_index[i]] = 1
        zlb[relax_index[i]] = 1
        beta1, cost1, Xb1, _ = cd(
            loss_name, X, y, beta, cost, l0, l2, M, ratio, threshold, S_diag, zlb, zub,
            active_set=active_set, Xb=Xb_parent, rel_tol=1e-8, maxiter=maxiter, verbose=False, delta=1.
        )
        new_bound1 = get_dual_cost_given_loss_name(
            loss_name, X, y, beta1, Xb1, l0, l2, M, ratio,
            threshold, zlb, zub, active_set=np.array(range(p)), delta=1.
        )
        new_bounds[relax_index[i], 1] = cost1
        dual_bounds[relax_index[i], 1] = max(old_bounds[relax_index[i], 1], new_bound1)
        zlb[relax_index[i]] = 0

    return new_bounds, dual_bounds


def strong_branching_with_scrn_part2(z, new_bounds, dual_cost, ones_index, zeros_index, tol, mu=1.):
    relax_index = np.array(list(set(np.where((z > 0) & (z < 1))[0]) - ones_index - zeros_index))
    if len(relax_index) == 0:
        return -1
    bounds = new_bounds[relax_index, :]
    avg_incr = mu * np.min(bounds - dual_cost, axis=1) + (1 - mu) * np.max(bounds - dual_cost, axis=1)
    idx = np.argmax(avg_incr)
    return int(relax_index[idx])


def full_strong_branching_with_scrn_part2(z, new_bounds, dual_cost, ones_index, zeros_index, tol, epsilon=1e-6):
    relax_index = np.array(list(set(np.where((z > 0) & (z < 1))[0]) - ones_index - zeros_index))
    if len(relax_index) == 0:
        return -1
    bounds = new_bounds[relax_index, :]
    prod_incr = np.maximum(bounds[:, 1] - dual_cost, epsilon) * np.maximum(bounds[:, 0] - dual_cost, epsilon)
    idx = np.argmax(prod_incr)
    return int(relax_index[idx])


def new_z(node, index):
    new_ones_index = node.ones_index.copy()
    new_ones_index.add(index)
    new_zeros_index = node.zeros_index.copy()
    new_zeros_index.add(index)
    return new_ones_index, new_zeros_index


# ---------------------- WARM START: keep ADMM tensors on CPU ----------------------
def _to_cpu_tensor(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    return x


def branch(current_node, tol, branching_type, use_warm_start, tree_upper_bound,
           mu=1., branch_maxiter=3000, epsilon=1e-6, warm_update=True):
    """
    Fast-path maxfrac: avoid unnecessary warm-start work (no primal_beta copies),
    and keep warm-start tensors as-is (prefer CPU references).
    """

    # ------------------ fast path: maxfrac ------------------
    if branching_type == "maxfrac":
        branching_variable = max_fraction_branching(
            current_node.z,
            current_node.ones_index,
            current_node.zeros_index,
            tol,
        )

        # Warm start for ADMM batch: ONLY what the batch code uses.
        # Avoid copying beta/support; avoid detach/cpu if already CPU.
        warm_start = None
        if use_warm_start:
            if warm_update:
                warm_start = {}
                # Keep references; only move if accidentally on GPU.
                b = current_node.ADMM_beta
                v = current_node.ADMM_v
                if isinstance(b, torch.Tensor) and b.device.type != "cpu":
                    b = b.detach().cpu()
                if isinstance(v, torch.Tensor) and v.device.type != "cpu":
                    v = v.detach().cpu()
                warm_start["ADMM_beta"] = b
                warm_start["ADMM_v"] = v
                if b is None:
                    # The sequential ASCD solver also needs these fields.
                    warm_start["beta"] = np.copy(current_node.primal_beta)
                    warm_start["support"] = current_node.support.copy()
            else:
                warm_start = current_node.warm_start

        if branching_variable == -1:
            left_node = Node(
                current_node,
                current_node.index * 2,
                current_node.ones_index,
                current_node.zeros_index,
                warm_start=warm_start,
            )
            right_node = None
        else:
            new_ones_index, new_zeros_index = new_z(current_node, branching_variable)

            right_node = Node(
                current_node,
                current_node.index * 2 + 1,
                new_ones_index,
                current_node.zeros_index,
                warm_start=warm_start,
            )
            left_node = Node(
                current_node,
                current_node.index * 2,
                current_node.ones_index,
                new_zeros_index,
                warm_start=warm_start,
            )

        current_node.status = NodeStatus.Branched
        return left_node, right_node, 0

    # ------------------ all other strategies: keep your existing logic ------------------
    if branching_type == 'maxz':
        from .tree_utils import max_z_branching  # or keep your original imports/defs
        branching_variable = max_z_branching(current_node.primal_beta, current_node.ones_index, current_node.zeros_index, tol)
    elif branching_type == 'maxlb':
        from .tree_utils import max_lb_branching
        branching_variable = max_lb_branching(current_node.fixed_lbs, current_node.ones_index, current_node.zeros_index, tol)
    elif branching_type == 'minlb':
        from .tree_utils import min_lb_branching
        branching_variable = min_lb_branching(current_node.fixed_lbs, current_node.ones_index, current_node.zeros_index, tol)
    elif branching_type == 'strong':
        from .tree_utils import strong_branching
        branching_variable = strong_branching(
            current_node.loss_name, current_node.X, current_node.y,
            current_node.primal_beta, current_node.z, current_node.primal_value,
            current_node.dual_value, current_node.l0, current_node.l2, current_node.M,
            current_node.ratio, current_node.threshold, current_node.S_diag,
            current_node.ones_index, current_node.zeros_index, tol, None, mu, branch_maxiter
        )
    elif branching_type == 'strong_with_scrn':
        from .tree_utils import strong_branching_with_scrn_part1, strong_branching_with_scrn_part2
        new_bounds, dual_bounds = strong_branching_with_scrn_part1(
            current_node.loss_name, current_node.X, current_node.y,
            current_node.primal_beta, current_node.z, current_node.primal_value,
            current_node.fixed_lbs, current_node.l0, current_node.l2, current_node.M,
            current_node.ratio, current_node.threshold, current_node.S_diag,
            current_node.ones_index, current_node.zeros_index, tol, None, mu, branch_maxiter
        )
        current_node.fixed_lbs = dual_bounds
        second_scrn_prune = current_node.L0_screening(tree_upper_bound)
        if not second_scrn_prune:
            branching_variable = strong_branching_with_scrn_part2(
                current_node.z, new_bounds, current_node.dual_value,
                current_node.ones_index, current_node.zeros_index, tol, mu
            )
        else:
            current_node.status = NodeStatus.PrunedAfterScreening
            return None, None, second_scrn_prune
    elif branching_type == 'strong_act':
        from .tree_utils import strong_branching
        branching_variable = strong_branching(
            current_node.loss_name, current_node.X, current_node.y,
            current_node.primal_beta, current_node.z, current_node.primal_value,
            current_node.dual_value, current_node.l0, current_node.l2, current_node.M,
            current_node.ratio, current_node.threshold, current_node.S_diag,
            current_node.ones_index, current_node.zeros_index, tol, current_node.support,
            mu, branch_maxiter
        )
    elif branching_type == 'strong_act_with_scrn':
        from .tree_utils import strong_branching_with_scrn_part1, strong_branching_with_scrn_part2
        new_bounds, dual_bounds = strong_branching_with_scrn_part1(
            current_node.loss_name, current_node.X, current_node.y,
            current_node.primal_beta, current_node.z, current_node.primal_value,
            current_node.fixed_lbs, current_node.l0, current_node.l2, current_node.M,
            current_node.ratio, current_node.threshold, current_node.S_diag,
            current_node.ones_index, current_node.zeros_index, tol, current_node.support,
            mu, branch_maxiter
        )
        current_node.fixed_lbs = dual_bounds
        second_scrn_prune = current_node.L0_screening(tree_upper_bound)
        if not second_scrn_prune:
            branching_variable = strong_branching_with_scrn_part2(
                current_node.z, new_bounds, current_node.dual_value,
                current_node.ones_index, current_node.zeros_index, tol, mu
            )
        else:
            current_node.status = NodeStatus.PrunedAfterScreening
            return None, None, second_scrn_prune
    elif branching_type == 'full_strong_act':
        from .tree_utils import full_strong_branching
        branching_variable = full_strong_branching(
            current_node.loss_name, current_node.X, current_node.y,
            current_node.primal_beta, current_node.z, current_node.primal_value,
            current_node.dual_value, current_node.l0, current_node.l2, current_node.M,
            current_node.ratio, current_node.threshold, current_node.S_diag,
            current_node.ones_index, current_node.zeros_index, tol, current_node.support,
            epsilon, branch_maxiter
        )
    elif branching_type == 'full_strong_act_with_scrn':
        from .tree_utils import strong_branching_with_scrn_part1, full_strong_branching_with_scrn_part2
        new_bounds, dual_bounds = strong_branching_with_scrn_part1(
            current_node.loss_name, current_node.X, current_node.y,
            current_node.primal_beta, current_node.z, current_node.primal_value,
            current_node.fixed_lbs, current_node.l0, current_node.l2, current_node.M,
            current_node.ratio, current_node.threshold, current_node.S_diag,
            current_node.ones_index, current_node.zeros_index, tol, current_node.support,
            mu, branch_maxiter
        )
        current_node.fixed_lbs = dual_bounds
        second_scrn_prune = current_node.L0_screening(tree_upper_bound)
        if not second_scrn_prune:
            branching_variable = full_strong_branching_with_scrn_part2(
                current_node.z, new_bounds, current_node.dual_value,
                current_node.ones_index, current_node.zeros_index, tol
            )
        else:
            current_node.status = NodeStatus.PrunedAfterScreening
            return None, None, second_scrn_prune
    else:
        raise ValueError(f'branching type {branching_type} is not supported')

    # Keep your existing warm-start behavior for non-maxfrac paths
    warm_start = None
    if use_warm_start:
        if warm_update:
            warm_start = dict()
            warm_start['support'] = current_node.support.copy() if current_node.support is not None else None
            warm_start['ADMM_beta'] = current_node.ADMM_beta.detach().cpu() if current_node.ADMM_beta is not None else None
            warm_start['ADMM_v'] = current_node.ADMM_v.detach().cpu() if current_node.ADMM_v is not None else None
        else:
            warm_start = current_node.warm_start

    if branching_variable == -1:
        if warm_start is not None and warm_update:
            warm_start['beta'] = current_node.primal_beta
        left_node = Node(current_node, current_node.index * 2, current_node.ones_index, current_node.zeros_index, warm_start=warm_start)
        right_node = None
    else:
        new_ones_index, new_zeros_index = new_z(current_node, branching_variable)

        if warm_start is not None and warm_update:
            warm_start['beta'] = np.copy(current_node.primal_beta)

        right_node = Node(current_node, current_node.index * 2 + 1, new_ones_index, current_node.zeros_index, warm_start=warm_start)
        left_node = Node(current_node, current_node.index * 2, current_node.ones_index, new_zeros_index, warm_start=warm_start)

    current_node.status = NodeStatus.Branched
    return left_node, right_node, 0
