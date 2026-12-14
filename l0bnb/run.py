"""
Convenience function to solve the L0L2-regularized regression problem
using the L0BnB method with l1CD relaxation and SCIOPT upper bound.

    min  0.5 * ||y - X @ beta||^2  +  l2 * ||beta||^2  +  l0 * ||beta||_0
    s.t. |beta_j| <= M   for all j
"""
import numpy as np
from .bnb_tree import BNBTree


def solve_l0bnb(X_train, y_train, l0, l2, M,
                gap_tol=1e-2, time_limit=14400, max_nodes=10000,
                use_warm_start=True, rel_tol=1e-4,
                cd_max_itr=100, kkt_max_itr=200,
                verbose=True, verbose_node=3, rel_relax=False):
    """
    Solve the L0L2-regularised regression problem via Branch-and-Bound.

    Parameters
    ----------
    X_train : np.ndarray, shape (n, p)
        Training data matrix.
    y_train : np.ndarray, shape (n,)
        Training response vector.
    l0 : float
        L0 (sparsity) penalty.
    l2 : float
        L2 (ridge) penalty.
    M : float
        Big-M bound on |beta_j|.
    gap_tol : float
        Relative MIP gap tolerance for termination.
    time_limit : float
        Wall-clock time limit in seconds.
    max_nodes : int
        Maximum number of BnB nodes to explore.
    use_warm_start : bool
        Whether to warm-start child nodes from their parent.
    rel_tol : float
        Relaxation solver convergence tolerance.
    cd_max_itr : int
        Maximum coordinate descent iterations per solver call.
    kkt_max_itr : int
        Maximum KKT outer iterations per solver call.
    verbose : bool
        Print progress.
    verbose_node : int
        Print every N nodes.
    rel_relax : bool
        If True, use gap_tol directly as relaxation tolerance;
        if False (default), use 0.01 * gap_tol.

    Returns
    -------
    sol : namedtuple
        Fields:
          - cost      : float – optimal objective value
          - beta      : np.ndarray, shape (p,) – optimal coefficients
          - sol_time  : float – total solve time (seconds)
          - lower_bound : float – best lower bound at termination
          - gap       : float – relative gap at termination
          - nodelist  : list[int]
          - timelist  : list[float]
          - ublist    : list[float]
          - lblist    : list[float]
    tree : BNBTree
        The solved tree object (for inspection of node_status, etc.).
    """
    tree = BNBTree(X_train, y_train)
    sol = tree.solve(
        l0, l2, M,
        gap_tol=gap_tol,
        time_limit=time_limit,
        max_nodes=max_nodes,
        use_warm_start=use_warm_start,
        rel_tol=rel_tol,
        cd_max_itr=cd_max_itr,
        kkt_max_itr=kkt_max_itr,
        verbose=verbose,
        verbose_node=verbose_node,
        rel_relax=rel_relax,
    )
    return sol, tree
