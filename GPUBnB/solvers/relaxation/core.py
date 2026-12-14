import copy
from time import time
from collections import namedtuple
import torch
import numpy as np
from numba.typed import List
from numba import njit

from numba.core.errors import NumbaDeprecationWarning, NumbaPendingDeprecationWarning, NumbaPerformanceWarning
import warnings

warnings.simplefilter('ignore', category=NumbaDeprecationWarning)
warnings.simplefilter('ignore', category=NumbaPendingDeprecationWarning)

from ._coordinate_descent import cd_loop, cd
from ._proximal_gradient import pg
from ._cost import get_primal_cost, get_dual_cost_given_loss_value, get_primal_cost_torch, get_dual_cost_torch, get_primal_cost_torch2, get_dual_cost_torch2
from ..utils import get_ratio_threshold, compute_relative_gap, trivial_soln, set2arr, nb_set2arr, is_integral, skl_svd #, active_set_to_support
from ...loss_utils import compute_grad
from ..screening import compute_lower_bounds_for_fixed_z_with_optimal_solution, \
                       compute_lower_bounds_for_fixed_z_with_approximate_solution, \
                       compute_lower_bounds_for_fixed_z_with_approximate_solution_new

EPSILON = np.finfo('float').eps


# this one need to be refactored
def _initial_active_set(X, y, beta, zlb, zub, upper_active_set_mask, sp_ratio = 0.2):
    p = X.shape[1]
    corr = np.corrcoef(X,y[:,None],rowvar=False)[:-1,-1]
    sp_thres = int(sp_ratio*p)
    if sp_thres < p:
        argpart = np.argpartition(-np.abs(corr), sp_thres)[:sp_thres]
    else:
        argpart = np.arange(p)
        
    active_set = set(argpart)
    
    active_set = active_set | set(np.where(zlb==1)[0])
    
    active_set = active_set | set(np.where(np.abs(beta)>EPSILON*1e10)[0])
    
    active_set = active_set - set(np.where(~upper_active_set_mask)[0])
    
    active_set = np.array(sorted(active_set),dtype=int)
    return active_set



@njit(cache=True)
def _refined_initial_active_set(loss_name, X, y, beta, l0, l2, M, ratio, threshold, S_diag, zlb, zub, active_set, support, Xb, delta):
    support.clear()
    num_of_similar_supports = 0
    delta_supp = 0
    while num_of_similar_supports < 3:
        delta_supp = 0
        beta, Xb = cd_loop(loss_name, X, y, beta, l0, l2, M, ratio, threshold, S_diag, zlb, zub, active_set, Xb, delta)
        for i in active_set:
            if (beta[i]!=0) and (i not in support):
                support.add(i)
                delta_supp += 1
        if delta_supp == 0:
            num_of_similar_supports += 1
        else:
            num_of_similar_supports = 0
    return support, beta, Xb


def _initialize_active_set_algo(loss_name, X, y, l0, l2, M, ratio, threshold, S_diag, ones_index, zeros_index, upper_active_set_mask, warm_start, delta=1., sp_ratio=0.2):
    p = X.shape[1]
    ones_index = set2arr(ones_index)
    zeros_index = set2arr(zeros_index)
    zlb = np.zeros(p)
    zlb[ones_index] = 1
    zub = np.ones(p)
    zub[zeros_index] = 0
    if S_diag is None:
        S_diag = np.linalg.norm(X, axis=0)**2
    if warm_start is not None:
        support, beta = warm_start['support'], np.copy(warm_start['beta'])
        beta[zeros_index] = 0
        beta[~upper_active_set_mask] = 0
        support = (support - set(zeros_index) - set(np.where(~upper_active_set_mask)[0])) | set(ones_index)
        Xb = warm_start.get('Xb', X@beta)
        active_set = set2arr(support)
    else:
        beta, Xb = trivial_soln(X)
        active_set = _initial_active_set(X, y, beta, zlb, zub, upper_active_set_mask, sp_ratio)
#         support = {0}
#         support, beta, Xb = _refined_initial_active_set(loss_name, X, y, beta, l0, l2, M, ratio, threshold, S_diag, zlb, zub, active_set, support, Xb, delta)
        support = set(active_set)
        
    return beta, Xb, support, zub, zlb, S_diag

def _initialize_active_set_algo_ASPG(loss_name, X, y, l0, l2, M, ratio, threshold, L, ones_index, zeros_index, upper_active_set_mask, warm_start, delta=1.):
    p = X.shape[1]
    ones_index = set2arr(ones_index)
    zeros_index = set2arr(zeros_index)
    zlb = np.zeros(p)
    zlb[ones_index] = 1
    zub = np.ones(p)
    zub[zeros_index] = 0
    if L is None:
        if loss_name == 'lstsq':
            L = skl_svd(X)**2
        elif loss_name == 'logistic':
            L = 0.25*skl_svd(X)**2
        elif loss_name == 'sqhinge':
            L = 2*skl_svd(X)**2
        elif loss_name == 'hbhinge':
            L = skl_svd(X)**2/delta
    if warm_start is not None:
        support, beta = warm_start['support'], np.copy(warm_start['beta'])
        beta[zeros_index] = 0
        beta[~upper_active_set_mask] = 0
        support = (support - set(zeros_index) - set(np.where(~upper_active_set_mask)[0])) | set(ones_index)
        Xb = warm_start.get('Xb', X@beta)
        active_set = set2arr(support)
    else:
        beta, Xb = trivial_soln(X)
        active_set = _initial_active_set(X, y, beta, zlb, zub, upper_active_set_mask)
#         support = {0}
#         support, beta, Xb = _refined_initial_active_set(loss_name, X, y, beta, l0, l2, M, ratio, threshold, S_diag, zlb, zub, active_set, support, Xb, delta)
        support = set(active_set)
        
    return beta, Xb, support, zub, zlb, L



@njit(cache=True, parallel=True)
def _above_threshold_indices(loss_name, X, y, beta, Xb, threshold, zub, upper_active_set_mask, delta):
    grad = compute_grad(loss_name, y, X, beta, Xb, delta)
    above_threshold = np.where((zub*np.abs(grad)-threshold > 0)&upper_active_set_mask)[0]
    return above_threshold, grad

@njit
def relax_ASCD(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, S_diag, beta, Xb, active_set, upper_active_set_mask, delta=1., \
                rel_tol=1e-4, cd_max_itr=100, kkt_max_itr=100, verbose=False):
    '''
    Solve the relaxation problem with active set coordinate descent.
    Input requirement:
        l0,l2,M >= 0
        zlb, zub are vectors with only zeros and ones
        ratio, threshold should be get_ratio_threshold(l0, l2, M)   
        S_diag should be np.linalg.norm(X,axis=0)**2 
        Xb should be X@beta
        beta[~active_set] should be 0 (i.e., beta[i]>0 => i in active_set)
        zlb[~active_set] should be 0 (i.e., zlb[i]=1 => i in active_set)
        upper_active_set_mask[active_set] should be True (i.e., upper_active_set_mask[i]=True => i not in active_set)
    '''
    support = set(active_set)
    cost, loss, _ = get_primal_cost(loss_name, X, y, beta, Xb, l0, l2, M, ratio, threshold, zlb, zub, active_set, delta)
    cd_tol = rel_tol / 2
    if verbose:
        print('cost', cost)
    curiter = 0
    while curiter < kkt_max_itr:
        beta, cost, Xb, loss = cd(loss_name, X, y, beta, cost, l0, l2, M, ratio, threshold, S_diag, zlb, zub, active_set, Xb, cd_tol, cd_max_itr, verbose, delta)
        if verbose:
            print("iter", curiter+1)
            print("cost", cost)
        above_threshold, grad = _above_threshold_indices(loss_name, X, y, beta, Xb, threshold, zub, upper_active_set_mask, delta)
        outliers = list(set(above_threshold) - support)
        if len(outliers) == 0:
            if verbose:
                print("no outliers, computing relative accuracy...")
            dual_cost = get_dual_cost_given_loss_value(X, y, beta, loss, grad, l0, l2, M, ratio, threshold, zlb, zub, active_set)
            if verbose:
                print("dual", dual_cost)
            if compute_relative_gap(cost, dual_cost) < rel_tol:
                break
            else:
                cd_tol /= 100
                old_cost = cost
        
        support = support | set(outliers)
        if len(support) == 0:
            active_set = np.full(0,0)
        else:
            active_set = nb_set2arr(support)
        curiter += 1
        
        #print("outlier support is ",set(outliers))
    if curiter == kkt_max_itr:
        print('Maximum KKT check iterations reached, increase kkt_max_itr '
              'to avoid this warning')
    
    
    active_set = np.where(beta)[0]
    cost, loss, z = get_primal_cost(loss_name, X, y, beta, Xb, l0, l2, M, ratio, threshold, zlb, zub, active_set, delta)
    
    return beta, z, cost, dual_cost, Xb, loss, grad, active_set

@njit
def _relax_ASCD_for_node_base(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, S_diag, beta, Xb, active_set, upper_active_set_mask, delta=1.,
               rel_tol=1e-4, tree_upper_bound=np.inf, mio_gap=0, check_if_integral=True, cd_max_itr=100, kkt_max_itr=100, verbose=False):
    '''
    Solve the relaxation problem with active set coordinate descent for the BnB node purpose.
    Input requirement:
        l0,l2,M >= 0
        zlb, zub are vectors with only zeros and ones
        ratio, threshold should be get_ratio_threshold(l0, l2, M)   
        S_diag should be np.linalg.norm(X,axis=0)**2 
        Xb should be X@beta
        beta[~active_set] should be 0 (i.e., beta[i]>0 => i in active_set)
        zlb[~active_set] should be 0 (i.e., zlb[i]=1 => i in active_set)
        upper_active_set_mask[active_set] should be True (i.e., upper_active_set_mask[i]=True => i not in active_set)
    '''
    support = set(active_set)
    cost, loss, _ = get_primal_cost(loss_name, X, y, beta, Xb, l0, l2, M, ratio, threshold, zlb, zub, active_set, delta)
    cd_tol = rel_tol / 2
    if verbose:
        print('cost', cost)
    curiter = 0
    while curiter < kkt_max_itr:
        beta, cost, Xb, loss = cd(loss_name, X, y, beta, cost, l0, l2, M, ratio, threshold, S_diag, zlb, zub, active_set, Xb, cd_tol, cd_max_itr, verbose, delta)
        if verbose:
            print("iter", curiter+1)
            print("cost", cost)
        above_threshold, grad = _above_threshold_indices(loss_name, X, y, beta, Xb, threshold, zub, upper_active_set_mask, delta)
        outliers = list(set(above_threshold) - support)
        if len(outliers) == 0:
            if verbose:
                print("no outliers, computing relative accuracy...")
            print("dual info", loss,l0,l2,M,ratio,threshold)
            dual_cost = get_dual_cost_given_loss_value(X, y, beta, loss, grad, l0, l2, M, ratio, threshold, zlb, zub, active_set)
            if verbose:
                print("cost ", cost, "dual ", dual_cost)
                
            if not check_if_integral or tree_upper_bound == np.inf:
                cur_gap = -2
                # tree_upper_bound = dual_cost + 1
            else:
                cur_gap = compute_relative_gap(tree_upper_bound,cost)
            
            if cur_gap < mio_gap and tree_upper_bound > dual_cost:
                if (compute_relative_gap(cost, dual_cost) < rel_tol) or \
                        (cd_tol < 1e-8 and check_if_integral):
                    break
                else:
                    cd_tol /= 100
            else:
                break
        
        support = support | set(outliers)
        if len(support) == 0:
            active_set = np.full(0,0)
        else:
            active_set = nb_set2arr(support)
        curiter += 1
    if curiter == kkt_max_itr:
        print('Maximum KKT check iterations reached, increase kkt_max_itr '
              'to avoid this warning')
        
    active_set = np.where(beta)[0]
    cost, loss, z = get_primal_cost(loss_name, X, y, beta, Xb, l0, l2, M, ratio, threshold, zlb, zub, active_set, delta)
    
    return beta, z, cost, dual_cost, Xb, loss, grad, active_set


def relax_ASCD_for_node(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, S_diag, beta, Xb, active_set, upper_active_set_mask, delta=1.,
               rel_tol=1e-4, int_tol=1e-4, tree_upper_bound=np.inf, mio_gap=0, check_if_integral=True, cd_max_itr=100, kkt_max_itr=100, verbose=False):
    '''
    Solve the relaxation problem with active set coordinate descent for the BnB node purpose.
    Input requirement:
        l0,l2,M >= 0
        zlb, zub are vectors with only zeros and ones
        ratio, threshold should be get_ratio_threshold(l0, l2, M)   
        S_diag should be np.linalg.norm(X,axis=0)**2 
        Xb should be X@beta
        beta[~active_set] should be 0 (i.e., beta[i]>0 => i in active_set)
        zlb[~active_set] should be 0 (i.e., zlb[i]=1 => i in active_set)
        upper_active_set_mask[active_set] should be True (i.e., upper_active_set_mask[i]=True => i not in active_set)
    '''
    beta, z, cost, dual_cost, Xb, loss, grad, active_set = \
        _relax_ASCD_for_node_base(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, S_diag, beta, Xb, active_set, upper_active_set_mask, delta,
               rel_tol, tree_upper_bound, mio_gap, check_if_integral, cd_max_itr, kkt_max_itr, verbose)
    prim_dual_gap = compute_relative_gap(cost, dual_cost)
    
    if check_if_integral and prim_dual_gap > rel_tol and is_integral(z, int_tol):
        if verbose:
            print("integral solution obtained: perform exact optimization")
        beta, z, cost, dual_cost, Xb, loss, grad, active_set = _relax_ASCD_for_node_base(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, S_diag, beta, Xb, active_set, upper_active_set_mask, delta,\
                                                                   rel_tol, tree_upper_bound, mio_gap, False, cd_max_itr, kkt_max_itr, verbose)
    
    return beta, z, cost, dual_cost, Xb, loss, grad, active_set

def relax_ASCD_solve(loss_name, X, y, l0, l2, M, ones_index, zeros_index, upper_active_set_mask = None, delta=1.,
                ratio=None, threshold=None, S_diag=None, warm_start=None, 
                rel_tol=1e-4, int_tol=1e-4, tree_upper_bound=np.inf, mio_gap=0, check_if_integral=True, ascd_heuristics=True, 
                cd_max_itr=100, kkt_max_itr=100, compute_fixed_lbs=False, fixed_lb_method='exact', verbose=False, sp_ratio = 0.2):
    
    
    
    st = time()
    
    _sol_str = 'primal_value dual_value support beta z Xb loss sol_time lower_bounds'
    Solution = namedtuple('Solution', _sol_str)
    
    if upper_active_set_mask is None:
        upper_active_set_mask = np.full(X.shape[1], True)
    
    if ratio is None or threshold is None:
        ratio, threshold = get_ratio_threshold(l0, l2, M)
    
    beta, Xb, support, zub, zlb, S_diag = \
        _initialize_active_set_algo(loss_name, X, y, l0, l2, M, \
                                    ratio, threshold, S_diag, ones_index, zeros_index, upper_active_set_mask, warm_start, delta, sp_ratio)
    
    active_set = set2arr(support)
    
    if ascd_heuristics:
        beta, z, cost, dual_cost, Xb, loss, grad, active_set = \
            relax_ASCD_for_node(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, S_diag, beta, Xb, active_set, upper_active_set_mask, delta,
                   rel_tol, int_tol, tree_upper_bound, mio_gap, check_if_integral, cd_max_itr, kkt_max_itr, verbose)
    else:
        beta, z, cost, dual_cost, Xb, loss, grad, active_set = \
            relax_ASCD(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, S_diag, beta, Xb, active_set, upper_active_set_mask, delta, rel_tol, cd_max_itr, kkt_max_itr, verbose)
        
    sol_time = time() - st
    
    if compute_fixed_lbs:
        assert fixed_lb_method in {'exact','approx','approx-new'}
        if fixed_lb_method == 'exact':
            bounds = compute_lower_bounds_for_fixed_z_with_optimal_solution(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_cost, grad, delta)
        elif fixed_lb_method == 'approx':
            bounds = compute_lower_bounds_for_fixed_z_with_approximate_solution(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_cost, grad, loss, delta)
        elif fixed_lb_method == 'approx-new':
            bounds = compute_lower_bounds_for_fixed_z_with_approximate_solution_new(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb,  dual_cost, grad, ratio, threshold, delta)
    else:
        bounds = None
    
    sol = Solution(primal_value=cost, dual_value=dual_cost, support=set(active_set), beta=beta, z=z, Xb = Xb, loss=loss, sol_time=sol_time, lower_bounds=bounds)
    
    return sol




@njit
def relax_ASPG(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, L, beta, Xb, active_set, upper_active_set_mask, delta=1., \
                rel_tol=1e-4, cd_max_itr=100, kkt_max_itr=100, verbose=False):
    '''
    Solve the relaxation problem with active set proximal gradient.
    Input requirement:
        l0,l2,M >= 0
        zlb, zub are vectors with only zeros and ones
        ratio, threshold should be get_ratio_threshold(l0, l2, M)   
        Xb should be X@beta
        beta[~active_set] should be 0 (i.e., beta[i]>0 => i in active_set)
        zlb[~active_set] should be 0 (i.e., zlb[i]=1 => i in active_set)
        upper_active_set_mask[active_set] should be True (i.e., upper_active_set_mask[i]=True => i not in active_set)
    '''
    support = set(active_set)
    cost, loss, _ = get_primal_cost(loss_name, X, y, beta, Xb, l0, l2, M, ratio, threshold, zlb, zub, active_set, delta)
    cd_tol = rel_tol / 2
    if verbose:
        print('cost', cost)
    curiter = 0
    while curiter < kkt_max_itr:
        beta, cost, Xb, loss = pg(loss_name, X, y, beta, cost, l0, l2, M, ratio, threshold, L, zlb, zub, active_set, Xb, cd_tol, cd_max_itr, verbose, delta)
        if verbose:
            print("iter", curiter+1)
            print("cost", cost)
        above_threshold, grad = _above_threshold_indices(loss_name, X, y, beta, Xb, threshold, zub, upper_active_set_mask, delta)
        outliers = list(set(above_threshold) - support)
        if len(outliers) == 0:
            if verbose:
                print("no outliers, computing relative accuracy...")
            dual_cost = get_dual_cost_given_loss_value(X, y, beta, loss, grad, l0, l2, M, ratio, threshold, zlb, zub, active_set)
            if verbose:
                print("dual", dual_cost)
            if compute_relative_gap(cost, dual_cost) < rel_tol:
                break
            else:
                cd_tol /= 100
                old_cost = cost
        
        support = support | set(outliers)
        if len(support) == 0:
            active_set = np.full(0,0)
        else:
            active_set = nb_set2arr(support)
        curiter += 1
    if curiter == kkt_max_itr:
        print('Maximum KKT check iterations reached, increase kkt_max_itr '
              'to avoid this warning')
    
    
    active_set = np.where(beta)[0]
    cost, loss, z = get_primal_cost(loss_name, X, y, beta, Xb, l0, l2, M, ratio, threshold, zlb, zub, active_set, delta)
    
    return beta, z, cost, dual_cost, Xb, loss, grad, active_set


def relax_ASPG_solve(loss_name, X, y, l0, l2, M, ones_index, zeros_index, upper_active_set_mask = None, delta=1.,
                ratio=None, threshold=None, L=None, warm_start=None, 
                rel_tol=1e-4, int_tol=1e-4, tree_upper_bound=np.inf, mio_gap=0, check_if_integral=True, ascd_heuristics=True, 
                cd_max_itr=100, kkt_max_itr=100, compute_fixed_lbs=False, fixed_lb_method='exact', verbose =False):
    st = time()
    
    _sol_str = 'primal_value dual_value support beta z Xb loss sol_time lower_bounds'
    Solution = namedtuple('Solution', _sol_str)
    
    if upper_active_set_mask is None:
        upper_active_set_mask = np.full(X.shape[1], True)
    
    if ratio is None or threshold is None:
        ratio, threshold = get_ratio_threshold(l0, l2, M)
    
    beta, Xb, support, zub, zlb, L = \
        _initialize_active_set_algo_ASPG(loss_name, X, y, l0, l2, M, \
                                    ratio, threshold, L, ones_index, zeros_index,\
                                    upper_active_set_mask, warm_start, delta)
    
    active_set = set2arr(support)
    
    beta, z, cost, dual_cost, Xb, loss, grad, active_set = \
            relax_ASPG(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, L, beta, Xb, active_set, upper_active_set_mask, delta, rel_tol, cd_max_itr, kkt_max_itr, verbose)
        
    sol_time = time() - st
    
    if compute_fixed_lbs:
        assert fixed_lb_method in {'exact','approx','approx-new'}
        if fixed_lb_method == 'exact':
            bounds = compute_lower_bounds_for_fixed_z_with_optimal_solution(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_cost, grad, delta)
        elif fixed_lb_method == 'approx':
            bounds = compute_lower_bounds_for_fixed_z_with_approximate_solution(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_cost, grad, loss, delta)
        elif fixed_lb_method == 'approx-new':
            bounds = compute_lower_bounds_for_fixed_z_with_approximate_solution_new(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb,  dual_cost, grad, ratio, threshold, delta)
    else:
        bounds = None
    
    sol = Solution(primal_value=cost, dual_value=dual_cost, support=set(active_set), beta=beta, z=z, Xb = Xb, loss=loss, sol_time=sol_time, lower_bounds=bounds)
    
    return sol


@torch.no_grad()
def relax_ADMM_solve(loss_name, X, y, l0, l2, M, ones_index, zeros_index, XtY, Xinv, XTX, Y_norm, prune_ver=False, warm_start=None,
                     rho=1, max_iter=100, check_loss=1, rel_tol=1e-4, verbose=True, tree_upper_bound=torch.inf, mio_gap=1e-2, dev='cpu'):

    if isinstance(zeros_index,set):
        zeros_index = np.array(list(zeros_index),dtype='int')
    if isinstance(ones_index,set):
        ones_index = np.array(list(ones_index),dtype='int')
    
    if prune_ver:
        _, p = XTX.shape
        X_dtype = XTX.dtype
    else:
        n, p = X.shape
        X_dtype = X.dtype
        
    zero_tensor = torch.tensor(0.0,device=dev,dtype=X_dtype)
    one_tensor = torch.tensor(1.0,device=dev,dtype=X_dtype)
    M_tensor = torch.tensor(M,device=dev,dtype=X_dtype)
    
        
        
    _sol_str = 'primal_value dual_value support beta v z Xb loss sol_time lower_bounds'
    Solution = namedtuple('Solution', _sol_str)
    tree_upper_bound = torch.tensor(tree_upper_bound).to(dev)
    st = time()
    # warm start
    if warm_start is not None:
        beta = warm_start['ADMM_beta'].clone().to(dev)
        beta[zeros_index] = 0
        v = warm_start['ADMM_v'].clone().to(dev)
    else:
        beta = torch.zeros(p, device=dev,dtype=X_dtype)
        v = torch.zeros(p, device=dev,dtype=X_dtype)
    
    beta_prev = torch.clone(beta)
    cur_rho = (len(Xinv) - 1) // 2
    for i_iter in range(max_iter):
        
        if prune_ver:
            b = Xinv[cur_rho] @ (XtY+rho*beta-v)
        else:    
            b = ADMM_multiply(Xinv[cur_rho], X, n, p, rho, XtY+rho*beta-v)
            
        beta = ADMM_beta(b+v/rho, l0, l2, M, ones_index, zeros_index, rho, zero_tensor, M_tensor)
        v = v + rho*(b-beta)
        
        r_iter = torch.linalg.norm(b-beta)
        s_iter = torch.linalg.norm(beta-beta_prev)
        beta_prev = beta
        
        if (1+i_iter) % check_loss == 0:
            
            if (r_iter > 5 * s_iter) and (cur_rho < len(Xinv)-1):
            
                cur_rho += 1
                rho *= 2
        
            elif (5 * r_iter < s_iter) and (cur_rho >= 1):
                cur_rho -= 1
                rho /= 2
            
            
            if prune_ver:
                cost, loss, z = get_primal_cost_torch2(XTX, XtY, Y_norm, beta, l0, l2, M, ones_index, zeros_index, one_tensor)
                dual_cost = get_dual_cost_torch2(XTX, XtY, Y_norm, b, loss, l0, l2, M, ones_index, zeros_index)
            else:
                cost, loss, z = get_primal_cost_torch(X, y, beta, X@beta, l0, l2, M, ones_index, zeros_index, one_tensor)
                dual_cost = get_dual_cost_torch(X, y, b, loss, X@b, l0, l2, M, ones_index, zeros_index)
                
                if dual_cost > cost:
                    print("Warning: dual value if greater than primal. primal is ",cost.item(),", dual is ",dual_cost.item())
            
            rel_cur = (cost-dual_cost)/torch.max(torch.abs(cost),torch.abs(dual_cost))
            best_cur = (tree_upper_bound - cost)/torch.max(torch.abs(cost),torch.abs(tree_upper_bound))
            
            if verbose:
                print("Iter:", i_iter+1, " cost: ",cost.item()," dual cost: ",dual_cost.item()," gap: ",rel_cur.item(), " Pres: ", r_iter.item(), " Dres: ",s_iter.item(), " rho: ", rho)
            
            if rel_cur < rel_tol or (best_cur >= mio_gap and rel_cur <= mio_gap):
                break
    
    if i_iter == max_iter-1:
        print("Warning: max ADMM iteration reached. Current gap is ",rel_cur)
                
    sol_time = time() - st
    sol = Solution(primal_value=cost.item(), dual_value=dual_cost.item(), support=None, beta=beta, v=v, z=z.cpu().to(torch.float64).numpy(), Xb=None, loss=loss.item(), sol_time=sol_time, lower_bounds=None)
    
    if dev != 'cpu' and verbose:
        allocated_memory = torch.cuda.memory_allocated(dev)
        allocated_memory_gb = allocated_memory / (1024 ** 3)
    
        # Cached memory
        cached_memory = torch.cuda.memory_reserved(dev)
        cached_memory_gb = cached_memory / (1024 ** 3)
        print(f"Allocated Memory: {allocated_memory_gb:.2f} GB",f"  cached Memory: {cached_memory_gb:.2f} GB")
    
    torch.cuda.empty_cache()
    
    return sol 

@torch.no_grad()
def ADMM_multiply(Xinv, X, n, p, rho, vec):
    
    if 3*n > p: 
        return Xinv @ vec
    else:
        return (vec - X.T @ (Xinv @ (X @ vec))) / rho

    
@torch.no_grad()
def ADMM_beta(beta_tilde, l0, l2, M, ones_index, zeros_index, rho, zero_tensor, M_tensor):
    
    ratio = np.sqrt(l0/l2)
    abs_beta = torch.abs(beta_tilde)
    
    if ratio > M:
        threshold = (l0/M+l2*M)/rho
        beta = torch.minimum(torch.maximum(abs_beta - threshold, zero_tensor), M_tensor) * torch.sign(beta_tilde)
    
    else:
        threshold = 2*np.sqrt(l0*l2)/rho
        res = torch.maximum(abs_beta - threshold, zero_tensor)
        beta = torch.where(res < ratio, res, torch.minimum(abs_beta / (1+2*l2/rho),M_tensor)) * torch.sign(beta_tilde)
        
    beta[zeros_index] = 0
    beta[ones_index] = torch.minimum(torch.abs(beta_tilde[ones_index]) * (rho/(rho+2*l2)), M_tensor) * torch.sign(beta_tilde[ones_index])
    
    return beta


@torch.no_grad()
def relax_FPG_solve(loss_name, X, y, l0, l2, M, ones_index, zeros_index, XtY, Xinv, XTX = None, warm_start=None,
                     a_decay=0.5, max_iter=5000, check_loss=50, rel_tol=1e-4, verbose=True, dev='cpu'):

    if isinstance(zeros_index,set):
        zeros_index = np.array(list(zeros_index),dtype='int')
    if isinstance(ones_index,set):
        ones_index = np.array(list(ones_index),dtype='int')
        
    n, p = X.shape
    _sol_str = 'primal_value dual_value support beta z Xb loss sol_time lower_bounds'
    Solution = namedtuple('Solution', _sol_str)
    st = time()
    # warm start
    if warm_start is not None:
        beta = warm_start['ADMM_beta'].clone().to(dev)
        beta[zeros_index] = 0
    else:
        beta = torch.zeros(p, device=dev,dtype=X.dtype)
    
    beta_old = beta.clone()
    alpha_L = 1
    
    for i_iter in range(max_iter):
        
        
        beta_f = beta + (i_iter/(i_iter+3)) * (beta-beta_old)
        beta_old = beta.clone()
        if 2*n < p:
            Xb = X @ beta_f
            grad = X.T @ (Xb-y)
            loss_f = torch.linalg.norm(y-Xb)**2 / 2
        else:
            XTXb = XTX @ beta_f
            grad = XTXb - XtY
            loss_f = beta_f @ XTXb / 2 - XtY@beta_f

            
        while True:
            
            beta_test = beta_f - alpha_L * grad
            beta_test = ADMM_beta(beta_test, l0, l2, M, ones_index, zeros_index, 1/alpha_L)
            
            if 2*n < p:
                loss_new = torch.linalg.norm(y-X@beta_test)**2 / 2
            else:
                loss_new = beta_test @ (XTX@beta_test) / 2 - XtY@beta_test
                
            if loss_new < loss_f + grad@(beta_test-beta_f) + torch.linalg.norm(beta_test-beta_f)**2 / (2*alpha_L):
                beta = beta_test.clone()
                break
            else:
                alpha_L = max(1e-16, alpha_L*a_decay)
                if alpha_L == 1e-16:
                        break
        
        if (1+i_iter) % check_loss == 0:
            
            Xb = X@beta
            cost, loss, z = get_primal_cost_torch(X, y, beta, Xb, l0, l2, M, ones_index, zeros_index)
            dual_cost = get_dual_cost_torch(X, y, beta, loss, Xb, l0, l2, M, ones_index, zeros_index)
            rel_cur = (cost-dual_cost)/torch.max(torch.abs(cost),torch.abs(dual_cost))
            
            if verbose:
                print("Iter:", i_iter+1, " cost: ",cost.item()," dual cost: ",dual_cost.item()," gap: ",rel_cur.item())
            if rel_cur < rel_tol:
                break
                
    
    if i_iter == max_iter-1:
        print("Warning: max FPG iteration reached. Current gap is ",rel_cur.item())
                
    sol_time = time() - st
    sol = Solution(primal_value=cost.item(), dual_value=dual_cost.item(), support=None, beta=beta, z=z.cpu().to(torch.float64).numpy(), Xb=None, loss=loss.item(), sol_time=sol_time, lower_bounds=None)
    
    if dev != 'cpu' and verbose:
        allocated_memory = torch.cuda.memory_allocated(dev)
        allocated_memory_gb = allocated_memory / (1024 ** 3)
    
        # Cached memory
        cached_memory = torch.cuda.memory_reserved(dev)
        cached_memory_gb = cached_memory / (1024 ** 3)
        print(f"Allocated Memory: {allocated_memory_gb:.2f} GB",f"  cached Memory: {cached_memory_gb:.2f} GB")
    
    torch.cuda.empty_cache()
    
    return sol 

@torch.no_grad()
def ADMM_beta_batch(beta_tilde, l0, l2, M, ones_mask, zeros_mask, rho, zero_tensor, M_tensor):
    """
    Batched version of the ADMM_beta function.
    """
    K, p = beta_tilde.shape
    ratio = torch.sqrt(l0 / l2)
    abs_beta_tilde = torch.abs(beta_tilde)

    beta_new = torch.zeros_like(beta_tilde)

    free_mask = ~(ones_mask | zeros_mask)

    # Initialize beta_free
    if ratio > M:
        threshold = (l0 / M + l2 * M) / rho
        beta_free = torch.minimum(torch.maximum(abs_beta_tilde[free_mask] - threshold, zero_tensor), M_tensor) * torch.sign(beta_tilde[free_mask])
    else:
        threshold = 2 * torch.sqrt(l0 * l2) / rho
        res = torch.maximum(abs_beta_tilde[free_mask] - threshold, zero_tensor)
        res_beta = res * torch.sign(beta_tilde[free_mask])
        beta_free = torch.where(
            res < ratio,
            res_beta,
            torch.minimum(abs_beta_tilde[free_mask] / (1 + 2 * l2 / rho), M_tensor) * torch.sign(beta_tilde[free_mask])
        )
    beta_new[free_mask] = beta_free

    # For zeros variables
    beta_new[zeros_mask] = zero_tensor

    # For ones variables
    beta_new[ones_mask] = torch.minimum(
        torch.abs(beta_tilde[ones_mask]) * (rho / (rho + 2 * l2)),
        M_tensor
    ) * torch.sign(beta_tilde[ones_mask])

    return beta_new
    

@torch.no_grad()
def ADMM_multiply_batch(Xinv, X, n, p, rho, vec):
    """
    Batched version of the ADMM_multiply function.
    """
    K = vec.shape[0]
    if 3 * n > p:
        # Use the precomputed inverse
        B = vec @ Xinv.T  # Shape: (K, p)
    else:
        # Use the Woodbury matrix identity
        temp = X @ vec.T  # Shape: (n, K)
        temp = Xinv @ temp  # Shape: (n, K)
        temp = X.T @ temp  # Shape: (p, K)
        B = (vec - temp.T) / rho  # Shape: (K, p)
    return B




