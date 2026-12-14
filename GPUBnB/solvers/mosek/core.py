from time import time
from collections import namedtuple

import numpy as np
from numba.typed import List
from numba import njit

from numba.core.errors import NumbaDeprecationWarning, NumbaPendingDeprecationWarning, NumbaPerformanceWarning
import warnings

warnings.simplefilter('ignore', category=NumbaDeprecationWarning)
warnings.simplefilter('ignore', category=NumbaPendingDeprecationWarning)
warnings.simplefilter('ignore', category=NumbaPerformanceWarning)

from ._mosek_solver import relax_mosek, relax_ASmosek
from ._cost import get_primal_cost, get_dual_cost_given_loss_value
from ..utils import get_ratio_threshold, trivial_soln, set2arr, nb_set2arr, is_integral
from ...loss_utils import compute_grad, compute_loss


from ..screening import compute_lower_bounds_for_fixed_z_with_optimal_solution, \
                       compute_lower_bounds_for_fixed_z_with_approximate_solution, \
                       compute_lower_bounds_for_fixed_z_with_approximate_solution_new

EPSILON = np.finfo('float').eps



# this one need to be refactored
def _initial_active_set(X, y, beta, zlb, zub, upper_active_set_mask):
    p = X.shape[1]
    corr = np.corrcoef(X,y[:,None],rowvar=False)[:-1,-1]
    argpart = np.argpartition(-np.abs(corr), int(0.1*p))[:int(0.1*p)]
    active_set = set(argpart)
    
    active_set = active_set | set(np.where(zlb==1)[0])
    
    active_set = active_set | set(np.where(np.abs(beta)>EPSILON*1e10)[0])
    
    active_set = active_set - set(np.where(~upper_active_set_mask)[0])
    
    active_set = np.array(sorted(active_set),dtype=int)
    return active_set

def _initialize_active_set_algo(loss_name, X, y, l0, l2, M, ratio, threshold, ones_index, zeros_index, upper_active_set_mask, warm_start, delta=1.):
    p = X.shape[1]
    ones_index = set2arr(ones_index)
    zeros_index = set2arr(zeros_index)
    zlb = np.zeros(p)
    zlb[ones_index] = 1
    zub = np.ones(p)
    zub[zeros_index] = 0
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
        support = set(active_set)      # no need to use _refined_initial_active_set
        
    return beta, Xb, support, zub, zlb


#@njit(cache=True, parallel=True)
#@njit(parallel=True)
def _above_threshold_indices(loss_name, X, y, beta, Xb, threshold, zub, upper_active_set_mask, active_set_coeff, delta):
    grad = compute_grad(loss_name, y, X, beta, Xb, delta)
    above_threshold = np.where((zub*np.abs(grad)-threshold*active_set_coeff > 0)&upper_active_set_mask)[0]
    return above_threshold, grad

def relax_mosek_solve(loss_name, X, y, l0, l2, M, ones_index, zeros_index, upper_active_set_mask = None, delta=1., ratio=None, threshold=None, compute_fixed_lbs=False, fixed_lb_method='exact'):
    p = X.shape[1]
    ones_index = set2arr(ones_index)
    zeros_index = set2arr(zeros_index)
    zlb = np.zeros(p)
    zlb[ones_index] = 1
    zub = np.ones(p)
    zub[zeros_index] = 0
    loss_params = {'delta': delta}
    
    beta, z, primal_value, dual_value = relax_mosek(loss_name, X, y, l0, l2, M, zlb, zub, loss_params)
    ## z, primal_value, beta
    support = set(np.where(abs(beta)>1e-6)[0])
    Xb = X@beta
    
    if compute_fixed_lbs:
        assert fixed_lb_method in {'exact','approx','approx-new'}
        grad = compute_grad(loss_name, y, X, beta, Xb, delta)
        if fixed_lb_method == 'exact':
            bounds = compute_lower_bounds_for_fixed_z_with_optimal_solution(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_value, grad, delta)
        elif fixed_lb_method == 'approx':
            loss = compute_loss(loss_name, y, X, beta, Xb, delta)
            bounds = compute_lower_bounds_for_fixed_z_with_approximate_solution(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_value, grad, loss, delta)
        elif fixed_lb_method == 'approx-new':
            bounds = compute_lower_bounds_for_fixed_z_with_approximate_solution_new(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_value, grad, ratio, threshold, delta)
    else:
        bounds = None
    
    _sol_str = 'primal_value dual_value support beta z Xb lower_bounds'
    Solution = namedtuple('Solution', _sol_str)
    sol = Solution(primal_value=primal_value, dual_value=dual_value, support=support, beta=beta, z=z, Xb = Xb, lower_bounds=bounds)
    
    return sol


def relax_ASmosek_for_node(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, beta, Xb, active_set, upper_active_set_mask, active_set_coeff=1., delta=1., int_tol=1e-4, msk_tol=1e-8, check_if_integral=True, kkt_max_itr=100, verbose=False):
    '''
    Solve the relaxation problem with active mosek for the BnB node purpose.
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
    loss_params = {'delta': delta}
    support = set(active_set)
    cost, loss, _ = get_primal_cost(loss_name, X, y, beta, Xb, l0, l2, M, ratio, threshold, zlb, zub, active_set, delta)
    if verbose:
        print('cost', cost)
    curiter = 0
    while curiter < kkt_max_itr:
        beta, z = relax_ASmosek(loss_name, X, y, l0, l2, M, zlb, zub, ratio, active_set, loss_params, tol=msk_tol)
        Xb = X@beta
        loss = compute_loss(loss_name, y, X, beta, Xb, delta)
        if verbose:
            print("iter", curiter+1)
            print("cost", primal_value)
        above_threshold, grad = _above_threshold_indices(loss_name, X, y, beta, Xb, threshold, zub, upper_active_set_mask, active_set_coeff, delta)
        outliers = list(set(above_threshold) - support)
        if len(outliers) == 0:
            if verbose:
                print("no outliers, computing relative accuracy...")
            dual_cost = get_dual_cost_given_loss_value(X, y, beta, loss, grad, l0, l2, M, ratio, threshold, zlb, zub, active_set)
            if verbose:
                print("dual", dual_cost)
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
    
    if not check_if_integral and active_set_coeff > 1 and is_integral(z, int_tol):
        if verbose:
            print("integral solution obtained: perform exact optimization")
        beta, z, cost, dual_cost, Xb, loss, grad, active_set = relax_ASmosek_for_node(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, beta, active_set, upper_active_set_mask, 1., delta, int_tol, False, kkt_max_itr, verbose)
    
    return beta, z, cost, dual_cost, Xb, loss, grad, active_set


def relax_ASmosek_solve(loss_name, X, y, l0, l2, M, ones_index, zeros_index, upper_active_set_mask = None, active_set_coeff=1., delta=1., ratio=None, threshold=None, warm_start=None, int_tol=1e-4, msk_tol=1e-8, check_if_integral=True, kkt_max_itr=100, compute_fixed_lbs=False, fixed_lb_method='exact', verbose =False):
    st = time()
    
    _sol_str = 'primal_value dual_value support beta z Xb loss sol_time lower_bounds'
    Solution = namedtuple('Solution', _sol_str)
    
    if upper_active_set_mask is None:
        upper_active_set_mask = np.full(X.shape[1], True)
    
    if ratio is None or threshold is None:
        ratio, threshold = get_ratio_threshold(l0, l2, M)
    
    beta, Xb, support, zub, zlb = _initialize_active_set_algo(loss_name, X, y, l0, l2, M, ratio, threshold, ones_index, zeros_index, upper_active_set_mask, warm_start, delta)
    
    active_set = set2arr(support)
    beta, z, cost, dual_cost, Xb, loss, grad, active_set = \
        relax_ASmosek_for_node(loss_name, X, y, l0, l2, M, zlb, zub, ratio, threshold, beta, Xb, active_set, upper_active_set_mask, active_set_coeff, delta, int_tol, msk_tol, check_if_integral, kkt_max_itr, verbose)
    sol_time = time() - st
    
    if compute_fixed_lbs:
        assert fixed_lb_method in {'exact','approx','approx-new'}
        if fixed_lb_method == 'exact':
            bounds = compute_lower_bounds_for_fixed_z_with_optimal_solution(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_cost, grad, delta)
        elif fixed_lb_method == 'approx':
            bounds = compute_lower_bounds_for_fixed_z_with_approximate_solution(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_cost, grad, loss, delta)
        elif fixed_lb_method == 'approx-new':
            bounds = compute_lower_bounds_for_fixed_z_with_approximate_solution_new(loss_name, X, y, beta, z, zlb, zub, l0, l2, M, Xb, dual_cost, grad, ratio, threshold, delta)
    else:
        bounds = None
    support = set(np.where(abs(beta)>1e-6)[0])
    sol = Solution(primal_value=cost, dual_value=dual_cost, support=support, beta=beta, z=z, Xb = Xb, loss=loss, sol_time=sol_time, lower_bounds=bounds)
    
    return sol