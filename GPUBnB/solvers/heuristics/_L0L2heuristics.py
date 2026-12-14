import copy
from time import time
from collections import namedtuple
import math
import torch
import numpy as np
from numba.typed import List
from numba import njit, objmode

from numba.core.errors import NumbaDeprecationWarning, NumbaPendingDeprecationWarning
import warnings

warnings.simplefilter('ignore', category=NumbaDeprecationWarning)
warnings.simplefilter('ignore', category=NumbaPendingDeprecationWarning)

from ._coordinate_descent import L0L2_CD, L0L2_CD_loop
from ._cost import get_L0L2_cost, get_L0L2_cost_torch, get_L0L2_cost_torch2 
from ..utils import compute_relative_gap, set2arr, nb_set2arr, trivial_soln
from ...loss_utils import compute_grad_Lipschitz_sigma, compute_grad

EPSILON = np.finfo('float').eps

def _initial_active_set(X, y, beta, upper_active_set_mask):
    p = X.shape[1]
    corr = np.corrcoef(X,y[:,None],rowvar=False)[:-1,-1]
    argpart = np.argpartition(-np.abs(corr), int(0.2*p))[:int(0.2*p)]
    active_set = set(argpart)
    
    active_set = active_set | set(np.where(np.abs(beta)>EPSILON*1e10)[0])
    
    active_set = active_set - set(np.where(~upper_active_set_mask)[0])
    
    active_set = np.array(sorted(active_set),dtype=int)
    return active_set


@njit
def _refined_initial_active_set(loss_name, X, y, beta, l0, l2, M, S_diag, active_set, support, Xb, delta=1.):
    support.clear()
    num_of_similar_supports = 0
    delta_supp = 0
    while num_of_similar_supports < 3:
        delta_supp = 0
        beta, Xb = L0L2_CD_loop(loss_name, X, y, beta, l0, l2, M, S_diag, active_set, Xb, delta)
        for i in active_set:
            if (beta[i]!=0) and (i not in support):
                support.add(i)
                delta_supp += 1
        if delta_supp == 0:
            num_of_similar_supports += 1
        else:
            num_of_similar_supports = 0
    return support, beta, Xb


def _initialize_active_set_algo(loss_name, X, y, l0, l2, M, S_diag, upper_active_set_mask, warm_start, delta=1.):
    p = X.shape[1]
    if S_diag is None:
        S_diag = np.linalg.norm(X, axis=0)**2
    if warm_start is not None:
        support, beta = warm_start['support'], np.copy(warm_start['beta'])
        beta[~upper_active_set_mask] = 0
        support = support - set(np.where(~upper_active_set_mask)[0])
        Xb = warm_start.get('Xb', X@beta)
        active_set = set2arr(support)
    else:
        beta, Xb = trivial_soln(X)
        active_set = _initial_active_set(X, y, beta, upper_active_set_mask)
        support = {0}
        support, beta, Xb = _refined_initial_active_set(loss_name, X, y, beta, l0, l2, M, S_diag, active_set, support, Xb, delta)
        
    return beta, Xb, support, S_diag


@njit(parallel=True)
def _above_threshold_indices(loss_name,l0,l2,M,X,y,S_diag,beta,Xb,upper_active_set_mask,delta=1.):
    sigma = compute_grad_Lipschitz_sigma(loss_name)
    grad = compute_grad(loss_name, y, X, beta, Xb, delta)
    a = sigma*S_diag/2
    b = -a*2*beta+grad
    criterion = np.where(np.abs(b)/2/(a+l2)<=M, 4*l0*(a+l2)-b**2, a*M**2-np.abs(b)*M+l0+l2*M**2)
    above_threshold = np.where((criterion<0)&(upper_active_set_mask))[0]
    return above_threshold



@njit
def L0L2_ASCD(loss_name, X, y, l0, l2, M, S_diag, beta, Xb, active_set, upper_active_set_mask, delta=1., \
                cd_tol=1e-4, cd_max_itr=100, rel_tol=1e-6, kkt_max_itr=100, timing=False, maxtime=np.inf, verbose=False):
    start_time = 0.
    end_time = 0.
    if timing:
        with objmode(start_time='f8'):
            start_time = time()
    support = set(active_set)
    cost = get_L0L2_cost(loss_name, X, y, beta, Xb, l0, l2, M, active_set, delta)
    old_cost = cost
    if verbose:
        print("cost", cost)
    curiter = 0
    while curiter < kkt_max_itr:
        if timing:
            with objmode(end_time='f8'):
                end_time = time()
            if end_time - start_time > maxtime:
                break
        beta, cost, Xb = L0L2_CD(loss_name, X, y, beta, cost, l0, l2, M, S_diag, active_set, Xb, cd_tol, cd_max_itr, verbose, delta)
        if verbose:
            print("iter", curiter+1)
            print("cost", cost)
        above_threshold = _above_threshold_indices(loss_name,l0,l2,M,X,y,S_diag,beta,Xb,upper_active_set_mask,delta)
        outliers = list(set(above_threshold) - support)
        if len(outliers) == 0:
            if verbose:
                print("no outliers, computing relative accuracy...")
            if compute_relative_gap(cost, old_cost) < rel_tol or cd_tol < 1e-8:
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
    if timing and end_time - start_time > maxtime:
        print('Time limit reached, increase maxtime '
              'to avoid this warning')
    active_set = np.where(beta)[0]
    return beta, cost, Xb, active_set


def L0L2_ASCD_solve(loss_name, X, y, l0, l2, M, upper_active_set_mask=None, delta=1., S_diag=None, warm_start=None, \
                    cd_tol=1e-4, cd_max_itr=100, rel_tol=1e-6, kkt_max_itr=100, timing=False, maxtime=np.inf, verbose=False):
    
    n,p = X.shape
    if upper_active_set_mask is None:
        upper_active_set_mask = np.full(p,True)
    
    beta, Xb, support, S_diag = _initialize_active_set_algo(loss_name, X, y, l0, l2, M, S_diag, upper_active_set_mask, warm_start, delta)
    active_set = set2arr(support)
    
    beta, cost, Xb, active_set =  L0L2_ASCD(loss_name, X, y, l0, l2, M, S_diag, beta, Xb, active_set, upper_active_set_mask, delta, \
                                            cd_tol, cd_max_itr, rel_tol, kkt_max_itr, timing, maxtime, verbose)
    
    return beta, cost, Xb, set(active_set)


@torch.no_grad()
def upper_bound_FPG_solve(X, y, l0, l2, M, support, XtY, XTX, Y_norm, prune_ver=False, upper_rel_tol=1e-4, max_iter = 2000, check_loss = 10, a_decay = 0.5, p_max=10000, verbose = True):
    
    if prune_ver:
        _, p = XTX.shape
        X_dtype = XTX.dtype
        X_dev = XTX.device
    else:
        n, p = X.shape
        X_dtype = X.dtype
        X_dev = X.device
        
    p_s = len(support)
    upper_beta = np.zeros((p,))
    
    if isinstance(support, set):
        support = list(support)
    
    if len(support) != 0:
        
        if prune_ver:
            XTX_supp = XTX[support][:, support]
            XTY_supp = XtY[support]
        else:
            X_support = X[:, support]
            XTY_supp = X_support.T@y
            if p_s <= p_max:
                XTX_supp = X_support.T@X_support
            
        
        alpha_L = min(1,1/(2*l2))
        
        
        if prune_ver or p_s <= p_max:
            beta = torch.linalg.inv(XTX_supp + (2*l2)*torch.eye(p_s,device=X_dev,dtype=X_dtype)) @ XTY_supp
            beta = torch.minimum(torch.maximum(beta, torch.tensor(-M,device=X_dev,dtype=X_dtype)),torch.tensor(M,device=X_dev,dtype=X_dtype))
        else:
            beta = torch.zeros_like(XTY_supp)
        
        beta_old = beta.clone()
        for i_iter in range(max_iter):
            
            beta_f = beta + (i_iter/(i_iter+3)) * (beta-beta_old)
            beta_old = beta.clone()
            if prune_ver:
                grad = XTX_supp@beta_f - XTY_supp + (2*l2) * beta_f
                loss_f = 0.5 * Y_norm + 0.5 * beta_f@(XTX_supp@beta_f) - XTY_supp@beta_f + l2 * torch.linalg.norm(beta_f)**2
            else:
                Xb = X_support@beta_f
                grad = X_support.T @ (Xb-y) + (2*l2) * beta_f
                loss_f = torch.linalg.norm(y-Xb)**2 / 2 + l2 * torch.linalg.norm(beta_f)**2
            
            while True:
            
                beta_test = beta_f - alpha_L * grad 
                beta_test = torch.minimum(torch.maximum(beta_test, torch.tensor(-M,device=X_dev,dtype=X_dtype)),torch.tensor(M,device=X_dev,dtype=X_dtype))
                if prune_ver:
                    loss_new = 0.5 * Y_norm + 0.5 * beta_test@(XTX_supp@beta_test) - XTY_supp@beta_test + l2 * torch.linalg.norm(beta_test)**2
                else:     
                    loss_new = torch.linalg.norm(y-X_support@beta_test)**2 / 2 + l2 * torch.linalg.norm(beta_test)**2
                
                
                if loss_new < loss_f + grad@(beta_test-beta_f) + torch.linalg.norm(beta_test-beta_f)**2 / (2*alpha_L):
                    beta = beta_test.clone()
                    break
                else:
                    alpha_L = max(1e-16, alpha_L*a_decay)
                    if alpha_L == 1e-16:
                        break
            
            if (i_iter+1) % check_loss==0:
                
                if prune_ver:
                    loss = 0.5 * Y_norm + 0.5 * beta@(XTX_supp@beta) - XTY_supp@beta + l0 * p_s
                    upper_bound = loss + l2 * torch.linalg.norm(beta)**2
                    dual_cost = get_L0L2_cost_torch2(XTX_supp, XTY_supp, beta, loss, l2, M)
                else:
                    loss = torch.linalg.norm(y-X_support@beta)**2 / 2 + l0 * p_s 
                    upper_bound = loss + l2 * torch.linalg.norm(beta)**2
                    dual_cost = get_L0L2_cost_torch(X_support, y, beta, loss, X_support@beta, l2, M)
                
                rel_cur = (upper_bound-dual_cost)/torch.max(torch.abs(upper_bound),torch.abs(dual_cost))
                
                if verbose:
                    print("Iter: ",i_iter+1," cost is:",upper_bound.item(), "gap is:",rel_cur.item())
                    
                if rel_cur < upper_rel_tol or alpha_L == 1e-16:
                    break
            
        upper_beta[support] = beta.cpu().to(torch.float64).numpy()
        #print("total iter is ", i_iter)
        
    else:
        if prune_ver:
            upper_bound = torch.Tensor([0.5 * Y_norm])
        else:
            upper_bound = 0.5 * torch.linalg.norm(y) ** 2
    
    return upper_bound.item(), upper_beta


@torch.no_grad()
def ADMM_beta2(beta_tilde, l0, l2, M, ones_index, zeros_index, rho, zero_tensor, M_tensor):
    
    ratio1 = np.sqrt(2*l0/(rho+2*l2))
    ratio2 = l0/M/(rho+2*l2) + M/2
    ratio3 = M 
    abs_beta = torch.abs(beta_tilde) * rho / (rho+2*l2)
    
    if ratio1 > M:
        beta = torch.where(abs_beta < ratio2, zero_tensor, M_tensor) * torch.sign(beta_tilde)
    else:
        beta = torch.minimum(torch.where(abs_beta < ratio1, zero_tensor, abs_beta), M_tensor) * torch.sign(beta_tilde)

    beta[zeros_index] = 0
    beta[ones_index] = torch.minimum(torch.abs(beta_tilde[ones_index]) * (rho/(rho+2*l2)), M_tensor) * torch.sign(beta_tilde[ones_index])
    
    return beta


@torch.no_grad()
def upper_bound_ADMM_solve(loss_name, X, y, l0, l2, M, ones_index, zeros_index, XtY, Xinv,
                     rho=1, max_iter=1000, check_loss=10, rel_tol=1e-4, verbose=True, dev='cpu'):

    if isinstance(zeros_index,set):
        zeros_index = np.array(list(zeros_index),dtype='int')
    if isinstance(ones_index,set):
        ones_index = np.array(list(ones_index),dtype='int')
    
    zero_tensor = torch.tensor(0.0,device=dev,dtype=X.dtype)
    one_tensor = torch.tensor(1.0,device=dev,dtype=X.dtype)
    M_tensor = torch.tensor(M,device=dev,dtype=X.dtype)

    n, p = X.shape
    
    #st = time()
    
   
    
    beta = torch.zeros(p, device=dev,dtype=X.dtype)
    v = torch.zeros(p, device=dev,dtype=X.dtype)
    
    beta_prev = torch.clone(beta)
    support = beta != 0
    support_prev = beta_prev != 0
    cur_rho = (len(Xinv) - 1) // 2
    for i_iter in range(max_iter):
        
        
        b = ADMM_multiply(Xinv[cur_rho], X, n, p, rho, XtY+rho*beta-v)
        beta = ADMM_beta2(b+v/rho, l0, l2, M, ones_index, zeros_index, rho, zero_tensor, M_tensor)
        v = v + rho*(b-beta)
        
        r_iter = torch.linalg.norm(b-beta)
        s_iter = torch.linalg.norm(beta-beta_prev)
        beta_prev = beta
        
        support = beta != 0
        support_dim = torch.sum(support).item()
        support_diff = support_dim - torch.sum(support * support_prev).item()
        support_prev = support
        
        
        if (1+i_iter) % check_loss == 0:
            
            if (r_iter > 5 * s_iter) and (cur_rho < len(Xinv)-1):
            
                cur_rho += 1
                rho *= 2
        
            elif (5 * r_iter < s_iter) and (cur_rho >= 1):
                cur_rho -= 1
                rho /= 2
            
            
            
            upper_bound = torch.linalg.norm(y-X@beta)**2 / 2 + l0 * support_dim  + l2 * torch.linalg.norm(beta)**2
            
            if verbose:
                print("Iter:", i_iter+1, " cost: ",upper_bound.item(), " nnz:", support_dim, "diff:", support_diff, " Pres: ", r_iter.item(), " Dres: ",s_iter.item(), " rho: ", rho)
            
   
    if dev != 'cpu' and verbose:
        allocated_memory = torch.cuda.memory_allocated(dev)
        allocated_memory_gb = allocated_memory / (1024 ** 3)
    
        # Cached memory
        cached_memory = torch.cuda.memory_reserved(dev)
        cached_memory_gb = cached_memory / (1024 ** 3)
        print(f"Allocated Memory: {allocated_memory_gb:.2f} GB",f"  cached Memory: {cached_memory_gb:.2f} GB")
    
    torch.cuda.empty_cache()
    
    return 

@torch.no_grad()
def forward_backward_regression(X, Y, lambda_0, lambda_2, M, device, ones_index=None, zeros_index=None):
    n_samples, n_features = X.shape
    dtype = Y.dtype

    ones_index = list(ones_index) if ones_index is not None else []
    zeros_index = list(zeros_index) if zeros_index is not None else []

    selected_features = ones_index.copy()
    unselected_mask = torch.ones(n_features, dtype=torch.bool, device=device)
    if zeros_index:
        unselected_mask[zeros_index] = False
    if ones_index:
        unselected_mask[ones_index] = False

    beta = torch.zeros(n_features, dtype=dtype, device=device)

    XtY_full = X.T @ Y
    x_norm2 = (X * X).sum(dim=0)

    if selected_features:
        indices = torch.tensor(selected_features, device=device, dtype=torch.long)
        XS = X[:, indices]
        A = XS.T @ XS + 2 * lambda_2 * torch.eye(len(selected_features), device=device, dtype=dtype)
        A_inv = torch.inverse(A)
        XtY_S = XtY_full[indices]
        beta_S = A_inv @ XtY_S
        beta_S = torch.clamp(beta_S, -M, M)
        residual = Y - XS @ beta_S
        beta[selected_features] = beta_S
    else:
        A_inv = torch.tensor([], dtype=dtype, device=device).view(0, 0)
        residual = Y.clone().view(-1)
        beta_S = torch.tensor([], dtype=dtype, device=device)

    n_penalized_features = len(set(selected_features))
    current_obj = 0.5 * torch.norm(residual) ** 2 + lambda_2 * torch.norm(beta_S) ** 2 + lambda_0 * n_penalized_features

    while True:
        improved = False

        if not unselected_mask.any():
            break

        Xt_r_full = X.T @ residual
        Xt_r = Xt_r_full[unselected_mask]
        XtX_diag = x_norm2[unselected_mask]

        D = XtX_diag + 2 * lambda_2
        beta_j = Xt_r / D
        beta_j = torch.clamp(beta_j, -M, M)

        delta_J = -0.5 * beta_j * Xt_r + lambda_0

        min_delta_J, min_idx = torch.min(delta_J, dim=0)

        unselected_indices = torch.nonzero(unselected_mask, as_tuple=True)[0]
        selected_feature = unselected_indices[min_idx].item()

        selected_features_new = selected_features + [selected_feature]
        indices_new = torch.tensor(selected_features_new, device=device, dtype=torch.long)

        if selected_features:
            indices_old = torch.tensor(selected_features, device=device, dtype=torch.long)
            XS_old = X[:, indices_old]
            xj = X[:, selected_feature]
            u = (XS_old.T @ xj).unsqueeze(1)
            d = (x_norm2[selected_feature] + 2 * lambda_2).unsqueeze(0)
        else:
            u = torch.tensor([], dtype=dtype, device=device).view(0, 1)
            d = (x_norm2[selected_feature] + 2 * lambda_2).unsqueeze(0)

        if A_inv.numel() > 0:
            V = u
            U = u
            denom = d - (U.T @ A_inv @ V)
            denom_inv = 1 / denom
            denom_inv = denom_inv.squeeze()
            A_inv_new_top_left = A_inv + (A_inv @ U @ V.T @ A_inv) * denom_inv
            A_inv_new_top_right = -(A_inv @ U) * denom_inv
            A_inv_new_bottom_left = -(V.T @ A_inv) * denom_inv
            A_inv_new_bottom_right = denom_inv.view(1, 1)
            A_inv_new = torch.cat([
                torch.cat([A_inv_new_top_left, A_inv_new_top_right], dim=1),
                torch.cat([A_inv_new_bottom_left, A_inv_new_bottom_right], dim=1)
            ], dim=0)
        else:
            d_inv = 1 / d
            A_inv_new = d_inv.view(1, 1)

        XtY_S_new = XtY_full[indices_new]
        beta_S_new = A_inv_new @ XtY_S_new.view(-1, 1)
        beta_S_new = beta_S_new.view(-1)
        beta_S_new = torch.clamp(beta_S_new, -M, M)

        residual_new = Y - X[:, indices_new] @ beta_S_new

        n_penalized_features_new = len(set(selected_features_new))
        new_obj = 0.5 * torch.norm(residual_new) ** 2 + lambda_2 * torch.norm(beta_S_new) ** 2 + lambda_0 * n_penalized_features_new

        if new_obj < current_obj:
            selected_features = selected_features_new
            unselected_mask[selected_feature] = False
            A_inv = A_inv_new
            beta_S = beta_S_new
            beta.zero_()
            beta[selected_features] = beta_S
            residual = residual_new
            current_obj = new_obj
            improved = True
        else:
            break

    while True:
        improved = False
        if len(selected_features) == 0:
            break

        features_to_consider = [idx for idx, feature_idx in enumerate(selected_features) if feature_idx not in ones_index]

        if not features_to_consider:
            break

        best_obj = current_obj
        best_feature_to_remove = None
        best_beta_S_new = None
        best_residual_new = None
        best_A_inv_new = None

        for idx_to_remove in features_to_consider:
            feature_to_remove = selected_features[idx_to_remove]
            indices_new = selected_features[:idx_to_remove] + selected_features[idx_to_remove + 1:]
            indices_new_tensor = torch.tensor(indices_new, device=device, dtype=torch.long)

            if A_inv.numel() > 0:
                idx = idx_to_remove
                A_inv_new = torch.cat([A_inv[:idx], A_inv[idx + 1:]], dim=0)
                A_inv_new = torch.cat([A_inv_new[:, :idx], A_inv_new[:, idx + 1:]], dim=1)
            else:
                A_inv_new = torch.tensor([], dtype=dtype, device=device).view(0, 0)

            if len(indices_new) > 0:
                XtY_S_new = XtY_full[indices_new_tensor]
                beta_S_new = A_inv_new @ XtY_S_new.view(-1, 1)
                beta_S_new = beta_S_new.view(-1)
                beta_S_new = torch.clamp(beta_S_new, -M, M)
                residual_new = Y - X[:, indices_new_tensor] @ beta_S_new
            else:
                beta_S_new = torch.tensor([], dtype=dtype, device=device)
                residual_new = Y.clone().view(-1)

            n_penalized_features_new = len(set(indices_new))
            new_obj = 0.5 * torch.norm(residual_new) ** 2 + lambda_2 * torch.norm(beta_S_new) ** 2 + lambda_0 * n_penalized_features_new

            if new_obj < best_obj:
                best_obj = new_obj
                best_feature_to_remove = idx_to_remove
                best_beta_S_new = beta_S_new
                best_residual_new = residual_new
                best_A_inv_new = A_inv_new

        if best_feature_to_remove is not None:
            feature_to_remove = selected_features[best_feature_to_remove]
            selected_features.pop(best_feature_to_remove)
            unselected_mask[feature_to_remove] = True
            A_inv = best_A_inv_new
            beta_S = best_beta_S_new
            beta.zero_()
            if len(selected_features) > 0:
                beta[selected_features] = beta_S
            residual = best_residual_new
            current_obj = best_obj
            improved = True
        else:
            break

    final_value = current_obj.item()
    beta = beta.view(-1)
    Xb = X[:, selected_features] if len(selected_features) > 0 else torch.empty((n_samples, 0), device=device)

    return beta, final_value, Xb, selected_features



##########
# CDPSI
##########

##########
# ASCD_PSI
##########

##########
# AS_CDPSI
##########

'''
@torch.no_grad()
def ADMM_beta_upper(beta_tilde, l0, l2, M, ones_index, zeros_index, rho):
    
    beta_proj = torch.minimum(torch.abs(beta_tilde) * (rho/(rho+2*l2)), torch.tensor(M,device=beta_tilde.device,dtype=beta_tilde.dtype)) * torch.sign(beta_tilde)
    reduce_obj = beta_proj**2 * (rho/2 + l2) - (beta_proj * beta_tilde) * rho
    beta = torch.where(reduce_obj < -l0, beta_proj, torch.tensor(0,device=beta_tilde.device,dtype=beta_tilde.dtype)) 
    beta[ones_index] = beta_proj[ones_index]
    beta[zeros_index] = 0
    
    return beta

@torch.no_grad()
def upper_bound_ADMM_solve(X, y, l0, l2, M, ones_index, zeros_index, XtY, Xinv, warm_start=None,
                     rho=1, max_iter=1000, check_loss=10, verbose=True, dev='cpu'):
    
    if isinstance(zeros_index,set):
        zeros_index = np.array(list(zeros_index),dtype='int')
    if isinstance(ones_index,set):
        ones_index = np.array(list(ones_index),dtype='int')
    n, p = X.shape
    # warm start
    if warm_start is not None:
        beta = warm_start['ADMM_beta'].clone()
        beta[zeros_index] = 0
        v = warm_start['ADMM_v'].clone()
    else:
        beta = torch.zeros(p, device=dev,dtype=X.dtype)
        v = torch.zeros(p, device=dev,dtype=X.dtype)
    
    beta_support = beta!=0
    for i_iter in range(max_iter):
        
        b = ADMM_multiply(Xinv, X, n, p, rho, XtY+rho*beta-v)
        beta = ADMM_beta_upper(b+v/rho, l0, l2, M, ones_index, zeros_index, rho)
        v = v + rho*(b-beta)
        
        if (1+i_iter) % check_loss == 0:
            upper_bound = torch.linalg.norm(y-X@beta)**2 / 2 + l0 * torch.sum(beta!=0)  + l2 * torch.linalg.norm(beta)**2
            if verbose:
                print("Iter: ",i_iter+1," cost is:",upper_bound.item(), "support_change:", torch.sum(beta_support!=(beta!=0)).item())
            beta_support = (beta!=0)
               
    upper_bound = torch.linalg.norm(y-X@beta)**2 / 2 + l0 * torch.sum(beta!=0)  + l2 * torch.linalg.norm(beta)**2   
    
    return upper_bound, beta.cpu().numpy()
'''