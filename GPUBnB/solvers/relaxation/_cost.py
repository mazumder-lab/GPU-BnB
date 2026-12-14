import numpy as np
from numba import njit
import torch
from ..utils import get_ratio_threshold
from ...loss_utils import compute_loss, compute_loss_grad

@torch.no_grad()
def get_primal_cost_torch(X, y, beta, Xb, l0, l2, M, ones_index, zeros_index, one_tensor):
    
    res = (y-Xb)
    loss = 0.5*(res@res)
    ratio = np.sqrt(l0/l2)
    abs_beta = torch.abs(beta)
    
    if ratio > M:
        z = torch.minimum(abs_beta/M,one_tensor)
    else:
        z = torch.minimum(abs_beta/ratio,one_tensor)
    z[ones_index] = 1
    z[zeros_index] = 0
    
    if ratio > M:
        s = abs_beta*M
    else:
        s = torch.maximum(abs_beta*ratio, abs_beta**2)
    s[ones_index] = abs_beta[ones_index]**2
    
    return loss+l0*torch.sum(z)+l2*torch.sum(s), loss, z

@torch.no_grad()
def get_dual_cost_torch(X, y, beta, loss, Xb, l0, l2, M, ones_index, zeros_index):
    
    res = (Xb-y)
    grad = res@X
    dualloss = 0.5*(res@res)-beta@grad
    
    abs_grad = torch.abs(grad)
    abs_grad[zeros_index] = 0
    ratio = np.sqrt(l0/l2)
    thres_a = 2*M*l2
    
    if ratio > M:
        pen = torch.maximum((M*abs_grad-l0-l2*M**2),torch.tensor(0.0,device=beta.device,dtype=beta.dtype))
    else:
        pen = torch.maximum(torch.where(abs_grad > thres_a, M*abs_grad-l0-l2*M**2, (abs_grad**2/(4*l2)-l0)),torch.tensor(0,device=beta.device,dtype=beta.dtype))
        
    pen[ones_index] = torch.where(abs_grad[ones_index] > thres_a, M*abs_grad[ones_index]-l0-l2*M**2, (abs_grad[ones_index]**2/(4*l2)-l0))
    
    return dualloss-torch.sum(pen)

@torch.no_grad()
def get_primal_cost_torch2(XTX, XtY, Y_norm, beta, l0, l2, M, ones_index, zeros_index, one_tensor):
    
    
    loss = 0.5 * Y_norm + 0.5 * beta@(XTX@beta) - XtY@beta
    ratio = np.sqrt(l0/l2)
    abs_beta = torch.abs(beta)
    
    if ratio > M:
        z = torch.minimum(abs_beta/M,one_tensor)
    else:
        z = torch.minimum(abs_beta/ratio,one_tensor)
    z[ones_index] = 1
    z[zeros_index] = 0
    
    if ratio > M:
        s = abs_beta*M
    else:
        s = torch.maximum(abs_beta*ratio, abs_beta**2)
    s[ones_index] = abs_beta[ones_index]**2
    
    return loss+l0*torch.sum(z)+l2*torch.sum(s), loss, z

@torch.no_grad()
def get_dual_cost_torch2(XTX, XtY, Y_norm, beta, loss, l0, l2, M, ones_index, zeros_index):
    
    grad = XTX@beta - XtY
    #res = loss-(beta@grad)
    res = 0.5 * Y_norm - 0.5 * beta@(XTX@beta)
    
    abs_grad = torch.abs(grad)
    abs_grad[zeros_index] = 0
    ratio = np.sqrt(l0/l2)
    thres_a = 2*M*l2
    
    if ratio > M:
        pen = torch.maximum((M*abs_grad-l0-l2*M**2),torch.tensor(0.0,device=beta.device,dtype=beta.dtype))
    else:
        pen = torch.maximum(torch.where(abs_grad > thres_a, M*abs_grad-l0-l2*M**2, (abs_grad**2/(4*l2)-l0)),torch.tensor(0,device=beta.device,dtype=beta.dtype))
        
    pen[ones_index] = torch.where(abs_grad[ones_index] > thres_a, M*abs_grad[ones_index]-l0-l2*M**2, (abs_grad[ones_index]**2/(4*l2)-l0))
    
    return res-torch.sum(pen)


@njit
def get_primal_cost(loss_name, X, y, beta, Xb, l0, l2, M, ratio, threshold, zlb, zub, active_set, delta=1.):
    loss = compute_loss(loss_name, y, X, beta, Xb, delta)
    
    if len(active_set) == 0:
        return loss, loss, np.zeros_like(zlb)
    
    abs_beta = np.abs(beta[active_set])
    zlb_act = zlb[active_set]
    zub_act = zub[active_set]
    
    z = np.zeros_like(zlb)
    z_act = abs_beta/M if ratio > M else abs_beta/ratio
    z_act = np.minimum(np.maximum(zlb_act, z_act), zub_act)
    z[active_set] = z_act
    s_act = np.where(zlb_act==1, abs_beta**2, \
                 abs_beta*M if ratio > M else np.maximum(abs_beta*ratio, abs_beta**2))
    
    return loss+l0*np.sum(z_act[z_act>0])+l2*np.sum(s_act[s_act>0]), loss, z

@njit
def get_dual_cost_given_loss_value(X, y, beta, loss, grad, l0, l2, M, ratio, threshold, zlb, zub, active_set):
    res = loss-beta@grad
    a = 2*M*l2 if l2 != 0 else 0
    c = a if ratio <= M else (l0/M+l2*M)
    pen = 0.
    abs_grad = 0.
    for i in active_set:
        abs_grad = abs(grad[i])
        if zub[i] == 0:
            continue
        elif zlb[i] == 1:
            if l2 == 0:
                pen += (M*abs_grad-l0)
            elif abs_grad <= a:
                pen += (abs_grad**2/(4*l2)-l0)
            else:
                pen += (M*abs_grad-l0-l2*M**2)
        else:
            if abs_grad <= threshold:
                continue
            elif abs_grad <= c:
                pen += (abs_grad**2/(4*l2)-l0)
            else:
                pen += (M*abs_grad-l0-l2*M**2)
    return res - pen
    
@njit(cache=True)
def get_dual_cost_given_loss_name(loss_name, X, y, beta, Xb, l0, l2, M, ratio, threshold, zlb, zub, active_set, delta=1.):
    loss, grad = compute_loss_grad(loss_name, y, X, beta, Xb, delta)
    return get_dual_cost_given_loss_value(X, y, beta, loss, grad, l0, l2, M, ratio, threshold, zlb, zub, active_set)



@torch.no_grad()
def get_primal_cost_torch_batch(X, y, beta, Xb, l0, l2, M, ones_mask, zeros_mask, one_tensor):

    n, p = X.shape
    K = beta.shape[0]

    res = y.unsqueeze(1) - Xb  # Shape: (n, K)
    loss = 0.5 * torch.sum(res ** 2, dim=0)  # Shape: (K,)
    ratio = torch.sqrt(l0 / l2)
    abs_beta = torch.abs(beta)  # Shape: (K, p)

    if ratio > M:
        z = torch.minimum(abs_beta / M, one_tensor)
    else:
        z = torch.minimum(abs_beta / ratio, one_tensor)

    z[ones_mask] = 1
    z[zeros_mask] = 0

    if ratio > M:
        s = abs_beta * M
    else:
        s = torch.maximum(abs_beta * ratio, abs_beta ** 2)
    s[ones_mask] = abs_beta[ones_mask] ** 2

    cost = loss + l0 * torch.sum(z, dim=1) + l2 * torch.sum(s, dim=1)

    return cost, loss, z

@torch.no_grad()
def get_dual_cost_torch_batch(X, y, beta, Xb, l0, l2, M, ones_mask, zeros_mask, zero_tensor):

    n, p = X.shape
    K = beta.shape[0]

    residual = Xb - y.unsqueeze(1)  # Shape: (n, K)
    grad = torch.matmul(residual.T, X)  # Shape: (K, p)

    res = y.unsqueeze(1) - Xb  # Shape: (n, K)
    loss = 0.5 * torch.sum(res ** 2, dim=0)  # Shape: (K,)

    res = loss - torch.sum(beta * grad, dim=1)  # Shape: (K,)

    abs_grad = torch.abs(grad)  # Shape: (K, p)
    abs_grad[zeros_mask] = 0

    ratio = torch.sqrt(l0 / l2)
    thres_a = 2 * M * l2

    if ratio > M:
        pen = torch.maximum(M * abs_grad - l0 - l2 * M ** 2, zero_tensor)
    else:
        pen = torch.maximum(
            torch.where(
                abs_grad > thres_a,
                M * abs_grad - l0 - l2 * M ** 2,
                (abs_grad ** 2) / (4 * l2) - l0
            ),
            zero_tensor
        )

    # For ones_mask, overwrite pen[ones_mask]
    pen[ones_mask] = torch.where(
        abs_grad[ones_mask] > thres_a,
        M * abs_grad[ones_mask] - l0 - l2 * M ** 2,
        (abs_grad[ones_mask] ** 2) / (4 * l2) - l0
    )

    dual_cost = res - torch.sum(pen, dim=1)  # Shape: (K,)

    return dual_cost


@torch.no_grad()
def get_L0L2_cost_torch_batched(X, y, beta, loss, Xb, l2, M, masks):
    n, p = X.shape
    K = beta.shape[0]

    # Compute residuals: (n, K)
    residuals = Xb - y.unsqueeze(1)  # Shape: (n, K)

    # Compute gradients for all subproblems
    grad = X.T @ residuals  # Shape: (p, K)
    grad = grad.T  # Shape: (K, p)

    # Apply masks to gradients to ignore features not in the support
    grad = grad * masks  # Shape: (K, p)

    # Compute res for each subproblem
    res = loss - torch.sum(beta * grad, dim=1)  # Shape: (K,)

    abs_grad = torch.abs(grad)  # Shape: (K, p)
    thres_a = 2 * M * l2  # Scalar

    # Compute penalty term for each subproblem
    pen = torch.where(
        abs_grad > thres_a,
        M * abs_grad - l2 * M ** 2,
        (abs_grad ** 2) / (4 * l2)
    )  # Shape: (K, p)

    # Apply masks to penalty terms to exclude non-support features
    pen = pen * masks  # Shape: (K, p)

    # Sum penalty terms over features for each subproblem
    pen_sum = torch.sum(pen, dim=1)  # Shape: (K,)

    # Compute dual costs for each subproblem
    dual_costs = res - pen_sum  # Shape: (K,)

    return dual_costs
    