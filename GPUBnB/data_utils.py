import numpy as np
import torch
from scipy.stats import norm as Normal
    
def generate_synthetic(n,p,k,model='regression',rho=0,snr=10,supp_loc='random',nonneg=True,beta_min=1.,scale=1.,rng=None):
    """Generate a synthetic regression dataset.

    The data matrix X is sampled from a multivariate gaussian and
    the error term epsilon is sampled independent from a normal
    distribution. Depending on the model, the response y is generated based on X@beta + epsilon, 
    where beta is a sparse vector, where the abs values of all the nonzero elements are between beta_min and 1.

    Inputs:
        n: Number of samples.
        p: Number of features.
        k: Number of nonzeros in beta
        rho: float, default 0
            Correlation parameter.
        snr: float, default 10
            Signal-to-noise ratio.
        supp_loc: str, default 'random'
            The way to generate support locations: 'random' or 'equispaced'
        nonneg: bool, default True
            whether the nonzero elements of beta are nonnegative.
        beta_min: float between 0 and 1, default 1
            lower bound of abs values of nonzeros of beta.
        rng: None, int, or random generator
            If rng is None, then it becomes np.random
            If rng is int, then it becomes np.random.RandomState(rng)
        model: str
            'regression': y = X@beta + epsilon
            'logistic': Pr(y=1) = 1/(1+exp(- X@beta - epsilon))
            'probit': Pr(y=1) = Phi(X@beta + epsilon), where Phi is CDF of standard normal
            'SVM': y = 1 iff X@beta + epsilon > 0
    Returns:
        X: The data matrix.
        y: The response vector.
        beta: The true vector of coefficients.
    """
    assert model in {'regression', 'logistic', 'probit', 'SVM'}
    assert snr > 0
    assert beta_min <= 1. and beta_min >= 0.
    if rng is None:
        rng = np.random
    elif type(rng) == int:
        rng = np.random.RandomState(rng)
    if p <= 100000:
        X = rng.randn(n, 100000)
        if rho != 0:
            X = X*np.sqrt(1-rho) + np.sqrt(rho)*rng.randn(n,1)
        X = X[:,:p]
    else:
        X = rng.randn(n, p)
        if rho != 0:
            X = X*np.sqrt(1-rho) + np.sqrt(rho)*rng.randn(n,1)
        
    beta = np.zeros(p)
    if beta_min >= 1:
        beta_supp = 1
    else:
        beta_supp = rng.rand(k)*(1-beta_min)+beta_min
    if supp_loc == 'random':
        support = rng.choice(p,k,replace=False)
    elif supp_loc == 'equispaced':
        
        supp_list1 = np.arange(k)
        supp_list2 = np.array([int(i * (p / k)) for i in range(k)],dtype=int)
        for i in range(len(supp_list1)):
            X[:,[supp_list1[i],supp_list2[i]]] = X[:,[supp_list1[i],supp_list2[i]]]
        
        support = np.array([int(i * (p / k)) for i in range(k)],dtype=int)
        
        
        
    if nonneg:
        beta[support] = beta_supp
    else:
        beta[support] = (2*rng.choice(2,k)-1)*beta_supp
    
    mu = X@beta
    nse_std = np.std(mu)/np.sqrt(snr)
    epsilon = rng.randn(n)*nse_std
    y = (mu+epsilon)*scale
    
    if model == 'regression':
        pass
    elif model == 'logistic':
        y = (rng.rand(n) <= 1/(1+np.exp(-y)))
        y = 2*y - 1
    elif model == 'probit':
        y = (rng.rand(n) <= Normal.cdf(y))
        y = 2*y - 1
    elif model == 'SVM':
        y = np.where(y>0, 1, -1)
    y = y.astype(float)
    return X, y, beta #, support

def generate_synthetic_new(n,p,k,model='regression',snr=10,supp_loc='equispaced',nonneg=True,scale=1.,rng=None):
    """Generate a synthetic regression dataset.

    The data matrix X is sampled from a multivariate gaussian and
    the error term epsilon is sampled independent from a normal
    distribution. Depending on the model, the response y is generated based on X@beta + epsilon, 
    where beta is a sparse vector, where the abs values of all the nonzero elements are between beta_min and 1.

    Inputs:
        n: Number of samples.
        p: Number of features.
        k: Number of nonzeros in beta
        snr: float, default 10
            Signal-to-noise ratio.
        supp_loc: str, default 'random'
            The way to generate support locations: 'random' or 'equispaced'
        nonneg: bool, default True
            whether the nonzero elements of beta are nonnegative.
        rng: None, int, or random generator
            If rng is None, then it becomes np.random
            If rng is int, then it becomes np.random.RandomState(rng)
        model: str
            'regression': y = X@beta + epsilon
    Returns:
        X: The data matrix.
        y: The response vector.
        beta: The true vector of coefficients.
        l0
        M
    """
    assert model in {'regression'}
    assert snr > 0
    if rng is None:
        rng = np.random
    elif type(rng) == int:
        rng = np.random.RandomState(rng)
    
    X = rng.randn(n, p)
    X = X/np.linalg.norm(X,axis=0)
    
    beta = np.zeros(p)
    beta_supp = rng.choice((-1,1),k)*(1+np.abs(rng.randn(k)))
    if supp_loc == 'random':
        support = rng.choice(p,k,replace=False)
    elif supp_loc == 'equispaced':
        support = np.array([int(i * (p / k)) for i in range(k)],dtype=int)
    beta[support] = beta_supp
    
    Xb = X@beta
    nse_std = np.linalg.norm(Xb)/np.sqrt(snr*n)
    epsilon = rng.randn(n)*nse_std
    y = Xb+epsilon
    y = y.astype(float)
    
    l0 = 2*nse_std*np.log(p/k-1)
    M = 1.5*np.max(np.abs(y@X))
    
    return X, y, beta, l0, M

def preprocess(X,y):
    n,p = X.shape
    S_diag = np.linalg.norm(X, axis=0)**2
    return n, p, X, y, S_diag


import torch

@torch.no_grad()
def _inv_spd_stream_to_cpu_from_chol(A_gpu: torch.Tensor, block_cols: int = 1024) -> torch.Tensor:
    assert A_gpu.is_cuda, "A_gpu must be on CUDA for this routine"
    n = A_gpu.shape[0]
    dtype = A_gpu.dtype
    device = A_gpu.device

    L = torch.linalg.cholesky(A_gpu)  # A = L L^T

    invA_cpu = torch.empty((n, n), device="cpu", dtype=dtype)

    for j0 in range(0, n, block_cols):
        j1 = min(n, j0 + block_cols)
        b = j1 - j0

        E = torch.zeros((n, b), device=device, dtype=dtype)
        rows = torch.arange(j0, j1, device=device)
        cols = torch.arange(0, b, device=device)
        E[rows, cols] = 1.0

        X_block = torch.cholesky_solve(E, L)  # (n×b)
        invA_cpu[:, j0:j1].copy_(X_block.to("cpu"))

        del E, X_block
        torch.cuda.empty_cache()

    del L
    torch.cuda.empty_cache()
    return invA_cpu


@torch.no_grad()
def preprocess_torch(
    X, y, rho_ADMM, dev,
    GPU_dtype=torch.float64,
    num_prep=2,
    inv_block_cols: int = 1024,
    stream_if_ge: int = 25000,   # threshold to compute inverse incrementally
):
    n, p = X.shape
    use_stream = (n >= stream_if_ge) and (p >= stream_if_ge) and str(dev).startswith("cuda")

    # CPU float64 base
    Xcpu = torch.from_numpy(X).to(dtype=GPU_dtype)
    ycpu = torch.from_numpy(y).to(dtype=GPU_dtype)

    # XtY on GPU (cheap vs p^2)
    Xtmp = Xcpu.to(device=dev)
    ytmp = ycpu.to(device=dev)
    XtY = Xtmp.T @ ytmp
    del ytmp

    if 3 * n < p:
        XTX_cpu = None
        XTX_gpu_small = None
    else:
        if use_stream:
            XTX_cpu = Xcpu.T @ Xcpu
            XTX_gpu_small = None
        else:
            XTX_gpu_small = Xtmp.T @ Xtmp
            XTX_cpu = None

    # Free GPU X if streaming; otherwise keep Xtmp around for small mode until the end
    if use_stream:
        del Xtmp
        torch.cuda.empty_cache()

    Xinv = []
    for i in range(-num_prep, num_prep + 1):
        lam = rho_ADMM * (2.0 ** i)

        if 3 * n > p:
            if use_stream:
                # Bring XTX to GPU per inverse
                XTX_gpu = XTX_cpu.to(device=dev)
                A = XTX_gpu.clone()
                A.diagonal().add_(lam)

                invA_cpu = _inv_spd_stream_to_cpu_from_chol(A, block_cols=inv_block_cols)
                Xinv.append(invA_cpu)

                del invA_cpu, A, XTX_gpu
                torch.cuda.empty_cache()
            else:
                # Small path: do inverse on GPU directly and keep on GPU
                A = XTX_gpu_small.clone()
                A.diagonal().add_(lam)
                invA = torch.linalg.inv(A)
                Xinv.append(invA)
                del A
        else:
            # n×n path
            if use_stream:
                Xtmp2 = Xcpu.to(device=dev)
                XXt = Xtmp2 @ Xtmp2.T
                del Xtmp2
                torch.cuda.empty_cache()

                A = XXt.clone()
                A.diagonal().add_(lam)
                invA_cpu = _inv_spd_stream_to_cpu_from_chol(A, block_cols=min(inv_block_cols, n))
                Xinv.append(invA_cpu)

                del invA_cpu, A, XXt
                torch.cuda.empty_cache()
            else:
                XXt = Xtmp @ Xtmp.T
                A = XXt.clone()
                A.diagonal().add_(lam)
                invA = torch.linalg.inv(A)
                Xinv.append(invA)
                del XXt, A

    # Return X and y on GPU to keep downstream behavior
    if use_stream:
        Xtorch = Xcpu.to(device=dev)
        ytorch = ycpu.to(device=dev)
    else:
        # Xtmp is still X on GPU
        Xtorch = Xtmp
        ytorch = ycpu.to(device=dev)

    # For small mode we built XTX on GPU; return that. For streaming mode return CPU XTX.
    XTX_out = XTX_cpu if use_stream else XTX_gpu_small
    return Xtorch, ytorch, XtY, Xinv, XTX_out


@torch.no_grad()
def pruneprocess_torch(
    X, y, rho_ADMM, dev,
    GPU_dtype=torch.float64,
    num_prep=2,
    inv_block_cols: int = 1024,
    stream_if_ge: int = 25000,
):
    _, p = X.shape
    # Here "n" isn’t available; gate on p only (or pass n separately if you have it)
    use_stream = (p >= stream_if_ge) and str(dev).startswith("cuda")

    XtY = torch.from_numpy(y).to(device=dev, dtype=GPU_dtype)

    XTX_cpu = torch.from_numpy(X).to(dtype=GPU_dtype) if use_stream else None
    XTX_gpu = torch.from_numpy(X).to(device=dev, dtype=GPU_dtype) if not use_stream else None

    Xinv = []
    for i in range(-num_prep, num_prep + 1):
        lam = rho_ADMM * (2.0 ** i)

        if use_stream:
            XTX_iter = XTX_cpu.to(device=dev)
            A = XTX_iter.clone()
            A.diagonal().add_(lam)

            invA_cpu = _inv_spd_stream_to_cpu_from_chol(A, block_cols=inv_block_cols)
            Xinv.append(invA_cpu)

            del invA_cpu, A, XTX_iter
            torch.cuda.empty_cache()
        else:
            A = XTX_gpu.clone()
            A.diagonal().add_(lam)
            invA = torch.linalg.inv(A)
            Xinv.append(invA)
            del A

    XTX_out = XTX_cpu if use_stream else XTX_gpu
    return None, None, XtY, Xinv, XTX_out