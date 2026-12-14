"""
Example: solve an L0L2-regularized regression on synthetic data.

    min  0.5 * ||y - X @ beta||^2  +  l2 * ||beta||^2  +  l0 * ||beta||_0
    s.t. |beta_j| <= M
"""
import numpy as np
from l0bnb import solve_l0bnb


def generate_synthetic(n, p, k, snr=10, rho=0.2, seed=0):
    """Generate a sparse regression dataset."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p) * np.sqrt(1 - rho) + np.sqrt(rho) * rng.randn(n, 1)

    beta_true = np.zeros(p)
    support = np.array([int(i * (p / k)) for i in range(k)], dtype=int)
    beta_true[support] = 1.0

    mu = X @ beta_true
    noise_std = np.std(mu) / np.sqrt(snr)
    y = mu + rng.randn(n) * noise_std

    return X, y, beta_true


if __name__ == "__main__":
    # ---- generate data ----
    n, p, k = 300, 20, 5
    X, y, beta_true = generate_synthetic(n, p, k, snr=10, seed=42)
    print(f"Data: n={n}, p={p}, k={k}")
    print(f"True support: {np.nonzero(beta_true)[0]}")

    # ---- set regularization parameters ----
    l0 = 0.5
    l2 = 1.0
    M = 1.5 * np.max(np.abs(np.linalg.lstsq(X, y, rcond=None)[0]))

    # ---- solve ----
    sol, tree = solve_l0bnb(
        X, y, l0, l2, M,
        gap_tol=1e-2,
        time_limit=300,
        max_nodes=5000,
        verbose=True,
        verbose_node=10,
    )

    # ---- results ----
    recovered_support = np.nonzero(np.abs(sol.beta) > 1e-6)[0]
    print(f"\nObjective   : {sol.cost:.6f}")
    print(f"Gap         : {sol.gap:.6f}")
    print(f"Solve time  : {sol.sol_time:.2f}s")
    print(f"Nodes       : {sol.nodelist[-1] if sol.nodelist else 0}")
    print(f"Support     : {recovered_support}")
    print(f"True support: {np.nonzero(beta_true)[0]}")
