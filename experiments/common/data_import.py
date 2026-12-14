import glob
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
import torch

def get_dataset_names(core_folder='./regression_data_medium'):
    # Define the directory path pattern to match all files within the folder
    path_pattern = os.path.join(os.path.expanduser(core_folder), "*")
    
    # Use glob to find all files that match the path pattern
    dataset_files = [i.split("/")[-1] for i in glob.glob(path_pattern)]
    
    return dataset_files


def load_dataset_from_folder(dataset_name, core_folder = './regression_data_filtered'):
    # Define the directory paths
    base_path = os.path.join(os.path.expanduser(core_folder), dataset_name)
    X_path = os.path.join(base_path, "X.csv")
    Y_path = os.path.join(base_path, "Y.csv")
    
    # Load the features and target from their respective paths
    X = pd.read_csv(X_path)
    Y = pd.read_csv(Y_path)
    
    X = np.array(min_max_scaling(X))
    Y = np.array(Y)
    Y = (Y - np.mean(Y)) / np.std(Y)
    
    return X, Y


def min_max_scaling(X):
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled


def dataset_addp_deg2_torch(X: np.ndarray, rep_ratio: float, seed: int, device: str, dtype: torch.dtype) -> np.ndarray:
    """
    Degree-2, include_bias=False, interaction_only=False expansion on GPU:
      [X, x_i*x_j for i<=j]

    Returns a CPU numpy array.
    """

    print("Hit")
    
    if device != "cuda":
        raise ValueError("dataset_addp_deg2_torch called with non-cuda device")

    # X -> torch
    X_t = torch.as_tensor(np.asarray(X), device="cuda", dtype=dtype)
    n, p = X_t.shape

    # build upper-triangular (including squares)
    iu = torch.triu_indices(p, p, offset=0, device="cuda")  # (2, p*(p+1)//2)
    interactions = X_t[:, iu[0]] * X_t[:, iu[1]]            # (n, p*(p+1)//2)
    X_poly_t = torch.cat([X_t, interactions], dim=1)        # (n, p + p*(p+1)//2)

    # copies (keep behavior identical to your original: numpy RNG, choice w/ replace, then shuffle per column)
    num_f = X_poly_t.shape[1]
    k = int(rep_ratio * num_f)
    if k <= 0:
        return X_poly_t.detach().cpu().numpy()

    # do selection+shuffle on CPU (cheap compared to building X_poly; keeps identical behavior)
    X_poly = X_poly_t.detach().cpu().numpy()

    np.random.seed(seed)
    selected_columns = np.random.choice(num_f, k, replace=True)
    X_copy = X_poly[:, selected_columns].copy()
    for i in range(X_copy.shape[1]):
        np.random.shuffle(X_copy[:, i])

    return np.hstack([X_poly, X_copy])


def dataset_addp(X, degree, rep_ratio, seed=0, device="cpu", torch_dtype=torch.float64):
    """
    Wrapper that:
      - if degree==2 and device=='cuda' -> uses GPU expansion for speed
      - else -> falls back to sklearn PolynomialFeatures (original behavior)
    Produces the same feature set/order as PolynomialFeatures for degree=2.
    """
    if degree == 2 and str(device).lower().startswith("cuda"):
        return dataset_addp_deg2_torch(X, rep_ratio=rep_ratio, seed=seed, device="cuda", dtype=torch_dtype)

    # fallback: original sklearn path
    np.random.seed(seed)
    poly = PolynomialFeatures(degree=degree, interaction_only=False, include_bias=False)
    X_poly = poly.fit_transform(X)

    num_f = X_poly.shape[1]
    k = int(rep_ratio * num_f)
    if k <= 0:
        return X_poly

    selected_columns = np.random.choice(num_f, k, replace=True)
    X_copy = X_poly[:, selected_columns].copy()
    for i in range(X_copy.shape[1]):
        np.random.shuffle(X_copy[:, i])

    return np.hstack([X_poly, X_copy])