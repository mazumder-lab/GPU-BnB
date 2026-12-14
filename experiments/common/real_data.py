#!/usr/bin/env python3
"""Run real-data experiments and save metrics and gap histories."""

# Resolve imports independently of the caller's working directory.
from pathlib import Path
import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT / "experiments" / "common"))

import argparse
import os
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numba
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from data_import import *
from GPUBnB import BNBTree, fit_path_BnB_torch, fit_path_L2
from GPUBnB.data_utils import generate_synthetic
from GPUBnB.gurobi_l0l2 import *
from GPUBnB.loss_utils import *  # compute_loss, etc.
from GPUBnB.mosek_l0l2 import *

from l0bnb import solve_l0bnb


def _support_size(beta, tol: float = 1e-6) -> int:
    return int(np.sum(np.abs(beta) > tol))


def _train_test_losses(loss_name, X_train, y_train, X_test, y_test, beta) -> Tuple[float, float]:
    if loss_name == "lstsq":
        train_loss = float(np.linalg.norm(y_train - X_train @ beta) ** 2 / 2.0)
        test_loss = float(np.linalg.norm(y_test - X_test @ beta) ** 2 / 2.0)
    else:
        train_loss = float(compute_loss(loss_name, y_train, X_train, beta, X_train @ beta))
        test_loss = float(compute_loss(loss_name, y_test, X_test, beta, X_test @ beta))
    return train_loss, test_loss


def _objective_value(loss_name, X, y, beta, l0: float, l2: float) -> float:
    if loss_name == "lstsq":
        data_term = float(np.linalg.norm(y - X @ beta) ** 2 / 2.0)
    else:
        data_term = float(compute_loss(loss_name, y, X, beta, X @ beta))
    reg_l2 = float(l2 * np.linalg.norm(beta) ** 2)
    reg_l0 = float(l0 * np.sum(np.abs(beta) > 1e-6))
    return data_term + reg_l2 + reg_l0


def _parse_batch_sizes(batch_sizes_str: Optional[str], fallback_single: int) -> List[int]:
    if batch_sizes_str is None or str(batch_sizes_str).strip() == "":
        return [int(fallback_single)]
    parts = [p.strip() for p in str(batch_sizes_str).split(",") if p.strip() != ""]
    out: List[int] = []
    for p in parts:
        try:
            out.append(int(p))
        except ValueError as e:
            raise ValueError(
                f"Invalid --batch_sizes entry '{p}'. Use comma-separated ints, e.g. 25,50,100."
            ) from e
    if len(out) == 0:
        out = [int(fallback_single)]
    return out


def _gaps_to_time_gap_df(gaps: Any) -> Optional[pd.DataFrame]:
    """
    Best-effort normalization to a 2-column DataFrame: ['time','gap'].
    """
    if isinstance(gaps, dict):
        if "per_second" in gaps and isinstance(gaps["per_second"], dict):
            rows = []
            for t, rec in gaps["per_second"].items():
                if isinstance(rec, dict):
                    gap_val = rec.get("best_gap", None)
                else:
                    gap_val = None
                rows.append((t, gap_val))
            if len(rows) == 0:
                return pd.DataFrame(columns=["time", "gap"])
            df = pd.DataFrame(rows, columns=["time", "gap"])
            try:
                df["time"] = df["time"].astype(float)
            except Exception:
                pass
            try:
                df["gap"] = df["gap"].astype(float)
            except Exception:
                pass
            return df.sort_values("time", kind="mergesort").reset_index(drop=True)

        if "trace" in gaps and isinstance(gaps["trace"], (list, tuple)):
            trace = gaps["trace"]
            if len(trace) == 0:
                return pd.DataFrame(columns=["time", "gap"])
            if isinstance(trace[0], (list, tuple)) and len(trace[0]) == 2:
                df = pd.DataFrame(trace, columns=["gap", "time"])
                try:
                    df["time"] = df["time"].astype(float)
                except Exception:
                    pass
                try:
                    df["gap"] = df["gap"].astype(float)
                except Exception:
                    pass
                return df[["time", "gap"]].sort_values("time", kind="mergesort").reset_index(drop=True)

        items = list(gaps.items())
        try:
            items.sort(key=lambda kv: float(kv[0]))
        except Exception:
            items.sort(key=lambda kv: str(kv[0]))
        df = pd.DataFrame(items, columns=["time", "gap"])
        return df

    if isinstance(gaps, (list, tuple)):
        if len(gaps) == 0:
            return pd.DataFrame(columns=["time", "gap"])

        if isinstance(gaps[0], (list, tuple)) and len(gaps[0]) == 2:
            df = pd.DataFrame(gaps, columns=["time", "gap"])
            try:
                df["time"] = df["time"].astype(float)
            except Exception:
                pass
            return df.sort_values("time", kind="mergesort").reset_index(drop=True)

        if isinstance(gaps[0], dict):
            df = pd.DataFrame.from_records(gaps)
            time_cols = ["time", "t", "elapsed", "seconds", "wall_time"]
            gap_cols = ["gap", "best_gap", "dual_gap", "mipgap"]
            tcol = next((c for c in time_cols if c in df.columns), None)
            gcol = next((c for c in gap_cols if c in df.columns), None)
            if tcol is None or gcol is None:
                return None
            df = df[[tcol, gcol]].rename(columns={tcol: "time", gcol: "gap"})
            try:
                df["time"] = df["time"].astype(float)
            except Exception:
                pass
            return df.sort_values("time", kind="mergesort").reset_index(drop=True)

    try:
        arr = np.asarray(gaps)
        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 1:
            df = pd.DataFrame({"time": arr[0, :], "gap": arr[1, :]})
            try:
                df["time"] = df["time"].astype(float)
            except Exception:
                pass
            return df.sort_values("time", kind="mergesort").reset_index(drop=True)
    except Exception:
        pass

    return None


def _save_gaps(gaps: Any, gaps_dir: str, gaps_stem: str) -> Tuple[str, str]:
    os.makedirs(gaps_dir, exist_ok=True)
    pkl_path = os.path.join(gaps_dir, gaps_stem + ".pkl")
    csv_path = os.path.join(gaps_dir, gaps_stem + ".csv")

    with open(pkl_path, "wb") as f:
        pickle.dump(gaps, f, protocol=pickle.HIGHEST_PROTOCOL)

    df = _gaps_to_time_gap_df(gaps)
    if df is None:
        return pkl_path, ""
    df.to_csv(csv_path, index=False)
    return pkl_path, csv_path


def _extract_l0bnb_gaps(sol: Any, gaps: Any) -> Any:
    if gaps is not None:
        return gaps

    if sol is not None:
        for attr in ["gaps", "gap_history", "best_gap_history", "gap_records", "history", "node_gap_times"]:
            if hasattr(sol, attr):
                gaps_obj = getattr(sol, attr)
                if gaps_obj is not None:
                    return gaps_obj
    return None


def _extract_l0bnb_n_nodes(sol: Any, gaps: Any) -> float:
    if gaps is not None and isinstance(gaps, dict):
        per_second = gaps.get("per_second", None)
        if isinstance(per_second, dict) and len(per_second) > 0:
            try:
                last_t = max(per_second.keys(), key=lambda x: float(x))
                rec = per_second[last_t]
                if isinstance(rec, dict) and "nodes_solved_cum" in rec:
                    return int(rec["nodes_solved_cum"])
            except Exception:
                pass

    if sol is not None:
        for attr in ["n_nodes", "nodes", "num_nodes"]:
            if hasattr(sol, attr):
                val = getattr(sol, attr)
                try:
                    return int(val)
                except Exception:
                    pass

        if hasattr(sol, "nodelist"):
            nl = getattr(sol, "nodelist")
            if nl is not None and len(nl) > 0:
                try:
                    return int(nl[-1])
                except Exception:
                    pass

    return np.nan


def _extract_l0bnb_best_gap(sol: Any, gaps: Any) -> float:
    if sol is not None:
        for attr in ["gap", "best_gap", "final_gap"]:
            if hasattr(sol, attr):
                try:
                    return float(getattr(sol, attr))
                except Exception:
                    pass

    if gaps is not None and isinstance(gaps, dict):
        per_second = gaps.get("per_second", None)
        if isinstance(per_second, dict) and len(per_second) > 0:
            try:
                last_t = max(per_second.keys(), key=lambda x: float(x))
                rec = per_second[last_t]
                if isinstance(rec, dict) and "best_gap" in rec:
                    return float(rec["best_gap"])
            except Exception:
                pass

        trace = gaps.get("trace", None)
        if isinstance(trace, (list, tuple)) and len(trace) > 0:
            try:
                return float(trace[-1][0])
            except Exception:
                pass

    return np.nan


def _extract_l0bnb_depth(sol: Any) -> float:
    if sol is not None:
        for attr in ["max_level", "depth", "max_depth"]:
            if hasattr(sol, attr):
                try:
                    return int(getattr(sol, attr))
                except Exception:
                    pass
        if hasattr(sol, "level_summary"):
            try:
                return int(len(getattr(sol, "level_summary")))
            except Exception:
                pass
    return np.nan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("data", type=str, help="name of dataset")
    parser.add_argument("deg", type=int, help="degree of poly features")
    parser.add_argument("rep", type=float, help="replication feature")

    parser.add_argument("--M", type=float, default=100, help="box constraint")
    parser.add_argument("--seed", type=int, default=0, help="seed")

    parser.add_argument("--loss_name", type=str, default="lstsq", help="loss objective")
    parser.add_argument("--dev", type=str, default="cpu", help="device")
    parser.add_argument("--dtype", type=int, default=64, choices=[16, 32, 64], help="dtype")

    parser.add_argument("--l2_factor", type=float, default=1, help="l2 = l2_factor * l2_star")
    parser.add_argument("--l0_factor", type=float, default=1, help="l0 = l0_factor * l0_star")
    parser.add_argument("--rho_ADMM_factor", type=float, default=10, help="rho_ADMM = rho_ADMM_factor * l0")

    parser.add_argument(
        "--use_manual_lambdas",
        action="store_true",
        help="Bypass lambda search and use --lambda0_value / --lambda2_value directly.",
    )
    parser.add_argument(
        "--lambda0_value",
        type=float,
        default=None,
        help="Manual lambda_0 value used when --use_manual_lambdas is set.",
    )
    parser.add_argument(
        "--lambda2_value",
        type=float,
        default=None,
        help="Manual lambda_2 value used when --use_manual_lambdas is set.",
    )

    parser.add_argument(
        "--branching",
        type=str,
        default="maxfrac",
        choices=["maxfrac", "maxz", "strong_act", "full_strong_act"],
        help="branching rules",
    )

    parser.add_argument(
        "--method",
        type=str,
        default="GPUBnB",
        choices=["GPUBnB", "ParallelBnB", "L0BnB", "MOSEK", "GUROBI", "NO"],
        help="algorithm",
    )

    parser.add_argument("--timelimit", type=int, default=14400, help="time limit")
    parser.add_argument("--num_thread", type=int, default=16, help="number of CPU threads")

    parser.add_argument("--warmstart", action="store_false", help="disable warmstart")

    parser.add_argument("--batch_size", type=int, default=100, help="ParallelBnB: nodes per batch (fallback)")
    parser.add_argument(
        "--batch_sizes",
        type=str,
        default=None,
        help='ParallelBnB: comma-separated sweep, e.g. "25,50,100,200". If set, overrides --batch_size.',
    )
    parser.add_argument("--maxnode", type=int, default=1000000, help="ParallelBnB: max nodes")
    parser.add_argument("--mipgap", type=float, default=-1, help="ParallelBnB: gap tolerance; -1 = default behavior")
    parser.add_argument(
        "--upper_solver",
        type=str,
        default="FPG",
        help="upper solver for (Parallel)BnB (e.g. FPG, Forward_root if supported)",
    )
    parser.add_argument("--verbose_node", type=int, default=1, help="ParallelBnB: node-level verbosity")

    parser.add_argument('--output-dir', type=Path,
                        default=PACKAGE_ROOT / 'outputs' / 'standalone',
                        help='Directory for newly generated experiment outputs.')
    parser.add_argument('--data-dir', type=Path,
                        default=PACKAGE_ROOT / 'data' / 'regression_dataset',
                        help='Folder containing <dataset>/X.csv and Y.csv.')

    args = parser.parse_args()

    loss_name = args.loss_name
    dataname = args.data
    poly_deg = args.deg
    rep_ratio = args.rep
    M = args.M
    seed = args.seed
    l2_factor = args.l2_factor
    l0_factor = args.l0_factor
    rho_ADMM_factor = args.rho_ADMM_factor
    use_warm_start = args.warmstart

    numba.set_num_threads(args.num_thread)
    torch.set_num_threads(args.num_thread)

    dev = args.dev
    if args.dtype == 64:
        GPU_dtype = torch.float64
    elif args.dtype == 32:
        GPU_dtype = torch.float32
    elif args.dtype == 16:
        GPU_dtype = torch.float16
    else:
        raise ValueError("dtype must be one of {16,32,64}")

    if loss_name == "logistic":
        model = "logistic"
    elif loss_name == "lstsq":
        model = "regression"
    else:
        model = "SVM"

    branching = args.branching
    scrn = False
    scrn_heuristics = False
    prune_heuristics = False
    scrn_type = "root"
    method = args.method
    time_limit = args.timelimit

    upper_solver = args.upper_solver
    max_nodes = args.maxnode
    gap_tol = args.mipgap
    verbose_node = args.verbose_node

    batch_sizes = _parse_batch_sizes(args.batch_sizes, args.batch_size)

    # dataset
    X, y = load_dataset_from_folder(dataname, str(args.data_dir))
    y = y[:, 0]
    X = dataset_addp(X, poly_deg, rep_ratio, seed)

    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=seed)

    print(X_train.shape)

    if args.use_manual_lambdas:
        if args.lambda0_value is None or args.lambda2_value is None:
            raise ValueError(
                "When --use_manual_lambdas is set, you must provide both "
                "--lambda0_value and --lambda2_value."
            )

        l0_star_loss = float(args.lambda0_value)
        l2_star_loss = float(args.lambda2_value)

        print(
            f"[manual] Skipping lambda search. Using lambda_0={l0_star_loss}, lambda_2={l2_star_loss}",
            flush=True,
        )

        l0 = l0_star_loss * l0_factor
        l2 = l2_star_loss * l2_factor
        rho_ADMM = rho_ADMM_factor * l0

    else:
        l2_lower, l2_upper, num_l2, num_l0 = -3, 3, 20, 30
        l2_grid = np.logspace(l2_lower, l2_upper, num_l2)
        l0_star_grid: List[float] = []
        minloss_grid: List[float] = []

        for l2_try in l2_grid:
            print(f"[sweep] calling fit_path_BnB_torch with l2={l2_try}", flush=True)

            l0_grid, M_grids, sols = fit_path_BnB_torch(
                loss_name,
                X_train,
                y_train,
                l2=l2_try,
                M=M,
                M_multiplier=1.05,
                upper_solver="FPG",
                lower_solver="ADMM",
                lambda0_grid=None,
                maxSuppSize=None,
                n_lambda0=num_l0,
                scaleDownFactor=0.5,
                maxdepth=5,
                time_limit=30,
                perform_l0_scrn=False,
                branching="maxfrac",
                scrn_type="root",
                scrn_heuristics=False,
                prune_heuristics=False,
                fpg_max_itr=2000,
                fpg_tol=1e-4,
                verbose=1,
                rho_ADMM_factor=rho_ADMM_factor,
                lower_rel_tol=1e-5,
                admm_max_itr=1000,
                device=dev,
            )

            betas = [sols[j].beta for j in range(len(l0_grid))]

            loss_vals = np.zeros(len(l0_grid))
            for i in range(len(l0_grid)):
                beta = betas[i]
                loss_vals[i] = compute_loss(loss_name, y_val, X_val, beta, X_val @ beta)

            curr_l0_star = float(l0_grid[np.argmin(loss_vals)])
            curr_minloss = float(loss_vals[np.argmin(loss_vals)])

            l0_star_grid.append(curr_l0_star)
            minloss_grid.append(curr_minloss)

            print(f"l2 = {l2_try}")
            print(f"Validation loss: l0_star = {curr_l0_star}, loss = {curr_minloss}")
            print("", flush=True)

        l2_star_loss = float(l2_grid[np.argmin(minloss_grid)])
        l0_star_loss = float(l0_star_grid[np.argmin(minloss_grid)])

        print(f"Final: l2 = {l2_star_loss}, l0 = {l0_star_loss}", flush=True)

        l0 = l0_star_loss * l0_factor
        l2 = l2_star_loss * l2_factor
        rho_ADMM = rho_ADMM_factor * l0

    print(
        "Info: data_name={}, deg={}, rep_ratio={}, n={}, p={}, M={}, l0={}, l2={}, dev={}, dtype={}, method={}, manual_lambdas={}".format(
            dataname,
            poly_deg,
            rep_ratio,
            X_train.shape[0],
            X_train.shape[1],
            M,
            l0,
            l2,
            dev,
            GPU_dtype,
            method,
            args.use_manual_lambdas,
        ),
        flush=True,
    )

    out_dir = str(args.output_dir / 'summary')
    os.makedirs(out_dir, exist_ok=True)
    gaps_dir = str(args.output_dir / 'gaps')
    os.makedirs(gaps_dir, exist_ok=True)

    # -------------------------
    # Run selected method
    # -------------------------
    if method == "ParallelBnB":
        for bs in batch_sizes:
            print(f"[ParallelBnB] running batch_size={bs}", flush=True)

            tic = time.time()
            tree = BNBTree(loss_name, X_train, y_train)

            sol, gaps = tree.parallel_solve(
                l0,
                l2,
                M,
                verbose=True,
                verbose_node=verbose_node,
                upper_solver=upper_solver,
                lower_solver="ADMM",
                perform_l0_scrn=False,
                lower_rel_tol=1e-4,
                time_limit=time_limit,
                max_nodes=max_nodes,
                batch_size=bs,
                branching=branching,
                mu=1,
                branch_maxiter=2,
                scrn_type=scrn_type,
                scrn_heuristics=False,
                prune_heuristics=False,
                use_warm_start=use_warm_start,
                rho_ADMM=rho_ADMM,
                device=dev,
                GPU_dtype=GPU_dtype,
                gap_tol=gap_tol,
            )

            elapsed = time.time() - tic

            n_nodes = sum(1 for h in tree.node_status if tree.node_status[h] >= 3)

            beta = sol.beta
            depth_val = getattr(tree, "max_level", None) if hasattr(tree, "max_level") else len(
                getattr(tree, "level_summary", [])
            )
            support_sz = _support_size(beta)
            best_gap = tree.best_gap
            obj = _objective_value(loss_name, X_train, y_train, beta, l0, l2)
            train_loss, test_loss = _train_test_losses(loss_name, X_train, y_train, X_test, y_test, beta)

            info_row: Dict[str, Any] = {
                "loss_name": loss_name,
                "dataname": dataname,
                "deg": poly_deg,
                "rep": rep_ratio,
                "n": X_train.shape[0],
                "p": X_train.shape[1],
                "rng": seed,
                "M": M,
                "l2": l2,
                "l0": l0,
                "l2factor": l2_factor,
                "l0factor": l0_factor,
                "warm": use_warm_start,
                "branching": branching,
                "dev": dev,
                "GPU_dtype": str(GPU_dtype),
                "method": "ParallelBnB",
                "batch_size": bs,
                "time": elapsed,
                "n_nodes": n_nodes,
                "depth": depth_val,
                "support_size": support_sz,
                "best_gap": best_gap,
                "objective": obj,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "used_manual_lambdas": args.use_manual_lambdas,
                "lambda0_value": args.lambda0_value,
                "lambda2_value": args.lambda2_value,
            }
            info_df = pd.DataFrame([info_row])

            timestamp = int(time.time())
            out_path = os.path.join(
                out_dir,
                "info_{}_deg{}_p{}_seed{}_M{}_l0{}_l2{}_dev{}_dtype{}_{}_bs{}_{}.csv".format(
                    dataname,
                    poly_deg,
                    X_train.shape[1],
                    seed,
                    M,
                    l0,
                    l2,
                    dev,
                    str(GPU_dtype).replace("torch.", ""),
                    "ParallelBnB",
                    bs,
                    timestamp,
                ),
            )
            info_df.to_csv(out_path, index=False)
            print(f"[ParallelBnB] Saved info to: {out_path}", flush=True)

            try:
                gaps_stem = f"gaps_{dataname}_deg{poly_deg}_rep{rep_ratio}_seed{seed}_bs{bs}_{timestamp}"
                pkl_path, csv_path = _save_gaps(gaps, gaps_dir=gaps_dir, gaps_stem=gaps_stem)
                if csv_path:
                    print(f"[ParallelBnB] Saved gaps CSV to: {csv_path}", flush=True)
                else:
                    print(
                        f"[ParallelBnB] Saved gaps PKL to: {pkl_path} (CSV not written; unrecognized gaps type)",
                        flush=True,
                    )
            except Exception as e:
                print(f"[warn] could not save gaps: {e}", file=sys.stderr, flush=True)

    elif method == "L0BnB":
        print("[L0BnB] running solve_l0bnb(...)", flush=True)
        tic = time.time()

        # solve_l0bnb returns ((Solution, node_gap_times), tree)
        (sol, gaps), _l0bnb_tree = solve_l0bnb(
            X_train,
            y_train,
            l0,
            l2,
            M,
            gap_tol=(1e-2 if gap_tol == -1 else gap_tol),
            time_limit=time_limit,
            max_nodes=max_nodes,
            verbose=True,
            verbose_node=verbose_node,
            kkt_max_itr=30,
            cd_max_itr=30,
        )

        elapsed = time.time() - tic

        beta = sol.beta
        gaps_obj = _extract_l0bnb_gaps(sol, gaps)
        n_nodes = _extract_l0bnb_n_nodes(sol, gaps_obj)
        depth_val = _extract_l0bnb_depth(sol)
        support_sz = _support_size(beta)
        best_gap = _extract_l0bnb_best_gap(sol, gaps_obj)
        obj = _objective_value(loss_name, X_train, y_train, beta, l0, l2)
        train_loss, test_loss = _train_test_losses(loss_name, X_train, y_train, X_test, y_test, beta)

        info_row: Dict[str, Any] = {
            "loss_name": loss_name,
            "dataname": dataname,
            "deg": poly_deg,
            "rep": rep_ratio,
            "n": X_train.shape[0],
            "p": X_train.shape[1],
            "rng": seed,
            "M": M,
            "l2": l2,
            "l0": l0,
            "l2factor": l2_factor,
            "l0factor": l0_factor,
            "warm": use_warm_start,
            "branching": branching,
            "dev": dev,
            "GPU_dtype": str(GPU_dtype),
            "method": "L0BnB",
            "batch_size": np.nan,
            "time": elapsed,
            "n_nodes": n_nodes,
            "depth": depth_val,
            "support_size": support_sz,
            "best_gap": best_gap,
            "objective": obj,
            "train_loss": train_loss,
            "test_loss": test_loss,
            "used_manual_lambdas": args.use_manual_lambdas,
            "lambda0_value": args.lambda0_value,
            "lambda2_value": args.lambda2_value,
        }
        info_df = pd.DataFrame([info_row])

        timestamp = int(time.time())
        out_path = os.path.join(
            out_dir,
            "info_{}_deg{}_p{}_seed{}_M{}_l0{}_l2{}_dev{}_dtype{}_{}.csv".format(
                dataname,
                poly_deg,
                X_train.shape[1],
                seed,
                M,
                l0,
                l2,
                dev,
                str(GPU_dtype).replace("torch.", ""),
                f"L0BnB_{timestamp}",
            ),
        )
        info_df.to_csv(out_path, index=False)
        print(f"[L0BnB] Saved info to: {out_path}", flush=True)

        if gaps_obj is not None:
            try:
                gaps_stem = f"gaps_{dataname}_deg{poly_deg}_rep{rep_ratio}_seed{seed}_L0BnB_{timestamp}"
                pkl_path, csv_path = _save_gaps(gaps_obj, gaps_dir=gaps_dir, gaps_stem=gaps_stem)
                if csv_path:
                    print(f"[L0BnB] Saved gaps CSV to: {csv_path}", flush=True)
                else:
                    print(
                        f"[L0BnB] Saved gaps PKL to: {pkl_path} (CSV not written; unrecognized gaps type)",
                        flush=True,
                    )
            except Exception as e:
                print(f"[warn] could not save L0BnB gaps: {e}", file=sys.stderr, flush=True)
        else:
            print("[L0BnB] No gap history found on returned gaps/sol; skipping gap save.", flush=True)

    else:
        raise NotImplementedError(
            "Unsupported method: {}. Choose ParallelBnB or L0BnB.".format(method)
        )