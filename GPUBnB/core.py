import time
import sys
import heapq
from collections import namedtuple
from types import SimpleNamespace
from contextlib import contextmanager

import torch
import numpy as np

from .node import Node, NodeStatus
from .solvers.heuristics import heuristic_solve
from .tree_utils import branch
from .solvers.utils import get_ratio_threshold, is_integral
from .data_utils import preprocess, preprocess_torch, pruneprocess_torch
from .solvers.relaxation._cost import (
    get_dual_cost_torch_batch,
    get_primal_cost_torch_batch,
    get_L0L2_cost_torch_batched,
)
from .solvers.relaxation.core import ADMM_beta_batch, ADMM_multiply_batch


class BNBTree:
    def __init__(self, loss_name, X, y, delta=1.0):
        self.loss_name = loss_name
        self.delta = delta
        self.n, self.p, self.X, self.y, self.S_diag = preprocess(X, y)

        self.bfs_queue = None
        self.dfs_queue = None
        self.best_search = None
        self.levels = {}
        self.root = None

        # caching / memory tracking state
        self._cache_ready = False
        self._Xinv_gpu_cache = {}
        self._Xinv_gpu_cache_cap = 1

        # profiling state
        self._profile_enabled = False
        self._profile = {}

    # ---------------------- PROFILING helpers ----------------------
    def _prof_reset(self):
        self._profile = {}

    def _prof_add(self, key: str, dt: float):
        rec = self._profile.get(key, None)
        if rec is None:
            self._profile[key] = {"time": dt, "count": 1}
        else:
            rec["time"] += dt
            rec["count"] += 1

    def _cuda_sync_if_needed(self):
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    @contextmanager
    def _prof(self, key: str):
        if not self._profile_enabled:
            yield
            return
        self._cuda_sync_if_needed()
        t0 = time.perf_counter()
        yield
        self._cuda_sync_if_needed()
        t1 = time.perf_counter()
        self._prof_add(key, t1 - t0)

    def _prof_print(self, title: str = "Profiling Summary", topk: int = 30):
        if not self._profile_enabled:
            return
        items = [(k, v["time"], v["count"]) for k, v in self._profile.items()]
        items.sort(key=lambda x: x[1], reverse=True)
        total = sum(t for _, t, _ in items) + 1e-12

        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)
        for k, t, c in items[:topk]:
            print(f"{k:30s}  {t:10.4f}s  ({c:6d} calls)   {100.0*t/total:6.2f}%")
        if len(items) > topk:
            rest = sum(t for _, t, _ in items[topk:])
            print(f"{'... (rest)':30s}  {rest:10.4f}s               {100.0*rest/total:6.2f}%")
        print(f"{'TOTAL (profiled)':30s}  {total:10.4f}s")
        print("=" * 80 + "\n")

    # ---------------------- GPU memory tracking ----------------------
    def _cuda_mem_reset(self):
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(self.device)

    def _cuda_mem_report(self, tag: str):
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
            alloc = torch.cuda.max_memory_allocated(self.device) / (1024**3)
            rsvd = torch.cuda.max_memory_reserved(self.device) / (1024**3)
            print(f"[GPU PEAK] {tag}: allocated={alloc:.3f} GB, reserved={rsvd:.3f} GB", flush=True)

    # ---------------------- Xinv on-demand GPU cache ----------------------
    def _get_Xinv_on_gpu(self, idx: int) -> torch.Tensor:
        if self.Xinv_cpu_list is None:
            raise RuntimeError("Xinv_cpu_list is None — did you call init_params with ADMM/FPG enabled?")

        if not str(self.device).startswith("cuda"):
            return self.Xinv_cpu_list[idx]

        if idx in self._Xinv_gpu_cache:
            return self._Xinv_gpu_cache[idx]

        A = self.Xinv_cpu_list[idx].to(self.device, non_blocking=False)
        self._Xinv_gpu_cache[idx] = A

        if len(self._Xinv_gpu_cache) > self._Xinv_gpu_cache_cap:
            keys = list(self._Xinv_gpu_cache.keys())
            keys.sort(key=lambda k: abs(k - idx), reverse=True)
            evict = keys[0]
            del self._Xinv_gpu_cache[evict]

        return A

    def _build_device_cache(self):
        if self._cache_ready:
            return

        if self.Xtorch is None and self.prune_ver is False:
            self.X_dev = self.y_dev = self.XtY_dev = self.XTX_dev = None
            self.zero_t = self.one_t = self.M_t = None
            self.Xinv_cpu_list = None
            self._cache_ready = True
            return

        if self.prune_ver:
            self.X_dev = None
            self.y_dev = None
            self.XtY_dev = self.XtY.to(self.device)
            dtype = self.XtY_dev.dtype
        else:
            self.X_dev = self.Xtorch.to(self.device)
            self.y_dev = self.ytorch.to(self.device)
            self.XtY_dev = self.XtY.to(self.device)
            dtype = self.X_dev.dtype

        self.zero_t = torch.tensor(0.0, device=self.device, dtype=dtype)
        self.one_t = torch.tensor(1.0, device=self.device, dtype=dtype)
        self.M_t = torch.tensor(float(self.M), device=self.device, dtype=dtype)

        self.Xinv_cpu_list = [A.detach().cpu() for A in (self.Xinv or [])]
        self._Xinv_gpu_cache = {}
        self._cache_ready = True

    # ---------------------- init params ----------------------
    def init_params(self, **kwargs):
        self.params = SimpleNamespace()

        self._profile_enabled = bool(kwargs.get("profile", False))
        if self._profile_enabled:
            self._prof_reset()

        self.BnBParams = SimpleNamespace()
        self.BnBParams.int_tol = kwargs.get("int_tol", 1e-4)
        self.BnBParams.gap_tol = kwargs.get("gap_tol", 1e-2)
        self.BnBParams.branching = kwargs.get("branching", "maxfrac")
        assert self.BnBParams.branching in {
            "maxfrac",
            "maxz",
            "maxlb",
            "minlb",
            "strong",
            "strong_with_scrn",
            "strong_act",
            "strong_act_with_scrn",
            "full_strong_act",
            "full_strong_act_with_scrn",
        }
        self.BnBParams.mu = kwargs.get("mu", 0)
        self.BnBParams.branch_maxiter = kwargs.get("branch_maxiter", 2)
        self.BnBParams.max_depth = kwargs.get("max_depth", np.inf)
        self.BnBParams.max_nodes = kwargs.get("max_nodes", np.inf)
        self.BnBParams.number_of_dfs_levels = kwargs.get("number_of_dfs_levels", 0)
        self.BnBParams.time_limit = kwargs.get("time_limit", 3600)
        self.BnBParams.verbose = kwargs.get("verbose", False)
        self.BnBParams.verbose_node = kwargs.get("verbose_node", 30)
        self.BnBParams.default_lb = kwargs.get("default_lb", -sys.maxsize)
        self.BnBParams.upper_solver = kwargs.get("upper_solver", "L0L2_ASCD")
        assert self.BnBParams.upper_solver in {"L0L2_ASCD", "Mosek", "FPG", "ADMM", "Forward", "Forward_root"}
        self.BnBParams.lower_solver = kwargs.get("lower_solver", "ASCD")
        assert self.BnBParams.lower_solver in {"ASCD", "ASPG", "ASMosek", "Mosek", "ADMM"}
        self.BnBParams.perform_l0_scrn = kwargs.get("perform_l0_scrn", True)
        self.BnBParams.scrn_type = kwargs.get("scrn_type", "node")
        assert self.BnBParams.scrn_type in {"node", "root"}
        self.BnBParams.scrn_heuristics = kwargs.get("scrn_heuristics", True)
        self.BnBParams.prune_heuristics = kwargs.get("prune_heuristics", False)
        self.BnBParams.perform_rlx_scrn = kwargs.get("perform_rlx_scrn", False)
        self.BnBParams.fixed_lb_method = kwargs.get("fixed_lb_method", "approx")
        assert self.BnBParams.fixed_lb_method in {"exact", "approx", "approx-new", "approx-combined"}
        self.BnBParams.use_warm_start = kwargs.get("use_warm_start", True)
        self.BnBParams.best_first_search = kwargs.get("best_first_search", True)
        self.BnBParams.prune_ver = kwargs.get("prune_ver", False)
        self.BnBParams.Y_norm = kwargs.get("Y_norm", 0)
        self.__dict__.update(**self.BnBParams.__dict__)

        self.ScreeningParams = SimpleNamespace()
        self.ScreeningParams.rlx_scrn_method = None

        self.UpperSolverParams = SimpleNamespace()
        self.UpperSolverParams.upper_support_heuristic = kwargs.get("upper_support_heuristic", "nonzeros")
        self.UpperSolverParams.cd_max_itr = kwargs.get("upper_cd_max_itr", 100)
        self.UpperSolverParams.kkt_max_itr = kwargs.get("upper_kkt_max_itr", 100)
        self.UpperSolverParams.rel_tol = kwargs.get("upper_rel_tol", 1e-4)
        self.UpperSolverParams.cd_tol = kwargs.get("upper_cd_tol", 1e-4)
        self.UpperSolverParams.fpg_max_itr = kwargs.get("upper_fpg_max_itr", 2000)
        self.UpperSolverParams.fpg_tol = kwargs.get("upper_fpg_tol", 1e-4)
        self.UpperSolverParams.verbose = False
        self.UpperSolverParams.support_method = "Best_Known"

        self.LowerSolverParams = SimpleNamespace()
        self.LowerSolverParams.cd_max_itr = kwargs.get("lower_cd_max_itr", 100)
        self.LowerSolverParams.kkt_max_itr = kwargs.get("lower_kkt_max_itr", 100)
        self.LowerSolverParams.admm_max_itr = kwargs.get("lower_admm_max_itr", 1000)
        self.LowerSolverParams.admm_check_itr = kwargs.get("lower_admm_check_itr", 10)
        self.LowerSolverParams.rel_tol = kwargs.get("lower_rel_tol", 1e-4)

        if self.branching == "strong" or self.perform_l0_scrn:
            self.LowerSolverParams.compute_fixed_lbs = True
            self.LowerSolverParams.fixed_lb_method = self.fixed_lb_method
        else:
            self.LowerSolverParams.compute_fixed_lbs = False
            self.LowerSolverParams.fixed_lb_method = None

        self.LowerSolverParams.active_set_coeff = kwargs.get("active_set_coeff", 1.0)
        self.LowerSolverParams.msk_tol = kwargs.get("msk_tol", 1e-8)
        self.LowerSolverParams.ascd_heuristics = kwargs.get("ascd_heuristics", False)
        self.LowerSolverParams.verbose = kwargs.get("lower_verbose", False)
        self.LowerSolverParams.sp_ratio = kwargs.get("sp_ratio", 0.2)

        self.best_gap = float('inf') 
        last_gap_written = float('inf')

        self.rho_ADMM = kwargs.get("rho_ADMM", 1e3)
        self.device = kwargs.get("device", "cpu")
        self.updatewarm = True
        if self.device == "cuda:0":
            self.total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        else:
            self.total_memory = 0

        self.GPU_dtype = kwargs.get("GPU_dtype", torch.float64)

        if self.lower_solver == "ADMM" or self.upper_solver in {"ADMM", "FPG"}:
            with self._prof("preprocess_torch_total"):
                if self.prune_ver:
                    self.Xtorch, self.ytorch, self.XtY, self.Xinv, self.XTX = pruneprocess_torch(
                        self.X, self.y, self.rho_ADMM, self.device, self.GPU_dtype
                    )
                else:
                    self.Xtorch, self.ytorch, self.XtY, self.Xinv, self.XTX = preprocess_torch(
                        self.X, self.y, self.rho_ADMM, self.device, self.GPU_dtype
                    )
        else:
            self.Xtorch, self.ytorch, self.XtY, self.Xinv, self.XTX = None, None, None, None, None

        self._cache_ready = False
        self._build_device_cache()

    @staticmethod
    def _package_solution(upper_beta, upper_bound, lower_bound, gap, sol_time):
        _sol_str = "cost beta sol_time lower_bound gap"
        Solution = namedtuple("Solution", _sol_str)
        if isinstance(upper_beta, torch.Tensor):
            upper_beta = upper_beta.cpu().numpy()
        return Solution(cost=upper_bound, beta=upper_beta, gap=gap, lower_bound=lower_bound, sol_time=sol_time)

    def _warm_start(self, beta, l0, l2, M):
        if self.upper_solver == "Forward_root" or beta is not None:
            if self.verbose:
                print("used a warm start")
            support = set(np.nonzero(beta)[0]) if beta is not None else None

            with self._prof("warm_start_total"):
                if self.upper_solver in {"FPG", "ADMM", "Forward"}:
                    upper_beta, upper_bound, _, support = heuristic_solve(
                        self.loss_name,
                        self.Xtorch,
                        self.ytorch,
                        l0, l2, M,
                        self.XtY,
                        self.XTX,
                        self.Y_norm,
                        self.delta,
                        solver=self.upper_solver,
                        beta=beta,
                        support=support,
                        S_diag=self.S_diag,
                        prune_ver=self.prune_ver,
                        **self.UpperSolverParams.__dict__,
                    )
                elif self.upper_solver == "Forward_root":
                    upper_beta, upper_bound, _, support = heuristic_solve(
                        self.loss_name,
                        self.Xtorch,
                        self.ytorch,
                        l0, l2, M,
                        self.XtY,
                        self.XTX,
                        self.Y_norm,
                        self.delta,
                        solver="Forward",
                        beta=beta,
                        S_diag=self.S_diag,
                        **self.UpperSolverParams.__dict__,
                    )
                else:
                    upper_beta, upper_bound, _, support = heuristic_solve(
                        self.loss_name,
                        self.X,
                        self.y,
                        l0, l2, M,
                        self.XtY,
                        self.XTX,
                        self.Y_norm,
                        delta=self.delta,
                        solver=self.upper_solver,
                        beta=beta,
                        S_diag=self.S_diag,
                        **self.UpperSolverParams.__dict__,
                    )
            return upper_bound, upper_beta, support

        return sys.maxsize, None, None

    def solve(self, l0, l2, M, beta=None,**kwargs):
        """
        Solve the pseudolikelihood problem with l0l2 regularization
        Parameters
        ----------
        ****** Problem setup ******
        l0: float
            The zeroth norm coefficient
        l2: float
            The second norm coefficient
        M: float
            features bound (big M)
        beta: np.array, optional
            p x 1 array representing a warm start of beta
        
        ****** BnBTree params ****** 
        gap_tol: float, optional
            the relative gap between the upper and lower bound after which the
            algorithm will be terminated. Default 1e-2
        int_tol: float, optional
            the tolerance of z considered as integer. Default 1e-4            
        branching: str, optional
            'maxfrac' or 'strong'. Default 'maxfrac'
        number_of_dfs_levels: int, optional
            number of levels to solve as dfs. Default is 0
        time_limit: float, optional
            The time (in seconds) after which the solver terminates.
            Default is 3600
        verbose: int, optional
            print progress. Default False
        upper_solver: str, optional
            'L2CD', 'L2CDApprox', 'L0L2_CD', 'L0L2_ASCD', 'L0L2_CDPSI' or 'L0L2_ASCDPSI'. Default 'L0L2_ASCD'    
        lower_solver: str, optional
            'ASCD'. Default 'ASCD'
        perform_l0_scrn: bool, optional
            whether to perform l0 screening
        perform_rlx_scrn: bool, optional
            whether to perform relaxation screening
        fixed_lb_method: str, optional
            the method to compute lower bounds with fixed zs
        
        ****** Upper solver params ******
        upper_support_heuristic: str, optional
            'nonzeros', 'rounding', or 'all'. Default 'nonzeros'. 
            The selection method for the support over which the upper solver solves
            the upper problem. The support selection is based on the current lower solution. 
        upper_cd_max_itr: int, optional
            The cd max iterations. Default is 1000
        upper_kkt_max_itr: int, optional
            The kkt check max iterations. Default is 100
        upper_rel_tol: float, optional
            The optimization tolerance between two kkt iters. Default is 1e-4
        upper_cd_tol: float, optional
            The optimization tolerance between two cd iters. Default is 1e-4
        
        ****** Lower solver params ******
        lower_cd_max_itr: int, optional
            The cd max iterations. Default is 1000
        lower_kkt_max_itr: int, optional
            The kkt check max iterations. Default is 100
        lower_rel_tol: float, optional
            The optimization tolerance between two kkt iters. Default is 1e-4
        
        Returns
        -------
        tuple
            A numed tuple with fields 'cost beta sol_time lower_bound gap'
        """
        l0 = float(l0)
        l2 = float(l2)
        M = float(M)
        self.l0, self.l2, self.M = l0, l2, M
        self.init_params(**kwargs)
        
        st = time.time()
        ratio, threshold = get_ratio_threshold(l0,l2,M)
        

        
        ## warm start
        upper_bound, upper_beta, support = self._warm_start(beta, l0, l2, M)
        
        #print("upper is ",upper_beta, "upper_bound is ", upper_bound)
            
        if self.verbose:
            print(f"initializing took {time.time() - st} seconds")

        # root node
        if upper_beta is not None:
            warm_start = dict()
            warm_start['support'] = support
            warm_start['beta'] = upper_beta
            warm_start['ADMM_beta'] = torch.as_tensor(upper_beta, dtype=self.GPU_dtype, device=self.device)
            warm_start['ADMM_v'] = torch.zeros_like(warm_start['ADMM_beta'])
            self.root = Node(None, 1, set([]), set([]), X=self.X, y=self.y,\
                             loss_name = self.loss_name, delta=self.delta,\
                             S_diag=self.S_diag, l0=l0, l2=l2, M=M, ratio=ratio,\
                             threshold=threshold, warm_start=warm_start,Xtorch=self.Xtorch,\
                             ytorch=self.ytorch,Xinv=self.Xinv,XtY=self.XtY,Y_norm=self.Y_norm,\
                             XTX=self.XTX, device=self.device, rho_ADMM=self.rho_ADMM)
        else:
            self.root = Node(None, 1, set([]), set([]), X=self.X, y=self.y,\
                             loss_name = self.loss_name, delta=self.delta,\
                             S_diag=self.S_diag, l0=l0, l2=l2, M=M, ratio=ratio,\
                             threshold=threshold,Xtorch=self.Xtorch,\
                             ytorch=self.ytorch,Xinv=self.Xinv,XtY=self.XtY,Y_norm=self.Y_norm,\
                             XTX=self.XTX, device=self.device,rho_ADMM=self.rho_ADMM)
        
        self.best_search = [[self.root, float('inf')]]

        # lower and upper bounds initialization
        primal_values, dual_values = {}, {}  # node_index: bound_value
        self.levels = {0: 1}
        self.max_level = 0
        self.node_status = {self.root.index: self.root.status}
        self.node_z_summary = {self.root.index: self.root.z_summary}
        self.node_summary = {}
        
        best_gap = self.gap_tol + 1
        nodes_solved = 0
        min_open_level = 0

        #if self.verbose:
        #    print(f'{self.number_of_dfs_levels} levels of depth used')
        
        curr_level = 0
        not_all_prune = False
        max_lower_bound_value = float('inf')
        while ((len(self.best_search) > 0) and (time.time() - st < self.time_limit)):

            #print("best_search is", self.best_search)
            curr_node, curr_prior, curr_idx = None, float('inf'), -1
            for i_node in range(len(self.best_search)):
                search_node, search_prior = self.best_search[i_node]
                if (curr_node is None or search_prior < curr_prior) and not NodeStatus.HasLowerSolved(search_node.status):
                    curr_prior = search_prior
                    curr_node = search_node
                    curr_idx = i_node
            
            del self.best_search[curr_idx]
            
            not_all_prune = True
            
            # determine the mio_gap 
            
            if self.lower_solver == "ADMM":
                rel_gap_tol = self.gap_tol
            else:
                rel_gap_tol = -1
                if best_gap <= 20 * self.gap_tol or time.time() - st > self.time_limit / 4:
                    rel_gap_tol = 0
                if best_gap <= 10 * self.gap_tol or time.time() - st > 3 * self.time_limit / 4:
                    rel_gap_tol = 1
                
            
            # calculate primal and dual values
            curr_primal, curr_dual = curr_node.lower_solve(self.lower_solver,prune_ver=self.prune_ver,\
                                                           int_tol=self.int_tol,\
                                                        tree_upper_bound=upper_bound,\
                                                           mio_gap=rel_gap_tol,\
                                                           **self.LowerSolverParams.__dict__)
            
           
            if curr_node.parent_dual is not None:
                curr_dual = max(curr_dual, curr_node.parent_dual)
                curr_node.dual_value = curr_dual
             
            primal_values[curr_node.index] = curr_primal
            dual_values[curr_node.index] = curr_dual
            self.levels[curr_node.level] -= 1
            nodes_solved += 1
            self.node_status[curr_node.index] = curr_node.status
            
            self.max_level = max(self.max_level, curr_node.level)
            max_lower_bound_value = float('inf')
            max_lower_upper_value = float('inf')
            for node_index in dual_values.keys():
                
                left_index = 2*node_index
                right_index = 2*node_index+1
                
                if left_index in self.node_status and NodeStatus.HasLowerSolved(self.node_status[left_index]):
                    if (right_index not in self.node_status) or NodeStatus.HasLowerSolved(self.node_status[right_index]):
                        continue
                
               
                max_lower_bound_value = min(max_lower_bound_value, dual_values[node_index])
                max_lower_upper_value = min(max_lower_upper_value, primal_values[node_index])
            
            # compute feasible integral solution
            
            curr_upper_bound = curr_node.upper_solve(self.upper_solver, nodes_solved=nodes_solved, prune_ver=self.prune_ver, support = support, **self.UpperSolverParams.__dict__)
            
            self.node_status[curr_node.index] = curr_node.status
            
            # update upper bound
            
            if curr_upper_bound < upper_bound:
                upper_bound = curr_upper_bound
                upper_beta = curr_node.upper_beta
                support = curr_node.upper_support
                
            best_gap = (upper_bound - max_lower_bound_value) / abs(upper_bound)
            self.best_gap =  best_gap 
            self.node_summary[curr_node.index] = {'total_time':time.time()-st,'best_gap':best_gap}
            
            # update gap?
            #print("solved_index:", curr_node.index)
            #print(dual_values, primal_values)
            
            if self.verbose and (nodes_solved % self.verbose_node ==0):
                print(f'n: {nodes_solved}, (d: {max_lower_bound_value}, '
                          f'p: {max_lower_upper_value}), '
                          f'u: {upper_bound}, g: {best_gap}, '
                          f't: {time.time() - st} s, '
                          f'l: {self.max_level}' ,flush=True)
                      
            
         
                
                
            # arrived at a solution?
            if best_gap <= self.gap_tol or nodes_solved >= self.max_nodes:
                if self.perform_l0_scrn and self.scrn_type == 'node':
                    if self.scrn_heuristics:
                        prune = curr_node.L0_screening_approx(tree_upper_bound=\
                                                                      upper_bound,\
                                                                      gap_tol=self.gap_tol)
                    else:
                        prune = curr_node.L0_screening(tree_upper_bound=upper_bound)
                    self.node_z_summary[curr_node.index] = curr_node.z_summary
                    self.node_status[curr_node.index] = curr_node.status
                if best_gap <= self.gap_tol:
                    print('exit because best gap < tolerance')
                elif nodes_solved >= self.max_nodes:
                    print('exit because max nodes achieved')
                return self._package_solution(upper_beta, upper_bound,
                                              max_lower_bound_value, best_gap, time.time() - st)

            # integral solution?
            if is_integral(curr_node.z, self.int_tol):
                curr_upper_bound = curr_primal
                if curr_upper_bound < upper_bound:
                    upper_bound = curr_upper_bound
                    upper_beta = curr_node.upper_beta
                    support = curr_node.support
                    if self.verbose:
                        print('integral:', curr_node)
                best_gap = (upper_bound - max_lower_bound_value) / abs(upper_bound)
                self.best_gap =  best_gap 
                curr_node.status = NodeStatus.Integral
                self.node_status[curr_node.index] = curr_node.status
            
            # branch?
            elif curr_dual < upper_bound:
                prune = False
                if self.perform_l0_scrn:
                    #print('before first screening:',current_node.num_ones['pre-screening'],current_node.num_zeros['pre-screening'])
                    if curr_node.index > 1:
                        if self.scrn_type == 'node':
                            if self.scrn_heuristics:
                                prune = curr_node.L0_screening_approx(tree_upper_bound=\
                                                                      upper_bound,\
                                                                      gap_tol=self.gap_tol)
                            else:
                                prune = curr_node.L0_screening(tree_upper_bound=upper_bound)
                    else:
                        if self.scrn_heuristics:
                            prune = curr_node.L0_screening_approx(tree_upper_bound=\
                                                                      upper_bound,\
                                                                      gap_tol=self.gap_tol)
                        else:
                            prune = curr_node.L0_screening(tree_upper_bound=upper_bound)
                    #print('after first screening:',current_node.num_ones['post-screening'],current_node.num_zeros['post-screening'])
                    self.node_z_summary[curr_node.index] = curr_node.z_summary
                    if prune:
                        self.node_status[curr_node.index] = curr_node.status
                if not prune:
                    # start branching
                    left_node, right_node, second_scrn_prune = branch(curr_node,self.int_tol,self.branching,\
                                                   self.use_warm_start,upper_bound,self.mu,\
                                                                      self.branch_maxiter,warm_update=self.updatewarm)
                    
                    self.node_status[curr_node.index] = curr_node.status
                    if self.BnBParams.branching == 'strong_act_with_scrn' or self.BnBParams.branching == \
                    'full_strong_act_with_scrn':
                        self.node_z_summary[curr_node.index]['num_ones']['post-second-screening'] = \
                        curr_node.num_ones['post-screening']
                        self.node_z_summary[curr_node.index]['num_zeros']['post-second-screening'] = \
                        curr_node.num_zeros['post-screening']
                        self.node_z_summary[curr_node.index]['num_free']['post-second-screening'] = \
                        curr_node.num_free['post-screening']
                        # self.node_z_summary[curr_node.index]['num_both']['post-second-screening'] = \
                        # curr_node.num_both['post-screening']
                    if not second_scrn_prune:
                        self.node_status[left_node.index] = left_node.status
                        self.node_z_summary[left_node.index] = left_node.z_summary
                        if right_node is not None:
                            self.node_status[right_node.index] = right_node.status
                            self.node_z_summary[right_node.index] = right_node.z_summary
                            self.levels[curr_node.level + 1] = \
                                self.levels.get(curr_node.level + 1, 0) + 2
                        else:
                            self.levels[curr_node.level + 1] = \
                                self.levels.get(curr_node.level + 1, 0) + 1     
                        
                        self.best_search.append([left_node, curr_dual])
                        if right_node is not None:
                            self.best_search.append([right_node, curr_dual])
                    
            # prune because curr_dual > upper_bound
            else:
                curr_node.status = NodeStatus.PrunedBeforeScreening
                self.node_status[curr_node.index] = curr_node.status
            
            if self.device == "cuda:0" and self.updatewarm:
                cached_memory = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
                if cached_memory > self.total_memory * 0.95:
                    self.updatewarm = False
                    print("Warning: use too much GPU memory, turn off warm-start updating")
                    
            
        if time.time() - st < self.time_limit:
            print('exit because all nodes are visited')
        else:
            print('exit because time out')
        return self._package_solution(upper_beta, upper_bound, max_lower_bound_value,
                                      best_gap,time.time() - st)

    def parallel_solve(self, l0, l2, M, beta=None, batch_size=100, run_root_only=False, profile=False, **kwargs):
        l0 = float(l0)
        l2 = float(l2)
        M = float(M)
        self.l0 = l0
        self.l2 = l2
        self.M = M

        kwargs = dict(kwargs)
        kwargs["profile"] = bool(profile) or bool(kwargs.get("profile", False))
        self.init_params(**kwargs)

        print("BnB time_limit =", self.time_limit, flush=True)

        self.batch_size = int(batch_size)

        st = time.time()
        ratio, threshold = get_ratio_threshold(l0, l2, M)

        upper_bound, upper_beta, support = self._warm_start(beta, l0, l2, M)

        if upper_beta is not None:
            warm_start = dict()
            warm_start["support"] = support
            warm_start["beta"] = upper_beta
            warm_start["ADMM_beta"] = torch.tensor(upper_beta, dtype=self.GPU_dtype).detach().cpu()
            warm_start["ADMM_v"] = torch.zeros_like(warm_start["ADMM_beta"]).detach().cpu()
            self.root = Node(
                None, 1, set([]), set([]),
                X=self.X, y=self.y,
                loss_name=self.loss_name,
                delta=self.delta,
                S_diag=self.S_diag,
                l0=l0, l2=l2, M=M,
                ratio=ratio, threshold=threshold,
                warm_start=warm_start,
                Xtorch=self.Xtorch, ytorch=self.ytorch,
                Xinv=self.Xinv, XtY=self.XtY,
                device=self.device,
                rho_ADMM=self.rho_ADMM,
            )
        else:
            self.root = Node(
                None, 1, set([]), set([]),
                X=self.X, y=self.y,
                loss_name=self.loss_name,
                delta=self.delta,
                S_diag=self.S_diag,
                l0=l0, l2=l2, M=M,
                ratio=ratio, threshold=threshold,
                Xtorch=self.Xtorch, ytorch=self.ytorch,
                Xinv=self.Xinv, XtY=self.XtY,
                device=self.device,
                rho_ADMM=self.rho_ADMM,
            )

        self.best_search = []
        push_ctr = 0
        heapq.heappush(self.best_search, (float("inf"), push_ctr, self.root))
        push_ctr += 1

        primal_values, dual_values = {}, {}
        self.levels = {0: 1}
        self.max_level = 0
        self.node_status = {self.root.index: self.root.status}
        self.node_z_summary = {self.root.index: self.root.z_summary}
        self.node_summary = {}

        self.node_gap_times = {"trace": [], "per_second": {}}

        # Initialize so they always exist even if the loop exits early.
        self.best_gap = float("inf")
        best_gap = float("inf")
        nodes_solved = 0
        is_root = True

        max_lower_bound_value = -float("inf")
        max_lower_upper_value = float("inf")

        cum_nodes_solved = 0
        last_t_written = 0
        last_gap_written = float("inf")

        self.node_gap_times["per_second"][0] = {
            "best_gap": float("inf"),
            "nodes_solved_cum": 0,
        }

        def _ensure_up_to(t: int, current_gap: float):
            nonlocal last_t_written, last_gap_written, cum_nodes_solved
            per_sec = self.node_gap_times["per_second"]
            if t <= last_t_written:
                return
            for s in range(last_t_written + 1, t + 1):
                per_sec[s] = {
                    "best_gap": float(current_gap),
                    "nodes_solved_cum": int(cum_nodes_solved),
                }
            last_t_written = t
            last_gap_written = current_gap

        while (len(self.best_search) > 0) and (time.time() - st < self.time_limit):
            nodes_to_process = []

            with self._prof("heap_pop_select"):
                while len(nodes_to_process) < self.batch_size and len(self.best_search) > 0:
                    _, _, node = heapq.heappop(self.best_search)
                    if NodeStatus.HasLowerSolved(node.status):
                        continue
                    nodes_to_process.append(node)

            if len(nodes_to_process) == 0:
                break

            with self._prof("build_batch_lists"):
                ones_index_list = []
                zeros_index_list = []
                warm_start_list = None if is_root else []
                for node in nodes_to_process:
                    ones_index_list.append(list(node.ones_index))
                    zeros_index_list.append(list(node.zeros_index))
                    if warm_start_list is not None:
                        warm_start_list.append(node.warm_start if node.warm_start is not None else None)

            with self._prof("admm_batch_total"):
                solutions = self._relax_ADMM_solve_batch(
                    ones_index_list,
                    zeros_index_list,
                    warm_start_list=warm_start_list,
                    tree_upper_bound=upper_bound,
                    rel_gap_tol=self.LowerSolverParams.rel_tol,
                    branch_maxiter=self.LowerSolverParams.admm_max_itr,
                    admm_check_itr=self.LowerSolverParams.admm_check_itr,
                    mio_gap=self.gap_tol,
                    verbose=False,
                )

            nodes_needing_upper_bound = []
            supports = []
            initial_betas = []

            if upper_beta is not None and not torch.is_tensor(upper_beta):
                upper_beta = torch.tensor(upper_beta, dtype=self.GPU_dtype, device=self.device)

            with self._prof("update_nodes_lb"):
                for node, solution in zip(nodes_to_process, solutions):
                    node.update_lower_solution(solution)

                    node.primal_value = solution.primal_value
                    node.dual_value = max(solution.dual_value, node.parent_dual) if node.parent_dual is not None else solution.dual_value

                    primal_values[node.index] = node.primal_value
                    dual_values[node.index] = node.dual_value

                    self.levels[node.level] -= 1
                    nodes_solved += 1
                    self.node_status[node.index] = node.status

            batch_k = int(len(nodes_to_process))
            cum_nodes_solved += batch_k

            with self._prof("prep_ub_batch"):
                for node in nodes_to_process:
                    if node.dual_value < upper_bound:
                        if not is_root:
                            nodes_needing_upper_bound.append(node)

                            if self.UpperSolverParams.support_method == "Best_Known":
                                node_support = support.union(node.ones_index).difference(node.zeros_index)
                                node_support = np.array(list(node_support))
                            else:
                                node_support = np.nonzero(node.z >= 0.5)[0]

                            supports.append(node_support)

                            if upper_beta is not None:
                                init_b = torch.zeros(self.p, dtype=self.GPU_dtype, device=self.device)
                                init_b[node_support] = upper_beta[node_support]
                                initial_betas.append(init_b)
                            else:
                                initial_betas.append(None)
                        else:
                            node.upper_bound = node.upper_solve(
                                self.upper_solver,
                                nodes_solved=nodes_solved,
                                **self.UpperSolverParams.__dict__,
                            )
                            node.support = set(node.support)
                            support = node.support
                            if node.upper_bound < upper_bound:
                                upper_bound = node.upper_bound
                                upper_beta = node.upper_beta
                            is_root = False

            if len(nodes_needing_upper_bound) > 0:
                with self._prof("fpg_batch_total"):
                    upper_bounds, upper_betas = self.upper_bound_FPG_solve_batch(
                        l0=self.l0,
                        l2=self.l2,
                        M=self.M,
                        supports=supports,
                        initial_betas=initial_betas,
                        max_iter=self.UpperSolverParams.fpg_max_itr,
                        upper_rel_tol=self.UpperSolverParams.fpg_tol,
                    )

                with self._prof("apply_ub_results"):
                    for node, ub, b in zip(nodes_needing_upper_bound, upper_bounds, upper_betas):
                        node.upper_bound = ub
                        node.upper_beta = b
                        node.support = set(np.nonzero(node.z >= 0.5)[0])
                        if ub < upper_bound:
                            upper_bound = ub
                            upper_beta = b
                            support = node.support

            for node in nodes_to_process:
                self.node_gap_times["trace"].append((self.best_gap, time.time() - st))

                if is_integral(node.z, self.int_tol):
                    node.status = NodeStatus.Integral
                    self.node_status[node.index] = node.status
                    continue

                if node.dual_value >= upper_bound:
                    node.status = NodeStatus.PrunedBeforeScreening
                    self.node_status[node.index] = node.status
                    continue

                prune = False
                if self.perform_l0_scrn:
                    with self._prof("screening_total"):
                        if self.scrn_heuristics:
                            prune = node.L0_screening_approx(tree_upper_bound=upper_bound, gap_tol=self.gap_tol)
                        else:
                            prune = node.L0_screening(tree_upper_bound=upper_bound)
                    self.node_z_summary[node.index] = node.z_summary
                    self.node_status[node.index] = node.status

                if prune:
                    continue

                with self._prof("branch_total"):
                    left_node, right_node, second_scrn_prune = branch(
                        node,
                        self.int_tol,
                        self.branching,
                        self.use_warm_start,
                        upper_bound,
                        self.mu,
                        self.branch_maxiter,
                        warm_update=self.updatewarm,
                    )

                self.node_status[node.index] = node.status

                if left_node is not None:
                    left_node.parent_dual = node.dual_value
                if right_node is not None:
                    right_node.parent_dual = node.dual_value

                if not second_scrn_prune and left_node is not None:
                    self.node_status[left_node.index] = left_node.status
                    self.node_z_summary[left_node.index] = left_node.z_summary
                    if right_node is not None:
                        self.node_status[right_node.index] = right_node.status
                        self.node_z_summary[right_node.index] = right_node.z_summary
                        self.levels[node.level + 1] = self.levels.get(node.level + 1, 0) + 2
                    else:
                        self.levels[node.level + 1] = self.levels.get(node.level + 1, 0) + 1

                    with self._prof("heap_push_children"):
                        heapq.heappush(self.best_search, (node.dual_value, push_ctr, left_node))
                        push_ctr += 1
                        if right_node is not None:
                            heapq.heappush(self.best_search, (node.dual_value, push_ctr, right_node))
                            push_ctr += 1

            with self._prof("bounds_update_scan"):
                max_lower_bound_value = float("inf")
                max_lower_upper_value = float("inf")
                for node_index in dual_values.keys():
                    left_index = 2 * node_index
                    right_index = 2 * node_index + 1
                    if left_index in self.node_status and NodeStatus.HasLowerSolved(self.node_status[left_index]):
                        if right_index in self.node_status and NodeStatus.HasLowerSolved(self.node_status[right_index]):
                            continue
                    max_lower_bound_value = min(max_lower_bound_value, dual_values[node_index])
                    max_lower_upper_value = min(max_lower_upper_value, primal_values[node_index])

            if max_lower_bound_value == float("inf") or upper_bound == float("inf"):
                best_gap = float("inf")
            else:
                denom = max(abs(upper_bound), 1e-8)
                best_gap = (upper_bound - max_lower_bound_value) / denom
                best_gap = max(0.0, float(best_gap))

            self.best_gap = best_gap
            last_gap_written = best_gap

            elapsed_now = time.time() - st
            t_bucket = max(1, int(np.ceil(elapsed_now)))
            _ensure_up_to(t_bucket, best_gap)

            print(upper_bound, max_lower_bound_value)

            if self.verbose and ((nodes_solved % self.verbose_node == 0) or nodes_solved == 1):
                print(
                    f"n: {nodes_solved}, (d: {max_lower_bound_value}, "
                    f"p: {max_lower_upper_value}), "
                    f"u: {upper_bound}, g: {best_gap}, "
                    f"t: {time.time() - st} s, "
                    f"l: {self.max_level}",
                    flush=True,
                )

            if best_gap <= self.gap_tol:
                print(best_gap, self.gap_tol)
                print("exit because best gap < tolerance")
                sol = self._package_solution(upper_beta, upper_bound, max_lower_bound_value, best_gap, time.time() - st)
                self._prof_print("Profiling Summary (parallel_solve)")
                return sol, self.node_gap_times

            if nodes_solved >= self.max_nodes:
                print("exit because max nodes achieved")
                sol = self._package_solution(upper_beta, upper_bound, max_lower_bound_value, best_gap, time.time() - st)
                self._prof_print("Profiling Summary (parallel_solve)")
                return sol, self.node_gap_times

            if self.device == "cuda:0" and self.updatewarm:
                cached_memory = torch.cuda.memory_reserved(self.device) / (1024**3)
                if cached_memory > self.total_memory * 0.95:
                    self.updatewarm = False
                    print("Warning: use too much GPU memory, turn off warm-start updating")

        if time.time() - st >= self.time_limit:
            print("exit because time out")
        elif len(self.best_search) == 0:
            print("exit because all nodes are visited")
        else:
            print("exit because terminated (no nodes to process)")

        # Defensive fallback in case the loop exited before best_gap was updated.
        if not np.isfinite(best_gap):
            if np.isfinite(upper_bound) and np.isfinite(max_lower_bound_value):
                denom = max(abs(upper_bound), 1e-8)
                best_gap = max(0.0, float((upper_bound - max_lower_bound_value) / denom))
            else:
                best_gap = float(self.best_gap)

        elapsed_end = time.time() - st
        t_end = int(np.ceil(elapsed_end))
        _ensure_up_to(max(t_end, 0), last_gap_written if np.isfinite(last_gap_written) else best_gap)

        sol = self._package_solution(upper_beta, upper_bound, max_lower_bound_value, best_gap, time.time() - st)
        self._prof_print("Profiling Summary (parallel_solve)")
        return sol, self.node_gap_times
    


    def _relax_ADMM_solve_batch(
        self,
        ones_index_list,
        zeros_index_list,
        warm_start_list=None,
        tree_upper_bound=np.inf,
        rel_gap_tol=1e-4,
        branch_maxiter=3000,
        admm_check_itr=50,
        mio_gap=1e-2,
        verbose=True,
    ):
        self._cuda_mem_reset()
        self._build_device_cache()

        K = len(ones_index_list)

        if self.prune_ver:
            raise NotImplementedError("This batched ADMM path expects X_dev/y_dev (prune_ver=False).")

        X = self.X_dev
        y = self.y_dev
        XtY = self.XtY_dev

        n, p = X.shape
        dtype = X.dtype

        zero_tensor = self.zero_t
        one_tensor = self.one_t
        M_tensor = self.M_t
        tree_upper_bound_tensor = torch.tensor(tree_upper_bound, device=self.device, dtype=dtype)

        l0 = torch.tensor(self.l0, device=self.device, dtype=dtype)
        l2 = torch.tensor(self.l2, device=self.device, dtype=dtype)

        # Warm start: CPU -> GPU here
        if warm_start_list is not None:
            beta = torch.stack(
                [
                    (ws["ADMM_beta"].to(self.device, dtype=dtype) if (ws is not None and ws.get("ADMM_beta", None) is not None)
                     else torch.zeros(p, device=self.device, dtype=dtype))
                    for ws in warm_start_list
                ],
                dim=0,
            )
            v = torch.stack(
                [
                    (ws["ADMM_v"].to(self.device, dtype=dtype) if (ws is not None and ws.get("ADMM_v", None) is not None)
                     else torch.zeros(p, device=self.device, dtype=dtype))
                    for ws in warm_start_list
                ],
                dim=0,
            )
        else:
            beta = torch.zeros((K, p), device=self.device, dtype=dtype)
            v = torch.zeros((K, p), device=self.device, dtype=dtype)

        ones_mask = torch.zeros((K, p), device=self.device, dtype=torch.bool)
        zeros_mask = torch.zeros((K, p), device=self.device, dtype=torch.bool)
        for k in range(K):
            if len(ones_index_list[k]) > 0:
                ones_mask[k, ones_index_list[k]] = True
            if len(zeros_index_list[k]) > 0:
                zeros_mask[k, zeros_index_list[k]] = True

        rho = float(self.rho_ADMM)
        cur_rho_index = (len(self.Xinv_cpu_list) - 1) // 2
        Xinv_cur = self._get_Xinv_on_gpu(cur_rho_index)

        active = torch.ones(K, device=self.device, dtype=torch.bool)

        r_iter_full = torch.zeros(K, device=self.device, dtype=dtype)
        s_iter_full = torch.zeros(K, device=self.device, dtype=dtype)

        cost_full = torch.full((K,), float("inf"), device=self.device, dtype=dtype)
        dual_cost_full = torch.full((K,), -float("inf"), device=self.device, dtype=dtype)
        loss_full = torch.full((K,), float("inf"), device=self.device, dtype=dtype)
        z_full = torch.zeros((K, p), device=self.device, dtype=dtype)

        beta_prev = beta
        beta_prev = beta  # keep as in your original

        st = time.time()

        for i_iter in range(branch_maxiter):
            if not active.any():
                break

            idx = torch.nonzero(active).view(-1)
            Ka = idx.numel()

            beta_a = beta[idx]
            v_a = v[idx]
            ones_a = ones_mask[idx]
            zeros_a = zeros_mask[idx]

            with self._prof("admm_iter_multiply"):
                RHS_a = XtY.unsqueeze(0) + rho * beta_a - v_a
                B_a = ADMM_multiply_batch(Xinv_cur, X, n, p, rho, RHS_a)

            with self._prof("admm_iter_prox"):
                beta_tilde_a = B_a + v_a / rho
                beta_new_a = ADMM_beta_batch(beta_tilde_a, l0, l2, self.M, ones_a, zeros_a, rho, zero_tensor, M_tensor)

            v_a = v_a + rho * (B_a - beta_new_a)

            r_iter_full[idx] = torch.norm(B_a - beta_new_a, dim=1)
            s_iter_full[idx] = torch.norm(beta_new_a - beta_prev[idx], dim=1)

            beta[idx] = beta_new_a
            v[idx] = v_a
            beta_prev = beta

            if (i_iter + 1) % admm_check_itr == 0:
                r_norm = torch.norm(r_iter_full[idx])
                s_norm = torch.norm(s_iter_full[idx])

                new_rho_index = cur_rho_index
                new_rho = rho
                if r_norm > 5 * s_norm and cur_rho_index < len(self.Xinv_cpu_list) - 1:
                    new_rho_index = cur_rho_index + 1
                    new_rho = rho * 2.0
                elif 5 * r_norm < s_norm and cur_rho_index >= 1:
                    new_rho_index = cur_rho_index - 1
                    new_rho = rho / 2.0

                if new_rho_index != cur_rho_index:
                    cur_rho_index = new_rho_index
                    rho = new_rho
                    Xinv_cur = self._get_Xinv_on_gpu(cur_rho_index)

                with self._prof("admm_check_primal_cost"):
                    Xb_a = X @ beta[idx].T
                    cost_a, loss_a, z_a = get_primal_cost_torch_batch(
                        X, y, beta[idx], Xb_a, l0, l2, self.M, ones_a, zeros_a, one_tensor
                    )

                with self._prof("admm_check_dual_cost"):
                    RHS_a_chk = XtY.unsqueeze(0) + rho * beta[idx] - v[idx]
                    B_a_chk = ADMM_multiply_batch(Xinv_cur, X, n, p, rho, RHS_a_chk)
                    XbB_a = X @ B_a_chk.T
                    dual_a = get_dual_cost_torch_batch(
                        X, y, B_a_chk, XbB_a, l0, l2, self.M, ones_a, zeros_a, zero_tensor
                    )

                cost_full[idx] = cost_a
                loss_full[idx] = loss_a
                dual_cost_full[idx] = dual_a
                z_full[idx] = z_a

                rel_cur = (cost_a - dual_a) / torch.max(torch.abs(cost_a), torch.abs(dual_a))
                best_cur = (tree_upper_bound_tensor - cost_a) / torch.max(torch.abs(cost_a), torch.abs(tree_upper_bound_tensor))
                converged_a = (rel_cur < rel_gap_tol) | ((best_cur >= mio_gap) & (rel_cur <= mio_gap))

                if converged_a.any():
                    active[idx[converged_a]] = False

        sol_time = time.time() - st

        if active.any():
            idx = torch.nonzero(active).view(-1)
            ones_a = ones_mask[idx]
            zeros_a = zeros_mask[idx]

            Xb_a = X @ beta[idx].T
            cost_a, loss_a, z_a = get_primal_cost_torch_batch(
                X, y, beta[idx], Xb_a, l0, l2, self.M, ones_a, zeros_a, one_tensor
            )

            RHS_a = XtY.unsqueeze(0) + rho * beta[idx] - v[idx]
            B_a = ADMM_multiply_batch(Xinv_cur, X, n, p, rho, RHS_a)
            XbB_a = X @ B_a.T
            dual_a = get_dual_cost_torch_batch(
                X, y, B_a, XbB_a, l0, l2, self.M, ones_a, zeros_a, zero_tensor
            )

            cost_full[idx] = cost_a
            loss_full[idx] = loss_a
            dual_cost_full[idx] = dual_a
            z_full[idx] = z_a

        self._cuda_mem_report("ADMM batch")

        solutions = []
        _sol_str = "primal_value dual_value support beta v z Xb loss sol_time lower_bounds"
        Solution = namedtuple("Solution", _sol_str)
        for k in range(K):
            sol = Solution(
                primal_value=float(cost_full[k].item()),
                dual_value=float(dual_cost_full[k].item()),
                support=None,
                beta=beta[k],
                v=v[k],
                z=z_full[k].detach().cpu().numpy(),
                Xb=None,
                loss=float(loss_full[k].item()),
                sol_time=sol_time,
                lower_bounds=None,
            )
            solutions.append(sol)

        return solutions

    def upper_bound_FPG_solve_batch(
        self,
        l0,
        l2,
        M,
        supports,
        initial_betas=None,
        upper_rel_tol=1e-4,
        max_iter=2000,
        check_loss=10,
        a_decay=0.5,
        verbose=True,
    ):
        self._cuda_mem_reset()

        X = self.Xtorch
        y = self.ytorch
        n, p = X.shape
        K = len(supports)

        with self._prof("fpg_init"):
            if initial_betas is not None:
                if len(initial_betas) != K:
                    raise ValueError("Length of initial_betas must match number of supports K")
                beta_list = []
                for b in initial_betas:
                    if b is not None:
                        beta_list.append(torch.tensor(b, device=X.device, dtype=X.dtype))
                    else:
                        beta_list.append(torch.zeros(p, device=X.device, dtype=X.dtype))
                beta = torch.stack(beta_list)
                beta_old = beta.clone()
            else:
                beta = torch.zeros((K, p), device=X.device, dtype=X.dtype)
                beta_old = torch.zeros_like(beta)

            alpha_L = torch.full((K,), min(1, 1 / (2 * l2)), device=X.device, dtype=X.dtype)
            masks = torch.zeros((K, p), device=X.device, dtype=X.dtype)

            p_s_list = []
            for k, support in enumerate(supports):
                p_s = len(support)
                p_s_list.append(p_s)
                if p_s != 0:
                    support_t = torch.tensor(support, device=X.device, dtype=torch.long)
                    masks[k, support_t] = 1.0
                else:
                    masks[k, :] = 0.0
                    alpha_L[k] = 1.0

            beta = torch.clamp(beta * masks, -M, M)
            beta_old = torch.clamp(beta_old * masks, -M, M)

            p_s_tensor = torch.tensor(p_s_list, device=X.device, dtype=X.dtype)
            upper_bound = torch.full((K,), np.inf, device=X.device, dtype=X.dtype)

        for i_iter in range(max_iter):
            with self._prof("fpg_outer_step"):
                momentum = (i_iter / (i_iter + 3)) * (beta - beta_old)
                beta_f = beta + momentum
                beta_old = beta.clone()

                Xb = X @ beta_f.T
                residuals = Xb - y.unsqueeze(1)

                grad = (X.T @ residuals).T + 2 * l2 * beta_f
                grad = grad * masks

                loss_f = 0.5 * torch.sum(residuals**2, dim=0) + l2 * torch.sum(beta_f**2, dim=1)

            active = torch.ones(K, dtype=torch.bool, device=X.device)
            alpha_min = 1e-16

            while active.any():
                with self._prof("fpg_backtracking_loop"):
                    idx_active = torch.nonzero(active).view(-1)
                    if idx_active.numel() == 0:
                        break

                    alpha_L_active = alpha_L[idx_active].unsqueeze(1)
                    beta_test_active = beta_f[idx_active] - alpha_L_active * grad[idx_active]
                    beta_test_active = torch.clamp(beta_test_active, -M, M)
                    beta_test_active = beta_test_active * masks[idx_active]

                    Xb_test = X @ beta_test_active.T
                    residuals_test = Xb_test - y.unsqueeze(1)

                    loss_new_active = 0.5 * torch.sum(residuals_test**2, dim=0) + l2 * torch.sum(beta_test_active**2, dim=1)

                    diff = beta_test_active - beta_f[idx_active]
                    rhs_active = (
                        loss_f[idx_active]
                        + torch.sum(grad[idx_active] * diff, dim=1)
                        + torch.sum(diff**2, dim=1) / (2 * alpha_L[idx_active].squeeze())
                    )

                    satisfied = loss_new_active <= rhs_active

                    idx_satisfied = idx_active[satisfied]
                    beta[idx_satisfied] = beta_test_active[satisfied].clone()
                    active[idx_satisfied] = False

                    idx_not_satisfied = idx_active[~satisfied]
                    alpha_L[idx_not_satisfied] = torch.maximum(
                        alpha_min * torch.ones_like(alpha_L[idx_not_satisfied]),
                        alpha_L[idx_not_satisfied] * a_decay,
                    )
                    alpha_reached_min = alpha_L[idx_not_satisfied] <= alpha_min
                    if alpha_reached_min.any():
                        idx_min_alpha = idx_not_satisfied[alpha_reached_min]
                        active[idx_min_alpha] = False

            if (i_iter + 1) % check_loss == 0:
                with self._prof("fpg_check_loss"):
                    Xb = X @ beta.T
                    residuals = Xb - y.unsqueeze(1)

                    data_loss = 0.5 * torch.sum(residuals**2, dim=0)
                    l0_penalty = l0 * p_s_tensor
                    loss = data_loss + l0_penalty
                    upper_bound = loss + l2 * torch.sum(beta**2, dim=1)

                    dual_costs = get_L0L2_cost_torch_batched(X, y, beta, loss, Xb, l2, M, masks)

                    max_abs = torch.maximum(torch.abs(upper_bound), torch.abs(dual_costs))
                    rel_cur = (upper_bound - dual_costs) / max_abs

                    if torch.max(rel_cur).item() < upper_rel_tol:
                        break

        self._cuda_mem_report("FPG batch")
        return upper_bound.detach().cpu().numpy(), beta.detach().cpu().numpy()
