import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time

def solve_l0l2_regularized_gurobi(X, y, l0, l2, M, mip_gap=0.01, time_limit=300, verbose=True,
                                  formulation='perspective'):
    """
    formulation='perspective' (default) passes the perspective formulation
        min (1/2)||y - Xβ||^2 + λ0 Σ z_i + λ2 Σ s_i
        s.t. -M z_i ≤ β_i ≤ M z_i,  β_i^2 ≤ s_i z_i,  z_i ∈ {0,1}.
    formulation='bigM' passes the big-M formulation with λ2 ||β||^2 in the
        objective and no perspective constraints (the original baseline).
    """
    if formulation not in ('perspective', 'bigM'):
        raise ValueError("formulation must be 'perspective' or 'bigM'")

    try:
        n, p = X.shape
    
        model = gp.Model("L0L2_Regularized_Regression")
    
        # Set Gurobi parameters
        model.Params.MIPGap = mip_gap 
        model.Params.TimeLimit = time_limit 
        model.Params.OutputFlag = 1 if verbose else 0 
    
    
        beta = model.addVars(p, lb=-M, ub=M, vtype=GRB.CONTINUOUS, name="beta") 
        z = model.addVars(p, vtype=GRB.BINARY, name="z") 
    
        obj = 0.5 * gp.quicksum((y[i] - gp.quicksum(X[i, j] * beta[j] for j in range(p)))**2 for i in range(n))
        obj += l0 * gp.quicksum(z[j] for j in range(p))
        if formulation == 'perspective':
            s = model.addVars(p, lb=0.0, vtype=GRB.CONTINUOUS, name="s")
            obj += l2 * gp.quicksum(s[j] for j in range(p))
        else:
            obj += l2 * gp.quicksum(beta[j] * beta[j] for j in range(p))
        model.setObjective(obj, GRB.MINIMIZE)

        for j in range(p):
            model.addConstr(beta[j] <= M * z[j])
            model.addConstr(beta[j] >= -M * z[j])
            if formulation == 'perspective':
                model.addQConstr(beta[j] * beta[j] <= s[j] * z[j])  # perspective constraint
    
    
        st_time = time.time()
        model.optimize()
        sol_time = time.time() - st_time
    
        if model.solCount > 0:
            if model.status == GRB.OPTIMAL:
                status = 0
            elif model.status == GRB.TIME_LIMIT:
                status = 1
            
            beta_sol = np.array([beta[j].X for j in range(p)])
            z_sol = np.array([z[j].X for j in range(p)])
            cost = np.linalg.norm(y-X@beta_sol)**2 / 2 + l2 * np.linalg.norm(beta_sol)**2 + l0 * np.sum(z_sol)
            best_known_obj = model.objVal
            best_relax_obj = model.objBound
            num_nodes = model.NodeCount
            mip_gap_result = abs(best_known_obj - best_relax_obj) / (1e-6 + abs(best_known_obj))
    
        else:
            print("Feasible solution not found. Consider increase time limit.")
            status = 2
            beta_sol = None
            best_known_obj = np.inf
            num_nodes = 0
            mip_gap_result = 1
            
        
        return status, beta_sol, best_known_obj, num_nodes, mip_gap_result, sol_time
    
    except gp.GurobiError as e:
        print(f"Gurobi Error: {e}")
        return 3, None, None, num_nodes, None, None
   