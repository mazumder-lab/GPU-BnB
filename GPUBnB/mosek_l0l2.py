import mosek
import mosek.fusion as mf
import numpy as np
import time

def solve_l0l2_regularized_mosek(X, y, l0, l2, M, mip_gap=1e-2, time_limit=300, verbose=True,
                                 formulation='perspective'):
    """
    Solve the L0L2 regularized regression problem using MOSEK.

    Minimize (1/2)||y - Xβ||_2^2 + λ0 * ||β||_0 + λ2 * ||β||_2^2
    Subject to: ||β||_∞ ≤ M

    formulation='perspective' (default) passes the perspective formulation
        min (1/2)||y - Xβ||^2 + λ0 Σ z_i + λ2 Σ s_i
        s.t. -M z_i ≤ β_i ≤ M z_i,  β_i^2 ≤ s_i z_i,  z_i ∈ {0,1}.
    formulation='bigM' passes the big-M formulation with λ2 ||β||^2 in the
        objective and no perspective constraints (the original baseline).

    Parameters:
    - X: n x p numpy array, the design matrix.
    - y: n-dimensional numpy array, the response vector.
    - lambda_0: λ0, the L0 regularization parameter.
    - lambda_2: λ2, the L2 regularization parameter.
    - M: Scalar, the bound on the infinity norm of β.
    - gap_tolerance: Optional scalar, the relative optimality gap tolerance.
    - time_limit: Optional scalar, the maximum time for optimization (in seconds).
    - verbose: Boolean, if True, prints solver output.

    Returns:
    - beta_sol: The solution vector β.
    - cost: The cost of the problem
    - sol_time: Time elapsed
    """
    if formulation not in ('perspective', 'bigM'):
        raise ValueError("formulation must be 'perspective' or 'bigM'")
    n, p = X.shape
    try:
        with mf.Model('L0L2') as Mdl:

            # Decision variables
            beta = Mdl.variable('beta', p, mf.Domain.inRange(-M, M))
            z = Mdl.variable('z', p, mf.Domain.binary())
            if formulation == 'perspective':
                s = Mdl.variable('s', p, mf.Domain.greaterThan(0.0))
            else:
                l2_term = Mdl.variable("betal2")
            res_term = Mdl.variable("resl2")

            # Constraints linking beta and z
            Mdl.constraint('beta_upper', mf.Expr.sub(beta, mf.Expr.mul(M, z)), mf.Domain.lessThan(0.0))
            Mdl.constraint('beta_lower', mf.Expr.sub(beta, mf.Expr.mul(-M, z)), mf.Domain.greaterThan(0.0))

            # Quadratic objective
            # (1/2) * || y - X beta ||^2 + lambda_0 * sum(z) + lambda_2 * || beta ||^2
            Mdl.constraint(mf.Expr.vstack(1, res_term, mf.Expr.sub(y, mf.Expr.mul(mf.Matrix.dense(X), beta))), mf.Domain.inRotatedQCone())

            if formulation == 'perspective':
                # Perspective constraints: beta_i^2 <= s_i z_i, i.e. (s_i/2, z_i, beta_i)
                # in the rotated cone 2*x1*x2 >= x3^2
                Mdl.constraint('perspective', mf.Expr.hstack(mf.Expr.mul(0.5, s), z, beta), mf.Domain.inRotatedQCone())
                # L2 regularization term: lambda_2 * sum_i s_i
                l2_term = mf.Expr.mul(l2, mf.Expr.sum(s))
            else:
                # L2 regularization term: lambda_2 * || beta ||^2
                Mdl.constraint(mf.Expr.vstack(1/(2*l2), l2_term, beta), mf.Domain.inRotatedQCone())

            # L0 regularization term: lambda_0 * sum(z)
            l0_term = mf.Expr.mul(l0, mf.Expr.sum(z))

            # Total objective
            objective = mf.Expr.add([res_term, l0_term, l2_term])

            Mdl.objective('obj', mf.ObjectiveSense.Minimize, objective)

            # Set solver parameters
            if mip_gap is not None:
                Mdl.setSolverParam('mioTolRelGap', mip_gap)

            if time_limit is not None:
                Mdl.setSolverParam('mioMaxTime', time_limit)

            if not verbose:
                Mdl.setLogHandler(None)

            # Solve the problem
            st_time = time.time()
            Mdl.solve()
            sol_time = time.time() - st_time
    
            # Get the solution status
            solution_status = Mdl.getPrimalSolutionStatus(mf.SolutionType.Integer)
            if solution_status == mf.SolutionStatus.Optimal:
            
                status = 0
                beta_sol = Mdl.getVariable('beta').level()
                z_sol = Mdl.getVariable('z').level()
                cost = np.linalg.norm(y-X@beta_sol)**2 / 2 + l2 * np.linalg.norm(beta_sol)**2 + l0 * np.sum(z_sol)
                best_known_obj = Mdl.getSolverDoubleInfo("mioObjInt")
                best_relax_obj = Mdl.getSolverDoubleInfo("mioObjBound")
                num_nodes = Mdl.getSolverIntInfo("mioNumBranch")
                mip_gap_result = abs(best_known_obj - best_relax_obj) / (1e-6 + abs(best_known_obj))
            
        
            elif solution_status == mf.SolutionStatus.Feasible:

                status = 1
                beta_sol = None
                best_known_obj = Mdl.getSolverDoubleInfo("mioObjInt")
                best_relax_obj = Mdl.getSolverDoubleInfo("mioObjBound")
                num_nodes = Mdl.getSolverIntInfo("mioNumBranch")
                mip_gap_result = abs(best_known_obj - best_relax_obj) / (1e-6 + abs(best_known_obj))
                if mip_gap_result < mip_gap:
                    mip_gap_result = 1
        
            else:
                status = 2
                beta_sol = None
                best_known_obj = np.inf
                mip_gap_result = 1
                num_nodes = Mdl.getSolverIntInfo("mioNumBranch")
                print("No feasible solution found within the time limit.")
                
        return status, beta_sol, best_known_obj, num_nodes, mip_gap_result, sol_time

        
    except mosek.MosekException as e:
        print("ERROR: %s" % str(e.errno))
        return 3, None, None, num_nodes, None, None
    
    
