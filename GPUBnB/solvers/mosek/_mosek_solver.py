import sys

import numpy as np
import time
from ...loss_utils import compute_grad, compute_loss



def build_mosek_model(loss_name, X, y, l0, l2, M, zlb, zub, model, s, z, beta, t, loss_params):
    import mosek.fusion as msk
    n, p = X.shape
    if loss_name == 'lstsq':
        # r = X@beta
        r = msk.Expr.sub(y, msk.Expr.mul(msk.Matrix.dense(X), beta))    
        # t >=  r**2/0.5
        ones = msk.Expr.constTerm(n, 1.0)
        model.constraint(msk.Expr.hstack(ones, t, r), msk.Domain.inRotatedQCone())
    
    elif loss_name == 'logistic':
        # yXb = y*(X@beta)
        yXb = msk.Expr.mulElm(y, msk.Expr.mul(msk.Matrix.dense(X), beta))
        
        # t >= log(1+exp(-yXb)) <=> exp(-t)+exp(-yXb-t) <=1 
        u = model.variable('u', n, msk.Domain.greaterThan(0))
        v = model.variable('v', n, msk.Domain.greaterThan(0))
        ones = msk.Expr.constTerm(n, 1.0)
        # u >= exp(-t)
        model.constraint(msk.Expr.hstack(u, ones, msk.Expr.neg(t)), msk.Domain.inPExpCone())
        # v >= exp(-yXb-t)
        model.constraint(msk.Expr.hstack(v, ones, msk.Expr.neg(msk.Expr.add(yXb, t))), msk.Domain.inPExpCone())
        # u+v <= 1
        model.constraint(msk.Expr.add(u, v), msk.Domain.lessThan(1))
        
    elif loss_name == 'sqhinge':
        # yXb = y*(X@beta)
        ones = msk.Expr.constTerm(n, 1.0)
        yXb = msk.Expr.mulElm(y, msk.Expr.mul(msk.Matrix.dense(X), beta))
        
        # u >= max(1-yXb,0)
        u = model.variable('u', n, msk.Domain.greaterThan(0))
        model.constraint(msk.Expr.sub(u, msk.Expr.sub(ones, yXb)), msk.Domain.greaterThan(0))
        
        # t >= u**2
        halves = msk.Expr.constTerm(n, 0.5)
        model.constraint(msk.Expr.hstack(halves, t, u), msk.Domain.inRotatedQCone())
    
    elif loss_name == 'hbhinge':
        delta = loss_params.get('delta', 1.)
        # yXb = y*(X@beta)
        ones = msk.Expr.constTerm(n, 1.0)
        yXb = msk.Expr.mulElm(y, msk.Expr.mul(msk.Matrix.dense(X), beta))
        
        # f1(u) = 1-u-delta/2, u<=1-delta
        # f2(u) = (1-u)**2/(2*delta), u\in [1-delta,1]
        # f3(u) = 0, u>=1
        # t1 = f1(u1) = 1-u1-delta/2, t2 >= f2(u2) = (1-u2)**2/(2*delta), t3 = f3(u3)
        # u1<=1-delta, u2\in[1-delta,1], u3>=1
        # t = t1+t2+t3 - f1(1-delta)-f2(1) = t1+t2+t3-delta/2
        # yXb = u1+u2+u3 - (1-delta)-1 = u1+u2+u3-2+delta
        
        t1 = model.variable('t1', n, msk.Domain.unbounded())
        u1 = model.variable('u1', n, msk.Domain.lessThan(1-delta))
        t2 = model.variable('t2', n, msk.Domain.unbounded())
        u2 = model.variable('u2', n, msk.Domain.inRange(1-delta,1))
        t3 = model.variable('t3', n, msk.Domain.equalsTo(0))
        u3 = model.variable('u3', n, msk.Domain.greaterThan(1))
        
        # t1 + u1 = 1-delta/2
        model.constraint(msk.Expr.add(t1, u1), msk.Domain.equalsTo(1.-delta/2))
        # 2*delta*t2 >= (1-u2)**2
        model.constraint(msk.Expr.hstack(msk.Expr.constTerm(n, delta), t2, msk.Expr.sub(msk.Expr.constTerm(n, 1.), u2)), msk.Domain.inRotatedQCone())
        # t3 = 0, constraint already added
        # t = t1+t2+t3 - delta/2
        model.constraint(msk.Expr.sub(t, msk.Expr.add([t1,t2,t3])), msk.Domain.equalsTo(-delta/2))
        # yXb = u1+u2+u3-2+delta
        model.constraint(msk.Expr.sub(yXb, msk.Expr.add([u1,u2,u3])), msk.Domain.equalsTo(-2+delta))
        
    if M != np.inf:
        expr = msk.Expr.mul(z, M)
        model.constraint(msk.Expr.sub(expr, beta), msk.Domain.greaterThan(0))
        model.constraint(msk.Expr.add(beta, expr), msk.Domain.greaterThan(0))
    
    expr = msk.Expr.hstack(msk.Expr.mul(0.5, s), z, beta)
    model.constraint(expr, msk.Domain.inRotatedQCone())
    
    t_expr = msk.Expr.sum(t)
    z_expr = msk.Expr.mul(l0, msk.Expr.sum(z))
    s_expr = msk.Expr.mul(l2, msk.Expr.sum(s))
    
    model.objective(msk.ObjectiveSense.Minimize,msk.Expr.add([t_expr, z_expr, s_expr]))
    
    return model, s, z, beta, t
    


def mosek_solve(loss_name, X, y, l0, l2, M, zlb, zub, relax=True, maxtime=None, loss_params=dict()):
    n,p = X.shape
    try:
        import mosek.fusion as msk
        import mosek
    except ModuleNotFoundError:
        raise Exception('Mosek is not installed')
    model = msk.Model()
    model.acceptedSolutionStatus(msk.AccSolutionStatus.Feasible)
    
    s = model.variable('s', p, msk.Domain.greaterThan(0))
    if relax:
        z = model.variable('z', p, msk.Domain.inRange(zlb, zub))
    else:
        z = model.variable('z', p, msk.Domain.integral(msk.Domain.inRange(zlb, zub)))
    if M != np.inf:
        beta = model.variable('beta', p, msk.Domain.inRange(-M, M))
    else:
        beta = model.variable('beta', p, msk.Domain.unbounded())
    t = model.variable('t', n, msk.Domain.greaterThan(0))
    
    model, s, z, beta, t = build_mosek_model(loss_name, X, y, l0, l2, M, zlb, zub, model, s, z, beta, t, loss_params)
    
    
    model.setSolverParam("log", 0)
    if maxtime is not None:
        if relax:
            model.setSolverParam('optimizerMaxTime', maxtime)
        else:
            model.setSolverParam('mioMaxTime', maxtime)
    model.setLogHandler(sys.stdout)
    model.solve()
    
    status = model.getProblemStatus()
    if status == msk.ProblemStatus.Unknown:
        symname, desc = mosek.Env.getcodedesc(mosek.rescode(int(model.getSolverIntInfo("optimizeResponse"))))
        raise Exception("   Termination code: {0} {1}".format(symname, desc))
    
    if relax:
        return beta.level(), z.level(), t.level(), model.primalObjValue(), model.dualObjValue()
    else:
        return beta.level(), z.level(), t.level(), model.primalObjValue()
    

        
def MIO_mosek(loss_name, X, y, l0, l2, M, zlb, zub, mio_gap=1e-4, int_tol=1e-4, maxtime = None, loss_params = dict()):
    n,p = X.shape
    try:
        import mosek.fusion as msk
        import mosek
    except ModuleNotFoundError:
        raise Exception('Mosek is not installed')
    st = time.time()

    

    model = msk.Model()
    model.acceptedSolutionStatus(msk.AccSolutionStatus.Feasible)
    
    s = model.variable('s', p, msk.Domain.greaterThan(0))
    z = model.variable('z', p, msk.Domain.integral(msk.Domain.inRange(0, 1)))
    beta = model.variable('beta', p, msk.Domain.inRange(-M, M))
    t = model.variable('t', n, msk.Domain.greaterThan(0))
    
    model, s, z, beta, t = build_mosek_model(loss_name, X, y, l0, l2, M, zlb, zub, model, s, z, beta, t, loss_params)

    
    model.setSolverParam("log", 0)
    model.setSolverParam("mioTolAbsRelaxInt", int_tol)
    model.setSolverParam("mioTolAbsGap", mio_gap)
    model.setSolverParam("mioTolRelGap", mio_gap)
    model.setSolverParam("mioRelGapConst",1)
    
    if maxtime is not None:
        model.setSolverParam('mioMaxTime', maxtime)
    model.setLogHandler(sys.stdout)
    model.solve()
    
    status = model.getProblemStatus()

    lower_bound = model.getSolverDoubleInfo("mioObjBound")
    upper_bound = model.getSolverDoubleInfo("mioObjInt")
    gap = (upper_bound-lower_bound)/max(1,abs(upper_bound))

    return beta.level(), z.level(), model.primalObjValue(), time.time()-st, upper_bound, lower_bound, gap

def relax_mosek(loss_name, X, y, l0, l2, M, zlb, zub, loss_params):
    n,p = X.shape
    try:
        import mosek.fusion as msk
        import mosek
    except ModuleNotFoundError:
        raise Exception('Mosek is not installed')
    
    model = msk.Model()
    
    s = model.variable('s', p, msk.Domain.greaterThan(0))
    z = model.variable('z', p, msk.Domain.inRange(zlb, zub))
    if M != np.inf:
        beta = model.variable('beta', p, msk.Domain.inRange(-M, M))
    else:
        beta = model.variable('beta', p, msk.Domain.unbounded())
    t = model.variable('t', n, msk.Domain.greaterThan(0))
    
    model, s, z, beta, t = build_mosek_model(loss_name, X, y, l0, l2, M, zlb, zub, model, s, z, beta, t, loss_params)
    
#     model.setSolverParam('intpntCoTolDfeas', 1.0e-1)    ##############
#     model.setSolverParam('intpntCoTolRelGap', 1.0e-1)
#     model.setSolverParam('intpntCoTolMuRed', 1.0e-1)
#     model.setSolverParam('intpntCoTolPfeas', 1.0e-1)
    
    
    
    model.setSolverParam("log", 0)
    model.setLogHandler(sys.stdout)
    model.solve()
        
    return beta.level(), z.level(), model.primalObjValue(), model.dualObjValue()


def relax_ASmosek(loss_name, X, y, l0, l2, M, zlb, zub, ratio, active_set, loss_params, tol=1e-8):
    n,p = X.shape
    X0 = X[:,active_set]
    p0 = len(active_set)
    zlb0 = zlb[active_set]
    zub0 = zub[active_set]
    try:
        import mosek.fusion as msk
        import mosek
    except ModuleNotFoundError:
        raise Exception('Mosek is not installed')
    
    model = msk.Model()

    s0 = model.variable('s', p0, msk.Domain.greaterThan(0))
    z0 = model.variable('z', p0, msk.Domain.inRange(zlb0, zub0))
    
    if M != np.inf:
        beta0 = model.variable('beta', p0, msk.Domain.inRange(-M, M))
    else:
        beta0 = model.variable('beta', p0, msk.Domain.unbounded())
    t0 = model.variable('t', n, msk.Domain.greaterThan(0))

    model, s0, z0, beta0, t = build_mosek_model(loss_name, X0, y, l0, l2, M, zlb0, zub0, model, s0, z0, beta0, t0, loss_params)
    
    #if method=='approx':
#     while (tol > 1e-16):
#         model.setSolverParam('intpntCoTolDfeas', tol)    # setting tolerance
#         model.setSolverParam('intpntCoTolRelGap', tol)
#         model.setSolverParam('intpntCoTolMuRed', tol)
#         model.setSolverParam('intpntCoTolPfeas', tol)

#         model.setSolverParam("log", 0)
#         model.setLogHandler(sys.stdout)
#         model.solve()

# #     print("problem status: {}".format(model.getProblemStatus()))
# #     print("primal sol status: {}".format(model.getPrimalSolutionStatus()))
# #     print("dual sol status: {}".format(model.getDualSolutionStatus()))
# #     print("\n")

#         try:
#             beta_trunc = beta0.level()
#             break
#         except Exception as e:
#             print('Mosek: Problem infeasible! Resetting tolerance...')
#             tol = tol/4
    
    model.setSolverParam("log", 0)
    model.setLogHandler(sys.stdout)
    model.solve()
    beta_trunc = beta0.level()

    beta_trunc = beta_trunc*(np.abs(beta_trunc<=M))+M*np.sign(beta_trunc)*(np.abs(beta_trunc)>M)
    abs_beta_trunc = np.abs(beta_trunc)
    z_act = abs_beta_trunc/M if ratio > M else abs_beta_trunc/ratio
    z_act = np.minimum(np.maximum(zlb0, z_act), zub0)
#     else:
#         #print(1)
#         model.setSolverParam("log", 0)
#         model.setLogHandler(sys.stdout)
#         model.solve()
        
#         beta_trunc = beta0.level()
#         z_act = z0.level()
    
    beta = np.zeros(p)
    z = np.zeros(p)
    beta[active_set] = beta_trunc
    z[active_set] = z_act
    
    return beta, z