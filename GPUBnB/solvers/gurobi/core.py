import sys

import numpy as np
import time



def build_gurobi_model(loss_name, X, y, l0, l2, M, zlb, zub, s, z, beta, t, loss_params):
    n, p = X.shape
    from gurobipy import *
    
    if gurobipy.gurobi.version < (9,):
        
        if loss_name == 'lstsq':
            # r = y - X@beta
            r = model.addVars(n, lb=-np.inf, ub=np.inf, name='residual')
            model.addConstrs([y[j] - sum(X[j,i]*beta[i] for i in range(p)) == r[j] for j in range(n)])
            # t >= r**2/2
            model.addConstrs([t[j]*2 >= r[j]**2 for j in range(n)])
            
        elif loss_name == 'sqhinge':
            # hinge = max(1-y*X@beta,0)
            hinge = model.addVars(n, lb=0, ub=np.inf, name='hinge')
            model.addConstrs([1 - y[j]*sum(X[j,i]*beta[i] for i in range(p)) <= hinge[j] for j in range(n)])
            # t >= hinge**2
            model.addConstrs([t[j] >= hinge[j]**2 for j in range(n)])
            
        elif loss_name == 'hbhinge':
            delta = loss_params.get('delta', 1.)
            
            # f1(u) = 1-u-delta/2, u<=1-delta
            # f2(u) = (1-u)**2/(2*delta), u\in [1-delta,1]
            # f3(u) = 0, u>=1
            # t1 = f1(u1) = 1-u1-delta/2, t2 >= f2(u2) = (1-u2)**2/(2*delta), t3 = f3(u3)
            # u1<=1-delta, u2\in[1-delta,1], u3>=1
            # t = t1+t2+t3 - f1(1-delta)-f2(1) = t1+t2+t3-delta/2
            # yXb = u1+u2+u3 - (1-delta)-1 = u1+u2+u3-2+delta
            
            t1 = model.addVars(n, lb=-np.inf, ub=np.inf)
            u1 = model.addVars(n, lb=-np.inf, ub=1-delta)
            t2 = model.addVars(n, lb=-np.inf, ub=np.inf)
            u2 = model.addVars(n, lb=1-delta, ub = 1)
            t3 = model.addVars(n, lb=0, ub=0)
            u3 = model.addVars(n, lb=1, ub=np.inf)
            
            # t1 = 1-u1-delta/2
            model.addConstrs([t1[j] == 1-u1[j]-delta/2 for j in range(n)])
            # 2*delta*t2 >= (1-u2)**2
            model.addConstrs([t2[j]*2*delta >= (1-u2[j])**2 for j in range(n)])
            # t3 = 0, constraint already added
            # t = t1+t2+t3 - delta/2
            model.addConstrs([t[j] == t1[j]+t2[j]+t3[j]-delta/2 for j in range(n)])
            # yXb = u1+u2+u3-2+delta
            model.addConstrs([y[j]*sum(X[j,i]*beta[i] for i in range(p)) = u1[j]+u2[j]+u3[j]-2+delta for j in range(n)])
            
            
        elif loss_name == 'logistic':
            version = '.'.join(gurobipy.gurobi.version)
            raise Exception(f'logistic regression not supported by Gurobi version {version}')
        
        model.addConstrs([beta[i] <= M*z[i] for i in range(p)])
        model.addConstrs([beta[i] >= -M*z[i] for i in range(p)])
        model.addConstrs([s[i]*z[i] >= beta[i]**2 for i in range(p)])
        model.setObjective(sum(t[j] for j in range(n)) + sum(l0 * z[i] + l2 * s[i] for i in range(p)),
                   GRB.MINIMIZE)
    else:
        
        if loss_name == 'lstsq':
            # r = y - X@beta
            r = model.addMVar(n, lb=-np.inf, ub=np.inf, name='residual')
            model.addConstr(y-X@beta==r)
            # t >= r**2/2
            model.addConstrs([t[j]*2 >= r[j]**2 for j in range(n)])
            
        elif loss_name == 'sqhinge':
            # hinge = max(1-y*X@beta,0)
            hinge = model.addMVar(n, lb=0, ub=np.inf, name='hinge')
            model.addConstrs([1 - y[j] * X[j,:]@beta <= hinge[j] for j in range(n)])
            # t >= hinge**2
            model.addConstrs([t[j] >= hinge[j]**2 for j in range(n)])
            
        elif loss_name == 'hbhinge':
            delta = loss_params.get('delta', 1.)
            
            # f1(u) = 1-u-delta/2, u<=1-delta
            # f2(u) = (1-u)**2/(2*delta), u\in [1-delta,1]
            # f3(u) = 0, u>=1
            # t1 = f1(u1) = 1-u1-delta/2, t2 >= f2(u2) = (1-u2)**2/(2*delta), t3 = f3(u3)
            # u1<=1-delta, u2\in[1-delta,1], u3>=1
            # t = t1+t2+t3 - f1(1-delta)-f2(1) = t1+t2+t3-delta/2
            # yXb = u1+u2+u3 - (1-delta)-1 = u1+u2+u3-2+delta
            
            t1 = model.addMVar(n, lb=-np.inf, ub=np.inf)
            u1 = model.addMVar(n, lb=-np.inf, ub=1-delta)
            t2 = model.addMVar(n, lb=-np.inf, ub=np.inf)
            u2 = model.addMVar(n, lb=1-delta, ub = 1)
            t3 = model.addMVar(n, lb=0, ub=0)
            u3 = model.addMVar(n, lb=1, ub=np.inf)
            
            # t1 = 1-u1-delta/2
            model.addConstr(t1+u1 == 1-delta/2)
            # 2*delta*t2 >= (1-u2)**2
            model.addConstrs([t2[j]*2*delta >= (1-u2[j])**2 for j in range(n)])
            # t3 = 0, constraint already added
            # t = t1+t2+t3 - delta/2
            model.addConstr(t-t1-t2-t3==-delta/2)
            # yXb = u1+u2+u3-2+delta
            model.addConstrs([y[j]*X[j,:]@beta = u1[j]+u2[j]+u3[j]-2+delta for j in range(n)])
            
            
        elif loss_name == 'logistic':
            version = '.'.join(gurobipy.gurobi.version)
            raise Exception(f'logistic regression not supported by Gurobi version {version}')
        
        model.addConstrs([beta<=M*z, beta>=-M*z])
        model.addConstrs([s[i]*z[i] >= beta[i]**2 for i in range(p)])
        model.setObjective(t.sum() + l0*z.sum() + l2*s.sum(), GRB.MINIMIZE)
    return model, s, z, beta, t


def gurobi_solve(loss_name, X, y, l0, l2, M, zlb, zub, relax=True, maxtime=None, loss_params=dict()):
    try:
        from gurobipy import *
    except ModuleNotFoundError:
        raise Exception('Gurobi is not installed')
    model = Model()
    
    if gurobipy.gurobi.version < (9,):
        beta = model.addVars(p, lb=-np.inf, ub=np.inf, name="beta")
        if relax:
            z = model.addVars(p, lb=zlb, ub=zub, name="z")
        else:
            z = model.addVars(p, lb=zlb, ub=zub, name="z", vtype=GRB.Binary)
        s = model.addVars(p, lb=0, ub=np.inf, name="s")
        t = model.addVars(n, lb=0, ub=np.inf, name="t")
    else:
        beta = model.addMVar(p, lb=-np.inf, ub=np.inf, name="beta")
        if relax:
            z = model.addMVar(p, lb=zlb, ub=zub, name="z")
        else:
            z = model.addMVar(p, lb=zlb, ub=zub, name="z", vtype=GRB.Binary)
        s = model.addMVar(p, lb=0, ub=np.inf, name="s")
        t = model.addMVar(n, lb=0, ub=np.inf, name="t")
    
    model, s, z, beta, t = build_gurobi_model(loss_name, X, y, l0, l2, M, zlb, zub, s, z, beta, t, loss_params)
        
    model.update()
    model.setParam('OutputFlag', False)
    
    if maxtime is not None:
        model.setParam('TimeLimit', maxTime)
    
    model.optimize()
    
    status = model.Status
    if type(beta) == gurobipy.tupledict:
        beta_values = np.array([b.x for b in beta])
        z_values = np.array([i.x for i in z])
    else:
        beta_values = beta.x
        z_values = z.x
    
    return beta_values, z_values, model.objVal


        
def MIO_gurobi(loss_name, X, y, l0, l2, M, mio_gap=1e-4, int_tol=1e-4, maxtime = None, loss_params = dict()):
    pass