
"""
Portfolio Optimization 
"""

import numpy as np
import cvxopt

#----------------------------------------------------------------------------------------------
# MVO no short with bounds
#----------------------------------------------------------------------------------------------

def MVO_bounds(mu, sigma, gamma, lower_bound=None, upper_bound=None):
    
    """
        mu: return or pi: risk premium
            pi = mu - rf
            rf: risk-free rate
        sigma: VCV of assets
        gamma: risk aversion parameter
        lower_bound: minimum values that the weights can take
        upper_bound: higher value that the weights can take

        if no bounds are chosen:
            x is between 0 and 1: no short
              and sum of x = 1
              
        if we input bounds (or one of the bounds): 
            x is between the lower and upper bound and cannot exceed 1 or be less than 0
            sum of x = 1
    """
    
    n = len(mu)
    P = cvxopt.matrix(sigma)
    q = cvxopt.matrix(-gamma * mu)
    
    if lower_bound == None and upper_bound==None:
        G = None
        h = None
    elif lower_bound == None:
        G = cvxopt.matrix(np.vstack((np.eye(n))))
        h = cvxopt.matrix(np.hstack((np.ones(n) * upper_bound)))
    elif upper_bound == None:
        G = cvxopt.matrix(np.vstack((-np.eye(n))))
        h = cvxopt.matrix(np.hstack((np.ones(n) * (-lower_bound))))
    else:
        G = cvxopt.matrix(np.vstack((-np.eye(n), np.eye(n))))
        h = cvxopt.matrix(np.hstack((np.ones(n) * (-lower_bound), np.ones(n) * upper_bound)))
        
    A = cvxopt.matrix(1.0, (1, n))
    b = cvxopt.matrix(1.0)

    cvxopt.solvers.options['show_progress'] = False
    
    solution = cvxopt.solvers.qp(P, q, G, h, A, b)
    
    return np.squeeze(np.array(solution['x']))

