
"""
Function to calculate the decomposition of the factor risk premia between Variance and Covariance parts.
"""

import numpy as np
from Compute_risk_premium_factor import Compute_risk_premium_factor


def compute_factor_risk_premia_decomposition(x, B, Omega, D, SR_x):
    Sigma = np.dot(B, np.dot(Omega, B.T)) + D
    sigma_x = np.sqrt(np.dot(x.T, np.dot(Sigma, x)))
    phi_x = SR_x / sigma_x
    
    m = len(B.iloc[0])
    
    risk_premium_res = Compute_risk_premium_factor(x, B, Omega, D, SR_x)
    psi_tilde_i = risk_premium_res['psi_tilde']
    y = risk_premium_res['y']
    y_breve = risk_premium_res['y breve']
    B_y = risk_premium_res['B_y']
    B_y_breve = risk_premium_res['B_y breve']
    
    B_plus = np.linalg.pinv(B)
    
    psi_tilde_i_factor = phi_x * np.dot(B_plus, np.dot((Sigma - D), np.dot(B_y, y)))
    
    S0 = np.dot(B_plus, np.dot(D, np.dot(B_y, y)))
    S1 = np.dot(B_plus, np.dot(D, np.dot(B_y_breve, y_breve)))
    psi_tilde_i_specific = phi_x * (S0 + S1)
    
    w = np.diag(Omega)

    psi_tilde_i_var = phi_x * (np.dot(B_plus, np.dot(B, np.dot((w * np.eye(m)), np.dot(B.T, np.dot(B_y, y))))))
    
    C0 = np.dot(B_plus, np.dot(B, np.dot(Omega - (w * np.eye(m)), np.dot(B.T, np.dot(B_y, y)))))
    C1 = S0
    C2 = S1
    psi_tilde_i_covar = phi_x  * (C0 + C1 + C2)
    
    return psi_tilde_i, psi_tilde_i_var, psi_tilde_i_covar, psi_tilde_i_factor, psi_tilde_i_specific










