
"Function to compute the postrerior distribution of the factor risk premia following the manager's views"

import numpy as np

def compute_posterior_distribution_risk_premium_asset(B, pi_tilde, P_pi, v_pi, Phi_pi, Gamma_pi, mtd=0):
    if mtd == 0:
        M = np.dot(np.dot(Gamma_pi, P_pi.T), np.linalg.inv(np.dot(P_pi, np.dot(Gamma_pi, P_pi.T)) + Phi_pi))
        pi_bar = pi_tilde + np.dot(M, (v_pi - np.dot(P_pi, pi_tilde)))
        Gamma_pi_bar = Gamma_pi - np.dot(M, np.dot(P_pi, Gamma_pi))
        
    else:
        
        Phi_pi_inv = np.linalg.inv(Phi_pi)
        Gamma_pi_inv = np.linalg.inv(Gamma_pi)
        
        Gamma_pi_bar = np.linalg.inv(np.dot(P_pi.T, np.dot(Phi_pi_inv, P_pi)) + Gamma_pi_inv)
        
        pi_bar = np.dot(Gamma_pi_bar, 
                         (np.dot(P_pi.T, np.dot(Phi_pi_inv, v_pi)) + np.dot(Gamma_pi_inv, pi_tilde)))
        
    psi_bar = np.dot(np.linalg.pinv(B), pi_bar)
    Gamma_psi_bar = np.dot(np.linalg.pinv(B), np.dot(Gamma_pi_bar, np.linalg.pinv(B).T))
    return pi_bar, Gamma_pi_bar, psi_bar, Gamma_psi_bar