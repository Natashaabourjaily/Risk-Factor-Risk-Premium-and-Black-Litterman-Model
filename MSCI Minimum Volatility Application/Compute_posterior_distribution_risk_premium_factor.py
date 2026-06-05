
"Function to compute the posterior distribution (psi_bar and gamma_psi_bar) of the factor risk premia following the manager's views"


import numpy as np


def compute_posterior_distribution_risk_premium_factor(B, psi_tilde, P_psi, v_psi, Phi_psi, Gamma_psi, mtd=0):
    
    """
    views used are views on factors
    
    mtd determines what formula will be used to compute psi_bar and Gamma_psi_bar
    
    B: factors exposures
    psi_tilde: the factors implied risk premia
    P_psi: matrix of 1 and 0 that specifies which factors are subject to the views
        views must be given in pairs: each row of P_psi contains:
            if the view is absolute: only one 1 and the rest is 0 
            if the view is relative: one 1 and one -1 and the rest is 0
    v_psi: matrix containing the values of the views
    Phi_psi: matrix containing the uncertainty values of the views
    Gamma_psi: the VCV matrix of the prior distribution
    mtd: = 0 for the first formula or anything else for the second formula
    
    The function returns pi_bar, Gamma_pi_bar, psi_bar, Gamma_psi_bar:
        4 arrays/series/dataframes depending on the type of the input
    """
    
    if mtd == 0:
        M = np.dot(np.dot(Gamma_psi, P_psi.T), np.linalg.inv(np.dot(P_psi, np.dot(Gamma_psi, P_psi.T)) + Phi_psi))
        psi_bar = psi_tilde + np.dot(M, (v_psi - np.dot(P_psi, psi_tilde)))
        Gamma_psi_bar = Gamma_psi - np.dot(M, np.dot(P_psi, Gamma_psi))
        
    else:
        
        Phi_psi_inv = np.linalg.inv(Phi_psi)
        Gamma_psi_inv = np.linalg.inv(Gamma_psi)
        
        Gamma_psi_bar = np.linalg.inv(np.dot(P_psi.T, np.dot(Phi_psi_inv, P_psi)) + Gamma_psi_inv)
        
        psi_bar = np.dot(Gamma_psi_bar, 
                         (np.dot(P_psi.T, np.dot(Phi_psi_inv, v_psi)) + np.dot(Gamma_psi_inv, psi_tilde)))
        
    pi_bar = np.dot(B, psi_bar)
    Gamma_pi_bar = np.dot(B, np.dot(Gamma_psi_bar, B.T))
    
    return pi_bar, Gamma_pi_bar, psi_bar, Gamma_psi_bar