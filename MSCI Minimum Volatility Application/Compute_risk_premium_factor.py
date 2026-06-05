"""
Function to compute the factors risk premium and other results:
    pi tilde : assets risk premium
    psi_tilde : factors risk premium
    upsilon breve : idiosyncratic factors risk premium
    y : portfoio's exposure to common factors
    y breve : portfoio's exposure to idiosyncratic factors
    pi tilde (x) : portfolio's risk premium
    psi tilde (x) : portfolio's risk premium due to common factors
    upsilon breve (x): portfolio's risk premium due to idiosyncratic factors
    pi tilde (x) factor : portfolio's risk premium computed using the other formula (using factor's risk premium)
    
"""


import numpy as np
from scipy.linalg import null_space


def Compute_risk_premium_factor(x, B, Omega, D, SR_x):
    # x: Stock weights vector (n x 1)
    # B: Factor exposure matrix (n x m)
    # Omega: Variance-Covariance (VCV) matrix of factors (m x m)
    # D: Diagonal matrix of idiosyncratic risk (n x n)
    # SR_x: The assumed portfolio Sharpe ratio (scalar)
    
    results = {}
    
    # 1. Structural stock VCV matrix construction
    Sigma = np.dot(B, np.dot(Omega, B.T)) + D
    n = len(B)
    
    # 3. Total implied asset risk premiums
    MR_x = np.dot(Sigma, x) / np.sqrt(np.dot(x.T, np.dot(Sigma, x)))
    pi_tilde = SR_x * MR_x
    pi_tilde_x = np.dot(x.T, pi_tilde)

    B_x = B.T
    B_prime_plus = np.linalg.pinv(B_x)
    B_x_breve = np.dot(np.linalg.pinv(null_space(B_prime_plus.T)), np.eye(n) - np.dot(B_prime_plus, B.T))
    
    # 2. Portfolio factor exposures
    y = np.dot(B_x, x)
    y_breve = np.dot(B_x_breve, x)

    B_sigma = np.linalg.pinv(B)
    B_sigma_breve = B_x_breve
    
    # 4. Pure factor risk premiums
    psi_tilde = np.dot(B_sigma, pi_tilde)
    psi_tilde_x = np.dot(y.T, psi_tilde)

    # 5. Idiosyncratic / Residual risk premium contribution
    upsilon_breve = np.dot(B_sigma_breve, pi_tilde)
    upsilon_breve_x = np.dot(y_breve.T, upsilon_breve)
    
    # asset implied risk premia calculated from factor risk premia
    pi_tilde_x_factor = psi_tilde_x + upsilon_breve_x

    results = {'pi tilde' : pi_tilde,
               'psi_tilde' : psi_tilde,
               'upsilon breve' : upsilon_breve,
               'y' : y,
               'y breve' : y_breve,
               'pi tilde (x)' : pi_tilde_x,
               'psi tilde (x)' : psi_tilde_x,
               'upsilon breve (x)': upsilon_breve_x,
               'pi tilde (x) factor' : pi_tilde_x_factor
               } 
    
    return results