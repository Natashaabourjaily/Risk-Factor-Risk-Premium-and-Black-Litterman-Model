"""
Calculations of factor and asset implied risk premia
"""

import numpy as np
import pandas as pd
import pickle

from scipy.linalg import null_space

#%%

## Function to compute an asset's implied risk premium
def compute_risk_premium_asset(x, Sigma, SR_x):
    # x: Stock weights vector (n x 1)
    # Sigma: Variance-Covariance (VCV) matrix of stocks (n x n)
    # SR_x: The assumed portfolio Sharpe ratio (scalar)
    
    # Calculate implied asset risk premium vector (n x 1)
    premia = SR_x * (Sigma @ (x)) / np.sqrt(x.T @ Sigma @ x)
    
    return premia


## Function to compute factor implied risk premia and structural decompositions
def compute_risk_premium_factor(x, B, Omega, D, SR_x):
# x: Stock weights vector (n x 1)
    # B: Factor exposure matrix (n x m)
    # Omega: Variance-Covariance (VCV) matrix of factors (m x m)
    # D: Diagonal matrix of idiosyncratic risk (n x n)
    # SR_x: The assumed portfolio Sharpe ratio (scalar)
    
    
    # 1. Structural stock VCV matrix construction
    Sigma = B @ Omega @ B.T + D
    
    # 2. Portfolio factor exposures
    y = B.T @ x
    y_breve = null_space(np.linalg.pinv(B)).T @ x
    
    # 3. Total implied asset risk premiums
    pi_tilde = compute_risk_premium_asset(x, Sigma, SR_x)
    pi_tilde_x = x.T @ pi_tilde
    
    # 4. Pure factor risk premiums
    psi_tilde = np.linalg.pinv(B) @ pi_tilde
    psi_tilde_x = y.T @ psi_tilde
    
    # 5. Idiosyncratic / Residual risk premium contribution
    v_breve = null_space(np.linalg.pinv(B)).T @ pi_tilde
    v_breve_x = y_breve.T @ v_breve
    
    return Sigma, y, y_breve, pi_tilde, pi_tilde_x, psi_tilde, psi_tilde_x, v_breve, v_breve_x


#### Read all objects from a pickle file ####
with open('data_barra1_29f.pkl', 'rb') as file:
    sedol = pickle.load(file) # Sedol labels: n × 1 DataFrame
    stock_name = pickle.load(file) # Stock names: n × 1 DataFrame
    weights = pickle.load(file) # Stock weights: n × 2 DataFrame (MSCI US and MSCI US Min Vol)
    
    B = pickle.load(file) # Loading matrix: n × 29 DataFrame (16 style factors + 12 sector factors + 1 market factor)
    Omega = pickle.load(file) # Factor VCV matrix: 29 × 29 DataFrame 
    sigma_tilde = pickle.load(file) # Idiosyncratic risk: n × 1 DataFrame
    


n = B.shape[0] # Number of stocks
m = B.shape[1] # Number of factors
nIters = 2 # Number of portfolios to compare

# Pre-allocate arrays for storing results
pi_tilde = np.zeros((n, nIters)) # Asset risk premiums
psi_tilde = np.zeros((m, nIters)) # Factor risk premiums
y = np.zeros((m, nIters)) # Factor exposures

pi_tilde_x = np.zeros(nIters) # Total portfolio risk premiums
psi_tilde_x = np.zeros(nIters) # Portfolio factor risk premiums
upsilon_breve_x = np.zeros(nIters) # Portfolio residual/idiosyncratic risk premiums

# Generate the diagonal idiosyncratic risk matrix
D = pd.DataFrame(np.diag(sigma_tilde.squeeze() ** 2), index = sigma_tilde.index, columns = sigma_tilde.index) 
SR_x = 0.30 # Assumed benchmark Sharpe ratio

# Run the risk premium loop across portfolios
for iter_ in range(nIters):
    x = weights.iloc[:, iter_]
    
    # Compute and unpack properties
    Sigma, y[:, iter_], _, pi_tilde[:, iter_], pi_tilde_x[iter_], psi_tilde[:, iter_], psi_tilde_x[iter_], _, upsilon_breve_x[iter_] = compute_risk_premium_factor(x.values, B.values, Omega.values, D.values, SR_x)
    
    