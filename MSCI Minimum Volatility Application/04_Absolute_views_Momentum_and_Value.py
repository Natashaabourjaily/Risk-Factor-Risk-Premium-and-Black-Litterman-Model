
"""
Integrating two simultaneous factor views in the MSCI Minimum Volatility portfolio:
    an absolute view on momentum
    an absolute view on Value
    
Test 4 cases:
    Case 1: Two positive views: +20 bps for Momentum and +20 bps for Value
    Case 2: Two negative views: -50 bps for Momentum and -20 bps for Value
    Two views of opposite signs:
        Case 3: +20 bps for Momentum and -20 bps for Value
        Case 4: -50 bps for Momentum and +20 bps for Value-
    
Model used: 28-factor model - USSLOW

The confidence level is set at 5 bps for all the views
"""

import numpy as np  
import pandas as pd
from Compute_risk_premium_factor import Compute_risk_premium_factor
from Compute_posterior_distribution_risk_premium_factor import compute_posterior_distribution_risk_premium_factor
from MVO import *


#%% Data 
#----------------------------------------------------------------------------------------------

'''
We suppose that data is a dataframe containing all the data about the assets composing the index
data = ...

Omega is the VCV matrix of the factors
Omega = ...
'''
x = data.loc[:, 'MSCI US MinVol'] # Asset weights of MSCI Minimum Volatility

B = data.loc[:, 'Beta':'North America'] # B is the loading matrix (28x28) containing the beta coefficients of each asset to the 28 factors

sigma_tilde = data.loc[:, 'Idiosyncratic Risk 29F'] #sigma_tilde contains the idiosyncratic risk of each asset

D = np.diag(sigma_tilde**2) # D is the diagonal matrix composed of assets idiosyncratic risk

Sigma = np.dot(B, np.dot(Omega, B.T)) + D # Sigma is the Variance-Covariance matrix of the assets

SR_x = 0.30 # We set the portfolio's Sharpe Ratio at 0.30
gamma = np.sqrt(np.dot(x.T, np.dot(Sigma, x))) / SR_x # gamma is the coefficient of risk tolerence used for optimization

#%% Compute the prior implied risk premium and exposure
#----------------------------------------------------------------------------------------------

# Implied risk premia calculation of MSCI Minimum Volatility using the function 'Compute_risk_premium_factor()'
# The function returns a dictionary containing pi, psi, upsilon, and y results
irp_results = Compute_risk_premium_factor(x, B, Omega, D, SR_x)

# Extract the values I need from the dictionary and store them in variables
pi_tilde,  psi_tilde, y = pd.Series(irp_results['pi tilde'], index = B.index), pd.Series(irp_results['psi_tilde'], index = B.columns), pd.Series(irp_results['y'], index = B.columns)

#%% Setting the views
#----------------------------------------------------------------------------------------------

# The matrix P where we precise if this is an absolute or relative view, and the factors impacted
P_psi = pd.DataFrame(np.zeros((len(B.columns), 2)), index = B.columns, columns=['Momentum', 'Value'])

# Precising that the view is at the level of the Momentum and Value factors
P_psi.loc['Momentum', 'Momentum'] = 1
P_psi.loc['Value', 'Value'] = 1
P_psi = np.array(P_psi.T)

v_psi1 = np.array([[0.0020],
                  [0.0020]]) # Case 1

v_psi2 = np.array([[-0.0050],
                  [-0.0020]]) # Case 2

v_psi3 = np.array([[0.0020],
                  [-0.0020]]) # Case 3

v_psi4 = np.array([[-0.0050],
                  [0.0020]]) # Case 4

views = [v_psi1, v_psi2, v_psi3, v_psi4] # List of the views

Phi_psi =  np.diag(np.array((0.0005, 0.0005))) # The uncertainty of the views = confidence level = 5 bps for both views

tau = 1 # Parameter 'tau' that is used to express the prior Variance of the factor risk premia in terms of Omega. tau = 1 means we use the same matrix as Omega
Gamma_psi = tau * Omega # The prior Variance-Covariance matrix of factors

#%% Optimization with the 4 cases
#----------------------------------------------------------------------------------------------

te_LO_list = []
psi_bar_list = pd.DataFrame(index=B.columns)
psi_bar_LO_list = pd.DataFrame(index=B.columns)

for i, v_psi in enumerate(views):
    # Compute the posterior distribution parameters
    pi_bar, Gamma_pi_bar, psi_bar, Gamma_psi_bar = compute_posterior_distribution_risk_premium_factor(B, psi_tilde.values.reshape(-1,1), P_psi, v_psi, Phi_psi, Gamma_psi, mtd=0)

    x_bar_LO = MVO_bounds(pi_bar, Sigma, gamma, 0, 10) # Long Only portfolio weights
    
    te_LO = np.sqrt((x - x_bar_LO).T @ Sigma @ (x - x_bar_LO)) # Tracking error of Long Only portfolio
    te_LO_list.append(te_LO)
    
    psi_bar_list.loc[:, i+1] = psi_bar * 10000 # the posterior factor risk premia
    
    psi_bar_LO = Compute_risk_premium_factor(x_bar_LO, B, Omega, D, SR_x)['psi_tilde'] # the implied risk premia at the factor level in the portfolio inferred from the views
    psi_bar_LO_list.loc[:, i+1] = psi_bar_LO * 10000

