
"""
Integrating factor views in the MSCI Minimum Volatility portfolio
Model used: 28-factor model - USSLOW
One factor view: absolute view of +0.30% for Value with a changing confidence level to check effects on the tracking error and the posterior risk premia
+ Check the largest asset weight changes for a view of +30 bps for Value and a confidence level of 5 bps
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

Omega is the Variance-Covariance matrix of the factors
Omega = ...
'''
x = data.loc[:, 'MSCI US MinVol'] # Asset weights of MSCI Minimum Volatility

B = data.loc[:, 'Beta':'North America'] # B is the loading matrix (28x28) containing the beta coefficients of each asset to the 28 factors

sigma_tilde = data.loc[:, 'Idiosyncratic Risk 29F'] #sigma_tilde contains the idiosyncratic risk of each asset

D = np.diag(sigma_tilde**2) # D is the diagonal matrix composed of assets idiosyncratic risk

Sigma = np.dot(B, np.dot(Omega, B.T)) + D # Sigma is the Variance-Covariance matrix of the assets

SR_x = 0.30 # We set the Sharpe Ratio at 0.30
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
P_psi = pd.DataFrame(np.zeros(len(B.columns)), index = B.columns)
P_psi.loc['Value'] = 1 # Precising that the view is at the level of the Value factor
P_psi = np.array(P_psi.T)

v_psi = np.array([0.0030]) # The view of +30 bps for Value

Phi_psi =  np.array([0.0005]) # The uncertainty of the view = confidence level = 5 bps

tau = 1 # Parameter 'tau' that is used to express the prior Variance of the factor risk premia in terms of Omega. tau = 1 means we use the same matrix as Omega
Gamma_psi = tau * Omega # The prior Variance-Covariance matrix of factors

#%% Finding the largest changes in asset weights following a view of +30 bps for Value at the confidence level of 5 bps
#----------------------------------------------------------------------------------------------

# Use the 'compute_posterior_distribution_risk_premium_factor()' function
pi_bar, Gamma_pi_bar, psi_bar, Gamma_psi_bar = compute_posterior_distribution_risk_premium_factor(B, psi_tilde_MV, P_psi, v_psi, Phi_psi, Gamma_psi, mtd=0)

# Optimal weights following the views
x_bar_LO = MVO_bounds(pi_bar, Sigma, gamma_MV, 0, 10) # Long Only
delta_x = x_bar_LO - x_MV
delta_x_LO = pd.DataFrame(index = B.index)
delta_x_LO['Company'] = data['Asset Name']
delta_x_LO['DELTA x'] = delta_x * 100

#%% Optimization with the view of +30 bps and a variable confidence level
'''
A view of +30 bps for Value with
Φ_ψ	confidence:
0.04895347	Very low confidence
0.00148344	Low confidence
0.00049448	Medium confidence
0.00016483	High confidence
4.99474221e-06	Very high confidence in the view '''
#----------------------------------------------------------------------------------------------

confidence_levels = [0.04895347, 0.00148344, 0.00049448, 0.00016483, 4.99474221e-06]

te_LO_list = []
psi_bar_list = pd.DataFrame(index=B.columns, columns=confidence_levels)
psi_LO_list = pd.DataFrame(index=B.columns, columns=confidence_levels)

for phi in confidence_levels:
    # Compute the posterior distribution of the view with a confidence level of 'phi'
    pi_bar, Gamma_pi_bar, psi_bar, Gamma_psi_bar = compute_posterior_distribution_risk_premium_factor(B, psi_tilde_MV, P_psi, v_psi, phi, Gamma_psi, mtd=0)
    
    x_bar_LO = MVO_bounds(pi_bar, Sigma, gamma_MV, 0, 10) # Long Only portfolio weights
    
    te_LO = np.sqrt((x_MV - x_bar_LO).T @ Sigma @ (x_MV - x_bar_LO)) # Tracking error of Long Only portfolio
    te_LO_list.append(te_LO)
    
    psi_bar_list.loc[:, phi] = psi_bar * 100 # the posterior factor risk premia
    
    psi_bar_LO = Compute_risk_premium_factor(x_bar_LO, B, Omega, D, SR_x)['psi_tilde'] # the implied risk premia at the factor level in the posrtfolio inferred from the views
    
    psi_LO_list.loc[:, phi] = psi_bar_LO * 100
