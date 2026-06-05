
"""
Integrating factor views in the MSCI Minimum Volatility portfolio
Model used: 28-factor model - USSLOW
One factor view: absolute view of +1.75% for Beta (or +1.52% for Information Technology) with two levels of confidence level 
to check effects on the tracking error and the posterior risk premia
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
P_psi = pd.DataFrame(np.zeros(len(B.columns)), index = B.columns)

#For the view on Beta:
P_psi.loc['Beta'] = 1 # Precising that the view is at the level of the Beta factor
v_psi = np.array([0.0175]) # The view of +175 bps for Beta

''' For the view on Information Technology replace the above two lines with the following two lines:
P_psi.loc['Information Technology'] = 1 # Precising that the view is at the level of the 'Information Technology' factor
v_psi = np.array([0.0152]) # The view of +152 bps for Information Technology
'''

P_psi = np.array(P_psi.T)

tau = 1 # Parameter 'tau' that is used to express the prior Variance of the factor risk premia in terms of Omega. tau = 1 means we use the same matrix as Omega
Gamma_psi = tau * Omega # The prior Variance-Covariance matrix of factors

#%% Optimization with a variable confidence level
'''
Φ_ψ	confidence:
0.00049448	Medium confidence
4.99474221e-06	Very high confidence in the view '''
#----------------------------------------------------------------------------------------------

confidence_levels = [0.00049448, 4.99474221e-06]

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
    
    psi_bar_LO = Compute_risk_premium_factor(x_bar_LO, B, Omega, D, SR_x)['psi_tilde'] # the implied risk premia at the factor level in the portfolio inferred from the views
    psi_LO_list.loc[:, phi] = psi_bar_LO * 100
