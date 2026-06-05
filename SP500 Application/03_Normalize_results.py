
"""
Calulation of the normalized risk premium and the normalized decomposition and exposure

Used volatility: 20%
"""

import pandas as pd

#%% 00 - Data
#--------------------------------------------------------------------------------------------------------------
   
psi_tilde = pd.read_csv(".\\Output\\02_Psi_tilde.csv", header=0, index_col=0, sep=';')
volatility = pd.read_csv(".\\Output\\02_Factor_volatility.csv", header=0, index_col=0, sep=';')
y = pd.read_csv(".\\Output\\02_y.csv", header=0, index_col=0, sep=';')

decomposition_var = pd.read_csv(".\\Output\\02_Factor_Decomposition_Var.csv", header=0, index_col=0, sep=';') # Variance component of the factor implied risk premia
decomposition_covar = pd.read_csv(".\\Output\\02_Factor_Decomposition_Covar.csv", header=0, index_col=0, sep=';') # Covariance component of the factor implied risk premia

#%% 01 - Calculate normalized implied risk premia for all factors at a volatility level of 20%
#--------------------------------------------------------------------------------------------------------------

normalized_psi_tilde = (psi_tilde / volatility) * 0.20
normalized_psi_tilde.to_csv(".\\Output\\03_Psi_tilde_Normalized.csv", sep=';')

#%% 02 - Normalize implied risk premia decomposition of each factor
#--------------------------------------------------------------------------------------------------------------

normalized_decomposition_var = (decomposition_var / volatility) * 0.20
normalized_decomposition_var.to_csv(".\\Output\\03_Factor_Decomposition_Var_Normalized.csv", sep=';')

normalized_decomposition_covar = (decomposition_covar / volatility) * 0.20
normalized_decomposition_covar.to_csv(".\\Output\\03_Factor_Decomposition_Covar_Normalized.csv", sep=';')

#%% 03 - Normalize the exposure of each factor
#--------------------------------------------------------------------------------------------------------------

normalized_y = (y * volatility) / 0.20
normalized_y.to_csv(".\\Output\\03_y_Normalized.csv", sep=';')
