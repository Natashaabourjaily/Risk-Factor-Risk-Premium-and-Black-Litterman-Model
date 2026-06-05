
"""
Risk premia Calculation of 4 Carhart factors in the SP500
Factors: Mkt-rf (excess market return), SMB, HML, Momentum

Covariance matrix (Omega) used is the result of 01_Data_processing
It is annualized and calculated using a 3Y rolling window

Beta was found with a linear regression in the 01_Data_processing code

assets having a beta with a nan value will be removed from the calculation and the remaining weights will be re-normalized to have a sum of 1
"""

import pandas as pd
import numpy as np
from Compute_risk_premium_factor import Compute_risk_premium_factor
from Compute_factor_risk_premia_decomposition import compute_factor_risk_premia_decomposition

#%% 00 - Data
#--------------------------------------------------------------------------------------------------------------

all_data = pd.read_csv(".\\Output\\01_AllData.csv", header=0, index_col=0, sep=';') # Data containing assets, weights, Beta coefficients, and residual volatilities
all_Omega = pd.read_csv(".\\Output\\01_Omega.csv", header=0, index_col=0, sep=';') # VCV data

all_Omega.index = pd.to_datetime(all_Omega.index, format = "%Y-%m") # Convert the date to a DateTime index

date_list = all_data.index.unique().to_list()
data_factors = all_data.columns[5:] # List of factors

#%% 01 - Calculations
#--------------------------------------------------------------------------------------------------------------

SR_x = np.array([[0.30]]) # Sharpe ratio of the portfolio

# Dataframes for psi tilde, psi tilde (x), exposure, pi tilde (x), volatility
psi_tilde = pd.DataFrame(columns=data_factors, index=date_list) # Factor implied risk premia
psi_tilde_x = pd.DataFrame(columns=['Psi tilde (x)'], index=date_list) # Factor's contribution to the implied risk premia of the portfolio
upsilon_breve_x = pd.DataFrame(columns=['Upsilon breve (x)'], index=date_list) # Idiosyncratic risk at the portfolio level
y = pd.DataFrame(columns=data_factors, index=date_list) # Factor exposure
pi_tilde_x = pd.DataFrame(columns=['Pi tilde (x)'], index=date_list) # Asset implied risk premia at the portfolio level
factor_volatility = pd.DataFrame(columns=data_factors, index=date_list) # Volatility of factors
psi_tilde_var = pd.DataFrame(columns=data_factors, index=date_list) # Variance component of the factor risk premia
psi_tilde_covar = pd.DataFrame(columns=data_factors, index=date_list) # Covariance component of the factor risk premia

stock_count = pd.Series(index = date_list) # Number of stocks in the portfolio

# Calculation of the above variables for each date

for date in date_list:
    
    # Prepare the data at the given date
    data = all_data[all_data.index == date]
    
    data = data[~data.isna().any(axis=1)] # Remove nan values
    data['Weight'] = data['Weight']/data['Weight'].sum() # Normalize the weights so that their sum = 1
    
    nb_stocks = len(data) # Number of assets in the portfolio
    stock_count[date] = nb_stocks
    
    B = data.loc[:, 'Mkt-RF':'Mom'] # Beta coefficients for the given date

    x = np.array(data.loc[:, 'Weight']).reshape(len(data), 1) # Weights at the given date
    sigma_tilde = data.loc[:, 'Residual Vol'] # Residual volatility
    D = np.diag(sigma_tilde**2) # Diagonal matrix D

    Omega = (all_Omega[all_Omega.index == date]) # VCV matrix at the given date
    Omega.set_index(['Unnamed: 1'], inplace=True)


    # Calculations:
    res = Compute_risk_premium_factor(x, B, Omega, D, SR_x) # Function to calculate the factor implied risk premia
    res_VCV = compute_factor_risk_premia_decomposition(x, B, Omega, D, SR_x) # Function to calculate the decomposition of the factor risk premia between a variance and a covariance component
    fact_vol = np.sqrt(np.diag(Omega))  # Factor volatility 
    
    
    # Fill the dataframes with the results
    psi_tilde.loc[date] = res['psi_tilde'].reshape(len(data_factors,))
    psi_tilde_x.loc[date] =  res['psi tilde (x)']
    upsilon_breve_x.loc[date] =  res['upsilon breve (x)']
    y.loc[date] = res['y'].reshape(len(data_factors,))
    pi_tilde_x.loc[date] =  res['pi tilde (x)']
    factor_volatility.loc[date] = fact_vol
    psi_tilde_var.loc[date] = res_VCV[1].reshape(len(data_factors,))
    psi_tilde_covar.loc[date] = res_VCV[2].reshape(len(data_factors,))


psi_tilde.to_csv(".\\Output\\02_Psi_tilde.csv", sep=';')
y.to_csv(".\\Output\\02_y.csv", sep=';')

factor_volatility.to_csv(".\\Output\\02_Factor_volatility.csv", sep=';')

psi_tilde_var.to_csv(".\\Output\\02_Factor_Decomposition_Var.csv", sep=';')
psi_tilde_covar.to_csv(".\\Output\\02_Factor_Decomposition_Covar.csv", sep=';')

pi_tilde_x.to_csv(".\\Output\\02_Pi_tilde_portfolio.csv", sep=';')
psi_tilde_x.to_csv(".\\Output\\02_Psi_tilde_portfolio.csv", sep=';')
upsilon_breve_x.to_csv(".\\Output\\02_Upsilon_breve_portfolio.csv", sep=';')
