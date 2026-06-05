
"""
S&P 500: data preparation of the index constituents
"""

'''
Some information:
    Rolling window used = 3Years (36 observations) with a minimum of 12 observations 
'''

import pandas as pd
import numpy as np
from statsmodels.regression.rolling import RollingOLS

#%% 00 - Prepare asset weights and return data with corresponding dates and assets
#------------------------------------------------------------------------------------------------------------

weights = pd.read_excel('.\\path', header = None, index_col=0, sheet_name='Weight') # File containing the asset weights of the S&P500 stocks over the years
monthly_ret = pd.read_excel('.\\path', header = 0, index_col=0, sheet_name='Return') # File containing the asset monthly returns of the S&P500 stocks over the years

weights.rename(index={"Name": "Asset_Name"}, inplace = True)

dates = weights.index[3:].to_list() # Extract dates

assets_ID = weights.iloc[0:3, :].T # Extract asset IDs

# Group all the data in one dataframe
data = pd.DataFrame(columns = ['Date', 'Sedol', 'Isin', 'Asset_Name', 'Weight'])

for i, date in enumerate(dates):
    data_t = weights.iloc[0:3, :].T
    data_t['Weight'] = weights.iloc[i+3, :].astype(float)/100
    data_t = data_t[data_t['Weight'] != 0]
    data_t.insert(0, 'Date', date)
    
    data = pd.concat([data, data_t], axis=0)

data['Date'] = pd.to_datetime(data['Date'], format = "%Y-%m-%d")
data['Date'] = pd.Series(data['Date']).dt.strftime('%Y-%m')
data.set_index(['Date', 'Sedol'], drop=True, inplace=True)
data = data.loc['1999-01':'2024-05', :]

monthly_ret = monthly_ret.iloc[2:,:].astype(float)/100 # Convert them from percentage to decimal
monthly_ret.index = pd.Series(monthly_ret.index).dt.strftime('%Y-%m') # Adjust the date to monthly dates

#%% 01 - Prepare factors returns and risk-free rate
#------------------------------------------------------------------------------------------------------------

# The csv file containing the 3 factors: Market excess return, SMB,HML + the risk-free rate
F3 = pd.read_csv('.\\path', header=0, index_col=0, sep =',')
# The csv file containing the momentum factor
F4 = pd.read_csv('.\\path', header=0, index_col=0, sep =',')

# Group the 4 factor returns in one dataframe and convert them from percentage to decimal
factors_ret = pd.concat([F3.iloc[:, 0:3], F4], axis=1)/100
factors_ret = factors_ret.loc['199601':, :] # Keep the needed dates
factors_ret.index = pd.to_datetime(factors_ret.index, format = "%Y%m")
factors_ret.index = pd.Series(factors_ret.index).dt.strftime('%Y-%m') # Datetime index in a monthly format
factors_ret.rename(columns={"Mom   ": "Mom"}, inplace = True)

# Extract the risk-free rate, convert it from percentage to decimal, and adjust the index
rf = F3.loc['199601':,'RF']/100
rf.index = pd.to_datetime(rf.index, format = "%Y%m")
rf.index = pd.Series(rf.index).dt.strftime('%Y-%m')

#%% 02 - Compute factors covariance
#------------------------------------------------------------------------------------------------------------

Omega = factors_ret.rolling(36, axis=0).cov() # 36-month rolling window covariance matrices
Omega = Omega.loc['1999-01':, :]*12  # Annualize the covariance

Omega.to_csv(".\\Output\\01_Omega.csv", sep=';')

#%% 03 - Assets return time series and computation of Betas using linear regression
#------------------------------------------------------------------------------------------------------------

monthly_ret = monthly_ret.loc[rf.index, :] # Align dates

# Prepare the columns of the dataframe
data['Residual Vol'] = np.nan
data[factors_ret.columns] = np.nan

excess_ret = monthly_ret.subtract(rf, axis=0) # Compute excess returns

# Linear rolling regression

iteration=0

for asset in excess_ret.columns:
    
    # Check if the asset was in the SP500 after 1999/01
    if asset not in data.index.get_level_values(1).unique():
        continue
    
    # Asset's excess return
    excess_ret_asset = excess_ret[asset]
    
    # Define and Fit the model: 36-month rolling window regression with 12 minimum obervations
    mod = RollingOLS(excess_ret_asset, factors_ret, window=36, min_nobs=12)
    rres = mod.fit()
    
    # Extract exposures (beta coefficients)
    result_asset = rres.params
    
    # Fill the data dataframe with the beta coefficients of the asset over the analysis period
    result_asset.insert(0, 'Sedol', asset)
    dates = result_asset.index
    result_asset.set_index([dates, 'Sedol'], drop=True, inplace=True)
    date_list=[]
    for d in dates[36:]:
        if (d,asset) in data.index:
            date_list.append(d)
    data.loc[(date_list, asset), ['Mkt-RF', 'SMB', 'HML', 'Mom']] =  result_asset.loc[(date_list, asset), :] # Fill the 'data' dataframe
    
    # Compute the residual volatility (annualized)
    for date in date_list:
        idx = dates.get_loc(date)
        y_hat = np.dot(factors_ret[idx-35:idx+1], result_asset.loc[date].T)
        y = excess_ret_asset[idx-35:idx+1]
        residual = y - y_hat.reshape(-1)
        data.loc[(date, asset), ['Residual Vol']] =  np.std(residual)*np.sqrt(12) # Annualize the volatility
        
    print('iteration #', iteration)
    iteration+=1
    
data.to_csv(".\\Output\\01_AllData.csv", sep=';')

# In the risk premia calculation code (02), we will remove the nan rows and re-normalize the weights values 

