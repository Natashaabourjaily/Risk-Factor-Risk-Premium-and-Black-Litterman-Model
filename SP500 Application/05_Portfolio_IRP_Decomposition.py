
"""
Calculate the portfolio's implied risk premia decomposition: contribution of each factor to the portfolio's implied risk premium' 
(Pi Tilde(x)) into factors' riskpremia and idiosyncratic risk)

Code for Table S2, Figure S1 of the application
"""

import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.dates as mdates
from matplotlib import ticker

#%% 00 - Data
#--------------------------------------------------------------------------------------------------------------

psi_tilde = pd.read_csv(".\\Output\\02_Psi_tilde.csv", header=0, index_col=0, sep=';')
y = pd.read_csv(".\\Output\\02_y.csv", header=0, index_col=0, sep=';')
pi_tilde_x = pd.read_csv(".\\Output\\02_Pi_tilde_portfolio.csv", header=0, index_col=0, sep=';')
psi_tilde_x = pd.read_csv(".\\Output\\02_Psi_tilde_portfolio.csv", header=0, index_col=0, sep=';')
upsilon_breve_x = pd.read_csv(".\\Output\\02_Upsilon_breve_portfolio.csv", header=0, index_col=0, sep=';')

psi_tilde_x.astype(float)

all_factors = psi_tilde.columns.to_list()

date_list = psi_tilde.index.unique().to_list()
dates = pd.to_datetime(psi_tilde.index)

#%% 01 - Calculate contibutions
#--------------------------------------------------------------------------------------------------------------

columns_names = ['Pi tilde (x)', 'Psi tilde (x)', 'Upsilon breve (x)'] + all_factors

contributions = pd.DataFrame(index=date_list, columns = columns_names)

contributions.loc[:, 'Pi tilde (x)'] = pi_tilde_x
contributions.loc[:, 'Psi tilde (x)'] = psi_tilde_x['Psi tilde (x)']
contributions.loc[:, 'Upsilon breve (x)'] = upsilon_breve_x['Upsilon breve (x)']

for fact in all_factors:
    contributions[fact] = y[fact] * psi_tilde[fact]

contributions['Style Factors'] = np.sum(contributions[['SMB', 'HML', 'Mom']], axis=1)


#%% 01 - Extract contributions for specific dates: Table S2 in the application
#--------------------------------------------------------------------------------------------------------------

specific_dates = ['2000-02', '2001-07', '2001-09', '2003-08', '2007-03', 
                 '2008-10', '2010-06', '2017-03', '2020-04', '2024-05']

contributions_specific_dates = (contributions.loc[specific_dates, :]*10000).round(0)

#%% 02 - Plot the implied risk premium of the S&P500 and its decomposition into factors and idiosincratic risk: Figure S1 of the application
#--------------------------------------------------------------------------------------------------------------

contrib = contributions.copy()

contrib.index = pd.to_datetime(contrib.index)

plt.style.use('default')

fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(2, 4, wspace=0.25, hspace=0.35)

ax1 = fig.add_subplot(gs[0, 1:3])
ax2 = fig.add_subplot(gs[1, 0:2])
ax3 = fig.add_subplot(gs[1, 2:4])

# Convert series
pi_pct = pd.to_numeric(contrib['Pi tilde (x)'] * 100)
psi_pct = pd.to_numeric(contrib['Psi tilde (x)'] * 100)
upsilon_bps = pd.to_numeric(contrib['Upsilon breve (x)'] * 10000)

# Pi tilde (x) — top center, in %
ax1.plot(dates, pi_pct, color='tab:blue')
ax1.fill_between(dates, 0, pi_pct, color='tab:blue', alpha=0.2)
ax1.axhline(0, color='black', linestyle=':', linewidth=1)
ax1.set_title(r'$\tilde{\pi}(x)$', fontsize=13)
ax1.set_ylabel('Percent', fontsize=11)

# Psi tilde (x) — bottom left, in %
ax2.plot(dates, psi_pct, color='tab:red')
ax2.fill_between(dates, 0, psi_pct, color='tab:red', alpha=0.2)
ax2.axhline(0, color='black', linestyle=':', linewidth=1)
ax2.set_title(r'$\tilde{\psi}(x)$', fontsize=13)
ax2.set_ylabel('Percent', fontsize=11)

# Upsilon breve (x) — bottom right, in bps
ax3.plot(dates, upsilon_bps, color='tab:pink')
ax3.fill_between(dates, 0, upsilon_bps, color='tab:pink', alpha=0.2)
ax3.axhline(0, color='black', linestyle=':', linewidth=1)
ax3.set_title(r'$\breve{\upsilon}(x)$', fontsize=13)
ax3.set_ylabel('bps', fontsize=11)

# Date formatting
locator = mdates.AutoDateLocator(minticks=2, maxticks=6)
formatter = mdates.ConciseDateFormatter(locator)

for ax in [ax1, ax2, ax3]:
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

# Optional: give x-label only to the bottom plots
ax2.set_xlabel('Date', fontsize=12)
ax3.set_xlabel('Date', fontsize=12)

fig.tight_layout()
plt.show()

plt.savefig(".\\Output\\05_POrtfolio_implied_risk_premia.png", bbox_inches='tight', format='png')

#%% 02 - Plot the contribution of the 4 factors: Figure S2 of the application
#--------------------------------------------------------------------------------------------------------------

colors = ["blue", "red", "green", "pink"]

plt.style.use('default')

plt.rcParams["figure.figsize"] = [12, 10]

fig, axes = plt.subplots(2, 2, sharex=True, sharey=False)
axes = axes.flatten()

for ax, factor, col in zip(axes, all_factors, colors):
    
    contrib_factor = contrib[factor] * 10000    # Convert to basis points

    ax.plot(dates, contrib_factor, linestyle='-', color=col)     # Line

    ax.fill_between(dates, 0, contrib_factor, color=col, alpha=0.2)     # Fill under the line

    ax.axhline(0, color='black', linestyle=':', linewidth=1)     # Dotted zero line

    # Title and labels
    ax.set_title(factor, fontsize=13)
    ax.set_ylabel('Implied Risk Premia (bps)', fontsize=11)

# Date formatting on bottom row only
locator = mdates.AutoDateLocator(minticks=2, maxticks=5)
formatter = mdates.ConciseDateFormatter(locator)

for ax in axes[2:]:
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.set_xlabel('Date', fontsize=12)

fig.tight_layout()
plt.savefig(".\\Output\\05_Factor_Contribution.png", bbox_inches='tight', format='png')

    
    