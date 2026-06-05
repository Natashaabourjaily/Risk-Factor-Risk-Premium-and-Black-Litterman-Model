
"""Comparing the normalized results of SP500:
    Figures S3, S4, and S5 of the application
    """

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# %% 00 - Data
# --------------------------------------------------------------------------------------------------------------

psi_tilde = pd.read_csv(".\\Output\\03_Psi_tilde_Normalized.csv", header=0, index_col=0, sep=';')
y = pd.read_csv(".\\Output\\03_y_Normalized.csv", header=0, index_col=0, sep=';')
decomposition_var = pd.read_csv(".\\Output\\03_Factor_Decomposition_Var_Normalized.csv", header=0, index_col=0, sep=';')
decomposition_covar = pd.read_csv(".\\Output\\03_Factor_Decomposition_Covar_Normalized.csv", header=0, index_col=0, sep=';')

factors_volatility = pd.read_csv(".\\Output\\02_Factor_volatility.csv", header=0, index_col=0, sep=';')

factors = list(psi_tilde.columns)

dates = pd.to_datetime(psi_tilde.index)

colors = ["blue", "red", "green", "pink"]

# %% 01 - Plot the normalized risk premium for each factor: Figure S3 in the application
# --------------------------------------------------------------------------------------------------------------

plt.style.use('default')

plt.rcParams["figure.figsize"] = [12, 10]

fig, axes = plt.subplots(2, 2, sharex=True, sharey=False)
axes = axes.flatten()

for ax, factor, col in zip(axes, factors, colors):
    
    psi_tilde_bps = psi_tilde[factor] * 10000    # Convert to basis points

    ax.plot(dates, psi_tilde_bps, linestyle='-', color=col)     # Line

    ax.fill_between(dates, 0, psi_tilde_bps, color=col, alpha=0.2)     # Fill under the line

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
plt.savefig(".\\Output\\04_psi_tilde_bps.png", bbox_inches='tight', format='png')


# %% 02 - Plot the normalized exposure for each factor: Figure S4 in the application
# --------------------------------------------------------------------------------------------------------------

plt.style.use('default')

plt.rcParams["figure.figsize"] = [12, 10]

fig, axes = plt.subplots(2, 2, sharex=True, sharey=False)
axes = axes.flatten()

for ax, factor, col in zip(axes, factors, colors):
    y_percentage = y[factor]*100   # Convert to percentage
    ax.plot(dates, y[factor], linestyle='-', color=col)     # Line

    ax.fill_between(dates, 0, y[factor], color=col, alpha=0.2)     # Fill under the line

    ax.axhline(0, color='black', linestyle=':', linewidth=1)     # Dotted zero line

    # Title and labels
    ax.set_title(factor, fontsize=13)
    ax.set_ylabel('Exposure (%)', fontsize=11)

# Date formatting on bottom row only
locator = mdates.AutoDateLocator(minticks=2, maxticks=5)
formatter = mdates.ConciseDateFormatter(locator)

for ax in axes[2:]:
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.set_xlabel('Date', fontsize=12)

fig.tight_layout()
plt.savefig(".\\Output\\04_y_percentage.png", bbox_inches='tight', format='png')


# %% 03 - For each factor: plot the decomposition VCV: Figure S5 in the application
# --------------------------------------------------------------------------------------------------------------
plt.style.use('default')

plt.rcParams["figure.figsize"] = [12, 10]

fig, axes = plt.subplots(2, 2, sharex=True, sharey=False)
axes = axes.flatten()

for ax, factor in zip(axes, factors):
    var = decomposition_var[factor] * 10000
    covar = decomposition_covar[factor] * 10000
    
    ax.plot(dates, var, linestyle='-', color='blue')     # Line
    ax.fill_between(dates, 0, var, color='blue', alpha=0.2)     # Fill under the line

    ax.plot(dates, covar, linestyle='-', color='red')     # Line
    ax.fill_between(dates, 0, covar, color='red', alpha=0.2)     # Fill under the line
    
    ax.axhline(0, color='black', linestyle=':', linewidth=1)     # Dotted zero line

    # Title and labels
    ax.set_title(factor, fontsize=13)
    ax.set_ylabel('Exposure (%)', fontsize=11)

# Date formatting on bottom row only
locator = mdates.AutoDateLocator(minticks=2, maxticks=5)
formatter = mdates.ConciseDateFormatter(locator)

for ax in axes[2:]:
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.set_xlabel('Date', fontsize=12)

fig.tight_layout()
plt.savefig(".\\Output\\04_psi_tilde_decomposition_bps.png", bbox_inches='tight', format='png')
