import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from hmmlearn.hmm import GaussianHMM
from math import sqrt
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from scipy.spatial.distance import squareform
import scipy.optimize as sco

# Selection of N = 20 diversified liquid assets from the S&P 500

tickers = [
    # Technology & Telecom
    "AAPL", "MSFT", "NVDA", "GOOGL", 
    # Finance
    "JPM", "BAC", "GS",             
    # Health
    "JNJ", "PFE", "UNH",             
    # Consumption
    "AMZN", "WMT", "PG", "KO",       
    # Energy & Industry
    "XOM", "CVX", "CAT", "GE",       
    # Real estate & Utility
    "AMT", "NEE"                     
]

# Downloading of data from 2001 to today
data = yf.download(tickers, start="2005-01-01", end="2026-06-01")['Close']

# Data cleaning
data_clean = data.dropna()

# Log returns
Returns_matrix = np.log(data / data.shift(1)).dropna()

# Correlation between the 20 assets
Correlation_matrix = Returns_matrix.corr()

#print(Correlation_matrix.shape)  #--> 20x20
'''
sns.heatmap(Correlation_matrix, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
plt.title("Empirical Correlation Matrix (20 Assets)")
plt.show()
'''

#-------------------------------------------------------------------------------------------------
# Random Matrix Theory (RMT)
#--------------------------------------------------------------------------------------------------

T = Returns_matrix.shape[0]
N = Returns_matrix.shape[1]

def filter_correlation_RMT(corr, T, N):
    eigenvalues, eigenvectors = np.linalg.eigh(corr) # eigh for real symetric positiv (hermitian), better than eig
    # Sort for decreasing eigenvalues
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Calculation of Marčenko-Pastur bound 
    Q = T/N
    lambda1 = eigenvalues[0]  # lambda1/N gives the part of variance allocated to the pure market signal
    sigma_squared = 1 - lambda1/N # residual variance 
    lambda_up = sigma_squared * (1 + sqrt(1/Q))**2
    #print(eigenvalues)
    #print(lambda_up)

    # RMT Clipping 
    eigenvalues_filt = eigenvalues.copy()
    noise_idx = eigenvalues <= lambda_up

    mean_filt = np.mean(eigenvalues[noise_idx])
    eigenvalues_filt[noise_idx] = mean_filt  # --> replace filtered eigenvalues by their mean
    #print(eigenvalues_filt)

    # New Correlation matrix
    diag_filt = np.diag(eigenvalues_filt)
    Corr_filt = eigenvectors @ diag_filt @ eigenvectors.T # --> need normalization to have 1 on its diagonal

    Diag = np.diag(Corr_filt)
    inv_sqrt_D = np.diag(1.0/np.sqrt(Diag))
    Correlation_RMT = inv_sqrt_D @ Corr_filt @ inv_sqrt_D # --> final RMT correlation matrix

    Correlation_RMT = pd.DataFrame(Correlation_RMT, index=Correlation_matrix.index, columns=Correlation_matrix.columns)
    Correlation_RMT = np.clip(Correlation_RMT, -1.0, 1.0)
    return Correlation_RMT

Correlation_RMT = filter_correlation_RMT(Correlation_matrix, T, N)

'''
sns.heatmap(Correlation_RMT, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
plt.title("RMT Correlation Matrix (20 Assets)")
plt.show()
'''

#------------------------------------------------------------------------------------
# Hierarchical Risk Parity (HRP)
#------------------------------------------------------------------------------------

def clustering_order(corr_RMT, tickers):
    # Goniometric distance matrix  --> gives the distance between each asset 
    matrix_dist_gonio = np.sqrt((1.0-corr_RMT)/2.0)

    # Final distance matrix --> gives the distance between each asset, taking into account the distance with all the others
    # small distance between 2 assets here means the 2 have almost the same distance with each of the other assets
    matrix_dist_final = pairwise_distances(matrix_dist_gonio.T, metric='euclidean')
    matrix_dist_condensed = squareform(matrix_dist_final, checks=False)

    # Clustering
    matrix_link = linkage(matrix_dist_condensed, method='average') #average link

    '''
    dendrogram(matrix_link, labels=tickers, leaf_rotation=90, leaf_font_size=10)
    plt.title("Dendrogram of the 20 assets basket")
    plt.xlabel("Assets", fontsize=2)
    plt.ylabel("Linkage distance (euclidean)")
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    plt.show()
    '''
    # Extraction of leaves order
    sorted_idx = leaves_list(matrix_link) 
    sorted_tickers = [tickers[i] for i in sorted_idx]
    return sorted_tickers

sorted_tickers = clustering_order(Correlation_RMT, tickers)

# Recursive bisection material and algo --> we used correlation, now we want to go back to covariance to see the real risks

volatilities = Returns_matrix.std() #historial volatility for each asset

Covariance_RMT = np.diag(volatilities) @ Correlation_RMT.values @ np.diag(volatilities)
Covariance_RMT = pd.DataFrame(Covariance_RMT, index=tickers, columns=tickers)

Covariance_RMT_sorted = Covariance_RMT.loc[sorted_tickers,sorted_tickers] #rearrange lines and columns
'''
sns.heatmap(Covariance_RMT_sorted, annot=False, cmap='YlGnBu', cbar=True)
plt.title("Sorted RMT Covariance Matrix (20 Assets)")
plt.show()
'''

# Function to get the global var of a cluster of assets
def cluster_var(cov,cluster_items):
    # to only get the needed cov
    cov_items = cov.loc[cluster_items, cluster_items] 
    
    # to get the weight of each item inside of the cluster
    inv_var = 1.0 / np.diag(cov_items)
    weights = inv_var / np.sum(inv_var)

    # global var of the cluster
    var = np.dot(weights, np.dot(cov_items, weights))

    return var

# Recursive bisection --> to have the final allocation weight of each asset
def recursive_bisection(cov,sort_items):
    #initialize weights
    weights = pd.Series(1.0, index = sort_items)

    #initialize clusters list
    cluster_items = [sort_items]

    while len(cluster_items)>0:
        #cuts each group in the middle, for groups of at least 2 assets
        cluster_items = [c[i:j] for c in cluster_items for i, j in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]

        #travelling through each pair of subgroup
        for i in range(0, len(cluster_items), 2):
            c_left = cluster_items[i]
            c_right = cluster_items[i+1]

            #variance for each subgroup
            variance_left = cluster_var(cov,c_left)
            variance_right = cluster_var(cov,c_right)

            #weights of each subgroup
            alpha_left = variance_left / (variance_left + variance_right)
            alpha_right = 1 - alpha_left

            #update the weights 
            weights[c_left]*=alpha_left
            weights[c_right]*=alpha_right
    return weights


final_weights = recursive_bisection(Covariance_RMT_sorted, sorted_tickers)
sorted_weights = final_weights.sort_values(ascending=False)

'''
print(sorted_weights)
print(np.sum(final_weights))
'''
# Pie chart

'''
colors = plt.cm.copper(np.linspace(0.3, 1.4, len(sorted_weights)))
plt.figure(figsize=(10, 10))
plt.pie(sorted_weights.values, labels=sorted_weights.index, autopct='%1.1f%%',startangle=140,colors=colors,pctdistance=0.85,textprops={'fontsize': 10, 'weight': 'bold'})

plt.title("Final Allocation of the HRP-RMT Portfolio (20 Assets)", fontsize=16, weight='bold', pad=20)
plt.tight_layout()
plt.show()
'''
#-----------------------------------------------------------------------------------------
# Dynamic Allocation
#-----------------------------------------------------------------------------------------

# ------------- HMM on S&P index -------------------------------

data_sp500 = yf.Ticker("^GSPC").history(start="2005-01-01", end="2026-06-01")
data_sp500 = data_sp500[['Close']].copy()

def HMM_state_prediction(history_sp500_brut, window_vol=21, window_mom=21):
    history_sp500 = history_sp500_brut.copy()
    # Log-returns 
    history_sp500['Returns'] = np.log(history_sp500['Close']/history_sp500['Close'].shift(1))

    # Features
    history_sp500['Volatility'] = history_sp500['Returns'].rolling(window=window_vol).std() 
    history_sp500['Momentum'] = history_sp500['Returns'].rolling(window=window_mom).sum()

    history_sp500 = history_sp500.dropna() # deletes NaN values

    if len(history_sp500) < 10:
        return 0

    X_brut = history_sp500[['Volatility','Momentum']]   #Features before standardization
    scaler = StandardScaler()
    X_stand = scaler.fit_transform(X_brut) #standardized features : mean 0 and std 1 

    # model training
    hmm = GaussianHMM(n_components=2,covariance_type="full", n_iter=100, random_state=42)
    hmm.fit(X_stand)

    states = hmm.predict(X_stand)
    current_state = states[-1]

    #safety check in case state 0 as greater volatility than state 1
    idx_0 = (states == 0)
    idx_1 = (states == 1)
    if X_brut['Volatility'].values[idx_0].mean() > X_brut['Volatility'].values[idx_1].mean():
        if current_state == 0:
            current_state = 1
        else:
            current_state = 0

    return current_state



# If crisis state, apply penalty to unstable tickers by multiplying the variance by kappa
def apply_crisis_penalty(cov_sorted, tickers_unstable, kappa = 3.0):
    cov_penalized = cov_sorted.copy()
    for t in tickers_unstable:
        cov_penalized.loc[t,t] *= kappa
    return cov_penalized


realloc_step = 21 #rebalance the portfolio every month 
initial_window = 5 * 252 #5 years minimum of training before starting calculations

idx_realloc = range(initial_window, len(Returns_matrix) - realloc_step, realloc_step) #idx of reallocation

# to stock historical results
historical_weights = []
returns_HMM_HRP = []
historical_dates = []
historical_states = []

Returns_matrix.index = Returns_matrix.index.tz_localize(None)
data_sp500.index = data_sp500.index.tz_localize(None)

for idx in idx_realloc:
    t = Returns_matrix.index[idx]
    t_next = Returns_matrix.index[idx + realloc_step]
    historical_dates.append(t)

    #extraction of historical data
    historical_returns = Returns_matrix.loc[:t]
    T_window, N_assets = historical_returns.shape

    history_sp500_brut = data_sp500.loc[:t]

    #extraction of macro state with HMM
    current_state = HMM_state_prediction(history_sp500_brut)
    historical_states.append(current_state)

    #execution of RMT & clustering
    corr_empirical = historical_returns.corr()
    corr_RMT = filter_correlation_RMT(corr_empirical, T_window, N_assets)
    sorted_tickers = clustering_order(corr_RMT, list(corr_empirical.columns))

    # RMT covariance and tree order
    vol = historical_returns.std()
    cov_RMT = pd.DataFrame(np.diag(vol) @ corr_RMT.values @ np.diag(vol), index=vol.index, columns=vol.index)
    cov_RMT_sorted = cov_RMT.loc[sorted_tickers, sorted_tickers]

    # Dynamical Allocation
    if current_state == 1:    #crisis state
        middle = len(sorted_tickers) // 2
        cluster_left, cluster_right = sorted_tickers[:middle], sorted_tickers[middle:]

        #risk on each side
        variance_left = cluster_var(cov_RMT_sorted,cluster_left)
        variance_right = cluster_var(cov_RMT_sorted,cluster_right)

        #apply penalty on most unstable cluster
        if variance_left > variance_right:
            cov_end = apply_crisis_penalty(cov_RMT_sorted, cluster_left, kappa = 3.0)
        else:
            cov_end = apply_crisis_penalty(cov_RMT_sorted, cluster_right, kappa = 3.0)
    else:
        cov_end = cov_RMT_sorted #calm state

    #calculate the optimal weights for the incoming months
    weights_t = recursive_bisection(cov_end, sorted_tickers)
    historical_weights.append(weights_t)

    futur_returns = Returns_matrix.loc[t:t_next]
    
    # delete last day to avoid counting it a second time the next month
    if len(futur_returns) > 1:
        futur_returns = futur_returns.iloc[:-1]
        
    pnl_month = futur_returns.dot(weights_t)
    returns_HMM_HRP.append(pnl_month)


# ==============================================================================
# CONSISTENCY OF THE BACKTEST
# ==============================================================================
print("\n" + "="*50)
print("SUMMARY BACKTEST HMM-HRP")
print("="*50)

# current performance
pnl_final = pd.concat(returns_HMM_HRP)
pnl_final = pnl_final[~pnl_final.index.duplicated(keep='first')] #duplicate prevention

print(f"Rebalance dates (simulated months) : {len(historical_dates)}")
print(f"Trading days (Out-of-Sample)      : {len(pnl_final)}")

# macro model check
states_array = np.array(historical_states)
nb_calm = np.sum(states_array == 0)
nb_crisis = np.sum(states_array == 1)
percentage_crisis = (nb_crisis / len(states_array)) * 100 if len(states_array) > 0 else 0

print(f"\n--- Distribution of Macro States ---")
print(f"Calm Months (0) : {nb_calm}")
print(f"Crisis Months (1) : {nb_crisis} ({percentage_crisis:.1f}% of the time)")

# validity of the portfolio (HRP)
last_weights = historical_weights[-1]
sum_weights = last_weights.sum()

print(f"\n--- Validity of last allocation ---")
print(f"Total allocated sum (must be ~1.0) : {sum_weights:.4f}")
print("Top 3 of the biggest positions at the end of the backtest :")
print(last_weights.sort_values(ascending=False).head(3).to_string())

# quick performance look
perf_cumulated = pnl_final.sum() * 100
print(f"\nQuick cumulated return : {perf_cumulated:.2f}%")
print("="*50)


# ==============================================================================
# BENCHMARKS and KPIs Functions
# ==============================================================================

def markowitz_max_sharpe(returns, cov_matrix):
    #Markowitz classic portfolio (Max Sharpe) with long constraints only (w >= 0)
    num_assets = len(cov_matrix)
    mean_returns = returns.mean() * 252  # annualized returns
    cov_matrix_ann = cov_matrix * 252    # annualized cov

    def negative_sharpe(weights, mean_ret, cov):
        p_ret = np.sum(mean_ret * weights)
        p_vol = np.sqrt(weights.T @ cov @ weights)
        return - (p_ret / p_vol)

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0})
    bounds = tuple((0.0, 1.0) for _ in range(num_assets))
    initial_guess = num_assets * [1. / num_assets]

    result = sco.minimize(negative_sharpe, initial_guess, args=(mean_returns.values, cov_matrix_ann.values),
                          method='SLSQP', bounds=bounds, constraints=constraints)
    return pd.Series(result.x, index=cov_matrix.index)

def calc_kpis(returns_series, weights_list=None):
    #Perf, Sharpe, Max Drawdown & Turnover
    #Sharpe Ratio (annualized, risk free rate = 0)
    sharpe = np.sqrt(252) * returns_series.mean() / returns_series.std()
    
    # Maximum Drawdown
    cum_ret = (1 + returns_series).cumprod()
    mdd = ((cum_ret - cum_ret.cummax()) / cum_ret.cummax()).min()
    
    # Turnover
    turnover_annuel = 0.0
    if weights_list is not None:
        turnover_total = sum(np.abs(weights_list[i] - weights_list[i-1]).sum() for i in range(1, len(weights_list)))
        turnover_annuel = turnover_total / (len(weights_list) / 12.0) # Approx. 12 reballoc per year
        
    perf_cum = (cum_ret.iloc[-1] - 1.0) * 100
    
    return perf_cum, sharpe, mdd * 100, turnover_annuel * 100

# ==============================================================================
# WEIGHTS and RETURNS for BENCHMARKS
# ==============================================================================

returns_hrp_pur = []
weights_hrp_pur = []

returns_markowitz = []
weights_markowitz = []

for idx in idx_realloc:
    t = Returns_matrix.index[idx]
    t_next = Returns_matrix.index[idx + realloc_step]
    
    historical_returns = Returns_matrix.loc[:t]
    
    # empirical covariance matrix (Markowitz)
    cov_emp = historical_returns.cov()
    corr_emp = historical_returns.corr()
    
    # HRP porfolio (without RMT & HMM)
    sorted_tickers_pur = clustering_order(corr_emp, list(corr_emp.columns))
    cov_emp_sorted = cov_emp.loc[sorted_tickers_pur, sorted_tickers_pur]
    w_hrp_pur = recursive_bisection(cov_emp_sorted, sorted_tickers_pur)
    weights_hrp_pur.append(w_hrp_pur)
    
    # Markowitz portfolio (Mean-Variance)
    w_mark = markowitz_max_sharpe(historical_returns, cov_emp)
    weights_markowitz.append(w_mark)
    
    # Out-of-Sample evaluation
    rendements_futurs = Returns_matrix.loc[t:t_next]
    if len(rendements_futurs) > 1:
        rendements_futurs = rendements_futurs.iloc[:-1]
        
    returns_hrp_pur.append(rendements_futurs.dot(w_hrp_pur))
    returns_markowitz.append(rendements_futurs.dot(w_mark))

# assemnble series
pnl_hrp_pur = pd.concat(returns_hrp_pur)
pnl_hrp_pur = pnl_hrp_pur[~pnl_hrp_pur.index.duplicated(keep='first')]

pnl_markowitz = pd.concat(returns_markowitz)
pnl_markowitz = pnl_markowitz[~pnl_markowitz.index.duplicated(keep='first')]

# Market Benchmark : Buy & Hold S&P 500 on same period OOS
sp500_oos = data_sp500.loc[pnl_final.index]
sp500_returns = sp500_oos['Close'].pct_change().fillna(0)

# ==============================================================================
# RESULTS AND GRAPHS
# ==============================================================================

# KPIs for each strategy
kpi_hmm_hrp = calc_kpis(pnl_final, historical_weights)
kpi_hrp_pur = calc_kpis(pnl_hrp_pur, weights_hrp_pur)
kpi_markowitz = calc_kpis(pnl_markowitz, weights_markowitz)
kpi_sp500 = calc_kpis(sp500_returns, None)

print("\n" + "="*70)
print(f"{'Strategy':<25} | {'Cumulative Perf.':<10} | {'Sharpe Ratio':<7} | {'Max Drawdown':<12} | {'Turnover / year'}")
print("-" * 70)
print(f"{'1. HMM-HRP (Proposed Model)':<25} | {kpi_hmm_hrp[0]:>9.1f}% | {kpi_hmm_hrp[1]:>7.2f} | {kpi_hmm_hrp[2]:>11.1f}% | {kpi_hmm_hrp[3]:>9.1f}%")
print(f"{'2. HRP Pure (Empirical base)':<25} | {kpi_hrp_pur[0]:>9.1f}% | {kpi_hrp_pur[1]:>7.2f} | {kpi_hrp_pur[2]:>11.1f}% | {kpi_hrp_pur[3]:>9.1f}%")
print(f"{'3. Markowitz (Mean-Variance)':<25} | {kpi_markowitz[0]:>9.1f}% | {kpi_markowitz[1]:>7.2f} | {kpi_markowitz[2]:>11.1f}% | {kpi_markowitz[3]:>9.1f}%")
print(f"{'4. S&P 500 (Buy & Hold)':<25} | {kpi_sp500[0]:>9.1f}% | {kpi_sp500[1]:>7.2f} | {kpi_sp500[2]:>11.1f}% | {'N/A'}")
print("="*70)

# final graph
plt.figure(figsize=(14, 7), facecolor='white')
plt.plot((1 + pnl_final).cumprod(), label="HMM-HRP (Proposed Model)", linewidth=2.5, color='#c0392b') 
plt.plot((1 + pnl_hrp_pur).cumprod(), label="HRP Pure (Empirical base)", linewidth=1.5, color='#d35400') 
plt.plot((1 + pnl_markowitz).cumprod(), label="Markowitz", linewidth=1.5, color='#2980b9', alpha=0.8) 
plt.plot((1 + sp500_returns).cumprod(), label="S&P 500 (Buy & Hold)", linewidth=1.5, color='#7f8c8d', linestyle='--') 

plt.title("Cumulative Performance OOS (2010 - 2026) : Interest of HMM-HRP model", fontsize=15, weight='bold', pad=20)
plt.ylabel("Portfolio Value (Base 1)", fontsize=12, weight='bold')
plt.grid(True, alpha=0.3, linestyle='--')
plt.legend(loc="upper left", fontsize=11, frameon=True, shadow=True)
plt.tight_layout()
plt.show()
