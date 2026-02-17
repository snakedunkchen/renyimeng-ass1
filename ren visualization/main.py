"""
SDSC 6016 - Assignment 1: Time Series Analysis
Predictive Analytics and Financial Applications
Tomato Big (Nepali) Price - Kalimati Vegetable Market Dataset
"""

import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats
from scipy.signal import periodogram
from sklearn.metrics import r2_score, mean_squared_error
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss
import warnings
warnings.filterwarnings('ignore')

# Plot settings
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    plt.style.use('ggplot')
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. DATA LOADING ====================
_csv_paths = ['kalimati_tarkari_dataset.csv', 'archive/kalimati_tarkari_dataset.csv']
df = None
for _p in _csv_paths:
    if os.path.exists(_p):
        df = pd.read_csv(_p)
        break
if df is None:
    raise FileNotFoundError("Place kalimati_tarkari_dataset.csv in project root or archive/")

tomato_df = df[df['Commodity'] == 'Tomato Big(Nepali)'].copy()
tomato_df['Date'] = pd.to_datetime(tomato_df['Date'])
tomato_df.set_index('Date', inplace=True)
tomato_df.sort_index(inplace=True)
tomato_price = tomato_df['Average'].dropna()

print("=" * 60)
print("SDSC 6016 Assignment 1 - Tomato Big (Nepali) Price Analysis")
print("=" * 60)
print("\nData Shape:", df.shape)
print("Date Range:", tomato_price.index.min(), "to", tomato_price.index.max())
print("Sample Size:", len(tomato_price))

# ==================== 2. EXPLORATORY DATA ANALYSIS ====================
print("\n" + "=" * 60)
print("2. EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

desc = tomato_price.describe()
print("\nDescriptive Statistics (NPR/Kg):")
print(desc)

# 2.1 Main EDA figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Exploratory Data Analysis - Tomato Big (Nepali) Price', fontsize=14, fontweight='bold')

axes[0,0].plot(tomato_price.index, tomato_price.values, color='#FF6B6B', linewidth=2, markersize=3)
axes[0,0].set_title('Time Series Plot')
axes[0,0].set_xlabel('Date')
axes[0,0].set_ylabel('Price (NPR/Kg)')
axes[0,0].grid(True, alpha=0.3)
axes[0,0].tick_params(axis='x', rotation=45)

axes[0,1].hist(tomato_price.values, bins=20, color='#4ECDC4', alpha=0.7, edgecolor='black')
axes[0,1].axvline(tomato_price.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {tomato_price.mean():.2f}')
axes[0,1].set_title('Histogram')
axes[0,1].set_xlabel('Price')
axes[0,1].set_ylabel('Frequency')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

axes[1,0].boxplot(tomato_price.values, patch_artist=True, boxprops=dict(facecolor='#FFE66D', alpha=0.7))
axes[1,0].set_title('Box Plot')
axes[1,0].set_ylabel('Price (NPR/Kg)')
axes[1,0].grid(True, alpha=0.3)

rolling7 = tomato_price.rolling(7).mean()
axes[1,1].plot(tomato_price.index, tomato_price.values, color='#FF6B6B', alpha=0.6, label='Raw')
axes[1,1].plot(rolling7.index, rolling7.values, color='#2A9D8F', linewidth=2, label='7-day Rolling Mean')
axes[1,1].set_title('Rolling Mean (7-day)')
axes[1,1].set_xlabel('Date')
axes[1,1].set_ylabel('Price')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3)
axes[1,1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('01_eda_main.png', dpi=300, bbox_inches='tight')
plt.close()

# 2.2 ACF and PACF
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
plot_acf(tomato_price, lags=50, ax=axes[0], color='#FF6B6B')
axes[0].set_title('Autocorrelation Function (ACF)')
plot_pacf(tomato_price, lags=50, ax=axes[1], color='#2A9D8F')
axes[1].set_title('Partial Autocorrelation Function (PACF)')
plt.tight_layout()
plt.savefig('02_acf_pacf.png', dpi=300, bbox_inches='tight')
plt.close()

# 2.3 Stationarity tests
adf_result = adfuller(tomato_price.dropna())
kpss_result = kpss(tomato_price.dropna(), regression='c')
print("\n--- Stationarity Tests ---")
print(f"ADF Test: stat={adf_result[0]:.4f}, p-value={adf_result[1]:.6f}")
print("  -> Reject H0 (unit root) if p < 0.05: series is stationary")
print(f"KPSS Test: stat={kpss_result[0]:.4f}, p-value={kpss_result[1]:.4f}")
print("  -> Reject H0 (stationary) if p < 0.05: series is non-stationary")

# 2.4 Periodogram
freqs, powers = periodogram(tomato_price.dropna(), detrend='linear')
plt.figure(figsize=(10, 5))
plt.semilogy(freqs, powers, color='#FF6B6B', linewidth=2)
plt.title('Periodogram (Spectral Density) - Weekly Seasonality Detection')
plt.xlabel('Frequency')
plt.ylabel('Power (log scale)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('03_periodogram.png', dpi=300, bbox_inches='tight')
plt.close()

# ==================== 3. DETERMINISTIC TREND MODELS ====================
print("\n" + "=" * 60)
print("3. DETERMINISTIC TREND MODELS")
print("=" * 60)

tomato_df['t'] = np.arange(1, len(tomato_df) + 1)
tomato_df['t_sq'] = tomato_df['t'] ** 2

# Linear trend
X_lin = sm.add_constant(tomato_df[['t']])
model_lin = sm.OLS(tomato_df['Average'], X_lin).fit()

# Quadratic trend
X_quad = sm.add_constant(tomato_df[['t', 't_sq']])
model_quad = sm.OLS(tomato_df['Average'], X_quad).fit()

r2_lin = r2_score(tomato_df['Average'], model_lin.predict(X_lin))
r2_quad = r2_score(tomato_df['Average'], model_quad.predict(X_quad))
rmse_lin = np.sqrt(mean_squared_error(tomato_df['Average'], model_lin.predict(X_lin)))
rmse_quad = np.sqrt(mean_squared_error(tomato_df['Average'], model_quad.predict(X_quad)))

print("\n--- Model Comparison ---")
print(f"Linear:    Y_t = b0 + b1*t     -> R2={r2_lin:.4f}, RMSE={rmse_lin:.4f}")
print(f"Quadratic: Y_t = b0 + b1*t + b2*t^2 -> R2={r2_quad:.4f}, RMSE={rmse_quad:.4f}")
print("\nQuadratic model summary (selected):")
print(model_quad.summary())

b0, b1, b2 = model_quad.params['const'], model_quad.params['t'], model_quad.params['t_sq']
print(f"\nFitted: Y_t = {b0:.2f} + {b1:.4f}*t + {b2:.6f}*t^2")

tomato_df['trend_pred'] = model_quad.predict(X_quad)
tomato_df['residual'] = tomato_df['Average'] - tomato_df['trend_pred']

# Trend plot
plt.figure(figsize=(12, 5))
plt.plot(tomato_df.index, tomato_df['Average'], color='#FF6B6B', alpha=0.7, label='Actual')
plt.plot(tomato_df.index, tomato_df['trend_pred'], color='#2A9D8F', linewidth=2, label='Quadratic Trend')
plt.title('Quadratic Deterministic Trend Model')
plt.xlabel('Date')
plt.ylabel('Price (NPR/Kg)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('04_trend_model.png', dpi=300, bbox_inches='tight')
plt.close()

# Residual plot
plt.figure(figsize=(12, 4))
plt.plot(tomato_df.index, tomato_df['residual'], color='#FF6B6B', linewidth=1.5)
plt.axhline(0, color='black', linestyle='--')
plt.title('Trend Model Residuals')
plt.xlabel('Date')
plt.ylabel('Residual')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('05_trend_residuals.png', dpi=300, bbox_inches='tight')
plt.close()

# QQ plot for residual normality
plt.figure(figsize=(6, 6))
scipy_stats.probplot(tomato_df['residual'].dropna(), dist="norm", plot=plt)
plt.title('Q-Q Plot of Residuals (Normality Check)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('06_residual_qq.png', dpi=300, bbox_inches='tight')
plt.close()

# ==================== 4. SEASONALITY DETECTION AND MODELING ====================
print("\n" + "=" * 60)
print("4. SEASONALITY ANALYSIS")
print("=" * 60)

tomato_df['weekday'] = tomato_df.index.day_name()
weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

# Kruskal-Wallis test for weekly seasonality
weekday_groups = [tomato_df[tomato_df['weekday'] == d]['Average'].values for d in weekday_order]
h_stat, p_kw = scipy_stats.kruskal(*weekday_groups)
print(f"\nKruskal-Wallis (weekly effect): H={h_stat:.4f}, p-value={p_kw:.6f}")
if p_kw < 0.05:
    print("Conclusion: Significant weekly seasonality (p < 0.05)")
else:
    print("Conclusion: Weekly seasonality not statistically significant (p >= 0.05)")

weekday_stats = tomato_df.groupby('weekday')['Average'].agg(['mean', 'std', 'count']).reindex(weekday_order)
print("\nAverage price by weekday:")
print(weekday_stats)

# Seasonal model: trend + weekday effects
tomato_df['seasonal_index'] = tomato_df.groupby('weekday')['residual'].transform('mean')
tomato_df['seasonal_pred'] = tomato_df['trend_pred'] + tomato_df['seasonal_index']

r2_seasonal = r2_score(tomato_df['Average'], tomato_df['seasonal_pred'])
rmse_seasonal = np.sqrt(mean_squared_error(tomato_df['Average'], tomato_df['seasonal_pred']))
print(f"\nTrend+Seasonal: R2={r2_seasonal:.4f}, RMSE={rmse_seasonal:.4f}")
print("Weekly seasonal indices (additive):")
print(tomato_df.groupby('weekday')['seasonal_index'].first().reindex(weekday_order))

# Seasonality visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
weekday_price = tomato_df.groupby('weekday')['Average'].mean().reindex(weekday_order)
bars = axes[0].bar(weekday_order, weekday_price.values, color='#4ECDC4', alpha=0.8, edgecolor='black')
axes[0].set_title('Average Price by Weekday')
axes[0].set_xlabel('Weekday')
axes[0].set_ylabel('Price (NPR/Kg)')
for b in bars:
    axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, f'{b.get_height():.1f}', ha='center', fontsize=9)
axes[0].tick_params(axis='x', rotation=45)
axes[0].grid(True, alpha=0.3, axis='y')

wd_data = [tomato_df[tomato_df['weekday'] == d]['Average'].values for d in weekday_order]
bp = axes[1].boxplot(wd_data, labels=weekday_order, patch_artist=True)
for box in bp['boxes']:
    box.set_facecolor('#FFE66D')
    box.set_alpha(0.7)
axes[1].set_title('Price Distribution by Weekday')
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('07_weekly_seasonality.png', dpi=300, bbox_inches='tight')
plt.close()

# Full model comparison
plt.figure(figsize=(12, 5))
plt.plot(tomato_df.index, tomato_df['Average'], color='#FF6B6B', alpha=0.7, label='Actual')
plt.plot(tomato_df.index, tomato_df['seasonal_pred'], color='#95E1D3', linewidth=2, label='Trend + Seasonal')
plt.plot(tomato_df.index, tomato_df['trend_pred'], color='#2A9D8F', linewidth=1.5, linestyle='--', label='Trend only')
plt.title('Additive Seasonal Model: Trend + Weekly Effects')
plt.xlabel('Date')
plt.ylabel('Price (NPR/Kg)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('08_seasonal_model.png', dpi=300, bbox_inches='tight')
plt.close()

# ==================== 5. DECOMPOSITION ====================
try:
    decomp = seasonal_decompose(tomato_price, model='additive', period=7, extrapolate_trend='freq')
except TypeError:
    decomp = seasonal_decompose(tomato_price, model='additive', period=7, two_sided=False)

fig, axes = plt.subplots(4, 1, figsize=(12, 10))
axes[0].plot(decomp.observed.index, decomp.observed.values, color='#FF6B6B')
axes[0].set_title('Observed')
axes[0].set_ylabel('Price')
axes[0].grid(True, alpha=0.3)
axes[1].plot(decomp.trend.index, decomp.trend.values, color='#2A9D8F')
axes[1].set_title('Trend')
axes[1].set_ylabel('Trend')
axes[1].grid(True, alpha=0.3)
axes[2].plot(decomp.seasonal.index, decomp.seasonal.values, color='#4ECDC4')
axes[2].set_title('Seasonal (Weekly)')
axes[2].set_ylabel('Seasonal')
axes[2].grid(True, alpha=0.3)
axes[3].plot(decomp.resid.index, decomp.resid.values, color='#FFE66D')
axes[3].axhline(0, color='black', linestyle='--')
axes[3].set_title('Residual')
axes[3].set_xlabel('Date')
axes[3].grid(True, alpha=0.3)
for ax in axes:
    ax.tick_params(axis='x', rotation=45)
plt.suptitle('Additive Decomposition (Trend + Seasonal + Residual)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('09_decomposition.png', dpi=300, bbox_inches='tight')
plt.close()

# ==================== 6. REPORT GENERATION ====================
report = f"""# SDSC 6016 Assignment 1 - Report
## Predictive Analytics and Financial Applications

---

## 1. Data Source
- **Dataset**: Kalimati Vegetable Market Dataset (Kaggle)
- **Series**: Tomato Big (Nepali) - daily average price (NPR/Kg)
- **Period**: {tomato_price.index.min().strftime('%Y-%m-%d')} to {tomato_price.index.max().strftime('%Y-%m-%d')}
- **N**: {len(tomato_price)} observations

## 2. Exploratory Data Analysis
- Mean: {tomato_price.mean():.2f} NPR/Kg
- Std: {tomato_price.std():.2f}
- Min: {tomato_price.min():.2f}, Max: {tomato_price.max():.2f}

### Stationarity
- ADF p-value: {adf_result[1]:.6f} (stationary if p<0.05)
- KPSS p-value: {kpss_result[1]:.4f}

## 3. Deterministic Trend Model
- **Selected**: Quadratic trend
- **Equation**: Y_t = {b0:.2f} + {b1:.4f}*t + {b2:.6f}*t^2
- R2: {r2_quad:.4f}, RMSE: {rmse_quad:.4f}

## 4. Seasonality
- **Kruskal-Wallis** p-value: {p_kw:.6f}
- **Conclusion**: {'Significant' if p_kw < 0.05 else 'Not significant'} weekly seasonality
- **Additive model**: Trend + Weekly seasonal indices
- Trend+Seasonal R2: {r2_seasonal:.4f}, RMSE: {rmse_seasonal:.4f}

## 5. Output Figures
1. 01_eda_main.png
2. 02_acf_pacf.png
3. 03_periodogram.png
4. 04_trend_model.png
5. 05_trend_residuals.png
6. 06_residual_qq.png
7. 07_weekly_seasonality.png
8. 08_seasonal_model.png
9. 09_decomposition.png

---
*Add group members' names and student numbers here before submission.*
"""

with open('Assignment1_Report.md', 'w', encoding='utf-8') as f:
    f.write(report)

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
print("Figures saved: 01-09_*.png")
print("Report saved: Assignment1_Report.md")
print("\n[Add group members' names and student numbers to Assignment1_Report.md before submitting to xihangli3-c@my.cityu.edu.hk]")
