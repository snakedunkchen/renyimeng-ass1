# SDSC 6016 Assignment 1 - Report
## Predictive Analytics and Financial Applications

---

## 1. Data Source
- **Dataset**: Kalimati Vegetable Market Dataset (Kaggle)
- **Series**: Tomato Big (Nepali) - daily average price (NPR/Kg)
- **Period**: 2013-06-16 to 2021-05-13
- **N**: 2507 observations

## 2. Exploratory Data Analysis
- Mean: 48.73 NPR/Kg
- Std: 17.70
- Min: 16.00, Max: 155.00

### Stationarity
- ADF p-value: 0.000002 (stationary if p<0.05)
- KPSS p-value: 0.0100

## 3. Deterministic Trend Model
- **Selected**: Quadratic trend
- **Equation**: Y_t = 43.37 + -0.0052*t + 0.000006*t^2
- R2: 0.1573, RMSE: 16.2409

## 4. Seasonality
- **Kruskal-Wallis** p-value: 0.942008
- **Conclusion**: Not significant weekly seasonality
- **Additive model**: Trend + Weekly seasonal indices
- Trend+Seasonal R2: 0.1573, RMSE: 16.2405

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
