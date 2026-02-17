# SDSC 6016 Assignment 1 - Time Series Analysis

**Predictive Analytics and Financial Applications**  
Semester B | Due: Feb 20th

## Overview

This project analyzes the **Tomato Big (Nepali)** daily average price from the [Kalimati Vegetable Market Dataset](https://www.kaggle.com/datasets) on Kaggle. It covers exploratory data analysis (EDA), deterministic trend modeling, and seasonality detection/modeling.

## Project Structure

```
ren visualization/
├── main.py                 # Python script (batch mode, saves figures)
├── assignment1.ipynb       # Jupyter notebook (interactive)
├── Assignment1_Report.md   # Generated report (add group info before submit)
├── requirements.txt
├── README.md
├── archive/
│   └── kalimati_tarkari_dataset.csv
└── 01-09_*.png            # Generated figures
```

## Requirements

- Python 3.8+
- pandas, numpy, matplotlib, scipy, scikit-learn, statsmodels

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Jupyter Notebook (Recommended - Interactive)

```bash
jupyter notebook assignment1.ipynb
# or: jupyter lab assignment1.ipynb
```

Run all cells sequentially. Figures display inline. Best for exploration and presentation.

### Option 2: Python Script (Batch)

```bash
python main.py
```

Saves all figures as PNG files and generates `Assignment1_Report.md`. Use when running headless or in automation.

## Assignment Requirements (Covered)

| Requirement | Implementation |
|-------------|----------------|
| Download dataset from Kaggle | Kalimati Vegetable Market Dataset |
| EDA (histogram, time series, etc.) | Time series, histogram, box plot, rolling mean, ACF, PACF, periodogram |
| Fit deterministic trend model | Linear vs quadratic comparison; quadratic selected |
| Determine seasonality & model it | Kruskal-Wallis test; additive seasonal model |

## Output Figures

1. `01_eda_main.png` - Time series, histogram, box plot, rolling mean
2. `02_acf_pacf.png` - Autocorrelation and partial autocorrelation
3. `03_periodogram.png` - Spectral density
4. `04_trend_model.png` - Quadratic trend fit
5. `05_trend_residuals.png` - Residual plot
6. `06_residual_qq.png` - Q-Q plot (normality)
7. `07_weekly_seasonality.png` - Price by weekday
8. `08_seasonal_model.png` - Trend + seasonal fit
9. `09_decomposition.png` - Additive decomposition

## Submission

1. Fill in **group members' names and student numbers** in `Assignment1_Report.md`
2. Submit the report (PDF recommended) with all figures to:  
   **xihangli3-c@my.cityu.edu.hk**
3. All group members receive the same grade.

## Data Source

- **Dataset**: Kalimati Vegetable Market Dataset
- **Source**: [Kaggle](https://www.kaggle.com/)
- **Series**: Tomato Big (Nepali) - daily average price (NPR/Kg)
- **Period**: 2013-06-16 to 2021-05-13
