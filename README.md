# Rossmann Store Sales Forecasting

A comprehensive machine learning pipeline for predicting retail sales using the Rossmann dataset.

## Features

- **Data Processing**: Complete preprocessing pipeline with feature engineering
- **Multiple Models**: Linear Regression, Random Forest, and ARIMA models
- **Ensemble Methods**: Combines multiple models for better predictions
- **Time Series Features**: Lag features, rolling statistics, and seasonal components
- **EDA**: Automated exploratory data analysis with visualizations

## Quick Start

```bash
# Quick test (limited data for fast execution)
python rossman-forecasting.py --quick-test

# Full pipeline
python rossman-forecasting.py
```

## Requirements

- Python 3.7+
- pandas, numpy, scikit-learn, statsmodels, matplotlib, seaborn

## Project Structure

- `rossman-forecasting.py` - Complete pipeline implementation
- `submission.csv` - Model predictions for test data
- `visualizations/` - EDA plots and charts

## Model Performance

The ensemble model provides robust sales forecasts with comprehensive feature engineering including:
- Date-based features (seasonality, trends)
- Competition metrics
- Promotional features
- Time series lags and rolling statistics

## Output

- `submission.csv` - Ready-to-submit predictions with Id and Sales columns
