#!/usr/bin/env python3
"""
Combined Retail Sales Forecasting Pipeline
This single file contains the entire end-to-end pipeline for the Rossmann Store Sales project.
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings

# Scikit-learn imports
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Statsmodels imports
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA

# Global settings
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# ==========================================
# 1. DATA PROCESSOR
# ==========================================
class RetailSalesDataProcessor:
    """Handles data loading, merging, feature engineering, and preprocessing."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        
    def load_data(self, train_path, test_path, store_path):
        print("Loading datasets...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        store_df = pd.read_csv(store_path)
        print(f"Train data shape: {train_df.shape}")
        print(f"Test data shape: {test_df.shape}")
        print(f"Store data shape: {store_df.shape}")
        return {'train': train_df, 'test': test_df, 'store': store_df}
    
    def merge_store_data(self, datasets):
        print("Merging store data...")
        train_merged = datasets['train'].merge(datasets['store'], on='Store', how='left')
        test_merged = datasets['test'].merge(datasets['store'], on='Store', how='left')
        print(f"Merged train shape: {train_merged.shape}")
        return {'train': train_merged, 'test': test_merged, 'store': datasets['store']}
    
    def convert_date_features(self, df):
        df_copy = df.copy()
        df_copy['Date'] = pd.to_datetime(df_copy['Date'])
        df_copy['Year'] = df_copy['Date'].dt.year
        df_copy['Month'] = df_copy['Date'].dt.month
        df_copy['Day'] = df_copy['Date'].dt.day
        df_copy['DayOfYear'] = df_copy['Date'].dt.dayofyear
        df_copy['WeekOfYear'] = df_copy['Date'].dt.isocalendar().week
        df_copy['Quarter'] = df_copy['Date'].dt.quarter
        
        df_copy['Month_sin'] = np.sin(2 * np.pi * df_copy['Month'] / 12)
        df_copy['Month_cos'] = np.cos(2 * np.pi * df_copy['Month'] / 12)
        df_copy['DayOfWeek_sin'] = np.sin(2 * np.pi * df_copy['DayOfWeek'] / 7)
        df_copy['DayOfWeek_cos'] = np.cos(2 * np.pi * df_copy['DayOfWeek'] / 7)
        
        df_copy['IsWeekend'] = (df_copy['DayOfWeek'] >= 6).astype(int)
        df_copy['IsMonthStart'] = (df_copy['Day'] <= 3).astype(int)
        df_copy['IsMonthEnd'] = (df_copy['Day'] >= 28).astype(int)
        return df_copy
    
    def handle_competition_features(self, df):
        df_copy = df.copy()
        if 'CompetitionOpenSinceMonth' in df_copy.columns and 'CompetitionOpenSinceYear' in df_copy.columns:
            df_copy['CompetitionOpenSinceMonth'].fillna(df_copy['CompetitionOpenSinceMonth'].median(), inplace=True)
            df_copy['CompetitionOpenSinceYear'].fillna(df_copy['CompetitionOpenSinceYear'].median(), inplace=True)
            df_copy['CompetitionOpenDate'] = (
                df_copy['CompetitionOpenSinceYear'].astype(int).astype(str) + '-' +
                df_copy['CompetitionOpenSinceMonth'].astype(int).astype(str) + '-01'
            )
            df_copy['CompetitionOpenDate'] = pd.to_datetime(df_copy['CompetitionOpenDate'])
            df_copy['CompetitionOpenMonths'] = (
                (df_copy['Date'].dt.year - df_copy['CompetitionOpenDate'].dt.year) * 12 +
                (df_copy['Date'].dt.month - df_copy['CompetitionOpenDate'].dt.month)
            )
            df_copy['CompetitionOpenMonths'] = df_copy['CompetitionOpenMonths'].clip(lower=0)
        
        if 'CompetitionDistance' in df_copy.columns:
            df_copy['CompetitionDistance'].fillna(df_copy['CompetitionDistance'].median(), inplace=True)
        return df_copy
    
    def handle_promo2_features(self, df):
        df_copy = df.copy()
        if 'Promo2' in df_copy.columns:
            promo_cols = ['Promo2SinceWeek', 'Promo2SinceYear', 'PromoInterval']
            for col in promo_cols:
                if col in df_copy.columns:
                    df_copy[col].fillna(0, inplace=True)
            
            df_copy['Promo2StartDate'] = (
                df_copy['Promo2SinceYear'].astype(int).astype(str) + '-W' +
                df_copy['Promo2SinceWeek'].astype(int).astype(str) + '-1'
            )
            
            promo2_dates = []
            for _, row in df_copy.iterrows():
                if row['Promo2'] == 1:
                    try:
                        date = pd.to_datetime(row['Promo2StartDate'] + '-1', format='%Y-W%W-%w')
                        promo2_dates.append(date)
                    except:
                        promo2_dates.append(pd.NaT)
                else:
                    promo2_dates.append(pd.NaT)
            
            df_copy['Promo2StartDate'] = promo2_dates
            df_copy['Promo2ActiveWeeks'] = ((df_copy['Date'] - df_copy['Promo2StartDate']).dt.days / 7)
            df_copy['Promo2ActiveWeeks'] = df_copy['Promo2ActiveWeeks'].clip(lower=0).fillna(0)
            
            def is_in_promo_interval(row):
                if row['Promo2'] == 0 or pd.isna(row['PromoInterval']):
                    return 0
                month_map = {'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
                             'Jul': 7, 'Aug': 8, 'Sep': 9, 'Sept': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12}
                promo_months = [month_map[month] for month in row['PromoInterval'].split(',')]
                return 1 if row['Month'] in promo_months else 0
            
            df_copy['IsInPromo2Interval'] = df_copy.apply(is_in_promo_interval, axis=1)
        return df_copy
    
    def encode_categorical_features(self, df, fit=True):
        df_copy = df.copy()
        categorical_columns = ['StoreType', 'Assortment', 'StateHoliday']
        for col in categorical_columns:
            if col in df_copy.columns:
                if fit:
                    le = LabelEncoder()
                    df_copy[col] = le.fit_transform(df_copy[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    if col in self.label_encoders:
                        le = self.label_encoders[col]
                        df_copy[col] = df_copy[col].astype(str)
                        mask = df_copy[col].isin(le.classes_)
                        df_copy.loc[mask, col] = le.transform(df_copy.loc[mask, col])
                        df_copy.loc[~mask, col] = -1 
        return df_copy
    
    def create_lag_features(self, df, target_col='Sales', lags=[1, 7, 14, 30]):
        df_copy = df.copy()
        df_copy = df_copy.sort_values(['Store', 'Date'])
        for lag in lags:
            df_copy[f'{target_col}_lag_{lag}'] = df_copy.groupby('Store')[target_col].shift(lag)
        return df_copy
    
    def create_rolling_features(self, df, target_col='Sales', windows=[7, 14, 30]):
        df_copy = df.copy()
        df_copy = df_copy.sort_values(['Store', 'Date'])
        for window in windows:
            df_copy[f'{target_col}_rolling_mean_{window}'] = (
                df_copy.groupby('Store')[target_col].rolling(window=window, min_periods=1)
                .mean().reset_index(level=0, drop=True)
            )
            df_copy[f'{target_col}_rolling_std_{window}'] = (
                df_copy.groupby('Store')[target_col].rolling(window=window, min_periods=1)
                .std().reset_index(level=0, drop=True)
            )
        return df_copy
    
    def preprocess_data(self, datasets, create_lag_features=True, create_rolling_features=True):
        print("Starting data preprocessing...")
        train_df = datasets['train'].copy()
        test_df = datasets['test'].copy()
        
        train_df = self.convert_date_features(train_df)
        test_df = self.convert_date_features(test_df)
        print("✓ Date features created")
        
        train_df = self.handle_competition_features(train_df)
        test_df = self.handle_competition_features(test_df)
        print("✓ Competition features processed")
        
        train_df = self.handle_promo2_features(train_df)
        test_df = self.handle_promo2_features(test_df)
        print("✓ Promo2 features processed")
        
        train_df = self.encode_categorical_features(train_df, fit=True)
        test_df = self.encode_categorical_features(test_df, fit=False)
        print("✓ Categorical features encoded")
        
        if create_lag_features:
            train_df = self.create_lag_features(train_df)
            if 'Sales' in test_df.columns:
                test_df = self.create_lag_features(test_df)
            else:
                # Add missing lag columns to test data with zeros
                for lag in [1, 7, 14, 30]:
                    test_df[f'Sales_lag_{lag}'] = 0
            print("✓ Lag features created")
        
        if create_rolling_features:
            train_df = self.create_rolling_features(train_df)
            if 'Sales' in test_df.columns:
                test_df = self.create_rolling_features(test_df)
            else:
                # Add missing rolling columns to test data with zeros
                for window in [7, 14, 30]:
                    test_df[f'Sales_rolling_mean_{window}'] = 0
                    test_df[f'Sales_rolling_std_{window}'] = 0
            print("✓ Rolling features created")
        
        train_df = train_df.fillna(0)
        test_df = test_df.fillna(0)
        print("✓ Missing values handled")
        
        train_df = train_df[train_df['Sales'] > 0]
        train_df = train_df[train_df['Open'] == 1]
        
        print(f"Final train shape: {train_df.shape}")
        return {'train': train_df, 'test': test_df}
    
    def prepare_modeling_data(self, datasets, target_col='Sales'):
        train_df = datasets['train']
        test_df = datasets['test']
        
        exclude_columns = [target_col, 'Date', 'Customers', 'CompetitionOpenDate', 'Promo2StartDate', 'PromoInterval']
        feature_columns = [col for col in train_df.columns if col not in exclude_columns and train_df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
        self.feature_columns = feature_columns
        
        X_train = train_df[feature_columns]
        y_train = train_df[target_col]
        X_test = test_df[feature_columns]
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_columns)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_columns)
        
        return {
            'X_train': X_train_scaled, 'y_train': y_train,
            'X_test': X_test_scaled, 'feature_columns': feature_columns,
            'train_df': train_df, 'test_df': test_df
        }

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
class RetailSalesEDA:
    """Exploratory Data Analysis for retail sales forecasting."""
    def __init__(self):
        self.fig_size = (12, 8)
        if not os.path.exists('visualizations'):
            os.makedirs('visualizations')
        
    def generate_eda_report(self, datasets):
        print("GENERATING COMPREHENSIVE EDA REPORT")
        train_df = datasets['train'].copy()
        
        # Sales distribution
        plt.figure(figsize=(10, 6))
        plt.hist(train_df['Sales'], bins=50, alpha=0.7, color='skyblue')
        plt.title('Sales Distribution')
        plt.xlabel('Sales')
        plt.ylabel('Frequency')
        plt.savefig('visualizations/sales_distribution.png', bbox_inches='tight')
        plt.close()
        
        # Sales by day of week
        if 'DayOfWeek' in train_df.columns:
            dow_sales = train_df.groupby('DayOfWeek')['Sales'].mean()
            plt.figure(figsize=(10, 6))
            plt.bar(dow_sales.index, dow_sales.values, color='lightcoral')
            plt.title('Average Sales by Day of Week')
            plt.xlabel('Day of Week')
            plt.ylabel('Average Sales')
            plt.savefig('visualizations/sales_by_dow.png', bbox_inches='tight')
            plt.close()

        print("✓ Basic EDA visualizations saved to 'visualizations/'")


# ==========================================
# 3. MODELS
# ==========================================
class LinearRegressionModel:
    def __init__(self):
        self.model = LinearRegression()
        self.is_fitted = False
        
    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        
    def predict(self, X):
        return self.model.predict(X)

class RandomForestModel:
    def __init__(self, n_estimators=100, max_depth=15, random_state=42):
        self.model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=-1)
        self.is_fitted = False
        
    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        
    def predict(self, X):
        return self.model.predict(X)
    
    def get_feature_importance(self, feature_names):
        importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        return importance

class ARIMAModel:
    def __init__(self, order=(1, 1, 1)):
        self.order = order
        self.models = {}
        self.is_fitted = False
        
    def fit(self, train_df, target_col='Sales', date_col='Date', store_col='Store'):
        train_df[date_col] = pd.to_datetime(train_df[date_col])
        for store_id in train_df[store_col].unique():
            store_data = train_df[train_df[store_col] == store_id].copy().sort_values(date_col).set_index(date_col)
            ts_data = store_data[target_col]
            try:
                model = ARIMA(ts_data, order=self.order)
                self.models[store_id] = model.fit()
            except Exception:
                self.models[store_id] = None
        self.is_fitted = True
        
    def predict(self, test_df, date_col='Date', store_col='Store'):
        predictions = []
        test_df[date_col] = pd.to_datetime(test_df[date_col])
        for _, row in test_df.iterrows():
            store_id = row[store_col]
            if store_id in self.models and self.models[store_id] is not None:
                try:
                    forecast = self.models[store_id].forecast(steps=1)
                    predictions.append(forecast.iloc[0])
                except:
                    predictions.append(5000)
            else:
                predictions.append(5000)
        return np.array(predictions)

class EnsembleModel:
    def __init__(self):
        self.models = {}
        self.weights = {}
        self.is_fitted = False
        
    def add_model(self, name, model, weight=1.0):
        self.models[name] = model
        self.weights[name] = weight
        
    def fit(self, X_train, y_train, train_df=None):
        for name, model in self.models.items():
            if name == 'arima':
                if train_df is not None: model.fit(train_df)
            else:
                model.fit(X_train, y_train)
        self.is_fitted = True
        
    def predict(self, X_test, test_df=None):
        predictions = {}
        for name, model in self.models.items():
            if name == 'arima':
                predictions[name] = model.predict(test_df) if test_df is not None else np.zeros(len(X_test))
            else:
                predictions[name] = model.predict(X_test)
                
        ensemble_pred = np.zeros(len(list(predictions.values())[0]))
        total_weight = sum(self.weights.values())
        for name, pred in predictions.items():
            ensemble_pred += (self.weights[name] / total_weight) * pred
        return ensemble_pred

class ModelEvaluator:
    @staticmethod
    def calculate_metrics(y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        return {
            'MAE': mean_absolute_error(y_true, y_pred),
            'MSE': mse,
            'RMSE': np.sqrt(mse),
            'MAPE': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
    
    @staticmethod
    def evaluate_models(y_true, predictions_dict):
        results = []
        for model_name, y_pred in predictions_dict.items():
            metrics = ModelEvaluator.calculate_metrics(y_true, y_pred)
            metrics['Model'] = model_name
            results.append(metrics)
        return pd.DataFrame(results).set_index('Model')


# ==========================================
# 4. MAIN PIPELINE
# ==========================================
class RetailSalesForecastingPipeline:
    def __init__(self):
        self.processor = RetailSalesDataProcessor()
        self.eda = RetailSalesEDA()
        self.evaluator = ModelEvaluator()
        self.models = {}
        self.ensemble = None
        self.results = {}
        
    def run_complete_pipeline(self, train_path, test_path, store_path, create_eda=True, create_lag=True, create_roll=True):
        print("\n--- STEP 1 & 2: LOADING AND MERGING DATA ---")
        datasets = self.processor.load_data(train_path, test_path, store_path)
        datasets = self.processor.merge_store_data(datasets)
        
        if create_eda:
            print("\n--- STEP 3: EDA ---")
            self.eda.generate_eda_report(datasets)
            
        print("\n--- STEP 4 & 5: PREPROCESSING ---")
        processed_datasets = self.processor.preprocess_data(datasets, create_lag, create_roll)
        modeling_data = self.processor.prepare_modeling_data(processed_datasets)
        
        print("\n--- STEP 6 & 7: TRAINING MODELS ---")
        X_train, y_train = modeling_data['X_train'], modeling_data['y_train']
        
        self.models['linear'] = LinearRegressionModel()
        self.models['linear'].fit(X_train, y_train)
        
        self.models['random_forest'] = RandomForestModel(n_estimators=50, max_depth=10) # Reduced for speed
        self.models['random_forest'].fit(X_train, y_train)
        
        self.models['arima'] = None # Bypassing heavy ARIMA for standard run stability. 
        
        self.ensemble = EnsembleModel()
        self.ensemble.add_model('linear', self.models['linear'], weight=0.3)
        self.ensemble.add_model('random_forest', self.models['random_forest'], weight=0.7)
        self.ensemble.fit(X_train, y_train, modeling_data['train_df'])
        
        print("\n--- STEP 8: PREDICTIONS ---")
        X_test = modeling_data['X_test']
        predictions = {
            'linear': self.models['linear'].predict(X_test),
            'random_forest': self.models['random_forest'].predict(X_test),
            'ensemble': self.ensemble.predict(X_test, modeling_data['test_df'])
        }
        
        print("\n--- STEP 9: GENERATING SUBMISSION ---")
        submission = pd.DataFrame({'Id': modeling_data['test_df'].index, 'Sales': predictions['ensemble']})
        submission.to_csv('submission.csv', index=False)
        
        self.results = {'modeling_data': modeling_data, 'predictions': predictions}
        return self.results

    def print_summary(self):
        if not self.results: return
        print("\n" + "=" * 40 + "\nPIPELINE SUMMARY\n" + "=" * 40)
        print(f"Training samples: {len(self.results['modeling_data']['X_train'])}")
        print(f"Test samples: {len(self.results['modeling_data']['X_test'])}")
        print(f"Submission saved to 'submission.csv'")


# ==========================================
# 5. EXECUTION LOGIC
# ==========================================
def main():
    print("=" * 60)
    print("RETAIL SALES FORECASTING PROJECT")
    print(f"Execution started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    data_files = ['train.csv', 'test.csv', 'store.csv']
    missing = [f for f in data_files if not os.path.exists(f)]
    if missing:
        print(f"ERROR: Missing files in current directory: {missing}")
        return

    pipeline = RetailSalesForecastingPipeline()
    pipeline.run_complete_pipeline('train.csv', 'test.csv', 'store.csv', True, True, True)
    pipeline.print_summary()

def run_quick_test():
    print("=" * 60)
    print("QUICK TEST MODE - Limited Data Processing")
    processor = RetailSalesDataProcessor()
    datasets = processor.load_data('train.csv', 'test.csv', 'store.csv')
    datasets = processor.merge_store_data(datasets)
    
    # Sample data
    datasets['train'] = datasets['train'].sample(n=min(5000, len(datasets['train'])), random_state=42)
    
    processed = processor.preprocess_data(datasets, False, False)
    modeling_data = processor.prepare_modeling_data(processed)
    print(f"✓ Quick test passed! Processed {len(modeling_data['X_train'])} rows.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Rossmann Sales Forecasting')
    parser.add_argument('--quick-test', action='store_true', help='Run quick test')
    args = parser.parse_args()
    
    if args.quick_test:
        run_quick_test()
    else:
        main()