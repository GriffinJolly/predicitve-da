#!/usr/bin/env python3
"""
Rossmann Store Sales Forecasting Pipeline
==========================================
Ensemble learning with full model comparison, rich visualizations,
and stacking meta-learner with automatic model pruning.

Output structure:
  results/
    plots/         - all comparison & diagnostic charts
    metrics.csv    - model performance comparison table
    submission.csv - final ensemble predictions
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from datetime import datetime
import warnings

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

warnings.filterwarnings('ignore')

# ── Visual theme ──────────────────────────────────────────────────────────────
PALETTE = {
    'ridge':    '#4A90D9',
    'rf':       '#E67E22',
    'gbm':      '#27AE60',
    'xgb':      '#8E44AD',
    'ensemble': '#E74C3C',
    'bg':       '#F8F9FA',
    'grid':     '#DEE2E6',
}
MODEL_LABELS = {
    'ridge':    'Ridge Regression',
    'rf':       'Random Forest',
    'gbm':      'Gradient Boosting',
    'xgb':      'XGBoost',
    'ensemble': 'Ensemble (Ours)',
}

plt.rcParams.update({
    'figure.facecolor':  PALETTE['bg'],
    'axes.facecolor':    PALETTE['bg'],
    'axes.grid':         True,
    'grid.color':        PALETTE['grid'],
    'grid.linewidth':    0.8,
    'font.family':       'DejaVu Sans',
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

os.makedirs('results/plots', exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA PROCESSOR
# ══════════════════════════════════════════════════════════════════════════════
class RetailSalesDataProcessor:
    """Loads, merges, and engineers features from the Rossmann dataset."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []

    # ── Loading ───────────────────────────────────────────────────────────────
    def load_data(self, train_path, test_path, store_path):
        print("  Loading datasets...")
        train_df = pd.read_csv(train_path)
        test_df  = pd.read_csv(test_path)
        store_df = pd.read_csv(store_path)
        print(f"    Train  : {train_df.shape}  |  Test: {test_df.shape}  |  Store: {store_df.shape}")
        return {'train': train_df, 'test': test_df, 'store': store_df}

    def merge_store_data(self, datasets):
        print("  Merging store metadata...")
        train_merged = datasets['train'].merge(datasets['store'], on='Store', how='left')
        test_merged  = datasets['test'].merge(datasets['store'],  on='Store', how='left')
        return {'train': train_merged, 'test': test_merged, 'store': datasets['store']}

    # ── Feature engineering ───────────────────────────────────────────────────
    def convert_date_features(self, df):
        df = df.copy()
        df['Date']       = pd.to_datetime(df['Date'])
        df['Year']       = df['Date'].dt.year
        df['Month']      = df['Date'].dt.month
        df['Day']        = df['Date'].dt.day
        df['DayOfYear']  = df['Date'].dt.dayofyear
        df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
        df['Quarter']    = df['Date'].dt.quarter
        df['Month_sin']      = np.sin(2 * np.pi * df['Month']     / 12)
        df['Month_cos']      = np.cos(2 * np.pi * df['Month']     / 12)
        df['DayOfWeek_sin']  = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
        df['DayOfWeek_cos']  = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
        df['IsWeekend']      = (df['DayOfWeek'] >= 6).astype(int)
        df['IsMonthStart']   = (df['Day'] <= 3).astype(int)
        df['IsMonthEnd']     = (df['Day'] >= 28).astype(int)
        return df

    def handle_competition_features(self, df):
        df = df.copy()
        if 'CompetitionOpenSinceMonth' in df.columns:
            df['CompetitionOpenSinceMonth'].fillna(df['CompetitionOpenSinceMonth'].median(), inplace=True)
            df['CompetitionOpenSinceYear'].fillna(df['CompetitionOpenSinceYear'].median(),  inplace=True)
            df['CompetitionOpenDate'] = pd.to_datetime(
                df['CompetitionOpenSinceYear'].astype(int).astype(str) + '-' +
                df['CompetitionOpenSinceMonth'].astype(int).astype(str) + '-01'
            )
            df['CompetitionOpenMonths'] = (
                (df['Date'].dt.year  - df['CompetitionOpenDate'].dt.year)  * 12 +
                (df['Date'].dt.month - df['CompetitionOpenDate'].dt.month)
            ).clip(lower=0)
        if 'CompetitionDistance' in df.columns:
            df['CompetitionDistance'].fillna(df['CompetitionDistance'].median(), inplace=True)
        return df

    def handle_promo2_features(self, df):
        df = df.copy()
        if 'Promo2' not in df.columns:
            return df
        for col in ['Promo2SinceWeek', 'Promo2SinceYear', 'PromoInterval']:
            if col in df.columns:
                df[col].fillna(0, inplace=True)

        promo2_dates = []
        for _, row in df.iterrows():
            if row['Promo2'] == 1:
                try:
                    date = pd.to_datetime(
                        f"{int(row['Promo2SinceYear'])}-W{int(row['Promo2SinceWeek'])}-1",
                        format='%Y-W%W-%w'
                    )
                    promo2_dates.append(date)
                except Exception:
                    promo2_dates.append(pd.NaT)
            else:
                promo2_dates.append(pd.NaT)

        df['Promo2StartDate']   = promo2_dates
        df['Promo2ActiveWeeks'] = ((df['Date'] - df['Promo2StartDate']).dt.days / 7).clip(lower=0).fillna(0)

        month_map = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'Jun':6,
                     'Jul':7,'Aug':8,'Sep':9,'Sept':9,'Oct':10,'Nov':11,'Dec':12}

        def in_promo_interval(row):
            if row['Promo2'] == 0 or not isinstance(row.get('PromoInterval'), str):
                return 0
            months = [month_map[m] for m in row['PromoInterval'].split(',') if m in month_map]
            return 1 if row['Month'] in months else 0

        df['IsInPromo2Interval'] = df.apply(in_promo_interval, axis=1)
        return df

    def encode_categorical_features(self, df, fit=True):
        df = df.copy()
        for col in ['StoreType', 'Assortment', 'StateHoliday']:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    df[col] = df[col].astype(str)
                    mask = df[col].isin(le.classes_)
                    df.loc[ mask, col] = le.transform(df.loc[mask, col])
                    df.loc[~mask, col] = -1
        return df

    def create_lag_features(self, df, target_col='Sales', lags=[1, 7, 14, 30]):
        df = df.copy().sort_values(['Store', 'Date'])
        for lag in lags:
            df[f'{target_col}_lag_{lag}'] = df.groupby('Store')[target_col].shift(lag)
        return df

    def create_rolling_features(self, df, target_col='Sales', windows=[7, 14, 30]):
        df = df.copy().sort_values(['Store', 'Date'])
        for w in windows:
            grp = df.groupby('Store')[target_col]
            df[f'{target_col}_rolling_mean_{w}'] = grp.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
            df[f'{target_col}_rolling_std_{w}']  = grp.rolling(w, min_periods=1).std().reset_index(level=0,  drop=True)
        return df

    # ── Full preprocessing ─────────────────────────────────────────────────────
    def preprocess_data(self, datasets, create_lag=True, create_rolling=True):
        print("  Engineering features...")
        train_df = datasets['train'].copy()
        test_df  = datasets['test'].copy()

        for step, fn in [
            ('Competition features',   self.handle_competition_features),
            ('Promo2 features',        self.handle_promo2_features),
        ]:
            train_df = fn(train_df)
            test_df  = fn(test_df)
            print(f"    ✓ {step}")

        train_df = self.encode_categorical_features(train_df, fit=True)
        test_df  = self.encode_categorical_features(test_df,  fit=False)
        print("    ✓ Categorical encoding")

        if create_lag:
            train_df = self.create_lag_features(train_df)
            if 'Sales' in test_df.columns:
                test_df = self.create_lag_features(test_df)
            else:
                for lag in [1, 7, 14, 30]:
                    test_df[f'Sales_lag_{lag}'] = 0
            print("    ✓ Lag features")

        if create_rolling:
            train_df = self.create_rolling_features(train_df)
            if 'Sales' in test_df.columns:
                test_df = self.create_rolling_features(test_df)
            else:
                for w in [7, 14, 30]:
                    test_df[f'Sales_rolling_mean_{w}'] = 0
                    test_df[f'Sales_rolling_std_{w}']  = 0
            print("    ✓ Rolling features")

        train_df = train_df.fillna(0)
        test_df  = test_df.fillna(0)
        train_df = train_df[(train_df['Sales'] > 0) & (train_df['Open'] == 1)]
        print(f"    Final train shape: {train_df.shape}")
        return {'train': train_df, 'test': test_df}

    def prepare_modeling_data(self, datasets, target_col='Sales', val_size=0.2):
        train_df = datasets['train']
        test_df  = datasets['test']

        exclude = {target_col, 'Date', 'Customers', 'CompetitionOpenDate',
                   'Promo2StartDate', 'PromoInterval'}
        numeric_dtypes = {'int64', 'float64', 'int32', 'float32'}
        feature_cols = [
            c for c in train_df.columns
            if c not in exclude and str(train_df[c].dtype) in numeric_dtypes
        ]
        self.feature_columns = feature_cols

        X = train_df[feature_cols]
        y = train_df[target_col]

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=val_size, random_state=42, shuffle=True
        )
        X_test = test_df[feature_cols]

        X_train_s = pd.DataFrame(self.scaler.fit_transform(X_train), columns=feature_cols)
        X_val_s   = pd.DataFrame(self.scaler.transform(X_val),       columns=feature_cols)
        X_test_s  = pd.DataFrame(self.scaler.transform(X_test),      columns=feature_cols)

        return {
            'X_train': X_train_s, 'y_train': y_train,
            'X_val':   X_val_s,   'y_val':   y_val,
            'X_test':  X_test_s,
            'feature_columns': feature_cols,
            'train_df': train_df,
            'test_df':  test_df,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2. EDA
# ══════════════════════════════════════════════════════════════════════════════
class RetailSalesEDA:
    """Generates a suite of exploratory charts."""

    def generate_eda_report(self, datasets):
        print("  Generating EDA charts...")
        df = datasets['train'].copy()
        df['Date'] = pd.to_datetime(df['Date'])

        self._sales_distribution(df)
        self._sales_by_dow(df)
        self._monthly_trend(df)
        self._promo_lift(df)
        if 'StoreType' in df.columns:
            self._store_type_analysis(df)
        print("    ✓ EDA charts saved to results/plots/")

    # ── individual charts ─────────────────────────────────────────────────────
    def _sales_distribution(self, df):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Sales Distribution', fontsize=14, fontweight='bold', y=1.01)

        axes[0].hist(df['Sales'], bins=60, color=PALETTE['ensemble'], edgecolor='white', linewidth=0.4)
        axes[0].set_title('Raw Sales')
        axes[0].set_xlabel('Sales (€)')
        axes[0].set_ylabel('Frequency')

        axes[1].hist(np.log1p(df['Sales']), bins=60, color=PALETTE['rf'], edgecolor='white', linewidth=0.4)
        axes[1].set_title('Log-Transformed Sales')
        axes[1].set_xlabel('log(Sales + 1)')

        plt.tight_layout()
        plt.savefig('results/plots/eda_sales_distribution.png', dpi=130, bbox_inches='tight')
        plt.close()

    def _sales_by_dow(self, df):
        order = [1, 2, 3, 4, 5, 6, 7]
        labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        dow = df.groupby('DayOfWeek')['Sales'].mean().reindex(order)

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(labels, dow.values, color=[PALETTE['ridge'] if d < 6 else PALETTE['ensemble'] for d in order], width=0.6)
        ax.bar_label(bars, fmt='£%.0f', padding=4, fontsize=9)
        ax.set_title('Average Sales by Day of Week', fontsize=13, fontweight='bold')
        ax.set_ylabel('Average Sales (€)')
        plt.tight_layout()
        plt.savefig('results/plots/eda_sales_by_dow.png', dpi=130, bbox_inches='tight')
        plt.close()

    def _monthly_trend(self, df):
        monthly = df.groupby(['Year', 'Month'])['Sales'].mean().reset_index()
        monthly['Period'] = pd.to_datetime(monthly[['Year', 'Month']].assign(day=1))

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(monthly['Period'], monthly['Sales'], color=PALETTE['gbm'], linewidth=2, marker='o', markersize=4)
        ax.fill_between(monthly['Period'], monthly['Sales'], alpha=0.15, color=PALETTE['gbm'])
        ax.set_title('Monthly Average Sales Trend', fontsize=13, fontweight='bold')
        ax.set_ylabel('Average Sales (€)')
        ax.set_xlabel('Month')
        plt.tight_layout()
        plt.savefig('results/plots/eda_monthly_trend.png', dpi=130, bbox_inches='tight')
        plt.close()

    def _promo_lift(self, df):
        promo = df.groupby('Promo')['Sales'].mean()
        labels = ['No Promo', 'Promo Active']
        colors = [PALETTE['ridge'], PALETTE['ensemble']]

        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(labels, promo.values, color=colors, width=0.45)
        ax.bar_label(bars, fmt='£%.0f', padding=4, fontsize=10, fontweight='bold')
        lift = (promo[1] / promo[0] - 1) * 100
        ax.set_title(f'Promotion Sales Lift  (+{lift:.1f}%)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Average Sales (€)')
        plt.tight_layout()
        plt.savefig('results/plots/eda_promo_lift.png', dpi=130, bbox_inches='tight')
        plt.close()

    def _store_type_analysis(self, df):
        # df already has StoreType from the earlier store merge — use it directly
        # to avoid a duplicate-column collision (StoreType_x / StoreType_y)
        st_sales = df.groupby('StoreType')['Sales'].mean().sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(8, 5))
        colors = [PALETTE['ridge'], PALETTE['gbm'], PALETTE['xgb'], PALETTE['rf']][:len(st_sales)]
        bars = ax.bar(st_sales.index, st_sales.values, color=colors, width=0.5)
        ax.bar_label(bars, fmt='£%.0f', padding=4, fontsize=10)
        ax.set_title('Average Sales by Store Type', fontsize=13, fontweight='bold')
        ax.set_xlabel('Store Type')
        ax.set_ylabel('Average Sales (€)')
        plt.tight_layout()
        plt.savefig('results/plots/eda_store_type.png', dpi=130, bbox_inches='tight')
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# 3. MODELS
# ══════════════════════════════════════════════════════════════════════════════
class RidgeModel:
    name  = 'ridge'
    label = MODEL_LABELS['ridge']

    def __init__(self, alpha=10.0):
        self.model = Ridge(alpha=alpha)

    def fit(self, X, y):     self.model.fit(X, y)
    def predict(self, X):    return self.model.predict(X)


class RandomForestModel:
    name  = 'rf'
    label = MODEL_LABELS['rf']

    def __init__(self, n_estimators=100, max_depth=12, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=random_state, n_jobs=-1
        )

    def fit(self, X, y):     self.model.fit(X, y)
    def predict(self, X):    return self.model.predict(X)

    def feature_importance(self, feature_names):
        return pd.DataFrame({
            'feature':    feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)


class GradientBoostingModel:
    name  = 'gbm'
    label = MODEL_LABELS['gbm']

    def __init__(self, n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42):
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=0.8,
            random_state=random_state
        )

    def fit(self, X, y):     self.model.fit(X, y)
    def predict(self, X):    return self.model.predict(X)

    def feature_importance(self, feature_names):
        return pd.DataFrame({
            'feature':    feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)


class XGBoostModel:
    name  = 'xgb'
    label = MODEL_LABELS['xgb']

    def __init__(self, n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42):
        self.model = XGBRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=0.8,
            colsample_bytree=0.8, random_state=random_state,
            eval_metric='rmse', verbosity=0
        )

    def fit(self, X, y):     self.model.fit(X, y)
    def predict(self, X):    return self.model.predict(X)

    def feature_importance(self, feature_names):
        return pd.DataFrame({
            'feature':    feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
# 4. ENSEMBLE
# ══════════════════════════════════════════════════════════════════════════════
class StackingEnsemble:
    """
    Stacking ensemble with a Ridge meta-learner trained on out-of-fold (OOF)
    predictions, plus automatic pruning of base models that are far weaker
    than the best individual model (OOF RMSE > 1.5x best).

    Flow:
      fit()               — KFold OOF predictions → prune weak models
                            → train Ridge meta-learner on OOF stack
                            → retrain kept models on full training data
      calibrate_weights() — evaluate on val set, print diagnostics (no refit)
      predict()           — stack kept-model predictions → meta-learner
    """
    name  = 'ensemble'
    label = MODEL_LABELS['ensemble']

    PRUNE_THRESHOLD = 1.5   # drop models whose OOF RMSE > best * this factor
    N_FOLDS         = 3     # KFold splits for OOF generation

    def __init__(self):
        self.base_models  = []
        self.kept_models  = []   # populated after pruning in fit()
        self.meta_learner = Ridge(alpha=1.0)

    def add_model(self, model):
        self.base_models.append(model)

    def fit(self, X_train, y_train):
        X_arr = np.array(X_train)
        y_arr = np.array(y_train)
        kf    = KFold(n_splits=self.N_FOLDS, shuffle=True, random_state=42)

        # ── Step 1: generate OOF predictions for every base model ─────────
        print(f"    Generating {self.N_FOLDS}-fold OOF predictions for meta-learner...")
        oof_preds = np.zeros((len(y_arr), len(self.base_models)))

        for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_arr), 1):
            X_fold_tr, X_fold_val = X_arr[tr_idx], X_arr[val_idx]
            y_fold_tr             = y_arr[tr_idx]
            for col_idx, m in enumerate(self.base_models):
                m.fit(X_fold_tr, y_fold_tr)
                oof_preds[val_idx, col_idx] = m.predict(X_fold_val)
            print(f"      Fold {fold_idx}/{self.N_FOLDS} complete")

        # ── Step 2: compute OOF RMSE and prune weak models ────────────────
        print("\n    OOF RMSE per base model:")
        oof_rmses = []
        for col_idx, m in enumerate(self.base_models):
            rmse = np.sqrt(mean_squared_error(y_arr, oof_preds[:, col_idx]))
            oof_rmses.append(rmse)
            print(f"      {m.label:30s}  OOF RMSE = {rmse:,.0f}")

        best_rmse = min(oof_rmses)
        self.kept_models = [
            m for m, r in zip(self.base_models, oof_rmses)
            if r <= best_rmse * self.PRUNE_THRESHOLD
        ]
        pruned = [
            m.label for m, r in zip(self.base_models, oof_rmses)
            if r > best_rmse * self.PRUNE_THRESHOLD
        ]
        if pruned:
            print(f"\n    Pruned (OOF RMSE > {self.PRUNE_THRESHOLD}x best): {pruned}")
        else:
            print("\n    No models pruned — all within threshold")

        kept_indices = [i for i, m in enumerate(self.base_models) if m in self.kept_models]
        oof_stack    = oof_preds[:, kept_indices]

        # ── Step 3: train Ridge meta-learner on OOF stack ─────────────────
        print("\n    Training Ridge meta-learner on OOF stack...")
        self.meta_learner.fit(oof_stack, y_arr)

        # ── Step 4: retrain kept models on full training data ──────────────
        print("    Retraining kept models on full training data...")
        for m in self.kept_models:
            print(f"      {m.label}...")
            m.fit(X_arr, y_arr)

    def calibrate_weights(self, X_val, y_val):
        """Evaluate on the held-out validation set and print diagnostics."""
        print("    Validation RMSE per base model:")
        for m in self.kept_models:
            pred = m.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, pred))
            print(f"      {m.label:30s}  val RMSE = {rmse:,.0f}")

        ens_pred = self.predict(X_val)
        ens_rmse = np.sqrt(mean_squared_error(y_val, ens_pred))
        print(f"\n    {'Ensemble (stacked)':30s}  val RMSE = {ens_rmse:,.0f}")

        print("\n    Meta-learner coefficients (higher = more trusted):")
        for m, coef in zip(self.kept_models, self.meta_learner.coef_):
            print(f"      {m.label:30s}  coef = {coef:.6f}")

    def predict(self, X):
        X_arr = np.array(X)
        stack = np.column_stack([m.predict(X_arr) for m in self.kept_models])
        return self.meta_learner.predict(stack)


# ══════════════════════════════════════════════════════════════════════════════
# 5. EVALUATOR & VISUALISER
# ══════════════════════════════════════════════════════════════════════════════
class ModelEvaluator:

    @staticmethod
    def metrics(y_true, y_pred):
        y_true = np.array(y_true)
        mse = mean_squared_error(y_true, y_pred)
        safe = np.where(y_true != 0, y_true, np.nan)
        return {
            'MAE':  mean_absolute_error(y_true, y_pred),
            'RMSE': np.sqrt(mse),
            'MAPE': np.nanmean(np.abs((y_true - y_pred) / safe)) * 100,
            'R2':   1 - mse / np.var(y_true),
        }

    @staticmethod
    def evaluate_all(y_true, predictions: dict):
        rows = []
        for key, pred in predictions.items():
            m = ModelEvaluator.metrics(y_true, pred)
            m['Model'] = MODEL_LABELS.get(key, key)
            m['key']   = key
            rows.append(m)
        df = pd.DataFrame(rows).set_index('Model')
        return df


class ResultsVisualiser:
    """Generates all post-training comparison charts."""

    # ── 1. Metric comparison bar chart ───────────────────────────────────────
    @staticmethod
    def plot_metric_comparison(metrics_df: pd.DataFrame):
        plot_metrics = ['MAE', 'RMSE', 'MAPE']
        n = len(plot_metrics)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 6))
        fig.suptitle('Model Performance Comparison (Validation Set)',
                     fontsize=15, fontweight='bold', y=1.02)

        keys  = metrics_df['key'].values
        names = metrics_df.index.values
        bar_colors = [PALETTE.get(k, '#888') for k in keys]

        for ax, metric in zip(axes, plot_metrics):
            vals = metrics_df[metric].values
            bars = ax.barh(names, vals, color=bar_colors, height=0.55, edgecolor='white')

            # highlight ensemble
            for bar, key in zip(bars, keys):
                if key == 'ensemble':
                    bar.set_edgecolor('#1a1a1a')
                    bar.set_linewidth(2)

            ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
            ax.set_title(metric, fontsize=12, fontweight='bold')
            ax.set_xlabel(metric)
            ax.invert_yaxis()
            ax.set_xlim(0, max(vals) * 1.18)

        plt.tight_layout()
        plt.savefig('results/plots/comparison_metrics.png', dpi=140, bbox_inches='tight')
        plt.close()
        print("    ✓ Metric comparison chart saved")

    # ── 2. Predicted vs Actual scatter ───────────────────────────────────────
    @staticmethod
    def plot_predicted_vs_actual(y_true, predictions: dict, sample_n=3000):
        keys = list(predictions.keys())
        ncols = min(3, len(keys))
        nrows = (len(keys) + ncols - 1) // ncols

        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
        fig.suptitle('Predicted vs Actual Sales (Validation Set)',
                     fontsize=14, fontweight='bold', y=1.01)
        axes_flat = np.array(axes).flatten()

        rng = np.random.default_rng(42)
        idx = rng.choice(len(y_true), min(sample_n, len(y_true)), replace=False)
        yt  = np.array(y_true)[idx]

        for ax, key in zip(axes_flat, keys):
            yp = np.array(predictions[key])[idx]
            color = PALETTE.get(key, '#888')
            ax.scatter(yt, yp, alpha=0.25, s=8, color=color, rasterized=True)
            lim = max(yt.max(), yp.max())
            ax.plot([0, lim], [0, lim], 'k--', linewidth=1, label='Perfect fit')
            ax.set_title(MODEL_LABELS.get(key, key), fontsize=11, fontweight='bold')
            ax.set_xlabel('Actual Sales')
            ax.set_ylabel('Predicted Sales')
            r2 = 1 - mean_squared_error(yt, yp) / np.var(yt)
            ax.annotate(f'R² = {r2:.3f}', xy=(0.05, 0.92), xycoords='axes fraction',
                        fontsize=10, color=color, fontweight='bold')

        for ax in axes_flat[len(keys):]:
            ax.set_visible(False)

        plt.tight_layout()
        plt.savefig('results/plots/predicted_vs_actual.png', dpi=130, bbox_inches='tight')
        plt.close()
        print("    ✓ Predicted vs Actual chart saved")

    # ── 3. Residual distributions ────────────────────────────────────────────
    @staticmethod
    def plot_residual_distributions(y_true, predictions: dict):
        fig, ax = plt.subplots(figsize=(13, 6))
        y_true = np.array(y_true)

        for key, pred in predictions.items():
            residuals = y_true - np.array(pred)
            color = PALETTE.get(key, '#888')
            lw    = 2.5 if key == 'ensemble' else 1.5
            ax.hist(residuals, bins=80, alpha=0.45 if key != 'ensemble' else 0.7,
                    color=color, label=MODEL_LABELS.get(key, key), density=True,
                    edgecolor='none')
            from scipy.stats import gaussian_kde
            kde = gaussian_kde(residuals)
            xs  = np.linspace(residuals.min(), residuals.max(), 300)
            ax.plot(xs, kde(xs), color=color, linewidth=lw)

        ax.axvline(0, color='black', linestyle='--', linewidth=1.2, label='Zero error')
        ax.set_title('Residual Error Distribution (tighter = better)',
                     fontsize=13, fontweight='bold')
        ax.set_xlabel('Residual (Actual − Predicted)')
        ax.set_ylabel('Density')
        ax.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig('results/plots/residual_distributions.png', dpi=130, bbox_inches='tight')
        plt.close()
        print("    ✓ Residual distribution chart saved")

    # ── 4. Ensemble improvement over each baseline ───────────────────────────
    @staticmethod
    def plot_ensemble_gain(metrics_df: pd.DataFrame):
        ens_rmse = metrics_df.loc[MODEL_LABELS['ensemble'], 'RMSE']
        baselines = {
            row['key']: (name, row['RMSE'])
            for name, row in metrics_df.iterrows()
            if row['key'] != 'ensemble'
        }

        labels = [v[0] for v in baselines.values()]
        gains  = [(v[1] - ens_rmse) / v[1] * 100 for v in baselines.values()]
        colors = [PALETTE.get(k, '#888') for k in baselines.keys()]

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(labels, gains, color=colors, width=0.5, edgecolor='white')
        ax.bar_label(bars, fmt='+%.1f%%', padding=4, fontsize=10, fontweight='bold')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_title('Ensemble RMSE Improvement Over Each Baseline (%)',
                     fontsize=13, fontweight='bold')
        ax.set_ylabel('RMSE Reduction (%)')
        ax.set_ylim(bottom=min(0, min(gains)) * 1.2, top=max(gains) * 1.3)
        plt.tight_layout()
        plt.savefig('results/plots/ensemble_gain.png', dpi=130, bbox_inches='tight')
        plt.close()
        print("    ✓ Ensemble gain chart saved")

    # ── 5. Feature importance ────────────────────────────────────────────────
    @staticmethod
    def plot_feature_importance(rf_model, gbm_model, feature_names, top_n=20):
        rf_imp  = rf_model.feature_importance(feature_names).head(top_n)
        gbm_imp = gbm_model.feature_importance(feature_names).head(top_n)

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle('Top Feature Importances', fontsize=14, fontweight='bold')

        for ax, imp, model_name, color in zip(
            axes,
            [rf_imp, gbm_imp],
            ['Random Forest', 'Gradient Boosting'],
            [PALETTE['rf'], PALETTE['gbm']]
        ):
            ax.barh(imp['feature'][::-1], imp['importance'][::-1],
                    color=color, height=0.7, edgecolor='white')
            ax.set_title(model_name, fontsize=12, fontweight='bold')
            ax.set_xlabel('Importance Score')

        plt.tight_layout()
        plt.savefig('results/plots/feature_importance.png', dpi=130, bbox_inches='tight')
        plt.close()
        print("    ✓ Feature importance chart saved")

    # ── 6. Metrics table ─────────────────────────────────────────────────────
    @staticmethod
    def print_metrics_table(metrics_df: pd.DataFrame):
        display_cols = ['MAE', 'RMSE', 'MAPE', 'R2']
        df = metrics_df[display_cols].copy()

        # ── FIX: find the actual best model by lowest RMSE ────────────────
        best_model_name = metrics_df['RMSE'].idxmin()

        df['MAE']  = df['MAE'].map('{:,.0f}'.format)
        df['RMSE'] = df['RMSE'].map('{:,.0f}'.format)
        df['MAPE'] = df['MAPE'].map('{:.2f}%'.format)
        df['R2']   = df['R2'].map('{:.4f}'.format)

        sep = '─' * 70
        print(f"\n{sep}")
        print(f"  {'MODEL':<30} {'MAE':>8} {'RMSE':>9} {'MAPE':>8} {'R²':>8}")
        print(sep)
        for name, row in df.iterrows():
            marker = '  ◄ best' if name == best_model_name else ''
            print(f"  {name:<30} {row['MAE']:>8} {row['RMSE']:>9} {row['MAPE']:>8} {row['R2']:>8}{marker}")
        print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# 6. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
class RetailSalesForecastingPipeline:

    def __init__(self):
        self.processor  = RetailSalesDataProcessor()
        self.eda        = RetailSalesEDA()
        self.evaluator  = ModelEvaluator()
        self.visualiser = ResultsVisualiser()
        self.ensemble   = None
        self.results    = {}

    def run(self, train_path, test_path, store_path,
            run_eda=True, create_lag=True, create_rolling=True):

        print("\n" + "═" * 60)
        print("  STEP 1 — LOAD & MERGE")
        print("═" * 60)
        datasets = self.processor.load_data(train_path, test_path, store_path)
        datasets = self.processor.merge_store_data(datasets)

        # Create date features before EDA
        datasets['train'] = self.processor.convert_date_features(datasets['train'])
        datasets['test']  = self.processor.convert_date_features(datasets['test'])

        if run_eda:
            print("\n" + "═" * 60)
            print("  STEP 2 — EXPLORATORY DATA ANALYSIS")
            print("═" * 60)
            self.eda.generate_eda_report(datasets)

        print("\n" + "═" * 60)
        print("  STEP 3 — FEATURE ENGINEERING & PREPROCESSING")
        print("═" * 60)
        processed     = self.processor.preprocess_data(datasets, create_lag, create_rolling)
        modeling_data = self.processor.prepare_modeling_data(processed)

        X_train = modeling_data['X_train']
        y_train = modeling_data['y_train']
        X_val   = modeling_data['X_val']
        y_val   = modeling_data['y_val']
        X_test  = modeling_data['X_test']
        feat    = modeling_data['feature_columns']

        print("\n" + "═" * 60)
        print("  STEP 4 — TRAINING BASE MODELS + STACKING ENSEMBLE")
        print("═" * 60)
        ridge = RidgeModel(alpha=10.0)
        rf    = RandomForestModel(n_estimators=100, max_depth=12)
        gbm   = GradientBoostingModel(n_estimators=200, learning_rate=0.05)

        base_models = [ridge, rf, gbm]
        if XGBOOST_AVAILABLE:
            xgb = XGBoostModel(n_estimators=300, learning_rate=0.05)
            base_models.append(xgb)
        else:
            print("    (XGBoost not installed — skipping XGB)")

        self.ensemble = StackingEnsemble()
        for m in base_models:
            self.ensemble.add_model(m)

        self.ensemble.fit(X_train, y_train)

        print("\n" + "═" * 60)
        print("  STEP 5 — ENSEMBLE DIAGNOSTICS (on validation set)")
        print("═" * 60)
        self.ensemble.calibrate_weights(X_val, y_val)

        print("\n" + "═" * 60)
        print("  STEP 6 — EVALUATION")
        print("═" * 60)
        val_predictions = {m.name: m.predict(X_val) for m in self.ensemble.kept_models}
        val_predictions['ensemble'] = self.ensemble.predict(X_val)

        metrics_df = self.evaluator.evaluate_all(y_val, val_predictions)
        self.visualiser.print_metrics_table(metrics_df)

        metrics_df.drop(columns=['key']).to_csv('results/metrics.csv')
        print("\n    ✓ Metrics saved to results/metrics.csv")

        print("\n" + "═" * 60)
        print("  STEP 7 — GENERATING VISUALISATIONS")
        print("═" * 60)
        self.visualiser.plot_metric_comparison(metrics_df)
        self.visualiser.plot_predicted_vs_actual(y_val, val_predictions)
        self.visualiser.plot_residual_distributions(y_val, val_predictions)
        self.visualiser.plot_ensemble_gain(metrics_df)
        self.visualiser.plot_feature_importance(rf, gbm, feat)

        print("\n" + "═" * 60)
        print("  STEP 8 — GENERATING SUBMISSION")
        print("═" * 60)
        test_preds = self.ensemble.predict(X_test)
        submission = pd.DataFrame({
            'Id':    modeling_data['test_df'].index,
            'Sales': test_preds
        })
        submission.to_csv('results/submission.csv', index=False)
        print("    ✓ submission.csv saved to results/")

        self.results = {
            'modeling_data':   modeling_data,
            'val_predictions': val_predictions,
            'metrics':         metrics_df,
        }
        return self.results

    def print_summary(self):
        if not self.results:
            return
        md = self.results['modeling_data']
        print("\n" + "═" * 60)
        print("  PIPELINE COMPLETE")
        print("═" * 60)
        print(f"  Training samples  : {len(md['X_train']):,}")
        print(f"  Validation samples: {len(md['X_val']):,}")
        print(f"  Test samples      : {len(md['X_test']):,}")
        print(f"  Features used     : {len(md['feature_columns'])}")
        print(f"\n  Outputs in results/")
        print(f"    plots/           — {len(os.listdir('results/plots'))} charts")
        print(f"    metrics.csv      — model comparison table")
        print(f"    submission.csv   — final ensemble predictions")
        print("═" * 60)


# ══════════════════════════════════════════════════════════════════════════════
# 7. ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("═" * 60)
    print("  ROSSMANN STORE SALES FORECASTING")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
    print("═" * 60)

    missing = [f for f in ['train.csv', 'test.csv', 'store.csv'] if not os.path.exists(f)]
    if missing:
        print(f"\n  ERROR — missing data files: {missing}")
        return

    pipeline = RetailSalesForecastingPipeline()
    pipeline.run('train.csv', 'test.csv', 'store.csv',
                 run_eda=True, create_lag=True, create_rolling=True)
    pipeline.print_summary()


def run_quick_test():
    """Smoke-test with 5 000 rows, no lag/rolling features."""
    print("═" * 60)
    print("  QUICK TEST MODE")
    print("═" * 60)
    processor = RetailSalesDataProcessor()
    datasets  = processor.load_data('train.csv', 'test.csv', 'store.csv')
    datasets  = processor.merge_store_data(datasets)
    datasets['train'] = datasets['train'].sample(n=min(5000, len(datasets['train'])), random_state=42)
    processed = processor.preprocess_data(datasets, create_lag=False, create_rolling=False)
    md = processor.prepare_modeling_data(processed)
    print(f"\n  ✓ Quick test passed — processed {len(md['X_train']):,} train rows, "
          f"{len(md['X_val']):,} val rows.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rossmann Sales Forecasting')
    parser.add_argument('--quick-test', action='store_true', help='Smoke-test with 5k rows')
    args = parser.parse_args()

    if args.quick_test:
        run_quick_test()
    else:
        main()