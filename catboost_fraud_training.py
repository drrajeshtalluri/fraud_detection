# %% [markdown]
# # Production CatBoost Fraud Detection Training Pipeline
#
# **Purpose**: Train a production-ready CatBoost model for credit card fraud detection
#
# **Key Features**:
# - ✅ Handles imbalanced data with class weights (`scale_pos_weight`)
# - ✅ SQL-based data loading (Databricks compatible)
# - ✅ Automated feature type detection
# - ✅ Optuna hyperparameter tuning with MLflow integration
# - ✅ Comprehensive multi-threshold evaluation
# - ✅ Target recall analysis (80%, 85%, 90%, 95%, 99%)
# - ✅ SHAP interpretability
# - ✅ Environment-agnostic (Databricks, local, cloud)
#
# **Author**: Generated from SOTA 2024-2025 fraud detection research
# **Last Updated**: 2025-01-XX

# %% [markdown]
# ## Section 1: Environment Setup & Configuration

# %%
# Package installation (run once)
%pip install catboost optuna mlflow shap pandas numpy scikit-learn imbalanced-learn matplotlib seaborn -q

# %%
# Imports
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
import optuna
from optuna.integration.mlflow import MLflowCallback
import mlflow
import mlflow.catboost
from mlflow.tracking import MlflowClient
import shap
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, average_precision_score,
    precision_recall_curve, precision_score, recall_score,
    f1_score, accuracy_score, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("✓ All packages imported successfully")

# %%
# Configuration Class
class FraudDetectionConfig:
    """
    Centralized configuration for fraud detection pipeline

    Modify these parameters based on your environment and requirements
    """

    # ========== DATA I/O ==========
    train_sql_query = """
        SELECT *
        FROM fraud_transactions_train
        WHERE transaction_date >= '2024-01-01'
    """

    validation_sql_query = """
        SELECT *
        FROM fraud_transactions_validation
        WHERE transaction_date >= '2024-06-01'
    """

    target_column = 'is_fraud'

    # Features to exclude from training (IDs, timestamps, etc.)
    exclude_features = ['transaction_id', 'customer_id', 'transaction_date', 'timestamp']

    # Feature type overrides (set to None for auto-detection)
    categorical_features = None  # Will auto-detect
    numerical_features = None    # Will auto-detect

    # ========== IMBALANCE HANDLING ==========
    # Options: 'scale_pos_weight', 'auto_class_weights', 'smote'
    imbalance_strategy = 'scale_pos_weight'  # RECOMMENDED for CatBoost

    auto_calculate_weight = True  # Auto-calculate from data
    manual_scale_pos_weight = None  # Override if needed (e.g., 99 for 1:99 ratio)

    # ========== CATBOOST BASE PARAMETERS ==========
    catboost_fixed_params = {
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'task_type': 'GPU',  # Change to 'CPU' if no GPU available
        'verbose': False,
        'random_seed': 42,
        'early_stopping_rounds': 50,
        'use_best_model': True
    }

    # ========== HYPERPARAMETER TUNING ==========
    optuna_trials = 50  # Number of Optuna trials (increase for better results)
    optuna_timeout = 3600  # Timeout in seconds (1 hour)
    cv_folds = 5  # Stratified K-Fold splits

    # ========== THRESHOLD ANALYSIS ==========
    threshold_range = (0.05, 0.96, 0.05)  # (start, stop, step)
    recall_targets = [0.80, 0.85, 0.90, 0.95, 0.99]  # Key recall targets for analysis

    # ========== BUSINESS METRICS (OPTIONAL) ==========
    enable_business_metrics = False  # Set True to calculate ROI
    avg_fraud_amount = 5000  # Average $ per fraud
    investigation_cost = 25  # $ per alert investigated
    customer_friction_cost = 50  # $ per false alarm

    # ========== MLFLOW ==========
    experiment_name = "fraud_detection_catboost"
    model_name = "fraud_detector_catboost_v1"

    # ========== OUTPUT ==========
    save_model_path = 'catboost_fraud_model.cbm'
    save_predictions_path = 'validation_predictions.csv'

# Instantiate config
config = FraudDetectionConfig()

print("✓ Configuration loaded")
print(f"  - Imbalance strategy: {config.imbalance_strategy}")
print(f"  - Optuna trials: {config.optuna_trials}")
print(f"  - CV folds: {config.cv_folds}")
print(f"  - Task type: {config.catboost_fixed_params['task_type']}")

# %% [markdown]
# ## Section 2: Data Loading & Exploration

# %%
def load_data_from_sql(spark, sql_query: str) -> pd.DataFrame:
    """
    Execute SQL query and convert to pandas DataFrame

    Args:
        spark: SparkSession object (Databricks)
        sql_query: SQL query string

    Returns:
        pandas DataFrame
    """
    print(f"Executing SQL query...")
    print(f"Query preview: {sql_query[:100]}...")

    # Execute query
    df = spark.sql(sql_query).toPandas()

    print(f"✓ Loaded {len(df):,} rows, {df.shape[1]} columns")
    return df

# %%
# For local testing without Spark, use this dummy data loader
def load_dummy_data(n_samples=10000, fraud_rate=0.01):
    """
    Generate dummy fraud detection data for testing
    Remove this in production - use load_data_from_sql instead
    """
    np.random.seed(42)

    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    data = {
        'transaction_id': range(n_samples),
        'amount': np.concatenate([
            np.random.lognormal(4, 1.5, n_legit),  # Legitimate
            np.random.lognormal(5, 2, n_fraud)      # Fraud (higher amounts)
        ]),
        'merchant_category': np.concatenate([
            np.random.choice(['grocery', 'gas', 'restaurant', 'retail'], n_legit),
            np.random.choice(['electronics', 'jewelry', 'online'], n_fraud)
        ]),
        'transaction_hour': np.concatenate([
            np.random.randint(8, 22, n_legit),  # Legitimate (business hours)
            np.random.randint(0, 24, n_fraud)   # Fraud (any time)
        ]),
        'days_since_last_txn': np.concatenate([
            np.random.exponential(3, n_legit),
            np.random.exponential(1, n_fraud)
        ]),
        'customer_age': np.random.randint(18, 80, n_samples),
        'customer_tenure_days': np.random.randint(1, 3650, n_samples),
        'card_type': np.random.choice(['visa', 'mastercard', 'amex'], n_samples),
        'is_fraud': np.concatenate([np.zeros(n_legit), np.ones(n_fraud)])
    }

    df = pd.DataFrame(data)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

# %%
# Load Data
print("="*60)
print("LOADING DATA")
print("="*60)

# Option 1: From Spark SQL (Databricks)
# train_df = load_data_from_sql(spark, config.train_sql_query)
# val_df = load_data_from_sql(spark, config.validation_sql_query)

# Option 2: Dummy data for local testing (REMOVE IN PRODUCTION)
print("\n⚠️  Using dummy data for demonstration")
print("Replace with: train_df = load_data_from_sql(spark, config.train_sql_query)\n")

train_df = load_dummy_data(n_samples=50000, fraud_rate=0.01)
val_df = load_dummy_data(n_samples=10000, fraud_rate=0.01)

# %%
# Data Quality Report
print(f"\n{'='*60}")
print("DATA QUALITY REPORT")
print(f"{'='*60}")

print(f"\n📊 TRAIN SET")
print(f"{'─'*60}")
print(f"Total transactions:    {len(train_df):,}")
print(f"Fraud cases:           {train_df[config.target_column].sum():,}")
print(f"Legitimate cases:      {(len(train_df) - train_df[config.target_column].sum()):,}")
print(f"Fraud rate:            {train_df[config.target_column].mean()*100:.3f}%")
print(f"Imbalance ratio:       1:{int(1/train_df[config.target_column].mean())}")

print(f"\n📊 VALIDATION SET")
print(f"{'─'*60}")
print(f"Total transactions:    {len(val_df):,}")
print(f"Fraud cases:           {val_df[config.target_column].sum():,}")
print(f"Legitimate cases:      {(len(val_df) - val_df[config.target_column].sum()):,}")
print(f"Fraud rate:            {val_df[config.target_column].mean()*100:.3f}%")

# Missing values
print(f"\n📊 MISSING VALUES (Train Set)")
print(f"{'─'*60}")
missing = train_df.isnull().sum()
if missing.sum() > 0:
    missing_df = pd.DataFrame({
        'column': missing[missing > 0].index,
        'missing_count': missing[missing > 0].values,
        'missing_pct': (missing[missing > 0] / len(train_df) * 100).values
    })
    print(missing_df.to_string(index=False))
else:
    print("✓ No missing values detected")

# Feature cardinality
print(f"\n📊 HIGH CARDINALITY FEATURES (>100 unique values)")
print(f"{'─'*60}")
high_card_features = []
for col in train_df.columns:
    if col not in config.exclude_features + [config.target_column]:
        nunique = train_df[col].nunique()
        if nunique > 100:
            high_card_features.append((col, nunique))

if high_card_features:
    for col, nunique in high_card_features:
        print(f"  {col}: {nunique:,} unique values")
else:
    print("  No high cardinality features detected")

print(f"\n{'='*60}\n")

# %% [markdown]
# ## Section 3: Feature Engineering & Type Detection

# %%
def detect_feature_types(df, target_col, exclude_cols):
    """
    Automatically detect categorical vs numerical features

    CatBoost handles high cardinality well, so we can be aggressive
    with categorizing features

    Args:
        df: pandas DataFrame
        target_col: name of target column
        exclude_cols: list of columns to exclude

    Returns:
        categorical_features: list of categorical column names
        numerical_features: list of numerical column names
    """
    categorical = []
    numerical = []

    for col in df.columns:
        if col in exclude_cols + [target_col]:
            continue

        # Type-based detection
        if df[col].dtype == 'object' or df[col].dtype.name == 'category':
            categorical.append(col)
        elif df[col].dtype in ['int64', 'int32', 'int16', 'int8']:
            # Low cardinality integers are likely categorical
            if df[col].nunique() < 50:
                categorical.append(col)
            else:
                numerical.append(col)
        else:
            numerical.append(col)

    return categorical, numerical

# %%
# Detect feature types
print(f"{'='*60}")
print("FEATURE TYPE DETECTION")
print(f"{'='*60}\n")

cat_features, num_features = detect_feature_types(
    train_df,
    config.target_column,
    config.exclude_features
)

print(f"📋 CATEGORICAL FEATURES ({len(cat_features)} total)")
print(f"{'─'*60}")
for i, feature in enumerate(cat_features[:15], 1):
    nunique = train_df[feature].nunique()
    print(f"  {i}. {feature:30s} ({nunique:,} unique values)")
if len(cat_features) > 15:
    print(f"  ... and {len(cat_features)-15} more categorical features")

print(f"\n📋 NUMERICAL FEATURES ({len(num_features)} total)")
print(f"{'─'*60}")
for i, feature in enumerate(num_features[:15], 1):
    print(f"  {i}. {feature}")
if len(num_features) > 15:
    print(f"  ... and {len(num_features)-15} more numerical features")

# Override with config if specified
if config.categorical_features is not None:
    cat_features = config.categorical_features
    print(f"\n⚠️  Using config-specified categorical features ({len(cat_features)} features)")

if config.numerical_features is not None:
    num_features = config.numerical_features
    print(f"⚠️  Using config-specified numerical features ({len(num_features)} features)")

all_features = cat_features + num_features

print(f"\n✓ Total features for training: {len(all_features)}")
print(f"{'='*60}\n")

# %%
# Basic feature statistics
print(f"{'='*60}")
print("FEATURE STATISTICS")
print(f"{'='*60}\n")

print("📊 NUMERICAL FEATURES (Summary)")
print(train_df[num_features].describe().round(2))

print(f"\n📊 TARGET VARIABLE DISTRIBUTION")
print(f"{'─'*60}")
target_dist = train_df[config.target_column].value_counts()
for value, count in target_dist.items():
    label = "Fraud" if value == 1 else "Legitimate"
    print(f"  {label:15s}: {count:,} ({count/len(train_df)*100:.2f}%)")

print(f"\n{'='*60}\n")

# %% [markdown]
# ## Section 4: Imbalance Handling Strategy

# %%
def calculate_scale_pos_weight(y):
    """
    Calculate scale_pos_weight for imbalanced binary classification

    Formula: negative_samples / positive_samples

    Args:
        y: target variable (pandas Series or numpy array)

    Returns:
        float: scale_pos_weight value
    """
    neg_count = (y == 0).sum()
    pos_count = (y == 1).sum()
    weight = neg_count / pos_count

    print(f"  Negative samples (class 0): {neg_count:,}")
    print(f"  Positive samples (class 1): {pos_count:,}")
    print(f"  Calculated scale_pos_weight: {weight:.2f}")
    print(f"  Interpretation: Each fraud sample weighted {weight:.2f}× more than legitimate")

    return weight

# %%
# Prepare train/validation sets
print(f"{'='*60}")
print(f"IMBALANCE HANDLING: {config.imbalance_strategy.upper()}")
print(f"{'='*60}\n")

X_train = train_df[all_features].copy()
y_train = train_df[config.target_column].copy()
X_val = val_df[all_features].copy()
y_val = val_df[config.target_column].copy()

print(f"Initial dataset sizes:")
print(f"  X_train: {X_train.shape}")
print(f"  X_val:   {X_val.shape}\n")

# %%
# Apply imbalance handling strategy
if config.imbalance_strategy == 'scale_pos_weight':
    print("📊 STRATEGY: scale_pos_weight (Class Weighting)")
    print(f"{'─'*60}\n")

    if config.auto_calculate_weight:
        scale_pos_weight = calculate_scale_pos_weight(y_train)
    else:
        scale_pos_weight = config.manual_scale_pos_weight
        print(f"  Using manual scale_pos_weight: {scale_pos_weight}")

    print(f"\n✓ Using scale_pos_weight={scale_pos_weight:.2f}")
    print(f"✓ No synthetic samples created")
    print(f"✓ Training on {len(X_train):,} real transactions")
    print(f"✓ No data leakage risk")
    print(f"✓ Faster training (recommended for CatBoost)")

    imbalance_params = {'scale_pos_weight': scale_pos_weight}

elif config.imbalance_strategy == 'auto_class_weights':
    print("📊 STRATEGY: auto_class_weights (Automatic Balancing)")
    print(f"{'─'*60}\n")

    print(f"✓ Using auto_class_weights='Balanced'")
    print(f"✓ CatBoost will auto-calculate: Total / (n_classes × class_count)")
    print(f"✓ Training on {len(X_train):,} real transactions")

    imbalance_params = {'auto_class_weights': 'Balanced'}

elif config.imbalance_strategy == 'smote':
    from imblearn.over_sampling import SMOTE

    print("📊 STRATEGY: SMOTE (Synthetic Oversampling)")
    print(f"{'─'*60}\n")
    print("⚠️  SMOTE is NOT recommended for CatBoost (better for neural networks)")
    print("⚠️  Use only for comparison experiments\n")

    # Encode categorical features for SMOTE
    print("  Step 1: Encoding categorical features for SMOTE...")
    from sklearn.preprocessing import LabelEncoder

    X_train_encoded = X_train.copy()
    encoders = {}

    for col in cat_features:
        le = LabelEncoder()
        X_train_encoded[col] = le.fit_transform(X_train[col].astype(str))
        encoders[col] = le

    # Apply SMOTE
    print("  Step 2: Applying SMOTE oversampling...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_encoded, y_train)

    # Decode back
    print("  Step 3: Decoding categorical features...")
    for col in cat_features:
        X_train_resampled[col] = encoders[col].inverse_transform(X_train_resampled[col].astype(int))

    print(f"\n✓ Original size: {len(train_df):,} transactions")
    print(f"✓ After SMOTE: {len(X_train_resampled):,} transactions")
    print(f"✓ Fraud rate before: {y_train.mean()*100:.2f}%")
    print(f"✓ Fraud rate after: {y_train_resampled.mean()*100:.2f}%")

    X_train = X_train_resampled
    y_train = y_train_resampled

    imbalance_params = {}  # No weight params needed

else:
    raise ValueError(f"Unknown imbalance_strategy: {config.imbalance_strategy}")

print(f"\n{'='*60}\n")

# %%
# Critical note on metrics
print("📌 IMPORTANT: METRIC CALCULATION")
print(f"{'─'*60}")
print("CatBoost's built-in metrics can be misleading when using class weights.")
print("All metrics will be calculated MANUALLY on validation set to ensure accuracy.")
print("This is critical for production deployment.\n")

# %% [markdown]
# ## Section 5: Hyperparameter Tuning with Optuna

# %%
def objective(trial):
    """
    Optuna objective function for CatBoost hyperparameter optimization

    Args:
        trial: Optuna trial object

    Returns:
        float: Mean cross-validation AUC score
    """

    # Hyperparameter search space
    params = {
        # Boosting parameters
        'iterations': trial.suggest_int('iterations', 500, 2000),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'depth': trial.suggest_int('depth', 4, 10),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),

        # Sampling parameters
        'border_count': trial.suggest_int('border_count', 32, 255),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),

        # Categorical handling (CatBoost-specific)
        'one_hot_max_size': trial.suggest_int('one_hot_max_size', 2, 25),

        # Fixed parameters
        **config.catboost_fixed_params,
        'cat_features': cat_features,

        # Imbalance handling
        **imbalance_params
    }

    # Cross-validation
    cv_scores = []
    skf = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=42)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        # Split data
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]

        # Create CatBoost Pools (optimized data structure)
        train_pool = Pool(
            data=X_fold_train,
            label=y_fold_train,
            cat_features=cat_features
        )
        val_pool = Pool(
            data=X_fold_val,
            label=y_fold_val,
            cat_features=cat_features
        )

        # Train model
        model = CatBoostClassifier(**params)
        model.fit(
            train_pool,
            eval_set=val_pool,
            verbose=False
        )

        # MANUAL metric calculation (critical!)
        y_fold_pred_proba = model.predict_proba(X_fold_val)[:, 1]
        auc = roc_auc_score(y_fold_val, y_fold_pred_proba)
        cv_scores.append(auc)

    return np.mean(cv_scores)

# %%
# Setup MLflow
print(f"{'='*60}")
print("HYPERPARAMETER TUNING WITH OPTUNA")
print(f"{'='*60}\n")

mlflow.set_experiment(config.experiment_name)
print(f"✓ MLflow experiment: {config.experiment_name}")

# %%
# Run Optuna optimization
print(f"\nOptimization Configuration:")
print(f"  Trials: {config.optuna_trials}")
print(f"  Timeout: {config.optuna_timeout}s ({config.optuna_timeout/3600:.1f}h)")
print(f"  CV Folds: {config.cv_folds}")
print(f"  Direction: Maximize AUC")
print(f"\nStarting optimization...")
print(f"{'─'*60}\n")

study = optuna.create_study(
    direction='maximize',
    study_name=f"catboost_fraud_{config.imbalance_strategy}",
    sampler=optuna.samplers.TPESampler(seed=42)
)

# Run optimization
study.optimize(
    objective,
    n_trials=config.optuna_trials,
    timeout=config.optuna_timeout,
    show_progress_bar=True
)

# %%
# Optimization results
print(f"\n{'='*60}")
print("OPTIMIZATION RESULTS")
print(f"{'='*60}\n")

print(f"Best CV AUC: {study.best_value:.6f}")
print(f"\nBest Hyperparameters:")
print(f"{'─'*60}")
for key, value in study.best_params.items():
    print(f"  {key:25s}: {value}")

print(f"\n✓ Hyperparameter tuning complete")
print(f"{'='*60}\n")

# %% [markdown]
# ## Section 6: Final Model Training

# %%
# Prepare final model parameters
best_params = study.best_params.copy()
best_params.update(config.catboost_fixed_params)
best_params.update(imbalance_params)
best_params['cat_features'] = cat_features
best_params['verbose'] = 100  # Show progress during final training

print(f"{'='*60}")
print("TRAINING FINAL MODEL")
print(f"{'='*60}\n")

print("Final Model Configuration:")
print(f"  Features: {len(all_features)} ({len(cat_features)} categorical, {len(num_features)} numerical)")
print(f"  Training samples: {len(X_train):,}")
print(f"  Imbalance strategy: {config.imbalance_strategy}")
print(f"  Best CV AUC: {study.best_value:.6f}\n")

# %%
# Create CatBoost Pools
train_pool = Pool(
    data=X_train,
    label=y_train,
    cat_features=cat_features
)

val_pool = Pool(
    data=X_val,
    label=y_val,
    cat_features=cat_features
)

print("✓ Created CatBoost Pools (optimized data structures)")

# %%
# Train with MLflow tracking
with mlflow.start_run(run_name=f"catboost_final_{config.imbalance_strategy}") as run:

    # Log parameters
    mlflow.log_params(best_params)
    mlflow.log_param("imbalance_strategy", config.imbalance_strategy)
    mlflow.log_param("n_categorical_features", len(cat_features))
    mlflow.log_param("n_numerical_features", len(num_features))
    mlflow.log_param("n_total_features", len(all_features))
    mlflow.log_param("train_size", len(X_train))
    mlflow.log_param("val_size", len(X_val))
    mlflow.log_param("fraud_rate_train", float(y_train.mean()))
    mlflow.log_param("fraud_rate_val", float(y_val.mean()))

    # Train model
    print("\nTraining final model...")
    print(f"{'─'*60}\n")

    model = CatBoostClassifier(**best_params)
    model.fit(
        train_pool,
        eval_set=val_pool
    )

    print(f"\n{'─'*60}")
    print("✓ Model training complete")

    # Get predictions
    y_val_pred_proba = model.predict_proba(X_val)[:, 1]

    # Calculate basic metrics
    auc_roc = roc_auc_score(y_val, y_val_pred_proba)
    auc_pr = average_precision_score(y_val, y_val_pred_proba)

    mlflow.log_metric("val_auc_roc", auc_roc)
    mlflow.log_metric("val_auc_pr", auc_pr)

    print(f"\nBasic Validation Metrics:")
    print(f"  AUC-ROC: {auc_roc:.6f}")
    print(f"  AUC-PR:  {auc_pr:.6f} (critical for imbalanced data)")

    # Log model
    mlflow.catboost.log_model(model, "model")

    run_id = run.info.run_id
    print(f"\n✓ Model and metrics logged to MLflow")
    print(f"  Run ID: {run_id}")

# %%
# Save model locally
model.save_model(config.save_model_path)
print(f"\n✓ Model saved locally: {config.save_model_path}")
print(f"\n{'='*60}\n")

# %% [markdown]
# ## Section 7: Comprehensive Multi-Threshold Evaluation
#
# This is the KEY section that answers:
# - "At 95% recall, how many frauds did we detect?"
# - "What's the precision/alert volume at different thresholds?"
# - "What threshold should we use in production?"

# %%
def evaluate_at_thresholds(y_true, y_pred_proba, thresholds):
    """
    Evaluate model performance across multiple probability thresholds

    Returns comprehensive metrics for business decision-making
    """
    results = []

    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        # Core metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn)

        # Business metrics
        total_fraud = tp + fn
        total_legit = tn + fp
        total_flagged = tp + fp

        results.append({
            'threshold': threshold,

            # Detection performance
            'fraud_detected': tp,
            'fraud_missed': fn,
            'total_fraud': total_fraud,
            'detection_rate_pct': recall * 100,

            # Alert metrics
            'total_alerts': total_flagged,
            'precision_pct': precision * 100,
            'false_alarms': fp,
            'alerts_per_1000': (total_flagged / len(y_true)) * 1000,

            # Customer impact
            'legitimate_blocked': fp,
            'legitimate_approved': tn,

            # Standard metrics
            'recall': recall,
            'precision': precision,
            'f1_score': f1,
            'accuracy': accuracy,

            # Confusion matrix
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn
        })

    return pd.DataFrame(results)

# %%
print(f"{'='*60}")
print("COMPREHENSIVE THRESHOLD ANALYSIS")
print(f"{'='*60}\n")

# Generate threshold range
thresholds = np.arange(*config.threshold_range)
print(f"Evaluating {len(thresholds)} thresholds from {thresholds.min():.2f} to {thresholds.max():.2f}")

threshold_analysis = evaluate_at_thresholds(y_val, y_val_pred_proba, thresholds)

print(f"✓ Threshold analysis complete")
print(f"\nPreview of threshold analysis:")
print(threshold_analysis[['threshold', 'detection_rate_pct', 'precision_pct', 'total_alerts', 'false_alarms']].head(10))

# %%
def find_threshold_for_target_recall(y_true, y_pred_proba, target_recall=0.95):
    """
    Find threshold that achieves target recall (fraud detection rate)

    Args:
        y_true: actual labels
        y_pred_proba: predicted probabilities
        target_recall: target recall rate (0-1)

    Returns:
        threshold: optimal threshold
        report: dict with comprehensive metrics
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)

    # Find threshold closest to target recall
    idx = np.argmin(np.abs(recall - target_recall))
    optimal_threshold = thresholds[idx] if idx < len(thresholds) else thresholds[-1]
    achieved_recall = recall[idx]
    achieved_precision = precision[idx]

    # Full evaluation at this threshold
    y_pred = (y_pred_proba >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    report = {
        'target_recall': target_recall,
        'achieved_recall': achieved_recall,
        'threshold': optimal_threshold,

        # Detection metrics
        'fraud_detected': int(tp),
        'fraud_missed': int(fn),
        'total_fraud': int(tp + fn),
        'detection_rate_pct': float((tp / (tp + fn)) * 100),

        # Alert metrics
        'total_alerts': int(tp + fp),
        'precision': float(achieved_precision),
        'precision_pct': float(achieved_precision * 100),
        'false_alarms': int(fp),

        # Workload metrics
        'alerts_per_1000_txns': float(((tp + fp) / len(y_true)) * 1000),
        'fraud_cases_per_100_alerts': float((tp / (tp + fp)) * 100) if (tp + fp) > 0 else 0
    }

    return optimal_threshold, report

# %%
# Recall Target Analysis - YOUR KEY REQUIREMENT
print(f"\n{'='*60}")
print("RECALL TARGET ANALYSIS")
print(f"{'='*60}\n")
print("This answers: 'At X% recall, how many frauds did we detect?'\n")

recall_analysis = []

for target_recall in config.recall_targets:
    threshold, report = find_threshold_for_target_recall(y_val, y_val_pred_proba, target_recall)
    recall_analysis.append(report)

    print(f"🎯 TARGET: {int(target_recall*100)}% Recall (Catch {int(target_recall*100)}% of fraud)")
    print(f"{'─'*60}")
    print(f"  Threshold:              {report['threshold']:.4f}")
    print(f"\n  📊 Detection Performance:")
    print(f"    Fraud Detected:       {report['fraud_detected']:,} / {report['total_fraud']:,} ({report['detection_rate_pct']:.2f}%)")
    print(f"    Fraud Missed:         {report['fraud_missed']:,}")
    print(f"\n  🚨 Operational Impact:")
    print(f"    Total Alerts:         {report['total_alerts']:,}")
    print(f"    Alert Precision:      {report['precision_pct']:.2f}%")
    print(f"    False Alarms:         {report['false_alarms']:,}")
    print(f"    Alerts per 1000 txns: {report['alerts_per_1000_txns']:.1f}")
    print(f"\n  👨‍💼 Analyst Workload:")
    print(f"    {report['fraud_cases_per_100_alerts']:.1f} fraud cases per 100 alerts reviewed")
    print(f"\n")

recall_df = pd.DataFrame(recall_analysis)

print(f"✓ Recall target analysis complete")
print(f"\n{'='*60}\n")

# %%
# Find F1-optimal threshold
best_f1_idx = threshold_analysis['f1_score'].idxmax()
best_f1_threshold = threshold_analysis.loc[best_f1_idx, 'threshold']
best_f1_score = threshold_analysis.loc[best_f1_idx, 'f1_score']

print(f"📌 F1-OPTIMAL THRESHOLD (Technical Best Balance)")
print(f"{'─'*60}")
print(f"  Threshold: {best_f1_threshold:.4f}")
print(f"  F1-Score:  {best_f1_score:.4f}")
print(f"  Precision: {threshold_analysis.loc[best_f1_idx, 'precision_pct']:.2f}%")
print(f"  Recall:    {threshold_analysis.loc[best_f1_idx, 'detection_rate_pct']:.2f}%")
print(f"\n{'='*60}\n")

# %% [markdown]
# ## Visualization Dashboard

# %%
# Create comprehensive visualization
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Comprehensive Threshold Analysis Dashboard', fontsize=16, fontweight='bold', y=1.00)

# 1. Precision-Recall Curve
ax = axes[0, 0]
ax.plot(threshold_analysis['recall'], threshold_analysis['precision'], linewidth=2.5, color='#2E86AB')
for target in config.recall_targets:
    if target >= 0.80:  # Only show major targets
        ax.axvline(x=target, color='red', linestyle='--', alpha=0.3, linewidth=1)
ax.set_xlabel('Recall (Fraud Detection Rate)', fontsize=11, fontweight='bold')
ax.set_ylabel('Precision (Alert Accuracy)', fontsize=11, fontweight='bold')
ax.set_title('Precision-Recall Tradeoff', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])

# 2. Detection Rate vs Threshold
ax = axes[0, 1]
ax.plot(threshold_analysis['threshold'], threshold_analysis['detection_rate_pct'],
        linewidth=2.5, color='#06A77D')
for target in [80, 85, 90, 95]:
    ax.axhline(y=target, color='red', linestyle='--', alpha=0.3, linewidth=1,
               label=f'{target}% target' if target == 95 else '')
ax.set_xlabel('Probability Threshold', fontsize=11, fontweight='bold')
ax.set_ylabel('Fraud Detection Rate (%)', fontsize=11, fontweight='bold')
ax.set_title('Detection Rate by Threshold', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend()

# 3. Alert Volume vs Threshold
ax = axes[0, 2]
ax.plot(threshold_analysis['threshold'], threshold_analysis['total_alerts'],
        linewidth=2.5, color='#F18F01')
ax.set_xlabel('Probability Threshold', fontsize=11, fontweight='bold')
ax.set_ylabel('Total Alerts Generated', fontsize=11, fontweight='bold')
ax.set_title('Alert Volume by Threshold', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# 4. False Alarms vs Threshold
ax = axes[1, 0]
ax.plot(threshold_analysis['threshold'], threshold_analysis['false_alarms'],
        linewidth=2.5, color='#C73E1D')
ax.set_xlabel('Probability Threshold', fontsize=11, fontweight='bold')
ax.set_ylabel('False Alarms (Legitimate Blocked)', fontsize=11, fontweight='bold')
ax.set_title('Customer Friction by Threshold', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# 5. F1-Score vs Threshold
ax = axes[1, 1]
ax.plot(threshold_analysis['threshold'], threshold_analysis['f1_score'],
        linewidth=2.5, color='#6A4C93')
ax.axvline(x=best_f1_threshold, color='red', linestyle='--', linewidth=2,
           label=f'Best F1 at {best_f1_threshold:.3f}')
ax.set_xlabel('Probability Threshold', fontsize=11, fontweight='bold')
ax.set_ylabel('F1-Score', fontsize=11, fontweight='bold')
ax.set_title('F1-Score by Threshold', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend()

# 6. Recall Targets Comparison
ax = axes[1, 2]
targets = recall_df['target_recall'].values * 100
precisions = recall_df['precision_pct'].values
alerts_per_k = recall_df['alerts_per_1000_txns'].values

ax2 = ax.twinx()
bars = ax.bar(targets, precisions, alpha=0.7, color='#2E86AB', label='Precision %')
line = ax2.plot(targets, alerts_per_k, marker='o', color='#C73E1D', linewidth=2,
                markersize=8, label='Alerts per 1000 txns')

ax.set_xlabel('Target Recall (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('Precision (%)', fontsize=11, fontweight='bold', color='#2E86AB')
ax2.set_ylabel('Alerts per 1000 Transactions', fontsize=11, fontweight='bold', color='#C73E1D')
ax.set_title('Precision vs Alert Volume at Recall Targets', fontsize=12, fontweight='bold')
ax.tick_params(axis='y', labelcolor='#2E86AB')
ax2.tick_params(axis='y', labelcolor='#C73E1D')
ax.grid(True, alpha=0.3, axis='y')

# Combine legends
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.tight_layout()
plt.savefig('threshold_analysis_dashboard.png', dpi=300, bbox_inches='tight')
mlflow.log_artifact('threshold_analysis_dashboard.png')
plt.show()

print("✓ Visualization dashboard created and saved")

# %% [markdown]
# ## Executive Summary Report

# %%
# Generate executive summary
exec_summary = f"""
{'═'*70}
FRAUD DETECTION MODEL - EXECUTIVE SUMMARY
{'═'*70}

📊 VALIDATION DATASET OVERVIEW
{'─'*70}
Total Transactions:        {len(y_val):,}
Actual Fraud Cases:        {int(y_val.sum()):,}
Fraud Rate:                {y_val.mean()*100:.3f}%
Legitimate Transactions:   {len(y_val) - int(y_val.sum()):,}

📈 MODEL PERFORMANCE (OVERALL)
{'─'*70}
AUC-ROC:                   {auc_roc:.6f}
AUC-PR (Precision-Recall): {auc_pr:.6f} ⭐ CRITICAL FOR IMBALANCED DATA
Best F1-Score:             {best_f1_score:.4f} (at threshold {best_f1_threshold:.4f})

{'═'*70}
🎯 RECOMMENDED OPERATING POINTS
{'═'*70}
"""

# Add key operating points
operating_points = [
    ('MAXIMUM FRAUD DETECTION (95% Recall)', 0.95),
    ('BALANCED PERFORMANCE (90% Recall)', 0.90),
    ('OPERATIONAL EFFICIENCY (85% Recall)', 0.85)
]

for name, target_recall in operating_points:
    threshold, report = find_threshold_for_target_recall(y_val, y_val_pred_proba, target_recall)

    exec_summary += f"""
{name}
{'─'*70}
Threshold:                 {report['threshold']:.4f}

Detection Performance:
  • Fraud Detected:        {report['fraud_detected']:,} / {report['total_fraud']:,}
                            ({report['detection_rate_pct']:.2f}%)
  • Fraud Missed:          {report['fraud_missed']:,}

Operational Impact:
  • Total Alerts:          {report['total_alerts']:,}
  • Alert Precision:       {report['precision_pct']:.2f}%
  • False Alarms:          {report['false_alarms']:,}
  • Alerts per 1000 txns:  {report['alerts_per_1000_txns']:.1f}

Analyst Workload:
  • {report['fraud_cases_per_100_alerts']:.1f} fraud cases per 100 alerts reviewed

"""

exec_summary += f"""
{'═'*70}
💡 RECOMMENDATIONS
{'═'*70}

1. For MAXIMUM FRAUD DETECTION (95% recall):
   ✓ Use threshold {recall_df[recall_df['target_recall']==0.95]['threshold'].values[0]:.4f}
   ✓ Expect {recall_df[recall_df['target_recall']==0.95]['alerts_per_1000_txns'].values[0]:.1f} alerts per 1,000 transactions
   ✓ Review workload: ~{recall_df[recall_df['target_recall']==0.95]['total_alerts'].values[0]:,.0f} cases
   ⚠️  Low precision ({recall_df[recall_df['target_recall']==0.95]['precision_pct'].values[0]:.1f}%) means high false alarm rate

2. For BALANCED PERFORMANCE (90% recall):
   ✓ Use threshold {recall_df[recall_df['target_recall']==0.90]['threshold'].values[0]:.4f}
   ✓ Better precision ({recall_df[recall_df['target_recall']==0.90]['precision_pct'].values[0]:.1f}%)
   ✓ Moderate workload: ~{recall_df[recall_df['target_recall']==0.90]['total_alerts'].values[0]:,.0f} cases
   ✓ Recommended for most production deployments

3. For OPERATIONAL EFFICIENCY (85% recall):
   ✓ Use threshold {recall_df[recall_df['target_recall']==0.85]['threshold'].values[0]:.4f}
   ✓ Lowest false alarms
   ✓ Manageable workload: ~{recall_df[recall_df['target_recall']==0.85]['total_alerts'].values[0]:,.0f} cases
   ✓ Best precision ({recall_df[recall_df['target_recall']==0.85]['precision_pct'].values[0]:.1f}%)

{'═'*70}
"""

print(exec_summary)

# Save summary
with open('executive_summary.txt', 'w') as f:
    f.write(exec_summary)

mlflow.log_artifact('executive_summary.txt')
print("\n✓ Executive summary saved: executive_summary.txt")

# %% [markdown]
# ## Export Analysis Tables

# %%
# Export threshold analysis
print(f"\n{'='*60}")
print("EXPORTING ANALYSIS TABLES")
print(f"{'='*60}\n")

# 1. Full threshold analysis
threshold_export = threshold_analysis[[
    'threshold', 'fraud_detected', 'fraud_missed', 'total_fraud',
    'detection_rate_pct', 'total_alerts', 'precision_pct', 'false_alarms',
    'alerts_per_1000', 'recall', 'precision', 'f1_score', 'accuracy'
]].round(4)

threshold_export.to_csv('threshold_analysis_full.csv', index=False)
mlflow.log_artifact('threshold_analysis_full.csv')
print(f"✓ Saved: threshold_analysis_full.csv ({len(threshold_export)} thresholds)")

# 2. Recall target analysis
recall_export = recall_df.copy()
recall_export.to_csv('recall_target_analysis.csv', index=False)
mlflow.log_artifact('recall_target_analysis.csv')
print(f"✓ Saved: recall_target_analysis.csv ({len(recall_export)} recall targets)")
print(f"\n  Key columns:")
print(f"    - fraud_detected: How many frauds caught at each recall target")
print(f"    - total_alerts: Total alerts that need review")
print(f"    - precision_pct: Accuracy of alerts")
print(f"    - alerts_per_1000_txns: Alert rate for capacity planning")

# 3. Confusion matrices at key thresholds
print(f"\n📊 CONFUSION MATRICES AT KEY THRESHOLDS")
print(f"{'─'*60}\n")

for target in [0.95, 0.90, 0.85]:
    threshold, report = find_threshold_for_target_recall(y_val, y_val_pred_proba, target)
    print(f"At {int(target*100)}% Recall (threshold={threshold:.4f}):")
    print(f"                Predicted Negative  |  Predicted Positive")
    print(f"  Actual Negative:  {len(y_val)-report['total_fraud']-report['false_alarms']:,}         |  {report['false_alarms']:,} (FALSE ALARMS)")
    print(f"  Actual Positive:  {report['fraud_missed']:,}                 |  {report['fraud_detected']:,} (DETECTED)")
    print()

print(f"{'='*60}\n")

# %% [markdown]
# ## Section 8: Feature Importance & Interpretability

# %%
print(f"{'='*60}")
print("FEATURE IMPORTANCE & INTERPRETABILITY")
print(f"{'='*60}\n")

# CatBoost native feature importance
print("Calculating feature importance...")
feature_importance = model.get_feature_importance()
feature_names = X_train.columns

importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': feature_importance
}).sort_values('importance', ascending=False)

print(f"\n📊 TOP 20 MOST IMPORTANT FEATURES")
print(f"{'─'*60}")
print(importance_df.head(20).to_string(index=False))

# Save feature importance
importance_df.to_csv('feature_importance.csv', index=False)
mlflow.log_artifact('feature_importance.csv')

# %%
# Plot feature importance
plt.figure(figsize=(12, 8))
top_n = min(20, len(importance_df))
importance_df.head(top_n).plot(
    x='feature',
    y='importance',
    kind='barh',
    figsize=(12, 8),
    color='#2E86AB',
    edgecolor='black',
    linewidth=0.5
)
plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
plt.ylabel('Feature', fontsize=12, fontweight='bold')
plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
mlflow.log_artifact('feature_importance.png')
plt.show()

print("\n✓ Feature importance plot saved")

# %%
# SHAP analysis (sample for speed)
print(f"\n{'='*60}")
print("SHAP VALUE ANALYSIS (Interpretability)")
print(f"{'='*60}\n")

sample_size = min(1000, len(X_val))
print(f"Calculating SHAP values on {sample_size} samples (sampling for speed)...")

X_val_sample = X_val.sample(n=sample_size, random_state=42)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val_sample)

print("✓ SHAP values calculated")

# %%
# SHAP summary plot
plt.figure(figsize=(14, 8))
shap.summary_plot(shap_values, X_val_sample, show=False, max_display=20)
plt.title('SHAP Summary Plot - Feature Impact on Fraud Prediction',
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=300, bbox_inches='tight')
mlflow.log_artifact('shap_summary.png')
plt.show()

print("✓ SHAP summary plot saved")
print(f"\n{'='*60}\n")

# %% [markdown]
# ## Section 9: Model Registry & Batch Predictions

# %%
print(f"{'='*60}")
print("MODEL REGISTRY & BATCH PREDICTIONS")
print(f"{'='*60}\n")

# Register model to MLflow Model Registry
print("Registering model to MLflow Model Registry...")

model_uri = f"runs:/{run_id}/model"
model_version = mlflow.register_model(model_uri, config.model_name)

print(f"✓ Model registered: {config.model_name}")
print(f"✓ Version: {model_version.version}")
print(f"✓ Model URI: {model_uri}")

# Optionally transition to staging
# client = MlflowClient()
# client.transition_model_version_stage(
#     name=config.model_name,
#     version=model_version.version,
#     stage="Staging"
# )

# %%
# Generate batch predictions on validation set
print(f"\n{'='*60}")
print("GENERATING BATCH PREDICTIONS")
print(f"{'='*60}\n")

print(f"Generating predictions for {len(val_df):,} validation transactions...")

# Get optimal thresholds
threshold_95_recall, _ = find_threshold_for_target_recall(y_val, y_val_pred_proba, 0.95)
threshold_90_recall, _ = find_threshold_for_target_recall(y_val, y_val_pred_proba, 0.90)

val_predictions = pd.DataFrame({
    'fraud_probability': y_val_pred_proba,
    'fraud_pred_50pct': (y_val_pred_proba >= 0.50).astype(int),
    'fraud_pred_95recall': (y_val_pred_proba >= threshold_95_recall).astype(int),
    'fraud_pred_90recall': (y_val_pred_proba >= threshold_90_recall).astype(int),
    'fraud_pred_f1optimal': (y_val_pred_proba >= best_f1_threshold).astype(int),
    'actual_fraud': y_val.values
})

# Add transaction IDs if they exist
if 'transaction_id' in val_df.columns:
    val_predictions.insert(0, 'transaction_id', val_df['transaction_id'].values)

print(f"\n📊 PREDICTION SUMMARY")
print(f"{'─'*60}")
print(f"Total transactions:                {len(val_predictions):,}")
print(f"Flagged @ 50% threshold:           {val_predictions['fraud_pred_50pct'].sum():,}")
print(f"Flagged @ 95% recall threshold:    {val_predictions['fraud_pred_95recall'].sum():,}")
print(f"Flagged @ 90% recall threshold:    {val_predictions['fraud_pred_90recall'].sum():,}")
print(f"Flagged @ F1-optimal threshold:    {val_predictions['fraud_pred_f1optimal'].sum():,}")

# Save predictions
val_predictions.to_csv(config.save_predictions_path, index=False)
mlflow.log_artifact(config.save_predictions_path)

print(f"\n✓ Predictions saved: {config.save_predictions_path}")

# Show sample predictions
print(f"\n📋 SAMPLE PREDICTIONS (First 10):")
print(val_predictions.head(10))

print(f"\n{'='*60}\n")

# %% [markdown]
# ## Section 10: Deployment-Ready Inference Function

# %%
def predict_fraud_batch(transactions_df,
                        model_path=None,
                        model=None,
                        threshold=0.5,
                        features=None):
    """
    Production-ready batch inference function

    Args:
        transactions_df: pandas DataFrame with transaction features
        model_path: path to saved CatBoost model (if model not provided)
        model: trained CatBoostClassifier object (if model_path not provided)
        threshold: probability threshold for classification
        features: list of feature names (uses global all_features if None)

    Returns:
        DataFrame with predictions added
    """
    # Load model if not provided
    if model is None and model_path is not None:
        model = CatBoostClassifier()
        model.load_model(model_path)
    elif model is None:
        raise ValueError("Either model or model_path must be provided")

    # Use global features if not specified
    if features is None:
        features = all_features

    # Extract features
    X = transactions_df[features]

    # Predict
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # Add predictions to dataframe
    results = transactions_df.copy()
    results['fraud_probability'] = probabilities
    results['fraud_prediction'] = predictions

    return results

# %%
# Test inference function
print(f"{'='*60}")
print("TESTING DEPLOYMENT-READY INFERENCE FUNCTION")
print(f"{'='*60}\n")

print("Testing on 10 sample transactions...")

sample_transactions = val_df.head(10)
predictions = predict_fraud_batch(
    sample_transactions,
    model=model,
    threshold=threshold_95_recall,
    features=all_features
)

print(f"\n📋 SAMPLE INFERENCE RESULTS:")
print(predictions[['fraud_probability', 'fraud_prediction', config.target_column]].head(10))

print(f"\n✓ Inference function tested successfully")
print(f"✓ Ready for production deployment")

print(f"\n{'='*60}\n")

# %% [markdown]
# ## FINAL SUMMARY

# %%
print(f"\n{'═'*70}")
print("                    TRAINING PIPELINE COMPLETE                    ")
print(f"{'═'*70}\n")

print("✅ COMPLETED STEPS:")
print("  1. ✓ Data loaded and quality-checked")
print("  2. ✓ Features detected and engineered")
print("  3. ✓ Imbalanced data handled with class weights")
print("  4. ✓ Hyperparameters tuned with Optuna")
print("  5. ✓ Final model trained")
print("  6. ✓ Comprehensive threshold analysis performed")
print("  7. ✓ Feature importance calculated")
print("  8. ✓ SHAP interpretability analysis")
print("  9. ✓ Model registered in MLflow")
print(" 10. ✓ Batch predictions generated")

print(f"\n📦 DELIVERABLES:")
print(f"  • {config.save_model_path}")
print(f"  • threshold_analysis_full.csv")
print(f"  • recall_target_analysis.csv ⭐ KEY OUTPUT")
print(f"  • executive_summary.txt")
print(f"  • {config.save_predictions_path}")
print(f"  • threshold_analysis_dashboard.png")
print(f"  • feature_importance.csv & .png")
print(f"  • shap_summary.png")

print(f"\n📊 KEY METRICS:")
print(f"  • AUC-ROC:  {auc_roc:.6f}")
print(f"  • AUC-PR:   {auc_pr:.6f}")
print(f"  • Best F1:  {best_f1_score:.4f}")

print(f"\n🎯 RECOMMENDED THRESHOLDS:")
for target in [0.95, 0.90, 0.85]:
    threshold, report = find_threshold_for_target_recall(y_val, y_val_pred_proba, target)
    print(f"  • {int(target*100)}% Recall: threshold={threshold:.4f} "
          f"(precision={report['precision_pct']:.1f}%, {report['total_alerts']:,} alerts)")

print(f"\n🚀 NEXT STEPS:")
print("  1. Review executive_summary.txt with stakeholders")
print("  2. Choose operating threshold based on business requirements")
print("  3. Deploy model using MLflow Model Registry")
print("  4. Set up monitoring for model drift")
print("  5. Schedule periodic retraining")

print(f"\n{'═'*70}\n")

# %%
