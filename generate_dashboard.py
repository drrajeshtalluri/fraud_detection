"""
Dashboard Generator for CatBoost Fraud Detection Model

Reads dashboard_data.json and creates a clean, professional HTML dashboard.
Uses Alpine.js for interactivity and Tailwind CSS for styling.

Usage:
    python generate_dashboard.py

Or add as a cell at the end of the notebook:
    exec(open('generate_dashboard.py').read())
"""

import json
from pathlib import Path


def generate_dashboard():
    """Generate interactive HTML dashboard from dashboard_data.json"""

    print("📊 Generating professional dashboard from JSON...")

    # Load dashboard data
    try:
        with open('dashboard_data.json', 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("❌ Error: dashboard_data.json not found")
        print("   Please run the notebook first to generate the JSON file.")
        return

    # Extract key sections
    metadata = data.get("metadata", {})
    config = data.get("config", {})
    data_info = data.get("data_info", {})
    features = data.get("features", {})
    imbalance = data.get("imbalance", {})
    optimization = data.get("optimization", {})
    model_info = data.get("model_info", {})
    metrics = data.get("metrics", {})
    thresholds = data.get("thresholds", [])
    recall_targets = data.get("recall_targets", [])
    best_thresholds = data.get("best_thresholds", {})
    feature_importance = data.get("feature_importance", [])
    images = data.get("images", {})
    cost_benefit = data.get("cost_benefit", [])

    # Generate HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fraud Detection Dashboard</title>

    <!-- Tailwind CSS -->
    <script src="https://cdn.tailwindcss.com"></script>

    <!-- Alpine.js -->
    <script defer src="https://cdn.jsdelivr.net/npm/alpinejs@3.x.x/dist/cdn.min.js"></script>

    <style>
        [x-cloak] {{ display: none !important; }}

        @keyframes slideIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        .animate-slide-in {{ animation: slideIn 0.3s ease-out; }}

        .metric-card {{
            transition: all 0.2s ease;
        }}

        .metric-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }}
    </style>
</head>
<body class="bg-gray-50 text-gray-900 antialiased" x-data="dashboardApp()">

    <!-- Header -->
    <header class="bg-gradient-to-r from-gray-900 to-gray-800 text-white shadow-lg">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
            <div class="flex items-center justify-between">
                <div class="flex items-center space-x-3">
                    <svg class="w-10 h-10 text-gray-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
                    </svg>
                    <div>
                        <h1 class="text-2xl font-bold">Fraud Detection Model</h1>
                        <p class="text-gray-400 text-sm">CatBoost - Production Dashboard</p>
                    </div>
                </div>
                <div class="text-right">
                    <div class="text-sm text-gray-400 mb-2">
                        Generated: {metadata.get('created_at', 'N/A')[:19].replace('T', ' ')}
                    </div>
                    {"<div class='flex items-center space-x-2'><div class='text-xs text-gray-400'><div>MLflow Exp: " + model_info.get('mlflow_experiment_id', 'N/A') + "</div><div class='font-mono'>Run: " + model_info.get('mlflow_run_id', 'N/A')[:12] + "...</div></div><a href='" + config.get('mlflow_tracking_uri', 'http://localhost:5000') + "/#/experiments/" + model_info.get('mlflow_experiment_id', '0') + "/runs/" + model_info.get('mlflow_run_id', '') + "' target='_blank' class='px-3 py-1 bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold rounded transition flex items-center space-x-1'><svg class='w-3 h-3' fill='none' stroke='currentColor' viewBox='0 0 24 24'><path stroke-linecap='round' stroke-linejoin='round' stroke-width='2' d='M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14'/></svg><span>View in MLflow</span></a></div>" if model_info.get('mlflow_run_id') else ""}
                </div>
            </div>

            <!-- Tabs -->
            <nav class="mt-6 flex space-x-1 bg-gray-800 rounded-lg p-1">
                <template x-for="tab in tabs" :key="tab.id">
                    <button
                        @click="activeTab = tab.id"
                        :class="activeTab === tab.id ? 'bg-white text-gray-900' : 'text-gray-300 hover:text-white hover:bg-gray-700'"
                        class="px-4 py-2 rounded-md text-sm font-medium transition"
                        x-text="tab.name">
                    </button>
                </template>
            </nav>
        </div>
    </header>

    <main class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">

        <!-- Overview Tab -->
        <div x-show="activeTab === 'overview'" x-cloak class="animate-slide-in space-y-6">

            <!-- Key Metrics -->
            <div class="grid grid-cols-1 md:grid-cols-4 gap-4">
                <div class="bg-white rounded-lg shadow p-5 metric-card border-l-4 border-blue-500">
                    <div class="text-xs font-semibold text-gray-600 uppercase tracking-wide">AUC-PR</div>
                    <div class="text-3xl font-bold text-gray-900 mt-1">{metrics.get('auc_pr', 0):.4f}</div>
                    <div class="text-xs text-gray-500 mt-1">Imbalanced data metric</div>
                </div>

                <div class="bg-white rounded-lg shadow p-5 metric-card border-l-4 border-green-500">
                    <div class="text-xs font-semibold text-gray-600 uppercase tracking-wide">Best MCC</div>
                    <div class="text-3xl font-bold text-gray-900 mt-1">{best_thresholds.get('mcc', {}).get('mcc', 0):.4f}</div>
                    <div class="text-xs text-gray-500 mt-1">θ={best_thresholds.get('mcc', {}).get('threshold', 0):.4f}</div>
                </div>

                <div class="bg-white rounded-lg shadow p-5 metric-card border-l-4 border-purple-500">
                    <div class="text-xs font-semibold text-gray-600 uppercase tracking-wide">Balanced Acc</div>
                    <div class="text-3xl font-bold text-gray-900 mt-1">{metrics.get('balanced_accuracy', 0):.4f}</div>
                    <div class="text-xs text-gray-500 mt-1">Equal class treatment</div>
                </div>

                <div class="bg-white rounded-lg shadow p-5 metric-card border-l-4 border-orange-500">
                    <div class="text-xs font-semibold text-gray-600 uppercase tracking-wide">G-Mean</div>
                    <div class="text-3xl font-bold text-gray-900 mt-1">{metrics.get('geometric_mean', 0):.4f}</div>
                    <div class="text-xs text-gray-500 mt-1">Sensitivity × Specificity</div>
                </div>
            </div>

            <!-- Why These Metrics -->
            <div class="bg-blue-50 border-l-4 border-blue-400 p-4 rounded">
                <div class="flex">
                    <svg class="w-5 h-5 text-blue-500 mt-0.5" fill="currentColor" viewBox="0 0 20 20">
                        <path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clip-rule="evenodd"/>
                    </svg>
                    <div class="ml-3">
                        <p class="text-sm text-blue-800">
                            For <strong>imbalanced fraud detection</strong>, we use <strong>AUC-PR</strong> (focuses on fraud class),
                            <strong>MCC</strong> (accounts for imbalance), <strong>Balanced Accuracy</strong> (equal treatment),
                            and <strong>G-Mean</strong> (sensitivity-specificity balance).
                        </p>
                    </div>
                </div>
            </div>

            <!-- Model & Data Info Grid -->
            <div class="grid grid-cols-1 md:grid-cols-2 gap-6">

                <!-- Dataset Info -->
                <div class="bg-white rounded-lg shadow p-6">
                    <h3 class="text-lg font-bold text-gray-900 mb-4 flex items-center">
                        <svg class="w-5 h-5 mr-2 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 7v10c0 2.21 3.582 4 8 4s8-1.79 8-4V7M4 7c0 2.21 3.582 4 8 4s8-1.79 8-4M4 7c0-2.21 3.582-4 8-4s8 1.79 8 4"/>
                        </svg>
                        Dataset Information
                    </h3>
                    <dl class="space-y-2 text-sm">
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Training Samples</dt>
                            <dd class="font-semibold">{data_info.get('train_size', 0):,}</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Validation Samples</dt>
                            <dd class="font-semibold">{data_info.get('val_size', 0):,}</dd>
                        </div>
                        <div class="flex justify-between border-t pt-2 mt-2">
                            <dt class="text-gray-600">Train Fraud Rate</dt>
                            <dd class="font-semibold text-red-600">{data_info.get('train_fraud_rate', 0)*100:.2f}%</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Train Fraud Count</dt>
                            <dd class="font-semibold text-red-600">{data_info.get('train_fraud_count', 0):,}</dd>
                        </div>
                        <div class="flex justify-between border-t pt-2 mt-2">
                            <dt class="text-gray-600">Val Fraud Rate</dt>
                            <dd class="font-semibold text-red-600">{data_info.get('val_fraud_rate', 0)*100:.2f}%</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Val Fraud Count</dt>
                            <dd class="font-semibold text-red-600">{data_info.get('val_fraud_count', 0):,}</dd>
                        </div>
                    </dl>
                </div>

                <!-- Model Info -->
                <div class="bg-white rounded-lg shadow p-6">
                    <h3 class="text-lg font-bold text-gray-900 mb-4 flex items-center">
                        <svg class="w-5 h-5 mr-2 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z"/>
                        </svg>
                        Model Information
                    </h3>
                    <dl class="space-y-2 text-sm">
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Model Type</dt>
                            <dd class="font-semibold">CatBoost</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Task Type</dt>
                            <dd class="font-semibold">{config.get('task_type', 'N/A')}</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Optuna Trials</dt>
                            <dd class="font-semibold">{optimization.get('n_trials', 0)}</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">CV Folds</dt>
                            <dd class="font-semibold">{optimization.get('cv_folds', 0)}</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Best CV Score</dt>
                            <dd class="font-semibold text-green-600">{optimization.get('best_cv_score', 0):.4f}</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Optimized Metric</dt>
                            <dd class="font-semibold">{optimization.get('metric_optimized', 'N/A')}</dd>
                        </div>
                        {"<div class='flex justify-between border-t pt-2 mt-2'><dt class='text-gray-600'>MLflow Run ID</dt><dd class='font-mono text-xs'>" + model_info.get('mlflow_run_id', 'N/A')[:16] + "...</dd></div>" if model_info.get('mlflow_run_id') else ""}
                    </dl>
                </div>

                <!-- Features Info -->
                <div class="bg-white rounded-lg shadow p-6">
                    <h3 class="text-lg font-bold text-gray-900 mb-4 flex items-center">
                        <svg class="w-5 h-5 mr-2 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 7h.01M7 3h5c.512 0 1.024.195 1.414.586l7 7a2 2 0 010 2.828l-7 7a2 2 0 01-2.828 0l-7-7A1.994 1.994 0 013 12V7a4 4 0 014-4z"/>
                        </svg>
                        Features
                    </h3>
                    <dl class="space-y-2 text-sm">
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Total Features</dt>
                            <dd class="font-semibold">{features.get('total', 0)}</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Categorical</dt>
                            <dd class="font-semibold">{features.get('categorical_count', 0)}</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Numerical</dt>
                            <dd class="font-semibold">{features.get('numerical_count', 0)}</dd>
                        </div>
                    </dl>
                </div>

                <!-- Imbalance Info -->
                <div class="bg-white rounded-lg shadow p-6">
                    <h3 class="text-lg font-bold text-gray-900 mb-4 flex items-center">
                        <svg class="w-5 h-5 mr-2 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M3 6l3 1m0 0l-3 9a5.002 5.002 0 006.001 0M6 7l3 9M6 7l6-2m6 2l3-1m-3 1l-3 9a5.002 5.002 0 006.001 0M18 7l3 9m-3-9l-6-2m0-2v2m0 16V5m0 16H9m3 0h3"/>
                        </svg>
                        Imbalance Handling
                    </h3>
                    <dl class="space-y-2 text-sm">
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Strategy</dt>
                            <dd class="font-semibold">{imbalance.get('strategy', 'N/A')}</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Scale Pos Weight</dt>
                            <dd class="font-semibold">{imbalance.get('scale_pos_weight', 0):.2f}</dd>
                        </div>
                        <div class="flex justify-between">
                            <dt class="text-gray-600">Imbalance Ratio</dt>
                            <dd class="font-semibold">{imbalance.get('ratio', 'N/A')}</dd>
                        </div>
                    </dl>
                </div>
            </div>

            <!-- All Metrics -->
            <div class="bg-white rounded-lg shadow p-6">
                <h3 class="text-lg font-bold text-gray-900 mb-4 flex items-center">
                    <svg class="w-5 h-5 mr-2 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/>
                    </svg>
                    Complete Performance Metrics
                </h3>
                <div class="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                    <div>
                        <div class="text-gray-600 text-xs uppercase">AUC-ROC</div>
                        <div class="text-xl font-bold text-gray-900">{metrics.get('auc_roc', 0):.4f}</div>
                    </div>
                    <div>
                        <div class="text-gray-600 text-xs uppercase">AUC-PR</div>
                        <div class="text-xl font-bold text-gray-900">{metrics.get('auc_pr', 0):.4f}</div>
                    </div>
                    <div>
                        <div class="text-gray-600 text-xs uppercase">MCC</div>
                        <div class="text-xl font-bold text-gray-900">{metrics.get('mcc', 0):.4f}</div>
                    </div>
                    <div>
                        <div class="text-gray-600 text-xs uppercase">Cohen's Kappa</div>
                        <div class="text-xl font-bold text-gray-900">{metrics.get('kappa', 0):.4f}</div>
                    </div>
                    <div>
                        <div class="text-gray-600 text-xs uppercase">Balanced Accuracy</div>
                        <div class="text-xl font-bold text-gray-900">{metrics.get('balanced_accuracy', 0):.4f}</div>
                    </div>
                    <div>
                        <div class="text-gray-600 text-xs uppercase">Geometric Mean</div>
                        <div class="text-xl font-bold text-gray-900">{metrics.get('geometric_mean', 0):.4f}</div>
                    </div>
                    <div>
                        <div class="text-gray-600 text-xs uppercase">F2-Score</div>
                        <div class="text-xl font-bold text-gray-900">{metrics.get('f2_score', 0):.4f}</div>
                    </div>
                    <div>
                        <div class="text-gray-600 text-xs uppercase">Optimal F1 Threshold</div>
                        <div class="text-xl font-bold text-gray-900">{model_info.get('optimal_f1_threshold', 0):.4f}</div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Recall Targets Tab -->
        <div x-show="activeTab === 'recall'" x-cloak class="animate-slide-in space-y-6">

            <div class="bg-white rounded-lg shadow p-6">
                <div class="flex items-center justify-between mb-6">
                    <h2 class="text-xl font-bold text-gray-900 flex items-center">
                        <svg class="w-6 h-6 mr-2 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/>
                        </svg>
                        Recall Target Analysis
                    </h2>
                    <span class="px-3 py-1 bg-green-100 text-green-800 rounded-full text-xs font-semibold">
                        Key Output
                    </span>
                </div>

                <div class="bg-green-50 border-l-4 border-green-400 p-4 mb-6 rounded text-sm">
                    <strong>This answers:</strong> "At X% recall, how many frauds did we detect?"
                </div>

                <!-- Recall Target Cards with Cost-Benefit Analysis -->
                <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                    <template x-for="target in recallTargets" :key="target.target_recall">
                        <div class="border rounded-lg p-5 hover:shadow-md transition"
                             :class="target.target_recall >= 0.95 ? 'border-green-300 bg-green-50' :
                                     target.target_recall >= 0.90 ? 'border-blue-300 bg-blue-50' :
                                     'border-gray-300'">
                            <div class="flex items-baseline justify-between mb-3">
                                <div>
                                    <span class="text-2xl font-bold" x-text="(target.target_recall * 100).toFixed(0) + '%'"></span>
                                    <span class="text-gray-600 text-sm ml-2">Recall Target</span>
                                </div>
                                <span class="px-2 py-0.5 bg-gray-100 text-gray-700 rounded text-xs font-mono"
                                      x-text="'θ=' + target.threshold.toFixed(4)">
                                </span>
                            </div>

                            <div class="space-y-2 text-sm">
                                <div class="flex justify-between">
                                    <span class="text-gray-600">Fraud Detected</span>
                                    <span class="font-semibold text-green-600" x-text="target.fraud_detected.toLocaleString()"></span>
                                </div>
                                <div class="flex justify-between">
                                    <span class="text-gray-600">Fraud Missed</span>
                                    <span class="font-semibold text-red-600" x-text="target.fraud_missed.toLocaleString()"></span>
                                </div>
                                <div class="flex justify-between">
                                    <span class="text-gray-600">Total Alerts</span>
                                    <span class="font-semibold text-blue-600" x-text="target.total_alerts.toLocaleString()"></span>
                                </div>
                                <div class="flex justify-between">
                                    <span class="text-gray-600">False Alarms</span>
                                    <span class="font-semibold text-orange-600" x-text="target.false_alarms.toLocaleString()"></span>
                                </div>
                                <div class="flex justify-between">
                                    <span class="text-gray-600">Precision</span>
                                    <span class="font-semibold text-purple-600" x-text="target.precision_pct.toFixed(2) + '%'"></span>
                                </div>
                                <div class="flex justify-between text-xs pt-2 border-t border-gray-300">
                                    <span class="text-gray-500">Alert Rate</span>
                                    <span class="font-semibold" x-text="target.alerts_per_1000_txns.toFixed(0) + '/1000'"></span>
                                </div>
                            </div>
                        </div>
                    </template>
                </div>

                <!-- Cost-Benefit Analysis -->
                <div class="mt-8 bg-amber-50 border-l-4 border-amber-500 p-6 rounded">
                    <h3 class="text-lg font-bold text-gray-900 mb-4 flex items-center">
                        <svg class="w-5 h-5 mr-2 text-amber-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 8c-1.657 0-3 .895-3 2s1.343 2 3 2 3 .895 3 2-1.343 2-3 2m0-8c1.11 0 2.08.402 2.599 1M12 8V7m0 1v8m0 0v1m0-1c-1.11 0-2.08-.402-2.599-1M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/>
                        </svg>
                        Cost-Benefit Analysis
                    </h3>
                    <p class="text-sm text-gray-700 mb-4">
                        <strong>Assumptions:</strong> Avg fraud loss: ${config.get('avg_fraud_loss', 0):.0f},
                        Investigation cost: ${config.get('investigation_cost', 0):.0f}/alert,
                        Recovery rate: {config.get('fraud_recovery_rate', 0)*100:.0f}%
                    </p>

                    <template x-for="(cb, index) in costBenefit" :key="index">
                        <div class="mb-4 p-4 bg-white rounded border" :class="cb.net_benefit < 0 ? 'border-red-300' : 'border-green-300'">
                            <div class="flex justify-between items-center mb-2">
                                <span class="font-bold text-lg" x-text="(cb.target_recall * 100).toFixed(0) + '% Recall'"></span>
                                <span class="px-3 py-1 rounded text-sm font-semibold"
                                      :class="cb.net_benefit < 0 ? 'bg-red-100 text-red-800' : 'bg-green-100 text-green-800'"
                                      x-text="'ROI: ' + cb.roi_pct.toFixed(0) + '%'"></span>
                            </div>
                            <div class="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
                                <div>
                                    <div class="text-gray-600 text-xs">Fraud Prevented</div>
                                    <div class="font-semibold text-green-600" x-text="'$' + Math.round(cb.fraud_prevented).toLocaleString()"></div>
                                </div>
                                <div>
                                    <div class="text-gray-600 text-xs">Investigation Cost</div>
                                    <div class="font-semibold text-orange-600" x-text="'$' + Math.round(cb.investigation_cost).toLocaleString()"></div>
                                </div>
                                <div>
                                    <div class="text-gray-600 text-xs">Fraud Losses (Missed)</div>
                                    <div class="font-semibold text-red-600" x-text="'$' + Math.round(cb.fraud_losses).toLocaleString()"></div>
                                </div>
                                <div>
                                    <div class="text-gray-600 text-xs font-bold">NET BENEFIT</div>
                                    <div class="font-bold text-lg" :class="cb.net_benefit < 0 ? 'text-red-600' : 'text-green-600'"
                                         x-text="'$' + Math.round(cb.net_benefit).toLocaleString()"></div>
                                </div>
                            </div>
                        </div>
                    </template>

                    <div class="mt-4 p-3 rounded text-sm"
                         :class="costBenefit.some(cb => cb.net_benefit >= 0) ? 'bg-green-50 border border-green-200 text-green-800' : 'bg-red-50 border border-red-200 text-red-800'">
                        <template x-if="costBenefit.some(cb => cb.net_benefit >= 0)">
                            <div><strong>✅ Positive ROI Found:</strong> Some thresholds show positive net benefit. Review the cost-benefit breakdown above to select the optimal threshold for your business case.</div>
                        </template>
                        <template x-if="!costBenefit.some(cb => cb.net_benefit >= 0)">
                            <div><strong>⚠️ Warning:</strong> All thresholds show negative ROI. Investigation costs exceed fraud prevention benefits. Consider improving features, getting more data, or using a different modeling approach.</div>
                        </template>
                    </div>
                </div>
            </div>
        </div>

        <!-- Thresholds Tab -->
        <div x-show="activeTab === 'thresholds'" x-cloak class="animate-slide-in space-y-6">

            <div class="bg-white rounded-lg shadow p-6">
                <h2 class="text-xl font-bold text-gray-900 mb-4">Comprehensive Threshold Analysis</h2>

                <p class="text-gray-600 mb-6 text-sm">
                    Performance metrics across <strong>{len(thresholds)}</strong> thresholds.
                    Understanding precision-recall tradeoffs.
                </p>

                <!-- Controls -->
                <div class="mb-6 flex items-center space-x-4 flex-wrap gap-y-2">
                    <div>
                        <label class="block text-xs font-medium text-gray-600 mb-1">Show:</label>
                        <select x-model="thresholdLimit" class="px-3 py-1.5 border rounded text-sm">
                            <option value="10">10 rows</option>
                            <option value="20">20 rows</option>
                            <option value="50">50 rows</option>
                            <option value="all">All</option>
                        </select>
                    </div>

                    <div>
                        <label class="block text-xs font-medium text-gray-600 mb-1">Sort by:</label>
                        <select x-model="sortColumn" @change="sortThresholds()" class="px-3 py-1.5 border rounded text-sm">
                            <option value="threshold">Threshold</option>
                            <option value="mcc">MCC</option>
                            <option value="f2_score">F2-Score</option>
                            <option value="recall">Recall</option>
                            <option value="precision">Precision</option>
                        </select>
                    </div>

                    <button @click="downloadCSV()" class="mt-5 px-4 py-1.5 bg-gray-700 text-white rounded text-sm hover:bg-gray-800 transition">
                        Download CSV
                    </button>
                </div>

                <!-- Table -->
                <div class="overflow-x-auto">
                    <table class="w-full text-sm">
                        <thead class="bg-gray-700 text-white sticky top-0">
                            <tr>
                                <th class="px-3 py-2 text-left cursor-pointer hover:bg-gray-600" @click="setSortColumn('threshold')">
                                    Threshold <span x-show="sortColumn === 'threshold'">↓</span>
                                </th>
                                <th class="px-3 py-2 text-right cursor-pointer hover:bg-gray-600" @click="setSortColumn('mcc')">
                                    MCC <span x-show="sortColumn === 'mcc'">↓</span>
                                </th>
                                <th class="px-3 py-2 text-right cursor-pointer hover:bg-gray-600" @click="setSortColumn('f2_score')">
                                    F2 <span x-show="sortColumn === 'f2_score'">↓</span>
                                </th>
                                <th class="px-3 py-2 text-right cursor-pointer hover:bg-gray-600" @click="setSortColumn('recall')">
                                    Recall <span x-show="sortColumn === 'recall'">↓</span>
                                </th>
                                <th class="px-3 py-2 text-right cursor-pointer hover:bg-gray-600" @click="setSortColumn('precision')">
                                    Precision <span x-show="sortColumn === 'precision'">↓</span>
                                </th>
                                <th class="px-3 py-2 text-right">G-Mean</th>
                                <th class="px-3 py-2 text-right">Detected</th>
                                <th class="px-3 py-2 text-right">Alerts</th>
                            </tr>
                        </thead>
                        <tbody class="divide-y">
                            <template x-for="(row, index) in displayedThresholds" :key="index">
                                <tr class="hover:bg-gray-50"
                                    :class="{{ 'bg-green-50': row.mcc === getMaxMCC() }}">
                                    <td class="px-3 py-2 font-mono text-xs" x-text="row.threshold.toFixed(4)"></td>
                                    <td class="px-3 py-2 text-right" x-text="row.mcc.toFixed(4)"
                                        :class="{{ 'font-bold text-green-600': row.mcc === getMaxMCC() }}"></td>
                                    <td class="px-3 py-2 text-right" x-text="row.f2_score.toFixed(4)"></td>
                                    <td class="px-3 py-2 text-right" x-text="(row.recall * 100).toFixed(1) + '%'"></td>
                                    <td class="px-3 py-2 text-right" x-text="(row.precision * 100).toFixed(1) + '%'"></td>
                                    <td class="px-3 py-2 text-right" x-text="row.geometric_mean.toFixed(4)"></td>
                                    <td class="px-3 py-2 text-right text-green-600 font-semibold" x-text="row.fraud_detected.toLocaleString()"></td>
                                    <td class="px-3 py-2 text-right text-blue-600 font-semibold" x-text="row.total_alerts.toLocaleString()"></td>
                                </tr>
                            </template>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <!-- Visualizations Tab -->
        <div x-show="activeTab === 'visualizations'" x-cloak class="animate-slide-in space-y-6">

            {"<div class='bg-white rounded-lg shadow p-6'><h2 class='text-xl font-bold text-gray-900 mb-4'>Model Performance</h2><img src='data:image/png;base64," + images.get('dashboard', '') + "' alt='Dashboard' class='rounded-lg max-w-full'></div>" if images.get('dashboard') else "<div class='bg-gray-100 p-12 rounded text-center text-gray-500'>Dashboard visualization not available</div>"}

            {"<div class='bg-white rounded-lg shadow p-6'><h2 class='text-xl font-bold text-gray-900 mb-4'>Feature Importance</h2><img src='data:image/png;base64," + images.get('feature_importance', '') + "' alt='Feature Importance' class='rounded-lg max-w-full'></div>" if images.get('feature_importance') else "<div class='bg-gray-100 p-12 rounded text-center text-gray-500'>Feature importance visualization not available</div>"}

            {"<div class='bg-white rounded-lg shadow p-6'><h2 class='text-xl font-bold text-gray-900 mb-4'>SHAP Analysis</h2><img src='data:image/png;base64," + images.get('shap', '') + "' alt='SHAP' class='rounded-lg max-w-full'></div>" if images.get('shap') else "<div class='bg-gray-100 p-12 rounded text-center text-gray-500'>SHAP visualization not available</div>"}

        </div>

    </main>

    <!-- Footer -->
    <footer class="bg-gray-900 text-gray-400 mt-16 py-6">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 text-center text-sm">
            <p>CatBoost Fraud Detection Model | Optimized for Imbalanced Data</p>
            <p class="text-xs mt-1">Generated from dashboard_data.json</p>
        </div>
    </footer>

    <script>
        function dashboardApp() {{
            return {{
                activeTab: 'overview',
                tabs: [
                    {{ id: 'overview', name: 'Overview' }},
                    {{ id: 'recall', name: 'Recall Targets' }},
                    {{ id: 'thresholds', name: 'Thresholds' }},
                    {{ id: 'visualizations', name: 'Visualizations' }}
                ],
                recallTargets: {json.dumps(recall_targets)},
                costBenefit: {json.dumps(cost_benefit)},
                thresholdData: {json.dumps(thresholds)},
                thresholdLimit: 20,
                sortColumn: 'threshold',
                sortDirection: 'desc',

                get displayedThresholds() {{
                    let data = this.thresholdData;
                    if (this.thresholdLimit !== 'all') {{
                        data = data.slice(0, parseInt(this.thresholdLimit));
                    }}
                    return data;
                }},

                setSortColumn(column) {{
                    if (this.sortColumn === column) {{
                        this.sortDirection = this.sortDirection === 'asc' ? 'desc' : 'asc';
                    }} else {{
                        this.sortColumn = column;
                        this.sortDirection = 'desc';
                    }}
                    this.sortThresholds();
                }},

                sortThresholds() {{
                    const direction = this.sortDirection === 'asc' ? 1 : -1;
                    this.thresholdData.sort((a, b) => {{
                        if (a[this.sortColumn] < b[this.sortColumn]) return -1 * direction;
                        if (a[this.sortColumn] > b[this.sortColumn]) return 1 * direction;
                        return 0;
                    }});
                }},

                getMaxMCC() {{
                    return Math.max(...this.thresholdData.map(row => row.mcc));
                }},

                downloadCSV() {{
                    const data = this.thresholdData;
                    const headers = Object.keys(data[0]);
                    const csv = [
                        headers.join(','),
                        ...data.map(row => headers.map(header => row[header]).join(','))
                    ].join('\\n');

                    const blob = new Blob([csv], {{ type: 'text/csv' }});
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = 'threshold_analysis.csv';
                    a.click();
                    window.URL.revokeObjectURL(url);
                }}
            }}
        }}
    </script>
</body>
</html>"""

    # Write HTML file
    output_path = 'fraud_detection_dashboard.html'
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"✅ Professional dashboard generated!")
    print(f"   Output: {output_path}")
    print(f"   Data source: dashboard_data.json")
    print(f"   Open in browser to view")

    return output_path


if __name__ == "__main__":
    generate_dashboard()
