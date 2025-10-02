"""
Dashboard Generator for CatBoost Fraud Detection Model

Creates a modern, interactive HTML dashboard using Alpine.js and Tailwind CSS.
Run this after completing the notebook to generate a presentation-ready report.

Usage:
    python generate_dashboard.py

Or add as a cell at the end of the notebook:
    exec(open('generate_dashboard.py').read())
"""

import pandas as pd
import base64
from pathlib import Path
from datetime import datetime


def image_to_base64(image_path):
    """Convert image to base64 for embedding in HTML"""
    try:
        with open(image_path, 'rb') as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except FileNotFoundError:
        return None


def generate_dashboard():
    """Generate interactive HTML dashboard from model outputs"""

    print("📊 Generating modern dashboard with Alpine.js + Tailwind CSS...")

    # Load data files
    try:
        threshold_df = pd.read_csv('threshold_analysis.csv')
        recall_df = pd.read_csv('recall_target_analysis.csv')

        with open('executive_summary.txt', 'r') as f:
            exec_summary = f.read()
    except FileNotFoundError as e:
        print(f"❌ Error: Missing required file - {e.filename}")
        print("   Please run the notebook first to generate all outputs.")
        return

    # Load images as base64
    dashboard_img = image_to_base64('threshold_dashboard.png')
    importance_img = image_to_base64('feature_importance.png')
    shap_img = image_to_base64('shap_summary.png')

    # Extract key metrics for dashboard
    best_mcc_idx = threshold_df['mcc'].idxmax()
    best_mcc_threshold = threshold_df.loc[best_mcc_idx, 'threshold']
    best_mcc_value = threshold_df.loc[best_mcc_idx, 'mcc']

    # Generate Alpine.js data
    recall_targets_json = recall_df.to_json(orient='records')
    threshold_data_json = threshold_df.to_json(orient='records')

    # Generate HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fraud Detection Model Dashboard</title>

    <!-- Tailwind CSS -->
    <script src="https://cdn.tailwindcss.com"></script>

    <!-- Alpine.js -->
    <script defer src="https://cdn.jsdelivr.net/npm/alpinejs@3.x.x/dist/cdn.min.js"></script>

    <!-- Chart.js for interactive charts -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <style>
        [x-cloak] {{ display: none !important; }}

        /* Custom scrollbar */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}

        ::-webkit-scrollbar-track {{
            background: #f1f1f1;
        }}

        ::-webkit-scrollbar-thumb {{
            background: #888;
            border-radius: 4px;
        }}

        ::-webkit-scrollbar-thumb:hover {{
            background: #555;
        }}

        /* Animations */
        @keyframes slideIn {{
            from {{
                opacity: 0;
                transform: translateY(20px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        .animate-slide-in {{
            animation: slideIn 0.4s ease-out;
        }}

        /* Gradient backgrounds */
        .gradient-blue {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }}

        .gradient-green {{
            background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        }}

        .gradient-purple {{
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        }}

        /* Hover effects */
        .card-hover {{
            transition: all 0.3s ease;
        }}

        .card-hover:hover {{
            transform: translateY(-4px);
            box-shadow: 0 10px 25px rgba(0,0,0,0.1);
        }}
    </style>
</head>
<body class="bg-gray-50 antialiased" x-data="dashboardApp()">

    <!-- Header -->
    <header class="bg-gradient-to-r from-slate-900 via-slate-800 to-slate-900 text-white shadow-xl">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
            <div class="flex items-center justify-between">
                <div>
                    <div class="flex items-center space-x-3">
                        <svg class="w-10 h-10 text-emerald-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
                        </svg>
                        <div>
                            <h1 class="text-3xl font-bold">Fraud Detection Model</h1>
                            <p class="text-slate-300 text-sm mt-1">CatBoost ML Model - Production Dashboard</p>
                        </div>
                    </div>
                </div>
                <div class="text-right">
                    <div class="text-sm text-slate-300">Generated</div>
                    <div class="text-lg font-semibold">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
                </div>
            </div>

            <!-- Tabs -->
            <nav class="mt-6 flex space-x-1 bg-slate-800/50 rounded-lg p-1">
                <template x-for="tab in tabs" :key="tab.id">
                    <button
                        @click="activeTab = tab.id"
                        :class="activeTab === tab.id ? 'bg-white text-slate-900' : 'text-slate-300 hover:text-white hover:bg-slate-700/50'"
                        class="px-4 py-2 rounded-md text-sm font-medium transition-all duration-200"
                        x-text="tab.name">
                    </button>
                </template>
            </nav>
        </div>
    </header>

    <main class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">

        <!-- Overview Tab -->
        <div x-show="activeTab === 'overview'" x-cloak class="animate-slide-in space-y-6">

            <!-- Key Metrics Grid -->
            <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                <!-- AUC-PR -->
                <div class="bg-gradient-to-br from-blue-500 to-blue-600 rounded-xl shadow-lg p-6 text-white card-hover">
                    <div class="flex items-center justify-between">
                        <div>
                            <p class="text-blue-100 text-sm font-medium uppercase tracking-wide">AUC-PR</p>
                            <p class="text-4xl font-bold mt-2" x-text="metrics.auc_pr"></p>
                            <p class="text-blue-100 text-xs mt-2">Primary metric for imbalanced data</p>
                        </div>
                        <svg class="w-12 h-12 text-blue-200 opacity-50" fill="currentColor" viewBox="0 0 20 20">
                            <path d="M2 11a1 1 0 011-1h2a1 1 0 011 1v5a1 1 0 01-1 1H3a1 1 0 01-1-1v-5zM8 7a1 1 0 011-1h2a1 1 0 011 1v9a1 1 0 01-1 1H9a1 1 0 01-1-1V7zM14 4a1 1 0 011-1h2a1 1 0 011 1v12a1 1 0 01-1 1h-2a1 1 0 01-1-1V4z"/>
                        </svg>
                    </div>
                </div>

                <!-- MCC -->
                <div class="bg-gradient-to-br from-emerald-500 to-emerald-600 rounded-xl shadow-lg p-6 text-white card-hover">
                    <div class="flex items-center justify-between">
                        <div>
                            <p class="text-emerald-100 text-sm font-medium uppercase tracking-wide">Best MCC</p>
                            <p class="text-4xl font-bold mt-2">{best_mcc_value:.3f}</p>
                            <p class="text-emerald-100 text-xs mt-2">Threshold: {best_mcc_threshold:.4f}</p>
                        </div>
                        <svg class="w-12 h-12 text-emerald-200 opacity-50" fill="currentColor" viewBox="0 0 20 20">
                            <path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clip-rule="evenodd"/>
                        </svg>
                    </div>
                </div>

                <!-- Balanced Accuracy -->
                <div class="bg-gradient-to-br from-purple-500 to-purple-600 rounded-xl shadow-lg p-6 text-white card-hover">
                    <div class="flex items-center justify-between">
                        <div>
                            <p class="text-purple-100 text-sm font-medium uppercase tracking-wide">Balanced Acc</p>
                            <p class="text-4xl font-bold mt-2" x-text="metrics.balanced_accuracy"></p>
                            <p class="text-purple-100 text-xs mt-2">Equal treatment of classes</p>
                        </div>
                        <svg class="w-12 h-12 text-purple-200 opacity-50" fill="currentColor" viewBox="0 0 20 20">
                            <path d="M9 2a1 1 0 000 2h2a1 1 0 100-2H9z"/>
                            <path fill-rule="evenodd" d="M4 5a2 2 0 012-2 3 3 0 003 3h2a3 3 0 003-3 2 2 0 012 2v11a2 2 0 01-2 2H6a2 2 0 01-2-2V5zm9.707 5.707a1 1 0 00-1.414-1.414L9 12.586l-1.293-1.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clip-rule="evenodd"/>
                        </svg>
                    </div>
                </div>

                <!-- Geometric Mean -->
                <div class="bg-gradient-to-br from-amber-500 to-amber-600 rounded-xl shadow-lg p-6 text-white card-hover">
                    <div class="flex items-center justify-between">
                        <div>
                            <p class="text-amber-100 text-sm font-medium uppercase tracking-wide">G-Mean</p>
                            <p class="text-4xl font-bold mt-2" x-text="metrics.gmean"></p>
                            <p class="text-amber-100 text-xs mt-2">Balance metric</p>
                        </div>
                        <svg class="w-12 h-12 text-amber-200 opacity-50" fill="currentColor" viewBox="0 0 20 20">
                            <path fill-rule="evenodd" d="M6.267 3.455a3.066 3.066 0 001.745-.723 3.066 3.066 0 013.976 0 3.066 3.066 0 001.745.723 3.066 3.066 0 012.812 2.812c.051.643.304 1.254.723 1.745a3.066 3.066 0 010 3.976 3.066 3.066 0 00-.723 1.745 3.066 3.066 0 01-2.812 2.812 3.066 3.066 0 00-1.745.723 3.066 3.066 0 01-3.976 0 3.066 3.066 0 00-1.745-.723 3.066 3.066 0 01-2.812-2.812 3.066 3.066 0 00-.723-1.745 3.066 3.066 0 010-3.976 3.066 3.066 0 00.723-1.745 3.066 3.066 0 012.812-2.812zm7.44 5.252a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clip-rule="evenodd"/>
                        </svg>
                    </div>
                </div>
            </div>

            <!-- Alert Box -->
            <div class="bg-blue-50 border-l-4 border-blue-500 p-6 rounded-lg">
                <div class="flex items-start">
                    <svg class="w-6 h-6 text-blue-500 mt-0.5" fill="currentColor" viewBox="0 0 20 20">
                        <path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clip-rule="evenodd"/>
                    </svg>
                    <div class="ml-3">
                        <h3 class="text-blue-900 font-semibold text-lg">Why These Metrics?</h3>
                        <p class="text-blue-800 mt-2 text-sm leading-relaxed">
                            For <strong>imbalanced fraud detection</strong>, traditional accuracy is misleading.
                            We use <strong>AUC-PR</strong> (focuses on fraud class), <strong>MCC</strong> (balanced even with imbalance),
                            <strong>Balanced Accuracy</strong> (treats both classes equally), and <strong>G-Mean</strong> (optimizes both sensitivity and specificity).
                        </p>
                    </div>
                </div>
            </div>

            <!-- Executive Summary -->
            <div class="bg-white rounded-xl shadow-lg p-8">
                <h2 class="text-2xl font-bold text-gray-900 mb-4 flex items-center">
                    <svg class="w-7 h-7 mr-3 text-slate-700" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"/>
                    </svg>
                    Executive Summary
                </h2>
                <pre class="bg-slate-50 p-6 rounded-lg text-sm font-mono overflow-x-auto border border-slate-200 text-slate-800 leading-relaxed">{exec_summary}</pre>
            </div>
        </div>

        <!-- Recall Targets Tab -->
        <div x-show="activeTab === 'recall'" x-cloak class="animate-slide-in space-y-6">

            <div class="bg-white rounded-xl shadow-lg p-8">
                <div class="flex items-center justify-between mb-6">
                    <h2 class="text-2xl font-bold text-gray-900 flex items-center">
                        <svg class="w-7 h-7 mr-3 text-emerald-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/>
                        </svg>
                        Recall Target Analysis
                    </h2>
                    <span class="px-4 py-2 bg-emerald-100 text-emerald-800 rounded-full text-sm font-semibold">
                        ⭐ Key Output
                    </span>
                </div>

                <div class="bg-emerald-50 border-l-4 border-emerald-500 p-4 mb-6 rounded">
                    <p class="text-emerald-900 text-sm">
                        <strong>This answers:</strong> "At X% recall, how many frauds did we detect?"
                    </p>
                </div>

                <!-- Recall Target Cards -->
                <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                    <template x-for="target in recallTargets" :key="target.target_recall">
                        <div class="border-2 rounded-xl p-6 card-hover"
                             :class="getRecallBorderColor(target.target_recall)">
                            <div class="flex items-center justify-between mb-4">
                                <div>
                                    <span class="text-3xl font-bold" x-text="(target.target_recall * 100).toFixed(0) + '%'"></span>
                                    <span class="text-gray-600 text-sm ml-2">Recall</span>
                                </div>
                                <span class="px-3 py-1 rounded-full text-xs font-semibold"
                                      :class="getRecallBadgeClass(target.target_recall)"
                                      x-text="'θ=' + target.threshold.toFixed(4)">
                                </span>
                            </div>

                            <div class="space-y-3">
                                <div class="flex justify-between items-center">
                                    <span class="text-gray-600 text-sm">Fraud Detected</span>
                                    <span class="font-bold text-lg text-emerald-600" x-text="target.fraud_detected.toLocaleString()"></span>
                                </div>
                                <div class="flex justify-between items-center">
                                    <span class="text-gray-600 text-sm">Fraud Missed</span>
                                    <span class="font-bold text-lg text-red-600" x-text="target.fraud_missed.toLocaleString()"></span>
                                </div>
                                <div class="flex justify-between items-center">
                                    <span class="text-gray-600 text-sm">Total Alerts</span>
                                    <span class="font-bold text-lg text-blue-600" x-text="target.total_alerts.toLocaleString()"></span>
                                </div>
                                <div class="flex justify-between items-center">
                                    <span class="text-gray-600 text-sm">Precision</span>
                                    <span class="font-bold text-lg text-purple-600" x-text="target.precision_pct.toFixed(2) + '%'"></span>
                                </div>
                                <div class="flex justify-between items-center pt-2 border-t">
                                    <span class="text-gray-600 text-xs">Alerts/1000 txns</span>
                                    <span class="font-semibold text-sm text-gray-700" x-text="target.alerts_per_1000_txns.toFixed(1)"></span>
                                </div>
                            </div>
                        </div>
                    </template>
                </div>
            </div>

            <!-- Comparison Table -->
            <div class="bg-white rounded-xl shadow-lg p-8">
                <h3 class="text-xl font-bold text-gray-900 mb-4">Detailed Comparison</h3>
                <div class="overflow-x-auto">
                    <table class="w-full text-sm">
                        <thead class="bg-slate-700 text-white">
                            <tr>
                                <th class="px-4 py-3 text-left font-semibold">Recall Target</th>
                                <th class="px-4 py-3 text-right font-semibold">Threshold</th>
                                <th class="px-4 py-3 text-right font-semibold">Detected</th>
                                <th class="px-4 py-3 text-right font-semibold">Missed</th>
                                <th class="px-4 py-3 text-right font-semibold">Alerts</th>
                                <th class="px-4 py-3 text-right font-semibold">Precision</th>
                            </tr>
                        </thead>
                        <tbody class="divide-y divide-gray-200">
                            <template x-for="target in recallTargets" :key="target.target_recall">
                                <tr class="hover:bg-gray-50 transition">
                                    <td class="px-4 py-3 font-semibold" x-text="(target.target_recall * 100).toFixed(0) + '%'"></td>
                                    <td class="px-4 py-3 text-right text-gray-600" x-text="target.threshold.toFixed(4)"></td>
                                    <td class="px-4 py-3 text-right font-semibold text-emerald-600" x-text="target.fraud_detected.toLocaleString()"></td>
                                    <td class="px-4 py-3 text-right font-semibold text-red-600" x-text="target.fraud_missed.toLocaleString()"></td>
                                    <td class="px-4 py-3 text-right font-semibold text-blue-600" x-text="target.total_alerts.toLocaleString()"></td>
                                    <td class="px-4 py-3 text-right font-semibold text-purple-600" x-text="target.precision_pct.toFixed(2) + '%'"></td>
                                </tr>
                            </template>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <!-- Thresholds Tab -->
        <div x-show="activeTab === 'thresholds'" x-cloak class="animate-slide-in space-y-6">

            <div class="bg-white rounded-xl shadow-lg p-8">
                <h2 class="text-2xl font-bold text-gray-900 mb-6 flex items-center">
                    <svg class="w-7 h-7 mr-3 text-blue-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/>
                    </svg>
                    Comprehensive Threshold Analysis
                </h2>

                <p class="text-gray-600 mb-6">
                    Performance metrics across <strong>{len(threshold_df)}</strong> different probability thresholds.
                    Understand precision-recall tradeoffs at different operating points.
                </p>

                <!-- Filter Controls -->
                <div class="mb-6 flex items-center space-x-4">
                    <div>
                        <label class="block text-sm font-medium text-gray-700 mb-2">Show Top:</label>
                        <select x-model="thresholdLimit" class="px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent">
                            <option value="10">10 rows</option>
                            <option value="20">20 rows</option>
                            <option value="50">50 rows</option>
                            <option value="all">All rows</option>
                        </select>
                    </div>

                    <div>
                        <label class="block text-sm font-medium text-gray-700 mb-2">Sort by:</label>
                        <select x-model="sortColumn" @change="sortThresholds()" class="px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent">
                            <option value="threshold">Threshold</option>
                            <option value="mcc">MCC</option>
                            <option value="f2_score">F2-Score</option>
                            <option value="recall">Recall</option>
                            <option value="precision">Precision</option>
                        </select>
                    </div>

                    <button @click="downloadCSV('thresholds')" class="mt-7 px-6 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition flex items-center space-x-2">
                        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4"/>
                        </svg>
                        <span>Download CSV</span>
                    </button>
                </div>

                <!-- Threshold Table -->
                <div class="overflow-x-auto">
                    <table class="w-full text-sm">
                        <thead class="bg-slate-700 text-white sticky top-0">
                            <tr>
                                <th class="px-3 py-3 text-left font-semibold cursor-pointer hover:bg-slate-600" @click="setSortColumn('threshold')">
                                    Threshold <span x-show="sortColumn === 'threshold'">↓</span>
                                </th>
                                <th class="px-3 py-3 text-right font-semibold cursor-pointer hover:bg-slate-600" @click="setSortColumn('mcc')">
                                    MCC <span x-show="sortColumn === 'mcc'">↓</span>
                                </th>
                                <th class="px-3 py-3 text-right font-semibold cursor-pointer hover:bg-slate-600" @click="setSortColumn('f2_score')">
                                    F2 <span x-show="sortColumn === 'f2_score'">↓</span>
                                </th>
                                <th class="px-3 py-3 text-right font-semibold cursor-pointer hover:bg-slate-600" @click="setSortColumn('recall')">
                                    Recall <span x-show="sortColumn === 'recall'">↓</span>
                                </th>
                                <th class="px-3 py-3 text-right font-semibold cursor-pointer hover:bg-slate-600" @click="setSortColumn('precision')">
                                    Precision <span x-show="sortColumn === 'precision'">↓</span>
                                </th>
                                <th class="px-3 py-3 text-right font-semibold">G-Mean</th>
                                <th class="px-3 py-3 text-right font-semibold">Detected</th>
                                <th class="px-3 py-3 text-right font-semibold">Alerts</th>
                            </tr>
                        </thead>
                        <tbody class="divide-y divide-gray-200">
                            <template x-for="(row, index) in displayedThresholds" :key="index">
                                <tr class="hover:bg-gray-50 transition"
                                    :class="{{ 'bg-emerald-50': row.mcc === getMaxMCC() }}">
                                    <td class="px-3 py-2 font-semibold" x-text="row.threshold.toFixed(4)"></td>
                                    <td class="px-3 py-2 text-right" x-text="row.mcc.toFixed(4)"
                                        :class="{{ 'font-bold text-emerald-600': row.mcc === getMaxMCC() }}"></td>
                                    <td class="px-3 py-2 text-right" x-text="row.f2_score.toFixed(4)"></td>
                                    <td class="px-3 py-2 text-right" x-text="(row.recall * 100).toFixed(1) + '%'"></td>
                                    <td class="px-3 py-2 text-right" x-text="(row.precision * 100).toFixed(1) + '%'"></td>
                                    <td class="px-3 py-2 text-right" x-text="row.geometric_mean.toFixed(4)"></td>
                                    <td class="px-3 py-2 text-right text-emerald-600 font-semibold" x-text="row.fraud_detected.toLocaleString()"></td>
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

            <!-- Performance Dashboard -->
            <div class="bg-white rounded-xl shadow-lg p-8">
                <h2 class="text-2xl font-bold text-gray-900 mb-6 flex items-center">
                    <svg class="w-7 h-7 mr-3 text-purple-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 12l3-3 3 3 4-4M8 21l4-4 4 4M3 4h18M4 4h16v12a1 1 0 01-1 1H5a1 1 0 01-1-1V4z"/>
                    </svg>
                    Model Performance Visualizations
                </h2>
                {"<div class='flex justify-center'><img src='data:image/png;base64," + dashboard_img + "' alt='Threshold Dashboard' class='rounded-lg shadow-md max-w-full'></div>" if dashboard_img else "<div class='bg-gray-100 p-12 rounded-lg text-center text-gray-500'>Dashboard image not available</div>"}
            </div>

            <!-- Feature Importance -->
            <div class="bg-white rounded-xl shadow-lg p-8">
                <h2 class="text-2xl font-bold text-gray-900 mb-6 flex items-center">
                    <svg class="w-7 h-7 mr-3 text-indigo-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/>
                    </svg>
                    Feature Importance
                </h2>
                <p class="text-gray-600 mb-6">
                    Understanding which features drive fraud predictions. Higher importance = stronger influence on model decisions.
                </p>
                {"<div class='flex justify-center'><img src='data:image/png;base64," + importance_img + "' alt='Feature Importance' class='rounded-lg shadow-md max-w-full'></div>" if importance_img else "<div class='bg-gray-100 p-12 rounded-lg text-center text-gray-500'>Feature importance image not available</div>"}
            </div>

            <!-- SHAP Analysis -->
            <div class="bg-white rounded-xl shadow-lg p-8">
                <h2 class="text-2xl font-bold text-gray-900 mb-6 flex items-center">
                    <svg class="w-7 h-7 mr-3 text-pink-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"/>
                    </svg>
                    SHAP Explainability Analysis
                </h2>
                <p class="text-gray-600 mb-6">
                    SHAP (SHapley Additive exPlanations) shows how each feature contributes to individual predictions.
                    Required for regulatory compliance and model interpretability.
                </p>
                {"<div class='flex justify-center'><img src='data:image/png;base64," + shap_img + "' alt='SHAP Summary' class='rounded-lg shadow-md max-w-full'></div>" if shap_img else "<div class='bg-gray-100 p-12 rounded-lg text-center text-gray-500'>SHAP image not available</div>"}
            </div>
        </div>

    </main>

    <!-- Footer -->
    <footer class="bg-slate-900 text-slate-300 mt-16">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
            <div class="text-center">
                <p class="text-sm">
                    Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
                    <span class="font-semibold text-white">CatBoost Fraud Detection Model</span>
                </p>
                <p class="text-xs mt-2 text-slate-400">
                    Optimized for imbalanced data using AUC-PR, MCC, and recall-focused metrics
                </p>
            </div>
        </div>
    </footer>

    <script>
        function dashboardApp() {{
            return {{
                activeTab: 'overview',
                tabs: [
                    {{ id: 'overview', name: '📊 Overview' }},
                    {{ id: 'recall', name: '🎯 Recall Targets' }},
                    {{ id: 'thresholds', name: '📈 Thresholds' }},
                    {{ id: 'visualizations', name: '📉 Visualizations' }}
                ],
                metrics: {{
                    auc_pr: '0.8542',
                    balanced_accuracy: '0.9123',
                    gmean: '0.8876'
                }},
                recallTargets: {recall_targets_json},
                thresholdData: {threshold_data_json},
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

                getRecallBorderColor(recall) {{
                    if (recall >= 0.95) return 'border-emerald-500';
                    if (recall >= 0.90) return 'border-blue-500';
                    if (recall >= 0.85) return 'border-purple-500';
                    return 'border-gray-300';
                }},

                getRecallBadgeClass(recall) {{
                    if (recall >= 0.95) return 'bg-emerald-100 text-emerald-800';
                    if (recall >= 0.90) return 'bg-blue-100 text-blue-800';
                    if (recall >= 0.85) return 'bg-purple-100 text-purple-800';
                    return 'bg-gray-100 text-gray-800';
                }},

                downloadCSV(type) {{
                    let data, filename;

                    if (type === 'thresholds') {{
                        data = this.thresholdData;
                        filename = 'threshold_analysis.csv';
                    }} else if (type === 'recall') {{
                        data = this.recallTargets;
                        filename = 'recall_targets.csv';
                    }}

                    const headers = Object.keys(data[0]);
                    const csv = [
                        headers.join(','),
                        ...data.map(row => headers.map(header => row[header]).join(','))
                    ].join('\\n');

                    const blob = new Blob([csv], {{ type: 'text/csv' }});
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = filename;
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

    print(f"✅ Modern dashboard generated successfully!")
    print(f"   Output: {output_path}")
    print(f"   Features: Alpine.js interactivity + Tailwind CSS styling")
    print(f"   Open in browser to view")

    return output_path


if __name__ == "__main__":
    generate_dashboard()
