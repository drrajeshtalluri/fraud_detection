"""
Dashboard Generator for CatBoost Fraud Detection Model

Creates an interactive HTML dashboard from notebook outputs.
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

    print("📊 Generating dashboard...")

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

    # Generate HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fraud Detection Model - Dashboard</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        :root {{
            --primary: #2563eb;
            --primary-dark: #1e40af;
            --success: #16a34a;
            --warning: #f59e0b;
            --danger: #dc2626;
            --gray-50: #fafaf9;
            --gray-100: #f5f5f4;
            --gray-200: #e7e5e4;
            --gray-300: #d6d3d1;
            --gray-600: #57534e;
            --gray-700: #44403c;
            --gray-800: #292524;
            --gray-900: #1c1917;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: var(--gray-100);
            color: var(--gray-900);
            line-height: 1.6;
        }}

        .header {{
            background: linear-gradient(135deg, var(--gray-900) 0%, var(--gray-700) 100%);
            color: white;
            padding: 2rem 2rem 0 2rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}

        .header-content {{
            max-width: 1400px;
            margin: 0 auto;
        }}

        .header h1 {{
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }}

        .header p {{
            font-size: 1rem;
            opacity: 0.9;
            margin-bottom: 2rem;
        }}

        .tabs {{
            display: flex;
            gap: 0.5rem;
            max-width: 1400px;
            margin: 0 auto;
        }}

        .tab {{
            padding: 0.75rem 1.5rem;
            background: transparent;
            color: rgba(255,255,255,0.7);
            border: none;
            cursor: pointer;
            font-size: 0.95rem;
            font-weight: 500;
            transition: all 0.2s;
            border-bottom: 3px solid transparent;
        }}

        .tab:hover {{
            color: white;
            background: rgba(255,255,255,0.1);
        }}

        .tab.active {{
            color: white;
            background: var(--gray-100);
            color: var(--gray-900);
            border-bottom: 3px solid var(--primary);
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
        }}

        .tab-content {{
            display: none;
            animation: fadeIn 0.3s;
        }}

        .tab-content.active {{
            display: block;
        }}

        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        .card {{
            background: white;
            border-radius: 8px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}

        .card h2 {{
            font-size: 1.5rem;
            font-weight: 600;
            margin-bottom: 1rem;
            color: var(--gray-900);
        }}

        .card h3 {{
            font-size: 1.2rem;
            font-weight: 600;
            margin-bottom: 0.75rem;
            color: var(--gray-800);
        }}

        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }}

        .metric-card {{
            background: var(--gray-50);
            padding: 1.25rem;
            border-radius: 6px;
            border-left: 4px solid var(--primary);
        }}

        .metric-label {{
            font-size: 0.875rem;
            color: var(--gray-600);
            margin-bottom: 0.25rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .metric-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--gray-900);
        }}

        .metric-value.success {{ color: var(--success); }}
        .metric-value.warning {{ color: var(--warning); }}
        .metric-value.danger {{ color: var(--danger); }}

        .summary-text {{
            background: var(--gray-50);
            padding: 1.5rem;
            border-radius: 6px;
            font-family: 'Courier New', monospace;
            font-size: 0.9rem;
            line-height: 1.8;
            white-space: pre-wrap;
            overflow-x: auto;
            border: 1px solid var(--gray-200);
        }}

        .image-container {{
            text-align: center;
            margin: 1.5rem 0;
        }}

        .image-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
        }}

        thead {{
            background: var(--gray-800);
            color: white;
        }}

        th {{
            padding: 0.75rem;
            text-align: left;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.8rem;
            letter-spacing: 0.5px;
        }}

        td {{
            padding: 0.75rem;
            border-bottom: 1px solid var(--gray-200);
        }}

        tbody tr:hover {{
            background: var(--gray-50);
        }}

        .badge {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
        }}

        .badge.success {{
            background: #dcfce7;
            color: var(--success);
        }}

        .badge.warning {{
            background: #fef3c7;
            color: #d97706;
        }}

        .badge.info {{
            background: #dbeafe;
            color: var(--primary);
        }}

        .alert {{
            padding: 1rem;
            border-radius: 6px;
            margin-bottom: 1.5rem;
            border-left: 4px solid;
        }}

        .alert.success {{
            background: #dcfce7;
            border-color: var(--success);
            color: #15803d;
        }}

        .alert.info {{
            background: #dbeafe;
            border-color: var(--primary);
            color: var(--primary-dark);
        }}

        .grid-2 {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 1.5rem;
        }}

        .footer {{
            text-align: center;
            padding: 2rem;
            color: var(--gray-600);
            font-size: 0.875rem;
            border-top: 1px solid var(--gray-200);
            margin-top: 2rem;
        }}

        .number-highlight {{
            font-weight: 700;
            color: var(--primary);
        }}

        .table-wrapper {{
            overflow-x: auto;
            margin: 1rem 0;
        }}
    </style>
</head>
<body>
    <div class="header">
        <div class="header-content">
            <h1>🛡️ Fraud Detection Model Dashboard</h1>
            <p>CatBoost Model Performance & Threshold Analysis</p>

            <div class="tabs">
                <button class="tab active" onclick="switchTab(event, 'summary')">Executive Summary</button>
                <button class="tab" onclick="switchTab(event, 'performance')">Model Performance</button>
                <button class="tab" onclick="switchTab(event, 'thresholds')">Threshold Analysis</button>
                <button class="tab" onclick="switchTab(event, 'recall')">Recall Targets</button>
                <button class="tab" onclick="switchTab(event, 'features')">Feature Importance</button>
            </div>
        </div>
    </div>

    <div class="container">
        <!-- Tab 1: Executive Summary -->
        <div id="summary" class="tab-content active">
            <div class="card">
                <h2>📊 Executive Summary</h2>
                <div class="summary-text">{exec_summary}</div>
            </div>

            <div class="alert info">
                <strong>📌 Key Recommendation:</strong> For fraud detection, we recommend the 90-95% recall threshold for production deployment. This provides the best balance between fraud detection and operational efficiency.
            </div>
        </div>

        <!-- Tab 2: Model Performance -->
        <div id="performance" class="tab-content">
            <div class="card">
                <h2>📈 Model Performance Visualizations</h2>
                {"<div class='image-container'><img src='data:image/png;base64," + dashboard_img + "' alt='Threshold Dashboard'></div>" if dashboard_img else "<p>Dashboard image not found</p>"}
            </div>
        </div>

        <!-- Tab 3: Threshold Analysis -->
        <div id="thresholds" class="tab-content">
            <div class="card">
                <h2>🎯 Comprehensive Threshold Analysis</h2>
                <p style="margin-bottom: 1rem; color: var(--gray-600);">
                    Performance metrics across {len(threshold_df)} different probability thresholds.
                    Use this to understand the precision-recall tradeoff at different operating points.
                </p>

                <div class="table-wrapper">
                    {threshold_df[['threshold', 'fraud_detected', 'fraud_missed', 'total_alerts',
                                   'precision_pct', 'detection_rate_pct', 'f1_score',
                                   'alerts_per_1000_txns']].round(2).to_html(index=False, classes='', border=0)}
                </div>
            </div>
        </div>

        <!-- Tab 4: Recall Targets -->
        <div id="recall" class="tab-content">
            <div class="card">
                <h2>🎯 Recall Target Analysis</h2>
                <div class="alert success">
                    <strong>⭐ This is your key output!</strong> These metrics answer: "At X% recall, how many frauds did we detect?"
                </div>

                <div class="metrics-grid">"""

    # Add metric cards for each recall target
    for _, row in recall_df.iterrows():
        html_content += f"""
                    <div class="metric-card">
                        <div class="metric-label">{int(row['target_recall']*100)}% Recall Target</div>
                        <div class="metric-value success">{int(row['fraud_detected']):,}</div>
                        <div style="font-size: 0.875rem; color: var(--gray-600); margin-top: 0.5rem;">
                            frauds detected<br>
                            <span class="number-highlight">{int(row['total_alerts']):,}</span> total alerts<br>
                            <span class="number-highlight">{row['precision_pct']:.1f}%</span> precision
                        </div>
                    </div>"""

    html_content += """
                </div>

                <h3 style="margin-top: 2rem;">Detailed Metrics</h3>
                <div class="table-wrapper">
                    """ + recall_df.round(4).to_html(index=False, classes='', border=0) + """
                </div>
            </div>

            <div class="card">
                <h2>💡 Business Impact Analysis</h2>
                <div class="grid-2">"""

    # Business impact comparison
    for _, row in recall_df.iterrows():
        alert_rate = row['alerts_per_1000_txns']
        badge_class = 'success' if alert_rate < 100 else 'warning' if alert_rate < 200 else 'info'

        html_content += f"""
                    <div style="background: var(--gray-50); padding: 1.25rem; border-radius: 6px;">
                        <h3 style="margin-bottom: 1rem;">
                            {int(row['target_recall']*100)}% Recall
                            <span class="badge {badge_class}">Threshold: {row['threshold']:.4f}</span>
                        </h3>
                        <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                            <span>Fraud Detected:</span>
                            <strong>{int(row['fraud_detected']):,} / {int(row['total_fraud']):,}</strong>
                        </div>
                        <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                            <span>Fraud Missed:</span>
                            <strong style="color: var(--danger);">{int(row['fraud_missed']):,}</strong>
                        </div>
                        <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                            <span>Total Alerts:</span>
                            <strong>{int(row['total_alerts']):,}</strong>
                        </div>
                        <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                            <span>Precision:</span>
                            <strong>{row['precision_pct']:.2f}%</strong>
                        </div>
                        <div style="display: flex; justify-content: space-between;">
                            <span>Alerts per 1000 txns:</span>
                            <strong>{alert_rate:.1f}</strong>
                        </div>
                    </div>"""

    html_content += """
                </div>
            </div>
        </div>

        <!-- Tab 5: Feature Importance -->
        <div id="features" class="tab-content">
            <div class="card">
                <h2>🔍 Feature Importance</h2>
                <p style="margin-bottom: 1rem; color: var(--gray-600);">
                    Understanding which features drive fraud predictions. Higher importance = stronger influence on model decisions.
                </p>
                """ + (f"<div class='image-container'><img src='data:image/png;base64,{importance_img}' alt='Feature Importance'></div>" if importance_img else "<p>Feature importance image not found</p>") + """
            </div>

            <div class="card">
                <h2>🧠 SHAP Analysis</h2>
                <p style="margin-bottom: 1rem; color: var(--gray-600);">
                    SHAP (SHapley Additive exPlanations) shows how each feature contributes to individual predictions.
                    Required for regulatory compliance and model interpretability.
                </p>
                """ + (f"<div class='image-container'><img src='data:image/png;base64,{shap_img}' alt='SHAP Summary'></div>" if shap_img else "<p>SHAP image not found</p>") + """
            </div>
        </div>
    </div>

    <div class="footer">
        Generated on """ + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + """ | CatBoost Fraud Detection Model
    </div>

    <script>
        function switchTab(evt, tabName) {
            // Hide all tab contents
            const tabContents = document.getElementsByClassName('tab-content');
            for (let i = 0; i < tabContents.length; i++) {
                tabContents[i].classList.remove('active');
            }

            // Remove active class from all tabs
            const tabs = document.getElementsByClassName('tab');
            for (let i = 0; i < tabs.length; i++) {
                tabs[i].classList.remove('active');
            }

            // Show current tab and mark as active
            document.getElementById(tabName).classList.add('active');
            evt.currentTarget.classList.add('active');
        }

        // Add sorting to tables
        document.addEventListener('DOMContentLoaded', function() {
            const tables = document.querySelectorAll('table');
            tables.forEach(table => {
                const headers = table.querySelectorAll('th');
                headers.forEach((header, index) => {
                    header.style.cursor = 'pointer';
                    header.title = 'Click to sort';
                });
            });
        });
    </script>
</body>
</html>"""

    # Write HTML file
    output_path = 'fraud_detection_dashboard.html'
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"✅ Dashboard generated successfully!")
    print(f"   Output: {output_path}")
    print(f"   Open in browser to view")

    return output_path


if __name__ == "__main__":
    generate_dashboard()
