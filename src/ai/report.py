"""
Automated Executive Report Generator (HTML & PDF)
Produces publication-grade Data Science & ML Executive Reports.
"""

import io
import time
from typing import Dict, Any, List, Optional
import pandas as pd
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

from src.utils.logger import logger

class ExecutiveReportGenerator:
    """Generates standalone HTML and downloadable PDF reports."""
    
    @classmethod
    def generate_html_report(cls, context: Dict[str, Any]) -> str:
        """Create a styled, standalone HTML report."""
        dataset_name = context.get("dataset_name", "Dataset")
        rows = context.get("total_rows", 0)
        cols = context.get("total_cols", 0)
        target_col = context.get("target_col", "N/A")
        problem_type = context.get("problem_type", "Machine Learning")
        quality_score = context.get("quality_score", 100)
        best_model_name = context.get("best_model_name", "N/A")
        best_metric = context.get("best_metric", "N/A")
        executive_summary = context.get("executive_summary", "Summary not generated.")
        
        leaderboard_df = context.get("leaderboard_df", pd.DataFrame())
        leaderboard_html = leaderboard_df.to_html(classes="report-table", index=False) if not leaderboard_df.empty else "<p>No models trained.</p>"
        
        top_features_df = context.get("top_features_df", pd.DataFrame())
        top_feat_html = top_features_df.head(8).to_html(classes="report-table", index=False) if not top_features_df.empty else "<p>No feature importance calculated.</p>"
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>AI Data Scientist Executive Report — {dataset_name}</title>
    <style>
        body {{
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
            background-color: #0b0e14;
            color: #e2e8f0;
            line-height: 1.6;
            margin: 0;
            padding: 40px 20px;
        }}
        .report-container {{
            max-width: 960px;
            margin: 0 auto;
            background: #121826;
            border-radius: 12px;
            border: 1px solid #1e293b;
            padding: 40px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        }}
        h1, h2, h3 {{ color: #00f0ff; }}
        h1 {{ border-bottom: 2px solid #3b82f6; padding-bottom: 12px; }}
        .badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 14px;
            font-weight: 600;
            background: rgba(0, 240, 255, 0.15);
            color: #00f0ff;
            border: 1px solid #00f0ff;
            margin-right: 8px;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin: 24px 0;
        }}
        .kpi-card {{
            background: #182234;
            border-radius: 8px;
            padding: 16px;
            border: 1px solid #2d3748;
            text-align: center;
        }}
        .kpi-val {{
            font-size: 26px;
            font-weight: bold;
            color: #00ff88;
        }}
        .kpi-label {{
            font-size: 13px;
            color: #94a3b8;
            text-transform: uppercase;
        }}
        .report-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 16px 0;
            font-size: 14px;
        }}
        .report-table th {{
            background: #1e293b;
            color: #00f0ff;
            text-align: left;
            padding: 10px;
            border-bottom: 2px solid #3b82f6;
        }}
        .report-table td {{
            padding: 10px;
            border-bottom: 1px solid #2d3748;
        }}
        .section-box {{
            background: #151d2e;
            border-left: 4px solid #00f0ff;
            padding: 20px;
            border-radius: 4px;
            margin: 24px 0;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            font-size: 13px;
            color: #64748b;
        }}
    </style>
</head>
<body>
    <div class="report-container">
        <h1>🤖 AI Data Scientist Executive Report</h1>
        <p>
            <span class="badge">Dataset: {dataset_name}</span>
            <span class="badge">Problem: {problem_type}</span>
            <span class="badge">Target: {target_col}</span>
        </p>

        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-val">{rows:,}</div>
                <div class="kpi-label">Observations</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-val">{cols}</div>
                <div class="kpi-label">Features</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-val">{quality_score}/100</div>
                <div class="kpi-label">Data Quality Score</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-val">{best_model_name}</div>
                <div class="kpi-label">Champion Model</div>
            </div>
        </div>

        <h2>📌 Executive Analysis &amp; Strategic Recommendations</h2>
        <div class="section-box">
            {executive_summary.replace(chr(10), '<br>')}
        </div>

        <h2>🏆 AutoML Model Benchmark Leaderboard</h2>
        {leaderboard_html}

        <h2>🎯 Top Feature Drivers &amp; Explainability</h2>
        {top_feat_html}

        <div class="footer">
            Generated autonomously by <b>AI Data Scientist Agent</b> • {time.strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>
"""
        return html

    @classmethod
    def generate_pdf_report(cls, context: Dict[str, Any]) -> Optional[bytes]:
        """Create a PDF report using ReportLab."""
        if not HAS_REPORTLAB:
            return None
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
        
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'ReportTitle', parent=styles['Heading1'], fontSize=20, textColor=colors.HexColor('#1e3a8a'), spaceAfter=12
        )
        heading_style = ParagraphStyle(
            'ReportHeading', parent=styles['Heading2'], fontSize=14, textColor=colors.HexColor('#0284c7'), spaceAfter=8
        )
        body_style = ParagraphStyle(
            'ReportBody', parent=styles['Normal'], fontSize=10, textColor=colors.HexColor('#1f2937'), leading=14, spaceAfter=6
        )
        
        story = []
        
        # Title
        story.append(Paragraph("AI Data Scientist — Executive Analysis Report", title_style))
        story.append(Paragraph(f"<b>Dataset:</b> {context.get('dataset_name', 'Dataset')} | <b>Task:</b> {context.get('problem_type', 'ML')} | <b>Target:</b> {context.get('target_col', 'N/A')}", body_style))
        story.append(Spacer(1, 12))
        
        # Key Stats Table
        data_kpi = [
            ["Metric", "Value", "Metric", "Value"],
            ["Total Rows", f"{context.get('total_rows', 0):,}", "Quality Score", f"{context.get('quality_score', 100)}/100"],
            ["Total Columns", f"{context.get('total_cols', 0)}", "Champion Model", f"{context.get('best_model_name', 'N/A')}"],
        ]
        t = Table(data_kpi, colWidths=[120, 140, 120, 140])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e0f2fe')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#0f172a')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#94a3b8')),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
        ]))
        story.append(t)
        story.append(Spacer(1, 14))
        
        # Executive Summary
        story.append(Paragraph("Executive Summary & Strategic Insights", heading_style))
        raw_summary = context.get("executive_summary", "Summary not available.")
        # Strip markdown hashes
        clean_summary = raw_summary.replace("###", "").replace("##", "").replace("#", "").replace("**", "")
        for line in clean_summary.split("\n"):
            if line.strip():
                story.append(Paragraph(line.strip(), body_style))
                
        story.append(Spacer(1, 14))
        
        # Leaderboard Table
        story.append(Paragraph("AutoML Model Benchmark Leaderboard", heading_style))
        leaderboard_df = context.get("leaderboard_df", pd.DataFrame())
        if not leaderboard_df.empty:
            cols = list(leaderboard_df.columns[:5])
            table_data = [cols]
            for _, r in leaderboard_df.head(6).iterrows():
                table_data.append([str(r[c]) for c in cols])
            t_lead = Table(table_data)
            t_lead.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3b82f6')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
            ]))
            story.append(t_lead)
            
        doc.build(story)
        buffer.seek(0)
        return buffer.read()
