# -*- coding: utf-8 -*-
"""
Job Classification Analytics Dashboard (PySpark MLlib)
Design System: Data-Dense Light Analytics (Fira Sans + Fira Code, High-Contrast Coral/Slate)
"""
from __future__ import annotations

import html
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from services.analytics_engine import (
    BASELINE_TOP1_ACC,
    compute_confusion_and_pairs,
    compute_dashboard_kpis,
    generate_fallback_data,
    load_evaluation_artifacts,
)
from services.geo_mapper import aggregate_geo_summary, enrich_locations
from services.insights_content import (
    ANALYTICAL_CONCLUSIONS,
    MAP_AND_TABLEAU_GUIDE,
    PROJECT_GOAL,
    TOP1_VS_TOP2_EXPLANATION,
)

# ==============================================================================
# 1. PAGE CONFIG & DESIGN SYSTEM (NO EMOJI ICONS, HIGH-CONTRAST LIGHT MODE)
# ==============================================================================
st.set_page_config(
    page_title="Job Classification Analytics — PySpark MLlib",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE_MAIN = ["#EA580C", "#1E293B", "#BE123C", "#F59E0B", "#0F766E", "#64748B"]
HEATMAP_SCALE = ["#FFF7ED", "#FED7AA", "#FB923C", "#EA580C", "#9A3412"]

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600;700&family=Fira+Sans:wght@400;500;600;700&display=swap');

    :root {
        --bg-canvas: #F8FAFC;
        --bg-card: #FFFFFF;
        --border-subtle: #E2E8F0;
        --text-primary: #0F172A;
        --text-secondary: #475569;
        --accent-coral: #EA580C;
        --accent-crimson: #BE123C;
        --accent-slate: #1E293B;
        --accent-tint: #FFF7ED;
    }

    html, body, [class*="css"] {
        font-family: 'Fira Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
    }

    .stApp {
        background-color: var(--bg-canvas);
        color: var(--text-primary);
    }

    header[data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.92);
        border-bottom: 1px solid var(--border-subtle);
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid var(--border-subtle);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem;
    }

    .brand-header {
        display: flex;
        align-items: center;
        gap: 12px;
        padding-bottom: 14px;
        margin-bottom: 16px;
        border-bottom: 1px solid var(--border-subtle);
    }
    .brand-mark {
        width: 36px;
        height: 36px;
        border-radius: 8px;
        background-color: var(--accent-coral);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .brand-title {
        font-size: 1rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.2;
    }
    .brand-sub {
        font-size: 0.78rem;
        color: var(--text-secondary);
        font-weight: 500;
    }

    /* Top Header Bar */
    .topbar {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 18px;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
    }
    .topbar h1 {
        margin: 0;
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.015em;
    }
    .topbar p {
        margin: 4px 0 0 0;
        font-size: 0.875rem;
        color: var(--text-secondary);
    }
    .topbar-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
    }
    .meta-tag {
        font-family: 'Fira Code', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 5px 10px;
        border-radius: 6px;
        background: #F1F5F9;
        color: #1E293B;
        border: 1px solid #CBD5E1;
    }
    .meta-tag.primary {
        background: #FFF7ED;
        color: #9A3412;
        border-color: #FDBA74;
    }

    /* KPI Cards */
    .kpi-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-secondary);
        margin-bottom: 6px;
    }
    .kpi-value {
        font-family: 'Fira Code', monospace;
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.15;
    }
    .kpi-value.accent {
        color: var(--accent-coral);
    }
    .kpi-note {
        font-size: 0.80rem;
        color: var(--text-secondary);
        margin-top: 6px;
        font-weight: 500;
        line-height: 1.4;
    }
    .kpi-note strong {
        color: #0F172A;
    }

    /* Section Card & Analytical Takeaways */
    .panel-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .panel-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 4px;
    }
    .panel-sub {
        font-size: 0.82rem;
        color: var(--text-secondary);
        margin-bottom: 12px;
        line-height: 1.45;
    }
    .finding-row {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 3px solid var(--accent-coral);
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 10px;
    }
    .finding-row.crimson {
        border-left-color: var(--accent-crimson);
    }
    .finding-row.slate {
        border-left-color: var(--accent-slate);
    }
    .finding-head {
        font-size: 0.86rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 3px;
    }
    .finding-metric {
        font-family: 'Fira Code', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        color: #9A3412;
        background: #FFF7ED;
        border: 1px solid #FED7AA;
        border-radius: 4px;
        padding: 2px 7px;
        display: inline-block;
        margin-bottom: 5px;
    }
    .finding-body {
        font-size: 0.81rem;
        color: var(--text-secondary);
        line-height: 1.48;
    }

    /* Highlight Grid inside Goal Card */
    .highlight-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px;
        margin-top: 10px;
    }
    @media (max-width: 768px) {
        .highlight-grid {
            grid-template-columns: 1fr;
        }
    }
    .highlight-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 10px 12px;
    }
    .highlight-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #475569;
    }
    .highlight-val {
        font-size: 0.86rem;
        font-weight: 700;
        color: #0F172A;
        margin: 2px 0 4px 0;
    }
    .highlight-detail {
        font-size: 0.78rem;
        color: #475569;
        line-height: 1.4;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 16px;
    }
    .stTabs [data-baseweb="tab"],
    .stTabs [data-baseweb="tab"] p,
    .stTabs [data-baseweb="tab"] span {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        background-color: transparent;
        border-radius: 8px 8px 0 0;
        font-size: 0.88rem;
        padding: 0 16px;
        cursor: pointer;
        transition: color 0.15s ease, background-color 0.15s ease;
    }
    .stTabs [data-baseweb="tab"]:hover,
    .stTabs [data-baseweb="tab"]:hover p,
    .stTabs [data-baseweb="tab"]:hover span {
        color: var(--text-primary) !important;
        background-color: #F1F5F9;
    }
    .stTabs [aria-selected="true"],
    .stTabs [aria-selected="true"] p,
    .stTabs [aria-selected="true"] span {
        color: #EA580C !important;
        font-weight: 700 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        border-top: 2px solid var(--accent-coral) !important;
        border-left: 1px solid var(--border-subtle);
        border-right: 1px solid var(--border-subtle);
    }

    /* Accessible focus & buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid #CBD5E1;
        color: #0F172A;
        background-color: #FFFFFF;
        cursor: pointer;
        transition: border-color 0.15s ease, color 0.15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: var(--accent-coral);
        color: var(--accent-coral);
    }
    button:focus-visible, input:focus-visible, select:focus-visible {
        outline: 2px solid var(--accent-coral) !important;
        outline-offset: 2px !important;
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            transition: none !important;
            animation: none !important;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _style_chart(fig: go.Figure, height: int = 350) -> go.Figure:
    """Apply clean, high-contrast light styling across all Plotly visualizations."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Fira Sans, sans-serif", color="#0F172A", size=12),
        height=height,
        xaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", title_font=dict(color="#334155")),
        yaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", title_font=dict(color="#334155")),
    )
    return fig


def _format_delta(delta: float) -> str:
    """Format fractional delta as signed percentage points (e.g. +8.84% or +5.07%)."""
    pct = delta * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.2f}%"


# ==============================================================================
# 2. CACHED DATA LOADER & GEO ENRICHMENT
# ==============================================================================
@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load evaluation artifacts via backend analytics engine (cached)."""
    return load_evaluation_artifacts()


@st.cache_data
def load_enriched_predictions() -> pd.DataFrame:
    """Load predictions and enrich with normalized Indonesian province/city/lat/lon."""
    df_preds, _, _ = load_data()
    return enrich_locations(df_preds)


df_preds_all = load_enriched_predictions()
_, df_metrics, df_report = load_data()

# ==============================================================================
# 3. SIDEBAR: FILTERS & DATASET CONTEXT
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-header">
            <div class="brand-mark" aria-hidden="true">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M3 3v18h18"></path>
                    <path d="M18 17V9"></path>
                    <path d="M13 17V5"></path>
                    <path d="M8 17v-3"></path>
                </svg>
            </div>
            <div>
                <div class="brand-title">Job Analytics</div>
                <div class="brand-sub">PySpark MLlib Evaluation</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Filter Analisis Data**")
    model_options = (
        df_metrics["Model"].tolist()
        if "Model" in df_metrics.columns
        else ["Logistic Regression (L2 Normalized)", "Multinomial Naive Bayes"]
    )
    selected_model = st.selectbox("Model Pembanding Aktif", model_options, index=0)

    available_sources = ["All"] + sorted([str(s) for s in df_preds_all["source"].dropna().unique().tolist()])
    selected_source = st.selectbox("Platform Sumber", available_sources, index=0)

    multi_role_option = st.radio("Status Multi-Role", ["All", "Single Role (0)", "Multi Role (1)"], index=0)

    all_cats = sorted(df_preds_all["category_label"].dropna().unique().tolist())
    selected_cats = st.multiselect("Kategori Aktual", all_cats, default=all_cats)

    st.markdown("---")
    st.caption("Dataset: 78.604 lowongan (13 kategori)")
    st.caption("Holdout Test Set: 16.882 baris")
    st.caption("Pipeline: TF-IDF (ttl_ prefix + Bigram) + L2 Norm")

# Apply active filters
df_filtered = df_preds_all.copy()
if selected_source != "All":
    df_filtered = df_filtered[df_filtered["source"].astype(str) == selected_source]
if multi_role_option == "Single Role (0)":
    df_filtered = df_filtered[df_filtered["is_multi_role"] == 0]
elif multi_role_option == "Multi Role (1)":
    df_filtered = df_filtered[df_filtered["is_multi_role"] == 1]
if selected_cats:
    df_filtered = df_filtered[df_filtered["category_label"].isin(selected_cats)]

# Compute dynamic KPIs for active model & filtered segment
kpis = compute_dashboard_kpis(df_filtered, df_metrics, selected_model)
acc_val = kpis["top1_acc"]
top1_delta_str = _format_delta(kpis["top1_delta"])
baseline_pct_str = f"{BASELINE_TOP1_ACC * 100:.2f}%"
top2_val = kpis["top2_acc"]
f1_val = kpis["weighted_f1"]
curr_total = kpis["filtered_count"]
curr_acc = kpis["filtered_acc"]

# ==============================================================================
# 4. TOP HEADER BAR
# ==============================================================================
st.markdown(
    f"""
    <div class="topbar">
        <div>
            <h1>Dashboard Analitik Klasifikasi Kategori Lowongan Kerja</h1>
            <p>Evaluasi model PySpark MLlib (Logistic Regression vs Multinomial Naive Bayes) serta pemetaan pasar kerja Indonesia.</p>
        </div>
        <div class="topbar-meta">
            <span class="meta-tag primary">{html.escape(selected_model)}</span>
            <span class="meta-tag">Test Rows: {curr_total:,}</span>
            <span class="meta-tag">13 Kategori</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 5. FIVE ANALYTICAL TABS
# ==============================================================================
tab1, tab_map, tab2, tab3, tab4 = st.tabs([
    "Ringkasan & Kesimpulan",
    "Peta Indonesia & Tableau",
    "Confusion Matrix & Error Analysis",
    "Distribusi Pasar & Gaji",
    "Eksplorasi & Audit Data",
])

# ------------------------------------------------------------------------------
# TAB 1: EXECUTIVE SUMMARY, GOAL, TOP-1/TOP-2 EXPLANATION & CONCLUSIONS
# ------------------------------------------------------------------------------
with tab1:
    # Top 4 KPI Cards (dynamic delta vs baseline 70.32%)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card" title="Ketepatan model saat hanya memilih 1 kategori dengan probabilitas tertinggi.">
                <div class="kpi-label">Prediksi Utama (Top-1)</div>
                <div class="kpi-value accent">{acc_val * 100:.2f}%</div>
                <div class="kpi-note">
                    Perbandingan vs baseline <strong>{baseline_pct_str}</strong>:
                    <strong>{top1_delta_str}</strong> ({html.escape(selected_model.split('(')[0].strip())})
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card" title="Proporsi data uji di mana kategori sebenarnya masuk ke dalam 2 prediksi teratas model (menangani lowongan hybrid/multi-role).">
                <div class="kpi-label">Rekomendasi Top-2</div>
                <div class="kpi-value">{top2_val * 100:.2f}%</div>
                <div class="kpi-note">Kategori benar masuk dalam <strong>2 rekomendasi teratas</strong> (solusi peran multi-role)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card" title="Rata-rata tertimbang Precision dan Recall di seluruh 13 kategori.">
                <div class="kpi-label">Weighted F1-Score</div>
                <div class="kpi-value">{f1_val * 100:.2f}%</div>
                <div class="kpi-note">Waktu latih model: <strong>{kpis['training_time_sec']:.2f} dtk</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card" title="Jumlah baris data uji sesuai filter sidebar aktif.">
                <div class="kpi-label">Sampel Uji Terfilter</div>
                <div class="kpi-value">{curr_total:,}</div>
                <div class="kpi-note">Akurasi segmen aktif: <strong>{curr_acc * 100:.1f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Tujuan Proyek & Penjelasan Top-1 vs Top-2
    c_goal, c_top12 = st.columns([1.15, 1.0])
    with c_goal:
        highlights_html = "".join(
            f"""
            <div class="highlight-box">
                <div class="highlight-label">{html.escape(item['label'])}</div>
                <div class="highlight-val">{html.escape(item['value'])}</div>
                <div class="highlight-detail">{html.escape(item['detail'])}</div>
            </div>
            """
            for item in PROJECT_GOAL["highlights"]
        )
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-title">{html.escape(PROJECT_GOAL['title'])}</div>
                <div class="panel-sub">{html.escape(PROJECT_GOAL['summary'])}</div>
                <div class="highlight-grid">{highlights_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_top12:
        metrics_rows_html = "".join(
            f"""
            <div class="finding-row {'slate' if idx == 1 else ''}">
                <div class="finding-head">{html.escape(m['name'])} &mdash; LR {html.escape(m['lr_score'])} | NB {html.escape(m['nb_score'])}</div>
                <div class="finding-body">{html.escape(m['meaning'])}</div>
            </div>
            """
            for idx, m in enumerate(TOP1_VS_TOP2_EXPLANATION["metrics"])
        )
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-title">{html.escape(TOP1_VS_TOP2_EXPLANATION['title'])}</div>
                <div class="panel-sub">{html.escape(TOP1_VS_TOP2_EXPLANATION['summary'])}</div>
                {metrics_rows_html}
                <div class="finding-row crimson">
                    <div class="finding-head">Implikasi Praktis</div>
                    <div class="finding-body">{html.escape(TOP1_VS_TOP2_EXPLANATION['takeaway'])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 1 Charts: Radial Accuracy Gauge + Support vs F1-Score + Model Comparison
    c_left, c_mid, c_right = st.columns([0.9, 1.35, 1.15])

    with c_left:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Pencapaian Prediksi Utama (Top-1)</div>'
            '<div class="panel-sub">Proporsi prediksi tepat pada holdout test set</div>',
            unsafe_allow_html=True,
        )
        fig_gauge = go.Figure(
            data=[
                go.Pie(
                    values=[acc_val, max(0.0, 1.0 - acc_val)],
                    labels=["Prediksi Tepat", "Meleset"],
                    hole=0.72,
                    sort=False,
                    direction="clockwise",
                    marker=dict(colors=["#EA580C", "#F1F5F9"]),
                    textinfo="none",
                    hovertemplate="%{label}: %{percent}<extra></extra>",
                )
            ]
        )
        fig_gauge.add_annotation(
            text=f"<b>{acc_val * 100:.1f}%</b><br><span style='font-size:11px;color:#475569'>Top-1 ({top1_delta_str})</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20, family="Fira Code, monospace", color="#0F172A"),
        )
        fig_gauge.update_layout(
            showlegend=True,
            legend=dict(orientation="h", y=-0.1, x=0.15),
            margin=dict(l=10, r=10, t=10, b=30),
        )
        _style_chart(fig_gauge, height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_mid:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Support vs F1-Score per Kategori</div>'
            '<div class="panel-sub">Mengidentifikasi kategori stabil vs bottleneck jumlah sampel</div>',
            unsafe_allow_html=True,
        )
        rep_plot = df_report.copy()
        rep_plot["Tingkat"] = np.where(
            rep_plot["F1-Score"] >= 0.80,
            "Tinggi (>= 80%)",
            np.where(rep_plot["F1-Score"] >= 0.65, "Menengah (65-79%)", "Rendah (< 65%)"),
        )
        fig_scatter = px.scatter(
            rep_plot,
            x="Support",
            y="F1-Score",
            size="Support",
            color="Tingkat",
            hover_name="Kategori",
            text="Kategori",
            color_discrete_map={
                "Tinggi (>= 80%)": "#EA580C",
                "Menengah (65-79%)": "#1E293B",
                "Rendah (< 65%)": "#BE123C",
            },
        )
        fig_scatter.update_traces(textposition="top center", textfont=dict(size=10))
        fig_scatter.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(range=[0.05, 1.05], tickformat=".0%", title="F1-Score"),
            xaxis=dict(title="Jumlah Data Uji (Support)"),
            legend=dict(orientation="h", y=-0.22, x=0.0, title=None),
        )
        _style_chart(fig_scatter, height=300)
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_right:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Komparasi LR vs Naive Bayes</div>'
            '<div class="panel-sub">Logistic Regression unggul di seluruh metrik akurasi & F1</div>',
            unsafe_allow_html=True,
        )
        metric_cols = [
            c
            for c in ["Top-1 Accuracy", "Top-2 Accuracy", "Weighted Precision", "Weighted Recall", "Weighted F1-Score"]
            if c in df_metrics.columns
        ]
        df_m_melt = df_metrics.melt(id_vars=["Model"], value_vars=metric_cols, var_name="Metrik", value_name="Skor")
        fig_bar = px.bar(
            df_m_melt,
            x="Metrik",
            y="Skor",
            color="Model",
            barmode="group",
            text_auto=".1%",
            color_discrete_sequence=["#EA580C", "#1E293B"],
        )
        fig_bar.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(range=[0.6, 1.0], tickformat=".0%", title="Skor"),
            xaxis=dict(title=None, tickangle=18),
            legend=dict(orientation="h", y=-0.28, x=0.0, title=None),
        )
        _style_chart(fig_bar, height=300)
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 2: Overlapping Smooth Area Chart + Structured Analytical Conclusions
    c_area, c_conc = st.columns([1.3, 1.15])

    with c_area:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Sebaran Aktual vs Prediksi per Kategori</div>'
            '<div class="panel-sub">Kurva distribusi jumlah lowongan aktual dibanding hasil klasifikasi model</div>',
            unsafe_allow_html=True,
        )
        act_cnt = df_filtered["category_label"].value_counts().reset_index()
        act_cnt.columns = ["Kategori", "Aktual"]
        prd_cnt = df_filtered["predicted_category"].value_counts().reset_index()
        prd_cnt.columns = ["Kategori", "Prediksi"]
        area_df = pd.merge(act_cnt, prd_cnt, on="Kategori", how="outer").fillna(0).sort_values("Aktual", ascending=False)

        fig_area = go.Figure()
        fig_area.add_trace(
            go.Scatter(
                x=area_df["Kategori"],
                y=area_df["Aktual"],
                name="Aktual",
                mode="lines+markers",
                line=dict(color="#1E293B", width=2.5, shape="spline"),
                fill="tozeroy",
                fillcolor="rgba(30, 41, 59, 0.12)",
            )
        )
        fig_area.add_trace(
            go.Scatter(
                x=area_df["Kategori"],
                y=area_df["Prediksi"],
                name="Prediksi Model",
                mode="lines+markers",
                line=dict(color="#EA580C", width=2.5, shape="spline"),
                fill="tozeroy",
                fillcolor="rgba(234, 88, 12, 0.16)",
            )
        )
        fig_area.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(tickangle=30, title=None),
            yaxis=dict(title="Jumlah Lowongan"),
            legend=dict(orientation="h", y=1.08, x=0.0),
        )
        _style_chart(fig_area, height=380)
        st.plotly_chart(fig_area, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_conc:
        tone_classes = ["", "slate", "crimson", ""]
        conclusions_html = "".join(
            f"""
            <div class="finding-row {tone_classes[idx % len(tone_classes)]}">
                <div class="finding-head">{html.escape(item['title'])}</div>
                <div class="finding-metric">{html.escape(item['metric'])}</div>
                <div class="finding-body">{html.escape(item['summary'])} <strong>Implikasi:</strong> {html.escape(item['implication'])}</div>
            </div>
            """
            for idx, item in enumerate(ANALYTICAL_CONCLUSIONS)
        )
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-title">Kesimpulan Analitik Utama</div>
                <div class="panel-sub">Sintesis hasil evaluasi pada 78.604 lowongan (16.882 data uji)</div>
                {conclusions_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="panel-card"><div class="panel-title">Classification Report per Kategori</div>'
        '<div class="panel-sub">Metrik Precision, Recall, F1-Score, dan jumlah sampel uji (Support)</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(
        df_report.style.format({
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "Support": "{:,}",
        }),
        use_container_width=True,
        height=340,
    )
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 2 (MAP): INTERACTIVE INDONESIA MAP & TABLEAU INTEGRATION
# ------------------------------------------------------------------------------
with tab_map:
    geo_summary = aggregate_geo_summary(df_filtered, include_unknown=False)
    mapped_jobs = int(geo_summary["total_jobs"].sum()) if not geo_summary.empty else 0
    total_provinces = len(geo_summary)
    coverage_pct = (mapped_jobs / curr_total * 100.0) if curr_total > 0 else 0.0
    top_prov_name = str(geo_summary.iloc[0]["province"]) if not geo_summary.empty else "-"
    top_prov_jobs = int(geo_summary.iloc[0]["total_jobs"]) if not geo_summary.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Lowongan Terpetakan</div>
                <div class="kpi-value accent">{mapped_jobs:,}</div>
                <div class="kpi-note">Cakupan geografis: <strong>{coverage_pct:.1f}%</strong> dari segmen aktif</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Provinsi Tercakup</div>
                <div class="kpi-value">{total_provinces}</div>
                <div class="kpi-note">Koordinat valid wilayah Indonesia</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Provinsi Terpadat</div>
                <div class="kpi-value">{html.escape(top_prov_name)}</div>
                <div class="kpi-note">Volume: <strong>{top_prov_jobs:,}</strong> lowongan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        avg_geo_acc = float(geo_summary["accuracy_pct"].mean()) if not geo_summary.empty else 0.0
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Rata-rata Akurasi Wilayah</div>
                <div class="kpi-value">{avg_geo_acc:.1f}%</div>
                <div class="kpi-note">Rata-rata akurasi lintas provinsi</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_map_viz, col_map_tbl = st.columns([1.45, 1.0])

    with col_map_viz:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Peta Sebaran Lowongan Kerja Indonesia</div>'
            '<div class="panel-sub">Ukuran titik menunjukkan volume lowongan, warna menunjukkan kategori dominan per provinsi</div>',
            unsafe_allow_html=True,
        )
        if not geo_summary.empty:
            fig_map = px.scatter_geo(
                geo_summary,
                lat="lat",
                lon="lon",
                size="total_jobs",
                color="top_category",
                hover_name="province",
                size_max=40,
                color_discrete_sequence=PALETTE_MAIN,
                custom_data=["total_jobs", "top_category", "accuracy_pct", "avg_salary_max"],
            )
            fig_map.update_traces(
                hovertemplate=(
                    "<b>%{hovertext}</b><br>"
                    "Total Lowongan: %{customdata[0]:,}<br>"
                    "Kategori Dominan: %{customdata[1]}<br>"
                    "Akurasi Model: %{customdata[2]:.2f}%<br>"
                    "Rata-rata Gaji Max: Rp %{customdata[3]:,.0f}<extra></extra>"
                ),
                marker=dict(line=dict(width=1, color="#FFFFFF"), opacity=0.88),
            )
            fig_map.update_geos(
                lataxis_range=[-11, 6],
                lonaxis_range=[95, 141],
                resolution=50,
                showcoastlines=True,
                coastlinecolor="#94A3B8",
                showland=True,
                landcolor="#F1F5F9",
                showocean=True,
                oceancolor="#EFF6FF",
                showcountries=True,
                countrycolor="#CBD5E1",
                bgcolor="rgba(0,0,0,0)",
            )
            fig_map.update_layout(
                margin=dict(l=0, r=0, t=10, b=10),
                legend=dict(orientation="h", y=-0.05, x=0.0, title=None),
            )
            _style_chart(fig_map, height=440)
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info("Tidak ada data lokasi terpetakan untuk filter aktif.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_map_tbl:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Ringkasan per Provinsi</div>'
            '<div class="panel-sub">Volume lowongan, kategori dominan, akurasi, dan rata-rata gaji maksimum</div>',
            unsafe_allow_html=True,
        )
        if not geo_summary.empty:
            display_geo = geo_summary[["province", "total_jobs", "top_category", "accuracy_pct", "avg_salary_max"]].rename(
                columns={
                    "province": "Provinsi",
                    "total_jobs": "Total Lowongan",
                    "top_category": "Kategori Dominan",
                    "accuracy_pct": "Akurasi (%)",
                    "avg_salary_max": "Gaji Max (IDR)",
                }
            )
            st.dataframe(
                display_geo.style.format({
                    "Total Lowongan": "{:,}",
                    "Akurasi (%)": "{:.2f}%",
                    "Gaji Max (IDR)": "{:,.0f}",
                }),
                use_container_width=True,
                height=440,
            )
        else:
            st.info("Tabel provinsi kosong untuk filter aktif.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Tableau Desktop & Tableau Public Integration Panel
    col_tab_dl, col_tab_pub = st.columns([1.05, 1.15])

    with col_tab_dl:
        tableau_csv_path = os.path.join("output_job_classification", "location_map_tableau.csv")
        if os.path.exists(tableau_csv_path):
            with open(tableau_csv_path, "rb") as f:
                tableau_csv_bytes = f.read()
            csv_source_note = "Sumber: output_job_classification/location_map_tableau.csv (seluruh 16.882 baris uji)."
        else:
            tableau_csv_bytes = geo_summary.to_csv(index=False).encode("utf-8")
            csv_source_note = "Sumber: agregasi dinamis dari segmen filter aktif."

        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-title">Ekspor Data Geospasial untuk Tableau Desktop</div>
                <div class="panel-sub">{html.escape(csv_source_note)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            label="Download location_map_tableau.csv",
            data=tableau_csv_bytes,
            file_name="location_map_tableau.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_tab_pub:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Integrasi Tableau Public (Opsional)</div>'
            '<div class="panel-sub">Tempelkan URL embed Tableau Public jika Anda mempublikasikan workbook ke Tableau Public</div>',
            unsafe_allow_html=True,
        )
        tableau_url = st.text_input(
            "URL Embed Tableau Public",
            value="",
            placeholder="https://public.tableau.com/views/WorkbookAnda/Dashboard?:showVizHome=no&:embed=true",
        ).strip()
        if tableau_url:
            if tableau_url.startswith("https://"):
                components.iframe(tableau_url, height=520, scrolling=True)
            else:
                st.caption("Masukkan URL HTTPS Tableau Public yang valid (dimulai dengan https://).")
        else:
            st.caption("Belum ada URL Tableau Public yang dimasukkan. Gunakan tombol unduh di sebelah kiri untuk membuka dataset di Tableau Desktop.")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Panduan Koneksi ke Tableau Desktop & Tableau Public", expanded=False):
        steps_html = "".join(
            f"<div class='finding-body'>{idx + 1}. {html.escape(step)}</div>"
            for idx, step in enumerate(MAP_AND_TABLEAU_GUIDE["tableau_desktop"]["steps"])
        )
        st.markdown(
            f"""
            <div class="finding-row slate">
                <div class="finding-head">{html.escape(MAP_AND_TABLEAU_GUIDE['tableau_desktop']['heading'])}</div>
                {steps_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

# ------------------------------------------------------------------------------
# TAB 3: CONFUSION MATRIX & ERROR ANALYSIS
# ------------------------------------------------------------------------------
with tab2:
    col_cm, col_pairs = st.columns([1.45, 1.0])
    cm_ct, pairs_df = compute_confusion_and_pairs(df_filtered, top_n=7)

    with col_cm:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Heatmap Confusion Matrix</div>'
            '<div class="panel-sub">Perbandingan kelas aktual vs kelas prediksi pada segmen data aktif</div>',
            unsafe_allow_html=True,
        )
        norm_mode = st.radio("Skala Tampilan:", ["Jumlah Absolut", "Persentase Baris (%)"], horizontal=True)

        if not cm_ct.empty:
            cats_active = cm_ct.index.tolist()
            if norm_mode == "Persentase Baris (%)":
                cm_disp = cm_ct.div(cm_ct.sum(axis=1), axis=0).fillna(0) * 100
                txt_fmt = "%{z:.1f}%"
            else:
                cm_disp = cm_ct
                txt_fmt = "%{z:,}"

            fig_cm = px.imshow(
                cm_disp,
                x=cats_active,
                y=cats_active,
                labels=dict(x="Prediksi Model", y="Kategori Aktual", color="Nilai"),
                color_continuous_scale=HEATMAP_SCALE,
                aspect="auto",
            )
            fig_cm.update_traces(text=cm_disp.values, texttemplate=txt_fmt)
            fig_cm.update_layout(margin=dict(l=20, r=10, t=10, b=40), xaxis=dict(tickangle=35))
            _style_chart(fig_cm, height=460)
            st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.info("Tidak ada data untuk menyusun Confusion Matrix.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_pairs:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Top 7 Pasangan Paling Sering Tertukar</div>'
            '<div class="panel-sub">Pasangan kategori aktual -> prediksi dengan frekuensi kesalahan tertinggi</div>',
            unsafe_allow_html=True,
        )
        if not pairs_df.empty:
            fig_pairs = px.bar(
                pairs_df,
                x="Jumlah",
                y="Pasangan",
                orientation="h",
                text="Jumlah",
                color="Jumlah",
                color_continuous_scale=["#FED7AA", "#EA580C", "#BE123C"],
            )
            fig_pairs.update_layout(
                yaxis=dict(autorange="reversed", title=None),
                xaxis=dict(title="Jumlah Kasus Tertukar"),
                coloraxis_showscale=False,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            _style_chart(fig_pairs, height=460)
            st.plotly_chart(fig_pairs, use_container_width=True)
        else:
            st.info("Tidak ada kesalahan klasifikasi pada filter aktif.")
        st.markdown("</div>", unsafe_allow_html=True)

    col_mr, col_conf = st.columns(2)
    with col_mr:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Akurasi: Single Role vs Multi Role</div>'
            '<div class="panel-sub">Dampak lowongan peran ganda terhadap ketepatan klasifikasi tunggal</div>',
            unsafe_allow_html=True,
        )
        if "is_multi_role" in df_filtered.columns and not df_filtered.empty:
            mr_acc = (
                df_filtered.groupby("is_multi_role")
                .agg(Total=("is_correct", "count"), Akurasi=("is_correct", "mean"))
                .reset_index()
            )
            mr_acc["Tipe Peran"] = mr_acc["is_multi_role"].map({0: "Single Role (0)", 1: "Multi Role (1)"})
            fig_mr = px.bar(
                mr_acc,
                x="Tipe Peran",
                y="Akurasi",
                text_auto=".1%",
                color="Tipe Peran",
                color_discrete_sequence=["#1E293B", "#BE123C"],
            )
            fig_mr.update_layout(
                yaxis=dict(range=[0, 1.0], tickformat=".0%"),
                showlegend=False,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            _style_chart(fig_mr, height=310)
            st.plotly_chart(fig_mr, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_conf:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Distribusi Label Confidence: Benar vs Salah</div>'
            '<div class="panel-sub">Sebaran skor kepercayaan label pada prediksi tepat dan meleset</div>',
            unsafe_allow_html=True,
        )
        if "label_confidence" in df_filtered.columns and not df_filtered.empty:
            conf_df = df_filtered.copy()
            conf_df["Status"] = conf_df["is_correct"].map({True: "Prediksi Benar", False: "Prediksi Salah"})
            fig_conf = px.histogram(
                conf_df,
                x="label_confidence",
                color="Status",
                barmode="overlay",
                nbins=25,
                color_discrete_map={"Prediksi Benar": "#EA580C", "Prediksi Salah": "#1E293B"},
            )
            fig_conf.update_layout(
                xaxis=dict(title="Label Confidence"),
                yaxis=dict(title="Frekuensi"),
                margin=dict(l=10, r=10, t=10, b=10),
            )
            _style_chart(fig_conf, height=310)
            st.plotly_chart(fig_conf, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 4: JOB MARKET DISTRIBUTION & SALARY INSIGHTS
# ------------------------------------------------------------------------------
with tab3:
    c_src, c_type = st.columns([1.25, 1.0])

    with c_src:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Distribusi Kategori per Platform Sumber</div>'
            '<div class="panel-sub">Komposisi data uji berdasarkan portal rekrutmen</div>',
            unsafe_allow_html=True,
        )
        fig_src = px.histogram(
            df_filtered,
            y="category_label",
            color="source",
            orientation="h",
            barmode="stack",
            color_discrete_sequence=PALETTE_MAIN,
        )
        fig_src.update_layout(
            yaxis=dict(autorange="reversed", title=None),
            xaxis=dict(title="Jumlah Lowongan"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        _style_chart(fig_src, height=380)
        st.plotly_chart(fig_src, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_type:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">Proporsi Tipe Pekerjaan</div>'
            '<div class="panel-sub">Dominasi full-time vs kontrak dan magang pada dataset</div>',
            unsafe_allow_html=True,
        )
        if "job_type" in df_filtered.columns and not df_filtered.empty:
            jt_df = df_filtered["job_type"].fillna("unknown").value_counts().reset_index()
            jt_df.columns = ["Tipe Pekerjaan", "Jumlah"]
            fig_jt = px.bar(
                jt_df,
                x="Tipe Pekerjaan",
                y="Jumlah",
                text_auto=",",
                color="Tipe Pekerjaan",
                color_discrete_sequence=PALETTE_MAIN,
            )
            fig_jt.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
            _style_chart(fig_jt, height=380)
            st.plotly_chart(fig_jt, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="panel-card"><div class="panel-title">Estimasi Rata-Rata Rentang Gaji per Kategori Prediksi</div>'
        '<div class="panel-sub">Perbandingan rata-rata salary_min dan salary_max (IDR) untuk lowongan dengan data gaji</div>',
        unsafe_allow_html=True,
    )
    sal_df = df_filtered.dropna(subset=["salary_min", "salary_max"])
    if not sal_df.empty:
        sal_agg = (
            sal_df.groupby("predicted_category")
            .agg(Gaji_Min=("salary_min", "mean"), Gaji_Max=("salary_max", "mean"))
            .reset_index()
            .sort_values("Gaji_Max", ascending=False)
        )

        fig_sal = go.Figure()
        fig_sal.add_trace(
            go.Bar(name="Rata-rata Gaji Min", x=sal_agg["predicted_category"], y=sal_agg["Gaji_Min"], marker_color="#1E293B")
        )
        fig_sal.add_trace(
            go.Bar(name="Rata-rata Gaji Max", x=sal_agg["predicted_category"], y=sal_agg["Gaji_Max"], marker_color="#EA580C")
        )
        fig_sal.update_layout(
            barmode="group",
            xaxis=dict(tickangle=30, title=None),
            yaxis=dict(title="Nominal (IDR)"),
            margin=dict(l=10, r=10, t=10, b=20),
        )
        _style_chart(fig_sal, height=340)
        st.plotly_chart(fig_sal, use_container_width=True)
    else:
        st.info("Tidak ada data gaji pada filter yang dipilih.")
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 5: DATA EXPLORATION & AUDIT
# ------------------------------------------------------------------------------
with tab4:
    st.markdown(
        '<div class="panel-card"><div class="panel-title">Eksplorasi & Audit Prediksi Data Uji</div>'
        '<div class="panel-sub">Telusuri sampel prediksi individu, bandingkan label aktual vs prediksi, dan ekspor CSV</div>',
        unsafe_allow_html=True,
    )

    if "search_history" not in st.session_state:
        st.session_state.search_history = []
    if "audit_search_input" not in st.session_state:
        st.session_state.audit_search_input = ""

    def _apply_search_history(term: str) -> None:
        st.session_state.audit_search_input = term

    def _clear_search_history() -> None:
        st.session_state.search_history = []
        st.session_state.audit_search_input = ""

    c_f1, c_f2 = st.columns([1.2, 2.0])
    with c_f1:
        audit_mode = st.radio("Filter Status:", ["Semua Lowongan", "Hanya Salah Prediksi"], horizontal=True)
    with c_f2:
        search_kw = st.text_input(
            "Cari Judul Pekerjaan / Perusahaan:",
            placeholder="Ketik kata kunci...",
            key="audit_search_input",
        )

    clean_kw = search_kw.strip()
    if clean_kw:
        dedup_history = [item for item in st.session_state.search_history if item.lower() != clean_kw.lower()]
        st.session_state.search_history = [clean_kw, *dedup_history][:8]

    if st.session_state.search_history:
        st.caption("Riwayat Pencarian (klik untuk mencari ulang):")
        hist_cols = st.columns(len(st.session_state.search_history) + 1)
        for idx, term in enumerate(st.session_state.search_history):
            with hist_cols[idx]:
                st.button(
                    term,
                    key=f"audit_hist_btn_{idx}",
                    on_click=_apply_search_history,
                    args=(term,),
                    use_container_width=True,
                )
        with hist_cols[-1]:
            st.button(
                "Hapus Riwayat",
                key="audit_hist_clear_btn",
                on_click=_clear_search_history,
                use_container_width=True,
            )

    df_audit = df_filtered.copy()
    if audit_mode == "Hanya Salah Prediksi":
        df_audit = df_audit[df_audit["is_correct"] == False]  # noqa: E712
    if clean_kw:
        mask = df_audit["job_title"].astype(str).str.contains(clean_kw, case=False, na=False)
        if "company_name" in df_audit.columns:
            mask = mask | df_audit["company_name"].astype(str).str.contains(clean_kw, case=False, na=False)
        df_audit = df_audit[mask]

    st.caption(f"Menampilkan {len(df_audit):,} baris data")
    cols_show = [
        c
        for c in [
            "source",
            "job_title",
            "location",
            "province",
            "category_label",
            "predicted_category",
            "is_correct",
            "is_multi_role",
            "label_confidence",
        ]
        if c in df_audit.columns
    ]

    st.dataframe(df_audit[cols_show].head(1000), use_container_width=True, height=440)
    st.download_button(
        label="Download Data Audit (CSV)",
        data=df_audit[cols_show].to_csv(index=False).encode("utf-8"),
        file_name="audit_prediksi_lowongan.csv",
        mime="text/csv",
    )
    st.markdown("</div>", unsafe_allow_html=True)
