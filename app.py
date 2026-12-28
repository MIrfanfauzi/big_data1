# -*- coding: utf-8 -*-
"""HRD Job Market Intelligence Dashboard — Big Data Visualization."""
from __future__ import annotations

import html
import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from services.analytics_engine import load_evaluation_artifacts
from services.geo_mapper import FALLBACK_LABEL
from services.hr_analytics_service import (
    CsvJobRepository,
    HRAnalyticsService,
    JobFilter,
)

st.set_page_config(
    page_title="HRD Job Market Intelligence — Indonesia",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE_MAIN = ["#EA580C", "#1E293B", "#0F766E", "#F59E0B", "#BE123C", "#64748B"]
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
    }
    html, body, [class*="css"] {
        font-family: 'Fira Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
    }
    .stApp { background-color: var(--bg-canvas); }
    .block-container { padding-top: 4rem; padding-bottom: 2.5rem; max-width: 1440px; }
    .kpi-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-family: 'Fira Code', monospace;
        font-size: 1.65rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 6px 0 4px 0;
    }
    .kpi-value.accent { color: var(--accent-coral); }
    .kpi-note { font-size: 0.8rem; color: var(--text-secondary); }
    .page-header { margin-bottom: 14px; }
    .page-title { font-size: 1.55rem; font-weight: 700; color: var(--text-primary); margin: 0; }
    .page-sub { font-size: 0.9rem; color: var(--text-secondary); margin-top: 2px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat data pasar kerja...")
def get_service() -> HRAnalyticsService:
    repo = CsvJobRepository()
    jobs_df = repo.load_jobs()
    skills_df = repo.load_fallback_skills()
    return HRAnalyticsService(jobs_df=jobs_df, fallback_skills_df=skills_df)


@st.cache_resource
def get_geojson() -> dict:
    return CsvJobRepository.load_indonesia_geojson()


def fmt_idr(val: float) -> str:
    if not val or pd.isna(val) or val <= 0:
        return "N/A"
    if val >= 1_000_000:
        return f"Rp {val / 1_000_000:.1f} Jt"
    return f"Rp {val:,.0f}"


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=48, t=40, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Fira Sans, sans-serif", color="#0F172A", size=12),
    )
    return fig


service = get_service()
raw_df = service.jobs_df

# ==============================================================================
# SIDEBAR GLOBAL FILTERS
# ==============================================================================
with st.sidebar:
    st.markdown("### Filter Pasar Kerja")
    all_cats = sorted(raw_df["category"].unique().tolist())
    sel_cats = st.multiselect("Kategori Pekerjaan", all_cats, default=[])

    all_regions = sorted([r for r in raw_df["region"].unique() if r != FALLBACK_LABEL])
    sel_regions = st.multiselect("Wilayah / Pulau Besar", all_regions, default=[])

    prov_pool = raw_df[raw_df["region"].isin(sel_regions)] if sel_regions else raw_df
    all_provs = sorted([p for p in prov_pool["province"].unique() if p != FALLBACK_LABEL])
    sel_provs = st.multiselect("Provinsi", all_provs, default=[])

    all_types = sorted(raw_df["job_type"].unique().tolist())
    sel_types = st.multiselect("Tipe Kerja", all_types, default=[])

    all_exp = sorted(raw_df["experience_level"].unique().tolist())
    sel_exp = st.multiselect("Level Pengalaman", all_exp, default=[])

    all_edu = sorted(raw_df["education_req"].unique().tolist())
    sel_edu = st.multiselect("Pendidikan Minimal", all_edu, default=[])

    date_range = None
    valid_dates = raw_df["posted_date_dt"].dropna()
    if not valid_dates.empty:
        min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
        picked = st.date_input("Rentang Tanggal Tayang", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        if isinstance(picked, tuple) and len(picked) == 2:
            date_range = (str(picked[0]), str(picked[1]))

    st.caption(f"Sumber data: `{raw_df.attrs.get('source_kind', 'csv')}` ({len(raw_df):,} baris)")

filters = JobFilter(
    categories=tuple(sel_cats),
    regions=tuple(sel_regions),
    provinces=tuple(sel_provs),
    job_types=tuple(sel_types),
    experience_levels=tuple(sel_exp),
    education_reqs=tuple(sel_edu),
    date_range=date_range,
)
filtered_df = service.filter_jobs(filters)

# ==============================================================================
# HEADER
# ==============================================================================
st.markdown(
    """
    <div class="page-header">
        <div class="page-title">HRD Job Market Intelligence Dashboard</div>
        <div class="page-sub">Analisis kebutuhan talenta, benchmark kompensasi, sebaran regional, dan peta skill pasar kerja Indonesia</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered_df.empty:
    st.warning("Tidak ada lowongan yang sesuai dengan kombinasi filter saat ini. Silakan longgarkan filter di sidebar.")
    st.stop()

# ==============================================================================
# 5 HRD TABS
# ==============================================================================
t_overview, t_salary, t_geo, t_skills, t_explorer = st.tabs([
    "Ringkasan Pasar Kerja",
    "Benchmark Gaji & Kompensasi",
    "Peta Sebaran & Lokasi",
    "Skill, Kualifikasi & Multi-Role",
    "Eksplorasi & Asisten Lowongan",
])

# ------------------------------------------------------------------------------
# TAB 1: EXECUTIVE HR OVERVIEW
# ------------------------------------------------------------------------------
with t_overview:
    kpi = service.compute_kpis(filtered_df)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Total Lowongan Aktif</div>
            <div class="kpi-value accent">{kpi.total_jobs:,}</div>
            <div class="kpi-note">Sesuai filter sidebar aktif</div>
        </div>""",
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Median Gaji Pasar</div>
            <div class="kpi-value">{fmt_idr(kpi.median_salary_mid)}</div>
            <div class="kpi-note">Transparansi gaji: <strong>{kpi.salary_transparency_pct:.1f}%</strong> (n={kpi.valid_salary_count:,})</div>
        </div>""",
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Kategori Paling Dicari</div>
            <div class="kpi-value" style="font-size:1.2rem;">{html.escape(kpi.top_category)}</div>
            <div class="kpi-note">Porsi pasar: <strong>{kpi.top_category_pct:.1f}%</strong></div>
        </div>""",
        unsafe_allow_html=True,
    )
    c4.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Peran Hybrid (Multi-Role)</div>
            <div class="kpi-value">{kpi.multi_role_pct:.1f}%</div>
            <div class="kpi-note">Lowongan yang menggabungkan 2+ fungsi</div>
        </div>""",
        unsafe_allow_html=True,
    )

    st.write("")
    col_l, col_r = st.columns([1.2, 1])
    with col_l:
        cat_dist = service.compute_category_distribution(filtered_df)
        fig_cat = px.bar(
            cat_dist.sort_values("total_jobs", ascending=True),
            x="total_jobs",
            y="category",
            orientation="h",
            text="total_jobs",
            title="Volume Lowongan per Kategori Pekerjaan",
            color_discrete_sequence=[PALETTE_MAIN[0]],
        )
        fig_cat.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        fig_cat.update_layout(xaxis_title="Jumlah Lowongan", yaxis_title="")
        st.plotly_chart(style_fig(fig_cat, 430), use_container_width=True)

    with col_r:
        trend_df = service.compute_posting_trend(filtered_df)
        if not trend_df.empty:
            fig_trend = px.line(
                trend_df,
                x="period",
                y="total_jobs",
                markers=True,
                title="Tren Volume Posting Lowongan",
                color_discrete_sequence=[PALETTE_MAIN[1]],
            )
            fig_trend.update_layout(xaxis_title="Bulan", yaxis_title="Jumlah Lowongan")
            st.plotly_chart(style_fig(fig_trend, 430), use_container_width=True)
        else:
            st.info("Data tanggal tayang (`posted_date`) tidak tersedia pada mode fallback ringkas.")

# ------------------------------------------------------------------------------
# TAB 2: SALARY & COMPENSATION BENCHMARK
# ------------------------------------------------------------------------------
with t_salary:
    sal_cat = service.compute_salary_benchmark(filtered_df, "category", min_samples=3)
    if sal_cat.empty:
        st.info("Belum cukup sampel gaji valid (`has_salary = True`) pada filter ini.")
    else:
        fig_sal = go.Figure()
        for _, row in sal_cat.iloc[::-1].iterrows():
            cat_label = f"{row['category']} (n={int(row['n']):,})"
            fig_sal.add_trace(
                go.Scatter(
                    x=[row["p25"] / 1e6, row["p75"] / 1e6],
                    y=[cat_label, cat_label],
                    mode="lines",
                    line=dict(color="#CBD5E1", width=8),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig_sal.add_trace(
            go.Scatter(
                x=sal_cat.iloc[::-1]["median"] / 1e6,
                y=[f"{r['category']} (n={int(r['n']):,})" for _, r in sal_cat.iloc[::-1].iterrows()],
                mode="markers",
                marker=dict(color=PALETTE_MAIN[0], size=11),
                name="Median Gaji",
                hovertemplate="%{y}<br>Median: Rp %{x:.1f} Jt<extra></extra>",
            )
        )
        fig_sal.update_layout(
            title="Rentang Gaji Pasar (P25 – Median – P75) per Kategori (Juta IDR)",
            xaxis_title="Gaji Bulanan (Juta IDR)",
            yaxis_title="",
        )
        st.plotly_chart(style_fig(fig_sal, 460), use_container_width=True)

        c_left, c_right = st.columns(2)
        with c_left:
            sal_prov = service.compute_salary_benchmark(
                filtered_df[filtered_df["province"] != FALLBACK_LABEL], "province", min_samples=5
            ).head(10)
            if not sal_prov.empty:
                fig_sp = px.bar(
                    sal_prov.sort_values("median", ascending=True),
                    x=sal_prov.sort_values("median", ascending=True)["median"] / 1e6,
                    y="province",
                    orientation="h",
                    text="n",
                    title="Top 10 Provinsi dengan Median Gaji Tertinggi",
                    color_discrete_sequence=[PALETTE_MAIN[2]],
                )
                fig_sp.update_traces(texttemplate="n=%{text:,}", textposition="outside")
                fig_sp.update_layout(xaxis_title="Median Gaji (Juta IDR)", yaxis_title="")
                st.plotly_chart(style_fig(fig_sp, 360), use_container_width=True)

        with c_right:
            sal_type = service.compute_salary_benchmark(filtered_df, "job_type", min_samples=3)
            if not sal_type.empty:
                fig_st = px.bar(
                    sal_type,
                    x="job_type",
                    y=sal_type["median"] / 1e6,
                    text="n",
                    title="Median Gaji Berdasarkan Tipe Kerja",
                    color_discrete_sequence=[PALETTE_MAIN[1]],
                )
                fig_st.update_traces(texttemplate="n=%{text:,}", textposition="outside")
                fig_st.update_layout(xaxis_title="Tipe Kerja", yaxis_title="Median Gaji (Juta IDR)")
                st.plotly_chart(style_fig(fig_st, 360), use_container_width=True)

        heat = service.compute_salary_heatmap(filtered_df)
        if not heat.empty:
            fig_hm = px.imshow(
                (heat / 1e6).round(2),
                text_auto=True,
                aspect="auto",
                color_continuous_scale=HEATMAP_SCALE,
                title="Heatmap Median Gaji (Juta IDR): Kategori × Level Pengalaman",
            )
            st.plotly_chart(style_fig(fig_hm, 420), use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: GEO-TALENT MAP
# ------------------------------------------------------------------------------
with t_geo:
    prov_df, region_df, geo_matrix = service.compute_geo_summary(filtered_df)
    if prov_df.empty:
        st.info("Tidak ada data lokasi provinsi terpetakan pada filter ini.")
    else:
        map_metric = st.radio(
            "Metrik Warna Peta",
            ["Volume Lowongan", "Median Gaji"],
            horizontal=True,
        )
        is_sal_metric = map_metric == "Median Gaji"
        map_df = prov_df.copy()
        if is_sal_metric:
            map_df = map_df[map_df["median_salary"].notna() & (map_df["median_salary"] > 0)].copy()
            map_df["metric_val"] = (map_df["median_salary"] / 1e6).round(2)
            color_label = "Median Gaji (Jt IDR)"
        else:
            map_df["metric_val"] = map_df["total_jobs"]
            color_label = "Total Lowongan"

        geojson_data = get_geojson()
        if map_df.empty:
            st.info("Belum ada data gaji valid per provinsi untuk metrik Median Gaji.")
        elif geojson_data.get("features"):
            fig_map = px.choropleth(
                map_df,
                geojson=geojson_data,
                locations="province",
                featureidkey="properties.province",
                color="metric_val",
                hover_name="province",
                hover_data={
                    "region": True,
                    "total_jobs": ":,",
                    "top_category": True,
                    "metric_val": ":.2f" if is_sal_metric else ":,",
                },
                labels={"metric_val": color_label, "region": "Wilayah", "top_category": "Dominan"},
                color_continuous_scale=HEATMAP_SCALE,
                title=f"Peta Sebaran Provinsi Indonesia — {map_metric}",
            )
            fig_map.update_geos(fitbounds="locations", visible=False)
            st.plotly_chart(style_fig(fig_map, 460), use_container_width=True)
        else:
            fig_map = px.scatter_geo(
                map_df,
                lat="lat",
                lon="lon",
                size="total_jobs",
                color="metric_val",
                hover_name="province",
                color_continuous_scale=HEATMAP_SCALE,
                size_max=42,
                title=f"Peta Sebaran Provinsi Indonesia — {map_metric}",
            )
            fig_map.update_geos(scope="asia", center=dict(lat=-2.5, lon=118.0), projection_scale=4.2)
            st.plotly_chart(style_fig(fig_map, 460), use_container_width=True)

        r_col1, r_col2 = st.columns([1, 1.3])
        with r_col1:
            if not region_df.empty:
                fig_reg = px.bar(
                    region_df.sort_values("total_jobs", ascending=True),
                    x="total_jobs",
                    y="region",
                    orientation="h",
                    text="total_jobs",
                    title="Sebaran Lowongan per 6 Wilayah Pulau Besar",
                    color_discrete_sequence=[PALETTE_MAIN[0]],
                )
                fig_reg.update_traces(texttemplate="%{text:,}", textposition="outside")
                fig_reg.update_layout(xaxis_title="Jumlah Lowongan", yaxis_title="")
                st.plotly_chart(style_fig(fig_reg, 380), use_container_width=True)
        with r_col2:
            st.markdown("#### Top 10 Provinsi Rekrutmen")
            show_prov = prov_df.head(10)[["region", "province", "total_jobs", "median_salary", "top_category"]].copy()
            show_prov["median_salary"] = show_prov["median_salary"].map(fmt_idr)
            show_prov.columns = ["Wilayah", "Provinsi", "Total Lowongan", "Median Gaji", "Kategori Dominan"]
            st.dataframe(show_prov, use_container_width=True, hide_index=True)

        if not geo_matrix.empty:
            fig_gm = px.imshow(
                geo_matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale=HEATMAP_SCALE,
                title="Matriks Spesialisasi: Top 10 Provinsi × Kategori",
            )
            st.plotly_chart(style_fig(fig_gm, 400), use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 4: SKILLS, REQUIREMENTS & MULTI-ROLE
# ------------------------------------------------------------------------------
with t_skills:
    top_skills = service.compute_top_skills(filtered_df, top_n=15)
    sk_c1, sk_c2 = st.columns([1.1, 1])
    with sk_c1:
        if not top_skills.empty:
            fig_sk = px.bar(
                top_skills.sort_values("job_count", ascending=True),
                x="job_count",
                y="skill_name",
                orientation="h",
                text="job_count",
                title="15 Skill Paling Banyak Diminta",
                color_discrete_sequence=[PALETTE_MAIN[0]],
            )
            fig_sk.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_sk.update_layout(xaxis_title="Frekuensi Lowongan", yaxis_title="")
            st.plotly_chart(style_fig(fig_sk, 440), use_container_width=True)
        else:
            st.info("Data skill tidak tersedia pada filter ini.")

    with sk_c2:
        exp_df = service.compute_requirements_breakdown(filtered_df, "experience_level")
        if not exp_df.empty:
            fig_exp = px.bar(
                exp_df,
                x="category",
                y="total_jobs",
                color="experience_level",
                title="Komposisi Level Pengalaman per Kategori",
                color_discrete_sequence=PALETTE_MAIN,
            )
            fig_exp.update_layout(xaxis_title="", yaxis_title="Jumlah Lowongan", barmode="stack")
            st.plotly_chart(style_fig(fig_exp, 440), use_container_width=True)

    col_edu, col_mr = st.columns(2)
    with col_edu:
        edu_df = service.compute_requirements_breakdown(filtered_df, "education_req")
        if not edu_df.empty:
            fig_edu = px.bar(
                edu_df,
                x="category",
                y="total_jobs",
                color="education_req",
                title="Komposisi Syarat Pendidikan per Kategori",
                color_discrete_sequence=PALETTE_MAIN,
            )
            fig_edu.update_layout(xaxis_title="", yaxis_title="Jumlah Lowongan", barmode="stack")
            st.plotly_chart(style_fig(fig_edu, 380), use_container_width=True)

    with col_mr:
        st.markdown("#### Posisi Paling Sering Bersifat Multi-Role")
        mr_df = service.compute_multi_role_titles(filtered_df, top_n=12)
        if mr_df.empty:
            st.info("Tidak ada lowongan multi-role pada filter saat ini.")
        else:
            mr_df.columns = ["Judul Lowongan", "Kategori Utama", "Jumlah"]
            st.dataframe(mr_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 5: JOB EXPLORER & DRAFT CLASSIFIER
# ------------------------------------------------------------------------------
with t_explorer:
    col_clf, col_tbl = st.columns([1, 1.5])
    with col_clf:
        st.markdown("#### Cek Kategori & Estimasi Pasar Draf Lowongan")
        draft_title = st.text_input("Judul Posisi", placeholder="Contoh: Digital Marketing & Social Media Specialist")
        draft_desc = st.text_area(
            "Ringkasan Deskripsi / Skill (opsional)",
            placeholder="Contoh: Mengelola iklan Meta Ads, SEO, konten Instagram, dan analisis campaign.",
            height=110,
        )
        if st.button("Analisis Draf Lowongan", type="primary"):
            if not draft_title.strip() and not draft_desc.strip():
                st.warning("Isi minimal judul posisi atau deskripsi.")
            else:
                pred = service.classify_job_draft(draft_title, draft_desc)
                st.success(f"Kategori Utama: **{pred.top1_category}** ({pred.top1_prob * 100:.1f}%)")
                st.caption(f"Alternatif Multi-Role (Top-2): **{pred.top2_category}** ({pred.top2_prob * 100:.1f}%)")
                st.metric("Benchmark Median Gaji Kategori", fmt_idr(pred.median_salary), f"Sampel n={pred.salary_samples:,}")
                if pred.top_skills:
                    st.write("**Top Skills di Pasar:** " + ", ".join(pred.top_skills))

    with col_tbl:
        st.markdown("#### Eksplorasi Data Lowongan")
        q = st.text_input("Cari judul atau perusahaan", placeholder="Ketik kata kunci...")
        view_df = filtered_df
        if q.strip():
            mask = (
                view_df["job_title"].str.contains(q, case=False, na=False)
                | view_df["company_name"].str.contains(q, case=False, na=False)
            )
            view_df = view_df.loc[mask]

        page_size = 20
        total_rows = len(view_df)
        total_pages = max(1, math.ceil(total_rows / page_size))
        page = st.number_input("Halaman", min_value=1, max_value=total_pages, value=1, step=1)
        start_idx = (page - 1) * page_size
        slice_df = view_df.iloc[start_idx : start_idx + page_size][
            ["job_title", "company_name", "province", "category", "job_type", "experience_level", "salary_mid"]
        ].copy()
        slice_df["salary_mid"] = slice_df["salary_mid"].map(fmt_idr)
        slice_df.columns = ["Judul", "Perusahaan", "Provinsi", "Kategori", "Tipe", "Pengalaman", "Gaji Tengah"]
        st.dataframe(slice_df, use_container_width=True, hide_index=True)
        st.caption(f"Menampilkan {start_idx + 1:,}–{min(start_idx + page_size, total_rows):,} dari {total_rows:,} lowongan")

# ==============================================================================
# COLLAPSED ACADEMIC APPENDIX
# ==============================================================================
with st.expander("Metodologi & Validitas Data (Lampiran Akademik)"):
    st.markdown(
        "Pengelompokan 13 kategori menggunakan pipeline **PySpark MLlib / Multi-Field TF-IDF**. "
        "Ringkasan evaluasi model tersedia di bawah untuk keperluan audit teknis."
    )
    metrics_df, _, _ = load_evaluation_artifacts()
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
