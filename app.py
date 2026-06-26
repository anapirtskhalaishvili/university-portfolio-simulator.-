from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics import (
    MIN_SURVEY_SAMPLE,
    academic_year_order,
    build_models,
    data_quality_report,
    disability_hotspot_metrics,
    load_data,
    module_metrics,
    programme_metrics,
    run_scenario,
)

st.set_page_config(
    page_title="Expanded University Portfolio Simulator",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data(show_spinner="Loading and validating university data...")
def load_everything():
    tables = load_data(ROOT)
    models = build_models(tables)
    programme = programme_metrics(models)
    modules = module_metrics(models)
    quality = data_quality_report(tables, models)
    years = (
        tables["academic_years"]
        .assign(_order=academic_year_order(tables["academic_years"]["academic_year"]))
        .sort_values("_order")["academic_year"].astype(str).tolist()
    )
    return tables, models, programme, modules, quality, years


def pct(value: float, decimals: int = 1) -> str:
    return "—" if pd.isna(value) else f"{value * 100:.{decimals}f}%"


def number(value: float, decimals: int = 0) -> str:
    return "—" if pd.isna(value) else f"{value:,.{decimals}f}"


def download_csv(label: str, frame: pd.DataFrame, filename: str) -> None:
    st.download_button(
        label=label,
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


def filter_frame(
    frame: pd.DataFrame,
    selected_year: str,
    selected_faculty: str,
    selected_codes: list[str],
    year_column: str = "academic_year",
) -> pd.DataFrame:
    result = frame.copy()
    if year_column in result.columns:
        result = result[result[year_column].astype(str).eq(str(selected_year))]
    if selected_faculty != "All faculties" and "faculty" in result.columns:
        result = result[result["faculty"].eq(selected_faculty)]
    if selected_codes and "programme_code" in result.columns:
        result = result[result["programme_code"].isin(selected_codes)]
    return result


try:
    tables, models, programme_kpis, module_kpis, quality_checks, academic_years = load_everything()
except Exception as exc:
    st.error(f"Dashboard loading failed: {exc}")
    st.info("Run `python prepare_engagement.py` once, then restart the dashboard.")
    st.stop()

programmes = tables["programmes"].copy()

st.title("Expanded University Portfolio Scenario Simulator")
st.caption(
    "An interpretable student-lifecycle dashboard combining demand, progression, academic performance, "
    "student experience, graduate attainment and engagement. It is a decision-support prototype, not an automated closure model."
)

with st.sidebar:
    st.header("Filters")
    selected_year = st.selectbox("Academic year", academic_years, index=len(academic_years) - 1)
    faculty_options = ["All faculties"] + sorted(programmes["faculty"].dropna().unique().tolist())
    selected_faculty = st.selectbox("Faculty", faculty_options)
    available = programmes if selected_faculty == "All faculties" else programmes[programmes["faculty"].eq(selected_faculty)]
    programme_map = dict(zip(available.sort_values("programme_name")["programme_name"], available.sort_values("programme_name")["programme_code"]))
    selected_names = st.multiselect("Programmes", list(programme_map.keys()), placeholder="All available programmes")
    selected_codes = [programme_map[name] for name in selected_names]
    st.divider()
    st.warning(
        "Finance, staffing, capacity, employability and strategic-priority data are still absent. "
        "The dashboard cannot make a defensible final decision to close or expand a programme."
    )

(
    overview_tab,
    portfolio_tab,
    experience_tab,
    honours_tab,
    engagement_tab,
    scenario_tab,
    equity_tab,
    disability_tab,
    module_tab,
    quality_tab,
) = st.tabs([
    "Overview",
    "Programme Portfolio",
    "Student Experience",
    "Graduate Outcomes",
    "Engagement & Early Warning",
    "Scenario Simulator",
    "Equity",
    "Disability Hotspots",
    "Module Hotspots",
    "Data Quality",
])

with overview_tab:
    progression = filter_frame(models["progression"], selected_year, selected_faculty, selected_codes)
    enrollment = filter_frame(models["enrollment"], selected_year, selected_faculty, selected_codes)
    survey = filter_frame(models["survey"], selected_year, selected_faculty, selected_codes)
    engagement = filter_frame(models["engagement"], selected_year, selected_faculty, selected_codes)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Enrolled students", number(enrollment["student_id"].nunique()))
    c2.metric("Pass rate", pct(progression["official_pass"].mean()))
    c3.metric("Withdrawal rate", pct(progression["withdrawn"].mean()))
    c4.metric("Survey response", pct(survey["survey_responded"].mean()))
    c5.metric("Early attendance", pct(engagement["early_attendance_rate"].mean()))
    c6.metric("Graduates", number(progression["graduated"].sum()))

    left, right = st.columns(2)
    with left:
        trend = models["enrollment"].copy()
        if selected_faculty != "All faculties":
            trend = trend[trend["faculty"].eq(selected_faculty)]
        if selected_codes:
            trend = trend[trend["programme_code"].isin(selected_codes)]
        trend = trend.groupby("academic_year", observed=True)["student_id"].nunique().rename("students").reset_index()
        trend["_order"] = academic_year_order(trend["academic_year"])
        trend = trend.sort_values("_order")
        fig = px.line(trend, x="academic_year", y="students", markers=True, title="Enrolment trend")
        fig.update_layout(xaxis_title="Academic year", yaxis_title="Distinct students", height=400)
        st.plotly_chart(fig, width="stretch")
    with right:
        faculty = models["progression"][models["progression"]["academic_year"].astype(str).eq(selected_year)]
        faculty = faculty.groupby("faculty", observed=True).agg(
            students=("student_id", "nunique"), pass_rate=("official_pass", "mean")
        ).reset_index().sort_values("pass_rate")
        fig = px.bar(faculty, x="pass_rate", y="faculty", orientation="h", text=faculty["pass_rate"].map(lambda x: f"{x:.1%}"), title="Pass rate by faculty")
        fig.update_layout(xaxis_tickformat=".0%", xaxis_title="Pass rate", yaxis_title="", height=400)
        st.plotly_chart(fig, width="stretch")

    current = filter_frame(programme_kpis, selected_year, selected_faculty, selected_codes)
    if not current.empty:
        fig = px.scatter(
            current,
            x="enrolled_students",
            y="pass_rate",
            size="progression_records",
            color="withdrawal_rate",
            hover_name="programme_name",
            hover_data={"faculty": True, "demand_growth": ":.1%", "risk_score": ":.1f"},
            title="Programme scale and progression",
        )
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Enrolled students", yaxis_title="Pass rate", height=480)
        st.plotly_chart(fig, width="stretch")

with portfolio_tab:
    st.subheader("Multi-dimensional programme portfolio")
    st.caption(
        "The current risk score uses demand, progression and withdrawal only. Student experience, graduate outcomes and engagement are shown as separate evidence dimensions to avoid hiding missing data inside one number."
    )
    current = filter_frame(programme_kpis, selected_year, selected_faculty, selected_codes)

    survey = filter_frame(models["survey"], selected_year, selected_faculty, selected_codes)
    survey_summary = (
        survey[survey["survey_responded"]]
        .groupby("programme_code", observed=True)
        .agg(
            survey_respondents=("student_id", "nunique"),
            support_satisfaction=("support_satisfaction", "mean"),
            academic_self_efficacy=("academic_self_efficacy", "mean"),
        ).reset_index()
    )
    survey_eligible = survey.groupby("programme_code", observed=True)["student_id"].nunique().rename("survey_eligible").reset_index()
    survey_summary = survey_summary.merge(survey_eligible, on="programme_code", how="outer")
    survey_summary["survey_response_rate"] = survey_summary["survey_respondents"] / survey_summary["survey_eligible"]

    honours = filter_frame(models["honours"], selected_year, selected_faculty, selected_codes)
    honours_summary = honours.groupby("programme_code", observed=True).agg(
        graduates=("student_id", "nunique"), good_honours_rate=("good_honours", "mean")
    ).reset_index()

    engagement = filter_frame(models["engagement"], selected_year, selected_faculty, selected_codes)
    engagement_summary = engagement.groupby("programme_code", observed=True).agg(
        early_attendance=("early_attendance_rate", "mean"),
        low_engagement_share=("low_engagement_flag", "mean"),
    ).reset_index()

    portfolio = (
        current.merge(survey_summary, on="programme_code", how="left")
        .merge(honours_summary, on="programme_code", how="left")
        .merge(engagement_summary, on="programme_code", how="left")
    )
    if portfolio.empty:
        st.warning("No programme records match the selected filters.")
    else:
        fig = px.scatter(
            portfolio,
            x="demand_growth",
            y="pass_rate",
            size="enrolled_students",
            color="risk_band",
            hover_name="programme_name",
            hover_data={
                "support_satisfaction": ":.2f",
                "good_honours_rate": ":.1%",
                "early_attendance": ":.1%",
                "withdrawal_rate": ":.1%",
            },
            title="Demand growth versus pass rate",
            category_orders={"risk_band": ["High", "Medium", "Low"]},
        )
        fig.add_vline(x=0, line_dash="dash")
        fig.add_hline(y=0.85, line_dash="dash")
        fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=500)
        st.plotly_chart(fig, width="stretch")

        display = portfolio[[
            "programme_name", "faculty", "enrolled_students", "demand_growth", "pass_rate",
            "withdrawal_rate", "risk_score", "risk_band", "survey_response_rate",
            "support_satisfaction", "good_honours_rate", "early_attendance", "low_engagement_share",
        ]].sort_values("risk_score", ascending=False)
        st.dataframe(display, width="stretch", hide_index=True)
        download_csv("Download portfolio evidence", display, f"portfolio_evidence_{selected_year}.csv")

with experience_tab:
    st.subheader("Student Experience")
    survey = filter_frame(models["survey"], selected_year, selected_faculty, selected_codes)
    respondents = survey[survey["survey_responded"]].copy()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Eligible enrolments", number(survey["student_id"].nunique()))
    c2.metric("Respondents", number(respondents["student_id"].nunique()))
    c3.metric("Response rate", pct(survey["survey_responded"].mean()))
    c4.metric("Support satisfaction", number(respondents["support_satisfaction"].mean(), 2))
    c5.metric("Academic self-efficacy", number(respondents["academic_self_efficacy"].mean(), 2))

    score_columns = {
        "career_clarity": "Career clarity",
        "career_confidence": "Career confidence",
        "belonging_peers": "Peer belonging",
        "belonging_programme": "Programme belonging",
        "academic_self_efficacy": "Academic self-efficacy",
        "support_satisfaction": "Support satisfaction",
    }
    if respondents.empty:
        st.warning("No enrolment-survey respondents match the selected filters.")
    else:
        score_frame = pd.DataFrame({
            "Measure": list(score_columns.values()),
            "Mean score": [respondents[col].mean() for col in score_columns],
        })
        fig = px.bar(score_frame, x="Measure", y="Mean score", text=score_frame["Mean score"].map(lambda x: f"{x:.2f}"), title="Enrolment-survey scores")
        fig.update_layout(yaxis_range=[0, 5], xaxis_title="", height=430)
        st.plotly_chart(fig, width="stretch")

        programme_survey = respondents.groupby(["programme_code", "programme_name", "faculty"], observed=True).agg(
            respondents=("student_id", "nunique"),
            support_satisfaction=("support_satisfaction", "mean"),
            academic_self_efficacy=("academic_self_efficacy", "mean"),
            programme_belonging=("belonging_programme", "mean"),
        ).reset_index()
        programme_survey = programme_survey[programme_survey["respondents"].ge(MIN_SURVEY_SAMPLE)]
        st.dataframe(programme_survey.sort_values("support_satisfaction"), width="stretch", hide_index=True)
        download_csv("Download enrolment-survey summary", programme_survey, f"enrolment_survey_{selected_year}.csv")

    st.divider()
    st.subheader("NSS final-year survey — valid progression matches only")
    nss = filter_frame(models["nss"], selected_year, selected_faculty, selected_codes)
    nss_respondents = nss[nss["survey_responded"]].copy()
    excluded = models["nss_all"]
    excluded = excluded[excluded["academic_year"].astype(str).eq(selected_year)]
    excluded_count = int((~excluded["valid_progression_match"]).sum())
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Valid eligible records", number(nss["student_id"].nunique()))
    n2.metric("Valid respondents", number(nss_respondents["student_id"].nunique()))
    n3.metric("Valid response rate", pct(nss["survey_responded"].mean()))
    n4.metric("Excluded unmatched records", number(excluded_count))

    nss_cols = {
        "teaching_quality": "Teaching quality",
        "learning_opportunities": "Learning opportunities",
        "assessment_feedback": "Assessment and feedback",
        "academic_support": "Academic support",
        "organisation_management": "Organisation and management",
        "learning_resources": "Learning resources",
        "student_voice": "Student voice",
        "overall_satisfaction": "Overall satisfaction",
    }
    if not nss_respondents.empty:
        nss_scores = pd.DataFrame({
            "Measure": list(nss_cols.values()),
            "Mean score": [nss_respondents[col].mean() for col in nss_cols],
        })
        fig = px.bar(nss_scores, x="Measure", y="Mean score", text=nss_scores["Mean score"].map(lambda x: f"{x:.2f}"), title="NSS scores")
        fig.update_layout(yaxis_range=[0, 5], xaxis_title="", height=450)
        st.plotly_chart(fig, width="stretch")
        nss_programme = nss_respondents.groupby(["programme_code", "programme_name", "faculty"], observed=True).agg(
            respondents=("student_id", "nunique"),
            overall_satisfaction=("overall_satisfaction", "mean"),
            teaching_quality=("teaching_quality", "mean"),
            assessment_feedback=("assessment_feedback", "mean"),
        ).reset_index()
        nss_programme["reportable"] = nss_programme["respondents"].ge(MIN_SURVEY_SAMPLE)
        visible = nss_programme[nss_programme["reportable"]]
        st.dataframe(visible.sort_values("overall_satisfaction"), width="stretch", hide_index=True)
        download_csv("Download valid NSS summary", visible, f"nss_valid_{selected_year}.csv")

with honours_tab:
    st.subheader("Graduate Outcomes")
    honours = filter_frame(models["honours"], selected_year, selected_faculty, selected_codes)
    if honours.empty:
        st.warning("No graduate-classification records match the selected filters.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Graduates", number(honours["student_id"].nunique()))
        c2.metric("Good honours", pct(honours["good_honours"].mean()))
        c3.metric("First-class rate", pct(honours["first_class"].mean()))
        c4.metric("Mean degree average", number(honours["degree_weighted_avg"].mean(), 1))

        left, right = st.columns(2)
        with left:
            order = ["First", "2:1", "2:2", "Third"]
            classes = honours["degree_classification"].value_counts().reindex(order, fill_value=0).rename_axis("Classification").reset_index(name="Graduates")
            fig = px.bar(classes, x="Classification", y="Graduates", text="Graduates", title="Degree classifications")
            st.plotly_chart(fig, width="stretch")
        with right:
            programme_honours = honours.groupby(["programme_code", "programme_name", "faculty"], observed=True).agg(
                graduates=("student_id", "nunique"),
                good_honours_rate=("good_honours", "mean"),
                first_class_rate=("first_class", "mean"),
                mean_degree_average=("degree_weighted_avg", "mean"),
            ).reset_index().sort_values("good_honours_rate")
            fig = px.bar(programme_honours, x="good_honours_rate", y="programme_name", orientation="h", text=programme_honours["good_honours_rate"].map(lambda x: f"{x:.1%}"), title="Good-honours rate by programme")
            fig.update_layout(xaxis_tickformat=".0%", yaxis_title="", height=500)
            st.plotly_chart(fig, width="stretch")
        st.dataframe(programme_honours, width="stretch", hide_index=True)
        download_csv("Download graduate outcomes", programme_honours, f"graduate_outcomes_{selected_year}.csv")

with engagement_tab:
    st.subheader("Engagement and Early Warning")
    engagement = filter_frame(models["engagement"], selected_year, selected_faculty, selected_codes)
    valid_engagement = engagement[~engagement["enrolment_beyond_defined_programme_duration"]].copy()
    if valid_engagement.empty:
        st.warning("No engagement records match the selected filters.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Students with engagement", number(valid_engagement["student_id"].nunique()))
        c2.metric("Attendance", pct(valid_engagement["attendance_rate"].mean()))
        c3.metric("Weeks 1–4 attendance", pct(valid_engagement["early_attendance_rate"].mean()))
        c4.metric("Low-engagement share", pct(valid_engagement["low_engagement_flag"].mean()))
        c5.metric("Mean VLE logins", number(valid_engagement["total_vle_logins"].mean(), 1))

        left, right = st.columns(2)
        with left:
            weekly = filter_frame(models["programme_week"], selected_year, selected_faculty, selected_codes)
            weekly_summary = weekly.groupby("week_number", observed=True).agg(
                total_sessions=("total_sessions", "sum"), attended_sessions=("attended_sessions", "sum")
            ).reset_index()
            weekly_summary["attendance_rate"] = weekly_summary["attended_sessions"] / weekly_summary["total_sessions"]
            fig = px.line(weekly_summary, x="week_number", y="attendance_rate", markers=True, title="Attendance by academic week")
            fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Week", yaxis_title="Attendance", height=420)
            st.plotly_chart(fig, width="stretch")
        with right:
            band = valid_engagement.groupby("attendance_band", observed=True).agg(
                students=("student_id", "nunique"), pass_rate=("official_pass", "mean")
            ).reset_index()
            band_order = ["Below 60%", "60–69%", "70–79%", "80–89%", "90% and above"]
            band["attendance_band"] = pd.Categorical(band["attendance_band"], categories=band_order, ordered=True)
            band = band.sort_values("attendance_band")
            fig = px.bar(band, x="attendance_band", y="pass_rate", text=band["pass_rate"].map(lambda x: f"{x:.1%}"), title="Pass rate by early-attendance band")
            fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Weeks 1–4 attendance", yaxis_title="Pass rate", height=420)
            st.plotly_chart(fig, width="stretch")

        programme_engagement = valid_engagement.groupby(["programme_code", "programme_name", "faculty"], observed=True).agg(
            students=("student_id", "nunique"),
            attendance_rate=("attendance_rate", "mean"),
            early_attendance_rate=("early_attendance_rate", "mean"),
            low_engagement_share=("low_engagement_flag", "mean"),
            pass_rate=("official_pass", "mean"),
        ).reset_index().sort_values("early_attendance_rate")
        st.dataframe(programme_engagement, width="stretch", hide_index=True)
        warning_list = valid_engagement[valid_engagement["low_engagement_flag"]][[
            "student_id", "academic_year", "programme_code", "programme_name", "faculty",
            "early_attendance_rate", "attendance_rate", "total_vle_logins", "official_pass",
        ]].sort_values("early_attendance_rate")
        download_csv("Download low-engagement warning list", warning_list, f"low_engagement_{selected_year}.csv")
        st.caption("The 70% early-attendance threshold is a configurable warning rule. It is not a causal or clinical diagnosis.")

with scenario_tab:
    st.subheader("Assessment and demand scenario")
    c1, c2 = st.columns(2)
    with c1:
        mark_shift = st.slider("General mark shift", -15.0, 15.0, 0.0, 0.5)
        demand_change = st.slider("New-intake demand change", -30.0, 30.0, 0.0, 1.0, format="%d%%")
    with c2:
        first_gen_uplift = st.slider("Additional first-generation uplift", 0.0, 10.0, 0.0, 0.5)
        disability_uplift = st.slider("Additional disability-group uplift", 0.0, 10.0, 0.0, 0.5)

    scenario_codes = selected_codes or (
        available["programme_code"].tolist() if selected_faculty != "All faculties" else None
    )
    scenario = run_scenario(
        models,
        academic_year=selected_year,
        programme_codes=scenario_codes,
        mark_shift=mark_shift,
        first_gen_uplift=first_gen_uplift,
        disability_uplift=disability_uplift,
        demand_change_pct=demand_change,
    )
    headline = scenario["headline"]
    if not headline:
        st.warning("No scenario records match the selected filters.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Students modelled", number(headline["students"]))
        c2.metric("Baseline pass rate", pct(headline["baseline_pass_rate"]))
        c3.metric("Scenario pass rate", pct(headline["scenario_pass_rate"]), delta=f"{headline['pass_rate_change_pp']:+.1f} pp")
        c4.metric("Changed outcomes", number(headline["changed_outcomes"]))
        c5.metric("Projected next enrolment", number(headline["scenario_next_enrollment"]), delta=f"{headline['next_enrollment_change']:+,.0f}")

        impact = scenario["programme_impact"]
        st.dataframe(impact, width="stretch", hide_index=True)
        download_csv("Download scenario impact", impact, f"scenario_{selected_year}.csv")
        equity = scenario["equity"].melt(id_vars="dimension", value_vars=["baseline_gap", "scenario_gap"], var_name="state", value_name="gap")
        equity["state"] = equity["state"].map({"baseline_gap": "Baseline", "scenario_gap": "Scenario"})
        fig = px.bar(equity, x="dimension", y="gap", color="state", barmode="group", title="Attainment-gap impact")
        fig.update_layout(yaxis_tickformat=".0%", height=400)
        st.plotly_chart(fig, width="stretch")
        st.caption("This is an association-based rules model. It does not establish causal effects.")

with equity_tab:
    st.subheader("Equity analysis")
    dimension_options = {
        "First-generation status": "first_gen_group",
        "Disability status": "disability_group",
        "Gender": "gender",
        "Education background": "education",
        "Socio-economic rank": "socio_economic_rank",
        "Species (fictional)": "species",
        "Clan (fictional)": "clan",
    }
    dimension_label = st.selectbox("Dimension", list(dimension_options.keys()))
    dimension = dimension_options[dimension_label]
    progression = filter_frame(models["progression"], selected_year, selected_faculty, selected_codes)
    equity = progression.groupby(dimension, observed=True, dropna=False).agg(
        students=("student_id", "nunique"),
        pass_rate=("official_pass", "mean"),
        withdrawal_rate=("withdrawn", "mean"),
        mean_mark=("avg_mark", "mean"),
    ).reset_index().rename(columns={dimension: "group"})
    left, right = st.columns(2)
    with left:
        fig = px.bar(equity, x="group", y="pass_rate", text=equity["pass_rate"].map(lambda x: f"{x:.1%}"), title="Pass rate")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", height=420)
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.bar(equity, x="group", y="withdrawal_rate", text=equity["withdrawal_rate"].map(lambda x: f"{x:.1%}"), title="Withdrawal rate")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", height=420)
        st.plotly_chart(fig, width="stretch")
    st.dataframe(equity, width="stretch", hide_index=True)

with disability_tab:
    st.subheader("Disability support and outcome hotspots")
    st.caption(
        "This section identifies departments or programmes where both the overall withdrawal rate and the "
        "disability attainment gap exceed university-wide benchmarks for the selected period. It is a review "
        "signal, not evidence that support quality caused the outcome."
    )

    controls_left, controls_middle, controls_right = st.columns([1.25, 1, 1])
    with controls_left:
        hotspot_period = st.radio(
            "Analysis period",
            [f"Selected year ({selected_year})", "All academic years"],
            horizontal=True,
            key="disability_hotspot_period",
        )
    with controls_middle:
        hotspot_level_label = st.radio(
            "Comparison level",
            ["Programme", "Department"],
            horizontal=True,
            key="disability_hotspot_level",
        )
    with controls_right:
        minimum_disabled_records = st.slider(
            "Minimum records per disability group",
            min_value=10,
            max_value=100,
            value=20,
            step=5,
            key="disability_minimum_records",
            help="Units below this threshold remain visible only when the insufficient-sample option is enabled.",
        )

    hotspot_year = selected_year if hotspot_period.startswith("Selected year") else None
    hotspot_level = hotspot_level_label.lower()
    hotspot_metrics, hotspot_benchmarks = disability_hotspot_metrics(
        models,
        academic_year=hotspot_year,
        faculty=selected_faculty,
        programme_codes=selected_codes,
        level=hotspot_level,
        minimum_disabled_records=minimum_disabled_records,
    )

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("University withdrawal benchmark", pct(hotspot_benchmarks["overall_withdrawal_rate"]))
    b2.metric("University attainment-gap benchmark", f"{hotspot_benchmarks['attainment_gap'] * 100:.1f} pp")
    b3.metric("Disabled-student pass rate", pct(hotspot_benchmarks["disabled_pass_rate"]))
    b4.metric("No-known-disability pass rate", pct(hotspot_benchmarks["comparison_pass_rate"]))
    b5.metric("Disabled-student withdrawal", pct(hotspot_benchmarks["disabled_withdrawal_rate"]))

    if hotspot_metrics.empty:
        st.warning("No disability hotspot records match the current filters.")
    else:
        option_left, option_right = st.columns(2)
        with option_left:
            show_only_hotspots = st.checkbox(
                "Show only dual-risk hotspots",
                value=False,
                key="show_only_disability_hotspots",
            )
        with option_right:
            include_small_samples = st.checkbox(
                "Include units below the sample threshold",
                value=False,
                key="include_small_disability_samples",
            )

        visible_hotspots = hotspot_metrics.copy()
        if not include_small_samples:
            visible_hotspots = visible_hotspots[visible_hotspots["sample_eligible"]]
        if show_only_hotspots:
            visible_hotspots = visible_hotspots[visible_hotspots["dual_risk_hotspot"]]

        if visible_hotspots.empty:
            st.warning("No units meet the selected sample and hotspot filters.")
        else:
            fig = px.scatter(
                visible_hotspots,
                x="overall_withdrawal_rate",
                y="attainment_gap",
                size="disabled_records",
                color="priority_band",
                hover_name="unit_name",
                hover_data={
                    "faculty": True,
                    "department": True,
                    "disabled_records": True,
                    "disabled_pass_rate": ":.1%",
                    "comparison_pass_rate": ":.1%",
                    "disabled_withdrawal_rate": ":.1%",
                    "overall_withdrawal_rate": ":.1%",
                    "attainment_gap": ":.1%",
                    "unit_name": False,
                },
                category_orders={
                    "priority_band": ["High priority", "Review", "Monitor", "Insufficient sample"]
                },
                title="Withdrawal and disability attainment-gap matrix",
            )
            fig.add_vline(
                x=hotspot_benchmarks["overall_withdrawal_rate"],
                line_dash="dash",
                annotation_text="University withdrawal benchmark",
            )
            fig.add_hline(
                y=hotspot_benchmarks["attainment_gap"],
                line_dash="dash",
                annotation_text="University attainment-gap benchmark",
            )
            fig.update_layout(
                xaxis_tickformat=".0%",
                yaxis_tickformat=".0%",
                xaxis_title="Overall withdrawal rate",
                yaxis_title="Disability attainment gap",
                height=560,
            )
            st.plotly_chart(fig, width="stretch")

            chart_frame = (
                visible_hotspots[visible_hotspots["sample_eligible"]]
                .sort_values("attainment_gap", ascending=False)
                .head(15)
                .sort_values("attainment_gap")
            )
            if not chart_frame.empty:
                fig = px.bar(
                    chart_frame,
                    x="attainment_gap",
                    y="unit_name",
                    orientation="h",
                    color="priority_band",
                    text=chart_frame["attainment_gap"].map(lambda value: f"{value * 100:.1f} pp"),
                    title="Largest disability attainment gaps",
                )
                fig.add_vline(
                    x=hotspot_benchmarks["attainment_gap"],
                    line_dash="dash",
                    annotation_text="University benchmark",
                )
                fig.update_layout(
                    xaxis_tickformat=".0%",
                    xaxis_title="No-known-disability pass rate minus disabled-student pass rate",
                    yaxis_title="",
                    height=max(430, len(chart_frame) * 31),
                )
                st.plotly_chart(fig, width="stretch")

            rate_columns = [
                "overall_pass_rate", "overall_withdrawal_rate", "disabled_pass_rate",
                "disabled_withdrawal_rate", "comparison_pass_rate",
                "comparison_withdrawal_rate", "attainment_gap", "withdrawal_gap",
            ]
            display_hotspots = visible_hotspots.copy()
            for column in rate_columns:
                display_hotspots[column] = display_hotspots[column] * 100

            if hotspot_level == "programme":
                table_columns = [
                    "programme_name", "department", "faculty", "progression_records",
                    "disabled_records", "disabled_students", "overall_withdrawal_rate",
                    "disabled_pass_rate", "comparison_pass_rate", "attainment_gap",
                    "disabled_withdrawal_rate", "withdrawal_gap", "priority_band",
                    "dual_risk_hotspot",
                ]
            else:
                table_columns = [
                    "department", "faculty", "progression_records", "disabled_records",
                    "disabled_students", "overall_withdrawal_rate", "disabled_pass_rate",
                    "comparison_pass_rate", "attainment_gap", "disabled_withdrawal_rate",
                    "withdrawal_gap", "priority_band", "dual_risk_hotspot",
                ]

            st.dataframe(
                display_hotspots[table_columns],
                width="stretch",
                hide_index=True,
                column_config={
                    "programme_name": "Programme",
                    "department": "Department",
                    "faculty": "Faculty",
                    "progression_records": st.column_config.NumberColumn("Progression records", format="%d"),
                    "disabled_records": st.column_config.NumberColumn("Disabled records", format="%d"),
                    "disabled_students": st.column_config.NumberColumn("Disabled students", format="%d"),
                    "overall_withdrawal_rate": st.column_config.NumberColumn("Overall withdrawal", format="%.1f%%"),
                    "disabled_pass_rate": st.column_config.NumberColumn("Disabled pass rate", format="%.1f%%"),
                    "comparison_pass_rate": st.column_config.NumberColumn("Comparison pass rate", format="%.1f%%"),
                    "attainment_gap": st.column_config.NumberColumn("Attainment gap (pp)", format="%.1f"),
                    "disabled_withdrawal_rate": st.column_config.NumberColumn("Disabled withdrawal", format="%.1f%%"),
                    "withdrawal_gap": st.column_config.NumberColumn("Withdrawal gap (pp)", format="%+.1f"),
                    "priority_band": "Review status",
                    "dual_risk_hotspot": st.column_config.CheckboxColumn("Above both benchmarks"),
                },
            )
            export_columns = [column for column in table_columns if column in visible_hotspots.columns]
            download_csv(
                "Download disability hotspot results",
                visible_hotspots[export_columns],
                f"disability_hotspots_{hotspot_level}_{hotspot_year or 'all_years'}.csv",
            )

        st.markdown("### Selected year versus all-years pattern")
        all_year_metrics, _ = disability_hotspot_metrics(
            models,
            academic_year=None,
            faculty=selected_faculty,
            programme_codes=selected_codes,
            level=hotspot_level,
            minimum_disabled_records=minimum_disabled_records,
        )
        selected_year_metrics, _ = disability_hotspot_metrics(
            models,
            academic_year=selected_year,
            faculty=selected_faculty,
            programme_codes=selected_codes,
            level=hotspot_level,
            minimum_disabled_records=minimum_disabled_records,
        )
        comparison_keys = ["faculty", "department"]
        if hotspot_level == "programme":
            comparison_keys = ["programme_code", "programme_name", "faculty", "department"]
        comparison = all_year_metrics[
            comparison_keys + [
                "disabled_records", "overall_withdrawal_rate", "attainment_gap",
                "dual_risk_hotspot", "sample_eligible",
            ]
        ].rename(columns={
            "disabled_records": "all_year_disabled_records",
            "overall_withdrawal_rate": "all_year_withdrawal_rate",
            "attainment_gap": "all_year_attainment_gap",
            "dual_risk_hotspot": "all_year_hotspot",
            "sample_eligible": "all_year_sample_eligible",
        }).merge(
            selected_year_metrics[
                comparison_keys + [
                    "disabled_records", "overall_withdrawal_rate", "attainment_gap",
                    "dual_risk_hotspot", "sample_eligible",
                ]
            ].rename(columns={
                "disabled_records": "selected_year_disabled_records",
                "overall_withdrawal_rate": "selected_year_withdrawal_rate",
                "attainment_gap": "selected_year_attainment_gap",
                "dual_risk_hotspot": "selected_year_hotspot",
                "sample_eligible": "selected_year_sample_eligible",
            }),
            on=comparison_keys,
            how="outer",
        )
        comparison["withdrawal_change"] = (
            comparison["selected_year_withdrawal_rate"] - comparison["all_year_withdrawal_rate"]
        )
        comparison["attainment_gap_change"] = (
            comparison["selected_year_attainment_gap"] - comparison["all_year_attainment_gap"]
        )
        comparison = comparison[
            comparison["all_year_sample_eligible"].fillna(False)
            & comparison["selected_year_sample_eligible"].fillna(False)
        ].sort_values(
            ["selected_year_hotspot", "selected_year_attainment_gap"],
            ascending=[False, False],
        )
        if comparison.empty:
            st.info("No units meet the minimum sample threshold in both the selected year and all-years views.")
        else:
            comparison_display = comparison.copy()
            comparison_rate_columns = [
                "all_year_withdrawal_rate", "selected_year_withdrawal_rate", "withdrawal_change",
                "all_year_attainment_gap", "selected_year_attainment_gap", "attainment_gap_change",
            ]
            for column in comparison_rate_columns:
                comparison_display[column] = comparison_display[column] * 100
            comparison_table_columns = comparison_keys + [
                "all_year_disabled_records", "selected_year_disabled_records",
                "all_year_withdrawal_rate", "selected_year_withdrawal_rate", "withdrawal_change",
                "all_year_attainment_gap", "selected_year_attainment_gap", "attainment_gap_change",
                "all_year_hotspot", "selected_year_hotspot",
            ]
            st.dataframe(
                comparison_display[comparison_table_columns],
                width="stretch",
                hide_index=True,
                column_config={
                    "programme_name": "Programme",
                    "all_year_disabled_records": "All-years disabled records",
                    "selected_year_disabled_records": f"{selected_year} disabled records",
                    "all_year_withdrawal_rate": st.column_config.NumberColumn("All-years withdrawal", format="%.1f%%"),
                    "selected_year_withdrawal_rate": st.column_config.NumberColumn(f"{selected_year} withdrawal", format="%.1f%%"),
                    "withdrawal_change": st.column_config.NumberColumn("Withdrawal change (pp)", format="%+.1f"),
                    "all_year_attainment_gap": st.column_config.NumberColumn("All-years gap (pp)", format="%.1f"),
                    "selected_year_attainment_gap": st.column_config.NumberColumn(f"{selected_year} gap (pp)", format="%.1f"),
                    "attainment_gap_change": st.column_config.NumberColumn("Gap change (pp)", format="%+.1f"),
                    "all_year_hotspot": st.column_config.CheckboxColumn("All-years hotspot"),
                    "selected_year_hotspot": st.column_config.CheckboxColumn(f"{selected_year} hotspot"),
                },
            )
            download_csv(
                "Download year comparison",
                comparison[comparison_table_columns],
                f"disability_hotspot_comparison_{hotspot_level}_{selected_year}.csv",
            )

    st.info(
        "Withdrawal is recorded at student/programme-year level. The dashboard therefore does not assign "
        "withdrawal rates to individual modules. Module pass gaps can be analysed separately, but module "
        "withdrawal would require an additional source field."
    )

with module_tab:
    st.subheader("Module performance hotspots")
    modules = filter_frame(module_kpis, selected_year, selected_faculty, selected_codes)
    minimum_students = st.slider("Minimum students per module", 5, 100, 20, 5)
    modules = modules[modules["students"].ge(minimum_students)]
    if modules.empty:
        st.warning("No modules meet the selected filters and sample threshold.")
    else:
        worst = modules.sort_values(["pass_rate", "students"], ascending=[True, False]).head(30)
        fig = px.bar(worst.sort_values("pass_rate", ascending=False), x="pass_rate", y="module_title", orientation="h", color="students", hover_data={"programme_name": True, "mean_mark": ":.1f", "assessment_type": True}, title="Lowest module pass rates")
        fig.update_layout(xaxis_tickformat=".0%", yaxis_title="", height=720)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(worst, width="stretch", hide_index=True)
        download_csv("Download module hotspots", worst, f"module_hotspots_{selected_year}.csv")

with quality_tab:
    st.subheader("Data quality and modelling constraints")
    st.dataframe(quality_checks, width="stretch", hide_index=True)
    st.markdown(
        """
### Material limitations

- `fact_progression(1).csv` was excluded because it is an exact duplicate of the progression file already used.
- NSS rows without a matching progression record are excluded from linked NSS analysis.
- Survey nonrespondents remain in response-rate denominators but are excluded from score averages.
- Nominal module semester and actual engagement delivery semester are retained separately.
- Cross-programme assessments may represent electives or shared modules; no explicit elective flag exists.
- Engagement thresholds are operational warning rules, not causal findings.
- Disability hotspot flags identify observed outcome disparities; they do not establish that support provision caused them.
- Withdrawal is recorded at programme-year level and cannot be assigned to individual modules from these files.
- Finance, staffing, capacity, employability, accreditation and strategic-priority data are absent.
        """
    )
    download_csv("Download data-quality report", quality_checks, "data_quality_report.csv")
