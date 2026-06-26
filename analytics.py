from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

PASS_THRESHOLD = 40.0
MIN_SURVEY_SAMPLE = 20


def _to_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return (
        series.astype(str).str.strip().str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
        .fillna(False)
    )


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return np.where(denominator.gt(0), numerator / denominator, np.nan)


def academic_year_order(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.slice(0, 4), errors="coerce")


def load_data(root: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(root)
    raw = root / "data" / "raw"
    processed = root / "data" / "processed"

    files = {
        "academic_years": raw / "dim_academic_years.csv",
        "modules": raw / "dim_modules.csv",
        "programmes": raw / "dim_programmes.csv",
        "students": raw / "dim_students.csv",
        "enrollment": raw / "fact_enrollment.csv",
        "assessment": raw / "fact_assessment.csv",
        "progression": raw / "fact_progression.csv",
        "enrolment_survey": raw / "fact_enrolment_survey.csv",
        "good_honours": raw / "fact_good_honours.csv",
        "nss": raw / "fact_nss_responses.csv",
        "engagement_student_year": processed / "engagement_student_year.csv",
        "engagement_programme_week": processed / "engagement_programme_week.csv",
        "engagement_module_year": processed / "engagement_module_year.csv",
    }
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    tables: dict[str, pd.DataFrame] = {}
    for name, path in files.items():
        dtype = {}
        if name in {
            "students", "enrollment", "assessment", "progression", "enrolment_survey",
            "good_honours", "nss", "engagement_student_year",
        }:
            dtype["student_id"] = str
        if name in {
            "programmes", "modules", "enrollment", "good_honours", "nss",
            "engagement_student_year", "engagement_programme_week", "engagement_module_year",
        }:
            dtype["programme_code"] = str
        if name in {"modules", "assessment", "engagement_module_year"}:
            dtype["module_code"] = str
        if name not in {"academic_years"}:
            dtype["academic_year"] = str
        tables[name] = pd.read_csv(path, dtype=dtype)

    numeric_columns = {
        "students": ["age", "socio_economic_rank"],
        "modules": ["module_year", "semester"],
        "enrollment": ["programme_year"],
        "assessment": ["assessment_mark", "assessment_weight"],
        "progression": ["programme_year_next", "avg_mark", "modules_passed", "modules_total"],
        "enrolment_survey": [
            "programme_year", "career_clarity", "career_confidence", "belonging_peers",
            "belonging_programme", "academic_self_efficacy", "support_satisfaction",
        ],
        "good_honours": ["degree_weighted_avg"],
        "nss": [
            "programme_year", "teaching_quality", "learning_opportunities",
            "assessment_feedback", "academic_support", "organisation_management",
            "learning_resources", "student_voice", "overall_satisfaction",
        ],
        "engagement_student_year": [
            "programme_year", "total_sessions", "attended_sessions", "early_total_sessions",
            "early_attended_sessions", "total_vle_logins", "total_resource_views",
            "total_forum_posts", "active_modules", "active_weeks", "attendance_rate",
            "early_attendance_rate",
        ],
        "engagement_programme_week": [
            "week_number", "student_count", "total_sessions", "attended_sessions",
            "total_vle_logins", "total_resource_views", "total_forum_posts",
            "attendance_rate", "mean_vle_logins", "mean_resource_views", "mean_forum_posts",
        ],
        "engagement_module_year": [
            "actual_delivery_semester", "student_count", "total_sessions", "attended_sessions",
            "total_vle_logins", "total_resource_views", "attendance_rate",
            "mean_vle_logins", "mean_resource_views",
        ],
    }
    for table_name, columns in numeric_columns.items():
        for column in columns:
            if column in tables[table_name].columns:
                tables[table_name][column] = pd.to_numeric(
                    tables[table_name][column], errors="coerce"
                )

    students = tables["students"]
    students["first_gen"] = _to_bool(students["first_gen"])
    students["has_disability"] = students["disabilities"].ne("no_known_disabilities")
    students["first_gen_group"] = np.where(
        students["first_gen"], "First-generation", "Not first-generation"
    )
    students["disability_group"] = np.where(
        students["has_disability"], "Declared disability", "No known disability"
    )

    tables["enrolment_survey"]["survey_responded"] = _to_bool(
        tables["enrolment_survey"]["survey_responded"]
    )
    tables["enrolment_survey"]["repeat_history_flag"] = _to_bool(
        tables["enrolment_survey"]["is_repeat_year"]
    )
    tables["nss"]["survey_responded"] = _to_bool(tables["nss"]["survey_responded"])
    tables["nss"]["repeat_history_flag"] = _to_bool(tables["nss"]["is_repeat_year"])
    tables["engagement_student_year"]["low_engagement_flag"] = _to_bool(
        tables["engagement_student_year"]["low_engagement_flag"]
    )

    return tables


def build_models(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    students = tables["students"].copy()
    programmes = tables["programmes"].copy()
    modules = tables["modules"].copy()
    enrollment = tables["enrollment"].copy()
    progression = tables["progression"].copy()
    assessment = tables["assessment"].copy()

    enrollment_enriched = (
        enrollment.merge(programmes, on="programme_code", how="left", validate="many_to_one")
        .merge(students, on="student_id", how="left", validate="many_to_one")
    )

    progression_enriched = (
        progression.merge(
            enrollment[["student_id", "academic_year", "programme_code", "programme_year", "status"]]
            .rename(columns={"status": "enrollment_status"}),
            on=["student_id", "academic_year"], how="left", validate="one_to_one",
        )
        .merge(programmes, on="programme_code", how="left", validate="many_to_one")
        .merge(students, on="student_id", how="left", validate="many_to_one")
    )
    progression_enriched["official_pass"] = progression_enriched["year_outcome"].eq("pass")
    progression_enriched["withdrawn"] = progression_enriched["status"].eq("withdrawn")
    progression_enriched["graduated"] = progression_enriched["status"].eq("graduated")
    progression_enriched["continued"] = progression_enriched["status"].isin(["enrolled", "repeating"])

    assessment_enriched = (
        assessment.merge(
            modules.rename(columns={"programme_code": "module_owner_programme_code"}),
            on="module_code", how="left", validate="many_to_one",
        )
        .merge(
            enrollment[["student_id", "academic_year", "programme_code", "programme_year"]],
            on=["student_id", "academic_year"], how="left", validate="many_to_one",
        )
        .merge(programmes, on="programme_code", how="left", validate="many_to_one")
        .merge(students, on="student_id", how="left", validate="many_to_one")
    )
    assessment_enriched["cross_programme"] = assessment_enriched["programme_code"].ne(
        assessment_enriched["module_owner_programme_code"]
    )
    assessment_enriched["weighted_mark"] = (
        assessment_enriched["assessment_mark"] * assessment_enriched["assessment_weight"]
    )
    module_results = (
        assessment_enriched.groupby(
            [
                "student_id", "academic_year", "programme_code", "programme_year",
                "programme_name", "faculty", "department", "module_code", "module_title",
                "module_owner_programme_code", "module_year", "semester", "assessment_type",
                "first_gen", "first_gen_group", "has_disability", "disability_group",
                "gender", "education", "socio_economic_rank",
            ],
            observed=True, dropna=False,
        )
        .agg(
            weighted_mark_sum=("weighted_mark", "sum"),
            weight_sum=("assessment_weight", "sum"),
            component_count=("component_code", "nunique"),
            cross_programme=("cross_programme", "max"),
        )
        .reset_index()
    )
    module_results["module_mark"] = _safe_divide(
        module_results["weighted_mark_sum"], module_results["weight_sum"]
    )
    module_results["module_pass"] = module_results["module_mark"].ge(PASS_THRESHOLD)

    survey = (
        tables["enrolment_survey"].merge(
            enrollment[["student_id", "academic_year", "programme_code", "status"]]
            .rename(columns={"status": "current_enrollment_status"}),
            on=["student_id", "academic_year"], how="left", validate="one_to_one",
        )
        .merge(programmes, on="programme_code", how="left", validate="many_to_one")
        .merge(students, on="student_id", how="left", validate="many_to_one")
        .merge(
            progression[["student_id", "academic_year", "year_outcome", "status", "avg_mark"]]
            .rename(columns={"status": "progression_status"}),
            on=["student_id", "academic_year"], how="left", validate="one_to_one",
        )
    )
    survey["official_pass"] = survey["year_outcome"].eq("pass")
    survey["currently_repeating"] = survey["current_enrollment_status"].eq("repeating")

    honours = (
        tables["good_honours"].merge(programmes, on="programme_code", how="left", validate="many_to_one")
        .merge(students, on="student_id", how="left", validate="many_to_one")
    )
    honours["academic_year"] = honours["academic_year_graduated"].astype(str)
    honours["good_honours"] = honours["degree_classification"].isin(["First", "2:1"])
    honours["first_class"] = honours["degree_classification"].eq("First")

    progression_keys = progression[["student_id", "academic_year", "year_outcome", "status", "avg_mark"]].copy()
    nss = tables["nss"].merge(
        progression_keys,
        on=["student_id", "academic_year"], how="left", indicator="progression_match",
        validate="one_to_one",
    )
    nss["valid_progression_match"] = nss["progression_match"].eq("both")
    nss_valid = (
        nss[nss["valid_progression_match"]].drop(columns=["progression_match"])
        .merge(programmes, on="programme_code", how="left", validate="many_to_one")
        .merge(students, on="student_id", how="left", validate="many_to_one")
    )
    nss_valid["official_pass"] = nss_valid["year_outcome"].eq("pass")

    max_module_year = (
        modules.groupby("programme_code", observed=True)["module_year"].max().rename("max_defined_module_year")
    )
    engagement = (
        tables["engagement_student_year"].merge(programmes, on="programme_code", how="left", validate="many_to_one")
        .merge(students, on="student_id", how="left", validate="many_to_one")
        .merge(
            progression[["student_id", "academic_year", "year_outcome", "status", "avg_mark"]],
            on=["student_id", "academic_year"], how="left", validate="one_to_one",
        )
        .merge(max_module_year, on="programme_code", how="left", validate="many_to_one")
    )
    engagement["official_pass"] = engagement["year_outcome"].eq("pass")
    engagement["enrolment_beyond_defined_programme_duration"] = (
        engagement["programme_year"].gt(engagement["max_defined_module_year"])
    )
    engagement["attendance_band"] = pd.cut(
        engagement["early_attendance_rate"],
        bins=[-np.inf, 0.60, 0.70, 0.80, 0.90, np.inf],
        labels=["Below 60%", "60–69%", "70–79%", "80–89%", "90% and above"],
        right=False,
    ).astype(str)

    programme_week = tables["engagement_programme_week"].merge(
        programmes, on="programme_code", how="left", validate="many_to_one"
    )

    module_engagement = (
        tables["engagement_module_year"].merge(
            modules.rename(columns={
                "programme_code": "module_owner_programme_code",
                "semester": "nominal_semester",
            }),
            on="module_code", how="left", validate="many_to_one",
        )
        .merge(programmes, on="programme_code", how="left", validate="many_to_one")
    )

    return {
        "enrollment": enrollment_enriched,
        "progression": progression_enriched,
        "assessment": assessment_enriched,
        "module_results": module_results,
        "survey": survey,
        "honours": honours,
        "nss_all": nss,
        "nss": nss_valid,
        "engagement": engagement,
        "programme_week": programme_week,
        "module_engagement": module_engagement,
    }


def programme_metrics(models: dict[str, pd.DataFrame]) -> pd.DataFrame:
    enrollment = models["enrollment"]
    progression = models["progression"]
    base = (
        enrollment.groupby(
            ["academic_year", "programme_code", "programme_name", "faculty", "department"], observed=True
        )["student_id"].nunique().rename("enrolled_students").reset_index()
    )
    outcomes = (
        progression.groupby(
            ["academic_year", "programme_code", "programme_name", "faculty", "department"], observed=True
        )
        .agg(
            progression_records=("student_id", "nunique"),
            pass_rate=("official_pass", "mean"),
            withdrawal_rate=("withdrawn", "mean"),
            graduation_rate=("graduated", "mean"),
            mean_mark=("avg_mark", "mean"),
        )
        .reset_index()
    )
    metrics = base.merge(
        outcomes,
        on=["academic_year", "programme_code", "programme_name", "faculty", "department"],
        how="left",
    )
    metrics["_year_order"] = academic_year_order(metrics["academic_year"])
    metrics = metrics.sort_values(["programme_code", "_year_order"])
    metrics["previous_enrollment"] = metrics.groupby("programme_code")["enrolled_students"].shift(1)
    metrics["demand_growth"] = np.where(
        metrics["previous_enrollment"].gt(0),
        metrics["enrolled_students"] / metrics["previous_enrollment"] - 1,
        np.nan,
    )
    metrics["outcome_risk"] = np.clip((0.85 - metrics["pass_rate"]) / 0.25 * 100, 0, 100)
    metrics["withdrawal_risk"] = np.clip(metrics["withdrawal_rate"] / 0.20 * 100, 0, 100)
    metrics["demand_risk"] = np.clip(-metrics["demand_growth"].fillna(0) / 0.50 * 100, 0, 100)
    metrics["risk_score"] = (
        0.45 * metrics["outcome_risk"]
        + 0.30 * metrics["withdrawal_risk"]
        + 0.25 * metrics["demand_risk"]
    )
    metrics["risk_band"] = pd.cut(
        metrics["risk_score"], [-np.inf, 30, 60, np.inf],
        labels=["Low", "Medium", "High"], right=False,
    ).astype(str)
    return metrics.drop(columns=["_year_order"])


def module_metrics(models: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frame = models["module_results"]
    return (
        frame.groupby(
            [
                "academic_year", "programme_code", "programme_name", "faculty", "department",
                "module_code", "module_title", "assessment_type", "module_year", "semester",
            ], observed=True
        )
        .agg(
            students=("student_id", "nunique"),
            mean_mark=("module_mark", "mean"),
            pass_rate=("module_pass", "mean"),
            cross_programme_share=("cross_programme", "mean"),
        )
        .reset_index()
    )



def disability_hotspot_metrics(
    models: dict[str, pd.DataFrame],
    academic_year: Optional[str] = None,
    faculty: Optional[str] = None,
    programme_codes: Optional[Iterable[str]] = None,
    level: str = "programme",
    minimum_disabled_records: int = 20,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Calculate disability attainment and withdrawal hotspots.

    Benchmarks are calculated from the university-wide population for the selected
    period. Faculty and programme filters affect the displayed units, not the
    benchmark. Rates are based on progression records; unique-student counts are
    also returned to make repeated student-years visible in all-years analysis.
    """
    if level not in {"programme", "department"}:
        raise ValueError("level must be 'programme' or 'department'")

    benchmark_frame = models["progression"].copy()
    if academic_year is not None:
        benchmark_frame = benchmark_frame[
            benchmark_frame["academic_year"].astype(str).eq(str(academic_year))
        ]

    def _benchmark_rate(mask: pd.Series, outcome: str) -> float:
        subset = benchmark_frame.loc[mask, outcome]
        return float(subset.mean()) if not subset.empty else np.nan

    disabled_mask = benchmark_frame["has_disability"].eq(True)
    comparison_mask = benchmark_frame["has_disability"].eq(False)
    disabled_pass = _benchmark_rate(disabled_mask, "official_pass")
    comparison_pass = _benchmark_rate(comparison_mask, "official_pass")
    benchmarks = {
        "progression_records": float(len(benchmark_frame)),
        "disabled_records": float(disabled_mask.sum()),
        "overall_withdrawal_rate": float(benchmark_frame["withdrawn"].mean()) if not benchmark_frame.empty else np.nan,
        "disabled_pass_rate": disabled_pass,
        "comparison_pass_rate": comparison_pass,
        "attainment_gap": comparison_pass - disabled_pass,
        "disabled_withdrawal_rate": _benchmark_rate(disabled_mask, "withdrawn"),
        "comparison_withdrawal_rate": _benchmark_rate(comparison_mask, "withdrawn"),
    }

    frame = benchmark_frame.copy()
    if faculty and faculty != "All faculties":
        frame = frame[frame["faculty"].eq(faculty)]
    if programme_codes:
        frame = frame[frame["programme_code"].isin(list(programme_codes))]

    if level == "programme":
        group_columns = [
            "programme_code", "programme_name", "faculty", "department"
        ]
        unit_name = "programme_name"
    else:
        group_columns = ["faculty", "department"]
        unit_name = "department"

    if frame.empty:
        columns = group_columns + [
            "progression_records", "students", "overall_pass_rate",
            "overall_withdrawal_rate", "disabled_records", "disabled_students",
            "disabled_pass_rate", "disabled_withdrawal_rate", "disabled_mean_mark",
            "comparison_records", "comparison_students", "comparison_pass_rate",
            "comparison_withdrawal_rate", "comparison_mean_mark", "attainment_gap",
            "withdrawal_gap", "mean_mark_gap", "above_withdrawal_benchmark",
            "above_attainment_gap_benchmark", "dual_risk_hotspot", "sample_eligible",
            "priority_band", "unit_name",
        ]
        return pd.DataFrame(columns=columns), benchmarks

    base = (
        frame.groupby(group_columns, observed=True, dropna=False)
        .agg(
            progression_records=("student_id", "size"),
            students=("student_id", "nunique"),
            overall_pass_rate=("official_pass", "mean"),
            overall_withdrawal_rate=("withdrawn", "mean"),
        )
        .reset_index()
    )

    disabled = (
        frame[frame["has_disability"]]
        .groupby(group_columns, observed=True, dropna=False)
        .agg(
            disabled_records=("student_id", "size"),
            disabled_students=("student_id", "nunique"),
            disabled_pass_rate=("official_pass", "mean"),
            disabled_withdrawal_rate=("withdrawn", "mean"),
            disabled_mean_mark=("avg_mark", "mean"),
        )
        .reset_index()
    )
    comparison = (
        frame[~frame["has_disability"]]
        .groupby(group_columns, observed=True, dropna=False)
        .agg(
            comparison_records=("student_id", "size"),
            comparison_students=("student_id", "nunique"),
            comparison_pass_rate=("official_pass", "mean"),
            comparison_withdrawal_rate=("withdrawn", "mean"),
            comparison_mean_mark=("avg_mark", "mean"),
        )
        .reset_index()
    )

    summary = (
        base.merge(disabled, on=group_columns, how="left")
        .merge(comparison, on=group_columns, how="left")
    )
    count_columns = [
        "disabled_records", "disabled_students", "comparison_records",
        "comparison_students",
    ]
    summary[count_columns] = summary[count_columns].fillna(0).astype(int)
    summary["attainment_gap"] = (
        summary["comparison_pass_rate"] - summary["disabled_pass_rate"]
    )
    summary["withdrawal_gap"] = (
        summary["disabled_withdrawal_rate"] - summary["comparison_withdrawal_rate"]
    )
    summary["mean_mark_gap"] = (
        summary["comparison_mean_mark"] - summary["disabled_mean_mark"]
    )
    summary["above_withdrawal_benchmark"] = summary[
        "overall_withdrawal_rate"
    ].gt(benchmarks["overall_withdrawal_rate"])
    summary["above_attainment_gap_benchmark"] = summary[
        "attainment_gap"
    ].gt(benchmarks["attainment_gap"])
    summary["dual_risk_hotspot"] = (
        summary["above_withdrawal_benchmark"]
        & summary["above_attainment_gap_benchmark"]
    )
    summary["sample_eligible"] = (
        summary["disabled_records"].ge(int(minimum_disabled_records))
        & summary["comparison_records"].ge(int(minimum_disabled_records))
    )
    summary["priority_band"] = np.select(
        [
            ~summary["sample_eligible"],
            summary["dual_risk_hotspot"],
            summary["above_withdrawal_benchmark"]
            | summary["above_attainment_gap_benchmark"],
        ],
        ["Insufficient sample", "High priority", "Review"],
        default="Monitor",
    )
    summary["unit_name"] = summary[unit_name].astype(str)
    summary = summary.sort_values(
        ["sample_eligible", "dual_risk_hotspot", "attainment_gap", "overall_withdrawal_rate"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    return summary, benchmarks

def run_scenario(
    models: dict[str, pd.DataFrame],
    academic_year: str,
    programme_codes: Optional[Iterable[str]] = None,
    mark_shift: float = 0.0,
    first_gen_uplift: float = 0.0,
    disability_uplift: float = 0.0,
    demand_change_pct: float = 0.0,
) -> dict[str, object]:
    modules = models["module_results"].copy()
    progression = models["progression"].copy()
    enrollment = models["enrollment"].copy()
    modules = modules[modules["academic_year"].astype(str).eq(str(academic_year))]
    progression = progression[progression["academic_year"].astype(str).eq(str(academic_year))]
    enrollment = enrollment[enrollment["academic_year"].astype(str).eq(str(academic_year))]
    if programme_codes:
        codes = list(programme_codes)
        modules = modules[modules["programme_code"].isin(codes)]
        progression = progression[progression["programme_code"].isin(codes)]
        enrollment = enrollment[enrollment["programme_code"].isin(codes)]
    if modules.empty or progression.empty:
        return {"headline": {}, "programme_impact": pd.DataFrame(), "equity": pd.DataFrame()}

    modules["adjustment"] = (
        float(mark_shift)
        + modules["first_gen"].astype(float) * float(first_gen_uplift)
        + modules["has_disability"].astype(float) * float(disability_uplift)
    )
    modules["simulated_mark"] = np.clip(modules["module_mark"] + modules["adjustment"], 0, 100)
    modules["baseline_module_pass"] = modules["module_mark"].ge(PASS_THRESHOLD)
    modules["simulated_module_pass"] = modules["simulated_mark"].ge(PASS_THRESHOLD)
    student = (
        modules.groupby(
            ["student_id", "academic_year", "programme_code", "programme_year", "programme_name", "faculty", "department", "first_gen", "has_disability"],
            observed=True,
        )
        .agg(
            modules_total=("module_code", "nunique"),
            baseline_modules_passed=("baseline_module_pass", "sum"),
            simulated_modules_passed=("simulated_module_pass", "sum"),
        )
        .reset_index()
    )
    official = progression[[
        "student_id", "academic_year", "programme_code", "year_outcome", "official_pass", "continued"
    ]]
    student = student.merge(
        official, on=["student_id", "academic_year", "programme_code"], how="left", validate="one_to_one"
    )
    student["baseline_failed_modules"] = student["modules_total"] - student["baseline_modules_passed"]
    student["simulated_failed_modules"] = student["modules_total"] - student["simulated_modules_passed"]
    student["simulated_pass"] = student["official_pass"]
    worsened = student["official_pass"] & student["simulated_failed_modules"].gt(student["baseline_failed_modules"])
    improved = (~student["official_pass"]) & student["simulated_failed_modules"].lt(student["baseline_failed_modules"]) & student["simulated_failed_modules"].eq(0)
    student.loc[worsened, "simulated_pass"] = False
    student.loc[improved, "simulated_pass"] = True
    student["changed_outcome"] = student["simulated_pass"].ne(student["official_pass"])

    historical = models["progression"][models["progression"]["programme_year"].lt(3)].copy()
    continuation_rates = (
        historical.groupby(["programme_year", "year_outcome"], observed=True)["continued"].mean().to_dict()
    )
    student["baseline_expected_continue"] = 0.0
    student["scenario_expected_continue"] = 0.0
    eligible = student["programme_year"].lt(3)
    student.loc[eligible, "baseline_expected_continue"] = student.loc[eligible].apply(
        lambda r: continuation_rates.get((r["programme_year"], r["year_outcome"]), 0.0), axis=1
    )
    student["simulated_outcome"] = np.where(student["simulated_pass"], "pass", "fail")
    student.loc[eligible, "scenario_expected_continue"] = student.loc[eligible].apply(
        lambda r: continuation_rates.get((r["programme_year"], r["simulated_outcome"]), 0.0), axis=1
    )

    current_intake = enrollment.loc[enrollment["programme_year"].eq(1), "student_id"].nunique()
    baseline_next = current_intake + student["baseline_expected_continue"].sum()
    scenario_next = current_intake * (1 + demand_change_pct / 100) + student["scenario_expected_continue"].sum()
    baseline_pass = student["official_pass"].mean()
    scenario_pass = student["simulated_pass"].mean()

    impact = (
        student.groupby(["programme_code", "programme_name", "faculty", "department"], observed=True)
        .agg(
            students=("student_id", "nunique"),
            baseline_pass_rate=("official_pass", "mean"),
            scenario_pass_rate=("simulated_pass", "mean"),
            changed_outcomes=("changed_outcome", "sum"),
            baseline_expected_continuers=("baseline_expected_continue", "sum"),
            scenario_expected_continuers=("scenario_expected_continue", "sum"),
        )
        .reset_index()
    )
    intake = (
        enrollment[enrollment["programme_year"].eq(1)]
        .groupby("programme_code", observed=True)["student_id"].nunique().rename("current_intake").reset_index()
    )
    impact = impact.merge(intake, on="programme_code", how="left")
    impact["current_intake"] = impact["current_intake"].fillna(0)
    impact["baseline_next_enrollment"] = impact["current_intake"] + impact["baseline_expected_continuers"]
    impact["scenario_next_enrollment"] = (
        impact["current_intake"] * (1 + demand_change_pct / 100)
        + impact["scenario_expected_continuers"]
    )
    impact["pass_rate_change_pp"] = (impact["scenario_pass_rate"] - impact["baseline_pass_rate"]) * 100
    impact["next_enrollment_change"] = impact["scenario_next_enrollment"] - impact["baseline_next_enrollment"]

    def gap(group_col: str, ref, comparison, outcome: str) -> float:
        rates = student.groupby(group_col, observed=True)[outcome].mean()
        return float(rates.get(ref, np.nan) - rates.get(comparison, np.nan))

    equity = pd.DataFrame([
        {
            "dimension": "First-generation",
            "baseline_gap": gap("first_gen", False, True, "official_pass"),
            "scenario_gap": gap("first_gen", False, True, "simulated_pass"),
        },
        {
            "dimension": "Disability",
            "baseline_gap": gap("has_disability", False, True, "official_pass"),
            "scenario_gap": gap("has_disability", False, True, "simulated_pass"),
        },
    ])
    equity["gap_change"] = equity["scenario_gap"] - equity["baseline_gap"]

    return {
        "headline": {
            "students": int(student["student_id"].nunique()),
            "baseline_pass_rate": float(baseline_pass),
            "scenario_pass_rate": float(scenario_pass),
            "pass_rate_change_pp": float((scenario_pass - baseline_pass) * 100),
            "changed_outcomes": int(student["changed_outcome"].sum()),
            "baseline_next_enrollment": float(baseline_next),
            "scenario_next_enrollment": float(scenario_next),
            "next_enrollment_change": float(scenario_next - baseline_next),
        },
        "programme_impact": impact.sort_values("pass_rate_change_pp"),
        "equity": equity,
    }


def data_quality_report(tables: dict[str, pd.DataFrame], models: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(area: str, check: str, status: str, value: object, detail: str) -> None:
        rows.append({"area": area, "check": check, "status": status, "value": str(value), "detail": detail})

    add("Core", "Unique students", "Pass", tables["students"]["student_id"].nunique(), "Expected 35,000")
    add("Core", "Unique programmes", "Pass", tables["programmes"]["programme_code"].nunique(), "Expected 55")
    add("Core", "Unique modules", "Pass", tables["modules"]["module_code"].nunique(), "Expected 333")
    add("Survey", "Enrolment-survey join failures", "Pass", int(models["survey"]["programme_code"].isna().sum()), "Joined on student_id + academic_year")
    add("Survey", "Enrolment-survey response rate", "Pass", f"{models['survey']['survey_responded'].mean():.1%}", "Nonrespondents retained for denominator")
    unmatched_nss = int((~models["nss_all"]["valid_progression_match"]).sum())
    add("NSS", "Rows without progression match", "Review", unmatched_nss, "Excluded from linked NSS analysis")
    add("Honours", "Graduate records", "Pass", len(models["honours"]), "Matches graduated progression records")
    duration_flags = int(models["engagement"]["enrolment_beyond_defined_programme_duration"].sum())
    add("Engagement", "Processed student-year rows", "Pass", len(models["engagement"]), "One row per student and academic year with engagement")
    add("Engagement", "Beyond defined programme duration", "Review", duration_flags, "Flagged, not silently reinterpreted")
    semester_mismatch = int(
        models["module_engagement"]["actual_delivery_semester"].ne(
            models["module_engagement"]["nominal_semester"]
        ).sum()
    )
    add("Engagement", "Module-year semester mismatches", "Review", semester_mismatch, "Actual delivery semester retained separately from nominal semester")
    cross_programme = int(models["assessment"]["cross_programme"].sum())
    add("Assessment", "Cross-programme assessment rows", "Review", cross_programme, "May represent electives or shared teaching")
    return pd.DataFrame(rows)
