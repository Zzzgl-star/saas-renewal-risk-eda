from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEATURE_COLUMNS = [
    "sessions_28d",
    "usage_change_28d",
    "ticket_count_90d",
    "late_invoice_count_3m",
    "tenure_days",
]
REQUIRED_FEATURES = ["snapshot_id", "customer_id", "snapshot_date", *FEATURE_COLUMNS]
REQUIRED_THEMES = {
    "label_trend",
    "customer_segment",
    "usage_churn",
    "service_or_billing",
    "missingness_or_drift",
}
TABLE_KEYS = {
    "customer_master": ["customer_id", "updated_at"],
    "usage_weekly": ["customer_id", "week_start"],
    "support_tickets": ["ticket_id"],
    "invoices": ["invoice_id"],
    "snapshots_train": ["snapshot_id"],
    "snapshots_test": ["snapshot_id"],
}


def fail(message: str) -> None:
    raise SystemExit(message)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_api_calls(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(" calls", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="coerce")


def parse_amount(series: pd.Series) -> pd.Series:
    text = (
        series.astype(str)
        .str.replace("CNY", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(text, errors="coerce")


def load_raw() -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_csv(DATA / f"{name}.csv")
        for name in TABLE_KEYS
    }


def expected_quality(tables: dict[str, pd.DataFrame]) -> dict[str, int]:
    master_ids = set(tables["customer_master"]["customer_id"])
    duplicate_ids = tables["customer_master"].groupby("customer_id").size().gt(1).sum()
    api_calls = parse_api_calls(tables["usage_weekly"]["api_calls"])
    ticket_time = pd.to_datetime(
        tables["support_tickets"]["created_at"], errors="coerce", format="mixed"
    )
    amounts = parse_amount(tables["invoices"]["amount"])
    discounts = pd.to_numeric(tables["invoices"]["discount_pct"], errors="coerce")
    return {
        "duplicate_customer_ids": int(duplicate_ids),
        "duplicate_usage_keys": int(
            tables["usage_weekly"].duplicated(["customer_id", "week_start"]).sum()
        ),
        "usage_orphan_rows": int(
            (~tables["usage_weekly"]["customer_id"].isin(master_ids)).sum()
        ),
        "ticket_orphan_rows": int(
            (~tables["support_tickets"]["customer_id"].isin(master_ids)).sum()
        ),
        "invalid_api_calls": int((api_calls.isna() | api_calls.lt(0)).sum()),
        "invalid_ticket_timestamps": int(ticket_time.isna().sum()),
        "invalid_invoice_amounts": int(amounts.isna().sum()),
        "invalid_discount_pct": int(
            (discounts.isna() | discounts.lt(0) | discounts.gt(100)).sum()
        ),
    }


def expected_profiles(tables: dict[str, pd.DataFrame]) -> dict[str, dict]:
    profiles = {}
    for name, frame in tables.items():
        missing = frame.isna().mean()
        maximum = float(missing.max())
        candidates = sorted(
            column for column, rate in missing.items() if np.isclose(rate, maximum)
        )
        profiles[name] = {
            "key": TABLE_KEYS[name],
            "top_missing_field": candidates[0],
            "top_missing_rate": maximum,
        }
    return profiles


def validate_quality(report: dict, tables: dict[str, pd.DataFrame]) -> None:
    expected_fingerprint = file_sha256(DATA / "dataset_manifest.json")
    if report.get("dataset_fingerprint") != expected_fingerprint:
        fail("quality_report.json 的 dataset_fingerprint 不正确")
    expected_rows = {name: len(frame) for name, frame in tables.items()}
    if report.get("table_rows") != expected_rows:
        fail("quality_report.json 的 table_rows 与原始数据不一致")
    if report.get("quality_checks") != expected_quality(tables):
        fail("quality_report.json 的 8 个 quality_checks 动态复算失败")
    observed_profiles = report.get("table_profiles")
    if not isinstance(observed_profiles, dict):
        fail("quality_report.json 缺少 table_profiles")
    for name, expected in expected_profiles(tables).items():
        observed = observed_profiles.get(name)
        if not isinstance(observed, dict):
            fail(f"table_profiles 缺少 {name}")
        if observed.get("key") != expected["key"]:
            fail(f"table_profiles.{name}.key 不正确")
        if observed.get("top_missing_field") != expected["top_missing_field"]:
            fail(f"table_profiles.{name}.top_missing_field 不正确")
        rate = observed.get("top_missing_rate")
        if not isinstance(rate, (int, float)) or not np.isclose(
            float(rate), expected["top_missing_rate"], rtol=0, atol=1e-12
        ):
            fail(f"table_profiles.{name}.top_missing_rate 不正确")
    if "extract_status" not in report.get("leakage_columns", []):
        fail("未在 leakage_columns 中识别 extract_status")


def prepare_sources(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    usage = tables["usage_weekly"].copy()
    usage["week_start"] = pd.to_datetime(usage["week_start"], errors="coerce")
    usage["sessions"] = pd.to_numeric(usage["sessions"], errors="coerce").fillna(0)
    usage = usage.drop_duplicates(["customer_id", "week_start"], keep="first")

    tickets = tables["support_tickets"].copy()
    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"], errors="coerce", format="mixed"
    )

    invoices = tables["invoices"].copy()
    invoices["invoice_month"] = pd.to_datetime(invoices["invoice_month"], errors="coerce")

    master = tables["customer_master"].copy()
    master["updated_at"] = pd.to_datetime(master["updated_at"], errors="coerce")
    master["signup_date"] = pd.to_datetime(master["signup_date"], errors="coerce")
    return {"usage": usage, "tickets": tickets, "invoices": invoices, "master": master}


def expected_feature_values(row, sources: dict[str, pd.DataFrame]) -> dict[str, float]:
    snapshot_date = pd.Timestamp(row.snapshot_date)
    customer_id = row.customer_id
    usage = sources["usage"]
    current_sessions = usage.loc[
        usage["customer_id"].eq(customer_id)
        & usage["week_start"].ge(snapshot_date - pd.Timedelta(days=28))
        & usage["week_start"].lt(snapshot_date),
        "sessions",
    ].sum()
    previous_sessions = usage.loc[
        usage["customer_id"].eq(customer_id)
        & usage["week_start"].ge(snapshot_date - pd.Timedelta(days=56))
        & usage["week_start"].lt(snapshot_date - pd.Timedelta(days=28)),
        "sessions",
    ].sum()
    tickets = sources["tickets"]
    ticket_count = tickets.loc[
        tickets["customer_id"].eq(customer_id)
        & tickets["created_at"].ge(snapshot_date - pd.Timedelta(days=90))
        & tickets["created_at"].lt(snapshot_date)
    ].shape[0]
    invoices = sources["invoices"]
    late_count = invoices.loc[
        invoices["customer_id"].eq(customer_id)
        & invoices["invoice_month"].ge(snapshot_date - pd.DateOffset(months=3))
        & invoices["invoice_month"].lt(snapshot_date)
        & invoices["payment_status"].eq("late")
    ].shape[0]
    master = sources["master"]
    visible_master = master.loc[
        master["customer_id"].eq(customer_id)
        & master["updated_at"].lt(snapshot_date)
    ].sort_values("updated_at")
    if visible_master.empty:
        fail(f"生成数据错误：{row.snapshot_id} 没有快照前主数据版本")
    signup_date = visible_master.iloc[-1]["signup_date"]
    return {
        "sessions_28d": float(current_sessions),
        "usage_change_28d": float(
            (current_sessions - previous_sessions) / max(float(previous_sessions), 1.0)
        ),
        "ticket_count_90d": float(ticket_count),
        "late_invoice_count_3m": float(late_count),
        "tenure_days": float(max((snapshot_date - signup_date).days, 0)),
    }


def validate_features(features: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> None:
    missing = [column for column in REQUIRED_FEATURES if column not in features.columns]
    if missing:
        fail(f"snapshot_features.csv 缺少字段: {missing}")
    train = tables["snapshots_train"]
    if len(features) != len(train) or features["snapshot_id"].duplicated().any():
        fail("snapshot_features.csv 必须严格保持一行一个训练 snapshot_id")
    if set(features["snapshot_id"]) != set(train["snapshot_id"]):
        fail("snapshot_features.csv 的 snapshot_id 集合不正确")
    forbidden = {"extract_status", "churn_probability", "future_status", "churn_30d"}
    leaked = forbidden.intersection(features.columns)
    if leaked:
        fail(f"分析宽表包含禁止字段: {sorted(leaked)}")
    numeric = features[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        fail("必做数值特征包含缺失或无穷值")
    if numeric[["sessions_28d", "ticket_count_90d", "late_invoice_count_3m", "tenure_days"]].lt(0).any().any():
        fail("计数或时长特征包含负数")

    seed = int(file_sha256(DATA / "dataset_manifest.json")[:8], 16)
    sampled = train.sample(n=min(32, len(train)), random_state=seed)
    actual = features.set_index("snapshot_id")
    sources = prepare_sources(tables)
    for row in sampled.itertuples(index=False):
        expected = expected_feature_values(row, sources)
        for feature, value in expected.items():
            observed = float(actual.loc[row.snapshot_id, feature])
            if not np.isclose(observed, value, rtol=1e-9, atol=1e-8):
                fail(
                    f"{feature} 时点抽查失败: {row.snapshot_id}, "
                    f"observed={observed}, expected={value}"
                )


def validate_manifest(manifest: dict) -> None:
    input_paths = [*sorted(DATA.glob("*.csv")), DATA / "dataset_manifest.json"]
    required_sha = {path.name: file_sha256(path) for path in input_paths}
    if manifest.get("input_sha256") != required_sha:
        fail("analysis_manifest.json 的 input_sha256 不完整或不正确")

    cleaning_log = manifest.get("cleaning_log")
    if not isinstance(cleaning_log, list) or len(cleaning_log) < 5:
        fail("cleaning_log 至少需要 5 个有影响计数的步骤")
    for item in cleaning_log:
        if not {"step", "affected_rows", "reason"}.issubset(item):
            fail("cleaning_log 条目缺少 step/affected_rows/reason")
        if not isinstance(item["affected_rows"], int) or item["affected_rows"] < 0:
            fail("cleaning_log.affected_rows 必须是非负整数")

    lineage = manifest.get("feature_lineage", {})
    required_lineage = {"source", "window", "aggregation", "point_in_time_boundary"}
    for feature in FEATURE_COLUMNS:
        item = lineage.get(feature)
        if not isinstance(item, dict) or not required_lineage.issubset(item):
            fail(f"feature_lineage.{feature} 字段不完整")

    figures = manifest.get("figure_manifest")
    if not isinstance(figures, list) or len(figures) < 1:
        fail("figure_manifest 至少需要登记 1 张图")
    for item in figures:
        relative = Path(str(item.get("path", "")))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] != "figures":
            fail("figure_manifest.path 必须是 figures/ 下的安全相对路径")
        figure = ROOT / relative
        if figure.suffix.lower() != ".png" or not figure.exists() or figure.stat().st_size < 1000:
            fail(f"图表不存在或内容过小: {relative}")
        if item.get("sha256") != file_sha256(figure):
            fail(f"图表指纹不正确: {relative}")

    evidence = manifest.get("evidence")
    if not isinstance(evidence, list) or len(evidence) < 5:
        fail("analysis_manifest.json 至少需要 5 条 evidence")
    required = {
        "evidence_id", "theme", "question", "cohort", "numerator", "denominator",
        "value", "observation", "caveat", "action",
    }
    ids = []
    themes = set()
    for item in evidence:
        if not required.issubset(item):
            fail("evidence 条目字段不完整")
        numerator = item["numerator"]
        denominator = item["denominator"]
        value = item["value"]
        if not all(isinstance(number, (int, float)) for number in [numerator, denominator, value]):
            fail("evidence 的 numerator/denominator/value 必须是数字")
        if denominator <= 0 or not np.isfinite([numerator, denominator, value]).all():
            fail("evidence 的分子分母和数值必须有限，且分母为正")
        if not np.isclose(float(value), float(numerator) / float(denominator), rtol=1e-8, atol=1e-10):
            fail(f"evidence {item['evidence_id']} 的 value 不等于 numerator/denominator")
        ids.append(str(item["evidence_id"]))
        themes.add(str(item["theme"]))
    if len(ids) != len(set(ids)):
        fail("evidence_id 必须唯一")
    missing_themes = REQUIRED_THEMES - themes
    if missing_themes:
        fail(f"evidence 缺少主题: {sorted(missing_themes)}")

    report = (ROOT / "eda_report.md").read_text(encoding="utf-8")
    if len(report.strip()) < 700:
        fail("eda_report.md 内容过短")
    missing_refs = [evidence_id for evidence_id in ids if evidence_id not in report]
    if missing_refs:
        fail(f"eda_report.md 未引用 evidence_id: {missing_refs}")


def main() -> None:
    required = [
        "quality_report.json",
        "snapshot_features.csv",
        "analysis_manifest.json",
        "eda_report.md",
    ]
    missing = [name for name in required if not (ROOT / name).exists()]
    if missing:
        fail(f"缺少输出文件: {missing}")
    tables = load_raw()
    report = json.loads((ROOT / "quality_report.json").read_text(encoding="utf-8"))
    features = pd.read_csv(ROOT / "snapshot_features.csv")
    manifest = json.loads((ROOT / "analysis_manifest.json").read_text(encoding="utf-8"))
    validate_quality(report, tables)
    validate_features(features, tables)
    validate_manifest(manifest)
    print("outputs validation passed")


if __name__ == "__main__":
    main()