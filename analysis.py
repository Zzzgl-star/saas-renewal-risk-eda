from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REQUIRED_INPUTS = [
    *sorted(DATA_DIR.glob("*.csv")),
    DATA_DIR / "dataset_manifest.json",
]

TABLE_KEYS = {
    "customer_master": ["customer_id", "updated_at"],
    "usage_weekly": ["customer_id", "week_start"],
    "support_tickets": ["ticket_id"],
    "invoices": ["invoice_id"],
    "snapshots_train": ["snapshot_id"],
    "snapshots_test": ["snapshot_id"],
}


def load_tables() -> dict[str, pd.DataFrame]:
    names = [
        "customer_master",
        "usage_weekly",
        "support_tickets",
        "invoices",
        "snapshots_train",
        "snapshots_test",
    ]
    return {name: pd.read_csv(DATA_DIR / f"{name}.csv") for name in names}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers for parsing messy fields (must match validate_outputs.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_api_calls(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(" calls", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="coerce")


def _parse_amount(series: pd.Series) -> pd.Series:
    text = (
        series.astype(str)
        .str.replace("CNY", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(text, errors="coerce")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data quality audit
# ─────────────────────────────────────────────────────────────────────────────

def audit_quality(tables: dict[str, pd.DataFrame]) -> dict:
    """Return the structure defined by quality_report.schema.json."""

    # --- dataset fingerprint (SHA-256 of dataset_manifest.json) ---
    dataset_fingerprint = file_sha256(DATA_DIR / "dataset_manifest.json")

    # --- raw row counts ---
    table_rows = {name: int(len(df)) for name, df in tables.items()}

    # --- master ID set (used for orphan checks) ---
    master_ids = set(tables["customer_master"]["customer_id"])

    # --- 8 quality counts (dynamic, no hard-coding) ---
    # 1. duplicate_customer_ids: customers with > 1 row in customer_master
    dup_cust = (
        tables["customer_master"]
        .groupby("customer_id")
        .size()
        .gt(1)
        .sum()
    )

    # 2. duplicate_usage_keys: duplicate (customer_id, week_start) in usage
    dup_usage = int(
        tables["usage_weekly"]
        .duplicated(["customer_id", "week_start"])
        .sum()
    )

    # 3. usage_orphan_rows: usage rows whose customer_id is absent from master
    usage_orphan = int(
        (~tables["usage_weekly"]["customer_id"].isin(master_ids)).sum()
    )

    # 4. ticket_orphan_rows: ticket rows whose customer_id is absent from master
    ticket_orphan = int(
        (~tables["support_tickets"]["customer_id"].isin(master_ids)).sum()
    )

    # 5. invalid_api_calls: api_calls that cannot be parsed to a valid >= 0 number
    api_calls_num = _parse_api_calls(tables["usage_weekly"]["api_calls"])
    invalid_api = int((api_calls_num.isna() | api_calls_num.lt(0)).sum())

    # 6. invalid_ticket_timestamps: created_at that cannot be parsed as datetime
    ticket_ts = pd.to_datetime(
        tables["support_tickets"]["created_at"], errors="coerce", format="mixed"
    )
    invalid_ticket_ts = int(ticket_ts.isna().sum())

    # 7. invalid_invoice_amounts: amount that cannot be parsed to a valid number
    amounts_num = _parse_amount(tables["invoices"]["amount"])
    invalid_amounts = int(amounts_num.isna().sum())

    # 8. invalid_discount_pct: discount_pct that is NaN / < 0 / > 100
    discounts_num = pd.to_numeric(tables["invoices"]["discount_pct"], errors="coerce")
    invalid_disc = int(
        (discounts_num.isna() | discounts_num.lt(0) | discounts_num.gt(100)).sum()
    )

    quality_checks = {
        "duplicate_customer_ids": int(dup_cust),
        "duplicate_usage_keys": dup_usage,
        "usage_orphan_rows": usage_orphan,
        "ticket_orphan_rows": ticket_orphan,
        "invalid_api_calls": invalid_api,
        "invalid_ticket_timestamps": invalid_ticket_ts,
        "invalid_invoice_amounts": invalid_amounts,
        "invalid_discount_pct": invalid_disc,
    }

    # --- table profiles: key + top missing field ---
    table_profiles = {}
    for name, df in tables.items():
        missing = df.isna().mean()
        max_rate = float(missing.max())
        # tie-break: lexicographic sort, take first
        candidates = sorted(
            col for col, rate in missing.items() if np.isclose(rate, max_rate)
        )
        table_profiles[name] = {
            "key": TABLE_KEYS[name],
            "top_missing_field": candidates[0],
            "top_missing_rate": max_rate,
        }

    # --- leakage columns ---
    # extract_status appears in snapshots_train / snapshots_test; it is generated
    # on a unified extraction date AFTER the outcome window, so it leaks.
    leakage_columns = ["extract_status"]

    return {
        "dataset_fingerprint": dataset_fingerprint,
        "table_rows": table_rows,
        "table_profiles": table_profiles,
        "quality_checks": quality_checks,
        "leakage_columns": leakage_columns,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Point-in-time-correct feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def build_snapshot_features(
    tables: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict]:
    """
    Build one row per training snapshot.

    Returns
    -------
    features : pd.DataFrame
        Columns: snapshot_id, customer_id, snapshot_date,
                 sessions_28d, usage_change_28d, ticket_count_90d,
                 late_invoice_count_3m, tenure_days
    stats : dict
        Counts of cleaning actions (used by build_audit_metadata).
    """

    # ------------------------------------------------------------------
    # Prepare / clean source tables
    # ------------------------------------------------------------------

    # --- usage_weekly ---
    usage = tables["usage_weekly"].copy()
    usage["week_start"] = pd.to_datetime(usage["week_start"], errors="coerce")
    usage["sessions"] = pd.to_numeric(usage["sessions"], errors="coerce").fillna(0)
    n_usage_dupes = int(
        usage.duplicated(["customer_id", "week_start"]).sum()
    )
    usage = usage.drop_duplicates(["customer_id", "week_start"], keep="first")

    api_calls_num = _parse_api_calls(usage["api_calls"])
    n_invalid_api = int((api_calls_num.isna() | api_calls_num.lt(0)).sum())
    # keep rows with valid api_calls for downstream use
    usage_clean = usage[~(api_calls_num.isna() | api_calls_num.lt(0))].copy()

    master_ids = set(tables["customer_master"]["customer_id"])
    usage_orphan_mask = ~usage_clean["customer_id"].isin(master_ids)
    n_usage_orphan = int(usage_orphan_mask.sum())
    usage_clean = usage_clean[~usage_orphan_mask].copy()

    # --- support_tickets ---
    tickets = tables["support_tickets"].copy()
    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"], errors="coerce", format="mixed"
    )
    ticket_orphan_mask = ~tickets["customer_id"].isin(master_ids)
    n_ticket_orphan = int(ticket_orphan_mask.sum())
    tickets_clean = tickets[~ticket_orphan_mask].copy()

    ticket_ts_valid = tickets_clean["created_at"].notna()
    n_invalid_ticket_ts = int((~ticket_ts_valid).sum())
    tickets_clean = tickets_clean[ticket_ts_valid].copy()

    # --- invoices ---
    invoices = tables["invoices"].copy()
    invoices["invoice_month"] = pd.to_datetime(
        invoices["invoice_month"], errors="coerce"
    )
    invoices["amount_num"] = _parse_amount(invoices["amount"])
    invoices["discount_num"] = pd.to_numeric(
        invoices["discount_pct"], errors="coerce"
    )
    n_invalid_amounts = int(invoices["amount_num"].isna().sum())
    invoices_valid_amount = invoices[invoices["amount_num"].notna()].copy()

    n_invalid_disc = int(
        (
            invoices_valid_amount["discount_num"].isna()
            | invoices_valid_amount["discount_num"].lt(0)
            | invoices_valid_amount["discount_num"].gt(100)
        ).sum()
    )
    invoices_clean = invoices_valid_amount[
        ~(
            invoices_valid_amount["discount_num"].isna()
            | invoices_valid_amount["discount_num"].lt(0)
            | invoices_valid_amount["discount_num"].gt(100)
        )
    ].copy()

    # --- customer_master (for tenure, point-in-time) ---
    master = tables["customer_master"].copy()
    master["updated_at"] = pd.to_datetime(master["updated_at"], errors="coerce")
    master["signup_date"] = pd.to_datetime(master["signup_date"], errors="coerce")

    # ------------------------------------------------------------------
    # Snapshot frame: all training (snapshot_month, customer_id) pairs
    # ------------------------------------------------------------------
    train = tables["snapshots_train"].copy()
    train["snapshot_date"] = pd.to_datetime(train["snapshot_date"])
    snapshot_months = sorted(train["snapshot_date"].unique())

    snaps = train[["snapshot_id", "customer_id", "snapshot_date"]].copy()
    snaps["snapshot_month"] = snaps["snapshot_date"]

    # ------------------------------------------------------------------
    # sessions_28d  –  sum of sessions in [snapshot_date - 28d, snapshot_date)
    # ------------------------------------------------------------------
    cur_windows = pd.DataFrame({
        "snapshot_month": snapshot_months,
        "start": [d - pd.Timedelta(days=28) for d in snapshot_months],
        "end": list(snapshot_months),
    })
    usage_cur = usage_clean[
        (usage_clean["week_start"] >= cur_windows["start"].min())
        & (usage_clean["week_start"] < cur_windows["end"].max())
    ]
    cur_sessions = (
        usage_cur.merge(cur_windows[["snapshot_month", "start", "end"]], how="cross")
        .query("week_start >= start and week_start < end")
        .groupby(["snapshot_month", "customer_id"])["sessions"]
        .sum()
        .reset_index(name="sessions_28d")
    )

    feats = snaps.merge(cur_sessions, on=["snapshot_month", "customer_id"], how="left")
    feats["sessions_28d"] = feats["sessions_28d"].fillna(0).astype(float)

    # ------------------------------------------------------------------
    # usage_change_28d  –  (sessions_28d - previous_sessions_28d) /
    #                       max(previous_sessions_28d, 1)
    # ------------------------------------------------------------------
    prev_windows = pd.DataFrame({
        "snapshot_month": snapshot_months,
        "start": [d - pd.Timedelta(days=56) for d in snapshot_months],
        "end": [d - pd.Timedelta(days=28) for d in snapshot_months],
    })
    usage_prev = usage_clean[
        (usage_clean["week_start"] >= prev_windows["start"].min())
        & (usage_clean["week_start"] < prev_windows["end"].max())
    ]
    prev_sessions = (
        usage_prev.merge(prev_windows[["snapshot_month", "start", "end"]], how="cross")
        .query("week_start >= start and week_start < end")
        .groupby(["snapshot_month", "customer_id"])["sessions"]
        .sum()
        .reset_index(name="prev_sessions_28d")
    )

    feats = feats.merge(
        prev_sessions, on=["snapshot_month", "customer_id"], how="left"
    )
    feats["prev_sessions_28d"] = feats["prev_sessions_28d"].fillna(0).astype(float)
    feats["usage_change_28d"] = (
        (feats["sessions_28d"] - feats["prev_sessions_28d"])
        / feats["prev_sessions_28d"].clip(lower=1.0)
    )

    # ------------------------------------------------------------------
    # ticket_count_90d  –  count of tickets with
    #   created_at in [snapshot_date - 90d, snapshot_date)
    # ------------------------------------------------------------------
    tk_windows = pd.DataFrame({
        "snapshot_month": snapshot_months,
        "start": [d - pd.Timedelta(days=90) for d in snapshot_months],
        "end": list(snapshot_months),
    })
    tickets_in = tickets_clean[
        (tickets_clean["created_at"] >= tk_windows["start"].min())
        & (tickets_clean["created_at"] < tk_windows["end"].max())
    ]
    tk_counts = (
        tickets_in.merge(tk_windows[["snapshot_month", "start", "end"]], how="cross")
        .query("created_at >= start and created_at < end")
        .groupby(["snapshot_month", "customer_id"])
        .size()
        .reset_index(name="ticket_count_90d")
    )

    feats = feats.merge(
        tk_counts, on=["snapshot_month", "customer_id"], how="left"
    )
    feats["ticket_count_90d"] = feats["ticket_count_90d"].fillna(0).astype(float)

    # ------------------------------------------------------------------
    # late_invoice_count_3m  –  count of late invoices with
    #   invoice_month in [snapshot_date - 3 months, snapshot_date)
    # ------------------------------------------------------------------
    inv_windows = pd.DataFrame({
        "snapshot_month": snapshot_months,
        "start": [d - pd.DateOffset(months=3) for d in snapshot_months],
        "end": list(snapshot_months),
    })
    inv_late = invoices_clean[invoices_clean["payment_status"] == "late"]
    inv_late_in = inv_late[
        (inv_late["invoice_month"] >= inv_windows["start"].min())
        & (inv_late["invoice_month"] < inv_windows["end"].max())
    ]
    late_counts = (
        inv_late_in.merge(
            inv_windows[["snapshot_month", "start", "end"]], how="cross"
        )
        .query("invoice_month >= start and invoice_month < end")
        .groupby(["snapshot_month", "customer_id"])
        .size()
        .reset_index(name="late_invoice_count_3m")
    )

    feats = feats.merge(
        late_counts, on=["snapshot_month", "customer_id"], how="left"
    )
    feats["late_invoice_count_3m"] = (
        feats["late_invoice_count_3m"].fillna(0).astype(float)
    )

    # ------------------------------------------------------------------
    # tenure_days  –  (snapshot_date - signup_date).days
    #   using the latest master version with updated_at < snapshot_date
    # ------------------------------------------------------------------
    master_valid = master.dropna(subset=["updated_at", "signup_date"])

    # Approach: merge on customer_id, filter updated_at < snapshot_date,
    # then pick the latest updated_at per snapshot.
    snaps_with_idx = snaps.reset_index(drop=True).copy()
    snaps_with_idx["_idx"] = snaps_with_idx.index

    merged_tenure = snaps_with_idx.merge(
        master_valid[["customer_id", "updated_at", "signup_date"]],
        on="customer_id",
        how="left",
    )
    # Strict point-in-time: only master versions updated BEFORE the snapshot
    merged_tenure = merged_tenure[
        merged_tenure["updated_at"] < merged_tenure["snapshot_date"]
    ]
    # Keep the latest visible master version per snapshot (row)
    best_master = (
        merged_tenure.sort_values("updated_at")
        .drop_duplicates("_idx", keep="last")
        .set_index("_idx")
        .reindex(snaps_with_idx["_idx"])
        .reset_index(drop=True)
    )
    feats["tenure_days"] = (
        (feats["snapshot_date"].values - best_master["signup_date"].values)
        .astype("timedelta64[D]")
        .astype(float)
    )
    feats["tenure_days"] = feats["tenure_days"].clip(lower=0)

    # ------------------------------------------------------------------
    # Select output columns
    # ------------------------------------------------------------------
    features = feats[[
        "snapshot_id", "customer_id", "snapshot_date",
        "sessions_28d", "usage_change_28d", "ticket_count_90d",
        "late_invoice_count_3m", "tenure_days",
    ]].copy()

    stats = {
        "n_usage_dupes": n_usage_dupes,
        "n_usage_orphan": n_usage_orphan,
        "n_ticket_orphan": n_ticket_orphan,
        "n_invalid_api": n_invalid_api,
        "n_invalid_ticket_ts": n_invalid_ticket_ts,
        "n_invalid_amounts": n_invalid_amounts,
        "n_invalid_disc": n_invalid_disc,
    }
    return features, stats


# ─────────────────────────────────────────────────────────────────────────────
# 3. Cleaning log + feature lineage
# ─────────────────────────────────────────────────────────────────────────────

def build_audit_metadata(
    tables: dict[str, pd.DataFrame],
    features: pd.DataFrame,
    stats: dict,
) -> tuple[list[dict], dict[str, dict]]:

    cleaning_log = [
        {
            "step": "deduplicate_usage_weekly",
            "affected_rows": stats["n_usage_dupes"],
            "reason": (
                "Remove duplicate (customer_id, week_start) rows in usage_weekly; "
                "duplicates are fully identical records, keep one."
            ),
        },
        {
            "step": "remove_usage_orphans",
            "affected_rows": stats["n_usage_orphan"],
            "reason": (
                "Remove usage rows whose customer_id is not present in customer_master; "
                "these are orphan records that cannot be reliably attributed."
            ),
        },
        {
            "step": "remove_ticket_orphans",
            "affected_rows": stats["n_ticket_orphan"],
            "reason": (
                "Remove ticket rows whose customer_id is not in customer_master; "
                "orphan tickets cannot be linked to a known customer."
            ),
        },
        {
            "step": "filter_invalid_api_calls",
            "affected_rows": stats["n_invalid_api"],
            "reason": (
                "Exclude usage rows where api_calls is unparseable or negative "
                "(-999, 'unknown', suffixed strings); these are known bad values."
            ),
        },
        {
            "step": "filter_invalid_ticket_timestamps",
            "affected_rows": stats["n_invalid_ticket_ts"],
            "reason": (
                "Exclude ticket rows whose created_at cannot be parsed as datetime; "
                "they have mixed or corrupt formats."
            ),
        },
        {
            "step": "filter_invalid_invoice_amounts",
            "affected_rows": stats["n_invalid_amounts"],
            "reason": (
                "Exclude invoice rows whose amount cannot be parsed as numeric "
                "(contains '?', malformed 'CNY' prefix, etc.)."
            ),
        },
        {
            "step": "filter_invalid_discount_pct",
            "affected_rows": stats["n_invalid_disc"],
            "reason": (
                "Exclude invoice rows where discount_pct is NaN, negative, or > 100; "
                "-999 is a sentinel placeholder that is not a valid discount."
            ),
        },
    ]

    feature_lineage = {
        "sessions_28d": {
            "source": "usage_weekly",
            "window": "[snapshot_date - 28d, snapshot_date)",
            "aggregation": "sum(sessions) per (customer_id, snapshot)",
            "point_in_time_boundary": "week_start < snapshot_date (strict)",
        },
        "usage_change_28d": {
            "source": "usage_weekly (derived from sessions_28d and previous_sessions_28d)",
            "window": (
                "current = [snapshot_date-28d, snapshot_date); "
                "previous = [snapshot_date-56d, snapshot_date-28d)"
            ),
            "aggregation": "(sessions_28d - previous_sessions_28d) / max(previous_sessions_28d, 1)",
            "point_in_time_boundary": "week_start < snapshot_date (strict for both windows)",
        },
        "ticket_count_90d": {
            "source": "support_tickets",
            "window": "[snapshot_date - 90d, snapshot_date)",
            "aggregation": "count of ticket rows per (customer_id, snapshot)",
            "point_in_time_boundary": "created_at < snapshot_date (strict)",
        },
        "late_invoice_count_3m": {
            "source": "invoices",
            "window": "[snapshot_date - 3 months, snapshot_date) of invoice_month",
            "aggregation": "count of rows where payment_status == 'late' per (customer_id, snapshot)",
            "point_in_time_boundary": "invoice_month < snapshot_date (strict)",
        },
        "tenure_days": {
            "source": "customer_master",
            "window": "point-in-time: latest master version visible at snapshot",
            "aggregation": "(snapshot_date - signup_date).days",
            "point_in_time_boundary": "updated_at < snapshot_date (strict, no exact match)",
        },
    }

    return cleaning_log, feature_lineage


# ─────────────────────────────────────────────────────────────────────────────
# 4. EDA evidence + report + figure
# ─────────────────────────────────────────────────────────────────────────────

def build_evidence(
    tables: dict[str, pd.DataFrame],
    features: pd.DataFrame,
) -> tuple[list[dict], str]:

    train = tables["snapshots_train"].copy()
    train["snapshot_date"] = pd.to_datetime(train["snapshot_date"])
    feat = features.copy()
    feat["snapshot_date"] = pd.to_datetime(feat["snapshot_date"])
    feat = feat.merge(
        train[["snapshot_id", "churn_30d"]], on="snapshot_id", how="left"
    )

    # also need segment from customer_master (latest version per customer)
    master = tables["customer_master"].copy()
    master["updated_at"] = pd.to_datetime(master["updated_at"], errors="coerce")
    latest_master = (
        master.sort_values("updated_at")
        .drop_duplicates("customer_id", keep="last")
    )
    feat = feat.merge(
        latest_master[["customer_id", "segment"]], on="customer_id", how="left"
    )

    # usage_weekly source_batch info (for missingness_or_drift)
    usage_raw = tables["usage_weekly"].copy()

    figure_dir = ROOT / "figures"
    figure_dir.mkdir(exist_ok=True)

    evidence = []

    # ── evidence 1: label_trend ──────────────────────────────────────────────
    n_total = len(feat)
    n_churned = int(feat["churn_30d"].sum())
    overall_churn = n_churned / n_total

    monthly_churn = (
        feat.groupby("snapshot_date")["churn_30d"]
        .agg(["mean", "count"])
        .reset_index()
    )
    monthly_churn.columns = ["snapshot_date", "churn_rate", "n_snapshots"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        monthly_churn["snapshot_date"].dt.strftime("%Y-%m"),
        monthly_churn["churn_rate"],
        marker="o", linewidth=1.5,
    )
    axes[0].set_xlabel("Snapshot Month")
    axes[0].set_ylabel("Churn Rate (churn_30d)")
    axes[0].set_title("Monthly Churn Rate (Training Snapshots)")
    axes[0].tick_params(axis="x", rotation=45)

    peak_month = monthly_churn.loc[monthly_churn["churn_rate"].idxmax()]
    for i, row in monthly_churn.iterrows():
        axes[0].annotate(
            f"{row['churn_rate']:.3f}",
            (row["snapshot_date"].strftime("%Y-%m"), row["churn_rate"]),
            textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7,
        )

    evidence.append({
        "evidence_id": "E01_label_trend",
        "theme": "label_trend",
        "question": "What is the overall 30-day churn rate across all training snapshots?",
        "cohort": "All training snapshots",
        "numerator": float(n_churned),
        "denominator": float(n_total),
        "value": float(overall_churn),
        "observation": (
            f"整体流失率为 {overall_churn:.4f}，"
            f"共 {n_churned} 例流失（总计 {n_total} 个快照）。"
            f"月度流失率区间为 "
            f"{monthly_churn['churn_rate'].min():.4f} 至 "
            f"{monthly_churn['churn_rate'].max():.4f}。"
        ),
        "caveat": (
            "流失率可能因季节性、客户结构变化或客群分布差异而波动；部分月份样本量较小，统计噪声较大。"
        ),
        "action": (
            "持续监控月度流失趋势，对显著偏离均值的月份进行根因分析；"
            "可按客户属性分层，识别高风险子群。"
        ),
    })

    # ── evidence 2: customer_segment ─────────────────────────────────────────
    seg_churn = (
        feat.groupby("segment")["churn_30d"]
        .agg(["mean", "count"])
        .reset_index()
    )
    seg_churn.columns = ["segment", "churn_rate", "n_snapshots"]
    worst_seg = seg_churn.loc[seg_churn["churn_rate"].idxmax()]

    axes[1].bar(seg_churn["segment"], seg_churn["churn_rate"], color="coral")
    axes[1].set_xlabel("Customer Segment")
    axes[1].set_ylabel("Churn Rate")
    axes[1].set_title("Churn Rate by Segment")
    for _, row in seg_churn.iterrows():
        axes[1].text(
            row["segment"], row["churn_rate"] + 0.005,
            f"n={int(row['n_snapshots'])}",
            ha="center", va="bottom", fontsize=8,
        )

    plt.tight_layout()
    fig_path = figure_dir / "eda_churn_overview.png"
    fig.savefig(fig_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    evidence.append({
        "evidence_id": "E02_customer_segment",
        "theme": "customer_segment",
        "question": "哪个客户分层的流失率最高？",
        "cohort": f"分层 = {worst_seg['segment']}",
        "numerator": float(worst_seg["churn_rate"] * worst_seg["n_snapshots"]),
        "denominator": float(worst_seg["n_snapshots"]),
        "value": float(worst_seg["churn_rate"]),
        "observation": (
            f"{worst_seg['segment']} 分层流失率最高，为 "
            f"{worst_seg['churn_rate']:.4f}（样本量 n={int(worst_seg['n_snapshots'])}）。"
            f"各分层流失率："
            + "；".join(
                f"{r['segment']}={r['churn_rate']:.4f}（n={int(r['n_snapshots'])}）"
                for _, r in seg_churn.iterrows()
            )
        ),
        "caveat": (
            "各分层样本量不均等，小分层统计方差较大；"
            "分层标签可能随客户升降级而时变，存在测量误差风险。"
        ),
        "action": (
            f"重点调查 {worst_seg['segment']} 客户流失率偏高的原因；"
            "针对该分层设计差异化留存策略。"
        ),
    })

    # ── evidence 3: usage_churn ──────────────────────────────────────────────
    avg_sess_churn = float(
        feat.loc[feat["churn_30d"] == 1, "sessions_28d"].mean()
    )
    avg_sess_stay = float(
        feat.loc[feat["churn_30d"] == 0, "sessions_28d"].mean()
    )
    n_churned_usage = int((feat["churn_30d"] == 1).sum())
    sum_sess_churn = float(feat.loc[feat["churn_30d"] == 1, "sessions_28d"].sum())

    evidence.append({
        "evidence_id": "E03_usage_churn",
        "theme": "usage_churn",
        "question": "流失客户在快照前 28 天的会话数是否明显更低？",
        "cohort": "流失客户（churn_30d == 1）",
        "numerator": sum_sess_churn,
        "denominator": float(n_churned_usage),
        "value": avg_sess_churn,
        "observation": (
            f"流失客户的平均 sessions_28d 为 {avg_sess_churn:.2f}（n={n_churned_usage}），"
            f"未流失客户为 {avg_sess_stay:.2f}（n={int((feat['churn_30d'] == 0).sum())}），"
            f"两者差值（流失 − 未流失）为 {avg_sess_churn - avg_sess_stay:.2f}。"
        ),
        "caveat": (
            "相关不等于因果：使用量下降可能是更深层脱离的信号，而非直接原因；"
            "季节性、产品变更等混杂因素可能同时影响使用量和流失决策。"
        ),
        "action": (
            "建立使用量下降的早期预警机制，在客户到达流失决策点之前主动介入。"
        ),
    })

    # ── evidence 4: service_or_billing ───────────────────────────────────────
    n_total_inv = len(feat)
    n_late_inv = int((feat["late_invoice_count_3m"] > 0).sum())
    late_inv_rate = n_late_inv / n_total_inv

    churn_with_late = float(
        feat.loc[feat["late_invoice_count_3m"] > 0, "churn_30d"].mean()
    )
    churn_no_late = float(
        feat.loc[feat["late_invoice_count_3m"] == 0, "churn_30d"].mean()
    )

    evidence.append({
        "evidence_id": "E04_service_or_billing",
        "theme": "service_or_billing",
        "question": "过去 3 个账单月有逾期记录的客户，流失率是否更高？",
        "cohort": "全部训练快照",
        "numerator": float(n_late_inv),
        "denominator": float(n_total_inv),
        "value": float(late_inv_rate),
        "observation": (
            f"在 {n_total_inv} 个快照中，有 {n_late_inv} 个（占比 {late_inv_rate:.4f}）"
            f"在近 3 个完整账单月内存在至少一次逾期发票。"
            f"有逾期记录的客户流失率为 {churn_with_late:.4f}（n={n_late_inv}），"
            f"无逾期记录的客户流失率为 {churn_no_late:.4f}"
            f"（n={int((feat['late_invoice_count_3m'] == 0).sum())}）。"
        ),
        "caveat": (
            "逾期付款可能与财务压力相关，而非直接导致流失；"
            "因果方向也可能相反：不满意的客户更可能延迟付款。"
        ),
        "action": (
            "将账单健康度作为早期预警信号，在客户出现逾期苗头时主动触达。"
        ),
    })

    # ── evidence 5: missingness_or_drift ─────────────────────────────────────
    batch_counts = usage_raw["source_batch"].value_counts()
    n_total_usage = len(usage_raw)
    # Find the legacy batch: first batch whose name contains "legacy", else largest
    legacy_candidates = [b for b in batch_counts.index if "legacy" in str(b).lower()]
    legacy_batch = legacy_candidates[0] if legacy_candidates else batch_counts.idxmax()
    n_legacy = int(batch_counts.get(legacy_batch, 0))
    legacy_pct = n_legacy / n_total_usage

    # missing sessions by batch
    usage_raw_parsed = usage_raw.copy()
    usage_raw_parsed["sessions_num"] = pd.to_numeric(
        usage_raw_parsed["sessions"], errors="coerce"
    )
    missing_by_batch = (
        usage_raw_parsed.groupby("source_batch")["sessions_num"]
        .apply(lambda s: s.isna().mean())
        .reset_index(name="missing_rate")
    )
    legacy_miss = float(
        missing_by_batch.loc[
            missing_by_batch["source_batch"] == legacy_batch, "missing_rate"
        ].iloc[0]
    ) if legacy_batch in missing_by_batch["source_batch"].values else 0.0

    evidence.append({
        "evidence_id": "E05_missingness_or_drift",
        "theme": "missingness_or_drift",
        "question": (
            "使用记录中来自旧版回填批次的比例是多少？不同来源批次之间缺失率是否存在差异？"
        ),
        "cohort": f"来源批次 = {legacy_batch} 的使用记录",
        "numerator": float(n_legacy),
        "denominator": float(n_total_usage),
        "value": float(legacy_pct),
        "observation": (
            f"{legacy_batch} 批次占全部使用记录的 {legacy_pct:.4f}，"
            f"共 {n_legacy} 行（总计 {n_total_usage} 行）。"
            f"{legacy_batch} 批次的 sessions 缺失率为 {legacy_miss:.4f}。"
            f"各批次 sessions 缺失率如下：\n"
            + "\n".join(
                f"  - {r['source_batch']}：{r['missing_rate']:.4f}"
                for _, r in missing_by_batch.iterrows()
            )
        ),
        "caveat": (
            "训练期与测试期之间，各来源批次的比例可能发生变化，引发特征分布漂移；"
            "旧版批次在覆盖范围和精度上可能系统性地不同于流式批次。"
        ),
        "action": (
            "持续跟踪各批次占比的时序变化；考虑按批次分别插补或建模，以缓解训练集与测试集之间的漂移。"
        ),
    })

    # ── EDA markdown report (Chinese) ───────────────────────────────────────
    report = f"""# SaaS 续约风险 EDA 分析报告

## 概述

本报告对 SaaS 续约风险数据集进行探索性数据分析（EDA）。所有特征和统计量均严格基于**时点口径**计算：仅使用**严格早于** `snapshot_date` 发生的事件。泄漏字段 `extract_status`（来自结果发生后的统一抽取日）已从所有分析中排除。本次分析覆盖 {n_total} 个训练快照，涉及 {int(feat['customer_id'].nunique())} 个独立客户。

## 1. 标签率月度变化趋势 — `{evidence[0]['evidence_id']}`

全部 {n_total} 个训练快照的整体 30 日流失率为 **{overall_churn:.4f}**（共 {n_churned} 例流失）。

按月细分如下：

| 月份 | 流失率 | 快照数 |
|------|--------|--------|
"""
    for _, row in monthly_churn.iterrows():
        report += (
            f"| {row['snapshot_date'].strftime('%Y-%m')} | "
            f"{row['churn_rate']:.4f} | {int(row['n_snapshots'])} |\n"
        )

    peak_m = monthly_churn.loc[monthly_churn["churn_rate"].idxmax()]
    low_m = monthly_churn.loc[monthly_churn["churn_rate"].idxmin()]
    report += f"""
流失率最高的月份为 **{peak_m['snapshot_date'].strftime('%Y-%m')}**（{peak_m['churn_rate']:.4f}），
最低为 **{low_m['snapshot_date'].strftime('%Y-%m')}**（{low_m['churn_rate']:.4f}）。
月度波动可能反映季节性规律、客户结构变化或外部因素影响。趋势图保存于 `figures/eda_churn_overview.png`。

## 2. 客户分层分析 — `{evidence[1]['evidence_id']}`

"""
    for _, row in seg_churn.iterrows():
        report += (
            f"- **{row['segment']}**：流失率 = {row['churn_rate']:.4f}，"
            f"样本量 n = {int(row['n_snapshots'])}\n"
        )

    report += f"""
**{worst_seg['segment']}** 分层的流失率最高，达 {worst_seg['churn_rate']:.4f}，
样本量为 {int(worst_seg['n_snapshots'])} 个快照。
各分层样本量不均等，小分层的统计噪声更大。此外，分层标签可能随客户升降级而时变，构成本质上的时变协变量。

## 3. 使用量变化与流失的关系 — `{evidence[2]['evidence_id']}`

流失客户在快照前 28 天的平均 `sessions_28d`（{avg_sess_churn:.2f}）明显低于未流失客户（{avg_sess_stay:.2f}），
差值为 {avg_sess_churn - avg_sess_stay:.2f} 个会话。这表明产品使用量下降与更高的流失概率相关联。

**但需注意，此处观察到的是相关性，而非因果关系。** 使用量下降可能是更深层脱离的信号，而非导致续约决策的直接原因。
未测量的混杂因素（产品变更、竞品动作、季节性规律等）可能同时驱动使用量下降和流失决策。

## 4. 工单 / 账单问题与流失的关系 — `{evidence[3]['evidence_id']}`

{evidence[3]['observation']}

逾期账单与更高的流失率相关联，但因果方向不明确。逾期付款可能是财务压力或不满意的表征，而后者同样驱动流失；
反之，不满意的客户可能缺乏按时付款的动力。无论哪种解释，账单健康度都是有价值的早期预警信号。

## 5. 缺失性与漂移 — `{evidence[4]['evidence_id']}`

{evidence[4]['observation']}

`source_batch` 字段显示，{legacy_batch} 批次占用了大量使用记录。
若训练期与测试期之间旧批次与新流式数据的比例发生变化，由使用量派生的特征可能出现**分布漂移**。
不同批次的缺失机制也可能不同，给插补带来额外困难。

## 局限性说明

- **相关不等于因果**：所有观察到的关联均可能被未测量变量（产品变更、竞争态势、宏观环境）所混杂。
- **选择偏差**：分析仅覆盖出现在快照表中的客户，在首次快照前就已流失的客户被排除在外。
- **测量误差**：旧批次数据和早期工单记录的缺失率更高、格式解析问题更多，可能导致估计偏差。
- **时间漂移**：训练期截至 2026-01-01，测试期始于 2026-02-01，两个时段之间客户行为、批次结构或产品功能可能发生漂移。

## 行动建议

1. 将 **{worst_seg['segment']}** 客户列为留存运营的优先对象。
2. 针对 28 天窗口内使用量下降的客户设置早期预警。
3. 将账单健康度（逾期发票）作为独立风险信号持续监控。
4. 跟踪训练集/测试集之间 `source_batch` 的构成变化，识别特征漂移。
5. 提升旧批次数据流水线的质量，降低系统性缺失。
"""

    return evidence, report


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    tables = load_tables()

    # 1. Quality audit
    quality_report = audit_quality(tables)

    # 2. Feature engineering (also returns cleaning stats)
    features, stats = build_snapshot_features(tables)

    # 3. Audit metadata (cleaning log + feature lineage)
    cleaning_log, feature_lineage = build_audit_metadata(tables, features, stats)

    # 4. EDA evidence + report + figure
    evidence, report = build_evidence(tables, features)

    # Figure manifest (computed AFTER figures are saved inside build_evidence)
    figure_dir = ROOT / "figures"
    figure_manifest = [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": file_sha256(path),
        }
        for path in sorted(figure_dir.glob("*.png"))
    ] if figure_dir.exists() else []

    # Analysis manifest
    manifest = {
        "input_sha256": {path.name: file_sha256(path) for path in REQUIRED_INPUTS},
        "cleaning_log": cleaning_log,
        "feature_lineage": feature_lineage,
        "figure_manifest": figure_manifest,
        "evidence": evidence,
    }

    # Write outputs
    features.to_csv(ROOT / "snapshot_features.csv", index=False)
    (ROOT / "quality_report.json").write_text(
        json.dumps(quality_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (ROOT / "analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (ROOT / "eda_report.md").write_text(report, encoding="utf-8")

    print("All outputs written successfully.")
    print(f"  quality_report.json     : {quality_report['dataset_fingerprint'][:16]}...")
    print(f"  snapshot_features.csv   : {len(features)} rows")
    print(f"  analysis_manifest.json  : {len(cleaning_log)} cleaning steps, "
          f"{len(evidence)} evidence items")
    print(f"  eda_report.md           : {len(report)} chars")
    print(f"  figures                 : {len(figure_manifest)} file(s)")


if __name__ == "__main__":
    main()
