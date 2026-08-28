"""
生成项目框架流程图（PNG）。
运行: python framework/framework_diagram.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def draw_box(ax, x, y, w, h, label, color, fontsize=8.5, bold=False):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.15",
        linewidth=1.2, edgecolor="#333333", facecolor=color,
    )
    ax.add_patch(rect)
    weight = "bold" if bold else "normal"
    ax.text(
        x + w / 2, y + h / 2, label,
        ha="center", va="center", fontsize=fontsize,
        fontweight=weight, color="#1a1a1a",
        wrap=True,
    )


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#555555"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=1.3),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + 0.05, my, label, fontsize=7, color="#666666", ha="left")


def main():
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.set_xlim(-0.5, 16.5)
    ax.set_ylim(-0.5, 12.5)
    ax.axis("off")

    # ── Title ──────────────────────────────────────────────────────────────
    ax.text(
        8, 12.1, "SaaS Renewal Risk — Project Framework",
        ha="center", va="center", fontsize=18, fontweight="bold", color="#1a1a1a",
    )
    ax.text(
        8, 11.65, "Multi-table Cleaning  /  Point-in-Time Feature Engineering  /  Evidence-based EDA",
        ha="center", va="center", fontsize=10, color="#666666", style="italic",
    )

    # ── Layer 1: Raw Data (input) ─────────────────────────────────────────
    draw_box(ax, 0.0, 10.2, 15.5, 1.1, "", "#f5f5f5")
    ax.text(0.15, 11.15, "INPUT  data/", fontsize=9, fontweight="bold", color="#888888")

    data_files = [
        ("customer_master.csv\n(5 062 rows)", 0.2),
        ("usage_weekly.csv\n(240 k rows)", 2.8),
        ("support_tickets.csv\n(30 k rows)", 5.4),
        ("invoices.csv\n(60 k rows)", 8.0),
        ("snapshots_train.csv\n(24 713 rows)", 10.6),
        ("snapshots_test.csv\n(4 817 rows)", 13.2),
    ]
    for label, x in data_files:
        draw_box(ax, x, 10.3, 2.2, 0.85, label, "#dbeafe", fontsize=7.5)

    # ── Layer 2: analysis.py main functions ───────────────────────────────
    draw_box(ax, 0.0, 8.1, 15.5, 1.8, "", "#fffbeb")
    ax.text(0.15, 9.75, "analysis.py", fontsize=9, fontweight="bold", color="#888888")

    funcs = [
        ("audit_quality()\n8 quality counts\ntable profiles\nSHA-256 fingerprint", 0.3, "#fde68a"),
        ("build_snapshot_features()\ndeduplicate / orphan removal\n5 point-in-time features\n(batch merge, no loop)", 3.9, "#fde68a"),
        ("build_audit_metadata()\ncleaning log (7 steps)\nfeature lineage\n5 source/window/boundary", 7.7, "#fde68a"),
        ("build_evidence()\n5 themes × (num/den/val)\nEDA figure (PNG)\neda_report.md (CN)", 11.5, "#fde68a"),
    ]
    for label, x, color in funcs:
        draw_box(ax, x, 8.2, 3.4, 1.55, label, color, fontsize=7.8, bold=True)

    # arrows from data to functions
    for x_data, y_data in [(1.3, 10.3), (3.9, 10.3), (6.5, 10.3), (9.1, 10.3)]:
        draw_arrow(ax, x_data, 10.3, 2.0, 9.75)
    draw_arrow(ax, 11.7, 10.3, 5.6, 9.75)
    draw_arrow(ax, 14.3, 10.3, 13.2, 9.75)

    # ── Layer 3: Point-in-time logic (detail) ─────────────────────────────
    draw_box(ax, 0.0, 5.6, 15.5, 2.2, "", "#f0fdf4")
    ax.text(0.15, 7.65, "POINT-IN-TIME FEATURE LOGIC", fontsize=9, fontweight="bold", color="#888888")

    pit_boxes = [
        ("sessions_28d\n[ snap-28d , snap )\nsum(sessions)", 0.2, "#bbf7d0"),
        ("usage_change_28d\n(cur - prev) / max(prev,1)\n56-day window", 2.9, "#bbf7d0"),
        ("ticket_count_90d\n[ snap-90d , snap )\ncount tickets", 5.6, "#bbf7d0"),
        ("late_invoice_count_3m\n[ snap-3mo , snap )\ncount late invoices", 8.3, "#bbf7d0"),
        ("tenure_days\n(snap - signup).days\nlatest master where\nupdated_at < snap", 11.1, "#bbf7d0"),
    ]
    for label, x, color in pit_boxes:
        draw_box(ax, x, 5.75, 2.5, 1.85, label, color, fontsize=7.5)

    # arrow from build_snapshot_features to PIT detail
    draw_arrow(ax, 5.6, 8.2, 5.6, 7.6, "computes")

    # ── Layer 4: Output files ──────────────────────────────────────────────
    draw_box(ax, 0.0, 3.2, 15.5, 2.1, "", "#fdf2f8")
    ax.text(0.15, 5.15, "OUTPUTS", fontsize=9, fontweight="bold", color="#888888")

    outputs = [
        ("quality_report.json\n─────────────\n- dataset_fingerprint\n- table_rows / table_profiles\n- 8 quality_checks\n- leakage_columns",
         0.2, "#fbcfe8"),
        ("snapshot_features.csv\n─────────────\n- 24 713 rows\n- 5 numeric features\n- no NaN / inf / negatives\n- no leaked columns",
         3.5, "#fbcfe8"),
        ("analysis_manifest.json\n─────────────\n- input_sha256 (8 files)\n- cleaning_log (7 steps)\n- feature_lineage\n- figure_manifest\n- evidence (5 items)",
         6.8, "#fbcfe8"),
        ("eda_report.md\n─────────────\n- 5 evidence refs\n- monthly trend\n- segment analysis\n- usage / billing / drift\n- limitations & actions",
         10.2, "#fbcfe8"),
        ("figures/\n─────────────\neda_churn_overview.png\n- monthly trend\n- segment bar chart",
         13.6, "#fbcfe8"),
    ]
    for label, x, color in outputs:
        draw_box(ax, x, 3.35, 2.9, 1.85, label, color, fontsize=7.3)

    # arrows from functions to outputs
    draw_arrow(ax, 2.0, 8.2, 1.7, 5.2)
    draw_arrow(ax, 5.6, 8.2, 5.0, 5.2)
    draw_arrow(ax, 9.4, 8.2, 8.3, 5.2)
    draw_arrow(ax, 13.2, 8.2, 11.7, 5.2, "generates")
    draw_arrow(ax, 13.2, 8.2, 15.1, 5.2)

    # ── Layer 5: Validation ────────────────────────────────────────────────
    draw_box(ax, 0.0, 0.8, 15.5, 2.1, "", "#eff6ff")
    ax.text(0.15, 2.75, "VALIDATION", fontsize=9, fontweight="bold", color="#888888")

    val_boxes = [
        ("validate_outputs.py\n─────────────\n- SHA-256 fingerprint\n- 8 quality counts\n- table profiles\n- leakage check",
         0.2, "#bfdbfe"),
        ("Feature spot-check\n─────────────\n- sample 32 snapshots\n- recompute all 5 features\n- rtol=1e-9 tolerance\n- finite & non-negative",
         3.5, "#bfdbfe"),
        ("Manifest check\n─────────────\n- input_sha256 (8 files)\n- cleaning_log ≥ 5 steps\n- lineage completeness\n- figure SHA-256",
         6.8, "#bfdbfe"),
        ("Evidence check\n─────────────\n- 5 themes covered\n- value = num / den\n- report refs all IDs\n- report ≥ 700 chars",
         10.2, "#bfdbfe"),
        ("Hidden acceptance\n─────────────\n- new seed re-run\n- full feature recompute\n- 2 evidence re-derive\n- no hardcoding",
         13.5, "#bfdbfe"),
    ]
    for label, x, color in val_boxes:
        draw_box(ax, x, 0.95, 2.9, 1.8, label, color, fontsize=7.3)

    # arrows from outputs to validation
    draw_arrow(ax, 1.7, 3.35, 1.7, 2.75)
    draw_arrow(ax, 5.0, 3.35, 5.0, 2.75)
    draw_arrow(ax, 8.3, 3.35, 8.3, 2.75)
    draw_arrow(ax, 11.7, 3.35, 11.7, 2.75)
    draw_arrow(ax, 15.1, 3.35, 15.0, 2.75)

    # ── Legend ──────────────────────────────────────────────────────────────
    legend_items = [
        ("#dbeafe", "Input CSV"),
        ("#fde68a", "Core function"),
        ("#bbf7d0", "Point-in-time feature"),
        ("#fbcfe8", "Output file"),
        ("#bfdbfe", "Validation step"),
    ]
    for i, (color, label) in enumerate(legend_items):
        x = 0.3 + i * 3.2
        y = 0.2
        rect = mpatches.FancyBboxPatch(
            (x, y), 0.35, 0.35,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=0.8, edgecolor="#333", facecolor=color,
        )
        ax.add_patch(rect)
        ax.text(x + 0.5, y + 0.17, label, fontsize=8, va="center", color="#333")

    fig.tight_layout()
    out_path = OUT_DIR / "framework_diagram.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}  ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
