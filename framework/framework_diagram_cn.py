"""
生成中文版项目框架流程图（PNG）。
运行: python framework/framework_diagram_cn.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
FONT_PATH = OUT_DIR / "cjk_font.ttf"

# 加载中文字体
font_prop = fm.FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else None
if font_prop:
    plt.rcParams["font.family"] = font_prop.get_name()
    fm.fontManager.addfont(str(FONT_PATH))
    plt.rcParams["font.sans-serif"] = [font_prop.get_name()] + plt.rcParams["font.sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def draw_box(ax, x, y, w, h, label, color, fontsize=8.5, bold=False):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.15",
        linewidth=1.2, edgecolor="#333333", facecolor=color,
    )
    ax.add_patch(rect)
    weight = "bold" if bold else "normal"
    fp = font_prop.copy() if font_prop else None
    if fp:
        fp.set_weight(weight)
        fp.set_size(fontsize)
    ax.text(
        x + w / 2, y + h / 2, label,
        ha="center", va="center", fontsize=fontsize,
        fontweight=weight, color="#1a1a1a",
        fontproperties=fp, wrap=True,
    )


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#555555"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=1.3),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        fp = font_prop.copy() if font_prop else None
        if fp:
            fp.set_size(7)
        ax.text(mx + 0.05, my, label, fontsize=7, color="#666666",
                ha="left", fontproperties=fp)


def txt_kw():
    return {"fontproperties": font_prop} if font_prop else {}


def main():
    fig, ax = plt.subplots(figsize=(17, 13))
    ax.set_xlim(-0.5, 17)
    ax.set_ylim(-0.5, 13)
    ax.axis("off")

    fp_title = font_prop.copy() if font_prop else None
    if fp_title:
        fp_title.set_weight("bold")
        fp_title.set_size(18)

    fp_sub = font_prop.copy() if font_prop else None
    if fp_sub:
        fp_sub.set_size(10)

    # ── 标题 ────────────────────────────────────────────────────────────────
    ax.text(8.25, 12.6, "SaaS 续约风险项目 — 完整框架图",
            ha="center", va="center", fontsize=18, fontweight="bold",
            color="#1a1a1a", fontproperties=fp_title)
    ax.text(8.25, 12.15,
            "多表数据清洗  ·  时点特征工程  ·  证据化 EDA  ·  全流程验证",
            ha="center", va="center", fontsize=10, color="#666666",
            fontproperties=fp_sub)

    # ── 第一层：原始输入 ────────────────────────────────────────────────────
    draw_box(ax, 0.0, 10.5, 16.5, 1.3, "", "#f5f5f5")
    ax.text(0.15, 11.65, "输入层  data/", fontsize=9, fontweight="bold",
            color="#888888", **txt_kw())

    data_files = [
        ("customer_master.csv\n客户主数据\n(5,062 行)", 0.15),
        ("usage_weekly.csv\n使用量周报表\n(240,213 行)", 2.9),
        ("support_tickets.csv\n客服工单表\n(30,198 行)", 5.65),
        ("invoices.csv\n发票账单表\n(60,000 行)", 8.4),
        ("snapshots_train.csv\n训练快照主表\n(24,713 行)", 11.15),
        ("snapshots_test.csv\n测试快照表\n(4,817 行)", 13.9),
    ]
    for label, x in data_files:
        draw_box(ax, x, 10.6, 2.4, 1.05, label, "#dbeafe", fontsize=7.8)

    # ── 第二层：核心处理 ────────────────────────────────────────────────────
    draw_box(ax, 0.0, 8.1, 16.5, 2.1, "", "#fffbeb")
    ax.text(0.15, 10.05, "核心处理层  analysis.py", fontsize=9, fontweight="bold",
            color="#888888", **txt_kw())

    funcs = [
        (
            "audit_quality()\n数据质量审计\n────────────\n· 8 项质量计数\n· 6 张表画像\n· SHA-256 指纹\n· 识别泄漏字段",
            0.15, "#fde68a"
        ),
        (
            "build_snapshot_features()\n时点特征工程\n────────────\n· 去重 / 孤儿行过滤\n· 5 个时点特征\n· 批量 merge，无逐行循环",
            3.85, "#fde68a"
        ),
        (
            "build_audit_metadata()\n清洗日志与血缘\n────────────\n· 7 个清洗步骤\n· 5 个特征血缘\n· source/window/boundary",
            7.8, "#fde68a"
        ),
        (
            "build_evidence()\n证据化 EDA\n────────────\n· 5 个主题 × evidence\n· 数值 = 分子 / 分母\n· 生成中文报告\n· 生成 PNG 图表",
            11.75, "#fde68a"
        ),
    ]
    for label, x, color in funcs:
        draw_box(ax, x, 8.2, 3.6, 1.95, label, color, fontsize=7.8, bold=True)

    # 数据层 → 处理层箭头
    draw_arrow(ax, 1.35, 10.6, 2.0, 10.15)
    draw_arrow(ax, 4.1, 10.6, 5.65, 10.15)
    draw_arrow(ax, 6.85, 10.6, 9.6, 10.15)
    draw_arrow(ax, 9.6, 10.6, 13.55, 10.15)
    draw_arrow(ax, 12.35, 10.6, 5.65, 10.15)
    draw_arrow(ax, 15.1, 10.6, 13.55, 10.15)

    # ── 第三层：时点特征逻辑 ────────────────────────────────────────────────
    draw_box(ax, 0.0, 5.5, 16.5, 2.3, "", "#f0fdf4")
    ax.text(0.15, 7.65,
            "时点特征逻辑（所有特征严格使用 < snapshot_date 的数据）",
            fontsize=9, fontweight="bold", color="#888888", **txt_kw())

    pit_boxes = [
        ("sessions_28d\n────────────\n[snap-28d, snap)\nsum(sessions)\n使用量周报表", 0.15, "#bbf7d0"),
        ("usage_change_28d\n────────────\n(cur − prev) /\nmax(prev, 1)\n当前28d vs 前28d", 3.1, "#bbf7d0"),
        ("ticket_count_90d\n────────────\n[snap-90d, snap)\ncount(ticket_id)\n客服工单表", 6.05, "#bbf7d0"),
        ("late_invoice_count_3m\n────────────\n[snap-3mo, snap)\ncount(status=late)\n发票账单表", 9.0, "#bbf7d0"),
        ("tenure_days\n────────────\n(snap − signup)\ndays\n主数据 updated_at\n< snap 最近版本", 12.0, "#bbf7d0"),
    ]
    for label, x, color in pit_boxes:
        draw_box(ax, x, 5.6, 2.75, 2.0, label, color, fontsize=7.5)

    draw_arrow(ax, 5.65, 8.2, 5.65, 7.6, "计算")

    # ── 第四层：输出产物 ────────────────────────────────────────────────────
    draw_box(ax, 0.0, 2.9, 16.5, 2.3, "", "#fdf2f8")
    ax.text(0.15, 5.05, "输出产物", fontsize=9, fontweight="bold", color="#888888",
            **txt_kw())

    outputs = [
        (
            "quality_report.json\n────────────\n· dataset_fingerprint\n· table_rows / table_profiles\n· 8 个 quality_checks\n· leakage_columns",
            0.15, "#fbcfe8"
        ),
        (
            "snapshot_features.csv\n────────────\n· 24,713 行\n· 5 个数值特征\n· 无 NaN / inf / 负数\n· 无泄漏字段",
            3.45, "#fbcfe8"
        ),
        (
            "analysis_manifest.json\n────────────\n· input_sha256（8 文件）\n· cleaning_log（7 步骤）\n· feature_lineage\n· figure_manifest\n· evidence（5 条）",
            6.8, "#fbcfe8"
        ),
        (
            "eda_report.md（中文）\n────────────\n· 引用 5 个 evidence_id\n· 月度流失率趋势\n· 分层分析 + 样本量\n· 相关 ≠ 因果声明",
            10.15, "#fbcfe8"
        ),
        (
            "figures/\n────────────\neda_churn_overview.png\n· 月度趋势折线图\n· 分层流失率柱状图",
            13.55, "#fbcfe8"
        ),
    ]
    for label, x, color in outputs:
        draw_box(ax, x, 3.0, 2.9, 2.0, label, color, fontsize=7.3)

    # 处理层 → 产物层箭头
    draw_arrow(ax, 2.0, 8.2, 1.6, 5.2)
    draw_arrow(ax, 5.65, 8.2, 4.9, 5.2)
    draw_arrow(ax, 9.6, 8.2, 8.25, 5.2)
    draw_arrow(ax, 13.55, 8.2, 11.6, 5.2, "生成")
    draw_arrow(ax, 13.55, 8.2, 15.0, 5.2)

    # ── 第五层：验证体系 ────────────────────────────────────────────────────
    draw_box(ax, 0.0, 0.5, 16.5, 2.1, "", "#eff6ff")
    ax.text(0.15, 2.45, "验证体系", fontsize=9, fontweight="bold", color="#888888",
            **txt_kw())

    val_boxes = [
        (
            "validate_outputs.py\n────────────\n· SHA-256 指纹校验\n· 8 项质量计数复算\n· 表画像比对\n· 泄漏字段检查",
            0.15, "#bfdbfe"
        ),
        (
            "特征时点抽查\n────────────\n· 按指纹抽 32 条快照\n· 独立复算 5 个特征\n· rtol=1e-9 容差\n· 有限 / 非负检查",
            3.45, "#bfdbfe"
        ),
        (
            "Manifest 校验\n────────────\n· input_sha256（8 文件）\n· cleaning_log ≥ 5 步\n· lineage 完整性\n· 图表 SHA-256 匹配",
            6.8, "#bfdbfe"
        ),
        (
            "证据一致性\n────────────\n· 5 个主题全覆盖\n· value = num / den\n· 报告引用全部 ID\n· 报告 ≥ 700 字符",
            10.15, "#bfdbfe"
        ),
        (
            "平台隐藏验收\n────────────\n· 换 seed 复跑\n· 全量特征复算\n· 随机 2 条证据溯源\n· 排查硬编码",
            13.5, "#bfdbfe"
        ),
    ]
    for label, x, color in val_boxes:
        draw_box(ax, x, 0.6, 2.9, 1.85, label, color, fontsize=7.3)

    # 产物层 → 验证层箭头
    draw_arrow(ax, 1.6, 3.0, 1.6, 2.45)
    draw_arrow(ax, 4.9, 3.0, 4.9, 2.45)
    draw_arrow(ax, 8.25, 3.0, 8.25, 2.45)
    draw_arrow(ax, 11.6, 3.0, 11.6, 2.45)
    draw_arrow(ax, 15.0, 3.0, 14.95, 2.45)

    # ── 图例 ─────────────────────────────────────────────────────────────────
    legend_items = [
        ("#dbeafe", "原始输入 CSV"),
        ("#fde68a", "核心处理函数"),
        ("#bbf7d0", "时点特征逻辑"),
        ("#fbcfe8", "输出产物文件"),
        ("#bfdbfe", "验证环节"),
    ]
    for i, (color, label) in enumerate(legend_items):
        x = 0.3 + i * 3.3
        y = 0.05
        rect = mpatches.FancyBboxPatch(
            (x, y), 0.4, 0.35,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=0.8, edgecolor="#333", facecolor=color,
        )
        ax.add_patch(rect)
        ax.text(x + 0.55, y + 0.17, label, fontsize=8, va="center",
                color="#333", **txt_kw())

    fig.tight_layout()
    out_path = OUT_DIR / "framework_diagram_cn.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"已保存：{out_path}（{out_path.stat().st_size / 1024:.1f} KB）")


if __name__ == "__main__":
    main()
