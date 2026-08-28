# SaaS 续约风险项目 — 流程说明

## 一、项目总体目标

针对 SaaS 客户续约风险，对多源异构业务数据进行**数据质量审计**、**时点正确的特征工程**和**证据化 EDA**，生成可机器复核、可 seed 复现的完整产物。

```
原始数据（6张CSV）
        ↓
数据质量审计（8项计数 + 表画像 + SHA-256）  →  quality_report.json
        ↓
时点特征工程（5个特征，严格 < snapshot_date）  →  snapshot_features.csv
        ↓
清洗日志 + 特征血缘 + 证据化 EDA  →  analysis_manifest.json
        ↓
图表 + 中文 EDA 报告  →  figures/ + eda_report.md
        ↓
验证脚本自检（+ 平台隐藏验收）
```

---

## 二、各文件职责

| 文件 | 职责 |
|------|------|
| `analysis.py` | 主程序，包含全部业务逻辑，一次运行生成所有产物 |
| `requirements.txt` | Python 依赖：pandas / numpy / matplotlib / seaborn / scikit-learn |
| `data/*.csv` | 原始输入数据，**不可修改** |
| `data/dataset_manifest.json` | 数据包指纹（SHA-256），用于溯源和复现 |
| `resource/data_dictionary.md` | 数据字典，定义字段含义和时点规则 |
| `resource/quality_report.schema.json` | quality_report.json 的结构约束 |
| `resource/analysis_manifest.schema.json` | analysis_manifest.json 的结构约束 |
| `resource/validate_outputs.py` | 自检脚本，**不可修改** |

---

## 三、核心逻辑拆解

### 3.1 数据质量审计 — `audit_quality()`

**输入**：6张原始 CSV

**动态计算 8 个质量计数**：

| 计数项 | 逻辑 |
|--------|------|
| `duplicate_customer_ids` | customer_master 中 customer_id 出现次数 > 1 的去重计数 |
| `duplicate_usage_keys` | usage_weekly 中 (customer_id, week_start) 重复的行数 |
| `usage_orphan_rows` | usage_weekly 中 customer_id 不在 customer_master 中的行数 |
| `ticket_orphan_rows` | support_tickets 中 customer_id 不在 customer_master 中的行数 |
| `invalid_api_calls` | api_calls 无法解析为非负数（含 -999 / unknown / 带单位字符串） |
| `invalid_ticket_timestamps` | created_at 无法解析为 datetime 的行数 |
| `invalid_invoice_amounts` | amount 含 CNY 前缀、千分位、`?` 等无法解析为数值 |
| `invalid_discount_pct` | discount_pct 为 NaN / < 0 / > 100（含 -999 占位值） |

**表画像**：每张表的主键、缺失率最高字段（字典序并列取首个）和缺失率。

**泄漏字段**：`extract_status`（来自统一抽取日，含结果发生后的信息，禁止作为特征或 EDA 分组依据）。

---

### 3.2 时点特征工程 — `build_snapshot_features()`

**核心约束**：所有特征只能使用严格早于 `snapshot_date` 的数据，禁止全量聚合后再连接快照。

**5 个必做特征**：

| 特征 | 来源表 | 窗口 | 聚合方式 |
|------|--------|------|----------|
| `sessions_28d` | usage_weekly | `[snap-28d, snap)` | `sum(sessions)` |
| `usage_change_28d` | usage_weekly（派生）| 当前 28d vs 前 28d | `(cur-prev)/max(prev,1)` |
| `ticket_count_90d` | support_tickets | `[snap-90d, snap)` | `count(ticket_id)` |
| `late_invoice_count_3m` | invoices | `[snap-3mo, snap)` | `count where status=late` |
| `tenure_days` | customer_master | `updated_at < snap` 最近版本 | `(snap - signup_date).days` |

**工程策略**（避免逐快照循环）：
- 按 `snapshot_month` 分组，对每个月份批量构建时间窗口
- 使用 cross-merge + filter 的方式在窗口内筛选数据
- 主数据版本通过 merge + filter + groupby.last 获取每个快照可见的最新版
- 复杂度 O(快照月数 × 数据量)，而非 O(快照数 × 数据量)

---

### 3.3 清洗日志与特征血缘 — `build_audit_metadata()`

**清洗日志**（7 步，记录每步影响的行数）：

1. 去重 usage_weekly 的完全重复行
2. 移除 usage_weekly 的孤儿客户行
3. 移除 support_tickets 的孤儿客户行
4. 过滤无效 api_calls 行
5. 过滤无效 ticket created_at 行
6. 过滤无效 invoice amount 行
7. 过滤无效 discount_pct 行

**特征血缘**：每个必做特征记录 source（来源表）、window（时间窗口）、aggregation（聚合方式）、point_in_time_boundary（时点边界）。

---

### 3.4 证据化 EDA — `build_evidence()`

**5 个 evidence 对象**，覆盖 5 个必须主题：

| evidence_id | theme | 核心问题 | 分子 | 分母 |
|-------------|-------|----------|------|------|
| E01 | `label_trend` | 整体流失率 | 流失快照数 | 总快照数 |
| E02 | `customer_segment` | 最高流失分层 | 该分层流失数 | 该分层总数 |
| E03 | `usage_churn` | 流失者使用量 | 流失者会话总和 | 流失者数量 |
| E04 | `service_or_billing` | 逾期与流失 | 有逾期快照数 | 总快照数 |
| E05 | `missingness_or_drift` | 旧批次占比 | 旧批次行数 | 总使用行数 |

**约束**：每条 `value = numerator / denominator`，且全部由数据动态计算，无硬编码。

**EDA 报告**（中文，`eda_report.md`）：
- 引用全部 5 个 evidence_id
- 含月度流失率表格
- 含至少一个分层分析（报告样本量）
- 讨论相关 ≠ 因果、选择偏差

**图表**：`figures/eda_churn_overview.png`，含月度趋势和分层对比两幅子图。

---

## 四、验证体系

```bash
python analysis.py
python resource/validate_outputs.py
```

### 自检脚本（validate_outputs.py）检查内容

| 检查项 | 内容 |
|--------|------|
| 数据指纹 | `dataset_fingerprint` = SHA-256(dataset_manifest.json) |
| 原始行数 | 6 张表行数完全匹配 |
| 8 个质量计数 | 独立复算并比对 |
| 表画像 | key / top_missing_field / top_missing_rate |
| 宽表粒度 | 行数 = 训练快照数，snapshot_id 无重复，集合一致 |
| 特征抽查 | 按数据指纹随机抽最多 32 条，独立复算 5 个特征（rtol=1e-9） |
| 禁止字段 | 宽表不含 extract_status / churn_30d / churn_probability / future_status |
| 数值合法性 | 无 NaN / inf，计数不为负 |
| evidence 完整性 | 5 个主题覆盖，value = num/den，report 引用全部 ID，≥ 700 字符 |
| 图表指纹 | figures/ 中 PNG 存在且 SHA-256 与 manifest 一致 |

### 平台隐藏验收

- 换 seed 重新生成数据后，`analysis.py` 仍能正常运行
- 全量复算 5 个特征（不止 32 条抽查）
- 随机抽取 2 条 evidence，从原始数据按 theme/cohort 复算分子分母
- 检查是否存在硬编码结论或固定数值

---

## 五、关键设计原则

| 原则 | 具体做法 |
|------|---------|
| **时点严格** | 所有特征只使用 `< snapshot_date` 的数据；主数据按快照取 `updated_at < snap` 最近版本 |
| **禁止全量聚合** | 不先按客户聚合全部数据再连接快照，而是对每个快照月份构建时间窗口 |
| **无逐快照循环** | 使用批量 merge + groupby，复杂度 O(快照月数 × 数据量) |
| **无硬编码** | 所有数字均动态计算；legacy 批次通过名称匹配自动识别 |
| **数值稳定** | 所有特征保证有限、非 NaN、计数非负 |
| **可审计** | 每个特征可追溯到 source 表、窗口、聚合方式和边界条件 |
| **泄漏隔离** | `extract_status` 不作为特征或 EDA 分组字段 |
| **可复现** | 从原始数据运行一次即可生成全部产物；换 seed 仍可正常运行 |

---

## 六、目录结构

```
.
├── data/                          ← 原始输入，不可修改
│   ├── customer_master.csv
│   ├── usage_weekly.csv
│   ├── support_tickets.csv
│   ├── invoices.csv
│   ├── snapshots_train.csv        ← 含标签 churn_30d
│   ├── snapshots_test.csv         ← 无标签
│   ├── sample_submission.csv
│   ├── dataset_manifest.json      ← 数据包指纹
│   └── generate_data.py           ← 数据生成器（换 seed 可重跑）
│
├── resource/                      ← 参考资料，不可修改
│   ├── data_dictionary.md
│   ├── quality_report.schema.json
│   ├── analysis_manifest.schema.json
│   └── validate_outputs.py        ← 自检脚本
│
├── analysis.py                    ← 主程序（实现全部逻辑）
├── requirements.txt               ← Python 依赖
├── README.md                      ← 题目说明
│
├── quality_report.json            ← 产物 1：数据质量审计报告
├── snapshot_features.csv          ← 产物 2：时点特征宽表
├── analysis_manifest.json         ← 产物 3：清洗日志 + 血缘 + 证据
├── eda_report.md                  ← 产物 4：中文 EDA 报告
│
├── figures/                       ← 产物 5：图表
│   └── eda_churn_overview.png
│
└── framework/                     ← 框架说明（本文件夹）
    ├── README.md                  ← 本文件
    ├── framework_diagram_cn.py    ← 中文框架图生成脚本
    ├── framework_diagram_cn.png   ← 中文框架图
    ├── framework_diagram.py       ← 英文版框架图生成脚本
    ├── framework_diagram.png      ← 英文版框架图
    └── cjk_font.ttf               ← 中文字体（渲染用）
```

---

## 七、运行方式

```bash
cd /work/project
/root/pydata/bin/pip install -r requirements.txt
/root/pydata/bin/python analysis.py
/root/pydata/bin/python resource/validate_outputs.py
```
