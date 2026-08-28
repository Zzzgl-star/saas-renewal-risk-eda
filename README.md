> 考生请注意：请不要更改此文件。允许使用 AI Coding 工具，但必须由考生定义口径、拆解任务、验证数值和修正错误。仅提交文字描述、没有可运行代码和数据证据，无法满足题目要求。

---

# SaaS 续约风险多表清洗与时点 EDA

## AI Coding 使用边界

允许 AI 辅助定位数据问题、编写聚合函数、生成图表代码和整理报告。考生必须亲自确认：

- 每个特征是否只使用快照前可见的数据；
- 多表连接是否改变样本粒度或制造重复；
- 缺失是否与来源系统或批次相关；
- 证据对象的分子、分母和数值是否一致；
- AI是否建议了全量聚合、全局最新主数据、硬编码结论等错误方案。

禁止硬编码质量统计、图表数值或业务结论。数据生成器更换 `seed` 后，程序仍应正常运行。

## 目录结构说明

```text
.
├── data/
│   ├── customer_master.csv
│   ├── usage_weekly.csv
│   ├── support_tickets.csv
│   ├── invoices.csv
│   ├── snapshots_train.csv
│   ├── snapshots_test.csv
│   ├── sample_submission.csv
│   ├── dataset_manifest.json
│   └── generate_data.py
├── resource/
│   ├── data_dictionary.md
│   ├── quality_report.schema.json
│   ├── analysis_manifest.schema.json
│   └── validate_outputs.py
├── analysis.py
├── requirements.txt
└── README.md
```

## 一、数据说明

`snapshots_train.csv` 是训练快照主表，标签为 `churn_30d`；`snapshots_test.csv` 是未来月份快照，不含标签。其余四张表包含覆盖训练期、测试期及其后的业务记录，不能先按客户全量聚合再连接快照。

默认规模约为 5,000 个客户、2.4 万个训练快照、4,800 个测试快照和 30 万级业务明细。完整字段定义见 `resource/data_dictionary.md`。

### 统一时点口径

- 业务事件必须满足事件时间 `< snapshot_date`；
- 月账单必须满足 `invoice_month < snapshot_date`；
- 客户主数据必须对每个快照选择 `updated_at < snapshot_date` 的最近版本，禁止对所有历史快照使用全局最新版本；
- 使用表中的重复业务键是完全相同的重复记录，去重后保留任一条即可；
- `extract_status` 来自结果发生后的统一抽取日，不得作为特征或 EDA 分组字段。

## 二、任务要求

### 1. 数据质量审计

生成 `quality_report.json`，结构见 `resource/quality_report.schema.json`。以下 8 个计数必须动态计算：

- `duplicate_customer_ids`
- `duplicate_usage_keys`
- `usage_orphan_rows`
- `ticket_orphan_rows`
- `invalid_api_calls`
- `invalid_ticket_timestamps`
- `invalid_invoice_amounts`
- `invalid_discount_pct`

同时输出：

- 六张业务表的原始行数；
- 每张表的主键或复合键；
- 每张表原始读取后缺失率最高的字段和缺失率；若并列，字段名按字典序取第一个；
- 数据包 Manifest 的 SHA-256；
- 必须排除的泄漏字段。

孤儿记录不得静默并入分析宽表。

### 2. 时点正确的分析宽表

生成 `snapshot_features.csv`，粒度必须严格等于训练快照中的唯一 `snapshot_id`，且至少包含：

- `snapshot_id`
- `customer_id`
- `snapshot_date`
- `sessions_28d`：`[snapshot_date-28d, snapshot_date)` 的会话数之和；
- `usage_change_28d`：`(sessions_28d - previous_sessions_28d) / max(previous_sessions_28d, 1)`；
- `ticket_count_90d`：近 90 天有效工单数；
- `late_invoice_count_3m`：近 3 个完整账单月的逾期账单数；
- `tenure_days`：快照日与该快照可见主数据版本中 `signup_date` 的天数差。

所有数值必须有限；计数和时长不得为负。连接主数据后不得扩大快照行数。

验证脚本会根据当前数据指纹抽取快照，复算以上全部 5 个特征。只输出格式正确但时点口径错误，不能通过验证。

### 3. 清洗日志、血缘与证据

生成 `analysis_manifest.json`，结构见 `resource/analysis_manifest.schema.json`，至少包含：

- `data/` 下 7 个 CSV 与 `dataset_manifest.json` 的 SHA-256；
- 至少 5 个清洗步骤，每步记录受影响行数和理由；
- 5 个必做特征的来源表、窗口、聚合方式和时点边界；
- 1 张图的相对路径和 SHA-256；
- 至少 5 条 EDA 证据对象。

每条证据必须包含 `evidence_id`、`theme`、问题、样本口径、分子、分母、数值、观察、局限和建议，并满足 `value = numerator / denominator`。五个 `theme` 必须各覆盖一次：

- `label_trend`
- `customer_segment`
- `usage_churn`
- `service_or_billing`
- `missingness_or_drift`

### 4. EDA 报告

生成 `eda_report.md`，至少引用上述 5 个 `evidence_id`，并做到：

- 比较标签率的月份变化；
- 分析至少一个客户分层并同时报告样本量；
- 分析使用变化与流失的关系；
- 分析工单或账单问题与流失的关系；
- 讨论来源系统/批次缺失或训练末月到测试月漂移中的至少一项；
- 明确说明相关不等于因果或可能存在选择偏差。

报告正文不少于 700 个字符。

### 5. 轻量模型边界

轻量模型仅可作为辅助检查，不是必做项：不要求提交预测，不得用模型分数替代质量审计和 EDA；建模、调参与指标讨论不得超过总工作量的 20%。

## 三、非功能要求

1. **可复现**：从原始数据开始运行一次即可生成全部产物。
2. **输入不变**：不得修改 `data/` 下原始 CSV 和 `dataset_manifest.json`。
3. **规模意识**：不得对业务明细逐快照逐行循环；应优先使用批量连接、分组或窗口方法。
4. **数值稳定**：输出不得包含 `inf`、`-inf` 或必做字段缺失。
5. **可审计**：特征和结论必须能追溯到来源表、时间窗口和代码。

## 四、运行方式

先进入本题根目录，再运行：

```bash
pip install -r requirements.txt
python analysis.py
python resource/validate_outputs.py
```

`resource/validate_outputs.py` 仅作为考生开发阶段自检工具，最终评分将使用平台只读副本，**考生不得修改该文件**。开发过程中即使通过该脚本，也不代表隐藏验收全部通过。

## 五、验证策略

1. 校验数据包指纹、原始行数和表画像。
2. 独立复算 8 个质量计数。
3. 校验宽表粒度、字段和有限数值。
4. 按当前数据指纹抽样复算全部 5 个时点特征。
5. 校验证据主题、分子分母关系、报告引用和图表指纹。
6. 更换数据 `seed` 后复跑，排查硬编码和固定结论。
7. 隐藏验收将抽取至少 2 条证据，按 `theme`/`cohort` 从原始数据复算，确认分子分母真实来自对应样本口径。
