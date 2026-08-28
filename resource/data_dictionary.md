# 数据字典

## 时间口径

- `snapshot_date` 为观察截止时点。
- 行为、工单的时间必须严格早于 `snapshot_date`。
- 客户主数据按快照选择 `updated_at < snapshot_date` 的最近版本，禁止全局取最新。
- 月账单以 `invoice_month < snapshot_date` 为可见条件。
- `churn_30d` 为快照后 30 天结果，只能作为训练标签。
- `extract_status` 在统一抽取日生成，含结果发生后的信息，禁止作为特征或 EDA 分组依据。

## `customer_master.csv`

| 字段 | 说明 |
|---|---|
| `customer_id` | 客户标识；可能存在多版本 |
| `segment` | SMB、Mid-Market、Enterprise |
| `region` | East、North、South、West |
| `signup_date` | 注册日期 |
| `plan_tier` | 套餐；未来月份可能出现新类别 |
| `acquisition_channel` | 获客渠道 |
| `employee_count` | 企业员工数 |
| `auto_renew` | 是否自动续费；旧版本可能使用其他编码 |
| `updated_at` | 主数据版本生效时间；对每个快照取严格早于快照的最近版本 |

## `usage_weekly.csv`

| 字段 | 说明 |
|---|---|
| `customer_id` | 客户标识；可能有孤儿值 |
| `week_start` | 周起始日 |
| `active_users` | 周活跃用户数 |
| `sessions` | 会话数 |
| `api_calls` | API 调用量；含 `-999`、`unknown`、带单位字符串 |
| `error_rate` | 错误率 |
| `cancel_page_views` | 取消页面访问次数；只能使用快照前值 |
| `source_batch` | 数据批次，可能与缺失机制相关 |

业务键为 `(customer_id, week_start)`；重复键对应完全相同的重复记录，去重后保留任一条。

## `support_tickets.csv`

| 字段 | 说明 |
|---|---|
| `ticket_id` | 工单标识 |
| `customer_id` | 客户标识；可能有孤儿值 |
| `created_at` | 创建时间；含多种格式和非法值 |
| `category` | 工单类型 |
| `priority` | 优先级 |
| `resolution_hours` | 解决时长；旧系统缺失较多 |
| `csat_score` | 满意度 1-5；缺失机制与来源系统相关 |
| `source_system` | `legacy_crm` 或 `service_cloud` |

## `invoices.csv`

| 字段 | 说明 |
|---|---|
| `invoice_id` | 账单标识 |
| `customer_id` | 客户标识 |
| `invoice_month` | 账单月份 |
| `amount` | 金额；含千分位、`CNY` 前缀和 `?` |
| `payment_status` | `paid` 或 `late` |
| `paid_at` | 支付日期，逾期账单可能为空 |
| `discount_pct` | 折扣比例；`-999` 为非法占位值 |

## `snapshots_train.csv` / `snapshots_test.csv`

| 字段 | 说明 |
|---|---|
| `snapshot_id` | 快照唯一标识 |
| `customer_id` | 客户标识；同一客户跨月重复出现 |
| `snapshot_date` | 观察截止日期 |
| `extract_status` | 统一抽取日状态，结果泄漏字段，禁止使用 |
| `churn_30d` | 快照后 30 天是否流失，仅训练集包含 |
