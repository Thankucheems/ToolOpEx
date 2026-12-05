# 跨基准字段级动作普查（2026-11-18）

目的：在冻结专家类目之前，用三套公开数据实测"参数值如何从请求产生"的自然分布。纯规则标注 v1，无模型参与。数据：Salesforce xlam-function-calling-60k 全量（60,000 行 / 168,179 个金标字段）、Team-ACE ToolACE 全量（11,300 行 / 11,154 个调用字段）、本地 BFCL v4 live_simple（712 字段，含 possible_answer 金标）。

## 分布总表（字段数占比）

| 动作（规则 v1） | xlam-60k | ToolACE | BFCL live |
|---|---:|---:|---:|
| verbatim_copy（字符串原样复制） | 40.3% | 65.4% | 28.0% |
| numeric_copy（数值同值复制） | 28.7% | 14.4% | 8.0% |
| **直接复制合计** | **69.0%** | **79.8%** | **36.0%** |
| string_absent（值不在请求文本） | 10.7% | 14.3% | 9.4% |
| numeric_other（数值无来源匹配） | 4.3% | 1.8% | 1.8% |
| type_other（列表/对象） | 6.9% | — | 10.5% |
| partial/case 变体复制 | 5.1% | 3.1% | 1.3% |
| unit_convert（单位/比例换算） | 1.5% | 0.5% | 0.1% |
| computed_pair（双数运算） | 1.1% | 0.5% | 1.1% |
| enum_choice（枚举选取） | ~0 | 0 | 10.1% |
| omit_null（空/缺省） | 0.2% | 0 | 28.4% |

## 未知池人工检视得出的经验类目（核心发现）

string_absent / numeric_other / type_other 池的样本不是噪声，可分解为六类可命名的动作：

1. **言语→API 规范翻译**（string_absent 主体）："sorted by release date in descending"→`release_date_desc`；"French (France)"→`fr-FR`；大小写规范化→`mixed`。
2. **格式重排/序列化**：自然日期"April 10th, 2023"→`2023-04-10`；"2%"→`0.02`；"networks '1' and '8'"→`"1,8"`；"after 2010"→`20110101`。
3. **结构对齐/聚合**（type_other 主体）："3 cartons of milk and 2 loaves"→`items=['milk','bread']` + `quantity=[3,2]` 两条平行列表。
4. **缺省/惯例推断**：无数量提示→`quantity=10`、`page=0`、`part='snippet'`；BFCL 的 omit_null 28% 为极端形态。
5. **世界知识/检索**：城市→经纬度（Cape Town→18）、片名→ID（需前序调用）、UTC+1→3600。
6. **真运算**（罕见）：双数算术 ~1%。

注意：v1 规则低估第 1、2 类（自然语言日期解析、枚举匹配未启用 schema），实际"变换类"总量高于表中 unit_convert+computed_pair 的 2.6%，但按全部池样本估计仍是个位数百分比量级。

## 与历史专化材料的对照

旧 OPERATIONS_TRAIN 以 unit/date/percent 视角为主（770+1068+66 条），对应自然分布中"格式重排/换算"这不足 5% 的板块；占 10–15% 的"言语→API 翻译"与"缺省推断"在旧材料中几乎为零；占 70–80% 的直接复制从未被当作一等动作训练。分布错配定量成立。

## 文献对照（近三年顶会/预印）

- T-Eval（ACL 2024）：把工具使用拆为指令跟随/工具选择/参数生成/响应等**请求级**子任务——粒度停在"参数生成"整体，未下探到字段动作。
- ToolPRM（arXiv 2510.14703）：**调用内步级**定义最接近我们——每步=函数名决策+逐参数决策，过程奖励驱动；其步粒度即"逐字段动作"，但目标是推理时打分，不是训练专家。
- Databricks 函数调用评测分析、Disambiguation-Centric Finetuning（arXiv 2507.03336）、SAP（跨轮参数传播）、SchemaFill（槽位并行解码）一致确认 copy/compute/grounding 三轴为参数层主要失败模式。

即：请求级分解（T-Eval）与步级打分（ToolPRM）之间存在空档——**字段级动作分类学**（本普查的对象）尚无现成定义，我们的实测恰好填补这一层。

## 结论草案（待用户过审后冻结）

按实测质量排序的"金字塔"修正案：基座=解析+绑定+**直接复制**（70–80%，复制应属基座而非专家）；专家按自然质量排序=①言语→API 规范翻译 ②格式重排/序列化与结构对齐 ③缺省/惯例推断 ④知识检索与真运算（合并为稀疏长尾专家）。旧材料主训的 unit/date 换算属于②的子集且被高估一个数量级。

## 工件

- [分布读出与样本](READOUT.json)（含每类 4 条样本）
- 标注器：`runs/BENCH_ACTION_SURVEY_V1/annotate_actions.py`（与运行版一致）
- 原始数据：本机 `~/.codex/tmp/zcode_takeover/bench/`（xlam 96MB ModelScope 镜像、ToolACE 37MB HF、BFCL 本地库内副本）；xlam/ToolACE 待按需上服务器
