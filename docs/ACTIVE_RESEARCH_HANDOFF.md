# 操作专家研究接管入口（2026-12-10 更新）

**当前节点**：Round 8 的 P0（代码审计）、P1（专家功能矩阵）、P2（计划约束解码）全部完成。**等待用户三项决策**（见下"待决策"），其间无 GPU 任务在跑。

## 状态速览

- **研究主线**：小模型智能体未见工具调用泛化 × 操作专家假设。
- **已确立的机制结论**（均有多次独立确认）：
  1. 推理时虚拟前缀曾是死代码——七轮历史分数皆为"专家不在场"形态（P0）。
  2. 路由器在未见家族上退化：infer/transform 三类召回 0、真 6 类 Macro-F1 0.29–0.31（P0/P1）。
  3. "残差嵌入值专家 + 全局前缀"形态对值质量无贡献：shuffle≈F、G_k≈0、完美计划下两臂逐类相等（P1/P2）。
  4. 包含决策是最大单项头寸（完美计划 O 格 90.2% vs 现状 84.8–86.8%），但现有存在性头**无任何可用过滤阈值**（全阈值负收益），且"缺失"类错误约一半实为值知识不足（P2）。
  5. 残余值错误中约 2.1pp 是标注惯例伪错误（大小写/布尔/数值格式），另含不可推断引用；Top-20 家族占残余 49%（P2）。
  6. 评分器缺陷：P1 与语义评分比较口径不一致 → DEV 18 道不可赢题（0.43%），不改变相对结论（P2 审计）。
- **研究方针（用户指示）**：不设终审；负结果只针对实现形态，不否决假设初衷。

## 待用户决策（阻塞项）

- **D1 评分口径**：下一轮是否采用"P1 一致化"（修不可赢题）；惯例等价（大小写/布尔/数值格式）是否入主口径或仅作附注。
- **D2 评估面板清洗**：是否构建"惯例在 schema 中声明、金标可由请求+schema 推得"的干净面板——否则专家假说检验功效不足。
- **D3 I1 字段局部条件前缀重训**（~8 GPU·h）：建议排在 D1/D2 之后。

## 恢复工作入口

1. **读本目录**：`docs/P2_PLAN_DECODE_ZH.md`（最新，含全格总表与残余错误解剖）→ `docs/P1_EXPERT_MATRIX_ZH.md` → `docs/P0_CODE_AUDIT_ZH.md` → `docs/RESEARCH_HISTORY_ZH.md`（第十三至二十一节为 Round 8 脉络）。
2. **外部反馈归档**：`EXTERNAL_SURVEY2_FEEDBACK_ZH.md`、`EXTERNAL_SURVEY3_FEEDBACK_ZH.md`（三轮反馈的 Round 8 六批方针在其 §11）；我方发出的三轮咨询材料 `PHASE3_RESEARCH_PROBLEM_ZH.md`。
3. **代码**：`repo/operation_pyramid/`（训练/评测本体，9 文件）；诊断脚本在 `output/temp_scripts/`：`oracle_eval.py`（五格+矩阵）、`plan_decode.py`（计划约束解码，含自检）、`multiseed_full_judgment.py`、`p2_local_analysis.py`、`p2_plan_analysis.py`、`presence_quality.py`、`expert_matrix_analysis.py`。
4. **数据**：`data/OP13_MULTI_SEED/`（8 run 的 FINAL/SELECTED/E/F/MATRIX/PLAN 产物与各分析 JSON）。
5. **服务器脚本约定**：从项目根运行（包目录内直接运行会遮蔽 stdlib `queue`）；`/opt/anaconda3/bin/python3`；驱动脚本注意 `${spec#*:}`（`##*:` 会吞掉 `M:`/`E:` 前缀）；argv 用 argparse（勿用 `"--cell F" in sys.argv`）。
6. **服务器**：`<SERVER_USER>@<SERVER_HOST>:13690`，GPU 0/1 为本线约定用卡；挂任务前复查空闲显存（我方评测峰值 15–20GB）；用户其他研究线（ToolCapsule/SchemaDiff）的进程不可触碰。

## 协作与同步

- **GitHub**：公开仓库 `Thankucheems/ToolOpEx`（main）。本地→云端经 `tools/sanitize-filter.sh`（git clean/smudge）自动脱敏：服务器 IP/端口/用户名、本机路径、`ghp_` 类 token → 占位符；本地原件不动。改过滤规则后 `git add --renormalize .`。
- **推送**：必须带 `HTTPS_PROXY=http://127.0.0.2:7897`。
- **旧工作树**（迁移源，只读保留）：`C:/Users/<USER>\.codex\worktrees\cd-scope-carrier\TokMem-experiment`。

## 已知工程瑕疵

- 评分器：`program_layer`（str 相等）与 `score_semantic`（JSON 规范化相等）口径不一致 → 18 道不可赢题（待 D1 决定是否修订；历史分数不回写）。
- `worker.py:257` EVALUATION.json 的 FINAL 键覆盖 SELECTED 键（JSONL 无损）。
- UPDATES 的 router_acc 为批级抽样估计，勿当稳定属性。
- 此前 F 格对 shared 臂误用金标硬路由前缀（训练态为软门控）；shared 对前缀形态不敏感，影响可忽略，P2 起已更正。
