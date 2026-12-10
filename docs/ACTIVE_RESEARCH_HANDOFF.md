# 操作专家研究接管入口（2026-12-10 更新）

**当前节点**：Round 8 的 P0/P1/P2 与 D1/D2 全部完成；**D3（I1 字段局部条件前缀）代码、测试、挂载器已部署到服务器但未启动**——GPU 0/1 被他人占满，按约定停住，**等待用户的空闲信号**。

## 状态速览

- **研究主线**：小模型智能体未见工具调用泛化 × 操作专家假设。
- **已确立的机制结论**（均有多次独立确认）：
  1. 推理时虚拟前缀曾是死代码——七轮历史分数皆为"专家不在场"形态（P0）。
  2. 路由器在未见家族上退化：infer/transform 三类召回 0、真 6 类 Macro-F1 0.29–0.31（P0/P1）。
  3. "残差嵌入值专家 + 全局前缀"形态对值质量无贡献：shuffle≈F、G_k≈0、完美计划下两臂逐类相等，**且在干净面板上依然逐类相等**（P1/P2/D2，共四次独立确认）。
  4. 包含决策是最大单项头寸：干净面板上完美计划 95.9% vs 现状 92.7 / 90.8%（+3.2 ~ 5.3pp）；现有存在性头**无任何可用过滤阈值**，"缺失"类错误约一半实为值知识不足（P2）。
  5. 全量 DEV 上完美计划的残余失败有 **62%** 来自 12.8% 的不可推题目；残余值错误 68% 来自这些题（D2）。
- **研究方针（用户指示）**：不设终审；负结果只针对实现形态，不否决假设初衷。

## 已定稿的评估基础（Round 9 起一律使用）

- **评分口径 v2**：`repo/operation_pyramid/scoring_v2.py`，规范见 `docs/SCORING_SPEC_ZH.md`。JSON 值等价（数值按值，30 ≡ 30.0）+ 显式默认值豁免；程序层与语义评分同一比较函数（18 道不可赢题 → 0）。惯例等价 L1–L4 仅作附注。v1 冻结不回写；v2 − v1 = +5 ~ +15 题/格，不改变相对结论。
- **干净评估面板**：`data/CYCLE3_DATA/DEV_CLEAN.jsonl`（3608/4140）与 `TEST_CLEAN_SEALED.jsonl`（2913/3391，封存未评分），逐题判定在 `*_JUDGMENT.json`，规则在 `output/temp_scripts/build_clean_panel.py`（只读请求/schema/金标）。报告 `docs/D2_CLEAN_PANEL_ZH.md`。结论以干净面板为准，同时报全量。

## 下一步（待用户）

1. **D3 启动**：GPU 0/1 有 ≥30GB 空闲时即可挂（见下方命令，挂载器自己复查显存）。约 19 GPU·h；两卡并行约 9.5h。设计、评测格与判读标准见 `docs/D3_I1_LOCAL_PREFIX_ZH.md`。
2. 可选：以 P0–P2 + D1–D3 的证据包发起外部 AI 第四轮咨询（用户表示后续再考虑）。

## 恢复工作入口

1. **读本目录**：`docs/D3_I1_LOCAL_PREFIX_ZH.md`（下一步要做什么）→ `docs/D2_CLEAN_PANEL_ZH.md` → `docs/SCORING_SPEC_ZH.md` → `docs/P2_PLAN_DECODE_ZH.md` → `docs/P1_EXPERT_MATRIX_ZH.md` → `docs/P0_CODE_AUDIT_ZH.md` → `docs/RESEARCH_HISTORY_ZH.md`（第十三至二十三节为 Round 8 脉络）。
2. **外部反馈归档**：`EXTERNAL_SURVEY2_FEEDBACK_ZH.md`、`EXTERNAL_SURVEY3_FEEDBACK_ZH.md`；我方发出的咨询材料 `PHASE3_RESEARCH_PROBLEM_ZH.md`。
3. **代码**：
   - 冻结栈 `repo/operation_pyramid/`（训练/评测本体，9 文件，与服务器指纹一致）+ 新增 `scoring_v2.py`。
   - **I1 新模块 `repo/operation_local/`**（`layout.py` 布局规则、`local.py` 前向/损失/注入式解码、`worker_local.py` 训练与五格评测），不改冻结栈。
   - 诊断脚本在 `output/temp_scripts/`：`i1_local_tests.py`（CPU 测试，`i1_worker_smoke.py` 冒烟）、`i1_launch.py`（服务器挂载器）、`build_clean_panel.py` / `clean_panel_rescore.py` / `rescore_v2.py`（D1/D2）、`plan_decode.py`（计划约束解码，含自检）、`oracle_eval.py`、`multiseed_full_judgment.py`、`p2_local_analysis.py`、`p2_plan_analysis.py`、`presence_quality.py`、`expert_matrix_analysis.py`。
4. **数据**：`data/OP13_MULTI_SEED/`（8 run 的全部产物与分析 JSON，含 `RESCORE_V2.json`、`RESCORE_V2_CLEAN.json`）；`data/CYCLE3_DATA/`（含干净面板与判定）。
5. **服务器脚本约定**：从项目父目录运行（包目录内直接运行会遮蔽 stdlib `queue`）；`/opt/anaconda3/bin/python3`；驱动脚本注意 `${spec#*:}`（`##*:` 会吞掉 `M:`/`E:` 前缀）；argv 用 argparse（勿用 `"--cell F" in sys.argv`）。
6. **服务器**：`<SERVER_USER>@<SERVER_HOST>:13690`；项目目录 `TokMem_OP8_composable_20261110/`（2026-12-10 快照：transformers 5.0.0 / torch 2.9.1）。GPU 0/1 为本线约定用卡；用户其他研究线（ToolCapsule/SchemaDiff）的进程不可触碰。

## D3 启动命令（服务器）

```bash
/opt/anaconda3/bin/python3 /user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110/i1_launch.py
# 只判断资源不启动：加 --dry-run；退出码 3 = 显存不足，4 = 已有挂载记录
```

产物在 `runs/OP15_I1_LOCAL/S{seed}_{arm}/`（`PREFLIGHT.json`、`TRAIN.json`、`{L,Z,P,N,O}_DEV.jsonl`、`EXIT.json`）。回收后：`clean_panel_rescore.py` 的同一套口径在干净面板上重评。

## 协作与同步

- **GitHub**：公开仓库 `Thankucheems/ToolOpEx`（main）。本地→云端经 `tools/sanitize-filter.sh`（git clean/smudge）自动脱敏：服务器 IP/端口/用户名、本机路径、`ghp_` 类 token → 占位符；本地原件不动。改过滤规则后 `git add --renormalize .`。
- **推送**：必须带 `HTTPS_PROXY=http://127.0.0.2:7897`。
- **旧工作树**（迁移源，只读保留）：`C:/Users/<USER>\.codex\worktrees\cd-scope-carrier\TokMem-experiment`。

## 已知工程瑕疵

- `worker.py:257` EVALUATION.json 的 FINAL 键覆盖 SELECTED 键（JSONL 无损）；I1 的 `worker_local` 只在 FINAL checkpoint 上评测，无此问题。
- UPDATES 的 router_acc 为批级抽样估计，勿当稳定属性。
- 干净面板的规则在 DEV 上迭代定型，存在轻微"对 DEV 调参"风险；最终结论以封存的 TEST 干净面板为准。
- Llama-3 tokenizer 的 `offset_mapping` 是零宽的 `(start, start)`；冻结代码 `scope_from_offsets` 依赖 start 落在值区间内，行为正常，但写新代码时不要把它当成 `(start, end)`。
