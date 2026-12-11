# 操作专家研究接管入口（2026-12-11 更新）

**当前节点**：Round 8 的 P0/P1/P2、D1/D2 与 **D3（I1 字段局部条件前缀）全部完成**。D3 结果与诊断见 `docs/D3_RESULTS_ZH.md`。服务器上已无我方进程；下一步的方向**待用户决定**（见"下一步"）。

## 状态速览

- **研究主线**：小模型智能体未见工具调用泛化 × 操作专家假设。
- **已确立的机制结论**（均有多次独立确认）：
  1. 推理时虚拟前缀曾是死代码——七轮历史分数皆为"专家不在场"形态（P0）。
  2. 路由器在未见家族上退化：infer/transform 三类召回 0、真 6 类 Macro-F1 0.29–0.31（P0/P1）。
  3. "残差嵌入值专家 + 全局前缀"形态对值质量无贡献：shuffle≈F、G_k≈0、完美计划下两臂逐类相等，且在干净面板上依然逐类相等（P1/P2/D2）。
  4. 包含决策是最大单项头寸：干净面板上完美计划 95.9% vs 现状 92.7 / 90.8%（+3.2 ~ 5.3pp）；现有存在性头无任何可用过滤阈值（P2）。
  5. 全量 DEV 上完美计划的残余失败有 62% 来自 12.8% 的不可推题目（D2）。
  6. **把状态送到生成位置（I1）也不改变值质量**：O 格 +0.24pp；自由生成的 +0.9pp 是"description 默认值写不写"的包含策略差异，换评分处理即消失（D3）。
  7. **解码器不读状态内容**：所有字段的状态换成同一个常量向量，首个值 token 的 argmax 只变 0.35% / 0.82%；错位字段状态 −0.05 / −0.80pp，不注入 −0.56 / −1.26pp（D3）。
  8. **状态里没有证据绑定信息**：绑定注意力归一化熵 0.994、字段间余弦 0.9997，抄写类字段的跨度质量 0.126（均匀 0.104）；bind 损失全程只从 1.79 降到 1.70；冻结栈与 I1 相同（D3）。
- **研究方针（用户指示）**：不设终审；负结果只针对实现形态，不否决假设初衷。

## 已定稿的评估基础（Round 9 起一律使用）

- **评分口径 v2**：`repo/operation_pyramid/scoring_v2.py`，规范见 `docs/SCORING_SPEC_ZH.md`。JSON 值等价（数值按值）+ 显式默认值豁免；惯例等价 L1–L4 仅作附注。v1 冻结不回写。**待定项**：description 里声明的默认值不在豁免范围，会把含自由生成包含决策的对比拉偏 0.5–2pp（D3）。
- **干净评估面板**：`data/CYCLE3_DATA/DEV_CLEAN.jsonl`（3608/4140）与 `TEST_CLEAN_SEALED.jsonl`（2913/3391，封存未评分），逐题判定在 `*_JUDGMENT.json`。报告 `docs/D2_CLEAN_PANEL_ZH.md`。结论以干净面板为准，同时报全量。

## 下一步（待用户决定）

1. **D4 绑定修复**（我的推荐）：目标不是重训端到端，而是先把"状态携带字段特异的证据信息、解码器读取状态"做成可验收的。两个不依赖端到端分数的指标：抄写类字段跨度质量（现 0.126，均匀 0.104）；I1 全局常量替换后首个值 token argmax 的改变率（现 ≤ 0.82%）。切入点按代价排序：`bind_q` 的尺度/初始化 → 绑定目标换 token 级交叉熵或对比式 → `field_encode` 加 spec 嵌入残差 → 离散指针。
2. **D1 规范决定**：description 声明的默认值是否纳入"显式填充 ≡ 省略"。
3. **外部 AI 第四轮咨询**：证据包 = P0–P2 + D1–D3，重点是 D3 的诊断数据。
4. 观察项：I1 在 `euclidean_distance` 上的首 token 失败（experts 臂 92 / 63 对冻结 104）。

## 恢复工作入口

1. **读本目录**：`docs/D3_RESULTS_ZH.md`（最新结果）→ `docs/D3_I1_LOCAL_PREFIX_ZH.md`（I1 设计与测试）→ `docs/D2_CLEAN_PANEL_ZH.md` → `docs/SCORING_SPEC_ZH.md` → `docs/P2_PLAN_DECODE_ZH.md` → `docs/P1_EXPERT_MATRIX_ZH.md` → `docs/P0_CODE_AUDIT_ZH.md` → `docs/RESEARCH_HISTORY_ZH.md`（第十三至二十五节为 Round 8 脉络）。
2. **外部反馈归档**：`EXTERNAL_SURVEY2_FEEDBACK_ZH.md`、`EXTERNAL_SURVEY3_FEEDBACK_ZH.md`；我方发出的咨询材料 `PHASE3_RESEARCH_PROBLEM_ZH.md`。
3. **代码**：
   - 冻结栈 `repo/operation_pyramid/`（训练/评测本体，9 文件，与服务器指纹一致）+ `scoring_v2.py`。
   - I1 模块 `repo/operation_local/`（`layout.py`、`local.py`、`worker_local.py`），不改冻结栈。
   - 分析与诊断脚本在 `output/temp_scripts/`：`i1_analysis.py`、`i1_diagnostics.py`（本地分析）；`i1_state_diag.py`、`i1_state_diag2.py`（服务器端只读诊断，自检 `i1_state_diag_selftest.py`）；`i1_state_summary.py`（汇总 `data/OP15_I1_LOCAL/STATE_DIAG/`）；`i1_launch.py`（挂载器）、`i1_status.py` / `i1_poll.py`（状态与轮询）；`build_clean_panel.py` / `clean_panel_rescore.py` / `rescore_v2.py`（D1/D2）；`plan_decode.py`、`oracle_eval.py`、`multiseed_full_judgment.py`、`p2_local_analysis.py`、`p2_plan_analysis.py`、`presence_quality.py`、`expert_matrix_analysis.py`。
4. **数据**：`data/OP15_I1_LOCAL/`（D3 四个 run 的产物、`I1_ANALYSIS.json`、`I1_DIAGNOSTICS.json`、`STATE_DIAG/`）；`data/OP13_MULTI_SEED/`（8 run 的全部产物与分析 JSON）；`data/CYCLE3_DATA/`（含干净面板与判定）。checkpoint（`.pt`）只在服务器 `runs/OP15_I1_LOCAL/S{seed}_{arm}/`。
5. **服务器脚本约定**：服务器端诊断从 `runs/` 目录运行（脚本在包目录下，路径是 `../i1_state_diag*.py`）；训练/评测从项目父目录以 `-m` 运行；`/opt/anaconda3/bin/python3`；`PYTHONPATH` 指向 `TokMem_OP7_residual_20261108/deps`；驱动脚本注意 `${spec#*:}`；argv 用 argparse。后台启动用 `setsid nohup ... > log 2>&1 < /dev/null &`，随后用独立的 ssh 轮询。
6. **服务器**：`<SERVER_USER>@<SERVER_HOST>:<SERVER_PORT>`；项目目录 `TokMem_OP8_composable_20261110/`（transformers 5.0.0 / torch 2.9.1）。**取卡规则（用户 2026-12-11 澄清）：四卡中任意最多两卡，不限定 0/1**；挂前复查空闲显存（训练/评测要求 ≥30GB，只读诊断要求 ≥20GB）。用户其他研究线（ToolCapsule/SchemaDiff）的进程不可触碰。

## 协作与同步

- **GitHub**：公开仓库 `Thankucheems/ToolOpEx`（main）。本地→云端经 `tools/sanitize-filter.sh`（git clean/smudge）自动脱敏：服务器 IP/端口/用户名、本机路径、`ghp_` 类 token → 占位符；本地原件不动。端口的三类写法（ssh 参数、`<SERVER_HOST>:<端口>`、`Port: <端口>`、i1_poll 的 `"…", <端口>`）均已覆盖。改过滤规则后 `git add --renormalize docs repo output tools`（本次 `git add --renormalize .` 未生效，用显式路径才重新规范化），再用 `git grep --cached` 复核暂存树。
- **推送**：必须带 `HTTPS_PROXY=http://127.0.0.2:7897`。
- **旧工作树**（迁移源，只读保留）：`C:/Users/<USER>\.codex\worktrees\cd-scope-carrier\TokMem-experiment`。

## 已知工程瑕疵

- **本地与服务器的 tokenizer 偏移不同**：服务器（transformers 5.0）的 `offset_mapping` 是真实区间 `(start, end)`，本地（4.41）是零宽 `(start, start)`。`items.py` 的 `span_positions` / `copy_align` / `scope_from_offsets` 依赖它，同一份代码两边得到的带跨度字段数不同（6033 对 3393）。训练一直在服务器上，不受影响；**任何与跨度有关的本地计算都不可信**，要在服务器上算。
- 诊断脚本初版的相对距离公式曾写错（分母偏大约 50 倍），已修正并在服务器重算；`i1_state_diag_selftest.py` 现含余弦与相对距离的一致性断言。
- 挂载器旧版的队列汇总文件名不带道名，同卡双道时后完成者覆盖先完成者（D3 道 B 的汇总被道 A 覆盖，各 run 的 `EXIT.json` 完好）；已修。
- `worker.py:257` EVALUATION.json 的 FINAL 键覆盖 SELECTED 键（JSONL 无损）；I1 的 `worker_local` 只在 FINAL checkpoint 上评测（DEV 分数对应第 4879 步，而非 VAL 选择的步）。
- UPDATES 的 router_acc 为批级抽样估计，勿当稳定属性。
- 干净面板的规则在 DEV 上迭代定型，存在轻微"对 DEV 调参"风险；最终结论以封存的 TEST 干净面板为准。
