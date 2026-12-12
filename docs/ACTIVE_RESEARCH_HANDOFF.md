# 操作专家研究接管入口（2026-12-12 更新）

**当前节点**：D3 之后，评分口径升为 **v2.1**（用户 2026-12-12 采纳），**D4（证据绑定修复）已设计并挂载**，正在服务器上运行（约 11 小时）。设计与预注册门槛见 `docs/D4_BIND_REPAIR_ZH.md`；回收后按该文档 §五的门槛、§六的判读树出结论。

## 状态速览

- **研究主线**：小模型智能体未见工具调用泛化 × 操作专家假设。
- **已确立的机制结论**（均有多次独立确认；分数为 v2.1 除非注明）：
  1. 推理时虚拟前缀曾是死代码——七轮历史分数皆为"专家不在场"形态（P0）。
  2. 路由器在未见家族上退化：infer/transform 三类召回 0、真 6 类 Macro-F1 0.29–0.31（P0/P1）。
  3. "残差嵌入值专家 + 全局前缀"形态对值质量无贡献：shuffle≈F、G_k≈0、完美计划下两臂逐类相等，干净面板上依然如此（P1/P2/D2）。
  4. 包含决策是最大单项头寸：干净面板上完美计划 96.05 / 96.19 对现状 93.91 / 92.23（+2.1 / +4.0pp）；现有存在性头无任何可用过滤阈值（P2）。
  5. 全量 DEV 上完美计划的残余失败有 62% 来自 12.8% 的不可推题目（D2）。
  6. 把状态送到生成位置（I1）也不改变值质量：O 格 +0.24pp；v2.1 下 L 对冻结 F 为 −0.03pp（D3）。
  7. 解码器不读状态内容：所有字段的状态换成同一个常量向量，首个值 token 的 argmax 只变 0.35% / 0.82%（D3）。
  8. 状态里没有证据绑定信息：绑定注意力归一化熵 0.994、字段间余弦 0.9997，抄写类字段的跨度质量 0.126（均匀 0.104）；冻结栈与 I1 相同（D3）。
  9. **v2.1 重评后的新事实**：训练一致前缀（F 格）下 experts 对 shared 由 −0.57pp 翻为 +0.57pp，来源是包含纪律（缺字段与多字段都更少），纯值错误反而更多（98.0 对 85.0）；在全抄写类题与含推断/变换/嵌套类字段的题上同为 +0.62pp——仍无类别特异的值优势。
- **研究方针（用户指示）**：不设终审；负结果只针对实现形态，不否决假设初衷。用户 2026-12-12 的后续安排：如果外部建议几乎都试过之后 D4 仍没有迎来转折，将由用户深入实现层排查"架构实现是否对齐了一开始的设想"。

## 已定稿的评估基础（一律使用）

- **评分口径 v2.1**：`repo/operation_pyramid/scoring_v2.py`，规范见 `docs/SCORING_SPEC_ZH.md`。JSON 值等价（数值按值）+ 显式默认值豁免，**默认值的来源包括 schema `default` 键与 description 里的声明**。惯例等价 L1–L4 仅作附注。v1、v2 记录冻结不回写；`desc_defaults=False` 逐题复现 v2。D1 的待定项已定，无遗留。
- **干净评估面板**：`data/CYCLE3_DATA/DEV_CLEAN.jsonl`（3608/4140）与 `TEST_CLEAN_SEALED.jsonl`（2913/3391，封存未评分），逐题判定在 `*_JUDGMENT.json`。报告 `docs/D2_CLEAN_PANEL_ZH.md`。结论以干净面板为准，同时报全量。

## D4 在跑什么、怎么读

- **两道**：道 A = 探针 → `S20270211_shared_VB` → `S20270211_shared_VD`（上限诊断）→ I1 基线补格（shared，G 格）；道 B = I1 基线补格（experts，G 格）→ `S20270211_experts_VB` → `S20270211_shared_VC`。
- **门槛**：G1 绑定形成（DEV 抄写类字段跨度质量 ≥ 0.50、熵 ≤ 0.50；位置置零后 ≥ 0.25 才算靠内容）；G2 解码器读状态（金标路径换成全局平均状态后 argmax 改变率 ≥ 5%，自由解码 L − G ≥ 1.0pp）；G3 端到端（干净面板 O 或 L ≥ 同臂 I1 基线 + 0.5pp）。
- **上限诊断 VD**：读出直接取金标证据跨度首 token 的嵌入（用了标注，不是方法）。VB 的 G3 不过时看 VD：VD 也不超过基线 → "信息到达且被读但对值质量无用"为真，且不依赖绑定质量；VD 明显超过 → 差距在绑定质量或读出上。
- **判读树**：G1 不过 → 参数化仍不对（下一步是上下文化的键）；G1 过、G2 不过 → 读出接口问题；G1、G2 过、G3 不过 → 看 VD（见上）；G3 过 → 补种子 2，再做 TEST。
- **回收后**：`scp` 回 `runs/OP16_BIND/`（不含 `.pt`），在本地跑 `python output/temp_scripts/d4_analysis.py`（按门槛逐项输出，写 `data/OP16_BIND/D4_ANALYSIS.json`），再写 `docs/D4_RESULTS_ZH.md`。
- **冒烟里已经看到的**：Binder 只训 12 步，DEV 抄写类字段的跨度质量就从 0.107 升到 0.435——G1 很可能通过。G2 / G3 是真正的未知：解码器本来就能从 prompt 里直接抄到证据，状态是冗余通道，训练上没有"必须读状态"的压力。

## 恢复工作入口

1. **读本目录**：`docs/D4_BIND_REPAIR_ZH.md`（D4 设计、门槛、运行记录）→ `docs/D3_RESULTS_ZH.md` → `docs/SCORING_SPEC_ZH.md`（§八为 v2.1）→ `docs/D2_CLEAN_PANEL_ZH.md` → `docs/D3_I1_LOCAL_PREFIX_ZH.md` → `docs/P2_PLAN_DECODE_ZH.md` → `docs/P1_EXPERT_MATRIX_ZH.md` → `docs/P0_CODE_AUDIT_ZH.md` → `docs/RESEARCH_HISTORY_ZH.md`（第十三至二十六节为 Round 8 脉络）。
2. **外部反馈归档**：`EXTERNAL_SURVEY2_FEEDBACK_ZH.md`、`EXTERNAL_SURVEY3_FEEDBACK_ZH.md`；我方发出的咨询材料 `PHASE3_RESEARCH_PROBLEM_ZH.md`。
3. **代码**：
   - 冻结栈 `repo/operation_pyramid/`（训练/评测本体，与服务器逐字节一致）+ `scoring_v2.py`（v2.1）。
   - I1 模块 `repo/operation_local/`；**D4 模块 `repo/operation_bind/`**（`bind.py`：Binder、composer、损失、预阶段、诊断；`worker_bind.py`：服务器入口）。都不改冻结栈。
   - `output/temp_scripts/`：D4 —— `d4_probe.py`（探针）、`d4_tests.py`（CPU 测试 T1–T10）、`d4_analysis.py`（结果分析）、`d4_plan.json`（队列计划）、`queue_launch.py` / `queue_status.py` / `queue_poll.py`（通用挂载、状态、轮询）。D3 —— `i1_analysis.py`、`i1_diagnostics.py`、`i1_state_diag*.py`、`i1_state_summary.py`、`i1_launch.py`、`i1_status.py`、`i1_poll.py`。D1/D2 —— `build_clean_panel.py`、`clean_panel_rescore.py`、`rescore_v2.py`、`rescore_v21.py`。
4. **数据**：`data/OP16_BIND/`（D4，回收后）；`data/OP15_I1_LOCAL/`（D3 四个 run 的产物与诊断）；`data/OP13_MULTI_SEED/`（含 `RESCORE_V21.json`）；`data/CYCLE3_DATA/`（含干净面板与判定）。checkpoint（`.pt`）只在服务器：`runs/OP16_BIND/S20270211_<臂>_<变体>/`、`runs/OP15_I1_LOCAL/S{seed}_{arm}/`。
5. **服务器脚本约定**：训练/评测从项目父目录以 `-m` 运行；包根目录下的顶层脚本（`d4_probe.py`、`queue_launch.py`、`queue_status.py`）把项目父目录加进 `sys.path`。`/opt/anaconda3/bin/python3`；`PYTHONPATH` 指向 `TokMem_OP7_residual_20261108/deps`。后台启动用 `setsid nohup ... > log 2>&1 < /dev/null &`，随后用独立的 ssh 轮询。
6. **服务器**：`<SERVER_USER>@<SERVER_HOST>:<SERVER_PORT>`；项目目录 `TokMem_OP8_composable_20261110/`（transformers 5.0.0 / torch 2.9.1）。**取卡规则（用户 2026-12-11 澄清）：四卡中任意最多两卡，不限定 0/1**；挂前复查空闲显存（训练/评测要求 ≥30GB，只读诊断要求 ≥20GB）。用户其他研究线（ToolCapsule/SchemaDiff）的进程不可触碰。

## 协作与同步

- **GitHub**：公开仓库 `Thankucheems/ToolOpEx`（main）。本地→云端经 `tools/sanitize-filter.sh`（git clean/smudge）自动脱敏：服务器 IP/端口/用户名、本机路径、`ghp_` 类 token → 占位符；本地原件不动。改过滤规则后 `git add --renormalize docs repo output tools`（显式路径），再用 `git grep --cached` 复核暂存树。更早的提交里端口曾以明文出现，历史没有重写。
- **推送**：必须带 `HTTPS_PROXY=http://127.0.0.2:7897`；不要用 GitHub 推送保护页上的"unblock"链接，改密钥/令牌本身。
- **旧工作树**（迁移源，只读保留）：`C:/Users/<USER>\.codex\worktrees\cd-scope-carrier\TokMem-experiment`。

## 已知工程瑕疵

- **本地与服务器的 tokenizer 偏移不同**：服务器（transformers 5.0）的 `offset_mapping` 是真实区间，本地（4.41）是零宽。同一份代码两边得到的带跨度字段数不同（6033 对 3393）。**任何与跨度有关的本地计算都不可信**（小模型 CPU 测试里"一半的题没有绑定目标"就是这条造成的），要在服务器上算。
- **服务器端等待循环别用 `pgrep -f` 配裸模式**：模式会匹配到循环自己的命令行，永不退出（D3 诊断留下过两个这样的 shell，D4 挂载前清掉）。用 `[x]` 技巧或按 pid 等待；`pkill -f` 同理会杀掉发起命令的远端 shell 自己，按 pid 杀。
- **worker 取"自动"预阶段配置时会先等探针**：没有探针的冒烟必须显式给 `--b1-context` / `--b1-field-encode`。
- 诊断脚本初版的相对距离公式曾写错（已修正并重算）；`i1_state_diag_selftest.py` 含一致性断言。
- `worker.py:257` EVALUATION.json 的 FINAL 键覆盖 SELECTED 键；I1 / D4 的 worker 只在最终 checkpoint 上评测。
- UPDATES 的 router_acc 为批级抽样估计，勿当稳定属性。
- D4 的变体只有种子 20270211；G3 过线只算提示，须补种子确认。
- 干净面板的规则在 DEV 上迭代定型，存在轻微"对 DEV 调参"风险；最终结论以封存的 TEST 干净面板为准。
