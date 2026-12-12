# 操作专家研究接管入口（2026-12-13 更新）

**当前节点**：**D4（证据绑定修复）已完成并回收**（2026-12-12 17:03 → 12-13 04:12，七个作业全部 exit 0，只用了 GPU 2 与 GPU 0）。G1 过（绑定修好：DEV 抄写类字段跨度质量 0.126 → 0.720），G2、G3 不过（解码器不读状态，端到端持平）；上限诊断 VD 表明"证据 → 状态 → 解码器"这条路的上限约 +0.5pp。结果报告 `docs/D4_RESULTS_ZH.md`。**没有迎来转折**——按用户 2026-12-12 的安排，下一步是用户本人深入实现层排查"架构实现是否对齐了一开始的设想"；下方"实现层排查入口"备好了三个候选位置。服务器上本线的作业已全部退出，两张卡已释放。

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
  10. **绑定可以训好**（D4）：独立 Q/K 余弦 Binder + 预阶段只训绑定，DEV 抄写类字段跨度质量 0.126 → 0.720、熵 0.994 → 0.136、位置置零后 0.690（靠内容）。探针：原参数化 + 原损失在集中训练（1e-3 × 1500 步）下也能到 0.478——D3 里绑定从未训起来是联合训练的优化动态问题，不是目标写错。
  11. **解码器不读状态，即使状态里放的是金标证据**（D4）：换成全局平均状态只改 0.28%（VB shared）/ 0.21%（VD）的状态位 argmax；首个值 token 只凭 prompt + 键名就命中 99.2%，VD 放进金标证据首 token 也只到 99.33%；训练时答案 CE 有无证据状态完全一样（末 500 步均值 0.0444，VD 0.0433，I1 0.0445）。
  12. **"证据 → 状态 → 解码器"的上限约 +0.5pp**（D4）：VD 对 I1 两种子均值 L +0.18pp、O +0.50pp（精确 0.4989）；主实验 VB shared 端到端持平（+0.04 / +0.03pp）。此前各轮"专家无值优势"的结论不是被绑定这一环遮住的。
- **研究方针（用户指示）**：不设终审；负结果只针对实现形态，不否决假设初衷。用户 2026-12-12 的后续安排：如果外部建议几乎都试过之后 D4 仍没有迎来转折，将由用户深入实现层排查"架构实现是否对齐了一开始的设想"。**D4 的结果触发了这一安排。**

## D4 的结果与读法

- **门槛对照**（写于出结果之前；详见 `docs/D4_RESULTS_ZH.md` §二）：

| 门槛 | 通过线 | VB shared | VB experts | VC shared | VD（上限诊断） |
|---|---|---|---|---|---|
| G1 跨度质量 / 归一化熵 | ≥ 0.50 / ≤ 0.50 | **0.720 / 0.136** | **0.720 / 0.136** | **0.720 / 0.136** | 1 / 0（按构造） |
| G2(a) 换成全局平均状态后状态位 argmax 改变率 | ≥ 5% | 0.28% | 4.01% | 1.21% | 0.21% |
| G2(b) 自由解码 L − G（全量） | ≥ 1.0pp | −0.10pp | +2.75pp（无效输出 +107） | +0.48pp | +0.97pp |
| G3 L / O（干净面板）对同臂 I1 两种子均值 | ≥ +0.5pp | +0.04 / +0.03 | +0.36 / +0.36 | −0.32 / −0.42 | +0.18 / +0.50（精确 0.4989） |

- **落点**：判读树"G1 过、G2 不过"一支。原定下一步（改在残差流 / KV 上写入，或专门训读出）不再投入——更强的写入接口 D4 没有直接检验，但它要解决的前提（解码器缺证据）已被 VD 排除：证据本来就在解码器的上下文里。
- **别误读的两格**：VB experts 的 G2(a) 4.01% 与 G2(b) +2.75pp 不是"读到了状态"——113 个变化的状态位里 105 个在 `euclidean_distance` 一个家族，增益主要是格式崩坏，换成相邻字段的状态只差 +0.22pp。VD 的 O 格 0.4989 四舍五入是 +0.50，按事先写定的读法其实没到线。
- **VD 的分数只用来量上限**（读出用了金标标注），不能当模型成绩报告。

## 实现层排查入口（给用户）

D4 之后，"证据 → 状态 → 解码器"这条路可以收了。下面三处是我读冻结代码（`repo/operation_pyramid/runtime.py`）得到的事实，哪一处与最初的设想不一致需要你来判断；按可能的重要性排序。

1. **值专家看不到请求，也看不到证据。** `composer_states`（87–109 行）里 `expert_out = Σ gate · expert_i(spec_embeddings)`：每个专家是作用在**字段 schema 各 token 嵌入平均值**（142–144 行）上的线性映射，权重零初始化（51 行）。请求只经证据读取进入状态，而状态在专家之外相加（109 行 `return states + expert_out`）。专家输出因此是"随字段 schema 变化的向量 × 路由门"，与请求内容无关——与 Round 1 以来全部"shuffle ≈ F、G_k ≈ 0、两臂逐类相等"的结果一致。每字段范数（VB shared，D4 `BIND.json`）：字段编码 2.22、证据读取 0.85、专家 0.22。D4 没有检验"看得见请求的专家"。
   - 需要你回答：最初设想里操作专家的输入是 schema（现状），还是 schema + 请求里的证据？如果是后者，这条路从未接通。
2. **包含头只看请求嵌入的均值。** `presence_logits`（68–72 行）：`inclusion(presence_encode(spec) + presence_context(request.mean(0)))`——整条请求的 token 嵌入先平均成一个向量，再与字段编码相加进线性层，没有逐 token 或上下文化的请求表示。包含决策是最大的单项头寸（+2.1 / +4.0pp），P2 量到现有存在性头没有任何可用的过滤阈值；I1 状态只能在冒号后注入，绑定修好后这一块纹丝不动（VB shared 只缺 25、只多 60；I1 四个 run 是 25–31 / 51–59）。
3. **路由器**（88 行 `router(states)`，输入是字段编码 + 证据读取）在未见家族上退化（P0/P1）。D4 没有重测路由指标：训练日志里的 router 损失（末 500 步均值 1.02，I1 1.17）不可直接比——预阶段连 `field_encode` 一起训，路由器的输入表示变了。

**一个如实的旁注**：训练分布内的 VAL（335 题）上 D4 也没有增益，四个验证点的语义正确题数见 `docs/D4_RESULTS_ZH.md` §五（VB experts 279–282，I1 experts 两种子 284–290）。

**我的建议**：从第 1 条开始——它是"操作专家"唯一可能与"随 schema 变化的偏置"不同的地方。另外提醒一个 D4 已量出的约束：即便专家看到了证据，只要它的输出仍是"冒号后注入的状态"，端到端上限就是约 +0.5pp（VD）；要让专家起作用，作用点大概率得换到冒号之前（包含 / 计划）或前向过程内部。

## 下一步（等用户定）

- **实现层排查**（用户主导）。我方可配合：任何一段代码的行级说明、补只读诊断（需空闲显存 ≥ 20GB 的一张卡）、或按排查结论设计下一个实验。
- **外部 AI 第四轮咨询**：第三轮所列的 FieldEncode–Bind 瓶颈已由 D4 检验完毕（可训，但修好也没用）。是否还发、以什么问题为主，等用户定；如要发，材料应以 D4 结果为起点。
- 在用户决定之前**不新挂任何 GPU 作业**。

## 已定稿的评估基础（一律使用）

- **评分口径 v2.1**：`repo/operation_pyramid/scoring_v2.py`，规范见 `docs/SCORING_SPEC_ZH.md`。JSON 值等价（数值按值）+ 显式默认值豁免，**默认值的来源包括 schema `default` 键与 description 里的声明**。惯例等价 L1–L4 仅作附注。v1、v2 记录冻结不回写；`desc_defaults=False` 逐题复现 v2。D1 的待定项已定，无遗留。
- **干净评估面板**：`data/CYCLE3_DATA/DEV_CLEAN.jsonl`（3608/4140）与 `TEST_CLEAN_SEALED.jsonl`（2913/3391，封存未评分），逐题判定在 `*_JUDGMENT.json`。报告 `docs/D2_CLEAN_PANEL_ZH.md`。结论以干净面板为准，同时报全量。**TEST 封存：不评分，也不读 TEST 的 schema。**

## 恢复工作入口

1. **读本目录**：`docs/D4_RESULTS_ZH.md`（最新结果）→ `docs/D4_BIND_REPAIR_ZH.md`（D4 设计、门槛、判读树、运行记录）→ `docs/D3_RESULTS_ZH.md` → `docs/SCORING_SPEC_ZH.md`（§八为 v2.1）→ `docs/D2_CLEAN_PANEL_ZH.md` → `docs/D3_I1_LOCAL_PREFIX_ZH.md` → `docs/P2_PLAN_DECODE_ZH.md` → `docs/P1_EXPERT_MATRIX_ZH.md` → `docs/P0_CODE_AUDIT_ZH.md` → `docs/RESEARCH_HISTORY_ZH.md`（第十三至二十七节为 Round 8 脉络）。
2. **外部反馈归档**：`EXTERNAL_SURVEY2_FEEDBACK_ZH.md`、`EXTERNAL_SURVEY3_FEEDBACK_ZH.md`；我方发出的咨询材料 `PHASE3_RESEARCH_PROBLEM_ZH.md`。
3. **代码**：
   - 冻结栈 `repo/operation_pyramid/`（训练/评测本体，与服务器逐字节一致）+ `scoring_v2.py`（v2.1）。**实现层排查的主要对象是 `runtime.py`。**
   - I1 模块 `repo/operation_local/`；D4 模块 `repo/operation_bind/`（`bind.py`：Binder、composer、损失、预阶段、诊断；`worker_bind.py`：服务器入口）。都不改冻结栈。
   - `output/temp_scripts/`：D4 —— `d4_probe.py`（探针）、`d4_tests.py`（CPU 测试 T1–T10）、`d4_analysis.py`（门槛分析）、`d4_extra.py`（补充诊断：首 token 命中、逐字相同率、失败分解、家族聚集）、`d4_bindstats.py`（服务器端重算 `BIND.json`）、`d4_plan.json`（队列计划）、`queue_launch.py` / `queue_status.py` / `queue_poll.py`（通用挂载、状态、轮询）。D3 —— `i1_analysis.py`、`i1_diagnostics.py`、`i1_state_diag*.py`、`i1_state_summary.py`、`i1_launch.py`、`i1_status.py`、`i1_poll.py`。D1/D2 —— `build_clean_panel.py`、`clean_panel_rescore.py`、`rescore_v2.py`、`rescore_v21.py`。
4. **数据**：`data/OP16_BIND/`（D4：`PROBE/`；四个主实验 run `S20270211_{shared_VB,shared_VC,shared_VD,experts_VB}/`；I1 基线补格 `S20270211_{shared,experts}_I1/` 只有 G 格，分析脚本把它们并入同名的 I1 run；`D4_ANALYSIS.json`、`D4_EXTRA.json`；`logs/`）。`data/OP15_I1_LOCAL/`（D3 四个 run 的产物与诊断）；`data/OP13_MULTI_SEED/`（含 `RESCORE_V21.json`）；`data/CYCLE3_DATA/`（含干净面板与判定）。checkpoint（`.pt`）与 TensorBoard 只在服务器：`runs/OP16_BIND/S20270211_<臂>_<变体>/`、`runs/OP15_I1_LOCAL/S{seed}_{arm}/`。
5. **服务器脚本约定**：训练/评测从项目父目录以 `-m` 运行；包根目录下的顶层脚本（`d4_probe.py`、`d4_bindstats.py`、`queue_launch.py`、`queue_status.py`）把项目父目录加进 `sys.path`。`/opt/anaconda3/bin/python3`；`PYTHONPATH` 指向 `TokMem_OP7_residual_20261108/deps`。后台启动用 `setsid nohup ... > log 2>&1 < /dev/null &`，随后用独立的 ssh 轮询。
6. **服务器**：`<SERVER_USER>@<SERVER_HOST>:<SERVER_PORT>`；项目目录 `TokMem_OP8_composable_20261110/`（transformers 5.0.0 / torch 2.9.1）。**取卡规则（用户 2026-12-11 澄清）：四卡中任意最多两卡，不限定 0/1**；挂前复查空闲显存（训练/评测要求 ≥30GB，只读诊断要求 ≥20GB）。用户其他研究线（ToolCapsule/SchemaDiff）的进程不可触碰。

## 协作与同步

- **GitHub**：公开仓库 `Thankucheems/ToolOpEx`（main）。本地→云端经 `tools/sanitize-filter.sh`（git clean/smudge）自动脱敏：服务器 IP/端口/用户名、本机路径、`ghp_` 类 token → 占位符；本地原件不动。改过滤规则后 `git add --renormalize docs repo output tools`（显式路径），再用 `git grep --cached` 复核暂存树。更早的提交里端口曾以明文出现，历史没有重写。
- **推送**：必须带 `HTTPS_PROXY=http://127.0.0.2:7897`；不要用 GitHub 推送保护页上的"unblock"链接，改密钥/令牌本身。
- **旧工作树**（迁移源，只读保留）：`C:/Users/<USER>\.codex\worktrees\cd-scope-carrier\TokMem-experiment`。

## 已知工程瑕疵

- **本地与服务器的 tokenizer 偏移不同**：服务器（transformers 5.0）的 `offset_mapping` 是真实区间，本地（4.41）是零宽。同一份代码两边得到的带跨度字段数不同（6033 对 3393）。**任何与跨度有关的本地计算都不可信**（小模型 CPU 测试里"一半的题没有绑定目标"就是这条造成的），要在服务器上算。
- **服务器端等待循环别用 `pgrep -f` 配裸模式**：模式会匹配到循环自己的命令行，永不退出（D3 诊断留下过两个这样的 shell，D4 挂载前清掉）。用 `[x]` 技巧或按 pid 等待；`pkill -f` 同理会杀掉发起命令的远端 shell 自己，按 pid 杀。
- **worker 取"自动"预阶段配置时会先等探针**：没有探针的冒烟必须显式给 `--b1-context` / `--b1-field-encode`。
- **挂载后必须用 `queue_status.py` 确认 runner 存活、作业在跑**：D4 第一次挂载因挂载器分派 bug 空转（已修），是靠挂载后一分钟的查状态抓到的。
- **评测与诊断都在最终 checkpoint 上**：VAL 的四个点只记录，`TRAIN.json` 的 `selected` 不用于评测（冻结 worker 里 EVALUATION 的 FINAL 键覆盖 SELECTED 键，I1 / D4 沿用）。各 run 的 VAL 最优步不同属正常。
- **`UPDATES.jsonl` 每步的 ce 是单批值**（末期 0.001–0.002）：比较训练要取末 500 步均值（D4 各 run 0.043–0.045）。`queue_status.py` 现在分 `seconds`（作业总时长）与 `train_seconds`（训练循环）两键，旧版互相覆盖。
- **`BIND.json` 的范数曾算错**（四个分量被加成同一个数）：`repo/operation_bind/bind.py` 已修，D4 四个 run 的产物已在服务器上用最终 checkpoint 重算（旧文件 `BIND_v0.json`），`d4_tests.py` 的 T7 有回归断言。D3 报告里的范数出自 `i1_state_diag.py`（另一段代码，四个分量各不相同），不受这个 bug 影响。
- 诊断脚本初版的相对距离公式曾写错（已修正并重算）；`i1_state_diag_selftest.py` 含一致性断言。
- UPDATES 的 router_acc 为批级抽样估计，勿当稳定属性。
- D4 的变体只有种子 20270211；experts 臂两种子自身差约 1.3pp，experts_VB 的数字只能看方向。
- 干净面板的规则在 DEV 上迭代定型，存在轻微"对 DEV 调参"风险；最终结论以封存的 TEST 干净面板为准。
