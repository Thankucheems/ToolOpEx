# 操作专家研究接管入口（2026-12-13 20:10 更新，D5 执行中）

**当前节点（2026-12-13 20:10）**：**D5 最小操作专家已获批，执行中**。用户同意了结构选型、靶子选法（先量后定）、预算（约 10 GPU 小时）与先启动第 0、1 步；设计稿 `docs/D5_MINIMAL_EXPERT_DESIGN_ZH.md` 已定稿，实现期间补充的事先约定写在该稿 §十二（写于任何结果出来之前）。进度：第 0 步（纯基模推理）已出初步结果，第 1 步（基座 B0）在服务器上训练，预计 12 月 13 日 23:30 到 14 日 00:00 之间跑完；第 2 步（定靶子）等它跑完。详见下面「D5 执行状态」一节。用户的两点更正仍然有效：旧基座（带旁路训练的那个）不代表新设计里的基座，不拿它做前置测量；「底座已经全对」只对旧模型成立。

## 状态速览

- **研究主线**：小模型智能体未见工具调用泛化 × 操作专家假设。
- **已确立的机制结论**（均有多次独立确认；分数为 v2.1 除非注明）：
  1. 推理时虚拟前缀曾是死代码——七轮历史分数皆为"专家不在场"形态（P0）。
  2. 冻结栈的路由器在未见家族上退化：infer / transform 三类召回 0、真 6 类 Macro-F1 0.29–0.31（P0/P1，按预测路由测；I1 / D4 没有重测）。
  3. **现有专家形态**（只看字段说明的线性映射，输出一个状态向量）对值质量无贡献：shuffle ≈ F、G_k ≈ 0、两臂逐类相等（P1/P2/D2/D4）。
  4. 包含决策是最大单项头寸：干净面板上完美计划 96.05 / 96.19 对现状 93.91 / 92.23（+2.1 / +4.0pp）；现有存在性头无任何可用过滤阈值（P2）。
  5. 全量 DEV 上完美计划的残余失败有 62% 来自 12.8% 的不可推题目（D2）。
  6. 把状态送到生成位置（I1）不改变值质量；**解码器不依赖现有形态的状态**：换成全局平均状态后 97.6% 输出逐字不变，L − G = −0.10pp（D3/D4）。
  7. **抄写类字段**的证据绑定可以训好：跨度质量 0.126 → 0.720（D4）；原参数化 + 原损失在集中训练下也能到 0.478，D3 里是优化动态推不动。证据定位标签**只覆盖抄写类字段**（训练集 92.2%；变换类 0.53%，推断类 0–2.1%）。
  8. 把抄写类证据送进状态的上限约 +0.5pp（D4 的 VD，只对抄写类字段是上限）。
  9. 训练一致前缀（F 格，金标路由）下 experts 对 shared +0.57pp，来源是包含纪律，不是值质量（v2.1 重评）。
- **复核后新确立的事实**：
  10. **experts 臂在 I1 / D4 的推理用的是金标类别**（`operation_local/local.py:30-34`、`operation_bind/bind.py:84-106`）；冻结的 `runtime.generate` 才用路由器预测。D3 / D4 的 experts 臂各格是诊断结果，不是可部署形态。
  11. **纯 LoRA 基线不存在**：阶段 A 的 `plain` 前向仍插入 composer 前缀、损失仍含辅助项、旁路参数的求导开关每步被重新打开（影响全局裁剪）；阶段 B 里 LoRA 继续更新。阶段 A 按 v2.1 重评是全量 79.44% / 干净面板 84.78%，训练量只有阶段 B 的一半。
  12. **现有代码与早期协议不一致**：`docs/protocols/OPERATION_EXPERTS_PROTOCOL_ZH.md`（2026-11-10）写的是"值适配 LoRA 的计算接收该证据状态和目标字段规则"，并有百分数四格对照与"推理输入仅使用请求、schema 和模型自己生成的前缀"。
  13. **自然数据上底座的值错误分布**（`data/OP16_BIND/OP_PROFILE.json`，DEV 全量，包含决策完美时）：百分数换算 87 个字段 0 错；错得最多的是"请求里不存在的数字"（276 个里错 118）、"请求里不存在的字符串"（607 里错 130）、"抄写时改大小写"（2053 里错 141）；变换类合计只错 24 个。
- **研究方针（用户指示）**：不设终审；负结果只针对实现形态，不否决假设初衷。

## D4 结论的适用范围（读 D4 报告前先看）

- 成立：抄写类绑定可训；解码器不依赖现有形态的状态；端到端持平；把**抄写类**证据送进状态的上限约 0.5pp。
- **不成立 / 被撤回**：用"首个值 token 命中 99.2%"论证"解码器无事可做"——那个 token 是空格、引号或括号（2818 个里含数字的 0 个），考的是格式。
- **没有回答**：专家接收请求里的原料并执行操作的机制有没有价值。它需要证据定位覆盖变换 / 推断类字段、专家的输入含证据、专家直接作用于值的生成——三样现有代码里都没有。
- D4 的 `experts_VB`、D3 的 I1 experts 各格是金标路由下的结果。

## 现有架构到底做了什么（给实现层排查用）

冻结栈 `repo/operation_pyramid/`，I1（`repo/operation_local/`）与 D4（`repo/operation_bind/`）只换了状态的落点与证据读取。对每个 schema 字段：

1. **名片**：字段在 schema 里的说明行 → 各 token 嵌入取平均（`runtime.py:142-144`），不经过大模型。
2. **找证据**：名片经 `bind_q` 与请求 token 嵌入（过第 13 层的 k / v 投影）做注意力（D4 换成独立 Q / K 余弦 Binder）。监督信号只在抄写类字段上有（`items.value_span` 在请求里搜金标值本身）。
3. **路由**：6 类分类器，标签来自手写规则对**金标值**与请求的比对（`taxonomy.classify_v2`）。
4. **专家**：3 个 3072×3072 的零初始化线性映射，**输入只有名片**，输出按路由权重相加（`runtime.py:87-109`）。软门控 = shared 臂；硬选一个 = experts 臂（I1 / D4 推理时按金标类别）。
5. **状态** = 名片 + 证据向量 + 专家输出，每个字段一个向量。冻结布局放在提示词前（训练时；推理时没用上）；I1 / D4 插在答案里 `"字段":` 的冒号后。
6. **生成**：值由底座 + LoRA（229 万参数）逐词生成；复制指针按约 0.07 的权重混入"抄请求原文"。
7. **包含**：`inclusion(W_p·名片 + W_c·请求嵌入均值)`，默认不参与生成。
- 旁路共 6648 万参数（专家 2831 万），是 LoRA 的 29 倍；底座一层前馈网络是 7550 万。
- 方法说明 `METHOD_DESIGN_ZH.md` 与代码的两处出入：它写"阶段 B 冻结 LoRA"（代码继续更新）、"纯硬路由"（shared 臂是软门控的对照）。

## D5 执行状态（最小操作专家）

- **结构**：基座 B0（新训的干净 q/v LoRA，秩 8，只有答案损失）一次写完调用；专家 = 同一底座 + 自己的 LoRA，只练「读工具说明与请求、写出指定字段的值」；路由器 = 冒号位置隐状态上的线性头；推理时路由器决定是否把某一格交给专家写（切 LoRA → 写值 → 切回 → 继续）。与旧架构的三处不同：专家看得到请求；专家直接写值（不是一个可读可不读的向量）；推理时只用预测路由。
- **对照与判据**：P0 / P1 / D0 / S1 / E-gold / E-pred 六组，加关掉 / 换错的归因检验；判据 G-E1–G-E4 在设计稿 §七，实现口径的补充在该稿 §十二。
- **代码**（新模块 `repo/operation_expert/`，不改冻结栈）：`b0.py`（基座：训练循环、贪心解码、LoRA 存取与扩秩）、`writer.py`（写值样本、写值训练与单独评测）、`router.py`（冒号位置取特征、线性头、阈值）、`delegate.py`（分派解码与写值时切换 LoRA）、`profile.py`（操作类别判定）、`common.py`（服务器作业共用部分）；服务器作业 `worker_b0.py`（训基座）、`worker_expert.py`（E1 / E2 / S1）、`worker_p1.py`（P1）、`worker_router.py`、`worker_eval.py`（各组端到端评测）。
- **本地脚本**（`output/temp_scripts/`）：`d5_tests.py`（14 项 CPU 测试，全部通过）、`d5_construct.py`（构造数据生成器，带自检）、`d5_targets.py`（按规则量靶子）、`d5_readout.py`（端到端读数与判据）、`d5_plan_*.json`（挂载计划）。
- **数据**（`data/OP17_MINIMAL/`）：`BATTERY.jsonl`（原 116 题小体检集）；`CONSTRUCT_{train,val,sel,test}.jsonl`（五个候选操作 × 四个划分，共 4,068 题；四份的工具与句式互不重叠）；`TARGETS.json`（靶子操作——**定靶前是冒烟用的临时值**）。
- **服务器产物**（`runs/OP17_MINIMAL/`）：`S20270211_B0/`（基座正式训练，GPU 1，19:58 启动）、`S20270211_B0_SMOKE/`（冒烟，通过）、`base_chat_BATTERY.jsonl` / `base_text_BATTERY.jsonl` / `SUMMARY.json`（纯基模在小体检集上）、`RAW_SEL/`（纯基模在构造选靶集上）。权重副本在服务器本地盘 `/tmp/<SERVER_USER>_d5_model`（共享盘当晚极慢；D5 的作业用环境变量 `D5_MODEL` 指过去；**做完要删**）。
- **已出的初步数字**（只是纯基模在小体检集上的，不是选靶依据）：116 题输出全部是合法 JSON，整题正确 41，被考察字段正确 85；最弱的是非整数比例换算 2 / 17、取百分比 3 / 8、小数→百分数 8 / 11；百分数→小数 20 / 20、日期 9 / 9。
- **接下来的顺序**：B0 跑完 → 回收 `FINAL_DEV.jsonl` → `d5_targets.py` 量自然开发集、再用 `minimal_probe.py --configs b0` 量构造选靶集 → 按规则重写 `TARGETS.json` → 第 3 步（E1 / E2 / S1，单独验收，不过就停）→ 第 4 步（P1、路由器、六组 + 关掉 / 换错）→ `d5_readout.py` → 报告、历史、交接页。
- **挂载**：`queue_launch.py --plan <计划>`（计划里的作业可带 `env`，例如 `D5_MODEL`）；挂后用 `queue_status.py --name OP17_MINIMAL --record <记录名>` 确认。

## 已定稿的评估基础（一律使用）

- **评分口径 v2.1**：`repo/operation_pyramid/scoring_v2.py`，规范见 `docs/SCORING_SPEC_ZH.md`。JSON 值等价（数值按值）+ 显式默认值豁免，默认值来源包括 schema `default` 键与 description 里的声明。v1、v2 记录冻结不回写。
- **干净评估面板**：`data/CYCLE3_DATA/DEV_CLEAN.jsonl`（3608/4140）与 `TEST_CLEAN_SEALED.jsonl`（2913/3391，封存未评分）。报告 `docs/D2_CLEAN_PANEL_ZH.md`。**TEST 封存：不评分，也不读 TEST 的 schema。**

## 恢复工作入口

1. **读本目录**：`docs/D5_MINIMAL_EXPERT_DESIGN_ZH.md`（当前实验，§十二是实现口径）→ `docs/D4_RESULTS_ZH.md`（先看"更正记录"）→ `docs/RESEARCH_HISTORY_ZH.md` §二十六–二十九 → `docs/protocols/OPERATION_EXPERTS_PROTOCOL_ZH.md`（最初的设想）→ `docs/P0_CODE_AUDIT_ZH.md` → `docs/P1_EXPERT_MATRIX_ZH.md` → `docs/D3_RESULTS_ZH.md` → `docs/SCORING_SPEC_ZH.md`（§八为 v2.1）→ `docs/D2_CLEAN_PANEL_ZH.md`。
2. **外部反馈归档**：`EXTERNAL_SURVEY2_FEEDBACK_ZH.md`、`EXTERNAL_SURVEY3_FEEDBACK_ZH.md`；2026-12-13 的 D4 审查意见由用户转述，复核结果在历史 §二十八。
3. **代码**：冻结栈 `repo/operation_pyramid/`；I1 `repo/operation_local/`；D4 `repo/operation_bind/`。分析脚本在 `output/temp_scripts/`：`op_profile.py`（按操作细类统计值错误）、`d4_analysis.py`、`d4_extra.py`、`d4_bindstats.py`、`d4_probe.py`、`d4_tests.py`、`queue_launch.py` / `queue_status.py` / `queue_poll.py`、`i1_*.py`、`rescore_v21.py` 等。
4. **数据**：`data/OP16_BIND/`（D4 产物、`D4_ANALYSIS.json`、`D4_EXTRA.json`、`OP_PROFILE.json`）；`data/OP13_MULTI_SEED/`（冻结栈 8 个 run、`RESCORE_V21.json`、`S2027021{1,5}_plain/` 阶段 A 输出）；`data/OP15_I1_LOCAL/`（D3）；`data/CYCLE3_DATA/`。checkpoint（`.pt`）只在服务器。
5. **服务器脚本约定**：训练 / 评测从项目父目录以 `-m` 运行；`/opt/anaconda3/bin/python3`；`PYTHONPATH` 指向 `TokMem_OP7_residual_20261108/deps`。后台启动用 `setsid nohup ... > log 2>&1 < /dev/null &`，随后用独立的 ssh 轮询。
6. **服务器**：`<SERVER_USER>@<SERVER_HOST>:<SERVER_PORT>`；项目目录 `TokMem_OP8_composable_20261110/`。**取卡规则：四卡中任意最多两卡**；挂前复查空闲显存（训练 / 评测 ≥30GB，只读诊断 ≥20GB）。用户其他研究线（ToolCapsule / SchemaDiff）的进程不可触碰。

## 协作与同步

- **GitHub**：公开仓库 `Thankucheems/ToolOpEx`（main）。本地→云端经 `tools/sanitize-filter.sh` 自动脱敏。改过滤规则后 `git add --renormalize docs repo output tools`（显式路径），再用 `git grep --cached` 复核暂存树。
- **推送**：必须带 `HTTPS_PROXY=http://127.0.0.2:7897`；不要用 GitHub 推送保护页上的"unblock"链接。
- **给用户解释时用白话**：用户是智能领域的新手，术语第一次出现要先解释；结论要说明它覆盖什么、不覆盖什么。

## 已知工程瑕疵

- **experts 臂的推理用金标类别**（见事实 10）；要测可部署形态，必须改用路由器预测或另写评测路径。
- **证据定位只覆盖抄写类字段**；变换 / 推断类的"证据"没有标注。
- **评测的"首个值 token"是空格 / 引号 / 括号**，与值内容无关；要看值内容需取值的首个实义 token。
- **评测与诊断都在最终 checkpoint 上**：VAL 只记录，`TRAIN.json` 的 `selected` 不用于评测。
- **`UPDATES.jsonl` 每步的 ce 是单批值**：比较训练取末 500 步均值。
- **`BIND.json` 的范数曾算错**：`repo/operation_bind/bind.py` 已修，D4 产物已重算（旧文件 `BIND_v0.json`）。
- **本地与服务器的 tokenizer 偏移不同**：跨度相关的量只能在服务器上算。
- **服务器端等待循环别用 `pgrep -f` 配裸模式**；`pkill -f` 会杀掉发起命令的远端 shell，按 pid 杀。
- **挂载后必须用 `queue_status.py` 确认 runner 存活**。
- 冻结输出里 `text` 被截到 400 字符；重评历史输出时要知道这一点（阶段 A 有 97% 的输出被截）。
