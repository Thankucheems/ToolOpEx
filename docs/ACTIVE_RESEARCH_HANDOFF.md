# CD 操作专家研究接管入口（2026-12-06 更新·二）

**当前节点**：多种子判定完成（round-7 否定，shared 4/4 全胜）+ 外部二轮反馈已吸收（`docs/EXTERNAL_SURVEY2_FEEDBACK_ZH.md`，取舍见历史文档第十四节）。**已进入 Phase 3 因果诊断**：P0 本地代码审计（无卡）→ P1 Oracle 四格因子实验（有卡，免训练）。

## 状态速览

- **研究主线**：小模型智能体未见工具调用泛化 × 操作专家假设。证据链收束于"专家化损害存在性判断而非值推断"（default_omit +7~11pp、CHA_INCLUSION −8~10pp、infer_* 两臂接近）。
- **第一优先级假说**（外部 AI + 本项目数据共同指向）：训练金标路由 vs 推理预测路由的接口分布偏移——应省略字段被误路由给推断专家 → 编造值。待测指标 P(r̂=infer | r=inclusion_negative)。
- **下一步**：P0 审计五文件（runtime/objective/worker/taxonomy/scoring：存在性解耦、损失分母、随机数流、评分口径）→ P1 在现有 8 checkpoint 跑 Oracle 四格 + 专家交换/关闭 + 路由混淆矩阵 + 存在性 AUROC/Brier（在实际生成字段上）。
- **解读规则（预注册）**：Oracle Route 大幅改善→修路由接口（Scheduled Hard Routing）；Double Oracle 仍不胜共享→专家划分不成立，转负面结果机制化论文线。
- **服务器**：GPU 0/1 空闲；GPU 2/3 留同门。

## 恢复工作入口

1. **读本目录**：`docs/METHOD_DESIGN_ZH.md`（方法+材料+服务器）→ `docs/RESEARCH_HISTORY_ZH.md`（研究脉络，第十三节为最新）→ `docs/protocols/OPERATION_EXPERTS_PROTOCOL_ZH.md` §12.10（本轮记录）
2. **代码**：`repo/operation_pyramid/`（9 文件，与服务器部署版逐字节一致，md5 已核）
3. **提交新实验**：`python -m operation_pyramid.local launch --stage stageB`（队列串行，参考 §12.10 的运行形态）
4. **结果回收**：scp 服务器 `runs/OP13_PYRAMID_V1/S*/` → 本地 `data/` → 判定脚本 `output/temp_scripts/multiseed_full_judgment.py`（改 ARMS 列表即可复用）

## Phase 3 执行计划（已定，见历史文档第十四节）

- **P0（本地无卡）**：审计 runtime.py（存在性通路是否真解耦、专家 KV 跨字段可见性、copy pointer 与 mask 顺序）、objective.py（损失平均分母、稀有类空 batch、梯度实际范数）、worker.py（冻结规则、两臂随机数流是否匹配、梯度裁剪/优化器参数组）、taxonomy.py（存在性/值操作/结构维度混用、类别定义是否依赖训练时才可见的答案）、scoring.py（严格/语义/P1 三口径与训练目标一致性）
- **P1（服务器有卡，免训练）**：现有 8 checkpoint 上：Oracle 四格（A 正常×预测路由 / B 正常×金标路由 / C 金标字段集×预测路由 / D 金标字段集×金标路由）+ Oracle 过滤 + 专家交换/关闭；报告路由 Macro-F1、混淆矩阵、P(r̂=infer|r=inclusion_negative)、存在性 AUROC/AUPRC/Brier（在**实际生成字段**上，非全部 schema 字段）
- **P2+（视 P1 定）**：P4 反事实字段包含对 + 成对排序损失；P5 Scheduled Hard Routing / 低置信度共享回退；完整 grammar 解码（tokenizer-aware，mask 作用 LM+copy 混合分布）
- **红线**：Oracle 结果只作诊断不入正式分数；4140 面板按开发集对待，最终结论需独立家族确认

## 协作与同步

- **GitHub**：公开仓库 `Thankucheems/ToolOpEx`（main 分支）。本地→云端经 git clean/smudge 过滤器**自动脱敏**（`tools/sanitize-filter.sh` + `.gitattributes`）：服务器 IP/端口/用户名、本机路径、数据集内嵌 ghp_ 类 token → 占位符；本地原件永不动。改过滤器规则后需 `git add --renormalize .` 再提交。
- **推送注意**：需 `HTTPS_PROXY=http://127.0.0.2:7897`（环境只配了 HTTP_PROXY，https 会绕过代理直连失败）；gh 已设备授权登录。
- **旧工作树**（迁移源，只读保留）：`C:/Users/<USER>\.codex\worktrees\cd-scope-carrier\TokMem-experiment`

## 已知工程瑕疵（低优先级）

- `worker.py:257` EVALUATION.json 的 FINAL 键覆盖 SELECTED 键（逐题 JSONL 无损，本地可复算，暂不修）
- UPDATES 的 router_acc 为批级抽样估计（跨种子 0.25–1.00 波动，两臂内相同），勿当作稳定属性解读
