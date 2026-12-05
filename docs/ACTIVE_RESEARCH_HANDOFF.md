# CD 操作专家研究接管入口

2026-11-20，OP13 实现完成、pilot 调试收尾后**暂停训练侧**：GPU 被并行线与共享用户占满，用户将在有卡空闲时通知继续。工作树 `C:/Users/<USER>/.codex/worktrees/cd-scope-carrier/TokMem-experiment`，分支 `codex/cd-scope-carrier`。协议 §12.7–12.9。

**并行线背景（用户确认有意双轨）**：codex 侧在 `codex_op13_unified_c1Uldlu0` 跑自建的 op13 实现（run_batch.py + anchor 臂），互不干扰、不可触碰其队列。

**恢复入口（用户通知有卡后）**：
1. `cd side_research && python -m cd_scope_carrier.operation_pyramid.local launch --stage pilot`（远端代码与 DESIGN/PLAN 已同步至最新修复，pilot 直接可跑）；
2. pilot 双臂通过（零增量等值+三相位步进+生成）→ stageA（plain×2 种子，~4800 步/模型）→ stageB（shared+experts×2）；
3. 预算：周期三 30 次未动用；首批 = pilot 0 + stageA 2 + stageB 4。

**OP13 已完成清单**：三区损失（映射表固化于 objective.py 文档串）、四独立专家席位（1.0/1.0/0.5/0.5）、token 级类别无关复制/绑定监督、答案侧字段注入（零标量下与纯 LoRA 逐位等值）、内联分类器 taxonomy.py（15,824 字段与原件零失配）、语义评分器+P1、worker/queue/local 三件套、远端部署与 PLAN 冻结。
**pilot 调试修复记录**（全部入库）：taxonomy 内联解远端依赖、PLAN 元组序列化、部署自引用 sha（两次）、pilot 误触 stageB 门槛、composer dtype 纪律（fp32 内域/边界显式转换，三处）。
**待办（不占卡可做，未获指示暂不动）**：变换来源 span v1.2、BFCL V2 外评适配准备、硬路由事后对比项。

历史速览：OP7 3320 最高 DEV（旧口径）；OP8–OP12 五轮机制链收束（§12.2–12.6）；周期三架构=程序层+学习层基座链+四专家（值推断/值判定/值嵌套/值变换）。
