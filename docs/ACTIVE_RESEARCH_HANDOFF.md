# CD 操作专家研究接管入口（2026-12-06 更新）

**当前节点**：OP13 多种子判定完成——round-7 形态（值专家+独立存在通路）被否定（shared 4/4 全胜，平均 −83.5 题）。**阻塞等待：外部 AI 对 PHASE2 五问的调研反馈**，反馈到位后从四个选项中决策下一步。

## 状态速览

- **研究主线**：小模型智能体未见工具调用泛化 × 操作专家假设。七轮对照 + PVE 干预 + 4 种子复检，全部完成；当前证据链收束于"专家化损害存在性判断而非值推断"。
- **最新结果**：`data/OP13_MULTI_SEED/RESULTS_ZH.md`（判定明细 FULL_JUDGMENT_V2.json；8 任务原始产物 46MB 同目录）
- **等待事项**：外部 AI 反馈（对应 `docs/PHASE2_RESEARCH_PROBLEM_ZH.md` 五问）
- **服务器**：GPU 0/1 已空闲（多种子队列 12-06 05:31 结束，进程清零）；GPU 2/3 照例留给同门

## 恢复工作入口

1. **读本目录**：`docs/METHOD_DESIGN_ZH.md`（方法+材料+服务器）→ `docs/RESEARCH_HISTORY_ZH.md`（研究脉络，第十三节为最新）→ `docs/protocols/OPERATION_EXPERTS_PROTOCOL_ZH.md` §12.10（本轮记录）
2. **代码**：`repo/operation_pyramid/`（9 文件，与服务器部署版逐字节一致，md5 已核）
3. **提交新实验**：`python -m operation_pyramid.local launch --stage stageB`（队列串行，参考 §12.10 的运行形态）
4. **结果回收**：scp 服务器 `runs/OP13_PYRAMID_V1/S*/` → 本地 `data/` → 判定脚本 `output/temp_scripts/multiseed_full_judgment.py`（改 ARMS 列表即可复用）

## 待决策四选项（外部反馈后定，详见 RESULTS_ZH.md 第四节）

a) 存在性归零消融（experts 只管值，包含判定交回共享通路）
b) 编造定向惩罚（L_incl 上调 / over-completion 加权）
c) 负面结果机制化（为何值专家化损害存在性；PVE 数据已有基础）
d) 补训 4 个独立 stage A 底座再判定（~2 天 GPU）

## 协作与同步

- **GitHub**：公开仓库 `Thankucheems/ToolOpEx`（main 分支）。本地→云端经 git clean/smudge 过滤器**自动脱敏**（`tools/sanitize-filter.sh` + `.gitattributes`）：服务器 IP/端口/用户名、本机路径、数据集内嵌 ghp_ 类 token → 占位符；本地原件永不动。改过滤器规则后需 `git add --renormalize .` 再提交。
- **推送注意**：需 `HTTPS_PROXY=http://127.0.0.2:7897`（环境只配了 HTTP_PROXY，https 会绕过代理直连失败）；gh 已设备授权登录。
- **旧工作树**（迁移源，只读保留）：`C:/Users/<USER>\.codex\worktrees\cd-scope-carrier\TokMem-experiment`

## 已知工程瑕疵（低优先级）

- `worker.py:257` EVALUATION.json 的 FINAL 键覆盖 SELECTED 键（逐题 JSONL 无损，本地可复算，暂不修）
- UPDATES 的 router_acc 为批级抽样估计（跨种子 0.25–1.00 波动，两臂内相同），勿当作稳定属性解读
