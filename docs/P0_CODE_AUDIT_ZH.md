# P0 代码与机制审计报告（2026-12-06）

审计对象：`repo/operation_pyramid/` 五文件（与服务器部署版逐字节一致）+ 本地数据复算（无 GPU 推理）。
目的：对照外部二轮反馈（`EXTERNAL_SURVEY2_FEEDBACK_ZH.md` §14-P0 清单）逐项核查，为 P1 Oracle 因子实验提供代码级先验。

## 一、代码级确认的机制事实

### 1.1 路由失配坐实（外部 AI §4.1，"极高"优先级 → 确认）

- **训练**（runtime.py:160-165）：`build_inputs` 把金标类别 `classes`（来自 `item["labels"]`，由 taxonomy 对**金标值**做算术检验产生）传给 `composer_states(..., hard_routing=specialize)` → experts 臂按金标硬路由训练。
- **推理**（runtime.py:191-193）：`composer_states(..., None, hard_routing=_arm=='experts')` → `router_probs.argmax` 预测路由。
- **两臂损失完全相同**（objective.py `item_loss` 无臂分支；worker.py:220 `specialize = arm == "experts"` 是唯一分叉）。**shared 臂不是"无专家"**——它同样持有 3 个值专家+router，只是全程**软门控**（训练=推理一致）。臂间对比实为"软混合 vs 金标硬路由训练 + 预测硬路由推理"。
- **失配是结构性的**：tax 类别定义依赖金标值（如 infer_number/transform 的区分要做 `v/x≈ratio`、`a±b≈v` 等算术检验，taxonomy.py:105-117），而路由头只有 spec+request 嵌入、**值盲**预测。"应省略字段长得可计算"时误路由给 infer 专家 → 值专家替它编值 → 过度补全。与 default_omit +7~11pp、错字段 +23%、CHA_INCLUSION −8~10pp 的观测链吻合。

### 1.2 存在性通路零生成控制权（外部 AI §2.1 → 确认）

`presence_logits`（runtime.py:68-72）只产出 `inclusion_probs`；在 `generate` 中唯一用途是可选的 PVE-Mask（pve_threshold）。**原始生成（无掩码）完全不使用存在性预测**——它既不 gate 生成头，也不影响路由。round-7"原始分数改善"与独立通路无因果通路可言（只能来自间接耦合或训练轨迹变化）。

### 1.3 存在性头输入 = 全局请求均值（外部 AI §2.2 → 确认）

runtime.py:71：`presence_context(request_embeddings.mean(0))`——每个字段共享同一请求摘要，无字段-证据对齐。

### 1.4 梯度耦合三通道（外部 AI §6.3/2.1 → 部分确认）

1. **全局梯度裁剪**（objective.py:184）：`clip_grad_norm_` 覆盖全部可训练参数（LoRA+Composer 全部头）→ 存在性梯度与值梯度共享裁剪预算，"独立通路"并非梯度独立。
2. **跨字段注意力**（runtime.py:168）：全部字段 composer 态作为虚拟前缀拼接后过 Llama → 字段 A 的损失可经注意力流向字段 B 的专家残差（硬路由≠梯度隔离，需 P1 实测梯度矩阵定量）。
3. **单一优化器参数组**：LoRA 与 Composer 同 lr 同 weight_decay（LoRA+ 的 a/b 差异化学习率未实现）。

### 1.5 随机数流真相（重要新发现）

runtime.py:120：`torch.manual_seed(20261120)` 在 **Composer 构造前**设置 → **两臂、全部种子的 Composer 初始化逐位相同**；阶段 B 的 LoRA 从阶段 A checkpoint 加载（worker.py:173-175）；无 dropout 模块。

⇒ **阶段 B 的"种子"实际只控制数据顺序**（`schedule(train, seed)`）+ GPU 非确定性。多种子实验中 experts 臂 2.61pp 的极差 = **纯训练顺序敏感性**（初始化恒同）。外部 AI §7.2 的 Init×Order 交叉设计里，Init 轴在本代码中已退化——方差来源已被我们的 4 种子实验直接定位为 Order。

### 1.6 PVE-Mask 三重缺陷（外部 AI §3 → 确认并加重）

1. **只屏蔽字段名首 token**（runtime.py:199-212，含 `{"`/`,"`/`"` 三种前缀变体的首 token）：当前缀共享时无法表达集合约束（屏蔽 `loan_term` 首 token 可能连坐 `loan_amount`，反之放行则拦不住）。
2. **新发现 bug——mask 与 copy 机制相互踩踏**（runtime.py:224-242）：解码顺序为 ①LM logits argmax → ②若 copy_mix≠0 则用 `(1-w)·p_LM + w·p_copy` 混合分布重选 → ③PVE-Mask 将**纯 LM logits** 置 -inf 后重新 argmax。③直接丢弃②的混合选择，且 mask 从不作用于 copy 分布。copy_mix≈0.073 时影响有限，但机制上两约束系统互不知晓。
3. **边界检测脆弱**：`decode(generated[-4:]).rstrip()` 判断是否处于字段名起点，长字段名/特殊 token 下易漏判误判。

⇒ PVE 三连败只能归因为"**首 token 黑名单 + 脏实现**"的失败，不构成对字段集约束解码的否证（与外部 AI 判断一致）。

## 二、损失与监督审计（objective.py / items.py）

| 检查项 | 结论 |
| --- | --- |
| 存在性标签 vs 评分口径 | **不一致（确认外部 AI §5.5）**：inclusion 标签 filled=金标显式填写（含显式默认值=1）；评分器却把"显式默认值≡省略"且 P1 会剥掉显式默认填充。模型学的是 APIGen 教师的填写风格，而非语义必要性 |
| 稀有类空 batch | `expert_loss` 槽位无样本时=0，无 NaN 跳变；但槽位均值=该专家自己 token 的均值 CE → 单字段样本与十字段样本同权重（外部 AI §6.2 的高方差担忧成立，程度待实测） |
| 损失归一化 | router CE 按类权重加权后逐字段均值；inclusion BCE 全 schema 字段均值；主 CE 逐 token；跨损失量纲不同且仅靠权重系数对齐（外部 AI §6.1 成立） |
| DDP | 不适用——单卡逐 item forward/backward 累积（batch=8 项/步） |
| 金标泄漏 | 推理输入无金标 ✓（labels 仅进损失；generate 不读 labels） |
| P1 口径 | "原始分"= P1（schema 过滤+剥显式默认）后的语义分；`semantic_raw`（P1 前）在 JSONL 同时留档 ✓ 口径可分 |

## 三、存在性头质量实测（本地复算 8 run × 4140 DEV；脚本 `output/temp_scripts/presence_quality.py`）

| 指标 | shared（4 种子） | experts（4 种子） |
| --- | --- | --- |
| AUROC（全部 schema 字段） | 0.8913–0.8919 | 0.8907–0.8914 |
| AUROC（**实际生成字段**/困难负例） | 0.832–0.842 | 0.849–0.861 |
| Brier（生成字段） | 0.042–0.046 | 0.050–0.063 |
| 阈值 0.7 误杀正确字段 | 7.8–8.6% | 7.9–8.8% |
| 阈值 0.7 漏放编造字段 | 62–71% | 57–63% |
| 生成字段的值全对率 | 93.9–94.3% | 93.3–94.2% |

**结论**：
1. 独立通路**修复了判别力**（round-6 耦合头 experts 臂 gap 仅 0.019 近乎崩溃 → 现 AUROC 0.89，两臂一致）——这一架构组件本身是成功的；
2. 但**校准/决策质量差**（0.7 阈值：杀 8% 正确、漏 60%+ 编造）+ **无生成控制权** → 作为后置过滤器必然净有害（与实测 mask_semantic 下降一致）；
3. **值生成质量高（94%）而失败集中于包含决策**——用存在性预测做**计划**（FPVE 的 P(S|X) 分解）而非过滤器，是数据支持的方向；
4. experts 的 gen-Brier 略差于 shared（0.050-0.063 vs 0.042-0.046）——困难负例上校准更差，与其编造倾向一致。

## 四、对后续步骤的指向

- **P1 四格解读更新**：C/D 格（金标字段集）测的是"修好包含决策后的上界"——本地数据显示值准确率 94%，若包含决策修好，理论上限可观；B 格（金标路由）测"修好路由接口后的上界"。两者相乘即 D 格。
- **P4（存在性改造）获得最强数据支持**：判别力已在（0.89），缺的是控制权与证据对齐（req_mean→cross-attn）+ 反事实监督。
- **P5（scheduled routing）**：待 P1-B 结果。
- **修复清单（若进 round-8）**：PVE-Mask 重写（作用于混合分布+完整前缀约束）或直接废弃转 FPVE；EVALUATION.json 键覆盖小修（worker.py:257-263）；LoRA+ 学习率（低优先）。

## 五、审计结论汇总表

| 外部 AI 假说 | 代码级判定 |
| --- | --- |
| 金标/预测路由失配 | **坐实**（1.1），且为结构性（类别定义值盲不可预测） |
| 存在性通路无控制权 | **坐实**（1.2） |
| req_mean 表示不足 | **坐实**（1.3），但判别力尚可（AUROC 0.89），问题在校准与用途 |
| PVE-Mask 实现不完整 | **坐实并加重**（1.6：另有 mask/copy 踩踏 bug） |
| copy 指针绕过 mask | 反向形式成立：mask 重选丢弃 copy 选择、且不约束 copy 分布 |
| 硬路由≠梯度隔离 | 机制上成立（1.4），定量待 P1 梯度矩阵 |
| 随机性未拆分 | **已被推翻一半**：初始化恒同（seed 20261120 固定），种子=纯数据顺序 → 方差已定位为 Order 敏感性 |
| 损失系数≠训练强度 | 成立（归一化口径不一，2） |
| 存在性标签 vs 评分口径不一致 | **坐实**（2） |
| DDP 归一化风险 | 不适用（单卡） |

## 六、P1 先行结果：路由器在未见家族上退化（2026-12-06 补，种子 20270211 双臂，4140×全 schema 字段）

| 指标 | shared | experts |
| --- | --- | --- |
| 总准确率 | 0.662 | 0.657 |
| Macro-F1 | 0.617 | 0.597 |
| infer_symbol / infer_number / transform 召回 | **0.0 / 0.0 / 0.0** | **0.0 / 0.0 / 0.0** |
| inclusion_negative 召回（精确率） | 0.086（P=0.79） | 0.054（P=0.96） |
| nested_structure P/R | 0.99 / 0.88 | 0.99 / 0.87 |
| P(pred∈infer \| gold=inclusion_negative) | **0.0** | **0.0** |

**结论（改写问题定义）**：
1. **值/变换专家在推理时从未激活**——experts 臂测试时实为"裸基座 + 少量自信省略字段上的 inclusion 专家残差"，与训练态（金标路由、专家全开）是两个架构。臂间 47-127 题差距在"专家基本不在场"的情况下产生，说明差距另有来源（训练时专家残差对基座的塑形 + inclusion 专家/门控差异）。
2. **外部 AI 的编造机制被否证**：P(incl→infer)=0，编造不来自"省略字段误入推断专家"。
3. **路由任务部分病态**：infer/transform 类别由金标值与查询数字的算术关系定义（taxonomy.py:105-117），从 spec+request 值盲不可判定；路由器学到的只是"结构可见的类"（nested 高分）与多数类基线。训练时 router_acc 0.75-1.0 是分布内记忆，未见家族上塌缩到多数类——与 round-6 存在性头塌缩同签名。
4. **对 cell B 的预期反转**：金标路由将首次在推理时激活 infer/transform 专家。若 B ≥ shared → 瓶颈在路由泛化（接口问题），专家假说复活；若 B 更差 → 激活即有害（划分问题），负面结果线坐实。两种结果都是可写的机制结论。
