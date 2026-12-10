# D3 设计与就绪状态：I1 字段局部条件前缀（2026-12-10）

**状态：代码、测试、挂载器已部署到服务器，尚未启动**——挂载前复查 GPU 0/1 仅剩 3.4 / 2.8GB，按约定停住等待空闲信号。启动只需一条命令（见 §五）。

## 一、要回答的问题

P1/P2 及 D2 的四次独立确认表明：**"残差嵌入值专家 + 全局前缀"这一形态对值质量没有贡献**——即使包含决策完美、金标可推，硬路由专家在自己覆盖的类别上仍与软门控持平。按研究方针，这证伪的是实现形态而非假设初衷。下一步要区分两种解释：

- (a) 专家算出的信息**根本没到达生成位置**（全局前缀放在 prompt 之前，与正在生成的值隔着整段 prompt，且冒号后的首个值 token 只由局部上下文决定）；
- (b) 信息到达了，但对预测没有用。

I1 就是把 (a) 变成可检验的实验：把字段的 composer 状态向量**插到该字段自己的 `"key":` 之后**，并且让首个值 token **只能**从这个"读过状态"的位置预测。

## 二、机制

记答案 token 为 a_0..a_{n-1}。对每个属于 schema 的金标字段 f，找到其冒号所在的 token a_t（"冒号 token"），在它之后插入一个额外位置，输入为 f 的 composer 状态向量。

| | 训练（teacher forcing） | 推理（逐步注入） |
|---|---|---|
| 序列 | `[prompt, a_0, a_1, …, a_t, state_f, a_{t+1}, …]` | 生成到 a_t 后，把 state_f 作为下一步的输入喂入 KV 缓存，再从该步的 logits 采样 a_{t+1} |
| 首个值 token a_{t+1} | 由 **state 位置**的 hidden 预测；冒号 token 位置的 logits **不计损失** | 由 state 位置的 logits 采样；冒号位置的 logits 弃用 |
| 其余 token | 由前一个 token 位置的 hidden 预测（标准） | 同标准自回归 |

冒号位置不计损失是关键：若它也受监督，模型无需读状态即可预测首个值 token，状态就可能被忽略。现在的设计让"用状态"成为降低损失的最短路径。

**全局前缀在 I1 中移除**，以隔离局部机制；包含决策仍由答案 CE 从 prompt 学出（与 A 格相同）。

**单位规则之外的一个实现细节**：Llama-3 tokenizer 的 `offset_mapping` 是零宽的 `(start, start)`，且顶层键的识别在 UTF-8 字节缓冲上进行（对生成中的残缺多字节字符稳健）。训练侧的槽位计算与推理侧的键跟踪器共用 `operation_local/layout.py` 的同一条规则。

## 三、实现与测试

代码（**不改动冻结的 `operation_pyramid`**，九个文件指纹与服务器一致）：

| 文件 | 内容 |
|---|---|
| `repo/operation_local/layout.py` | 纯 Python：顶层键扫描、冒号槽位、推理侧键跟踪、位置映射 |
| `repo/operation_local/local.py` | I1 训练前向、损失（复用冻结的三区损失各项）、注入式解码、四种干预模式 |
| `repo/operation_local/worker_local.py` | 训练循环（复用冻结 worker 的调度/学习率/检查点/VAL 选择/stage-A LoRA 加载）、预检、五格评测 |
| `output/temp_scripts/i1_launch.py` | 服务器端挂载器：只用 GPU 0/1，挂载前复查空闲显存，每卡一个串行 runner |
| `output/temp_scripts/i1_local_tests.py` | CPU 测试（真实 tokenizer + 小型随机 Llama） |
| `output/temp_scripts/i1_worker_smoke.py` | CPU 冒烟：训练循环/检查点/验证/五格评测全链路 |

**CPU 测试结果（本地 transformers 4.41 / 服务器 transformers 5.0，数值一致，全部通过）**：

| 测试 | 内容 | 结果 |
|---|---|---|
| T1 布局覆盖 | DEV 全量 + TRAIN 4000：每个 schema 内金标字段恰有一个槽位 | 8140 题、16036 槽位，0 失配；槽位 token 全部以冒号结尾（无跨冒号 token） |
| T2 训练/推理奇偶 | 用推理侧键跟踪器在金标 token 序列上重放，注入序列须等于训练槽位 | 8140 题，0 失配 |
| T3 位置算术 | 每个答案 token 恰有一个预测位；无槽位时退化为基线对齐 | 通过 |
| T4 前向奇偶 | teacher forcing 的 packed logits ≡ 逐步解码（KV 缓存 + 注入）在金标路径上的 logits | 最大绝对差 3e-7 |
| T5 损失与梯度 | 损失有限；梯度经状态流向 composer 与专家 | 软门控下 3 个专家全部收到梯度；硬路由下仅金标类别所属专家收到 |
| T6 干预有效性 | 注入之前各模式 logits 完全一致；注入之后 local 与 zero/perm/none 分离 | 前 0.0；后 0.70–0.73 |

T4 抓到过一个真 bug：`build_inputs` 最初把答案 token 的**下标**当成 token id 去查嵌入（训练喂垃圾、推理喂真 token）。这正是前向奇偶测试要防的失配，已修复。

**服务器 CPU 冒烟**：worker 全链路（3 步训练 → 检查点 → 验证 → L/Z/P/N/O 五格）跑通；挂载器 dry-run 正确报告 GPU 0/1 空闲 3425 / 2817 MiB、无合格显卡。

**尚未做的**：真实 3B 模型上的 GPU 预检（bf16 下 teacher forcing 与逐步解码的 argmax 一致率）——每个 run 启动时自动执行，不过则该 run 以非零码退出、不产生评测。

## 四、实验设计

**Run**：2 种子（20270211、20270225）× 2 臂（shared 软门控 / experts 金标硬路由），每个都从对应种子的 stage-A LoRA 出发，调度、步数、损失权重与冻结 OP13 完全相同，只换布局。

**评测格**（均用 v2 口径，回收后同时在全量 DEV 与干净面板上分析）：

| 格 | 含义 | 回答什么 |
|---|---|---|
| **L** | 正常注入的自由生成 | I1 的端到端效果；对照现有 F 格（训练一致的全局前缀） |
| **O** | 金标计划约束 + 正常注入 | 完美包含下的值质量上限；对照现有 O 格 |
| Z | 注入零向量 | 模型是否读取状态（干预） |
| P | 注入错位字段的状态 | 同上，且检验是否按字段读 |
| N | 不注入 | 同上（冒号位置的 logits 从未受监督，预期明显下降） |

- 第一个种子跑 L/Z/P/N/O，第二个种子只跑 L/O（干预格用于确认机制，不需要多种子）。
- **判读**：若 L 相对 F 无提升，而 Z/P/N 相对 L 明显下降 → 信息被读取但无用，解释 (b) 成立，"专家残差表达"这条路可以放下，转向包含决策或其他信息源；若 Z/P/N 与 L 无差 → 状态被忽略，需要更强的到达机制；若 L 提升、且 experts 臂在 infer/transform 类上超过 shared → 假设得到支持。
- O 格在干净面板上给出"局部条件前缀能否抬高 95.9% 的上限"。

**预算**：训练约 2.5h/run，自由生成一格约 33min、O 格约 40min（P2 实测）。两卡并行约 9.5h 墙钟（约 19 GPU·h）；单卡约 19h。显存需求按挂载器阈值 30GB/卡。

## 五、启动方式

```bash
# 服务器上；挂载器自己复查 GPU 0/1 空闲显存，不足则退出码 3 且不启动
/opt/anaconda3/bin/python3 /user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110/i1_launch.py
# 只看资源判断：加 --dry-run
```

产物在 `runs/OP15_I1_LOCAL/S{seed}_{arm}/`：`PREFLIGHT.json`、`TRAIN.json`、`UPDATES.jsonl`、`checkpoint_*.pt`、`{L,Z,P,N,O}_DEV.jsonl`、`EVALUATION.json`、`EXIT.json`；日志在 `runs/OP15_I1_LOCAL/logs/`。回收后用 `clean_panel_rescore.py` 的同一套口径在干净面板上重评。
