# 参数操作专家方法：设计细节与资源说明

> 本文档为方法本体的完整参考，面向新会话快速理解架构、数据与基础设施。

## 一、研究任务

给定工具 schema + 用户请求，在固定 Llama-3.2-3B 底座上单次直接生成完整 JSON 参数调用。检验跨工具的"值操作专家"能否在适配训练未见的工具家族上提高原生完整调用准确率。

## 二、架构设计（PyramidComposer）

### 2.1 组件总览

```
输入：工具 schema 序列化 + 用户请求
  ↓
字段状态编码器 field_encode(spec_embeddings)
  每字段 → 隐向量 [n_fields, 3072]
  ↓
绑定注意力 evidence(field_states, request)
  字段 query 对请求 token 做 cross-attention
  ↓                          ↘
值专家通路（硬路由）             独立存在性通路
  infer/inclusion/transform      presence_encode + presence_context
  按字段类别硬选一个              → inclusion_head → 存在概率
  输出残差变换                    （梯度与值通路完全隔离）
  ↓
字段前缀 token（虚拟 token 进入 KV 注意力）
  ↓
生成头 + 复制指针（copy_mix 混合 LM 分布与请求 token 复制分布）
```

### 2.2 底座

- 冻结 Llama-3.2-3B-Instruct（bf16）
- 可训练 q/v LoRA（rank 8，~2.3M 参数）
- 阶段 A 训练 LoRA（纯底座适配），阶段 B 训练 composer（加载阶段 A 权重后冻结）

### 2.3 值专家

| 专家 | 覆盖类别 | 说明 |
|---|---|---|
| infer | infer_symbol, infer_number | 言语→API 翻译、数值推断 |
| inclusion | inclusion_negative | 字段省略判定 |
| transform | transform | 日期/百分号/单位/序列化变换 |
| （无专家） | base_copy, nested_structure | 纯基座链处理，不受专家干扰 |

路由方式：**纯硬路由**（训练按金标类别硬选、推理按路由头 argmax）。base_copy 和 nested 字段没有分配专家——它们走纯基座链。

### 2.4 独立存在性通路

包含头有**自己的编码器**（`presence_encode` + `presence_context`），不经过值专家的残差变换。梯度与答案 CE 完全隔离——答案 CE 的梯度物理上无法到达这个通路。

这是为解决"值专家特化挤出存在性信息"问题而设计的（详见研究历史文档）。

### 2.5 复制指针

答案 token 位置上混合两个分布：
- LM 分布（模型自身生成）
- 复制分布（指向请求 token 的 softmax 分布）
- 混合权重 = sigmoid(copy_gate) × copy_mix

复制对齐监督：答案 token 与请求中对应 span 的 token ID 一致时，获得直接监督。

## 三、损失函数（三区结构）

```python
L = L_ans                                              # 任务端到端
  + w_base(phase) · [0.5·L_bind + 0.5·L_copy]         # 基座链执行区
  + w_route(phase) · [1.0·L_router]                   # 路由接口区
  + w_exp(phase) · [1.0·L_inclusion + 1.0·L_infer     # 四专家区
                   + 0.5·L_nested + 0.5·L_transform]

w_base = w_route = 0.20/0.15/0.10  （相位 1→2→3 衰减）
w_exp = 1.00/0.50/0.25             （专家早期加倍）
```

| 损失项 | 监督内容 | 代码位置 |
|---|---|---|
| L_ans | 答案 token CE | objective.py `item_loss` |
| L_bind | 绑定注意力在可信 span 上的质量 | objective.py `bind_loss` |
| L_copy | 复制指针目标 CE + 激活 BCE | objective.py `copy_align_loss` |
| L_router | 六类动作分类 CE（全部 schema 字段） | objective.py `router_loss` |
| L_inclusion | 字段填/不填 BCE（独立通路） | objective.py `inclusion_loss` |
| L_infer | 推断类字段值 token 均值 CE | objective.py `expert_loss` slots["infer"] |
| L_transform | 变换类字段值 token 均值 CE | objective.py `expert_loss` slots["transform"] |

设计原则：**三区一一映射架构**，四专家席位独立、共现不变（无跨专家均值）。

## 四、数据

### 4.1 数据源与划分

- 来源：Salesforce xlam-function-calling-60k（HF 公开集，ModelScope 镜像获取）
- 筛选：单调用、单工具行，去重后 26,148 条
- 家族定义：被调用工具的名称
- 划分：按家族 70/15/15 → TRAIN 19,285 / DEV 4,140 / TEST 3,391
- 家族隔离断言：TRAIN/DEV/TEST 之间零家族重叠

### 4.2 训练材料

自然底座（TRAIN 全量）+ 构造视图 563 条：

| 构造类型 | 数量 | 示例 |
|---|---:|---|
| dateswap | 273 | `2023-04-15` ↔ `April 15, 2023`（金标不变） |
| pctswap | 259 | `2%` ↔ `0.02`（金标不变） |
| nestmerge | 31 | 同工具两条查询合并为平行列表 |

全部构造以自然查询为底座、最小编辑，经解析回验（`cycle3_material.py`）。

### 4.3 监督标签（全部文本自动导出）

| 标签 | 来源 | 用途 |
|---|---|---|
| 动作类别（六类） | taxonomy.py 分类器 | 路由头 CE + 专家路由 |
| 值 span 位置 | 正则/数值匹配 | 绑定注意力监督 |
| 复制对齐位置 | 答案 token ↔ 请求 token ID 匹配 | 复制指针激活监督 |
| 包含判定（填/不填） | 金标有无该字段 | 独立存在性头 BCE |
| 变换算子 | 分类器检测 | 变换专家 CE |

### 4.4 专化训练语料样例

**推断-符号类**（infer_symbol，占比 10.7%）：
```
查询: "List titles originally aired on networks '1' and '8', released after 2010,
       sorted by release date in descending order."
金标: {"sort_by": "release_date_desc", "network_ids": "1,8", "release_date_start": "20110101"}
标签: sort_by→infer_symbol, network_ids→transform, release_date_start→infer_number
```

**推断-数值类**（infer_number，占比 3.4%）：
```
查询: "Is apple.com available in the Wayback Machine on September 9, 2015?"
金标: {"timestamp": "20150909"}
标签: timestamp→infer_number（日期需推断为 YYYYMMDD 格式）
```

**变换类**（transform，占比 2.6%）：
```
查询: "Future value of 2000 dollars at 2% for 8 years?"
金标: {"annual_interest_rate": "0.02", ...}
标签: annual_interest_rate→transform（2% 需转换为 0.02）
```

**包含判定负例**（inclusion_negative）：
```
查询: "I need to find the cheapest condominiums in Tampa, starting from the 20th listing."
schema 有: limit(默认50), price_max(默认250000), sort, offset
金标: {"city": "Tampa", "offset": 20, "sort": "PRICE_LOW"}
标签: limit→inclusion_negative, price_max→inclusion_negative（用户未要求，不应填）
```

## 五、评估

### 5.1 评分口径

**语义口径（主判据）**：显式填 schema 缺省值 ≡ 不填该字段（双向豁免），其余字段值精确匹配。
**严格口径（敏感性附注）**：参数逐项精确匹配。
**程序层 P1**：schema 字段过滤 + 缺省规范化（保守后处理）。

### 5.2 评估面板

| 面板 | 题数 | 用途 |
|---|---:|---|
| DEV-NAT | 4,140 | 自然主面板（总分+逐类错误率） |
| CHA-INCLUSION | 588 | 值判定挑战 |
| CHA-INFER-SYM | 516 | 推断-符号挑战 |
| CHA-INFER-NUM | 224 | 推断-数值挑战 |
| CHA-NEST | 600 | 嵌套结构挑战 |
| CHA-TRANSFORM | 322 | 变换挑战 |
| TEST | 3,391 | 一次性最终报告 |

## 六、服务器计算资源

### 6.1 连接信息

```
Host: <SERVER_USER>@<SERVER_HOST>
Port: <SERVER_PORT>
认证: SSH 密钥（BatchMode）
```

### 6.2 GPU 资源

- 服务器名：sutai
- 4× 48GB GPU（49,140 MiB / 卡）
- 多个账户共享，使用前需检查实际余量
- 当前本线使用 GPU 0/1，GPU 2/3 留给同门

### 6.3 远端路径

```
远端根: /user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110
  ├── operation_pyramid/          # 方法代码（部署件）
  ├── runs/OP13_PYRAMID_V1/       # 实验运行目录
  └── runs/CYCLE3_DATA_V1/        # 数据文件

Python 环境: /opt/anaconda3/bin/python
依赖路径: /user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP7_residual_20261108/deps
底座模型: /user_home/<SERVER_USER>/.cache/modelscope/hub/models/LLM-Research/Llama-3___2-3B-Instruct
```

### 6.4 部署流程

```bash
# 本地推送（同步代码 + DESIGN sha + prepare + 清理 + 启动）
python /c/Users/<USER>/.codex/tmp/zcode_takeover/op13_push.py <stage>

# 手动启动
cd side_research && python -m cd_scope_carrier.operation_pyramid.local launch --stage <stage>

# 回收
python -m cd_scope_carrier.operation_pyramid.local wait --stage <stage>
```

### 6.5 使用约定

- 四卡有余量均可安排任务，启动前检查实际余量
- 不操作其他账户服务
- 训练提交后台 + 一次启动核验 + 更新协议交接 + 结束本轮
- 后台轮询静默等待完成收据（不前台 sleep）

## 七、代码入口（新目录结构）

```
ToolOpEx/
├── repo/operation_pyramid/
│   ├── runtime.py       # 架构定义（PyramidComposer、LoRA、生成函数）
│   ├── objective.py     # 三区损失函数
│   ├── worker.py        # 训练循环与评测
│   ├── items.py         # 数据流水线（条目构建、标签生成）
│   ├── taxonomy.py      # 动作分类器（冻结版本）
│   ├── scoring.py       # 语义评分器 + P1 程序层
│   ├── queue.py         # 任务调度
│   └── local.py         # 远程部署与驱动
├── docs/                # 本文档及研究历史文档
├── data/                # 数据划分与关键实验结果
└── output/              # 临时脚本与中间产物
```
