# D5 值专家语料的标注说明（转交版）

> 写于 2026-12-16。本文交代"D5 实验里两个值专家的训练语料是怎么做出来的"，连同数据样例和规则代码，供别的研究者 / AI 参考。
> 本文只讲**语料与标注**，不讲 D5 的实验结论（包内另附 `D5_RESULTS_ZH.md` 作背景阅读）。
> `code/` 里是训练时实际运行的规则代码（仓库提交 c5bcafb 时的版本）。按它导出的样本数与服务器训练日志逐项一致（§五）。

## 〇、一页摘要

**值专家的语料是在 xlam-60k 原集上打标签得来的吗？——一半是。**

| 来源 | 是什么 | 操作标签从哪来 | 进入专家语料的写值样本 |
|:-------|:------------------------|:---------------------------------|:------------------|
| 自然数据 | `xlam_function_calling_60k` 里本项目划作训练的 19,848 题 | **规则打标签**：比较"金标值"与"请求原文"，判断这个值是抄来的还是算出来的 | 单位换算 267 条、百分数换算 720 条 |
| 构造数据 | 自己写的生成器合成的 1,968 道题（工具是虚构的） | **生成时即确定**，不需要事后打标签 | 单位换算 432 条、百分数换算 384 条 |

- 标签全部由写在代码里的文本规则给出，没有人工标注，也没有用大模型标注。
- 规则只看三样东西：金标值、该字段的说明、请求原文。所以**标签依赖金标答案**——能用来做训练监督、事后统计和"给定正确答案时的诊断"，不能直接当作推理时的路由信号。
- 规则标签的可靠程度因操作而异（§三第 7 小节）：百分数换算、日期重排、改大小写的标签基本可信；**单位换算和两数四则的标签大部分是巧合**（267 条"单位换算"里真换算估计不到两成；424 条"两数四则"里约四分之一可信）。要精确的操作监督，请用构造数据，或先对自然标签做复核。
- 每个字段只有一个标签，按规则的先后取第一个命中的。一个值同时能由几种方式得到时，只记下最先命中的那种。

## 一、几个词

| 词 | 意思 |
|:-------------|:--------------------------------------------------|
| 工具调用 | 模型看到"一个工具的说明 + 用户请求"后，写出调用这个工具的参数（一段 JSON） |
| 金标 | 数据集自带的标准答案，即那条正确的调用 |
| 字段 | 调用里的一个参数，如 `"page": 2` 中的 `page` |
| 标量字段 | 值是一个数、一个字符串、布尔或 null 的字段（列表、对象不算） |
| 工具家族 | 同一个工具的几个版本（名字相近、参数略有差别）。训练与验证按家族分开，避免两边出现同一个工具 |
| 写值 | 只写一个字段的值：输入工具说明、全部参数、请求和一句"只写出参数 X 的值"，输出值本身 |
| 值专家 | 只练"写值"的小模块（LoRA，挂在基座模型上）；D5 有两个：E1 管单位换算，E2 管百分数与小数互转 |

## 二、这份语料是给谁用的

D5 想检验："把'写参数值'这件事按操作类型拆给不同的小模块，会不会比一个模块全包更好。"要训练这样的专家，就得知道训练集里**哪些字段属于哪种操作**。

- 自然数据（xlam-60k）只有金标调用，没有"这个值是怎么来的"这种标签，所以需要打标签（§三）。
- 自然数据里目标操作的字段很少，而且标签有噪声（§三第 7 小节），所以另外合成了一批题目，操作类别在生成时就定好（§四）。

打完标签之后，每条样本被整理成"写值样本"的统一格式（§五），专家就在这个格式上训练。

## 三、自然数据：怎么在 xlam-60k 上打标签

### 1. 标注对象

数据文件每行是一道题：`query`（请求原文）、`tool`（工具名、说明、每个参数的类型与说明）、`arguments`（金标调用）。标注的对象是**金标调用里的每个标量字段**，问的是：**这个字段的金标值，相对请求原文，属于哪种操作？**

19,848 题共有 37,067 个标量金标字段，每个字段打三层标签（下面 2–4 小节）。

### 2. 第一层：冻结标注器的细类（`taxonomy.classify`）

这套规则是项目早期写好并冻结的（更早的实验都用它产出标签，改动会使旧结果作废），D5 原样调用，没有修改。按下面的顺序判断，取第一个成立的：

```python
qnums = 请求里按出现顺序取出的全部数字（正则 -?\d[\d,]*\.?\d*，去掉千分位逗号）

if 金标值是 None / "" / "null":                           → omit_null
if 金标值是布尔:                                            → bool_choice
if 字段说明里有 enum 且金标是其中列出的字符串值:            → enum_choice
if 金标值是数字，或"长得像数字的字符串"（如 "10000"、"0.45"）:
    v = float(金标值)
    if 请求里有某个数与 v 相等（相对误差 ≤ 1e-9）:            → numeric_copy
    if 金标值是日期文本，且与请求里出现的某个日期同一天:        → date_reformat
    if 有请求里的数 x ≠ 0 和比例表里的比例 r，使 |v/x| 与 r 的相对差 < 0.002:
                                                           → unit_convert
    if 有请求里的两个数 a、b（可以相同）和一种四则运算（+、−、b−a、×、÷），
       使运算结果与 v 的差 ≤ 0.002 × max(1, |v|):             → computed_pair
    否则:                                                   → numeric_other
if 金标值是非空字符串:
    if 金标值小写后、作为一个完整单词出现在请求里（不分大小写）: → case_variant_copy
    elif 金标值小写是请求的子串:                              → partial_copy
    else:                                                   → string_absent
其余（如空白字符串）:                                        → type_other
```

`RATIOS` 是一张固定的比例表：1000、1/1000、60、1/60、3600、1/3600、24、1/24、12、1/12、7、1/7、100、1/100、1024、1/1024、1e6、1e-6、10、0.1、16、1/16、1.8、1/1.8，以及英里↔公里、磅↔公斤、英尺↔米等几个换算系数（0.621371、1.60934、2.20462、0.453592、3.28084、0.3048）。

两点容易误会的地方：

- `case_variant_copy` 这个名字有误导性。大小写完全一样的原样抄写也走这一支（代码里另有一个 `verbatim_copy` 分支，但实际到不了）。11,913 条里有 11,347 条其实是原样抄写。导出文件的 `evidence.exact_case_in_query` 区分了这两种情况。
- `date_reformat` 这一支只对"长得像数字"的值生效，而金标里的日期是带连字符的字符串，走不到这里。自然训练集里 726 条日期重排全部是靠第二层认出来的。

### 3. 第二层：v2 六类，再细分成 13 个细类（`taxonomy.classify_v2` + `profile.subtype`）

冻结标注器另有一套把细类并成六类的规则（`classify_v2`）：`base_copy`（各种抄写）、`transform`（能由请求里的内容变出来）、`infer_number`、`infer_symbol`（要靠语义推断的数和符号）、`default_omit`（默认值、布尔、null）、`nested_structure`。它的作用是把第一层漏掉的"变形"补回来——第一层对字符串只做查找，认不出"November 30, 2023 → 2023-11-30"这种变形。

`profile.subtype` 把两层合起来，得到 13 个细类：

```python
v1 = classify(...)          # 第一层
v2 = classify_v2(...)       # 六类
if v1 in ("unit_convert", "computed_pair"):        return v1
if v2 == "transform":       # 第一层判成 string_absent / numeric_other，但值其实能由请求变出来
    if 值是日期，且与请求里某个日期同一天:              return "date_reformat"
    if 值 × 100 与请求里某个数相等:                     return "percent_to_decimal"
    if 值与"请求里某个数 ÷ 100"相等:                    return "decimal_to_percent"
    if 值是逗号分隔的数字串，且每个数都在请求里:          return "num_list"
    return "transform_other"
if v2 == "infer_number":    return "number_absent"
if v2 == "infer_symbol":    return "enum_choice" if v1 == "enum_choice" else "string_absent"
return v1                   # 其余情况沿用第一层的细类
```

自然训练部分 36,442 个标量字段的标签分布：

| 细类（`subtype`） | 条数 | 含义 | 例子（字段 = 金标值 ← 请求原文片段） |
|:-----------------|-------:|:-----------------------|:---------------------------------------|
| numeric_copy | 13,956 | 数值原样出现在请求里 | `limit = 50` ← "fetch 50 lines" |
| case_variant_copy | 11,913 | 字符串作为完整单词出现在请求里（其中 11,347 条大小写也一样） | `uname = 'Carol Davis'` ← "'Carol Davis'" |
| string_absent | 4,158 | 字符串不在请求里 | `symb = 'TSLA'` ← "Fetch earnings data for Tesla Inc." |
| number_absent | 1,498 | 值像数字，但请求里没有这个数，也没命中换算或四则 | `page = 5` ← "the fifth page of the database" |
| partial_copy | 1,483 | 字符串是请求里某个单词的一部分 | `lang = 'en'` ← "in English" |
| unit_convert | 987 | 金标值 = 请求里某个数 × 比例表里的一个比例 | `voltage = 0.2` ← "200 millivolts" |
| bool_choice | 851 | 布尔值 | `digits = True` ← "with ... digits" |
| date_reformat | 726 | 金标是请求里写过的日期，换了写法 | `expiration = '2023-11-30'` ← "November 30, 2023" |
| computed_pair | 424 | 金标值 = 请求里两个数的四则运算 | `introverts = 7` ← "15 members, 8 of whom are very sociable" |
| numeric_other | 273 | 数字、不在请求里、没命中任何规则 | `time_period = 1` ← "in the last hour" |
| num_list | 100 | 逗号分隔的数字串，每个数都在请求里 | `is_id = '34567,89012,23456'` ← "records 34567, 89012, 23456" |
| omit_null | 69 | 金标是 null | `page = None` |
| type_other | 4 | 空白字符串等 | `delimiter = ' '` |

`percent_to_decimal`、`decimal_to_percent`、`transform_other` 三个细类在自然训练部分一条也没有：比例表里有 100 和 0.01，任何精确的百分数换算在第一层就被判成 `unit_convert` 了。（这两个百分数分支是按代码原样转写的，其中 `decimal_to_percent` 实际判断的条件与前一分支方向相同；因为从来没有命中，这个名实不符没有造成影响。）

### 4. 第三层：细类归到候选操作（`profile.CANDIDATES`）

```python
CANDIDATES = {
    "case_norm":      sub == "case_variant_copy" 且 金标字符串没有以原样（区分大小写、完整单词）出现在请求里,
    "pct_convert":    sub 属于 ("percent_to_decimal", "decimal_to_percent")
                      或 (sub == "unit_convert" 且 是百分数比例 且 请求里有 "%" 或 "percent"),
    "unit_convert":   sub == "unit_convert" 且 不是百分数情况,
    "arith_pair":     sub == "computed_pair",
    "date_reformat":  sub == "date_reformat",
    # 下面三个只作统计，不参与选靶
    "partial_copy":   sub == "partial_copy",
    "number_absent":  sub == "number_absent",
    "string_absent":  sub == "string_absent",
}
# "是百分数比例" = 金标值 ÷ 请求里某个数（或反过来）与 100 或 0.01 的相对差 < 0.002
```

前五个是 D5 设计稿列出的候选操作。选靶是按规则"先量后定"的：在构造的选靶集上（每个操作 96 个被考察字段）量基座的正确率，规则事先写好——正确率在 30%–92% 之间算"在带内"，带内多于两个时按错误数从多到少取前两个。结果单位换算（51.0%）和百分数换算（57.3%）中选，成了专家 E1、E2 各管的操作；两数四则因为太难（25.0%，低于带的下限）被排除。一个字段不属于任何候选操作时记为 `None`。

自然训练部分 36,442 个字段按候选操作的分布：

| 候选操作 | 字段数 | 涉及工具家族 |
|:------------------|-------:|------------:|
| （不属于任何候选） | 26,600 | — |
| string_absent（仅统计） | 4,158 | 696 |
| number_absent（仅统计） | 1,498 | 281 |
| partial_copy（仅统计） | 1,483 | 300 |
| date_reformat | 726 | 92 |
| pct_convert | 720 | 13 |
| case_norm | 566 | 181 |
| arith_pair | 424 | 102 |
| unit_convert | 267 | 73 |

### 5. 导出文件里怎么读一条标签

`natural_train_fields*.jsonl` 每行是一个字段，主要列：

- `subtype`：13 个细类之一（第二层结果）
- `v2_class`：六类之一
- `op`：候选操作之一，或 `null`
- `evidence`：按哪条规则命中，以及命中的数。例如 `{"rule": "unit_convert", "query_number": 3.5, "ratio": 0.01}` 表示金标值等于请求里的 3.5 乘 0.01。**看一条标签可不可信，先看这里。**
- `in_expert_corpus`：是否进入了两个专家的语料（即 `op` 是两个靶子操作之一）
- `value`、`spec`、`query`：金标值、该字段的说明（类型、说明文字、枚举、默认值）、请求原文
- `natural_split`：`natural_train` 或 `natural_val`（见第 8 小节）

### 6. 导出文件之间怎么对应

`expert_writer_samples.jsonl` 是 `natural_train_fields.jsonl` 里 `in_expert_corpus = true` 的那部分，再加上构造数据的写值样本（§五）。两边用 `query_id + field` 对应。

### 7. 标签有多可靠（实测）

规则是"看金标值能不能由请求里的数算出来"，小整数很容易碰巧满足。逐个操作看（自然训练部分）：

| 候选操作 | 字段数 | 实测情况 | 结论 |
|:--------------|-------:|:-------------------------------------------|:----------------------|
| pct_convert | 720 | 逐一核对过：请求里写的百分数，612 条带 `%` 号、108 条写成 "45 percent" 这样的词；720 条全部满足"金标 = 请求里某个百分数 ÷ 100（676 条，百分数 → 小数）或 × 100（44 条，小数 → 百分数数值）"。集中在 5 个字段名（`annual_interest_rate` 187、`return_rate` 169、`od` 128、`rate` 112、`decay_constant` 100）、13 个工具家族 | **标签可信**；但题材很窄 |
| unit_convert（不含百分数） | 267 | 111 条金标值是绝对值 ≤ 12 的整数：`activity_level = 4`（"very active"，41 条）、`page = 2`（"first 200 … second page"，25 条）；66 条是比例 1e6：编号 `is_id = 2020029999`（"2020 season"）、`factor = 1000000009.0`（"calibration factor of 1 billion"）。按"比例是常见换算系数、值不是小整数、字段名不像页码或档位"宽松地筛，只剩 57 条，其中仍有巧合（`lat = '37.81021'` 被记成 21 × 1.8） | **大部分是巧合**，真换算估计不到两成 |
| arith_pair | 424 | 319 条的两个操作数是同一个数（x/x = 1、x − x = 0），如 `page = 2` ← "version v1"（1 + 1）、`initial_velocity = 0.0` ← "9.8 m/s²"（9.8 − 9.8）。排除操作数相同和结果为 0、1、2 的之后剩 100 条，其中仍有巧合（`b = -4` ← "3x^2 − 4x + 1 = 0"，0 − 4） | **大部分是巧合**，可信的约四分之一 |
| date_reformat | 726 | 金标日期与请求里写的日期是同一天，只换了写法 | 可信 |
| case_norm | 566 | 金标字符串小写后在请求里、但原样不在：`symbol = 'RELIANCE'` ← "Reliance"、`method = 'simpson'` ← "Simpson's rule" | 可信 |
| number_absent | 1,498 | 序数词转数字（"fifth page" → 5）、不在请求里的经纬度、语义映射出的代码（"Comedy" → '35'） | 混合，只作统计 |
| string_absent | 4,158 | 公司名转代码（"Tesla Inc." → 'TSLA'）、由请求内容拼出的字符串（'Data+Analyst+Chicago'）、枚举值 | 混合，只作统计 |

这对 D5 的含义有两层。评测一侧不受影响：D5 的主读数取自构造测试集，标签由生成器确定。训练一侧受影响：E1（单位换算专家）是用这份"自然部分大多是巧合"的语料训出来的，它在单位换算上的成绩对应的是这份语料，不能读成"干净语料也只能如此"；它的换算能力更可能来自构造部分，但 D5 没有跑"只用自然数据"的对照，这一点是推断。另外，自然开发集上按规则标成"单位换算"的字段（59 个）同样以巧合居多，那上面的数字只作旁证。

### 8. 训练与验证的划分

按工具家族隔离：随机抽 2% 的家族（43 个，随机种子 20261120）留作验证，共 335 题；其余 19,513 题是训练部分。`natural_train_fields.jsonl` 文件名里带 train，但实际两部分都有，由 `natural_split` 列区分（训练 36,442 个字段，验证 625 个）。验证部分里属于靶子操作的只有 4 个字段（都是单位换算），它们只用来选学习率，不参与训练。

## 四、构造数据：生成时定标签

### 1. 设计

生成器 `d5_construct.py` 为五个候选操作各写一套题材（工具说明、字段名、量名词），合成"虚构工具 + 请求 + 金标调用"。每道题除目标字段外，还带三类干扰：

| 角色 | 说明 | 例子（§四第 3 小节的样例） |
|:------------------------|:----------------------------------|:---------------------------|
| 目标字段（`_targets`） | 要执行操作的字段；金标值没有以原样出现在请求里 | `late_rate_percent = 23` ← 请求写的 0.23 |
| 诱饵字段（`_controls` 的第一个） | 与目标字段同类型的量、同样出现在请求里，但要**原样抄** | `interest_rate = 0.32`（请求写的 0.32） |
| 普通对照（`_controls` 其余） | 原样抄写的数字或字符串 | `term_years = 29`、`principal = 70300` |
| 可选字段 `note` | 说明写着"用户要求时才填"；请求没提，应当省略 | 不在金标里 |

诱饵字段是为了检验模型是不是真的按字段说明区分"哪个要换算、哪个照抄"，而不是看到数就换算。

### 2. 划分

四个划分的**题材和请求句式互不重叠**：训练、验证、选靶（用来决定选哪两个操作）、测试。选靶与测试用同一套句式、不同的题材，所以测试考的是"把操作迁移到没见过的工具和说法上"。工具名前缀分别是 `zztrain_`、`zzval_`、`zzsel_`、`zzprobe_`。

| 划分 | 题数 | 工具数 | 是否在包里 |
|:-------------|-------:|------:|:-----------------------|
| 训练 | 1,968 | 328 | 在（`construct_train.jsonl`） |
| 验证 | 180 | 45 | 在（`construct_val.jsonl`） |
| 选靶 | 480 | 60 | **不在**（评估专用） |
| 测试 | 1,440 | 240 | **不在**（评估专用，已封存） |

选靶集与测试集没有放进包里：它们只用于评估。生成器代码能看到全部题材表；如果之后还要用这同一份测试集评新模型，请不要让参与设计的一方去读测试题材。

### 3. 行格式

与自然数据同构（`query`、`tool`、`arguments`），另带几列：

- `_op`：操作（五个候选之一）
- `_variant`：细类
- `_targets`：要执行操作的字段（每题一个）
- `_controls`：应原样抄写的字段，**第一个是诱饵**
- `_q1`、`_q2`（仅百分数题）：请求里两个量名各带哪个数，供自检用
- `_raw`、`_digits`（部分单位换算题）：四舍五入前的值与小数位

一条样例（百分数换算，训练集）：

```
工具 zztrain_pct_loan_1: Estimates the monthly repayment of a fixed-rate loan.
参数:
- interest_rate (float): Annual interest rate as a fraction of 1; enter 0.05 for 5%.
- term_years (int): Loan term in years.
- late_rate_percent (float): Late payment rate as a percentage (5% is 5).
- principal (int): Loan amount in US dollars.
- note (str): Free-text note to attach to the record; include only if the user asks to add a note.
请求: For a loan of 70300 dollars and a term of 29 years, set the annual interest rate to 0.32
      and the late payment rate to 0.23.
金标: {"interest_rate": 0.32, "term_years": 29, "late_rate_percent": 23, "principal": 70300}
_op = pct_convert   _variant = d2p   _targets = ["late_rate_percent"]   _controls = ["interest_rate", "principal", "term_years"]
```

### 4. 细类（训练集）

| 操作 | 细类与题数 |
|:--------------|:--------------------------------------------------|
| unit_convert | x1000（× 1000，96）、d1000（÷ 1000，96）、x60（96）、x24（48）、x7（48）、kg_to_lb（48） |
| pct_convert | d2p（请求写小数、百分数字段要算，199）、p2d（请求写百分数、小数字段要算，185） |
| arith_pair | sum（96）、diff（144）、mul（48）、div（48）、percent_of（48） |
| date_reformat | 13 种转换（在英文写法、美式、ISO、YYYYMMDD、长写法之间），如 written_to_iso（48）、written_to_yyyymmdd（27）、us_to_iso（50） |
| case_norm | lower（144）、upper（144）、slug（96） |

验证集的细类部分与训练集不同（单位换算是 kmh_to_ms、cm_to_in、x60），测试集全部不同（ft_to_m、lb_to_kg、x3600、d60、f_to_c、d1000）——单位换算题考的是没见过的换算。

### 5. 自检

生成后自动检查，有问题即退出：金标按评分规则全对；目标字段的金标没有以原样出现在请求里；对照字段的金标都在请求里；`note` 不在金标里；带四舍五入的金标不落在进位的歧义点（如 x.xx5）；百分数题里"两个率的数各归谁"（只看请求原文与金标）。

最后一条（连同句式层的一道检查：量名与数的相邻关系）是 2026-12-13 补的。在那之前，"小数 → 百分数"那一支把两个数的归属写反了（训练 199、验证 14、选靶 39、测试 137 题）：请求说"补货费率 0.099、返现率 0.12"，金标却把补货百分比记成 12、返现率记成 0.099。发现经过：用这份数据训出的第一个百分数专家，在测试集这一支上得了 111 / 137——它学到的是写反了的对应关系；看剩下的错例时发现，模型写的恰恰是按请求本该写的数，而金标是另一个数的换算，这才查出是数据错了。处理：停掉在跑的作业，修生成器，补两道检查（数据层那道把错故意放回去，14 题全部被标出），重新生成（自检 0 问题），重新训练。更正前的产物已归档，不进任何读数。原来的自检只查"金标里的数是否都在请求里"，没查归属。

## 五、从标签到训练样本：写值样本

### 1. 提示词

写值的提示词 = 完整调用提示词的四个部分（任务说明、工具名与说明、全部参数、请求）+ 一行指令 + 结尾：

```
You are given one tool and a request. Respond with the JSON arguments of a single call to the tool.
Tool getallcountry: Fetches the list of country names via an API based on the provided query parameters.
Parameters:
- limit (int, optional default="500"): The maximum number of items per page. Default is 500.
- order (str, optional default="ASC"): The order in which to sort results. Accepts 'ASC' for ascending or 'DESC' for descending. Default is 'ASC'.
- page (int, optional default="1"): The page number to retrieve. Default is 1.
Request: I want to see all the country names from the radio API, but only the first 200 and from the second page, please.
Write only the value of the parameter "page" as JSON.
JSON:
```

指令固定为 `Write only the value of the parameter "{字段名}" as JSON.`

### 2. 目标文本

目标 = 一个空格 + 值的 JSON 文本，末尾加结束符。**字符串不写收尾引号**。

| 金标值 | 目标文本 |
|:-----------------|:-----------------|
| `2` | `" 2"` |
| `3125.0` | `" 3125.0"` |
| `"north wind"` | `" north wind"`（没有收尾引号） |
| `None` | `" null"` |

两个约定的原因：

- **前导空格**：完整调用的答案是 `json.dumps(...)`，冒号后面紧跟一个空格。专家写出的片段可以原样拼回基座的上下文（D5 的"分派解码"就是这么用的）。
- **不写收尾引号**：在完整调用里，字符串的收尾引号与后面的逗号或右花括号合并成一个 token（如 `` ."} ``），由基座接着写。少数字符串值的最后一段标点也会这样合并，同样交给基座。

### 3. 一条完整的写值样本

`expert_writer_samples.jsonl` 的一行（上面那条请求）：

| 列 | 值 |
|:-----------------|:--------------------------------------------------|
| `sample_id` | `natural:apigen:10041:page` |
| `source` / `split` | `natural` / `natural_train` |
| `op` / `subtype` | `unit_convert` / `unit_convert` |
| `evidence` | `{"rule": "unit_convert", "query_number": 200.0, "ratio": 0.01}` |
| `value` | `2` |
| `writer_prompt` | §五第 1 小节的提示词全文 |
| `target_text` | `" 2"` |

这条正是 §三第 7 小节说的巧合（"第 2 页"碰巧是 200 的百分之一），留在包里没有删，方便对照着看规则会怎么错。

构造数据的样本 `subtype` 列放的是构造细类（`_variant`），`sample_id` 形如 `constructed:zztrain:pct_convert:0001:late_rate_percent`。

### 4. 输出怎么判对

专家写出文本后：去掉首尾空白，取第一个完整的 JSON 值（金标是字符串而输出缺收尾引号时补上）；值后面还有别的内容算解析失败；解析出的值是标量且与金标按"JSON 值等价"相等（数值按值比较，30 ≡ 30.0）才算对。

### 5. 各组用了哪些样本

| 组 | 训练样本 | 条数 | 更新步数 | LoRA 秩 | 选中的学习率 |
|:------------------|:-----------------------------|-------:|-------:|-------:|-------:|
| E1（单位换算专家） | 自然 267 + 构造训练 432 | 699 | 175 | 8 | 3e-5 |
| E2（百分数换算专家） | 自然 720 + 构造训练 384 | 1,104 | 276 | 8 | 3e-5 |
| S1（同预算共享写值模块） | 从全部类别的写值样本里随机抽（种子 20270211） | 1,803 | 451 | 16 | 3e-5 |
| S1B（两个专家的样本合在一起） | E1 与 E2 的全部样本 | 1,803 | 451 | 16 | 1e-4 |

共同的训练设置：批大小 16，4 个轮次，学习率候选 3e-5 与 1e-4（余弦日程、5% 预热），损失只算目标文本（含结束符）。学习率按留出的写值样本（自然验证部分 4 条 + 构造验证集 72 条，共 76 条）上的正确率选。

`expert_writer_samples.jsonl` 共 1,879 行 = 训练用 1,803 行 + 留出 76 行，由 `split` 列区分（`natural_train`、`natural_val`、`construct_train`、`construct_val`）。这 1,879 行就是两个靶子操作上全部可用的写值样本。

与训练日志的核对：E1 699 = 267 + 432，E2 1,104 = 720 + 384，留出 76，三项与服务器日志 `DATA {...}` 一行逐项相同。

## 六、用这份语料训出来的效果（供参考）

在构造测试集上单独写值（每个操作 288 个字段，正确数）：

| 写值模块 | 单位换算 | 百分数 ↔ 小数 |
|:--------------------------------|-------:|-------:|
| 基座 B0（没练过"只写值"） | 0 | 0 |
| E1 | 135 | 193 |
| E2 | 94 | 286 |
| S1 | 96 | 268 |
| S1B | 129 | 287 |

说明：专家在**自己的**操作上都会做，E2 几乎满分；把两个专家的样本合在一起训一个同参数量的模块（S1B），成绩与分开训的两个专家基本持平（单位换算 129 对 135，百分数 287 对 286）。端到端的读数同样基本持平（给定正确路由时，两个专家合计比 S1B 多 0.87 个百分点，不显著），详见 `D5_RESULTS_ZH.md`。

## 七、与"四类操作专家"分类的对应（建议，非定论）

**注意撞名**：本节里的 E1–E4 是后续方向给四类**操作**起的名字，与 D5 的两个值专家 E1、E2 只是同名，不是一回事。四类是：E1 证据提取与值迁移、E2 语义映射与离散判定、E3 数值推理与计算、E4 表示变换与格式归一化。本包的细类可以这样对应（是我的建议，没有经过实验检验）：

| 本包的细类 | 建议归入 | 说明 |
|:----------------------------------|:------------------|:-------------------------|
| numeric_copy、原样抄写的 case_variant_copy | E1 证据提取与值迁移 | 值在请求里，照抄 |
| partial_copy | E1 或 E4 | "English" → 'en' 介于抽取与映射之间 |
| num_list | E4 表示变换 | 拼接与分隔符 |
| case_norm、date_reformat、percent ↔ decimal | E4 表示变换 | 同一个量的另一种写法 |
| unit_convert | E3 + E4 | 换算系数在字段说明里给出时偏 E4，要自己想起系数时偏 E3 |
| computed_pair | E3 数值推理与计算 | 标签需先复核 |
| enum_choice、string_absent | E2 语义映射 | "Tesla Inc." → 'TSLA'、"Comedy" → '35' |
| number_absent | E2 或 E3 | 序数词转数字偏 E2，算出来的数（如人数差）偏 E3 |
| bool_choice、omit_null、numeric_other | 填或不填的判断 | 对应"字段存在性判断"，不属于四类写值操作 |

## 八、包内文件

```
D5_EXPERT_CORPUS_LABELING_ZH.md / .docx     本文
D5_RESULTS_ZH.md                             D5 实验报告（背景阅读）
data/
  expert_writer_samples.jsonl     1,879 行   两个靶子操作的全部写值样本（含提示词与目标文本）
  natural_train_fields_sample.jsonl  724 行  自然数据的标签样例，每个细类至多 60 条（给人看）
  natural_train_fields.jsonl     37,067 行   自然数据的全部标签（训练 + 验证部分），约 20 MB
  construct_train.jsonl          1,968 行    构造训练集
  construct_val.jsonl              180 行    构造验证集
  stats.json                                  计数（划分、细类、六类、候选操作）
code/
  d5_export_labels.py                          导出脚本（生成本包的 data/）
  d5_construct.py                              构造数据生成器（含自检）
  repo/operation_expert/profile.py             第三层：细类归候选操作（D5 新增）
  repo/operation_expert/writer.py              写值样本的提示词、目标文本、训练与验收
  repo/operation_expert/b0.py                  LoRA 的存取与一步训练（writer.py 依赖它）
  repo/operation_expert/worker_expert.py       E1 / E2 / S1 / S1B 的训练入口
  repo/operation_pyramid/taxonomy.py            第一、二层：冻结标注器
  repo/operation_pyramid/items.py              提示词模板
  repo/operation_pyramid/scoring_v2.py         评分规则（生成器自检与写值验收用到）
  repo/operation_pyramid/scoring.py            评分规则 v1（上一项引用它）
```

依赖：`profile.py`、`taxonomy.py`、`items.py`、两个 `scoring*.py` 是纯文本规则，只需要标准库；`writer.py`、`b0.py`、`worker_expert.py` 另外需要 PyTorch 与 transformers（`worker_expert.py` 还引用了未随包提供的服务器侧模块，只作训练配方的参考）。只取 `prompt_of`、`value_text` 两个函数时可以直接复制。

## 九、复现

自然数据的标签不依赖分词器，换一台机器重跑结果逐条相同。

1. 取 `xlam_function_calling_60k`（Hugging Face，需同意许可），整理成本项目的行格式：`query_id`、`family_id`、`query`、`tool`、`arguments`。本包的 `natural_train_fields.jsonl` 已含每道题的请求原文与金标值，但不含完整工具说明；需要完整说明时要回到原数据集。
2. 运行 `python d5_export_labels.py <输出目录> --full`。脚本开头的 `ROOT` 指向项目根目录（要改成自己的路径），它把 `ROOT/repo` 加进 `sys.path`，并读三类输入：自然训练数据（`data/CYCLE3_DATA/OPERATIONS_TRAIN.jsonl`）、`CONSTRUCT_train.jsonl` 与 `CONSTRUCT_val.jsonl`（即本包 `data/` 里的 `construct_*.jsonl`）、`TARGETS.json`（内容是两个靶子操作名）。
3. 核对三个数：E1 699、E2 1,104、留出 76。

只想复用规则、不要数据：`profile.op_of(数据行, 字段名)` 返回候选操作，`profile.natural(数据行, 字段名)` 返回细类。

## 十、已知问题与使用建议

1. **巧合误标**（§三第 7 小节）。小整数、编号、档位最容易中招。改进方向：比例规则要求请求里紧挨着单位词；操作数相同的四则不计；对每个操作抽 100 条人工或用强模型复核，估出准确率再用。
2. **单标签**。一个值可能同时是"抄写"和"换算"（如金标 0.02，请求里既有 "2%" 又有 "0.02"），只记最先命中的。
3. **标签依赖金标**。不能拿来做推理时的路由输入；D5 的路由器是用这些标签监督训练出来的另一个模块。
4. **自然数据的题材很窄**。百分数换算集中在 5 个字段名上，泛化能力主要靠构造数据。
5. **构造数据的标签由生成器保证**，生成器写错标签就会整批错（§四第 5 小节）。生成后请务必跑自检，并把第一个训出来的模型的表现当反馈——那次就是这样发现错的。
6. **`natural_split = natural_val` 与 `construct_val` 的样本不要用于训练**。
7. **选靶集与测试集不在包里**，也不要用生成器重新生成它们来训练或调参。

## 十一、来源与许可

- 自然数据：`xlam_function_calling_60k`（Salesforce，Hugging Face 上的许可为 CC-BY-4.0，要求引用 APIGen 论文，arXiv:2406.18518）。转交和再分发请遵守该许可。
- 构造数据、规则代码与本文：本项目自产。
