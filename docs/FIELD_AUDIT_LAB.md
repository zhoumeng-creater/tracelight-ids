# Mean48 输入字段核查

目的为区分三种现象。原始字段有无标签冲突，标准化有没有合并原本不同的输入，新增字段能否在减少冲突的同时保留拟合集中的相同模式。全部计数只用于解释已完成的四组复验。

## 实验室执行

使用运行 Mean48 的 Python 环境。在实验室仓库根目录执行以下 PowerShell 命令。已有本版工作树时只运行最后一行。

~~~powershell
git fetch origin refs/heads/research/threshold-transfer-20261213
if ($LASTEXITCODE -ne 0) { throw 'fetch failed' }
git worktree add --detach .worktrees/field-audit-20261213 FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw 'worktree failed' }
.\.worktrees\field-audit-20261213\scripts\RUN_FIELD_AUDIT.ps1
~~~

可指定 -ProjectRoot、-Python、-Prepared 原 prepared-v1 目录、-Archive 原 mean48-results.zip 的完整路径。默认在实验归档根目录和下一层寻找唯一哈希匹配的结果包。若存在多个副本，用 -Archive 指明其中一个即可。

脚本先跑计数单元测试，再核对原 train.parquet、配套清单、审计记录和 Mean48 包哈希。只读取训练表及既有身份、编码、报警记录，不调用模型，不读取验证、校准或测试表。回传实验归档下 field-audit-时间 目录中的 field-audit-results.zip 与同名 .sha256.json 文件。压缩包只含 counts.csv 与 receipt.json，无逐行记录。不要将结果上传 GitHub。

## 统计定义

四组各有 46 种字段组合。baseline 沿用五字段。另看包数、协议和状态、两者合并、再加服务、原 16 字段去掉三项 TTL 信息、TTL 组、部分计数字段、完整字段及逐个新增字段。history_diagnostic 按 ct_ 前缀排除 ct_state_ttl 取列，具体含义和能否实时计算仍要逐列核实。未测字段提取代价。缺失值单独分组，数值不分箱。

- 对每组评价数据，floor 按标准化五字段编号加新增字段划分，在每个组合中取正常与攻击行数的较小值再求和。raw_floor 改用原始五字段加新增字段，hash_floor 直接用原表完整特征哈希。三项都是已知评价标签时的最低错误计数，忽略误报约束。groups、mixed、mixed_normal、mixed_attack 对应 floor。这些值在同一 fold 和 view 下重复，只取一次。
- 对每个 group，rows 为记录数，subgroups 为出现的细分组合数，mixed_rows 为落在评价集两类共存组合中的行数。attack 和 normal 覆盖整组，teacher_gap 是 HGB 检出而全部 21 个学生漏掉的攻击，teacher_fp 是 HGB 误报，student_caught 是任一学生检出的攻击。focus_编号_标签 针对复验发现的四种输入。各子集有交叠，不能相加。第 2 组教师误报超限，单列解释。
- 拟合覆盖按原 35 位编码加新增字段分组。unseen、normal_only、attack_only、both 分别统计在 F 未出现、仅出现正常、仅出现攻击、两类都有的评价记录，四项和等于 rows。fewer_than_five 包含未见和只出现一至四次的记录。extra_ 前缀只用新增字段匹配，baseline 此时将全部数据归为一组。覆盖是相同取值的计数，不能说明相近数值能否泛化。

## 决策

先核对四组 baseline 的 floor 为 203、180、246、234，hash_floor 为 30、12、50、40，teacher_gap 为 118、83、183、496。关注编号 145 的混合标签和编号 0 的正常记录在拟合集的覆盖。另查 854 和 1007 与教师独有检出是否因新增字段变成大量未见组合。若仅高基数字段或历史统计能消除冲突，先查来源依赖与可获得时间。即使冲突减少也不能换算为召回收益。不可将这些分区再当作独立验证，也不得用这些记录直接挑部署阈值。

## 两种口径都漏掉的攻击

paired_gap 是 teacher_gap 中，在 E 正常分数限定的 1% 误报上限下仍由 HGB 检出且全部学生漏掉的记录。严格大于分界值才计入，不拆同分。四组分别为 98、52、0、316 条。此项读取归档分数复核排序，不改变原报警线。第 2 组为空，所有计数应为零，比例无定义。46 种组合共输出 1,334 行，含四组各六个基本子集和五个指定输入与标签子集。该子集来自评价结果，不用于训练、选轮和校准。
same_code_normal 统计子集中有多少行在 E 内与正常记录共享原 35 位编码及新增字段。对正常行包含自身。baseline 的 paired_gap 应为 98、52、0、288。
