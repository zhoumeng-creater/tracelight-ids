# 实验室一次核查　非 TCP 扫描的训练覆盖与排序

上次共同预算下，森林在两日非 TCP 扫描中命中 385 和 241 条，三个学生均为零。本次核查这部分收益是否集中于重复流量形态，原训练集有没有相似反例，以及学生分数单独用于非 TCP 时能否恢复检出。

## 启动

在实验室原 Git 仓库中使用上次 Python 3.12 环境。保留已有工作树。若路径不同，改 ProjectRoot。只读已打开日期与原训练分区，不下载数据、不训练、不加载模型、不重新评分。合成测试在实验室先运行。

~~~powershell
git fetch origin refs/heads/research/context-transfer-20261212
git worktree add --detach .worktrees/non-tcp-support-20261213 FETCH_HEAD
Set-Location .worktrees/non-tcp-support-20261213
.\scripts\READ_NON_TCP_SUPPORT.ps1 -ProjectRoot 'D:\zhoumeng\Graduate\毕业论文'
~~~

- 默认使用原 context-transfer-v1-时间 运行目录，与上次补查相同。必要时用 -Run 指向含 report.json 和各日期 evidence.parquet 的目录。仍需两个扫描日的 tcp_clocks.parquet 和原数据目录下 .student24-ranges 缓存。不要用汇总 ZIP 作输入。
- 自动检查项目下 代码/tracelight-ids/data/prepared-cicids2017-stage4-dev/train.parquet。若原文件在其他位置，可在命令后加 -Train 指向该文件。只接受 SHA-256 为 87e7bc40e055e32d71f9f05badd13d5a26d2282c1d23d2fed196ce06c6431fa1 的 1,282,933 行分区。即使另一版行数相同也不替代。缺失或核验失败会保留两日结果，训练覆盖留空，回执标记 Partial。
- 回传 实验归档/non-tcp-support-时间 中的 non-tcp-support-results.zip 和 non-tcp-support-results.zip.sha256.json。Partial 时一并回传。不要上传逐行文件、地址或权重。

## 读表

1. counts.csv 按协议号、标签组、共同预算下森林和学生 17、29、43 的四位判定列出行数。分别报告源、目标、有向主机对、目的端口和起始分钟的不同数与最大组行数。各列最大组可能不同，不能加总或当作独立攻击次数。只回传统计。程序逐行核对 TCP 索引、标签和正常标记，再核对两日非 TCP 候选 670、454 条以及森林的命中和误报。
2. support.csv 的 packet_shape 按协议、前后向包数 nf、nb、前后向总载荷 bf、bb 和最大载荷 mf、mb 分组。student_lengths 仅看模型已有的四项载荷值，在当天非 TCP 中汇总，匹配训练集时允许所有协议。两种视角有重叠。只列包含扫描的组合，normal_fp 只数该组合内森林误报。按 teacher 降序去掉最大组合，检查剩余收益。结合 train.csv 区分原分区没有同协议扫描、只有其他攻击监督、缺相似正常流等情况。精确组合未出现也可能有邻近样本。
3. ranks.csv 对全部非 TCP 和各含扫描协议分别以森林实际误报数为限，逐个比较原分数的当日单阈值上限 threshold_hits。整组同分处理。unrestricted_hits 使用真实标签任意选同分组，仅作诊断。各协议上限不与全部行相加。
4. frozen.csv 给四个模型各自在 2 月 28 日非 TCP 正常流中分配 1,943 个误报名额，严格大于边界的记录报警，3 月 1 日沿用同一条线。teacher_only 和 model_only 均相对于上批共同预算下原森林告警集合。若学生恢复命中，先比较无教师的分协议校准。如果学生排序仍差、教师优势跨形态存在且训练集有正负对照，再考虑蒸馏。两日都已用于设计，不能据此报告未见事件上的效果。

非 TCP 报警名额必须从系统总额度中扣除。本次不修改线上方案，不用家族、地址、端口或时间训练模型，不开启维也纳。
