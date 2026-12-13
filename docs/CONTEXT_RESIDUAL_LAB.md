# 实验室补充复核：历史规则之后，森林还有多少独有收益

适用原批次 context-transfer-v1.2，原提交 fe7c2b1。只读实验室当前文件，不重训、不加载模型、不推理、不下载数据、不碰维也纳。目的有两个，一是计算森林独有的扫描命中与同期正常误报，二是排除历史规则和学生各自使用一份误报预算导致的比较偏差。全程使用已看过的历史日，结果只用于解释和决定后续方向。

## 一次运行

在实验室现有 Git 仓库的 PowerShell 中执行。ProjectRoot 用上次启动的项目根目录。以下路径是示例。保留旧工作树和运行目录。

~~~powershell
git fetch origin refs/heads/research/context-transfer-20261212
git worktree add --detach .worktrees/context-residual-20261213 FETCH_HEAD
Set-Location .worktrees/context-residual-20261213
git rev-parse HEAD
.\scripts\READ_CONTEXT_RESIDUAL.ps1 -ProjectRoot 'D:\zhoumeng\Graduate\毕业论文'
~~~

入口使用之前的 Python 3.12 环境。可加 -Python 指定 python.exe。自动查找 ProjectRoot 下 实验归档/context-transfer-v1-时间 文件夹。若存在多个完整运行或原目录已移动，加 -Run 指向包含 report.json 和五个日期子目录的原始执行文件夹。请使用含 Parquet 的实验室目录，27 KB 汇总 ZIP 不含逐行结果。

- 必需输入为原批次 report.json、五天的 evidence.parquet 及 metrics.csv、两个扫描日的 tcp_clocks.parquet。它们足以复核四模型的准确交集、共同预算及 TCP 集中度。
- 补充输入为原始目录 data/raw/cse-cic-ids2018-corrected/.student24-ranges 下两个扫描日的缓存，以及 data/raw/ctu-idseval-6/zeek.zip。前者用于比对 24 项原值，后者用于查单包比例。缺少任一时保留主结果并在 receipt.json 的 issues 记录原因。不要为此重新运行五天评分。
- 先在实验室跑本次合成检查。按日串行读取，Arrow 用 6 个 CPU 线程，资源采样写入 resources.csv。报告为文件分析，不用于宣称部署速度。缓存按原文件哈希校验，输入重复统计每次只处理一天。
- 结果写入 实验归档/context-residual-时间。回传 context-residual-results.zip 和 context-residual-results.zip.sha256.json。Partial 时也回传，保留 issues。无需发送旧包、原始地址、权重或逐行数据。

## 原始判定与共同预算

以此前 60 秒同一有向主机对完成的 TCP 连接已涉及至少两个不同目的端口作为历史规则 R。沿用上批 tcp_0 列，不重新计算流分数。用 tcp_clocks 的原始索引和 prior_ports 验证它。G 代表上批 24 项特定拒连形态。按原 tcp_extend 口径，模型只能在 R 没有告警且不属于 G 的行追加告警，其他行保留 R。没有 TCP 历史行的非 TCP 记录仍可由模型判断。每个模型分别与规则组合。

1. original 读取 v1.2 已封存判定。逐日核对各组合的扫描命中、误报和其他攻击计数。原判定下，2 月 28 日和 3 月 1 日森林独有扫描应分别在 376–561 和 252–360 条之间。
2. shared 仅用 2 月 28 日正常流定线。按项目口径，6,518,897 条正常记录的 0.8% 名额为 52,151，扣除 R 的 34,388 个误报，模型各自最多追加 17,763 个。取剩余正常候选中第 17,764 个最高分为边界，严格超过才报警，同分整组处理。只对每个模型各自独立的组合应用这笔预算。规则和模型合并不重复计数。5 日阈值相同，按逐日实际 1% 上限判断是否合规，不对评价结果另调阈值。
3. 2 月 28 日是校准日，3 月 1 日和 2 日均已见过，2 月 14 日和 16 日属于逆时间压力测试。五天都不充当新采集。不能把已有分数重新定线的变化算作知识蒸馏成功。

## 输出怎么读

- budget.csv 报告历史规则及各组合的扫描、确认正常、未成功尝试和其他攻击。对学生行，teacher_only 和 student_only 分别是同协议下单个师生的独有告警。对森林自身两者均为零，history 行相当于没有附加模型。exclusive 列是排除其余三个模型的四方独有判定。
- intersection.csv 每日每种口径按 scan、BENIGN、attempted、other 列出全部 16 种组合。四位 code 按文本读取，依次是森林、17、29、43，1000 为森林独有，0000 为共同未报，母集为规则未报且在 G 之外。没有发生的组合也保留零值。
- concentration.csv 针对两个扫描日的每个扫描组合及有模型告警的其余组合，报告有向主机对、目的端口、结束时间所在分钟和主机对加端口的不同数量及最大组行数。主机对只在当日有效，目的端口不能代替服务真值，分钟和主机对都不视为独立攻击事件。没有 TCP 时钟的行单列。
- raw_duplicates.csv 与 profiles.csv 比较两个扫描日各组合中扫描的 24 项原始数值，逐行对齐原标签、逐日验证压缩与解压哈希。先用哈希缩小正常候选，再按完整数值相等分组；缺失值同位置才算相同。matching_normal 统计同一候选范围中与该组扫描输入相同的正常记录。该项基于填补、标准化和 float32 转换之前的字段，不能据此断言网络端完全可分。跨组合的重复匹配不要相加。
- CTU 仍按原 MD5 核对。只对上批已经另行复核过的第二份 malware 日志保留实际 28,225 和公布 28,227 的差异，并继续读剩下三个扫描日志。ctu_receipt.json 保留各自的原始行数和差异。Zeek 记录不能替代 Java 流提取结果。

若共同预算下，原森林的独有收益缩小到接近零，应优先检查分数校准和普通学生训练。若森林仍有增量，要结合失去的学生独有命中、正常代价、其他家族损失与重复集中度决定是否值得学习。单一主机或事件产生大量相似流，无法替代跨事件证据。所有结果均不能自动触发训练。
