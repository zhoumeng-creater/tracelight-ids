# 实验室交接 · 扫描历史信息与教师增益

分支 research/context-transfer-20261212，标签 context-transfer-v1.1。仅在实验室运行。先复核旧模型，再检查加入历史信息后教师还可以补回哪些漏报。不会启动新训练，不读取维也纳或更改此前实验结果。

## 启动

在实验室原 Git 仓库中执行。下方 ProjectRoot 指向迁移恢复后包含工作、代码、实验归档的目录。沿用 Python 3.12、项目锁定依赖、PyTorch 2.6、requests 和 pytest。若已有同名工作树，进入该目录核对提交即可。

~~~powershell
git fetch origin tag context-transfer-v1.1
git worktree add --detach .worktrees/context-transfer-v1.1 context-transfer-v1.1
Set-Location .worktrees/context-transfer-v1.1
git rev-parse HEAD
git rev-parse "context-transfer-v1.1^{commit}"
.\scripts\RUN_CONTEXT_TRANSFER.ps1 -ProjectRoot 'D:\zhoumeng\Graduate\毕业论文' -ArchivePath 'D:\zhoumeng\Graduate\archives\TraceLight-ALL-2026-11-18b.zip'
~~~

按实际位置修改 ProjectRoot。若已有单独的冻结森林，可用 -ForestPath 替代 -ArchivePath。三个学生从恢复项目的 工作/纠错保留蒸馏_20261130/本地实测/models 读取，缺失时查找旧检查点。模型哈希与 scan-teacher-audit-v1.0 一致。可加 -Python 指定已有解释器。入口先运行本批测试，成功后运行全部五天。

从[原始发布包](https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CSECICIDS2018_improved.zip)按需下载五个成员的压缩分片，沿用 代码/tracelight-ids/data/raw/cse-cic-ids2018-corrected/.student24-ranges 缓存。读取前确认能访问发布站点。按[各日登记](../configs/context_transfer_days.json)核对压缩和解压哈希、总行数及原标签计数。首次约需 5.4 GB 下载量，断点可复用。重启会创建新结果目录并重新评分。之前的实验室成都批次仍按[原说明](SCAN_TEACHER_AUDIT_LAB.md)运行。

## 数据角色与判据

这是五日历史诊断。3 月 1 日已参与设计。2 月 28 日正常流曾用于锁线，攻击记录用于本次回放。2 月 14 日、16 日、3 月 2 日分别检查 SSH、Hulk、Ares 及正常业务。所有日均使用既有 2 月 28 日报警线，较早日属于逆时间压力测试。不得把五日称为独立站点或部署验收。原标签为 BENIGN 或 Attempted Category 不等于 −1 时按项目计入正常，分标签报告可另查 FTP 尝试。每日正常误报限额为正常数除以 100 向下取整。

实验室 CPU 重现旧模型推理，避免 CUDA 浮点差异跨越旧报警线。森林 8 个作业，学生 2 线程、批量 1024，Arrow 6 线程，下载 8 路，五天串行。首批最多 8192 条核对不同批量和线程的分数。记录 CPU、内存和主机 GPU 使用情况。本批不测部署延迟。

1. 首先核对 3 月 1 日旧森林、学生 17、29、43 的扫描命中与误报。应分别为 35988/17160、33573/51245、31446/53770、35540/49788。与冻结结果不同即停止。
2. base 为旧判定。all_shape 对指定 24 项拒连形态全报。add_compressed 和 replace_compressed 分别用 USB 增补森林已提取的三个区间补漏和替换。三个区间来自既有探索，本批没有重新提取增补森林。teacher 字段指原森林。
3. shape_0 对同型流使用此前 60 秒同一有向主机对至少两个不同目的端口的条件，其余沿用原判定。用起始时间加时长估算结束时刻，排除本条和同时结束记录。每对只记最近两个不同端口，逐条与完整集合对照。后缀数字以微秒表示最近历史额外不可见的时长，当前记录可见。不是统一延迟。3 月 1 日预期同型 34191 条，扫描 33964 条，正常 227 条。此前探索的 shape_0 命中 33930 条同型扫描，误报 0 条，待实验室核验。
4. tcp_0 改用所有已结束 TCP 历史，仍只替换同型连接。tcp_extend 再将历史条件扩展至其余 TCP，单列正常误报代价。teacher_veto 要求同型历史告警同时满足增补森林区间。teacher_add 保留历史判断，并加入原森林同型告警。二者使用不同森林，不能互相归因。
5. 先看各日是否满足误报上限，再比较相同输入下的教师独有命中、正常代价和其他攻击损失。若规则已覆盖增益，教师需要提供跨运行可重复的新能力才进入训练。两个扫描日来自同一数据集，不能替代独立开发采集。既有学生和森林均未重新训练，本批不能证明知识蒸馏有效。

## 回传与留存

输出位于恢复项目 实验归档/context-transfer-v1-时间。五天全部完成后只回传 context-transfer-v1-results.zip 及同名 .sha256.json。包中含模型和输入记录、资源日志、每日 metrics.csv、families.csv、history.csv、complement.csv 和数值复核。complement 按同型内外、扫描、正常和其他攻击列出原森林与带历史学生的四格计数。完整逐行分数及匿名时序 Parquet 留在实验室。若中断请保留所在阶段的错误及日志。

## 1.1 版增加的判断

两个扫描日各有一份 residual_budget.csv。以带历史规则的学生为起点，已经报出的记录全部保留。对剩余流分别按原森林分数、同一学生分数从高到低补报。每份排名先扣除已有误报，临界同分记录整组进出。若起点已超过 1%，feasible 为假，收益留空。available_scan 为指定范围内原先漏掉的扫描，gain 为该排名可补回的最多条数，added_fp 为实现这一数量所需的最少额外误报。next_block_fp 和 next_block_scan 是剩余预算放不下的第一组同分记录的构成。all、within、outside 各自独立使用同一笔名额，不能相加。

这张表用到了当日标签，不能据此选正式阈值。它只给出保留原判定、再按单一分数补报的上界。若同一学生自己的排名已经可取得相同收益，则不能把这部分收益直接归给教师。若教师占优，还要在独立开发采集验证连续分数是否能传给学生。允许撤销旧误报、改写表示或重排所有样本的模型不受这一上界约束。

完成五日回放后，实验室另从 [CTU-IDSEVAL-6](https://zenodo.org/records/21027042) 读取约 7.3 MB 的 zeek.zip，核对作者 MD5 和六份日志的流数，按原标签、协议及单包、单向多包、双向多包分组。Background 独列。此步仅检查观测覆盖，不评分或拟合，不将分开录制的正常流和扫描拼成混合日。ctu_receipt.json 与 ctu_coverage.csv 表示核查完成。若出现 ctu_incomplete.json，表示 CTU 待补，五日 CIC 结果仍可分析。

[作者说明](https://zenodo.org/records/21027042/files/README.md)列出的三个扫描文件分别有 2009/2001、206/202、131237/131150 个包和流。若每条流至少占用一个独立数据包，多包流至多为 8、4、87 条。这是按文件总数推得的上界，不能代替按真实标签统计，更不能直接换算成项目 Java 提取器的行数。若大量事件未形成模型输入，应分别报告全部尝试覆盖率、能评分部分的检出率以及端到端检出率。增加模型容量无法找回没有进入模型的记录。

另一个候选来源为 [ICS-NAD 论文](https://www.nature.com/articles/s41597-026-06738-x)与[作者仓库](https://doi.org/10.57760/sciencedb.25938)。固定版本 [labeling_tcx.py 第 14–38 行](https://github.com/zxzx2002/Code-for-ICS-NAD-Dataset/blob/50c0fc9317b8120fe013146f4c867694cf838a2f/labeling_tcx.py#L14-L38) 定义了 NMAP 条件，但实际应用的是另一种攻击的函数。[labeling_ws.py 第 6–26 行](https://github.com/zxzx2002/Code-for-ICS-NAD-Dataset/blob/50c0fc9317b8120fe013146f4c867694cf838a2f/labeling_ws.py#L6-L26) 的 PORTSCAN 条件被注释。现有两份示例不能直接复现扫描标签。应先核对作者分时记录、对应原包与逐行标签，不能仅凭地址或文件名给整段流量判标。本批不下载该数据集。
