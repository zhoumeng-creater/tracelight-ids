# 对数输入下的树条件配对迁移

这轮只检验 UNSW 开发集。此前 [69 组实验](THRESHOLD_TRANSFER_LAB.md)的八字段教师切点学生达到 80.94%，去掉 TTL 相关字段后为 71.50%，低于对数 MLP 的 73.46%。旧切点组没有对数变换，旧匹配对照保留了部分教师切点。本轮同时保留连续值与单个条件，单独检查相邻两个条件的配对是否有用。2026 年 [TabKD](https://ijcai.org/proceedings/2026/526) 讨论特征分箱组合在蒸馏中的作用。本文用真实训练数据提取局部树条件，方法和指标均与该论文不同。

## 实验室执行

在实验室 tracelight-ids 仓库根目录的 PowerShell 中执行。使用上一轮环境。以下入口固定实验提交 f3fe8ff，自动传入 -Paths，不改变训练代码与判据。若已有本轮输出，它会显示路径并直接返回。首次运行会实际启动训练，单独预检可在末行追加 -PreflightOnly。

~~~powershell
git fetch origin refs/heads/research/threshold-transfer-20261213
if ($LASTEXITCODE -ne 0) { throw 'fetch failed' }
git worktree add --detach .worktrees/path-launcher-63 FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw 'worktree failed' }
.\.worktrees\path-launcher-63\scripts\RUN_PATH_63.ps1
~~~

以后从同一仓库根目录只执行最后一行。默认项目目录 D:\zhoumeng\Graduate\毕业论文，可选 -ProjectRoot、-Python 和 -Prepared。脚本会创建或复用 .worktrees/path-transfer-20261213，不改主工作树。不要与旧任务并发。若已按旧说明执行 f3fe8ff 且传入 -Paths，无需重跑。

回传实验归档中新建的 path-transfer-时间 目录里的 path-transfer-results.zip 和 path-transfer-results.zip.sha256.json。若运行记录 complete 为假或缺失，先保留报错和原目录。只恢复自己生成且代码、环境一致的中断目录。恢复时从仓库根目录执行下列命令并替换输出路径。

~~~powershell
.\.worktrees\path-transfer-20261213\scripts\RUN_THRESHOLD_TRANSFER.ps1 -Paths -ProjectRoot 'D:\zhoumeng\Graduate\毕业论文' -Resume '原始输出目录的完整路径'
~~~

预检或合成测试失败时保留完整报错。回传包含模型与逐行预测，不提交 GitHub。

## 预先确定的比较

保留[旧版分区、训练轮数、选轮与报警规则](THRESHOLD_TRANSFER_LAB.md)。F 拟合，V 选轮，C 正常记录定线，E 评价。每个种子用 F 五字段做有符号 log1p、标准化和 HGB 拟合。五字段为 dur、sbytes、dbytes、rate、sload。八字段加 sttl、dttl、ct_state_ttl。每个种子只训练一个五字段教师，给两个视图提供同一知识。学生的五个公共字段完全共用预处理统计。教师也换成对数输入，跨轮差距不能单独归因给学生。

每个种子包含 1 个教师和两个视图各 10 个学生。17、29、43 共 63 个模型。主对照组和辅助组都保留原始结果。

|组别|输入和监督|
|---|---|
|log、kd、shuffle|对数 MLP，隐藏层 64、32。分别用硬标签、混合 30% 教师概率、混合 30% 在同一二分类标签内打乱的教师概率。只在 F 查询，属于拟合内监督|
|continuous、quantile、label|每字段一个连续值和七个指示槽，隐藏层 32、16。五个公共字段的附加槽分别为空、无监督分位点、单字段标签树切点|
|teacher|同一网络，公共字段使用 HGB 单字段切点|
|ends、rewired、path|同一网络，保留 22 个单条件，另 11 个槽分别为空、错配合取、原始合取，剩两槽为空|

所有扩展编码的额外三个 TTL 字段统一用 F 分位点。取不同字段的相邻父子节点，父条件通向子节点，子条件通向训练行较少的一侧。忽略更上层祖先。相同条件对累计子节点增益，按增益降序取 11 个在 F 上激活向量不同的组合，排除支持或补集少于两行的组合。用线性指派重排右侧条件，禁止原位，优先减少常量、重复原组合和同字段配对，再尽量贴近原组合激活数。记录实际支持数。该对照无法保证完全相同的激活分布。

## 判断与退出

1. 两个视图分别要求三个种子的 path、ends、rewired、teacher、log、continuous、quantile、label 全部满足 E 误报不超过 84/8400。保留所有超标组。错配后至少九项改变、至少九项不与原组合重合、至少九种不同且非常量的组合，且至少一行改变。九项是本轮预设的对照质量要求。
2. path 对每个种子里 log、continuous、quantile、label 中检出最多者，平均召回至少增加 0.5 个百分点。对 teacher、ends、rewired 三者分别要求平均增量为正。四项比较都须至少两个种子为正。两个视图均过才考虑后续独立验证。单独列出五字段结果，禁止事后换主要方法。kd 与 shuffle 只用于诊断，另与 log 比较。失败后不在 E 上调阈值或挑条件数。
3. screen.json 只给数值判据。需复算逐行 CPU 分数、GPU 差异、误报、家族得失和成本。重点查 Exploits、Fuzzers、Reconnaissance、Shellcode、Worms。回传包含 targets、plan、trace、history、模型及检出交集。三个种子共享评价样本，旧 E 已用来设计本轮，不能当作独立复验。若错配对照在支持度上严重失衡，不能仅凭数值通过认定教师配对具有因果优势。此批不能验收跨站扫描。
