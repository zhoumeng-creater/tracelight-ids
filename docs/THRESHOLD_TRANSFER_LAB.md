# 实验室运行说明　UNSW 分界迁移开发筛查

2026 年 12 月 13 日。目标是检验树教师选出的字段分界能否帮助同输入学生，分开考察普通数值编码、标签监督、优化时长和 TTL 依赖。[原型依据与先例](THRESHOLD_TRANSFER.md)。此批只检验开发假设，不打开旧校准、测试或维也纳数据，不验收跨站扫描。

## 一次运行

在实验室 Git 仓库的 PowerShell 下，使用已有 Python 3.12、scikit-learn 1.5.1 和 CUDA 版 PyTorch 环境。以下命令最后一行在预检和合成检查通过后会实际训练。若只检查环境和数据，在最后加 -PreflightOnly。

~~~powershell
git fetch origin refs/heads/research/threshold-transfer-20261213
git worktree add --detach .worktrees/threshold-transfer-20261213 FETCH_HEAD
Set-Location .worktrees/threshold-transfer-20261213
git rev-parse HEAD
.\scripts\RUN_THRESHOLD_TRANSFER.ps1 -ProjectRoot 'D:\zhoumeng\Graduate\毕业论文'
~~~

- 参数 -Python 可以指定已有环境的 python.exe。-Prepared 指向含 manifest.json、manifest.sha256、audit.json、train.parquet 和 validation.parquet 的原 prepared-v1 文件夹。默认依次查项目代码的数据目录、项目上一级的 data 和项目下的 data。按第二轮 SHA-256 核对 train 和 validation。缺失时保留原件，不重新划分。
- 训练在 RTX 4090 D 的 cuda:0 串行执行，CPU 树拟合与切分限 6 线程，CPU 部署评分与计时为 1 线程。正式训练前用合成样本检查分界、同分组、定线、训练、保存和恢复。CUDA 实测检查覆盖前向和反向。GPU 采样为主机级，不将其他进程消耗计为学生模型显存。
- 输出位于项目 实验归档/threshold-transfer-时间。中断后在同一代码和环境下用原命令加 -Resume '完整输出目录'。仅恢复自己生成的可信目录，绝不加载外来 joblib。每个模型完成后写校验记录，已完成阶段复用，未完成的模型从该模型起点重跑，保留中断工件。不要在运行中并发恢复。代码或环境变更后另起新目录。
- 回传该目录下 threshold-transfer-results.zip 和 threshold-transfer-results.zip.sha256.json。运行中报错时若已生成部分包也保留。环境预检或合成检查失败时保留完整报错，不继续训练。结果包只用于课题归档，不上传 GitHub。

## 数据与选择

仅使用第二轮已打开的 122,737 行 train 和 26,302 行 validation。按完整字段 feature_hash 做组级划分。用 SHA-256 对字符串 tt-v1/ 加组哈希计算摘要，前 12 位十六进制数模 10。0 至 7 为 F，8 为 V，9 为 C。原 validation 为 E。跨组重复检查基于全字段，裁剪后仍可能有相同输入。开发集曾用于挑选研究问题，不能解释为未见数据。没有按时间或源主机隔离。

F 负责编码、教师、分界和模型拟合。V 按真实标签加权交叉熵最低选轮，同值取最早。C 只用正常流，取允许 floor(0.008 × 正常数) 个误报时的下一条降序分数作线，严格大于才报。E 固定线，允许最多 84/8,400 个正常误报，报告 17,902 条攻击的检出。每个候选独立定线，不在 E 优化阈值。

## 固定矩阵

三个种子 17、29、43。八项为第二轮固定的 dur、sbytes、dbytes、rate、sttl、dttl、sload、ct_state_ttl。五项去除全部三个 TTL 相关字段，保持余下字段顺序。两个字段组分别运行以下十种方法。16 字段沿用第二轮清单跑 raw 和 log，42 字段按原生数值及类别独热编码跑 raw，合计 69 个模型。相同数据、相同切分、相同种子时 HGB 有可能给出重复结果，不算独立重复。

|名称|含义|
|---|---|
|hgb、rf|类别平衡的直方图梯度提升树 100 轮、随机森林 200 棵深度上限 16。HGB 是分界和概率的唯一教师，RF 为独立模型参照。|
|raw、log|原标准化和先做有符号 log1p 再标准化的 64、32 隐层学生。|
|continuous、quantile、label|32、16 隐层。每字段保留一个连续通道及七个槽。槽分别置零、使用训练分位数、使用单字段 CART 监督分界。|
|teacher、matched|使用同一 HGB 分界或按相同训练分位区间替换的分界。网络同上，损失只使用真实标签，教师不参与部署。|
|kd|与 raw 同架构，软目标取 0.7 倍真标签加 0.3 倍 F 内 HGB 概率，按真实类别加权。仅作普通训练内概率对照。|

每次重置随机种子及 GPU 洗牌生成器，AdamW 学习率 0.001、权重衰减 0.0001，批量 2,048，160 轮。正类权重为 F 内正常数除以攻击数。保存每轮训练和 V 损失，核对旧 60 轮上限。8 字段学生参数及分界按原型说明计，非激活槽仍占存储。continuous 的有效连接少于有激活分界的组，不能单凭超过它归功于教师。

## 判读与退出条件

1. 主要比较 teacher 与相同种子、相同字段的 raw、log、continuous、quantile、label。仅在双方 E 误报达标时解释召回差。严格开发筛查要求三个种子上述模型均达标，teacher 相对每个种子中最强普通对照的三种子平均召回增量至少 0.5 个百分点，至少两个种子为正。若有不合规对照，不能丢掉该组后宣布通过。
2. 还须与 matched 对照。三个种子双方均达标，训练编码确有变化，平均增量为正且至少两个种子为正，才支持具体分界位置有用。matched 没有改变编码或只有极少数行变化时报告可识别性问题。逐族列出新增与丢失，查看是否只靠单一类别。五字段按同样判据复核，若仅八字段成立，就保留 TTL 依赖疑问，停止跨环境推广。
3. 独立列出 kd、rf、hgb 和 16、42 项普通模型的取舍。辅助对照不能替代主要判据。两组都通过才进入独立来源设计。此处按流的二分类指标不能替代原定跨事件扫描召回、逐日误报及未见采集检验。
4. metrics.csv 报告 CPU 全批判定、单条 P50/P95 和批量吞吐。计时使用 E 前 32 行预热、前 512 行逐条和前 4,096 行三次批量。起点是已有字段，含预处理和打分，不含抓包、字段提取和阈值比较。42 字段需构造混合类型数据框，跨字段计时包括这一差异。记录 CPU 单条与全批、GPU 与 CPU 全批在冻结线上的判定差。非零时先核对数值敏感性。采样 RSS 属于同一研究进程，不作为独立部署进程的内存测量。
5. identity.parquet 给出各阶段顺序和标签，stages 下保存每模型部署包、逐行 trace.npz、时间序列、训练轨迹和校验。plan.json 记录各字段切分及变化行数，comparisons.csv 给出 teacher 与同种子其他方法按类别的增减，resources 文件单列采样，receipt 只表示运行状态。
