# Union48 选点稳定性核查

在实验室原 Union48 环境中运行。只重建四个折内 HGB 教师，使用已保存的学生分数，不训练新学生，不需要显卡计算。原包和训练文件都保持不变。运行前不要改动工作树中的代码。

~~~powershell
git fetch origin refs/heads/research/threshold-transfer-20261213
if ($LASTEXITCODE -ne 0) { throw 'fetch failed' }
git worktree add --detach .worktrees/selection-audit-aab98abc FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw 'worktree failed' }
.\.worktrees\selection-audit-aab98abc\scripts\RUN_SELECTION_AUDIT.ps1
~~~

已有该版本工作树时只执行最后一行。默认项目目录 D:\zhoumeng\Graduate\毕业论文。支持 -ProjectRoot、-Python、-Archive 'union48-results.zip 完整路径'、-Prepared 'prepared-v1 目录'。默认在实验归档及其下一层寻找唯一匹配的原包。请回传与原包同目录的 selection-audit-results.zip。已存在同名输出时停止。失败请保留完整报错。

## 核查什么

[原实验](UNION48_LAB.md)的类内置换组在三个学生种子上都比真实难例组检出更多。三次都用了同一套切点。此次只检验选点可重复性和权重集中程度。切点稳定不能证明检出增益稳定。

原始输入只读 train.parquet。按原方法重建分区并比对编号与角色，实际计算教师贡献只用 Union48 内部 F 的 58,037 行。使用原四折和原归档候选，保持 35 个原位不变，分别在五个字段增加 3、3、2、3、2 个位置。核对四折概率、学生配对权重、原置换、各折映射前贡献、总贡献以及原两组各 13 个位置。任一不符即中止。核查不使用 E 分数或检出指标选位置。

|方法|计算内容|
|---|---|
|union，permuted|复现原难例与原类内置换权重|
|class_mean|每折攻击等权合计 +1，正常等权合计 −1。这是类内随机置换后有符号贡献的精确期望|
|unique_opponents|保留每条入选攻击的原权重，其合格正常对手按唯一数值组合等权，组内再均分|
|unique_pairs|在上一行基础上，正侧也按入选唯一数值组合等权|
|remove_1588|仅在编号 1 的观察折把原先占正常侧 94.97% 的组合权重归零，其他正常权重等比例补足。保持原有正侧、教师、报警线和其他折不变。该操作衡量权重影响，不删除训练行，不重定线|
|group_mean|全部攻击和正常各自按唯一数值组合等权，组内均分|

另做 128 次类内独立置换。第 r 次第 h 折固定使用 10000 + 4r + h，均从零计。保留各候选入选频数、每次入选位置及 8,128 对置换之间的重合直方图。每对重合度按字段和秩完全相同计，最高 13。另对 union、class_mean、unique_pairs 逐一剔除一折再平均，考察是否由一折决定。不重建候选，不改变选点配额。

## 如何解释

先查原置换与 128 次的重合分布和独立置换两两重合分布，再比较原置换与 class_mean 的重合、候选贡献均值及其波动。期望贡献的前 13 个位置未必是入选次数最多的位置。按输入组合等权与直接移走一个组合回答不同问题。应同时报告其余三折的剔除结果，避免把整个折的影响归到某一组。若原置换的位置很少再次出现，不以它的分数代表普遍效果。若重复出现，也仍需独立的学生训练验证。禁止按过去 E 的结果挑选某一次置换。

selection.json 含来源、版本、各折权重、选点与重合度。candidates.csv 按候选保存贡献和频次。contributions.npz 的 scores 依次为四折、候选、方法。keys 对应字段和秩。方法轴前七列依 selection.json 的 methods 排列，之后为 128 次置换。结果不含模型或逐条流量。
