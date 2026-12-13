# 五字段教师与切点编码核查

实验室专用。使用原 63 组实验的 Python 环境和 prepared-v1。入口禁用 GPU，只回放已保存的 CPU 模型，不产生新模型，不改阈值，不读原 calibration 和 test 分区。无需再运行 RUN_PATH_63.ps1。

在实验室仓库根目录的 PowerShell 中首次执行以下命令。

~~~powershell
git fetch origin refs/heads/research/threshold-transfer-20261213
if ($LASTEXITCODE -ne 0) { throw 'fetch failed' }
git worktree add --detach .worktrees/cell-audit-20261213 FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw 'worktree failed' }
.\.worktrees\cell-audit-20261213\scripts\READ_CELL_AUDIT.ps1
~~~

已有工作树时只执行末行。默认项目目录为 D:\zhoumeng\Graduate\毕业论文。可传 -ProjectRoot、-Python、-Prepared 和 -Archive。后两项分别指定原 prepared-v1 目录和实验室自己生成的 path-transfer-results.zip。脚本自动搜索项目实验归档及其 path-transfer-时间 子目录，只接受 SHA-256 等于 4dac3ef9cc84233ad7dd6c80d2965e8ec67575faada27ff23df51585f958a47e 的包。不要修改摘要或重新压缩源包。

只需回传实验归档下新增的 cell-audit-时间.zip。不要把数据传到 GitHub。核对失败时保留完整报错，原始结果包和数据不动。

## 读数方法

1. 对齐全部 149,039 行。检查三个种子的 HGB 分数和编码方案一致，回放种子 17 的教师和六个编码学生。逐棵树按连续值重建路径，逐节点核对 F 支持数，核对 100 棵树的叶值和截距能否还原原包概率。
2. cells.npz 顺序与源包 identity.parquet 一致。leaves 每列是一棵树的叶节点编号。logits 为叶值之和加截距。exact_group 只表示预处理后五个 float32 输入完全相同。各学生另存 35 个布尔槽，按字段顺序、小端位序压成五字节。各自的 _group 是编码组合编号，仅在同一编码内比较。未保存原始五列、身份标识或模型文件。
3. nodes.json 的 rank 为 F 上小于等于该切点的行数，retained 表示同字段的 F 切分位置是否出现在 HGB 切点学生里。相同秩不保证两个浮点阈值在新样本上完全等价。配对逻辑是单条件的函数，只能改变神经网络学习组合的难度，不会使相同单条件的两条记录变得可区分。
4. report.json 按 F、V、C、E 分组。min_binary_errors 与 min_alarm_disagreements 分别累计各组两类真值或两类教师决定的较小计数。within_logit_mse 是每条记录与所在组平均教师分数的平方距离均值。仅 exact_group 对完整五字段确定性输入给出组内不可分的错误下界。学生仍保留连续值，不能将布尔组合的冲突数当作其不可消除的错误。以上统计都不用于选择新报警线。
5. 复核旧 384 条时另列实际新旧教师同时报警的 214 条。辨别两条流量首次分开的树节点时保留完整上层路径，分开报告叶值差与出现频数。评价集只解释历史结果，不据此挑选部署规则。
