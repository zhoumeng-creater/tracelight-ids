# 小网络能否利用树的数值分界

2026 年 12 月 13 日，独立原型和[实验室开发筛查入口](THRESHOLD_TRANSFER_LAB.md)。以 UNSW 的旧开发记录提出问题，不读取旧 calibration 或 test，不使用外部评分结果选模型。

## 依据及最近邻

第二轮同一组 8 个数值字段上，HGB、RF、MLP 的开发召回平均为 84.30%、83.04%、68.28%。单个种子按家族取交集下界，两种树同时命中而 MLP 漏检至少 1,259 条。旧 MLP 最佳轮在 58–60，训练上限 60。三项 TTL 字段也可能使树模型识别采集环境。依据第二轮已归档的逐攻击族计数，对每类取 max(0, HGB 命中 + RF 命中 − 全类数量 − MLP 命中)，跨互斥类别相加。

- Suh 等的 [GGPL，KDD 2026](https://www.lgresearch.ai/publication/view?seq=180)面向表格回归。[作者预处理实现](https://github.com/LGAI-Research/gbdt-guided-piecewise-linear-embeddings/blob/8cfc0b77c58c13a69cf312c063f6fa257a3101c8/gbdt_guided_piecewise_linear_embeddings_preprocessing.py#L291-L357)对相同字段和切点累积分裂得分，再在所有字段间分配总额度。XGBoost 和 LightGBM 分别使用节点增益和分裂增益。[网络实现](https://github.com/LGAI-Research/gbdt-guided-piecewise-linear-embeddings/blob/8cfc0b77c58c13a69cf312c063f6fa257a3101c8/gbdt_guided_piecewise_linear_embeddings.py#L322-L447)计算分段线性分量，利用有序参数化学习分界，投影后加连续通道，断点失活参数默认 0。查到正式出版记录和作者代码，OpenReview 全文链接返回浏览器验证页，未据此核对终版公式。没有运行作者代码。
- [TabKD，IJCAI 2026](https://www.ijcai.org/proceedings/2026/526)的[正文方法](https://arxiv.org/html/2603.15481v1)先学教师响应导向的分箱，再增加合成查询的字段组合覆盖。未核实可用的作者实现。这里使用原训练记录，不合成流量，不以师生一致率代替检测收益。
- [Ologunde 2026 年预印本摘要](https://www.researchgate.net/publication/412455678_Reading_the_Testbed_How_Three_TTL_Features_Make_Network_Intrusion_Detection_on_UNSW-NB15_Look_Solved)提示来源隔离与 TTL 风险。其结果未在本项目复现。旧版字段哈希分组无法保证主机隔离。去掉 sttl、dttl、ct_state_ttl 是单独的压力对照，不能代替新来源评价。

## 固定分界原型

每个字段保留一个连续值和最多七个严格大于分界的指示量。连续值使用相同的训练集填补和缩放，输入按 float32 定义，拒绝无穷和缺失。用仅在拟合集训练的 sklearn 1.5.1 HGB 分类器读取数值节点。按训练样本上的相同左右划分归并，再对增益求和。每个字段独立选前七个，避免把不同字段的通道配额误作位置贡献。训练相邻值之间用不大于中点的最大 float32 数作为统一分界。新值落在原来没有样本的区间时可能与原树不同。转移的是划分位置，未保留树路径、交互拓扑、叶值或概率。

第一层相当于对每个字段学习一条线性函数加有限个台阶，再经隐藏层交互。分界固定，指示量对输入几乎处处梯度为零，分界上不可导。学生只按真实标签交叉熵学习权重。8 项变为 64 维，32、16 隐层的网络有 2,625 个可训练参数，另有 56 个固定分界槽，未用槽恒为零。必须计入实际代码的索引、序列化、CPU 比较和预处理。此原型不能声称复现 GGPL，也不能把每字段限额、硬分界或对照设计单独称为原创。

## 哪些对照可以推翻教师贡献

- 同宽连续通道、同槽数分位数、真实标签单字段 CART、教师分界、教师分界的同分位区间替代。全部使用同一训练行、相同选轮机会和相同初始化的下游网络。普通连续网络还要保留旧 64、32 宽度、足够训练时间和 16 字段对照。替代组依赖教师，只用来查位置贡献，不能作为独立无教师学生。
- 替代组按训练左侧样本占比的十分区间匹配，优先替换为同区间中从未被选的最近切分。区间内不足时保留原分界。按字段报告改变的切分数和训练行数。若目标组与替代组在训练行上完全相同，该对照没有识别力。若标签 CART 胜出或普通学生追平，停止主张教师位置有额外贡献。
- 实验室开发筛查的固定矩阵、设备、定线、对照和退出条件见[运行说明](THRESHOLD_TRANSFER_LAB.md)。已见开发集上的结果不能替代跨来源评价。
