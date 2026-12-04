# seekdb 学习报告：商品图片更新后，如何搜到正确版本

运营刚把登山鞋的图片从 `v1` 换成 `v2`，用户随即搜索“防滑登山鞋”。数据库要读到当前快照可见的商品，只在有权限且在售的商品中排序，并用对应图片版本的向量打分。源码分析基于 seekdb 决赛基线，历史实测来自独立的 MiniVectorDB 加赛实现。 [seekdb 决赛基线](https://github.com/oceanbase/seekdb/tree/30a2eac120eb1cbd72fcde64eea02b088cac8e71)

## 一、数据库：先确定查询能读到哪一版

### SQL、索引和数据版本

SQL 经解析与绑定后，优化器根据统计信息选择访问路径和算子，执行器按计划访问事务可见的数据。seekdb 的文本查询入口会尝试复用缓存计划，未命中时再生成物理计划。比如查某租户在售商品中距离最小的 10 条，若租户和在售条件只留下几十行，可以先用复合索引找主键，再回表读向量并精确排序。若匹配行很多，逐条回表的随机访问可能成为主要成本。检查计划时，我会把访问路径、扫描行数、过滤后的行数和排序位置一起看。索引缩小了读取范围，也增加了写入和维护的成本。 [计划缓存与计划生成](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/ob_sql.cpp#L1978-L2015)

增量先写入 MemTable，再转储为 SSTable 并后台合并。同一主键可跨多个结构保留不同版本，删除标记也参与读取。MVCC 根据事务状态和快照选择可见版本，事务还能读到自己的写入。若运营事务 A 写了 `v2` 但未提交，买家的快照仍读到 `v1`。A 提交后取得的新快照可读到 `v2`。写写冲突由锁或冲突检查协调。若业务要求至少有一件商品在售，还需用锁、可串行化事务等机制保护跨行约束。 [表扫描与归并迭代器](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/storage/access/ob_table_scan_iterator.cpp#L475-L515) · [MVCC 版本选择](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/storage/memtable/mvcc/ob_mvcc_iterator.cpp#L137-L185)

### 提交、日志和崩溃恢复

seekdb 分开处理 redo 与 commit 重放，后者携带提交版本。恢复既要重放变更，也要判断整笔事务是否已提交。 [redo 重放](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/storage/tx/ob_tx_ctx.cpp#L3668) · [commit 重放](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/storage/tx/ob_tx_ctx.cpp#L3931-L3965)

- **收到 `COMMIT` 成功。** 事务已确认提交。MiniVectorDB 历史回归在收到成功响应后强杀进程，重启后仍能读到已提交的数据。
- **未发送 `COMMIT`。** 同一回归里，事务在强杀前能读到自己对旧行的更新和新行的插入，重启后旧行恢复原值，新行消失。用两项改动可以检查恢复是否只留下半笔事务。另有截断提交标记的用例。 [固定版本恢复用例](https://github.com/xkr66607/oceanbase-2026-seekdb/blob/917e33befae54a04023ade79ac79df9943a89058/tests/selftest.py#L217-L267)
- **发送 `COMMIT` 后超时。** 提交结果未知。重试前先按幂等请求标识或业务键核对所有受影响行，避免重复执行同一笔写入。

历史回归覆盖了所测的进程强杀和日志截断边界。断电持久性及多会话隔离需要分别验证。

## 二、向量检索：先定义真值，再衡量速度

Embedding 把输入映射到模型定义的空间。文本搜图需要文本与图像编码得到可比较的向量，维度相同只说明坐标能参与运算。对两条单位向量，平方 L2 距离等于 `2 - 2 × 内积`，所以 L2 升序与内积、余弦相似度降序一致。未归一化时，内积还受向量长度影响。查询、索引与真值计算应使用对应的模型版本、预处理和度量。

精确 TopK 可扫描合格向量，用容量为 K 的堆保存候选。候选淘汰就要应用完整的排名规则。假如主键 3 和 20 到原点的距离均为 5，按距离、主键升序排序，交换插入顺序后 `K=1` 都应返回 3。若只有 `K=1` 出错，先检查堆满时能否用后到的主键 3 替换主键 20。已经淘汰的行无法在输出排序时找回。加赛回归用另一组数据核对了同样的等距规则。 [并列回归用例](https://github.com/xkr66607/oceanbase-2026-seekdb/blob/8e0b821a6bd52300e665ac1b2bd6ceffc54126c9/tests/selftest.py#L533-L555)

**过滤反例。** 查询原点时，下架商品 A 距离为 0，在售商品 B 距离为 1。在售集合的 Top1 是 B，全表取 1 条再过滤只会得到空集。过滤应体现在候选资格中，权限和业务条件也要应用到混合检索的两路候选。全文检索擅长匹配品牌和型号，向量检索补充措辞不同的相关商品。两路可在统一商品 ID 后用 RRF 融合，每路贡献可写为 `weight / (c + rank)`。这样就能用名次汇总不同尺度的分数。决赛基线的混合查询通过内部 SQL 执行，支持显式 RRF。 [过滤与回滚用例](https://github.com/xkr66607/oceanbase-2026-seekdb/blob/917e33befae54a04023ade79ac79df9943a89058/tests/selftest.py#L196-L215) · [内部查询入口](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/hybrid_search/ob_hybrid_search_executor.cpp#L68-L106) · [RRF 构造](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/hybrid_search/ob_query_parse.cpp#L798-L834)

HNSW 通过多层图导航，IVF 先选分区再搜索其中的向量。扩大搜索宽度或增加探测分区通常能找回更多候选，同时增加计算和访存。量化可以节省存储带宽，使用原向量精排可以修正入选候选的距离，候选阶段漏掉的行仍要靠扩大搜索或回退扫描找回。过滤后行数很少时，直接精确计算值得作为对照。

**分组测量。** Recall@K 以同一快照、过滤和并列规则下的精确结果为真值，计算命中数除以真值条数。空真值单列检查是否误返回。100 条过滤查询平均 0.90、300 条无过滤查询平均 0.97，合并后是 0.9525，会掩盖过滤组低于 0.95 的问题。即使两组等量，0.90 与 1.00 的均值仍恰好通过 0.95 的门槛。因此应分别报告两组召回。

QPS 衡量单位时间内完成的查询数，P99 是请求延迟的第 99 百分位。增大并发可能提高 QPS，也可能因排队推高 P99。对比时固定数据、查询、并发和计时范围，记录超时，分别测冷启动与稳态。在加赛的 Linux 对照里，同一份 10,000 行、128 维的可压缩数据在优化后，日志从约 5.49 MB 降到 2.93 MB，连续浮点组无同样的空间收益。查询耗时变化落在同镜像重复运行的波动内，因而只认定了所测数据的日志空间收益。文件字节数和设备实际 I/O 也应分别报告。

## 三、多模态 AI 列：向量必须属于正确的输入版本

### 从图片到可检索向量

商品表保留标题、图片对象版本、类目和可售状态，分别建立文本和向量索引。以文搜图依赖能把文本和图片映射到共享空间的模型。若图片地址对应的内容可变，生成任务应绑定对象版本或摘要，使重试能定位原输入。换模型时可并行生成新版向量并建索引，核对覆盖率与召回后再切换。等待生成期间，全文检索仍可按业务策略返回商品。

决赛基线里，`AI_EMBED` 解析模型与 endpoint，调用服务并校验结果数量和约定维度。模型驱动的向量索引还有一条异步维护路径，可以从源码看到三个阶段。 [AI_EMBED 表达式](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/engine/expr/ob_expr_ai/ob_expr_ai_embed.cpp#L43-L135) · [模型请求与结果校验](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/engine/expr/ob_expr_ai/ob_ai_func_utils.cpp#L1510-L1561)

1. **源数据变更。** 向量 DML 为插入、删除记录操作及向量 ID，更新可表示为旧行删除与新行插入。 [变更记录](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/das/ob_das_dml_vec_iter.cpp#L498-L556)
2. **按快照计算。** 刷新任务在目标 SCN 下读取增量，收集内容和向量 ID。本批有删除标记的向量 ID 从计算输入排除，再把待计算内容交给后台。 [读取与分批](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L465-L541) · [提交和等待](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L551-L598)
3. **事务内发布。** 模型返回后，内部事务维护辅助表、写回派生向量并消费增量。写回与消费一起提交，便于恢复时从尚未消费的记录继续。源码能看到这条事务边界。迟到任务能否覆盖当前值，还要结合向量 ID、目标键、并发写入与恢复路径验证。 [事务开始和校验](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L798-L822) · [派生更新与事务结束](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L895-L977)

### 用可控时序检查一致性

下面是异步 AI 列的验证设计。模型调用放在事务外，任务绑定行实例、输入修订和模型版本。发布事务原子地校验身份、写回向量并消费任务，重复计算的结果也须经过同一校验。

| 场景 | 要验证的结果 |
| --- | --- |
| 旧图片 `v1` 的任务迟到 | 先发布 `v2`，再放行被阻塞的 `v1`。检查基表图片和向量修订仍为 `v2`，索引只保留当前向量 |
| 换图事务回滚 | 旧图片、旧向量和旧索引可见，本次更新意图随事务撤销 |
| 同主键删后重建，或同名 AI 列重建 | 旧任务携带的行或列身份已失效，写回受到拦截 |
| 派生发布事务提交前崩溃 | 重启后能发现或重试任务，基表与索引无部分发布 |
| 派生发布事务提交后崩溃 | 重启仍能检索到新向量，重试保持已发布状态 |

乱序测试用模型替身生成两个容易区分的向量，并记录旧任务已执行写回检查。放行前后分别按主键核对基表版本，再用与新、旧向量分别接近的查询检查索引结果。先在小数据集上验证该索引配置能检出两种向量，降低 ANN 漏召掩盖旧向量残留的可能。若基表版本回退，先查写回条件。若基表仍是 `v2` 而索引查到旧向量，则查索引失效与发布路径。

决赛基线的模型索引 DDL 用例覆盖维护模式配置。表中时序、故障及图像请求保留为待实测的验收设计。 [模型索引模式用例](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/tools/deploy/mysql_test/test_suite/vector_index/t/create_table_with_hybrid_vector_index.test#L409-L424)

## 学习结论

回到“防滑登山鞋”的查询，我会先按快照、权限、在售状态和图片版本独立求出合格候选，再核对距离与排名。旧图片的向量即使距离最近，也应因版本过期失去资格。这个顺序可以把漏召回与可见性错误、派生写回错误区分开。
