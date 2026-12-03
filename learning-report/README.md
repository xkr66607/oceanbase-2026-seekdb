# seekdb 学习报告：从记录可见性到图文检索

以商品素材搜索为例：运营更新一张商品图后，数据库要保存新内容，检索要找到满足业务条件的相似商品，后台还要确保迟到的旧向量不会覆盖新向量。这个场景把三件事连在一起：事务决定哪一版内容可见，检索决定在什么集合中排序，派生更新决定向量属于哪一版内容。

源码依据为 [seekdb 决赛基线 `30a2eac`](https://github.com/oceanbase/seekdb/tree/30a2eac120eb1cbd72fcde64eea02b088cac8e71)。报告中的 MiniVectorDB 实验来自加赛的独立实现，标有实际测试版本。AI 列一致性一节包含源码观察和设计推演，证据随对应结论给出。

## 一、数据库：一次查询读取的是哪个版本？

### 从 SQL 到数据

解析器先建立语法结构，Resolver 再把表、列、谓词绑定到具体对象。优化器选择访问路径、连接顺序及排序方式，执行器按物理计划产出结果。对普通文本查询，`ObSql::handle_text_query` 先尝试计划缓存，未取得缓存计划时进入 `handle_physical_plan`。因此重复 SQL 可能减少编译成本。对于 `WHERE category = 7 ORDER BY price LIMIT 10`，优化器仍要权衡走索引后回表与扫描后排序的成本，尤其要考虑条件的选择率。[计划缓存与计划生成](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/ob_sql.cpp#L1978-L2015)

存储层需要处理同一逻辑行位于不同结构、带有不同版本的情况。以 MemTable 和 SSTable 的组织为例，新写入可先由内存结构承接并配合持久化日志。冻结和合并逐步组织持久化表，读取时按需要合并多个来源并遵循可见性规则。日志服务于提交与恢复，合并服务于长期组织与读写成本。B+ 树按键排序，适合等值和范围读取，复合键的前缀决定可直接定位的范围。倒排索引从词项找到文档，向量索引则组织邻近候选。新增一种索引，也增加更新、删除和恢复时需要处理的状态。[表扫描与归并迭代器](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/storage/access/ob_table_scan_iterator.cpp#L475-L515)

### 事务、并发控制与故障恢复

设会话 A、B 都访问同一商品。即使 A 已写入新价格，B 仍应根据自己的读快照和事务状态选择可见版本。seekdb 的 MVCC 迭代器会跳过未完成写入的节点和已回滚版本。已提交版本可按快照版本判断可见性，本事务自身写入还有事务 ID 和序号规则。锁与写冲突检查用于协调并发写，隔离级别则决定不同语句能看到哪些变化。例如读已提交允许后续语句看到新提交，而使用同一事务快照的读仍以该快照为准。若两个写事务读到同一余额再分别扣减，还要用锁、条件更新或冲突处理守住余额约束。[MVCC 版本选择](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/storage/memtable/mvcc/ob_mvcc_iterator.cpp#L137-L185)

恢复既要能重放修改，也要知道修改所属事务的最终状态。`ObTxCtx` 分别处理 redo 和 commit replay。提交重放从日志读取提交版本，更新事务数据，并在相应分支设置持久提交状态。若只按“日志出现过这次写入”恢复可见性，崩溃前尚未提交的写入就可能错误暴露。[redo 重放](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/storage/tx/ob_tx_ctx.cpp#L3668) · [commit 重放](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/storage/tx/ob_tx_ctx.cpp#L3931-L3965)

加赛 MiniVectorDB 的 Linux 回归对照了两个故障点。收到 `COMMIT` 成功后强杀进程，重启能查到已提交写入。在未提交事务期间强杀，重启后看不到该事务改动。另有截断提交标记的用例检查整笔事务的恢复结果。该运行使用 `917e33b`、GCC 14.2，常规配置及关闭 VNNI/F16C 编解码的两次 Linux 自测均为 37/37。这些结果覆盖该实现的进程故障和日志边界。断电持久性、多会话隔离需要各自的实验。[固定版本恢复用例](https://github.com/xkr66607/oceanbase-2026-seekdb/blob/917e33befae54a04023ade79ac79df9943a89058/tests/selftest.py#L217-L267)

## 二、向量检索：先定义候选集合，再比较速度

embedding 将输入映射到模型定义的空间。图文以文搜图要求文本编码器和图像编码器能将相关内容投到可比较的空间。即便两列都是 1024 维，也须确认模型版本、预处理和归一化约定，否则距离缺乏共同含义。常用度量包括 L2 距离、内积和余弦相似度。对单位向量，平方 L2 等于 `2 - 2 × 内积`，此时排序可对应。向量未归一化时，内积还受长度影响。零向量的余弦值需由系统明确处理。

精确 Top-K 是在同一快照、度量和过滤条件下找距离最小的 K 条，并用确定的规则处理并列。直接扫描对每条合格记录计算距离，可用大小为 K 的堆维护结果。安全下界也能剪掉不可能入选的块，前提是下界与并列处理都正确。ANN 则用有限搜索换取速度。HNSW 用多层邻接图导航，扩大搜索宽度通常提高召回并增加访问成本。IVF 先查粗聚类，再扫描若干桶，探查桶数越多，通常越接近全量搜索。压缩编码可减少内存访问，候选精排能修正部分近似距离，但无法找回候选阶段完全遗漏的记录。

**过滤 Top-K 的反例。** 查询向量为 `[0,0]`，K=1。A 距离为 0，但商品已下架。B 距离为 1 且在售。在售集合中的第一名是 B。先取全局第一名再过滤会返回空结果。索引前过滤、索引搜索中施加谓词、扩大候选后过滤都可以作为执行策略。若只采用固定大小候选后过滤，需要检查它是否满足精确语义，或测量其召回损失。加赛的过滤及回滚回归用同一查询检查事务内外结果，说明检索还必须尊重记录的可见版本。[过滤与回滚用例](https://github.com/xkr66607/oceanbase-2026-seekdb/blob/917e33befae54a04023ade79ac79df9943a89058/tests/selftest.py#L196-L215)

**等距截断的最小对照。** 查询原点，主键 3 和 20 的向量分别取 `[3,4]` 和 `[-3,-4]`，距离均为 5。两种插入顺序下，`K=1` 都应返回 3。如果 `K=2` 始终按 `3,20` 返回，只有 `K=1` 随插入顺序变化，就优先检查堆满时的替换条件。后到的主键 3 如果被等距比较淘汰，输出阶段排序也找不回来。MiniVectorDB 后续版本的并列和过滤回归使用另一组数据，验证了同一条规则。 [并列回归用例](https://github.com/xkr66607/oceanbase-2026-seekdb/blob/8e0b821a6bd52300e665ac1b2bd6ceffc54126c9/tests/selftest.py#L533-L555)

### 全文、向量与混合检索

例如搜索“防滑登山鞋”，全文检索可保留品牌、型号等词的精确匹配，向量检索补充描述不同但语义相近的商品。类目、可售状态与权限是候选约束。若两路都受同一约束，应核对条件是否传到了两路，并验证结果集合。候选汇总时可以各自变换分数后加权，也可按名次融合。RRF 的一路贡献形如 `w / (c + rank)`，由名次和权重控制影响，分数不必共用尺度。两路候选窗口太小仍会漏掉本可在融合后靠前的商品。

决赛基线的原生混合查询中，`ObHybridSearchExecutor` 先生成内部 SQL 再执行读取。融合配置默认 `WEIGHT_SUM`。显式 RRF 路径生成窗口 `RANK`，按 `weight / (rank_constant + rank)` 构造各路贡献。这里的混合查询负责融合候选。下一节的模型驱动向量索引负责生成与维护向量。[内部查询入口](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/hybrid_search/ob_hybrid_search_executor.cpp#L68-L106) · [默认融合配置](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/hybrid_search/ob_query_parse.h#L56-L71) · [RRF 构造](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/hybrid_search/ob_query_parse.cpp#L798-L834)

### Recall、QPS 与 P99

以过滤后的精确结果 `G` 作为真值，近似结果 `A` 的单查询召回可写成 `|A ∩ G| / |G|`。筛选后不足 K 条时分母取真值实际条数，空真值单独统计。QPS 是测量区间内每秒完成的请求数。P99 是 99% 请求不超过的延迟，应说明是否包含排队、模型调用与客户端往返。在固定并发下，扩大候选预算可能提高 Recall，同时增加平均与尾部延迟。提高并发可以增加 QPS，却也可能因排队使 P99 变差。因此应同时报告数据规模、过滤选择率、索引参数、并发量、预热、真值和计时范围。

此前手算得到，100 条过滤查询平均 Recall 为 0.90、300 条无过滤查询为 0.97，混合均值会达到 0.9525，仍掩盖过滤组低于 0.95 的事实。两组等量时也会发生，例如 0.90 和 1.00 的均值恰好为 0.95。应分开报告过滤与无过滤结果，再按过滤选择性看是否有某类请求掉队。

加赛团队曾在 2 CPU 配额、2 GiB 的 Linux 容器里，对两版 MiniVectorDB 做同条件对照。每组 10,000 行、128 维、1,000 次正式计时查询，其中一半带过滤。可压缩网格的日志从 5,491,470 B 降至 2,931,470 B，而连续浮点组日志大小相同。查询端几个百分点的变化小于当时同镜像 A/A 的单对墙钟波动。由此可以确认所测网格的空间效果，查询加速则需要更稳定的测量。日志文件字节数也无法直接代替设备实际 I/O。

## 三、多模态 AI 列：从计算向量到管理派生状态

### 图文入库与检索

以商品素材为例，保留原图引用、标题和类目，再按模型规范预处理图文。图像向量和文本向量可以分别入索引。以文搜图时先编码查询文本，在已对齐的空间搜索图像向量，按业务字段约束候选。若同时查标题倒排索引和图像向量索引，可以按商品 ID 去重，再做名次融合或重排。为支持更换模型，可让新旧版本的向量分别生成、校验维度、重建索引，最后切换查询端读哪一版。尚未生成或生成失败的记录，其可见性也需要明确，例如只走全文路线或在返回结果中暴露状态。

决赛基线有两种可以直接读到的入口。`AI_EMBED` 在 SQL 表达式求值中解析模型和 endpoint，调用 provider 获取 embedding，再以 `VARCHAR` 形式返回。调用层校验输出条数，指定维度时还检查结果长度。返回表达式结果之后，是否转成 `VECTOR` 并入库由调用语境决定。模型驱动向量索引则能维护持久化的派生产物。本轮源码与测试样例覆盖字符串内容及 `VARCHAR` 模型索引。图像如何编码并送入具体 provider，仍应按选用的多模态模型接口确认。[AI_EMBED 表达式](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/engine/expr/ob_expr_ai/ob_expr_ai_embed.cpp#L43-L135) · [模型请求与结果校验](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/engine/expr/ob_expr_ai/ob_ai_func_utils.cpp#L1510-L1561)

### seekdb 的即时与异步维护路径

1. **源记录变更。** `ObHybridVecLogDMLIterator` 生成含向量 ID（VID）的变更记录。插入为 `I`，删除为 `D`，更新的旧行和新行分别投影为 `D` 和 `I`。`ObEmbeddedVecDMLIterator` 的即时路径可在构造行时计算向量。异步路径可以先留下未生成向量的状态，再由刷新任务计算。[变更记录](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/das/ob_das_dml_vec_iter.cpp#L498-L556) · [派生行构造](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/sql/das/ob_das_dml_vec_iter.cpp#L639-L695)
2. **按快照取任务。** `ObHybridVectorRefreshTask` 用 `target_scn_` 读本地 tablet 的增量记录，收集待嵌入内容、VID 及删除记录，本批有删除标记的 VID 会从计算输入中排除。任务拿到模型配置后提交 `ObEmbeddingTask` 到后台 handler，计算完成后继续处理。[读取与分批](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L465-L541) · [提交和等待](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L551-L598)
3. **将结果并入事务。** `after_embedding` 在计算完成后开启内部事务并取得 RC 快照。它在同一个事务描述符下写索引辅助表、删除本批增量与被删除的派生记录、按派生表键写回向量。生成结果数与请求 VID 数不一致会报错。内部事务按处理结果提交或回滚。这样，消费记录和写回属于同一次数据库状态变更。若全部提交前中断，事务原子性是“可以从尚未消费的记录重做”的基础。[辅助表与消费](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L601-L639) · [事务开始和校验](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L798-L822) · [派生更新与事务结束](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L895-L977)

```mermaid
flowchart LR
    A[源记录 DML] --> B[增量表中的内容 VID 和操作]
    B --> C[刷新任务按 SCN 读取一批]
    C --> D[事务外计算 embedding]
    D --> E[同一内部事务维护辅助表 写回派生向量 消费增量]
    E --> G[提交后供索引维护与检索使用]
```

源码对照中，`after_embedding` 查 VID 到主键的映射时使用任务的 `target_scn_`，查派生表待更新行时则使用内部事务的快照。读取快照、目标键和写事务各有职责。配置层的 endpoint 版本属于模型服务配置管理。行内容是否已变、主键是否被重新使用，仍需沿 VID 分配、写冲突、DDL 取消和恢复调度逐项确认。[映射读取](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/vector_index/ob_hybrid_vector_refresh_task.cpp#L826-L878) · [endpoint 配置版本](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/src/observer/ai_service/ob_ai_service_executor.cpp#L253-L322)

### 用故障时间线检查派生列设计

如果实现自己的图文 AI 列，写回条件可携带表实例、行实例、输入修订和模型规则版本。外部计算在事务外完成。写入时在一个原子操作里校验这些条件并更新派生列。下列是设计推演及预期断言，用于说明哪些性质还需要验证。

- **乱序更新。** 同一行先提交 `v1` 再提交 `v2`，让 `v2` 任务先完成、`v1` 后完成。旧任务应因版本不匹配而放弃写回，最终直接查询和向量索引查询都应看到 `v2`。若先查版本、再另开事务写入，两步之间仍能发生第三次更新。
- **回滚。** 会话 A 修改源内容后回滚，会话 B 检查源内容、待处理记录和派生视图。三者应保持提交前状态。外部 HTTP 已发生时无法随数据库回滚撤销，因此必须限制其结果的可见性。异步维护可把作业意图和源记录放在同一事务。
- **删除重建。** 删除主键 7 后重新插入主键 7，让第一次创建的旧任务最后完成。即使新旧都用了输入修订 1，行实例代次仍应不同。删除重建同名表也是同理，需要检查表实例身份。查询既要排除旧派生记录，也要防止它被回调重新写入。
- **重复投递与失败。** 请求超时可能发生在服务端已完成计算之后。消费者应接受重复计算的可能，通过任务身份与条件写回避免重复发布结果。模型返回错误、条数不符或向量维度不符时，保留重试或失败状态，不能发布部分有效的那一批并标记全部完成。
- **崩溃恢复。** 在源事务提交后、模型返回后、派生写回事务提交后分别中断并重启。第一种应还能发现待处理意图，第二种允许重新计算但不能留下半写入，第三种应查询到已发布版本且重复扫描保持状态一致。每个故障点都要同时核对源版本、待处理记录、派生表和索引结果。进程内回调完成标志只表明本次执行进度，恢复需要能从持久状态重新发现任务。

官方树提供模型定义与权限用例，以及基于 `VARCHAR` 的模型索引 DDL，覆盖即时、异步、手动配置和部分非法 DDL。官方测试文件和期望输出为静态证据。图像请求、并发版本冲突、删除重建和上述故障点在本轮均未运行，设计断言保留为后续实验口径。[模型定义与权限用例](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/tools/deploy/mysql_test/test_suite/ai_function/t/ai_model_ddl.test#L120-L156) · [模型索引模式用例](https://github.com/oceanbase/seekdb/blob/30a2eac120eb1cbd72fcde64eea02b088cac8e71/tools/deploy/mysql_test/test_suite/vector_index/t/create_table_with_hybrid_vector_index.test#L409-L424)

乱序验证可以用模拟服务明确控制完成顺序。先阻塞旧请求 `v1`，放行 `v2`，等基表和 ANN 都看到 `v2` 后，再释放 `v1`。最后再查一次基表、任务和 ANN。这个顺序能排除仅靠固定等待时间、实际却没有形成竞争的假通过。

## 四、学习结论

这三部分可以用同一个问题检验：查询返回的对象、用于打分的向量、允许读取的业务条件，是否来自相容的版本？SQL 计划解释怎样到达数据，MVCC 与日志解释哪些版本可以被观察和恢复，精确真值解释索引和过滤是否返回正确候选。AI 列还要为迟到的计算结果保留输入身份，并用事务把写回与消费记录联系起来。有了这些边界，性能比较才是在同一语义下衡量成本，故障测试也才知道应检查哪些状态。
