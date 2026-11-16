# MiniVectorDB 性能候选

基于官方 seekdb 的 2026-competition-round2 分支开发，起点为 c842a368c3394748d0499386c18f6b465242e141。实现使用 C++17 和标准库。

## 构建与启动

Linux x86_64 使用 GNU C++ 编译器构建。

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
./build/minivectordb --data-dir ./data
~~~

Dockerfile 从源码构建，运行阶段直接以前台进程接收标准输入。将卷挂到 /data 以在重启时保留数据。

~~~sh
docker build --platform linux/amd64 -t minivectordb .
docker run --rm -i --network none -v minivectordb-local:/data minivectordb
~~~

数据目录按 `--data-dir` 参数、`MVD_DATA_DIR` 环境变量、`./data` 的顺序解析。镜像在运行阶段设置 `MVD_DATA_DIR=/data`，所以默认启动、只带 `--mode ann` 或只带 `--mode exact` 的启动都使用挂载到 /data 的卷；显式 `--data-dir` 仍然优先。

镜像默认使用官方 JSONL 协议（见下节），不需要额外启动参数。文本协议只保留给本地自测和故障注入工具，显式加 `--protocol text` 才启用；`--input line`、`--mode exact|ann` 仍可用于文本模式。

## 官方 JSONL 协议（镜像默认）

启动时打开数据目录、完成日志恢复和现有向量索引初始化，然后输出且只输出一行 `{"type":"ready"}` 并立即刷新。之后每一物理行是一条 UTF-8 JSON 请求：

~~~json
{"id":1,"op":"execute","sql":"SELECT id FROM docs ORDER BY id;","search_mode":"exact"}
{"id":"shutdown-1","op":"shutdown"}
~~~

`execute` 把 `sql` 原文交给现有执行器，一条请求只包含一条语句；语句内部的分号、换行和转义不受传输层影响。`search_mode` 为 `exact` 或 `ann`，默认 `exact`，同一进程内可逐条切换，不需要重启。每个合法请求恰好返回一行 JSON：`id` 按请求中的原始 JSON 文本回显（整数、字符串、超过 2^53 的整数和浮点都保持原类型），`ok` 为布尔值。查询返回 `columns` 和二维 `rows`，空结果保留列名；修改返回按实际影响行数计数的整数 `affected_rows`；预期 SQL 错误返回 `{"ok":false,"error":{"code":"...","message":"..."}}` 并继续服务。`shutdown` 执行回滚、刷盘和关闭，返回 `{"id":原请求ID,"ok":true}`、刷新后以退出码 0 结束。

结果直接来自执行器的类型化行数据，由 `ResultSink` 序列化，不重新解析文本协议的 `RESULT`/`ROW`/`END`：BIGINT 保持整数精度，向量投影为 JSON 数组，字符串按 JSON 规则转义，NULL 为 `null`。JSONL 路径同样使用题面要求的外部排序，行数据边产生边写 stdout，不会把整个结果集重新累积到内存，也不会在超限时截断后返回成功。官方检查器每条响应最多读取 16 MiB（`max_response_bytes: 16777216`）：本实现始终输出完整的一行 JSON，超过该上限属于检查器读取边界，未做截断或伪造成功；本地已验证 24.6 MB 单行响应可完整生成和解析。

## 文本协议（本地工具，`--protocol text`）

本地文本协议输出 READY。SQL 默认以分号结束，支持多行输入。修改返回 OK 和受影响行数，查询输出 RESULT 列名、ROW 数据和 END 行数，字段用制表符分隔。可恢复错误以 ERROR 和错误名返回。正常关闭使用 EOF 或独立一行 .quit，未提交事务随关闭回滚。--input line 使用每行一条语句。

~~~sql
CREATE TABLE docs (id BIGINT PRIMARY KEY, category VARCHAR(16), e VECTOR(2));
INSERT INTO docs VALUES (1, 'database', [1,0]), (2, 'database', [0,1]);
BEGIN;
UPDATE docs SET e=[0.9,0.1] WHERE id=1;
SELECT id,L2_DISTANCE(e,[1,0]) AS d FROM docs WHERE category='database' ORDER BY d LIMIT 2;
ROLLBACK;
SELECT * FROM docs ORDER BY id;
~~~

重启时复用同一个数据目录，执行 SELECT 核对已提交的两行。字符串字面量使用单引号，支持双单引号转义，VARCHAR 长度按 Unicode 标量数。向量可以使用数组或包含数组的字符串字面量，存储按 float32，距离使用 double 累加。当前 SQL 范围是 CREATE TABLE、CREATE VECTOR INDEX、INSERT、SELECT、UPDATE、DELETE、BEGIN、COMMIT 和 ROLLBACK。SELECT 支持列投影、AND 过滤、ORDER BY、LIMIT 和 L2_DISTANCE。主键和并列顺序遵循题面。

## 存储和检索

日志沿用 `MVD1` 帧和已有 CRC、提交标记。含至少一个 32 维或更长向量的行，只有所有向量都能用 binary16 正规值或带符号零逐位还原，才写入新的短记录类型。其他行维持原 float32 记录。新版能够读取已有日志和两种记录混写的日志。旧版程序不能打开包含新短记录类型的数据目录。`MVD_DISABLE_JOURNAL_COMPACT=1` 可让新版继续写原格式，该设置不改变已有数据。

- journal.mvd 保存表结构、记录版本和删除标记。记录有长度和校验。提交响应前写出日志与提交标记；MVD_SYNC=commit 额外执行 fdatasync。镜像默认 MVD_SYNC=off，对应题包的进程强杀场景。批量追加合并系统调用，单条语句失败时丢弃该语句的追加范围。
- 主键目录保存记录偏移。读取从磁盘逐行解码。事务额外保存未提交位置，查询叠加自己的写入，恢复只应用完整提交并截断未提交尾部。
- 默认 --mode exact。索引是已提交行的可重建内存快照，预算 64 MiB，提交后按表失效并重建。支持 AVX2/FMA 的 CPU 上，32 到 1024 维且维度为 32 的倍数时，优先用紧凑的 int8 编码筛选候选。保留原始 float32 向量，并按 SQL 求值器的 double 累加顺序复算候选距离。用量化误差的下界证明被淘汰的行无法进入 TopK；无法证明时回退到 float32 筛选，必要时逐行 double 计算。其余维度沿用 float32 筛选。SQL 层直接输出索引的有序结果，并复用同一距离投影。距离并列按主键升序。对重复查询的低基数整数等值条件，提交快照维护有界的行位置查找表，复杂过滤仍按原谓词计算。--mode ann 在声明了向量索引时保留按中位数分区的深度优先搜索，距离使用同一累加顺序。事务中和超预算时回到精确磁盘扫描。
- 64 MiB 是索引快照本身的预算；进程峰值内存同时包含日志缓冲、行数据和解码缓冲，本地单独采集。128 维时快照实测约 1.2 KB/行（2 列表 1 168 B、3 列表 1 224 B），预算内约可放 5.5 万行，超过即回退精确磁盘扫描。当前主键目录按行数占内存，无 LIMIT 的普通列排序按约 1 MiB 分段：内存内先排序，超出后把有序段写入数据目录下的 `.sort-tmp/<查询标识>/` 临时文件，再以最多 8 路归并（必要时多轮）顺序输出；每组中间归并的输出写完并关闭后立即删除本组已消费的输入段，查询成功或失败都会删除本查询创建的文件。中间归并（可能写临时文件）在发送 `RESULT` 或 JSONL 响应的 `columns`/`rows` 之前完成，因此该阶段失败时语句只返回一条错误响应，不会先发成功响应；文本模式为单条 `ERROR`，JSONL 模式为单个 `ok:false` 对象。最终结果开始逐行发送后的读取故障不在这一保证范围内。文本与 JSONL 两种输出共用这一排序路径，JSONL 适配器在行产生时直接序列化并写出，不缓存完整结果集。日志尚无压缩回收。资源上限按最终公开题包重新验证。

## 本地验证

~~~sh
python3 tests/selftest.py --exe build/minivectordb
python3 tests/benchmark.py --exe build/minivectordb
~~~

基准使用本地合成数据。默认 10000 行、128 维、1000 条查询、K=10，查询一半过滤，三个独立数据目录。脚本逐行验证重启持久化，使用独立精确结果验证两组查询，输出墙钟耗时和进程统计。正式平台的 cgroup I/O、内存统计与评分基线需由评测驱动核验。当前本地协议、镜像构建和正式准入状态需要分别核对。

本轮候选验证（2026-11-11）：Linux 自测 27/27，OceanBase 公开协议工具对本地可执行文件和备用 Linux amd64 运行镜像均检查 20/20。原 Dockerfile 在本机拉取编译基础镜像时遇到网络中断。五轮交替对照中，10,000 条 128 维向量、1,000 次 exact 查询的本地中位数从 194.626 ms 降到 156.938 ms，有过滤与无过滤 Recall@10 均为 1.0。两版日志文件大小一致。此处仅记录本地验证，正式性能和 Prompt 分以平台结果为准。

本轮性能对照以 `51afbe7ec` 为基线，使用 Linux JSONL、10,000 条 128 维向量和 1,000 次 exact 查询（K=10，过滤与无过滤各半）。五轮交替运行的中位数为写入 109.010 → 74.627 ms、查询 180.811 → 141.273 ms、查询峰值 RSS 17,084 → 13,368 KiB。两组 Recall@10 均为 1.0，每轮日志均为 5,491,470 字节。小规模日志对照逐字节一致，独立 CRC32 校验和双向重启读取均通过。

历史本地覆盖：自测 25 项（Linux 25/25；Windows 20 过 + 5 项 Linux 专属跳过），exact 模式逐条比对独立 Python oracle；10 000 行三轮 A/B、30 000 行容量、120 000 行超预算回退、24 MiB 外部排序、归并写失败边界、事务恢复和 JSONL 协议回归均有原始记录，冻结候选为 `build/r6-freeze-*/`。官方协议检查（固定提交 `f4d4e26653af823a7601668802f80e374ad6643c` 的 `protocol_check/`）：`--handshake-only`、`--case sql_crud`、全量公开 20 用例 95 条 SQL 均在按最终源码重建的 linux/amd64 镜像上 `passed=true`；修复前用同一官方工具复现了文本 `READY` 导致的 `invalid JSON response`。镜像本地多用例资源表现（约 29 MB 多阶段镜像、独立卷重启保留、容器内存峰值约 19 MiB/44 MiB）沿用 R5 记录。正式 MySQL 形态、官方驱动、官方资源上限和首测内部日志：**待验证**（本地实现是独立可执行程序，不是 MySQL 服务，接口以官方题包为准）。

## 本机独立复审与后续调优（2026-11-11）
以提交 51afbe7ece6071b6e2b7b7bf66cb2e0e78cc09d0 为基线，保留交接包优化，再将候选池从 max(64,8K) 缩为 max(32,4K)。精确误差界和 double 回退保持生效。
本机五轮交替 JSONL A/B：写入 110.593→77.320 ms，查询 199.698→130.986 ms，查询进程 RSS 15328→12036 KiB。两组 Recall@10=1.0。
GCC 14.2 原 Dockerfile 构建通过；最终镜像官方握手与全部 20 个公开用例通过。Linux 29/29 自测与额外 180 组索引/事务扫描/独立真值核对通过。
以上性能按交接包默认 MVD_SYNC=off 测量，对照两边一致。它仅对应进程强杀模型，不证明主机断电持久性。MVD_SYNC=commit 仍可显式开启。物理 I/O 与 cgroup 峰值未作为本轮实测结论。

## 第四轮调优（2026-11-12）

基线 `b8dde4c59dd997f866b3b611b7e16f8b9bc064ea`。源码只改两处：整数等值候选表命中时，过滤路径按四个已匹配行位置复用 AVX-VNNI 四路归约（`sweep_packed_rows_128`，整数累加逐位等价，布局与误差界不变）；向量字面量坐标解析增加 Clinger 快速路径，只接受可证明正确舍入的输入，其余仍走 `std::from_chars`。

同镜像 A/A 的噪声约 ±5%（写入 ±4%）。g++ 15.2 五轮交替：裸数组写入 81.000→69.319 ms（−14.4%）、查询 116.025→116.822 ms，两项之和 −5.5%；引号数组写入 −11.2%、两项之和 −4.8%。原 Dockerfile GCC 14.2 产物十轮交替（最终结论）：裸数组写入 71.486→63.044 ms（−11.8%）、两项之和 163.2→153.9 ms（−5.7%），引号数组写入 71.084→65.963 ms（−7.2%）、两项之和 −4.3%；写入配对胜 20/20 轮，查询 13/20 轮、单组差异在噪声内。两组 Recall@10 均为 1.0，日志每轮 5 491 470 字节，查询峰值 RSS 约 12.0 MiB。

正确性：Linux 自测 29/29；公开协议检查 20 用例 95 条 SQL 对镜像内 GCC 14.2 二进制全部通过；字面量快速路径与 `std::from_chars` 差分 1 597 706 条、0 处不一致。详细阶段耗时、噪声判定和剩余瓶颈见 `docs/perf-2026-11-12.md`。本地未达到 1.5 倍：客户端往返占实测墙钟约 25%–30%，服务端扫描受 5.12 MB/查询的内存带宽下限约束，服务端清零也只到约 130–140 ms。正式分数仍需平台对同一提交验收。


## 2026-11-14：修复与恢复读取优化

独立修复预筛最大主键边界、转义JSON键、超8键重复检测和量化转换前检查。恢复及快照顺序窗口避免边界处重复读取，同一日志诊断pread调用85→45、逻辑读取约21.5→11.0MB；不代表物理I/O或平台分数同比提升。Linux33/33、Windows27通过6跳过、官方公开20/20通过；默认吞吐检查基本持平。8位数字解析方案未获收益，已撤下。详见docs/perf-2026-11-14.md。

本地后续候选对快照向量增加自适应无损压缩：仅当整行向量都能精确表示为 binary16 正规值或正负零时，才使用两字节坐标；其他行保留 float32。journal 不变，计算与返回前精确还原 float32，F16C 按运行时能力分发并保留标量回退。设置环境变量 `MVD_DISABLE_COMPACT_INDEX=1` 可对照关闭缓存压缩，`MVD_DISABLE_F16C_CODEC=1` 可强制标量解码。

## 2026-11-15：精确块界剪枝

新增exact无过滤查询的块包围盒下界。紧密聚集的数据可跳过不可能进入Top-K的整块；随机数据不适合时保留原扫描。过滤和ANN路径不变，元数据计入原64MiB预算，journal与同步策略不变。`MVD_DISABLE_BLOCK_BOUNDS=1`可关闭新路径作诊断。实现、证明、本地多种子结果与限制见[精确块界说明](docs/exact-block-bounds-2026-11-15.md)。不将本地特定分布收益换算为官方分数。

支持 AVX2、但不支持 AVX-VNNI 的 CPU 上，128 维 int8 索引可对连续行或整数等值过滤命中的行一次筛选四条。点积仍与逐行实现相同，沿用量化误差界和精确复算。`MVD_DISABLE_VNNI=1` 可在支持 AVX-VNNI 的机器上复测这条路径。

固定64 MiB预算、128维三列样本的容量辅助测试为55,550→70,414行。60k可压缩均匀数据、200查询、3轮A/B/A，本地JSONL查询3792.8645→208.122ms，约18.2倍；10k/1000查询基本持平，不能外推官方分数或任意数据。Linux34/34、强制标量34/34、Windows28通过6跳过、官方公开20/20通过，另核对61,442种正规半精度/零模式及更新/回滚/重启后的完整向量。详见同一性能文档的后续候选章节。
