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

本地已按该 Dockerfile 构建 linux/amd64 镜像（多阶段，约 29 MB：构建阶段 gcc 14.2.0-bookworm，运行阶段 debian:bookworm-slim），并用 `--network none` 与独立命名卷 /data 实跑：首次启动写入并提交，重启后数据和新增行都在；另起空卷时表不存在；stdout 只有协议输出、stderr 为 0 字节、退出码 0。容器内 cgroup 峰值内存：10 000 行索引构建约 19 MiB，120 000 行超出 64 MiB 索引预算回退时约 44 MiB（索引预算之外的容器峰值单独采集）。官方容器资源上限仍需题包确认。

本地协议启动输出 READY。SQL 默认以分号结束，支持多行输入。修改返回 OK 和受影响行数，查询输出 RESULT 列名、ROW 数据和 END 行数，字段用制表符分隔。可恢复错误以 ERROR 和错误名返回。正常关闭使用 EOF 或独立一行 .quit，未提交事务随关闭回滚。--input line 使用每行一条语句。具体评测协议需要与公开驱动对接。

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

- journal.mvd 保存表结构、记录版本和删除标记。记录有长度和校验，提交标记通过持久化同步后才确认成功。批量追加合并系统调用，单条语句失败时丢弃该语句的追加范围。
- 主键目录保存记录偏移。读取从磁盘逐行解码。事务额外保存未提交位置，查询叠加自己的写入，恢复只应用完整提交并截断未提交尾部。
- 默认 --mode exact。索引是已提交行的可重建内存快照，预算 64 MiB，提交后按表失效并重建。精确查询按维度分组扫描整个快照：每组 8 维就地更新所有行的 double 累加值，生成顺序与 SQL 求值器逐维一致，因此索引选行和 SQL 排序看到逐位相同的距离，并列与几乎并列都按主键稳定排序。带过滤的查询只访问通过谓词的行。--mode ann 在声明了向量索引时保留按中位数分区的深度优先搜索，距离使用同一累加顺序。事务中和超预算时回到精确磁盘扫描。
- 64 MiB 是索引快照本身的预算；进程峰值内存同时包含日志缓冲、行数据和解码缓冲，本地单独采集。128 维时快照实测约 1.2 KB/行（2 列表 1 168 B、3 列表 1 224 B），预算内约可放 5.5 万行，超过即回退精确磁盘扫描。当前主键目录按行数占内存，普通列无 LIMIT 排序在内存完成，日志尚无压缩回收。资源上限按最终公开题包重新验证。

## 本地验证

~~~sh
python3 tests/selftest.py --exe build/minivectordb
python3 tests/benchmark.py --exe build/minivectordb
~~~

基准使用本地合成数据。默认 10000 行、128 维、1000 条查询、K=10，查询一半过滤，三个独立数据目录。脚本逐行验证重启持久化，使用独立精确结果验证两组查询，输出墙钟耗时和进程统计。正式平台的 cgroup I/O、内存统计与评分基线需由评测驱动核验。当前本地协议、镜像构建和正式准入状态需要分别核对。

本地覆盖：自测 17 项（Linux 全过；Windows 16 过 + 1 项 Linux 专属跳过），exact 模式逐条比对独立 Python oracle；10 000 行三轮 A/B、30 000 行容量、120 000 行超预算回退、容器内协议与内存峰值均有原始记录。正式 MySQL 形态、官方驱动与官方资源上限：**待验证**（本地实现是独立可执行程序，不是 MySQL 服务，接口以官方题包为准）。
