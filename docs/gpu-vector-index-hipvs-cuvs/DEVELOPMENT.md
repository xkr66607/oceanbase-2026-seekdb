# AMD V5 本地开发交付（2026-11-01）

工作目录：`E:\ckwjx\AMD-hipVS\seekdb`。
官方题面：https://oceanbase.yuque.com/org-wiki-obtech-vh7w9r/hc3pio/seebnbaoxot1b0tb
基线：https://github.com/zihaomu/seekdb/tree/amd-oceanbase-official-contest-base-v5
冻结提交：`634888d9b037153fa143d2c913ba4b25503e1d62`。

## 当前实现

`tools/hipvs_bridge/seekdb_cuvs_bridge.c` 为每个索引复用查询、邻居 ID、距离的 GPU 缓冲区和 CAGRA 搜索参数。每块缓冲区超过 1 MiB 时在调用结束释放；稳定单行查询预热后无需重复分配这三块缓冲区。同一索引上的 bridge 搜索使用互斥锁，防止并发调用覆盖缓存。错误时释放工作区，后续调用可重新申请；补充长度溢出、空参数和返回距离复制错误检查。

保持 NN_DESCENT、graph_degree=128、intermediate_graph_degree=256、nn_descent_niter=100 和原搜索参数规则；每次根据当前 k 重设参数，避免大 k 查询影响后续小 k。FP32、SQL 接口、索引快照格式、CPU VSAG 源码均保持原样。没有修改 hipVS/cuVS。

这是一版减少查询外围开销的候选实现。尚未进行 GPU 实测，不能声称构建加速、召回达标或已获得比赛分数。构建阶段主要优化需要先在 AMD 实例上测出 GPU 建图与扫描、持久化等阶段的实际耗时，再决定下一版改动。

## 本地验证范围

已对修改后的 bridge 使用固定 hipVS 提交 `f96a663d0a4441d6f5344bd3ef552b71ae7b370b` 的公开 C API 头文件执行 g++ C++17 严格语法检查。缺少 ROCm，因此仅为该检查提供了最小 CUDA 类型/函数声明，不提供实现，不链接，不模拟 GPU，不进入提交仓库。

`test_workspace.cpp` 已通过 C++17 语法检查，真实 GPU 运行尚未完成。它覆盖不同 nq、k、可选距离输出、并发调用、非法长度后恢复、ID 数量与去重。

Python SQL 测试脚本已完成语法/命令行检查。尚未连接实际服务器运行。本地无 ROCm、hipVS 动态库和可用 AMD GPU，完整 seekdb 编译、桥接运行和 SQL 性能测试均待云端验证。

## AMD 环境复现

使用题面规定的 ROCm 7.2.4、GCC 13.3、CMake 3.31、Rust 1.97、冻结 deps/3rd 和离线 Rust vendor。hipVS 位于 `/opt/hipvs`，不修改它。不要在离线评测阶段引入联网依赖。

在仓库根目录运行：

```bash
WORK_ROOT=/work/amd-validation \
  bash docs/gpu-vector-index-hipvs-cuvs/validation/build_and_validate.sh
```

该脚本原样使用官方 bridge 与 seekdb 编译参数，再执行独立进程的快照写入/读取和工作区 GPU 回归。进程、线程测试成功不等于官方 GPU profiler 和资源门槛成功，仍需执行仓库已有离线 DDL smoke 测试、重启查询测试及官方评测。

## SQL 性能复现

启动基线与候选 seekdb，分别使用独立空实例、相同服务配置，在同一 GPU 上依次测试，不能同时运行两个 GPU 实例争抢资源。为实例创建空 `test` 数据库。测试客户端需要 numpy、pymysql；它们不属于内核构建依赖。用相同版本的客户端测试所有版本。

以下分别运行，每次换成对应实例端口；数据库必须为可写的专用测试实例：

```bash
BENCH=docs/gpu-vector-index-hipvs-cuvs/validation/benchmark_sql.py
python3 "$BENCH" --port 2881 --library vsag --label cpu \
  --rows 10000 --dim 128 --nq 64 --output /work/results/cpu.json
python3 "$BENCH" --port 2882 --library cuvs --label frozen-v5 \
  --rows 10000 --dim 128 --nq 64 --output /work/results/frozen.json
python3 "$BENCH" --port 2883 --library cuvs --label candidate \
  --rows 10000 --dim 128 --nq 64 --output /work/results/candidate.json
```

默认是合成数据功能诊断，不是 SIFT250K 正式成绩。用公开 SIFT 的 fvecs 文件时增加 `--base-fvecs /work/data/sift_base.fvecs --query-fvecs /work/data/sift_query.fvecs --rows 250000 --dim 128 --nq 4096`。脚本对选取的前 250K 语料重新计算准确真值，避免误用 SIFT1M 的真值。全量真值计算在计时外，可能耗时较长。开发用合成 256 维数据不能代表 Hidden250K。

测试自动创建随机命名的独立表，导入数据后才开始计时，执行题面原索引参数和单行 APPROXIMATE 查询，将第一条合法查询包含在构建耗时内。记录 Top-10/100 的 QPS、P95 和 Recall，检查 k 个合法、不重复且非连续的 SQL ID；最后删除本次测试表。可通过环境变量 `SEEKDB_TEST_PASSWORD` 提供数据库密码，不要写入源码或报告。

## 性能报告状态

| 指标 | CPU VSAG | 冻结 V5 GPU | 候选 GPU |
| --- | --- | --- | --- |
| CREATE INDEX + 第一条查询耗时 | 待实测 | 待实测 | 待实测 |
| Recall@10 / @100 | 待实测 | 待实测 | 待实测 |
| nq=4096 Top-10 / 100 QPS | 待实测 | 待实测 | 待实测 |
| 峰值主存 / 显存 | 待实测 | 待实测 | 待实测 |
| 重启恢复、GPU profiler、CPU 路径 | 待验证 | 待验证 | 待验证 |

正式构建分比较冻结 V5 与候选，不是 CPU 与 GPU。SIFT250K 与 Hidden250K 构建、查询加速比各按 0.4 / 0.6 权重取几何平均。通过全部门槛才能计分；开发报告不能替代官方结果。

提交前必须补齐 GPU 构建和运行证据、SIFT Recall 相比同轮基线最多下降 0.005、官方 Hidden250K 门槛、查询吞吐下限、显存与主存限制。此版本尚不建议直接消耗提测次数。

本地因网络大包传输中断采用单分支浅克隆；发布到答题仓库前先 `git fetch --unshallow origin`，保留 V5 的真实历史。提交和推送后填写匹配的分支、完整 SHA。PAT 只填比赛平台，不写进仓库文件或聊天。
