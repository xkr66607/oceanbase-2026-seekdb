# V3：从已通过官方门槛的 7.452 分提交继续优化

起点为 `f4dcef1dfcbfa1208d1f3f97325e15108af0ad4a`。用户反馈的官方结果为 build=1.276x、query=1.072x、gates=pass、7.452 分；该结果不属于 V3。

## V3 的改动

- 复用已单独通过主机测试的常驻 32 MiB 栈执行器。它只调度固定 hipVS 操作，建图、搜索、快照均保持同步完成。
- 使用 Linux `memfd_create` 提供固定库需要的文件名接口，减少快照的中间磁盘读写。每次创建全新匿名文件，完成后关闭；最终索引仍完整写入 seekdb 持久化流，OBCUVS02 格式不变。容器禁用 memfd 时回退原 `tmpfile`，不依赖 `/dev/shm` 容量。
- 快照复制缓冲区从 64 KiB 改为 1 MiB，减少中间读写调用次数。
- 将 GPU 返回 ID 与 FP32 距离放在同一设备分配的两个区域，距离起点保持 16 字节对齐。有距离输出时一次下载到复用的锁页主存，再拆分到调用方数组；无距离输出时只下载 ID。复用容量和错误清理有上限。

V3 保留已得分版本的主存数据建图入口、NN_DESCENT、graph_degree=128、intermediate_graph_degree=256、nn_descent_niter=100、itopk>=512 和 search_width=4。不包含上一版尚未实测的完整设备输入或显式非阻塞流改动，以便独立评估本次收益。

## 成熟实现与依据

计算继续直接调用组织方冻结的 AMD hipVS / NVIDIA cuVS CAGRA；没有引入新的第三方构建依赖，没有修改组织方库。

- CAGRA 论文：https://arxiv.org/abs/2308.15136
- NVIDIA CAGRA 说明：https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra
- 固定版本实现：https://github.com/AMD-Ecosystem/hipVS/tree/f96a663d0a4441d6f5344bd3ef552b71ae7b370b
- AMD 锁页内存与减少传输次数的指南：https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html
- Linux memfd 接口：https://man7.org/linux/man-pages/man2/memfd_create.2.html

## 验证范围

已实际执行常驻执行器 GoogleTest、内存文件与磁盘回退路径逐字节读写/关闭测试，以及桥接层的主机 API 契约测试。相关内存/生命周期测试通过 ASan/UBSan。主机替身只检查缓冲区、传输次数、可选距离和失败后恢复，不实现或验证 ANN，不进入生产产物。

完整 adaptor 已使用本地现有依赖与 clang-17 做语法检查；bridge 使用固定 hipVS C API 头文件做 C++17 检查。这不是 ROCm/GCC 官方编译验证。

没有 AMD 实例，因此尚未测到 V3 的 GPU 运行、端到端加速、Recall、峰值资源或新分数。memfd 会增加短期主存占用，需计入 96 GB 配额；所有实际资源门槛仍需验证。不能把内存文件测试或主机调度微基准换算为 GPU 加速。

使用 `validation/build_and_validate.sh` 在正式兼容环境编译、运行回归，再使用公开数据执行 `validation/benchmark_sql.py`。仍需离线 DDL、首条查询、重启恢复、lib=vsag、GPU profiler、Top-10/100 和完整评测验证。

## 建图方向

另开 IVF-PQ + GPU FP32 refinement 实验分支，保留 V3 的查询和持久化行为。它直接复用固定库的另一条 CAGRA 初始图构建路径，必须独立检查 Recall 相比同轮冻结基线下降不超过 0.005，以及相对显存不超过 1.25 倍。没有实测前，不以“顶级算法”代替数据证明，也不声称已经获得 20 分。
