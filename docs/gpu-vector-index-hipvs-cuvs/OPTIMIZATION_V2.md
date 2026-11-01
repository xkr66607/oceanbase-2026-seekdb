# V2：复用固定 CAGRA 实现，优化执行与传输

已得分版本保持在 `amd-cagra-submit`，提交 `f4dcef1dfcbfa1208d1f3f97325e15108af0ad4a`。用户反馈的官方结果为 7.452 分、build=1.276x、query=1.072x、gates=pass。此反馈不是 V2 的测试结果。

V2 使用分支 `amd-cagra-v2`，仍从 V5 的真实提交历史开发。AMD 单题满分为 20 分；按题面，构建与查询满分线分别是同轮基线的 3x 和 1.5x，不能承诺未测分数。

## 复用的成熟实现与依据

算法实现直接调用组织方固定的 AMD hipVS/NVIDIA cuVS CAGRA，没有引入另一套搜索实现或改动 hipVS 源码，也没有增加内核构建时需要下载的依赖。

- CAGRA 原论文：https://arxiv.org/abs/2308.15136
- 固定库 C API 分派及搜索参数：https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/cagra_c.cpp
- 固定库主存/设备入口与数据生命周期：https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/include/cuvs/neighbors/cagra.hpp
- 固定 NN-Descent 的分批上传、迭代与收敛检查：https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/detail/nn_descent.cuh
- AMD 关于锁页内存、减少小传输和异步流的指南：https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html

库本身已有自适应收敛终止逻辑，因此简单把 `nn_descent_niter=100` 改成 20，既不能确保加速，也可能损失召回。V2 保留 100、128/256 图度数、itopk>=512、search_width=4。

## 实现改动

1. 把 seekdb adaptor 中每次新建/销毁 32 MiB 栈 pthread 的路径统一到常驻 FIFO 执行器。建图、搜索、快照加载/保存仍同步完成，调用方仍等到结果就绪。线程复用不会保留上一轮 CAGRA 图。
2. 建图时先把完整 FP32 向量上传到设备，调用固定库的设备数据入口。CAGRA 对齐设备数据可能只保存引用，因此 bridge 持有设备向量，直到索引销毁后才释放。该生命周期也进入回归检查。
3. 每个索引使用显式非阻塞流，关联到 cuVS resource。查询先复制到复用的锁页主存区，再顺序提交上传、固定 CAGRA 搜索和结果下载，最后只等待该流一次。
4. 锁页缓冲区容量大于 1 MiB 时调用结束后释放，错误路径等待已提交的传输再清理。保持上一版的 GPU 查询缓冲区复用、非法长度检查和每次重置 k 对应搜索参数的逻辑。
5. 索引快照格式、SQL 参数、FP32 语义、CPU VSAG 实现均与已得分版本一致；没有延迟首次建图到计时之外。

## 已运行的本地检查

- 常驻执行器真实执行 8,000 个并发任务，检查统一线程、4 MiB 栈、嵌套同步调用、异常后恢复、启动失败和线程退出。
- 执行器与 bridge 的主机 API 契约测试通过 AddressSanitizer/UndefinedBehaviorSanitizer。契约测试使用明确标记的主机替身，只验证异步流顺序、设备输入所有权、复用和错误清理，不测试 GPU 算法或 Recall；替身未放入生产仓库。
- 修改后的完整 `ob_vsag_adaptor.cpp` 用本地已有 clang-17/seekdb 依赖执行了开启 `OB_BUILD_CUVS` 的语法检查。bridge 用指定 hipVS 提交的 C API 头文件执行严格 C++17 语法检查；本地 CUDA 声明替身只供语法检查，不链接到提交产物。
- 纯主机派发微基准一次测得常驻执行约 29 us、新建/销毁约 47 us；不同轮次有波动。该数字只说明主机线程派发开销，不能当成 GPU 或端到端加速。

尚未运行 V2 的真实 ROCm 编译、GPU kernel、峰值显存、Recall、重启恢复和官方评测。设备输入会改变建图阶段的显存分布，必须检查相对 V5 的 1.25 倍显存门槛。锁页与流优化也必须在实际 AMD 设备上验证。

在 AMD 实例上运行 `validation/build_and_validate.sh`，再执行离线 DDL/持久化 smoke 和 `benchmark_sql.py`。对 V5、已得分版本、V2 使用同一份公开数据、相同 SQL 逐个比较；4096 条单行 SQL 的 Top-10/100 均需测试。没有 GPU 实测之前，V2 只应被视为待验证候选。

## 库内迭代建图实验

另一条实验分支可以把 `build_algo` 设为固定库 C API 已提供的 `ITERATIVE_CAGRA_SEARCH`。这会直接复用库内的渐进式 CAGRA search/optimize 建图实现，避免 NN-Descent 的整套迭代流程，图度数及最终查询实现保持不变。

算法入口存在不等于它在 W7900D、两个正式数据集上更快或召回达标。必须分别测 build、Recall@10/100、相对基线下降及显存；在通过这些检查之前，不替换已得分分支，不声称得到更高分。
