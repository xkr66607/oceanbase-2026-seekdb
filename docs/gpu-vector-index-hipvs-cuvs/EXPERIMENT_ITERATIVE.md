# 固定库迭代建图实验

分支 `amd-cagra-iterative` 基于 `amd-cagra-v2`，仅额外把图构建器选择为组织方固定版本已提供的 `ITERATIVE_CAGRA_SEARCH`。

实际算法直接来自 AMD hipVS / NVIDIA cuVS：
https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/detail/cagra/cagra_build.cuh

该源码中 `iterative_build_graph` 从小图开始，逐步扩大数据规模，用库内 CAGRA search 和图优化迭代构建最终图。本分支不复制、更改或替换这些库函数。

graph_degree=128、intermediate_graph_degree=256 和查询参数保持不变。`nn_descent_niter` 对这个构建器不生效；它不是把 NN-Descent 强行提前停止。FP32、ID 映射、首条查询计时、快照和 CPU VSAG 路径均保留 V2 的行为。

此实验的目的，是比较库内另一种成熟实现是否能减少此平台上的建图开销。选择器存在于固定提交的 C API，不代表其在正式环境已经通过编译、性能、Recall 或显存门槛；库的枚举本身标记为 experimental。尤其不能推断 Hidden250K 相比基线的 Recall 下降一定小于 0.005。

本地完成了 API 头文件语法检查；没有 AMD GPU 测试结果，没有新得分。V2 的主机内存/执行器测试不能用来证明这个构建器的图质量。

推荐先验证 V2，再独立测试本分支；比较构建时间、Recall@10/100、QPS 和峰值显存。任何硬门槛失败都应回到已有分支，不要以未通过门槛的原始速度作为有效加速。7.452 分版本始终保留在 `amd-cagra-submit`。
