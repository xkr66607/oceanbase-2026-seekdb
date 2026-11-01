# IVF-PQ + GPU FP32 refinement 建图实验

分支 `amd-cagra-ivfpq` 从基于 7.452 分提交的 V3 继续开发。它仍使用组织方冻结的 hipVS；所有最终查询调用原 CAGRA 搜索实现，图度数 128/256、搜索 itopk>=512 与 search_width=4 不变。

## 复用来源

NVIDIA cuVS 的 CAGRA 支持用 IVF-PQ 构造初始 kNN 图，再执行图优化。Meta 的 Faiss/cuVS 集成也采用这条算法体系。这些来源说明实现路线，不代表其在 W7900D 或本题上的成绩。

- NVIDIA CAGRA：https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra
- Meta/Faiss 与 cuVS：https://engineering.fb.com/2025/05/08/data-infrastructure/accelerating-gpu-indexes-in-faiss-with-nvidia-cuvs/
- 固定库的实际构建与 GPU refinement：https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/detail/cagra/cagra_build.cuh
- 固定库 C 参数转发：https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/cagra_c.cpp

没有把其他库、论文中的实验代码或预编译文件放进评测产物；bridge 仅通过冻结库公开 C API 配置并调用现成实现。

## 本次配置

构建算法为 IVF_PQ；训练参数沿用冻结库按矩阵形状选择的启发式。候选邻居数量按 intermediate_degree 的 2 倍扩展，然后使用原始 FP32 向量在 GPU 上重算距离并精排。建图候选搜索探查 min(16,max(1,n/2000)) 个列表，与冻结库 n_lists 的形状规则匹配。LUT 和内部距离选择 FP32。

关键是向构建接口传入设备端 FP32 矩阵：固定库的主存入口会选 CPU 辅助精排；设备入口配合 refinement_rate=2 才选 GPU refine 分支。bridge 保留完整设备输入，直到 CAGRA 索引销毁后释放，防止库内非拥有视图悬空。

PQ 压缩仅用于构建候选图。最终 CAGRA 索引与查询保留 FP32 原始向量。精排只能改善已经召回的候选，不能保证补回漏掉的邻居，因此必须测 Recall，不能凭参数名称认定质量等价。

当前冻结 C API 未向 C++ 建图器转发 max_internal_batch_size；本分支没有假设该参数生效，也未声称已经限制住其内部临时显存。必须实测相对基线的 1.25 倍峰值限制，否则不能作为有效成绩。

对于行数不够形成 intermediate_degree+1 邻居请求的矩阵，保留冻结库的 GPU NN-Descent 建图；此选择仅取决于矩阵合法大小，所有正式 250K 数据使用相同 IVF-PQ 路径。

## 本地验证

使用固定 C API 头文件及真实 AMD 兼容头完成 CUDA/HIP 两种预处理路径的 C++17 语法检查；本机仅有类型/函数声明替身，没有完成 ROCm 编译或链接。

主机 API 契约测试通过 ASan/UBSan，覆盖参数指针存活、构建失败清理、设备输入持有、工作区复用、一次结果下载、改变 k/nq、可选距离和搜索失败后恢复。替身不实现 ANN、不进入生产代码，不能证明 GPU 运行、Recall 或性能。

尚无 AMD 实例，尚无本分支官方成绩。保留 `amd-cagra-submit` 的 7.452 分版本。优先独立验证 V3，再对本分支测 Recall@10/100、相对基线下降、构建时间、查询回归及峰值资源；任何门槛失败都不计为有效加速。

## 公开数据比较

`validation/benchmark_sql.py` 现在记录实际 FP32 基础向量和查询的 SHA-256。运行冻结 GPU 基线与候选后，可以执行：

```bash
python3 docs/gpu-vector-index-hipvs-cuvs/validation/compare_sql_results.py \
  --baseline /work/results/frozen.json \
  --candidate /work/results/candidate.json --dataset sift
```

比较器会拒绝输入不一致、CPU 基线、错误查询数量、ID 完整性失败、Recall 下限、超过 0.005 的相对下降和查询吞吐回归。它只检查报告中的质量/吞吐项，GPU profiler、资源、CPU 功能、恢复与真正隐藏数据仍需独立验证，不输出官方分数。
