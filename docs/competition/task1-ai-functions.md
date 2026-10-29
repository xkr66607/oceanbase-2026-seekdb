# 赛题一 AI 函数增强

本提交在 seekdb SQL 表达式和 Provider 客户端中完成赛题一的补齐，不调用真实模型，不对比赛模型名或输入做特殊处理。

- AI_PROMPT 保留 TEXT/LONGTEXT 和 JSON 参数；统一新旧模板替换入口，处理重复、嵌套、Unicode、转义内容、越界下标和长度溢出，并限制嵌套深度。
- AI_EMBED 校验正整数维度、响应数量、非空向量、各向量维度及有限数值；OpenAI 按 index、Dashscope 按 text_index 恢复原输入顺序，拒绝重复和越界响应。
- 跨行 Embedding 接入 SQL batch evaluator，按模型和维度分组，每次最多携带 32 个有效输入；跳过 NULL 和 skip 行，保留原始行映射，整批成功后才标记完成。
- AI_COMPLETE 支持长文本和 JSON 配置，要求非空字符串响应，返回实际文本。
- Ollama 使用原生非流式 generate/embed 协议，不要求 API Key；处理 options、max_tokens 到 num_predict 的映射和顶层 dimensions。保留已有的大小写兼容 Endpoint 管理。
- AI_RERANK 的字符串和对象数组统一分批，每批 20 项；校验数量、index、数值分数，转换全局 index，按分数降序和原始 index 升序排序，保留对象原始 ID。
- HTTP 客户端复制请求体交给 libcurl，避免临时 JSON 缓冲释放后仍被引用；重试前清空响应，校验 JSON 顶层类型，并在清理异步响应缓冲后释放 allocator 引用。

## 验证记录

使用仓库指定的 Clang 17.0.6、第三方头文件和由 CXX 1.0.202 及仓库生成器产生的真实接口头文件，对以下文件运行 C++20 语法编译检查：

- ob_ai_func_client.cpp
- ob_ai_func_utils.cpp
- ob_expr_ai_complete.cpp
- ob_expr_ai_embed.cpp
- ob_expr_ai_rerank.cpp
- ob_expr_ai_prompt.cpp
- unittest/sql/engine/expr/test_ob_openai_utils.cpp
- unittest/sql/engine/expr/ob_expr_ai_prompt_test.cpp

新增单元测试源码覆盖乱序和非法 Embedding、维度与数量校验、空 Completion 响应、Ollama 请求结构、Rerank 同分稳定排序、非法结果，以及重复和嵌套 Prompt。

验证范围是源文件语法编译检查，未执行这些单元测试二进制，也未完成数据库整库构建或组委会 Mock AI Service 的官方 mysqltest。最终通过情况与得分必须由比赛平台评测确认。
