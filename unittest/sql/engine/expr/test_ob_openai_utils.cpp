/*
 * Copyright (c) 2025 OceanBase.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


#include <gtest/gtest.h>
#include <limits>
#include "sql/engine/expr/ob_expr_ai/ob_ai_func_utils.h"
#include "share/ai_service/ob_ai_service_struct.h"

using namespace oceanbase::common;

TEST(AIEndpointTest, empty_key_is_allowed_only_for_ollama) {
  oceanbase::share::ObAiModelEndpointInfo endpoint;
  ObArenaAllocator allocator;
  ObJsonObject *params = nullptr;
  ObString input(R"({"ai_model_name":"arbitrary_model","url":"http://localhost:11434/api/generate",
                     "access_key":"","provider":"ollama"})");
  ASSERT_EQ(OB_SUCCESS, ObAIFuncJsonUtils::get_json_object_form_str(allocator, input, params));
  ASSERT_EQ(OB_SUCCESS, endpoint.parse_from_json_base(allocator, ObString("local_endpoint"), *params));
  ObString key;
  for (const char *delta : {R"({"provider":"ollama"})", R"({"provider":"Ollama"})", R"({"provider":"OLLAMA"})"}) {
    input = ObString(delta);
    ASSERT_EQ(OB_SUCCESS, ObAIFuncJsonUtils::get_json_object_form_str(allocator, input, params));
    ASSERT_EQ(OB_SUCCESS, endpoint.merge_delta_endpoint(allocator, *params));
    EXPECT_EQ(OB_SUCCESS, endpoint.check_valid());
    EXPECT_EQ(OB_SUCCESS, endpoint.get_unencrypted_access_key(allocator, key));
    EXPECT_TRUE(key.empty());
  }
  input = R"({"provider":"openai"})";
  ASSERT_EQ(OB_SUCCESS, ObAIFuncJsonUtils::get_json_object_form_str(allocator, input, params));
  EXPECT_NE(OB_SUCCESS, endpoint.merge_delta_endpoint(allocator, *params));
}

class AIResponseTest : public ::testing::Test {
protected:
  ObArenaAllocator allocator;
  ObJsonObject *object(const char *text) {
    ObString input(text);
    ObJsonObject *result = nullptr;
    EXPECT_EQ(OB_SUCCESS, ObAIFuncJsonUtils::get_json_object_form_str(allocator, input, result));
    return result;
  }
};

TEST_F(AIResponseTest, restores_embedding_indices) {
  ObOpenAIUtils::ObOpenAIEmbed provider;
  ObIJsonBase *result = nullptr;
  ASSERT_EQ(OB_SUCCESS, provider.parse_output(allocator,
      object(R"({"data":[{"index":2,"embedding":[30,31]},
                            {"index":0,"embedding":[10,11]},
                            {"index":1,"embedding":[20,21]}]})"), result));
  ASSERT_NE(nullptr, result);
  auto *array = static_cast<ObJsonArray *>(result);
  for (int64_t i = 0; i < 3; ++i) {
    auto *vector = static_cast<ObJsonArray *>(array->get_value(i));
    EXPECT_EQ((i + 1) * 10, vector->get_value(0)->get_int());
  }
  EXPECT_EQ(OB_SUCCESS, ObAIFuncUtils::validate_embedding_result(result, 3, 2));
  EXPECT_NE(OB_SUCCESS, ObAIFuncUtils::validate_embedding_result(result, 2, 2));
  EXPECT_NE(OB_SUCCESS, ObAIFuncUtils::validate_embedding_result(result, 3, 3));
}

TEST_F(AIResponseTest, rejects_malformed_embeddings) {
  const char *invalid[] = {
    R"({"data":{}})", R"({"data":[]})",
    R"({"data":[null]})", R"({"data":[{"embedding":[1]}]})",
    R"({"data":[{"index":-1,"embedding":[1]}]})",
    R"({"data":[{"index":1,"embedding":[1]}]})",
    R"({"data":[{"index":0.5,"embedding":[1]}]})",
    R"({"data":[{"index":0,"embedding":[]}]})",
    R"({"data":[{"index":0,"embedding":[null]}]})",
    R"({"data":[{"index":0,"embedding":["1"]}]})",
    R"({"data":[{"index":0,"embedding":[true]}]})",
    R"({"data":[{"index":0,"embedding":[1]},{"index":0,"embedding":[2]}]})",
    R"({"data":[{"index":0,"embedding":[1]},{"index":1,"embedding":[2,3]}]})"
  };
  ObOpenAIUtils::ObOpenAIEmbed provider;
  for (const char *text : invalid) {
    SCOPED_TRACE(text);
    ObIJsonBase *result = nullptr;
    EXPECT_NE(OB_SUCCESS, provider.parse_output(allocator, object(text), result));
    EXPECT_EQ(nullptr, result);
  }
}

TEST_F(AIResponseTest, rejects_nonfinite_embedding_elements) {
  for (double value : {std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
    ObJsonArray *vectors = nullptr;
    ObJsonArray *vector = nullptr;
    ASSERT_EQ(OB_SUCCESS, ObAIFuncJsonUtils::get_json_array(allocator, vectors));
    ASSERT_EQ(OB_SUCCESS, ObAIFuncJsonUtils::get_json_array(allocator, vector));
    ObJsonDouble *element = OB_NEWx(ObJsonDouble, &allocator, value);
    ASSERT_NE(nullptr, element);
    ASSERT_EQ(OB_SUCCESS, vector->append(element));
    ASSERT_EQ(OB_SUCCESS, vectors->append(vector));
    EXPECT_NE(OB_SUCCESS, ObAIFuncUtils::validate_embedding_result(vectors, 1, 1));
  }
}

TEST_F(AIResponseTest, completion_requires_nonempty_text) {
  ObOpenAIUtils::ObOpenAIComplete provider;
  for (const char *text : {R"({})", R"({"choices":[]})",
       R"({"choices":[{"message":{"content":null}}]})",
       R"({"choices":[{"message":{"content":17}}]})",
       R"({"choices":[{"message":{"content":""}}]})"}) {
    ObIJsonBase *result = nullptr;
    EXPECT_NE(OB_SUCCESS, provider.parse_output(allocator, object(text), result));
  }
  ObIJsonBase *result = nullptr;
  EXPECT_EQ(OB_SUCCESS, provider.parse_output(allocator,
      object(R"({"choices":[{"message":{"content":"line\ntext"}}]})"), result));
}

TEST_F(AIResponseTest, ollama_uses_native_protocol_without_key) {
  ObOllamaUtils::ObOllamaComplete provider;
  ObArray<ObString> headers;
  ObString key;
  EXPECT_EQ(OB_SUCCESS, provider.get_header(allocator, key, headers));
  ASSERT_EQ(1, headers.count());
  ObString model("arbitrary-model"), system("instruction"), content("input");
  ObJsonObject *body = nullptr;
  ASSERT_EQ(OB_SUCCESS, provider.get_body(allocator, model, system, content,
      object(R"({"temperature":0.25,"max_tokens":19})"), body));
  ASSERT_NE(nullptr, body);
  ASSERT_NE(nullptr, body->get_value("prompt"));
  EXPECT_EQ(content, static_cast<ObJsonString *>(body->get_value("prompt"))->get_str());
  EXPECT_FALSE(body->get_value("stream")->get_boolean());
  auto *options = static_cast<ObJsonObject *>(body->get_value("options"));
  ASSERT_NE(nullptr, options);
  EXPECT_EQ(19, options->get_value("num_predict")->get_int());
  ObOllamaUtils::ObOllamaEmbed embed;
  ObIJsonBase *result = nullptr;
  EXPECT_EQ(OB_SUCCESS, embed.parse_output(allocator,
      object(R"({"embeddings":[[1,2],[3,4]]})"), result));
  EXPECT_EQ(OB_SUCCESS, ObAIFuncUtils::validate_embedding_result(result, 2, 2));
  EXPECT_NE(OB_SUCCESS, embed.parse_output(allocator,
      object(R"({"embeddings":[[1,null]]})"), result));
}

TEST_F(AIResponseTest, rerank_sorts_scores_and_breaks_ties_by_original_index) {
  auto *input = static_cast<ObJsonArray *>(object(
      R"({"r":[{"index":2,"relevance_score":0.5},{"index":1,"relevance_score":1},
                 {"index":0,"relevance_score":0.5}]})")->get_value("r"));
  ObJsonArray *sorted = nullptr;
  ASSERT_EQ(OB_SUCCESS, ObAIFuncUtils::validate_rerank_result(allocator, input, 3, sorted));
  const int64_t order[] = {1, 0, 2};
  for (int64_t i = 0; i < 3; ++i) {
    auto *row = static_cast<ObJsonObject *>(sorted->get_value(i));
    EXPECT_EQ(order[i], row->get_value("index")->get_int());
  }
}

TEST_F(AIResponseTest, rerank_rejects_duplicate_missing_and_invalid_indices) {
  for (const char *text : {
      R"({"r":[{"index":0,"relevance_score":1},{"index":0,"relevance_score":2}]})",
      R"({"r":[{"index":0,"relevance_score":1}]})",
      R"({"r":[{"index":-1,"relevance_score":1},{"index":1,"relevance_score":2}]})",
      R"({"r":[{"index":2,"relevance_score":1},{"index":1,"relevance_score":2}]})",
      R"({"r":[{"index":0,"relevance_score":"1"},{"index":1,"relevance_score":2}]})"}) {
    auto *input = static_cast<ObJsonArray *>(object(text)->get_value("r"));
    ObJsonArray *sorted = nullptr;
    EXPECT_NE(OB_SUCCESS, ObAIFuncUtils::validate_rerank_result(allocator, input, 2, sorted));
    EXPECT_EQ(nullptr, sorted);
  }
}
