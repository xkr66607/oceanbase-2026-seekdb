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
#include "sql/engine/expr/ob_expr_ai/ob_ai_func_utils.h"

using namespace oceanbase::common;

TEST(AIPromptEnhancement, repeated_json_and_nested_arguments) {
  ObArenaAllocator allocator;
  ObString json(R"({"template":"{0}|{0}|{1}|{2}","args":["世界",{"a":[1,true]},
      {"template":"inner {0}","args":["quote\"\\\n"]}]})");
  ObJsonObject *prompt = nullptr;
  ASSERT_EQ(OB_SUCCESS, ObAIFuncJsonUtils::get_json_object_form_str(allocator, json, prompt));
  ObString result;
  ASSERT_EQ(OB_SUCCESS, ObAIFuncPromptObjectUtils::replace_all_args_in_template(allocator, prompt, result));
  const std::string text(result.ptr(), result.length());
  EXPECT_EQ(0, text.find("世界|世界|"));
  EXPECT_NE(std::string::npos, text.find("inner quote\"\\\n"));
  ObString legacy;
  ASSERT_EQ(OB_SUCCESS, ObAIFuncPromptObjectUtils::replace_all_str_args_in_template(allocator, prompt, legacy));
  EXPECT_EQ(result, legacy);
}

TEST(AIPromptEnhancement, invalid_placeholder_bounds_and_overflow) {
  ObArenaAllocator allocator;
  for (const char *text : {
      R"({"template":"{1}","args":["only one"]})",
      R"({"template":"{999999999999999999999999999999}","args":["x"]})",
      R"({"template":12,"args":[]})",
      R"({"template":"{0}","args":{}})"}) {
    ObString json(text), result;
    ObJsonObject *prompt = nullptr;
    ASSERT_EQ(OB_SUCCESS, ObAIFuncJsonUtils::get_json_object_form_str(allocator, json, prompt));
    EXPECT_NE(OB_SUCCESS, ObAIFuncPromptObjectUtils::replace_all_args_in_template(allocator, prompt, result));
  }
}

TEST(AIPromptEnhancement, repeated_expansion_exceeds_old_allocation_estimate) {
  ObArenaAllocator allocator;
  ObString json(R"({"template":"{0}{0}{0}{0}{0}","args":["abcdefghijklmnopqrstuvwxyz"]})");
  ObJsonObject *prompt = nullptr;
  ASSERT_EQ(OB_SUCCESS, ObAIFuncJsonUtils::get_json_object_form_str(allocator, json, prompt));
  ObString result;
  ASSERT_EQ(OB_SUCCESS, ObAIFuncPromptObjectUtils::replace_all_str_args_in_template(allocator, prompt, result));
  EXPECT_EQ(26 * 5, result.length());
}
