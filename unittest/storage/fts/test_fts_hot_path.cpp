/*
 * Copyright (c) 2025 OceanBase.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "storage/fts/dict/ob_ft_dat_dict.h"
#include "storage/fts/ob_fts_stop_word.h"
#include "data_plane/fts/ob_fts_parser_property.h"
#include "data_plane/fts/ob_fts_parser_helper.h"
#include "storage/retrieval/ob_sparse_retrieval_util.h"
#include "storage/ob_storage_util.h"
#include "share/text_analysis/ob_token_stream.h"
#include <gtest/gtest.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <tuple>
#include "lib/utility/pdqsort.h"
#include "lib/charset/ob_sort_key_prefix.h"

namespace oceanbase {
namespace storage {
using namespace common;

class CharsetEnvironment final : public testing::Environment
{
public:
  void SetUp() override { ASSERT_EQ(OB_SUCCESS, ObCharset::init_charset()); }
};
static testing::Environment *charset_environment =
    testing::AddGlobalTestEnvironment(new CharsetEnvironment);

TEST(FTSHotPath, OldPrimeAndNewPowerOfTwoDictionaryBuckets)
{
  for (uint32_t capacity : {101U, 128U}) {
    // The map is a serialized header followed by entries. Retain a fixture
    // with the previous prime capacity to verify existing dictionary caches.
    const size_t bytes = sizeof(ObArrayHashMap::Header)
        + (capacity - 1) * sizeof(ObArrayHashMap::Entry);
    void *buffer = std::calloc(1, bytes);
    ASSERT_NE(nullptr, buffer);
    auto *map = new (buffer) ObArrayHashMap;
    auto *header = reinterpret_cast<ObArrayHashMap::Header *>(map);
    header->capacity_ = capacity;
    std::vector<std::string> keys;
    keys.reserve(70);
    for (int i = 0; i < 70; ++i) {
      keys.push_back(std::to_string(1000 + i));
      ASSERT_EQ(OB_SUCCESS, map->insert(ObString(keys.back().size(), keys.back().data()), i + 1));
    }
    for (int i = 0; i < 70; ++i) {
      ObFTSingleWord word;
      ASSERT_EQ(OB_SUCCESS, word.set_word(keys[i].data(), keys[i].size()));
      ObFTWordCode code = 0;
      ASSERT_EQ(OB_SUCCESS, map->find(word, code));
      ASSERT_EQ(i + 1, code);
    }
    ObFTSingleWord missing;
    ASSERT_EQ(OB_SUCCESS, missing.set_word("none", 4));
    ObFTWordCode code = 0;
    EXPECT_EQ(OB_ENTRY_NOT_EXIST, map->find(missing, code));
    map->~ObArrayHashMap();
    std::free(buffer);
  }
}

TEST(FTSHotPath, CaseFoldingMatchesCharsetImplementation)
{
  const std::string inputs[] = {
    "ASCII Upper And lower", "中文数据库", "\xC3\x84\xC3\x96\xC3\x9C",
    std::string("\0\x41\0\x42\0\x43", 6),
    std::string("\x41\0\x42\0\x43\0", 6),
    std::string("\xC4\xD6\xDC", 3)
  };
  const ObCollationType collations[] = {
    CS_TYPE_UTF8MB4_BIN, CS_TYPE_UTF8MB4_GENERAL_CI,
    CS_TYPE_UTF8MB4_BIN, CS_TYPE_UTF16_BIN, CS_TYPE_UTF16LE_BIN,
    CS_TYPE_LATIN1_BIN
  };
  for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
    SCOPED_TRACE(i);
    ObArenaAllocator allocator("FTSCaseTest");
    ObFTWordMap words;
    ASSERT_EQ(OB_SUCCESS, words.create(16, "FTSCaseTest"));
    ObObjMeta meta;
    meta.set_varchar();
    meta.set_collation_type(collations[i]);
    ObFTParserProperty property;
    ObAddWordFlag flags;
    flags.set_casedown();
    flags.set_groupby_word();
    ObAddWord add(property, meta, flags, allocator, words);
    ObString expected;
    const int expected_ret = ObCharset::tolower(collations[i],
        ObString(inputs[i].size(), inputs[i].data()), expected, allocator);
    ASSERT_EQ(expected_ret, add.process_word(inputs[i].data(), inputs[i].size(), 1, 1));
    ASSERT_EQ(expected_ret, add.process_word(inputs[i].data(), inputs[i].size(), 1, 2));
    if (OB_SUCCESS == expected_ret) {
      ASSERT_EQ(1, words.size());
      EXPECT_EQ(expected, words.begin()->first.get_word().get_string());
      EXPECT_EQ(3, words.begin()->second);
    } else {
      EXPECT_EQ(0, words.size());
    }
    words.destroy();
  }
}

TEST(FTSHotPath, StopwordLookupPreservesCharsetConversion)
{
  ObStopWordChecker checker;
  ASSERT_EQ(OB_SUCCESS, checker.init());
  const ObCollationType collations[] = {
    CS_TYPE_UTF8MB4_BIN, CS_TYPE_UTF8MB4_GENERAL_CI, CS_TYPE_GBK_BIN
  };
  for (auto collation : collations) {
    ObArenaAllocator allocator("FTSStopTest");
    ObObjMeta meta;
    meta.set_varchar();
    meta.set_collation_type(collation);
    for (const char *text : {"the", "database", "中文"}) {
      SCOPED_TRACE(collation);
      SCOPED_TRACE(text);
      const ObString input = ObString::make_string(text);
      ObString converted;
      const int expected_ret = ObCharset::charset_convert(allocator,
          input, collation, CS_TYPE_UTF8MB4_GENERAL_CI, converted);
      bool is_stopword = false;
      ASSERT_EQ(expected_ret, checker.check_stopword(
          ObFTWord(input.length(), input.ptr(), meta), is_stopword));
      if (OB_SUCCESS == expected_ret) {
        EXPECT_EQ(0 == std::strcmp(text, "the"), is_stopword);
      }
    }
  }
}

TEST(FTSHotPath, GroupingRetainsLastCollationEquivalentRepresentation)
{
  ObArenaAllocator allocator("FTSGroupTest");
  ObFTWordMap words;
  ASSERT_EQ(OB_SUCCESS, words.create(16, "FTSGroupTest"));
  ObObjMeta meta;
  meta.set_varchar();
  meta.set_collation_type(CS_TYPE_UTF8MB4_GENERAL_CI);
  ObFTParserProperty property;
  ObAddWordFlag flags;
  flags.set_groupby_word();
  ObAddWord add(property, meta, flags, allocator, words);
  // Supplementary code points have equal weights under this collation.
  const ObString first = ObString::make_string("😀🎉");
  const ObString last = ObString::make_string("𠀀𠀁");
  ASSERT_EQ(OB_SUCCESS, add.process_word(first.ptr(), first.length(), 2, 1));
  ASSERT_EQ(OB_SUCCESS, add.process_word(last.ptr(), last.length(), 2, 1));
  ASSERT_EQ(1, words.size());
  EXPECT_EQ(last, words.begin()->first.get_word().get_string());
  EXPECT_EQ(2, words.begin()->second);
  words.destroy();
}

TEST(FTSHotPath, BinaryIdsMatchGenericComparison)
{
  auto reference = ObDatumFuncs::get_basic_func(ObVarcharType, CS_TYPE_BINARY)->null_first_cmp_;
  uint32_t state = 17;
  for (int sample = 0; sample < 4096; ++sample) {
    std::string left(sample % 33, '\0'), right((sample / 33) % 33, '\0');
    for (char &c : left) { state = state * 1664525U + 1013904223U; c = state >> 24; }
    for (char &c : right) { state = state * 1664525U + 1013904223U; c = state >> 24; }
    if (sample % 7 == 0) right = left + " ";
    if (sample % 11 == 0) right = left;
    const ObCharsetInfo *binary = ObCharset::get_charset(CS_TYPE_BINARY);
    for (bool endspace : {false, true}) {
      const int expected = binary->coll->strnncollsp(binary,
          reinterpret_cast<const unsigned char *>(left.data()), left.size(),
          reinterpret_cast<const unsigned char *>(right.data()), right.size(), endspace);
      EXPECT_EQ(expected, ObCharset::strcmpsp(CS_TYPE_BINARY, left.data(), left.size(),
          right.data(), right.size(), endspace));
    }
    ObDatum lhs, rhs;
    lhs.set_string(left.data(), left.size());
    rhs.set_string(right.data(), right.size());
    if (sample % 13 == 0) lhs.set_null();
    if (sample % 19 == 0) rhs.set_null();
    int expected = 0, actual = 0;
    ASSERT_EQ(OB_SUCCESS, reference(lhs, rhs, expected, nullptr));
    ASSERT_EQ(OB_SUCCESS, compare_binary_retrieval_ids(lhs, rhs, actual, nullptr));
    EXPECT_EQ((expected > 0) - (expected < 0), (actual > 0) - (actual < 0));
  }
}

static std::vector<std::string> reference_english(const std::string &doc, const ObCharsetInfo *cs)
{
  std::vector<std::string> result;
  ObArenaAllocator allocator("FTSEnglishRef");
  size_t pos = 0;
  bool ended = false;
  auto delimiter = [&](size_t at) {
    return ob_isspace(cs, doc[at]) || ob_iscntrl(cs, doc[at]) || ob_ispunct(cs, doc[at]);
  };
  while (pos < doc.size() && !ended) {
    while (pos < doc.size() && delimiter(pos)) {
      const int64_t len = ob_mbcharlen_ptr(cs, doc.data() + pos, doc.data() + doc.size());
      if (len == 0) return result;
      pos += len;
    }
    const size_t start = pos;
    while (pos < doc.size() && !delimiter(pos)) {
      const int64_t len = ob_mbcharlen_ptr(cs, doc.data() + pos, doc.data() + doc.size());
      if (len == 0) { ended = true; break; }
      pos += len;
    }
    size_t first = start, last = pos;
    while (first < last && !ob_isalnum(cs, doc[first])) ++first;
    while (first < last && !ob_isalnum(cs, doc[last - 1])) --last;
    if (first < last) {
      ObString lower;
      const int ret = ObCharset::tolower(cs, ObString(last - first, doc.data() + first), lower, allocator);
      EXPECT_EQ(OB_SUCCESS, ret);
      result.emplace_back(lower.ptr(), lower.length());
    }
  }
  return result;
}

TEST(FTSHotPath, EnglishFastPathsMatchOriginalByteAndCharsetRules)
{
  const ObCharsetInfo *cs = ObCharset::get_charset(CS_TYPE_UTF8MB4_BIN);
  uint32_t state = 29;
  for (int sample = 0; sample < 2048; ++sample) {
    std::string doc = "ASCII lower Upper 123 foo-bar 中文 ＡＢＣ 😀 Straße ";
    for (int i = 0; i < 64; ++i) {
      state = state * 1664525U + 1013904223U;
      doc += static_cast<char>(state >> 24);
    }
    share::ObTextWhitespaceTokenizer tokenizer;
    share::ObBasicEnglishNormalizer normalizer;
    ObDatum document;
    document.set_string(doc.data(), doc.size());
    ASSERT_EQ(OB_SUCCESS, tokenizer.open(document, cs));
    ASSERT_EQ(OB_SUCCESS, normalizer.init(cs, tokenizer));
    std::vector<std::string> actual;
    int ret = OB_SUCCESS;
    ObDatum token;
    int64_t frequency = 0;
    while ((ret = normalizer.get_next(token, frequency)) == OB_SUCCESS) {
      actual.emplace_back(token.ptr_, static_cast<uint32_t>(token.len_));
    }
    ASSERT_EQ(OB_ITER_END, ret);
    EXPECT_EQ(reference_english(doc, cs), actual);
  }
}
TEST(FTSHotPath, DefaultPropertiesMatchValidatedJsonAndPreserveReusedFields)
{
  for (const char *name : {"space.1", "beng.1", "ngram.1", "ngram2.1"}) {
    ObFTParser parser;
    ASSERT_EQ(OB_SUCCESS, parser.parse_from_str(name, std::strlen(name)));
    ObFTParserJsonProps props;
    ASSERT_EQ(OB_SUCCESS, props.init());
    ASSERT_EQ(OB_SUCCESS, props.rebuild_props_for_ddl(ObString::make_string(name),
        CS_TYPE_UTF8MB4_BIN, false));
    ObArenaAllocator allocator;
    ObString json;
    ASSERT_EQ(OB_SUCCESS, props.to_format_json(allocator, json));
    ASSERT_FALSE(json.empty());
    for (bool reused : {false, true}) {
      ObFTParserProperty fast, reference;
      if (reused) {
        fast.min_token_size_ = 7;
        fast.max_token_size_ = 9;
        fast.ngram_token_size_ = 3;
        fast.min_ngram_token_size_ = 2;
        fast.max_ngram_token_size_ = 6;
        fast.ik_mode_smart_ = false;
        fast.dict_table_ = ObString::make_string("retained_dictionary");
        fast.stopword_table_ = ObString::make_string("retained_stopwords");
        fast.quantifier_table_ = ObString::make_string("retained_quantifiers");
      }
      reference = fast;
      ASSERT_EQ(OB_SUCCESS, fast.parse_for_parser_helper(parser, ObString()));
      ASSERT_EQ(OB_SUCCESS, reference.parse_for_parser_helper(parser, json));
      EXPECT_TRUE(fast.is_equal(reference)) << name << " reused=" << reused;
    }
  }
}
TEST(FTSHotPath, UpstreamPdqsortMatchesReferenceForCollatedRowPointers)
{
  using Row = std::tuple<bool, std::string, uint64_t>;
  const std::vector<std::string> words = {"", "a", "A", "database", "数据库", "😀",
      "full text", "full text ", "Straße", "strasse", "é", "e", std::string("a\0b", 3)};
  uint64_t state = 7349;
  for (int size : {0, 1, 2, 23, 24, 127, 128, 8192}) {
    for (int pattern = 0; pattern < 4; ++pattern) {
      std::vector<Row> rows;
      for (int i = 0; i < size; ++i) {
        state = state * 6364136223846793005ULL + 1;
        rows.emplace_back(i % 13 == 0, pattern == 3 ? "database" : words[(state >> 32) % words.size()], i);
      }
      for (ObCollationType collation : {CS_TYPE_UTF8MB4_GENERAL_CI, CS_TYPE_UTF8MB4_BIN}) {
        for (bool descending : {false, true}) {
          auto compare = [collation, descending](const Row *left, const Row *right) {
            if (std::get<0>(*left) != std::get<0>(*right)) return std::get<0>(*left);
            if (!std::get<0>(*left)) {
              const auto &a = std::get<1>(*left), &b = std::get<1>(*right);
              const int cmp = ObCharset::strcmpsp(collation, a.data(), a.size(), b.data(), b.size(), false);
              if (cmp != 0) return descending ? cmp > 0 : cmp < 0;
            }
            return std::get<2>(*left) < std::get<2>(*right);
          };
          std::vector<const Row *> actual;
          for (const auto &row : rows) actual.push_back(&row);
          if (pattern == 1 || pattern == 2) {
            std::sort(actual.begin(), actual.end(), compare);
            if (pattern == 2) std::reverse(actual.begin(), actual.end());
          }
          auto expected = actual;
          std::sort(expected.begin(), expected.end(), compare);
          ::pdqsort(actual.begin(), actual.end(), compare);
          EXPECT_EQ(expected, actual) << "size=" << size << " pattern=" << pattern;
        }
      }
    }
  }
}
TEST(FTSHotPath, IdenticalUtf8KeysMatchOriginalCollationForArbitraryBytes)
{
  const auto *charset = ObCharset::get_charset(CS_TYPE_UTF8MB4_GENERAL_CI);
  uint64_t state = 963;
  for (int sample = 0; sample < 16384; ++sample) {
    state = state * 6364136223846793005ULL + 1;
    std::string left((state >> 32) % 80, '\0');
    for (char &c : left) { state = state * 6364136223846793005ULL + 1; c = state >> 56; }
    std::string right = left;
    if (sample % 3 == 0) right += ' ';
    if (sample % 5 == 0 && !right.empty()) right.back() ^= 0x20;
    for (bool endspace : {false, true}) {
      const int expected = charset->coll->strnncollsp(charset,
          reinterpret_cast<const unsigned char *>(left.data()), left.size(),
          reinterpret_cast<const unsigned char *>(right.data()), right.size(), endspace);
      EXPECT_EQ(expected, ObCharset::strcmpsp(CS_TYPE_UTF8MB4_GENERAL_CI,
          left.data(), left.size(), right.data(), right.size(), endspace));
    }
  }
}
TEST(FTSHotPath, CanonicalIKDefaultsMatchValidatedJsonForReusedProperties)
{
  ObFTParser parser;
  ASSERT_EQ(OB_SUCCESS, parser.parse_from_str("ik.1", 4));
  for (bool reused : {false, true}) {
    ObFTParserProperty fast, reference;
    if (reused) {
      fast.ik_mode_smart_ = false;
      fast.min_token_size_ = 17;
      fast.max_token_size_ = 31;
      fast.dict_table_ = ObString::make_string("previous_dictionary");
      fast.stopword_table_ = ObString::make_string("previous_stopwords");
      fast.quantifier_table_ = ObString::make_string("previous_quantifiers");
    }
    reference = fast;
    ASSERT_EQ(OB_SUCCESS, fast.parse_for_parser_helper(parser,
        ObString::make_string("{\"ik_mode\":\"smart\"}")));
    ASSERT_EQ(OB_SUCCESS, reference.parse_for_parser_helper(parser,
        ObString::make_string(" { \"ik_mode\" : \"smart\" } ")));
    EXPECT_TRUE(fast.is_equal(reference));
    ASSERT_EQ(OB_SUCCESS, fast.parse_for_parser_helper(parser,
        ObString::make_string("{\"ik_mode\":\"max_word\"}")));
    EXPECT_FALSE(fast.ik_mode_smart_);
  }
}

TEST(FTSHotPath, AbbreviatedSortPrefixesPreserveAuthoritativeStringOrder)
{
  const std::vector<std::string> anchors = {"", " ", "a", "a ", std::string("a\0", 2),
      "a中文", "é", "AbCd", "abcd ", "😀", "数据库", "long common prefix a"};
  const auto *utf8 = ObCharset::get_charset(CS_TYPE_UTF8MB4_GENERAL_CI);
  for (ObCollationType collation : {CS_TYPE_BINARY, CS_TYPE_UTF8MB4_BIN, CS_TYPE_UTF8MB4_GENERAL_CI}) {
    const auto *cs = ObCharset::get_charset(collation);
    bool failed = false;
    auto check = [&](const std::string &left, const std::string &right) {
      if (failed) return;
      uint64_t a = 0, b = 0;
      if (make_sort_key_prefix(ObString(left.size(), left.data()), collation, a)
          && make_sort_key_prefix(ObString(right.size(), right.data()), collation, b) && a != b) {
        for (bool endspace : {false, true}) {
          const int expected = cs->coll->strnncollsp(cs,
              reinterpret_cast<const unsigned char *>(left.data()), left.size(),
              reinterpret_cast<const unsigned char *>(right.data()), right.size(), endspace);
          EXPECT_EQ((expected > 0) - (expected < 0), (a > b) - (a < b))
              << "collation=" << collation << " left_len=" << left.size() << " right_len=" << right.size();
          failed = failed || ((expected > 0) - (expected < 0) != (a > b) - (a < b));
        }
      }
    };
    for (uint32_t cp = 0; !failed && cp < 65536; ++cp) {
      unsigned char bytes[8] = {};
      const int length = utf8->cset->wc_mb(utf8, cp, bytes, bytes + sizeof(bytes));
      if (length > 0) {
        const std::string word(reinterpret_cast<char *>(bytes), length);
        for (const auto &anchor : anchors) {
          check(anchor, word);
          check(anchor, anchor + word);
          check(anchor + word, anchor);
        }
      }
    }
    uint64_t state = 749;
    for (int sample = 0; !failed && sample < 16384; ++sample) {
      std::string left(sample % 29, '\0'), right((sample / 29) % 29, '\0');
      for (char &c : left) { state = state * 6364136223846793005ULL + 1; c = state >> 56; }
      for (char &c : right) { state = state * 6364136223846793005ULL + 1; c = state >> 56; }
      check(left, right);
    }
  }
  uint64_t key = 0;
  EXPECT_FALSE(make_sort_key_prefix(ObString::make_string("abc"), CS_TYPE_UTF8MB4_UNICODE_CI, key));
}

TEST(FTSHotPath, ExactWordEqualityMatchesCollationForArbitraryBytes)
{
  uint64_t state = 179;
  for (ObCollationType collation : {CS_TYPE_BINARY, CS_TYPE_UTF8MB4_BIN, CS_TYPE_UTF8MB4_GENERAL_CI,
      CS_TYPE_UTF8MB4_UNICODE_CI}) {
    SCOPED_TRACE(static_cast<int>(collation));
    ObObjMeta meta;
    meta.set_varchar();
    meta.set_collation_type(collation);
    auto reference = get_datum_cmp_func(meta, meta);
    ASSERT_NE(nullptr, reference);
    for (int sample = 0; sample < 8192; ++sample) {
      std::string left(sample % 37, '\0');
      for (char &c : left) { state = state * 6364136223846793005ULL + 1; c = state >> 56; }
      std::string right = left;
      if (sample % 3 == 0) right += ' ';
      if (sample % 5 == 0 && !right.empty()) right.back() ^= 0x20;
      const ObFTWord a(left.size(), left.data(), meta), b(right.size(), right.data(), meta);
      int cmp = 0;
      ASSERT_EQ(OB_SUCCESS, reference(a.get_word(), b.get_word(), cmp, nullptr));
      EXPECT_EQ(cmp == 0, a == b) << collation << ":" << sample;
    }
  }
}
} // namespace storage
} // namespace oceanbase
