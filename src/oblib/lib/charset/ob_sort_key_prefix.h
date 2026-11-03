/*
 * Copyright (c) 2025 OceanBase.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 */
#pragma once

#include "lib/charset/ob_charset.h"

namespace oceanbase {
namespace common {

// An unequal prefix determines string order. Equal prefixes always require
// the authoritative comparator, including its trailing-space tie handling.
// This is the abbreviated-key technique used by PostgreSQL sort support,
// adapted to OceanBase's own collation weights rather than libc strxfrm.
inline bool make_sort_key_prefix(const ObString &str, const ObCollationType collation,
                                 uint64_t &key)
{
  key = 0;
  if (nullptr == str.ptr() && str.length() != 0) return false;
  const auto *p = reinterpret_cast<const unsigned char *>(nullptr == str.ptr() ? "" : str.ptr());
  if (CS_TYPE_BINARY == collation || CS_TYPE_UTF8MB4_BIN == collation) {
    const unsigned char padding = collation == CS_TYPE_BINARY ? 0 : ' ';
    for (int i = 0; i < 8; ++i) {
      // For PAD SPACE sorts, the two end-space tie modes disagree about
      // trailing control bytes. Such values use the complete comparator.
      if (collation != CS_TYPE_BINARY && i < str.length() && p[i] < ' ') return false;
      key = (key << 8) | (i < str.length() ? p[i] : padding);
    }
    return true;
  } else if (CS_TYPE_UTF8MB4_GENERAL_CI != collation) {
    return false;
  }
  const ObCharsetInfo *cs = ObCharset::get_charset(collation);
  const unsigned char *end = p + str.length();
  for (int i = 0; i < 4; ++i) {
    ob_wc_t cp = ' ';
    if (p < end) {
      const int bytes = cs->cset->mb_wc(cs, &cp, p, end);
      if (bytes <= 0) return false;
      p += bytes;
      if (cp > cs->caseinfo->maxchar) {
        cp = OB_CS_REPLACEMENT_CHARACTER;
      } else {
        const ObUnicaseInfoChar *page = cs->caseinfo->page[cp >> 8];
        if (nullptr != page) {
          cp = cs->state & OB_CS_LOWER_SORT ? page[cp & 255].tolower : page[cp & 255].sort;
        }
      }
    }
    if (cp > 0xffff || cp < ' ') return false;
    key = (key << 16) | cp;
  }
  return true;
}

} // namespace common
} // namespace oceanbase
