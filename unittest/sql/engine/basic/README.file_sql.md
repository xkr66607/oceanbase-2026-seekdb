# Local file SQL regression

Build the standalone reader and writer regression from the repository root:

```sh
g++ -std=c++17 -g -fsanitize=address,undefined -Isrc \
  unittest/sql/engine/basic/test_file_scan_utils.cpp -o /tmp/test_file_scan_utils
base64 -d tools/deploy/mysql_test/test_suite/file_sql/data/simple.parquet.b64 > /tmp/simple.parquet
/tmp/test_file_scan_utils /tmp/simple.parquet
```

The database integration uses the existing FUNCTION TABLE logical and physical
operators. File columns are bound during resolution. Queries execute through
native expressions, filters, sorts, aggregates and joins. Plans containing file
tables disable plan caching because files can change outside the database.
Every execution checks the session switch and secure_file_priv. CSV and JSONL
schema inference scans the entire file without retaining rows. Execution and
rescans verify file identity, size and nanosecond modification/change times.
Parquet reads the compact-protocol footer and maintains bounded column pages;
unreferenced columns are skipped. The implemented encodings are PLAIN and
dictionary/RLE, in V1 and V2 pages, with uncompressed or raw Snappy compression.
Nested/repeated fields and other codecs/encodings fail with an explicit error.
Records/pages are bounded at 16 MiB, schemas at 4096 columns and Parquet page
value counts at 262144. CSV COPY uses an exclusive temporary file, publishes by
an atomic no-replace link and removes temporary files on failure.

Run the existing `file_sql_basic` mysqltest suite after building seekdb. Native
SQL execution and the full server build must be validated separately from the
standalone tests; standalone success does not establish a competition score.
