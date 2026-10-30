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

Native validation was performed against the built seekdb server on Ubuntu 26,
using the default 256 KiB execution stack. The 15 statements in the unmodified
`file_sql_basic.test` execute successfully and produce output exactly matching
`file_sql_basic.result`. Another 16 native regressions cover INNER/LEFT and
cross-format joins, grouping, rescans, feature gating, secure paths, exclusive
COPY, cleanup after runtime query failure, ordinary EXPLAIN and table COPY with
NULL round trips. These local results are not an official competition score.

The two Python runners require PyMySQL. Install the four official fixtures in
an otherwise empty directory and run the basic suite before the extra tests:

```sh
python run_file_sql_basic.py --unix-socket /path/to/run/sql.sock \
  --data-dir /path/to/fixtures --output /path/to/file_sql_basic.actual
python run_file_sql_regression.py --unix-socket /path/to/run/sql.sock \
  --data-dir /path/to/fixtures
```

The setup uses a Unix socket because seekdb restricts changes to
secure_file_priv to local socket connections. Before repeating the suites,
remove only their generated `export.csv` and `table-export.csv` fixtures.
