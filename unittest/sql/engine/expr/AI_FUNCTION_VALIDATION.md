# Task 1 AI function validation

Based on the official `2026-competition` commit
`5bce9e06d1281347ad61344e4b01fab9158c58a2`.

The native seekdb executable and liboceanbase were built with CMake and Clang 17
on Ubuntu. The tests execute the production SQL engine and provider parsers.
No real model or API key is required.

## Startup timeout regression

The first `CALL` previously waited for every asynchronously loaded system
package, including unrelated maintenance packages. This could consume the
10-second query deadline before `DROP_AI_MODEL` ran. The loader now installs
the independent native AI package first. Qualified system-package calls check
that both declaration and body exist in the statement's schema snapshot. If
only the latest snapshot has them, resolution retries with a fresh guard.
Calls without a package hint retain the complete-loader wait.
The first loader invocation also starts work immediately after committing its
new job, instead of idling until the next three-second timer tick. Completed
jobs remain skipped and failed loads retain the normal retry path.

The SQL harness runs the first model DROP immediately after `SELECT 1` becomes
available, before test-user setup, with `ob_query_timeout=10000000`. It requires
the ordinary model-not-found error rather than timeout. Run the isolated check
with `--cold-start-only`; `--require-async-overlap` additionally verifies that
the first call completed before all common system packages finished loading.
No query timeout is increased by the fix.

The final executable passed the single-CPU cold check in 1.243 seconds while
other packages were still loading. A normal cold run took 0.241 seconds. Both
existing-model and absent-model DROP paths passed with the 10-second setting.
All 14 SQL/HTTP checks and all 11 production-linked unit tests passed after
the startup fix. These timings describe the local test machine.

## Unit tests

`run_ai_function_unit.py` builds liboceanbase, compiles the adjacent Google Test
sources using the database's compilation flags, links the production library,
and executes the resulting binary. All 11 tests passed. Results are written to
`<build>/ai-function-unit/results.log` and `results.xml`.

```sh
python3 unittest/sql/engine/expr/run_ai_function_unit.py \
  --build /path/to/cmake-build --deps /path/to/deps/3rd --cmake /path/to/cmake
```

## SQL and HTTP regression

`run_ai_function_regression.py` starts an isolated seekdb instance and the
adjacent deterministic protocol mock on port 8000. It invokes the repository's
mysqltest runner against the original, unmodified expected results:

- `ai_function_enhancement`: all six Task 1 areas, including Ollama empty keys
  and provider case changes.
- `ai_prompt`: existing type and argument behavior.
- `ai_model_ddl`: existing model privileges and lifecycle.

The harness also checks the originally reported JSON Array/Object query,
Unicode expansion, LONGTEXT templates/inputs/completion results exceeding 64 KiB
without truncation, invalid placeholder bounds and overflow, explicit embedding
dimensions and errors, 70 shuffled rows with NULL/filter/LIMIT mapping,
55-document rerank with stable global ordering, and malformed provider replies.
HTTP event records verify actual multi-input embedding requests, their 32-input
limit, and exclusion of SQL NULL values. The mock deliberately reverses indexed
embedding and rerank responses and does not special-case model names.

```sh
python3 unittest/sql/engine/expr/run_ai_function_regression.py \
  --repo /path/to/repo --binary /path/to/cmake-build/src/observer/seekdb \
  --client-dir /path/to/obclient --work /path/to/isolated-test-work --port 12881
```

Run against a disposable work directory with port 8000 available. The harness
recreates only its own instance, writes `result.json` and `mock-events.jsonl`,
and stops its processes on exit. It uses local dummy credentials.

The full endpoint DDL suite additionally tests `max_concurrency`, which is not
implemented in the official baseline and belongs to another contest task.
It is excluded from this Task 1 harness; the Task 1 endpoint lifecycle and
Ollama cases run in `ai_function_enhancement`.

This validates the shipped contest SQL cases using a local protocol mock.
It does not claim a result from the organizer's private scoring service.
