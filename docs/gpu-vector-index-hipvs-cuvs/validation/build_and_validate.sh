#!/usr/bin/env bash
# Run inside the organizer-compatible AMD environment. No downloads are performed.
set -Eeuo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
WORK_ROOT=${WORK_ROOT:-"$REPO/../gpu-validation"}
HIPVS_ROOT=${HIPVS_ROOT:-/opt/hipvs}
ROCM_ROOT=${ROCM_ROOT:-/opt/rocm}
mkdir -p "$WORK_ROOT"
WORK_ROOT=$(cd "$WORK_ROOT" && pwd)
BRIDGE="$WORK_ROOT/libseekdb_cuvs_bridge.so"
export HIPVS_ROOT ROCM_ROOT
export LD_LIBRARY_PATH="$WORK_ROOT:$HIPVS_ROOT/lib:$ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$REPO"
g++ -std=c++17 -O2 -pthread -DCUVS_EXECUTOR_STANDALONE -Isrc/oblib   unittest/oblib/vector/test_cuvs_task_executor.cpp -o "$WORK_ROOT/test_cuvs_executor"
"$WORK_ROOT/test_cuvs_executor" 2>&1 | tee "$WORK_ROOT/executor.log"
g++ -std=c++17 -O2 -pthread -DCUVS_SNAPSHOT_STANDALONE -Isrc/oblib \
  unittest/oblib/vector/test_cuvs_snapshot_file.cpp -o "$WORK_ROOT/test_cuvs_snapshot"
"$WORK_ROOT/test_cuvs_snapshot" 2>&1 | tee "$WORK_ROOT/snapshot-host.log"
git merge-base --is-ancestor 634888d9b037153fa143d2c913ba4b25503e1d62 HEAD
HIPVS_ROOT="$HIPVS_ROOT" ROCM_ROOT="$ROCM_ROOT" \
  tools/hipvs_bridge/build.sh "$BRIDGE" 2>&1 | tee "$WORK_ROOT/bridge-build.log"
cmake -S . -B build_release -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DOB_ENABLE_UNITY=ON \
  -DOB_USE_LLD=ON \
  -DOB_BUILD_CUVS=ON \
  -DOB_BUILD_CUVS_TRACE=OFF \
  -DCUVS_BRIDGE_LIB="$BRIDGE" 2>&1 | tee "$WORK_ROOT/cmake.log"
cmake --build build_release --target seekdb 2>&1 | tee "$WORK_ROOT/seekdb-build.log"
for test in persistence workspace; do
  g++ -std=c++17 -O2 -pthread -Itools/hipvs_bridge \
    "tools/hipvs_bridge/test_${test}.cpp" -L"$WORK_ROOT" -lseekdb_cuvs_bridge \
    -Wl,-rpath,"$WORK_ROOT" -o "$WORK_ROOT/test_${test}"
done
"$WORK_ROOT/test_persistence" write "$WORK_ROOT/roundtrip.cagra" 2>&1 | tee "$WORK_ROOT/persistence-write.log"
"$WORK_ROOT/test_persistence" read "$WORK_ROOT/roundtrip.cagra" 2>&1 | tee "$WORK_ROOT/persistence-read.log"
"$WORK_ROOT/test_workspace" 2>&1 | tee "$WORK_ROOT/workspace.log"
echo "Build and bridge regressions passed. SQL/profiler/resource validation is still required."
