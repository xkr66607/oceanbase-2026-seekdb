#include "lib/vector/cuvs_snapshot_file.h"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <vector>
#ifndef CUVS_SNAPSHOT_STANDALONE
#include <gtest/gtest.h>
#endif

namespace cuvs_snapshot_test {
static int check_file(bool prefer_memory)
{
  FILE *file = oceanbase::common::obvsag::create_cuvs_snapshot_file(prefer_memory);
  if (file == nullptr) return 1;
  const int fd = fileno(file);
  char path[64];
  std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
  std::vector<char> expected(1024 * 1024), actual(expected.size());
  for (size_t i = 0; i < expected.size(); ++i) expected[i] = char((i * 31 + i / 7) % 251);
  // Matches hipVS: open the descriptor path independently by filename.
  {
    std::ofstream writer(path, std::ios::binary | std::ios::trunc);
    for (int i = 0; i < 8; ++i) writer.write(expected.data(), expected.size());
    if (!writer.good()) { std::fclose(file); return 2; }
  }
  if (fseeko(file, 0, SEEK_END) || ftello(file) != 8L * long(expected.size())) {
    std::fclose(file); return 3;
  }
  std::rewind(file);
  for (int i = 0; i < 8; ++i) {
    if (std::fread(actual.data(), 1, actual.size(), file) != actual.size() || actual != expected) {
      std::fclose(file); return 4;
    }
  }
  // Matches reload: write/flush through FILE, then let a separate reader open it.
  if (fseeko(file, 0, SEEK_SET) || std::fwrite(expected.data(), 1, expected.size(), file) != expected.size() || std::fflush(file)) {
    std::fclose(file); return 5;
  }
  {
    std::ifstream reader(path, std::ios::binary);
    reader.read(actual.data(), actual.size());
    if (!reader.good() || actual != expected) { std::fclose(file); return 6; }
  }
  char target[256]{};
  const ssize_t length = readlink(path, target, sizeof(target) - 1);
  if (length > 0) std::printf("snapshot backend: %s\n", target);
  std::fclose(file);
  errno = 0;
  if (fcntl(fd, F_GETFD) != -1 || errno != EBADF) return 7;
  return 0;
}
static int run_tests()
{
  const int memory = check_file(true);
  if (memory) return memory;
  return check_file(false);
}
} // namespace cuvs_snapshot_test
#ifdef CUVS_SNAPSHOT_STANDALONE
int main() { return cuvs_snapshot_test::run_tests(); }
#else
TEST(CuvsSnapshotFileTest, byte_exact_roundtrip_and_fallback)
{
  EXPECT_EQ(0, cuvs_snapshot_test::run_tests());
}
#endif
