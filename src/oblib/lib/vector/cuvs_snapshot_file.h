#pragma once

#include <cstdio>
#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace oceanbase {
namespace common {
namespace obvsag {

// The fixed hipVS serializer accepts a filename. A seekable, anonymous memfd
// supplies that interface without an intermediate disk write. Every call owns a
// fresh descriptor; the final seekdb snapshot still goes to its persistent stream.
inline FILE *create_cuvs_snapshot_file(bool prefer_memory = true)
{
#if defined(__linux__) && defined(MFD_CLOEXEC)
  if (prefer_memory) {
    const int fd = ::memfd_create("seekdb-cagra-snapshot", MFD_CLOEXEC);
    if (fd >= 0) {
      FILE *file = ::fdopen(fd, "w+b");
      if (file != nullptr) { return file; }
      ::close(fd);
    }
  }
#else
  (void)prefer_memory;
#endif
  // A restricted container may reject memfd. Keep the original file semantics.
  return ::tmpfile();
}

} // namespace obvsag
} // namespace common
} // namespace oceanbase
