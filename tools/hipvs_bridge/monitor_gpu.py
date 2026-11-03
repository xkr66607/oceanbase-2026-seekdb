"""Sample device memory for a real bridge run; output JSON is separate from timing."""
import ctypes as ct
import json
from pathlib import Path
import resource
import runpy
import sys
import threading


report_path = Path(sys.argv[1])
arguments = sys.argv[2:]
library = arguments[arguments.index("--library") + 1]
# Match seekdb's early bridge loading, before any GPU runtime initialization.
bridge = ct.CDLL(library)
hip = ct.CDLL("libamdhip64.so")
hip.hipMemGetInfo.argtypes = [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
hip.hipMemGetInfo.restype = ct.c_int
assert hip.hipDeviceSynchronize() == 0
stop = threading.Event()
samples = []
failures = []


def sample():
    while not stop.is_set():
        free, total = ct.c_size_t(), ct.c_size_t()
        rc = hip.hipMemGetInfo(ct.byref(free), ct.byref(total))
        if rc:
            failures.append(rc)
        else:
            samples.append((total.value - free.value, total.value))
        stop.wait(0.02)


thread = threading.Thread(target=sample)
thread.start()
completed = False
try:
    sys.argv = arguments
    runpy.run_path(arguments[0], run_name="__main__")
    completed = True
finally:
    stop.set()
    thread.join()
    assert samples and not failures, (len(samples), failures)
    report = {"completed": completed, "library": library,
              "source": "hipMemGetInfo on the benchmark process's default GPU",
              "samples": len(samples), "interval_seconds": 0.02,
              "initial_used_bytes": samples[0][0],
              "peak_device_used_bytes": max(s[0] for s in samples),
              "total_device_bytes": samples[0][1],
              "max_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "official_judge": False}
    report_path.write_text(json.dumps(report, indent=2))
    print("RESOURCE_MONITOR_COMPLETE", json.dumps(report), flush=True)
