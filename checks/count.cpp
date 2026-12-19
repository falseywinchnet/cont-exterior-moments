#include <cstdint>
#if defined(__APPLE__)
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

// Monotone process instruction count on supported hosts, zero elsewhere.
// This function is never called by the simulation.
extern "C" std::uint64_t process_instructions() {
#if defined(__APPLE__)
    rusage_info_v4 sample{};
    const int code = proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&sample));
    if (code == 0)
        return sample.ri_instructions;
#endif
    return 0;
}
