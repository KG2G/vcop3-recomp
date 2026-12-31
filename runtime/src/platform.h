// Small platform differences (Linux / Windows) shared by several files.
#pragma once
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

namespace vc3::platform {

// The running program's own file (Linux: /proc/self/exe; Windows: GetModuleFileName).
std::filesystem::path exe_path();
// The folder the player sees the program in (Linux AppImage: the .AppImage file's folder, not
// its temporary mount).
std::filesystem::path program_dir();
// The default data folder, computed without creating it (SDL_GetPrefPath creates it, which would
// leave an empty folder behind for installs that live elsewhere): Windows
// %APPDATA%\vcop3-recomp\vcop3-recomp, Linux $XDG_DATA_HOME (~/.local/share)/vcop3-recomp/vcop3-recomp.
// (Under RecompLauncher: its data folder, see launcher_data_dir.)
std::filesystem::path user_data_dir();
// RecompLauncher (recomplauncher.json in the release): it sets RECOMPLAUNCHER=1 for every program it starts,
// and RECOMPLAUNCHER_DATA to the game's data folder there ({install}/recompdata), where everything this program
// writes belongs then -- settings.ini, work/ (the installed game, saves, caches) and vc3.log. It installs and
// updates the program itself. Started any other way, neither is set and nothing changes.
bool recomplauncher();
std::filesystem::path launcher_data_dir();  // empty if not set
#ifdef _WIN32
// Set an open file's size without writing the new part: marked sparse first (unwritten
// parts take no space and read as zeros, like Linux), then the end moved.
bool set_file_size(int fd, long long size);
#endif
// Process setup: on Windows, 1 ms timer precision (the default rounds every short sleep
// and timed wait up to ~15.6 ms: laggy input and stutter). Nothing elsewhere.
void init_process();
// Precise sleeps. Windows rounds ordinary sleeps up to whole milliseconds and overshoots
// (Sleep(1) is often 2 ms), which adds up across the many short waits in a game frame;
// here they use a high-resolution waitable timer instead. Linux: std::this_thread.
// VC3_COARSE_SLEEP=1 (testing, Linux): sleep the way Windows' default timer does.
void sleep_until(std::chrono::steady_clock::time_point t);
void sleep_for(std::chrono::nanoseconds d);
bool coarse_sleep();  // the testing switch above
#ifdef _WIN32
// Auto-reset Win32 events for fast thread wake-ups (scheduler, kernel waits), without
// pulling windows.h into files whose names clash with it. wait_event: ms ~0u = forever.
void* make_event();
void set_event(void* e);
void wait_event(void* e, unsigned ms);
#endif
// The program's command line (main), and a restart of the program with it -- the launcher skipped,
// VC3_TEST_MODE set or cleared -- the way the cabinet reboots into or out of its test menu.
// Returns only if the restart failed.
void set_args(int argc, char** argv);
std::vector<std::string> args();
void relaunch(bool test_mode, bool launcher = false);  // launcher: show it first (else straight into the game)
// The calling thread's scheduling priority: kTimeCritical for the small threads whose timing the
// game depends on (its vblank timer, the USB controller's 1 ms frames), kBackground for helpers
// that may wait (shader compile workers). Windows only; elsewhere the defaults stay (raising needs
// privileges on Linux, and the Steam Deck's timing is proven as is).
enum class Priority { kTimeCritical, kBackground };
void set_thread_priority(Priority p);
#ifdef _WIN32
// The desktop compositor's (DWM) timing, read without waiting: the time of its latest refresh
// (steady clock, ns), its refresh period (ns) and refresh count. False if there is no compositor.
bool dwm_timing(long long& vblank_ns, long long& period_ns, unsigned long long& count);
// The compositor's frame counters (whole desktop; fields Windows doesn't fill stay 0), for diagnostics.
struct DwmCounters {
    long long vblank_ns = 0;
    unsigned long long refresh = 0, composed = 0, late = 0, dropped = 0, missed = 0, displayed = 0;
};
bool dwm_counters(DwmCounters& c);
// The real vblanks of the display a window is on, from the graphics kernel (D3DKMTWaitForVerticalBlankEvent on
// a thread of its own): independent of the desktop compositor, whose clock stops when a window goes to the display
// directly. kmt_vblank_start: false if unavailable. kmt_vblank_latest: the latest vblank (steady clock, ns) and a
// running count; false once the thread has given up.
bool kmt_vblank_start(void* hwnd);
bool kmt_vblank_latest(long long& vblank_ns, unsigned long long& count);
// The primary display's mode as Windows reports it: "1280x720 @ 60 Hz, rotated 90 degrees" (empty: unknown).
std::string display_mode_text();
#endif
// setenv(name, value, overwrite=1) / unsetenv (Windows: _putenv_s).
void set_env(const char* name, const char* value);
void unset_env(const char* name);

// The process's memory in use (resident set / working set), MB; 0 if unknown (for the log).
double memory_mb();

}  // namespace vc3::platform
