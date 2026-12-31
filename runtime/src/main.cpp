// vc3 — runs the recompiled Virtua Cop 3 executable.
//
//   vc3 [path/to/vc3.xbe] [--headless] [--launcher | --no-launcher] [--no-settings]
//   vc3 --install <vcop3.zip> <gdx-0003b.chd>      (import the game files)
//   vc3 --prepare --pic=<vcop3.zip> --chd=<gdx-0003b.chd>   (the same, as RecompLauncher's setup step)
//
// The launcher (settings window) shows first unless the settings say to skip it or
// --no-launcher is given; --launcher shows it regardless. --no-settings ignores the
// settings file (environment variables and built-in defaults only: tests use it).
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>  // (Windows: the WinMain entry point)
#include <fcntl.h>
#ifndef _WIN32
#include <unistd.h>
#else
#include <io.h>  // (_dup: the setup step's stdout)
#endif

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "det.h"
#include "profiler.h"
#include "audio/apu.h"
#include "gpu/gl_backend.h"
#include "gpu/nv2a.h"
#include "io/baseboard.h"
#include "io/input.h"
#include "io/jvs.h"
#include "gpu/frame_match.h"
#include "io/mediaboard.h"
#include "io/ohci.h"
#include "io/outputs.h"
#include "io/reaper.h"
#include "kernel/ke.h"
#include "kernel/kernel.h"
#include "kernel/ps.h"
#include "install.h"
#include "updater.h"
#include "i18n.h"
#include "pause.h"
#include "netplay.h"
#include "pause_menu.h"
#include "subtitles.h"
#include "log.h"
#include "privacy.h"
#include "launcher.h"
#include "loader.h"
#include "settings.h"
#include "mmio.h"
#include "platform.h"
#include "vc3/memory.h"
#include "vc3/recomp.h"
#include "xbe.h"

using namespace vc3;

namespace vc3::hwwatch { void init(); }

namespace {
// F9: save what's needed to look into a problem seen on screen, in work/captures/<time>/:
// every draw of the next frame (images + draws.txt, with the widescreen HUD decisions), the
// window as shown, all of guest RAM, and the settings in effect.
void capture() {
    char stamp[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", std::localtime(&t));
    const std::string dir = std::string("work/captures/") + stamp;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return;
    vc3::gpu::pgraph::glb::request_draw_trace(dir);
    vc3::gpu::request_window_shot(dir + "/window.ppm");
    if (std::FILE* f = std::fopen((dir + "/ram.bin").c_str(), "wb")) {  // all of guest RAM (textures too)
        std::fwrite(vc3::host_ptr(0), 1, vc3::mem::kRamSize, f);
        std::fclose(f);
    }
    if (std::FILE* f = std::fopen((dir + "/settings.txt").c_str(), "w")) {
        for (const auto& o : vc3::settings::options())
            std::fprintf(f, "%s = %s\n", o.key, vc3::settings::get(o.key).c_str());
        std::fprintf(f, "debug: depth test %s (F6), alpha test %s (F7), face culling %s (F8)\n",
                     vc3::gpu::pgraph::glb::debug_no_depth() ? "OFF" : "on", vc3::gpu::pgraph::glb::debug_no_alpha() ? "OFF" : "on",
                     vc3::gpu::pgraph::glb::no_cull() ? "OFF" : "on");
        std::fclose(f);
    }
    std::fprintf(stderr, "[capture] %.1f s: saved to %s\n", log::uptime(), dir.c_str());
}
}  // namespace

int main(int argc, char** argv) {
    platform::set_args(argc, argv);
    updater::cleanup();  // (what an earlier update left behind)
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep logs when the guest aborts
    platform::init_process();
    std::string xbe_path = "work/fs/vc3.xbe";
    bool headless = false, want_launcher = false, no_launcher = false, no_settings = false;
    std::string install_pic, install_chd;
    bool prepare = false;  // RecompLauncher's setup step (below)
    const auto u8 = [](const char* a) { const auto u = std::filesystem::absolute(a).u8string(); return std::string(u.begin(), u.end()); };
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--headless")) headless = true;
        else if (!std::strcmp(argv[i], "--launcher")) want_launcher = true;
        else if (!std::strcmp(argv[i], "--no-launcher")) no_launcher = true;
        else if (!std::strcmp(argv[i], "--no-settings")) no_settings = true;
        else if (!std::strcmp(argv[i], "--install") && i + 2 < argc) {
            // vc3 --install <vcop3.zip | 317-0354-com.data> <gdx-0003b.chd>: import the game files
            // (UTF-8, like the launcher's picked paths: argv is in the ANSI code page on Windows)
            install_pic = u8(argv[++i]);
            install_chd = u8(argv[++i]);
        }
        // vc3 --prepare [--pic=<vcop3.zip>] [--chd=<gdx-0003b.chd>]: RecompLauncher's setup step (recomplauncher.json).
        // The same import, without a window, saying how far it is on stdout; an installed game is left as it is
        // (every new release runs the step again, and RecompLauncher may not pass the files then).
        else if (!std::strcmp(argv[i], "--prepare")) prepare = true;
        else if (!std::strncmp(argv[i], "--pic=", 6)) install_pic = u8(argv[i] + 6);
        else if (!std::strncmp(argv[i], "--chd=", 6)) install_chd = u8(argv[i] + 6);
        else xbe_path = std::filesystem::absolute(argv[i]).string();  // before any chdir below
    }
    // Game data and state live under work/ in a data folder: the current directory or the
    // project root above the executable if either has the game or is a source checkout, otherwise
    // the per-user data folder (installed builds: ~/.local/share/vcop3-recomp/vcop3-recomp/).
    if (!no_settings) settings::load();
    i18n::set_language(settings::get("menu_language"));  // (the pause menu's texts)
    pause_menu::set_saving(!no_settings);  // (the pause menu saves its changes to settings.ini)
    if (const auto rl = platform::launcher_data_dir(); !rl.empty()) {
        std::error_code ec;  // RecompLauncher's data folder (as a path: its name may have any letters)
        std::filesystem::create_directories(rl, ec);
        std::filesystem::current_path(rl, ec);
        if (ec) std::fprintf(stderr, "[main] can't use RecompLauncher's data folder: %s\n", ec.message().c_str());
    } else if (!no_settings && !settings::get("install_dir").empty()) {
        install::use_location(settings::get("install_dir"));  // the player's chosen folder
    } else if (!std::filesystem::exists("work/fs")) {
        std::error_code ec;
        bool found = false;
        auto dir = platform::exe_path().parent_path();
        for (; !ec && !dir.empty() && dir != dir.root_path(); dir = dir.parent_path())
            // (a source checkout counts before the game is installed: --install fills its work/)
            if (std::filesystem::exists(dir / "work" / "fs") || std::filesystem::exists(dir / "config" / "vc3_entries.txt")) {
                std::filesystem::current_path(dir, ec);
                std::printf("[main] using a project directory\n");
                found = true;
                break;
            }
        if (!found) install::use_location(install::default_location());
    }
    if (no_settings || settings::get("install_dir").empty()) install::set_default_location(std::filesystem::current_path().string());
    // The setup step's progress goes to stdout as it was given (the log takes stdout over below).
    std::FILE* prepare_out = nullptr;
    if (prepare) {
#ifdef _WIN32
        const int fd = _fileno(stdout) >= 0 ? _dup(_fileno(stdout)) : -1;
        prepare_out = fd >= 0 ? _fdopen(fd, "w") : nullptr;
#else
        const int fd = dup(STDOUT_FILENO);
        prepare_out = fd >= 0 ? fdopen(fd, "w") : nullptr;
#endif
    }
    // The log: in the data folder, with everything else (a player's own install folder is portable).
    if (!getenv("VC3_NO_LOG")) log::start(std::filesystem::current_path().string());
    if (prepare) {
        install::set_progress_out(prepare_out ? prepare_out : stdout);
        std::FILE* out = prepare_out ? prepare_out : stdout;
        // A settings.ini with every value (this system's defaults included: the renderer differs between Windows
        // and Linux), so RecompLauncher's settings page shows what the game will really use.
        const auto write_settings = [&] {
            if (no_settings) return;
            const std::string f = settings::file_path();
            std::error_code ec;
            if (!std::filesystem::exists(std::filesystem::path(std::u8string(f.begin(), f.end())), ec)) settings::save();
        };
        if (install::installed()) {
            write_settings();
            std::fprintf(out, "progress 1 Already built\n");
            std::fflush(out);
            log::end("already installed");
            return 0;
        }
        if (install_pic.empty() || install_chd.empty()) {
            std::fprintf(out, "The game isn't installed yet: pick your vcop3.zip and gdx-0003b.chd.\n");
            std::fflush(out);
            log::end("game files not given");
            return 1;
        }
        const bool ok = install::run({install_pic, install_chd});
        if (ok) write_settings();
        log::end(ok ? "game files installed" : "install failed");
        return ok ? 0 : 1;
    }
    if (!install_pic.empty()) return install::run({install_pic, install_chd}) ? 0 : 1;

    if (vc3_func_table_size == 0) {
        std::fprintf(stderr,
                     "No recompiled code is linked in. Run the recompiler first:\n"
                     "  build/recompiler/vc3recomp work/fs/vc3.xbe generated\n"
                     "then re-run cmake and rebuild.\n");
        return 1;
    }

    std::string err;
    if (!mem::init(err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    hwwatch::init();  // VC3_HW_WATCH (dev): before any guest thread exists
    kernel::init();
    mmio::install();
    io::ohci::init();
    io::baseboard::init();
    io::mediaboard::init();
    // SDL would turn SIGINT/SIGTERM into a quit event, which nobody polls in headless
    // mode; let them end the process directly (shutdown is an exit anyway).
    SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
    // Mouse sensitivity (relative mouse mode, other than 100%): movement at the system's pointer speed and acceleration,
    // so 100% is the cursor's own feel and 200% twice it -- not the mouse's raw counts.
    SDL_SetHint(SDL_HINT_MOUSE_RELATIVE_SYSTEM_SCALE, "1");
    profiler::init();
#ifndef _WIN32
    // The GL renderer shares an EGL context with the window: before SDL's video starts.
    // (Windows: WGL contexts through SDL, see gpu::init.)
    SDL_SetHint(SDL_HINT_VIDEO_FORCE_EGL, "1");
#endif
    // Settings, and the launcher to change them (before anything reads the options).
    if (!no_settings) {
        // (Under RecompLauncher, Play goes straight into the game once it is installed: RecompLauncher has the settings.)
        const bool show = !headless && !no_launcher &&
                          (want_launcher || (settings::get("skip_launcher") != "1" && !platform::recomplauncher()) ||
                           !install::installed());
        if (show) {
            if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
                std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
                return 1;
            }
            if (!launcher::run()) {
                log::end("launcher closed");
                SDL_Quit();
                return 0;
            }
            // The launcher may have installed into, or picked, another folder: play from there.
            if (!settings::get("install_dir").empty()) install::use_location(settings::get("install_dir"));
        }
        settings::apply();
        netplay::force_game_settings();  // (a netplay game: the lobby's settings, the same on both PCs)
        // Launcher skipped: still look for an update (the window title tells about one).
        if (!headless && settings::get("check_updates") != "0") updater::start_check();
    }
    if (!install::installed()) {
        std::string why;
        install::installed(&why);
        std::fprintf(stderr, "%s. Start without --no-launcher to import them, or:\n"
                             "  vc3 --install <vcop3.zip> <gdx-0003b.chd>\n", why.c_str());
        return 1;
    }
    subtitles::load();  // (the game-text language's translation file, if there is one)
    subtitles::self_test();
    auto xbe = Xbe::load(xbe_path, err);
    if (!xbe) { std::fprintf(stderr, "error: %s: %s\n", privacy::short_path(xbe_path).c_str(), err.c_str()); return 1; }
    if (xbe->entry != vc3_entry_point) {
        std::fprintf(stderr, "error: %s entry %08x does not match the recompiled code (%08x)\n",
                     xbe_path.c_str(), xbe->entry, vc3_entry_point);
        return 1;
    }
    gpu::pgraph::glb::configure();
    // The window (and its GL context, which the renderer shares) comes first, so the
    // GPU thread can share with it when the guest starts drawing.
    SDL_Window* win = nullptr;
    if (!headless) {
        if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
            std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
            return 1;
        }
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 5);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
        SDL_GL_SetAttribute(SDL_GL_ALPHA_SIZE, 0);  // an alpha channel would make the window translucent
        SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 0);
        const bool vulkan = gpu::wants_vulkan_window();
        int ww = 640, wh = 480;  // VC3_WINDOW_SIZE=WxH, or auto
        if (const char* ws = std::getenv("VC3_WINDOW_SIZE"); ws && std::strchr(ws, 'x')) {
            ww = std::max(320, std::atoi(ws));
            wh = std::max(240, std::atoi(std::strchr(ws, 'x') + 1));
            // Larger than the screen's free area (a 1920x1080 window on a 1080p screen with a taskbar,
            // or any of the larger sizes on a small arcade monitor): scaled down to fit, same shape.
            SDL_Rect r{};
            if (SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &r) && r.w > 0 && r.h > 0) {
                const double k = std::min({1.0, r.w * 0.95 / ww, (r.h - 40.0) / wh});  // (40: the title bar)
                if (k < 1.0) {
                    ww = std::max(320, int(ww * k) & ~1);
                    wh = std::max(240, int(wh * k) & ~1);
                    std::fprintf(stderr, "[main] window %dx%d (the chosen size scaled down to fit the screen)\n", ww, wh);
                }
            }
        } else if (ws && !std::strcmp(ws, "auto")) {
            // The picture's shape (the aspect ratio setting), about 80% of the screen's height.
            const double aspect = (4.0 / 3.0) / gpu::pgraph::glb::widescreen_factor();
            SDL_Rect r{};
            if (SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &r) && r.w > 0 && r.h > 0) {
                double h = r.h * 0.8, w = h * aspect;
                if (w > r.w * 0.9) {
                    w = r.w * 0.9;
                    h = w / aspect;
                }
                ww = std::max(320, int(w) & ~1);
                wh = std::max(240, int(h) & ~1);
            }
            std::fprintf(stderr, "[main] window %dx%d\n", ww, wh);
        }
        win = SDL_CreateWindow("Virtua Cop 3 (recomp)", ww, wh,
                               SDL_WINDOW_RESIZABLE | (vulkan ? SDL_WINDOW_VULKAN : SDL_WINDOW_OPENGL));
        if (vulkan && (!win || !gpu::init(win))) {
            // No usable Vulkan: a Vulkan window can't host GL, so start over with OpenGL
            // (the renderer reads VC3_RENDERER too).
            std::fprintf(stderr, "[main] Vulkan unavailable (%s), using OpenGL\n", SDL_GetError());
            if (win) SDL_DestroyWindow(win);
            platform::set_env("VC3_RENDERER", "opengl");
            win = SDL_CreateWindow("Virtua Cop 3 (recomp)", ww, wh, SDL_WINDOW_RESIZABLE | SDL_WINDOW_OPENGL);
            if (win && !gpu::init(win)) win = nullptr;
        } else if (win && !vulkan && !gpu::init(win)) {
            win = nullptr;
        }
        if (!win) {
            std::fprintf(stderr, "window/graphics: %s\n", SDL_GetError());
            return 1;
        }
    }
    if (!headless) {
        io::input::apply_api_hints();
        io::input::init();
    }
    det::init();  // (VC3_DETERMINISTIC=1: netplay, or a test)
    if (det::g_on) io::ohci::start_det();
    netplay::sync_begin();  // (a netplay game: lockstep controls)
    audio::apu::init(!headless);
    gpu::init_hardware();
    log::header();
    if (!load_xbe(*xbe, err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }

    io::outputs::start();
    io::reaper::start();
    std::printf("[main] starting guest at %08x\n", xbe->entry);
    kernel::ke::start_worker();
    kernel::ps::start_boot_thread(xbe->entry, xbe->stack_size);
    if (headless) {
        kernel::ps::wait_all_threads();
        std::printf("[main] all guest threads exited\n");
        log::end("closed (headless)");
        return 0;
    }


    if (const char* fs = std::getenv("VC3_FULLSCREEN"); fs && std::strcmp(fs, "0")) gpu::toggle_fullscreen();
    SDL_HideCursor();  // no system cursor over the game (the crosshair shows the aim)
    bool running = true, test_to_launcher = false;
    // VC3_QUIT_AFTER=S (testing): quit the normal way (as closing the window does) after S seconds.
    const double quit_after = std::getenv("VC3_QUIT_AFTER") ? std::atof(std::getenv("VC3_QUIT_AFTER")) : 0;
    const Uint64 started = SDL_GetTicks();
    while (running) {
        // VC3_TEST_TO_LAUNCHER=S (testing): at S seconds, as the pause menu's Exit to launcher.
        if (static const double tl = std::getenv("VC3_TEST_TO_LAUNCHER") ? std::atof(std::getenv("VC3_TEST_TO_LAUNCHER")) : 0;
            tl > 0 && running && double(SDL_GetTicks() - started) >= tl * 1000)
            running = false, test_to_launcher = true, std::fprintf(stderr, "[main] quitting: VC3_TEST_TO_LAUNCHER\n");
        if (quit_after > 0 && running && double(SDL_GetTicks() - started) >= quit_after * 1000)
            running = false, std::fprintf(stderr, "[main] quitting: VC3_QUIT_AFTER\n"), gpu::match::report();
        if (running && io::script_quit()) running = false, std::fprintf(stderr, "[main] quitting: input script\n");
        // VC3_TEST_F11_AT=S1,S2,... (testing): toggle fullscreen at those seconds, as F11 would.
        if (static const char* f11 = std::getenv("VC3_TEST_F11_AT"); f11) {
            static const char* next = f11;
            if (*next && double(SDL_GetTicks() - started) >= std::atof(next) * 1000) {
                gpu::toggle_fullscreen();
                const char* comma = std::strchr(next, ',');
                next = comma ? comma + 1 : next + std::strlen(next);
            }
        }
        // VC3_TEST_KEYS=S:Key,S:Key:D,... (testing): press and release a key at those seconds (SDL key
        // names); with :D, hold it for D seconds.
        if (static const char* tk = std::getenv("VC3_TEST_KEYS"); tk) {
            static std::string rest = tk;
            static std::vector<std::pair<double, SDL_Keycode>> releases;
            const double t = double(SDL_GetTicks() - started) / 1000.0;
            auto push = [](SDL_Keycode key, bool down) {
                SDL_Event k{};
                k.type = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
                k.key.key = key;
                k.key.scancode = SDL_GetScancodeFromKey(key, nullptr);  // (bindings match the key's place)
                k.key.down = down;
                SDL_PushEvent(&k);
            };
            while (!rest.empty() && t >= std::atof(rest.c_str())) {
                const size_t comma = rest.find(',');
                const std::string item = rest.substr(0, comma);
                rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
                const size_t c1 = item.find(':'), c2 = item.find(':', c1 + 1);
                const std::string name = item.substr(c1 + 1, c2 == std::string::npos ? std::string::npos : c2 - c1 - 1);
                const SDL_Keycode key = SDL_GetKeyFromName(name.c_str());
                push(key, true);
                if (c2 == std::string::npos) push(key, false);
                else releases.push_back({t + std::atof(item.c_str() + c2 + 1), key});
            }
            for (size_t i = 0; i < releases.size();)
                if (t >= releases[i].first) push(releases[i].second, false), releases.erase(releases.begin() + long(i));
                else ++i;
        }
        // VC3_TEST_PAUSE=S:D (testing): pause at S seconds for D seconds.
        if (static const char* tp = std::getenv("VC3_TEST_PAUSE"); tp && std::strchr(tp, ':')) {
            static int state = 0;
            const double t = double(SDL_GetTicks() - started) / 1000.0, at = std::atof(tp), d = std::atof(std::strchr(tp, ':') + 1);
            static const bool options = std::getenv("VC3_TEST_PAUSE_PAGE") != nullptr;  // (options, or a category: pause_menu)
            if (state == 0 && t >= at) state = 1, pause_menu::test_open(true, options);
            // VC3_TEST_PAUSE_SHOT=file.ppm: the window as shown (the menu over the game), a second before it closes.
            static bool shot = false;
            if (state == 1 && !shot && t >= at + d - 1)
                if (const char* f = std::getenv("VC3_TEST_PAUSE_SHOT")) shot = true, gpu::request_window_shot(f);
            if (state == 1 && t >= at + d) state = 2, pause_menu::test_open(false);
        }
        // VC3_CAPTURE_AFTER=S (testing): an F9 capture after S seconds.
        static const double capture_after = std::getenv("VC3_CAPTURE_AFTER") ? std::atof(std::getenv("VC3_CAPTURE_AFTER")) : 0;
        static bool captured = false;
        if (capture_after > 0 && !captured && double(SDL_GetTicks() - started) >= capture_after * 1000) {
            captured = true;
            capture();
        }
        SDL_Event e;
        // VC3_TEST_MOUSE_SWEEP=S (testing): from S seconds, 120 frames of mouse motion 3 window pixels to the right each.
        if (static const char* ms = std::getenv("VC3_TEST_MOUSE_SWEEP"); ms) {
            static int sent = 0;
            if (sent < 120 && double(SDL_GetTicks() - started) >= std::atof(ms) * 1000) {
                SDL_Event m{};
                m.type = SDL_EVENT_MOUSE_MOTION;
                m.motion.windowID = SDL_GetWindowID(win);
                m.motion.x = 300.0f + 3.0f * float(sent);
                m.motion.y = 200.0f;
                m.motion.xrel = 3.0f;
                m.motion.yrel = 0.0f;
                SDL_PushEvent(&m);
                ++sent;
            }
        }
        // Controllers are read here, not inside SDL's event pump: on a Steam Deck under Windows reading its own
        // controller (HID) took ~8 ms now and then, and a read just before a game frame was due held that frame's
        // present back (judder). Read only in the first 8 ms after each tick -- 3-4 reads a frame, so the newest
        // state is always a few ms old -- or after 20 ms without one (paused, loading). VC3_PAD_PUMP=1: inside the
        // event pump as before.
        // (Windows only: on Linux SDL's own reads were fine, and with a controller attached the new timing played
        // badly at 60 Hz.)
        static const bool own_pad_reads = [] {
            const char* e = std::getenv("VC3_PAD_PUMP");
#ifdef _WIN32
            const bool own = !(e && !std::strcmp(e, "1"));
#else
            const bool own = e && !std::strcmp(e, "0");
#endif
            if (own) SDL_SetHint(SDL_HINT_AUTO_UPDATE_JOYSTICKS, "0");
            return own;
        }();
        static auto last_pad_read = std::chrono::steady_clock::now();
        // VC3_TRACE_LOOP=1 (testing): a step of this loop that took over 2 ms (it delays the next present).
        static const bool trace_loop = std::getenv("VC3_TRACE_LOOP") != nullptr;
        auto t_mark = std::chrono::steady_clock::now();
        auto lap = [&](const char* what) {
            if (!trace_loop) return;
            const auto t = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t - t_mark).count();
            t_mark = t;
            static int logged = 0;
            if (ms > 2.0 && logged < 400) {
                ++logged;
                std::fprintf(stderr, "[loop] %.1f s: %s took %.1f ms\n", vc3::log::uptime(), what, ms);
            }
        };
        if (own_pad_reads) {
            const auto now_pad = std::chrono::steady_clock::now();
            if (gpu::ms_since_tick() < 8.0 || now_pad - last_pad_read > std::chrono::milliseconds(20)) {
                SDL_UpdateJoysticks();
                last_pad_read = now_pad;
                lap("controllers");
            }
        }
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_EVENT_QUIT) running = false, std::fprintf(stderr, "[main] quitting: window closed\n");
            if (io::input::is_exit_event(e)) {  // the Exit binding: quit at once (also from the pause menu)
                running = false;
                std::fprintf(stderr, "[main] quitting: Exit key\n");
                continue;
            }
            if (pause_menu::handle_event(win, e)) continue;  // the pause menu (opening it; its input)
            // F11 or Alt+Enter: toggle fullscreen (desktop resolution; picture scaled to fit).
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat &&
                (e.key.key == SDLK_F11 || (e.key.key == SDLK_RETURN && (e.key.mod & SDL_KMOD_ALT))))
                gpu::toggle_fullscreen();
            // F6-F9: developer keys, only with VC3_DEV_KEYS=1 (players pressed F7 by accident: fences, windows and
            // truck tarpaulins turned solid -- and F9 writes a 128 MB capture each time).
            static const bool dev_keys = std::getenv("VC3_DEV_KEYS") && *std::getenv("VC3_DEV_KEYS") == '1';
            if (!dev_keys) {}
            else if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.key == SDLK_F9) capture();
            // F6 (developer): depth test off / on, for telling a surface hidden by a wrong depth.
            if (dev_keys && e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.key == SDLK_F6) {
                const bool off = gpu::pgraph::glb::toggle_no_depth_test();
                std::fprintf(stderr, "[debug] depth test %s (F6)\n", off ? "OFF" : "on");
                SDL_SetWindowTitle(win, off ? "Virtua Cop 3 (recomp) - depth test OFF (F6)" : "Virtua Cop 3 (recomp)");
            }
            // F7 (developer): alpha test off / on, for telling a surface discarded by its alpha.
            if (dev_keys && e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.key == SDLK_F7) {
                const bool off = gpu::pgraph::glb::toggle_no_alpha_test();
                std::fprintf(stderr, "[debug] alpha test %s (F7)\n", off ? "OFF" : "on");
                SDL_SetWindowTitle(win, off ? "Virtua Cop 3 (recomp) - alpha test OFF (F7)" : "Virtua Cop 3 (recomp)");
            }
            // F8 (developer): face culling off / on, for telling a wrongly culled surface.
            if (dev_keys && e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.key == SDLK_F8) {
                const bool off = gpu::pgraph::glb::toggle_no_cull();
                std::fprintf(stderr, "[debug] face culling %s (F8)\n", off ? "OFF" : "on");
                SDL_SetWindowTitle(win, off ? "Virtua Cop 3 (recomp) - face culling OFF (F8)" : "Virtua Cop 3 (recomp)");
            }
            gpu::to_screen_coords(e);
            io::input::handle_event(e);
        }
        lap("window events");
        io::input::update_mouse_mode();
        io::input::update_triggers(pause::active());  // (DualSense: free triggers in the pause menu)
        if (!pause::active()) io::input::update();  // (paused: the game gets no input)
        lap("input update");
        pause_menu::netplay_tick();
        pause_menu::frame(win);
        subtitles::frame(win);
        lap("pause menu");
        if (pause_menu::exit_requested()) running = false, std::fprintf(stderr, "[main] quitting: Exit to desktop\n");  // "Exit to desktop"
        if (pause_menu::launcher_requested() && running)
            running = false, std::fprintf(stderr, "[main] quitting: Exit to launcher\n");
        // Startup shader compilation (new machine or driver): show progress in the title.
        {
            static bool shown = false;
            int done = 0, total = 0;
            gpu::pgraph::glb::shader_warmup_progress(done, total);
            static int last = -1;
            if (total > 0 && done < total && done != last) {
                last = done;
                shown = true;
                const std::string t = "Virtua Cop 3 (recomp) - compiling shaders " + std::to_string(done) + "/" + std::to_string(total);
                SDL_SetWindowTitle(win, t.c_str());
            } else if (shown && (total == 0 || done >= total)) {
                shown = false;
                SDL_SetWindowTitle(win, "Virtua Cop 3 (recomp)");
            }
            // A newer version was found (launcher skipped): say so in the title, once.
            static bool update_noted = false;
            if (!update_noted && !shown && updater::state() == updater::State::kAvailable) {
                update_noted = true;
                const std::string t = "Virtua Cop 3 (recomp) - version " + updater::latest_version() +
                                      " is available: start with the launcher to update";
                SDL_SetWindowTitle(win, t.c_str());
            }
        }
        // Netplay: the session's state in the title; the session over (the other player left): say why, then
        // back to the launcher.
        if (netplay::sync_active()) {
            static Uint64 last_title = 0;
            if (SDL_GetTicks() - last_title > 1000) {
                last_title = SDL_GetTicks();
                SDL_SetWindowTitle(win, ("Virtua Cop 3 (recomp) - " + netplay::title_note()).c_str());
            }
            if (const std::string why = netplay::sync_end_message(); !why.empty() && running) {
                running = false;  // (back to the lobby below)
                std::fprintf(stderr, "[main] netplay session over: %s\n", why.c_str());
            }
        }
        lap("title / updater");
        // A present blocks for the display refresh (vsync); with no new frame, poll again shortly.
        const bool presented = gpu::present();
        lap("present");
        if (!presented) {
            // Until the next tick (a new picture), at most 2 ms: woken the moment it ticks. (A 1 ms sleep overslept
            // on Windows, up to 8 ms, and the picture went out that much later.)
            gpu::wait_tick(2);
            lap("wait for the tick");
            // The new picture goes out at once -- before the controllers and events of the next pass (a controller
            // read there took ~8 ms now and then on a Steam Deck, and the picture waited for it).
            if (gpu::present()) lap("present");
        }
    }
    // Exit without tearing the renderer down: guest threads (the GPU thread included) are
    // detached and keep running until the process ends, so destroying the Vulkan device or
    // the GL context under them can crash. Only the audio thread is stopped (it polls the
    // SDL audio stream), and fullscreen is left so a changed display mode is restored.
    netplay::freeze_game();  // (netplay: the game stops first -- it must not run on with the sound gone)
    audio::apu::shutdown();
    io::input::update_triggers(true);  // (a DualSense's triggers back to normal)
    SDL_SetWindowFullscreen(win, false);
    SDL_SyncWindow(win);
    io::outputs::stop();
    io::reaper::stop();
    if (netplay::in_game()) {
        // Netplay: back to the lobby -- this player chose it (the other one is told and follows), the other one
        // did, or the other player left (the Netplay page says so). Closing the window ends it for both.
        const std::string why = netplay::sync_end_message();
        if (!why.empty()) {
            log::end("netplay session over");
            netplay::back_to_lobby(false, netplay::sync_back_to_lobby_due() ? "" : why);
        }
        if (pause_menu::launcher_requested() || test_to_launcher) {
            log::end("closed for the netplay lobby");
            netplay::back_to_lobby(true);
        }
        log::end("closed normally (netplay)");
        netplay::disconnect();
        std::_Exit(0);
    }
    if (pause_menu::launcher_requested() || test_to_launcher) {  // start again with the launcher (settings as saved)
        log::end("closed for the launcher");
        settings::unexport();
        platform::relaunch(false, true);
        std::fprintf(stderr, "[main] couldn't start the launcher\n");
        std::_Exit(0);
    }
    log::end("closed normally");
    std::_Exit(0);
}
