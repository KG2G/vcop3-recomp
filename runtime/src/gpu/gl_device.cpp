// OpenGL 4.5 implementation of the device layer (device.h), on an EGL context of the GPU
// thread (shared with the window's when it can be, so frames are displayed straight from
// GPU memory).
#include "gpu/device.h"
#include "gpu/gl_device.h"
#include "gpu/pipe_recipe.h"
#include "gpu/timed_device.h"
#include "pause.h"

#ifdef _WIN32
#include <SDL3/SDL.h>  // WGL contexts through SDL
#else
#include <epoxy/egl.h>
#endif
#include <epoxy/gl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace {
// A mapped GPU buffer's bytes into ordinary memory, read in order with SSE4.1 streaming loads where the CPU has them
// (fast from the uncached / write-combined memory some drivers map buffers into; plain loads crawl there).
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("sse4.1"))) void copy_stream_sse41(void* dst, const void* src, size_t n) {
    auto* s = static_cast<__m128i*>(const_cast<void*>(src));
    auto* d = static_cast<__m128i*>(dst);
    size_t i = 0;
    for (; i + 4 <= n / 16; i += 4) {
        const __m128i a = _mm_stream_load_si128(s + i), b = _mm_stream_load_si128(s + i + 1), c = _mm_stream_load_si128(s + i + 2),
                      e = _mm_stream_load_si128(s + i + 3);
        _mm_storeu_si128(d + i, a);
        _mm_storeu_si128(d + i + 1, b);
        _mm_storeu_si128(d + i + 2, c);
        _mm_storeu_si128(d + i + 3, e);
    }
    std::memcpy(static_cast<char*>(dst) + i * 16, static_cast<const char*>(src) + i * 16, n - i * 16);
}
#endif
void copy_from_mapped(void* dst, const void* src, size_t n) {
#if defined(__x86_64__) || defined(__i386__)
    static const bool sse41 = __builtin_cpu_supports("sse4.1");
    if (sse41 && (reinterpret_cast<uintptr_t>(src) & 15) == 0) return copy_stream_sse41(dst, src, n);
#endif
    std::memcpy(dst, src, n);
}
}  // namespace

namespace vc3::gpu::dev::gl {
namespace {
struct BgraCheck { bool up = false, read = false; };
const BgraCheck& bgra_check() {
    static BgraCheck r;
    static std::once_flag once;
    std::call_once(once, [] {
        // Four pixels with distinct channels. RGBA transfers are the reference (every driver gets those right);
        // a BGRA upload read back as RGBA, and an RGBA upload read back as BGRA, must give the same pixels.
        const uint8_t rgba[16] = {0x31, 0x22, 0x13, 0x44, 0x35, 0x26, 0x17, 0x48, 0x39, 0x2A, 0x1B, 0x4C, 0x3D, 0x2E, 0x1F, 0x50};
        uint8_t bgra[16];
        for (int i = 0; i < 16; i += 4) bgra[i] = rgba[i + 2], bgra[i + 1] = rgba[i + 1], bgra[i + 2] = rgba[i], bgra[i + 3] = rgba[i + 3];
        GLint pack = 0, unpack = 0;
        glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &pack);
        glGetIntegerv(GL_PIXEL_UNPACK_BUFFER_BINDING, &unpack);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        GLuint t = 0;
        glCreateTextures(GL_TEXTURE_2D, 1, &t);
        glTextureStorage2D(t, 1, GL_RGBA8, 4, 1);
        uint8_t out[16];
        auto put = [&](GLenum f, const uint8_t* px) { glTextureSubImage2D(t, 0, 0, 0, 4, 1, f, GL_UNSIGNED_BYTE, px); };
        auto get = [&](GLenum f) { std::memset(out, 0, 16); glGetTextureImage(t, 0, f, GL_UNSIGNED_BYTE, 16, out); };
        put(GL_RGBA, rgba);
        get(GL_RGBA);
        const bool reference = !std::memcmp(out, rgba, 16);
        put(GL_BGRA, bgra);
        get(GL_RGBA);
        const bool up_ok = !std::memcmp(out, rgba, 16), up_swapped = !std::memcmp(out, bgra, 16);
        put(GL_RGBA, rgba);
        get(GL_BGRA);
        const bool read_ok = !std::memcmp(out, bgra, 16), read_swapped = !std::memcmp(out, rgba, 16);
        glDeleteTextures(1, &t);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, GLuint(pack));
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, GLuint(unpack));
        if (reference) {
            r.up = up_swapped;
            r.read = read_swapped;
        }
        if (const char* e = std::getenv("VC3_GL_BGRA_SWAP")) {  // (testing: the conversion path on any driver)
            if (std::strstr(e, "up")) r.up = true;
            if (std::strstr(e, "read")) r.read = true;
        }
        if (!reference || (!up_ok && !up_swapped) || (!read_ok && !read_swapped))
            std::fprintf(stderr, "[gl] BGRA self-test inconclusive (reference %d, upload %d/%d, read-back %d/%d): left as is\n",
                         int(reference), int(up_ok), int(up_swapped), int(read_ok), int(read_swapped));
        else if (r.up || r.read)
            std::fprintf(stderr, "[gl] BGRA %s swap red and blue on this driver: converted on the CPU\n",
                         r.up && r.read ? "uploads and read-backs" : r.up ? "uploads" : "read-backs");
        else
            std::fprintf(stderr, "[gl] BGRA self-test: fine\n");
    });
    return r;
}
thread_local std::vector<uint8_t> t_conv;
}  // namespace

void swap_rb(void* px, size_t bytes) {
    auto* p = static_cast<uint8_t*>(px);
    for (size_t i = 0; i + 4 <= bytes; i += 4) std::swap(p[i], p[i + 2]);
}
bool bgra_read_swapped() { return bgra_check().read; }

void tex_sub_image_bgra(unsigned tex, int level, int x, int y, int z, int w, int h, int depth, const void* px) {
    GLenum f = GL_BGRA;
    if (bgra_check().up && px) {
        const size_t n = size_t(w) * size_t(h) * size_t(std::max(depth, 1)) * 4;
        t_conv.assign(static_cast<const uint8_t*>(px), static_cast<const uint8_t*>(px) + n);
        swap_rb(t_conv.data(), n);
        px = t_conv.data();
        f = GL_RGBA;
    }
    if (depth > 0) glTextureSubImage3D(tex, level, x, y, z, w, h, depth, f, GL_UNSIGNED_BYTE, px);
    else glTextureSubImage2D(tex, level, x, y, w, h, f, GL_UNSIGNED_BYTE, px);
}

void get_tex_image_bgra(unsigned tex, int bytes, void* dst) {
    const bool sw = bgra_check().read;
    glGetTextureImage(tex, 0, sw ? GL_RGBA : GL_BGRA, GL_UNSIGNED_BYTE, bytes, dst);
    if (sw && dst) swap_rb(dst, size_t(bytes));
}
}  // namespace vc3::gpu::dev::gl

namespace vc3::gpu::dev {

namespace {

// ================================================================ context
#ifdef _WIN32
// Windows: the window side makes the GPU thread's WGL context (shared with the window's, on a
// hidden window of its own) and hands both over through set_share; create_context makes it
// current here.
SDL_Window* g_wgl_window = nullptr;
SDL_GLContext g_wgl_ctx = nullptr;
bool g_shared = false;
#else
bool make_context(EGLDisplay dpy) {
    if (dpy == EGL_NO_DISPLAY) return false;
    EGLint major, minor;
    if (!eglInitialize(dpy, &major, &minor)) return false;
    if (!eglBindAPI(EGL_OPENGL_API)) return false;
    const EGLint cfg_attr[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
    EGLConfig cfg;
    EGLint n = 0;
    if (!eglChooseConfig(dpy, cfg_attr, &cfg, 1, &n) || n == 0) {
        const EGLint any[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
        if (!eglChooseConfig(dpy, any, &cfg, 1, &n) || n == 0) return false;
    }
    const EGLint ctx_attr[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5,
                               EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attr);
    if (ctx == EGL_NO_CONTEXT) return false;
    return eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx);
}

EGLDisplay g_share_dpy = EGL_NO_DISPLAY;
EGLConfig g_share_cfg = nullptr;
EGLContext g_share_ctx = EGL_NO_CONTEXT;
bool g_shared = false;

// A context sharing objects with the window's, current without a surface.
bool make_shared_context() {
    if (g_share_ctx == EGL_NO_CONTEXT) return false;
    if (!epoxy_has_egl_extension(g_share_dpy, "EGL_KHR_surfaceless_context")) {
        std::fprintf(stderr, "[gl] no EGL_KHR_surfaceless_context: not sharing with the window\n");
        return false;
    }
    if (!eglBindAPI(EGL_OPENGL_API)) return false;
    const EGLint ctx_attr[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5,
                               EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
    EGLContext ctx = eglCreateContext(g_share_dpy, g_share_cfg, g_share_ctx, ctx_attr);
    if (ctx == EGL_NO_CONTEXT) {
        std::fprintf(stderr, "[gl] shared context: EGL error %#x\n", unsigned(eglGetError()));
        return false;
    }
    if (!eglMakeCurrent(g_share_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) return false;
    g_shared = true;
    return true;
}
#endif  // _WIN32

// ================================================================ program cache
// Programs are found by a hash of their GLSL source. Linked programs are saved as
// driver binaries in work/shadercache/v4/<driver>/ and all of them are loaded at
// startup, so a state combination seen in any earlier run never compiles during
// play (compiles at scene changes were the main source of frame hitches).
u64 hash_bytes(const u8* p, size_t n) {
    u64 h0 = 0x9E3779B97F4A7C15ull ^ n, h1 = 0xC2B2AE3D27D4EB4Full, h2 = 0x165667B19E3779F9ull, h3 = 0x27D4EB2F165667C5ull;
    size_t i = 0;
    auto mix = [](u64 h, u64 v) { h = (h ^ v) * 0xFF51AFD7ED558CCDull; return h ^ (h >> 29); };
    for (; i + 32 <= n; i += 32) {
        u64 v[4];
        std::memcpy(v, p + i, 32);
        h0 = mix(h0, v[0]);
        h1 = mix(h1, v[1]);
        h2 = mix(h2, v[2]);
        h3 = mix(h3, v[3]);
    }
    u64 h = mix(mix(mix(h0, h1), h2), h3);
    for (; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

struct SrcKey {
    u64 a, b;
    bool operator==(const SrcKey& o) const { return a == o.a && b == o.b; }
};
struct SrcKeyHash { size_t operator()(const SrcKey& k) const { return size_t(k.a); } };
std::unordered_map<SrcKey, GLuint, SrcKeyHash> g_src_programs;
std::string g_cache_dir;  // empty: binaries unsupported or disabled (VC3_SHADER_CACHE=0)
std::unordered_set<SrcKey, SrcKeyHash> g_have_source;

SrcKey src_key(const std::string& vs, const std::string& fs) {
    std::string all = vs;
    all += '\0';
    all += fs;
    const u8* p = reinterpret_cast<const u8*>(all.data());
    u64 b = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < all.size(); i += 61) b = (b ^ p[i]) * 0x100000001B3ull;  // second, independent hash
    return {hash_bytes(p, all.size()), b ^ all.size()};
}

std::string key_name(const SrcKey& k) {
    char name[40];
    std::snprintf(name, sizeof name, "%016llx%016llx", (unsigned long long)k.a, (unsigned long long)k.b);
    return name;
}
std::string cache_path(const SrcKey& k) { return g_cache_dir + "/" + key_name(k) + ".bin"; }

GLuint compile(GLenum type, const std::string& src) {
    GLuint sh = glCreateShader(type);
    const char* s = src.c_str();
    glShaderSource(sh, 1, &s, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetShaderInfoLog(sh, sizeof log, nullptr, log);
        std::fprintf(stderr, "[gl] shader compile failed:\n%s\n%s\n", log, src.c_str());
        std::abort();
    }
    return sh;
}

GLuint load_binary(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return 0;
    GLenum format = 0;
    std::vector<u8> data;
    if (std::fread(&format, sizeof format, 1, f) == 1) {
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f) - long(sizeof format);
        std::fseek(f, long(sizeof format), SEEK_SET);
        if (size > 0) {
            data.resize(size_t(size));
            if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
        }
    }
    std::fclose(f);
    if (data.empty()) return 0;
    const GLuint prog = glCreateProgram();
    glProgramBinary(prog, format, data.data(), GLsizei(data.size()));
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {  // stale or rejected by the driver: rebuild from source
        glDeleteProgram(prog);
        std::remove(path.c_str());
        return 0;
    }
    return prog;
}

void save_binary(GLuint prog, const SrcKey& k) {
    GLint len = 0;
    glGetProgramiv(prog, GL_PROGRAM_BINARY_LENGTH, &len);
    if (len <= 0) return;
    std::vector<u8> data(static_cast<size_t>(len));
    GLenum format = 0;
    glGetProgramBinary(prog, len, nullptr, &format, data.data());
    shader_store::write_file(cache_path(k), &format, sizeof format, data.data(), data.size());
}

// Background compilation (VC3_ASYNC_SHADERS, default on where the driver compiles in
// parallel: GL_KHR/ARB_parallel_shader_compile): a program seen for the first time is
// compiled by the driver's threads while the game keeps running; a draw that needs it
// waits for it (ShaderWait, device.h).
bool g_async = false;
struct PendingProg { GLuint vs = 0, fs = 0; SrcKey k{}; };
std::unordered_map<GLuint, PendingProg> g_pending;
ShaderWait g_shader_wait;

GLuint start_shader(GLenum type, const std::string& src) {
    const GLuint sh = glCreateShader(type);
    const char* c = src.c_str();
    glShaderSource(sh, 1, &c, nullptr);
    glCompileShader(sh);
    return sh;
}

// The program can be drawn with (finishes a background compile once the driver is done).
bool program_ready(GLuint prog) {
    auto it = g_pending.find(prog);
    if (it == g_pending.end()) return true;
    GLint done = 0;
    glGetProgramiv(prog, GL_COMPLETION_STATUS_KHR, &done);
    if (!done) return false;
    const PendingProg p = it->second;
    g_pending.erase(it);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096];
        for (GLuint sh : {p.vs, p.fs}) {
            glGetShaderInfoLog(sh, sizeof log, nullptr, log);
            if (*log) std::fprintf(stderr, "[gl] shader: %s\n", log);
        }
        glGetProgramInfoLog(prog, sizeof log, nullptr, log);
        std::fprintf(stderr, "[gl] link failed: %s\n", log);
        std::abort();
    }
    glDetachShader(prog, p.vs);
    glDetachShader(prog, p.fs);
    glDeleteShader(p.vs);
    glDeleteShader(p.fs);
    if (!g_cache_dir.empty()) save_binary(prog, p.k);
    return true;
}

GLuint build_program(const std::string& vs_src, const std::string& fs_src) {
    const SrcKey k = src_key(vs_src, fs_src);
    GLuint& prog = g_src_programs[k];
    if (prog) return prog;
    shader_store::Timer timer;
    if (!g_cache_dir.empty() && (prog = load_binary(cache_path(k)))) return prog;
    if (g_async) {
        PendingProg p;
        p.vs = start_shader(GL_VERTEX_SHADER, vs_src);
        p.fs = start_shader(GL_FRAGMENT_SHADER, fs_src);
        p.k = k;
        prog = glCreateProgram();
        if (!g_cache_dir.empty()) glProgramParameteri(prog, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
        glAttachShader(prog, p.vs);
        glAttachShader(prog, p.fs);
        glLinkProgram(prog);
        g_pending[prog] = p;
        return prog;
    }
    const GLuint vs = compile(GL_VERTEX_SHADER, vs_src), fs = compile(GL_FRAGMENT_SHADER, fs_src);
    prog = glCreateProgram();
    if (!g_cache_dir.empty()) glProgramParameteri(prog, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    glDetachShader(prog, vs);
    glDetachShader(prog, fs);
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(prog, sizeof log, nullptr, log);
        std::fprintf(stderr, "[gl] link failed: %s\n", log);
        std::abort();
    }
    if (!g_cache_dir.empty()) save_binary(prog, k);
    return prog;
}

// The generated GLSL names the vertex index VERTEX_ID (gl_VertexIndex in Vulkan); stored
// sources are backend-neutral, so OpenGL defines it before compiling.
std::string gl_vertex_source(const std::string& vs_in) {
    std::string vs = vs_in;
    const size_t nl = vs.find('\n');
    vs.insert(nl == std::string::npos ? 0 : nl + 1, "#define VERTEX_ID gl_VertexID\n");
    return vs;
}

// Compile every known program source that has no binary for this driver yet.
void warm_from_sources() {
    pause::hold(true);  // the game stands still meanwhile (see pause.h)
    struct Release { ~Release() { pause::hold(false); } } release;
    // VC3_TEST_HOLD=S (testing): the hold lasts at least S seconds, as a long first-launch shader build does.
    if (const char* th = std::getenv("VC3_TEST_HOLD"); th && std::atof(th) > 0) {
        std::fprintf(stderr, "[gl] test: holding the game for %.1f s\n", std::atof(th));
        std::this_thread::sleep_for(std::chrono::milliseconds(long(std::atof(th) * 1000)));
    }
    struct Pending { SrcKey k; std::string vs, fs, stored_vs; GLuint v = 0, f = 0, prog = 0; };
    std::vector<Pending> todo;
    shader_store::for_each([&](const std::string& stored_vs, const std::string& fs) {
        std::string vs = gl_vertex_source(stored_vs);
        Pending p{src_key(vs, fs), std::move(vs), fs, stored_vs};
        if (!g_src_programs.count(p.k)) todo.push_back(std::move(p));
    });
    if (todo.empty()) return;
    std::fprintf(stderr, "[gl] compiling %zu shader programs for this driver...\n", todo.size());
    const auto t0 = std::chrono::steady_clock::now();
    shader_store::warm_total = int(todo.size());
    // Let the driver compile on several threads if it can: issue a batch, then collect it.
    if (epoxy_has_gl_extension("GL_KHR_parallel_shader_compile")) glMaxShaderCompilerThreadsKHR(0xFFFFFFFFu);
    else if (epoxy_has_gl_extension("GL_ARB_parallel_shader_compile")) glMaxShaderCompilerThreadsARB(0xFFFFFFFFu);
    constexpr size_t kBatch = 64;
    for (size_t b = 0; b < todo.size(); b += kBatch) {
        const size_t e = std::min(todo.size(), b + kBatch);
        for (size_t i = b; i < e; ++i) {
            Pending& p = todo[i];
            auto start = [](GLenum type, const std::string& src) {
                const GLuint sh = glCreateShader(type);
                const char* c = src.c_str();
                glShaderSource(sh, 1, &c, nullptr);
                glCompileShader(sh);
                return sh;
            };
            p.v = start(GL_VERTEX_SHADER, p.vs);
            p.f = start(GL_FRAGMENT_SHADER, p.fs);
            p.prog = glCreateProgram();
            glProgramParameteri(p.prog, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
            glAttachShader(p.prog, p.v);
            glAttachShader(p.prog, p.f);
            glLinkProgram(p.prog);
        }
        for (size_t i = b; i < e; ++i) {
            Pending& p = todo[i];
            GLint ok = 0;
            glGetProgramiv(p.prog, GL_LINK_STATUS, &ok);  // waits for this one
            glDetachShader(p.prog, p.v);
            glDetachShader(p.prog, p.f);
            glDeleteShader(p.v);
            glDeleteShader(p.f);
            if (ok) {
                if (!g_cache_dir.empty()) save_binary(p.prog, p.k);
                g_src_programs[p.k] = p.prog;
            } else {  // generated by an older build and no longer valid: forget it
                glDeleteProgram(p.prog);
                shader_store::forget(p.stored_vs, p.fs);
            }
            ++shader_store::warm_done;
        }
    }
    std::fprintf(stderr, "[gl] compiled %zu shader programs in %.1f s\n", todo.size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

// At startup: pick the cache directory for this driver and load every program in it.
void init_program_cache() {
    // VC3_TEST_STARTUP_STALL_MS=N (testing): stall here like the NVIDIA Windows driver does for ~9 s on the
    // first start of a new program file (it re-checks every program binary) -- with the game already running.
    if (const char* st = std::getenv("VC3_TEST_STARTUP_STALL_MS"))
        std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(st)));
    GLint formats = 0;
    glGetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &formats);
    const char* env = std::getenv("VC3_SHADER_CACHE");
    if (formats > 0 && !(env && !std::strcmp(env, "0"))) {
        std::string id = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
        id += '|';
        id += reinterpret_cast<const char*>(glGetString(GL_RENDERER));
        id += '|';
        id += reinterpret_cast<const char*>(glGetString(GL_VERSION));
        char dir[64];
        std::snprintf(dir, sizeof dir, "work/shadercache/v4/gl-%016llx",
                      (unsigned long long)hash_bytes(reinterpret_cast<const u8*>(id.data()), id.size()));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (!ec) {
            g_cache_dir = dir;
            shader_store::mark_used(g_cache_dir);  // (housekeeping keeps caches used in the last 30 days)
            const auto t0 = std::chrono::steady_clock::now();
            size_t n = 0;
            for (const auto& e : std::filesystem::directory_iterator(g_cache_dir, ec)) {
                const std::string name = e.path().filename().string();
                if (name.size() != 36 || e.path().extension() != ".bin") continue;
                const SrcKey k{std::strtoull(name.substr(0, 16).c_str(), nullptr, 16),
                               std::strtoull(name.substr(16, 16).c_str(), nullptr, 16)};
                if (const GLuint prog = load_binary(e.path().string())) {
                    g_src_programs[k] = prog;
                    ++n;
                }
            }
            std::fprintf(stderr, "[gl] shader cache %s: %zu programs loaded in %.0f ms\n", g_cache_dir.c_str(), n,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
    }
    if (!shader_store::disk())
        std::fprintf(stderr, "[gl] shader cache off: shaders build when first used (expect stutter)\n");
    // VC3_SHADER_PRECOMPILE=0: don't compile stored programs that lack a binary at startup
    // (they compile when first drawn instead).
    const char* pc = std::getenv("VC3_SHADER_PRECOMPILE");
    if (pc && !std::strcmp(pc, "0")) shader_store::for_each([](const std::string&, const std::string&) {});
    else warm_from_sources();
}

// ================================================================ device
GLenum gl_compare(u8 f) { return GLenum(0x200 + (f & 7)); }
GLenum gl_stencil_op(u8 op) {
    static constexpr GLenum k[] = {GL_KEEP, GL_ZERO, GL_REPLACE, GL_INCR, GL_DECR, GL_INVERT, GL_INCR_WRAP, GL_DECR_WRAP};
    return k[op & 7];
}
GLenum gl_blend_factor(u8 f) {
    static constexpr GLenum k[] = {GL_ZERO, GL_ONE, GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR, GL_SRC_ALPHA,
                                   GL_ONE_MINUS_SRC_ALPHA, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA, GL_DST_COLOR,
                                   GL_ONE_MINUS_DST_COLOR, GL_SRC_ALPHA_SATURATE, GL_CONSTANT_COLOR,
                                   GL_ONE_MINUS_CONSTANT_COLOR, GL_CONSTANT_ALPHA, GL_ONE_MINUS_CONSTANT_ALPHA};
    return f < 15 ? k[f] : GL_ONE;
}
GLenum gl_blend_eq(u8 e) {
    static constexpr GLenum k[] = {GL_FUNC_ADD, GL_FUNC_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT, GL_MIN, GL_MAX};
    return e < 5 ? k[e] : GL_FUNC_ADD;
}
GLenum gl_topology(u8 t) {
    static constexpr GLenum k[] = {GL_POINTS, GL_LINES, GL_LINE_LOOP, GL_LINE_STRIP, GL_TRIANGLES, GL_TRIANGLE_STRIP,
                                   GL_TRIANGLE_FAN};
    return t < 7 ? k[t] : GL_TRIANGLES;
}
GLint gl_wrap(u8 w) {
    switch (w) {
        case kRepeat: return GL_REPEAT;
        case kMirror: return GL_MIRRORED_REPEAT;
        case kClampBorder: return GL_CLAMP_TO_BORDER;
        default: return GL_CLAMP_TO_EDGE;
    }
}

class GlDevice final : public Device {
    float max_aniso_ = 1.0f;  // VC3_ANISOTROPIC (1 when the driver can't)

public:
    GlDevice() {
        if (epoxy_gl_version() >= 46 || epoxy_has_gl_extension("GL_ARB_texture_filter_anisotropic") ||
            epoxy_has_gl_extension("GL_EXT_texture_filter_anisotropic")) {
            GLfloat lim = 1.0f;
            glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY, &lim);
            max_aniso_ = std::clamp(anisotropy_setting(), 1.0f, std::max(1.0f, lim));
        }
        std::fprintf(stderr, "[gl] anisotropic filtering %.0fx (GL %d)\n", double(max_aniso_), epoxy_gl_version());
        g_s3tc_ = epoxy_has_gl_extension("GL_EXT_texture_compression_s3tc") && !std::getenv("VC3_NO_S3TC");
        std::fprintf(stderr, "[gl] renderer: %s (%s)\n", reinterpret_cast<const char*>(glGetString(GL_RENDERER)),
                     reinterpret_cast<const char*>(glGetString(GL_VERSION)));
        // Lower-left origin maps NDC y = -1 to framebuffer row 0 = guest memory row 0 (the
        // top line on the NV2A).
        glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
        glEnable(GL_PROGRAM_POINT_SIZE);
        glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
        depth_clamp_ = !std::getenv("VC3_NO_DEPTH_CLAMP");  // (core since GL 3.2)
        if (depth_clamp_) glEnable(GL_DEPTH_CLAMP);
        shader_store::set_linear_z(depth_clamp_);
        glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &ubo_align_);
        ubo_align_ = std::max(ubo_align_, 16);
        init_program_cache();
        {
            const char* a = std::getenv("VC3_ASYNC_SHADERS");
            const bool par = epoxy_has_gl_extension("GL_KHR_parallel_shader_compile") ||
                             epoxy_has_gl_extension("GL_ARB_parallel_shader_compile");
            g_async = par && !(a && !std::strcmp(a, "0"));
            if (par) {
                if (epoxy_has_gl_extension("GL_KHR_parallel_shader_compile")) glMaxShaderCompilerThreadsKHR(0xFFFFFFFFu);
                else glMaxShaderCompilerThreadsARB(0xFFFFFFFFu);
            }
            std::fprintf(stderr, "[gl] new shaders compile %s\n", g_async ? "in the background" : "immediately");
        }
        gl::bgra_read_swapped();  // the BGRA self-test runs now (logged)
        glCreateVertexArrays(1, &vao_);
        // VC3_GL_UPLOAD=map / copy: that upload method from the start, no measuring (default: map, measured).
        if (const char* u = std::getenv("VC3_GL_UPLOAD")) {
            if (!std::strcmp(u, "copy")) upload_choice_ = 2;
            else if (!std::strcmp(u, "map")) upload_choice_ = 1;
        }
        make_ring(upload_choice_ == 2);
        if (upload_choice_) std::fprintf(stderr, "[gl] streamed data: %s (VC3_GL_UPLOAD)\n", copy_ ? "copied in" : "written into mapped memory");
    }

    // The streaming ring. Mapped (default): the backend writes straight into GPU-visible memory. Copy: it
    // writes into ordinary memory and each draw's new bytes go in with glNamedBufferSubData - for drivers
    // whose mapped memory is very slow to write (see choose_upload()).
    void make_ring(bool copy) {
        if (ring_) {
            upload_pending();
            glDeleteBuffers(1, &ring_);  // (the driver keeps it until the GPU is done with it)
            for (GLsync& f : fence_) {
                if (f) glDeleteSync(f);
                f = nullptr;
            }
            for (VbufState& vb : c_.vbuf) vb = VbufState{};
            for (RangeState& rs : c_.range) rs = RangeState{};
            c_.elem = ~0u;
        }
        copy_ = copy;
        wrapped_ = false;
        win_set_ = false;
        pos_ = chunk_ = 0;
        pend_lo_ = pend_hi_ = 0;
        glCreateBuffers(1, &ring_);
        if (copy) {
            glNamedBufferStorage(ring_, GLsizeiptr(kRingBytes), nullptr, GL_DYNAMIC_STORAGE_BIT);
            shadow_.reset(new u8[kRingBytes]);
            ring_ptr_ = shadow_.get();
        } else {
            const GLbitfield flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
            glNamedBufferStorage(ring_, GLsizeiptr(kRingBytes), nullptr, flags | client_storage());
            ring_ptr_ = static_cast<u8*>(glMapNamedBufferRange(ring_, 0, GLsizeiptr(kRingBytes), flags));
            shadow_.reset();
        }
    }
    // Copy mode: send what was written since the last draw.
    void upload_pending() {
        if (!copy_) return;
        const auto t0 = std::chrono::steady_clock::now();
        size_t n = 0;
        if (pend_hi_ > pend_lo_) {
            glNamedBufferSubData(ring_, GLintptr(pend_lo_), GLsizeiptr(pend_hi_ - pend_lo_), shadow_.get() + pend_lo_);
            n += pend_hi_ - pend_lo_;
            pend_lo_ = pend_hi_ = pos_;
        }
        for (auto& [b, mem] : big_pending_) {
            glNamedBufferSubData(b, 0, GLsizeiptr(mem.size()), mem.data());
            n += mem.size();
        }
        big_pending_.clear();
        if (n) upload_ns_ += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    // Once per frame: how fast are the backend's writes into the streamed memory? A driver that puts mapped
    // memory where every CPU write crawls (AMD's legacy Windows GL: the GPU thread's own work 14-19 ms a frame)
    // gets copy mode; if copying turns out no faster, mapped memory again. Decided once, each measured over
    // 300+ frames averaging 512+ KB written a frame (64+ MB) once the ring has gone round once, logged.
    void choose_upload() {
        // (from the ring's second time round: first writes into fresh memory are slow everywhere)
        if (upload_choice_ || !wrapped_) return;
        u64 ns = 0, bytes = 0;
        dev::stream_write_totals(ns, bytes);
        if (!win_set_) {
            win_ns_ = ns, win_bytes_ = bytes, win_upload_ns_ = upload_ns_, win_frames_ = 0, win_set_ = true;
            return;
        }
        ++win_frames_;
        const u64 db = bytes - win_bytes_;
        if (win_frames_ < 300) return;
        // Only play heavy enough to measure: with little written a frame (the attract demo: ~30 KB) the timing's
        // own overhead dominates (a fast PC read 753 MB/s). Light stretches start the window again.
        if (db < u64(win_frames_) * (512u << 10)) {
            win_set_ = false;
            return;
        }
        if (db < (64u << 20)) return;
        const double ms = double(ns - win_ns_ + (upload_ns_ - win_upload_ns_)) / 1e6;
        const double mbps = double(db) / 1048576.0 / (ms / 1000.0 + 1e-9);
        win_set_ = false;
        if (!copy_) {
            map_mbps_ = mbps;
            static const double limit = [] {
                const char* e = std::getenv("VC3_GL_UPLOAD_MBPS");
                return e ? std::atof(e) : 300.0;
            }();
            if (mbps >= limit) {
                std::fprintf(stderr, "[gl] streamed data: written into mapped memory at %.0f MB/s\n", mbps);
                upload_choice_ = 1;
                return;
            }
            std::fprintf(stderr, "[gl] streamed data: mapped memory writes only %.0f MB/s; trying copying instead\n", mbps);
            make_ring(true);
            return;
        }
        if (mbps > map_mbps_) {
            std::fprintf(stderr, "[gl] streamed data: copied in at %.0f MB/s (mapped memory: %.0f); keeping copying\n", mbps, map_mbps_);
            upload_choice_ = 2;
        } else {
            std::fprintf(stderr, "[gl] streamed data: copying %.0f MB/s, no faster than mapped memory (%.0f); back to mapped\n",
                         mbps, map_mbps_);
            make_ring(false);
            upload_choice_ = 1;
        }
    }

    const char* name() const override { return "OpenGL"; }
    bool supports_bc() const override { return g_s3tc_; }
    bool depth_clamp() const override { return depth_clamp_; }

    // ---- textures
    Tex create_texture(int w, int h, int levels, Fmt fmt, bool cube) override {
        GLuint t = 0;
        glCreateTextures(cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D, 1, &t);
        GLenum f = GL_RGBA8;
        switch (fmt) {
            case Fmt::D24S8: f = GL_DEPTH24_STENCIL8; break;
            case Fmt::BC1: f = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT; break;
            case Fmt::BC2: f = GL_COMPRESSED_RGBA_S3TC_DXT3_EXT; break;
            case Fmt::BC3: f = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT; break;
            default: break;
        }
        glTextureStorage2D(t, std::max(1, levels), f, w, h);
        info_[t] = {fmt, cube};
        return Tex{t};
    }
    void destroy_texture(Tex t) override {
        if (!t) return;
        swizzle_.erase(t.id);
        for (GLuint& b : c_.tex)
            if (b == t.id) b = ~0u;  // (a new texture may get the same name)
        c_.fbo = ~0u;  // its framebuffers go below
        for (auto it = fbos_.begin(); it != fbos_.end();)
            if (it->first.first == t.id || it->first.second == t.id) {
                glDeleteFramebuffers(1, &it->second);
                it = fbos_.erase(it);
            } else {
                ++it;
            }
        info_.erase(t.id);
        glDeleteTextures(1, &t.id);
    }
    void upload(Tex t, int level, int face, int x, int y, int w, int h, const void* data, size_t bytes) override {
        const auto& in = info_[t.id];
        GLenum cf = 0;
        switch (in.fmt) {
            case Fmt::BC1: cf = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT; break;
            case Fmt::BC2: cf = GL_COMPRESSED_RGBA_S3TC_DXT3_EXT; break;
            case Fmt::BC3: cf = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT; break;
            default: break;
        }
        if (cf) {
            if (in.cube) glCompressedTextureSubImage3D(t.id, level, x, y, face, w, h, 1, cf, GLsizei(bytes), data);
            else glCompressedTextureSubImage2D(t.id, level, x, y, w, h, cf, GLsizei(bytes), data);
        } else {
            gl::tex_sub_image_bgra(t.id, level, x, y, face, w, h, in.cube ? 1 : 0, data);
        }
    }
    void copy(Tex src, Tex dst, int w, int h) override {
        glCopyImageSubData(src.id, GL_TEXTURE_2D, 0, 0, 0, 0, dst.id, GL_TEXTURE_2D, 0, 0, 0, 0, w, h, 1);
    }
    void copy_region(Tex src, Tex dst, int x, int y, int w, int h) override {
        glCopyImageSubData(src.id, GL_TEXTURE_2D, 0, x, y, 0, dst.id, GL_TEXTURE_2D, 0, x, y, 0, w, h, 1);
    }
    void blit(Tex src, int sx0, int sy0, int sx1, int sy1, Tex dst, int dx0, int dy0, int dx1, int dy1, bool linear) override {
        enable(kEnScissor, GL_SCISSOR_TEST, false);  // blits obey the scissor a draw may have left on
        glBlitNamedFramebuffer(fbo(src.id, 0), fbo(dst.id, 0), sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, GL_COLOR_BUFFER_BIT,
                               linear ? GL_LINEAR : GL_NEAREST);
    }

    // ---- read-back
    void read(Tex t, int w, int h, void* dst) override {
        gl::get_tex_image_bgra(t.id, int(size_t(w) * size_t(h) * 4), dst);
    }
    u32 read_start(Tex t, int w, int h) override {
        const size_t bytes = size_t(w) * size_t(h) * 4;
        u32 id = 0;
        for (u32 i = 0; i < reads_.size(); ++i)
            if (!reads_[i].busy && reads_[i].size == bytes) { id = i + 1; break; }
        if (!id) {
            for (u32 i = 0; i < reads_.size(); ++i)
                if (!reads_[i].busy) {
                    if (reads_[i].pbo) glDeleteBuffers(1, &reads_[i].pbo);
                    reads_[i] = {};
                    id = i + 1;
                    break;
                }
            if (!id) { reads_.push_back({}); id = u32(reads_.size()); }
            Read& r = reads_[id - 1];
            glCreateBuffers(1, &r.pbo);
            glNamedBufferStorage(r.pbo, GLsizeiptr(bytes), nullptr, GL_MAP_READ_BIT | GL_CLIENT_STORAGE_BIT);
            r.size = bytes;
        }
        Read& r = reads_[id - 1];
        glBindBuffer(GL_PIXEL_PACK_BUFFER, r.pbo);
        gl::get_tex_image_bgra(t.id, int(bytes), nullptr);  // (a swapping driver: swap_rb in read_poll)
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        r.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();
        r.busy = true;
        return id;
    }
    const void* read_poll(u32 id, bool wait) override {
        Read& r = reads_[id - 1];
        if (!r.map) {
            const GLenum s = glClientWaitSync(r.fence, wait ? GL_SYNC_FLUSH_COMMANDS_BIT : 0, wait ? 1000000000ull : 0);
            if (s == GL_TIMEOUT_EXPIRED || s == GL_WAIT_FAILED) return nullptr;
            glDeleteSync(r.fence);
            r.fence = nullptr;
            // The pixels copied once, in order, into ordinary (cached) memory, and the buffer unmapped at once: the
            // caller reads them in the game's swizzled order, and AMD's legacy Windows driver maps read-back buffers
            // into memory that is very slow to read that way -- converting one 640x480 picture took ~15 ms a frame
            // there (~0.3 ms elsewhere; the game ran at ~50 fps, issue #20). VC3_GL_READ_MAPPED=1: the old way.
            static const bool mapped = std::getenv("VC3_GL_READ_MAPPED") != nullptr && !gl::bgra_read_swapped();
            void* m = glMapNamedBufferRange(r.pbo, 0, GLsizeiptr(r.size), GL_MAP_READ_BIT);
            if (!m) return nullptr;
            if (mapped) {
                r.map = m;
            } else {
                r.cpu.resize(r.size);
                copy_from_mapped(r.cpu.data(), m, r.size);
                glUnmapNamedBuffer(r.pbo);
                if (gl::bgra_read_swapped()) gl::swap_rb(r.cpu.data(), r.size);
                r.map = r.cpu.data();
            }
        }
        return r.map;
    }
    void read_release(u32 id) override {
        Read& r = reads_[id - 1];
        if (r.map && r.map != static_cast<void*>(r.cpu.data())) glUnmapNamedBuffer(r.pbo);
        if (r.fence) glDeleteSync(r.fence);
        r.map = nullptr;
        r.fence = nullptr;
        r.busy = false;
    }

    // ---- rendering
    void set_target(Tex color, Tex depth, int w, int h) override {
        depth_bound_ = depth.id != 0;
        const GLuint f = fbo(color.id, depth.id);
        if (f != c_.fbo) {
            glBindFramebuffer(GL_FRAMEBUFFER, f);
            c_.fbo = f;
        }
        if (w != c_.vw || h != c_.vh) {
            glViewport(0, 0, w, h);
            c_.vw = w;
            c_.vh = h;
        }
        target_w_ = w;
        target_h_ = h;
    }
    void clear(int x, int y, int w, int h, bool color, u8 color_mask, const float rgba[4], bool depth, float z, bool stencil,
               u8 s) override {
        enable(kEnScissor, GL_SCISSOR_TEST, true);
        scissor(x, y, w, h);
        GLbitfield mask = 0;
        if (color) {
            color_mask_set(color_mask & 0xF);
            glClearColor(rgba[0], rgba[1], rgba[2], rgba[3]);
            mask |= GL_COLOR_BUFFER_BIT;
        }
        if (depth) {
            depth_mask_set(true);
            glClearDepth(z);
            mask |= GL_DEPTH_BUFFER_BIT;
        }
        if (stencil) {
            stencil_mask_set(0xFF);
            glClearStencil(GLint(s));
            mask |= GL_STENCIL_BUFFER_BIT;
        }
        if (mask) glClear(mask);
        enable(kEnScissor, GL_SCISSOR_TEST, false);
        color_mask_set(0xF);
    }
    Program program(const std::string& vs_in, const std::string& fs) override {
        shader_store::save(vs_in, fs);
        const GLuint prog = build_program(gl_vertex_source(vs_in), fs);
        vk_prog_key_[prog] = program_key(vs_in, fs);
        return Program{prog};
    }
    size_t ubo_align() const override { return size_t(ubo_align_); }

    u8* stream(size_t bytes, size_t align, Slice& out) override {
        if (bytes > kChunk) {  // larger than a ring chunk: a buffer of its own, freed once used
            GLuint b = 0;
            glCreateBuffers(1, &b);
            if (copy_) {
                glNamedBufferStorage(b, GLsizeiptr(bytes), nullptr, GL_DYNAMIC_STORAGE_BIT);
                big_.push_back(b);
                big_pending_.emplace_back(b, std::vector<u8>(bytes));
                out = {b, 0, bytes};
                return big_pending_.back().second.data();
            }
            glNamedBufferStorage(b, GLsizeiptr(bytes), nullptr,
                                 GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | client_storage());
            u8* p = static_cast<u8*>(glMapNamedBufferRange(b, 0, GLsizeiptr(bytes),
                                                            GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT));
            big_.push_back(b);
            out = {b, 0, bytes};
            return p;
        }
        size_t pos = (pos_ + align - 1) / align * align;
        size_t chunk = chunk_;  // (pos_ can sit exactly on the next chunk's start)
        if (pos + bytes > (chunk + 1) * kChunk) {
            // Crossing into the next chunk: fence the one we leave, wait for the one we enter.
            upload_pending();
            if (fence_[chunk]) glDeleteSync(fence_[chunk]);
            fence_[chunk] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            chunk = (chunk + 1) % kChunks;
            pos = chunk * kChunk;
            if (GLsync f = fence_[chunk]) {
                glClientWaitSync(f, GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
                glDeleteSync(f);
                fence_[chunk] = nullptr;
            }
            if (chunk == 0) wrapped_ = true;
            chunk_ = chunk;
        }
        if (copy_) {
            if (pend_hi_ <= pend_lo_) pend_lo_ = pos;
            pend_hi_ = pos + bytes;
        }
        pos_ = pos + bytes;
        out = {ring_, pos, bytes};
        return ring_ptr_ + pos;
    }

    bool draw(const DrawCall& dc) override {
        upload_pending();
        if (!g_shader_wait.wait([&] { return program_ready(dc.prog.id); })) {  // still compiling
            if (dc.query) q_done_[dc.query] = 0;
            return false;
        }
        // The Vulkan pipeline this draw would need, for the cache (and the shader seed).
        if (auto it = vk_prog_key_.find(dc.prog.id); it != vk_prog_key_.end()) {
            Recipe r{it->second, canonical_pipe_key(dc, depth_bound_)};
            r.key.prog = 0;
            shader_store::record_recipe(&r, sizeof r);
        }
        // VC3_GL_STATE_CACHE=0 (testing / a driver that misbehaves): every state call made again each draw.
        static const bool no_cache = std::getenv("VC3_GL_STATE_CACHE") && !std::strcmp(std::getenv("VC3_GL_STATE_CACHE"), "0");
        // VC3_GL_SAMPLERS=0: filtering and wrapping written into each texture per draw (the old way).
        static const bool no_samplers = std::getenv("VC3_GL_SAMPLERS") && !std::strcmp(std::getenv("VC3_GL_SAMPLERS"), "0");
        if (no_cache) {
            c_ = StateCache{};
        }
        if (c_.prog != dc.prog.id) {
            glUseProgram(dc.prog.id);
            c_.prog = dc.prog.id;
        }
        // Textures (2D units 4-7, cube 8-11, as the shaders' bindings). Filtering and wrapping come from
        // a sampler object per distinct setup (bound in one call) instead of being written into the
        // texture for every draw: on some drivers (AMD's OpenGL for older Radeons) each texture-parameter
        // change makes the driver re-check the texture, and with ~13 per texture per draw that alone
        // could take longer than a frame.
        for (int i = 0; i < 8; ++i) {
            const Tex t = dc.tex[i];
            if (!t) continue;
            const SamplerDesc& sd = dc.samp[i];
            const GLuint unit = GLuint(4 + i);
            if (c_.tex[i] != t.id) {
                glBindTextureUnit(unit, t.id);
                c_.tex[i] = t.id;
            }
            if (no_samplers) {
                if (c_.samp[i] != 0) {
                    glBindSampler(unit, 0);
                    c_.samp[i] = 0;
                }
                GLint minf = sd.min == kNearest ? GL_NEAREST : GL_LINEAR;
                if (sd.mip == kMipNearest) minf = sd.min == kNearest ? GL_NEAREST_MIPMAP_NEAREST : GL_LINEAR_MIPMAP_NEAREST;
                else if (sd.mip == kMipLinear) minf = sd.min == kNearest ? GL_NEAREST_MIPMAP_LINEAR : GL_LINEAR_MIPMAP_LINEAR;
                glTextureParameteri(t.id, GL_TEXTURE_MIN_FILTER, minf);
                glTextureParameteri(t.id, GL_TEXTURE_MAG_FILTER, sd.mag == kNearest ? GL_NEAREST : GL_LINEAR);
                glTextureParameterf(t.id, GL_TEXTURE_LOD_BIAS, sd.lod_bias);
                glTextureParameterf(t.id, GL_TEXTURE_MIN_LOD, sd.min_lod);
                glTextureParameterf(t.id, GL_TEXTURE_MAX_LOD, sd.max_lod);
                glTextureParameteri(t.id, GL_TEXTURE_WRAP_S, gl_wrap(sd.wrap_u));
                glTextureParameteri(t.id, GL_TEXTURE_WRAP_T, gl_wrap(sd.wrap_v));
                glTextureParameterfv(t.id, GL_TEXTURE_BORDER_COLOR, sd.border);
                glTextureParameterf(t.id, GL_TEXTURE_MAX_ANISOTROPY, sd.min == kLinear ? max_aniso_ : 1.0f);
            } else {
                const GLuint smp = sampler(sd);
                if (c_.samp[i] != smp) {
                    glBindSampler(unit, smp);
                    c_.samp[i] = smp;
                }
            }
            // Swizzle is the texture's own (not a sampler's): only when it changes.
            auto& sw = swizzle_[t.id];
            if (sw != (sd.alpha_one ? 2 : 1)) {
                glTextureParameteri(t.id, GL_TEXTURE_SWIZZLE_A, sd.alpha_one ? GL_ONE : GL_ALPHA);
                sw = sd.alpha_one ? 2 : 1;
            }
        }
        // Uniform blocks / HUD storage
        if (dc.ubo0) bind_range(0, GL_UNIFORM_BUFFER, 0, dc.ubo0);
        if (dc.ubo1) bind_range(1, GL_UNIFORM_BUFFER, 1, dc.ubo1);
        if (dc.hud) bind_range(2, GL_SHADER_STORAGE_BUFFER, 3, dc.hud);

        // Fixed-function state (each call only when the value changes)
        const RasterState& r = dc.rs;
        enable(kEnScissor, GL_SCISSOR_TEST, r.scissor);
        if (r.scissor) scissor(r.sx, r.sy, r.sw, r.sh);
        const bool depth_on = r.depth_test || r.depth_write;  // writes without test: GL needs the test enabled
        enable(kEnDepth, GL_DEPTH_TEST, depth_on);
        if (depth_on) {
            const GLenum f = r.depth_test ? gl_compare(r.depth_func) : GL_ALWAYS;
            if (c_.depth_func != f) {
                glDepthFunc(f);
                c_.depth_func = f;
            }
        }
        depth_mask_set(r.depth_write);
        enable(kEnOffsetFill, GL_POLYGON_OFFSET_FILL, r.poly_offset);
        enable(kEnOffsetLine, GL_POLYGON_OFFSET_LINE, r.poly_offset);
        enable(kEnOffsetPoint, GL_POLYGON_OFFSET_POINT, r.poly_offset);
        if (r.poly_offset && (c_.po_scale != r.poly_offset_scale || c_.po_units != r.poly_offset_units || !c_.po_set)) {
            glPolygonOffset(r.poly_offset_scale, r.poly_offset_units);
            c_.po_scale = r.poly_offset_scale;
            c_.po_units = r.poly_offset_units;
            c_.po_set = true;
        }
        enable(kEnStencil, GL_STENCIL_TEST, r.stencil_test);
        if (r.stencil_test) {
            const GLenum f = gl_compare(r.stencil_func);
            if (c_.st_func != f || c_.st_ref != GLint(r.stencil_ref) || c_.st_rmask != r.stencil_read_mask) {
                glStencilFunc(f, GLint(r.stencil_ref), r.stencil_read_mask);
                c_.st_func = f;
                c_.st_ref = GLint(r.stencil_ref);
                c_.st_rmask = r.stencil_read_mask;
            }
            const GLenum f1 = gl_stencil_op(r.stencil_fail), f2 = gl_stencil_op(r.stencil_zfail), f3 = gl_stencil_op(r.stencil_zpass);
            if (c_.st_op[0] != f1 || c_.st_op[1] != f2 || c_.st_op[2] != f3) {
                glStencilOp(f1, f2, f3);
                c_.st_op[0] = f1;
                c_.st_op[1] = f2;
                c_.st_op[2] = f3;
            }
            stencil_mask_set(r.stencil_write_mask);
        }
        enable(kEnBlend, GL_BLEND, r.blend);
        if (r.blend) {
            const GLenum bs = gl_blend_factor(r.blend_src), bd = gl_blend_factor(r.blend_dst), be = gl_blend_eq(r.blend_eq);
            if (c_.bl_src != bs || c_.bl_dst != bd) {
                glBlendFunc(bs, bd);
                c_.bl_src = bs;
                c_.bl_dst = bd;
            }
            if (c_.bl_eq != be) {
                glBlendEquation(be);
                c_.bl_eq = be;
            }
            if (!c_.bl_color_set || std::memcmp(c_.bl_color, r.blend_color, sizeof c_.bl_color) != 0) {
                glBlendColor(r.blend_color[0], r.blend_color[1], r.blend_color[2], r.blend_color[3]);
                std::memcpy(c_.bl_color, r.blend_color, sizeof c_.bl_color);
                c_.bl_color_set = true;
            }
        }
        color_mask_set(r.color_mask & 0xF);
        // Window y runs the same way as the guest's screen y here (lower-left origin with
        // row 0 at the bottom), so GL's winding is the mirror of the NV2A's: swap CW/CCW.
        const GLenum front = r.front_ccw ? GL_CW : GL_CCW;
        if (c_.front != front) {
            glFrontFace(front);
            c_.front = front;
        }
        enable(kEnCull, GL_CULL_FACE, r.cull != kCullNone);
        if (r.cull != kCullNone) {
            const GLenum cf = r.cull == kCullFront ? GL_FRONT : r.cull == kCullBack ? GL_BACK : GL_FRONT_AND_BACK;
            if (c_.cull != cf) {
                glCullFace(cf);
                c_.cull = cf;
            }
        }

        // Vertex input
        for (u32 a = 0; a < 16; ++a) {
            bool used = false;
            for (int i = 0; i < dc.nattr; ++i) used = used || dc.attr[i].location == a;
            if (!used && (attr_on_ >> a & 1)) {
                glDisableVertexArrayAttrib(vao_, a);
                attr_on_ &= ~(1u << a);
            }
        }
        for (int i = 0; i < dc.nattr; ++i) {
            const VertexAttr& at = dc.attr[i];
            const GLuint loc = at.location;
            if (at.constant) {
                if (attr_on_ >> loc & 1) {
                    glDisableVertexArrayAttrib(vao_, loc);
                    attr_on_ &= ~(1u << loc);
                }
                glVertexAttrib4fv(loc, at.value);
                continue;
            }
            if (!(attr_on_ >> loc & 1)) {
                glEnableVertexArrayAttrib(vao_, loc);
                attr_on_ |= 1u << loc;
            }
            const GLuint rel = at.offset;
            AttrState& as = c_.attr[loc & 15];
            if (as.fmt != int(at.fmt) || as.offset != rel) {
                switch (at.fmt) {
                    case kF32x1: case kF32x2: case kF32x3: case kF32x4:
                        glVertexArrayAttribFormat(vao_, loc, 1 + (at.fmt - kF32x1), GL_FLOAT, GL_FALSE, rel); break;
                    case kUN8x1: case kUN8x2: case kUN8x3: case kUN8x4:
                        glVertexArrayAttribFormat(vao_, loc, 1 + (at.fmt - kUN8x1), GL_UNSIGNED_BYTE, GL_TRUE, rel); break;
                    case kBGRA8: glVertexArrayAttribFormat(vao_, loc, GL_BGRA, GL_UNSIGNED_BYTE, GL_TRUE, rel); break;
                    case kSN16x1: case kSN16x2: case kSN16x3: case kSN16x4:
                        glVertexArrayAttribFormat(vao_, loc, 1 + (at.fmt - kSN16x1), GL_SHORT, GL_TRUE, rel); break;
                    case kS16x1: case kS16x2: case kS16x3: case kS16x4:
                        glVertexArrayAttribFormat(vao_, loc, 1 + (at.fmt - kS16x1), GL_SHORT, GL_FALSE, rel); break;
                    case kU32x1: glVertexArrayAttribIFormat(vao_, loc, 1, GL_UNSIGNED_INT, rel); break;
                    default: break;
                }
                as.fmt = int(at.fmt);
                as.offset = rel;
            }
            if (as.binding != int(at.binding)) {
                glVertexArrayAttribBinding(vao_, loc, at.binding);
                as.binding = int(at.binding);
            }
        }
        for (int b = 0; b < dc.nbind; ++b) {
            VbufState& vb = c_.vbuf[b & 15];
            const GLintptr off = GLintptr(dc.vbuf[b].off);
            if (vb.buf != dc.vbuf[b].buf || vb.off != off || vb.stride != GLsizei(dc.stride[b])) {
                glVertexArrayVertexBuffer(vao_, GLuint(b), dc.vbuf[b].buf, off, GLsizei(dc.stride[b]));
                vb.buf = dc.vbuf[b].buf;
                vb.off = off;
                vb.stride = GLsizei(dc.stride[b]);
            }
        }
        if (!c_.vao_bound) {
            glBindVertexArray(vao_);
            c_.vao_bound = true;
        }
        const GLenum prim = gl_topology(dc.rs.topology);
        GLuint q = 0;
        if (dc.query) {
            if (q_free_.empty()) {
                q_free_.resize(16);
                glGenQueries(16, q_free_.data());
            }
            q = q_free_.back();
            q_free_.pop_back();
            q_busy_[dc.query] = q;
            glBeginQuery(GL_SAMPLES_PASSED, q);
        }
        if (dc.index) {
            if (c_.elem != dc.index.buf) {
                glVertexArrayElementBuffer(vao_, dc.index.buf);
                c_.elem = dc.index.buf;
            }
            glDrawElements(prim, GLsizei(dc.count), dc.index16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT,
                           reinterpret_cast<const void*>(dc.index.off));
        } else {
            glDrawArrays(prim, GLint(dc.first), GLsizei(dc.count));
        }
        if (q) glEndQuery(GL_SAMPLES_PASSED);
        return true;
    }

    bool query_result(u32 id, u64& samples) override {
        if (auto d = q_done_.find(id); d != q_done_.end()) {
            samples = d->second;
            q_done_.erase(d);
            return true;
        }
        auto b = q_busy_.find(id);
        if (b == q_busy_.end()) {  // never drawn
            samples = 0;
            return true;
        }
        GLuint ready = 0;
        glGetQueryObjectuiv(b->second, GL_QUERY_RESULT_AVAILABLE, &ready);
        if (!ready) return false;
        GLuint64 n = 0;
        glGetQueryObjectui64v(b->second, GL_QUERY_RESULT, &n);
        samples = n;
        q_free_.push_back(b->second);
        q_busy_.erase(b);
        return true;
    }

    void query_forget_below(u32 id) override {
        const auto end = q_busy_.lower_bound(id);
        for (auto it = q_busy_.begin(); it != end; ++it) q_free_.push_back(it->second);  // (reusable while in flight)
        q_busy_.erase(q_busy_.begin(), end);
        q_done_.erase(q_done_.begin(), q_done_.lower_bound(id));
    }

    Sync fence() override {
        GLsync f = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();  // another context may wait on it
        return Sync(reinterpret_cast<uintptr_t>(f));
    }
    bool wait(Sync s, u64 timeout_ns) override {
        if (!s) return true;
        GLsync f = reinterpret_cast<GLsync>(uintptr_t(s));
        const GLenum r = glClientWaitSync(f, GL_SYNC_FLUSH_COMMANDS_BIT, timeout_ns);
        if (r == GL_TIMEOUT_EXPIRED || r == GL_WAIT_FAILED) return false;
        glDeleteSync(f);
        return true;
    }
    void gpu_wait(Sync s) override {
        if (!s) return;
        GLsync f = reinterpret_cast<GLsync>(uintptr_t(s));
        glWaitSync(f, 0, GL_TIMEOUT_IGNORED);
        glDeleteSync(f);
    }
    void release(Sync s) override {
        if (s) glDeleteSync(reinterpret_cast<GLsync>(uintptr_t(s)));
    }
    void flush() override {
        g_shader_wait.new_frame();
        upload_pending();
        choose_upload();
        // Buffers of oversized draws: free those the GPU has finished with.
        if (!big_.empty()) {
            big_fences_.push_back({glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0), std::move(big_)});
            big_.clear();
        }
        while (!big_fences_.empty()) {
            auto& [f, bufs] = big_fences_.front();
            if (glClientWaitSync(f, 0, 0) == GL_TIMEOUT_EXPIRED) break;
            glDeleteSync(f);
            glDeleteBuffers(GLsizei(bufs.size()), bufs.data());
            // Deleting a buffer unbinds it (and its name may come back for a new one): bind afresh.
            for (VbufState& vb : c_.vbuf) vb = VbufState{};
            for (RangeState& rs : c_.range) rs = RangeState{};
            c_.elem = ~0u;
            big_fences_.erase(big_fences_.begin());
        }
    }

private:
    // Occlusion queries (DrawCall::query): GL query objects in flight by id, spare ones, results of draws not made.
    std::map<u32, GLuint> q_busy_;
    std::vector<GLuint> q_free_;
    std::map<u32, u64> q_done_;

    GLuint fbo(GLuint color, GLuint depth) {
        auto it = fbos_.find({color, depth});
        if (it != fbos_.end()) return it->second;
        GLuint f;
        glCreateFramebuffers(1, &f);
        glNamedFramebufferTexture(f, GL_COLOR_ATTACHMENT0, color, 0);
        if (depth) glNamedFramebufferTexture(f, GL_DEPTH_STENCIL_ATTACHMENT, depth, 0);
        fbos_[{color, depth}] = f;
        return f;
    }

    struct Info { Fmt fmt = Fmt::BGRA8; bool cube = false; };
    struct Read { GLuint pbo = 0; GLsync fence = nullptr; size_t size = 0; void* map = nullptr; bool busy = false; std::vector<u8> cpu; };
    static constexpr size_t kRingBytes = 128u << 20, kChunks = 4, kChunk = kRingBytes / kChunks;

    // ---- GL state as last set on this context (only this device changes the GPU thread's context):
    // calls that wouldn't change anything are skipped. ~0 / -1 = unknown.
    enum { kEnScissor, kEnDepth, kEnOffsetFill, kEnOffsetLine, kEnOffsetPoint, kEnStencil, kEnBlend, kEnCull, kEnCount };
    struct AttrState { int fmt = -1, binding = -1; GLuint offset = ~0u; };
    struct VbufState { GLuint buf = ~0u; GLintptr off = -1; GLsizei stride = -1; };
    struct RangeState { GLuint buf = ~0u; GLintptr off = -1; GLsizeiptr size = -1; };
    struct StateCache {
        GLuint fbo = ~0u;
        int vw = -1, vh = -1;
        GLuint prog = ~0u;
        int en[kEnCount] = {-1, -1, -1, -1, -1, -1, -1, -1};
        int sx = -1, sy = -1, sw = -1, sh = -1;
        GLenum depth_func = 0;
        int depth_mask = -1, color_mask = -1;
        GLuint stencil_mask = ~0u;
        bool stencil_mask_set = false;
        float po_scale = 0, po_units = 0;
        bool po_set = false;
        GLenum st_func = 0, st_op[3] = {0, 0, 0};
        GLint st_ref = -1;
        GLuint st_rmask = ~0u;
        GLenum bl_src = 0, bl_dst = 0, bl_eq = 0;
        float bl_color[4] = {};
        bool bl_color_set = false;
        GLenum front = 0, cull = 0;
        GLuint tex[8] = {~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u}, samp[8] = {~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u};
        RangeState range[3];
        AttrState attr[16];
        VbufState vbuf[16];
        bool vao_bound = false;
        GLuint elem = ~0u;
    } c_;
    std::unordered_map<GLuint, int> swizzle_;            // texture -> alpha swizzle set (1 = alpha, 2 = one)
    std::unordered_map<std::string, GLuint> samplers_;   // sampler setup -> sampler object

    void enable(int i, GLenum cap, bool on) {
        if (c_.en[i] == int(on)) return;
        if (on) glEnable(cap);
        else glDisable(cap);
        c_.en[i] = on;
    }
    void scissor(int x, int y, int w, int h) {
        if (c_.sx == x && c_.sy == y && c_.sw == w && c_.sh == h) return;
        glScissor(x, y, w, h);
        c_.sx = x, c_.sy = y, c_.sw = w, c_.sh = h;
    }
    void color_mask_set(int m) {
        if (c_.color_mask == m) return;
        glColorMask(m & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1);
        c_.color_mask = m;
    }
    void depth_mask_set(bool on) {
        if (c_.depth_mask == int(on)) return;
        glDepthMask(on ? GL_TRUE : GL_FALSE);
        c_.depth_mask = on;
    }
    void stencil_mask_set(GLuint m) {
        if (c_.stencil_mask_set && c_.stencil_mask == m) return;
        glStencilMask(m);
        c_.stencil_mask = m;
        c_.stencil_mask_set = true;
    }
    void bind_range(int slot, GLenum target, GLuint index, const Slice& sl) {
        RangeState& rs = c_.range[slot];
        if (rs.buf == sl.buf && rs.off == GLintptr(sl.off) && rs.size == GLsizeiptr(sl.size)) return;
        glBindBufferRange(target, index, sl.buf, GLintptr(sl.off), GLsizeiptr(sl.size));
        rs.buf = sl.buf;
        rs.off = GLintptr(sl.off);
        rs.size = GLsizeiptr(sl.size);
    }
    GLuint sampler(const SamplerDesc& sd) {
        std::string key;
        key.reserve(40);
        const u8 b[5] = {sd.min, sd.mag, sd.mip, sd.wrap_u, sd.wrap_v};
        key.append(reinterpret_cast<const char*>(b), sizeof b);
        const float f[7] = {sd.lod_bias, sd.min_lod, sd.max_lod, sd.border[0], sd.border[1], sd.border[2], sd.border[3]};
        key.append(reinterpret_cast<const char*>(f), sizeof f);
        if (auto it = samplers_.find(key); it != samplers_.end()) return it->second;
        GLuint smp = 0;
        glCreateSamplers(1, &smp);
        GLint minf = sd.min == kNearest ? GL_NEAREST : GL_LINEAR;
        if (sd.mip == kMipNearest) minf = sd.min == kNearest ? GL_NEAREST_MIPMAP_NEAREST : GL_LINEAR_MIPMAP_NEAREST;
        else if (sd.mip == kMipLinear) minf = sd.min == kNearest ? GL_NEAREST_MIPMAP_LINEAR : GL_LINEAR_MIPMAP_LINEAR;
        glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, minf);
        glSamplerParameteri(smp, GL_TEXTURE_MAG_FILTER, sd.mag == kNearest ? GL_NEAREST : GL_LINEAR);
        glSamplerParameterf(smp, GL_TEXTURE_LOD_BIAS, sd.lod_bias);
        glSamplerParameterf(smp, GL_TEXTURE_MIN_LOD, sd.min_lod);
        glSamplerParameterf(smp, GL_TEXTURE_MAX_LOD, sd.max_lod);
        glSamplerParameteri(smp, GL_TEXTURE_WRAP_S, gl_wrap(sd.wrap_u));
        glSamplerParameteri(smp, GL_TEXTURE_WRAP_T, gl_wrap(sd.wrap_v));
        glSamplerParameterfv(smp, GL_TEXTURE_BORDER_COLOR, sd.border);
        // Anisotropic filtering (VC3_ANISOTROPIC) for linearly filtered textures. The game
        // rarely uses mipmaps; on level 0 alone it still samples along the direction a
        // surface recedes (less shimmer on floors and walls seen at an angle).
        glSamplerParameterf(smp, GL_TEXTURE_MAX_ANISOTROPY, sd.min == kLinear ? max_aniso_ : 1.0f);
        samplers_.emplace(std::move(key), smp);
        return smp;
    }

    // The streaming memory (vertices, indices, uniforms of every draw: 1-3 MB a frame) in system memory
    // (GL_CLIENT_STORAGE_BIT): without the hint, AMD's older Windows driver seemed to place it where each CPU
    // write is slow (the GPU thread's own work took 14-19 ms a frame on an older Radeon against ~3.5 ms
    // elsewhere). VC3_GL_CLIENT_STORAGE=0: the old placement.
    static GLbitfield client_storage() {
        static const bool off = std::getenv("VC3_GL_CLIENT_STORAGE") && !std::strcmp(std::getenv("VC3_GL_CLIENT_STORAGE"), "0");
        return off ? 0 : GL_CLIENT_STORAGE_BIT;
    }

    bool g_s3tc_ = false;
    bool depth_clamp_ = false;
    GLint ubo_align_ = 256;
    GLuint vao_ = 0, ring_ = 0;
    u8* ring_ptr_ = nullptr;
    bool copy_ = false;                    // copy mode (see make_ring)
    std::unique_ptr<u8[]> shadow_;         // copy mode: the ring's bytes, written here first
    size_t pend_lo_ = 0, pend_hi_ = 0;     // copy mode: ring bytes written but not yet sent
    std::vector<std::pair<GLuint, std::vector<u8>>> big_pending_;
    int upload_choice_ = 0;                // 0 measuring, 1 mapped (decided), 2 copy (decided)
    u64 upload_ns_ = 0, win_ns_ = 0, win_bytes_ = 0, win_upload_ns_ = 0;
    int win_frames_ = 0;
    bool win_set_ = false, wrapped_ = false;
    double map_mbps_ = 0;
    size_t pos_ = 0, chunk_ = 0;
    GLsync fence_[kChunks] = {};
    u32 attr_on_ = 0;
    int target_w_ = 0, target_h_ = 0;
    std::unordered_map<GLuint, Info> info_;
    std::map<std::pair<GLuint, GLuint>, GLuint> fbos_;
    std::vector<Read> reads_;
    std::vector<GLuint> big_;
    std::unordered_map<GLuint, u64> vk_prog_key_;  // program -> program_key() of its sources
    bool depth_bound_ = false;
    std::vector<std::pair<GLsync, std::vector<GLuint>>> big_fences_;
};

}  // namespace

// ================================================================ shader source store
}  // namespace vc3::gpu::dev
// Shader seed: the shader cache of a build machine, embedded by release builds
// (tools/make_shader_seed.py writes generated/shader_seed.cpp, which registers it here).
namespace vc3::shader_seed {
namespace {
const unsigned char* g_data = nullptr;
std::size_t g_size = 0;
const char* g_id = "";
}  // namespace
void set(const unsigned char* data, std::size_t size, const char* id) {
    g_data = data;
    g_size = size;
    g_id = id;
}
}  // namespace vc3::shader_seed
namespace vc3::gpu::dev {
namespace shader_store {
std::atomic<int> warm_done{0}, warm_total{0};
std::atomic<u64> compile_ns{0}, compile_n{0};
namespace {
const char* const kSourceDir = "work/shadercache/v4/sources";
std::unordered_set<SrcKey, SrcKeyHash> g_saved;
bool g_enabled = false;
}  // namespace

Timer::~Timer() {
    compile_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    ++compile_n;
}

bool disk() {
    static const bool on = [] {
        const char* e = std::getenv("VC3_SHADER_CACHE");
        return !(e && !std::strcmp(e, "0"));
    }();
    return on;
}

void mark_used(const std::string& path) {
    std::error_code ec;
    if (disk() && std::filesystem::exists(path, ec))
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
}

bool write_file(const std::string& path, const void* a, size_t na, const void* b, size_t nb) {
    if (!disk()) return false;
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(a, 1, na, f) == na && (!nb || std::fwrite(b, 1, nb, f) == nb);
    std::fclose(f);
    if (ok) std::rename(tmp.c_str(), path.c_str());
    else std::remove(tmp.c_str());
    return ok;
}

// Source file: vertex shader, a NUL byte, fragment shader.
void save(const std::string& vs, const std::string& fs) {
    if (!g_enabled) return;
    const SrcKey k = src_key(vs, fs);
    if (g_saved.count(k)) return;
    const std::string all = vs + '\0' + fs;
    if (write_file(std::string(kSourceDir) + "/" + key_name(k) + ".glsl", all.data(), all.size())) g_saved.insert(k);
}

constexpr const char* kRecipeFile = "work/shadercache/v4/vk-recipes.bin";
constexpr size_t kRecipeSize = sizeof(Recipe);

// Keep the cache from growing over time (startup, before anything reads it):
// - folders of older cache versions (v1-v3: a release changed the format) go;
// - a driver's own cache (gl-<id> folder / vk-<id>.bin, one per GPU + driver version) that hasn't
//   been used for 30 days goes -- a driver update starts a new one; a second GPU in use keeps its;
// - vk-recipes.bin loses duplicates (each build's seed used to append all its recipes again);
// - markers of earlier seeds go.
void housekeeping() {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator("work/shadercache", ec)) {
        const std::string n = e.path().filename().string();
        std::error_code ec2;
        if (n.size() >= 2 && n[0] == 'v' && n.find_first_not_of("0123456789", 1) == std::string::npos && n != "v4" &&
            e.is_directory(ec2)) {
            const auto removed = fs::remove_all(e.path(), ec2);
            std::fprintf(stderr, "[shaders] removed the old shader cache %s (%ju files)\n", n.c_str(), uintmax_t(removed));
        }
    }
    const auto cutoff = fs::file_time_type::clock::now() - std::chrono::hours(24 * 30);
    const std::string seed_marker = std::string("seeded-") + vc3::shader_seed::g_id;
    for (const auto& e : fs::directory_iterator("work/shadercache/v4", ec)) {
        const std::string n = e.path().filename().string();
        std::error_code ec2;
        if (n.rfind("seeded-", 0) == 0 && n != seed_marker) {
            fs::remove(e.path(), ec2);
            continue;
        }
        const bool gl = n.rfind("gl-", 0) == 0 && e.is_directory(ec2);
        const bool vk = n.rfind("vk-", 0) == 0 && n != "vk-recipes.bin" && e.path().extension() == ".bin";
        if (!gl && !vk) continue;
        const auto t = fs::last_write_time(e.path(), ec2);
        if (ec2 || t > cutoff) continue;
        fs::remove_all(e.path(), ec2);
        std::fprintf(stderr, "[shaders] removed %s (a driver's cache unused for 30 days)\n", n.c_str());
    }
    // vk-recipes.bin: the first copy of each recipe, in order.
    if (std::FILE* f = std::fopen(kRecipeFile, "rb")) {
        std::vector<std::string> all;
        char r[kRecipeSize];
        while (std::fread(r, 1, kRecipeSize, f) == kRecipeSize) all.emplace_back(r, kRecipeSize);
        std::fclose(f);
        std::unordered_set<std::string> seen;
        std::string out;
        for (const std::string& x : all)
            if (seen.insert(x).second) out += x;
        if (out.size() < all.size() * kRecipeSize && write_file(kRecipeFile, out.data(), out.size()))
            std::fprintf(stderr, "[shaders] pipeline list: %zu duplicates removed (%zu kept)\n", all.size() - seen.size(), seen.size());
    }
}

// Copy the embedded seed into this install's cache once (per seed): its programs and
// pipeline recipes then build at startup with the rest, so a fresh install doesn't meet
// them for the first time mid-game.
void apply_seed() {
    namespace sd = vc3::shader_seed;
    if (!sd::g_data || sd::g_size < 12 || std::memcmp(sd::g_data, "VC3SEED1", 8) != 0) return;
    const std::string marker = std::string("work/shadercache/v4/seeded-") + sd::g_id;
    std::error_code ec;
    if (std::filesystem::exists(marker, ec)) return;
    const unsigned char* p = sd::g_data + 8;
    const unsigned char* const end = sd::g_data + sd::g_size;
    auto u16 = [](const unsigned char* q) { return u32(q[0]) | u32(q[1]) << 8; };
    auto u32le = [](const unsigned char* q) { return u32(q[0]) | u32(q[1]) << 8 | u32(q[2]) << 16 | u32(q[3]) << 24; };
    const u32 count = u32le(p);
    p += 4;
    int sources = 0;
    for (u32 i = 0; i < count && end - p >= 3; ++i) {
        const u8 kind = p[0];
        const u32 nlen = u16(p + 1);
        p += 3;
        if (u32(end - p) < nlen + 4) return;
        const std::string name(reinterpret_cast<const char*>(p), nlen);
        p += nlen;
        const u32 size = u32le(p);
        p += 4;
        if (u32(end - p) < size) return;
        if (name.find_first_of("/\\") == std::string::npos && !name.empty()) {
            if (kind == 0) {
                const std::string path = std::string(kSourceDir) + "/" + name;
                if (!std::filesystem::exists(path, ec) && write_file(path, p, size)) ++sources;
            } else if (kind == 1) {  // the recipes not in the file yet (each new build's seed has them all)
                std::unordered_set<std::string> have;
                if (std::FILE* f = std::fopen(kRecipeFile, "rb")) {
                    char r[kRecipeSize];
                    while (std::fread(r, 1, kRecipeSize, f) == kRecipeSize) have.emplace(r, kRecipeSize);
                    std::fclose(f);
                }
                std::string add;
                for (u32 o = 0; o + kRecipeSize <= size; o += kRecipeSize)
                    if (have.emplace(reinterpret_cast<const char*>(p + o), kRecipeSize).second)
                        add.append(reinterpret_cast<const char*>(p + o), kRecipeSize);
                if (!add.empty())
                    if (std::FILE* f = std::fopen(kRecipeFile, "ab")) {
                        std::fwrite(add.data(), 1, add.size(), f);
                        std::fclose(f);
                    }
            }
        }
        p += size;
    }
    write_file(marker, "", 0);
    std::fprintf(stderr, "[shaders] added %d known shader programs to the cache\n", sources);
}

bool g_linear_z = false;
std::vector<std::array<std::string, 3>> g_migrated;
void set_linear_z(bool on) { g_linear_z = on; }
const std::vector<std::array<std::string, 3>>& migrated() { return g_migrated; }
// The per-vertex depth clamp of older builds (gl_backend fix_zclamp), as the current build writes it.
bool migrate_zclamp(std::string& vs) {
    if (!g_linear_z) return false;
    static const std::pair<const char*, const char*> kForms[] = {
        {"clamp(sz / g[10].z, 0.0, 1.0)", "(sz / g[10].z)"},
        {"clamp(p.z / g[0].z, 0.0, 1.0)", "(p.z / g[0].z)"},
    };
    bool changed = false;
    for (const auto& [from, to] : kForms)
        for (size_t i; (i = vs.find(from)) != std::string::npos; changed = true) vs.replace(i, std::strlen(from), to);
    return changed;
}

void for_each(const std::function<void(const std::string&, const std::string&)>& fn) {
    if (!disk()) return;  // shader cache off: nothing stored, nothing saved
    std::error_code ec;
    std::filesystem::create_directories(kSourceDir, ec);
    if (ec) return;
    housekeeping();
    apply_seed();
    g_enabled = true;
    std::vector<std::filesystem::path> files;  // (listed first: migrated sources are renamed below)
    std::unordered_set<SrcKey, SrcKeyHash> seen;
    for (const auto& e : std::filesystem::directory_iterator(kSourceDir, ec))
        if (e.path().extension() == ".glsl") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    for (const auto& path : files) {
        std::FILE* f = std::fopen(path.string().c_str(), "rb");
        if (!f) continue;
        std::string all;
        char buf[65536];
        for (size_t r; (r = std::fread(buf, 1, sizeof buf, f)) > 0;) all.append(buf, r);
        std::fclose(f);
        const size_t z = all.find('\0');
        if (z == std::string::npos) continue;
        std::string vs = all.substr(0, z);
        const std::string fs = all.substr(z + 1);
        if (std::string old = vs; migrate_zclamp(vs)) {  // stored under its new name from now on
            std::remove(path.string().c_str());
            g_migrated.push_back({std::move(old), vs, fs});
            save(vs, fs);
        }
        if (!seen.insert(src_key(vs, fs)).second) continue;  // (both forms were stored)
        g_saved.insert(src_key(vs, fs));
        fn(vs, fs);
    }
}

void record_recipe(const void* recipe, size_t size) {
    if (!g_enabled) return;
    static std::unordered_set<u64> known;
    static bool loaded = false;
    const char* const path = "work/shadercache/v4/vk-recipes.bin";
    if (!loaded) {  // what earlier runs (and the seed) recorded
        loaded = true;
        if (std::FILE* f = std::fopen(path, "rb")) {
            std::vector<u8> r(size);
            while (std::fread(r.data(), 1, size, f) == size) known.insert(recipe_fnv(r.data(), size));
            std::fclose(f);
        }
    }
    if (!known.insert(recipe_fnv(recipe, size)).second) return;
    if (std::FILE* f = std::fopen(path, "ab")) {
        std::fwrite(recipe, 1, size, f);
        std::fclose(f);
    }
}

void forget(const std::string& vs, const std::string& fs) {
    std::remove((std::string(kSourceDir) + "/" + key_name(src_key(vs, fs)) + ".glsl").c_str());
}
}  // namespace shader_store

// ================================================================ entry points
namespace gl {
#ifdef _WIN32
void set_share(void* window, void*, void* ctx) {
    g_wgl_window = static_cast<SDL_Window*>(window);
    g_wgl_ctx = static_cast<SDL_GLContext>(ctx);
}
bool shared() { return g_shared; }
bool create_context() {
    if (!g_wgl_window || !g_wgl_ctx) {
        std::fprintf(stderr, "[gl] no OpenGL context from the window (Windows needs one: not in headless mode)\n");
        return false;
    }
    if (!SDL_GL_MakeCurrent(g_wgl_window, g_wgl_ctx)) {
        std::fprintf(stderr, "[gl] renderer context: %s\n", SDL_GetError());
        return false;
    }
    g_shared = true;
    return true;
}
#else
void set_share(void* dpy, void* cfg, void* ctx) {
    g_share_dpy = static_cast<EGLDisplay>(dpy);
    g_share_cfg = static_cast<EGLConfig>(cfg);
    g_share_ctx = static_cast<EGLContext>(ctx);
}
bool shared() { return g_shared; }

bool create_context() {
    if (make_shared_context()) return true;
    // Prefer a hardware device (EGL device platform), fall back to Mesa surfaceless.
    if (epoxy_has_egl_extension(EGL_NO_DISPLAY, "EGL_EXT_device_enumeration") &&
        epoxy_has_egl_extension(EGL_NO_DISPLAY, "EGL_EXT_platform_device")) {
        EGLDeviceEXT devs[16];
        EGLint n = 0;
        eglQueryDevicesEXT(16, devs, &n);
        for (EGLint i = 0; i < n; ++i) {
            EGLDisplay d = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, devs[i], nullptr);
            if (!make_context(d)) {
                std::fprintf(stderr, "[gl] EGL device %d: no context (EGL error %#x)\n", int(i), unsigned(eglGetError()));
                continue;
            }
            const char* r = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
            if (r && !std::strstr(r, "llvmpipe")) return true;  // hardware: done
            eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        }
    }
    if (make_context(eglGetPlatformDisplayEXT(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr))) return true;
    std::fprintf(stderr, "[gl] surfaceless EGL: no context (EGL error %#x)\n", unsigned(eglGetError()));
    return false;
}
#endif  // _WIN32
}  // namespace gl

float anisotropy_setting() {
    const char* e = std::getenv("VC3_ANISOTROPIC");
    const float v = e ? float(std::atof(e)) : 1.0f;
    return std::clamp(v, 1.0f, 16.0f);
}

Device* create_gl_device() { return new GlDevice(); }

}  // namespace vc3::gpu::dev
