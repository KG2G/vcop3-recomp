// Vulkan presentation: the window thread keeps its own copy of the current picture (so
// the GPU thread's display slot can be reused at once) and blits it, letterboxed, into a
// swapchain image at every present.
#include "gpu/vk_present.h"
#include "gpu/vk_device.h"
#include "pause.h"
#include "platform.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <shaderc/shaderc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>

namespace vc3::gpu::vkp {
namespace {
using dev::u64;

#define VKCHECK(x)                                                                                  \
    do {                                                                                            \
        const VkResult r_ = (x);                                                                    \
        if (r_ != VK_SUCCESS) {                                                                     \
            std::fprintf(stderr, "[vkp] %s failed: %d (%s:%d)\n", #x, int(r_), __FILE__, __LINE__); \
            std::abort();                                                                           \
        }                                                                                           \
    } while (0)

struct Img {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    int w = 0, h = 0;
};
struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* map = nullptr;
    size_t size = 0;
};

constexpr int kFrames = 2;
SDL_Window* g_window = nullptr;
bool g_active = false, g_block = true;
VkDevice g_dev = VK_NULL_HANDLE;
VkSwapchainKHR g_sc = VK_NULL_HANDLE;
VkFormat g_sc_fmt = VK_FORMAT_B8G8R8A8_UNORM;
VkExtent2D g_sc_ext{};
std::vector<VkImage> g_sc_images;
std::vector<VkSemaphore> g_done_sem;  // per swapchain image: rendering finished
VkSemaphore g_acquire_sem[kFrames] = {};
VkCommandPool g_pool = VK_NULL_HANDLE;
VkCommandBuffer g_cb[kFrames] = {};
u64 g_cb_value[kFrames] = {};
int g_frame = 0;
u64 g_value = 0;  // presenter timeline: last value submitted
bool g_need_rebuild = false;
VkPresentModeKHR g_mode = VK_PRESENT_MODE_FIFO_KHR;

Img g_pic, g_ram;  // current picture (from the GPU), guest RAM picture
bool g_show_ram = true;
Buf g_staging[kFrames];  // guest RAM uploads
Buf g_readback;
Buf g_overlay[kFrames];  // overlay colour strips
Buf g_overlay_img[kFrames];  // overlay images (custom crosshairs)
Buf g_shot;              // VC3_WINDOW_SHOT readback
Img g_half[4];           // the picture halved (high resolution scales: see present())
std::string g_shot_path;  // a capture's window shot, waiting for the next present
bool g_sc_readable = false;

// ---- When pictures reach the screen (VK_KHR_present_wait, where the driver has it), for the log. We present
// one new picture per game frame, so pictures should reach the screen ~16.7 ms apart: a longer gap means the
// screen kept showing an older picture (a hitch, judder), two close together that one was barely seen.
// Our own statistics can't see this (it happens after the present, in the compositor / driver).
std::mutex g_pw_m;                          // the waiter's use of the swapchain vs. its replacement
VkSwapchainKHR g_pw_sc = VK_NULL_HANDLE;    // (g_pw_m) the swapchain the ids belong to
std::atomic<u64> g_pw_issued{0};            // last present id handed out on g_pw_sc
u64 g_pw_next = 1;                          // (g_pw_m) the next id the waiter waits for
std::atomic<u64> g_pw_shown{0}, g_pw_late{0}, g_pw_close{0}, g_pw_worst_us{0}, g_pw_shown_all{0}, g_pw_hitch_all{0}, g_pw_close_all{0}, g_pw_long_all{0}, g_pw_fast_all{0};
std::atomic<bool> g_pw_on{false};
// VC3_TRACE_SCREEN (see the header): per present id (ring), filled before the id is published (g_pw_issued).
struct ScreenMeta { long long tick = 0, submit = 0, vb = 0; unsigned long long cnt = 0; };
ScreenMeta g_sm[4096];
ScreenMeta g_sm_pending;
std::FILE* g_sm_file = nullptr;
long long g_sm_lines = 0;
long long steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// The latest picture's on-screen time (steady clock, ns) and a running count: a clock of the display's real
// refreshes where presents follow every refresh (shown_clock).
std::atomic<long long> g_shown_ns{0};
std::atomic<unsigned long long> g_shown_count{0};
void present_waiter() {
    using Clock = std::chrono::steady_clock;
    Clock::time_point last{};
    for (;;) {
        {
            std::unique_lock lk(g_pw_m);
            if (g_pw_sc && g_pw_next <= g_pw_issued.load()) {
                const VkResult r = vkWaitForPresentKHR(g_dev, g_pw_sc, g_pw_next, 20'000'000ull);
                if (r == VK_TIMEOUT) continue;
                const u64 id = g_pw_next++;
                if (g_sm_file && g_sm_lines < 30000 && (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR)) {
                    static long long base = 0;
                    const ScreenMeta& m = g_sm[id % 4096];
                    const long long shown = steady_ns();
                    if (!base) base = m.tick ? m.tick : shown;
                    std::fprintf(g_sm_file, "%llu,%lld,%lld,%lld,%lld,%llu,%d\n", (unsigned long long)id, m.tick ? m.tick - base : 0,
                                 m.submit - base, shown - base, m.vb ? m.vb - base : 0, m.cnt, pause::active() ? 1 : 0);
                    if (++g_sm_lines % 600 == 0) std::fflush(g_sm_file);
                }
                if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
                    last = {};
                    continue;
                }
                const auto now = Clock::now();
                g_shown_ns.store(steady_ns(), std::memory_order_relaxed);
                g_shown_count.fetch_add(1, std::memory_order_release);
                if (pause::active()) {  // (the game stands still: the same picture stays up by design)
                    last = {};
                    continue;
                }
                if (last.time_since_epoch().count()) {
                    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
                    if (ms < 250) {  // (longer: a pause or a load, not a hitch)
                        ++g_pw_shown;
                        ++g_pw_shown_all;
                        if (ms > 25.0) ++g_pw_late;
                        if (ms > 42.0) ++g_pw_long_all;
                        else if (ms > 25.0) ++g_pw_hitch_all;
                        if (ms < 8.0) ++g_pw_close, ++g_pw_close_all;
                        else if (ms > 9.0 && ms < 15.2) ++g_pw_fast_all;
                        const u64 us = u64(ms * 1000);
                        if (us > g_pw_worst_us.load()) g_pw_worst_us = us;
                    }
                }
                last = now;
                continue;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));  // (caught up: the next present is due)
    }
}
// Hand the waiter a new swapchain (nullptr: none) -- ids start again at 1.
void pw_set_swapchain(VkSwapchainKHR sc) {
    if (!g_pw_on) return;
    std::lock_guard lk(g_pw_m);
    g_pw_sc = sc;
    g_pw_issued = 0;
    g_pw_next = 1;
}

// Pending for the next present: copy a device texture into g_pic.
struct Take { dev::Tex t; int w = 0, h = 0; dev::Sync ready = 0; bool on = false; } g_take;
bool g_ram_pending = false;
int g_ram_w = 0, g_ram_h = 0;

void destroy_img(Img& i) {
    if (i.img) vkDestroyImage(g_dev, i.img, nullptr);
    if (i.mem) vkFreeMemory(g_dev, i.mem, nullptr);
    i = Img{};
}
Img make_img(int w, int h) {
    Img i;
    i.w = w;
    i.h = h;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_B8G8R8A8_UNORM;
    ci.extent = {uint32_t(w), uint32_t(h), 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VKCHECK(vkCreateImage(g_dev, &ci, nullptr, &i.img));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(g_dev, i.img, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = dev::vk::memory_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VKCHECK(vkAllocateMemory(g_dev, &ai, nullptr, &i.mem));
    VKCHECK(vkBindImageMemory(g_dev, i.img, i.mem, 0));
    return i;
}
Buf make_buf(size_t size, VkBufferUsageFlags usage) {
    Buf b;
    b.size = size;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage;
    VKCHECK(vkCreateBuffer(g_dev, &ci, nullptr, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(g_dev, b.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = dev::vk::memory_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VKCHECK(vkAllocateMemory(g_dev, &ai, nullptr, &b.mem));
    VKCHECK(vkBindBufferMemory(g_dev, b.buf, b.mem, 0));
    VKCHECK(vkMapMemory(g_dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
}
void destroy_buf(Buf& b) {
    if (b.buf) vkDestroyBuffer(g_dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(g_dev, b.mem, nullptr);
    b = Buf{};
}

// Everything submitted to the queue is done. (Not vkDeviceWaitIdle: that needs every queue
// externally synchronised, but the GPU thread submits whenever it likes; it takes the queue
// mutex for each submission, so holding that makes this wait valid.)
void queue_idle() {
    auto& c = dev::vk::ctx();
    std::lock_guard lk(c.queue_m);
    vkQueueWaitIdle(c.queue);
}

void wait_presenter(u64 v) {
    if (!v) return;
    VkSemaphore s = dev::vk::presenter_timeline();
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &s;
    wi.pValues = &v;
    vkWaitSemaphores(g_dev, &wi, 5000000000ull);
}

void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
}
void global_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &di);
}

std::map<VkImage, VkImageView> g_ui_views;  // the pause menu's views of the swapchain images (go with them)
void destroy_swapchain() {
    for (auto& [img, v] : g_ui_views) vkDestroyImageView(g_dev, v, nullptr);
    g_ui_views.clear();
    pw_set_swapchain(VK_NULL_HANDLE);
    for (VkSemaphore s : g_done_sem) vkDestroySemaphore(g_dev, s, nullptr);
    g_done_sem.clear();
    g_sc_images.clear();
    if (g_sc) vkDestroySwapchainKHR(g_dev, g_sc, nullptr);
    g_sc = VK_NULL_HANDLE;
}

bool build_swapchain() {
    auto& c = dev::vk::ctx();
    queue_idle();
    VkSwapchainKHR old = g_sc;
    pw_set_swapchain(VK_NULL_HANDLE);  // (the waiter lets go of the old one first)
    for (VkSemaphore s : g_done_sem) vkDestroySemaphore(g_dev, s, nullptr);
    g_done_sem.clear();
    VkSurfaceCapabilitiesKHR caps;
    VKCHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(c.phys, c.surface, &caps));
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(g_window, &w, &h);
    if (caps.currentExtent.width != UINT32_MAX) {
        g_sc_ext = caps.currentExtent;
    } else {
        g_sc_ext = {uint32_t(std::clamp(w, int(caps.minImageExtent.width), int(caps.maxImageExtent.width))),
                    uint32_t(std::clamp(h, int(caps.minImageExtent.height), int(caps.maxImageExtent.height)))};
    }
    if (!g_sc_ext.width || !g_sc_ext.height) return false;  // minimised
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c.phys, c.surface, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(c.phys, c.surface, &n, fmts.data());
    VkSurfaceFormatKHR fmt = fmts.empty() ? VkSurfaceFormatKHR{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR} : fmts[0];
    for (const auto& f : fmts)  // UNORM like the GL window (no sRGB conversion of the picture)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            fmt = f;
            break;
        }
    g_sc_fmt = fmt.format;
    g_sc_readable = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(c.phys, c.surface, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(c.phys, c.surface, &n, modes.data());
    g_mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!g_block) {
        for (VkPresentModeKHR m : modes)
            if (m == VK_PRESENT_MODE_MAILBOX_KHR) g_mode = m;
        if (g_mode == VK_PRESENT_MODE_FIFO_KHR)
            for (VkPresentModeKHR m : modes)
                if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) g_mode = m;
    }
    // VC3_VK_MODE=fifo|mailbox|immediate (testing): this present mode for the non-waiting pacing, if the driver has it.
    if (const char* e = std::getenv("VC3_VK_MODE"); e && !g_block) {
        const VkPresentModeKHR want = !std::strcmp(e, "fifo")      ? VK_PRESENT_MODE_FIFO_KHR
                                      : !std::strcmp(e, "mailbox") ? VK_PRESENT_MODE_MAILBOX_KHR
                                                                   : VK_PRESENT_MODE_IMMEDIATE_KHR;
        for (VkPresentModeKHR m : modes)
            if (m == want) g_mode = m;
    }
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = c.surface;
    ci.minImageCount = std::max(caps.minImageCount, 3u);
#ifdef _WIN32
    // Windows, vsync (FIFO): two images, so at most one finished frame waits for the display.
    // With three, the driver queued two frames ahead (presents go through the desktop compositor
    // there): about two refreshes of extra aim lag and an uneven present rhythm (choppy).
    if (g_mode == VK_PRESENT_MODE_FIFO_KHR) ci.minImageCount = std::max(caps.minImageCount, 2u);
    // Windows, mailbox (borderless fullscreen / window with VSync: the compositor shows the newest picture):
    // four, so a moment of heavy GPU work (8x + SMAA in a cutscene) doesn't use up every image -- a present
    // then blocked for two refreshes (33-38 ms) and a picture was skipped: a visible hitch (issue #21).
    // Mailbox replaces queued pictures by newer ones, so the extra image adds no delay.
    // Six: with four, presents on some NVIDIA systems still blocked 26-46 ms now and then (a skipped picture each);
    // six was the smoothest in testing (3, 4 and 6 images compared; immediate tears, FIFO skipped far more).
    if (g_mode == VK_PRESENT_MODE_MAILBOX_KHR) ci.minImageCount = std::max(caps.minImageCount, 6u);
#endif
    // VC3_VK_IMAGES=N (testing): this many swapchain images instead.
    if (const char* e = std::getenv("VC3_VK_IMAGES"); e && std::atoi(e) >= 2) ci.minImageCount = std::max(caps.minImageCount, uint32_t(std::atoi(e)));
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
    ci.imageFormat = fmt.format;
    ci.imageColorSpace = fmt.colorSpace;
    ci.imageExtent = g_sc_ext;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |  // (the pause menu)
                    (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);  // window shots
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                                                                                        : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    ci.presentMode = g_mode;
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = old;
    VKCHECK(vkCreateSwapchainKHR(g_dev, &ci, nullptr, &g_sc));
    for (auto& [img, v] : g_ui_views) vkDestroyImageView(g_dev, v, nullptr);  // (the old images' views)
    g_ui_views.clear();
    if (old) vkDestroySwapchainKHR(g_dev, old, nullptr);
    vkGetSwapchainImagesKHR(g_dev, g_sc, &n, nullptr);
    g_sc_images.resize(n);
    vkGetSwapchainImagesKHR(g_dev, g_sc, &n, g_sc_images.data());
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    g_done_sem.resize(n);
    for (auto& s : g_done_sem) VKCHECK(vkCreateSemaphore(g_dev, &si, nullptr, &s));
    pw_set_swapchain(g_sc);
    std::fprintf(stderr, "[present] Vulkan swapchain %ux%u, %u images, %s\n", g_sc_ext.width, g_sc_ext.height, n,
                 g_mode == VK_PRESENT_MODE_FIFO_KHR ? "vsync (FIFO)" : g_mode == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" : "immediate");
    g_need_rebuild = false;
    return true;
}
}  // namespace

// ---- The pause menu on the GPU: ImGui's triangles drawn into the swapchain image (dynamic rendering, alpha
// blending, a scissor per command). The pipeline is made for the swapchain's format (again if it changes).
struct UiTex {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    uint64_t version = 0;
    int w = 0, h = 0;
};
struct UiState {
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    std::map<int, UiTex> texs;
    Buf vtx[kFrames], idx[kFrames], upload[kFrames];
    bool failed = false;
} g_ui;

std::vector<uint32_t> ui_spirv(shaderc_compiler_t sc, const char* src, shaderc_shader_kind kind, const char* name) {
    shaderc_compile_options_t o = shaderc_compile_options_initialize();
    shaderc_compile_options_set_target_env(o, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    shaderc_compilation_result_t r = shaderc_compile_into_spv(sc, src, std::strlen(src), kind, name, "main", o);
    shaderc_compile_options_release(o);
    std::vector<uint32_t> out;
    if (shaderc_result_get_compilation_status(r) == shaderc_compilation_status_success) {
        const size_t n = shaderc_result_get_length(r);
        out.resize(n / 4);
        std::memcpy(out.data(), shaderc_result_get_bytes(r), n);
    } else {
        std::fprintf(stderr, "[vkp] pause menu shader: %s\n", shaderc_result_get_error_message(r));
    }
    shaderc_result_release(r);
    return out;
}

void ui_destroy_tex(UiTex& t) {
    if (t.set) vkFreeDescriptorSets(g_dev, g_ui.pool, 1, &t.set);
    if (t.view) vkDestroyImageView(g_dev, t.view, nullptr);
    if (t.img) vkDestroyImage(g_dev, t.img, nullptr);
    if (t.mem) vkFreeMemory(g_dev, t.mem, nullptr);
    t = UiTex{};
}

bool ui_ready() {
    if (g_ui.failed) return false;
    if (g_ui.pipe && g_ui.fmt == g_sc_fmt) return true;
    if (g_ui.pipe) {  // (another swapchain format)
        queue_idle();
        vkDestroyPipeline(g_dev, g_ui.pipe, nullptr);
        g_ui.pipe = VK_NULL_HANDLE;
    }
    if (!g_ui.layout) {
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.maxLod = 0.25f;
        VKCHECK(vkCreateSampler(g_dev, &si, nullptr, &g_ui.sampler));
        VkDescriptorSetLayoutBinding b{};
        b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        b.pImmutableSamplers = &g_ui.sampler;
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 1;
        dl.pBindings = &b;
        VKCHECK(vkCreateDescriptorSetLayout(g_dev, &dl, nullptr, &g_ui.set_layout));
        VkPushConstantRange pc{VK_SHADER_STAGE_VERTEX_BIT, 0, 8};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &g_ui.set_layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pc;
        VKCHECK(vkCreatePipelineLayout(g_dev, &pl, nullptr, &g_ui.layout));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dp.maxSets = 32;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &ps;
        VKCHECK(vkCreateDescriptorPool(g_dev, &dp, nullptr, &g_ui.pool));
    }
    static const char* vs = "#version 450\n"
                            "layout(location=0) in vec2 p; layout(location=1) in vec2 t; layout(location=2) in vec4 c;\n"
                            "layout(push_constant) uniform PC { vec2 scale; } pc;\n"
                            "layout(location=0) out vec2 vt; layout(location=1) out vec4 vc;\n"
                            "void main() { vt = t; vc = c; gl_Position = vec4(p * pc.scale - 1.0, 0.0, 1.0); }\n";
    static const char* fs = "#version 450\n"
                            "layout(set=0, binding=0) uniform sampler2D tex;\n"
                            "layout(location=0) in vec2 vt; layout(location=1) in vec4 vc; layout(location=0) out vec4 o;\n"
                            "void main() { o = vc * texture(tex, vt); }\n";
    shaderc_compiler_t sc = shaderc_compiler_initialize();
    const std::vector<uint32_t> vspv = ui_spirv(sc, vs, shaderc_vertex_shader, "menu.vert"),
                                fspv = ui_spirv(sc, fs, shaderc_fragment_shader, "menu.frag");
    shaderc_compiler_release(sc);
    if (vspv.empty() || fspv.empty()) {
        g_ui.failed = true;
        return false;
    }
    VkShaderModule mods[2];
    for (int i = 0; i < 2; ++i) {
        const auto& code = i ? fspv : vspv;
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = code.size() * 4;
        mi.pCode = code.data();
        VKCHECK(vkCreateShaderModule(g_dev, &mi, nullptr, &mods[i]));
    }
    VkPipelineShaderStageCreateInfo st[2]{};
    for (int i = 0; i < 2; ++i) {
        st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
        st[i].module = mods[i];
        st[i].pName = "main";
    }
    VkVertexInputBindingDescription vb{0, sizeof(dev::UiVert), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription va[3] = {{0, 0, VK_FORMAT_R32G32_SFLOAT, uint32_t(offsetof(dev::UiVert, x))},
                                               {1, 0, VK_FORMAT_R32G32_SFLOAT, uint32_t(offsetof(dev::UiVert, u))},
                                               {2, 0, VK_FORMAT_R8G8B8A8_UNORM, uint32_t(offsetof(dev::UiVert, col))}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vb;
    vi.vertexAttributeDescriptionCount = 3;
    vi.pVertexAttributeDescriptions = va;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState ba{};
    ba.blendEnable = VK_TRUE;
    ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    ba.colorBlendOp = VK_BLEND_OP_ADD;
    ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    ba.alphaBlendOp = VK_BLEND_OP_ADD;
    ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &ba;
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &g_sc_fmt;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.pNext = &ri;
    gi.stageCount = 2;
    gi.pStages = st;
    gi.pVertexInputState = &vi;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &ds;
    gi.layout = g_ui.layout;
    const VkResult r = vkCreateGraphicsPipelines(g_dev, VK_NULL_HANDLE, 1, &gi, nullptr, &g_ui.pipe);
    for (VkShaderModule m : mods) vkDestroyShaderModule(g_dev, m, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "[vkp] pause menu pipeline failed: %d\n", int(r));
        g_ui.failed = true;
        return false;
    }
    g_ui.fmt = g_sc_fmt;
    return true;
}

// Records the menu's drawing into cb: textures uploaded first, then one rendering pass over the swapchain image
// (which is in TRANSFER_DST_OPTIMAL before and after).
void ui_record(VkCommandBuffer cb, int f, VkImage sc, const dev::UiDraw& ui) {
    if (ui.vtx.empty() || ui.idx.empty() || !ui_ready()) return;
    // Textures: new or changed ones uploaded through this frame's buffer; ones the menu dropped freed.
    size_t need = 0;
    for (const auto& t : ui.textures)
        if (auto it = g_ui.texs.find(t->id); it == g_ui.texs.end() || it->second.version != t->version) need += t->px.size() * 4;
    bool idle = false;
    auto make_idle = [&] {
        if (!idle) queue_idle(), idle = true;
    };
    for (auto it = g_ui.texs.begin(); it != g_ui.texs.end();) {
        bool used = false;
        for (const auto& t : ui.textures) used |= t->id == it->first;
        if (used) { ++it; continue; }
        make_idle();  // (an earlier frame may still read it)
        ui_destroy_tex(it->second);
        it = g_ui.texs.erase(it);
    }
    if (need) {
        if (g_ui.upload[f].size < need) {
            destroy_buf(g_ui.upload[f]);
            g_ui.upload[f] = make_buf(need, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
        size_t off = 0;
        for (const auto& t : ui.textures) {
            UiTex& ut = g_ui.texs[t->id];
            if (ut.img && ut.version == t->version) continue;
            if (ut.img) make_idle(), ui_destroy_tex(ut);
            ut.w = t->w, ut.h = t->h;
            VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ci.extent = {uint32_t(t->w), uint32_t(t->h), 1};
            ci.mipLevels = ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            VKCHECK(vkCreateImage(g_dev, &ci, nullptr, &ut.img));
            VkMemoryRequirements mr;
            vkGetImageMemoryRequirements(g_dev, ut.img, &mr);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = mr.size;
            ai.memoryTypeIndex = dev::vk::memory_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VKCHECK(vkAllocateMemory(g_dev, &ai, nullptr, &ut.mem));
            VKCHECK(vkBindImageMemory(g_dev, ut.img, ut.mem, 0));
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = ut.img;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VKCHECK(vkCreateImageView(g_dev, &vi, nullptr, &ut.view));
            VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            da.descriptorPool = g_ui.pool;
            da.descriptorSetCount = 1;
            da.pSetLayouts = &g_ui.set_layout;
            VKCHECK(vkAllocateDescriptorSets(g_dev, &da, &ut.set));
            VkDescriptorImageInfo ii{VK_NULL_HANDLE, ut.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = ut.set;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &ii;
            vkUpdateDescriptorSets(g_dev, 1, &w, 0, nullptr);
            std::memcpy(static_cast<char*>(g_ui.upload[f].map) + off, t->px.data(), t->px.size() * 4);
            barrier(cb, ut.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy rc{};
            rc.bufferOffset = off;
            rc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            rc.imageExtent = {uint32_t(t->w), uint32_t(t->h), 1};
            vkCmdCopyBufferToImage(cb, g_ui.upload[f].buf, ut.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rc);
            barrier(cb, ut.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            ut.version = t->version;
            off += t->px.size() * 4;
        }
    }
    // Vertices and indices: this frame's buffers (free again: its previous submission is done).
    const size_t vbytes = ui.vtx.size() * sizeof(dev::UiVert), ibytes = (ui.idx.size() * 2 + 3) & ~size_t(3);
    if (g_ui.vtx[f].size < vbytes) {
        destroy_buf(g_ui.vtx[f]);
        g_ui.vtx[f] = make_buf(vbytes * 2, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    }
    if (g_ui.idx[f].size < ibytes) {
        destroy_buf(g_ui.idx[f]);
        g_ui.idx[f] = make_buf(ibytes * 2, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    }
    std::memcpy(g_ui.vtx[f].map, ui.vtx.data(), vbytes);
    std::memcpy(g_ui.idx[f].map, ui.idx.data(), ui.idx.size() * 2);
    barrier(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = sc;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = g_sc_fmt;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView& view = g_ui_views[sc];
    if (!view) VKCHECK(vkCreateImageView(g_dev, &vci, nullptr, &view));
    ca.imageView = view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, g_sc_ext};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ui.pipe);
    const VkViewport vpt{0, 0, float(g_sc_ext.width), float(g_sc_ext.height), 0, 1};
    vkCmdSetViewport(cb, 0, 1, &vpt);
    const float scale[2] = {2.0f / float(g_sc_ext.width), 2.0f / float(g_sc_ext.height)};
    vkCmdPushConstants(cb, g_ui.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof scale, scale);
    const VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &g_ui.vtx[f].buf, &zero);
    vkCmdBindIndexBuffer(cb, g_ui.idx[f].buf, 0, VK_INDEX_TYPE_UINT16);
    VkDescriptorSet bound = VK_NULL_HANDLE;
    for (const dev::UiCmd& c : ui.cmds) {
        const auto it = g_ui.texs.find(c.tex);
        if (it == g_ui.texs.end() || !it->second.set) continue;
        const int x0 = std::max(0, int(c.clip[0])), y0 = std::max(0, int(c.clip[1]));
        const int x1 = std::min(int(g_sc_ext.width), int(std::ceil(c.clip[2]))), y1 = std::min(int(g_sc_ext.height), int(std::ceil(c.clip[3])));
        if (x1 <= x0 || y1 <= y0) continue;
        const VkRect2D sr{{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}};
        vkCmdSetScissor(cb, 0, 1, &sr);
        if (bound != it->second.set) {
            bound = it->second.set;
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ui.layout, 0, 1, &bound, 0, nullptr);
        }
        vkCmdDrawIndexed(cb, c.idx_count, 1, c.idx_off, int32_t(c.vtx_off), 0);
    }
    vkCmdEndRendering(cb);
    barrier(cb, sc, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
}


bool init(SDL_Window* window) {
    auto& c = dev::vk::ctx();
    if (!dev::vk::init(window) || !c.surface || !c.swapchain) return false;
    g_window = window;
    g_dev = c.device;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = c.queue_family;
    VKCHECK(vkCreateCommandPool(g_dev, &pci, nullptr, &g_pool));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = g_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = kFrames;
    VKCHECK(vkAllocateCommandBuffers(g_dev, &ai, g_cb));
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (auto& s : g_acquire_sem) VKCHECK(vkCreateSemaphore(g_dev, &si, nullptr, &s));
    for (auto& b : g_staging) b = make_buf(640 * 480 * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    g_ram = make_img(640, 480);
    g_show_ram = true;
    if (c.present_wait) {
        if (screen_trace_on() && !g_sm_file) {
            g_sm_file = std::fopen("vc3.screen.csv", "w");
            if (g_sm_file) std::fprintf(g_sm_file, "id,tick_ns,submit_ns,shown_ns,dwm_vblank_ns,dwm_count,paused\n");
        }
        g_pw_on = true;
        std::thread(present_waiter).detach();
    }
    if (!build_swapchain()) g_need_rebuild = true;
    g_active = true;
    return true;
}

bool active() { return g_active; }
bool shown_clock(long long& ns, unsigned long long& count) {
    count = g_shown_count.load(std::memory_order_acquire);
    ns = g_shown_ns.load(std::memory_order_relaxed);
    return g_pw_on && count > 0;
}

bool screen_trace_on() {
    static const bool on = std::getenv("VC3_TRACE_SCREEN") != nullptr;
    return on;
}
void note_screen_meta(long long tick_ns, long long vblank_ns, unsigned long long refresh_count) {
    g_sm_pending.tick = tick_ns;
    g_sm_pending.vb = vblank_ns;
    g_sm_pending.cnt = refresh_count;
}
bool display_totals(DisplayTotals& t) {
    if (!g_pw_on) return false;
    t.shown = g_pw_shown_all.load();
    t.hitch = g_pw_hitch_all.load();
    t.close = g_pw_close_all.load();
    t.long_gap = g_pw_long_all.load();
    t.fast = g_pw_fast_all.load();
    return true;
}
bool take_display_stats(unsigned long long& shown, unsigned long long& late, unsigned long long& close, double& worst_ms) {
    if (!g_pw_on) return false;
    shown = g_pw_shown.exchange(0);
    late = g_pw_late.exchange(0);
    close = g_pw_close.exchange(0);
    worst_ms = double(g_pw_worst_us.exchange(0)) / 1000.0;
    return true;
}

// Windows: after a fullscreen switch the presentation stayed jumpy until a restart (the swapchain was
// rebuilt on the same surface, handed the old one: the driver kept how it had been showing that
// surface's frames -- through the compositor or straight to the display -- for the other mode). A
// fresh surface and a swapchain built without the old one is what a restart does.
void reset_surface() {
    if (!g_active) return;
    auto& c = dev::vk::ctx();
    queue_idle();
    destroy_swapchain();
    if (c.surface) vkDestroySurfaceKHR(c.instance, c.surface, nullptr);
    c.surface = VK_NULL_HANDLE;
    if (!SDL_Vulkan_CreateSurface(g_window, c.instance, nullptr, &c.surface)) {
        std::fprintf(stderr, "[present] Vulkan surface: %s\n", SDL_GetError());
        return;
    }
    VkBool32 ok = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(c.phys, c.queue_family, c.surface, &ok);
    if (!ok) std::fprintf(stderr, "[present] the new Vulkan surface can't be presented to\n");
    g_need_rebuild = true;
    std::fprintf(stderr, "[present] Vulkan surface recreated\n");
}

void set_vsync(bool block) {
    if (block == g_block) return;
    g_block = block;
    g_need_rebuild = true;
}

dev::Sync take_texture(dev::Tex t, int w, int h, dev::Sync ready) {
    g_take = {t, w, h, ready, true};
    g_show_ram = false;
    return dev::Sync((g_value + 1) | dev::vk::kPresenterBit);  // the next present's submission
}

void take_ram(const void* bgra, int w, int h) {
    wait_presenter(g_cb_value[g_frame]);  // the staging buffer's last upload is done
    std::memcpy(g_staging[g_frame].map, bgra, size_t(w) * size_t(h) * 4);
    g_ram_pending = true;
    g_ram_w = w;
    g_ram_h = h;
    g_show_ram = true;
}

// Copies a picture the GPU thread handed over (take_texture) and signals the presenter
// timeline value promised for it, without a swapchain image: used when a present can't
// happen (swapchain being rebuilt, window minimised). The GPU thread waits for that value
// before reusing the display slot, so it must always come.
void submit_without_present() {
    if (!g_take.on && !g_ram_pending) return;
    const int f = g_frame;
    wait_presenter(g_cb_value[f]);
    VkCommandBuffer cb = g_cb[f];
    VKCHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHECK(vkBeginCommandBuffer(cb, &bi));
    global_barrier(cb);
    std::vector<VkSemaphoreSubmitInfo> waits;
    if (g_ram_pending) {
        if (!g_ram.img || g_ram.w != g_ram_w || g_ram.h != g_ram_h) {
            queue_idle();
            destroy_img(g_ram);
            g_ram = make_img(g_ram_w, g_ram_h);
        }
        barrier(cb, g_ram.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {uint32_t(g_ram_w), uint32_t(g_ram_h), 1};
        vkCmdCopyBufferToImage(cb, g_staging[f].buf, g_ram.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        g_ram_pending = false;
    }
    if (g_take.on) {
        if (!g_pic.img || g_pic.w != g_take.w || g_pic.h != g_take.h) {
            queue_idle();
            destroy_img(g_pic);
            g_pic = make_img(g_take.w, g_take.h);
        }
        barrier(cb, g_pic.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkImageCopy c{};
        c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.extent = {uint32_t(g_take.w), uint32_t(g_take.h), 1};
        vkCmdCopyImage(cb, dev::vk::image_of(g_take.t), VK_IMAGE_LAYOUT_GENERAL, g_pic.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        if (g_take.ready && !(g_take.ready & dev::vk::kPresenterBit)) {
            VkSemaphoreSubmitInfo gw{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            gw.semaphore = dev::vk::gpu_timeline();
            gw.value = g_take.ready;
            gw.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            waits.push_back(gw);
        }
        g_take.on = false;
    }
    VKCHECK(vkEndCommandBuffer(cb));
    const u64 value = ++g_value;
    g_cb_value[f] = value;
    VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    sig.semaphore = dev::vk::presenter_timeline();
    sig.value = value;
    sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cb;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = uint32_t(waits.size());
    si.pWaitSemaphoreInfos = waits.data();
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &sig;
    {
        auto& c = dev::vk::ctx();
        std::lock_guard lk(c.queue_m);
        VKCHECK(vkQueueSubmit2(c.queue, 1, &si, VK_NULL_HANDLE));
    }
    dev::vk::presenter_submitted(value);
    g_frame = (g_frame + 1) % kFrames;
}

void request_shot(const std::string& path) { g_shot_path = path; }
long long g_not_before = 0, g_ready_ns = 0;  // (present thread)
void set_present_not_before(long long ns) { g_not_before = ns; }
long long present_ready_ns() { return g_ready_ns; }

void present(float x, float y, float pw, float ph, const std::vector<dev::OverlayRect>& overlay,
             const std::vector<dev::OverlayImage>& images, const dev::UiDraw* ui) {
    if (!g_active) return;
    int ww = 0, wh = 0;
    SDL_GetWindowSizeInPixels(g_window, &ww, &wh);
    if (!g_sc || g_need_rebuild || int(g_sc_ext.width) != ww || int(g_sc_ext.height) != wh) {
        if (!build_swapchain()) return submit_without_present();
    }
    const int f = g_frame;
    wait_presenter(g_cb_value[f]);  // this frame's command buffer is free again
    uint32_t idx = 0;
    VkResult r = vkAcquireNextImageKHR(g_dev, g_sc, 1000000000ull, g_acquire_sem[f], VK_NULL_HANDLE, &idx);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        g_need_rebuild = true;
        return submit_without_present();
    }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return submit_without_present();
    VkCommandBuffer cb = g_cb[f];
    VKCHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHECK(vkBeginCommandBuffer(cb, &bi));
    global_barrier(cb);  // after everything submitted before (the GPU thread's frame included)
    // New pictures into our own images.
    if (g_ram_pending) {
        if (!g_ram.img || g_ram.w != g_ram_w || g_ram.h != g_ram_h) {
            queue_idle();
            destroy_img(g_ram);
            g_ram = make_img(g_ram_w, g_ram_h);
        }
        barrier(cb, g_ram.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {uint32_t(g_ram_w), uint32_t(g_ram_h), 1};
        vkCmdCopyBufferToImage(cb, g_staging[f].buf, g_ram.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        g_ram_pending = false;
    }
    std::vector<VkSemaphoreSubmitInfo> waits;
    VkSemaphoreSubmitInfo aw{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    aw.semaphore = g_acquire_sem[f];
    aw.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    waits.push_back(aw);
    if (g_take.on) {
        if (!g_pic.img || g_pic.w != g_take.w || g_pic.h != g_take.h) {
            queue_idle();
            destroy_img(g_pic);
            g_pic = make_img(g_take.w, g_take.h);
        }
        barrier(cb, g_pic.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkImageCopy c{};
        c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.extent = {uint32_t(g_take.w), uint32_t(g_take.h), 1};
        vkCmdCopyImage(cb, dev::vk::image_of(g_take.t), VK_IMAGE_LAYOUT_GENERAL, g_pic.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        if (g_take.ready && !(g_take.ready & dev::vk::kPresenterBit)) {
            VkSemaphoreSubmitInfo gw{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            gw.semaphore = dev::vk::gpu_timeline();
            gw.value = g_take.ready;
            gw.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            waits.push_back(gw);
        }
        g_take.on = false;
    }
    global_barrier(cb);
    // Into the swapchain image: black, then the picture letterboxed.
    VkImage sc = g_sc_images[idx];
    barrier(cb, sc, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearColorValue black{};
    black.float32[3] = 1.0f;
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
    const Img* srcp = g_show_ram ? &g_ram : &g_pic;
    if (srcp->img) {
        // A picture over twice the window's size (a high resolution scale): halved first, each step a 2:1
        // linear blit = the average of every 2x2 block, until under twice the size. A single linear blit
        // from far larger read only ~4 of the pixels under each window pixel, so thin bars and fine
        // texture detail shimmered as the camera moved -- more the higher the scale (issue #3 at 8x).
        // VC3_NO_HALVING=1: the single blit (testing).
        static const bool no_halving = std::getenv("VC3_NO_HALVING") != nullptr;
        for (int i = 0; !no_halving && i < 4 && srcp->w >= 2 * int(pw) && srcp->h >= 2 * int(ph) && srcp->w >= 4 && srcp->h >= 4; ++i) {
            Img& half = g_half[i];
            if (!half.img || half.w != srcp->w / 2 || half.h != srcp->h / 2) {
                queue_idle();
                destroy_img(half);
                half = make_img(srcp->w / 2, srcp->h / 2);
            }
            global_barrier(cb);
            barrier(cb, half.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            VkImageBlit hb{};
            hb.srcSubresource = hb.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            hb.srcOffsets[1] = {half.w * 2, half.h * 2, 1};
            hb.dstOffsets[1] = {half.w, half.h, 1};
            vkCmdBlitImage(cb, srcp->img, VK_IMAGE_LAYOUT_GENERAL, half.img, VK_IMAGE_LAYOUT_GENERAL, 1, &hb, VK_FILTER_LINEAR);
            srcp = &half;
        }
        const Img& src = *srcp;
        global_barrier(cb);
        VkImageBlit b{};
        b.srcSubresource = b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        b.srcOffsets[1] = {src.w, src.h, 1};
        b.dstOffsets[0] = {int(x), int(y), 0};
        b.dstOffsets[1] = {int(x + pw), int(y + ph), 1};
        vkCmdBlitImage(cb, src.img, VK_IMAGE_LAYOUT_GENERAL, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, VK_FILTER_LINEAR);
    }
    // Overlay (crosshairs, Sinden border): each rectangle copied from a strip of its colour,
    // as many rows at a time as the strip holds.
    if (!overlay.empty()) {
        global_barrier(cb);
        constexpr uint32_t kPx = 16384;  // pixels per colour strip (>= any window width)
        const size_t need = overlay.size() * kPx * 4;
        if (g_overlay[f].size < need) {
            destroy_buf(g_overlay[f]);
            g_overlay[f] = make_buf(need, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
        const bool rgba = g_sc_fmt == VK_FORMAT_R8G8B8A8_UNORM || g_sc_fmt == VK_FORMAT_R8G8B8A8_SRGB;
        auto* px = static_cast<uint32_t*>(g_overlay[f].map);
        std::vector<VkBufferImageCopy> regions;
        for (size_t i = 0; i < overlay.size(); ++i) {
            const dev::OverlayRect& r = overlay[i];
            const int x0 = std::max(0, r.x), y0 = std::max(0, r.y);
            const int x1 = std::min(int(g_sc_ext.width), r.x + r.w), y1 = std::min(int(g_sc_ext.height), r.y + r.h);
            if (x1 <= x0 || y1 <= y0 || uint32_t(x1 - x0) > kPx) continue;
            const uint32_t c = rgba ? (0xFF000000u | uint32_t(r.b) << 16 | uint32_t(r.g) << 8 | r.r)
                                    : (0xFF000000u | uint32_t(r.r) << 16 | uint32_t(r.g) << 8 | r.b);
            std::fill_n(px + i * kPx, kPx, c);
            const int rows = int(kPx / uint32_t(x1 - x0));
            for (int yy = y0; yy < y1; yy += rows) {
                VkBufferImageCopy rc{};
                rc.bufferOffset = i * kPx * 4;
                rc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                rc.imageOffset = {x0, yy, 0};
                rc.imageExtent = {uint32_t(x1 - x0), uint32_t(std::min(rows, y1 - yy)), 1};
                regions.push_back(rc);
            }
        }
        if (!regions.empty())
            vkCmdCopyBufferToImage(cb, g_overlay[f].buf, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(regions.size()),
                                   regions.data());
    }
    // Custom crosshair images: their pixels in a buffer, each run of drawn pixels in a row copied
    // into the window (no blending in this copy-only path: see crosshair_image.h).
    if (!images.empty()) {
        global_barrier(cb);
        size_t need = 0;
        for (const auto& im : images) need += size_t(im.w) * size_t(im.h) * 4;
        if (g_overlay_img[f].size < need) {
            destroy_buf(g_overlay_img[f]);
            g_overlay_img[f] = make_buf(need, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
        const bool rgba = g_sc_fmt == VK_FORMAT_R8G8B8A8_UNORM || g_sc_fmt == VK_FORMAT_R8G8B8A8_SRGB;
        auto* px = static_cast<uint32_t*>(g_overlay_img[f].map);
        std::vector<VkBufferImageCopy> regions;
        size_t base = 0;
        const int sw = int(g_sc_ext.width), sh = int(g_sc_ext.height);
        for (const auto& im : images) {
            const size_t n = size_t(im.w) * size_t(im.h);
            for (size_t i = 0; i < n; ++i) {
                const uint32_t c = im.px[i];  // 0xAARRGGBB = B,G,R,A bytes (BGRA swapchains)
                px[base + i] = rgba ? ((c & 0xFF00FF00u) | (c & 0xFFu) << 16 | (c >> 16 & 0xFFu)) : c;
            }
            for (int row = 0; row < im.h; ++row) {
                const int wy = im.y + row;
                if (wy < 0 || wy >= sh) continue;
                const uint32_t* line = im.px + size_t(row) * size_t(im.w);
                for (int x0 = 0; x0 < im.w;) {
                    if (!(line[x0] >> 24)) { ++x0; continue; }
                    int x1 = x0;
                    while (x1 < im.w && (line[x1] >> 24)) ++x1;
                    const int a = std::max(x0, -im.x), b = std::min(x1, sw - im.x);  // clip to the window
                    if (b > a) {
                        VkBufferImageCopy rc{};
                        rc.bufferOffset = (base + size_t(row) * size_t(im.w) + size_t(a)) * 4;
                        rc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        rc.imageOffset = {im.x + a, wy, 0};
                        rc.imageExtent = {uint32_t(b - a), 1, 1};
                        regions.push_back(rc);
                    }
                    x0 = x1;
                }
            }
            base += n;
        }
        if (!regions.empty())
            vkCmdCopyBufferToImage(cb, g_overlay_img[f].buf, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(regions.size()),
                                   regions.data());
    }
    if (ui) {
        global_barrier(cb);
        ui_record(cb, f, sc, *ui);
    }
    // VC3_WINDOW_SHOT=N (testing): what the window shows at the N-th present, to
    // work/window_shot.ppm (the GL path's equivalent counts guest vblanks).
    static const long shot_at = [] {
        const char* e = std::getenv("VC3_WINDOW_SHOT");
        return e && !std::strchr(e, ':') ? std::atol(e) : -1;
    }();
    static long presents = 0;
    const bool shot = ((shot_at >= 0 && presents++ == shot_at) || !g_shot_path.empty()) && g_sc_readable;
    const std::string shot_path = g_shot_path.empty() ? "work/window_shot.ppm" : g_shot_path;
    g_shot_path.clear();
    if (shot) {
        destroy_buf(g_shot);
        g_shot = make_buf(size_t(g_sc_ext.width) * g_sc_ext.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        barrier(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy rc{};
        rc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rc.imageExtent = {g_sc_ext.width, g_sc_ext.height, 1};
        vkCmdCopyImageToBuffer(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_shot.buf, 1, &rc);
        barrier(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    } else
        barrier(cb, sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    VKCHECK(vkEndCommandBuffer(cb));
    const u64 value = ++g_value;
    g_cb_value[f] = value;
    VkSemaphoreSubmitInfo sig[2]{};
    sig[0].sType = sig[1].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    sig[0].semaphore = g_done_sem[idx];
    sig[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    sig[1].semaphore = dev::vk::presenter_timeline();
    sig[1].value = value;
    sig[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cb;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = uint32_t(waits.size());
    si.pWaitSemaphoreInfos = waits.data();
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 2;
    si.pSignalSemaphoreInfos = sig;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &g_done_sem[idx];
    pi.swapchainCount = 1;
    pi.pSwapchains = &g_sc;
    pi.pImageIndices = &idx;
    VkPresentIdKHR pid{VK_STRUCTURE_TYPE_PRESENT_ID_KHR};
    u64 present_id = 0;
    if (g_pw_on) {
        present_id = g_pw_issued.load() + 1;
        pid.swapchainCount = 1;
        pid.pPresentIds = &present_id;
        pi.pNext = &pid;
    }
    g_ready_ns = steady_ns();
    if (g_not_before > g_ready_ns)
        platform::sleep_until(std::chrono::steady_clock::time_point(std::chrono::nanoseconds(g_not_before)));
    g_not_before = 0;
    {
        auto& c = dev::vk::ctx();
        std::lock_guard lk(c.queue_m);
        VKCHECK(vkQueueSubmit2(c.queue, 1, &si, VK_NULL_HANDLE));
        r = vkQueuePresentKHR(c.queue, &pi);
    }
    dev::vk::presenter_submitted(value);
    if (present_id && (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR)) {
        if (g_sm_file) {
            ScreenMeta m = g_sm_pending;
            m.submit = steady_ns();
            g_sm[present_id % 4096] = m;
        }
        g_pw_issued = present_id;
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) g_need_rebuild = true;
    g_frame = (g_frame + 1) % kFrames;
    if (shot) {
        wait_presenter(value);
        const bool rgba = g_sc_fmt == VK_FORMAT_R8G8B8A8_UNORM || g_sc_fmt == VK_FORMAT_R8G8B8A8_SRGB;
        const auto* p = static_cast<const uint8_t*>(g_shot.map);
        if (std::FILE* fp = std::fopen(shot_path.c_str(), "wb")) {
            std::fprintf(fp, "P6\n%u %u\n255\n", g_sc_ext.width, g_sc_ext.height);
            for (size_t i = 0; i < size_t(g_sc_ext.width) * g_sc_ext.height; ++i) {
                const uint8_t rgb[3] = {p[i * 4 + (rgba ? 0 : 2)], p[i * 4 + 1], p[i * 4 + (rgba ? 2 : 0)]};
                std::fwrite(rgb, 1, 3, fp);
            }
            std::fclose(fp);
        }
        std::fprintf(stderr, "[present] wrote %s (%ux%u, Vulkan)\n", shot_path.c_str(), g_sc_ext.width, g_sc_ext.height);
    }
}

bool read_picture(std::vector<uint8_t>& bgra, int& w, int& h) {
    const Img& src = g_show_ram ? g_ram : g_pic;
    if (!src.img) return false;
    w = src.w;
    h = src.h;
    const size_t bytes = size_t(w) * size_t(h) * 4;
    if (g_readback.size < bytes) {
        destroy_buf(g_readback);
        g_readback = make_buf(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    }
    queue_idle();
    VkCommandBuffer cb = g_cb[g_frame];
    VKCHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VKCHECK(vkBeginCommandBuffer(cb, &bi));
    global_barrier(cb);
    VkBufferImageCopy c{};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.imageExtent = {uint32_t(w), uint32_t(h), 1};
    vkCmdCopyImageToBuffer(cb, src.img, VK_IMAGE_LAYOUT_GENERAL, g_readback.buf, 1, &c);
    VKCHECK(vkEndCommandBuffer(cb));
    const u64 value = ++g_value;
    g_cb_value[g_frame] = value;
    VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    sig.semaphore = dev::vk::presenter_timeline();
    sig.value = value;
    sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cb;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &sig;
    {
        auto& ctx = dev::vk::ctx();
        std::lock_guard lk(ctx.queue_m);
        VKCHECK(vkQueueSubmit2(ctx.queue, 1, &si, VK_NULL_HANDLE));
    }
    dev::vk::presenter_submitted(value);
    wait_presenter(value);
    bgra.resize(bytes);
    std::memcpy(bgra.data(), g_readback.map, bytes);
    return true;
}

void shutdown() {
    if (!g_active) return;
    queue_idle();
    destroy_swapchain();
    destroy_img(g_pic);
    destroy_img(g_ram);
    for (Img& h : g_half) destroy_img(h);
    for (auto& b : g_staging) destroy_buf(b);
    destroy_buf(g_readback);
    for (auto& b : g_overlay) destroy_buf(b);
    for (auto& b : g_overlay_img) destroy_buf(b);
    destroy_buf(g_shot);
    for (auto& [id, t] : g_ui.texs) ui_destroy_tex(t);
    for (int i = 0; i < kFrames; ++i) destroy_buf(g_ui.vtx[i]), destroy_buf(g_ui.idx[i]), destroy_buf(g_ui.upload[i]);
    if (g_ui.pipe) vkDestroyPipeline(g_dev, g_ui.pipe, nullptr);
    if (g_ui.pool) vkDestroyDescriptorPool(g_dev, g_ui.pool, nullptr);
    if (g_ui.layout) vkDestroyPipelineLayout(g_dev, g_ui.layout, nullptr);
    if (g_ui.set_layout) vkDestroyDescriptorSetLayout(g_dev, g_ui.set_layout, nullptr);
    if (g_ui.sampler) vkDestroySampler(g_dev, g_ui.sampler, nullptr);
    g_ui = UiState{};
    g_active = false;
}

}  // namespace vc3::gpu::vkp
