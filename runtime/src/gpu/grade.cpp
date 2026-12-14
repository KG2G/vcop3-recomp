#include "gpu/grade.h"

#include <atomic>
#include <cstdlib>

namespace vc3::gpu::grade {
namespace {

float env(const char* name, float def) {
    const char* e = std::getenv(name);
    return e && *e ? float(std::atof(e)) : def;
}
std::atomic<float> g_brightness{env("VC3_BRIGHTNESS", 0.0f)}, g_contrast{env("VC3_CONTRAST", 1.0f)},
    g_gamma{env("VC3_GAMMA", 1.0f)};

dev::Program g_prog;

// A triangle covering the target; texture coordinates 0..1 across it (clip y -1 = row 0), as smaa.cpp.
constexpr const char* kVs =
    "#version 450\n"
    "layout(location = 0) out vec2 vTex;\n"
    "void main() {\n"
    "    vec2 p = vec2((VERTEX_ID << 1) & 2, VERTEX_ID & 2);\n"
    "    vTex = p;\n"
    "    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
    "}\n";
constexpr const char* kFs =
    "#version 450\n"
    "layout(std140, binding = 0) uniform GradeBlock { vec4 uGrade; };  // brightness, contrast, 1 / gamma\n"
    "layout(binding = 4) uniform sampler2D src;\n"
    "layout(location = 0) in vec2 vTex;\n"
    "layout(location = 0) out vec4 oColor;\n"
    "void main() {\n"
    "    vec4 c = texture(src, vTex);\n"
    "    vec3 v = pow(clamp(c.rgb, 0.0, 1.0), vec3(uGrade.z));\n"
    "    v = (v - 0.5) * uGrade.y + 0.5 + uGrade.x;\n"
    "    oColor = vec4(clamp(v, 0.0, 1.0), c.a);\n"
    "}\n";

}  // namespace

void set(float brightness, float contrast, float gamma) {
    g_brightness = brightness;
    g_contrast = contrast > 0.0f ? contrast : 1.0f;
    g_gamma = gamma > 0.0f ? gamma : 1.0f;
}

bool enabled() { return g_brightness.load() != 0.0f || g_contrast.load() != 1.0f || g_gamma.load() != 1.0f; }

bool apply(dev::Device& d, dev::Tex src, dev::Tex dst, int w, int h) {
    if (!enabled() || w <= 0 || h <= 0) return false;
    if (!g_prog) g_prog = d.program(kVs, kFs);
    dev::Slice ubo;
    float* u = reinterpret_cast<float*>(d.stream(16, d.ubo_align(), ubo));
    if (!u) return false;
    u[0] = g_brightness.load();
    u[1] = g_contrast.load();
    u[2] = 1.0f / g_gamma.load();
    u[3] = 0.0f;
    d.set_target(dst, dev::Tex{}, w, h);
    dev::DrawCall dc;
    dc.prog = g_prog;
    dc.ubo0 = ubo;
    dc.tex[0] = src;
    dc.samp[0].min = dc.samp[0].mag = dev::kNearest;  // texel for texel
    dc.samp[0].mip = dev::kMipNone;
    dc.samp[0].wrap_u = dc.samp[0].wrap_v = dev::kClampEdge;
    dc.first = 0;
    dc.count = 3;
    return d.draw(dc);
}

}  // namespace vc3::gpu::grade
