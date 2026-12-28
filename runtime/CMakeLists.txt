find_package(SDL3 CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(EPOXY REQUIRED IMPORTED_TARGET epoxy)

# Generated code from vc3recomp. Re-run cmake after regenerating.
file(GLOB VC3_GENERATED CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/generated/*.cpp)
if(NOT VC3_GENERATED)
  message(STATUS "vc3: generated/ is empty — linking stub (run vc3recomp first)")
  set(VC3_GENERATED src/generated_stub.cpp)
endif()

add_library(vc3_imgui STATIC
  ${imgui_SOURCE_DIR}/imgui.cpp ${imgui_SOURCE_DIR}/imgui_draw.cpp ${imgui_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp ${imgui_SOURCE_DIR}/backends/imgui_impl_sdlrenderer3.cpp)
target_include_directories(vc3_imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(vc3_imgui PUBLIC SDL3::SDL3)

add_library(vc3_runtime STATIC
  src/memory.cpp
  src/settings.cpp
  src/launcher.cpp
  src/updater.cpp
  src/install.cpp
  src/dispatch.cpp
  src/loader.cpp
  src/scheduler.cpp
  src/det.cpp
  src/netplay.cpp
  src/profiler.cpp
  src/hooks.cpp
  src/game_state.cpp
  src/mmio.cpp
  src/kernel/kernel.cpp
  src/kernel/objects.cpp
  src/kernel/ps.cpp
  src/kernel/mm.cpp
  src/kernel/ke.cpp
  src/kernel/clock_trace.cpp
  src/kernel/rtl.cpp
  src/kernel/misc.cpp
  src/kernel/io.cpp
  src/gpu/nv2a.cpp
  src/gpu/pgraph.cpp
  src/gpu/gl_backend.cpp
  src/gpu/frame_match.cpp
  src/gpu/gl_device.cpp
  src/io/jvs.cpp
  src/io/input.cpp
  src/io/ohci.cpp
  src/io/usb.cpp
  src/io/baseboard.cpp
  src/io/outputs.cpp
  src/io/reaper.cpp
  src/gpu/timed_device.cpp
  src/io/mediaboard.cpp
  src/audio/apu.cpp
  src/audio/aci.cpp
  src/hwwatch.cpp
  src/platform.cpp
  src/privacy.cpp
  src/log.cpp)
target_include_directories(vc3_runtime PUBLIC include PRIVATE src)
target_compile_definitions(vc3_runtime PRIVATE VC3_VERSION="${PROJECT_VERSION}")

# Vulkan renderer (VC3_RENDERER=vulkan): needs the Vulkan headers and shaderc (GLSL -> SPIR-V).
find_package(Vulkan QUIET)
# Release builds link shaderc statically (shaderc_combined, VC3_STATIC_SHADERC=ON).
option(VC3_STATIC_SHADERC "Link shaderc statically (shaderc_combined)" OFF)
if(VC3_STATIC_SHADERC)
  pkg_check_modules(SHADERC IMPORTED_TARGET shaderc_combined)
else()
  pkg_check_modules(SHADERC IMPORTED_TARGET shaderc)
endif()
if(Vulkan_FOUND AND SHADERC_FOUND)
  target_sources(vc3_runtime PRIVATE src/gpu/vk_device.cpp src/gpu/vk_present.cpp ${volk_SOURCE_DIR}/volk.c)
  target_include_directories(vc3_runtime PRIVATE ${volk_SOURCE_DIR})
  # Vulkan structs are written as `VkXxx info{sType}` with the rest zero: not a mistake here.
  set_source_files_properties(src/gpu/vk_device.cpp src/gpu/vk_present.cpp PROPERTIES COMPILE_OPTIONS
                              "-Wno-missing-field-initializers")
  # Vulkan functions are volk's pointers, loaded at runtime (no import from the Vulkan loader).
  target_compile_definitions(vc3_runtime PRIVATE VC3_HAVE_VULKAN=1 VK_NO_PROTOTYPES=1)
  target_link_libraries(vc3_runtime PUBLIC Vulkan::Headers PkgConfig::SHADERC ${CMAKE_DL_LIBS})
  message(STATUS "vc3: Vulkan renderer enabled")
else()
  target_sources(vc3_runtime PRIVATE src/gpu/vk_device_stub.cpp)
  message(STATUS "vc3: Vulkan headers or shaderc not found - building without the Vulkan renderer")
endif()
target_link_libraries(vc3_runtime PUBLIC vc3_common SDL3::SDL3 Zydis PkgConfig::EPOXY vc3_imgui miniz chdr-static vc3_portable_libm)

# SMAA: SMAA.hlsl embedded as a string (chunks of adjacent raw literals: MSVC limits each
# literal's length), the lookup tables included from the checkout.
file(READ ${smaa_SOURCE_DIR}/SMAA.hlsl VC3_SMAA_SRC)
string(LENGTH "${VC3_SMAA_SRC}" VC3_SMAA_LEN)
set(VC3_SMAA_INC "// Generated from SMAA.hlsl (runtime/CMakeLists.txt).\nstatic const char kSmaaHlsl[] =\n")
set(VC3_SMAA_POS 0)
while(VC3_SMAA_POS LESS VC3_SMAA_LEN)
  string(SUBSTRING "${VC3_SMAA_SRC}" ${VC3_SMAA_POS} 8000 VC3_SMAA_CHUNK)
  string(APPEND VC3_SMAA_INC "R\"SMAA(${VC3_SMAA_CHUNK})SMAA\"\n")
  math(EXPR VC3_SMAA_POS "${VC3_SMAA_POS} + 8000")
endwhile()
string(APPEND VC3_SMAA_INC ";\n")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/smaa/smaa_hlsl.inc "${VC3_SMAA_INC}")
target_sources(vc3_runtime PRIVATE src/gpu/smaa.cpp src/gpu/grade.cpp src/gpu/crosshair_image.cpp src/pause.cpp src/pause_menu.cpp src/subtitles.cpp src/i18n.cpp)
# Menu languages (i18n.cpp): the Japanese font subset (tools/jp_font_gen.py) embedded as bytes.
set(VC3_JP_FONT ${PROJECT_SOURCE_DIR}/third_party/fonts/NotoSansJP-subset.ttf)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${VC3_JP_FONT})
if(EXISTS ${VC3_JP_FONT})
  file(READ ${VC3_JP_FONT} VC3_JP_HEX HEX)
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," VC3_JP_HEX "${VC3_JP_HEX}")
  string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)" "\\1\n" VC3_JP_HEX "${VC3_JP_HEX}")
else()
  message(WARNING "vc3: ${VC3_JP_FONT} missing - Japanese menus without their characters")
  set(VC3_JP_HEX "0")
endif()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_jp.inc.new
     "// Generated from third_party/fonts/NotoSansJP-subset.ttf (runtime/CMakeLists.txt).\nalignas(4) const unsigned char kJapaneseFont[] = {\n${VC3_JP_HEX}};\n")
configure_file(${CMAKE_CURRENT_BINARY_DIR}/i18n/font_jp.inc.new ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_jp.inc COPYONLY)  # (unchanged: no rebuild)
set(VC3_SC_FONT ${PROJECT_SOURCE_DIR}/third_party/fonts/NotoSansSC-subset.ttf)  # (the Chinese menus: Chinese forms)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${VC3_SC_FONT})
if(EXISTS ${VC3_SC_FONT})
  file(READ ${VC3_SC_FONT} VC3_SC_HEX HEX)
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," VC3_SC_HEX "${VC3_SC_HEX}")
  string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)" "\\1\n" VC3_SC_HEX "${VC3_SC_HEX}")
else()
  message(WARNING "vc3: ${VC3_SC_FONT} missing - Chinese menus in the Japanese font")
  set(VC3_SC_HEX "0")
endif()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_sc.inc.new
     "// Generated from third_party/fonts/NotoSansSC-subset.ttf (runtime/CMakeLists.txt).\nalignas(4) const unsigned char kChineseFont[] = {\n${VC3_SC_HEX}};\n")
configure_file(${CMAKE_CURRENT_BINARY_DIR}/i18n/font_sc.inc.new ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_sc.inc COPYONLY)
# Translated subtitles (subtitles.cpp): the Noto Sans subset (tools/subtitle_font_gen.py) embedded as bytes.
set(VC3_SUB_FONT ${PROJECT_SOURCE_DIR}/third_party/fonts/NotoSans-subtitles.ttf)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${VC3_SUB_FONT})
if(EXISTS ${VC3_SUB_FONT})
  file(READ ${VC3_SUB_FONT} VC3_SUB_HEX HEX)
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," VC3_SUB_HEX "${VC3_SUB_HEX}")
  string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)" "\\1\n" VC3_SUB_HEX "${VC3_SUB_HEX}")
else()
  message(WARNING "vc3: ${VC3_SUB_FONT} missing - translated subtitles in the menus' font")
  set(VC3_SUB_HEX "0")
endif()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_sub.inc.new
     "// Generated from third_party/fonts/NotoSans-subtitles.ttf (runtime/CMakeLists.txt).\nalignas(4) const unsigned char kSubtitleFont[] = {\n${VC3_SUB_HEX}};\n")
configure_file(${CMAKE_CURRENT_BINARY_DIR}/i18n/font_sub.inc.new ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_sub.inc COPYONLY)
set(VC3_SUBR_FONT ${PROJECT_SOURCE_DIR}/third_party/fonts/NotoSans-subtitles-regular.ttf)  # (the subtitles themselves)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${VC3_SUBR_FONT})
if(EXISTS ${VC3_SUBR_FONT})
  file(READ ${VC3_SUBR_FONT} VC3_SUBR_HEX HEX)
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," VC3_SUBR_HEX "${VC3_SUBR_HEX}")
  string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)" "\\1\n" VC3_SUBR_HEX "${VC3_SUBR_HEX}")
else()
  set(VC3_SUBR_HEX "0")
endif()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_subr.inc.new
     "// Generated from third_party/fonts/NotoSans-subtitles-regular.ttf (runtime/CMakeLists.txt).\nalignas(4) const unsigned char kSubtitleFontRegular[] = {\n${VC3_SUBR_HEX}};\n")
configure_file(${CMAKE_CURRENT_BINARY_DIR}/i18n/font_subr.inc.new ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_subr.inc COPYONLY)
set(VC3_DISP_FONT ${PROJECT_SOURCE_DIR}/third_party/fonts/RussoOne-Regular.ttf)  # (translated display words: OPERATION, ...)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${VC3_DISP_FONT})
if(EXISTS ${VC3_DISP_FONT})
  file(READ ${VC3_DISP_FONT} VC3_DISP_HEX HEX)
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," VC3_DISP_HEX "${VC3_DISP_HEX}")
  string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)" "\\1\n" VC3_DISP_HEX "${VC3_DISP_HEX}")
else()
  set(VC3_DISP_HEX "0")
endif()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_disp.inc.new
     "// Generated from third_party/fonts/RussoOne-Regular.ttf (runtime/CMakeLists.txt).\nalignas(4) const unsigned char kDisplayFont[] = {\n${VC3_DISP_HEX}};\n")
configure_file(${CMAKE_CURRENT_BINARY_DIR}/i18n/font_disp.inc.new ${CMAKE_CURRENT_BINARY_DIR}/i18n/font_disp.inc COPYONLY)
target_include_directories(vc3_runtime PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/i18n)
target_include_directories(vc3_runtime PRIVATE ${stb_SOURCE_DIR})
target_include_directories(vc3_runtime PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/smaa ${smaa_SOURCE_DIR}/Textures)
target_compile_options(vc3_runtime PRIVATE -Wall -Wextra)

# Generated code is huge and machine-written: build it separately, without warnings.
add_library(vc3_generated OBJECT ${VC3_GENERATED})
target_include_directories(vc3_generated PRIVATE include ${PROJECT_SOURCE_DIR}/generated ${PROJECT_SOURCE_DIR}/third_party/portable_libm)
target_compile_options(vc3_generated PRIVATE -w)

add_executable(vc3 src/main.cpp $<TARGET_OBJECTS:vc3_generated>)
target_include_directories(vc3 PRIVATE src)
# Kernel exports self-register via static objects; keep them all.
target_link_libraries(vc3 PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,vc3_runtime>)
target_compile_options(vc3 PRIVATE -Wall -Wextra)
if(WIN32)
  # The program's icon (Explorer, the taskbar): the AppImage icon, made into an .ico at build time.
  enable_language(RC)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(VC3_ICO ${CMAKE_CURRENT_BINARY_DIR}/vc3.ico)
  set(VC3_PNG ${PROJECT_SOURCE_DIR}/tools/appimage/vc3-recomp.png)
  add_custom_command(OUTPUT ${VC3_ICO}
                     COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/tools/windows/make_ico.py ${VC3_PNG} ${VC3_ICO}
                     DEPENDS ${VC3_PNG} ${PROJECT_SOURCE_DIR}/tools/windows/make_ico.py)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/vc3.rc "1 ICON \"${VC3_ICO}\"\n")
  set_source_files_properties(${CMAKE_CURRENT_BINARY_DIR}/vc3.rc PROPERTIES OBJECT_DEPENDS ${VC3_ICO})
  target_sources(vc3 PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/vc3.rc)
  # A windowed program (no console; output goes to vc3.log), a 64 MiB stack for every thread
  # (the recompiled code nests deeply; Windows' default is 1 MiB), and the MinGW runtime linked
  # in, so the .exe needs only SDL3.dll and the system's Vulkan loader.
  target_link_options(vc3 PRIVATE -mwindows -Wl,--stack,67108864 -static-libgcc -static-libstdc++
                      -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic)
  target_link_libraries(vc3 PRIVATE winmm hid winhttp ws2_32 setupapi)  # timeBeginPeriod; HidD_GetProductString (device names); outputs (TCP); Reaper COM ports
else()
  target_link_options(vc3 PRIVATE -rdynamic)  # lets crash reports name the lifted function (dladdr)
endif()

# The software rasteriser is the hot path: let the compiler vectorise it.
# VC3_NATIVE=OFF (release builds) targets x86-64-v2 instead of this machine's CPU.
option(VC3_NATIVE "Optimise the software rasteriser for this machine's CPU" ON)
if(VC3_NATIVE)
  set_source_files_properties(src/gpu/pgraph.cpp PROPERTIES COMPILE_OPTIONS "-O3;-march=native")
else()
  set_source_files_properties(src/gpu/pgraph.cpp PROPERTIES COMPILE_OPTIONS "-O3;-march=x86-64-v2")
endif()
