# Dev-only tests; nothing here ships. The EXE-derived oracle tests are
# added by the game project (recomp_add_lift_tests).

# x87_test runs the host CPU's own x87 (inline asm) next to the model from
# the same state and compares the results, so it can only exist on x86-64.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  add_executable(x87_test x87_test.cpp)
  target_link_libraries(x87_test PRIVATE recomp_x87)
  add_test(NAME x87 COMMAND x87_test)
  set_tests_properties(x87 PROPERTIES TIMEOUT 300)
endif()

# x87_fast_test checks the model's integer fast paths against its own
# SoftFloat paths; portable.
add_executable(x87_fast_test x87_fast_test.cpp)
target_link_libraries(x87_fast_test PRIVATE recomp_x87)
target_compile_options(x87_fast_test PRIVATE -O2 ${RECOMP_X87_FP_FLAGS})
add_test(NAME x87_fast COMMAND x87_fast_test)
set_tests_properties(x87_fast PROPERTIES TIMEOUT 300)

# depth_clear_test: the Metal backend's two depth clear savings
# (gfx/depth_clear.h), off unless switched on; portable.
add_executable(depth_clear_test depth_clear_test.cpp)
target_include_directories(depth_clear_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
add_test(NAME depth_clear COMMAND depth_clear_test)

# xlive_net_test: system link's parts without sockets (hle/xlive_net.h);
# portable.
add_executable(xlive_net_test xlive_net_test.cpp)
target_include_directories(xlive_net_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
add_test(NAME xlive_net COMMAND xlive_net_test)

# sse_host_test: the RECOMP_SSE_HOST forms in sse.h against the SSE
# model, on edge values and random bits; portable.
add_executable(sse_host_test sse_host_test.cpp)
target_link_libraries(sse_host_test PRIVATE recomp_x87)
target_compile_definitions(sse_host_test PRIVATE RECOMP_SSE_HOST)
target_compile_options(sse_host_test PRIVATE -O2 ${RECOMP_X87_FP_FLAGS})
add_test(NAME sse_host COMMAND sse_host_test)
set_tests_properties(sse_host PROPERTIES TIMEOUT 300)

# sse_rsqrt_test: RSQRTPS is the correctly rounded 1/sqrt(x), checked
# exhaustively with exact arithmetic (the host oracle cannot: CPUs differ);
# portable.
add_executable(sse_rsqrt_test sse_rsqrt_test.cpp)
target_link_libraries(sse_rsqrt_test PRIVATE recomp_x87)
target_compile_options(sse_rsqrt_test PRIVATE -O2)
add_test(NAME sse_rsqrt COMMAND sse_rsqrt_test)
set_tests_properties(sse_rsqrt PROPERTIES TIMEOUT 300)

# sse_rcp_test: RCPPS is the correctly rounded 1/x, checked exhaustively
# over one binade, by scaling over the rest, and on special operands.
add_executable(sse_rcp_test sse_rcp_test.cpp)
target_link_libraries(sse_rcp_test PRIVATE recomp_x87)
target_compile_options(sse_rcp_test PRIVATE -O2)
add_test(NAME sse_rcp COMMAND sse_rcp_test)

# digital_reverb_test: the Miles-compatible digital reverb against a hash
# of its own output recorded when it matched the original
# (recomp_add_digital_reverb_test compares with the original itself);
# portable.
add_executable(digital_reverb_test digital_reverb_test.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/audio/digital_reverb.cpp)
target_include_directories(digital_reverb_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(digital_reverb_test PRIVATE cxx_std_20)
target_compile_options(digital_reverb_test PRIVATE -O2 -ffp-contract=off)
add_test(NAME digital_reverb COMMAND digital_reverb_test)

# fast2d_test: Miles 6.5's sample levels and Fast 2D against a hash of
# their own output recorded when they matched the original
# (recomp_add_fast2d_test compares with the original itself); portable.
add_executable(fast2d_test fast2d_test.cpp ${PROJECT_SOURCE_DIR}/src/runtime/audio/miles65.cpp)
target_include_directories(fast2d_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(fast2d_test PRIVATE cxx_std_20)
target_compile_options(fast2d_test PRIVATE -O2 -ffp-contract=off)
add_test(NAME fast2d COMMAND fast2d_test)

# mixer_ring_test: the lock-free ring between the mixer thread and the
# device callback (runtime/audio/ring.h): capacity, the slot wrap, and one
# thread writing while another reads; portable.
add_executable(mixer_ring_test mixer_ring_test.cpp)
target_include_directories(mixer_ring_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(mixer_ring_test PRIVATE cxx_std_20)
target_compile_options(mixer_ring_test PRIVATE -O2)
target_link_libraries(mixer_ring_test PRIVATE Threads::Threads)
add_test(NAME mixer_ring COMMAND mixer_ring_test)

# surround_test: the 5.1 mix's pure parts (runtime/audio/surround.h):
# where sources land in it, the LFE fold, the speaker configuration
# reported, the way a device is rendered for; portable.
add_executable(surround_test surround_test.cpp)
target_include_directories(surround_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(surround_test PRIVATE cxx_std_20)
add_test(NAME surround COMMAND surround_test)

# audio_dump_test: RECOMP_AUDIO_DUMP's files written off the audio threads
# (runtime/audio/dump.h): Write does not wait for a stalled disk, frames
# arrive in order, a full ring drops and counts; portable.
add_executable(audio_dump_test audio_dump_test.cpp)
target_include_directories(audio_dump_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(audio_dump_test PRIVATE cxx_std_20)
target_link_libraries(audio_dump_test PRIVATE Threads::Threads)
add_test(NAME audio_dump COMMAND audio_dump_test)

if(TARGET recomp_audio)
  # mixer_bed_test: the mixer's 5.1 mix rendered offline (5.1, 7.1 and
  # stereo voices, DirectSound's pan) and its stereo mix's frames.
  add_executable(mixer_bed_test mixer_bed_test.cpp)
  target_link_libraries(mixer_bed_test PRIVATE recomp_audio)
  add_test(NAME mixer_bed COMMAND mixer_bed_test)
endif()

if(APPLE AND NOT RECOMP_IOS)
  # spatial_chain_test: what the spatial output runs between the mix and
  # the device (spatial_chain_mac.h), rendered offline without a device, for
  # each kind of output: where each channel is heard, the LFE fold, the
  # limiter, head tracking asked for on headphones only, the 5.1 as it is,
  # the folded stereo, a change of kind as it renders; and the speaker
  # layouts a device may have. Skipped where the host has no spatial mixer.
  add_executable(spatial_chain_test spatial_chain_test.cpp
                 ${PROJECT_SOURCE_DIR}/src/runtime/audio/spatial_chain_mac.cpp)
  target_include_directories(spatial_chain_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_compile_features(spatial_chain_test PRIVATE cxx_std_20)
  target_link_libraries(spatial_chain_test PRIVATE "-framework AudioToolbox" "-framework CoreFoundation")
  add_test(NAME spatial_chain COMMAND spatial_chain_test)
  set_tests_properties(spatial_chain PROPERTIES SKIP_RETURN_CODE 77)
endif()
# camera_vote_test: the frame's camera from the scene's draws
# (runtime/gfx/camera_vote.h): taken where two draws with different world
# matrices agree, a skinned draw's bone matrix rejected; portable.
add_executable(camera_vote_test camera_vote_test.cpp)
target_include_directories(camera_vote_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(camera_vote_test PRIVATE cxx_std_20)
add_test(NAME camera_vote COMMAND camera_vote_test)

# rt_light_list_test: the frame's local lights from the recording side to
# the encoding side (runtime/gfx/rt_light_list.h): each frame in flight its
# own list, none without a call, the last call winning, the cap and the
# invalid lights dropped, on one thread and on two; portable.
add_executable(rt_light_list_test rt_light_list_test.cpp)
target_include_directories(rt_light_list_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(rt_light_list_test PRIVATE cxx_std_20)
target_link_libraries(rt_light_list_test PRIVATE Threads::Threads)
add_test(NAME rt_light_list COMMAND rt_light_list_test)

# gl_draw_test: the GL context's vertex arrays and immediate mode against
# a reference model of GL's conversions, through a recording device;
# portable.
add_executable(gl_draw_test gl_draw_test.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/gl/context.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/gfx/format.cpp)
target_include_directories(gl_draw_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(gl_draw_test PRIVATE cxx_std_20)
target_compile_options(gl_draw_test PRIVATE -O2)
add_test(NAME gl_draw COMMAND gl_draw_test)

# d3d9_instancing_test: the instanced draws of the Direct3D 9 front end
# (SetStreamSourceFreq) as they reach gfx::Device: at once where it can,
# else a draw per instance, reading the same data; against a reference and
# through recording devices; portable. Its data goes to the build tree.
add_executable(d3d9_instancing_test d3d9_instancing_test.cpp)
target_link_libraries(d3d9_instancing_test PRIVATE recomp_d3d9)
add_test(NAME d3d9_instancing COMMAND d3d9_instancing_test)
set_tests_properties(d3d9_instancing PROPERTIES
                     ENVIRONMENT XDG_DATA_HOME=${CMAKE_CURRENT_BINARY_DIR}/d3d9_instancing_data)

# pacing_test: FramePacer's rate and that it waits without spinning;
# portable. Timing-sensitive, so it runs alone.
add_executable(pacing_test pacing_test.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/pacing.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/platform.cpp)
target_include_directories(pacing_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(pacing_test PRIVATE cxx_std_20)
add_test(NAME pacing COMMAND pacing_test)
set_tests_properties(pacing PROPERTIES RUN_SERIAL TRUE)

# shader_jobs_test: work done once per key (runtime/gfx/shader_jobs.h,
# shaders compiled when first drawn): run by whoever asks first, waited
# for by those who ask while it runs, run ahead on lanes, nothing queued
# done after Close; portable.
add_executable(shader_jobs_test shader_jobs_test.cpp)
target_include_directories(shader_jobs_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(shader_jobs_test PRIVATE cxx_std_20)
target_link_libraries(shader_jobs_test PRIVATE Threads::Threads)
add_test(NAME shader_jobs COMMAND shader_jobs_test)

# win32_text_test: UTF-8 <-> UTF-16 conversion (runtime/hle/win32.h);
# portable.
add_executable(win32_text_test win32_text_test.cpp)
target_include_directories(win32_text_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(win32_text_test PRIVATE cxx_std_20)
add_test(NAME win32_text COMMAND win32_text_test)

# display_modes_test: the display mode list (hle/display_modes.h) for
# landscape and portrait desktops with a port's extra sizes, and the
# parser of <ID>_DISPLAY_EXTRA_MODES; portable.
add_executable(display_modes_test display_modes_test.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/hle/display_modes.cpp)
target_include_directories(display_modes_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(display_modes_test PRIVATE cxx_std_20)
add_test(NAME display_modes COMMAND display_modes_test)

# target_size_test: the size render targets and depth buffers are made at
# (gfx/target_size.h): RECOMP_RT_BOOST's sizes and cap, the scene's buffers
# at the internal resolution, and a port's scope of exact targets, on its
# thread only; portable.
add_executable(target_size_test target_size_test.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/gfx/target_size.cpp)
target_include_directories(target_size_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(target_size_test PRIVATE cxx_std_20)
target_link_libraries(target_size_test PRIVATE Threads::Threads)
add_test(NAME target_size COMMAND target_size_test)

# pad_effects_test: a pad's trigger effects (hle/pad_effects.h): the ranges
# they are brought into, the blocks and the effects state a DualSense takes,
# and the decision what a pad is sent next; portable.
add_executable(pad_effects_test pad_effects_test.cpp)
target_include_directories(pad_effects_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(pad_effects_test PRIVATE cxx_std_20)
add_test(NAME pad_effects COMMAND pad_effects_test)

# locale_test: the user's language (GameConfig::user_lang_id,
# <ID>_LANG_ID) as kernel32 answers it to a guest, one run per case: the
# default, a port's language, the switch over the port's, a malformed
# switch (decimal, without 0x) and a port's neutral language id (both
# fatal, their crash reports in the build tree); portable.
add_executable(locale_test locale_test.cpp)
target_link_libraries(locale_test PRIVATE recomp_runtime)
set(_locale_data XDG_DATA_HOME=${CMAKE_CURRENT_BINARY_DIR}/locale_data)
add_test(NAME locale_default COMMAND locale_test 0409 0409)
add_test(NAME locale_port COMMAND locale_test 0419 0419)
add_test(NAME locale_switch COMMAND locale_test 0407 0419)
add_test(NAME locale_switch_malformed COMMAND locale_test 0409 0409)
add_test(NAME locale_port_invalid COMMAND locale_test 0019 0019)
set_tests_properties(locale_default locale_port locale_port_invalid PROPERTIES
                     ENVIRONMENT ${_locale_data})
set_tests_properties(locale_switch PROPERTIES
                     ENVIRONMENT "${_locale_data};LOCALETEST_LANG_ID=0x0419")
set_tests_properties(locale_switch_malformed PROPERTIES
                     ENVIRONMENT "${_locale_data};LOCALETEST_LANG_ID=1049"
                     PASS_REGULAR_EXPRESSION "FATAL: LANG_ID=1049: expected 0x and a language id")
set_tests_properties(locale_port_invalid PROPERTIES
                     PASS_REGULAR_EXPRESSION "FATAL: GameConfig::user_lang_id 0019: not a language id")

# file_paths_test: drive-relative names must reach the installed file,
# including the Windows-style benchmark recording path.
add_executable(file_paths_test file_paths_test.cpp)
target_link_libraries(file_paths_test PRIVATE recomp_runtime)
add_test(NAME file_paths COMMAND file_paths_test)
# lifted_dll_tls_test: static TLS of 32-bit lifted DLLs (process.cpp,
# MapModule and InitTeb): the index written to AddressOfIndex, a block per
# thread copied from the template, threads created later and a remapped
# DLL; a DLL with TLS callbacks and a DLL past the TLS array's slots are
# refused. Its DLLs (tests/pe_image_builder.h) are written into the build
# tree; portable.
add_executable(lifted_dll_tls_test lifted_dll_tls_test.cpp)
target_link_libraries(lifted_dll_tls_test PRIVATE recomp_runtime)
add_test(NAME lifted_dll_tls COMMAND lifted_dll_tls_test ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME lifted_dll_tls_callbacks
         COMMAND lifted_dll_tls_test ${CMAKE_CURRENT_BINARY_DIR} callbacks)
set_tests_properties(lifted_dll_tls_callbacks PROPERTIES
                     PASS_REGULAR_EXPRESSION "FATAL: a\\.dll has TLS callbacks")
add_test(NAME lifted_dll_tls_slots COMMAND lifted_dll_tls_test ${CMAKE_CURRENT_BINARY_DIR} slots)
set_tests_properties(lifted_dll_tls_slots PROPERTIES PASS_REGULAR_EXPRESSION
  "FATAL: lifted DLL t64\\.dll has static TLS, but all 64 TLS slots are taken")
# lifted_dll_load_test: lifted DLLs given at startup (GameConfig::
# lifted_dlls, process.cpp and kernel32.cpp), through RunProcess with a
# fake EXE and DLLs: files checked by SHA-256 and left out when they
# differ, auto-loading in list order before the entry point (dependencies
# first, a failing DllMain detached and reported), <ID>_LOAD_MODS=0, a
# fixed list as games give it, imports between lifted DLLs, a mod with
# the file name of another, one with TLS callbacks and one no static TLS
# slot is left for (left out, with the log lines players read), refusals
# at startup. Its files are written into the build tree; portable.
add_executable(lifted_dll_load_test lifted_dll_load_test.cpp)
target_link_libraries(lifted_dll_load_test PRIVATE recomp_runtime)
foreach(_mode auto off fixed tls_full exe_needs twice bad_sha256 fixed_callbacks)
  add_test(NAME lifted_dll_load_${_mode}
           COMMAND lifted_dll_load_test ${CMAKE_CURRENT_BINARY_DIR} ${_mode})
endforeach()
set_tests_properties(lifted_dll_load_exe_needs PROPERTIES PASS_REGULAR_EXPRESSION
  "FATAL: import d\\.dll!Thing: d\\.dll was not loaded: the file differs from the one this game was built with")
set_tests_properties(lifted_dll_load_twice PROPERTIES PASS_REGULAR_EXPRESSION
  "FATAL: GameConfig::lifted_dlls: b\\.dll is listed twice")
set_tests_properties(lifted_dll_load_bad_sha256 PROPERTIES PASS_REGULAR_EXPRESSION
  "FATAL: GameConfig::lifted_dlls: c\\.dll: sha256 \"c0ffee\" is not 64 hex digits")
set_tests_properties(lifted_dll_load_fixed_callbacks PROPERTIES PASS_REGULAR_EXPRESSION
  "FATAL: cb\\.dll has TLS callbacks: not supported")
# fiber_test: fibers (hle/kernel32_fiber.cpp, platform_fiber.S): every
# callee-saved host register across the context switch; guest code in the
# form of lifted code switching 1000 times between a converted thread and
# a fiber (registers, guest frames, TEB fields); a guest access violation
# (continued, and an __except block) and C++ exceptions in a fiber; the
# watchdog's import call per fiber; DeleteFiber freeing both stacks; a
# fiber ending its thread; host stack sizes, and those of suspended fibers
# freed when their thread ends; the x87 CW and MXCSR with and without
# FIBER_FLAG_FLOAT_SWITCH. Built as lifted code is. Run on arm64 macOS;
# the x86-64 switch was checked under Rosetta only.
add_executable(fiber_test fiber_test.cpp fiber_test_regs.S)
target_link_libraries(fiber_test PRIVATE recomp_runtime)
target_compile_options(fiber_test PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2 -fno-strict-aliasing
                       -fnon-call-exceptions ${RECOMP_FAULT_FRAME_FLAGS}>)
add_test(NAME fibers COMMAND fiber_test ${CMAKE_CURRENT_BINARY_DIR})
# profile_test: initialization files as the profile functions read and
# write them (runtime/hle/profile.h): lookups, enumerations, buffer
# truncation, GetPrivateProfileInt's numbers, edits, encodings; portable.
add_executable(profile_test profile_test.cpp ${PROJECT_SOURCE_DIR}/src/runtime/hle/profile.cpp)
target_include_directories(profile_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(profile_test PRIVATE cxx_std_20)
add_test(NAME profile COMMAND profile_test)
# mod_imports_test: Win32 calls of DLLs loaded into a game, driven as
# lifted code calls imports: the profile functions on files of a fake
# install (overlay writes, the Windows directory, missing files and
# directories, Unicode files, a redirected file), window subclassing with
# SetWindowLongW and CallWindowProcW, VirtualQuery and VirtualProtect on a
# lifted DLL's code, IsBadReadPtr on a non-fiber thread's FiberData,
# GetModuleHandleEx, FindFirstFileEx, AllocConsole and ReadConsoleW. Its
# files are written into the build tree; portable.
add_executable(mod_imports_test mod_imports_test.cpp)
target_link_libraries(mod_imports_test PRIVATE recomp_runtime)
add_test(NAME mod_imports COMMAND mod_imports_test ${CMAKE_CURRENT_BINARY_DIR})
# buffer_contents_test: versions of Direct3D buffer contents
# (runtime/hle/buffer_contents.h: locks, unlocks, rewritten buffers);
# portable.
add_executable(buffer_contents_test buffer_contents_test.cpp)
target_include_directories(buffer_contents_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(buffer_contents_test PRIVATE cxx_std_20)
target_link_libraries(buffer_contents_test PRIVATE Threads::Threads)
add_test(NAME buffer_contents COMMAND buffer_contents_test)

# lazy_mem_test: lazily read-back images (DirectDraw Lock of GPU
# surfaces) through real page faults; portable.
add_executable(lazy_mem_test lazy_mem_test.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/lazy_mem.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/guest_memory.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/guest_alloc.cpp)
target_include_directories(lazy_mem_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(lazy_mem_test PRIVATE cxx_std_20)
target_link_libraries(lazy_mem_test PRIVATE Threads::Threads)
add_test(NAME lazy_mem COMMAND lazy_mem_test)

# wmvcore_test: the Windows Media synchronous reader (hle/wmvcore.cpp)
# called through its import thunk and COM vtables in a guest arena, on the
# MP3 files in wmvcore/ (decoded PCM against the signals they were encoded
# from); portable.
if(TARGET recomp_wmvcore)
  add_executable(wmvcore_test wmvcore_test.cpp)
  target_link_libraries(wmvcore_test PRIVATE recomp_runtime recomp_wmvcore Threads::Threads)
  add_test(NAME wmvcore COMMAND wmvcore_test ${CMAKE_CURRENT_SOURCE_DIR}/wmvcore)
endif()

# bink_source_test: where BinkOpen's movie comes from (hle/bink_source.h): a
# file name, the file in memory, and a file handle of the guest's, whose
# movie is mapped from its position on while the handle is left open where
# it was; BinkOpen itself, through its import thunk, on a handle at a movie,
# at a 512 MB one (a sparse file: no room taken) and on handles that give no
# movie. Its files go into the build tree; portable.
if(TARGET recomp_bink)
  add_executable(bink_source_test bink_source_test.cpp)
  target_link_libraries(bink_source_test PRIVATE recomp_runtime recomp_bink Threads::Threads)
  add_test(NAME bink_source COMMAND bink_source_test ${CMAKE_CURRENT_BINARY_DIR})
endif()

# bink_play_test: where a Bink movie is and when its frames are due
# (hle/bink_play.h): key frames by BinkGetKeyFrame's flags, what BinkGoto
# decodes and queues, the pacing of BinkWait; then the calls themselves,
# through their import thunks, on movies it writes (key frames of one colour
# each, the frames between them copies, a block of sound a frame at a level
# of its own; some with a frame that is refused or not whole), with its own
# clock and the mixer played by the test. Its files go into the build tree;
# portable.
if(TARGET recomp_bink)
  add_executable(bink_play_test bink_play_test.cpp)
  target_link_libraries(bink_play_test PRIVATE recomp_runtime recomp_bink Threads::Threads)
  add_test(NAME bink_play COMMAND bink_play_test ${CMAKE_CURRENT_BINARY_DIR})
endif()

# shared_heap_test: the heap a graphics device reads in place (retired
# blocks freed as its frames finish, runtime/hle/shared_heap.h) and the
# address-space and heap statistics behind <ID>_MEM_REPORT; portable.
add_executable(shared_heap_test shared_heap_test.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/hle/shared_heap.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/guest_memory.cpp
               ${PROJECT_SOURCE_DIR}/src/runtime/guest_alloc.cpp)
target_include_directories(shared_heap_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(shared_heap_test PRIVATE cxx_std_20)
target_link_libraries(shared_heap_test PRIVATE Threads::Threads)
add_test(NAME shared_heap COMMAND shared_heap_test)

# lift_semantics_test checks the integer/flag helpers in lifted.h against
# the host CPU the same way.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  add_executable(lift_semantics_test lift_semantics_test.cpp)
  target_include_directories(lift_semantics_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_compile_features(lift_semantics_test PRIVATE cxx_std_20)
  target_compile_options(lift_semantics_test PRIVATE -O1)
  add_test(NAME lift_semantics COMMAND lift_semantics_test)
  set_tests_properties(lift_semantics PROPERTIES TIMEOUT 300)
endif()

# HLSL translator: each shader in hlsl/ through recomp_hlslc, then
# glslangValidator (the GLSL must compile for Vulkan), with the reflection
# (constant table, inputs, varyings, samplers) compared with its
# <name>.reflect; error.hlsl must fail.
function(recomp_hlsl_test name src stage)  # ARGN: recomp_hlslc arguments
  string(REPLACE ";" "|" _args "${ARGN}")
  add_test(NAME hlsl_${name} COMMAND "${CMAKE_COMMAND}"
           -DHLSLC=$<TARGET_FILE:recomp_hlslc> -DGLSLANG=${RECOMP_GLSLANG}
           -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/hlsl/${src}.hlsl -DSTAGE=${stage}
           -DARGS=${_args} -DPRELUDE=${CMAKE_CURRENT_SOURCE_DIR}/hlsl/prelude.glsl
           -DOUT=${CMAKE_CURRENT_BINARY_DIR}/hlsl_${name}.${stage}
           -DEXPECT=${CMAKE_CURRENT_SOURCE_DIR}/hlsl/${name}.reflect
           -P ${CMAKE_CURRENT_SOURCE_DIR}/hlsl/run.cmake)
endfunction()
recomp_hlsl_test(vs_features vs_features vert -T vs_3_0 -E main)
recomp_hlsl_test(ps_features ps_features frag -T ps_3_0 -E main)
recomp_hlsl_test(preprocess preprocess frag -T ps_2_0 -E main -D FROM_COMMAND_LINE=0.5)
recomp_hlsl_test(sm2_vs sm2 vert -T vs_2_0 -E vs)
recomp_hlsl_test(sm2_ps sm2 frag -T ps_2_0 -E ps)
add_test(NAME hlsl_error COMMAND recomp_hlslc ${CMAKE_CURRENT_SOURCE_DIR}/hlsl/error.hlsl
         -T ps_3_0 -E main)
set_tests_properties(hlsl_error PROPERTIES WILL_FAIL TRUE)

# The bytecode translator on hand-assembled shaders (shader models
# 1.1-3.0); each translation must compile with glslangValidator.
add_executable(hlsl_bytecode_test hlsl_bytecode_test.cpp)
target_link_libraries(hlsl_bytecode_test PRIVATE recomp_hlsl)
add_test(NAME hlsl_bytecode COMMAND hlsl_bytecode_test ${RECOMP_GLSLANG}
         ${CMAKE_CURRENT_SOURCE_DIR}/hlsl/prelude.glsl ${CMAKE_CURRENT_BINARY_DIR})
# Translated vertex shaders that also write their positions to memory
# (captured draws of the ray-traced scene).
add_executable(hlsl_capture_position_test hlsl_capture_position_test.cpp)
target_link_libraries(hlsl_capture_position_test PRIVATE recomp_hlsl)
add_test(NAME hlsl_capture_position COMMAND hlsl_capture_position_test ${RECOMP_GLSLANG}
         ${CMAKE_CURRENT_SOURCE_DIR}/hlsl/prelude.glsl ${CMAKE_CURRENT_BINARY_DIR})
# What compiled shaders say about a pixel's coverage (alpha-tested
# geometry in the ray-traced scene).
add_executable(hlsl_alpha_source_test hlsl_alpha_source_test.cpp)
target_link_libraries(hlsl_alpha_source_test PRIVATE recomp_hlsl)
add_test(NAME hlsl_alpha_source COMMAND hlsl_alpha_source_test)

# metal_depth_test: reversed depth on the Metal backend (gfx/reversed_z.h):
# translated shaders with the Metal prelude, drawn on the GPU as D3D9
# stores depth and reversed, must store mirrored values and pass the same
# depth tests; decals cover the walls they lie on, jittered with them
# (skipped without a Metal device); macOS.
if(APPLE)
  add_executable(metal_depth_test metal_depth_test.mm)
  set_source_files_properties(metal_depth_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(metal_depth_test PRIVATE recomp_gfx recomp_hlsl "-framework Metal"
                        "-framework Foundation")
  add_test(NAME metal_depth COMMAND metal_depth_test)
  set_tests_properties(metal_depth PROPERTIES SKIP_RETURN_CODE 77)
endif()

# rt_scene_test: the ray-traced scene (gfx/rt_scene.h): meshes gathered on
# the CPU, then BLASes, TLAS, winding, the cache and the debug view traced
# on the GPU (skipped without hardware ray tracing); macOS.
if(APPLE)
  add_executable(rt_scene_test rt_scene_test.mm)
  set_source_files_properties(rt_scene_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_scene_test PRIVATE recomp_gfx "-framework Metal" "-framework Foundation")
  add_test(NAME rt_scene COMMAND rt_scene_test)
  set_tests_properties(rt_scene PROPERTIES SKIP_RETURN_CODE 77)
endif()

# rt_capture_test: captured draws of the ray-traced scene: translated
# vertex shaders' capture variants run in a render pass after their draws
# (with Metal's API validation), their positions to world space, BLASes
# and rays (skipped without hardware ray tracing); macOS.
if(APPLE)
  add_executable(rt_capture_test rt_capture_test.mm)
  set_source_files_properties(rt_capture_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_capture_test PRIVATE recomp_gfx recomp_hlsl "-framework Metal" "-framework Foundation")
  add_test(NAME rt_capture COMMAND rt_capture_test)
  set_tests_properties(rt_capture PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1")
endif()

# rt_shadow_test: ray-traced shadow masks (gfx/rt_shadow.h) from a depth
# buffer and a light direction, traced against a scene (gfx/rt_scene.h),
# with Metal's API validation (a depth drawn through the Metal prelude
# among them); the backend's choices; which draws go into the scene from
# which passes, deduped (skipped without hardware ray tracing); macOS.
if(APPLE)
  add_executable(rt_shadow_test rt_shadow_test.mm)
  set_source_files_properties(rt_shadow_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_shadow_test PRIVATE recomp_gfx recomp_hlsl "-framework Metal" "-framework Foundation")
  add_test(NAME rt_shadow COMMAND rt_shadow_test)
  set_tests_properties(rt_shadow PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1")
endif()

# rt_light_shadow_test: ray-traced shadow masks of local lights (gfx/
# rt_shadow.h: a point or spot light's position, radius, cone and lamp gap,
# the mask over the light's bounds on screen) against a scene, with Metal's
# API validation; the backend's choices over a frame's lights on the CPU
# (the GPU part skipped without hardware ray tracing); macOS.
if(APPLE)
  add_executable(rt_light_shadow_test rt_light_shadow_test.mm)
  set_source_files_properties(rt_light_shadow_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_light_shadow_test PRIVATE recomp_gfx "-framework Metal" "-framework Foundation")
  add_test(NAME rt_light_shadow COMMAND rt_light_shadow_test)
  set_tests_properties(rt_light_shadow PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1")
endif()

# rt_accumulate_test: the accumulation of a sparsely traced term over
# frames (gfx/rt_accumulate.h) against synthetic scenes whose term is known
# at every pixel (still, an occluder moved, the camera moving, disocclusion,
# resets, uniform regions), with Metal's API validation; the sun's mask
# traced and accumulated against one traced at every pixel, and as before
# without it, on GPUs with hardware ray tracing; macOS.
if(APPLE)
  add_executable(rt_accumulate_test rt_accumulate_test.mm)
  set_source_files_properties(rt_accumulate_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_accumulate_test PRIVATE recomp_gfx "-framework Metal" "-framework Foundation")
  add_test(NAME rt_accumulate COMMAND rt_accumulate_test)
  set_tests_properties(rt_accumulate PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1")
endif()

# rt_many_lights_test: a frame's many local lights lit with ray-traced
# shadows over a G-buffer (gfx/rt_many_lights.h): the bins on the CPU; on
# GPUs with hardware ray tracing the light against the model's formula, no
# light through a wall, pixel classes, no lag behind a moving occluder, many
# lights' mean over frames, the passes' time at 3440 x 1440; macOS.
if(APPLE)
  add_executable(rt_many_lights_test rt_many_lights_test.mm)
  set_source_files_properties(rt_many_lights_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_many_lights_test PRIVATE recomp_gfx "-framework Metal" "-framework Foundation")
  add_test(NAME rt_many_lights COMMAND rt_many_lights_test)
  set_tests_properties(rt_many_lights PROPERTIES SKIP_RETURN_CODE 77)
endif()

# rt_reflection_test: ray-traced reflections (gfx/rt_reflection.h) over a
# synthetic G-buffer, shaded with the scene's hit data and materials
# (gfx/rt_scene.h: RtHitPrim, RtMaterial version 2), with Metal's API
# validation; the albedo's source (gfx/rt_alpha.h) on the CPU (skipped
# without hardware ray tracing); macOS.
if(APPLE)
  add_executable(rt_reflection_test rt_reflection_test.mm)
  set_source_files_properties(rt_reflection_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_reflection_test PRIVATE recomp_gfx recomp_hlsl "-framework Metal" "-framework Foundation")
  add_test(NAME rt_reflection COMMAND rt_reflection_test)
  set_tests_properties(rt_reflection PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1")
endif()

# rt_forward_reflection_test: ray-traced reflections traced by forward
# pixel shaders themselves (gfx/rt_forward_reflection.h): the MSL patch, a
# draw's parameters and why it traces nothing on the CPU; a translated
# shader patched, drawn against a scene, with Metal's API validation
# (skipped without ray tracing from render pipelines); macOS.
if(APPLE)
  add_executable(rt_forward_reflection_test rt_forward_reflection_test.mm)
  set_source_files_properties(rt_forward_reflection_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_forward_reflection_test PRIVATE recomp_gfx recomp_hlsl "-framework Metal"
                        "-framework Foundation")
  add_test(NAME rt_forward_reflection COMMAND rt_forward_reflection_test)
  set_tests_properties(rt_forward_reflection PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1")
endif()

# rt_forward_cost_test: what a forward pixel shader's ray queries cost to
# compile (a pipeline made in a frame stalls it): a shader with a game's
# most calls patched, its library and pipeline timed; macOS.
if(APPLE)
  add_executable(rt_forward_cost_test rt_forward_cost_test.mm)
  set_source_files_properties(rt_forward_cost_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_forward_cost_test PRIVATE recomp_gfx "-framework Metal" "-framework Foundation")
  add_test(NAME rt_forward_cost COMMAND rt_forward_cost_test)
  set_tests_properties(rt_forward_cost PROPERTIES SKIP_RETURN_CODE 77)
endif()

# rt_denoise_test: MetalFX's denoiser of the lit scene (gfx/rt_denoise.h):
# the camera's split on the CPU; on a GPU and system that have the denoiser
# (macOS 26, Apple9; else exit 77) the scaler made at 1:1, noise averaged
# away with the mean kept, a panning pattern followed by its motion without
# a ghost, a reset dropping the history, the guides and the reactive mask
# against CPU references, and the soft shadows' cone directions
# (gfx/rt_shadow.h); with Metal's API validation; macOS.
if(APPLE)
  add_executable(rt_denoise_test rt_denoise_test.mm)
  set_source_files_properties(rt_denoise_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(rt_denoise_test PRIVATE recomp_gfx "-framework Metal" "-framework Foundation")
  add_test(NAME rt_denoise COMMAND rt_denoise_test)
  set_tests_properties(rt_denoise PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "MTL_DEBUG_LAYER=1")
endif()

# metal_output_curve_test: the curve the Metal backend puts the frame
# through on its way to the window (gfx/output_curve.h), its setting and
# output_curve on the GPU against the curves written out (the GPU part
# skipped without a Metal device); macOS.
if(APPLE)
  add_executable(metal_output_curve_test metal_output_curve_test.mm)
  set_source_files_properties(metal_output_curve_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_include_directories(metal_output_curve_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(metal_output_curve_test PRIVATE "-framework Metal" "-framework Foundation")
  add_test(NAME metal_output_curve COMMAND metal_output_curve_test)
  set_tests_properties(metal_output_curve PROPERTIES SKIP_RETURN_CODE 77)
endif()

# metal_auto_hdr_test: automatic HDR (gfx/auto_hdr.h), its setting and
# auto_hdr on the GPU against the curve written out (the GPU part skipped
# without a Metal device); macOS.
if(APPLE)
  add_executable(metal_auto_hdr_test metal_auto_hdr_test.mm)
  set_source_files_properties(metal_auto_hdr_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_include_directories(metal_auto_hdr_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(metal_auto_hdr_test PRIVATE "-framework Metal" "-framework Foundation")
  add_test(NAME metal_auto_hdr COMMAND metal_auto_hdr_test)
  set_tests_properties(metal_auto_hdr PROPERTIES SKIP_RETURN_CODE 77)
endif()

# metal_archive_test: pipelines kept compiled between runs on the Metal
# backend (gfx/metal_archive.h): found in a later archive, a damaged shard,
# another scope, the shard cap (skipped without a Metal device); macOS.
if(APPLE)
  add_executable(metal_archive_test metal_archive_test.mm
                 "${PROJECT_SOURCE_DIR}/src/runtime/gfx/metal_archive.mm")
  set_source_files_properties(metal_archive_test.mm "${PROJECT_SOURCE_DIR}/src/runtime/gfx/metal_archive.mm"
    PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_include_directories(metal_archive_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(metal_archive_test PRIVATE "-framework Metal" "-framework Foundation")
  add_test(NAME metal_archive COMMAND metal_archive_test)
  set_tests_properties(metal_archive PROPERTIES SKIP_RETURN_CODE 77)
endif()

# metal_new_target_test: a new render target on the Metal backend
# (gfx/metal_new_target.h) holds zeros in every level, whatever the
# texture held before (skipped without a Metal device); macOS.
if(APPLE)
  add_executable(metal_new_target_test metal_new_target_test.mm)
  set_source_files_properties(metal_new_target_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_include_directories(metal_new_target_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(metal_new_target_test PRIVATE "-framework Metal" "-framework Foundation")
  add_test(NAME metal_new_target COMMAND metal_new_target_test)
  set_tests_properties(metal_new_target PROPERTIES SKIP_RETURN_CODE 77)
endif()

# metal_target_device_test: the same through the Metal device itself
# (CreateTexture, with a hidden window): a new render target never drawn
# reads back zeros, and what is filled or uploaded into one in the frame it
# was made in, or a frame later, is what reads back (skipped without a
# Metal device or a window). The device's caches go to a home folder in
# the build tree; macOS.
if(APPLE AND NOT RECOMP_IOS)
  add_executable(metal_target_device_test metal_target_device_test.cpp)
  target_compile_features(metal_target_device_test PRIVATE cxx_std_20)
  target_include_directories(metal_target_device_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(metal_target_device_test PRIVATE recomp_gfx SDL3::SDL3)
  add_test(NAME metal_target_device COMMAND metal_target_device_test)
  set_tests_properties(metal_target_device PROPERTIES SKIP_RETURN_CODE 77
    ENVIRONMENT "CFFIXED_USER_HOME=${CMAKE_CURRENT_BINARY_DIR}/metal_target_device_home")

  # metal_instancing_test: instances drawn at once (ShaderDraw::
  # instance_count) against the same ones drawn one at a time, pixel by
  # pixel (skipped as above).
  add_executable(metal_instancing_test metal_instancing_test.cpp)
  target_compile_features(metal_instancing_test PRIVATE cxx_std_20)
  target_include_directories(metal_instancing_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(metal_instancing_test PRIVATE recomp_gfx recomp_hlsl SDL3::SDL3)
  add_test(NAME metal_instancing COMMAND metal_instancing_test)
  set_tests_properties(metal_instancing PROPERTIES SKIP_RETURN_CODE 77
    ENVIRONMENT "CFFIXED_USER_HOME=${CMAKE_CURRENT_BINARY_DIR}/metal_instancing_home")
endif()

# metal_prewarm_test: PrewarmCaches (gfx/prewarm.h) on a cache folder of
# its own: everything a game's recipes list built into the pipeline
# archive, and stopped soon when cancelled (skipped without a Metal
# device); macOS.
if(APPLE AND NOT RECOMP_IOS)
  add_executable(metal_prewarm_test metal_prewarm_test.mm)
  set_source_files_properties(metal_prewarm_test.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(metal_prewarm_test PRIVATE recomp_gfx recomp_hlsl "-framework Metal"
                        "-framework Foundation")
  add_test(NAME metal_prewarm COMMAND metal_prewarm_test)
  set_tests_properties(metal_prewarm PROPERTIES SKIP_RETURN_CODE 77)
endif()

# lift_flags_test: programs whose flags cross calls, returns, tail calls
# and indirect calls, lifted with the lifter's flag analysis and with
# every flag spilled (recomp_lift --flags-test), must behave the same;
# portable.
if(NOT RECOMP_IOS)
  set(_flags_forms "${CMAKE_CURRENT_BINARY_DIR}/lift_flags_forms.cpp")
  add_custom_command(OUTPUT "${_flags_forms}"
    COMMAND recomp_lift --flags-test "${_flags_forms}"
    DEPENDS recomp_lift
    COMMENT "Lifting the flag analysis test programs")
  add_executable(lift_flags_test lift_flags_test.cpp "${_flags_forms}")
  target_include_directories(lift_flags_test PRIVATE ${PROJECT_SOURCE_DIR}/src
                             ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(lift_flags_test PRIVATE recomp_x87 recomp_image)
  target_compile_options(lift_flags_test PRIVATE -O1 -fno-strict-aliasing)
  add_test(NAME lift_flags COMMAND lift_flags_test)
endif()
