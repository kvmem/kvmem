cmake_minimum_required(VERSION 3.16)
project(kvmem_llamacpp LANGUAGES CXX)
if (WIN32 AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY AND NOT GGML_STATIC)
    # Match the explicit CUDA::cudart import library linked by ggml-cuda, llama and kvmem.
    # CUDA 12.9 defaults CMAKE_CUDA_RUNTIME_LIBRARY_DEFAULT to Static, which collides with
    # cudart.lib (LNK2005/LNK1169) in static Windows builds.
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared CACHE STRING "CUDA runtime library")
endif()
if (WIN32 AND NOT DEFINED GGML_OPENMP)
    # MSVC OpenMP (VCOMP140.DLL) spins ~200 ms after every parallel region and ignores
    # OMP_WAIT_POLICY=PASSIVE, pinning helper threads at 100% CPU during per-token host
    # embedding lookups. Default to ggml's native threadpool on Windows.
    set(GGML_OPENMP OFF CACHE BOOL "ggml: use OpenMP")
endif()
option(KVMEM_CUDA_TESTS "Build the independent CUDA recall qualification" OFF)
if (KVMEM_CUDA_TESTS)
    enable_language(CUDA)
endif()

# Guard against a poisoned build directory. If the very first configure cannot
# identify the compiler (clang++ not yet on PATH, for example), CMake never
# loads Platform/Windows-Clang.cmake and caches CMAKE_CXX_FLAGS_RELEASE as an
# empty string. Every later configure in that directory then inherits it, the
# build still succeeds, and inference runs roughly 400x slower because nothing
# -- including the HIP device code -- is compiled with -O3. Fail loudly instead.
if (CMAKE_BUILD_TYPE STREQUAL "Release" AND CMAKE_CXX_FLAGS_RELEASE STREQUAL ""
        AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    message(FATAL_ERROR
        "CMAKE_BUILD_TYPE=Release but CMAKE_CXX_FLAGS_RELEASE is empty, so this "
        "build would be compiled without optimisation. This happens when a build "
        "directory was first configured before the C++ compiler could be "
        "identified. Delete the build directory (e.g. build-hip) and configure "
        "again with clang/clang++ on PATH.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
    # One source-root prefix covers this tree, including backends/llamacpp. The trailing
    # separator is required. On CUDA 13.2, -Xcompiler also rewrites the device __FILE__ string.
    if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        add_compile_options(
            $<$<COMPILE_LANGUAGE:C,CXX>:/d1trimfile:${CMAKE_SOURCE_DIR}/>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/d1trimfile:${CMAKE_SOURCE_DIR}/>)
    endif()
endif()
if (WIN32 AND NOT DEFINED BUILD_SHARED_LIBS)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries")
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

enable_testing()
add_subdirectory(kvmem)
option(KVMEM_BUILD_RADIANCE "Build the experimental pinned Radiance adapter (CPU qualification)" OFF)
if (KVMEM_BUILD_RADIANCE)
    add_subdirectory(backends/radiance)
endif()
if (KVMEM_CUDA_TESTS)
    kvmem_enable_cuda_recall()
    add_executable(graph_recall_cuda_test kvmem/tests/graph_recall_cuda_test.cpp)
    target_link_libraries(graph_recall_cuda_test PRIVATE kvmem)
    add_test(NAME graph_recall_cuda_test COMMAND graph_recall_cuda_test)
    add_executable(layerwise_scoring_cuda_test kvmem/tests/layerwise_scoring_cuda_test.cpp)
    target_link_libraries(layerwise_scoring_cuda_test PRIVATE kvmem)
    add_test(NAME layerwise_scoring_cuda_test COMMAND layerwise_scoring_cuda_test)
endif()

find_package(Threads REQUIRED)
add_executable(kvmem-lane-pool-test tests/lane-pool-test.cpp)
target_include_directories(kvmem-lane-pool-test PRIVATE tools)
target_link_libraries(kvmem-lane-pool-test PRIVATE Threads::Threads)
add_test(NAME kvmem-lane-pool-test COMMAND kvmem-lane-pool-test)

add_executable(kvmem-capture-staging-test tests/capture-staging-test.cpp)
target_include_directories(kvmem-capture-staging-test PRIVATE src/adapter)
add_test(NAME kvmem-capture-staging-test COMMAND kvmem-capture-staging-test)

# Conversation selection and eviction policy: header-only and free of llama.cpp
# and CUDA, so it stays testable in the portable KVMEM_BUILD_LLAMA=OFF build.
add_executable(kvmem-conversation-store-test tests/conversation-store-test.cpp)
target_include_directories(kvmem-conversation-store-test PRIVATE tools kvmem/include)
add_test(NAME kvmem-conversation-store-test COMMAND kvmem-conversation-store-test)

add_executable(kvmem-shared-cache-test tests/shared-cache-test.cpp)
target_include_directories(kvmem-shared-cache-test PRIVATE tools)
target_link_libraries(kvmem-shared-cache-test PRIVATE kvmem)
add_test(NAME kvmem-shared-cache-test COMMAND kvmem-shared-cache-test)

add_executable(kvmem-session-snapshot-test tests/session-snapshot-test.cpp)
target_include_directories(kvmem-session-snapshot-test PRIVATE tools)
target_link_libraries(kvmem-session-snapshot-test PRIVATE kvmem)
add_test(NAME kvmem-session-snapshot-test COMMAND kvmem-session-snapshot-test)

add_executable(kvmem-session-transfer-test tests/session-transfer-test.cpp)
target_include_directories(kvmem-session-transfer-test PRIVATE tools)
target_link_libraries(kvmem-session-transfer-test PRIVATE kvmem)
add_test(NAME kvmem-session-transfer-test COMMAND kvmem-session-transfer-test)

add_executable(kvmem-spill-lifecycle-worker tests/spill-lifecycle-worker.cpp)
target_include_directories(kvmem-spill-lifecycle-worker PRIVATE tools)
target_link_libraries(kvmem-spill-lifecycle-worker PRIVATE kvmem)
find_package(Python3 COMPONENTS Interpreter QUIET)
if (Python3_Interpreter_FOUND)
    add_test(NAME kvmem-exl3-tokenizer-test
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_exl3_tokenizer.py)
    add_test(NAME kvmem-content-cache-http-evidence-test
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/content-cache-regression.py --self-test)
    set_tests_properties(kvmem-content-cache-http-evidence-test PROPERTIES TIMEOUT 30)
    add_test(NAME kvmem-spill-lifecycle-test
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spill_lifecycle.py
                $<TARGET_FILE:kvmem-spill-lifecycle-worker>)
    set_tests_properties(kvmem-spill-lifecycle-test PROPERTIES TIMEOUT 60)
endif()
option(KVMEM_BUILD_LLAMA "Build llama.cpp with the KVMem adapter" ON)
option(KVMEM_BUILD_SERVER_TESTS "Build model-free server compatibility tests" ${KVMEM_BUILD_LLAMA})
option(KVMEM_ROCM "Build KVMem with the HIP/ROCm backend" OFF)
option(KVMEM_CANN "Build KVMem with the Ascend CANN backend" OFF)
if (KVMEM_CANN AND KVMEM_ROCM)
    message(FATAL_ERROR "KVMEM_CANN and KVMEM_ROCM are mutually exclusive")
endif()
if (KVMEM_ROCM)
    set(GGML_HIP ON CACHE BOOL "ggml: use HIP" FORCE)
endif()
if (KVMEM_CANN)
    set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
    set(GGML_HIP OFF CACHE BOOL "ggml: use HIP" FORCE)
    set(GGML_CANN ON CACHE BOOL "ggml: use CANN" FORCE)
    if (NOT CANN_INSTALL_DIR)
        if (DEFINED ENV{ASCEND_TOOLKIT_HOME})
            set(CANN_INSTALL_DIR "$ENV{ASCEND_TOOLKIT_HOME}" CACHE PATH "CANN installation directory")
        elseif (DEFINED ENV{ASCEND_HOME_PATH})
            set(CANN_INSTALL_DIR "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN installation directory")
        else()
            message(FATAL_ERROR "KVMEM_CANN=ON requires CANN_INSTALL_DIR or ASCEND_TOOLKIT_HOME")
        endif()
    endif()
endif()

# GPU backend selection.
#   (default)      -> CUDA, the upstream KVMem target.
#   -DGGML_HIP=ON  -> ROCm/HIP on AMD.
# llama.cpp's HIP backend does not hipify: it compiles the very same
# ggml/src/ggml-cuda sources with AMD clang, so every KVMem hook that lives in
# ggml-cuda/llama.cpp carries over unchanged. Only the adapter's own runtime
# shim (src/adapter/llama-kvmem-gpu.h) and the stage-in kernel need a backend
# switch, which is what the KVMEM_GPU_BACKEND block below wires up.
if (KVMEM_BUILD_LLAMA AND KVMEM_CANN)
    set(KVMEM_GPU_BACKEND "CANN")
elseif (KVMEM_BUILD_LLAMA AND GGML_HIP)
    set(KVMEM_GPU_BACKEND "HIP")
else()
    set(KVMEM_GPU_BACKEND "CUDA")
endif()

if (KVMEM_BUILD_LLAMA OR KVMEM_BUILD_SERVER_TESTS)
    if (NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/backends/llamacpp/src/llama-kvmem-factory.h")
        message(FATAL_ERROR "Prepare the pinned backend first: python scripts/prepare-backends.py --backend llamacpp")
    endif()
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON ON CACHE BOOL "")
    if (KVMEM_BUILD_LLAMA)
        set(LLAMA_BUILD_TOOLS ON CACHE BOOL "")
    else()
        # Model-free server tests only need llama-common and mtmd, not the 13 upstream CLI tools.
        set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "")
        set(LLAMA_BUILD_MTMD ON CACHE BOOL "")
    endif()
endif()

if (KVMEM_BUILD_LLAMA)
    if (GGML_VULKAN AND KVMEM_GPU_BACKEND STREQUAL "HIP")
        message(FATAL_ERROR "The HIP/ROCm adapter does not support a combined Vulkan build.")
    endif()
    if (KVMEM_GPU_BACKEND STREQUAL "CUDA")
        # Let CMake discover nvcc (or honor CUDACXX/CMAKE_CUDA_COMPILER) and
        # let ggml select the local GPU architecture. This keeps the CUDA path
        # portable without changing its backend semantics.
        option(GGML_CUDA "ggml: use CUDA" ON)
        if (GGML_CUDA)
            enable_language(CUDA)
        endif()
    elseif (KVMEM_GPU_BACKEND STREQUAL "HIP")
        # ROCm: the CUDA backend must stay off and no CUDA arch may be forced.
        set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
        if (NOT ROCM_PATH)
            if (DEFINED ENV{ROCM_PATH})
                set(ROCM_PATH "$ENV{ROCM_PATH}")
            elseif (DEFINED ENV{HIP_PATH})
                set(ROCM_PATH "$ENV{HIP_PATH}")
            else()
                message(FATAL_ERROR
                    "GGML_HIP=ON but ROCM_PATH/HIP_PATH is not set. Point one of "
                    "them at your ROCm install, or pass -DROCM_PATH=<dir>.")
            endif()
        endif()
        file(TO_CMAKE_PATH "${ROCM_PATH}" ROCM_PATH)
        list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")
        list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib/cmake")

        # Respect an explicit target, but otherwise ask the installed ROCm
        # toolchain which AMD devices are present. A repository default such as
        # gfx1030/gfx1100 produces binaries that silently fail or run on the
        # wrong ISA when the checkout is moved to another machine.
        if (NOT GPU_TARGETS AND DEFINED ENV{GPU_TARGETS})
            set(GPU_TARGETS "$ENV{GPU_TARGETS}" CACHE STRING "AMD GPU targets for the HIP build")
        elseif (NOT GPU_TARGETS AND AMDGPU_TARGETS)
            set(GPU_TARGETS "${AMDGPU_TARGETS}" CACHE STRING "AMD GPU targets for the HIP build")
        elseif (NOT GPU_TARGETS AND DEFINED ENV{AMDGPU_TARGETS})
            set(GPU_TARGETS "$ENV{AMDGPU_TARGETS}" CACHE STRING "AMD GPU targets for the HIP build")
        endif()
        if (NOT GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
            find_program(KVMEM_AMDGPU_ARCH
                NAMES amdgpu-arch amdgpu-arch.exe
                HINTS "${ROCM_PATH}/bin" "${ROCM_PATH}/llvm/bin" "${ROCM_PATH}/lib/llvm/bin")
            if (KVMEM_AMDGPU_ARCH)
                execute_process(
                    COMMAND "${KVMEM_AMDGPU_ARCH}"
                    RESULT_VARIABLE KVMEM_AMDGPU_ARCH_RESULT
                    OUTPUT_VARIABLE KVMEM_DETECTED_GPU_TARGETS
                    ERROR_VARIABLE KVMEM_AMDGPU_ARCH_ERROR
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
                string(REPLACE "\r\n" ";" KVMEM_DETECTED_GPU_TARGETS "${KVMEM_DETECTED_GPU_TARGETS}")
                string(REPLACE "\n" ";" KVMEM_DETECTED_GPU_TARGETS "${KVMEM_DETECTED_GPU_TARGETS}")
                list(FILTER KVMEM_DETECTED_GPU_TARGETS EXCLUDE REGEX "^$")
                list(REMOVE_DUPLICATES KVMEM_DETECTED_GPU_TARGETS)
            endif()
            # WSL can expose HIP devices while LLVM's PCI-based probe is empty.
            if (NOT KVMEM_DETECTED_GPU_TARGETS AND NOT WIN32)
                find_program(KVMEM_ROCM_ENUM NAMES rocm_agent_enumerator
                    HINTS "${ROCM_PATH}/bin" NO_DEFAULT_PATH)
                if (KVMEM_ROCM_ENUM)
                    execute_process(COMMAND "${KVMEM_ROCM_ENUM}"
                        RESULT_VARIABLE KVMEM_AMDGPU_ARCH_RESULT
                        OUTPUT_VARIABLE KVMEM_ENUM_OUTPUT
                        ERROR_VARIABLE KVMEM_AMDGPU_ARCH_ERROR
                        OUTPUT_STRIP_TRAILING_WHITESPACE)
                    string(REGEX MATCHALL "gfx[0-9a-f]+" KVMEM_DETECTED_GPU_TARGETS "${KVMEM_ENUM_OUTPUT}")
                    list(FILTER KVMEM_DETECTED_GPU_TARGETS EXCLUDE REGEX "^gfx000$")
                    list(REMOVE_DUPLICATES KVMEM_DETECTED_GPU_TARGETS)
                endif()
            endif()
            if (KVMEM_AMDGPU_ARCH_RESULT EQUAL 0 AND KVMEM_DETECTED_GPU_TARGETS)
                set(GPU_TARGETS "${KVMEM_DETECTED_GPU_TARGETS}" CACHE STRING
                    "AMD GPU targets detected by amdgpu-arch")
            else()
                message(FATAL_ERROR
                    "Could not detect an AMD GPU architecture with amdgpu-arch. "
                    "Connect a supported GPU, or cross-compile explicitly with "
                    "-DGPU_TARGETS=<gfx...> (or set GPU_TARGETS in the environment). "
                    "amdgpu-arch reported: ${KVMEM_AMDGPU_ARCH_ERROR}")
            endif()
        endif()
        if (GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
            set(CMAKE_HIP_ARCHITECTURES "${GPU_TARGETS}")
        endif()

        # PR #33 enables HIP at the root; keep Windows on the CXX HIP path.
        if (NOT WIN32)
            cmake_minimum_required(VERSION 3.21)
            if (NOT CMAKE_HIP_COMPILER)
                find_program(KVMEM_HIP_CLANG NAMES clang++
                    HINTS "${ROCM_PATH}/llvm/bin" "${ROCM_PATH}/lib/llvm/bin" "${ROCM_PATH}/bin"
                    NO_DEFAULT_PATH REQUIRED)
                set(CMAKE_HIP_COMPILER "${KVMEM_HIP_CLANG}" CACHE FILEPATH "HIP compiler")
            endif()
            enable_language(HIP)
            set(CMAKE_HIP_STANDARD 17)
            set(CMAKE_HIP_STANDARD_REQUIRED ON)
        endif()

        # ggml-hip calls find_package(hip) in its own directory scope, so
        # hip::host / hip::device are not visible up here. Import them again for
        # the root scope (imported targets are not global by default).
        find_package(hip REQUIRED)

        message(STATUS "KVMem: ROCm/HIP backend, GPU_TARGETS=${GPU_TARGETS}, ROCM_PATH=${ROCM_PATH}")
    elseif (KVMEM_GPU_BACKEND STREQUAL "CANN")
        # The ggml-cann backend owns device discovery and ACL initialization.
        # The adapter's CANN shim is host-side and uses backend tensor callbacks
        # for page movement.
        set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
        set(GGML_HIP OFF CACHE BOOL "ggml: use HIP" FORCE)
        message(STATUS "KVMem: Ascend CANN backend, CANN_INSTALL_DIR=${CANN_INSTALL_DIR}")
    endif()
    # Default llama.cpp FA vec kernels are only F16/Q4_0/Q8_0/BF16. q5_0 KV
    # (and q4_1/q5_1) need this or FlashAttention refuses those types and
    # Qwen3.8 hybrid prefill collapses (~75 t/s vs ~500).
    set(GGML_CUDA_FA_QUANTS "all" CACHE STRING
        "compile all FlashAttention KV quants (needed for --kv-dtype q5_0)" FORCE)
    set(LLAMA_KVMEM ON CACHE BOOL "" FORCE)
    set(LLAMA_KVMEM_ROOT "${CMAKE_SOURCE_DIR}" CACHE PATH "" FORCE)
    add_subdirectory(backends/llamacpp)
    if (KVMEM_GPU_BACKEND STREQUAL "CANN")
        target_sources(llama PRIVATE
            "${CMAKE_SOURCE_DIR}/src/adapter/llama-kvmem-stagein-cann.cpp")
    endif()
    if (GGML_CUDA AND NOT KVMEM_ROCM)
        enable_language(CUDA)
        kvmem_enable_cuda_recall()
    endif()

    if (KVMEM_GPU_BACKEND STREQUAL "HIP")
        if (WIN32 AND EXISTS "${ROCM_PATH}/lib/llvm/amdgcn/bitcode/ocml.bc")
            set(KVMEM_ROCM_DEVICE_LIBS "--rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
            target_compile_options(ggml-hip PRIVATE "${KVMEM_ROCM_DEVICE_LIBS}")
        endif()
        # The stage-in kernels must be built by AMD clang with `-x hip`, exactly
        # how ggml-hip builds ggml-cuda/*.cu on Windows (CMake does not support
        # the HIP language there). They live in their own object library so
        # `-x hip` is confined to this single file: linking hip::host straight
        # into `llama` would turn every libllama translation unit into a HIP
        # device compilation unit.
        add_library(kvmem-stagein-hip OBJECT src/adapter/llama-kvmem-stagein.cu)
        if (WIN32)
            set_source_files_properties(src/adapter/llama-kvmem-stagein.cu PROPERTIES LANGUAGE CXX)
        else()
            set_source_files_properties(src/adapter/llama-kvmem-stagein.cu PROPERTIES LANGUAGE HIP)
            set_property(TARGET kvmem-stagein-hip PROPERTY HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
        endif()
        target_include_directories(kvmem-stagein-hip PRIVATE
            src/adapter
            kvmem/include
            backends/llamacpp/include
            backends/llamacpp/ggml/include)
        target_compile_definitions(kvmem-stagein-hip PRIVATE
            LLAMA_KVMEM=1
            GGML_USE_HIP
            __HIP_PLATFORM_AMD__=1)
        # HIP declares the runtime API [[nodiscard]] where CUDA does not, so the
        # adapter's intentional fire-and-forget cudaFree()/cudaEventDestroy()/
        # cudaStreamWaitEvent() statements warn only on this backend. clang tags
        # these -Wunused-value (not -Wunused-result); suppress precisely that,
        # only for the translation units that pull in the runtime shim, rather
        # than weakening diagnostics for all of libllama.
        target_compile_options(kvmem-stagein-hip PRIVATE
            -Wno-unused-result -Wno-unused-value)
        if (KVMEM_ROCM_DEVICE_LIBS)
            target_compile_options(kvmem-stagein-hip PRIVATE "${KVMEM_ROCM_DEVICE_LIBS}")
        endif()
        # No explicit -x hip / --offload-arch here: the hip::device interface
        # already contributes "-x hip --offload-arch=<CMAKE_HIP_ARCHITECTURES>",
        # which is how ggml-hip gets them too. Adding them a second time makes
        # CMake's option de-duplication emit a malformed "-x --offload-arch=...".
        if (WIN32)
            target_link_libraries(kvmem-stagein-hip PRIVATE hip::device)
        else()
            target_link_libraries(kvmem-stagein-hip PRIVATE hip::host)
        endif()
        target_sources(llama PRIVATE $<TARGET_OBJECTS:kvmem-stagein-hip>)

        # The adapter's host-side .cpp files call the HIP runtime directly, so
        # libllama needs the runtime too. hip::host is a bare INTERFACE target
        # (lib/cmake/hip/hip-targets.cmake) carrying only the amdhip64 link, so
        # this pulls in the import library without adding any compile option.
        target_link_libraries(llama PRIVATE hip::host)

        # Same [[nodiscard]] suppression as above, for the two adapter TUs that
        # include the runtime shim.
        set_source_files_properties(
            ${CMAKE_SOURCE_DIR}/src/adapter/llama-memory-kvmem.cpp
            ${CMAKE_SOURCE_DIR}/src/adapter/llama-memory-kvmem-mtp.cpp
            TARGET_DIRECTORY llama
            PROPERTIES COMPILE_OPTIONS "-Wno-unused-result;-Wno-unused-value")
    elseif (KVMEM_GPU_BACKEND STREQUAL "CANN")
        if (NOT TARGET ggml-cann)
            message(FATAL_ERROR "KVMEM_CANN=ON requires the ggml-cann backend")
        endif()
        target_compile_definitions(llama PRIVATE KVMEM_CANN=1)
        target_include_directories(llama PRIVATE
            "${CANN_INSTALL_DIR}/include"
            "${CANN_INSTALL_DIR}/include/aclnn"
            "${CANN_INSTALL_DIR}/acllib/include")
        target_link_libraries(llama PRIVATE ggml-cann)
    endif()

    add_executable(llama-kvmem-cli tools/llama-kvmem-cli.cpp tools/kvmem-spec.cpp)
    target_include_directories(llama-kvmem-cli PRIVATE
        src/adapter
        backends/llamacpp/include
        backends/llamacpp/common)
    target_link_libraries(llama-kvmem-cli PRIVATE llama llama-common kvmem)
    target_compile_features(llama-kvmem-cli PRIVATE cxx_std_17)

    add_executable(kvmem-speculative-shared-model-test tests/speculative-shared-model-test.cpp)
    target_link_libraries(kvmem-speculative-shared-model-test PRIVATE llama llama-common)
    target_compile_features(kvmem-speculative-shared-model-test PRIVATE cxx_std_17)
    add_test(NAME kvmem-speculative-shared-model-test COMMAND kvmem-speculative-shared-model-test)
    set_tests_properties(kvmem-speculative-shared-model-test PROPERTIES SKIP_RETURN_CODE 77)

    option(KVMEM_BUILD_PERF_TOOLS "Build manual fixed-token backend comparison driver" OFF)
    if (KVMEM_BUILD_PERF_TOOLS)
        add_executable(kvmem-llama-backend-perf tests/llama-backend-perf.cpp)
        target_include_directories(kvmem-llama-backend-perf PRIVATE src/adapter)
        target_compile_definitions(kvmem-llama-backend-perf PRIVATE KVMEM_BENCH_ADAPTER=1)
        target_link_libraries(kvmem-llama-backend-perf PRIVATE llama llama-common kvmem)
    endif()

    add_executable(llama-kvmem-server tools/kvmem-server-metrics.cpp tools/llama-kvmem-server.cpp tools/llama-kvmem-driver.cpp tools/kvmem-spec.cpp
        tools/kvmem-vision.cpp tools/kvmem-responses.cpp tools/kvmem-responses-stream.cpp tools/kvmem-server-mcp.cpp
        backends/llamacpp/tools/server/server-mcp.cpp
        backends/llamacpp/tools/server/server-common.cpp
        backends/llamacpp/tools/server/server-chat.cpp)
    target_include_directories(llama-kvmem-server PRIVATE
        kvmem/include
        src/adapter
        backends/llamacpp/src
        backends/llamacpp/include
        backends/llamacpp/common
        backends/llamacpp/tools/server
        backends/llamacpp/tools/mtmd
        backends/llamacpp/vendor
        backends/llamacpp/vendor/cpp-httplib)
    target_link_libraries(llama-kvmem-server PRIVATE llama llama-common cpp-httplib mtmd kvmem ${CMAKE_DL_LIBS})
    if (KVMEM_GPU_BACKEND STREQUAL "CUDA")
        find_package(CUDAToolkit QUIET)
        target_include_directories(llama-kvmem-server PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    endif()
    target_compile_features(llama-kvmem-server PRIVATE cxx_std_17)
    add_executable(kvmem-lane-conversations-test tests/lane-conversations-test.cpp
        tools/llama-kvmem-driver.cpp tools/kvmem-spec.cpp tools/kvmem-vision.cpp
        backends/llamacpp/tools/server/server-common.cpp
        backends/llamacpp/tools/server/server-chat.cpp)
    target_include_directories(kvmem-lane-conversations-test PRIVATE tools src/adapter
        backends/llamacpp/src backends/llamacpp/vendor backends/llamacpp/tools/server)
    target_link_libraries(kvmem-lane-conversations-test PRIVATE llama llama-common mtmd kvmem cpp-httplib)
    add_test(NAME kvmem-lane-conversations-test COMMAND kvmem-lane-conversations-test)
    # std::getenv is standard C++ and portable; MSVC marks it deprecated in
    # favour of the Windows-only _dupenv_s, and warns on the POSIX-ish helpers
    # the server uses for the diagnostics toggle (_putenv_s). Make the same
    # choice llama.cpp makes for its own sources. Set per target so it reaches
    # exactly the KVMem tools that read the environment (KVMEM_TRACE, ...).
    # target_compile_definitions takes a single target per call.
    if (WIN32)
        target_compile_definitions(llama-kvmem-cli    PRIVATE _CRT_SECURE_NO_WARNINGS)
        target_compile_definitions(llama-kvmem-server PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()

    # Run manually with an MTP GGUF path; no model is downloaded by CTest.
    # This test needs internal symbols. Windows static builds expose them;
    # shared PE builds export only the LLAMA_API surface.
    # The test also skips (exit 77) unless an MTP GGUF is supplied explicitly.
    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        add_executable(kvmem-mtp-kv-test tests/mtp-kv-test.cpp tools/kvmem-spec.cpp)
        target_include_directories(kvmem-mtp-kv-test PRIVATE src/adapter tools backends/llamacpp/src)
        target_link_libraries(kvmem-mtp-kv-test PRIVATE llama llama-common kvmem)
        if (GGML_CUDA)
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(kvmem-mtp-kv-test PRIVATE CUDA::cudart)
            target_compile_definitions(kvmem-mtp-kv-test PRIVATE KVMEM_TEST_CUDA)
            # Uses KVMEM_TEST_MODEL to compare actual device K/V across retrievals.
            add_test(NAME kvmem-layerwise-residency-test COMMAND kvmem-mtp-kv-test --layerwise)
            set_tests_properties(kvmem-layerwise-residency-test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)

            # Exercise the same transfer buffers without loading a model.
            add_executable(kvmem-cuda-scratch-test tests/cuda-scratch-test.cpp)
            target_include_directories(kvmem-cuda-scratch-test PRIVATE src/adapter)
            target_link_libraries(kvmem-cuda-scratch-test PRIVATE llama CUDA::cudart)
            add_test(NAME kvmem-cuda-scratch-test COMMAND kvmem-cuda-scratch-test)
            set_tests_properties(kvmem-cuda-scratch-test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
        endif()
        add_test(NAME kvmem-mtp-kv-test COMMAND kvmem-mtp-kv-test)
        set_tests_properties(kvmem-mtp-kv-test PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    find_package(Python3 QUIET COMPONENTS Interpreter)
    if (Python3_Interpreter_FOUND)
        add_test(NAME kvmem-gemma4-query-regression
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemma4-query-regression.py
                --exe $<TARGET_FILE:llama-kvmem-server>
                --out ${CMAKE_CURRENT_BINARY_DIR}/gemma4-query-regression)
        set_tests_properties(kvmem-gemma4-query-regression
            PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE)
        add_test(NAME kvmem-session-restore-regression
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/session-restore-regression.py
                --exe $<TARGET_FILE:llama-kvmem-server>
                --out ${CMAKE_CURRENT_BINARY_DIR}/session-restore-regression)
        add_test(NAME kvmem-session-restore-mtp-regression
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/session-restore-regression.py
                --exe $<TARGET_FILE:llama-kvmem-server> --mtp
                --out ${CMAKE_CURRENT_BINARY_DIR}/session-restore-mtp-regression)
        add_test(NAME kvmem-session-restore-mtp-small-block-regression
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/session-restore-regression.py
                --exe $<TARGET_FILE:llama-kvmem-server> --mtp --block-tokens 32 --turns 12 --cancel-rounds 3
                --out ${CMAKE_CURRENT_BINARY_DIR}/session-restore-mtp-small-block-regression)
        set_tests_properties(kvmem-session-restore-regression kvmem-session-restore-mtp-regression
            kvmem-session-restore-mtp-small-block-regression
            PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900 RUN_SERIAL TRUE)
        add_test(NAME kvmem-prefix-reuse-regression
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/prefix-reuse-regression.py
                --exe $<TARGET_FILE:llama-kvmem-server>
                --out ${CMAKE_CURRENT_BINARY_DIR}/prefix-reuse-regression)
        add_test(NAME kvmem-prefix-reuse-mtp-regression
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/prefix-reuse-regression.py
                --exe $<TARGET_FILE:llama-kvmem-server> --mtp --sessions 1 --turns 12
                --out ${CMAKE_CURRENT_BINARY_DIR}/prefix-reuse-mtp-regression)
        set_tests_properties(kvmem-prefix-reuse-regression kvmem-prefix-reuse-mtp-regression
            PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900 RUN_SERIAL TRUE)
    endif()

    add_executable(kvmem-checkpoint-tail-test tests/checkpoint-tail-test.cpp)
    target_include_directories(kvmem-checkpoint-tail-test PRIVATE src/adapter)
    target_link_libraries(kvmem-checkpoint-tail-test PRIVATE llama kvmem)
    add_test(NAME kvmem-checkpoint-tail-test COMMAND kvmem-checkpoint-tail-test)
    add_test(NAME kvmem-checkpoint-packed-prefix COMMAND kvmem-checkpoint-tail-test --packed-prefix)
    set_tests_properties(kvmem-checkpoint-tail-test PROPERTIES SKIP_RETURN_CODE 77)

    # Requires a supplied Gemma-4 model and private native memory symbols.
    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        add_executable(kvmem-gemma4-prepare-test tests/gemma4-prepare-test.cpp)
        target_include_directories(kvmem-gemma4-prepare-test PRIVATE src/adapter backends/llamacpp/src)
        target_link_libraries(kvmem-gemma4-prepare-test PRIVATE llama kvmem)
        add_test(NAME kvmem-gemma4-prepare-test COMMAND kvmem-gemma4-prepare-test)
        set_tests_properties(kvmem-gemma4-prepare-test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
    endif()

    add_executable(kvmem-gdn-replay-test tests/gdn-replay-test.cpp)
    add_executable(kvmem-bonsai-quant-test tests/bonsai-quant-test.cpp)
    target_include_directories(kvmem-bonsai-quant-test PRIVATE backends/llamacpp/ggml/src)
    target_link_libraries(kvmem-bonsai-quant-test PRIVATE ggml)
    if (GGML_CUDA)
        target_compile_definitions(kvmem-bonsai-quant-test PRIVATE KVMEM_TEST_CUDA)
    endif()
    add_test(NAME kvmem-bonsai-quant-cpu COMMAND kvmem-bonsai-quant-test)
    target_include_directories(kvmem-gdn-replay-test PRIVATE src/adapter)
    target_link_libraries(kvmem-gdn-replay-test PRIVATE ggml)
    if (GGML_CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_include_directories(kvmem-gdn-replay-test PRIVATE backends/llamacpp/ggml/src)
        target_link_libraries(kvmem-gdn-replay-test PRIVATE CUDA::cudart)
        target_compile_definitions(kvmem-gdn-replay-test PRIVATE KVMEM_TEST_CUDA)
    endif()
    add_test(NAME kvmem-gdn-replay-test COMMAND kvmem-gdn-replay-test)
    set_tests_properties(kvmem-gdn-replay-test PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(kvmem-llama-commit-order-test tests/llama-commit-order-test.cpp)
    target_include_directories(kvmem-llama-commit-order-test PRIVATE src/adapter kvmem/include)
    target_link_libraries(kvmem-llama-commit-order-test PRIVATE llama)
    add_test(NAME kvmem-llama-commit-order-test COMMAND kvmem-llama-commit-order-test)
    set_tests_properties(kvmem-llama-commit-order-test PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(kvmem-gdn-output-fusion-test tests/gdn-output-fusion-test.cpp)
    target_link_libraries(kvmem-gdn-output-fusion-test PRIVATE ggml)
    add_test(NAME kvmem-gdn-output-fusion-test COMMAND ${CMAKE_COMMAND} -E env
        --unset=KVMEM_GDN_OUT_FUSION $<TARGET_FILE:kvmem-gdn-output-fusion-test>)
    set_tests_properties(kvmem-gdn-output-fusion-test PROPERTIES SKIP_RETURN_CODE 77)

elseif (KVMEM_BUILD_SERVER_TESTS)
    # These tests use llama-common and mtmd, without the GPU-only KVMem adapter.
    set(LLAMA_KVMEM OFF CACHE BOOL "" FORCE)
    add_subdirectory(backends/llamacpp)
endif()

if (KVMEM_BUILD_SERVER_TESTS)
    # Uses internal llama.cpp classes and a test-only SealKV backend, without model weights.
    if (NOT GGML_CUDA AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
        add_executable(kvmem-sealkv-copy-test tests/sealkv-copy-test.cpp)
        target_include_directories(kvmem-sealkv-copy-test PRIVATE
            backends/llamacpp/src backends/llamacpp/ggml/src/ggml-cuda/sealkv)
        target_link_libraries(kvmem-sealkv-copy-test PRIVATE llama)
        add_test(NAME kvmem-sealkv-copy-test COMMAND kvmem-sealkv-copy-test)
    endif()

    add_executable(kvmem-http-pool-test tests/http-pool-test.cpp)
    target_include_directories(kvmem-http-pool-test PRIVATE tools backends/llamacpp/vendor/cpp-httplib)
    target_link_libraries(kvmem-http-pool-test PRIVATE cpp-httplib Threads::Threads)
    add_test(NAME kvmem-http-pool-test COMMAND kvmem-http-pool-test)
    set_tests_properties(kvmem-http-pool-test PROPERTIES TIMEOUT 30)

    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(kvmem-http-host-memory-test tests/http-host-memory-test.cpp)
        target_include_directories(kvmem-http-host-memory-test PRIVATE tools backends/llamacpp/vendor/cpp-httplib)
        target_link_libraries(kvmem-http-host-memory-test PRIVATE kvmem cpp-httplib Threads::Threads)
        add_test(NAME kvmem-http-host-memory-test COMMAND kvmem-http-host-memory-test)
        set_tests_properties(kvmem-http-host-memory-test PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
    endif()

    add_executable(kvmem-reasoning-budget-test tests/reasoning-budget-test.cpp)
    target_include_directories(kvmem-reasoning-budget-test PRIVATE tools kvmem/include)
    target_link_libraries(kvmem-reasoning-budget-test PRIVATE llama-common)
    add_test(NAME kvmem-reasoning-budget-test COMMAND kvmem-reasoning-budget-test)

    add_executable(kvmem-chat-template-test tests/chat-template-test.cpp)
    target_include_directories(kvmem-chat-template-test PRIVATE tools)
    target_link_libraries(kvmem-chat-template-test PRIVATE llama-common)
    add_test(NAME kvmem-chat-template-test COMMAND kvmem-chat-template-test)

    add_executable(kvmem-chat-id-test tests/chat-id-test.cpp)
    target_include_directories(kvmem-chat-id-test PRIVATE tools)
    target_link_libraries(kvmem-chat-id-test PRIVATE llama-common)
    add_test(NAME kvmem-chat-id-test COMMAND kvmem-chat-id-test)

    add_executable(kvmem-server-options-test tests/server-options-test.cpp)
    target_include_directories(kvmem-server-options-test PRIVATE tools kvmem/include backends/llamacpp/include backends/llamacpp/ggml/include)
    add_test(NAME kvmem-server-options-test COMMAND kvmem-server-options-test)

    find_package(Threads REQUIRED)
    add_executable(kvmem-monitor-test tests/monitor-test.cpp)
    target_include_directories(kvmem-monitor-test PRIVATE kvmem/include backends/llamacpp/vendor ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(kvmem-monitor-test PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME kvmem-monitor-test COMMAND kvmem-monitor-test)
    add_executable(kvmem-server-metrics-test tests/server-metrics-test.cpp
        tools/kvmem-server-metrics.cpp backends/llamacpp/tools/server/server-common.cpp)
    target_include_directories(kvmem-server-metrics-test PRIVATE tools backends/llamacpp/tools/server
        backends/llamacpp/tools/mtmd backends/llamacpp/vendor backends/llamacpp/vendor/cpp-httplib)
    target_link_libraries(kvmem-server-metrics-test PRIVATE llama-common mtmd cpp-httplib)
    add_test(NAME kvmem-server-metrics-test COMMAND kvmem-server-metrics-test)
    add_executable(kvmem-server-progress-test tests/server-progress-test.cpp)
    target_include_directories(kvmem-server-progress-test PRIVATE tools backends/llamacpp/vendor)
    target_link_libraries(kvmem-server-progress-test PRIVATE Threads::Threads)
    add_test(NAME kvmem-server-progress-test COMMAND kvmem-server-progress-test)

    add_executable(kvmem-output-limit-test tests/output-limit-test.cpp)
    target_include_directories(kvmem-output-limit-test PRIVATE tools backends/llamacpp/vendor/cpp-httplib)
    target_link_libraries(kvmem-output-limit-test PRIVATE llama-common cpp-httplib)
    add_test(NAME kvmem-output-limit-test COMMAND kvmem-output-limit-test)

    add_executable(kvmem-responses-test tests/responses-test.cpp tests/responses-media-test.cpp
        tools/kvmem-responses.cpp tools/kvmem-responses-stream.cpp
        backends/llamacpp/tools/server/server-chat.cpp backends/llamacpp/tools/server/server-common.cpp)
    target_include_directories(kvmem-responses-test PRIVATE
        tools backends/llamacpp/common backends/llamacpp/include backends/llamacpp/ggml/include
        backends/llamacpp/tools/server backends/llamacpp/tools/mtmd backends/llamacpp/vendor
        backends/llamacpp/vendor/cpp-httplib)
    target_link_libraries(kvmem-responses-test PRIVATE llama-common mtmd cpp-httplib nlohmann)
    add_test(NAME kvmem-responses-test COMMAND kvmem-responses-test)

    add_executable(kvmem-vision-preencode-test tests/vision-preencode-test.cpp tests/vision-preencode-media-test.cpp
        backends/llamacpp/tools/server/server-common.cpp)
    target_include_directories(kvmem-vision-preencode-test PRIVATE
        tools backends/llamacpp/common backends/llamacpp/include backends/llamacpp/ggml/include
        backends/llamacpp/tools/server backends/llamacpp/tools/mtmd backends/llamacpp/vendor
        backends/llamacpp/vendor/cpp-httplib)
    target_link_libraries(kvmem-vision-preencode-test PRIVATE llama-common mtmd cpp-httplib nlohmann)
    add_test(NAME kvmem-vision-preencode-test COMMAND kvmem-vision-preencode-test)
endif()
