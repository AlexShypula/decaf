cmake_minimum_required(VERSION 3.13)
project(juliet_decompeval C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED OFF)
set(CMAKE_C_EXTENSIONS ON)

# Where {testcase}/bad.c,good.c files live. Pass -DSOURCE_DIR=...
set(SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src" CACHE PATH
    "Decompiled source root")

# Opt-in: force-include common_headers.h (catch-all fallback for decompiled)
option(USE_COMMON_HEADERS  "Force-include common_headers.h" OFF)

# Opt-in: force-include juliet_helpers.h (stub fallback for decompiled code
# that still has #include "std_testcase.h")
option(USE_JULIET_HELPERS  "Force-include juliet_helpers.h" OFF)

# Opt-in: add the real Juliet testcasesupport/ to the include path.
# Use this for _reference so #include "std_testcase.h" resolves correctly.
set(JULIET_SUPPORT_DIR "" CACHE PATH
    "Path to Juliet testcasesupport/ directory (adds -I for std_testcase.h)")

set(SHARED_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH
    "Directory containing common_headers.h / juliet_helpers.h")

file(GLOB_RECURSE BAD_FILES  CONFIGURE_DEPENDS "${SOURCE_DIR}/*/bad.c")
file(GLOB_RECURSE GOOD_FILES CONFIGURE_DEPENDS "${SOURCE_DIR}/*/good.c")
set(ALL_FILES ${BAD_FILES} ${GOOD_FILES})

list(LENGTH ALL_FILES N_FILES)
message(STATUS "decompeval: found ${N_FILES} files under ${SOURCE_DIR}")
if(N_FILES EQUAL 0)
    message(FATAL_ERROR "No bad.c/good.c under ${SOURCE_DIR}")
endif()

set(COMMON_FLAGS
    -w -fno-strict-aliasing -fcommon -fno-builtin -g
)
if(USE_COMMON_HEADERS)
    list(APPEND COMMON_FLAGS "-include" "${SHARED_DIR}/common_headers.h")
    message(STATUS "decompeval: force-including common_headers.h")
endif()
if(USE_JULIET_HELPERS)
    list(APPEND COMMON_FLAGS "-include" "${SHARED_DIR}/juliet_helpers.h")
    message(STATUS "decompeval: force-including juliet_helpers.h")
endif()
if(JULIET_SUPPORT_DIR)
    list(APPEND COMMON_FLAGS "-I" "${JULIET_SUPPORT_DIR}")
    message(STATUS "decompeval: adding Juliet support include: ${JULIET_SUPPORT_DIR}")
endif()

set(FAIL_LOG "${CMAKE_CURRENT_BINARY_DIR}/build_failures.txt")
file(WRITE "${FAIL_LOG}" "")

set(ALL_OBJ_TARGETS "")
foreach(src IN LISTS ALL_FILES)
    file(RELATIVE_PATH rel "${SOURCE_DIR}" "${src}")
    string(REGEX REPLACE "[^A-Za-z0-9_]" "_" tgt "${rel}")
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/objs/${rel}.o")
    get_filename_component(obj_dir "${obj}" DIRECTORY)

    add_custom_command(
        OUTPUT  "${obj}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${obj_dir}"
        COMMAND sh -c "'${CMAKE_C_COMPILER}' $@ -c '${src}' -o '${obj}' \
                       || (echo '${rel}' >> '${FAIL_LOG}' && touch '${obj}')"
                _ ${COMMON_FLAGS}
        DEPENDS "${src}"
        COMMENT "Compiling ${rel}"
        VERBATIM
    )
    add_custom_target("obj_${tgt}" DEPENDS "${obj}")
    list(APPEND ALL_OBJ_TARGETS "obj_${tgt}")
endforeach()

add_custom_target(all_objs ALL DEPENDS ${ALL_OBJ_TARGETS})
