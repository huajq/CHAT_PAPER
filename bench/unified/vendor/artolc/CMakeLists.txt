file(GLOB artsrc "*.cpp" "*.h")

add_library(art STATIC ${artsrc})

find_package(TBB REQUIRED)
find_library(JEMALLOC_LIB jemalloc)

target_link_libraries (art TBB::tbb ${JEMALLOC_LIB})

target_include_directories(art PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)
