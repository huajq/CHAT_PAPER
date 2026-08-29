set(CMAKE_CXX_FLAGS_RELEASE "-O3 -g")
file(GLOB artrowexsrc "*.cpp" "*.h")

add_library(artrowex STATIC ${artrowexsrc})

target_include_directories(artrowex PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

