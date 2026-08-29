add_subdirectory(lib/ARTROWEX)

file(GLOB HYDRALIST_SOURCES 
    "src/*.cpp"
    "src/*.h"
)

add_library(hydralist STATIC ${HYDRALIST_SOURCES})

set_target_properties(hydralist PROPERTIES
    CXX_STANDARD 14
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

target_include_directories(hydralist
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(hydralist PUBLIC artrowex)