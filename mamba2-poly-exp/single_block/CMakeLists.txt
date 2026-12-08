# Builds block_ckks (OpenFHE CKKS). block_poly / block_exact need no CMake (see their headers).
#   cmake -S single_block -B single_block/build -DCMAKE_BUILD_TYPE=Release [-DOpenFHE_DIR=<prefix>/lib/OpenFHE]
#   cmake --build single_block/build -j
cmake_minimum_required(VERSION 3.12)
project(single_block_ckks CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(OpenFHE CONFIG REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenFHE_CXX_FLAGS}")
include_directories(${OPENMP_INCLUDES} ${OpenFHE_INCLUDE} ${OpenFHE_INCLUDE}/third-party/include
                    ${OpenFHE_INCLUDE}/core ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe)
link_directories(${OpenFHE_LIBDIR} ${OPENMP_LIBRARIES})
add_executable(block_ckks block_ckks.cpp)
if(BUILD_STATIC)
  target_link_libraries(block_ckks ${OpenFHE_STATIC_LIBRARIES})
else()
  target_link_libraries(block_ckks ${OpenFHE_SHARED_LIBRARIES})
endif()
