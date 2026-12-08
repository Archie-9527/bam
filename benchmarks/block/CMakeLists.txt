cmake_minimum_required (VERSION 3.22)
project (libnvm-benchmarks)

set (THREADS_PREFER_PTHREAD_FLAG ON)
find_package (Threads REQUIRED)

find_package (CUDA 8.0 REQUIRED)



make_benchmark (block-benchmark-module block-bench "main.cu;")

if (BAM_IO_PROFILE AND TARGET block-benchmark-module)
    target_compile_definitions(block-benchmark-module PRIVATE BAM_IO_PROFILE)
endif ()

make_benchmark_choice (block-benchmark block-benchmark-smartio block-benchmark-module)
