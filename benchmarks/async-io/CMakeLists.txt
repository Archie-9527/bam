make_benchmark(async-io-benchmark-module async-io-bench "main.cu")

if (BAM_IO_PROFILE AND TARGET async-io-benchmark-module)
    target_compile_definitions(async-io-benchmark-module PRIVATE BAM_IO_PROFILE)
endif ()
