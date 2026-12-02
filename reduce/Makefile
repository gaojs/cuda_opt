NVCC_FLAGS := -arch=sm_89

all:
	mkdir -p bin
	nvcc $(NVCC_FLAGS) -o bin/reduce_v0 reduce_v0_baseline.cu
	nvcc $(NVCC_FLAGS) -o bin/reduce_v1 reduce_v1_no_divergence_branch.cu
	nvcc $(NVCC_FLAGS) -o bin/reduce_v2 reduce_v2_no_bank_conflict.cu
	nvcc $(NVCC_FLAGS) -o bin/reduce_v3 reduce_v3_add_during_load.cu
	nvcc $(NVCC_FLAGS) -o bin/reduce_v4 reduce_v4_unroll_last_warp.cu
	nvcc $(NVCC_FLAGS) -o bin/reduce_v5 reduce_v5_completely_unroll.cu
	nvcc $(NVCC_FLAGS) -o bin/reduce_v6 reduce_v6_multi_add.cu
	nvcc $(NVCC_FLAGS) -o bin/reduce_v7 reduce_v7_shuffle.cu
