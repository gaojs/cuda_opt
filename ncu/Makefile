NVCC_FLAGS := -arch=sm_89 -O2 -lineinfo

all:
	mkdir -p bin
	nvcc $(NVCC_FLAGS) -o bin/add src/add.cu

.PHONY: run
run: all
	LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 ./bin/add

.PHONY: ncu
ncu: all
	LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
	ncu --set full -k add_coalesced -c 1 -o prof_coalesced --force-overwrite ./bin/add
	LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
	ncu --set full -k add_strided   -c 1 -o prof_strided   --force-overwrite ./bin/add

.PHONY: clean
clean:
	rm -rf bin *.ncu-rep
