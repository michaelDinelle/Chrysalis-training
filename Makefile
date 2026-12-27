# Build for the installed device, or cross-compile with make SM=103.
SHELL := /bin/bash
CUDA ?= /usr/local/cuda
export PATH := $(CURDIR)/.cache/blood/bin:$(CUDA)/bin:$(PATH)
export BLOOD_TOOLCHAIN := local
export LD_LIBRARY_PATH := $(CURDIR)/lib:$(CUDA)/lib64:$(LD_LIBRARY_PATH)
SM ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 | tr -d '. ')
OBJ := .cache/obj-$(SM)
DEPS ?= .cache/fa2
NVCC := $(CUDA)/bin/nvcc
NV := -std=c++17 -O3 --use_fast_math -lineinfo -Xcompiler=-fPIC,-pthread
KERNELS := $(patsubst native/%.cu,$(OBJ)/%.o,$(wildcard native/*.cu))
.PHONY: all test verify stream app lib/libchcuda.so
all: chrysalis lib/libeval.so app

# Isolate Blood from weights, dependency links and live experiment directories.
HOST := .cache/controller
$(HOST)/main.blood: main.blood package.blood
	mkdir -p $(HOST)/lib
	cp package.blood main.blood $(HOST)/

$(OBJ):
	mkdir -p $@
$(DEPS)/ready: native/attention-deps.sh
	sh $< $(DEPS)
	touch $@
$(OBJ)/attention.o: native/attention.cu native/attention.h $(DEPS)/ready | $(OBJ)
	$(NVCC) $(NV) -arch=sm_$(SM) --expt-relaxed-constexpr --expt-extended-lambda --split-compile=3 -I$(DEPS)/flash -I$(DEPS)/cutlass/include -c $< -o $@
$(OBJ)/moe.o: native/moe.cu native/moe.h $(DEPS)/ready | $(OBJ)
	$(NVCC) $(NV) -arch=sm_$(SM) --expt-relaxed-constexpr --expt-extended-lambda -I$(DEPS)/cutlass/include -c $< -o $@
$(OBJ)/fp4.o: native/fp4.cu native/fp4.h | $(OBJ)
	$(NVCC) $(NV) -arch=sm_$(SM)a -c $< -o $@
$(OBJ)/%.o: native/%.cu $(wildcard native/*.cuh native/*.h) | $(OBJ)
	$(NVCC) $(NV) -arch=sm_$(SM) -c $< -o $@
# The reference adapters feed the same immutable packed-data reducer.
lib/libeval.so: native/eval.cu native/eval.h
	mkdir -p lib
	g++ -O3 -std=c++17 -x c++ -fPIC -shared native/eval.cu -o $@.tmp
	mv $@.tmp $@
$(OBJ)/libchcuda.so: $(KERNELS)
	mkdir -p $(@D)
	g++ -shared -Wl,-z,defs -o $@.tmp $^ -L$(CUDA)/lib64 -lcudart -lcuda -lcublas -lcublasLt -lnccl -l:libzstd.so.1 -ldl -pthread
	mv $@.tmp $@
# Reselect the requested device library even when switching back to a
# previously compiled SM. Atomic replacement leaves loaded libraries alone.
lib/libchcuda.so: $(OBJ)/libchcuda.so
	mkdir -p lib
	test $< -ef $@ || { ln -f $< $@.tmp && mv $@.tmp $@; }
chrysalis: $(HOST)/main.blood lib/libchcuda.so
	test lib/libchcuda.so -ef $(HOST)/lib/libchcuda.so || ln -f lib/libchcuda.so $(HOST)/lib/libchcuda.so
	cd $(HOST) && blood build app.main --release -o $(abspath $@)

$(OBJ)/stream-test: native/data.cu native/data.h | $(OBJ)
	$(NVCC) $(NV) -arch=sm_$(SM) -DCH_CHECK_STREAM $< -o $@

# Both servers, the measurement CLI and the browser clients share one
# pinned workspace. The CUDA library is linked only by the inference child.
app: lib/libchcuda.so
	bash control/build.sh

stream: $(OBJ)/stream-test lib/libeval.so app
	mkdir -p .cache/v4
	CH_STREAM_CHECK=$(abspath $(OBJ)/stream-test) flock -n .cache/v4/builder.lock ./lab stream

test: $(HOST)/main.blood $(OBJ)/stream-test app
	$(OBJ)/stream-test data/train 80 120 100 50
	cd $(HOST) && blood test --engine vm
	bash control/build.sh test
	bash control/check.sh

verify: test
	./lab check-original
	./lab check-holdout
	test -s data/eval.bin
	test -x ./chrysalis
	test -s lib/libeval.so
	./lab verify
	ldd lib/libchcuda.so | (! grep -E 'not found|libtorch|libpython')
