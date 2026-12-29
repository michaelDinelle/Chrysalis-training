# Build for the installed device, or cross-compile with make SM=103.
SHELL := /bin/bash
CUDA ?= /usr/local/cuda
export PATH := $(CURDIR)/.cache/blood/bin:$(CUDA)/bin:$(PATH)
export BLOOD_TOOLCHAIN := local
export LD_LIBRARY_PATH := $(CURDIR)/lib:$(CUDA)/lib64:$(LD_LIBRARY_PATH)
ifneq ($(strip $(MAKECMDGOALS)),)
ifeq ($(filter-out regression scan-secrets,$(MAKECMDGOALS)),)
SM := unused
endif
endif
SM ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 | tr -d '. ')
OBJ := .cache/obj-$(SM)
DEPS ?= .cache/fa2
NVCC := $(CUDA)/bin/nvcc
NV := -std=c++17 -O3 --use_fast_math -lineinfo -Xcompiler=-fPIC,-pthread
KERNELS := $(patsubst native/%.cu,$(OBJ)/%.o,$(filter-out native/data.cu,$(wildcard native/*.cu)))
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
$(OBJ)/screened.o: native/data.cu model/stream.cuh model/masks.h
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
app: lib/libchcuda.so lib/v1/libchcuda.so
	bash control/build.sh

stream: $(OBJ)/stream-test lib/libeval.so app
	mkdir -p .cache/v4
	CH_STREAM_CHECK=$(abspath $(OBJ)/stream-test) flock -n .cache/v4/builder.lock ./lab stream

test: $(HOST)/main.blood $(OBJ)/stream-test app recovery-test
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


# V1 and V3 keep distinct attention tile shapes and rounding modes. Both
# engines link the same immutable evaluator and read the same output ABI.
FIRST := .cache/first-$(SM)
V1NV := -std=c++17 -O3 --expt-relaxed-constexpr --expt-extended-lambda -Xcompiler=-fPIC,-pthread -arch=sm_$(SM) -I native -I $(FIRST)/fla -I $(DEPS)/cutlass/include
CH_REFERENCE_PREFIX ?= $(CURDIR)/.venv
$(FIRST):
	mkdir -p $@
$(FIRST)/fla/fla.a: model/fla.sh | $(FIRST)
	CH_REFERENCE_PREFIX="$(CH_REFERENCE_PREFIX)" bash $< $(FIRST)/fla
$(FIRST)/attention.o: native/attention.cu native/attention.h $(DEPS)/ready | $(FIRST)
	$(NVCC) $(V1NV) --split-compile=3 -I$(DEPS)/flash -DCH_V1_ATTENTION -c $< -o $@
$(FIRST)/groups.o: model/groups.cu $(DEPS)/ready | $(FIRST)
	$(NVCC) $(V1NV) -c $< -o $@
$(FIRST)/engine.o: model/engine.cu model/seed.cu $(wildcard model/*.cuh model/*.h) native/attention.h native/data.cu native/data.h native/eval.h $(FIRST)/fla/fla.a | $(FIRST)
	$(NVCC) $(V1NV) -Xcompiler=-mavx2,-mfma -I"$(CH_REFERENCE_PREFIX)/lib/python3.12/site-packages/torch/include" -I model -c $< -o $@
$(FIRST)/libchcuda.so: $(FIRST)/engine.o $(FIRST)/groups.o $(FIRST)/attention.o $(OBJ)/eval.o $(FIRST)/fla/fla.a
	g++ -shared -Wl,-z,defs -o $@.tmp $^ -L$(CUDA)/lib64 -lcudart -lcuda -lcublas -lcublasLt -l:libjson-c.so.5 -pthread -ldl
	mv $@.tmp $@
.PHONY: lib/v1/libchcuda.so verify-v1 production-data dry-run recovery-test
production-data: app
	bash post/production.sh prepare
dry-run:
	bash post/production.sh dry-run
recovery-test: | $(OBJ)
	g++ -O2 -msse4.2 -std=c++17 model/recovery_test.cc -o $(OBJ)/recovery-test
	@tmp=$$(mktemp -d); trap 'rm -rf -- "$$tmp"' EXIT; $(OBJ)/recovery-test "$$tmp"
lib/v1/libchcuda.so: $(FIRST)/libchcuda.so
	mkdir -p lib/v1
	test $< -ef $@ || { ln -f $< $@.tmp && mv $@.tmp $@; }
	ldd $@ | (! grep -E 'not found|libtorch|libpython')
verify-v1: lib/v1/libchcuda.so
	bash model/verify.sh
# Artificial records only. The manual GPU test writes no run or score.
$(OBJ)/continuity-test: model/continuity_test.cu model/stream.cuh native/data.cu lib/v1/libchcuda.so | $(OBJ)
	$(NVCC) -std=c++17 -O2 -arch=sm_$(SM) -I native -Xcompiler=-pthread $< -Llib/v1 -lchcuda -o $@
.PHONY: verify-targets verify-continuity
verify-targets: $(OBJ)/continuity-test
	LD_LIBRARY_PATH="$(CURDIR)/lib/v1:$(CUDA)/lib64" $<
.PHONY: verify-exposure
verify-exposure: $(OBJ)/continuity-test
	@set -o pipefail; ./lab token-lengths | LD_LIBRARY_PATH="$(CURDIR)/lib/v1:$(CUDA)/lib64" $< --exposure
verify-continuity: $(OBJ)/continuity-test
	@set -e; exec 8<>logs/generation.lock; flock -nx 8; exec 9<>logs/trial.lock; flock -nx 9; \
	  cmp .cache/v1-parity/libchcuda.so lib/v1/libchcuda.so; \
	  tmp=$$(mktemp -d); trap 'rm -rf -- "$$tmp"' EXIT; \
	  LD_LIBRARY_PATH="$(CURDIR)/lib/v1:$(CUDA)/lib64" $< --gpu "$$tmp/check"

# Research controls are opt-in. A build never trains or evaluates a model.
STUDY := native/study
AB := $(FIRST)/ablation
.PHONY: study-build verify-study scale-kit
study-build: all lib/ablation/libchcuda.so $(OBJ)/study-test $(OBJ)/serving-test $(OBJ)/causal-test $(AB)/replay $(AB)/knockout
$(OBJ)/study-test: $(STUDY)/study_test.cc $(OBJ)/moe.o native/data.cu model/stream.cuh model/masks.h
	$(NVCC) $(NV) -arch=sm_$(SM) -I native -x cu -c $< -o $@.o
	$(NVCC) $@.o $(OBJ)/moe.o -lcublas -o $@
$(OBJ)/causal-test: $(STUDY)/causal_test.cu native/model.cu $(filter-out $(OBJ)/model.o,$(KERNELS))
	$(NVCC) $(NV) -arch=sm_$(SM) -I native -c $< -o $@.o
	$(CXX) $@.o $(filter %.o,$^) -L$(CUDA)/lib64 -lcudart -lcuda -lcublas -lcublasLt -lnccl -l:libzstd.so.1 -ldl -pthread -o $@
$(OBJ)/serving-test: $(STUDY)/serving_test.cc | $(OBJ)
	$(CXX) -std=c++17 -O3 -I$(CUDA)/include $< -o $@ -L$(CUDA)/lib64 -lcudart -ldl
$(AB)/patched: $(STUDY)/v1_control.patch $(wildcard model/*.cuh model/*.h model/*.cu)
	mkdir -p $(AB)
	cp -p model/*.{cuh,h,cu} $(AB)/
	patch --fuzz=0 -s -d $(AB) -p1 < $<
	touch $@
# Staged copies keep the frozen V1 implementation and release ABI intact.
AB_OBJS := $(FIRST)/attention.o $(FIRST)/groups.o $(OBJ)/eval.o $(FIRST)/fla/fla.a
AB_LIBS := -L$(CUDA)/lib64 -lcudart -lcuda -lcublas -lcublasLt -l:libjson-c.so.5 -pthread -ldl
$(AB)/%.o: $(STUDY)/%.cc $(STUDY)/v1_control.cc $(AB)/patched $(FIRST)/fla/fla.a
	$(NVCC) $(V1NV) -Xcompiler=-mavx2,-mfma -I$(AB) -I"$(CH_REFERENCE_PREFIX)/lib/python3.12/site-packages/torch/include" -x cu -c $< -o $@
$(AB)/knockout: $(AB)/knockout.o $(AB_OBJS)
	$(CXX) -o $@ $^ $(AB_LIBS)
lib/ablation/libchcuda.so: $(AB)/v1_control.o $(AB_OBJS)
	mkdir -p $(@D)
	$(CXX) -shared -Wl,-z,defs -o $@.tmp $^ $(AB_LIBS)
	mv $@.tmp $@
$(AB)/replay: model/verify.cc lib/ablation/libchcuda.so
	$(CXX) -std=c++17 -O3 -I native -Dch_init=v1_init -Dch_restore=v1_restore $< -Llib/ablation -lchcuda -Wl,-rpath-link,$(CUDA)/lib64 -o $@
verify-study: $(OBJ)/study-test
	$< data/v4 .cache/post/omissions
	@set -e; exec 8<>logs/generation.lock; flock -nx 8; exec 9<>logs/trial.lock; flock -nx 9; $< gpu

# No real corpus, tokens or checkpoints go into this hardware check.
KIT := $(OBJ)/synthetic
$(OBJ)/synthetic-model.o: native/model.cu $(wildcard native/*.cuh native/*.h) | $(OBJ)
	$(NVCC) $(NV) -DCH_SYNTHETIC_REDUCTION_TEST -arch=sm_$(SM) -c $< -o $@
$(KIT)/libchcuda.so: $(filter-out $(OBJ)/model.o,$(KERNELS)) $(OBJ)/synthetic-model.o
	mkdir -p $(KIT)
	$(CXX) -shared -Wl,-z,defs -o $@ $^ -L$(CUDA)/lib64 -lcudart -lcuda -lcublas -lcublasLt -lnccl -l:libzstd.so.1 -ldl -pthread
scale-kit: $(KIT)/libchcuda.so
	$(CXX) -std=c++17 -O3 -I$(CUDA)/include -I native $(STUDY)/scale_test.cc -L$(KIT) -lchcuda -L$(CUDA)/lib64 -lcudart -Wl,-rpath,'$$ORIGIN' -o $(KIT)/scale
	find .cache/post/omissions -mindepth 2 -maxdepth 2 -type f -name '*.bin' -printf '%P\n' | LC_ALL=C sort >$(KIT)/pools
	test "$$(wc -l <$(KIT)/pools)" = 72
	cp $(STUDY)/scale_test.sh $(KIT)/smoke.sh

# Depth study. Only patch private build copies, never the V1 reference.
DEPTH := $(FIRST)/depth
# Link the exact support objects of the provisioned V1 build. Avoid running
# the release build recipes (or replacing them) on a migrated checkout.
DEPTH_OBJS := $(foreach f,$(AB_OBJS),$(abspath $(f)))
DEPTH_FLAGS := $(V1NV) -Xcompiler=-mavx2,-mfma -I"$(CH_REFERENCE_PREFIX)/lib/python3.12/site-packages/torch/include"
$(DEPTH)/patched: $(STUDY)/depth.patch $(wildcard model/*.cuh model/*.h model/*.cu) Makefile
	mkdir -p $(DEPTH)
	cp model/*.{cuh,h,cu} $(DEPTH)/
	patch --fuzz=0 -s -d $(DEPTH) -p1 < $<
	touch $@
$(DEPTH)/%/engine.o: $(DEPTH)/patched $(abspath $(FIRST)/fla/fla.h)
	mkdir -p $(@D)
	$(NVCC) $(DEPTH_FLAGS) -DCH_DEPTH=$* -I$(DEPTH) -c $(DEPTH)/engine.cu -o $@
$(DEPTH)/%/libchcuda.so: $(DEPTH)/%/engine.o $(DEPTH_OBJS)
	$(CXX) -shared -Wl,-z,defs -o $@.tmp $^ $(AB_LIBS)
	mv $@.tmp $@
$(DEPTH)/check: $(STUDY)/depth_test.cc native/eval.h $(DEPTH)/patched
	$(CXX) -std=c++17 -O2 -I native -I$(CUDA)/include $< -Llib/v1 -lchcuda -L$(CUDA)/lib64 -lcudart -Wl,-rpath-link,$(CUDA)/lib64 -o $@.tmp
	mv $@.tmp $@
.PHONY: depth-build verify-depth-plans verify-depth
depth-build: $(DEPTH)/check $(foreach l,4 8 12 16,$(DEPTH)/$(l)/libchcuda.so)
verify-depth-plans:
	bash $(STUDY)/depth.sh $(DEPTH) plans
verify-depth: depth-build
	bash $(STUDY)/depth.sh $(DEPTH)

# Local, offline checks. Never upload the repository or a secret report.
.PHONY: scan-secrets
scan-secrets:
	gitleaks git --redact --ignore-gitleaks-allow --log-opts='HEAD -m' .
	gitleaks git --redact --ignore-gitleaks-allow --staged .

.PHONY: regression
regression:
	bash post/regression.sh
