BENCHMARK_ROOT=$(SIMULATOR_ROOT)/benchmark/llm_kernel_test

LLM_LAYERS ?= 2
PREFILL_TOKENS ?= 8
DECODE_TOKENS ?= 4
HIDDEN_SIZE ?= 128
NUM_HEADS ?= 4
BYTES_PER_ELEM ?= 2

CC=$(if $(CONDA_PREFIX),$(CONDA_PREFIX)/bin/x86_64-conda-linux-gnu-g++,g++)
PATCHELF ?= $(if $(CONDA_PREFIX),$(CONDA_PREFIX)/bin/patchelf,patchelf)

CFLAGS=-std=c++11 -Wall -Werror -g \
	-DLLM_LAYERS=$(LLM_LAYERS) \
	-DPREFILL_TOKENS=$(PREFILL_TOKENS) \
	-DDECODE_TOKENS=$(DECODE_TOKENS) \
	-DHIDDEN_SIZE=$(HIDDEN_SIZE) \
	-DNUM_HEADS=$(NUM_HEADS) \
	-DBYTES_PER_ELEM=$(BYTES_PER_ELEM) \
	-I$(SIMULATOR_ROOT)/interchiplet/includes

INTERCHIPLET_C_LIB=$(SIMULATOR_ROOT)/interchiplet/lib/libinterchiplet_c.a

C_SRCS=llm_kernel.cpp
C_OBJS=obj/llm_kernel.o
C_TARGET=bin/llm_kernel

.PHONY: all clean clean_all run run_trace feedback dirs patch_binaries

all: dirs $(C_TARGET) patch_binaries

dirs:
	mkdir -p bin obj

$(C_TARGET): $(C_OBJS)
	$(CC) $(C_OBJS) $(INTERCHIPLET_C_LIB) -o $@

obj/%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

patch_binaries: $(C_TARGET)
	@if [ -x "$(PATCHELF)" ] && [ -n "$$CONDA_PREFIX" ]; then \
		CPU_RPATH="$$CONDA_PREFIX/lib:$$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/lib64:$$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/usr/lib64"; \
		if [ -e "$$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/lib64/ld-linux-x86-64.so.2" ]; then \
			$(PATCHELF) --set-interpreter "$$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot/lib64/ld-linux-x86-64.so.2" $(C_TARGET) || true; \
		fi; \
		$(PATCHELF) --force-rpath --set-rpath "$$CPU_RPATH" $(C_TARGET) || true; \
	fi

run:
	../../interchiplet/bin/interchiplet ./llm_kernel.yml -w 6 -f 4

run_trace:
	../../interchiplet/bin/interchiplet ./llm_kernel_trace.yml -w 6 -f 4

feedback:
	python3 ./parse_llm_feedback.py \
		--replay_csv ./sample_llm_replay.csv \
		--bench ./bench.txt \
		--delay_info ./delayInfo.txt \
		--controller_log ./proc_r1_p1_t0/sniper.controller.0.0.log \
		--output_event_csv ./llm_feedback_events.csv \
		--output_summary_csv ./llm_feedback_summary.csv

clean:
	rm -rf bench.txt delayInfo.txt buffer* message_record.txt pacCountInfo.txt
	rm -rf llm_feedback_events.csv llm_feedback_summary.csv
	rm -rf proc_r*_p*_t*

clean_all: clean
	rm -rf obj bin
