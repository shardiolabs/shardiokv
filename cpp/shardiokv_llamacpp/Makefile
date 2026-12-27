# Build the standalone C++17 llama-server slot adapter against libshardiokv_client.so
# Usage:
#   make           # builds ./shardiokv-llamacpp-slot
#   make clean

ROOT := ../..
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -I$(ROOT)/include
TARGET_DIR := $(if $(CARGO_TARGET_DIR),$(CARGO_TARGET_DIR),$(ROOT)/target)
LIBDIR := $(TARGET_DIR)/release
LDFLAGS := -L$(LIBDIR) -lshardiokv_client -Wl,-rpath,'$(LIBDIR)'

TARGET := shardiokv-llamacpp-slot

.PHONY: all clean

all: $(TARGET)

$(TARGET): slot_adapter.cpp $(ROOT)/include/shardiokv.h
	@if [ ! -f "$(LIBDIR)/libshardiokv_client.so" ]; then \
		echo "Building libshardiokv_client.so via cargo..."; \
		(cd "$(ROOT)" && cargo build --release -p shardiokv-capi); \
	fi
	$(CXX) $(CXXFLAGS) -o $@ slot_adapter.cpp $(LDFLAGS)

clean:
	rm -f $(TARGET)
