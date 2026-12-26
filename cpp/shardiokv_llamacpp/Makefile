# Build the standalone C++17 llama-server slot adapter against libshardiokv_client.so
# Usage:
#   make           # builds ./shardiokv-llamacpp-slot
#   make clean

ROOT := ../..
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -I$(ROOT)/include
LIBDIR := $(ROOT)/target/release
LDFLAGS := -L$(LIBDIR) -lshardiokv_client -Wl,-rpath,'$$ORIGIN/../../target/release'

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
