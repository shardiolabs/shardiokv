# syntax=docker/dockerfile:1.7
# Multi-stage minimal runtime image for Shardio KV (shardiokv-daemon + C-ABI + llama.cpp slot CLI).

FROM rust:1.99.0-slim-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
      g++ pkg-config binutils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Cargo.toml Cargo.lock rust-toolchain.toml LICENSE NOTICE ./
COPY crates ./crates
COPY include ./include
COPY cpp ./cpp

RUN cargo build --release --locked -p shardiokv-daemon -p shardiokv-capi \
    && strip --strip-all target/release/shardiokv \
    && strip --strip-unneeded target/release/libshardiokv_client.so \
    && g++ -O2 -std=c++17 -Wall -Wextra -Iinclude \
         -o target/release/shardiokv-llamacpp-slot \
         cpp/shardiokv_llamacpp/slot_adapter.cpp \
         -Ltarget/release -lshardiokv_client \
         -Wl,-rpath,'$ORIGIN/../lib' \
         -Wl,--build-id=none \
    && strip --strip-all target/release/shardiokv-llamacpp-slot

FROM debian:bookworm-slim AS runtime
LABEL org.opencontainers.image.title="Shardio KV" \
      org.opencontainers.image.description="Engine-independent Rust external KV-cache storage, transform-coding, and sparse-offload daemon" \
      org.opencontainers.image.source="https://github.com/shardiolabs/shardiokv" \
      org.opencontainers.image.licenses="Apache-2.0"

RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin shardiokv \
    && mkdir -p -m 0700 /run/shardiokv /var/lib/shardiokv/l2 \
    && chown -R shardiokv:shardiokv /run/shardiokv /var/lib/shardiokv

COPY --from=builder /src/target/release/shardiokv /usr/local/bin/shardiokv
RUN printf '#!/bin/sh\nexec /usr/local/bin/shardiokv "$@"\n' >/usr/local/bin/shardiokv-daemon \
    && chmod 0755 /usr/local/bin/shardiokv-daemon
COPY --from=builder /src/target/release/shardiokv-llamacpp-slot /usr/local/bin/shardiokv-llamacpp-slot
COPY --from=builder /src/target/release/libshardiokv_client.so /usr/local/lib/libshardiokv_client.so
COPY --from=builder /src/include/shardiokv.h /usr/local/include/shardiokv.h
COPY --from=builder /src/LICENSE /usr/local/share/shardiokv/LICENSE
COPY --from=builder /src/NOTICE /usr/local/share/shardiokv/NOTICE

USER shardiokv:shardiokv
ENTRYPOINT ["/usr/local/bin/shardiokv"]
CMD ["--help"]
