#ifndef SHARDIOKV_H
#define SHARDIOKV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ShardioKvHandle ShardioKvHandle;

/* ChannelKind constants matching shardiokv-core */
#define SHARDIOKV_CHANNEL_ATTENTION_KV 0u
#define SHARDIOKV_CHANNEL_RECURRENT_STATE 1u
#define SHARDIOKV_CHANNEL_SINK_TAIL_VERBATIM 2u

void shardiokv_derive_blob_key(
    const char *model_id,
    const char *engine_kind,
    const uint8_t *prefix_bytes,
    size_t prefix_len,
    const uint8_t *salt,
    size_t salt_len,
    uint8_t out_key32[32]
);

ShardioKvHandle *shardiokv_connect(
    const char *socket_path,
    const char *token_file,
    const char *engine_id,
    const char *codec,
    uint32_t head_dim,
    uint32_t n_kv_heads
);

int32_t shardiokv_exists(ShardioKvHandle *handle, const uint8_t key32[32]);

int32_t shardiokv_save_blob(
    ShardioKvHandle *handle,
    const uint8_t key32[32],
    const uint8_t *salt,
    size_t salt_len,
    const uint8_t *data,
    size_t len,
    uint32_t channel_kind
);

int64_t shardiokv_load_blob(
    ShardioKvHandle *handle,
    const uint8_t key32[32],
    const uint8_t *salt,
    size_t salt_len,
    uint8_t *out_buf,
    size_t out_cap,
    uint32_t channel_kind
);

int64_t shardiokv_purge_salt(
    ShardioKvHandle *handle,
    const uint8_t *salt,
    size_t salt_len
);

void shardiokv_close(ShardioKvHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* SHARDIOKV_H */
