// Native C++17 adapter bridging llama.cpp slot-state files (`--slot-save-path`)
// or in-memory `llama_state_seq_get_data` / `set_data` buffers directly into
// `shardiokv-daemon` via `libshardiokv_client.so` (UDS + memfd, zero Python).
//
// CLI usage (also callable from Keystone or llama-server orchestration scripts):
//   shardiokv-llamacpp-slot save    <sock> <token_file> <model_id> <salt> <prefix_id> <slot_file>
//   shardiokv-llamacpp-slot restore <sock> <token_file> <model_id> <salt> <prefix_id> <slot_file>
//   shardiokv-llamacpp-slot exists  <sock> <token_file> <model_id> <salt> <prefix_id>
//   shardiokv-llamacpp-slot purge   <sock> <token_file> <salt>

#include "shardiokv.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static int usage() {
    std::cerr << "Usage:\n"
              << "  shardiokv-llamacpp-slot save    <sock> <token_file> <model_id> <salt> <prefix_id> <slot_file>\n"
              << "  shardiokv-llamacpp-slot restore <sock> <token_file> <model_id> <salt> <prefix_id> <slot_file>\n"
              << "  shardiokv-llamacpp-slot exists  <sock> <token_file> <model_id> <salt> <prefix_id>\n"
              << "  shardiokv-llamacpp-slot purge   <sock> <token_file> <salt>\n";
    return 2;
}

int main(int argc, char **argv) {
    if (argc < 5) return usage();
    const std::string op = argv[1];
    const char *sock = argv[2];
    const char *tok_file = argv[3];

    if (op == "purge") {
        const std::string salt = argv[4];
        ShardioKvHandle *h = shardiokv_connect(sock, tok_file, "llamacpp:purge", "passthrough", 128, 8);
        if (!h) {
            std::cerr << "shardiokv_connect failed\n";
            return 1;
        }
        int64_t removed = shardiokv_purge_salt(
            h, reinterpret_cast<const uint8_t *>(salt.data()), salt.size());
        shardiokv_close(h);
        if (removed < 0) return 1;
        std::cout << removed << "\n";
        return 0;
    }

    if (argc < 7) return usage();
    const std::string model_id = argv[4];
    const std::string salt = argv[5];
    const std::string prefix_id = argv[6];

    uint8_t key32[32];
    shardiokv_derive_blob_key(
        model_id.c_str(),
        "llamacpp",
        reinterpret_cast<const uint8_t *>(prefix_id.data()),
        prefix_id.size(),
        reinterpret_cast<const uint8_t *>(salt.data()),
        salt.size(),
        key32);

    ShardioKvHandle *h = shardiokv_connect(
        sock, tok_file, ("llamacpp:" + model_id).c_str(), "passthrough", 128, 8);
    if (!h) {
        std::cerr << "shardiokv_connect failed\n";
        return 1;
    }

    int rc = 0;
    if (op == "exists") {
        int32_t ex = shardiokv_exists(h, key32);
        std::cout << ex << "\n";
        rc = (ex < 0) ? 1 : 0;
    } else if (op == "save") {
        if (argc < 8) { shardiokv_close(h); return usage(); }
        std::ifstream f(argv[7], std::ios::binary | std::ios::ate);
        if (!f) { std::cerr << "cannot open slot file: " << argv[7] << "\n"; shardiokv_close(h); return 1; }
        std::streamsize sz = f.tellg();
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        if (sz > 0 && !f.read(reinterpret_cast<char *>(buf.data()), sz)) {
            std::cerr << "read failed\n";
            shardiokv_close(h);
            return 1;
        }
        int32_t ok = shardiokv_save_blob(
            h,
            key32,
            reinterpret_cast<const uint8_t *>(salt.data()),
            salt.size(),
            buf.data(),
            buf.size(),
            SHARDIOKV_CHANNEL_RECURRENT_STATE);
        rc = (ok == 0) ? 0 : 1;
        if (rc == 0) std::cout << buf.size() << "\n";
    } else if (op == "restore") {
        if (argc < 8) { shardiokv_close(h); return usage(); }
        // Use uninitialized virtual reservation (malloc) instead of zero-filled std::vector
        // so Linux only faults pages actually written by shardiokv_load_blob!
        const size_t max_cap = 512ULL * 1024ULL * 1024ULL;
        uint8_t *buf = static_cast<uint8_t *>(std::malloc(max_cap));
        if (!buf) { shardiokv_close(h); return 1; }
        int64_t got = shardiokv_load_blob(
            h,
            key32,
            reinterpret_cast<const uint8_t *>(salt.data()),
            salt.size(),
            buf,
            max_cap,
            SHARDIOKV_CHANNEL_RECURRENT_STATE);
        if (got < 0) {
            std::free(buf);
            shardiokv_close(h);
            return 3; // miss
        }
        std::ofstream f(argv[7], std::ios::binary | std::ios::trunc);
        if (!f) {
            std::free(buf);
            std::cerr << "cannot write slot file: " << argv[7] << "\n";
            shardiokv_close(h);
            return 1;
        }
        f.write(reinterpret_cast<const char *>(buf), got);
        f.close();
        std::free(buf);
        std::cout << got << "\n";
    } else {
        rc = usage();
    }

    shardiokv_close(h);
    return rc;
}
