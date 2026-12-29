// tests/models/qwen4exp/dflash2_ring_test.cpp - the drafter's tap rings travel in a checkpoint: a capture's bytes put
// back into another drafter of the same shape read the same on the device, the ring floor comes back with them, and a
// foreign fingerprint or a wrong size refuses without touching the rings. The section is built in memory (the smallest
// shapes from_meta runs), so no pack is needed; a GPU check.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using basalt::core::CheckpointBytes;
using basalt::core::Dflash2Config;
using basalt::core::Dflash2Drafter;
using basalt::core::Json;
using basalt::core::ModelGeometry;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

constexpr int64_t kN = 128;      // n_embd
constexpr int kFloor = 100;      // the ring floor the test commits at
constexpr int kRows = 4;         // tap rows committed

// One BF16 tensor's place in the section, 16-byte aligned: the window gemm reads matrices from 16-byte-aligned device
// pointers, so every span starts at one.
struct Span {
    const char* name;
    uint64_t bytes;
};

std::vector<Span> section_spans() {
    constexpr int64_t kAQ = 128, kKV = 128, kFF = 128, kGroups = 1;
    std::vector<Span> s = {{"candidate_selector.predecessor_codebook", 2},
                           {"candidate_selector.successor_codebook", 2},
                           {"fc.weight", (uint64_t) (kN * kN) * 2},   // [N, N * targets]
                           {"hidden_norm.weight", (uint64_t) kN * 2},
                           {"norm.weight", (uint64_t) kN * 2},
                           {"candidate_selector.hidden_projection.weight", (uint64_t) (1 * kN) * 2}};
    const auto layer = [&](const char* base, uint64_t elems) { s.push_back({base, elems * 2}); };
    layer("layers.0.self_attn.q_proj.weight", kAQ * kN);
    layer("layers.0.self_attn.k_proj.weight", kKV * kN);
    layer("layers.0.self_attn.v_proj.weight", kKV * kN);
    layer("layers.0.self_attn.o_proj.weight", kN * kAQ);
    layer("layers.0.mlp.gate_proj.weight", kFF * kN);
    layer("layers.0.mlp.up_proj.weight", kFF * kN);
    layer("layers.0.mlp.down_proj.weight", kN * kFF);
    layer("layers.0.attention_conv.kernel_projection.weight", 4 * kGroups * kN);
    layer("layers.0.mlp_conv.kernel_projection.weight", 4 * kGroups * kN);
    layer("layers.0.input_layernorm.weight", kN);
    layer("layers.0.post_attention_layernorm.weight", kN);
    layer("layers.0.self_attn.q_norm.weight", 128);
    layer("layers.0.self_attn.k_norm.weight", 128);
    layer("layers.0.attention_conv.base_kernel", 4 * kN);
    layer("layers.0.mlp_conv.base_kernel", 4 * kN);
    return s;
}

// The section's bytes: every BF16 value in (0, 1), so the projections' products are finite and non-zero.
void fill_section(std::vector<uint8_t>& bytes, const std::vector<Span>& spans, std::string& json) {
    uint64_t at = 0;
    json = "\"tensors\": {";
    for (const Span& s : spans) {
        const uint64_t off = (at + 15) / 16 * 16;
        bytes.resize((size_t) off + (size_t) s.bytes, 0);
        for (uint64_t i = 0; i < s.bytes; i += 2) {
            bytes[(size_t) off + i] = (uint8_t) (0x20 + (off + i) % 0x60);
            bytes[(size_t) off + i + 1] = (uint8_t) (0x3d + ((off + i) / 7) % 3);
        }
        if (at > 0) json += ", ";
        json += "\"" + std::string(s.name) + "\": {\"offset\": " + std::to_string(off) +
                ", \"bytes\": " + std::to_string(s.bytes) + "}";
        at = off + s.bytes;
    }
    json += "}";
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }

    const std::vector<Span> spans = section_spans();
    std::vector<uint8_t> section;
    std::string tensors;
    fill_section(section, spans, tensors);
    const std::string text =
        "{\"dflash2\": {\"layers\": 1, \"block\": 2, \"mask_token_id\": 0, \"window\": 8, \"heads\": 1, \"kv_heads\": 1,"
        " \"head_dim\": 128, \"ff\": 128, \"conv_group\": 128, \"rank\": 1, \"top_k\": 1, \"rope_theta\": 10000.0,"
        " \"eps\": 1e-6, \"causal\": false, \"target_layers\": [0], " + tensors + "}}";
    Json meta;
    std::string err;
    if (!basalt::core::parse_json(text.data(), text.size(), meta, err)) {
        std::printf("FAIL   meta parse: %s\n", err.c_str());
        return 1;
    }
    ModelGeometry g;
    g.n_embd = kN;
    g.n_layers = 2;
    auto held = std::make_shared<const std::vector<uint8_t>>(std::move(section));
    const basalt::core::FileRange src("ring-test", 0, held->size());
    basalt::core::FileRange sec;
    sec.path = src.path;
    sec.bytes = held->size();
    sec.held = held;

    Dflash2Drafter a, b;
    check(a.load(sec, basalt::core::FileRange(), meta, g, 1, 8, err), "drafter A loads from the built section");
    if (failures == 0) check(b.load(sec, basalt::core::FileRange(), meta, g, 1, 8, err), "drafter B loads");
    if (failures != 0) return 1;

    // the taps of rows at positions kFloor .. kFloor + kRows - 1 go into A's rings
    uint16_t* taps = nullptr;
    std::vector<uint16_t> taps_host((size_t) kRows * (size_t) kN);
    for (size_t i = 0; i < taps_host.size(); ++i) taps_host[i] = (uint16_t) (0x3C00 + (i % 64));
    if (cudaMalloc(&taps, taps_host.size() * 2) != cudaSuccess ||
        cudaMemcpy(taps, taps_host.data(), taps_host.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("FAIL   taps on the device\n");
        return 1;
    }
    a.forget_before(0, kFloor);
    check(a.commit(1, 0, 0, kRows, kFloor, nullptr, err, taps), "a commit puts the taps into the rings");
    check(a.rings_from(0) == kFloor, "the commit leaves the floor at its first position");

    CheckpointBytes captured;
    int64_t floor_a = -1;
    check(a.capture_rings(0, captured, floor_a, err), "the rings capture");
    check(floor_a == kFloor, "the capture carries the floor");
    check(captured.size() == (size_t) a.ring_set_bytes(), "the capture is the whole ring set");
    check(std::any_of(captured.begin(), captured.end(), [](uint8_t x) { return x != 0; }),
          "the capture holds the commit's cells, not zeros");
    const uint64_t fp = Dflash2Drafter::ring_fingerprint(a.config());
    check(fp != 0, "the fingerprint is set");

    check(b.restore_rings(0, captured.data(), captured.size(), floor_a, fp, err), "the capture restores");
    check(b.rings_from(0) == kFloor, "the floor comes back");
    CheckpointBytes back;
    int64_t floor_b = -1;
    check(b.capture_rings(0, back, floor_b, err), "the restored rings capture");
    check(back.size() == captured.size() && std::memcmp(back.data(), captured.data(), captured.size()) == 0,
          "the restored rings read the same bytes");
    check(floor_b == kFloor, "the restored rings read the same floor");

    CheckpointBytes before;
    int64_t floor_before = -1;
    check(b.capture_rings(0, before, floor_before, err), "the rings before the refused restores");
    std::string refused;
    check(!b.restore_rings(0, captured.data(), captured.size(), kFloor, fp ^ 0x5a5a, refused) && !refused.empty(),
          "a foreign fingerprint refuses");
    check(!b.restore_rings(0, captured.data(), captured.size() - 2, kFloor, fp, refused) && !refused.empty(),
          "a short capture refuses");
    CheckpointBytes after;
    int64_t floor_after = -1;
    check(b.capture_rings(0, after, floor_after, err), "the rings after the refused restores");
    check(after.size() == before.size() && std::memcmp(after.data(), before.data(), before.size()) == 0 &&
              floor_after == floor_before,
          "a refused restore leaves the rings as they were");

    cudaFree(taps);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
