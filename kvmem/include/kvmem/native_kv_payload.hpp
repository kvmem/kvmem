#pragma once
#include "kvmem/host_kv_storage.hpp"
#include "kvmem/memory_contract.hpp"
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <vector>

namespace kvmem {
class RawKvStore;
struct RawKvStoreConfig;

struct NativeKvRegion {
    PayloadPlane plane;
    uint64_t packed_offset = 0;
};

// Regions retain the original plane encoding, scales and head-shard identity.
// Packed staging preserves plane alignment and zero-fills interplane padding.
class NativeKvLayerRegions {
public:
    NativeKvLayerRegions(const PayloadLayout &, uint32_t layer,
                         std::optional<uint32_t> rank = std::nullopt);
    const std::vector<NativeKvRegion> & regions() const noexcept { return regions_; }
    uint64_t packed_bytes() const noexcept { return packed_bytes_; }
    uint64_t plane_bytes() const noexcept { return plane_bytes_; }
    uint64_t record_bytes() const noexcept { return record_bytes_; }
    // Only a complete layer is a standalone layout. Rank-filtered regions keep
    // model-global head coordinates and must not pretend to be a full layer.
    const PayloadLayout & packed_layout() const;
    // Read any slice into caller-owned, disjoint staging. Each I/O is bounded;
    // cold sources stay cold. The caller verifies catalog identity/version and
    // publishes only after all reads succeed. Failed I/O may partially fill staging.
    void read(const HostKvSource &, uint64_t packed_offset, void * destination,
              size_t bytes, size_t max_read_bytes = 64u << 20) const;
    void read(const HostKvLease &, uint64_t packed_offset, void * destination,
              size_t bytes, size_t max_read_bytes = 64u << 20) const;
private:
    std::vector<NativeKvRegion> regions_;
    PayloadLayout packed_layout_;
    std::optional<uint32_t> rank_;
    uint64_t packed_bytes_ = 0, plane_bytes_ = 0, record_bytes_ = 0;
};

// Opaque native bytes, including all declared scale planes and padding. This type
// has no mean-K/Q statistics and never performs quantization or RoPE transforms.
class NativeKvPayload {
public:
    NativeKvPayload(BackendIdentity backend, PayloadLayout layout, BlockDescriptor block,
                    std::vector<uint8_t> bytes);
    const BackendIdentity & backend() const noexcept { return backend_; }
    const PayloadLayout & layout() const noexcept { return layout_; }
    const BlockDescriptor & block() const noexcept { return block_; }
    const std::vector<uint8_t> & bytes() const noexcept { return bytes_; }
private:
    BackendIdentity backend_;
    PayloadLayout layout_;
    BlockDescriptor block_;
    std::vector<uint8_t> bytes_;
};

// Portable bounded host implementation. Engine adapters may instead use their
// native pinned stores, with the same identity/version/completion contract.
// References returned by get are invalidated by put/erase; not async transfer leases.
class NativeKvArchive {
public:
    class Writer;
    NativeKvArchive(BackendIdentity backend, SessionIdentity session, PayloadLayout layout,
                    uint64_t capacity_bytes);
    void put(NativeKvPayload payload); // atomic replacement after validation, rejects stale writes
    const NativeKvPayload & get(const BlockDescriptor & expected) const;
    void erase(uint64_t block_id);
    uint64_t bytes() const noexcept { return bytes_; }
    const PayloadLayout & layout() const noexcept { return layout_; }
private:
    BackendIdentity backend_;
    SessionIdentity session_;
    PayloadLayout layout_;
    uint64_t capacity_;
    uint64_t bytes_ = 0;
    std::map<uint64_t, NativeKvPayload> records_;
};

// Stream native rows directly into the adapter's HostKvStorage. No copy
// is inserted into the portable archive. Only take() exposes the records
// after prefix confirmation. Use one writer per append-only history branch.
// Discard with reset() before changing branches or recycling device rows.
class NativeKvArchive::Writer {
    using Capture = MemorySession::Capture;
public:
    struct Page {
        uint64_t id, version;
        HostKvRecord record;
    };
    // Early prefill waits for a useful batch. Accepted rows and final
    // flushes may be smaller. The backend supplies the stable alignment.
    static constexpr uint32_t prefill_min_rows = 1024;
    static uint64_t rows_per_slot(uint64_t available, uint32_t slots, uint32_t block_tokens);
    using Download = std::function<std::function<bool()>(uint32_t slot, size_t bytes)>;
    Writer(Capture::Queue, HostKvStorage &, const PayloadLayout &);
    // Contiguous logical blocks. valid_tokens is cumulative within a page.
    // The backend packs only new rows, plane-major, into the leased slot.
    // The pinned slots and source rows must survive through take() or reset().
    void append(const std::vector<BlockDescriptor> &, uint8_t * staging, size_t slot_bytes,
                uint32_t slots, const Download &);
    // Capture the stable part of a forward in bounded slices. A backend with
    // compressed groups reports their alignment until no writer can touch the
    // tail. A prefill can start DMA early and confirm later via take().
    struct Range {
        uint64_t begin, end;
        uint32_t alignment, min_rows;
        uint64_t keep_free;
    };
    using Describe = std::function<BlockDescriptor(uint64_t id)>;
    using Transfer = std::function<std::function<bool()>(uint32_t slot, uint64_t begin, uint32_t rows, size_t bytes)>;
    bool capture(const Range &, const Describe &, uint8_t * staging, size_t slot_bytes,
                 uint32_t slots, const Transfer &);
    uint64_t reserved_bytes() const noexcept { return reserved_; }
    void discard(); // preserve DMA/worker failures when falling back
    uint64_t frontier() const noexcept { return frontier_; }
    bool pending() const { return request_.pending(); }
    std::vector<Page> take(const MemoryStamp &, const std::vector<uint64_t> & versions);
    void reset();
private:
    HostKvStorage & storage_;
    const PayloadLayout layout_;
    SessionIdentity session_{};
    uint64_t frontier_ = 0, reserved_ = 0;
    size_t row_bytes_ = 0;
    std::vector<Page> pages_; // worker-only until fenced
    Capture request_; // destroyed first, before pages and layout
};

// Compatibility with the existing llama host mirror: K/V are packed token rows;
// quantization scales already embedded in those rows remain opaque. Only supplied
// attention layers participate; GDN layers must not be invented as zero-filled KV.
PayloadLayout raw_kv_payload_layout(const RawKvStoreConfig &, const std::string & format,
                                    const std::vector<uint32_t> & attention_layers);
NativeKvPayload export_raw_kv_payload(const RawKvStore &, const BackendIdentity &, const PayloadLayout &,
                                      const BlockDescriptor &);
// Caller holds the engine-safe boundary. Statistics and checkpoint state are untouched.
// Allocation/I/O failure during import invalidates the caller's attempted restore.
void import_raw_kv_payload(RawKvStore &, const BackendIdentity &, const PayloadLayout &,
                           const NativeKvPayload &);
} // namespace kvmem
