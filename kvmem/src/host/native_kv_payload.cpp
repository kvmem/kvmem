#include "kvmem/native_kv_payload.hpp"
#include "kvmem/raw_kv_store.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <utility>

namespace kvmem {
namespace {
[[noreturn]] void invalid(const char * message) {
    throw MemoryError(MemoryErrorCode::InvalidPlan, message);
}
void validate_block(const PayloadLayout & layout, const BlockDescriptor & block) {
    if (!block.session.id || !block.session.incarnation || !block.content_version ||
        !block.valid_tokens || block.valid_tokens > layout.block_tokens ||
        block.original_start % layout.block_tokens ||
        block.original_start > std::numeric_limits<uint64_t>::max() - block.valid_tokens)
        invalid("invalid native payload block identity/range");
}
void validate_backend(const BackendIdentity & backend) {
    if (backend.backend.empty() || backend.revision.empty() || backend.model.empty() || backend.state_schema.empty())
        invalid("native payload requires complete backend/model/state identity");
}
void validate_raw(const RawKvStoreConfig & cfg, const PayloadLayout & layout, const BlockDescriptor & b) {
    layout.validate();
    validate_block(layout, b);
    if (layout.block_tokens != cfg.block_tokens || !cfg.k_gpu_row_bytes || !cfg.v_gpu_row_bytes ||
        b.id > std::numeric_limits<uint32_t>::max() ||
        b.original_start / cfg.block_tokens != b.id ||
        b.original_start + b.valid_tokens > std::numeric_limits<uint32_t>::max())
        invalid("native payload does not fit the legacy raw KV block addressing");
    for (const auto & p : layout.planes) {
        if (p.layer >= cfg.n_layer ||
            (p.kind != PayloadPlaneKind::Key && p.kind != PayloadPlaneKind::Value))
            invalid("raw KV bridge only accepts declared K/V token-row planes");
        const auto stride = p.kind == PayloadPlaneKind::Key ? cfg.k_gpu_row_bytes : cfg.v_gpu_row_bytes;
        if (p.token_stride != stride) invalid("raw KV packed row stride differs");
    }
}
} // namespace

NativeKvLayerRegions::NativeKvLayerRegions(const PayloadLayout & layout, uint32_t layer,
                                         std::optional<uint32_t> rank) : rank_(rank) {
    layout.validate();
    if (layout.record_bytes > std::numeric_limits<size_t>::max())
        invalid("native payload regions exceed host address space");
    record_bytes_ = layout.record_bytes;
    packed_layout_ = layout;
    packed_layout_.planes.clear();
    for (const auto & plane : layout.planes) {
        if (plane.layer != layer || (rank && plane.rank != *rank)) continue;
        const auto padding = (plane.alignment - packed_bytes_ % plane.alignment) % plane.alignment;
        if (padding > std::numeric_limits<size_t>::max() - packed_bytes_ ||
            plane.bytes > std::numeric_limits<size_t>::max() - packed_bytes_ - padding)
            invalid("native packed layer exceeds host address space");
        packed_bytes_ += padding;
        regions_.push_back({plane, packed_bytes_});
        auto packed_plane = plane;
        packed_plane.offset = packed_bytes_;
        packed_layout_.planes.push_back(packed_plane);
        packed_bytes_ += plane.bytes;
        plane_bytes_ += plane.bytes;
    }
    if (regions_.empty()) invalid("native payload has no requested model layer or rank");
    const auto padding = (layout.alignment - packed_bytes_ % layout.alignment) % layout.alignment;
    if (padding > std::numeric_limits<size_t>::max() - packed_bytes_)
        invalid("native packed layer padding exceeds host address space");
    packed_bytes_ += padding;
    packed_layout_.record_bytes = packed_bytes_;
    if (!rank_) packed_layout_.validate();
}
const PayloadLayout & NativeKvLayerRegions::packed_layout() const {
    if (rank_) throw MemoryError(MemoryErrorCode::Unsupported, "a rank-filtered region view is not a complete layer layout");
    return packed_layout_;
}
void NativeKvLayerRegions::read(const HostKvSource & source, uint64_t packed_offset,
                               void * destination, size_t bytes, size_t max_read_bytes) const {
    read(source.lease(), packed_offset, destination, bytes, max_read_bytes);
}
void NativeKvLayerRegions::read(const HostKvLease & source, uint64_t packed_offset,
                               void * destination, size_t bytes, size_t max_read_bytes) const {
    if (!source || source.size() != record_bytes_ || !max_read_bytes ||
        packed_offset > packed_bytes_ || bytes > packed_bytes_ - packed_offset ||
        (bytes && !destination))
        invalid("native payload region read has an invalid source, range or buffer");
    if (!bytes) return;
    if (source.data()) {
        const auto src = reinterpret_cast<uintptr_t>(source.data());
        const auto dst = reinterpret_cast<uintptr_t>(destination);
        if (dst >= src ? dst - src < source.size() : src - dst < bytes)
            invalid("native payload region staging overlaps its source");
    }
    auto * output = static_cast<uint8_t *>(destination);
    const auto requested_end = packed_offset + bytes;
    std::memset(output, 0, bytes);
    for (const auto & region : regions_) {
        const auto begin = std::max(packed_offset, region.packed_offset);
        const auto end = std::min(requested_end, region.packed_offset + region.plane.bytes);
        if (begin >= end) continue;
        uint64_t offset = region.plane.offset + begin - region.packed_offset;
        uint64_t remaining = end - begin;
        auto written = static_cast<size_t>(begin - packed_offset);
        while (remaining) {
            const auto take = static_cast<size_t>(std::min<uint64_t>(remaining, max_read_bytes));
            source.read(static_cast<size_t>(offset), output + written, take);
            offset += take;
            remaining -= take;
            written += take;
        }
    }
}

NativeKvPayload::NativeKvPayload(BackendIdentity backend, PayloadLayout layout, BlockDescriptor block,
                                 std::vector<uint8_t> bytes)
    : backend_(std::move(backend)), layout_(std::move(layout)), block_(block), bytes_(std::move(bytes)) {
    validate_backend(backend_);
    layout_.validate();
    validate_block(layout_, block_);
    if (bytes_.size() != layout_.record_bytes) invalid("native payload record is truncated or oversized");
}
NativeKvArchive::NativeKvArchive(BackendIdentity backend, SessionIdentity session, PayloadLayout layout,
                                 uint64_t capacity_bytes)
    : backend_(std::move(backend)), session_(session), layout_(std::move(layout)), capacity_(capacity_bytes) {
    validate_backend(backend_);
    layout_.validate();
    if (!session.id || !session.incarnation) invalid("archive requires a session incarnation");
}
void NativeKvArchive::put(NativeKvPayload payload) {
    if (!(payload.backend() == backend_) || !(payload.block().session == session_) || !(payload.layout() == layout_))
        invalid("foreign session or incompatible native layout");
    const auto id = payload.block().id;
    auto current = records_.find(id);
    if (current != records_.end()) {
        const auto & old = current->second;
        if (payload.block().original_start != old.block().original_start ||
            payload.block().content_version < old.block().content_version)
            throw MemoryError(MemoryErrorCode::Stale, "native payload write is stale or aliases another range");
        if (payload.block().content_version == old.block().content_version) {
            if (payload.block().valid_tokens != old.block().valid_tokens || payload.bytes() != old.bytes())
                throw MemoryError(MemoryErrorCode::Stale, "different bytes/frontier under the same KV version");
            return; // statistics revision is deliberately independent of native KV storage
        }
        current->second = std::move(payload);
    } else {
        if (layout_.record_bytes > capacity_ - bytes_)
            throw MemoryError(MemoryErrorCode::BudgetExceeded, "host payload archive is full");
        records_.emplace(id, std::move(payload));
        bytes_ += layout_.record_bytes;
    }
}
const NativeKvPayload & NativeKvArchive::get(const BlockDescriptor & expected) const {
    const auto it = records_.find(expected.id);
    if (it == records_.end()) throw MemoryError(MemoryErrorCode::Stale, "host payload is missing");
    const auto & actual = it->second.block();
    if (!(expected.session == actual.session) || expected.original_start != actual.original_start ||
        expected.valid_tokens != actual.valid_tokens || expected.content_version != actual.content_version)
        throw MemoryError(MemoryErrorCode::Stale, "host payload identity/version/frontier differs");
    return it->second;
}
void NativeKvArchive::erase(uint64_t id) {
    if (records_.erase(id)) bytes_ -= layout_.record_bytes;
}

NativeKvArchive::Writer::Writer(Capture::Queue queue, HostKvStorage & storage, const PayloadLayout & layout)
    : storage_(storage), layout_(layout), request_(std::move(queue)) {
    layout_.validate();
    if (layout_.record_bytes > SIZE_MAX) throw std::invalid_argument("native KV record exceeds host address space");
    for (const auto & plane : layout_.planes) {
        if (!plane.token_stride || plane.bytes % layout_.block_tokens ||
            plane.bytes / layout_.block_tokens != plane.token_stride)
            throw std::invalid_argument("expected contiguous native rows");
        row_bytes_ += size_t(plane.token_stride);
    }
}

uint64_t NativeKvArchive::Writer::rows_per_slot(uint64_t available, uint32_t slots, uint32_t block_tokens) {
    if (!slots || !block_tokens) throw std::invalid_argument("invalid KV staging geometry");
    return available / slots / block_tokens * block_tokens;
}

bool NativeKvArchive::Writer::capture(const Range & range, const Describe & describe, uint8_t * staging,
                                      size_t slot_bytes, uint32_t slots, const Transfer & transfer) {
    const auto width = layout_.block_tokens;
    if (!range.alignment || width % range.alignment || range.end < range.begin ||
        !row_bytes_ || slot_bytes / row_bytes_ < width)
        throw std::invalid_argument("invalid KV capture range");
    const auto end = range.end - range.end % range.alignment;
    auto at = frontier_ ? frontier_ : range.begin - range.begin % width;
    if (at > range.end || at < range.begin - range.begin % width)
        throw std::invalid_argument("discontinuous KV capture range");
    if (at >= end || end - at < range.min_rows) return true;
    const auto pages = [width](uint64_t n) { return n / width + (n % width != 0); };
    const auto free = storage_.capacity_bytes() - storage_.charged_bytes();
    if (free < range.keep_free || pages(end) - pages(at) > (free - range.keep_free) / layout_.record_bytes) {
        discard();
        return false; // caller retains the GPU bytes for ordinary spill
    }
    const auto slice = std::min<size_t>(UINT32_MAX, slot_bytes / row_bytes_) / width * width;
    while (at < end) {
        const uint64_t next = at + std::min<uint64_t>(end - at, slice);
        std::vector<BlockDescriptor> blocks;
        blocks.reserve(pages(next) - at / width);
        for (auto id = at / width; id < pages(next); ++id) {
            auto b = describe(id);
            if (b.id != id || b.original_start != id * width)
                throw std::invalid_argument("wrong KV capture block");
            b.valid_tokens = uint32_t(std::min<uint64_t>(width, next - b.original_start));
            blocks.push_back(b);
        }
        append(blocks, staging, slot_bytes, slots, [&](uint32_t slot, size_t bytes) {
            return transfer(slot, at, uint32_t(next - at), bytes);
        });
        at = next;
    }
    return true;
}

void NativeKvArchive::Writer::append(const std::vector<BlockDescriptor> & blocks, uint8_t * staging,
                                     size_t slot_bytes, uint32_t slots, const Download & download) {
    const uint32_t width = layout_.block_tokens;
    if (!staging || blocks.empty() || !slots || slot_bytes > SIZE_MAX / slots ||
        blocks.size() > SIZE_MAX / layout_.record_bytes)
        throw std::invalid_argument("invalid block download staging");
    const auto session = blocks.front().session;
    const auto begin = frontier_ ? frontier_ : blocks.front().original_start;
    if (frontier_ && !(session == session_))
        throw std::invalid_argument("capture crosses session boundary");
    uint64_t end = begin;
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto & block = blocks[i];
        if (!(block.session == session) || block.id != end / width ||
            block.original_start != block.id * width || !block.content_version ||
            block.valid_tokens <= end % width || block.valid_tokens > width ||
            (i + 1 < blocks.size() && block.valid_tokens != width) ||
            block.original_start > UINT64_MAX - block.valid_tokens)
            throw std::invalid_argument("non-contiguous KV prefix");
        end = block.original_start + block.valid_tokens;
    }
    if (!row_bytes_ || end - begin > slot_bytes / row_bytes_ || end - begin > UINT32_MAX)
        throw std::invalid_argument("short KV capture slot");
    const auto rows = uint32_t(end - begin);
    const auto offset = uint32_t(begin % width);
    // Charge a mutable tail exactly once even if many packets extend it.
    const auto fresh = blocks.size() - size_t(offset != 0);
    auto credit = std::make_shared<HostKvReservation>(storage_.reserve(fresh * layout_.record_bytes));
    request_.submit(begin, rows, [&](uint32_t slot) {
        if (slot >= slots) throw std::invalid_argument("missing KV capture slot");
        Capture::Work work;
        work.publish = [this, blocks, src = staging + slot * slot_bytes, credit, rows, offset] {
            uint32_t at = 0;
            for (const auto & block : blocks) {
                const auto first = at ? 0u : offset;
                if (!first) {
                    auto record = credit->allocate(size_t(layout_.record_bytes));
                    // Unwritten rows and layout padding are zeroed by allocate().
                    pages_.push_back({block.id, block.content_version, std::move(record)});
                }
                auto & page = pages_.back();
                page.version = block.content_version;
                auto * dst = page.record.writable_data();
                const auto * plane_start = src;
                const auto n = block.valid_tokens - first;
                for (const auto & plane : layout_.planes) {
                    const auto stride = size_t(plane.token_stride);
                    std::memcpy(dst + plane.offset + first * stride, plane_start + at * stride, n * stride);
                    plane_start += rows * stride;
                }
                if (block.valid_tokens == layout_.block_tokens) page.record.seal();
                at += n;
            }
        };
        work.ready = download(slot, size_t(rows) * row_bytes_);
        return work;
    });
    reserved_ += fresh * layout_.record_bytes;
    frontier_ = end;
    session_ = session;
}

std::vector<NativeKvArchive::Writer::Page> NativeKvArchive::Writer::take(
    const MemoryStamp & confirmed, const std::vector<uint64_t> & versions) {
    request_.drain();
    if (!frontier_) return {};
    const bool partial = frontier_ % layout_.block_tokens != 0;
    if (!confirmed.valid || !(session_ == confirmed.session) || confirmed.frontier < frontier_ ||
        (partial && confirmed.frontier != frontier_))
        throw MemoryError(MemoryErrorCode::Stale, "unconfirmed KV capture");
    for (const auto & page : pages_)
        if (page.id >= versions.size() || versions[page.id] != page.version)
            throw MemoryError(MemoryErrorCode::Stale, "KV capture version changed");
    if (partial) pages_.back().record.seal();
    frontier_ = reserved_ = 0;
    std::vector<Page> result;
    result.swap(pages_);
    return result;
}

void NativeKvArchive::Writer::discard() {
    request_.drain();
    reset();
}

void NativeKvArchive::Writer::reset() {
    request_.reset();
    pages_.clear();
    frontier_ = reserved_ = 0;
}

PayloadLayout raw_kv_payload_layout(const RawKvStoreConfig & cfg, const std::string & format,
                                    const std::vector<uint32_t> & layers) {
    if (!cfg.block_tokens || !cfg.k_gpu_row_bytes || !cfg.v_gpu_row_bytes || layers.empty())
        invalid("raw KV layout requires packed K/V and explicit attention layers");
    PayloadLayout layout;
    layout.format = format;
    layout.version = 1;
    layout.block_tokens = cfg.block_tokens;
    std::set<uint32_t> seen;
    for (auto layer : layers) {
        if (layer >= cfg.n_layer || !seen.insert(layer).second) invalid("invalid attention layer list");
        for (auto kind : {PayloadPlaneKind::Key, PayloadPlaneKind::Value}) {
            const auto stride = kind == PayloadPlaneKind::Key ? cfg.k_gpu_row_bytes : cfg.v_gpu_row_bytes;
            if (stride > (std::numeric_limits<uint64_t>::max() - layout.record_bytes) / cfg.block_tokens)
                invalid("raw KV layout size overflow");
            const auto bytes = stride * cfg.block_tokens;
            layout.planes.push_back({layer, kind, layout.record_bytes, bytes, 1, stride});
            layout.record_bytes += bytes;
        }
    }
    layout.validate();
    return layout;
}
NativeKvPayload export_raw_kv_payload(const RawKvStore & raw, const BackendIdentity & backend,
                                      const PayloadLayout & layout,
                                      const BlockDescriptor & b) {
    validate_raw(raw.config(), layout, b);
    if (layout.record_bytes > std::numeric_limits<size_t>::max()) invalid("payload exceeds host address space");
    std::vector<uint8_t> bytes(static_cast<size_t>(layout.record_bytes), 0);
    for (const auto & plane : layout.planes) {
        auto * dst = bytes.data() + static_cast<size_t>(plane.offset);
        const bool copied = plane.kind == PayloadPlaneKind::Key
            ? raw.copy_k_gpu(static_cast<uint32_t>(b.id), plane.layer, dst, b.valid_tokens)
            : raw.copy_v_gpu(static_cast<uint32_t>(b.id), plane.layer, dst, b.valid_tokens);
        if (!copied) throw MemoryError(MemoryErrorCode::Stale, "packed KV layer is missing or has a partial frontier");
    }
    return NativeKvPayload(backend, layout, b, std::move(bytes));
}
void import_raw_kv_payload(RawKvStore & raw, const BackendIdentity & backend, const PayloadLayout & layout,
                           const NativeKvPayload & payload) {
    if (!(payload.backend() == backend) || !(payload.layout() == layout))
        invalid("incompatible backend/model/layout at raw KV import");
    const auto & b = payload.block();
    validate_raw(raw.config(), payload.layout(), b);
    // Legacy writes extend packed validity. A rollback must invalidate its old
    // tail explicitly first, otherwise a short restore would expose stale rows.
    if (b.valid_tokens < raw.config().block_tokens) {
        for (const auto & p : layout.planes) {
            const bool longer = p.kind == PayloadPlaneKind::Key
                ? raw.has_k_gpu(static_cast<uint32_t>(b.id), p.layer, b.valid_tokens + 1)
                : raw.has_v_gpu(static_cast<uint32_t>(b.id), p.layer, b.valid_tokens + 1);
            if (longer) invalid("invalidate the legacy packed tail before a shorter restore");
        }
    }
    // All format/range checks precede mutation. Native packed writes do not update mean-K.
    for (const auto & plane : payload.layout().planes) {
        const auto * src = payload.bytes().data() + static_cast<size_t>(plane.offset);
        if (plane.kind == PayloadPlaneKind::Key)
            raw.write_layer_k_gpu(static_cast<uint32_t>(b.original_start), b.valid_tokens, plane.layer, src);
        else
            raw.write_layer_v_gpu(static_cast<uint32_t>(b.original_start), b.valid_tokens, plane.layer, src);
    }
}
} // namespace kvmem
