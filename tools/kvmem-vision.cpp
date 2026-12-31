#include "llama-kvmem-diag.h"
#include "kvmem-vision.h"
#include "common.h"
#include "server-common.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <set>

kvmem_prompt::kvmem_prompt(const std::vector<llama_token> & input)
    : tokens(input), native_(std::make_shared<server_tokens>(input, true)) {}

kvmem_prompt::kvmem_prompt(std::shared_ptr<server_tokens> native) : native_(std::move(native)) {
    tokens.reserve(native_->size());
    for (size_t i = 0; i < native_->size(); ++i) tokens.push_back((*native_)[i]);
    for (const auto & range : media_ranges()) {
        position_offsets_[range.second] = native_->pos_next(range.second) - (llama_pos) range.second;
    }
}

bool kvmem_prompt::has_media() const {
    return std::find(tokens.begin(), tokens.end(), LLAMA_TOKEN_NULL) != tokens.end();
}

size_t kvmem_prompt::common_prefix(const kvmem_prompt & other) const {
    return native_->get_common_prefix(*other.native_);
}

llama_pos kvmem_prompt::model_pos(size_t row) const {
    const auto it = std::prev(position_offsets_.upper_bound(row));
    return (llama_pos) row + it->second;
}

const mtmd_input_chunk * kvmem_prompt::chunk(size_t row) const {
    return native_->find_chunk(row).get();
}

size_t kvmem_prompt::media_end(size_t row) const {
    return row + mtmd_input_chunk_get_n_tokens(chunk(row));
}

std::vector<std::pair<uint32_t, uint32_t>> kvmem_prompt::media_ranges() const {
    std::vector<std::pair<uint32_t, uint32_t>> result;
    for (size_t row = 0; row < tokens.size();) {
        if (tokens[row] != LLAMA_TOKEN_NULL) { ++row; continue; }
        const auto end = media_end(row);
        result.emplace_back(static_cast<uint32_t>(row), static_cast<uint32_t>(end));
        row = end;
    }
    return result;
}

std::shared_ptr<kvmem_prompt> kvmem_prompt::with_generated(const std::vector<llama_token> & gen) const {
    auto native = std::make_shared<server_tokens>(native_->clone());
    native->insert(gen);
    return std::make_shared<kvmem_prompt>(std::move(native));
}

common_chat_msg_spans kvmem_prompt::message_spans(const common_chat_msg_delimiters & delimiters) const {
    return native_->find_message_spans(delimiters);
}

std::vector<std::pair<uint32_t, std::string>> kvmem_prompt::media_identity() const {
    std::vector<std::pair<uint32_t, std::string>> ids;
    for (const auto & range : media_ranges()) ids.emplace_back(range.first, mtmd_input_chunk_get_id(chunk(range.first)));
    return ids;
}

std::shared_ptr<kvmem_prompt> kvmem_prompt::prefix(size_t rows) const {
    auto native = std::make_shared<server_tokens>(native_->clone());
    native->keep_first(rows);
    return std::make_shared<kvmem_prompt>(std::move(native));
}

std::shared_ptr<kvmem_prompt> kvmem_prompt::cache_index() const {
    auto native = std::make_shared<server_tokens>();
    native->has_mtmd = true;
    for (size_t row = 0; row < tokens.size();) {
        if (tokens[row] == LLAMA_TOKEN_NULL) {
            native->push_back_placeholder(chunk(row));
            row = media_end(row);
        } else {
            native->push_back(tokens[row++]);
        }
    }
    return std::make_shared<kvmem_prompt>(std::move(native));
}

size_t kvmem_prompt::index_bytes() const {
    // The private native token vector can retain growth capacity; bound it by
    // twice its length. Media entries here are placeholders in disk-cache mode.
    size_t bytes = sizeof(*this) + sizeof(server_tokens) + tokens.capacity()*sizeof(llama_token) +
        tokens.size()*sizeof(llama_token)*2 + position_offsets_.size()*64;
    for (const auto & range : media_ranges()) {
        size_t size = 0;
        if (mtmd_input_chunk_save(chunk(range.first), nullptr, 0, &size))
            throw std::runtime_error("cannot measure session media index");
        bytes += size + 256;
    }
    return bytes;
}

std::string kvmem_parse_media_messages(const std::string & body, bool allow_images, bool allow_video,
                                      std::vector<std::vector<uint8_t>> & files) {
    auto parsed = common_json::parse(body);
    server_chat_params params;
    params.allow_image = allow_images;
    params.allow_audio = false;
    params.allow_video = allow_video;
    // v1.2.0 generates a fresh per-request marker and writes it into the content
    // parts; rewrite it to the process-wide marker that mtmd/the vision context
    // were initialised with, otherwise mtmd_tokenize cannot find it in the prompt.
    const std::string request_marker = oaicompat_chat_process_media(parsed, params, files);
    const std::string vision_marker = get_media_marker();
    if (request_marker != vision_marker && parsed.contains("messages") && parsed["messages"].is_array()) {
        for (auto & msg : parsed["messages"]) {
            if (!msg.is_object() || !msg.contains("content") || !msg["content"].is_array()) continue;
            for (auto & part : msg["content"]) {
                if (part.is_object() && part.value("type", std::string()) == "media_marker" &&
                        part.value("text", std::string()) == request_marker) {
                    part["text"] = vision_marker;
                }
            }
        }
    }
    return parsed.dump();
}

std::string kvmem_vision_media_marker() {
    return get_media_marker();
}

kvmem_vision::kvmem_vision(llama_model * model, const std::string & path, bool gpu,
                           ggml_backend_dev_t device, int min_tokens, int max_tokens, int n_threads,
                           float video_fps, bool dynamic)
    : model_(model), path_(path), device_(device), min_tokens_(min_tokens),
      max_tokens_(max_tokens), n_threads_(n_threads), dynamic_(dynamic), video_fps_(video_fps) {
    auto params = mtmd_context_params_default();
    const std::string media_marker = get_media_marker();
    params.media_marker = media_marker.c_str();
    // In dynamic residency mode, keep the persistent context on CPU (0 GiB VRAM)
    // for metadata, tokenization, and decode dispatch; GPU encoder contexts are
    // loaded on-demand inside prepare() only for uncached media chunks and freed
    // immediately before returning.
    const bool init_gpu = gpu && !dynamic;
    params.use_gpu = init_gpu;
    params.device = init_gpu ? device : nullptr;
    params.image_min_tokens = min_tokens;
    params.image_max_tokens = max_tokens;
    if (n_threads > 0) params.n_threads = n_threads;
    // Native lazy warmup uses the real image instead of a fixed 2116-token dummy.
    params.warmup = false;
    params.print_timings = true;
    ctx_ = mtmd_init_from_file(path.c_str(), model, params);
    if (!ctx_) throw std::runtime_error("failed to load mmproj: " + path);
    n_embd_ = llama_model_n_embd_inp(model);
    kvmem_diag("KVMEM_TRACE vision_load residency=%s device=%s embedding_width=%d min_tokens=%d max_tokens=%d threads=%d\n",
            dynamic ? "dynamic" : (gpu ? "gpu" : "cpu"),
            (gpu || dynamic) ? (device ? ggml_backend_dev_name(device) : "GPU-auto") : "CPU",
            n_embd_, min_tokens, max_tokens, params.n_threads);
}

kvmem_vision::~kvmem_vision() { mtmd_free(ctx_); }

bool kvmem_vision::supports_video() const {
    return mtmd_helper_support_video(ctx_);
}

std::shared_ptr<kvmem_prompt> kvmem_vision::tokenize(const std::string & prompt,
                                                 const std::vector<std::vector<uint8_t>> & files) {
    std::lock_guard<std::mutex> lock(mu_);
    auto opt = mtmd_helper_init_opt_default();
    opt.video_params.fps_target = video_fps_;
    auto native = std::make_shared<server_tokens>(process_mtmd_prompt(ctx_, prompt, files, opt));
    return std::make_shared<kvmem_prompt>(std::move(native));
}

std::shared_ptr<kvmem_prompt> kvmem_vision::splice_generated_prefix(
        const llama_vocab * vocab,
        const kvmem::GeneratedHistory::Prefix & prefix,
        const std::vector<std::vector<uint8_t>> & prefix_files,
        const std::string & suffix,
        const std::vector<std::vector<uint8_t>> & suffix_files,
        size_t first_part_limit) {
    if (!vocab || !ctx_ || prefix.ids.empty() || suffix.empty() ||
        prefix.media.size() != prefix_files.size() || !kvmem::GeneratedHistory::valid_prefix_media(prefix)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto opt = mtmd_helper_init_opt_default();
    opt.video_params.fps_target = video_fps_;

    auto tokenize_mtmd = [&](const std::string & text, const std::vector<std::vector<uint8_t>> & files,
                             mtmd::input_chunks & chunks, std::vector<mtmd_helper::video_ptr> & videos) -> bool {
        mtmd::bitmaps bitmaps;
        for (const auto & file : files) {
            auto out = mtmd_helper_bitmap_init_from_buf(ctx_, file.data(), file.size(), false, opt);
            if (!out.bitmap) return false;
            bitmaps.entries.emplace_back(out.bitmap);
            if (out.video_ctx) videos.emplace_back(out.video_ctx);
        }
        mtmd_input_text inp_txt = {
            text.data(),
            text.size(),
            /* add_special */ false,
            /* parse_special */ true,
        };
        auto bitmaps_c_ptr = bitmaps.c_ptr();
        return mtmd_tokenize(ctx_, chunks.ptr.get(), &inp_txt, bitmaps_c_ptr.data(), bitmaps_c_ptr.size()) == 0;
    };

    mtmd::input_chunks suffix_chunks(mtmd_input_chunks_init());
    std::vector<mtmd_helper::video_ptr> suffix_videos;
    if (!tokenize_mtmd(suffix, suffix_files, suffix_chunks, suffix_videos)) return nullptr;
    if (mtmd_input_chunks_size(suffix_chunks.ptr.get()) == 0) return nullptr;
    const auto * first_chunk = mtmd_input_chunks_get(suffix_chunks.ptr.get(), 0);
    if (!first_chunk || mtmd_input_chunk_get_type(first_chunk) != MTMD_INPUT_CHUNK_TYPE_TEXT) return nullptr;
    size_t first_n = 0;
    const auto * first_tokens = mtmd_input_chunk_get_tokens_text(first_chunk, &first_n);
    if (!first_tokens || first_n == 0 || !llama_vocab_is_eog(vocab, first_tokens[0])) return nullptr;
    const auto eog_piece = common_token_to_piece(vocab, first_tokens[0], true);
    if (eog_piece.empty() || eog_piece.size() > first_part_limit ||
        suffix.compare(0, eog_piece.size(), eog_piece) != 0) {
        return nullptr;
    }
    // Verify text before the first suffix media marker round-trips cleanly.
    const std::string marker = get_media_marker();
    const size_t first_marker = suffix.find(marker);
    if ((first_marker == std::string::npos) != suffix_files.empty()) return nullptr;
    if (suffix_files.empty() && mtmd_input_chunks_size(suffix_chunks.ptr.get()) != 1) return nullptr;
    const std::string suffix_head = first_marker == std::string::npos ? suffix : suffix.substr(0, first_marker);
    size_t head_offset = 0;
    size_t head_tokens = 0;
    for (; head_tokens < first_n && head_offset < suffix_head.size(); ++head_tokens) {
        const auto piece = common_token_to_piece(vocab, first_tokens[head_tokens], true);
        if (piece.empty() || suffix_head.compare(head_offset, piece.size(), piece) != 0) return nullptr;
        head_offset += piece.size();
    }
    if (head_offset != suffix_head.size()) return nullptr;
    if (suffix_files.empty() && head_tokens != first_n) return nullptr;

    auto combined = std::make_shared<server_tokens>();
    combined->has_mtmd = true;
    if (prefix.media.empty()) {
        for (llama_token tok : prefix.ids) {
            if (tok == LLAMA_TOKEN_NULL) return nullptr;
            combined->push_back(tok);
        }
    } else {
        std::vector<mtmd::input_chunks_ptr> prefix_chunk_owners;
        std::vector<mtmd_helper::video_ptr> prefix_videos;
        std::vector<const mtmd_input_chunk *> reconstructed;
        prefix_chunk_owners.reserve(prefix_files.size());
        reconstructed.reserve(prefix_files.size());
        for (size_t i = 0; i < prefix_files.size(); ++i) {
            mtmd::input_chunks one(mtmd_input_chunks_init());
            std::vector<std::vector<uint8_t>> single{prefix_files[i]};
            if (!tokenize_mtmd(marker, single, one, prefix_videos)) return nullptr;
            const mtmd_input_chunk * media_chunk = nullptr;
            const size_t n_chunks = mtmd_input_chunks_size(one.ptr.get());
            for (size_t c = 0; c < n_chunks; ++c) {
                const auto * ch = mtmd_input_chunks_get(one.ptr.get(), c);
                if (ch && mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    if (media_chunk != nullptr) return nullptr; // multi-chunk prefix media falls back to canonical
                    media_chunk = ch;
                }
            }
            if (!media_chunk) return nullptr;
            const size_t expected_n = prefix.media[i].token_end - prefix.media[i].token_begin;
            if (mtmd_input_chunk_get_n_tokens(media_chunk) != expected_n) return nullptr;
            reconstructed.push_back(media_chunk);
            prefix_chunk_owners.push_back(std::move(one.ptr));
        }
        size_t media_idx = 0;
        for (size_t row = 0; row < prefix.ids.size();) {
            if (media_idx < prefix.media.size() && row == prefix.media[media_idx].token_begin) {
                const auto & span = prefix.media[media_idx];
                for (size_t j = span.token_begin; j < span.token_end; ++j) {
                    if (prefix.ids[j] != LLAMA_TOKEN_NULL) return nullptr;
                }
                combined->push_back(reconstructed[media_idx]);
                row = span.token_end;
                ++media_idx;
            } else {
                if (prefix.ids[row] == LLAMA_TOKEN_NULL) return nullptr;
                combined->push_back(prefix.ids[row++]);
            }
        }
        if (media_idx != prefix.media.size()) return nullptr;
    }
    const size_t suffix_n_chunks = mtmd_input_chunks_size(suffix_chunks.ptr.get());
    for (size_t c = 0; c < suffix_n_chunks; ++c) {
        combined->push_back(mtmd_input_chunks_get(suffix_chunks.ptr.get(), c));
    }
    return std::make_shared<kvmem_prompt>(std::move(combined));
}

bool kvmem_prompt::media_ready(size_t begin) const {
    for (const auto & range : media_ranges()) {
        if (range.second > begin && !embeddings_.count(range.first)) return false;
    }
    return true;
}

mtmd_context * kvmem_vision::acquire_encode_ctx(mtmd_context *& dynamic_gpu,
                                                bool & dynamic_fallback,
                                                double & load_ms) const {
    if (!dynamic_) return ctx_;
    if (dynamic_gpu) return dynamic_gpu;
    if (dynamic_fallback) return ctx_;
    auto gparams = mtmd_context_params_default();
    const std::string marker = get_media_marker();
    gparams.media_marker = marker.c_str();
    gparams.use_gpu = true;
    gparams.device = device_;
    gparams.image_min_tokens = min_tokens_;
    gparams.image_max_tokens = max_tokens_;
    if (n_threads_ > 0) gparams.n_threads = n_threads_;
    gparams.warmup = false;
    gparams.print_timings = true;
    const auto t0 = std::chrono::steady_clock::now();
    dynamic_gpu = mtmd_init_from_file(path_.c_str(), model_, gparams);
    load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!dynamic_gpu) {
        dynamic_fallback = true;
        kvmem_diag("KVMEM_TRACE vision_dynamic_fallback reason=gpu_init_failed load_ms=%.2f\n", load_ms);
        return ctx_;
    }
    return dynamic_gpu;
}

void kvmem_vision::prepare(kvmem_prompt & prompt, size_t begin,
                           const std::function<bool()> & cancelled) {
    constexpr size_t limit = 128ull*1024*1024;
    std::unique_lock<std::timed_mutex> preparation(preparation_mu_, std::defer_lock);
    while (!preparation.try_lock_for(std::chrono::milliseconds(50))) {
        if (cancelled && cancelled()) throw std::runtime_error("media preparation cancelled");
    }
    std::unique_lock<std::mutex> lock(mu_);
    const auto ranges = prompt.media_ranges();
    size_t requested = 0;
    std::set<std::string> distinct;
    for (const auto & range : ranges) {
        if (range.second <= begin && !prompt.embeddings_.count(range.first)) continue;
        const auto * chunk = prompt.chunk(range.first);
        if (!distinct.insert(mtmd_input_chunk_get_id(chunk)).second) continue;
        const size_t tokens = mtmd_input_chunk_get_n_tokens(chunk);
        if (tokens > limit / (sizeof(float)*(size_t)n_embd_)) {
            throw std::invalid_argument("image embeddings exceed 128 MiB; reduce --image-max-tokens");
        }
        requested += tokens*(size_t)n_embd_*sizeof(float);
        if (requested > limit) throw std::invalid_argument("prepared media exceeds 128 MiB; reduce image count or tokens");
    }
    // In dynamic mode, lazily spin up a scoped GPU encoder ONLY if at least one
    // chunk in this prompt misses the embedding cache, then free it immediately
    // via RAII before returning so 100% of vision VRAM is released for LLM decode.
    struct scoped_mtmd {
        mtmd_context * ptr = nullptr;
        ~scoped_mtmd() { if (ptr) mtmd_free(ptr); }
    } dynamic_gpu;
    double dynamic_load_ms = 0.0;
    bool dynamic_fallback = false;
    for (const auto & range : ranges) {
        if (range.second <= begin || prompt.embeddings_.count(range.first)) continue;
        if (cancelled && cancelled()) throw std::runtime_error("media preparation cancelled");
        const auto * chunk = prompt.chunk(range.first);
        const std::string id = mtmd_input_chunk_get_id(chunk);
        auto it = cache_.find(id);
        if (it == cache_.end()) {
            const size_t count = mtmd_input_chunk_get_n_tokens(chunk)*(size_t)n_embd_;
            const size_t bytes = count*sizeof(float);
            while (accounting_->bytes.load() + bytes > limit) {
                auto victim = cache_.end();
                for (auto candidate = cache_.begin(); candidate != cache_.end(); ++candidate) {
                    if (candidate->second.embd.use_count() == 1 &&
                            (victim == cache_.end() || candidate->second.used < victim->second.used)) victim = candidate;
                }
                if (victim != cache_.end()) {
                    cache_bytes_ -= victim->second.embd->size()*sizeof(float);
                    cache_.erase(victim);
                } else {
                    if (cancelled && cancelled()) throw std::runtime_error("media preparation cancelled");
                    accounting_->changed.wait_for(lock, std::chrono::milliseconds(50));
                }
            }
            mtmd_context * enc_ctx = acquire_encode_ctx(dynamic_gpu.ptr, dynamic_fallback, dynamic_load_ms);
            const auto start = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(enc_ctx, chunk) != 0) throw std::runtime_error("vision encoder failed");
            ++prompt.encode_calls;
            prompt.encode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            const float * data = mtmd_get_output_embd(enc_ctx);
            if (!data) throw std::runtime_error("vision encoder returned no embeddings");
            auto * values = new std::vector<float>(data, data + count);
            auto accounting = accounting_;
            accounting->bytes += bytes;
            std::shared_ptr<const std::vector<float>> embedding(values, [accounting, bytes](const std::vector<float> * value) {
                delete value;
                accounting->bytes -= bytes;
                accounting->changed.notify_all();
            });
            it = cache_.emplace(id, entry{std::move(embedding), 0}).first;
            cache_bytes_ += bytes;
        }
        it->second.used = ++clock_;
        prompt.embeddings_[range.first] = it->second.embd;
    }
    kvmem_diag("KVMEM_VISION_PREPARED encodes=%u encoder_ms=%.2f dynamic_gpu=%d dynamic_load_ms=%.2f dynamic_fallback=%d live_bytes=%zu\n",
                prompt.encode_calls, prompt.encode_ms, dynamic_gpu.ptr ? 1 : 0, dynamic_load_ms, dynamic_fallback ? 1 : 0,
                accounting_->bytes.load());
}

kvmem_vision::preencode_result kvmem_vision::preencode_image(
        const std::vector<uint8_t> & image_bytes,
        const std::function<bool()> & should_preempt) {
    constexpr size_t limit = 128ull * 1024 * 1024;
    if (image_bytes.empty()) {
        throw std::invalid_argument("vision preencode image bytes must not be empty");
    }
    if (should_preempt && should_preempt()) {
        return {false, true, 0, 0.0};
    }
    std::unique_lock<std::timed_mutex> preparation(preparation_mu_, std::try_to_lock);
    if (!preparation) {
        return {false, true, 0, 0.0};
    }
    std::unique_lock<std::mutex> lock(mu_);
    if (should_preempt && should_preempt()) {
        return {false, true, 0, 0.0};
    }
    auto opt = mtmd_helper_init_opt_default();
    opt.video_params.fps_target = video_fps_;
    std::vector<std::vector<uint8_t>> files;
    files.push_back(image_bytes);
    auto native = std::make_shared<server_tokens>(process_mtmd_prompt(ctx_, get_media_marker(), files, opt));
    kvmem_prompt prompt(std::move(native));
    const auto ranges = prompt.media_ranges();
    if (ranges.size() != 1) {
        throw std::invalid_argument("vision preencode requires a single image");
    }
    const auto * chunk = prompt.chunk(ranges[0].first);
    const char * raw_id = mtmd_input_chunk_get_id(chunk);
    const std::string id = raw_id ? std::string(raw_id) : std::string();
    if (id.empty()) {
        throw std::runtime_error("vision chunk missing content id");
    }
    const size_t tokens = mtmd_input_chunk_get_n_tokens(chunk);
    if (auto it = cache_.find(id); it != cache_.end()) {
        it->second.used = ++clock_;
        kvmem_diag("KVMEM_VISION_PREENCODE cached=1 preempted=0 tokens=%zu encoder_ms=0.00 live_bytes=%zu\n",
                   tokens, accounting_->bytes.load());
        return {true, false, tokens, 0.0};
    }
    if (should_preempt && should_preempt()) {
        return {false, true, 0, 0.0};
    }
    if (tokens > limit / (sizeof(float) * (size_t)n_embd_)) {
        throw std::invalid_argument("image embeddings exceed 128 MiB; reduce --image-max-tokens");
    }
    const size_t count = tokens * (size_t)n_embd_;
    const size_t bytes = count * sizeof(float);
    while (accounting_->bytes.load() + bytes > limit) {
        auto victim = cache_.end();
        for (auto candidate = cache_.begin(); candidate != cache_.end(); ++candidate) {
            if (candidate->second.embd.use_count() == 1 &&
                    (victim == cache_.end() || candidate->second.used < victim->second.used)) {
                victim = candidate;
            }
        }
        if (victim != cache_.end()) {
            cache_bytes_ -= victim->second.embd->size() * sizeof(float);
            cache_.erase(victim);
        } else {
            // Do not stall speculative preencode waiting on pinned active foreground turns.
            return {false, true, 0, 0.0};
        }
    }
    struct scoped_mtmd {
        mtmd_context * ptr = nullptr;
        ~scoped_mtmd() { if (ptr) mtmd_free(ptr); }
    } dynamic_gpu;
    double dynamic_load_ms = 0.0;
    bool dynamic_fallback = false;
    mtmd_context * enc_ctx = acquire_encode_ctx(dynamic_gpu.ptr, dynamic_fallback, dynamic_load_ms);
    const auto start = std::chrono::steady_clock::now();
    if (mtmd_encode_chunk(enc_ctx, chunk) != 0) {
        throw std::runtime_error("vision encoder failed");
    }
    const double encode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    const float * data = mtmd_get_output_embd(enc_ctx);
    if (!data) {
        throw std::runtime_error("vision encoder returned no embeddings");
    }
    auto * values = new std::vector<float>(data, data + count);
    auto accounting = accounting_;
    accounting->bytes += bytes;
    std::shared_ptr<const std::vector<float>> embedding(values, [accounting, bytes](const std::vector<float> * value) {
        delete value;
        accounting->bytes -= bytes;
        accounting->changed.notify_all();
    });
    cache_.emplace(id, entry{std::move(embedding), ++clock_});
    cache_bytes_ += bytes;
    kvmem_diag("KVMEM_VISION_PREENCODE cached=0 preempted=0 tokens=%zu encoder_ms=%.2f dynamic_gpu=%d dynamic_load_ms=%.2f live_bytes=%zu\n",
               tokens, encode_ms, dynamic_gpu.ptr ? 1 : 0, dynamic_load_ms, accounting_->bytes.load());
    return {false, false, tokens, encode_ms};
}

int kvmem_vision::decode(llama_context * ctx, const kvmem_prompt & prompt, size_t row, int n_batch,
                       const std::function<int(llama_batch)> & dispatch) {
    const auto * chunk = prompt.chunk(row);
    const auto ready = prompt.embeddings_.find(row);
    if (ready == prompt.embeddings_.end()) throw std::logic_error("media was not prepared before lane admission");
    struct callback_data {
        size_t row;
        const std::function<int(llama_batch)> * dispatch;
    } data {row, &dispatch};
    auto decode = [](llama_context *, llama_batch batch, void * opaque) -> int32_t {
        auto & data = *static_cast<callback_data *>(opaque);
        std::vector<llama_pos> logical(batch.n_tokens);
        for (int i = 0; i < batch.n_tokens; ++i) logical[i] = data.row + i;
        batch.logical_pos = logical.data();
        const int rc = (*data.dispatch)(batch);
        if (rc == 0) data.row += batch.n_tokens;
        return rc;
    };
    llama_pos next = prompt.model_pos(row);
    const int rc = mtmd_helper_decode_image_chunk_with_decoder(ctx_, ctx, chunk, const_cast<float *>(ready->second->data()),
            next, 0, n_batch, &next, nullptr, &data, decode);
    if (rc == 0 && next != prompt.model_pos(prompt.media_end(row))) throw std::runtime_error("inconsistent image position cursor");
    return rc;
}
