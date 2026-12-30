// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Alexey Fateev (alesha-pro)
//
// The cold half of the plugin API: names, draft tree helpers, ControlBank
// composition, the factory registry and PluginHost. Nothing here runs in the
// per-layer loop.

#include "tundra/core/cvec_schema.hpp"
#include "tundra/plugins/hook_chain.hpp"
#include "tundra/plugins/plugin_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <system_error>
#include <utility>

namespace tundra::plugins {

namespace {

bool reject(std::string* error, std::string reason) {
    if (error != nullptr) *error = std::move(reason);
    return false;
}

bool all_finite(const std::vector<float>& values) noexcept {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

// Layer index of a "direction.<layer>" tensor name, or -1.
int direction_layer(std::string_view tensor_name) noexcept {
    static constexpr std::string_view kPrefix = "direction.";
    if (tensor_name.size() <= kPrefix.size() || tensor_name.size() > kPrefix.size() + 9 ||
        tensor_name.substr(0, kPrefix.size()) != kPrefix)
        return -1;
    int layer = 0;
    for (char c : tensor_name.substr(kPrefix.size())) {
        if (c < '0' || c > '9') return -1;
        layer = layer * 10 + (c - '0');
    }
    return layer;
}

// Strict decimal number: [+-]digits[.digits][e[+-]digits]. Independent of the
// C locale. False when `text` is not entirely such a number.
bool parse_decimal(std::string_view text, double& out) noexcept {
    std::size_t i = 0;
    bool negative = false;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) negative = text[i++] == '-';

    std::uint64_t mantissa = 0;
    int digits = 0;
    int exponent = 0;
    bool any = false;
    for (; i < text.size() && text[i] >= '0' && text[i] <= '9'; ++i) {
        any = true;
        if (digits < 18) {
            mantissa = mantissa * 10 + static_cast<std::uint64_t>(text[i] - '0');
            digits += mantissa != 0 ? 1 : 0;
        } else {
            ++exponent;
        }
    }
    if (i < text.size() && text[i] == '.') {
        for (++i; i < text.size() && text[i] >= '0' && text[i] <= '9'; ++i) {
            any = true;
            if (digits < 18) {
                mantissa = mantissa * 10 + static_cast<std::uint64_t>(text[i] - '0');
                digits += mantissa != 0 ? 1 : 0;
                --exponent;
            }
        }
    }
    if (!any) return false;
    if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
        ++i;
        bool exp_negative = false;
        if (i < text.size() && (text[i] == '+' || text[i] == '-')) exp_negative = text[i++] == '-';
        if (i == text.size()) return false;
        int value = 0;
        for (; i < text.size() && text[i] >= '0' && text[i] <= '9'; ++i)
            if (value < 10000) value = value * 10 + (text[i] - '0');
        exponent += exp_negative ? -value : value;
    }
    if (i != text.size()) return false;

    // Powers of ten up to 1e22 are exact doubles, so one multiply or divide by
    // them rounds correctly.
    static constexpr double kPow10[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                                        1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    const double digits_value = static_cast<double>(mantissa);
    double magnitude = 0.0;
    if (exponent >= 0 && exponent <= 22) magnitude = digits_value * kPow10[exponent];
    else if (exponent < 0 && exponent >= -22) magnitude = digits_value / kPow10[-exponent];
    else magnitude = digits_value * std::pow(10.0, static_cast<double>(exponent));
    out = negative ? -magnitude : magnitude;
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------

const char* plugin_kind_name(PluginKind kind) noexcept {
    switch (kind) {
        case PluginKind::ExpertPredictor: return "expert_predictor";
        case PluginKind::ControlVector: return "control_vector";
        case PluginKind::SpecDrafter: return "spec_drafter";
        case PluginKind::Router: return "router";
        case PluginKind::LoopedAdapter: return "looped_adapter";
    }
    return "unknown";
}

ModuleKind module_kind_of(PluginKind kind) noexcept {
    switch (kind) {
        case PluginKind::ExpertPredictor: return ModuleKind::ExpertPredictor;
        case PluginKind::ControlVector: return ModuleKind::ControlVector;
        case PluginKind::SpecDrafter: return ModuleKind::SpecDrafter;
        case PluginKind::Router: return ModuleKind::Router;
        case PluginKind::LoopedAdapter: return ModuleKind::LoopedAdapter;
    }
    return ModuleKind::Unknown;
}

const char* drafter_kind_name(DrafterKind kind) noexcept {
    switch (kind) {
        case DrafterKind::DFlash2: return "dflash2";
        case DrafterKind::DFly: return "dfly";
        case DrafterKind::DSpark: return "dspark";
        case DrafterKind::MTP: return "mtp";
        case DrafterKind::None: break;
    }
    return "none";
}

bool drafter_kind_from_string(std::string_view text, DrafterKind& out) noexcept {
    for (DrafterKind kind : {DrafterKind::DFlash2, DrafterKind::DFly, DrafterKind::DSpark, DrafterKind::MTP}) {
        if (text == drafter_kind_name(kind)) {
            out = kind;
            return true;
        }
    }
    if (text == "off" || text == "none") {
        out = DrafterKind::None;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Draft tree helpers
// ---------------------------------------------------------------------------

bool validate_draft_tree(const DraftTree& tree, int vocab_size, std::string* error) {
    if (tree.count < 0 || tree.count > tree.capacity) return reject(error, "draft tree count is outside its capacity");
    if (tree.count > 0 && tree.nodes == nullptr) return reject(error, "draft tree has no node storage");
    for (int i = 0; i < tree.count; ++i) {
        const DraftNode& node = tree.nodes[i];
        if (node.parent < -1 || node.parent >= i)
            return reject(error, "draft node " + std::to_string(i) + " does not follow its parent");
        const int parent_depth = node.parent < 0 ? 0 : tree.nodes[node.parent].depth;
        if (node.depth != parent_depth + 1)
            return reject(error, "draft node " + std::to_string(i) + " has an inconsistent depth");
        if (node.token < 0 || (vocab_size > 0 && node.token >= vocab_size))
            return reject(error, "draft node " + std::to_string(i) + " holds an invalid token");
    }
    return true;
}

bool build_ancestry_mask(const DraftTree& tree, std::uint64_t* mask_rows, int words_per_row) noexcept {
    if (tree.count < 0 || tree.count > tree.capacity) return false;
    if (tree.count == 0) return true;
    if (tree.nodes == nullptr || mask_rows == nullptr || words_per_row < ancestry_words(tree.count)) return false;

    const auto words = static_cast<std::size_t>(words_per_row);
    for (int i = 0; i < tree.count; ++i) {
        const std::int32_t parent = tree.nodes[i].parent;
        if (parent < -1 || parent >= i) return false;
        std::uint64_t* row = mask_rows + static_cast<std::size_t>(i) * words;
        if (parent < 0) {
            std::fill(row, row + words, std::uint64_t{0});
        } else {
            // Parents come first, so the parent's row is already complete.
            std::copy_n(mask_rows + static_cast<std::size_t>(parent) * words, words, row);
        }
        row[static_cast<std::size_t>(i) >> 6] |= std::uint64_t{1} << (static_cast<unsigned>(i) & 63u);
    }
    return true;
}

int select_accepted_path(const DraftTree& tree, const std::int32_t* target_tokens, std::int32_t* accepted_nodes,
                         int capacity, std::int32_t* next_token) noexcept {
    if (target_tokens == nullptr) {
        if (next_token != nullptr) *next_token = -1;
        return 0;
    }
    int accepted = 0;
    std::int32_t parent = -1;
    std::int32_t wanted = target_tokens[0];
    const int count = (tree.nodes != nullptr && tree.count <= tree.capacity) ? tree.count : 0;
    while (accepted < capacity && accepted_nodes != nullptr) {
        int match = -1;
        // A child always has a larger index than its parent.
        for (int i = parent + 1; i < count; ++i) {
            if (tree.nodes[i].parent == parent && tree.nodes[i].token == wanted) {
                match = i;
                break;
            }
        }
        if (match < 0) break;
        accepted_nodes[accepted++] = match;
        parent = match;
        wanted = target_tokens[match + 1];
    }
    if (next_token != nullptr) *next_token = wanted;
    return accepted;
}

// ---------------------------------------------------------------------------
// ControlBank
// ---------------------------------------------------------------------------

ControlBank::ControlBank(int layer_count, int hidden_dim)
    : layer_count_(std::max(layer_count, 0)), hidden_dim_(std::max(hidden_dim, 0)) {}

bool ControlBank::add(ControlVector vector, float scale, int layer_begin, int layer_end, std::string* error) {
    const std::string label = vector.name.empty() ? std::string("control vector") : "'" + vector.name + "'";
    if (layer_count_ <= 0 || hidden_dim_ <= 0) return reject(error, "the control bank has no model shape");
    if (layer_count_ > kMaxHookLayers)
        return reject(error, "control vectors support models of up to " + std::to_string(kMaxHookLayers) + " layers");
    if (vector.hidden_dim != hidden_dim_)
        return reject(error, label + " is " + std::to_string(vector.hidden_dim) + " wide, the model's hidden size is " +
                                 std::to_string(hidden_dim_));
    if (vector.layers.empty()) return reject(error, label + " has no directions");
    if (vector.rows.size() != vector.layers.size() * static_cast<std::size_t>(hidden_dim_))
        return reject(error, label + " has a row table of the wrong size");
    if (!std::is_sorted(vector.layers.begin(), vector.layers.end()))
        return reject(error, label + " lists its layers out of order");
    if (vector.layers.front() < 0 || vector.layers.back() >= layer_count_)
        return reject(error, label + " steers layer " + std::to_string(vector.layers.back()) + ", the model has layers 0 to " +
                                 std::to_string(layer_count_ - 1));
    if (!std::isfinite(scale)) return reject(error, label + " has a scale that is not a finite number");
    if (!all_finite(vector.rows)) return reject(error, label + " holds values that are not finite");

    if (layer_end < 0) layer_end = layer_count_ - 1;
    if (layer_begin < 0 || layer_begin > layer_end || layer_end >= layer_count_)
        return reject(error, label + ": layer range " + std::to_string(layer_begin) + ".." + std::to_string(layer_end) +
                                 " is outside the model's layers 0.." + std::to_string(layer_count_ - 1));
    const bool selected = std::any_of(vector.layers.begin(), vector.layers.end(),
                                      [=](std::int32_t layer) { return layer >= layer_begin && layer <= layer_end; });
    if (!selected)
        return reject(error, label + " has no directions in layers " + std::to_string(layer_begin) + ".." +
                                 std::to_string(layer_end));

    Entry entry;
    entry.vector = std::move(vector);
    entry.scale = scale;
    entry.layer_begin = layer_begin;
    entry.layer_end = layer_end;
    entries_.push_back(std::move(entry));
    if (!compose()) {
        entries_.pop_back();
        return reject(error, label + " makes the combined steering overflow");
    }
    return true;
}

float ControlBank::scale(std::size_t index) const noexcept {
    return index < entries_.size() ? entries_[index].scale : 0.0f;
}

std::string_view ControlBank::name(std::size_t index) const noexcept {
    return index < entries_.size() ? std::string_view(entries_[index].vector.name) : std::string_view();
}

bool ControlBank::set_scale(std::size_t index, float scale, std::string* error) {
    if (index >= entries_.size()) return reject(error, "no control vector at index " + std::to_string(index));
    if (!std::isfinite(scale)) return reject(error, "a control vector scale must be a finite number");
    const float previous = entries_[index].scale;
    if (previous == scale) return true;
    entries_[index].scale = scale;
    if (!compose()) {
        entries_[index].scale = previous;
        return reject(error, "that scale makes the combined steering overflow");
    }
    return true;
}

void ControlBank::clear() noexcept {
    entries_.clear();
    additive_.clear();
    has_additive_.clear();
    projections_.clear();
    active_layers_ = LayerSet{};
    ++epoch_;
}

const float* ControlBank::additive_row(int layer) const noexcept {
    if (layer < 0 || static_cast<std::size_t>(layer) >= has_additive_.size() || has_additive_[static_cast<std::size_t>(layer)] == 0)
        return nullptr;
    return additive_.data() + static_cast<std::size_t>(layer) * static_cast<std::size_t>(hidden_dim_);
}

int ControlBank::projection_count(int layer) const noexcept {
    if (layer < 0 || static_cast<std::size_t>(layer) >= projections_.size()) return 0;
    return static_cast<int>(projections_[static_cast<std::size_t>(layer)].size());
}

ControlBank::Projection ControlBank::projection(int layer, int index) const noexcept {
    if (index < 0 || index >= projection_count(layer)) return Projection{};
    const ProjectionRef ref = projections_[static_cast<std::size_t>(layer)][static_cast<std::size_t>(index)];
    const Entry& entry = entries_[ref.entry];
    Projection result;
    result.direction = entry.vector.rows.data() + static_cast<std::size_t>(ref.row) * static_cast<std::size_t>(hidden_dim_);
    result.scale = entry.scale;
    return result;
}

// Rebuild the per-layer result from the entries. The additive rows are summed
// in double precision in attach order and rounded to float once. False when a
// folded value does not fit a float; the previous result then stays in place.
bool ControlBank::compose() {
    const auto layers = static_cast<std::size_t>(layer_count_);
    const auto width = static_cast<std::size_t>(hidden_dim_);
    std::vector<double> sums;
    std::vector<std::uint8_t> has_additive(layers, 0);
    std::vector<std::vector<ProjectionRef>> projections(layers);
    LayerSet active{};

    for (std::size_t e = 0; e < entries_.size(); ++e) {
        const Entry& entry = entries_[e];
        if (entry.scale == 0.0f) continue;  // a muted vector steers nothing
        const double scale = static_cast<double>(entry.scale);
        for (std::size_t r = 0; r < entry.vector.layers.size(); ++r) {
            const int layer = entry.vector.layers[r];
            if (layer < entry.layer_begin || layer > entry.layer_end) continue;
            const auto slot = static_cast<std::size_t>(layer);
            active.set(layer);
            if (entry.vector.mode == ControlMode::Ablate) {
                projections[slot].push_back(ProjectionRef{static_cast<std::uint32_t>(e), static_cast<std::uint32_t>(r)});
                continue;
            }
            if (sums.empty()) sums.assign(layers * width, 0.0);
            has_additive[slot] = 1;
            const float* row = entry.vector.rows.data() + r * width;
            double* sum = sums.data() + slot * width;
            for (std::size_t i = 0; i < width; ++i) sum[i] += scale * static_cast<double>(row[i]);
        }
    }

    std::vector<float> additive;
    if (!sums.empty()) {
        additive.resize(layers * width);
        const double limit = static_cast<double>(std::numeric_limits<float>::max());
        for (std::size_t i = 0; i < sums.size(); ++i) {
            if (!(std::fabs(sums[i]) <= limit)) return false;
            additive[i] = static_cast<float>(sums[i]);
        }
    }

    additive_ = std::move(additive);
    has_additive_ = std::move(has_additive);
    projections_ = std::move(projections);
    active_layers_ = active;
    ++epoch_;
    return true;
}

// ---------------------------------------------------------------------------
// Control vector files
// ---------------------------------------------------------------------------

bool load_control_vector(const std::string& path, const ModuleManifest& manifest, ControlVector& out,
                         std::string* error) {
    return load_control_vector_range(path, manifest, 0, -1, out, error);
}

bool load_control_vector_range(const std::string& path, const ModuleManifest& manifest, int begin, int end,
                               ControlVector& out, std::string* error) {
    out = ControlVector{};
    if (begin == 0 && end == -1) {
        begin = manifest.cvec_begin;
        end = manifest.cvec_end;
    }
    if (manifest.cvec_mode != "ablate" && manifest.cvec_mode != "add" && manifest.cvec_mode != "project")
        return reject(error, "invalid control vector mode");
    if (manifest.hidden_dim <= 0 || manifest.hidden_dim > std::numeric_limits<std::int32_t>::max())
        return reject(error, "the control vector does not state its width");
    const auto width = static_cast<std::uint64_t>(manifest.hidden_dim);

    struct Source {
        const ManifestTensor* tensor;
        int layer;
        std::uint64_t rows;
    };
    std::vector<Source> sources;
    std::uint64_t total_rows = 0;
    std::uint64_t total_bytes = 0;
    for (const ManifestTensor& tensor : manifest.tensors) {
        const bool packed = tensor.name == "directions";
        const bool add = !packed && manifest.cvec_mode == "add";
        bool alias = false;
        const int layer = packed ? 0 : add ? core::detail::additive_layer(tensor.name, alias) : direction_layer(tensor.name);
        if (add && (layer < 1 || tensor.n_dims != 1 || (alias && tensor.type != kTensorBF16)))
            return reject(error, "invalid additive tensor '" + tensor.name + "'");
        if (layer < 0) continue;
        const bool is_bf16 = manifest.cvec_mode == "add" && !packed && tensor.type == kTensorBF16;
        if ((tensor.type != kTensorF32 && !is_bf16) || tensor.dims[0] != width ||
            (packed ? tensor.n_dims != 3 || tensor.dims[2] > kMaxHookLayers || manifest.tensors.size() != 1 :
                      tensor.n_dims < 1 || tensor.n_dims > 2) ||
            (manifest.cvec_mode != "add" && tensor.dims[1] > 64))
            return reject(error, "tensor '" + tensor.name + "' must be F32/BF16 with " + std::to_string(width) +
                                     " values per row");
        const std::uint64_t rows = tensor.dims[1] * tensor.dims[2];
        const std::size_t elem_size = is_bf16 ? sizeof(std::uint16_t) : sizeof(float);
        if (!rows || rows > SIZE_MAX / width / sizeof(float) || tensor.byte_size != rows * width * elem_size ||
            tensor.byte_size > manifest.file_size - total_bytes)
            return reject(error, "tensor '" + tensor.name + "' has an unexpected size");
        sources.push_back(Source{&tensor, layer, rows});
        total_rows += rows;
        total_bytes += tensor.byte_size;
        // Tensors of a real file do not overlap, so together they cannot be
        // larger than the file. This also bounds the allocation below.
        if (total_bytes > manifest.file_size)
            return reject(error, "the direction tensors are larger than the file");
    }
    if (sources.empty()) return reject(error, "the control vector has no direction.<layer> tensors");
    // By layer; tensors of one layer keep their order in the file.
    std::sort(sources.begin(), sources.end(), [](const Source& a, const Source& b) {
        return a.layer != b.layer ? a.layer < b.layer : a.tensor < b.tensor;
    });

    // A BF16 companion is another representation of the same pre-scaled row.
    // Use the F32 payload when both are present. Never add the row twice.
    if (manifest.cvec_mode == "add") {
        std::size_t kept = 0;
        for (const Source& src : sources) {
            if (kept && sources[kept - 1].layer == src.layer) {
                if (src.tensor->type == kTensorF32) sources[kept - 1] = src;
                --total_rows;
            } else {
                sources[kept++] = src;
            }
        }
        sources.resize(kept);
    }

    const std::filesystem::path file(path);
    std::error_code ec;
    const std::uintmax_t file_size = std::filesystem::file_size(file, ec);
    if (ec) return reject(error, "cannot size '" + path + "': " + ec.message());
    std::ifstream stream(file, std::ios::binary);
    if (!stream) return reject(error, "cannot open '" + path + "'");

    // The header was checked against the file it was read from. Check again
    // against the file as it is now before any payload is read.
    for (const Source& source : sources) {
        const ManifestTensor& tensor = *source.tensor;
        if (manifest.data_offset > file_size || tensor.offset > file_size - manifest.data_offset ||
            tensor.byte_size > file_size - manifest.data_offset - tensor.offset)
            return reject(error, "tensor '" + tensor.name + "' lies past the end of '" + path + "'");
    }

    out.name = file.filename().string();
    out.mode = manifest.cvec_mode == "add" ? ControlMode::Add : ControlMode::Ablate;
    out.hidden_dim = static_cast<int>(width);
    out.layers.reserve(static_cast<std::size_t>(total_rows));
    out.rows.resize(static_cast<std::size_t>(total_rows * width));

    std::vector<unsigned char> raw;
    std::size_t cursor = 0;
    for (const Source& source : sources) {
        const ManifestTensor& tensor = *source.tensor;
        raw.resize(static_cast<std::size_t>(tensor.byte_size));
        stream.clear();
        stream.seekg(static_cast<std::streamoff>(manifest.data_offset + tensor.offset), std::ios::beg);
        stream.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (!stream || static_cast<std::size_t>(stream.gcount()) != raw.size())
            return reject(error, "cannot read tensor '" + tensor.name + "' from '" + path + "'");
        if (tensor.type == kTensorBF16) {
            for (std::size_t i = 0; i < raw.size(); i += sizeof(std::uint16_t)) {
                const std::uint32_t bits =
                    (static_cast<std::uint32_t>(raw[i]) | (static_cast<std::uint32_t>(raw[i + 1]) << 8)) << 16;
                std::memcpy(&out.rows[cursor++], &bits, sizeof(float));
            }
        } else {
            for (std::size_t i = 0; i < raw.size(); i += sizeof(float)) {
                const std::uint32_t bits = static_cast<std::uint32_t>(raw[i]) | (static_cast<std::uint32_t>(raw[i + 1]) << 8) |
                                           (static_cast<std::uint32_t>(raw[i + 2]) << 16) |
                                           (static_cast<std::uint32_t>(raw[i + 3]) << 24);
                std::memcpy(&out.rows[cursor++], &bits, sizeof(float));
            }
        }
        for (std::uint64_t r = 0; r < source.rows; ++r)
            out.layers.push_back(source.layer + static_cast<int>(r / tensor.dims[1]));
    }
    if (!all_finite(out.rows)) return reject(error, "'" + path + "' holds values that are not finite");
    // An all-zero packed row marks a disabled direction at this visit.
    const bool packed = sources.front().tensor->name == "directions";
    std::size_t kept = 0;
    for (std::size_t r = 0; r < out.layers.size(); ++r) {
        const int layer = out.layers[r];
        if (layer < begin || (end >= 0 && layer > end)) continue;
        const auto* row = out.rows.data() + r * width;
        if (packed && std::all_of(row, row + width, [](float x) { return x == 0; })) continue;
        if (kept != r) std::copy_n(row, width, out.rows.data() + kept * width);
        out.layers[kept++] = layer;
    }
    out.layers.resize(kept);
    out.rows.resize(kept * width);
    if (!kept) return reject(error, "no directions in layers " + std::to_string(begin) + ".." + std::to_string(end));
    return true;
}

// ---------------------------------------------------------------------------
// Command line text
// ---------------------------------------------------------------------------

bool parse_control_vector_spec(std::string_view spec, ControlVectorRequest& out, std::string* error) {
    out = ControlVectorRequest{};
    if (spec.empty()) return reject(error, "--cvec needs a file");

    std::string_view path = spec;
    double scale = 1.0;
    const std::size_t colon = spec.rfind(':');
    if (colon != std::string_view::npos) {
        const std::string_view tail = spec.substr(colon + 1);
        if (tail.empty()) return reject(error, "--cvec '" + std::string(spec) + "': a scale is missing after ':'");
        double parsed = 0.0;
        // Text that is not a number is part of the path (a Windows drive letter).
        if (parse_decimal(tail, parsed)) {
            path = spec.substr(0, colon);
            scale = parsed;
        }
    }
    if (path.empty()) return reject(error, "--cvec '" + std::string(spec) + "': the file name is missing");
    if (!(std::fabs(scale) <= static_cast<double>(std::numeric_limits<float>::max())))
        return reject(error, "--cvec '" + std::string(spec) + "': the scale is out of range");
    out.path = std::string(path);
    out.scale = static_cast<float>(scale);
    return true;
}

bool parse_router_plugin_spec(std::string_view spec, std::string& plugin_name, std::string& arg, std::string* error) {
    plugin_name.clear();
    arg.clear();
    const std::size_t colon = spec.find(':');
    const std::string_view head = spec.substr(0, colon);
    if (head.empty()) return reject(error, "--router-plugin needs a plugin name");
    const bool clean = std::all_of(head.begin(), head.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
               c == '.';
    });
    if (!clean)
        return reject(error, "--router-plugin '" + std::string(spec) + "': a plugin name uses letters, digits, '_', '-' and '.'");
    plugin_name = std::string(head);
    if (colon != std::string_view::npos) arg = std::string(spec.substr(colon + 1));
    return true;
}

// ---------------------------------------------------------------------------
// PluginRegistry
// ---------------------------------------------------------------------------

bool PluginRegistry::add(PluginKind kind, std::string_view impl, PluginFactory factory, std::string* error) {
    if (impl.empty()) return reject(error, "a plugin implementation needs a name");
    if (!factory) return reject(error, "plugin '" + std::string(impl) + "' has no factory");
    if (contains(kind, impl))
        return reject(error, std::string(plugin_kind_name(kind)) + " plugin '" + std::string(impl) + "' is already registered");
    entries_.push_back(Entry{kind, std::string(impl), std::move(factory)});
    return true;
}

bool PluginRegistry::contains(PluginKind kind, std::string_view impl) const noexcept {
    return std::any_of(entries_.begin(), entries_.end(),
                       [&](const Entry& entry) { return entry.kind == kind && entry.impl == impl; });
}

std::vector<std::string> PluginRegistry::list(PluginKind kind) const {
    std::vector<std::string> names;
    for (const Entry& entry : entries_)
        if (entry.kind == kind) names.push_back(entry.impl);
    std::sort(names.begin(), names.end());
    return names;
}

std::unique_ptr<IPlugin> PluginRegistry::create(const PluginCreateInfo& info, std::string* error) const {
    for (const Entry& entry : entries_) {
        if (entry.kind != info.kind || entry.impl != info.impl) continue;
        std::string reason;
        std::unique_ptr<IPlugin> plugin = entry.factory(info, reason);
        if (!plugin) {
            reject(error, reason.empty() ? "plugin '" + entry.impl + "' could not be created" : reason);
            return nullptr;
        }
        if (plugin->kind() != info.kind) {
            reject(error, "plugin '" + entry.impl + "' was registered as a " + plugin_kind_name(info.kind) +
                              " but is a " + plugin_kind_name(plugin->kind()));
            return nullptr;
        }
        return plugin;
    }
    reject(error, "no " + std::string(plugin_kind_name(info.kind)) + " plugin named '" + std::string(info.impl) +
                      "' is built into this engine");
    return nullptr;
}

PluginRegistry& PluginRegistry::global() {
    static PluginRegistry registry;
    return registry;
}

std::string default_plugin_impl(PluginKind kind, const ModuleManifest* manifest, DrafterKind drafter) {
    if (manifest != nullptr && !manifest->impl.empty()) return manifest->impl;
    switch (kind) {
        case PluginKind::ExpertPredictor: return "expertnet";
        case PluginKind::ControlVector: return "controlbank";
        case PluginKind::SpecDrafter:
            if (drafter == DrafterKind::None && manifest != nullptr && !manifest->drafter_kind.empty())
                return manifest->drafter_kind;
            return drafter_kind_name(drafter);
        case PluginKind::Router: return "router";
        case PluginKind::LoopedAdapter: return "looped";
    }
    return {};
}

// ---------------------------------------------------------------------------
// PluginHost
// ---------------------------------------------------------------------------

namespace {

std::string joined(const std::vector<std::string>& names) {
    if (names.empty()) return "none";
    std::string text;
    for (const std::string& name : names) {
        if (!text.empty()) text += ", ";
        text += name;
    }
    return text;
}

}  // namespace

PluginHost::PluginHost(const PluginRegistry& registry) : registry_(&registry), hooks_(std::make_unique<HookChain>()) {}

PluginHost::~PluginHost() { unload(); }

bool PluginHost::plan_file(PluginKind kind, const char* flag, const std::string& path, DrafterKind drafter,
                           std::string* error) {
    PlannedModule module;
    module.kind = kind;
    module.flag = flag;
    module.path = path;
    module.has_manifest = true;

    const ManifestResult inspected = inspect_gguf_file(path, module.manifest);
    if (!inspected.ok()) return reject(error, std::string(flag) + ": " + inspected.message);
    const CompatReport report = check_module_compatibility(module.manifest, module_kind_of(kind), model_);
    if (!report.ok()) return reject(error, std::string(flag) + " '" + path + "': " + report.message);
    for (const std::string& text : report.notes) notes_.push_back(std::string(flag) + " '" + path + "': " + text);

    if (kind == PluginKind::SpecDrafter && !module.manifest.drafter_kind.empty() &&
        module.manifest.drafter_kind != drafter_kind_name(drafter))
        return reject(error, std::string(flag) + " '" + path + "' is a " + module.manifest.drafter_kind +
                                 " drafter, the session asked for " + drafter_kind_name(drafter));

    if (kind == PluginKind::ControlVector) {
        module.impl = "controlbank";
    } else {
        module.impl = default_plugin_impl(kind, &module.manifest, drafter);
    }
    if (!registry_->contains(kind, module.impl))
        return reject(error, std::string(flag) + ": this engine has no '" + module.impl + "' " + plugin_kind_name(kind) +
                                 " backend (available: " + joined(registry_->list(kind)) + ")");
    planned_.push_back(std::move(module));
    return true;
}

bool PluginHost::plan(const ModuleRequests& requests, const ModelGeometry& model, std::string* error) {
    unload();
    planned_.clear();
    notes_.clear();
    model_ = model;
    control_bank_ = ControlBank(model.layer_count, model.hidden_dim);
    drafter_ = requests.drafter;
    if (requests.empty()) return true;

    const bool ok = plan_requests(requests, error);
    if (!ok) {
        planned_.clear();
        control_bank_.clear();
    }
    return ok;
}

bool PluginHost::plan_requests(const ModuleRequests& requests, std::string* error) {
    if (model_.layer_count <= 0 || model_.hidden_dim <= 0)
        return reject(error, "the base model's shape is unknown, so no module can be attached");

    if (!requests.expert_predictor_path.empty() &&
        !plan_file(PluginKind::ExpertPredictor, "--expert-predictor", requests.expert_predictor_path, DrafterKind::None,
                   error))
        return false;

    for (const ControlVectorRequest& request : requests.control_vectors) {
        if (!plan_file(PluginKind::ControlVector, "--cvec", request.path, DrafterKind::None, error)) return false;
        ControlVector vector;
        std::string reason;
        if (!load_control_vector_range(request.path, planned_.back().manifest, request.layer_begin,
                                       request.layer_end, vector, &reason) ||
            !control_bank_.add(std::move(vector), request.scale, request.layer_begin, request.layer_end, &reason))
            return reject(error, "--cvec '" + request.path + "': " + reason);
    }

    if (requests.drafter != DrafterKind::None) {
        if (!requests.drafter_path.empty()) {
            if (!plan_file(PluginKind::SpecDrafter, "--specdec", requests.drafter_path, requests.drafter, error))
                return false;
        } else {
            // A drafter without a file lives in the base model. It is a plugin
            // only when a backend offers one; otherwise the model adapter runs
            // its own.
            PlannedModule module;
            module.kind = PluginKind::SpecDrafter;
            module.flag = "--specdec";
            module.impl = drafter_kind_name(requests.drafter);
            if (registry_->contains(module.kind, module.impl)) {
                planned_.push_back(std::move(module));
            } else {
                notes_.push_back("--specdec " + module.impl + ": no plugin backend, left to the model adapter");
            }
        }
    } else if (!requests.drafter_path.empty()) {
        notes_.push_back("--specdec off: the drafter file '" + requests.drafter_path + "' is not loaded");
    }

    if (!requests.router_plugin_spec.empty()) {
        PlannedModule module;
        module.kind = PluginKind::Router;
        module.flag = "--router-plugin";
        if (!parse_router_plugin_spec(requests.router_plugin_spec, module.impl, module.arg, error)) return false;
        if (!model_.is_moe()) return reject(error, "--router-plugin needs a MoE model; the base model has no experts");
        if (!registry_->contains(module.kind, module.impl))
            return reject(error, "--router-plugin: unknown plugin '" + module.impl + "' (available: " +
                                     joined(registry_->list(module.kind)) + ")");
        planned_.push_back(std::move(module));
    }

    if (!requests.looped_adapter_path.empty() &&
        !plan_file(PluginKind::LoopedAdapter, "--looped-adapter", requests.looped_adapter_path, DrafterKind::None, error))
        return false;
    return true;
}

bool PluginHost::instantiate(const int* device_ids, int device_count, void* backend_context, std::string* error) {
    if (!plugins_.empty()) return reject(error, "the plugins of this session are already loaded");

    bool control_built = false;
    for (const PlannedModule& module : planned_) {
        // Every --cvec file is one planned module, but all of them share the
        // bank and are served by a single plugin.
        if (module.kind == PluginKind::ControlVector) {
            if (control_built) continue;
            control_built = true;
        }
        PluginCreateInfo info;
        info.kind = module.kind;
        info.impl = module.impl;
        info.path = module.path;
        info.arg = module.arg;
        info.manifest = module.has_manifest ? &module.manifest : nullptr;
        info.model = &model_;
        info.control_bank = module.kind == PluginKind::ControlVector ? &control_bank_ : nullptr;
        info.drafter = module.kind == PluginKind::SpecDrafter ? drafter_ : DrafterKind::None;
        info.device_ids = device_ids;
        info.device_count = device_count;
        info.backend_context = backend_context;

        std::string reason;
        std::unique_ptr<IPlugin> plugin = registry_->create(info, &reason);
        if (plugin && !hooks_->attach(plugin.get(), &reason)) plugin.reset();
        if (!plugin) {
            unload();
            return reject(error, module.flag + ": " + reason);
        }
        plugins_.push_back(std::move(plugin));
    }
    return true;
}

bool PluginHost::load(const ModuleRequests& requests, const ModelGeometry& model, const int* device_ids,
                      int device_count, void* backend_context, std::string* error) {
    return plan(requests, model, error) && instantiate(device_ids, device_count, backend_context, error);
}

void PluginHost::unload() noexcept {
    hooks_->clear();
    plugins_.clear();
}

void PluginHost::reset(std::size_t keep_prefix) {
    for (const std::unique_ptr<IPlugin>& plugin : plugins_) plugin->on_reset(keep_prefix);
}

}  // namespace tundra::plugins
