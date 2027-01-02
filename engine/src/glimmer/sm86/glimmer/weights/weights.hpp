#pragma once
#include "layout.hpp"
#include "strata/quant/frost.hpp"
#include <map>
#include <memory>
#include <optional>
#include <vector>
#include <filesystem>
#include <string>
namespace strata { class GgufFile; }
namespace glimmer {
// Glimmer dense FROST requires explicit codebook3 and codebook4 GGUF arrays
// (do not silently fall back to FREE defaults on ZERO-quantized dense weights).
bool has_explicit_dense_frost_codebooks(const strata::GgufFile& file) noexcept;
void require_dense_frost_codebooks(const strata::GgufFile& file, const std::string& tensor_name);
struct Tensor {
    const uint8_t* data;
    size_t bytes;
    std::vector<size_t> shape;
    std::string dtype;
};
struct Matrix {
    int n,k;
    const uint8_t* codes;
    const uint8_t* scale;
    const uint8_t* offset;
    int ggml=0; // 0 is reserved for the original packed layout, never an F32 matrix
    int bytes256=0;
    bool interleaved=false;
};
class Weights {
    std::vector<std::shared_ptr<const uint8_t>> maps;
    std::map<std::string,Tensor> tensors;
    std::map<std::string,Matrix> linear;
    std::optional<tundra::frost::Books> frost_books_;
    std::string frost_profile_;
    std::string frost_method_;
    bool has_frost_ffn_=false;
    void load_gguf(const std::filesystem::path&,bool);
public:
    Weights()=default; // target-only plans have no assistant
    // All returned views borrow this mapping. Vision is checked but not exposed.
    explicit Weights(const std::filesystem::path& root,bool assistant);
    const auto& matrices()const{return linear;}
    const auto& views()const{return tensors;}
    const Tensor& at(const std::string& name)const{return tensors.at(name);}
    bool has_frost()const noexcept{return has_frost_ffn_;}
    const tundra::frost::Books* frost_books()const noexcept{return frost_books_?&*frost_books_:nullptr;}
    const std::string& frost_profile()const noexcept{return frost_profile_;}
    const std::string& frost_method()const noexcept{return frost_method_;}
};
struct Slice {int row,n,col,k;};
struct AlignedFree {void operator()(void*)const noexcept;};
struct Packed {
    Layout layout;
    std::unique_ptr<uint8_t,AlignedFree> codes;
    std::unique_ptr<Params,AlignedFree> params;
};
struct Raw {std::vector<uint8_t> codes,scale,offset;};
Packed pack(Matrix m, Slice s);
Raw inverse(const Packed& p);
}
