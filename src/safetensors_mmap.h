// Zero-copy mmap safetensors loader for ArcFlux.
// Uses JSONParser.hpp adapted from safetensors.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace arcflux {

enum class DType : uint8_t {
    BOOL,
    U8,
    I8,
    I16,
    U16,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
};

const char * dtype_name(DType dt);
size_t dtype_bytes(DType dt);

struct SafeTensorView {
    std::string name;
    DType dtype = DType::F32;
    std::vector<int64_t> shape;
    uint64_t offset = 0;      // byte offset from start of tensor payload
    uint64_t n_bytes = 0;
    const uint8_t * data = nullptr;  // pointer into mmap

    int64_t n_elements() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

class SafeTensorsFile {
public:
    explicit SafeTensorsFile(const std::string & path);
    ~SafeTensorsFile();
    SafeTensorsFile(const SafeTensorsFile &) = delete;
    SafeTensorsFile & operator=(const SafeTensorsFile &) = delete;

    const std::vector<SafeTensorView> & tensors() const { return tensors_; }
    const SafeTensorView * find(const std::string & name) const;
    const SafeTensorView & get(const std::string & name) const;  // throws if missing
    uint64_t file_size() const { return size_; }

    // Advise the kernel to drop copied pages from page cache (prevents RAM bloat).
    void release(const uint8_t * p, size_t n) const;

private:
    void * map_ = nullptr;
    int fd_ = -1;
    uint64_t size_ = 0;
    std::vector<SafeTensorView> tensors_;
    std::unordered_map<std::string, size_t> by_name_;
};

}  // namespace arcflux
