// Zero-copy mmap safetensors loader for ArcFlux.
#include "safetensors_mmap.h"
#include "JSONParser.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>

namespace arcflux {

namespace {

DType parse_dtype(const std::string & s) {
    if (s == "BOOL") return DType::BOOL;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
    if (s == "I16") return DType::I16;
    if (s == "U16") return DType::U16;
    if (s == "F16") return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E5M2") return DType::F8_E5M2;
    if (s == "I32") return DType::I32;
    if (s == "U32") return DType::U32;
    if (s == "F32") return DType::F32;
    if (s == "I64") return DType::I64;
    if (s == "U64") return DType::U64;
    if (s == "F64") return DType::F64;
    throw std::runtime_error("safetensors: unsupported dtype '" + s + "'");
}

}  // namespace

const char * dtype_name(DType dt) {
    switch (dt) {
        case DType::BOOL: return "BOOL";
        case DType::U8: return "U8";
        case DType::I8: return "I8";
        case DType::I16: return "I16";
        case DType::U16: return "U16";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
        case DType::I32: return "I32";
        case DType::U32: return "U32";
        case DType::F32: return "F32";
        case DType::I64: return "I64";
        case DType::U64: return "U64";
        case DType::F64: return "F64";
    }
    return "?";
}

size_t dtype_bytes(DType dt) {
    switch (dt) {
        case DType::BOOL:
        case DType::U8:
        case DType::I8:
        case DType::F8_E4M3:
        case DType::F8_E5M2:
            return 1;
        case DType::I16:
        case DType::U16:
        case DType::F16:
        case DType::BF16:
            return 2;
        case DType::I32:
        case DType::U32:
        case DType::F32:
            return 4;
        case DType::I64:
        case DType::U64:
        case DType::F64:
            return 8;
    }
    return 0;
}

SafeTensorsFile::SafeTensorsFile(const std::string & path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("safetensors: cannot open '" + path + "'");
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("safetensors: invalid file size for '" + path + "'");
    }
    size_ = static_cast<uint64_t>(st.st_size);
    map_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("safetensors: mmap failed for '" + path + "'");
    }

    const auto * bytes = static_cast<const uint8_t *>(map_);
    uint64_t header_len = 0;
    std::memcpy(&header_len, bytes, sizeof(uint64_t));
    if (8 + header_len > size_) {
        throw std::runtime_error("safetensors: header length exceeds file size");
    }

    std::string header_json(reinterpret_cast<const char *>(bytes + 8), header_len);
    SimpleJSONParser parser(header_json.c_str());
    auto root = parser.parse();

    const uint64_t data_base = 8 + header_len;
    const uint64_t payload_size = size_ - data_base;

    tensors_.reserve(root.size());
    for (const auto & [name, entry] : root) {
        if (name == "__metadata__") continue;

        SafeTensorView v;
        v.name = name;
        v.dtype = parse_dtype(entry.dtype);
        v.shape.reserve(entry.shape.size());
        for (std::size_t dim : entry.shape) {
            v.shape.push_back(static_cast<int64_t>(dim));
        }

        const uint64_t begin = static_cast<uint64_t>(entry.data_offsets[0]);
        const uint64_t end = static_cast<uint64_t>(entry.data_offsets[1]);
        if (end < begin || end > payload_size) {
            throw std::runtime_error("safetensors: out-of-range offsets for '" + name + "'");
        }
        v.offset = begin;
        v.n_bytes = end - begin;
        v.data = bytes + data_base + begin;

        by_name_[v.name] = tensors_.size();
        tensors_.push_back(std::move(v));
    }
}

SafeTensorsFile::~SafeTensorsFile() {
    if (map_) ::munmap(map_, size_);
    if (fd_ >= 0) ::close(fd_);
}

const SafeTensorView * SafeTensorsFile::find(const std::string & name) const {
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const SafeTensorView & SafeTensorsFile::get(const std::string & name) const {
    const SafeTensorView * v = find(name);
    if (!v) throw std::runtime_error("safetensors: missing tensor '" + name + "'");
    return *v;
}

void SafeTensorsFile::release(const uint8_t * p, size_t n) const {
    if (!map_ || !p || n == 0) return;
    const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t a = (reinterpret_cast<uintptr_t>(p) + page - 1) & ~(page - 1);
    const uintptr_t b = (reinterpret_cast<uintptr_t>(p) + n) & ~(page - 1);
    if (b > a) {
        ::madvise(reinterpret_cast<void *>(a), b - a, MADV_DONTNEED);
    }
}

}  // namespace arcflux
