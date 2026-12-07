/*
 * @author: jaro
 * @name:   JSONParser
 * @file:   modules/safetensors.cpp/src/JSONParser.hpp
 * @date:   17 October 2026 08:38:27
 */

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef YANN_JSONPARSER_HPP
#define YANN_JSONPARSER_HPP

    struct RawTensorMeta
    {
        std::string dtype;
        std::vector<std::int64_t> shape;
        std::array<std::size_t, 2> data_offsets{0, 0};
    };


    class SimpleJSONParser
    {
    private:
        const char* json;
        std::size_t pos;

        inline void skipWhitespace()
        {
            while (
                json[pos] == ' ' ||
                json[pos] == '\n' ||
                json[pos] == '\r' ||
                json[pos] == '\t')
            {
                ++pos;
            }
        }

        inline std::string parseString()
        {
            if (json[pos] != '"')
                throw std::runtime_error("Expected JSON string");

            ++pos;

            std::string result;

            while (json[pos] != '"')
            {
                if (json[pos] == '\\')
                {
                    ++pos;

                    switch (json[pos])
                    {
                        case '"':
                            result += '"';
                            ++pos;
                            break;

                        case '\\':
                            result += '\\';
                            ++pos;
                            break;

                        case '/':
                            result += '/';
                            ++pos;
                            break;

                        case 'b':
                            result += '\b';
                            ++pos;
                            break;

                        case 'f':
                            result += '\f';
                            ++pos;
                            break;

                        case 'n':
                            result += '\n';
                            ++pos;
                            break;

                        case 'r':
                            result += '\r';
                            ++pos;
                            break;

                        case 't':
                            result += '\t';
                            ++pos;
                            break;

                        case 'u':
                            throw std::runtime_error(
                                "Unicode JSON escapes are not supported");

                        default:
                            throw std::runtime_error(
                                "Invalid JSON escape sequence");
                    }

                    continue;
                }

                result += json[pos++];
            }

            ++pos;
            return result;
        }

        inline std::vector<std::int64_t> parseArray()
        {
            if (json[pos] != '[')
                throw std::runtime_error("Expected JSON array");

            ++pos;

            std::vector<std::int64_t> result;

            skipWhitespace();

            if (json[pos] == ']')
            {
                ++pos;
                return result;
            }

            while (true)
            {
                skipWhitespace();

                bool negative = false;

                if (json[pos] == '-')
                {
                    negative = true;
                    ++pos;
                }

                if (!std::isdigit(
                        static_cast<unsigned char>(json[pos])))
                {
                    throw std::runtime_error(
                        "Expected integer in JSON array");
                }

                std::int64_t value = 0;

                while (std::isdigit(
                    static_cast<unsigned char>(json[pos])))
                {
                    value =
                        value * 10 +
                        (json[pos] - '0');

                    ++pos;
                }

                result.push_back(negative ? -value : value);

                skipWhitespace();

                if (json[pos] == ']')
                {
                    ++pos;
                    return result;
                }

                if (json[pos] != ',')
                    throw std::runtime_error(
                        "Expected ',' in JSON array");

                ++pos;
            }
        }

        inline std::array<std::size_t, 2> parseDataOffsets()
        {
            const auto values = parseArray();

            if (values.size() != 2)
                throw std::runtime_error(
                    "data_offsets must contain exactly two values");

            if (values[0] < 0 || values[1] < 0)
                throw std::runtime_error(
                    "data_offsets cannot contain negative values");

            return {
                static_cast<std::size_t>(values[0]),
                static_cast<std::size_t>(values[1])
            };
        }

        inline void skipValue()
        {
            skipWhitespace();

            if (json[pos] == '"')
            {
                parseString();
                return;
            }

            if (json[pos] != '{' && json[pos] != '[')
            {
                while (
                    json[pos] != ',' &&
                    json[pos] != '}' &&
                    json[pos] != '\0')
                {
                    ++pos;
                }

                return;
            }

            const char opening = json[pos];
            const char closing =
                opening == '{' ? '}' : ']';

            int depth = 0;
            bool inside_string = false;
            bool escaped = false;

            while (json[pos] != '\0')
            {
                const char c = json[pos++];

                if (inside_string)
                {
                    if (escaped)
                    {
                        escaped = false;
                    }
                    else if (c == '\\')
                    {
                        escaped = true;
                    }
                    else if (c == '"')
                    {
                        inside_string = false;
                    }

                    continue;
                }

                if (c == '"')
                {
                    inside_string = true;
                }
                else if (c == opening)
                {
                    ++depth;
                }
                else if (c == closing)
                {
                    --depth;

                    if (depth == 0)
                        return;
                }
            }

            throw std::runtime_error(
                "Unexpected end of JSON value");
        }

        inline RawTensorMeta parseTensorInfo()
        {
            if (json[pos] != '{')
                throw std::runtime_error(
                    "Expected tensor info object");

            ++pos;

            RawTensorMeta info{};

            while (true)
            {
                skipWhitespace();

                if (json[pos] == '}')
                {
                    ++pos;
                    return info;
                }

                const std::string key = parseString();

                skipWhitespace();

                if (json[pos] != ':')
                    throw std::runtime_error(
                        "Expected ':' after JSON key");

                ++pos;
                skipWhitespace();

                if (key == "dtype")
                {
                    info.dtype = parseString();
                }
                else if (key == "shape")
                {
                    info.shape = parseArray();
                }
                else if (key == "data_offsets")
                {
                    info.data_offsets = parseDataOffsets();
                }
                else
                {
                    skipValue();
                }

                skipWhitespace();

                if (json[pos] == ',')
                {
                    ++pos;
                    continue;
                }

                if (json[pos] == '}')
                {
                    ++pos;
                    return info;
                }

                throw std::runtime_error(
                    "Expected ',' or '}' in tensor info");
            }
        }

    public:
        explicit SimpleJSONParser(const char* json_str)
            : json(json_str), pos(0)
        {
        }

        inline std::unordered_map<std::string, RawTensorMeta> parse()
        {
            std::unordered_map<std::string, RawTensorMeta> result;

            skipWhitespace();

            if (json[pos] != '{')
                throw std::runtime_error(
                    "Expected JSON object");

            ++pos;

            while (true)
            {
                skipWhitespace();

                if (json[pos] == '}')
                    return result;

                const std::string key = parseString();

                skipWhitespace();

                if (json[pos] != ':')
                    throw std::runtime_error(
                        "Expected ':' after JSON key");

                ++pos;
                skipWhitespace();

                if (key == "__metadata__")
                {
                    skipValue();
                }
                else
                {
                    result.emplace(
                        key,
                        parseTensorInfo());
                }

                skipWhitespace();

                if (json[pos] == ',')
                {
                    ++pos;
                    continue;
                }

                if (json[pos] == '}')
                    return result;

                throw std::runtime_error(
                    "Expected ',' or '}' in JSON object");
            }
        }
    };

#endif //YANN_JSONPARSER_HPP
