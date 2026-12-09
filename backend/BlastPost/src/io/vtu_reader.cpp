#include "blastpost/io/vtu_reader.hpp"

#include <zlib.h>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace blastpost {

namespace {

ScalarType parse_scalar_type(const std::string& s) {
  if (s == "Float32") return ScalarType::Float32;
  if (s == "Float64") return ScalarType::Float64;
  if (s == "Int32") return ScalarType::Int32;
  if (s == "Int64") return ScalarType::Int64;
  if (s == "UInt8") return ScalarType::UInt8;
  if (s == "Int8") return ScalarType::Int8;
  if (s == "UInt16") return ScalarType::UInt16;
  if (s == "Int16") return ScalarType::Int16;
  if (s == "UInt32") return ScalarType::UInt32;
  if (s == "UInt64") return ScalarType::UInt64;
  throw std::runtime_error("Unsupported VTU DataArray type: " + s);
}

size_t scalar_byte_size(ScalarType t) {
  switch (t) {
    case ScalarType::UInt8:
    case ScalarType::Int8:
      return 1;
    case ScalarType::UInt16:
    case ScalarType::Int16:
      return 2;
    case ScalarType::Float32:
    case ScalarType::Int32:
    case ScalarType::UInt32:
      return 4;
    case ScalarType::Float64:
    case ScalarType::Int64:
    case ScalarType::UInt64:
      return 8;
  }
  return 4;
}

std::string get_xml_attr(const std::string& tag, const std::string& key) {
  // Match whitespace + key + optional spaces + '=' + quote
  size_t pos = 0;
  while (pos < tag.size()) {
    size_t found = tag.find(key, pos);
    if (found == std::string::npos) return "";
    bool valid_prefix = (found == 0 || std::isspace(static_cast<unsigned char>(tag[found - 1])));
    size_t after = found + key.size();
    while (after < tag.size() && std::isspace(static_cast<unsigned char>(tag[after]))) ++after;
    if (valid_prefix && after < tag.size() && tag[after] == '=') {
      ++after;
      while (after < tag.size() && std::isspace(static_cast<unsigned char>(tag[after]))) ++after;
      if (after < tag.size() && (tag[after] == '"' || tag[after] == '\'')) {
        char quote = tag[after++];
        size_t end_q = tag.find(quote, after);
        if (end_q != std::string::npos) {
          return tag.substr(after, end_q - after);
        }
      }
    }
    pos = found + key.size();
  }
  return "";
}

struct InternalArrayDesc {
  VtuArrayInfo info;
  size_t inline_start = 0;  // byte offset in XML header buffer if inline ascii/binary
  size_t inline_end = 0;
};

struct ParsedHeader {
  VtuMetadata meta;
  std::string xml_header;
  InternalArrayDesc points_desc;
  std::vector<InternalArrayDesc> point_data_descs;
  std::vector<InternalArrayDesc> cell_descs;
  std::vector<InternalArrayDesc> cell_data_descs;
};

ParsedHeader parse_vtu_header(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("Failed to open VTU file: " + path);
  }

  // Read up to <AppendedData ...>_ in chunks, or entire file if purely inline XML
  std::string header_buf;
  constexpr size_t CHUNK = 65536;
  std::vector<char> chunk(CHUNK);
  uint64_t appended_underscore_pos = 0;
  bool found_appended = false;

  while (ifs.read(chunk.data(), CHUNK) || ifs.gcount() > 0) {
    size_t got = static_cast<size_t>(ifs.gcount());
    size_t prev_len = header_buf.size();
    header_buf.append(chunk.data(), got);

    size_t search_from = (prev_len > 64) ? (prev_len - 64) : 0;
    size_t app_pos = header_buf.find("<AppendedData", search_from);
    if (app_pos != std::string::npos) {
      // Ensure we also read past '>' and '_'
      while (true) {
        size_t gt = header_buf.find('>', app_pos);
        if (gt != std::string::npos) {
          size_t us = header_buf.find('_', gt);
          if (us != std::string::npos) {
            appended_underscore_pos = static_cast<uint64_t>(us + 1);
            found_appended = true;
            header_buf.resize(us + 1);
            break;
          }
        }
        if (!ifs.read(chunk.data(), CHUNK) && ifs.gcount() == 0) {
          throw std::runtime_error("Malformed <AppendedData> section in VTU: " + path);
        }
        header_buf.append(chunk.data(), static_cast<size_t>(ifs.gcount()));
      }
      break;
    }
    if (ifs.eof()) break;
  }

  ParsedHeader result;
  VtuMetadata& meta = result.meta;
  meta.file_path = path;
  meta.appended_data_file_offset = appended_underscore_pos;

  // Parse <VTKFile ...>
  size_t vtk_pos = header_buf.find("<VTKFile");
  if (vtk_pos == std::string::npos) {
    throw std::runtime_error("Missing <VTKFile> root element in: " + path);
  }
  size_t vtk_end = header_buf.find('>', vtk_pos);
  std::string vtk_tag = header_buf.substr(vtk_pos, vtk_end - vtk_pos + 1);
  std::string vtk_type = get_xml_attr(vtk_tag, "type");
  if (!vtk_type.empty() && vtk_type != "UnstructuredGrid") {
    throw std::runtime_error("Expected VTK UnstructuredGrid, got: " + vtk_type);
  }
  std::string byte_order = get_xml_attr(vtk_tag, "byte_order");
  meta.little_endian = (byte_order.empty() || byte_order == "LittleEndian");
  meta.header_uint64 = (get_xml_attr(vtk_tag, "header_type") == "UInt64");
  std::string compressor = get_xml_attr(vtk_tag, "compressor");
  if (!compressor.empty()) {
    if (compressor == "vtkZLibDataCompressor") {
      meta.zlib_compressed = true;
    } else {
      throw std::runtime_error("Unsupported VTU compressor: " + compressor);
    }
  }

  if (found_appended) {
    size_t app_pos = header_buf.find("<AppendedData");
    size_t app_end = header_buf.find('>', app_pos);
    std::string app_tag = header_buf.substr(app_pos, app_end - app_pos + 1);
    meta.appended_encoding = get_xml_attr(app_tag, "encoding");
    if (meta.appended_encoding.empty()) meta.appended_encoding = "base64";
  }

  // Parse <Piece ...>
  size_t piece_pos = header_buf.find("<Piece");
  if (piece_pos == std::string::npos) {
    throw std::runtime_error("Missing <Piece> element in VTU: " + path);
  }
  size_t piece_end = header_buf.find('>', piece_pos);
  std::string piece_tag = header_buf.substr(piece_pos, piece_end - piece_pos + 1);
  std::string npts_str = get_xml_attr(piece_tag, "NumberOfPoints");
  std::string ncells_str = get_xml_attr(piece_tag, "NumberOfCells");
  meta.num_points = npts_str.empty() ? 0 : std::stoull(npts_str);
  meta.num_cells = ncells_str.empty() ? 0 : std::stoull(ncells_str);

  auto parse_section_arrays = [&](const std::string& open_tag,
                                  const std::string& close_tag) -> std::vector<InternalArrayDesc> {
    std::vector<InternalArrayDesc> out;
    size_t sec_start = header_buf.find(open_tag, piece_end);
    if (sec_start == std::string::npos) return out;
    size_t sec_open_end = header_buf.find('>', sec_start);
    if (sec_open_end == std::string::npos || header_buf[sec_open_end - 1] == '/') return out;
    size_t sec_close = header_buf.find(close_tag, sec_open_end);
    if (sec_close == std::string::npos) return out;

    size_t cur = sec_open_end + 1;
    while (cur < sec_close) {
      size_t da = header_buf.find("<DataArray", cur);
      if (da == std::string::npos || da >= sec_close) break;
      size_t da_gt = header_buf.find('>', da);
      if (da_gt == std::string::npos) break;
      std::string tag = header_buf.substr(da, da_gt - da + 1);

      InternalArrayDesc desc;
      desc.info.name = get_xml_attr(tag, "Name");
      desc.info.type = parse_scalar_type(get_xml_attr(tag, "type"));
      std::string ncomp = get_xml_attr(tag, "NumberOfComponents");
      desc.info.num_components = ncomp.empty() ? 1 : std::stoi(ncomp);
      desc.info.format = get_xml_attr(tag, "format");
      std::string off = get_xml_attr(tag, "offset");
      desc.info.offset = off.empty() ? 0 : std::stoull(off);

      bool self_closing = (da_gt > da && header_buf[da_gt - 1] == '/');
      if (self_closing) {
        cur = da_gt + 1;
      } else {
        size_t close_da = header_buf.find("</DataArray>", da_gt + 1);
        if (close_da == std::string::npos) {
          throw std::runtime_error("Unclosed <DataArray> in VTU: " + path);
        }
        desc.inline_start = da_gt + 1;
        desc.inline_end = close_da;
        cur = close_da + 12;
      }
      out.push_back(std::move(desc));
    }
    return out;
  };

  auto pts_arrays = parse_section_arrays("<Points", "</Points>");
  if (pts_arrays.empty() && meta.num_points > 0) {
    throw std::runtime_error("Missing <Points> DataArray in VTU: " + path);
  }
  if (!pts_arrays.empty()) {
    result.points_desc = pts_arrays[0];
    meta.points_array = result.points_desc.info;
  }

  result.point_data_descs = parse_section_arrays("<PointData", "</PointData>");
  for (const auto& d : result.point_data_descs) {
    meta.point_data_arrays.push_back(d.info);
  }
  result.cell_descs = parse_section_arrays("<Cells", "</Cells>");
  result.cell_data_descs = parse_section_arrays("<CellData", "</CellData>");

  if (!found_appended) {
    result.xml_header = std::move(header_buf);
  } else {
    // Only retain header if any array is inline
    bool any_inline = (!pts_arrays.empty() && pts_arrays[0].info.format != "appended");
    for (const auto& d : result.point_data_descs) {
      if (d.info.format != "appended") any_inline = true;
    }
    for (const auto& d : result.cell_descs) {
      if (d.info.format != "appended") any_inline = true;
    }
    for (const auto& d : result.cell_data_descs) {
      if (d.info.format != "appended") any_inline = true;
    }
    if (any_inline) result.xml_header = std::move(header_buf);
  }
  return result;
}

std::vector<uint8_t> base64_decode(const char* src, size_t len, size_t* consumed_chars = nullptr) {
  static constexpr int8_t T[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};

  std::vector<uint8_t> out;
  out.reserve((len * 3) / 4);
  uint32_t val = 0;
  int valb = -8;
  size_t i = 0;
  bool hit_pad = false;
  for (; i < len; ++i) {
    unsigned char c = static_cast<unsigned char>(src[i]);
    int8_t d = T[c];
    if (d == -1) continue;  // skip whitespace
    if (d == -2) {          // '=' padding ends a base64 stream chunk
      hit_pad = true;
      continue;
    }
    if (hit_pad) break;     // Start of next concatenated base64 block
    val = (val << 6) | static_cast<uint32_t>(d);
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  if (consumed_chars) *consumed_chars = i;
  return out;
}

void zlib_inflate_exact(const uint8_t* comp_data, size_t comp_size,
                        uint8_t* out_data, size_t out_size) {
  z_stream strm{};
  if (inflateInit(&strm) != Z_OK) {
    throw std::runtime_error("zlib inflateInit failed");
  }
  constexpr size_t MAX_CHUNK = 1ULL << 30;  // 1 GiB safe uInt chunking
  size_t in_pos = 0;
  size_t out_pos = 0;
  int ret = Z_OK;
  while (ret != Z_STREAM_END) {
    if (strm.avail_in == 0 && in_pos < comp_size) {
      size_t chunk = std::min(comp_size - in_pos, MAX_CHUNK);
      strm.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(comp_data + in_pos));
      strm.avail_in = static_cast<uInt>(chunk);
      in_pos += chunk;
    }
    if (strm.avail_out == 0 && out_pos < out_size) {
      size_t chunk = std::min(out_size - out_pos, MAX_CHUNK);
      strm.next_out = reinterpret_cast<Bytef*>(out_data + out_pos);
      strm.avail_out = static_cast<uInt>(chunk);
      out_pos += chunk;
    }
    ret = inflate(&strm, Z_NO_FLUSH);
    if (ret != Z_OK && ret != Z_STREAM_END) {
      inflateEnd(&strm);
      throw std::runtime_error("zlib inflate failed with code: " + std::to_string(ret));
    }
    if (strm.avail_in == 0 && in_pos >= comp_size && ret != Z_STREAM_END) {
      inflateEnd(&strm);
      throw std::runtime_error("Truncated zlib stream in VTU DataArray");
    }
  }
  inflateEnd(&strm);
}

uint64_t read_header_word(const uint8_t* ptr, bool header_uint64) {
  if (header_uint64) {
    uint64_t v = 0;
    std::memcpy(&v, ptr, 8);
    return v;
  } else {
    uint32_t v = 0;
    std::memcpy(&v, ptr, 4);
    return v;
  }
}

std::vector<uint8_t> decode_raw_appended_array(const std::string& path,
                                               const VtuMetadata& meta,
                                               uint64_t array_offset,
                                               size_t expected_bytes) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Failed to open VTU file: " + path);

  const size_t word_sz = meta.header_uint64 ? 8 : 4;
  uint64_t start_pos = meta.appended_data_file_offset + array_offset;
  ifs.seekg(static_cast<std::streamoff>(start_pos), std::ios::beg);

  std::vector<uint8_t> out(expected_bytes);
  if (expected_bytes == 0) return out;

  if (!meta.zlib_compressed) {
    uint8_t hdr_buf[8];
    ifs.read(reinterpret_cast<char*>(hdr_buf), static_cast<std::streamsize>(word_sz));
    uint64_t byte_len = read_header_word(hdr_buf, meta.header_uint64);
    size_t to_read = std::min<size_t>(expected_bytes, static_cast<size_t>(byte_len));
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(to_read));
    return out;
  }

  // Compressed: [num_blocks, block_size, last_block_size, csize_0 ... csize_{nb-1}]
  uint8_t hdr3[24];
  ifs.read(reinterpret_cast<char*>(hdr3), static_cast<std::streamsize>(3 * word_sz));
  uint64_t num_blocks = read_header_word(hdr3, meta.header_uint64);
  uint64_t block_size = read_header_word(hdr3 + word_sz, meta.header_uint64);
  uint64_t last_block_size = read_header_word(hdr3 + 2 * word_sz, meta.header_uint64);
  if (num_blocks == 0) return out;

  std::vector<uint8_t> csizes_raw(num_blocks * word_sz);
  ifs.read(reinterpret_cast<char*>(csizes_raw.data()),
           static_cast<std::streamsize>(csizes_raw.size()));

  std::vector<size_t> comp_offsets(num_blocks + 1, 0);
  std::vector<size_t> uncomp_offsets(num_blocks + 1, 0);
  for (uint64_t b = 0; b < num_blocks; ++b) {
    uint64_t csz = read_header_word(csizes_raw.data() + b * word_sz, meta.header_uint64);
    comp_offsets[b + 1] = comp_offsets[b] + static_cast<size_t>(csz);
    uint64_t usz = (b + 1 < num_blocks)
                       ? block_size
                       : (last_block_size > 0 ? last_block_size : block_size);
    size_t next_u = std::min(expected_bytes, uncomp_offsets[b] + static_cast<size_t>(usz));
    uncomp_offsets[b + 1] = next_u;
  }

  std::vector<uint8_t> comp_payload(comp_offsets[num_blocks]);
  ifs.read(reinterpret_cast<char*>(comp_payload.data()),
           static_cast<std::streamsize>(comp_payload.size()));
  if (static_cast<size_t>(ifs.gcount()) != comp_payload.size()) {
    throw std::runtime_error("Unexpected EOF reading compressed VTU DataArray in: " + path);
  }

  if (num_blocks == 1) {
    zlib_inflate_exact(comp_payload.data(), comp_offsets[1], out.data(), uncomp_offsets[1]);
  } else {
    std::string err_msg;
#pragma omp parallel for schedule(dynamic)
    for (int64_t b = 0; b < static_cast<int64_t>(num_blocks); ++b) {
      try {
        size_t c_len = comp_offsets[b + 1] - comp_offsets[b];
        size_t u_len = uncomp_offsets[b + 1] - uncomp_offsets[b];
        if (u_len > 0) {
          zlib_inflate_exact(comp_payload.data() + comp_offsets[b], c_len,
                             out.data() + uncomp_offsets[b], u_len);
        }
      } catch (const std::exception& e) {
#pragma omp critical
        if (err_msg.empty()) err_msg = e.what();
      }
    }
    if (!err_msg.empty()) throw std::runtime_error(err_msg);
  }
  return out;
}

std::vector<uint8_t> decode_base64_payload(const char* b64_ptr, size_t b64_len,
                                           const VtuMetadata& meta,
                                           size_t expected_bytes) {
  const size_t word_sz = meta.header_uint64 ? 8 : 4;
  std::vector<uint8_t> out(expected_bytes);
  if (expected_bytes == 0) return out;

  if (!meta.zlib_compressed) {
    size_t consumed = 0;
    auto block1 = base64_decode(b64_ptr, b64_len, &consumed);
    if (block1.size() >= word_sz + expected_bytes) {
      std::memcpy(out.data(), block1.data() + word_sz, expected_bytes);
    } else if (block1.size() == word_sz) {
      auto block2 = base64_decode(b64_ptr + consumed, b64_len - consumed);
      std::memcpy(out.data(), block2.data(), std::min(expected_bytes, block2.size()));
    } else {
      throw std::runtime_error("Malformed uncompressed base64 DataArray");
    }
    return out;
  }

  // Zlib + base64: header block is base64 encoded first, followed by compressed payload block
  size_t consumed = 0;
  auto hdr_bytes = base64_decode(b64_ptr, b64_len, &consumed);
  if (hdr_bytes.size() < 3 * word_sz) {
    throw std::runtime_error("Malformed compressed base64 header in VTU");
  }
  uint64_t num_blocks = read_header_word(hdr_bytes.data(), meta.header_uint64);
  uint64_t block_size = read_header_word(hdr_bytes.data() + word_sz, meta.header_uint64);
  uint64_t last_block_size = read_header_word(hdr_bytes.data() + 2 * word_sz, meta.header_uint64);
  if (num_blocks == 0) return out;

  const uint8_t* comp_ptr = nullptr;
  size_t comp_avail = 0;
  std::vector<uint8_t> block2;
  size_t hdr_total = (3 + num_blocks) * word_sz;
  if (hdr_bytes.size() > hdr_total) {
    comp_ptr = hdr_bytes.data() + hdr_total;
    comp_avail = hdr_bytes.size() - hdr_total;
  } else {
    block2 = base64_decode(b64_ptr + consumed, b64_len - consumed);
    comp_ptr = block2.data();
    comp_avail = block2.size();
  }

  size_t c_off = 0, u_off = 0;
  for (uint64_t b = 0; b < num_blocks; ++b) {
    uint64_t csz = read_header_word(hdr_bytes.data() + (3 + b) * word_sz, meta.header_uint64);
    uint64_t usz = (b + 1 < num_blocks)
                       ? block_size
                       : (last_block_size > 0 ? last_block_size : block_size);
    size_t u_len = std::min(expected_bytes - u_off, static_cast<size_t>(usz));
    if (c_off + csz > comp_avail) {
      throw std::runtime_error("Compressed base64 payload overrun in VTU");
    }
    zlib_inflate_exact(comp_ptr + c_off, static_cast<size_t>(csz), out.data() + u_off, u_len);
    c_off += static_cast<size_t>(csz);
    u_off += u_len;
  }
  return out;
}

std::vector<float> convert_bytes_to_float(const std::vector<uint8_t>& raw,
                                          ScalarType type,
                                          size_t total_values) {
  std::vector<float> dst(total_values);
  if (type == ScalarType::Float32) {
    std::memcpy(dst.data(), raw.data(), total_values * sizeof(float));
    return dst;
  }

  switch (type) {
    case ScalarType::Float64: {
      const auto* s = reinterpret_cast<const double*>(raw.data());
#pragma omp parallel for
      for (int64_t i = 0; i < static_cast<int64_t>(total_values); ++i) dst[i] = static_cast<float>(s[i]);
      break;
    }
    case ScalarType::UInt8: {
      const auto* s = raw.data();
#pragma omp parallel for
      for (int64_t i = 0; i < static_cast<int64_t>(total_values); ++i) dst[i] = static_cast<float>(s[i]);
      break;
    }
    case ScalarType::Int8: {
      const auto* s = reinterpret_cast<const int8_t*>(raw.data());
#pragma omp parallel for
      for (int64_t i = 0; i < static_cast<int64_t>(total_values); ++i) dst[i] = static_cast<float>(s[i]);
      break;
    }
    case ScalarType::UInt16: {
      const auto* s = reinterpret_cast<const uint16_t*>(raw.data());
#pragma omp parallel for
      for (int64_t i = 0; i < static_cast<int64_t>(total_values); ++i) dst[i] = static_cast<float>(s[i]);
      break;
    }
    case ScalarType::Int16: {
      const auto* s = reinterpret_cast<const int16_t*>(raw.data());
#pragma omp parallel for
      for (int64_t i = 0; i < static_cast<int64_t>(total_values); ++i) dst[i] = static_cast<float>(s[i]);
      break;
    }
    case ScalarType::Int32: {
      const auto* s = reinterpret_cast<const int32_t*>(raw.data());
#pragma omp parallel for
      for (int64_t i = 0; i < static_cast<int64_t>(total_values); ++i) dst[i] = static_cast<float>(s[i]);
      break;
    }
    case ScalarType::UInt32: {
      const auto* s = reinterpret_cast<const uint32_t*>(raw.data());
#pragma omp parallel for
      for (int64_t i = 0; i < static_cast<int64_t>(total_values); ++i) dst[i] = static_cast<float>(s[i]);
      break;
    }
    case ScalarType::Int64: {
      const auto* s = reinterpret_cast<const int64_t*>(raw.data());
#pragma omp parallel for
      for (int64_t i = 0; i < static_cast<int64_t>(total_values); ++i) dst[i] = static_cast<float>(s[i]);
      break;
    }
    case ScalarType::UInt64: {
      const auto* s = reinterpret_cast<const uint64_t*>(raw.data());
#pragma omp parallel for
      for (int64_t i = 0; i < static_cast<int64_t>(total_values); ++i) dst[i] = static_cast<float>(s[i]);
      break;
    }
    case ScalarType::Float32:
      break;
  }
  return dst;
}

std::vector<float> load_array_as_float(const ParsedHeader& ph,
                                       const InternalArrayDesc& desc,
                                       size_t num_tuples,
                                       const std::string& appended_b64_cache) {
  size_t total_vals = num_tuples * static_cast<size_t>(desc.info.num_components);
  if (total_vals == 0) return {};

  if (desc.info.format == "ascii") {
    std::vector<float> vals;
    vals.reserve(total_vals);
    const char* cur = ph.xml_header.data() + desc.inline_start;
    const char* end = ph.xml_header.data() + desc.inline_end;
    while (cur < end && vals.size() < total_vals) {
      while (cur < end && std::isspace(static_cast<unsigned char>(*cur))) ++cur;
      if (cur >= end) break;
      char* next = nullptr;
      float v = std::strtof(cur, &next);
      if (next == cur) break;
      vals.push_back(v);
      cur = next;
    }
    if (vals.size() != total_vals) {
      throw std::runtime_error("ASCII DataArray count mismatch for: " + desc.info.name);
    }
    return vals;
  }

  size_t expected_bytes = total_vals * scalar_byte_size(desc.info.type);
  std::vector<uint8_t> raw;
  if (desc.info.format == "binary") {
    raw = decode_base64_payload(ph.xml_header.data() + desc.inline_start,
                                desc.inline_end - desc.inline_start,
                                ph.meta, expected_bytes);
  } else if (desc.info.format == "appended") {
    if (ph.meta.appended_encoding == "raw") {
      raw = decode_raw_appended_array(ph.meta.file_path, ph.meta, desc.info.offset, expected_bytes);
    } else {
      if (desc.info.offset >= appended_b64_cache.size()) {
        throw std::runtime_error("Base64 appended offset out of range for: " + desc.info.name);
      }
      raw = decode_base64_payload(appended_b64_cache.data() + desc.info.offset,
                                  appended_b64_cache.size() - desc.info.offset,
                                  ph.meta, expected_bytes);
    }
  } else {
    throw std::runtime_error("Unsupported DataArray format '" + desc.info.format + "'");
  }
  return convert_bytes_to_float(raw, desc.info.type, total_vals);
}

}  // namespace

std::string scalar_type_name(ScalarType t) {
  switch (t) {
    case ScalarType::Float32: return "Float32";
    case ScalarType::Float64: return "Float64";
    case ScalarType::Int32: return "Int32";
    case ScalarType::Int64: return "Int64";
    case ScalarType::UInt8: return "UInt8";
    case ScalarType::Int8: return "Int8";
    case ScalarType::UInt16: return "UInt16";
    case ScalarType::Int16: return "Int16";
    case ScalarType::UInt32: return "UInt32";
    case ScalarType::UInt64: return "UInt64";
  }
  return "Unknown";
}

VtuMetadata inspect_vtu(const std::string& path) {
  return parse_vtu_header(path).meta;
}

PointCloud read_vtu_points(const std::string& path,
                           const std::vector<std::string>& requested_fields,
                           bool /*verbose*/) {
  ParsedHeader ph = parse_vtu_header(path);
  PointCloud cloud;
  if (ph.meta.num_points == 0) return cloud;

  bool load_all = false;
  std::unordered_set<std::string> wanted;
  for (const auto& f : requested_fields) {
    if (f == "all" || f == "*") load_all = true;
    else if (f != "none" && !f.empty()) wanted.insert(f);
  }

  std::vector<const InternalArrayDesc*> selected_descs;
  for (const auto& d : ph.point_data_descs) {
    if (load_all || wanted.count(d.info.name) > 0) {
      selected_descs.push_back(&d);
    }
  }

  // Only read entire appended text if encoding is base64 (rare; Blast Demon uses raw)
  std::string appended_b64_cache;
  if (ph.meta.appended_encoding != "raw" && ph.meta.appended_data_file_offset > 0) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    auto end_pos = static_cast<uint64_t>(ifs.tellg());
    if (end_pos > ph.meta.appended_data_file_offset) {
      size_t rem = static_cast<size_t>(end_pos - ph.meta.appended_data_file_offset);
      appended_b64_cache.resize(rem);
      ifs.seekg(static_cast<std::streamoff>(ph.meta.appended_data_file_offset), std::ios::beg);
      ifs.read(appended_b64_cache.data(), static_cast<std::streamsize>(rem));
      size_t close_tag = appended_b64_cache.rfind("</AppendedData>");
      if (close_tag != std::string::npos) appended_b64_cache.resize(close_tag);
    }
  }

  // Decode Points + selected PointData arrays in parallel across independent arrays!
  const int total_tasks = 1 + static_cast<int>(selected_descs.size());
  cloud.fields.resize(selected_descs.size());
  std::string err_msg;

#pragma omp parallel for schedule(dynamic)
  for (int t = 0; t < total_tasks; ++t) {
    try {
      if (t == 0) {
        if (ph.points_desc.info.format == "appended" &&
            ph.meta.appended_encoding == "raw" &&
            ph.points_desc.info.type == ScalarType::Float32 &&
            ph.points_desc.info.num_components == 3) {
          // Zero-extra-copy fast path directly into cloud.points!
          auto raw = decode_raw_appended_array(
              ph.meta.file_path, ph.meta, ph.points_desc.info.offset,
              ph.meta.num_points * 3 * sizeof(float));
          static_assert(sizeof(Vec3f) == 3 * sizeof(float) && std::is_trivially_copyable_v<Vec3f>);
          cloud.points.resize(ph.meta.num_points);
          std::memcpy(static_cast<void*>(cloud.points.data()), raw.data(), raw.size());
        } else {
          auto pts_f = load_array_as_float(ph, ph.points_desc, ph.meta.num_points, appended_b64_cache);
          cloud.points.resize(ph.meta.num_points);
          std::memcpy(static_cast<void*>(cloud.points.data()), pts_f.data(), ph.meta.num_points * sizeof(Vec3f));
        }
      } else {
        const auto* desc = selected_descs[t - 1];
        FieldArray fa;
        fa.name = desc->info.name;
        fa.num_components = desc->info.num_components;
        fa.original_type = desc->info.type;
        fa.values = load_array_as_float(ph, *desc, ph.meta.num_points, appended_b64_cache);
        cloud.fields[t - 1] = std::move(fa);
      }
    } catch (const std::exception& e) {
#pragma omp critical
      if (err_msg.empty()) err_msg = e.what();
    }
  }

  if (!err_msg.empty()) {
    throw std::runtime_error(err_msg);
  }
  return cloud;
}

VtuUnstructuredGrid read_vtu_unstructured_grid(const std::string& path, bool /*verbose*/) {
  ParsedHeader ph = parse_vtu_header(path);
  VtuUnstructuredGrid grid;
  if (ph.meta.num_points == 0) return grid;

  std::string appended_b64_cache;
  if (ph.meta.appended_encoding != "raw" && ph.meta.appended_data_file_offset > 0) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    auto end_pos = static_cast<uint64_t>(ifs.tellg());
    if (end_pos > ph.meta.appended_data_file_offset) {
      size_t rem = static_cast<size_t>(end_pos - ph.meta.appended_data_file_offset);
      appended_b64_cache.resize(rem);
      ifs.seekg(static_cast<std::streamoff>(ph.meta.appended_data_file_offset), std::ios::beg);
      ifs.read(appended_b64_cache.data(), static_cast<std::streamsize>(rem));
      size_t close_tag = appended_b64_cache.rfind("</AppendedData>");
      if (close_tag != std::string::npos) appended_b64_cache.resize(close_tag);
    }
  }

  // 1. Points
  {
    auto pts_f = load_array_as_float(ph, ph.points_desc, ph.meta.num_points, appended_b64_cache);
    grid.points.resize(ph.meta.num_points);
    std::memcpy(static_cast<void*>(grid.points.data()), pts_f.data(), ph.meta.num_points * sizeof(Vec3f));
  }

  // 2. Cells (offsets, types, connectivity)
  const InternalArrayDesc* conn_desc = nullptr;
  const InternalArrayDesc* off_desc = nullptr;
  const InternalArrayDesc* type_desc = nullptr;
  for (const auto& d : ph.cell_descs) {
    if (d.info.name == "connectivity") conn_desc = &d;
    else if (d.info.name == "offsets") off_desc = &d;
    else if (d.info.name == "types") type_desc = &d;
  }

  if (ph.meta.num_cells > 0 && off_desc && type_desc && conn_desc) {
    auto off_f = load_array_as_float(ph, *off_desc, ph.meta.num_cells, appended_b64_cache);
    grid.offsets.resize(ph.meta.num_cells);
    for (size_t i = 0; i < ph.meta.num_cells; ++i) {
      grid.offsets[i] = static_cast<int32_t>(std::llround(off_f[i]));
    }
    auto type_f = load_array_as_float(ph, *type_desc, ph.meta.num_cells, appended_b64_cache);
    grid.types.resize(ph.meta.num_cells);
    for (size_t i = 0; i < ph.meta.num_cells; ++i) {
      grid.types[i] = static_cast<uint8_t>(std::llround(type_f[i]));
    }
    size_t conn_count = grid.offsets.empty() ? 0 : static_cast<size_t>(std::max(0, grid.offsets.back()));
    if (conn_count > 0) {
      auto conn_f = load_array_as_float(ph, *conn_desc, conn_count, appended_b64_cache);
      grid.connectivity.resize(conn_count);
      for (size_t i = 0; i < conn_count; ++i) {
        grid.connectivity[i] = static_cast<int32_t>(std::llround(conn_f[i]));
      }
    }
  }

  // 3. PointData
  grid.point_fields.resize(ph.point_data_descs.size());
  for (size_t i = 0; i < ph.point_data_descs.size(); ++i) {
    const auto& d = ph.point_data_descs[i];
    FieldArray fa;
    fa.name = d.info.name;
    fa.num_components = d.info.num_components;
    fa.original_type = d.info.type;
    fa.values = load_array_as_float(ph, d, ph.meta.num_points, appended_b64_cache);
    grid.point_fields[i] = std::move(fa);
  }

  // 4. CellData
  if (ph.meta.num_cells > 0) {
    grid.cell_fields.resize(ph.cell_data_descs.size());
    for (size_t i = 0; i < ph.cell_data_descs.size(); ++i) {
      const auto& d = ph.cell_data_descs[i];
      FieldArray fa;
      fa.name = d.info.name;
      fa.num_components = d.info.num_components;
      fa.original_type = d.info.type;
      fa.values = load_array_as_float(ph, d, ph.meta.num_cells, appended_b64_cache);
      grid.cell_fields[i] = std::move(fa);
    }
  }

  return grid;
}

}  // namespace blastpost
