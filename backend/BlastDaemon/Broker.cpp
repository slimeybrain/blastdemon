#include <iostream>
#include <string>
#include <vector>
#include <sstream>
#include <iomanip>
#include <cstdint>
#include <cstring>
#include <thread>
#include <map>
#include <memory>
#include <algorithm>
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
#include "ProcessManager.hpp"
#include "PrimitiveGeometry.hpp"
#include "PrimitiveGeometryParser.hpp"

#ifdef _WIN32
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #pragma comment(lib, "ws2_32.lib")
    typedef int socklen_t;
    #define SOCKET_TYPE SOCKET
    #define CLOSE_SOCKET closesocket
    #define INVALID_SOCKET_HANDLE INVALID_SOCKET
#else
    #include <sys/socket.h>
    #include <netinet/in.h>
    #include <unistd.h>
    #include <arpa/inet.h>
    #include <fcntl.h>
    typedef int SOCKET_TYPE;
    #define CLOSE_SOCKET close
    #define INVALID_SOCKET_HANDLE -1
#endif

// --- SHA-1 Implementation ---
namespace sha1 {
    typedef struct {
        uint32_t state[5];
        uint32_t count[2];
        unsigned char buffer[64];
    } SHA1_CTX;

    void SHA1Transform(uint32_t state[5], const unsigned char buffer[64]) {
        uint32_t a, b, c, d, e;
        typedef union {
            unsigned char c[64];
            uint32_t l[16];
        } CHAR64LONG16;
        CHAR64LONG16 block[1];
        memcpy(block, buffer, 64);

        for (int i = 0; i < 16; i++) {
            uint32_t val = block[0].l[i];
            block[0].l[i] = ((val & 0xFF000000) >> 24) |
                            ((val & 0x00FF0000) >> 8) |
                            ((val & 0x0000FF00) << 8) |
                            ((val & 0x000000FF) << 24);
        }

        a = state[0]; b = state[1]; c = state[2]; d = state[3]; e = state[4];
        auto rol = [](uint32_t value, uint32_t bits) { return (value << bits) | (value >> (32 - bits)); };

        uint32_t w[80];
        for (int i = 0; i < 16; i++) w[i] = block[0].l[i];
        for (int i = 16; i < 80; i++) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);

        for (int i = 0; i < 20; i++) {
            uint32_t temp = rol(a, 5) + ((b & c) | (~b & d)) + e + w[i] + 0x5A827999;
            e = d; d = c; c = rol(b, 30); b = a; a = temp;
        }
        for (int i = 20; i < 40; i++) {
            uint32_t temp = rol(a, 5) + (b ^ c ^ d) + e + w[i] + 0x6ED9EBA1;
            e = d; d = c; c = rol(b, 30); b = a; a = temp;
        }
        for (int i = 40; i < 60; i++) {
            uint32_t temp = rol(a, 5) + ((b & c) | (b & d) | (c & d)) + e + w[i] + 0x8F1BBCDC;
            e = d; d = c; c = rol(b, 30); b = a; a = temp;
        }
        for (int i = 60; i < 80; i++) {
            uint32_t temp = rol(a, 5) + (b ^ c ^ d) + e + w[i] + 0xCA62C1D6;
            e = d; d = c; c = rol(b, 30); b = a; a = temp;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d; state[4] += e;
    }

    void SHA1Init(SHA1_CTX* context) {
        context->state[0] = 0x67452301;
        context->state[1] = 0xEFCDAB89;
        context->state[2] = 0x98BADCFE;
        context->state[3] = 0x10325476;
        context->state[4] = 0xC3D2E1F0;
        context->count[0] = context->count[1] = 0;
    }

    void SHA1Update(SHA1_CTX* context, const unsigned char* data, uint32_t len) {
        uint32_t i, j;
        j = (context->count[0] >> 3) & 63;
        if ((context->count[0] += len << 3) < (len << 3)) context->count[1]++;
        context->count[1] += (len >> 29);
        if ((j + len) > 63) {
            memcpy(&context->buffer[j], data, (i = 64 - j));
            SHA1Transform(context->state, context->buffer);
            for (; i + 63 < len; i += 64) SHA1Transform(context->state, &data[i]);
            j = 0;
        } else i = 0;
        memcpy(&context->buffer[j], &data[i], len - i);
    }

    void SHA1Final(unsigned char digest[20], SHA1_CTX* context) {
        unsigned char finalcount[8];
        for (int i = 0; i < 8; i++) finalcount[i] = (unsigned char)((context->count[(i >= 4 ? 0 : 1)] >> ((3 - (i & 3)) * 8)) & 255);
        unsigned char c = 0x80;
        SHA1Update(context, &c, 1);
        while ((context->count[0] & 504) != 448) {
            c = 0x00;
            SHA1Update(context, &c, 1);
        }
        SHA1Update(context, finalcount, 8);
        for (int i = 0; i < 20; i++) digest[i] = (unsigned char)((context->state[i >> 2] >> ((3 - (i & 3)) * 8)) & 255);
    }

    std::vector<uint8_t> compute(const std::string& input) {
        SHA1_CTX ctx;
        SHA1Init(&ctx);
        SHA1Update(&ctx, (const unsigned char*)input.c_str(), (uint32_t)input.length());
        unsigned char digest[20];
        SHA1Final(digest, &ctx);
        return std::vector<uint8_t>(digest, digest + 20);
    }
}

// --- Base64 Implementation ---
std::string base64_encode(const std::vector<uint8_t>& input) {
    static const char* chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    int i = 0;
    uint8_t array3[3], array4[4];
    for (uint8_t byte : input) {
        array3[i++] = byte;
        if (i == 3) {
            array4[0] = (array3[0] & 0xfc) >> 2;
            array4[1] = ((array3[0] & 0x03) << 4) + ((array3[1] & 0xf0) >> 4);
            array4[2] = ((array3[1] & 0x0f) << 2) + ((array3[2] & 0xc0) >> 6);
            array4[3] = array3[2] & 0x3f;
            for (i = 0; i < 4; i++) output += chars[array4[i]];
            i = 0;
        }
    }
    if (i) {
        for (int j = i; j < 3; j++) array3[j] = '\0';
        array4[0] = (array3[0] & 0xfc) >> 2;
        array4[1] = ((array3[0] & 0x03) << 4) + ((array3[1] & 0xf0) >> 4);
        array4[2] = ((array3[1] & 0x0f) << 2) + ((array3[2] & 0xc0) >> 6);
        for (int j = 0; j < i + 1; j++) output += chars[array4[j]];
        while (i++ < 3) output += '=';
    }
    return output;
}

std::vector<uint8_t> base64_decode(const std::string& input) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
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
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((input.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : input) {
        if (c == '=') break;
        int8_t d = T[c];
        if (d == -1) continue;
        val = (val << 6) + static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

#include <mutex>

// --- Client Connection Context for thread safety ---
struct ClientConnection {
    SOCKET_TYPE fd = INVALID_SOCKET_HANDLE;
    std::mutex send_mutex;
};

static std::mutex g_processes_mutex;
static std::map<std::string, std::shared_ptr<Process>> g_active_processes;
static std::map<std::string, std::shared_ptr<std::atomic<bool>>> g_expected_terminations;

static std::mutex g_client_mutex;
static std::shared_ptr<ClientConnection> g_active_client;
static std::atomic<bool> g_telemetry_paused{false};

static std::shared_ptr<ClientConnection> get_active_client() {
    std::lock_guard<std::mutex> lock(g_client_mutex);
    return g_active_client;
}

static std::mutex g_log_mutex;
static void broker_log(const std::string& level, const std::string& modelId, const std::string& msg) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    struct tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &now_c);
#else
    localtime_r(&now_c, &tm_buf);
#endif
    char ts[32];
    std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tm_buf);
    std::string tag = modelId.empty() ? "-" : modelId;
    std::string line = "[" + std::string(ts) + "] [" + level + "] [" + tag + "] " + msg;
    std::cout << line << std::endl;
    std::ofstream log_file("broker_events.log", std::ios::app);
    if (log_file.is_open()) {
        log_file << line << "\n";
    }
}

// --- WebSocket Handshake ---
std::string get_websocket_accept(const std::string& key) {
    const std::string magic = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    return base64_encode(sha1::compute(key + magic));
}

void send_websocket_frame(std::shared_ptr<ClientConnection> client, const void* data, size_t len, uint8_t opcode = 0x01) {
    if (!client) return;
    std::lock_guard<std::mutex> lock(client->send_mutex);
    if (client->fd == INVALID_SOCKET_HANDLE) return;

    uint8_t header[10];
    size_t header_len = 0;
    header[header_len++] = static_cast<uint8_t>(0x80 | (opcode & 0x0F)); // FIN + opcode

    if (len <= 125) {
        header[header_len++] = static_cast<uint8_t>(len);
    } else if (len <= 65535) {
        header[header_len++] = 126;
        header[header_len++] = static_cast<uint8_t>((len >> 8) & 0xFF);
        header[header_len++] = static_cast<uint8_t>(len & 0xFF);
    } else {
        header[header_len++] = 127;
        for (int i = 7; i >= 0; --i) {
            header[header_len++] = static_cast<uint8_t>((len >> (8 * i)) & 0xFF);
        }
    }

    auto send_all = [&](const uint8_t* buf, size_t buf_len) -> bool {
        size_t total_sent = 0;
        while (total_sent < buf_len) {
#ifdef _WIN32
            int n = send(client->fd, reinterpret_cast<const char*>(buf + total_sent), static_cast<int>(buf_len - total_sent), 0);
#else
            ssize_t n = send(client->fd, reinterpret_cast<const char*>(buf + total_sent), buf_len - total_sent, MSG_NOSIGNAL);
#endif
            if (n <= 0) {
                return false; // Socket error or closed
            }
            total_sent += static_cast<size_t>(n);
        }
        return true;
    };

    if (!send_all(header, header_len)) return;
    if (len > 0 && data != nullptr) {
        send_all(reinterpret_cast<const uint8_t*>(data), len);
    }
}

void send_websocket_text(std::shared_ptr<ClientConnection> client, const std::string& message) {
    send_websocket_frame(client, message.data(), message.length(), 0x01);
}

void send_websocket_binary(std::shared_ptr<ClientConnection> client, const void* data, size_t len) {
    send_websocket_frame(client, data, len, 0x02);
}

// --- Native Structures ---
struct Node {
    std::string id;
    std::string type;
    std::map<std::string, std::string> parameters;
};

struct Edge {
    std::string fromNode;
    std::string fromPort;
    std::string toNode;
    std::string toPort;
};

struct SimulationState {
    std::vector<Node> nodes;
    std::vector<Edge> edges;
};

// --- Better Robust Socket Read ---
bool read_exactly(SOCKET_TYPE fd, void* buffer, size_t len) {
    size_t total = 0;
    char* p = (char*)buffer;
    while (total < len) {
        int n = recv(fd, p + total, (int)(len - total), 0);
        if (n <= 0) return false;
        total += n;
    }
    return true;
}

// --- Lightweight JSON Parser ---
std::string get_json_value(const std::string& json, const std::string& key) {
    size_t pos = json.find("\"" + key + "\"");
    if (pos == std::string::npos) return "";
    pos = json.find(":", pos);
    if (pos == std::string::npos) return "";
    pos = json.find_first_not_of(" \t\n\r", pos + 1);
    if (pos == std::string::npos) return "";
    if (json[pos] == '"') {
        size_t end = json.find("\"", pos + 1);
        if (end == std::string::npos) return "";
        return json.substr(pos + 1, end - pos - 1);
    } else {
        size_t end = json.find_first_of(",}] \t\n\r", pos);
        return json.substr(pos, (end == std::string::npos) ? std::string::npos : end - pos);
    }
}

void process_json(const std::string& json_str, std::shared_ptr<ClientConnection> client, 
                  std::map<std::string, std::shared_ptr<Process>>& active_processes,
                  std::map<std::string, std::shared_ptr<std::atomic<bool>>>& expected_terminations) {
    nlohmann::json payload;
    try {
        payload = nlohmann::json::parse(json_str);
    } catch (const std::exception& e) {
        std::cerr << "[JSON PARSE ERROR] " << e.what() << std::endl;
        return;
    }

    std::string command = payload.value("command", "");
    std::string modelId = payload.value("modelId", "default");

    if (command == "BROWSER_LOG") {
        std::string message = payload.value("message", "");
        std::cout << "[BROWSER] " << message << std::endl;
        return;
    }

    if (command == "SET_TELEMETRY_PAUSED") {
        bool paused = payload.value("paused", false);
        g_telemetry_paused.store(paused);
        return;
    }

    if (command == "SAVE_MODEL_FILE" || command == "WRITE_HOST_FILE") {
        std::string filePath = payload.value("filePath", "");
        std::string fileContent = payload.value("fileContent", "");
        std::string encoding = payload.value("encoding", "utf8");
        nlohmann::json resp;
        resp["type"] = "save_model_response";
        resp["modelId"] = modelId;
        resp["filePath"] = filePath;

        std::error_code ec;
        std::filesystem::path cwd_path = std::filesystem::current_path(ec);
        std::filesystem::path default_root("/home/chris/antigrav/blastdemon");
        if (!std::filesystem::exists(default_root, ec)) {
            default_root = cwd_path;
        }

        std::filesystem::path model_p(filePath);
        if (model_p.has_parent_path()) {
            std::filesystem::create_directories(model_p.parent_path(), ec);
        }

        // Process external resources copying if specified
        int resourcesCopied = 0;
        nlohmann::json resource_errors = nlohmann::json::array();
        if (payload.contains("resources") && payload["resources"].is_array()) {
            for (const auto& res : payload["resources"]) {
                std::string src = res.value("sourcePath", "");
                std::string dst = res.value("targetPath", "");
                if (src.empty() || dst.empty()) continue;

                std::filesystem::path src_p(src);
                std::filesystem::path dst_p(dst);

                std::error_code src_ec, dst_ec, copy_ec;
                if (!std::filesystem::exists(src_p, src_ec)) {
                    std::filesystem::path root_p = default_root / src;
                    if (std::filesystem::exists(root_p, src_ec)) {
                        src_p = root_p;
                    } else {
                        std::string clean_src = (src.rfind("./", 0) == 0) ? src.substr(2) : src;
                        std::filesystem::path clean_root_p = default_root / clean_src;
                        if (std::filesystem::exists(clean_root_p, src_ec)) {
                            src_p = clean_root_p;
                        } else {
                            std::cerr << "[Broker] [WARN] External resource not found at source: " << src << std::endl;
                            resource_errors.push_back("Source not found: " + src);
                            continue;
                        }
                    }
                }

                // If source and destination are identical canonical paths, skip copying
                auto canon_src = std::filesystem::weakly_canonical(src_p, src_ec);
                auto canon_dst = std::filesystem::weakly_canonical(dst_p, dst_ec);
                if (!src_ec && !dst_ec && canon_src == canon_dst) {
                    std::cout << "[Broker] External resource already in destination: " << dst << std::endl;
                    resourcesCopied++;
                    continue;
                }

                if (dst_p.has_parent_path()) {
                    std::filesystem::create_directories(dst_p.parent_path(), copy_ec);
                }

                std::filesystem::copy_file(src_p, dst_p, std::filesystem::copy_options::overwrite_existing, copy_ec);
                if (copy_ec) {
                    std::cerr << "[Broker] [ERROR] Failed to copy external resource from " << src << " to " << dst << ": " << copy_ec.message() << std::endl;
                    resource_errors.push_back("Failed to copy " + src + " to " + dst + ": " + copy_ec.message());
                } else {
                    std::cout << "[Broker] Successfully copied external resource to: " << dst << std::endl;
                    resourcesCopied++;
                }
            }
        }
        resp["resourcesCopied"] = resourcesCopied;
        if (!resource_errors.empty()) {
            resp["resourceErrors"] = resource_errors;
        }

        std::ofstream out(filePath, std::ios::binary);
        if (out.is_open()) {
            if (encoding == "base64") {
                std::vector<uint8_t> decoded = base64_decode(fileContent);
                if (!decoded.empty()) {
                    out.write(reinterpret_cast<const char*>(decoded.data()), static_cast<std::streamsize>(decoded.size()));
                }
            } else {
                out.write(fileContent.data(), static_cast<std::streamsize>(fileContent.size()));
            }
            out.close();
            if (!out.fail()) {
                resp["status"] = "success";
                std::cout << "[Broker] Saved file (" << modelId << ") to path: " << filePath << " (" << resourcesCopied << " resources bundled)" << std::endl;
            } else {
                resp["status"] = "error";
                resp["error"] = "I/O error while writing to: " + filePath;
            }
        } else {
            resp["status"] = "error";
            resp["error"] = "Failed to open file for writing at: " + filePath;
            std::cerr << "[Broker] [ERROR] Failed to save file to path: " << filePath << std::endl;
        }

        if (client) {
            send_websocket_text(client, resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        }
        return;
    }

    if (command == "LIST_DIR") {
        std::string path_str = payload.value("path", "");
        nlohmann::json resp;
        resp["type"] = "list_dir_response";
        resp["modelId"] = modelId;

        std::error_code ec;
        const char* home_env = std::getenv("HOME");
        std::string home_dir = home_env ? home_env : "/home/chris";
        std::string project_dir = "/home/chris/antigrav/blastdemon";
        if (!std::filesystem::exists(project_dir, ec)) {
            project_dir = std::filesystem::current_path(ec).string();
        }
        resp["homePath"] = home_dir;
        resp["projectPath"] = project_dir;

        std::filesystem::path p;
        bool fallback_used = false;

        if (path_str.empty() || path_str == "select_file" || path_str == "select_dir" || path_str == ".") {
            std::filesystem::path proj_path(project_dir);
            if (std::filesystem::exists(proj_path, ec) && std::filesystem::is_directory(proj_path, ec)) {
                p = proj_path;
            } else {
                p = std::filesystem::current_path(ec);
            }
        } else {
            p = std::filesystem::path(path_str);
            // If path doesn't exist or is a regular file, navigate to parent directory
            if (!std::filesystem::exists(p, ec) || !std::filesystem::is_directory(p, ec)) {
                if (p.has_parent_path()) {
                    std::filesystem::path parent = p.parent_path();
                    if (std::filesystem::exists(parent, ec) && std::filesystem::is_directory(parent, ec)) {
                        p = parent;
                    }
                }
            }
            // If still not a valid directory, fallback to project root or cwd
            if (!std::filesystem::exists(p, ec) || !std::filesystem::is_directory(p, ec)) {
                fallback_used = true;
                resp["requestedPath"] = path_str;
                std::filesystem::path proj_path(project_dir);
                if (std::filesystem::exists(proj_path, ec) && std::filesystem::is_directory(proj_path, ec)) {
                    p = proj_path;
                } else {
                    p = std::filesystem::current_path(ec);
                }
            }
        }
        resp["fallbackUsed"] = fallback_used;

        p = std::filesystem::absolute(p, ec).lexically_normal();
        std::string current_path_str = p.string();
        resp["currentPath"] = current_path_str;
        resp["parentPath"] = (p.has_parent_path() && p != p.root_path()) ? p.parent_path().lexically_normal().string() : "";

        nlohmann::json entries = nlohmann::json::array();
        try {
            for (const auto& entry : std::filesystem::directory_iterator(p, std::filesystem::directory_options::skip_permission_denied, ec)) {
                if (ec) break;
                std::string fname = entry.path().filename().string();
                if (fname.empty()) continue;

                std::error_code entry_ec;
                bool is_dir = entry.is_directory(entry_ec);
                bool is_symlink = entry.is_symlink(entry_ec);
                uintmax_t file_size = 0;
                if (!is_dir && entry.is_regular_file(entry_ec)) {
                    file_size = entry.file_size(entry_ec);
                    if (entry_ec) file_size = 0;
                }

                int64_t mtime_sec = 0;
                auto lwt = entry.last_write_time(entry_ec);
                if (!entry_ec) {
                    try {
                        auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
                            lwt - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now()
                        );
                        mtime_sec = std::chrono::duration_cast<std::chrono::seconds>(sctp.time_since_epoch()).count();
                    } catch (...) {
                        mtime_sec = 0;
                    }
                }

                std::string extension = entry.path().extension().string();
                std::string ext_lower = extension;
                std::transform(ext_lower.begin(), ext_lower.end(), ext_lower.begin(), [](unsigned char c){ return std::tolower(c); });

                std::string type_desc = "File";
                if (is_dir) {
                    type_desc = "Folder";
                } else if (ext_lower == ".json") {
                    type_desc = "JSON Model";
                } else if (ext_lower == ".blst" || ext_lower == ".bin" || ext_lower == ".model") {
                    type_desc = "Binary Model";
                } else if (ext_lower == ".k" || ext_lower == ".key" || ext_lower == ".dyn") {
                    type_desc = "LS-DYNA Keyword";
                } else if (ext_lower == ".inp") {
                    type_desc = "Abaqus / FEA Deck";
                } else if (ext_lower == ".stl") {
                    type_desc = "STL 3D Geometry";
                } else if (ext_lower == ".obj") {
                    type_desc = "OBJ 3D Mesh";
                } else if (ext_lower == ".h5" || ext_lower == ".hdf5") {
                    type_desc = "HDF5 Simulation Data";
                } else if (ext_lower == ".xdmf" || ext_lower == ".xmf") {
                    type_desc = "XDMF Heavy Grid";
                } else if (ext_lower == ".vtk" || ext_lower == ".vtu" || ext_lower == ".pvd") {
                    type_desc = "VTK / ParaView";
                } else if (ext_lower == ".cpp" || ext_lower == ".cxx" || ext_lower == ".cc" || ext_lower == ".c") {
                    type_desc = "C/C++ Source";
                } else if (ext_lower == ".cu" || ext_lower == ".cuh") {
                    type_desc = "CUDA Source";
                } else if (ext_lower == ".h" || ext_lower == ".hpp") {
                    type_desc = "C/C++ Header";
                } else if (ext_lower == ".py") {
                    type_desc = "Python Script";
                } else if (ext_lower == ".ts") {
                    type_desc = "TypeScript";
                } else if (ext_lower == ".js") {
                    type_desc = "JavaScript";
                } else if (ext_lower == ".txt") {
                    type_desc = "Plain Text";
                } else if (ext_lower == ".csv") {
                    type_desc = "CSV Data";
                } else if (ext_lower == ".dat") {
                    type_desc = "Data File";
                } else if (ext_lower == ".log") {
                    type_desc = "Log File";
                } else if (ext_lower == ".sh") {
                    type_desc = "Shell Script";
                } else if (ext_lower == ".md") {
                    type_desc = "Markdown Document";
                }

                nlohmann::json ent;
                ent["name"] = fname;
                ent["isDir"] = is_dir;
                ent["isSymlink"] = is_symlink;
                ent["size"] = file_size;
                ent["mtime"] = mtime_sec;
                ent["ext"] = ext_lower;
                ent["type"] = type_desc;
                entries.push_back(ent);
            }
            resp["status"] = "success";
            resp["entries"] = entries;
        } catch (const std::exception& e) {
            resp["status"] = "error";
            resp["error"] = e.what();
            resp["entries"] = entries;
        }

        if (client) {
            send_websocket_text(client, resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        }
        return;
    }

    if (command == "LOAD_MODEL_FILE" || command == "READ_HOST_FILE") {
        std::string filePath = payload.value("filePath", "");
        std::string reqEncoding = payload.value("encoding", "utf8");
        nlohmann::json resp;
        resp["type"] = "load_model_response";
        resp["modelId"] = modelId;
        resp["filePath"] = filePath;

        std::ifstream in(filePath, std::ios::binary);
        if (in.is_open()) {
            std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            in.close();
            bool is_blst_binary = (buf.size() >= 4 && buf[0] == 'B' && buf[1] == 'L' && buf[2] == 'S' && buf[3] == 'T');
            resp["status"] = "success";
            if (reqEncoding == "base64" || is_blst_binary) {
                resp["encoding"] = "base64";
                resp["fileContent"] = base64_encode(buf);
            } else {
                resp["encoding"] = "utf8";
                resp["fileContent"] = std::string(reinterpret_cast<const char*>(buf.data()), buf.size());
            }
            std::cout << "[Broker] Loaded file (" << modelId << ") from local path: " << filePath << std::endl;
        } else {
            resp["status"] = "error";
            resp["error"] = "Failed to open file for reading at: " + filePath;
            std::cerr << "[Broker] [ERROR] Failed to load file from path: " << filePath << std::endl;
        }

        if (client) {
            send_websocket_text(client, resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        }
        return;
    }

    if (command == "LOAD_STL_GEOMETRY") {
        std::string filePath = payload.value("filePath", "");
        nlohmann::json resp;
        resp["type"] = "load_stl_response";
        resp["modelId"] = modelId;
        resp["filePath"] = filePath;

        try {
            std::error_code ec;
            std::filesystem::path stl_p(filePath);
            if (!std::filesystem::exists(stl_p, ec)) {
                std::string clean = filePath;
                if (clean.rfind("./", 0) == 0) clean = clean.substr(2);
                std::filesystem::path clean_p(clean);

                std::string modelDir = payload.value("modelDir", "");
                if (modelDir.empty() && payload.contains("modelFilename")) {
                    std::string mfn = payload.value("modelFilename", "");
                    if (!mfn.empty()) {
                        modelDir = std::filesystem::path(mfn).parent_path().string();
                    }
                }

                if (!modelDir.empty() && std::filesystem::exists(std::filesystem::path(modelDir) / clean_p, ec)) {
                    filePath = (std::filesystem::path(modelDir) / clean_p).string();
                } else if (std::filesystem::exists(std::filesystem::path("/home/chris/antigrav/blastdemon") / clean_p, ec)) {
                    filePath = (std::filesystem::path("/home/chris/antigrav/blastdemon") / clean_p).string();
                } else if (std::filesystem::exists(std::filesystem::path("/home/chris/antigrav/blastdemon") / stl_p, ec)) {
                    filePath = (std::filesystem::path("/home/chris/antigrav/blastdemon") / stl_p).string();
                }
            }

            std::ifstream file(filePath, std::ios::binary);
            if (!file.is_open()) {
                throw std::runtime_error("Failed to open STL file: " + filePath);
            }

            file.seekg(0, std::ios::end);
            size_t file_size = file.tellg();
            file.seekg(0, std::ios::beg);

            std::vector<float> coords;
            bool parsed = false;

            if (file_size >= 84) {
                char header[80];
                file.read(header, 80);
                uint32_t num_triangles = 0;
                file.read(reinterpret_cast<char*>(&num_triangles), 4);

                size_t expected_binary_size = 84 + static_cast<size_t>(num_triangles) * 50;
                if (file_size == expected_binary_size) {
                    coords.reserve(num_triangles * 9);
                    for (uint32_t i = 0; i < num_triangles; ++i) {
                        float data[12];
                        file.read(reinterpret_cast<char*>(data), 48);
                        uint16_t attr;
                        file.read(reinterpret_cast<char*>(&attr), 2);
                        coords.insert(coords.end(), data + 3, data + 12);
                    }
                    parsed = true;
                }
            }

            if (!parsed) {
                file.clear();
                file.seekg(0, std::ios::beg);
                std::string word;
                float x, y, z;
                while (file >> word) {
                    if (word == "vertex") {
                        if (file >> x >> y >> z) {
                            coords.push_back(x);
                            coords.push_back(y);
                            coords.push_back(z);
                        }
                    }
                }
            }

            uint32_t magic = 0x4253544c; // "BSTL"
            std::string meshId = filePath.empty() ? "primitives" : filePath;
            uint32_t meshIdLen = static_cast<uint32_t>(meshId.size());
            uint32_t numFloats = static_cast<uint32_t>(coords.size());

            std::vector<uint8_t> bin_msg;
            bin_msg.insert(bin_msg.end(), modelId.begin(), modelId.end());
            bin_msg.push_back('\0');

            const uint8_t* m_ptr = reinterpret_cast<const uint8_t*>(&magic);
            bin_msg.insert(bin_msg.end(), m_ptr, m_ptr + 4);

            const uint8_t* len_ptr = reinterpret_cast<const uint8_t*>(&meshIdLen);
            bin_msg.insert(bin_msg.end(), len_ptr, len_ptr + 4);
            bin_msg.insert(bin_msg.end(), meshId.begin(), meshId.end());

            const uint8_t* nf_ptr = reinterpret_cast<const uint8_t*>(&numFloats);
            bin_msg.insert(bin_msg.end(), nf_ptr, nf_ptr + 4);

            const uint8_t* data_ptr = reinterpret_cast<const uint8_t*>(coords.data());
            bin_msg.insert(bin_msg.end(), data_ptr, data_ptr + coords.size() * sizeof(float));

            if (client) {
                send_websocket_binary(client, bin_msg.data(), bin_msg.size());
            }
            std::cout << "[Broker] Transmitted full binary STL mesh " << meshId << " (" << (coords.size() / 9) << " triangles) to client." << std::endl;
        } catch (const std::exception& e) {
            resp["status"] = "error";
            resp["error"] = e.what();
            std::cerr << "[Broker] [ERROR] Failed to load STL: " << e.what() << std::endl;
            if (client) send_websocket_text(client, resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        }
        return;
     }

    if (command == "LOAD_PRIMITIVE_GEOMETRY") {
        nlohmann::json primitives = payload.value("primitives", nlohmann::json::array());
        nlohmann::json resp;
        resp["type"] = "load_stl_response";
        resp["modelId"] = modelId;
        resp["filePath"] = "";

        try {
            std::vector<float> coords;
            std::vector<float> subtractive_flags;
            
            for (const auto& item : primitives) {
                bool subtractive = item.value("subtractive", false);
                nlohmann::json single_arr = nlohmann::json::array();
                single_arr.push_back(item);
                std::vector<Triangle> triangles = generate_primitives_triangles(single_arr);
                
                for (const auto& tri : triangles) {
                    coords.push_back(tri.v0.x);
                    coords.push_back(tri.v0.y);
                    coords.push_back(tri.v0.z);
                    coords.push_back(tri.v1.x);
                    coords.push_back(tri.v1.y);
                    coords.push_back(tri.v1.z);
                    coords.push_back(tri.v2.x);
                    coords.push_back(tri.v2.y);
                    coords.push_back(tri.v2.z);
                    
                    float flag_val = subtractive ? 1.0f : 0.0f;
                    subtractive_flags.push_back(flag_val);
                    subtractive_flags.push_back(flag_val);
                    subtractive_flags.push_back(flag_val);
                }
            }

            uint32_t magic = 0x4253544c; // "BSTL"
            std::string meshId = "primitives";
            uint32_t meshIdLen = static_cast<uint32_t>(meshId.size());
            uint32_t numFloats = static_cast<uint32_t>(coords.size());

            std::vector<uint8_t> bin_msg;
            bin_msg.insert(bin_msg.end(), modelId.begin(), modelId.end());
            bin_msg.push_back('\0');

            const uint8_t* m_ptr = reinterpret_cast<const uint8_t*>(&magic);
            bin_msg.insert(bin_msg.end(), m_ptr, m_ptr + 4);

            const uint8_t* len_ptr = reinterpret_cast<const uint8_t*>(&meshIdLen);
            bin_msg.insert(bin_msg.end(), len_ptr, len_ptr + 4);
            bin_msg.insert(bin_msg.end(), meshId.begin(), meshId.end());

            const uint8_t* nf_ptr = reinterpret_cast<const uint8_t*>(&numFloats);
            bin_msg.insert(bin_msg.end(), nf_ptr, nf_ptr + 4);

            const uint8_t* data_ptr = reinterpret_cast<const uint8_t*>(coords.data());
            bin_msg.insert(bin_msg.end(), data_ptr, data_ptr + coords.size() * sizeof(float));

            if (client) {
                send_websocket_binary(client, bin_msg.data(), bin_msg.size());
            }
            std::cout << "[Broker] Transmitted full binary primitive geometry (" << (coords.size() / 9) << " triangles) to client." << std::endl;
        } catch (const std::exception& e) {
            resp["status"] = "error";
            resp["error"] = e.what();
            std::cerr << "[Broker] [ERROR] Failed to generate primitive geometry: " << e.what() << std::endl;
            if (client) send_websocket_text(client, resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        }
        return;
    }

    if (command == "CREATE_DIR") {
        std::string path_str = payload.value("path", "");
        nlohmann::json resp;
        resp["type"] = "create_dir_response";
        resp["modelId"] = modelId;
        resp["path"] = path_str;

        try {
            if (!path_str.empty()) {
                std::filesystem::create_directories(path_str);
                resp["status"] = "success";
            } else {
                resp["status"] = "error";
                resp["error"] = "Path is empty.";
            }
        } catch (const std::exception& e) {
            resp["status"] = "error";
            resp["error"] = e.what();
        }

        if (client) {
            send_websocket_text(client, resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        }
        return;
    }

    if (command == "STOP") {
        broker_log("CMD", modelId, "STOP command received");
        if (active_processes.count(modelId) && active_processes[modelId]) {
            auto target_proc = active_processes[modelId];
            std::vector<std::string> to_erase;
            for (auto const& [id, proc_val] : active_processes) {
                if (proc_val == target_proc) {
                    to_erase.push_back(id);
                    if (expected_terminations.count(id) && expected_terminations[id]) {
                        expected_terminations[id]->store(true);
                    }
                }
            }
            target_proc->terminate();
            for (const auto& id : to_erase) {
                active_processes.erase(id);
                expected_terminations.erase(id);
                if (client) {
                    nlohmann::json status_envelope;
                    status_envelope["type"] = "status";
                    status_envelope["status"] = "TERMINATED";
                    status_envelope["modelId"] = id;
                    send_websocket_text(client, status_envelope.dump());

                    nlohmann::json log_envelope;
                    log_envelope["type"] = "log";
                    log_envelope["level"] = "INFO";
                    log_envelope["modelId"] = id;
                    log_envelope["message"] = "Process stopped by user. Memory released.";
                    send_websocket_text(client, log_envelope.dump());
                }
            }
            broker_log("INFO", modelId, "Solver process terminated by user");
        } else {
            if (client) {
                nlohmann::json status_envelope;
                status_envelope["type"] = "status";
                status_envelope["status"] = "TERMINATED";
                status_envelope["modelId"] = modelId;
                send_websocket_text(client, status_envelope.dump());
            }
        }
        return;
    }

    if (command == "INIT" || command == "START" || command == "INIT_2D" || command == "INIT_3D" || command == "INIT_MPM" || command == "INIT_2D_MPM" || command == "INIT_3D_MPM" || command == "INIT_MPM_3D" || command == "INIT_SPH_3D" || command == "INIT_3D_SPH" || command == "INIT_FSI_2D" || command == "INIT_FSI_3D" || command == "INIT_FSI" || command == "INIT_FEM_3D" || command == "INIT_FEM_FSI_3D" || command == "INIT_3D_FEM") {
        broker_log("CMD", modelId, command + " received (payload: " + std::to_string(json_str.size() / 1024) + " KB)");

        // ── Per-model process isolation ─────────────────────────────────────────
        // Each modelId owns exactly one BlastSolver process for its entire
        // lifetime (both 1D and 2D phases).  INIT and INIT_2D for the *same*
        // modelId are sent to that model's existing process; the solver handles
        // both phases internally.  NEVER share processes across different models —
        // doing so contaminates their global state.
        //
        // The previous "reuse any other running process" heuristic was the root
        // cause of cross-model parameter contamination and the Ideal Gas
        // direct-init deadlock, and has been removed.
        // ────────────────────────────────────────────────────────────────────────

        std::string init_mode_val = payload.value("init_mode", "");
        bool has_intra_1d_solver = false;
        if (payload.contains("nodes") && payload["nodes"].is_array()) {
            for (const auto& n : payload["nodes"]) {
                if (n.is_object() && n.value("type", "") == "CFDSolver") {
                    has_intra_1d_solver = true;
                    break;
                }
            }
        }
        bool is_remap = (command == "INIT_2D" && init_mode_val == "From1D" && has_intra_1d_solver);

        if (active_processes.count(modelId) && active_processes[modelId]) {
            if (is_remap) {
                // Route to existing process for 1D->2D remap pipeline
                auto& existing = active_processes[modelId];
                bool routed = false;
                for (int attempt = 0; attempt < 20; ++attempt) {
                    if (existing->isRunning()) {
                        if (existing->writeStdin(json_str + "\n\n")) {
                            std::cout << "[DEBUG] Routing " << command << " to existing process for modelId "
                                      << modelId << " (attempt " << attempt + 1 << ")" << std::endl;
                            routed = true;
                            break;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                if (routed) return;
                std::cerr << "[WARN] Existing process for " << modelId
                          << " died before " << command << " could be routed — spawning fresh." << std::endl;
                if (expected_terminations.count(modelId) && expected_terminations[modelId]) {
                    expected_terminations[modelId]->store(true);
                }
                existing->terminate();
                active_processes.erase(modelId);
                expected_terminations.erase(modelId);
            } else {
                // Fresh initialization or reset: terminate stale process so new solver process gets clean state
                std::cout << "[INFO] Terminating existing solver process for modelId " << modelId << " to ensure clean re-initialization." << std::endl;
                if (expected_terminations.count(modelId) && expected_terminations[modelId]) {
                    expected_terminations[modelId]->store(true);
                }
                active_processes[modelId]->terminate();
                active_processes.erase(modelId);
                expected_terminations.erase(modelId);
            }
        }

        // Kill any stale process for this model before spawning a fresh one.
        if (active_processes.count(modelId) && active_processes[modelId]) {
            if (expected_terminations.count(modelId) && expected_terminations[modelId]) {
                expected_terminations[modelId]->store(true);
            }
            active_processes[modelId]->terminate();
            active_processes.erase(modelId);
            expected_terminations.erase(modelId);
        }

        auto active_process = std::make_shared<Process>();
        std::string solver_path = "./BlastSolver";
#ifdef _WIN32
        solver_path = "BlastSolver.exe";
#else
        std::vector<std::string> candidates = {
            "./build/BlastSolver",
            "./backend/build/BlastSolver",
            "../backend/build/BlastSolver",
            "./BlastSolver"
        };
        std::filesystem::file_time_type newest_time{};
        bool found = false;
        for (const auto& cand : candidates) {
            std::error_code ec;
            if (std::filesystem::exists(cand, ec)) {
                auto mtime = std::filesystem::last_write_time(cand, ec);
                if (!found || (!ec && mtime > newest_time)) {
                    newest_time = mtime;
                    solver_path = cand;
                    found = true;
                }
            }
        }
#endif

        auto expected_term = std::make_shared<std::atomic<bool>>(false);
        expected_terminations[modelId] = expected_term;

        if (active_process->start(solver_path)) {
            std::cout << "Starting BlastSolver for modelId " << modelId << std::endl;
            active_process->writeStdin(json_str + "\n\n");
            active_processes[modelId] = active_process;

            std::thread([proc = active_process, modelId, expected_term]() {
                std::vector<uint8_t> buffer(8192);
                std::vector<uint8_t> accumulator;
                bool solver_emitted_error = false;
                std::string last_error_message;
                std::string last_non_json_line;
                while (true) {
                    if (expected_term && expected_term->load()) break;
                    int n = proc->readStdout(reinterpret_cast<char*>(buffer.data()), buffer.size());
                    if (n <= 0) break;
                    if (expected_term && expected_term->load()) break;
                    accumulator.insert(accumulator.end(), buffer.begin(), buffer.begin() + n);

                    while (!accumulator.empty()) {
                        if (expected_term && expected_term->load()) break;
                        // Check for BIN_FRAME or BIN2D_FRAME marker
                        std::string marker = "";
                        bool maybe_marker = false;
                        
                        const std::vector<std::string> binary_markers = {
                            "BIN_FRAME_3D_SLICES ",
                            "BIN_MPM_3D_PARTICLES ",
                            "BIN_PHASE_PARTICLES_3D ",
                            "BIN_FEM_3D_MESH ",
                            "BIN_FRAME_2D ",
                            "BIN_FRAME ",
                            "BIN_OBSTACLES ",
                            "BIN2D_AMR_FRAME ",
                            "BIN2D_FRAME "
                        };

                        for (const auto& m : binary_markers) {
                            if (accumulator.size() >= m.size()) {
                                if (std::equal(m.begin(), m.end(), accumulator.begin())) {
                                    marker = m;
                                    break;
                                }
                            } else {
                                if (std::equal(accumulator.begin(), accumulator.end(), m.begin())) {
                                    maybe_marker = true;
                                    break;
                                }
                            }
                        }

                        if (maybe_marker) {
                            break; // Wait for more data to complete the potential marker
                        }

                        if (!marker.empty()) {
                            auto nl_it = std::find(accumulator.begin(), accumulator.end(), (uint8_t)'\n');
                            if (nl_it == accumulator.end()) break;

                            std::string size_str;
                            try {
                                size_str = std::string(reinterpret_cast<char*>(accumulator.data() + marker.size()),
                                                       std::distance(accumulator.begin() + marker.size(), nl_it));
                                size_t payload_size = std::stoul(size_str);
                                size_t header_size = std::distance(accumulator.begin(), nl_it) + 1;

                                if (accumulator.size() < header_size + payload_size) break;

                                auto cur_client = get_active_client();
                                if (cur_client && !g_telemetry_paused.load()) {
                                    std::vector<uint8_t> ws_payload;
                                    ws_payload.reserve(modelId.size() + 1 + payload_size);
                                    ws_payload.insert(ws_payload.end(), modelId.begin(), modelId.end());
                                    ws_payload.push_back('\0');
                                    ws_payload.insert(ws_payload.end(),
                                                      accumulator.begin() + header_size,
                                                      accumulator.begin() + header_size + payload_size);

                                    send_websocket_binary(cur_client, ws_payload.data(), ws_payload.size());
                                }
                                accumulator.erase(accumulator.begin(),
                                                  accumulator.begin() + header_size + payload_size);
                            } catch (const std::exception& e) {
                                std::cout << "Malformed binary frame size. Marker: '" << marker << "', size_str: '" << size_str << "', error: " << e.what() << std::endl;
                                auto nl = std::find(accumulator.begin(), accumulator.end(), (uint8_t)'\n');
                                accumulator.erase(accumulator.begin(), nl + 1);
                                continue;
                            }
                        } else {
                            auto nl_it = std::find(accumulator.begin(), accumulator.end(), (uint8_t)'\n');
                            if (nl_it == accumulator.end()) break;

                            std::string line(reinterpret_cast<char*>(accumulator.data()),
                                             std::distance(accumulator.begin(), nl_it));
                            if (!line.empty() && line.back() == '\r') line.pop_back();
                            if (!line.empty()) {
                                auto cur_client = get_active_client();
                                const bool paused = g_telemetry_paused.load();
                                if (line.rfind("{\"type\":\"obstacles_mesh\"", 0) == 0) {
                                    if (cur_client) {
                                        std::string modified = "{\"type\":\"obstacles_mesh\",\"modelId\":\"" + modelId + "\"," + line.substr(25);
                                        send_websocket_text(cur_client, modified);
                                    }
                                } else {
                                    try {
                                        nlohmann::json log_json = nlohmann::json::parse(line);
                                        const std::string jtype = log_json.value("type", "");
                                        const std::string jlevel = log_json.value("level", "");
                                        const bool is_error = (jlevel == "ERROR" || jtype == "error");
                                        if (is_error) {
                                            solver_emitted_error = true;
                                            last_error_message = log_json.value("message", log_json.value("summary", line));
                                            broker_log("ERROR", modelId, last_error_message);
                                        } else if (jtype == "log") {
                                            std::string msg = log_json.value("message", "");
                                            if (!msg.empty()) {
                                                broker_log(jlevel.empty() ? "SOLVER" : jlevel, modelId, msg);
                                            }
                                        }
                                        const bool is_terminated = log_json.value("is_terminated", false);
                                        const bool is_high_freq_telemetry =
                                            (jtype.rfind("TELEMETRY", 0) == 0 && !is_terminated) ||
                                            jtype == "progress" || jtype == "progress_2d" || jtype == "resource_pulse";
                                        if (cur_client && (!paused || is_error || is_terminated || !is_high_freq_telemetry)) {
                                            log_json["modelId"] = modelId;
                                            send_websocket_text(cur_client, log_json.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
                                        }
                                    } catch (...) {
                                        last_non_json_line = line.size() > 512 ? line.substr(0, 512) : line;
                                        broker_log("SOLVER", modelId, last_non_json_line);
                                        if (cur_client && !paused) {
                                            nlohmann::json log_envelope;
                                            log_envelope["type"] = "log";
                                            log_envelope["modelId"] = modelId;
                                            log_envelope["message"] = line;
                                            send_websocket_text(cur_client, log_envelope.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
                                        }
                                    }
                                }
                            }
                            accumulator.erase(accumulator.begin(), nl_it + 1);
                        }
                    }
                }
                // Ensure child exit status / signal is reaped if not already collected
                for (int reap_try = 0; reap_try < 10; ++reap_try) {
                    if (!proc->isRunning() && (proc->getLastExitCode() >= 0 || proc->getLastSignal() > 0)) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                const int exit_code = proc->getLastExitCode();
                const int exit_signal = proc->getLastSignal();
                broker_log("EXIT", modelId, "BlastSolver relay finished (exit_code=" + std::to_string(exit_code) + ", signal=" + std::to_string(exit_signal) + ")");

                // Only emit exit diagnostics/status when termination was NOT initiated by
                // STOP, TERMINATE*, or INIT* process replacement (which handle status synchronously).
                const bool was_expected = (expected_term && expected_term->load());
                auto cur_client = get_active_client();
                if (cur_client && !was_expected) {
                    if (solver_emitted_error) {
                        nlohmann::json info_envelope;
                        info_envelope["type"] = "log";
                        info_envelope["level"] = "INFO";
                        info_envelope["modelId"] = modelId;
                        if (exit_code >= 0) info_envelope["exit_code"] = exit_code;
                        if (exit_signal > 0) info_envelope["signal"] = exit_signal;
                        std::string base_msg = (exit_signal > 0)
                            ? ("Worker process terminated by signal " + std::to_string(exit_signal) + " after reporting error.")
                            : ("Worker process exited with code " + std::to_string(exit_code) + " after reporting error.");
                        info_envelope["message"] = last_error_message.empty()
                            ? base_msg
                            : (base_msg + " (" + last_error_message + ")");
                        send_websocket_text(cur_client, info_envelope.dump());
                    } else {
                        nlohmann::json status_envelope;
                        status_envelope["type"] = "status";
                        status_envelope["status"] = "ERROR";
                        status_envelope["modelId"] = modelId;
                        send_websocket_text(cur_client, status_envelope.dump());

                        nlohmann::json log_envelope;
                        log_envelope["type"] = "log";
                        log_envelope["level"] = "ERROR";
                        log_envelope["modelId"] = modelId;
                        log_envelope["error_code"] = "ERR_WORKER_CRASH";
                        if (exit_code >= 0) log_envelope["exit_code"] = exit_code;
                        if (exit_signal > 0) log_envelope["signal"] = exit_signal;
                        std::string exit_desc = (exit_signal > 0)
                            ? ("terminated by signal " + std::to_string(exit_signal))
                            : (exit_code >= 0 ? ("exited with code " + std::to_string(exit_code)) : "terminated unexpectedly");
                        log_envelope["summary"] = "BlastSolver worker " + exit_desc + " without emitting a structured error.";
                        std::string details = "What happened:\nThe BlastSolver worker process " + exit_desc +
                            " before a structured error payload could be flushed.";
                        if (!last_non_json_line.empty()) {
                            details += "\n\nLast solver output:\n" + last_non_json_line;
                        }
                        details += "\n\nHow to fix your model:\n1. Check available GPU VRAM / system RAM if killed by SIGKILL (signal 9) or SIGABRT (signal 6).\n2. Try switching Device to CPU or reducing mesh resolution to isolate hardware/memory faults.";
                        log_envelope["details"] = details;
                        log_envelope["message"] = "BlastSolver worker " + exit_desc + (last_non_json_line.empty() ? "." : (": " + last_non_json_line));
                        send_websocket_text(cur_client, log_envelope.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
                    }
                }
            }).detach();
        } else {
            std::cerr << "Failed to start BlastSolver for modelId " << modelId << std::endl;
        }
    } else if (command == "STEP" || command == "TERMINATE" || command == "EXEC_ALL" || command == "EXEC_END" || command == "PAUSE" || command == "RESUME" ||
               command == "SET_DEVICE" || command == "REMAP" || command == "REMAP_2D" || command == "REMAP_3D" || command == "EXPORT_REMAP_3D" || command == "STEP_2D" || command == "EXEC_ALL_2D" || command == "PAUSE_2D" || command == "RESUME_2D" || command == "TERMINATE_2D" || command == "WRITE_VTK" || command == "CONTOUR_CONFIG" || command == "TELEMETRY_CONFIG" ||
               command == "STEP_3D" || command == "EXEC_ALL_3D" || command == "PAUSE_3D" || command == "RESUME_3D" || command == "TERMINATE_3D" || command == "VIEW3D_CONFIG" || command == "STEP_MPM" || command == "STEP_3D_MPM" || command == "STEP_MPM_3D" || command == "EXEC_ALL_MPM" || command == "EXEC_ALL_3D_MPM" || command == "EXEC_ALL_MPM_3D" || command == "PAUSE_MPM" || command == "PAUSE_3D_MPM" || command == "PAUSE_MPM_3D" || command == "RESUME_MPM" || command == "RESUME_3D_MPM" || command == "RESUME_MPM_3D" || command == "TERMINATE_MPM" || command == "TERMINATE_3D_MPM" || command == "TERMINATE_MPM_3D" ||
               command == "STEP_SPH_3D" || command == "STEP_3D_SPH" || command == "EXEC_ALL_SPH_3D" || command == "EXEC_ALL_3D_SPH" || command == "PAUSE_SPH_3D" || command == "PAUSE_3D_SPH" || command == "RESUME_SPH_3D" || command == "RESUME_3D_SPH" || command == "TERMINATE_SPH_3D" || command == "TERMINATE_3D_SPH" ||
               command == "STEP_FSI_2D" || command == "STEP_FSI_3D" || command == "STEP_FSI" || command == "EXEC_ALL_FSI_2D" || command == "EXEC_ALL_FSI_3D" || command == "EXEC_ALL_FSI" || command == "PAUSE_FSI_2D" || command == "PAUSE_FSI_3D" || command == "PAUSE_FSI" || command == "RESUME_FSI_2D" || command == "RESUME_FSI_3D" || command == "RESUME_FSI" || command == "TERMINATE_FSI_2D" || command == "TERMINATE_FSI_3D" || command == "TERMINATE_FSI" ||
               command == "STEP_FEM_3D" || command == "EXEC_ALL_FEM_3D" || command == "PAUSE_FEM_3D" || command == "RESUME_FEM_3D" || command == "TERMINATE_FEM_3D" || command == "TERMINATE_3D_FEM" || command == "STEP_FEM_FSI_3D" || command == "EXEC_ALL_FEM_FSI_3D" || command == "PAUSE_FEM_FSI_3D" || command == "RESUME_FEM_FSI_3D" || command == "TERMINATE_FEM_FSI_3D" ||
               command == "UPDATE_ENDTIME" || command == "UPDATE_CFL" ||
               command == "REFRESH_STATE" || command == "REFRESH" || command == "POLL_STATE") {
        if (command == "PAUSE" || command == "PAUSE_2D" || command == "PAUSE_3D" || command == "PAUSE_MPM" || command == "PAUSE_3D_MPM" || command == "PAUSE_MPM_3D" || command == "PAUSE_SPH_3D" || command == "PAUSE_3D_SPH" || command == "PAUSE_FSI_2D" || command == "PAUSE_FSI_3D" || command == "PAUSE_FSI" || command == "PAUSE_FEM_3D" || command == "PAUSE_FEM_FSI_3D") std::cout << "[DEBUG] PAUSE COMMAND RECEIVED for modelId " << modelId << "\n";

        bool is_terminate = (command == "TERMINATE" || command == "TERMINATE_2D" || command == "TERMINATE_3D" ||
                             command == "TERMINATE_MPM" || command == "TERMINATE_3D_MPM" || command == "TERMINATE_MPM_3D" ||
                             command == "TERMINATE_SPH_3D" || command == "TERMINATE_3D_SPH" ||
                             command == "TERMINATE_FSI_2D" || command == "TERMINATE_FSI_3D" || command == "TERMINATE_FSI" ||
                             command == "TERMINATE_FEM_3D" || command == "TERMINATE_FEM_FSI_3D" || command == "TERMINATE_3D_FEM");

        if (is_terminate) {
            std::cout << "[INFO] TERMINATE COMMAND RECEIVED for modelId " << modelId << ". Terminating solver process and reclaiming memory..." << std::endl;
            if (active_processes.count(modelId) && active_processes[modelId]) {
                auto target_proc = active_processes[modelId];
                if (target_proc->isRunning()) {
                    target_proc->writeStdin(json_str + "\n\n");
                }
                std::vector<std::string> to_erase;
                for (auto const& [id, proc_val] : active_processes) {
                    if (proc_val == target_proc) {
                        to_erase.push_back(id);
                        if (expected_terminations.count(id) && expected_terminations[id]) {
                            expected_terminations[id]->store(true);
                        }
                    }
                }
                target_proc->terminate();
                for (const auto& id : to_erase) {
                    active_processes.erase(id);
                    expected_terminations.erase(id);
                    if (client) {
                        nlohmann::json status_envelope;
                        status_envelope["type"] = "status";
                        status_envelope["status"] = "TERMINATED";
                        status_envelope["modelId"] = id;
                        send_websocket_text(client, status_envelope.dump());

                        nlohmann::json log_envelope;
                        log_envelope["type"] = "log";
                        log_envelope["level"] = "INFO";
                        log_envelope["modelId"] = id;
                        log_envelope["message"] = "Process terminated by user. Memory released.";
                        send_websocket_text(client, log_envelope.dump());
                    }
                }
            } else {
                if (client) {
                    nlohmann::json status_envelope;
                    status_envelope["type"] = "status";
                    status_envelope["status"] = "TERMINATED";
                    status_envelope["modelId"] = modelId;
                    send_websocket_text(client, status_envelope.dump());
                }
            }
            return;
        }

        if (active_processes.count(modelId) && active_processes[modelId]) {
            auto& proc = active_processes[modelId];
            bool routed = false;
            for (int attempt = 0; attempt < 20; ++attempt) {
                if (proc->isRunning()) {
                    if (proc->writeStdin(json_str + "\n\n")) {
                        routed = true;
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }

            if (!routed) {
                std::cerr << "Command " << command << " ignored: Solver not responsive or running for modelId " << modelId << std::endl;
                nlohmann::json err_env;
                err_env["type"] = "log";
                err_env["modelId"] = modelId;
                err_env["message"] = "[WARNING] Command ignored: Solver process is not running or responsive.";
                send_websocket_text(client, err_env.dump());

                nlohmann::json rej_env;
                rej_env["type"] = "command_rejected";
                rej_env["command"] = command;
                rej_env["reason"] = "solver_unresponsive";
                rej_env["modelId"] = modelId;
                send_websocket_text(client, rej_env.dump());
            }
        } else {
            std::cerr << "Command " << command << " ignored: Solver not running for modelId " << modelId << std::endl;
            nlohmann::json err_env;
            err_env["type"] = "log";
            err_env["modelId"] = modelId;
            err_env["message"] = "[WARNING] Command ignored: Solver process is not running. Please click 'Initialize' first.";
            send_websocket_text(client, err_env.dump());

            nlohmann::json rej_env;
            rej_env["type"] = "command_rejected";
            rej_env["command"] = command;
            rej_env["reason"] = "no_solver_process";
            rej_env["modelId"] = modelId;
            send_websocket_text(client, rej_env.dump());
        }
    }
}

void handle_client(SOCKET_TYPE client_fd) {
    auto client = std::make_shared<ClientConnection>();
    client->fd = client_fd;

    char handshake_buffer[8192];
    int bytes_read = recv(client->fd, handshake_buffer, sizeof(handshake_buffer) - 1, 0);
    if (bytes_read <= 0) {
        CLOSE_SOCKET(client->fd);
        client->fd = INVALID_SOCKET_HANDLE;
        return;
    }
    handshake_buffer[bytes_read] = '\0';
    std::string request(handshake_buffer);

    size_t key_pos = request.find("Sec-WebSocket-Key: ");
    if (key_pos != std::string::npos) {
        size_t key_end = request.find("\r\n", key_pos);
        if (key_end != std::string::npos) {
            std::string key = request.substr(key_pos + 19, key_end - (key_pos + 19));
            std::string accept_key = get_websocket_accept(key);

            std::string response = "HTTP/1.1 101 Switching Protocols\r\n"
                                   "Upgrade: websocket\r\n"
                                   "Connection: Upgrade\r\n"
                                   "Sec-WebSocket-Accept: " + accept_key + "\r\n\r\n";
            send(client->fd, response.c_str(), (int)response.length(), 0);
            std::cout << "WebSocket handshake complete" << std::endl;

            {
                std::lock_guard<std::mutex> lock(g_client_mutex);
                g_active_client = client;
            }
            g_telemetry_paused.store(false);

            {
                std::lock_guard<std::mutex> lock(g_processes_mutex);
                for (auto it = g_active_processes.begin(); it != g_active_processes.end(); ) {
                    if (it->second && it->second->isRunning()) {
                        nlohmann::json status_envelope;
                        status_envelope["type"] = "status";
                        status_envelope["status"] = "RUNNING";
                        status_envelope["modelId"] = it->first;
                        status_envelope["reattached"] = true;
                        send_websocket_text(client, status_envelope.dump());
                        ++it;
                    } else {
                        g_expected_terminations.erase(it->first);
                        it = g_active_processes.erase(it);
                    }
                }
            }

            std::vector<uint8_t> ws_message_accumulator;
            uint8_t current_msg_opcode = 0;
            while (true) {
                uint8_t header[2];
                if (!read_exactly(client->fd, header, 2)) break;

                uint8_t fin = header[0] & 0x80;
                uint8_t opcode = header[0] & 0x0F;
                bool masked = header[1] & 0x80;
                uint64_t payload_len = header[1] & 0x7F;

                if (opcode == 0x8) break;

                if (payload_len == 126) {
                    uint8_t extended_len[2];
                    if (!read_exactly(client->fd, extended_len, 2)) break;
                    payload_len = (extended_len[0] << 8) | extended_len[1];
                } else if (payload_len == 127) {
                    uint8_t extended_len[8];
                    if (!read_exactly(client->fd, extended_len, 8)) break;
                    payload_len = 0;
                    for (int i = 0; i < 8; ++i) payload_len = (payload_len << 8) | extended_len[i];
                }

                uint8_t mask[4];
                if (masked) {
                    if (!read_exactly(client->fd, mask, 4)) break;
                }

                std::vector<uint8_t> payload(payload_len);
                if (payload_len > 0) {
                    if (!read_exactly(client->fd, payload.data(), (size_t)payload_len)) break;
                }

                if (masked) {
                    for (size_t i = 0; i < payload_len; ++i) payload[i] ^= mask[i % 4];
                }

                if (opcode != 0x0) {
                    current_msg_opcode = opcode;
                    ws_message_accumulator.clear();
                }
                ws_message_accumulator.insert(ws_message_accumulator.end(), payload.begin(), payload.end());

                if (fin) {
                    if (current_msg_opcode == 0x1) {
                        std::string message(ws_message_accumulator.begin(), ws_message_accumulator.end());
                        std::lock_guard<std::mutex> lock(g_processes_mutex);
                        process_json(message, client, g_active_processes, g_expected_terminations);
                    }
                    ws_message_accumulator.clear();
                    current_msg_opcode = 0;
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_client_mutex);
        if (g_active_client == client) {
            g_active_client.reset();
        }
    }

    std::cout << "Client disconnected (active solver processes preserved)" << std::endl;

    {
        std::lock_guard<std::mutex> lock(client->send_mutex);
        if (client->fd != INVALID_SOCKET_HANDLE) {
            CLOSE_SOCKET(client->fd);
            client->fd = INVALID_SOCKET_HANDLE;
        }
    }
}

int main() {
#ifdef _WIN32
    WSADATA wsaData;
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) return 1;
#endif

#ifndef _WIN32
    // Ignore SIGPIPE globally. A dead child process or a disconnected WebSocket
    // client will now yield EPIPE/EBADF from write()/send() instead of killing
    // the Broker process with SIGPIPE (exit code 141).
    signal(SIGPIPE, SIG_IGN);
    // Terminate any leftover orphaned BlastSolver processes on startup to free GPU VRAM
    int dummy = system("pkill -9 BlastSolver 2>/dev/null");
    (void)dummy;
#endif

    SOCKET_TYPE server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd == INVALID_SOCKET_HANDLE) return 1;

#ifndef _WIN32
    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    fcntl(server_fd, F_SETFD, FD_CLOEXEC);
#endif

    struct sockaddr_in address;
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(8080);

    if (bind(server_fd, (struct sockaddr*)&address, sizeof(address)) < 0) return 1;
    if (listen(server_fd, 3) < 0) return 1;

    std::cout << "Broker listening on 0.0.0.0:8080" << std::endl;

    while (true) {
        struct sockaddr_in client_addr;
        socklen_t addrlen = sizeof(client_addr);
        SOCKET_TYPE client_fd = accept(server_fd, (struct sockaddr*)&client_addr, &addrlen);
        if (client_fd != INVALID_SOCKET_HANDLE) {
#ifndef _WIN32
            fcntl(client_fd, F_SETFD, FD_CLOEXEC);
#endif
            std::thread(handle_client, client_fd).detach();
        } else {
            // Sleep briefly to prevent a 100% CPU spinning loop on persistent accept errors
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}
