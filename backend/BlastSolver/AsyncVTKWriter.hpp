#ifndef ASYNC_VTK_WRITER_HPP
#define ASYNC_VTK_WRITER_HPP

#include <functional>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <memory>
#include <iostream>
#ifdef __linux__
#include <malloc.h>
#endif

namespace Blast {

class AsyncVTKWriter {
public:
    static AsyncVTKWriter& getInstance() {
        static AsyncVTKWriter instance;
        return instance;
    }

    void setMaxQueueSize(size_t max_size) {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_max_queue_size = std::max<size_t>(1, max_size);
    }

    size_t getMaxQueueSize() const {
        return m_max_queue_size;
    }

    void setMaxQueueBytes(size_t max_bytes) {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_max_queue_bytes = std::max<size_t>(64ULL * 1024ULL * 1024ULL, max_bytes);
    }

    size_t getMaxQueueBytes() const {
        return m_max_queue_bytes;
    }

    void enqueue(std::function<void()> task, size_t estimated_bytes = 0) {
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            ensureRunning();
            // Bound queue by BOTH entry count and total in-flight byte budget so huge
            // multi-million-particle snapshots backpressure cleanly instead of exhausting 32 GB RAM.
            m_cv_producer.wait(lock, [this, estimated_bytes]() {
                if (m_stop.load()) return true;
                if (m_queue.size() >= m_max_queue_size) return false;
                if (estimated_bytes == 0) return true;
                // Always allow enqueueing when idle and queue is empty so a single snapshot larger
                // than m_max_queue_bytes never deadlocks.
                if (m_queue.empty() && !m_busy) return true;
                return (m_queued_bytes + m_active_bytes + estimated_bytes) <= m_max_queue_bytes;
            });
            if (m_stop.load()) return;
            m_queue.push(QueueEntry{std::move(task), estimated_bytes});
            m_queued_bytes += estimated_bytes;
        }
        m_cv_worker.notify_one();
    }

    void flush() {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv_flush.wait(lock, [this]() {
            return m_queue.empty() && !m_busy;
        });
    }

    void stop() {
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            if (m_stop.load()) return;
            m_stop.store(true);
        }
        m_cv_worker.notify_all();
        m_cv_producer.notify_all();
        if (m_worker_thread.joinable()) {
            m_worker_thread.join();
        }
    }

    ~AsyncVTKWriter() {
        stop();
    }

    AsyncVTKWriter(const AsyncVTKWriter&) = delete;
    AsyncVTKWriter& operator=(const AsyncVTKWriter&) = delete;

private:
    struct QueueEntry {
        std::function<void()> task;
        size_t bytes{0};
    };

    AsyncVTKWriter()
        : m_stop(false),
          m_busy(false),
          m_max_queue_size(4),
          m_max_queue_bytes(2048ULL * 1024ULL * 1024ULL),
          m_queued_bytes(0),
          m_active_bytes(0) {
        ensureRunning();
    }

    void ensureRunning() {
        if (!m_worker_thread.joinable() && !m_stop.load()) {
            m_worker_thread = std::thread(&AsyncVTKWriter::workerLoop, this);
        }
    }

    void workerLoop() {
        while (true) {
            QueueEntry entry;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_cv_worker.wait(lock, [this]() {
                    return !m_queue.empty() || m_stop.load();
                });

                if (m_stop.load() && m_queue.empty()) {
                    break;
                }

                if (!m_queue.empty()) {
                    entry = std::move(m_queue.front());
                    m_queue.pop();
                    m_queued_bytes = (m_queued_bytes >= entry.bytes) ? (m_queued_bytes - entry.bytes) : 0;
                    m_active_bytes = entry.bytes;
                    m_busy = true;
                }
            }

            if (entry.task) {
                try {
                    entry.task();
                } catch (const std::exception& e) {
                    std::cerr << "[ERROR] AsyncVTKWriter task error: " << e.what() << std::endl;
                } catch (...) {
                    std::cerr << "[ERROR] AsyncVTKWriter task unknown error" << std::endl;
                }
                entry.task = nullptr;
            }

            bool queue_empty = false;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_busy = false;
                m_active_bytes = 0;
                queue_empty = m_queue.empty();
            }
            m_cv_producer.notify_all();
            m_cv_flush.notify_all();
#ifdef __linux__
            if (queue_empty) {
                malloc_trim(0);
            }
#endif
        }
    }

    std::queue<QueueEntry> m_queue;
    std::mutex m_mutex;
    std::condition_variable m_cv_worker;
    std::condition_variable m_cv_producer;
    std::condition_variable m_cv_flush;
    std::thread m_worker_thread;
    std::atomic<bool> m_stop;
    bool m_busy;
    size_t m_max_queue_size;
    size_t m_max_queue_bytes;
    size_t m_queued_bytes;
    size_t m_active_bytes;
};

} // namespace Blast

#endif // ASYNC_VTK_WRITER_HPP
