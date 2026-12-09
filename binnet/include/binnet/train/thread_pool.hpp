#pragma once
// A small pool of worker threads, for training on several CPU cores (PC only).
//
// for_each_block(n, block, fn) cuts [0, n) into blocks of `block` items
// (the last one may be shorter) and calls fn(begin, end) once per block, using
// every thread. Blocks are handed out one at a time from a shared counter, so
// fast cores simply take more blocks than slow ones: this matters on CPUs that
// mix fast and slow cores (e.g. Intel 12th gen and later, Apple M chips).
// Returns when every block is done. The calling thread works too.
//
// Blocks of 32 rows mean no two threads ever write the same 32-bit word of a
// bit vector, so the training code needs no locks.
//
// Training starts several jobs per image, so starting one has to be cheap:
// idle workers spin for a short while before going to sleep.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace binnet {

class ThreadPool {
public:
    explicit ThreadPool(int threads) : size_(threads < 1 ? 1 : threads) {
        for (int t = 1; t < size_; ++t) workers_.emplace_back([this] { worker_loop(); });
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            generation_.fetch_add(1, std::memory_order_release);
        }
        wake_.notify_all();
        for (std::thread& w : workers_) w.join();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return size_; }

    template <typename F>
    void for_each_block(int n, int block, F&& fn) {
        if (n <= 0) return;
        // The job reaches the workers as a plain function pointer plus a
        // pointer to this call's data, so starting a job never allocates.
        using Fn = std::remove_reference_t<F>;
        struct Job { Fn* fn; int n; int block; };
        Job job{&fn, n, block};
        run_block_ = [](const void* p, int b) {
            const Job& j = *static_cast<const Job*>(p);
            int begin = b * j.block, end = begin + j.block < j.n ? begin + j.block : j.n;
            (*j.fn)(begin, end);
        };
        job_ = &job;
        num_blocks_ = (n + block - 1) / block;
        next_block_.store(0, std::memory_order_relaxed);

        if (size_ == 1) { do_blocks(); return; }
        busy_.store(size_ - 1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            generation_.fetch_add(1, std::memory_order_release);   // publishes the job
        }
        wake_.notify_all();
        do_blocks();
        while (busy_.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }

private:
    // Take blocks from the shared counter until there are none left.
    void do_blocks() {
        for (;;) {
            int b = next_block_.fetch_add(1, std::memory_order_relaxed);
            if (b >= num_blocks_) return;
            run_block_(job_, b);
        }
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            // Wait for a new job: spin briefly (jobs usually follow each other
            // within microseconds), then sleep until woken.
            uint64_t g = generation_.load(std::memory_order_acquire);
            for (int spin = 0; g == seen && spin < 20000; ++spin) {
                if ((spin & 63) == 63) std::this_thread::yield();
                g = generation_.load(std::memory_order_acquire);
            }
            if (g == seen) {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return generation_.load(std::memory_order_acquire) != seen; });
                g = generation_.load(std::memory_order_acquire);
            }
            seen = g;
            if (stop_) return;
            do_blocks();
            busy_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    const int size_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::atomic<uint64_t> generation_{0};
    std::atomic<int> busy_{0};
    std::atomic<int> next_block_{0};
    int num_blocks_ = 0;
    bool stop_ = false;
    void (*run_block_)(const void*, int) = nullptr;
    const void* job_ = nullptr;
};

}  // namespace binnet
