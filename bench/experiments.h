//
// Experiments of the report. Each one writes its results to a CSV file.
//

#ifndef SLIC_EXPERIMENTS_H
#define SLIC_EXPERIMENTS_H

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

// Strong scaling of the sequential, AoS and SoA versions (wall and CPU time).
void run_scaling(const std::vector<cv::Mat>& images, int K, int RUNS,
                 const std::vector<int>& thread_counts, const std::string& csv_path);

// find_clusters with every schedule (static, dynamic, guided) and chunk size.
void run_scheduling(const std::vector<cv::Mat>& images, int K, int RUNS,
                    const std::vector<int>& thread_counts, const std::string& csv_path);

// Synchronization of the centre update: reduction, atomic, critical, atomic per pixel.
void run_sync(const std::vector<cv::Mat>& images, int K, int RUNS,
              const std::vector<int>& thread_counts, const std::string& csv_path);

// find_clusters with the current build (SIMD_MODE native or none).
void run_vectorization(const std::vector<cv::Mat>& images, int K, int RUNS,
                       const std::vector<int>& thread_counts, const std::string& csv_path);

// Strong scaling on DIV2K at five resolutions (also used for weak scaling).
void run_div2k(const std::string& base, const std::string& out_dir, int RUNS);

// Parallel union-find versus sequential flood fill.
void run_connectivity(const std::vector<cv::Mat>& images, int K, int RUNS,
                      const std::vector<int>& thread_counts, const std::string& csv_path);

// Parallelization strategies of the assignment loop: inner loop, per pixel, per tile.
void run_strategies(const std::vector<cv::Mat>& images, const std::vector<int>& Ks, int RUNS,
                    const std::vector<int>& thread_counts, const std::string& csv_path);

#endif // SLIC_EXPERIMENTS_H
