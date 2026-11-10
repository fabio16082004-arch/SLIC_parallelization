#include "slic.h"
#include "benchmark.h"
#include <omp.h>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <functional>
#include <chrono>
#include <algorithm>
#include <vector>
#include <string>
#include <cmath>
#include <numeric>


std::vector<double> get_time_SLIC_sequential_separated(const cv::Mat& img, const int &K) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    cv::Mat lab = bgr2lab(img);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters(lab, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> new_labels = reassign_labels(lab.cols, lab.rows, labels, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_SLIC_sequential(const cv::Mat& img, const int &K) {
    cv::Mat lab = bgr2lab(img);

    auto t0 = std::chrono::steady_clock::now();
    SLIC_sequential(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<double> get_time_SLIC_parallel_separated(const cv::Mat& img, const int &K) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    cv::Mat lab = bgr2lab_parallel(img);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_parallel(lab, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> new_labels = reassign_labels(lab.cols, lab.rows, labels, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_SLIC_parallel(const cv::Mat& img, const int &K) {
    cv::Mat lab = bgr2lab_parallel(img);

    auto t0 = std::chrono::steady_clock::now();
    SLIC_parallel(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string mean_std(const Stats& s) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2) << s.mean << " ± " << s.std;
    return os.str();
}

int main() {
    const std::string base = PROJECT_DIR;
    const std::string img_name = "22090";
    const std::string path = base + "/archive/images/train/" + img_name + ".jpg";
    const int K = 500;
    const int RUNS = 10;
    const int MAX_THREADS = 16;

    cv::Mat img = cv::imread(path);
    if (img.empty()) {
        std::cerr << "Image not found in path: " << path << "\n";
        return 1;
    }

    const std::vector<std::string> names = { "bgr2lab", "find_clusters", "reassign_labels", "core total" };

    std::vector<std::vector<double>> seq_samples =
            collect_samples(get_time_SLIC_sequential_separated, get_time_SLIC_sequential, img, K, RUNS);

    std::vector<Stats> seq(4);
    for (int j = 0; j < 4; j++)
        seq[j] = compute_stats(seq_samples[j]);

    std::filesystem::create_directories(base + "/output");
    std::ofstream csv(base + "/output/scaling_" + img_name + "_K" + std::to_string(K) + ".csv");
    csv << "version,threads,phase,mean_ms,std_ms,min_ms,max_ms,median_ms,speedup\n";

    for (int j = 0; j < 4; j++)
        csv << "seq,1," << names[j] << "," << seq[j].mean << "," << seq[j].std << ","
            << seq[j].min << "," << seq[j].max << "," << seq[j].median << ",1\n";

    const int w_name = 17, w_ms = 17, w_mm = 9, w_s = 10;
    const std::string line(w_name + 2 * w_ms + 2 * w_mm + w_s, '-');

    for (int n_threads = 1; n_threads <= MAX_THREADS; n_threads *= 2) {
        omp_set_num_threads(n_threads);

        std::vector<std::vector<double>> par_samples =
                collect_samples(get_time_SLIC_parallel_separated, get_time_SLIC_parallel, img, K, RUNS);

        std::vector<Stats> par(4);
        for (int j = 0; j < 4; j++)
            par[j] = compute_stats(par_samples[j]);

        std::cout << "\n===== " << RUNS << " RUNS USING " << n_threads << " THREADS =====\n";
        std::cout << "Image: " << img_name << " (" << img.cols << " x " << img.rows
                  << "),  K = " << K << ",  times in ms (mean ± std)\n\n";

        std::cout << std::left  << std::setw(w_name) << "function"
                  << std::right << std::setw(w_ms) << "sequential"
                  << std::setw(w_ms) << "parallel"
                  << std::setw(w_mm) << "par min"
                  << std::setw(w_mm) << "par max"
                  << std::setw(w_s)  << "speed-up" << "\n";
        std::cout << line << "\n";

        std::cout << std::fixed << std::setprecision(2);
        for (int j = 0; j < 4; j++) {
            if (j == 3) std::cout << line << "\n";
            double speedup = seq[j].mean / par[j].mean;

            std::cout << std::left  << std::setw(w_name) << names[j]
                      << std::right << std::setw(w_ms) << mean_std(seq[j])
                      << std::setw(w_ms) << mean_std(par[j])
                      << std::setw(w_mm) << par[j].min
                      << std::setw(w_mm) << par[j].max
                      << std::setw(w_s - 1) << speedup << "x" << "\n";

            csv << "par," << n_threads << "," << names[j] << "," << par[j].mean << ","
                << par[j].std << "," << par[j].min << "," << par[j].max << ","
                << par[j].median << "," << speedup << "\n";
        }
    }

    std::cout << "\nResults saved in " << base << "/output/\n";
    return 0;
}