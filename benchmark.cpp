//
// Created by fbi168 on 01/11/26.
//
#include "benchmark.h"
#include <cmath>
#include <algorithm>

Stats compute_stats(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;

    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.max = v.back();
    s.median = v[v.size() / 2];
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();

    double sq = 0.0;
    for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.std = (v.size() > 1) ? std::sqrt(sq / (v.size() - 1)) : 0.0;
    return s;
}

std::vector<std::vector<double>> collect_samples(
        std::vector<double> (*separated)(const cv::Mat&, const int&, ConnectivityWorkspace&),
        double (*total)(const cv::Mat&, const int&, ConnectivityWorkspace&),
        const cv::Mat& img, int K, int RUNS) {

    ConnectivityWorkspace ws;
    separated(img, K, ws);
    total(img, K, ws);

    std::vector<std::vector<double>> samples(4);
    for (int r = 0; r < RUNS; r++) {
        samples[3].push_back(total(img, K, ws));
        std::vector<double> app = separated(img, K, ws);
        for (int j = 0; j < 3; j++)
            samples[j].push_back(app[j]);
    }
    return samples;
}


std::vector<double> get_time_SLIC_sequential_separated(const cv::Mat& img, const int &K,
                                                       ConnectivityWorkspace&) {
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

double get_time_SLIC_sequential(const cv::Mat& img, const int &K, ConnectivityWorkspace&) {
    cv::Mat lab = bgr2lab(img);

    auto t0 = std::chrono::steady_clock::now();
    SLIC_sequential(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<double> get_time_SLIC_parallel_separated(const cv::Mat& img, const int &K,
                                                     ConnectivityWorkspace&) {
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

double get_time_SLIC_parallel(const cv::Mat& img, const int &K, ConnectivityWorkspace&) {
    cv::Mat lab = bgr2lab_parallel(img);

    auto t0 = std::chrono::steady_clock::now();
    SLIC_parallel(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<double> get_time_SLIC_soa_separated(const cv::Mat& img, const int &K,
                                                ConnectivityWorkspace& ws) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    LabImage lab = bgr2lab_soa(img);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_parallel_soa(lab, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> new_labels = reassign_labels_parallel(lab.width, lab.height, labels, K, ws);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_SLIC_soa(const cv::Mat& img, const int &K, ConnectivityWorkspace& ws) {
    LabImage lab = bgr2lab_soa(img);

    auto t0 = std::chrono::steady_clock::now();
    SLIC_parallel_soa(lab, K, ws);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string mean_std(const Stats& s) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2) << s.mean << " ± " << s.std;
    return os.str();
}