//
// Timing functions and statistics used by the experiments.
//

#include <cmath>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <sstream>
#include <iomanip>
#include "slic.h"
#include "benchmark.h"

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

std::string mean_std(const Stats& s) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2) << s.mean << " ± " << s.std;
    return os.str();
}

std::vector<double> get_time_sequential_separated(const cv::Mat& img, const int &K,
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
    std::vector<int> new_labels = enforce_connectivity_floodfill(lab.cols, lab.rows, labels, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_sequential(const cv::Mat& img, const int &K, ConnectivityWorkspace&) {
    cv::Mat lab = bgr2lab(img);

    auto t0 = std::chrono::steady_clock::now();
    SLIC_sequential(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<double> get_time_aos_separated(const cv::Mat& img, const int &K,
                                                     ConnectivityWorkspace&) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    cv::Mat lab = bgr2lab_parallel(img);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_aos(lab, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> new_labels = enforce_connectivity_floodfill(lab.cols, lab.rows, labels, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_aos(const cv::Mat& img, const int &K, ConnectivityWorkspace&) {
    cv::Mat lab = bgr2lab_parallel(img);

    auto t0 = std::chrono::steady_clock::now();
    SLIC_parallel_aos(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<double> get_time_soa_separated(const cv::Mat& img, const int &K,
                                                ConnectivityWorkspace& ws) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    LabImage lab = bgr2lab_soa(img);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_soa(lab, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> new_labels = enforce_connectivity_unionfind(lab.width, lab.height, labels, K, ws);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_soa(const cv::Mat& img, const int &K, ConnectivityWorkspace& ws) {
    LabImage lab = bgr2lab_soa(img);

    auto t0 = std::chrono::steady_clock::now();
    SLIC_parallel_soa(lab, K, ws);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<double> get_time_soa_floodfill_separated(const cv::Mat& img, const int &K,
                                                          ConnectivityWorkspace&) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    LabImage lab = bgr2lab_soa(img);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_soa(lab, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> new_labels = enforce_connectivity_floodfill(lab.width, lab.height, labels, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_soa_floodfill(const cv::Mat& img, const int &K, ConnectivityWorkspace&) {
    LabImage lab = bgr2lab_soa(img);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_soa(lab, K);
    std::vector<int> new_labels = enforce_connectivity_floodfill(lab.width, lab.height, labels, K);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<double> get_time_soa_unionfind_separated(const cv::Mat& img, const int &K,
                                                      ConnectivityWorkspace& ws) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    LabImage lab = bgr2lab_soa(img);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_soa(lab, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> new_labels = enforce_connectivity_unionfind(lab.width, lab.height, labels, K, ws);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_soa_unionfind(const cv::Mat& img, const int &K, ConnectivityWorkspace& ws) {
    LabImage lab = bgr2lab_soa(img);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_soa(lab, K);
    std::vector<int> new_labels = enforce_connectivity_unionfind(lab.width, lab.height, labels, K, ws);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}
