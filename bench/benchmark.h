//
// Timing functions and statistics used by the experiments.
// All the timing functions share the same signature, so that they can be passed
// to the same sampling functions. The workspace is used only by the versions
// whose connectivity step is the parallel union-find.
//

#ifndef SLIC_BENCHMARK_H
#define SLIC_BENCHMARK_H

#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include "slic.h"

struct Stats {
    double mean = 0, std = 0, min = 0, max = 0, median = 0;
};

Stats compute_stats(std::vector<double> v);
std::string mean_std(const Stats& s);

// "_separated": times of the phases {bgr2lab, find_clusters, connectivity}, in ms.
// Otherwise: time of the core (clustering + connectivity), in ms.
std::vector<double> get_time_sequential_separated(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
double get_time_sequential(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
std::vector<double> get_time_aos_separated(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
double get_time_aos(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
std::vector<double> get_time_soa_separated(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
double get_time_soa(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);

// SoA clustering with the sequential flood fill or with the parallel union-find,
// used only by the connectivity experiment.
std::vector<double> get_time_soa_floodfill_separated(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
double get_time_soa_floodfill(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
std::vector<double> get_time_soa_unionfind_separated(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
double get_time_soa_unionfind(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);

#endif // SLIC_BENCHMARK_H
