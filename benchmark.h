//
// Created by fbi168 on 01/11/26.
//

#ifndef SLIC_BENCHMARK_H
#define SLIC_BENCHMARK_H
#include "slic.h"
#include <vector>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <sstream>
#include <iomanip>
#include <numeric>

struct Stats {
    double mean = 0, std = 0, min = 0, max = 0, median = 0;
};

Stats compute_stats(std::vector<double> v);

std::vector<std::vector<double>> collect_samples(
        std::vector<double> (*separated)(const cv::Mat&, const int&, ConnectivityWorkspace&),
        double (*total)(const cv::Mat&, const int&, ConnectivityWorkspace&),
        const cv::Mat& img, int K, int RUNS);

std::vector<double> get_time_SLIC_sequential_separated(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
double              get_time_SLIC_sequential(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
std::vector<double> get_time_SLIC_parallel_separated(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
double              get_time_SLIC_parallel(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
std::vector<double> get_time_SLIC_soa_separated(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);
double              get_time_SLIC_soa(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws);

std::string mean_std(const Stats& s);
int count_different(const std::vector<int>& a, const std::vector<int>& b);
int count_boundary_differences(const std::vector<int>& a, const std::vector<int>& b,
                               int width, int height);
#endif //SLIC_BENCHMARK_H