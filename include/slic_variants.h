//
// Experimental variants, used only to compare design choices in the report.
// The final implementation is SLIC_parallel_soa (slic.h).
//

#ifndef SLIC_SLIC_VARIANTS_H
#define SLIC_SLIC_VARIANTS_H

#include "slic.h"

// ---- parallelization strategies of the assignment loop, AoS (variants_strategy.cpp) ----
// Parallel loop over the pixels of each window: one barrier per centre.
std::vector<int> find_clusters_aos_inner_loop(const cv::Mat& lab, const int& K, const int& m = 10);
// Parallel loop over the pixels: each pixel searches its candidate centres.
std::vector<int> find_clusters_aos_per_pixel(const cv::Mat& lab, const int& K, const int& m = 10);

// ---- synchronization of the centre update, SoA ----
std::vector<int> find_clusters_soa_reduction(const LabImage& lab, const int& K, const int& m);    // slic_soa.cpp
std::vector<int> find_clusters_soa_atomic(const LabImage& lab, const int& K, const int& m);       // variants_sync.cpp
std::vector<int> find_clusters_soa_critical(const LabImage& lab, const int& K, const int& m);     // variants_sync.cpp
#endif // SLIC_SLIC_VARIANTS_H
