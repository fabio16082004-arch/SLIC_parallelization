//
// Correctness checks of the parallel versions against the sequential one.
//

#ifndef SLIC_CORRECTNESS_H
#define SLIC_CORRECTNESS_H

#include <vector>
#include <opencv2/opencv.hpp>

// Number of pixels on which two segmentations disagree about the presence of a
// boundary (label different from the right or lower neighbour).
int count_boundary_differences(const std::vector<int>& a, const std::vector<int>& b,
                               int width, int height);

// Number of pixels with a different label (exact comparison).
int count_different(const std::vector<int>& a, const std::vector<int>& b);

// Compares the whole pipeline of the AoS and SoA versions with the sequential one
// on every image; true if the worst image differs in less than 0.5% of its pixels.
bool check_dataset(const std::vector<cv::Mat>& images, int K);

#endif // SLIC_CORRECTNESS_H
