//
// Loading of the datasets: BSDS500 and DIV2K.
//

#ifndef SLIC_DATASETS_H
#define SLIC_DATASETS_H

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

// BSDS500 images (.jpg) of the given splits, e.g. {"train", "val"}, in sorted order.
std::vector<cv::Mat> load_images(const std::string& base, const std::vector<std::string>& splits);

// First max_n .png images of a directory, in sorted order (DIV2K).
std::vector<cv::Mat> load_png_images(const std::string& dir, size_t max_n);

// Rotates portrait images to landscape and crops all images to the smallest common size.
std::vector<cv::Mat> crop_to_common_size(const std::vector<cv::Mat>& images);

// Downscales the images so that they keep the given fraction of their pixels.
std::vector<cv::Mat> downscale_images(const std::vector<cv::Mat>& images, double pixel_fraction);

#endif // SLIC_DATASETS_H
