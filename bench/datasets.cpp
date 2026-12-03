//
// Loading of the datasets: BSDS500 and DIV2K.
//

#include <filesystem>
#include <algorithm>
#include <climits>
#include <cmath>
#include "datasets.h"

namespace fs = std::filesystem;

std::vector<cv::Mat> load_images(const std::string& base, const std::vector<std::string>& splits) {
    std::vector<fs::path> paths;
    for (const std::string& split : splits)
        for (const auto& entry : fs::directory_iterator(base + "/archive/images/" + split))
            if (entry.path().extension() == ".jpg")
                paths.push_back(entry.path());
    std::sort(paths.begin(), paths.end());

    std::vector<cv::Mat> images;
    for (const fs::path& p : paths) {
        cv::Mat img = cv::imread(p.string());
        if (!img.empty()) images.push_back(img);
    }
    return images;
}

std::vector<cv::Mat> load_png_images(const std::string& dir, size_t max_n) {
    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(dir))
        if (entry.path().extension() == ".png")
            paths.push_back(entry.path());
    std::sort(paths.begin(), paths.end());
    if (paths.size() > max_n) paths.resize(max_n);

    std::vector<cv::Mat> images;
    for (const fs::path& p : paths) {
        cv::Mat img = cv::imread(p.string());
        if (!img.empty()) images.push_back(img);
    }
    return images;
}

static cv::Mat to_landscape(const cv::Mat& img) {
    if (img.rows <= img.cols) return img;
    cv::Mat r;
    cv::rotate(img, r, cv::ROTATE_90_CLOCKWISE);
    return r;
}

std::vector<cv::Mat> crop_to_common_size(const std::vector<cv::Mat>& images) {
    std::vector<cv::Mat> land;
    int min_w = INT_MAX, min_h = INT_MAX;
    for (const cv::Mat& img : images) {
        cv::Mat l = to_landscape(img);
        min_w = std::min(min_w, l.cols);
        min_h = std::min(min_h, l.rows);
        land.push_back(l);
    }

    std::vector<cv::Mat> out;
    for (const cv::Mat& l : land) {
        int x = (l.cols - min_w) / 2, y = (l.rows - min_h) / 2;
        out.push_back(l(cv::Rect(x, y, min_w, min_h)).clone());
    }
    return out;
}

std::vector<cv::Mat> downscale_images(const std::vector<cv::Mat>& images, double pixel_fraction) {
    if (pixel_fraction >= 1.0) return images;
    double side = std::sqrt(pixel_fraction);
    std::vector<cv::Mat> out;
    for (const cv::Mat& img : images) {
        cv::Mat r;
        cv::resize(img, r, cv::Size(), side, side, cv::INTER_AREA);
        out.push_back(r);
    }
    return out;
}
