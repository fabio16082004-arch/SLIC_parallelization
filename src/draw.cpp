//
// Visualization: draws the superpixel boundaries on the image.
//

#include <opencv2/opencv.hpp>
#include "slic.h"

cv::Mat draw_boundaries(const cv::Mat& img, const std::vector<int>& labels) {
    cv::Mat out = img.clone();
    int W = img.cols, H = img.rows;
    for (int y = 0; y < H - 1; y++) {
        for (int x = 0; x < W - 1; x++) {
            int l = labels[y * W + x];
            if (l != labels[y * W + x + 1] || l != labels[(y + 1) * W + x])
                out.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 255);
        }
    }
    return out;
}
