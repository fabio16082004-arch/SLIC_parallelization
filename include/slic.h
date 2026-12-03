//
// Public interface of the SLIC library: data types and the three versions
// of the algorithm (sequential, parallel AoS, parallel SoA).
//

#ifndef SLIC_SLIC_H
#define SLIC_SLIC_H

#include <vector>
#include <opencv2/opencv.hpp>

struct Pixel {
    float l = 0, a = 0, b = 0;
    float x = 0, y = 0;

    Pixel() = default;
    Pixel(float l, float a, float b, float x, float y) : l(l), a(a), b(b), x(x), y(y) {}
};

struct LabImage {
    int width = 0, height = 0;
    std::vector<float> L, A, B;

    LabImage() = default;
    LabImage(int w, int h) : width(w), height(h), L(w * h), A(w * h), B(w * h) {}

    const float* L_row(int y) const { return L.data() + y * width; }
    const float* A_row(int y) const { return A.data() + y * width; }
    const float* B_row(int y) const { return B.data() + y * width; }
};


struct ConnectivityWorkspace {
    std::vector<int> parent;
    std::vector<int> root;
    std::vector<int> comp_size;
    std::vector<int> final_lab;
};

void rgb2lab(unsigned char R, unsigned char G, unsigned char B, float& L, float& a, float& b);
cv::Mat  bgr2lab(const cv::Mat& img);
cv::Mat  bgr2lab_parallel(const cv::Mat& img);
LabImage bgr2lab_soa(const cv::Mat& img);

cv::Mat draw_boundaries(const cv::Mat& img, const std::vector<int>& labels);

std::vector<int> enforce_connectivity_floodfill(int width, int height,
                                                const std::vector<int>& labels, const int& K);
std::vector<int> enforce_connectivity_unionfind(int width, int height,
                                                const std::vector<int>& labels, const int& K,
                                                ConnectivityWorkspace& ws);

std::vector<int> find_clusters(const cv::Mat& lab, const int& K, const int& m = 10);
std::vector<int> SLIC_sequential(const cv::Mat& lab, const int& K);

std::vector<int> find_clusters_aos(const cv::Mat& lab, const int& K, const int& m = 10);
std::vector<int> SLIC_parallel_aos(const cv::Mat& lab, const int& K);

std::vector<int> find_clusters_soa(const LabImage& lab, const int& K, const int& m = 10);
std::vector<int> SLIC_parallel_soa(const LabImage& lab, const int& K);
std::vector<int> SLIC_parallel_soa(const LabImage& lab, const int& K, ConnectivityWorkspace& ws);

#endif // SLIC_SLIC_H
