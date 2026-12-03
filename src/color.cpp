//
// Colour conversion from BGR (OpenCV) to CIELAB, in the AoS and SoA layouts.
//

#include <cmath>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include "slic.h"

static float srgb_to_linear(unsigned char v) {
    float c = v / 255.0f;
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

static float lab_f(float t) {
    return t > 0.008856f ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f;
}

void rgb2lab(unsigned char R, unsigned char G, unsigned char B,
             float& L, float& a, float& b) {
    float r = srgb_to_linear(R);
    float g = srgb_to_linear(G);
    float bl = srgb_to_linear(B);

    float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * bl) / 0.95047f;
    float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * bl) / 1.00000f;
    float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * bl) / 1.08883f;

    // 3. XYZ -> Lab
    float fx = lab_f(X);
    float fy = lab_f(Y);
    float fz = lab_f(Z);

    L = 116.0f * fy - 16.0f;
    a = 500.0f * (fx - fy);
    b = 200.0f * (fy - fz);
}

cv::Mat bgr2lab(const cv::Mat& img) {
    cv::Mat lab(img.rows, img.cols, CV_32FC3);

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {
            cv::Vec3b p = img.at<cv::Vec3b>(y, x);
            float L, a, b;
            rgb2lab(p[2], p[1], p[0], L, a, b);
            lab.at<cv::Vec3f>(y, x) = cv::Vec3f(L, a, b);
        }
    }
    return lab;
}

cv::Mat bgr2lab_parallel(const cv::Mat& img) {
    cv::Mat lab(img.rows, img.cols, CV_32FC3);

    #pragma omp parallel for default(none) shared(img, lab)
    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {
            cv::Vec3b p = img.at<cv::Vec3b>(y, x);
            float L, a, b;
            rgb2lab(p[2], p[1], p[0], L, a, b);
            lab.at<cv::Vec3f>(y, x) = cv::Vec3f(L, a, b);
        }
    }
    return lab;
}

LabImage bgr2lab_soa(const cv::Mat& img) {
    LabImage lab(img.cols, img.rows);

    #pragma omp parallel for default(none) shared(img, lab)
    for (int y = 0; y < img.rows; y++) {
        const cv::Vec3b* row = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < img.cols; x++) {
            int idx = y * img.cols + x;
            rgb2lab(row[x][2], row[x][1], row[x][0], lab.L[idx], lab.A[idx], lab.B[idx]);
        }
    }
    return lab;
}
