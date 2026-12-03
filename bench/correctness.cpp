//
// Correctness checks of the parallel versions against the sequential one.
//

#include <iostream>
#include <iomanip>
#include <algorithm>
#include "slic.h"
#include "correctness.h"

int count_boundary_differences(const std::vector<int>& a, const std::vector<int>& b,
                               int width, int height) {
    int diff = 0;
    for (int y = 0; y < height - 1; y++)
        for (int x = 0; x < width - 1; x++) {
            int i = y * width + x;
            bool border_a = a[i] != a[i + 1] || a[i] != a[i + width];
            bool border_b = b[i] != b[i + 1] || b[i] != b[i + width];
            if (border_a != border_b) diff++;
        }
    return diff;
}

int count_different(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) return -1;
    int diff = 0;
    for (size_t i = 0; i < a.size(); i++)
        if (a[i] != b[i]) diff++;
    return diff;
}

bool check_dataset(const std::vector<cv::Mat>& images, int K) {
    const double TOL = 0.5;
    long long n_pixels = 0, diff_aos = 0, diff_soa = 0;
    double worst_aos = 0.0, worst_soa = 0.0;

    ConnectivityWorkspace ws;
    for (const cv::Mat& img : images) {
        cv::Mat  lab_aos = bgr2lab(img);
        LabImage lab_soa = bgr2lab_soa(img);
        int W = img.cols, H = img.rows, N = W * H;

        std::vector<int> l_seq = SLIC_sequential(lab_aos, K);
        std::vector<int> l_aos = SLIC_parallel_aos(lab_aos, K);
        std::vector<int> l_soa = SLIC_parallel_soa(lab_soa, K, ws);

        int da = count_boundary_differences(l_seq, l_aos, W, H);
        int ds = count_boundary_differences(l_seq, l_soa, W, H);

        n_pixels += N;
        diff_aos += da;
        diff_soa += ds;
        worst_aos = std::max(worst_aos, 100.0 * da / N);
        worst_soa = std::max(worst_soa, 100.0 * ds / N);
    }

    std::cout << "===== CORRECTNESS on " << images.size() << " images (boundary pixels) =====\n"
              << std::fixed << std::setprecision(4)
              << "AoS: " << diff_aos << " different boundary pixels in total ("
              << 100.0 * diff_aos / n_pixels << "%), worst image " << worst_aos << "%\n"
              << "SoA: " << diff_soa << " different boundary pixels in total ("
              << 100.0 * diff_soa / n_pixels << "%), worst image " << worst_soa << "%\n\n";

    return worst_aos < TOL && worst_soa < TOL;
}
