//
// Alternative parallelization strategies of the assignment loop (AoS),
// compared with the per-tile version in the report.
//

#include <cmath>
#include <limits>
#include <algorithm>
#include <vector>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include "slic.h"
#include "slic_internal.h"
#include "slic_variants.h"

std::vector<int> find_clusters_aos_inner_loop(const cv::Mat& lab, const int &K, const int &m) {
    std::vector<Pixel> centers = initialize_centers(lab, K);

    int width = lab.cols, height = lab.rows;
    int N = width * height;
    int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(N) / K)));
    int Kc = static_cast<int>(centers.size());

    std::vector<int> label(N, -1);
    std::vector<double> dist(N);

    std::vector<double> sum_l_vec(Kc), sum_a_vec(Kc), sum_b_vec(Kc);
    std::vector<double> sum_x_vec(Kc), sum_y_vec(Kc);
    std::vector<int> count_vec(Kc);

    double *sum_l = sum_l_vec.data(), *sum_a = sum_a_vec.data(), *sum_b = sum_b_vec.data();
    double *sum_x = sum_x_vec.data(), *sum_y = sum_y_vec.data();
    int *count = count_vec.data();

    #pragma omp parallel default(none) \
            shared(lab, centers, label, dist, sum_l, sum_a, sum_b, sum_x, sum_y, count, \
                   width, height, N, S, Kc, m)
    for (int i = 0; i < 10; i++) {

        #pragma omp for
        for (int idx = 0; idx < N; idx++)
            dist[idx] = std::numeric_limits<double>::max();

        for (int k = 0; k < Kc; k++) {
            const Pixel c = centers[k];
            int cx = static_cast<int>(c.x), cy = static_cast<int>(c.y);

            int x0 = std::max(0, cx - S), x1 = std::min(width  - 1, cx + S);
            int y0 = std::max(0, cy - S), y1 = std::min(height - 1, cy + S);

            #pragma omp for
            for (int y = y0; y <= y1; y++) {
                for (int x = x0; x <= x1; x++) {
                    cv::Vec3f p = lab.at<cv::Vec3f>(y, x);

                    double dl = p[0] - c.l, da = p[1] - c.a, db = p[2] - c.b;
                    double d_lab = std::sqrt(dl*dl + da*da + db*db);

                    double dx = x - c.x, dy = y - c.y;
                    double d_xy = std::sqrt(dx*dx + dy*dy);

                    double D = d_lab + static_cast<double>(m) / S * d_xy;

                    int idx = y * width + x;
                    if (D < dist[idx]) {
                        dist[idx] = D;
                        label[idx] = k;
                    }
                }
            }
        }

        #pragma omp for
        for (int idx = 0; idx < Kc; idx++) {
            sum_l[idx] = sum_a[idx] = sum_b[idx] = sum_x[idx] = sum_y[idx] = 0.0;
            count[idx] = 0;
        }

        #pragma omp for reduction(+: sum_l[0:Kc], sum_a[0:Kc], sum_b[0:Kc], \
                                     sum_x[0:Kc], sum_y[0:Kc], count[0:Kc])
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                cv::Vec3f p = lab.at<cv::Vec3f>(y, x);
                int idx = label[y * width + x];
                if (idx < 0) continue;
                sum_l[idx] += p[0];
                sum_a[idx] += p[1];
                sum_b[idx] += p[2];
                sum_x[idx] += x;
                sum_y[idx] += y;
                count[idx]++;
            }
        }

        #pragma omp for
        for (int idx = 0; idx < Kc; idx++) {
            if (count[idx] == 0) continue;
            centers[idx].l = sum_l[idx] / count[idx];
            centers[idx].a = sum_a[idx] / count[idx];
            centers[idx].b = sum_b[idx] / count[idx];
            centers[idx].x = sum_x[idx] / count[idx];
            centers[idx].y = sum_y[idx] / count[idx];
        }
    }

    return label;
}

std::vector<int> find_clusters_aos_per_pixel(const cv::Mat& lab, const int &K, const int &m) {
    std::vector<Pixel> centers = initialize_centers(lab, K);

    int width = lab.cols, height = lab.rows;
    int N = width * height;
    int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(N) / K)));
    int Kc = static_cast<int>(centers.size());

    int cols = static_cast<int>(std::lround(static_cast<double>(width) / S));
    int rows = static_cast<int>(std::lround(static_cast<double>(height) / S));
    int n_cells = cols * rows;

    double stepX = static_cast<double>(width) / cols;
    double stepY = static_cast<double>(height) / rows;
    double w = static_cast<double>(m) / S;

    std::vector<int> label(N, -1);

    std::vector<int> cell_counts(n_cells, 0);
    std::vector<int> cell_start(n_cells + 1, 0);
    std::vector<int> cursor(n_cells + 1, 0);
    std::vector<int> cell_centers(Kc);

    std::vector<double> sum_l_vec(Kc), sum_a_vec(Kc), sum_b_vec(Kc);
    std::vector<double> sum_x_vec(Kc), sum_y_vec(Kc);
    std::vector<int> count_vec(Kc);

    double *sum_l = sum_l_vec.data(), *sum_a = sum_a_vec.data(), *sum_b = sum_b_vec.data();
    double *sum_x = sum_x_vec.data(), *sum_y = sum_y_vec.data();
    int *count = count_vec.data();

    #pragma omp parallel default(none) \
            shared(lab, centers, label, sum_l, sum_a, sum_b, sum_x, sum_y, count, \
                   cell_start, cell_centers, cell_counts, cursor) \
            firstprivate(width, height, S, Kc, rows, cols, n_cells, stepX, stepY, w)
    for (int i = 0; i < 10; i++) {

        #pragma omp single
        {
            std::fill(cell_counts.begin(), cell_counts.end(), 0);

            for (int idx = 0; idx < Kc; idx++) {
                sum_l[idx] = sum_a[idx] = sum_b[idx] = sum_x[idx] = sum_y[idx] = 0.0;
                count[idx] = 0;
            }

            for (int k = 0; k < Kc; k++) {
                const Pixel& c = centers[k];
                int ci = static_cast<int>(c.x / stepX);
                int cj = static_cast<int>(c.y / stepY);
                cell_counts[cj * cols + ci]++;
            }

            cell_start[0] = 0;
            for (int cell = 1; cell <= n_cells; cell++)
                cell_start[cell] = cell_start[cell - 1] + cell_counts[cell - 1];

            cursor = cell_start;
            for (int k = 0; k < Kc; k++) {
                const Pixel& c = centers[k];
                int ci = static_cast<int>(c.x / stepX);
                int cj = static_cast<int>(c.y / stepY);
                cell_centers[cursor[cj * cols + ci]++] = k;
            }
        }

        #pragma omp for reduction(+: sum_l[0:Kc], sum_a[0:Kc], sum_b[0:Kc], \
                                     sum_x[0:Kc], sum_y[0:Kc], count[0:Kc])
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                cv::Vec3f p = lab.at<cv::Vec3f>(y, x);

                int gi = static_cast<int>(x / stepX);
                int gj = static_cast<int>(y / stepY);

                double best = std::numeric_limits<double>::max();
                int best_k = -1;

                for (int nj = std::max(0, gj - 2); nj <= std::min(gj + 2, rows - 1); nj++) {
                    for (int ni = std::max(0, gi - 2); ni <= std::min(gi + 2, cols - 1); ni++) {
                        int cell = nj * cols + ni;

                        for (int t = cell_start[cell]; t < cell_start[cell + 1]; t++) {
                            int k = cell_centers[t];
                            const Pixel& c = centers[k];

                            int cx = static_cast<int>(c.x), cy = static_cast<int>(c.y);
                            if (x < cx - S || x > cx + S || y < cy - S || y > cy + S) continue;

                            double dl = p[0] - c.l, da = p[1] - c.a, db = p[2] - c.b;
                            double d_lab = std::sqrt(dl*dl + da*da + db*db);

                            double dx = x - c.x, dy = y - c.y;
                            double d_xy = std::sqrt(dx*dx + dy*dy);

                            double D = d_lab + w * d_xy;
                            if (D < best || (D == best && k < best_k)) {
                                best = D;
                                best_k = k;
                            }
                        }
                    }
                }

                label[y * width + x] = best_k;
                if (best_k >= 0) {
                    sum_l[best_k] += p[0];
                    sum_a[best_k] += p[1];
                    sum_b[best_k] += p[2];
                    sum_x[best_k] += x;
                    sum_y[best_k] += y;
                    count[best_k]++;
                }
            }
        }

        #pragma omp for
        for (int idx = 0; idx < Kc; idx++) {
            if (count[idx] == 0) continue;
            centers[idx].l = sum_l[idx] / count[idx];
            centers[idx].a = sum_a[idx] / count[idx];
            centers[idx].b = sum_b[idx] / count[idx];
            centers[idx].x = sum_x[idx] / count[idx];
            centers[idx].y = sum_y[idx] / count[idx];
        }
    }

    return label;
}
