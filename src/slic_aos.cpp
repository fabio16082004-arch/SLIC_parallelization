//
// Parallel version of SLIC with the image in AoS layout (cv::Mat):
// loop inversion over the tiles of the grid of centres.
//

#include <cmath>
#include <limits>
#include <algorithm>
#include <vector>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include "slic.h"
#include "slic_internal.h"

std::vector<int> find_clusters_aos(const cv::Mat& lab, const int &K, const int &m) {
    std::vector<Pixel> centers = initialize_centers(lab, K);

    int width = lab.cols, height = lab.rows;
    int N = width * height;
    int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(N) / K)));
    int Kc = static_cast<int>(centers.size());

    int cols = static_cast<int>(std::lround(static_cast<double>(width)  / S));
    int rows = static_cast<int>(std::lround(static_cast<double>(height) / S));
    int n_cells = cols * rows;

    double stepX = static_cast<double>(width)  / cols;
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
    int    *count = count_vec.data();

       #pragma omp parallel default(none) \
            shared(lab, centers, label, sum_l, sum_a, sum_b, sum_x, sum_y, count, \
                   cell_start, cell_centers, cell_counts, cursor) \
            firstprivate(width, height, S, Kc, rows, cols, n_cells, stepX, stepY, w)
    {
        std::vector<int>    candidate_centers;
        std::vector<double> tile_dist;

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

            #pragma omp for collapse(2) schedule(runtime) \
                    reduction(+: sum_l[0:Kc], sum_a[0:Kc], sum_b[0:Kc], \
                                 sum_x[0:Kc], sum_y[0:Kc], count[0:Kc])
            for (int gj = 0; gj < rows; gj++) {
                for (int gi = 0; gi < cols; gi++) {

                    int x_begin = static_cast<int>(std::ceil(gi * stepX));
                    int x_end = (gi == cols - 1) ? width  : static_cast<int>(std::ceil((gi + 1) * stepX));
                    int y_begin = static_cast<int>(std::ceil(gj * stepY));
                    int y_end = (gj == rows - 1) ? height : static_cast<int>(std::ceil((gj + 1) * stepY));
                    int tw = x_end - x_begin, th = y_end - y_begin;

                    candidate_centers.clear();
                    for (int nj = std::max(0, gj - 2); nj <= std::min(gj + 2, rows - 1); nj++) {
                        for (int ni = std::max(0, gi - 2); ni <= std::min(gi + 2, cols - 1); ni++) {
                            int cell = nj * cols + ni;
                            for (int t = cell_start[cell]; t < cell_start[cell + 1]; t++)
                                candidate_centers.push_back(cell_centers[t]);
                        }
                    }
                    std::sort(candidate_centers.begin(), candidate_centers.end());

                    tile_dist.assign(static_cast<size_t>(tw) * th, std::numeric_limits<double>::max());
                    for (int y0 = y_begin; y0 < y_end; y0++)
                        for (int x0 = x_begin; x0 < x_end; x0++)
                            label[y0 * width + x0] = -1;

                    for (int k : candidate_centers) {
                        const Pixel& c = centers[k];
                        int cx = static_cast<int>(c.x), cy = static_cast<int>(c.y);

                        int xa = std::max(x_begin, cx - S);
                        int xb = std::min(x_end - 1, cx + S);
                        int ya = std::max(y_begin, cy - S);
                        int yb = std::min(y_end - 1, cy + S);
                        if (xa > xb || ya > yb) continue;

                        for (int y0 = ya; y0 <= yb; y0++) {
                            for (int x0 = xa; x0 <= xb; x0++) {
                                cv::Vec3f p = lab.at<cv::Vec3f>(y0, x0);

                                double dl = p[0] - c.l, da = p[1] - c.a, db = p[2] - c.b;
                                double d_lab = std::sqrt(dl*dl + da*da + db*db);

                                double dx = x0 - c.x, dy = y0 - c.y;
                                double d_xy = std::sqrt(dx*dx + dy*dy);

                                double D = d_lab + w * d_xy;

                                int tidx = (y0 - y_begin) * tw + (x0 - x_begin);
                                if (D < tile_dist[tidx]) {
                                    tile_dist[tidx] = D;
                                    label[y0 * width + x0] = k;
                                }
                            }
                        }
                    }

                    for (int y0 = y_begin; y0 < y_end; y0++) {
                        for (int x0 = x_begin; x0 < x_end; x0++) {
                            int k = label[y0 * width + x0];
                            if (k < 0) continue;

                            cv::Vec3f p = lab.at<cv::Vec3f>(y0, x0);
                            sum_l[k] += p[0];
                            sum_a[k] += p[1];
                            sum_b[k] += p[2];
                            sum_x[k] += x0;
                            sum_y[k] += y0;
                            count[k]++;
                        }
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
    }

    return label;
}

std::vector<int> SLIC_parallel_aos(const cv::Mat& lab, const int &K) {
    std::vector<int> labels = find_clusters_aos(lab, K);
    std::vector<int> new_labels = enforce_connectivity_floodfill(lab.cols, lab.rows, labels, K);
    return new_labels;
}
