//
// Alternative synchronization strategies for the update of the centres (SoA),
// compared with the reduction in the report.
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

std::vector<int> find_clusters_soa_atomic(const LabImage& lab, const int &K, const int &m) {
    std::vector<Pixel> centers = initialize_centers_soa(lab, K);

    int width = lab.width, height = lab.height;
    int N = width * height;
    int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(N) / K)));
    int Kc = static_cast<int>(centers.size());
    int cols = static_cast<int>(std::lround(static_cast<double>(width)  / S));
    int rows = static_cast<int>(std::lround(static_cast<double>(height) / S));
    int n_cells = cols * rows;
    double stepX = static_cast<double>(width)  / cols;
    double stepY = static_cast<double>(height) / rows;
    float w = static_cast<float>(m) / S;

    std::vector<int> label(N, -1);
    std::vector<int> cell_counts(n_cells, 0), cell_start(n_cells + 1, 0);
    std::vector<int> cursor(n_cells + 1, 0), cell_centers(Kc);

    std::vector<double> sum_l_vec(Kc), sum_a_vec(Kc), sum_b_vec(Kc), sum_x_vec(Kc), sum_y_vec(Kc);
    std::vector<int> count_vec(Kc);
    double *sum_l = sum_l_vec.data(), *sum_a = sum_a_vec.data(), *sum_b = sum_b_vec.data();
    double *sum_x = sum_x_vec.data(), *sum_y = sum_y_vec.data();
    int *count = count_vec.data();
    int *lab_out = label.data();

    #pragma omp parallel default(none) \
            shared(lab, centers, lab_out, sum_l, sum_a, sum_b, sum_x, sum_y, count, \
                   cell_start, cell_centers, cell_counts, cursor) \
            firstprivate(width, height, S, Kc, rows, cols, n_cells, stepX, stepY, w)
    {
        std::vector<int> candidate_centers, tile_lab;
        std::vector<float> tile_dist;
        std::vector<double> ls_l, ls_a, ls_b, ls_x, ls_y;
        std::vector<int> ls_n;
        int x_begin, x_end, y_begin, y_end;

        for (int i = 0; i < 10; i++) {

            #pragma omp single
            {
                rebuild_cell_map(centers, Kc, cols, n_cells, stepX, stepY,
                                 cell_counts, cell_start, cursor, cell_centers);

                reset_sums(Kc, sum_l, sum_a, sum_b, sum_x, sum_y, count);
            }

            #pragma omp for collapse(2) schedule(runtime)
            for (int gj = 0; gj < rows; gj++) {
                for (int gi = 0; gi < cols; gi++) {
                    assign_tile(lab, centers, cell_start, cell_centers, gi, gj, rows, cols,
                                width, height, S, stepX, stepY, w, lab_out,
                                candidate_centers, tile_dist, tile_lab,
                                x_begin, x_end, y_begin, y_end);

                    int nc = static_cast<int>(candidate_centers.size());
                    accumulate_tile_local(lab, tile_lab, nc, x_begin, x_end, y_begin, y_end,
                                          ls_l, ls_a, ls_b, ls_x, ls_y, ls_n);

                    for (int ci = 0; ci < nc; ci++) {
                        if (ls_n[ci] == 0) continue;
                        int k = candidate_centers[ci];
                        #pragma omp atomic
                        sum_l[k] += ls_l[ci];
                        #pragma omp atomic
                        sum_a[k] += ls_a[ci];
                        #pragma omp atomic
                        sum_b[k] += ls_b[ci];
                        #pragma omp atomic
                        sum_x[k] += ls_x[ci];
                        #pragma omp atomic
                        sum_y[k] += ls_y[ci];
                        #pragma omp atomic
                        count[k] += ls_n[ci];
                    }
                }
            }
            #pragma omp for
            for (int k = 0; k < Kc; k++) {
                if (count[k] == 0) continue;
                centers[k].l = sum_l[k] / count[k];
                centers[k].a = sum_a[k] / count[k];
                centers[k].b = sum_b[k] / count[k];
                centers[k].x = sum_x[k] / count[k];
                centers[k].y = sum_y[k] / count[k];
            }
        }
    }
    return label;
}

std::vector<int> find_clusters_soa_critical(const LabImage& lab, const int &K, const int &m) {
    std::vector<Pixel> centers = initialize_centers_soa(lab, K);

    int width = lab.width, height = lab.height;
    int N = width * height;
    int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(N) / K)));
    int Kc = static_cast<int>(centers.size());
    int cols = static_cast<int>(std::lround(static_cast<double>(width)  / S));
    int rows = static_cast<int>(std::lround(static_cast<double>(height) / S));
    int n_cells = cols * rows;
    double stepX = static_cast<double>(width)  / cols;
    double stepY = static_cast<double>(height) / rows;
    float w = static_cast<float>(m) / S;

    std::vector<int> label(N, -1);
    std::vector<int> cell_counts(n_cells, 0), cell_start(n_cells + 1, 0);
    std::vector<int> cursor(n_cells + 1, 0), cell_centers(Kc);

    std::vector<double> sum_l_vec(Kc), sum_a_vec(Kc), sum_b_vec(Kc), sum_x_vec(Kc), sum_y_vec(Kc);
    std::vector<int> count_vec(Kc);
    double *sum_l = sum_l_vec.data(), *sum_a = sum_a_vec.data(), *sum_b = sum_b_vec.data();
    double *sum_x = sum_x_vec.data(), *sum_y = sum_y_vec.data();
    int *count = count_vec.data();
    int *lab_out = label.data();

    #pragma omp parallel default(none) \
            shared(lab, centers, lab_out, sum_l, sum_a, sum_b, sum_x, sum_y, count, \
                   cell_start, cell_centers, cell_counts, cursor) \
            firstprivate(width, height, S, Kc, rows, cols, n_cells, stepX, stepY, w)
    {
        std::vector<int> candidate_centers, tile_lab;
        std::vector<float> tile_dist;
        std::vector<double> ls_l, ls_a, ls_b, ls_x, ls_y;
        std::vector<int> ls_n;
        int x_begin, x_end, y_begin, y_end;

        for (int i = 0; i < 10; i++) {

            #pragma omp single
            {
                rebuild_cell_map(centers, Kc, cols, n_cells, stepX, stepY,
                                 cell_counts, cell_start, cursor, cell_centers);
                reset_sums(Kc, sum_l, sum_a, sum_b, sum_x, sum_y, count);
            }

            #pragma omp for collapse(2) schedule(runtime)
            for (int gj = 0; gj < rows; gj++) {
                for (int gi = 0; gi < cols; gi++) {
                    assign_tile(lab, centers, cell_start, cell_centers, gi, gj, rows, cols,
                                width, height, S, stepX, stepY, w, lab_out,
                                candidate_centers, tile_dist, tile_lab,
                                x_begin, x_end, y_begin, y_end);
                    accumulate_tile_local(lab, tile_lab, static_cast<int>(candidate_centers.size()),
                                          x_begin, x_end, y_begin, y_end,
                                          ls_l, ls_a, ls_b, ls_x, ls_y, ls_n);

                    #pragma omp critical(slic_sums)
                    flush_local_sums(candidate_centers, ls_l, ls_a, ls_b, ls_x, ls_y, ls_n,
                                     sum_l, sum_a, sum_b, sum_x, sum_y, count);
                }
            }

            #pragma omp for
            for (int k = 0; k < Kc; k++) {
                if (count[k] == 0) continue;
                centers[k].l = sum_l[k] / count[k];
                centers[k].a = sum_a[k] / count[k];
                centers[k].b = sum_b[k] / count[k];
                centers[k].x = sum_x[k] / count[k];
                centers[k].y = sum_y[k] / count[k];
            }
        }
    }
    return label;
}