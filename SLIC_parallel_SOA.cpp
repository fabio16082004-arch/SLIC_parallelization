//
// Created by fbi168 on 01/11/26.
//
// Versione parallela di SLIC con immagine in formato SoA e ciclo interno vettorizzato.
//

#include <cmath>
#include <limits>
#include <algorithm>
#include <vector>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include "slic.h"

#ifdef SLIC_NO_SIMD
    #define SLIC_SIMD
#else
    #define SLIC_SIMD _Pragma("omp simd")
#endif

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

double gradient_soa(const LabImage& lab, int x, int y) {
    int W = lab.width;
    int r = y * W + (x + 1), l = y * W + (x - 1);
    int d = (y + 1) * W + x, u = (y - 1) * W + x;

    float dxL = lab.L[r] - lab.L[l], dxA = lab.A[r] - lab.A[l], dxB = lab.B[r] - lab.B[l];
    float dyL = lab.L[d] - lab.L[u], dyA = lab.A[d] - lab.A[u], dyB = lab.B[d] - lab.B[u];

    float gx = dxL * dxL + dxA * dxA + dxB * dxB;
    float gy = dyL * dyL + dyA * dyA + dyB * dyB;
    return gx + gy;
}

void perturbe_center_soa(const LabImage& lab, int &x, int &y) {
    int min_x = x, min_y = y;
    double grad = gradient_soa(lab, x, y);

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            int nx = x + (i - 1);
            int ny = y + (j - 1);
            if (nx < 1 || nx > lab.width - 2 || ny < 1 || ny > lab.height - 2) continue;

            double g = gradient_soa(lab, nx, ny);
            if (g < grad) {
                min_x = nx;
                min_y = ny;
                grad = g;
            }
        }
    }
    x = min_x;
    y = min_y;
}

std::vector<Pixel> initialize_centers_soa(const LabImage& lab, const int &K) {
    int width = lab.width, height = lab.height;
    int N = width * height;
    int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(N) / K)));

    int cols = static_cast<int>(std::lround(static_cast<double>(width)  / S));
    int rows = static_cast<int>(std::lround(static_cast<double>(height) / S));

    double stepX = static_cast<double>(width)  / cols;
    double stepY = static_cast<double>(height) / rows;

    std::vector<Pixel> centers(rows * cols);

    #pragma omp parallel for default(none) shared(lab, centers, rows, cols, stepX, stepY, width)
    for (int j = 0; j < rows; j++) {
        for (int i = 0; i < cols; i++) {
            int x = static_cast<int>(stepX * (0.5 + i));
            int y = static_cast<int>(stepY * (0.5 + j));

            perturbe_center_soa(lab, x, y);

            int idx = y * width + x;
            centers[j * cols + i] = Pixel(lab.L[idx], lab.A[idx], lab.B[idx], x, y);
        }
    }
    return centers;
}


static void rebuild_cell_map(const std::vector<Pixel>& centers, int Kc, int cols, int n_cells,
                             double stepX, double stepY,
                             std::vector<int>& centers_occurrencies, std::vector<int>& cell_start,
                             std::vector<int>& cursor, std::vector<int>& cell_centers) {
    std::fill(centers_occurrencies.begin(), centers_occurrencies.end(), 0);

    for (int k = 0; k < Kc; k++) {
        int ci = static_cast<int>(centers[k].x / stepX);
        int cj = static_cast<int>(centers[k].y / stepY);
        centers_occurrencies[cj * cols + ci]++;
    }

    cell_start[0] = 0;
    for (int cell = 1; cell <= n_cells; cell++)
        cell_start[cell] = cell_start[cell - 1] + centers_occurrencies[cell - 1];

    cursor = cell_start;
    for (int k = 0; k < Kc; k++) {
        int ci = static_cast<int>(centers[k].x / stepX);
        int cj = static_cast<int>(centers[k].y / stepY);
        cell_centers[cursor[cj * cols + ci]++] = k;
    }
}


static void reset_sums(int Kc, double* sum_l, double* sum_a, double* sum_b,
                       double* sum_x, double* sum_y, int* count) {
    for (int k = 0; k < Kc; k++) {
        sum_l[k] = sum_a[k] = sum_b[k] = sum_x[k] = sum_y[k] = 0.0;
        count[k] = 0;
    }
}

static void assign_tile(const LabImage& lab, const std::vector<Pixel>& centers,
                        const std::vector<int>& cell_start, const std::vector<int>& cell_centers,
                        int gi, int gj, int rows, int cols, int width, int height, int S,
                        double stepX, double stepY, float w, int* lab_out,
                        std::vector<int>& candidate_centers, std::vector<float>& tile_dist,
                        std::vector<int>& tile_lab,
                        int& x_begin, int& x_end, int& y_begin, int& y_end) {

    x_begin = static_cast<int>(std::ceil(gi * stepX));
    x_end   = (gi == cols - 1) ? width  : static_cast<int>(std::ceil((gi + 1) * stepX));
    y_begin = static_cast<int>(std::ceil(gj * stepY));
    y_end   = (gj == rows - 1) ? height : static_cast<int>(std::ceil((gj + 1) * stepY));
    int tw = x_end - x_begin, th = y_end - y_begin;

    candidate_centers.clear();
    for (int nj = std::max(0, gj - 2); nj <= std::min(gj + 2, rows - 1); nj++)
        for (int ni = std::max(0, gi - 2); ni <= std::min(gi + 2, cols - 1); ni++) {
            int cell = nj * cols + ni;
            for (int t = cell_start[cell]; t < cell_start[cell + 1]; t++)
                candidate_centers.push_back(cell_centers[t]);
        }
    std::sort(candidate_centers.begin(), candidate_centers.end());
    int nc = static_cast<int>(candidate_centers.size());

    tile_dist.assign(static_cast<size_t>(tw) * th, std::numeric_limits<float>::max());
    tile_lab.assign(static_cast<size_t>(tw) * th, -1);

    for (int ci = 0; ci < nc; ci++) {
        const Pixel& c = centers[candidate_centers[ci]];
        int cx = static_cast<int>(c.x), cy = static_cast<int>(c.y);

        int xa = std::max(x_begin, cx - S);
        int xb = std::min(x_end - 1, cx + S);
        int ya = std::max(y_begin, cy - S);
        int yb = std::min(y_end - 1, cy + S);
        if (xa > xb || ya > yb) continue;

        const float cl = c.l, ca = c.a, cb = c.b, ccx = c.x, ccy = c.y;

        for (int y0 = ya; y0 <= yb; y0++) {
            const float* Lr = lab.L_row(y0);
            const float* Ar = lab.A_row(y0);
            const float* Br = lab.B_row(y0);
            float* dr = tile_dist.data() + (y0 - y_begin) * tw - x_begin;
            int* tl = tile_lab.data() + (y0 - y_begin) * tw - x_begin;
            const float dy = static_cast<float>(y0) - ccy;

            SLIC_SIMD
            for (int x0 = xa; x0 <= xb; x0++) {
                float dl = Lr[x0] - cl, da = Ar[x0] - ca, db = Br[x0] - cb;
                float dx = static_cast<float>(x0) - ccx;
                float D  = std::sqrt(dl*dl + da*da + db*db)
                         + w * std::sqrt(dx*dx + dy*dy);

                bool better = D < dr[x0];
                dr[x0] = better ? D  : dr[x0];
                tl[x0] = better ? ci : tl[x0];
            }
        }
    }

    for (int y0 = y_begin; y0 < y_end; y0++) {
        const int* tl = tile_lab.data() + (y0 - y_begin) * tw - x_begin;
        int* lr = lab_out + y0 * width;
        for (int x0 = x_begin; x0 < x_end; x0++)
            lr[x0] = (tl[x0] >= 0) ? candidate_centers[tl[x0]] : -1;
    }
}

static void accumulate_tile_local(const LabImage& lab, const std::vector<int>& tile_lab, int nc,
                                  int x_begin, int x_end, int y_begin, int y_end,
                                  std::vector<double>& ls_l, std::vector<double>& ls_a,
                                  std::vector<double>& ls_b, std::vector<double>& ls_x,
                                  std::vector<double>& ls_y, std::vector<int>& ls_n) {
    int tw = x_end - x_begin;
    ls_l.assign(nc, 0.0); ls_a.assign(nc, 0.0); ls_b.assign(nc, 0.0);
    ls_x.assign(nc, 0.0); ls_y.assign(nc, 0.0); ls_n.assign(nc, 0);

    for (int y0 = y_begin; y0 < y_end; y0++) {
        const float* Lr = lab.L_row(y0);
        const float* Ar = lab.A_row(y0);
        const float* Br = lab.B_row(y0);
        const int*   tl = tile_lab.data() + (y0 - y_begin) * tw - x_begin;
        for (int x0 = x_begin; x0 < x_end; x0++) {
            int ci = tl[x0];
            if (ci < 0) continue;
            ls_l[ci] += Lr[x0];
            ls_a[ci] += Ar[x0];
            ls_b[ci] += Br[x0];
            ls_x[ci] += x0;
            ls_y[ci] += y0;
            ls_n[ci]++;
        }
    }
}


static void flush_local_sums(const std::vector<int>& candidate_centers,
                             const std::vector<double>& ls_l, const std::vector<double>& ls_a,
                             const std::vector<double>& ls_b, const std::vector<double>& ls_x,
                             const std::vector<double>& ls_y, const std::vector<int>& ls_n,
                             double* sum_l, double* sum_a, double* sum_b,
                             double* sum_x, double* sum_y, int* count) {
    for (int ci = 0; ci < candidate_centers.size(); ci++) {
        if (ls_n[ci] == 0) continue;
        int k = candidate_centers[ci];
        sum_l[k] += ls_l[ci];
        sum_a[k] += ls_a[ci];
        sum_b[k] += ls_b[ci];
        sum_x[k] += ls_x[ci];
        sum_y[k] += ls_y[ci];
        count[k] += ls_n[ci];
    }
}


std::vector<int> find_clusters_soa_reduction(const LabImage& lab, const int &K, const int &m) {
    std::vector<Pixel> centers = initialize_centers_soa(lab, K);

    int width = lab.width, height = lab.height;
    int N = width * height;
    int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(N) / K)));
    int Kc = static_cast<int>(centers.size());
    int cols = static_cast<int>(std::lround(static_cast<double>(width)  / S));
    int rows = static_cast<int>(std::lround(static_cast<double>(height) / S));
    int n_cells = cols * rows;
    double stepX = static_cast<double>(width) / cols;
    double stepY = static_cast<double>(height) / rows;
    float  w = static_cast<float>(m) / S;

    std::vector<int> label(N, -1);
    std::vector<int> centers_occurrencies(n_cells, 0), cell_start(n_cells + 1, 0);
    std::vector<int> cursor(n_cells + 1, 0), cell_centers(Kc);

    std::vector<double> sum_l_vec(Kc), sum_a_vec(Kc), sum_b_vec(Kc), sum_x_vec(Kc), sum_y_vec(Kc);
    std::vector<int> count_vec(Kc);
    double *sum_l = sum_l_vec.data(), *sum_a = sum_a_vec.data(), *sum_b = sum_b_vec.data();
    double *sum_x = sum_x_vec.data(), *sum_y = sum_y_vec.data();
    int *count = count_vec.data();
    int *lab_out = label.data();

    #pragma omp parallel default(none) \
            shared(lab, centers, lab_out, sum_l, sum_a, sum_b, sum_x, sum_y, count, \
                   cell_start, cell_centers, centers_occurrencies, cursor) \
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
                                 centers_occurrencies, cell_start, cursor, cell_centers);
                reset_sums(Kc, sum_l, sum_a, sum_b, sum_x, sum_y, count);
            }

            #pragma omp for collapse(2) schedule(runtime) \
                    reduction(+: sum_l[0:Kc], sum_a[0:Kc], sum_b[0:Kc], \
                                 sum_x[0:Kc], sum_y[0:Kc], count[0:Kc])
            for (int gj = 0; gj < rows; gj++) {
                for (int gi = 0; gi < cols; gi++) {
                    assign_tile(lab, centers, cell_start, cell_centers, gi, gj, rows, cols,
                                width, height, S, stepX, stepY, w, lab_out,
                                candidate_centers, tile_dist, tile_lab,
                                x_begin, x_end, y_begin, y_end);

                    accumulate_tile_local(lab, tile_lab, static_cast<int>(candidate_centers.size()),
                                          x_begin, x_end, y_begin, y_end,
                                          ls_l, ls_a, ls_b, ls_x, ls_y, ls_n);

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
    float  w = static_cast<float>(m) / S;

    std::vector<int> label(N, -1);
    std::vector<int> centers_occurrencies(n_cells, 0), cell_start(n_cells + 1, 0);
    std::vector<int> cursor(n_cells + 1, 0), cell_centers(Kc);

    std::vector<double> sum_l_vec(Kc), sum_a_vec(Kc), sum_b_vec(Kc), sum_x_vec(Kc), sum_y_vec(Kc);
    std::vector<int> count_vec(Kc);
    double *sum_l = sum_l_vec.data(), *sum_a = sum_a_vec.data(), *sum_b = sum_b_vec.data();
    double *sum_x = sum_x_vec.data(), *sum_y = sum_y_vec.data();
    int *count = count_vec.data();
    int *lab_out = label.data();

    #pragma omp parallel default(none) \
            shared(lab, centers, lab_out, sum_l, sum_a, sum_b, sum_x, sum_y, count, \
                   cell_start, cell_centers, centers_occurrencies, cursor) \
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
                                 centers_occurrencies, cell_start, cursor, cell_centers);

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
    float  w = static_cast<float>(m) / S;

    std::vector<int> label(N, -1);
    std::vector<int> centers_occurrencies(n_cells, 0), cell_start(n_cells + 1, 0);
    std::vector<int> cursor(n_cells + 1, 0), cell_centers(Kc);

    std::vector<double> sum_l_vec(Kc), sum_a_vec(Kc), sum_b_vec(Kc), sum_x_vec(Kc), sum_y_vec(Kc);
    std::vector<int> count_vec(Kc);
    double *sum_l = sum_l_vec.data(), *sum_a = sum_a_vec.data(), *sum_b = sum_b_vec.data();
    double *sum_x = sum_x_vec.data(), *sum_y = sum_y_vec.data();
    int *count = count_vec.data();
    int *lab_out = label.data();

    #pragma omp parallel default(none) \
            shared(lab, centers, lab_out, sum_l, sum_a, sum_b, sum_x, sum_y, count, \
                   cell_start, cell_centers, centers_occurrencies, cursor) \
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
                                 centers_occurrencies, cell_start, cursor, cell_centers);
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

std::vector<int> find_clusters_soa_atomic_pixel(const LabImage& lab, const int &K, const int &m) {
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
    float  w = static_cast<float>(m) / S;

    std::vector<int> label(N, -1);
    std::vector<int> centers_occurrencies(n_cells, 0), cell_start(n_cells + 1, 0);
    std::vector<int> cursor(n_cells + 1, 0), cell_centers(Kc);

    std::vector<double> sum_l_vec(Kc), sum_a_vec(Kc), sum_b_vec(Kc), sum_x_vec(Kc), sum_y_vec(Kc);
    std::vector<int> count_vec(Kc);
    double *sum_l = sum_l_vec.data(), *sum_a = sum_a_vec.data(), *sum_b = sum_b_vec.data();
    double *sum_x = sum_x_vec.data(), *sum_y = sum_y_vec.data();
    int    *count = count_vec.data();
    int    *lab_out = label.data();

    #pragma omp parallel default(none) \
            shared(lab, centers, lab_out, sum_l, sum_a, sum_b, sum_x, sum_y, count, \
                   cell_start, cell_centers, centers_occurrencies, cursor) \
            firstprivate(width, height, S, Kc, rows, cols, n_cells, stepX, stepY, w)
    {
        std::vector<int>   candidate_centers, tile_lab;
        std::vector<float> tile_dist;
        int x_begin, x_end, y_begin, y_end;

        for (int i = 0; i < 10; i++) {

            #pragma omp single
            {
                rebuild_cell_map(centers, Kc, cols, n_cells, stepX, stepY,
                                 centers_occurrencies, cell_start, cursor, cell_centers);
                reset_sums(Kc, sum_l, sum_a, sum_b, sum_x, sum_y, count);
            }

            #pragma omp for collapse(2) schedule(runtime)
            for (int gj = 0; gj < rows; gj++) {
                for (int gi = 0; gi < cols; gi++) {
                    assign_tile(lab, centers, cell_start, cell_centers, gi, gj, rows, cols,
                                width, height, S, stepX, stepY, w, lab_out,
                                candidate_centers, tile_dist, tile_lab,
                                x_begin, x_end, y_begin, y_end);

                    for (int y0 = y_begin; y0 < y_end; y0++) {
                        const float* Lr = lab.L_row(y0);
                        const float* Ar = lab.A_row(y0);
                        const float* Br = lab.B_row(y0);
                        const int* lr = lab_out + y0 * width;
                        for (int x0 = x_begin; x0 < x_end; x0++) {
                            int k = lr[x0];
                            if (k < 0) continue;
                            #pragma omp atomic
                            sum_l[k] += Lr[x0];
                            #pragma omp atomic
                            sum_a[k] += Ar[x0];
                            #pragma omp atomic
                            sum_b[k] += Br[x0];
                            #pragma omp atomic
                            sum_x[k] += x0;
                            #pragma omp atomic
                            sum_y[k] += y0;
                            #pragma omp atomic
                            count[k] += 1;
                        }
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

std::vector<int> find_clusters_parallel_soa(const LabImage& lab, const int &K, const int &m) {
    return find_clusters_soa_reduction(lab, K, m);
}

std::vector<int> SLIC_parallel_soa(const LabImage& lab, const int &K,
                                   ConnectivityWorkspace& ws) {
    std::vector<int> labels = find_clusters_parallel_soa(lab, K);
    return reassign_labels_parallel(lab.width, lab.height, labels, K, ws);
}

std::vector<int> SLIC_parallel_soa(const LabImage& lab, const int &K) {
    ConnectivityWorkspace ws;
    return SLIC_parallel_soa(lab, K, ws);
}