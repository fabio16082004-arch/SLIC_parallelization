//
// Functions shared by the implementations inside the library.
// Not part of the public interface: include slic.h to use the library.
//

#ifndef SLIC_SLIC_INTERNAL_H
#define SLIC_SLIC_INTERNAL_H

#include "slic.h"

double gradient(const cv::Mat& lab, int x, int y);
void perturb_center(const cv::Mat& lab, int& x, int& y);
std::vector<Pixel> initialize_centers(const cv::Mat& lab, const int& K);

double gradient_soa(const LabImage& lab, int x, int y);
void perturb_center_soa(const LabImage& lab, int& x, int& y);
std::vector<Pixel> initialize_centers_soa(const LabImage& lab, const int& K);

void rebuild_cell_map(const std::vector<Pixel>& centers, int Kc, int cols, int n_cells,
                      double stepX, double stepY,
                      std::vector<int>& cell_counts, std::vector<int>& cell_start,
                      std::vector<int>& cursor, std::vector<int>& cell_centers);

void reset_sums(int Kc, double* sum_l, double* sum_a, double* sum_b,
                double* sum_x, double* sum_y, int* count);

void assign_tile(const LabImage& lab, const std::vector<Pixel>& centers,
                 const std::vector<int>& cell_start, const std::vector<int>& cell_centers,
                 int gi, int gj, int rows, int cols, int width, int height, int S,
                 double stepX, double stepY, float w, int* lab_out,
                 std::vector<int>& candidate_centers, std::vector<float>& tile_dist,
                 std::vector<int>& tile_lab,
                 int& x_begin, int& x_end, int& y_begin, int& y_end);

void accumulate_tile_local(const LabImage& lab, const std::vector<int>& tile_lab, int nc,
                           int x_begin, int x_end, int y_begin, int y_end,
                           std::vector<double>& ls_l, std::vector<double>& ls_a,
                           std::vector<double>& ls_b, std::vector<double>& ls_x,
                           std::vector<double>& ls_y, std::vector<int>& ls_n);

void flush_local_sums(const std::vector<int>& candidate_centers,
                      const std::vector<double>& ls_l, const std::vector<double>& ls_a,
                      const std::vector<double>& ls_b, const std::vector<double>& ls_x,
                      const std::vector<double>& ls_y, const std::vector<int>& ls_n,
                      double* sum_l, double* sum_a, double* sum_b,
                      double* sum_x, double* sum_y, int* count);

#endif // SLIC_SLIC_INTERNAL_H
