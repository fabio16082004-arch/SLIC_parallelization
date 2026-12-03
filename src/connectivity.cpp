//
// Connectivity enforcement: sequential flood fill and parallel union-find.
//

#include <vector>
#include <algorithm>
#include <omp.h>
#include "slic.h"

static int adjacent_label(const std::vector<int>& new_labels,
                          int x, int y, int width, int height) {
    if (x > 0 && new_labels[y * width + (x - 1)] != -1) return new_labels[y * width + (x - 1)];
    if (y > 0 && new_labels[(y - 1) * width + x] != -1) return new_labels[(y - 1) * width + x];
    if (x < width - 1  && new_labels[y * width + (x + 1)] != -1) return new_labels[y * width + (x + 1)];
    if (y < height - 1 && new_labels[(y + 1) * width + x] != -1) return new_labels[(y + 1) * width + x];
    return -1;
}

static int uf_find(const std::vector<int>& parent, int x) {
    while (parent[x] != x) x = parent[x];
    return x;
}

static void uf_unite(std::vector<int>& parent, int a, int b) {
    int ra = uf_find(parent, a), rb = uf_find(parent, b);
    if (ra == rb) return;
    if (ra < rb) parent[rb] = ra;
    else parent[ra] = rb;
}

static void ensure_capacity(ConnectivityWorkspace& ws, int N) {
    if (static_cast<int>(ws.parent.size()) < N) {
        ws.parent.resize(N);
        ws.root.resize(N);
        ws.comp_size.resize(N);
        ws.final_lab.resize(N);
    }
}

std::vector<int> enforce_connectivity_unionfind(int width, int height,
                                                const std::vector<int>& labels, const int &K,
                                                ConnectivityWorkspace& ws) {
    int N = width * height;
    double threshold = static_cast<double>(N) / (4.0 * K);

    ensure_capacity(ws, N);
    std::vector<int>& parent = ws.parent;
    std::vector<int>& root = ws.root;
    std::vector<int>& comp_size = ws.comp_size;
    std::vector<int>& final_lab = ws.final_lab;

    std::vector<int> new_labels(N);
    std::vector<std::vector<int>> strip_roots;
    std::vector<int> y0;
    int n_strips = 0;

    #pragma omp parallel default(none) \
            shared(parent, labels, new_labels, root, comp_size, final_lab, strip_roots, y0, n_strips) \
            firstprivate(width, height, N, threshold)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < N; i++) {
            parent[i] = i;
            comp_size[i] = 0;
        }

        #pragma omp single
        {
            n_strips = std::min(omp_get_num_threads(), height);
            y0.resize(n_strips + 1);
            for (int s = 0; s <= n_strips; s++)
                y0[s] = s * height / n_strips;
            strip_roots.resize(n_strips);
        }

        #pragma omp for schedule(static)
        for (int s = 0; s < n_strips; s++) {
            for (int y = y0[s]; y < y0[s + 1]; y++) {
                for (int x = 0; x < width; x++) {
                    int i = y * width + x;
                    if (x > 0 && labels[i] == labels[i - 1]) uf_unite(parent, i, i - 1);
                    if (y > y0[s] && labels[i] == labels[i - width]) uf_unite(parent, i, i - width);
                }
            }
        }

        #pragma omp single
        {
            for (int s = 1; s < n_strips; s++) {
                for (int x = 0; x < width; x++) {
                    int a = (y0[s] - 1) * width + x;
                    int b = y0[s] * width + x;
                    if (labels[a] == labels[b]) uf_unite(parent, a, b);
                }
            }
        }

        #pragma omp for schedule(static)
        for (int s = 0; s < n_strips; s++) {
            strip_roots[s].clear();
            for (int i = y0[s] * width; i < y0[s + 1] * width; i++) {
                root[i] = uf_find(parent, i);
                if (root[i] == i) strip_roots[s].push_back(i);
            }
        }

        #pragma omp for schedule(static)
        for (int y = 0; y < height; y++) {
            const int* rr = root.data() + y * width;
            int x = 0;
            while (x < width) {
                int r = rr[x];
                int start = x;
                while (x < width && rr[x] == r) x++;
                #pragma omp atomic
                comp_size[r] += x - start;
            }
        }

        #pragma omp single
        {
            int next = 0;
            for (int s = 0; s < n_strips; s++) {
                for (int r : strip_roots[s]) {
                    int x = r % width, y = r / width;
                    int nb = (x > 0) ? r - 1 : (y > 0) ? r - width : -1;

                    if (comp_size[r] < threshold && nb != -1)
                        final_lab[r] = final_lab[root[nb]];
                    else
                        final_lab[r] = next++;
                }
            }
        }

        #pragma omp for schedule(static)
        for (int i = 0; i < N; i++)
            new_labels[i] = final_lab[root[i]];
    }

    return new_labels;
}

std::vector<int> enforce_connectivity_floodfill(int width, int height, const std::vector<int>& labels, const int &K) {
    int N = width * height;
    double threshold = static_cast<double>(N) / (4.0 * K);
    std::vector<int> segment;

    std::vector<int> new_labels(N, -1);
    int label = 0;

    for (int j = 0; j < height; j++) {
        for (int i = 0; i < width; i++) {

            int start_idx = j * width + i;
            if (new_labels[start_idx] != -1) continue;

            int old_label = labels[start_idx];
            int backup = adjacent_label(new_labels, i, j, width, height);

            segment.clear();

            new_labels[start_idx] = label;
            segment.push_back(start_idx);
            size_t head = 0;

            while (head < segment.size()) {
                int idx = segment[head];
                head++;

                int y = idx / width;
                int x = idx % width;
                if (x > 0) {
                    int n = y * width + (x - 1);
                    if (new_labels[n] == -1 && labels[n] == old_label) {
                        new_labels[n] = label;
                        segment.push_back(n);
                    }
                }
                if (y > 0) {
                    int n = (y - 1) * width + x;
                    if (new_labels[n] == -1 && labels[n] == old_label) {
                        new_labels[n] = label;
                        segment.push_back(n);
                    }
                }
                if (x < width - 1) {
                    int n = y * width + (x + 1);
                    if (new_labels[n] == -1 && labels[n] == old_label) {
                        new_labels[n] = label;
                        segment.push_back(n);
                    }

                }
                if (y < height - 1) {
                    int n = (y + 1) * width + x;
                    if (new_labels[n] == -1 && labels[n] == old_label) {
                        new_labels[n] = label;
                        segment.push_back(n);
                    }
                }
            }

            if (static_cast<double>(segment.size()) < threshold && backup != -1) {
                for (int n : segment) new_labels[n] = backup;
            } else {
                label++;
            }
        }
    }

    return new_labels;
}
