
#include "slic.h"
#include "datasets.h"
#include <omp.h>
#include <sys/resource.h>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <vector>
#include <string>

const int K = 500;
const int THREADS = 4;
const int RUNS = 3;

static int old_find(const std::vector<int>& parent, int x) {
    while (parent[x] != x) x = parent[x];
    return x;
}

static void old_unite(std::vector<int>& parent, int a, int b) {
    int ra = old_find(parent, a), rb = old_find(parent, b);
    if (ra == rb) return;
    if (ra < rb) parent[rb] = ra;
    else  parent[ra] = rb;
}

static std::vector<int> enforce_connectivity_unionfind_old(int width, int height,
    const std::vector<int>& labels, const int &K) {
    int N = width * height;
    double threshold = static_cast<double>(N) / (4.0 * K);

    std::vector<int> parent(N);
    for (int i = 0; i < N; i++) parent[i] = i;
    std::vector<int> new_labels(N, -1);
    std::vector<int> root(N);
    std::vector<int> comp_size(N, 0);
    std::vector<int> final_lab(N, -1);
    std::vector<std::vector<int>> strip_roots;
    std::vector<int> y0;
    int n_strips = 0;

    #pragma omp parallel default(none) \
            shared(parent, labels, new_labels, root, comp_size, final_lab, strip_roots, y0, n_strips) \
            firstprivate(width, height, N, threshold)
    {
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
                    if (x > 0 && labels[i] == labels[i - 1]) old_unite(parent, i, i - 1);
                    if (y > y0[s] && labels[i] == labels[i - width]) old_unite(parent, i, i - width);
                }
            }
        }

        #pragma omp single
        {
            for (int s = 1; s < n_strips; s++) {
                for (int x = 0; x < width; x++) {
                    int a = (y0[s] - 1) * width + x;
                    int b = y0[s] * width + x;
                    if (labels[a] == labels[b]) old_unite(parent, a, b);
                }
            }
        }

        #pragma omp for schedule(static)
        for (int s = 0; s < n_strips; s++) {
            strip_roots[s].clear();
            for (int i = y0[s] * width; i < y0[s + 1] * width; i++) {
                root[i] = old_find(parent, i);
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
struct Snapshot {
    std::chrono::steady_clock::time_point t;
    rusage r;
};

static Snapshot take_snapshot() {
    Snapshot s;
    getrusage(RUSAGE_SELF, &s.r);
    s.t = std::chrono::steady_clock::now();
    return s;
}

static double timeval_ms(const timeval& tv) {
    return tv.tv_sec * 1e3 + tv.tv_usec / 1e3;
}

struct Usage {
    double wall_ms = 0, user_ms = 0, sys_ms = 0;
    long faults = 0;
};

static void add_interval(Usage& u, const Snapshot& a, const Snapshot& b) {
    u.wall_ms += std::chrono::duration<double, std::milli>(b.t - a.t).count();
    u.user_ms += timeval_ms(b.r.ru_utime) - timeval_ms(a.r.ru_utime);
    u.sys_ms += timeval_ms(b.r.ru_stime) - timeval_ms(a.r.ru_stime);
    u.faults += b.r.ru_minflt - a.r.ru_minflt;
}

static std::vector<int> call_connectivity(int version, int width, int height,
                                          const std::vector<int>& raw, int k,
                                          ConnectivityWorkspace& ws) {
    if (version == 0)
        return enforce_connectivity_unionfind_old(width, height, raw, k);
    return enforce_connectivity_unionfind(width, height, raw, k, ws);
}

static Usage pass_isolated(int version, const std::vector<LabImage>& labs,
                           const std::vector<std::vector<int>>& raws, ConnectivityWorkspace& ws) {
    Usage u;
    for (size_t i = 0; i < labs.size(); i++) {
        Snapshot a = take_snapshot();
        std::vector<int> out = call_connectivity(version, labs[i].width, labs[i].height, raws[i], K, ws);
        Snapshot b = take_snapshot();
        add_interval(u, a, b);
    }
    return u;
}

static Usage pass_pipeline(int version, const std::vector<LabImage>& labs, ConnectivityWorkspace& ws) {
    Usage u;
    for (const LabImage& lab : labs) {
        std::vector<int> raw = find_clusters_soa(lab, K);
        Snapshot a = take_snapshot();
        std::vector<int> out = call_connectivity(version, lab.width, lab.height, raw, K, ws);
        Snapshot b = take_snapshot();
        add_interval(u, a, b);
    }
    return u;
}

static void accumulate(Usage& sum, const Usage& u) {
    sum.wall_ms += u.wall_ms;
    sum.user_ms += u.user_ms;
    sum.sys_ms += u.sys_ms;
    sum.faults += u.faults;
}

static void divide(Usage& sum, int n) {
    sum.wall_ms /= n;
    sum.user_ms /= n;
    sum.sys_ms /= n;
    sum.faults /= n;
}

static Usage average_isolated(int version, const std::vector<LabImage>& labs,
                              const std::vector<std::vector<int>>& raws) {
    ConnectivityWorkspace ws;
    pass_isolated(version, labs, raws, ws);
    Usage sum;
    for (int r = 0; r < RUNS; r++) accumulate(sum, pass_isolated(version, labs, raws, ws));
    divide(sum, RUNS);
    return sum;
}

static Usage average_pipeline(int version, const std::vector<LabImage>& labs) {
    ConnectivityWorkspace ws;
    pass_pipeline(version, labs, ws);
    Usage sum;
    for (int r = 0; r < RUNS; r++) accumulate(sum, pass_pipeline(version, labs, ws));
    divide(sum, RUNS);
    return sum;
}

static void print_header(const std::string& title) {
    std::cout << std::left << std::setw(30) << title << std::right
              << std::setw(10) << "wall" << std::setw(10) << "user" << std::setw(10) << "sys"
              << std::setw(12) << "faults" << std::setw(12) << "faults/img" << "\n";
}

static void print_row(const std::string& name, const Usage& u, size_t n_images) {
    std::cout << std::left << std::setw(30) << name << std::right << std::fixed
              << std::setprecision(1)
              << std::setw(10) << u.wall_ms
              << std::setw(10) << u.user_ms
              << std::setw(10) << u.sys_ms
              << std::setw(12) << u.faults
              << std::setw(12) << static_cast<double>(u.faults) / n_images << "\n";
}


int main() {
    omp_set_num_threads(THREADS);

    std::vector<cv::Mat> images = load_images(PROJECT_DIR, { "train", "val" });
    if (images.empty()) {
        std::cerr << "No images found in " << PROJECT_DIR << "/archive/images/\n";
        return 1;
    }
    std::vector<LabImage> labs;
    for (const cv::Mat& img : images) labs.push_back(bgr2lab_soa(img));

    std::vector<std::vector<int>> raws;
    for (const LabImage& lab : labs) raws.push_back(find_clusters_soa(lab, K));

    std::cout << "Dataset: " << labs.size() << " images,  K = " << K
              << ",  " << THREADS << " threads,  mean of " << RUNS << " passes\n"
              << "Times in ms per pass (connectivity only)\n\n";

    const std::vector<std::string> names = { "union-find, original", "union-find, workspace" };

    print_header("ISOLATED");
    for (int v = 0; v < 2; v++)
        print_row(names[v], average_isolated(v, labs, raws), labs.size());

    std::cout << "\n";
    print_header("PIPELINE");
    for (int v = 0; v < 2; v++)
        print_row(names[v], average_pipeline(v, labs), labs.size());

    return 0;
}