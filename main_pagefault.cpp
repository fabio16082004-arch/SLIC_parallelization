// =====================================================================
//  TEST DEI PAGE FAULT NELLA CONNETTIVITÀ
//
//  Misura, per una passata sulle 300 immagini BSDS, il costo della sola
//  connettività in tre versioni:
//    0. flood fill sequenziale              (reassign_labels)
//    1. union-find, array allocati a ogni chiamata (versione VECCHIA, qui sotto)
//    2. union-find, array static riusati           (reassign_labels_parallel)
//
//  e in due contesti:
//    - ISOLATA:  le etichette grezze sono calcolate prima, e si chiama
//                solo la connettività, immagine dopo immagine
//    - PIPELINE: per ogni immagine find_clusters + connettività,
//                misurando solo la connettività
//
//  Per ogni caso: wall time, user time, system time e page fault minori
//  (getrusage, RUSAGE_SELF: somma su tutti i thread del processo).
//
//  Ipotesi da verificare: la versione vecchia, nella pipeline, ha molti
//  più page fault e un system time che spiega il tempo in più.
// =====================================================================

#include "slic.h"
#include <omp.h>
#include <sys/resource.h>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <filesystem>
#include <algorithm>
#include <vector>
#include <string>

namespace fs = std::filesystem;

const int K       = 500;
const int THREADS = 4;
const int RUNS    = 3;     // passate misurate (dopo una di riscaldamento)

// =====================================================================
//  VERSIONE VECCHIA DELLA UNION-FIND (array allocati a ogni chiamata)
//  Identica a quella di prima della correzione: serve solo al confronto.
// =====================================================================

static int old_find(const std::vector<int>& parent, int x) {
    while (parent[x] != x) x = parent[x];
    return x;
}

static void old_unite(std::vector<int>& parent, int a, int b) {
    int ra = old_find(parent, a), rb = old_find(parent, b);
    if (ra == rb) return;
    if (ra < rb) parent[rb] = ra;
    else         parent[ra] = rb;
}

std::vector<int> reassign_labels_parallel_old(int width, int height,
                                              const std::vector<int>& labels, const int &K) {
    int N = width * height;
    double threshold = static_cast<double>(N) / (4.0 * K);

    // array allocati e inizializzati a ogni chiamata, da un solo thread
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
                    if (x > 0     && labels[i] == labels[i - 1])     old_unite(parent, i, i - 1);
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

// =====================================================================
//  MISURA: tempo reale + getrusage
// =====================================================================

struct Snapshot {
    std::chrono::steady_clock::time_point t;
    rusage r;
};

Snapshot take_snapshot() {
    Snapshot s;
    getrusage(RUSAGE_SELF, &s.r);
    s.t = std::chrono::steady_clock::now();
    return s;
}

double timeval_ms(const timeval& tv) {
    return tv.tv_sec * 1e3 + tv.tv_usec / 1e3;
}

// Totali su una passata (somma delle chiamate alla connettività)
struct Usage {
    double wall_ms = 0, user_ms = 0, sys_ms = 0;
    long   faults  = 0;
};

void add_interval(Usage& u, const Snapshot& a, const Snapshot& b) {
    u.wall_ms += std::chrono::duration<double, std::milli>(b.t - a.t).count();
    u.user_ms += timeval_ms(b.r.ru_utime) - timeval_ms(a.r.ru_utime);
    u.sys_ms  += timeval_ms(b.r.ru_stime) - timeval_ms(a.r.ru_stime);
    u.faults  += b.r.ru_minflt - a.r.ru_minflt;
}

// 0 flood fill, 1 union-find vecchia, 2 union-find nuova
std::vector<int> call_connectivity(int version, int width, int height,
                                   const std::vector<int>& raw, int k) {
    if (version == 0) return reassign_labels(width, height, raw, k);
    if (version == 1) return reassign_labels_parallel_old(width, height, raw, k);
    return reassign_labels_parallel(width, height, raw, k);
}

// ISOLATA: etichette grezze già calcolate, si chiama solo la connettività
Usage pass_isolated(int version, const std::vector<LabImage>& labs,
                    const std::vector<std::vector<int>>& raws) {
    Usage u;
    for (size_t i = 0; i < labs.size(); i++) {
        Snapshot a = take_snapshot();
        std::vector<int> out = call_connectivity(version, labs[i].width, labs[i].height, raws[i], K);
        Snapshot b = take_snapshot();
        add_interval(u, a, b);
    }
    return u;
}

// PIPELINE: find_clusters + connettività, si misura solo la connettività
Usage pass_pipeline(int version, const std::vector<LabImage>& labs) {
    Usage u;
    for (const LabImage& lab : labs) {
        std::vector<int> raw = find_clusters_parallel_soa(lab, K);
        Snapshot a = take_snapshot();
        std::vector<int> out = call_connectivity(version, lab.width, lab.height, raw, K);
        Snapshot b = take_snapshot();
        add_interval(u, a, b);
    }
    return u;
}

// Media su RUNS passate, dopo una passata di riscaldamento
Usage average_isolated(int version, const std::vector<LabImage>& labs,
                       const std::vector<std::vector<int>>& raws) {
    pass_isolated(version, labs, raws);                       // riscaldamento
    Usage sum;
    for (int r = 0; r < RUNS; r++) {
        Usage u = pass_isolated(version, labs, raws);
        sum.wall_ms += u.wall_ms; sum.user_ms += u.user_ms;
        sum.sys_ms  += u.sys_ms;  sum.faults  += u.faults;
    }
    sum.wall_ms /= RUNS; sum.user_ms /= RUNS; sum.sys_ms /= RUNS; sum.faults /= RUNS;
    return sum;
}

Usage average_pipeline(int version, const std::vector<LabImage>& labs) {
    pass_pipeline(version, labs);                             // riscaldamento
    Usage sum;
    for (int r = 0; r < RUNS; r++) {
        Usage u = pass_pipeline(version, labs);
        sum.wall_ms += u.wall_ms; sum.user_ms += u.user_ms;
        sum.sys_ms  += u.sys_ms;  sum.faults  += u.faults;
    }
    sum.wall_ms /= RUNS; sum.user_ms /= RUNS; sum.sys_ms /= RUNS; sum.faults /= RUNS;
    return sum;
}

void print_row(const std::string& name, const Usage& u, size_t n_images) {
    std::cout << std::left  << std::setw(28) << name << std::right << std::fixed
              << std::setprecision(1)
              << std::setw(10) << u.wall_ms
              << std::setw(10) << u.user_ms
              << std::setw(10) << u.sys_ms
              << std::setw(12) << u.faults
              << std::setw(12) << static_cast<double>(u.faults) / n_images << "\n";
}

// =====================================================================
//  CARICAMENTO DEL DATASET (come in main_soa.cpp)
// =====================================================================

std::vector<cv::Mat> load_images(const std::string& base, const std::vector<std::string>& splits) {
    std::vector<fs::path> paths;
    for (const std::string& split : splits)
        for (const auto& entry : fs::directory_iterator(base + "/archive/images/" + split))
            if (entry.path().extension() == ".jpg")
                paths.push_back(entry.path());
    std::sort(paths.begin(), paths.end());

    std::vector<cv::Mat> images;
    for (const fs::path& p : paths) {
        cv::Mat img = cv::imread(p.string());
        if (!img.empty()) images.push_back(img);
    }
    return images;
}

// =====================================================================

int main() {
    omp_set_num_threads(THREADS);

    std::vector<cv::Mat> images = load_images(PROJECT_DIR, { "train", "val" });
    std::vector<LabImage> labs;
    for (const cv::Mat& img : images) labs.push_back(bgr2lab_soa(img));

    // etichette grezze per il caso ISOLATO (calcolate una volta, fuori dalle misure)
    std::vector<std::vector<int>> raws;
    for (const LabImage& lab : labs) raws.push_back(find_clusters_parallel_soa(lab, K));

    std::cout << "Dataset: " << labs.size() << " images,  K = " << K
              << ",  " << THREADS << " threads,  mean of " << RUNS << " passes\n";
    std::cout << "Times in ms per pass (connectivity only)\n\n";

    const std::vector<std::string> names = { "flood fill", "union-find OLD", "union-find NEW (static)" };

    std::cout << std::left << std::setw(28) << "ISOLATED" << std::right
              << std::setw(10) << "wall" << std::setw(10) << "user" << std::setw(10) << "sys"
              << std::setw(12) << "faults" << std::setw(12) << "faults/img" << "\n";
    for (int v = 0; v < 3; v++)
        print_row(names[v], average_isolated(v, labs, raws), labs.size());

    std::cout << "\n" << std::left << std::setw(28) << "PIPELINE" << std::right
              << std::setw(10) << "wall" << std::setw(10) << "user" << std::setw(10) << "sys"
              << std::setw(12) << "faults" << std::setw(12) << "faults/img" << "\n";
    for (int v = 0; v < 3; v++)
        print_row(names[v], average_pipeline(v, labs), labs.size());

    return 0;
}