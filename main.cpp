#include "slic.h"
#include "benchmark.h"
#include <omp.h>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <vector>
#include <string>
#include <utility>
#include <cmath>
#include <climits>
#include <chrono>
#include <sys/resource.h>

namespace fs = std::filesystem;

const bool RUN_SCALING = false;
const bool RUN_SCHEDULING = true;
const bool RUN_SYNC = false;
const bool RUN_VECTORIZATION = false;
const bool RUN_DIV2K = false;
const bool RUN_CONNECT = false;
const bool RUN_STRATEGIES = false;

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
        std::vector<int> l_aos = SLIC_parallel(lab_aos, K);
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

std::vector<std::vector<double>> dataset_samples(
        std::vector<double> (*separated)(const cv::Mat&, const int&, ConnectivityWorkspace&),
        double (*total)(const cv::Mat&, const int&, ConnectivityWorkspace&),
        const std::vector<cv::Mat>& images, int K, int RUNS) {

    ConnectivityWorkspace ws;

    for (const cv::Mat& img : images) {
        separated(img, K,ws);
        total(img, K,ws);
    }

    std::vector<std::vector<double>> samples(4);
    for (int r = 0; r < RUNS; r++) {
        std::vector<double> sum(4, 0.0);
        for (const cv::Mat& img : images) {
            sum[3] += total(img, K, ws);
            std::vector<double> app = separated(img, K, ws);
            for (int j = 0; j < 3; j++)
                sum[j] += app[j];
        }
        for (int j = 0; j < 4; j++)
            samples[j].push_back(sum[j]);
    }
    return samples;
}

std::vector<Stats> phase_stats(const std::vector<std::vector<double>>& samples) {
    std::vector<Stats> s(samples.size());
    for (size_t j = 0; j < samples.size(); j++)
        s[j] = compute_stats(samples[j]);
    return s;
}

const std::vector<std::string> PHASES = { "bgr2lab", "find_clusters", "reassign_labels", "core total" };

struct CoreTimes {
    double wall = 0.0, user = 0.0, sys = 0.0;     // ms
};

double timeval_ms(const timeval& tv) {
    return tv.tv_sec * 1e3 + tv.tv_usec / 1e3;
}

CoreTimes interval_times(const rusage& r0, const rusage& r1,
                         std::chrono::steady_clock::time_point t0,
                         std::chrono::steady_clock::time_point t1) {
    CoreTimes t;
    t.wall = std::chrono::duration<double, std::milli>(t1 - t0).count();
    t.user = timeval_ms(r1.ru_utime) - timeval_ms(r0.ru_utime);
    t.sys  = timeval_ms(r1.ru_stime) - timeval_ms(r0.ru_stime);
    return t;
}

CoreTimes core_times_sequential(const cv::Mat& img, const int& K, ConnectivityWorkspace&) {
    cv::Mat lab = bgr2lab(img);
    rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = SLIC_sequential(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    getrusage(RUSAGE_SELF, &r1);
    return interval_times(r0, r1, t0, t1);
}

CoreTimes core_times_aos(const cv::Mat& img, const int& K, ConnectivityWorkspace&) {
    cv::Mat lab = bgr2lab(img);
    rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = SLIC_parallel(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    getrusage(RUSAGE_SELF, &r1);
    return interval_times(r0, r1, t0, t1);
}

CoreTimes core_times_soa(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws) {
    LabImage lab = bgr2lab_soa(img);
    rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = SLIC_parallel_soa(lab, K, ws);
    auto t1 = std::chrono::steady_clock::now();
    getrusage(RUSAGE_SELF, &r1);
    return interval_times(r0, r1, t0, t1);
}

// samples[grandezza][ripetizione]: 0 wall, 1 user, 2 system (ms per passata, solo core)
std::vector<std::vector<double>> cpu_samples(CoreTimes (*core)(const cv::Mat&, const int&, ConnectivityWorkspace&),
                                             const std::vector<cv::Mat>& images, int K, int RUNS) {
    ConnectivityWorkspace ws;
    for (const cv::Mat& img : images) core(img, K, ws);          // riscaldamento

    std::vector<std::vector<double>> samples(3);
    for (int r = 0; r < RUNS; r++) {
        CoreTimes sum;
        for (const cv::Mat& img : images) {
            CoreTimes t = core(img, K, ws);
            sum.wall += t.wall;
            sum.user += t.user;
            sum.sys  += t.sys;
        }
        samples[0].push_back(sum.wall);
        samples[1].push_back(sum.user);
        samples[2].push_back(sum.sys);
    }
    return samples;
}

void write_cpu_row(std::ofstream& csv, const std::string& version, int p,
                   const std::vector<Stats>& c) {
    double utilization = (c[1].mean + c[2].mean) / (p * c[0].mean);
    csv << version << "," << p << "," << c[0].mean << "," << c[0].std << ","
        << c[1].mean << "," << c[1].std << "," << c[2].mean << "," << c[2].std << ","
        << utilization << "\n";
}

void print_cpu_row(const std::string& version, int p, const std::vector<Stats>& c) {
    double utilization = (c[1].mean + c[2].mean) / (p * c[0].mean);
    std::cout << std::fixed << std::setprecision(2)
              << std::left  << std::setw(10) << version
              << std::right << std::setw(14) << c[0].mean
              << std::setw(14) << c[1].mean
              << std::setw(14) << c[2].mean
              << std::setw(14) << utilization << "\n";
}

void run_scaling(const std::vector<cv::Mat>& images, int K, int RUNS,
                 const std::vector<int>& thread_counts, const std::string& csv_path) {
    omp_set_schedule(omp_sched_dynamic, 8);

    std::cout << "Measuring sequential version...\n";
    std::vector<Stats> seq = phase_stats(
            dataset_samples(get_time_SLIC_sequential_separated, get_time_SLIC_sequential,
                            images, K, RUNS));
    std::cout << "Sequential core total: " << mean_std(seq[3]) << " ms  ("
              << seq[3].mean / 1000.0 << " s per pass)\n";
    std::vector<Stats> seq_cpu = phase_stats(cpu_samples(core_times_sequential, images, K, RUNS));

    std::string cpu_path = csv_path.substr(0, csv_path.size() - 4) + "_cpu.csv";
    std::ofstream cpu_csv(cpu_path);
    cpu_csv << "version,threads,wall_mean_ms,wall_std_ms,user_mean_ms,user_std_ms,"
               "sys_mean_ms,sys_std_ms,utilization\n";
    write_cpu_row(cpu_csv, "seq", 1, seq_cpu);

    std::ofstream csv(csv_path);
    csv << "version,threads,phase,mean_ms,std_ms,min_ms,max_ms,median_ms,speedup\n";
    for (int j = 0; j < 4; j++)
        csv << "seq,1," << PHASES[j] << "," << seq[j].mean << "," << seq[j].std << ","
            << seq[j].min << "," << seq[j].max << "," << seq[j].median << ",1\n";

    const int w_name = 17, w_ms = 22, w_s = 10;
    const std::string line(w_name + 3 * w_ms + 2 * w_s, '-');

    for (int n_threads : thread_counts) {
        omp_set_num_threads(n_threads);
        std::cout << "\nMeasuring parallel versions with " << n_threads << " threads...\n";

        std::vector<Stats> aos = phase_stats(
                dataset_samples(get_time_SLIC_parallel_separated, get_time_SLIC_parallel,
                                images, K, RUNS));
        std::vector<Stats> soa = phase_stats(
                dataset_samples(get_time_SLIC_soa_separated, get_time_SLIC_soa,
                                images, K, RUNS));
        std::vector<Stats> aos_cpu = phase_stats(cpu_samples(core_times_aos, images, K, RUNS));
        std::vector<Stats> soa_cpu = phase_stats(cpu_samples(core_times_soa, images, K, RUNS));

        std::cout << "\n===== DATASET (" << images.size() << " images), " << n_threads
                  << " THREADS, " << RUNS << " RUNS =====\n"
                  << "times in ms for one pass over the dataset (mean ± std)\n\n";

        std::cout << std::left  << std::setw(w_name) << "function"
                  << std::right << std::setw(w_ms) << "sequential"
                  << std::setw(w_ms) << "par AoS"
                  << std::setw(w_ms) << "par SoA"
                  << std::setw(w_s)  << "S AoS"
                  << std::setw(w_s)  << "S SoA" << "\n";
        std::cout << line << "\n";

        std::cout << std::fixed << std::setprecision(2);
        for (int j = 0; j < 4; j++) {
            if (j == 3) std::cout << line << "\n";
            double s_aos = seq[j].mean / aos[j].mean;
            double s_soa = seq[j].mean / soa[j].mean;

            std::cout << std::left  << std::setw(w_name) << PHASES[j]
                      << std::right << std::setw(w_ms) << mean_std(seq[j])
                      << std::setw(w_ms) << mean_std(aos[j])
                      << std::setw(w_ms) << mean_std(soa[j])
                      << std::setw(w_s - 1) << s_aos << "x"
                      << std::setw(w_s - 1) << s_soa << "x" << "\n";

            csv << "aos," << n_threads << "," << PHASES[j] << "," << aos[j].mean << ","
                << aos[j].std << "," << aos[j].min << "," << aos[j].max << ","
                << aos[j].median << "," << s_aos << "\n";
            csv << "soa," << n_threads << "," << PHASES[j] << "," << soa[j].mean << ","
                << soa[j].std << "," << soa[j].min << "," << soa[j].max << ","
                << soa[j].median << "," << s_soa << "\n";
        }
        csv.flush();                                 // salva subito, nel caso di interruzione

        std::cout << "\nCPU time of the core (ms per pass, summed over all threads)\n"
                  << std::left  << std::setw(10) << "version"
                  << std::right << std::setw(14) << "wall"
                  << std::setw(14) << "user"
                  << std::setw(14) << "system"
                  << std::setw(14) << "utilization" << "\n"
                  << std::string(66, '-') << "\n";
        print_cpu_row("seq", 1, seq_cpu);
        print_cpu_row("aos", n_threads, aos_cpu);
        print_cpu_row("soa", n_threads, soa_cpu);

        write_cpu_row(cpu_csv, "aos", n_threads, aos_cpu);
        write_cpu_row(cpu_csv, "soa", n_threads, soa_cpu);
        cpu_csv.flush();
    }
    std::cout << "\nScaling results saved in " << csv_path << " and " << cpu_path << "\n\n";
}

void run_scheduling(const std::vector<cv::Mat>& images, int K, int RUNS,
                    const std::vector<int>& thread_counts, const std::string& csv_path) {
    const std::vector<std::pair<omp_sched_t, std::string>> schedules = {
        { omp_sched_static,  "static"  },
        { omp_sched_dynamic, "dynamic" },
        { omp_sched_guided,  "guided"  },
    };
    const std::vector<int> chunks = { 0, 1, 2, 4, 8, 16, 32 };   // 0 = default del tipo

    std::cout << "Scheduling experiment on " << images.size() << " images, "
              << RUNS << " runs per configuration\n"
              << "Measuring sequential reference...\n";
    std::vector<Stats> seq = phase_stats(
            dataset_samples(get_time_SLIC_sequential_separated, get_time_SLIC_sequential,
                            images, K, RUNS));

    std::ofstream csv(csv_path);
    csv << "version,threads,schedule,chunk,phase,mean_ms,std_ms,min_ms,max_ms,median_ms,speedup\n";
    for (int j = 0; j < 4; j++)
        csv << "seq,1,none,0," << PHASES[j] << "," << seq[j].mean << "," << seq[j].std << ","
            << seq[j].min << "," << seq[j].max << "," << seq[j].median << ",1\n";

    const int w_sch = 10, w_ch = 9, w_ms = 22;

    for (int p : thread_counts) {
        omp_set_num_threads(p);

        std::cout << "\n===== SCHEDULING, " << p << " THREADS ====="
                  << "\nfind_clusters time in ms for one pass (mean ± std)\n\n"
                  << std::left  << std::setw(w_sch) << "schedule"
                  << std::right << std::setw(w_ch) << "chunk"
                  << std::setw(w_ms) << "AoS" << std::setw(w_ms) << "SoA" << "\n"
                  << std::string(w_sch + w_ch + 2 * w_ms, '-') << "\n";

        for (const auto& [kind, name] : schedules) {
            for (int chunk : chunks) {
                omp_set_schedule(kind, chunk);

                std::vector<Stats> aos = phase_stats(
                        dataset_samples(get_time_SLIC_parallel_separated, get_time_SLIC_parallel,
                                        images, K, RUNS));
                std::vector<Stats> soa = phase_stats(
                        dataset_samples(get_time_SLIC_soa_separated, get_time_SLIC_soa,
                                        images, K, RUNS));

                std::string chunk_label = (chunk == 0) ? "default" : std::to_string(chunk);
                std::cout << std::fixed << std::setprecision(2)
                          << std::left  << std::setw(w_sch) << name
                          << std::right << std::setw(w_ch) << chunk_label
                          << std::setw(w_ms) << mean_std(aos[1])
                          << std::setw(w_ms) << mean_std(soa[1]) << "\n";

                for (int j = 0; j < 4; j++) {
                    csv << "aos," << p << "," << name << "," << chunk << "," << PHASES[j] << ","
                        << aos[j].mean << "," << aos[j].std << "," << aos[j].min << ","
                        << aos[j].max << "," << aos[j].median << ","
                        << seq[j].mean / aos[j].mean << "\n";
                    csv << "soa," << p << "," << name << "," << chunk << "," << PHASES[j] << ","
                        << soa[j].mean << "," << soa[j].std << "," << soa[j].min << ","
                        << soa[j].max << "," << soa[j].median << ","
                        << seq[j].mean / soa[j].mean << "\n";
                }
                csv.flush();
            }
        }
    }

    omp_set_schedule(omp_sched_dynamic, 8);
    std::cout << "\nScheduling results saved in " << csv_path << "\n";
}

std::vector<std::vector<double>> sync_samples(
        std::vector<int> (*fc)(const LabImage&, const int&, const int&),
        const std::vector<LabImage>& labs, int K, int RUNS) {

    for (const LabImage& lab : labs) {
        std::vector<int> labels = fc(lab, K, 10);
        reassign_labels(lab.width, lab.height, labels, K);
    }

    std::vector<std::vector<double>> samples(3);
    for (int r = 0; r < RUNS; r++) {
        double t_fc = 0.0, t_conn = 0.0, t_core = 0.0;
        for (const LabImage& lab : labs) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<int> labels = fc(lab, K, 10);
            auto t1 = std::chrono::steady_clock::now();
            std::vector<int> final_labels = reassign_labels(lab.width, lab.height, labels, K);
            auto t2 = std::chrono::steady_clock::now();

            t_fc   += std::chrono::duration<double, std::milli>(t1 - t0).count();
            t_conn += std::chrono::duration<double, std::milli>(t2 - t1).count();
            t_core += std::chrono::duration<double, std::milli>(t2 - t0).count();
        }
        samples[0].push_back(t_fc);
        samples[1].push_back(t_conn);
        samples[2].push_back(t_core);
    }
    return samples;
}

void run_sync(const std::vector<cv::Mat>& images, int K, int RUNS,
              const std::vector<int>& thread_counts, const std::string& csv_path) {
    struct Variant {
        std::string name;
        std::vector<int> (*fc)(const LabImage&, const int&, const int&);
    };
    const std::vector<Variant> variants = {
        { "reduction", find_clusters_soa_reduction    },
        { "atomic",find_clusters_soa_atomic       },
        { "critical", find_clusters_soa_critical     },
        { "atomic_pixel", find_clusters_soa_atomic_pixel },
    };
    const std::vector<std::string> phases = { "find_clusters", "reassign_labels", "core total" };

    std::vector<LabImage> labs;
    for (const cv::Mat& img : images) labs.push_back(bgr2lab_soa(img));

    omp_set_num_threads(4);
    std::cout << "===== SYNC VARIANTS: CORRECTNESS on " << images.size() << " images =====\n";
    for (const Variant& v : variants) {
        double worst = 0.0;
        for (size_t i = 0; i < images.size(); i++) {
            cv::Mat lab_aos = bgr2lab(images[i]);
            int W = images[i].cols, H = images[i].rows;
            std::vector<int> l_seq = SLIC_sequential(lab_aos, K);
            std::vector<int> l_var = reassign_labels(W, H, v.fc(labs[i], K, 10), K);
            worst = std::max(worst, 100.0 * count_boundary_differences(l_seq, l_var, W, H) / (W * H));
        }
        std::cout << std::left << std::setw(14) << v.name << " worst image: "
                  << std::fixed << std::setprecision(4) << worst << "% boundary pixels"
                  << (worst < 0.5 ? "   OK\n" : "   <-- ERROR\n");
    }

    std::cout << "\nMeasuring sequential reference...\n";
    std::vector<Stats> seq4 = phase_stats(
            dataset_samples(get_time_SLIC_sequential_separated, get_time_SLIC_sequential,
                            images, K, RUNS));
    std::vector<Stats> seq = { seq4[1], seq4[2], seq4[3] };

    std::ofstream csv(csv_path);
    csv << "variant,threads,phase,mean_ms,std_ms,min_ms,max_ms,median_ms,speedup\n";
    for (int j = 0; j < 3; j++)
        csv << "seq,1," << phases[j] << "," << seq[j].mean << "," << seq[j].std << ","
            << seq[j].min << "," << seq[j].max << "," << seq[j].median << ",1\n";

    for (int p : thread_counts) {
        omp_set_num_threads(p);
        std::cout << "\n===== SYNC VARIANTS, " << p << " THREADS =====\n"
                  << "times in ms for one pass (mean ± std)\n\n"
                  << std::left  << std::setw(14) << "variant"
                  << std::right << std::setw(22) << "find_clusters"
                  << std::setw(22) << "core total"
                  << std::setw(12) << "S core" << "\n"
                  << std::string(70, '-') << "\n";

        for (const Variant& v : variants) {
            std::vector<Stats> st = phase_stats(sync_samples(v.fc, labs, K, RUNS));

            std::cout << std::fixed << std::setprecision(2)
                      << std::left << std::setw(14) << v.name
                      << std::right << std::setw(22) << mean_std(st[0])
                      << std::setw(22) << mean_std(st[2])
                      << std::setw(11) << seq[2].mean / st[2].mean << "x\n";

            for (int j = 0; j < 3; j++)
                csv << v.name << "," << p << "," << phases[j] << "," << st[j].mean << ","
                    << st[j].std << "," << st[j].min << "," << st[j].max << ","
                    << st[j].median << "," << seq[j].mean / st[j].mean << "\n";
            csv.flush();
        }
    }
    std::cout << "\nSync results saved in " << csv_path << "\n";
}

void write_vec_rows(std::ofstream& csv, const std::string& version, int p,
                    const std::vector<Stats>& st) {
    for (int j = 0; j < 4; j++)
        csv << SIMD_MODE_NAME << "," << version << "," << p << "," << PHASES[j] << ","
            << st[j].mean << "," << st[j].std << "," << st[j].min << ","
            << st[j].max << "," << st[j].median << "\n";
}

void run_vectorization(const std::vector<cv::Mat>& images, int K, int RUNS,
                       const std::vector<int>& thread_counts, const std::string& csv_path) {
    std::cout << "===== VECTORIZATION EXPERIMENT, SIMD_MODE = " << SIMD_MODE_NAME
              << " (" << images.size() << " images, " << RUNS << " runs) =====\n"
              << "find_clusters time in ms for one pass (mean ± std)\n\n";

    std::ofstream csv(csv_path);
    csv << "simd,version,threads,phase,mean_ms,std_ms,min_ms,max_ms,median_ms\n";

    std::vector<Stats> seq = phase_stats(
            dataset_samples(get_time_SLIC_sequential_separated, get_time_SLIC_sequential,
                            images, K, RUNS));
    write_vec_rows(csv, "seq", 1, seq);

    std::cout << std::fixed << std::setprecision(2)
              << std::left  << std::setw(10) << "threads"
              << std::right << std::setw(22) << "sequential"
              << std::setw(22) << "AoS"
              << std::setw(22) << "SoA" << "\n"
              << std::string(76, '-') << "\n";

    for (int p : thread_counts) {
        omp_set_num_threads(p);

        std::vector<Stats> aos = phase_stats(
                dataset_samples(get_time_SLIC_parallel_separated, get_time_SLIC_parallel,
                                images, K, RUNS));
        std::vector<Stats> soa = phase_stats(
                dataset_samples(get_time_SLIC_soa_separated, get_time_SLIC_soa,
                                images, K, RUNS));

        write_vec_rows(csv, "aos", p, aos);
        write_vec_rows(csv, "soa", p, soa);
        csv.flush();

        std::cout << std::left  << std::setw(10) << p
                  << std::right << std::setw(22) << mean_std(seq[1])
                  << std::setw(22) << mean_std(aos[1])
                  << std::setw(22) << mean_std(soa[1]) << "\n";
    }

    std::cout << "\nVectorization results saved in " << csv_path << "\n\n";
}

std::vector<cv::Mat> load_png_images(const std::string& dir, size_t max_n) {
    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(dir))
        if (entry.path().extension() == ".png")
            paths.push_back(entry.path());
    std::sort(paths.begin(), paths.end());
    if (paths.size() > max_n) paths.resize(max_n);

    std::vector<cv::Mat> images;
    for (const fs::path& p : paths) {
        cv::Mat img = cv::imread(p.string());
        if (!img.empty()) images.push_back(img);
    }
    return images;
}

cv::Mat to_landscape(const cv::Mat& img) {
    if (img.rows <= img.cols) return img;
    cv::Mat r;
    cv::rotate(img, r, cv::ROTATE_90_CLOCKWISE);
    return r;
}

std::vector<cv::Mat> crop_to_common_size(const std::vector<cv::Mat>& images) {
    std::vector<cv::Mat> land;
    int min_w = INT_MAX, min_h = INT_MAX;
    for (const cv::Mat& img : images) {
        cv::Mat l = to_landscape(img);
        min_w = std::min(min_w, l.cols);
        min_h = std::min(min_h, l.rows);
        land.push_back(l);
    }

    std::vector<cv::Mat> out;
    for (const cv::Mat& l : land) {
        int x = (l.cols - min_w) / 2, y = (l.rows - min_h) / 2;
        out.push_back(l(cv::Rect(x, y, min_w, min_h)).clone());
    }
    return out;
}

std::vector<cv::Mat> downscale_images(const std::vector<cv::Mat>& images, double pixel_fraction) {
    if (pixel_fraction >= 1.0) return images;
    double side = std::sqrt(pixel_fraction);
    std::vector<cv::Mat> out;
    for (const cv::Mat& img : images) {
        cv::Mat r;
        cv::resize(img, r, cv::Size(), side, side, cv::INTER_AREA);
        out.push_back(r);
    }
    return out;
}

void run_div2k(const std::string& base, int RUNS) {
    const size_t N_IMAGES = 20;
    const int S_TARGET = 18;

    const std::vector<int> denominators = { 16, 8, 4, 2, 1 };

    std::vector<cv::Mat> div2k = crop_to_common_size(
            load_png_images(base + "/archive_div2k/DIV2K_valid_HR", N_IMAGES));
    if (div2k.empty()) {
        std::cerr << "No DIV2K images found in " << base << "/archive_div2k/DIV2K_valid_HR\n";
        return;
    }
    std::cout << "DIV2K: " << div2k.size() << " images, cropped to "
              << div2k[0].cols << " x " << div2k[0].rows << "\n";

    for (int d : denominators) {
        std::vector<cv::Mat> imgs = downscale_images(div2k, 1.0 / d);
        int N = imgs[0].cols * imgs[0].rows;
        int K_div = static_cast<int>(std::lround(static_cast<double>(N) / (S_TARGET * S_TARGET)));

        std::cout << "\n########## DIV2K 1/" << d << ": " << imgs[0].cols << " x " << imgs[0].rows
                  << " (" << std::fixed << std::setprecision(2) << N / 1.0e6 << " Mpx),  K = "
                  << K_div << ",  " << imgs.size() << " images ##########\n";

        if (!check_dataset(imgs, K_div)) {
            std::cerr << "Parallel versions not correct on DIV2K 1/" << d << ": skipped.\n";
            continue;
        }
        run_scaling(imgs, K_div, RUNS, { 1, 2, 4, 8 },
                    base + "/output/div2k_1_" + std::to_string(d) + ".csv");
    }
}


int count_different(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) return -1;
    int diff = 0;
    for (size_t i = 0; i < a.size(); i++)
        if (a[i] != b[i]) diff++;
    return diff;
}

std::vector<double> get_time_SLIC_soa_floodfill_separated(const cv::Mat& img, const int &K,
                                                          ConnectivityWorkspace&) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    LabImage lab = bgr2lab_soa(img);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_parallel_soa(lab, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> new_labels = reassign_labels(lab.width, lab.height, labels, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_SLIC_soa_floodfill(const cv::Mat& img, const int &K, ConnectivityWorkspace&) {
    LabImage lab = bgr2lab_soa(img);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_parallel_soa(lab, K);
    std::vector<int> new_labels = reassign_labels(lab.width, lab.height, labels, K);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<double> get_time_SLIC_soa_pconn_separated(const cv::Mat& img, const int &K,
                                                      ConnectivityWorkspace& ws) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    LabImage lab = bgr2lab_soa(img);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_parallel_soa(lab, K);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    std::vector<int> new_labels = reassign_labels_parallel(lab.width, lab.height, labels, K, ws);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_SLIC_soa_pconn(const cv::Mat& img, const int &K, ConnectivityWorkspace& ws) {
    LabImage lab = bgr2lab_soa(img);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = find_clusters_parallel_soa(lab, K);
    std::vector<int> new_labels = reassign_labels_parallel(lab.width, lab.height, labels, K, ws);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---- tempo di una passata di connettività su tutte le immagini ----
double connectivity_pass(bool parallel, const std::vector<std::vector<int>>& all_labels,
                         const std::vector<cv::Mat>& images, int K, ConnectivityWorkspace& ws) {
    double total = 0.0;
    for (size_t n = 0; n < images.size(); n++) {
        int W = images[n].cols, H = images[n].rows;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> out = parallel
                ? reassign_labels_parallel(W, H, all_labels[n], K, ws)
                : reassign_labels(W, H, all_labels[n], K);
        auto t1 = std::chrono::steady_clock::now();
        total += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return total;
}

void run_connectivity(const std::vector<cv::Mat>& images, int K, int RUNS,
                      const std::vector<int>& thread_counts, const std::string& csv_path) {
    ConnectivityWorkspace ws;                    // reused by every call to the union-find

    std::vector<std::vector<int>> all_labels;
    for (const cv::Mat& img : images)
        all_labels.push_back(find_clusters_parallel_soa(bgr2lab_soa(img), K));

    std::cout << "===== CONNECTIVITY: CORRECTNESS on " << images.size() << " images =====\n";
    bool ok = true;
    for (int p : thread_counts) {
        omp_set_num_threads(p);
        long long diff = 0;
        for (size_t n = 0; n < images.size(); n++) {
            int W = images[n].cols, H = images[n].rows;
            diff += count_different(reassign_labels(W, H, all_labels[n], K),
                                    reassign_labels_parallel(W, H, all_labels[n], K, ws));
        }
        std::cout << p << " threads: " << diff << " different pixels"
                  << (diff == 0 ? "   OK\n" : "   <-- ERROR\n");
        if (diff != 0) ok = false;
    }
    if (!ok) { std::cerr << "Parallel connectivity is not correct: timings skipped.\n"; return; }

    std::ofstream csv(csv_path);
    csv << "measure,version,threads,mean_ms,std_ms,min_ms,max_ms,median_ms,speedup\n";

    connectivity_pass(false, all_labels, images, K, ws);
    std::vector<double> s_seq;
    for (int r = 0; r < RUNS; r++) s_seq.push_back(connectivity_pass(false, all_labels, images, K, ws));
    Stats seq = compute_stats(s_seq);
    csv << "connect,seq,1," << seq.mean << "," << seq.std << "," << seq.min << ","
        << seq.max << "," << seq.median << ",1\n";

    std::cout << "\n===== CONNECTIVITY ONLY (ms per pass) =====\n"
              << "sequential flood fill: " << mean_std(seq) << "\n";
    for (int p : thread_counts) {
        omp_set_num_threads(p);
        connectivity_pass(true, all_labels, images, K, ws);
        std::vector<double> s_par;
        for (int r = 0; r < RUNS; r++) s_par.push_back(connectivity_pass(true, all_labels, images, K, ws));
        Stats par = compute_stats(s_par);
        std::cout << std::setw(2) << p << " threads union-find: " << mean_std(par)
                  << "   speedup " << std::fixed << std::setprecision(2) << seq.mean / par.mean << "x\n";
        csv << "connect,par," << p << "," << par.mean << "," << par.std << "," << par.min << ","
            << par.max << "," << par.median << "," << seq.mean / par.mean << "\n";
    }

    std::vector<Stats> core_seq = phase_stats(
            dataset_samples(get_time_SLIC_sequential_separated, get_time_SLIC_sequential,
                            images, K, RUNS));
    std::cout << "\n===== CORE TOTAL (ms per pass) =====\n"
              << "sequential: " << mean_std(core_seq[3]) << "\n";
    for (int p : thread_counts) {
        omp_set_num_threads(p);

        std::vector<Stats> soa = phase_stats(
                dataset_samples(get_time_SLIC_soa_floodfill_separated, get_time_SLIC_soa_floodfill,
                                images, K, RUNS));
        std::vector<Stats> pc = phase_stats(
                dataset_samples(get_time_SLIC_soa_pconn_separated, get_time_SLIC_soa_pconn,
                                images, K, RUNS));

        std::cout << std::fixed << std::setprecision(2)
                  << std::setw(2) << p << " threads   SoA: " << mean_std(soa[3])
                  << " (" << core_seq[3].mean / soa[3].mean << "x)   SoA + pconn: "
                  << mean_std(pc[3]) << " (" << core_seq[3].mean / pc[3].mean << "x)\n"
                  << "      find_clusters:   " << mean_std(soa[1]) << "  vs  " << mean_std(pc[1]) << "\n"
                  << "      reassign_labels: " << mean_std(soa[2]) << "  vs  " << mean_std(pc[2]) << "\n";

        const std::vector<std::pair<int, std::string>> phases = {
            { 3, "core" }, { 1, "find_clusters" }, { 2, "reassign_labels" },
        };
        for (const auto& [j, name] : phases) {
            csv << name << ",soa," << p << "," << soa[j].mean << "," << soa[j].std << ","
                << soa[j].min << "," << soa[j].max << "," << soa[j].median << ","
                << core_seq[j].mean / soa[j].mean << "\n";
            csv << name << ",soa_pconn," << p << "," << pc[j].mean << "," << pc[j].std << ","
                << pc[j].min << "," << pc[j].max << "," << pc[j].median << ","
                << core_seq[j].mean / pc[j].mean << "\n";
        }
        csv.flush();
    }
    std::cout << "\nConnectivity results saved in " << csv_path << "\n";
}

std::vector<std::vector<double>> strategy_samples(
        std::vector<int> (*fc)(const cv::Mat&, const int&, const int&),
        const std::vector<cv::Mat>& labs, int K, int RUNS) {

    for (const cv::Mat& lab : labs) {
        std::vector<int> labels = fc(lab, K, 10);
        reassign_labels(lab.cols, lab.rows, labels, K);
    }

    std::vector<std::vector<double>> samples(3);
    for (int r = 0; r < RUNS; r++) {
        double t_fc = 0.0, t_conn = 0.0, t_core = 0.0;
        for (const cv::Mat& lab : labs) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<int> labels = fc(lab, K, 10);
            auto t1 = std::chrono::steady_clock::now();
            std::vector<int> final_labels = reassign_labels(lab.cols, lab.rows, labels, K);
            auto t2 = std::chrono::steady_clock::now();

            t_fc   += std::chrono::duration<double, std::milli>(t1 - t0).count();
            t_conn += std::chrono::duration<double, std::milli>(t2 - t1).count();
            t_core += std::chrono::duration<double, std::milli>(t2 - t0).count();
        }
        samples[0].push_back(t_fc);
        samples[1].push_back(t_conn);
        samples[2].push_back(t_core);
    }
    return samples;
}

void run_strategies(const std::vector<cv::Mat>& images, const std::vector<int>& Ks, int RUNS,
                    const std::vector<int>& thread_counts, const std::string& csv_path) {
    struct Variant {
        std::string name;
        std::vector<int> (*fc)(const cv::Mat&, const int&, const int&);
    };
    const std::vector<Variant> variants = {
        { "inner_loop", find_clusters_parallel_1 },
        { "per_pixel",  find_clusters_parallel_2 },
        { "per_tile",   find_clusters_parallel   },
    };
    const std::vector<std::string> phases = { "find_clusters", "reassign_labels", "core total" };

    std::vector<cv::Mat> labs;
    for (const cv::Mat& img : images) labs.push_back(bgr2lab(img));

    std::ofstream csv(csv_path);
    csv << "K,variant,threads,phase,mean_ms,std_ms,min_ms,max_ms,median_ms,speedup\n";

    for (int K : Ks) {
        omp_set_num_threads(4);
        std::cout << "\n===== STRATEGIES, K = " << K << ": CORRECTNESS on "
                  << labs.size() << " images =====\n";
        for (const Variant& v : variants) {
            double worst = 0.0;
            for (const cv::Mat& lab : labs) {
                int W = lab.cols, H = lab.rows;
                std::vector<int> l_seq = SLIC_sequential(lab, K);
                std::vector<int> l_var = reassign_labels(W, H, v.fc(lab, K, 10), K);
                worst = std::max(worst, 100.0 * count_boundary_differences(l_seq, l_var, W, H) / (W * H));
            }
            std::cout << std::left << std::setw(12) << v.name << " worst image: "
                      << std::fixed << std::setprecision(4) << worst << "% boundary pixels"
                      << (worst < 0.5 ? "   OK\n" : "   <-- ERROR\n");
        }

        std::vector<Stats> seq = phase_stats(strategy_samples(find_clusters, labs, K, RUNS));
        for (int j = 0; j < 3; j++)
            csv << K << ",seq,1," << phases[j] << "," << seq[j].mean << "," << seq[j].std << ","
                << seq[j].min << "," << seq[j].max << "," << seq[j].median << ",1\n";
        std::cout << "\nsequential find_clusters: " << mean_std(seq[0]) << " ms\n";

        for (int p : thread_counts) {
            omp_set_num_threads(p);
            std::cout << "\n===== STRATEGIES, K = " << K << ", " << p << " THREADS =====\n"
                      << "times in ms for one pass (mean ± std)\n\n"
                      << std::left  << std::setw(12) << "variant"
                      << std::right << std::setw(22) << "find_clusters"
                      << std::setw(12) << "S fc" << "\n"
                      << std::string(46, '-') << "\n";

            for (const Variant& v : variants) {
                std::vector<Stats> st = phase_stats(strategy_samples(v.fc, labs, K, RUNS));

                std::cout << std::fixed << std::setprecision(2)
                          << std::left  << std::setw(12) << v.name
                          << std::right << std::setw(22) << mean_std(st[0])
                          << std::setw(11) << seq[0].mean / st[0].mean << "x\n";

                for (int j = 0; j < 3; j++)
                    csv << K << "," << v.name << "," << p << "," << phases[j] << ","
                        << st[j].mean << "," << st[j].std << "," << st[j].min << ","
                        << st[j].max << "," << st[j].median << ","
                        << seq[j].mean / st[j].mean << "\n";
                csv.flush();
            }
        }
    }
    std::cout << "\nStrategy results saved in " << csv_path << "\n";
}

int main() {
    const std::string base = PROJECT_DIR;
    const int K = 500;

    fs::create_directories(base + "/output");

    std::vector<cv::Mat> images = load_images(base, { "train", "val" });
    if (images.empty()) {
        std::cerr << "No images found in " << base << "/archive/images/\n";
        return 1;
    }
    long long total_pixels = 0;
    for (const cv::Mat& img : images) total_pixels += static_cast<long long>(img.cols) * img.rows;
    std::cout << "Dataset: " << images.size() << " images, "
              << total_pixels / 1.0e6 << " Mpixel,  K = " << K << "\n\n";

    omp_set_num_threads(4);
    omp_set_schedule(omp_sched_dynamic, 8);
    if (!check_dataset(images, K)) {
        std::cerr << "Parallel versions are not correct: timings skipped.\n";
        return 1;
    }

    if (RUN_SCALING) {
        const int RUNS = 5;
        run_scaling(images, K, RUNS, { 1, 2, 3, 4, 5, 6, 7, 8, 16 },
                    base + "/output/dataset_K" + std::to_string(K) + ".csv");
    }

    if (RUN_SCHEDULING) {
        const int RUNS = 5;
        std::vector<cv::Mat> subset = load_images(base, { "val" });
        run_scheduling(subset, K, RUNS, { 4, 8 },
                       base + "/output/scheduling_K" + std::to_string(K) + ".csv");
    }

    if (RUN_SYNC) {
        const int RUNS = 5;
        std::vector<cv::Mat> subset = load_images(base, { "val" });
        run_sync(subset, K, RUNS, {1, 2, 4, 8 },
                 base + "/output/sync_K" + std::to_string(K) + ".csv");
    }

    if (RUN_VECTORIZATION) {
        const int RUNS = 5;
        std::vector<cv::Mat> subset = load_images(base, { "val" });
        run_vectorization(subset, K, RUNS, { 1, 2, 4, 8, 16 },
                          base + "/output/vectorization_" + std::string(SIMD_MODE_NAME) +
                          "_K" + std::to_string(K) + ".csv");
    }

    if (RUN_DIV2K) {
        const int RUNS = 5;
        run_div2k(base, RUNS);
    }

    if (RUN_CONNECT) {
        const int RUNS = 5;
        run_connectivity(images, K, RUNS, { 1, 2, 4, 8, 16 },
                         base + "/output/connectivity_K" + std::to_string(K) + ".csv");
    }

    if (RUN_STRATEGIES) {
        const int RUNS = 5;
        std::vector<cv::Mat> subset = load_images(base, { "val" });     // 100 images
        run_strategies(subset, { 500, 2000 }, RUNS, { 1, 2, 4, 8, 16 },
                       base + "/output/strategies.csv");
    }

    return 0;
}