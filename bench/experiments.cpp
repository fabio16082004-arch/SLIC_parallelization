//
// Experiments of the report. Each one writes its results to a CSV file.
//

#include <omp.h>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <algorithm>
#include <vector>
#include <string>
#include <utility>
#include <cmath>
#include <chrono>
#include <sys/resource.h>
#include "slic.h"
#include "slic_variants.h"
#include "benchmark.h"
#include "correctness.h"
#include "datasets.h"
#include "experiments.h"

static std::vector<std::vector<double>> dataset_samples(
        std::vector<double> (*separated)(const cv::Mat&, const int&, ConnectivityWorkspace&),
        double (*total)(const cv::Mat&, const int&, ConnectivityWorkspace&),
        const std::vector<cv::Mat>& images, int K, int RUNS) {

    ConnectivityWorkspace ws;

    for (const cv::Mat& img : images) {
        separated(img, K, ws);
        total(img, K, ws);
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

static std::vector<Stats> phase_stats(const std::vector<std::vector<double>>& samples) {
    std::vector<Stats> s(samples.size());
    for (size_t j = 0; j < samples.size(); j++)
        s[j] = compute_stats(samples[j]);
    return s;
}

const std::vector<std::string> PHASES = { "bgr2lab", "find_clusters", "reassign_labels", "core total" };

struct CoreTimes {
    double wall = 0.0, user = 0.0, sys = 0.0;     // ms
};

static double timeval_ms(const timeval& tv) {
    return tv.tv_sec * 1e3 + tv.tv_usec / 1e3;
}

static CoreTimes interval_times(const rusage& r0, const rusage& r1,
                         std::chrono::steady_clock::time_point t0,
                         std::chrono::steady_clock::time_point t1) {
    CoreTimes t;
    t.wall = std::chrono::duration<double, std::milli>(t1 - t0).count();
    t.user = timeval_ms(r1.ru_utime) - timeval_ms(r0.ru_utime);
    t.sys  = timeval_ms(r1.ru_stime) - timeval_ms(r0.ru_stime);
    return t;
}

static CoreTimes core_times_sequential(const cv::Mat& img, const int& K, ConnectivityWorkspace&) {
    cv::Mat lab = bgr2lab(img);
    rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = SLIC_sequential(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    getrusage(RUSAGE_SELF, &r1);
    return interval_times(r0, r1, t0, t1);
}

static CoreTimes core_times_aos(const cv::Mat& img, const int& K, ConnectivityWorkspace&) {
    cv::Mat lab = bgr2lab(img);
    rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = SLIC_parallel_aos(lab, K);
    auto t1 = std::chrono::steady_clock::now();
    getrusage(RUSAGE_SELF, &r1);
    return interval_times(r0, r1, t0, t1);
}

static CoreTimes core_times_soa(const cv::Mat& img, const int& K, ConnectivityWorkspace& ws) {
    LabImage lab = bgr2lab_soa(img);
    rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> labels = SLIC_parallel_soa(lab, K, ws);
    auto t1 = std::chrono::steady_clock::now();
    getrusage(RUSAGE_SELF, &r1);
    return interval_times(r0, r1, t0, t1);
}

static std::vector<std::vector<double>> cpu_samples(CoreTimes (*core)(const cv::Mat&, const int&, ConnectivityWorkspace&),
                                             const std::vector<cv::Mat>& images, int K, int RUNS) {
    ConnectivityWorkspace ws;
    for (const cv::Mat& img : images) core(img, K, ws);

    std::vector<std::vector<double>> samples(3);
    for (int r = 0; r < RUNS; r++) {
        CoreTimes sum;
        for (const cv::Mat& img : images) {
            CoreTimes t = core(img, K, ws);
            sum.wall += t.wall;
            sum.user += t.user;
            sum.sys += t.sys;
        }
        samples[0].push_back(sum.wall);
        samples[1].push_back(sum.user);
        samples[2].push_back(sum.sys);
    }
    return samples;
}

static void write_cpu_row(std::ofstream& csv, const std::string& version, int p,
                   const std::vector<Stats>& c) {
    double utilization = (c[1].mean + c[2].mean) / (p * c[0].mean);
    csv << version << "," << p << "," << c[0].mean << "," << c[0].std << ","
        << c[1].mean << "," << c[1].std << "," << c[2].mean << "," << c[2].std << ","
        << utilization << "\n";
}

static void print_cpu_row(const std::string& version, int p, const std::vector<Stats>& c) {
    double utilization = (c[1].mean + c[2].mean) / (p * c[0].mean);
    std::cout << std::fixed << std::setprecision(2)
              << std::left << std::setw(10) << version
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
            dataset_samples(get_time_sequential_separated, get_time_sequential,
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
                dataset_samples(get_time_aos_separated, get_time_aos,
                                images, K, RUNS));
        std::vector<Stats> soa = phase_stats(
                dataset_samples(get_time_soa_separated, get_time_soa,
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
                  << std::setw(w_s) << "S AoS"
                  << std::setw(w_s) << "S SoA" << "\n";
        std::cout << line << "\n";

        std::cout << std::fixed << std::setprecision(2);
        for (int j = 0; j < 4; j++) {
            if (j == 3) std::cout << line << "\n";
            double s_aos = seq[j].mean / aos[j].mean;
            double s_soa = seq[j].mean / soa[j].mean;

            std::cout << std::left << std::setw(w_name) << PHASES[j]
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
        csv.flush();

        std::cout << "\nCPU time of the core (ms per pass, summed over all threads)\n"
                  << std::left << std::setw(10) << "version"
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
        { omp_sched_static, "static"},
        { omp_sched_dynamic,"dynamic"},
        { omp_sched_guided,"guided"},
    };
    const std::vector<int> chunks = { 0, 1, 2, 4, 8, 16, 32 };   // 0 = default del tipo

    std::cout << "Scheduling experiment on " << images.size() << " images, "
              << RUNS << " runs per configuration\n"
              << "Measuring sequential reference...\n";
    std::vector<Stats> seq = phase_stats(
            dataset_samples(get_time_sequential_separated, get_time_sequential,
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
                        dataset_samples(get_time_aos_separated, get_time_aos,
                                        images, K, RUNS));
                std::vector<Stats> soa = phase_stats(
                        dataset_samples(get_time_soa_separated, get_time_soa,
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

static std::vector<std::vector<double>> sync_samples(
        std::vector<int> (*fc)(const LabImage&, const int&, const int&),
        const std::vector<LabImage>& labs, int K, int RUNS) {

    for (const LabImage& lab : labs) {
        std::vector<int> labels = fc(lab, K, 10);
        enforce_connectivity_floodfill(lab.width, lab.height, labels, K);
    }

    std::vector<std::vector<double>> samples(3);
    for (int r = 0; r < RUNS; r++) {
        double t_fc = 0.0, t_conn = 0.0, t_core = 0.0;
        for (const LabImage& lab : labs) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<int> labels = fc(lab, K, 10);
            auto t1 = std::chrono::steady_clock::now();
            std::vector<int> final_labels = enforce_connectivity_floodfill(lab.width, lab.height, labels, K);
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
        {"reduction", find_clusters_soa_reduction},
        {"atomic",find_clusters_soa_atomic},
        {"critical", find_clusters_soa_critical}
    };
    const std::vector<std::string> phases = { "find_clusters", "reassign_labels", "core total" };

    std::vector<LabImage> labs;
    for (const cv::Mat& img : images) labs.push_back(bgr2lab_soa(img));

    omp_set_num_threads(8);
    std::cout << "===== SYNC VARIANTS: CORRECTNESS on " << images.size() << " images =====\n";
    for (const Variant& v : variants) {
        double worst = 0.0;
        for (size_t i = 0; i < images.size(); i++) {
            cv::Mat lab_aos = bgr2lab(images[i]);
            int W = images[i].cols, H = images[i].rows;
            std::vector<int> l_seq = SLIC_sequential(lab_aos, K);
            std::vector<int> l_var = enforce_connectivity_floodfill(W, H, v.fc(labs[i], K, 10), K);
            worst = std::max(worst,100.0 * count_boundary_differences(l_seq, l_var, W, H) / (W * H));
        }
        std::cout << std::left << std::setw(14) << v.name << " worst image: "
                  << std::fixed << std::setprecision(4) << worst << "% boundary pixels"
                  << (worst < 0.5 ? "   OK\n" : "   <-- ERROR\n");
    }

    std::cout << "\nMeasuring sequential reference...\n";
    std::vector<Stats> seq4 = phase_stats(
            dataset_samples(get_time_sequential_separated, get_time_sequential,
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
                  << std::left << std::setw(14) << "variant"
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

static void write_vec_rows(std::ofstream& csv, const std::string& version, int p,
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
            dataset_samples(get_time_sequential_separated, get_time_sequential,
                            images, K, RUNS));
    write_vec_rows(csv, "seq", 1, seq);

    std::cout << std::fixed << std::setprecision(2)
              << std::left << std::setw(10) << "threads"
              << std::right << std::setw(22) << "sequential"
              << std::setw(22) << "AoS"
              << std::setw(22) << "SoA" << "\n"
              << std::string(76, '-') << "\n";

    for (int p : thread_counts) {
        omp_set_num_threads(p);

        std::vector<Stats> aos = phase_stats(
                dataset_samples(get_time_aos_separated, get_time_aos,
                                images, K, RUNS));
        std::vector<Stats> soa = phase_stats(
                dataset_samples(get_time_soa_separated, get_time_soa,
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

void run_div2k(const std::string& base, const std::string& out_dir, int RUNS) {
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
                    out_dir + "/div2k_1_" + std::to_string(d) + ".csv");
    }
}

static double connectivity_pass(bool parallel, const std::vector<std::vector<int>>& all_labels,
                         const std::vector<cv::Mat>& images, int K, ConnectivityWorkspace& ws) {
    double total = 0.0;
    for (size_t n = 0; n < images.size(); n++) {
        int W = images[n].cols, H = images[n].rows;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> out = parallel
                ? enforce_connectivity_unionfind(W, H, all_labels[n], K, ws)
                : enforce_connectivity_floodfill(W, H, all_labels[n], K);
        auto t1 = std::chrono::steady_clock::now();
        total += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return total;
}

void run_connectivity(const std::vector<cv::Mat>& images, int K, int RUNS,
                      const std::vector<int>& thread_counts, const std::string& csv_path) {
    ConnectivityWorkspace ws;

    std::vector<std::vector<int>> all_labels;
    for (const cv::Mat& img : images)
        all_labels.push_back(find_clusters_soa(bgr2lab_soa(img), K));

    std::cout << "===== CONNECTIVITY: CORRECTNESS on " << images.size() << " images =====\n";
    bool ok = true;
    for (int p : thread_counts) {
        omp_set_num_threads(p);
        long long diff = 0;
        for (size_t n = 0; n < images.size(); n++) {
            int W = images[n].cols, H = images[n].rows;
            diff += count_different(enforce_connectivity_floodfill(W, H, all_labels[n], K),
                                    enforce_connectivity_unionfind(W, H, all_labels[n], K, ws));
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
        connectivity_pass(true, all_labels, images, K, ws);          // riscaldamento
        std::vector<double> s_par;
        for (int r = 0; r < RUNS; r++) s_par.push_back(connectivity_pass(true, all_labels, images, K, ws));
        Stats par = compute_stats(s_par);
        std::cout << std::setw(2) << p << " threads union-find: " << mean_std(par)
                  << "   speedup " << std::fixed << std::setprecision(2) << seq.mean / par.mean << "x\n";
        csv << "connect,par," << p << "," << par.mean << "," << par.std << "," << par.min << ","
            << par.max << "," << par.median << "," << seq.mean / par.mean << "\n";
    }

    std::vector<Stats> core_seq = phase_stats(
            dataset_samples(get_time_sequential_separated, get_time_sequential,
                            images, K, RUNS));
    std::cout << "\n===== CORE TOTAL (ms per pass) =====\n"
              << "sequential: " << mean_std(core_seq[3]) << "\n";
    for (int p : thread_counts) {
        omp_set_num_threads(p);

        std::vector<Stats> soa = phase_stats(
                dataset_samples(get_time_soa_floodfill_separated, get_time_soa_floodfill,
                                images, K, RUNS));
        std::vector<Stats> pc = phase_stats(
                dataset_samples(get_time_soa_unionfind_separated, get_time_soa_unionfind,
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

static std::vector<std::vector<double>> strategy_samples(
        std::vector<int> (*fc)(const cv::Mat&, const int&, const int&),
        const std::vector<cv::Mat>& labs, int K, int RUNS) {

    for (const cv::Mat& lab : labs) {
        std::vector<int> labels = fc(lab, K, 10);
        enforce_connectivity_floodfill(lab.cols, lab.rows, labels, K);
    }

    std::vector<std::vector<double>> samples(3);
    for (int r = 0; r < RUNS; r++) {
        double t_fc = 0.0, t_conn = 0.0, t_core = 0.0;
        for (const cv::Mat& lab : labs) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<int> labels = fc(lab, K, 10);
            auto t1 = std::chrono::steady_clock::now();
            std::vector<int> final_labels = enforce_connectivity_floodfill(lab.cols, lab.rows, labels, K);
            auto t2 = std::chrono::steady_clock::now();

            t_fc += std::chrono::duration<double, std::milli>(t1 - t0).count();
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
        {"inner_loop", find_clusters_aos_inner_loop},
        {"per_pixel",find_clusters_aos_per_pixel},
        {"per_tile",find_clusters_aos},
    };
    const std::vector<std::string> phases = {"find_clusters", "reassign_labels", "core total" };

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
                std::vector<int> l_var = enforce_connectivity_floodfill(W, H, v.fc(lab, K, 10), K);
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
