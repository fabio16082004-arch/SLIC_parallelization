//
// Benchmark driver. The experiments to run are chosen on the command line:
//
//   ./slic_bench correctness                 only the correctness check
//   ./slic_bench scaling                     one experiment
//   ./slic_bench scheduling sync             several experiments, in order
//   ./slic_bench all                         every experiment
//
// The correctness check on the 300 BSDS500 images always runs first: if it
// fails, no timing is performed. Results are written to output/csv/.
//

#include <omp.h>
#include <iostream>
#include <filesystem>
#include <string>
#include <vector>
#include "slic.h"
#include "correctness.h"
#include "datasets.h"
#include "experiments.h"

namespace fs = std::filesystem;

const int K = 500;
const int RUNS = 5;

const std::vector<std::string> EXPERIMENTS = {
    "scaling", "scheduling", "sync", "vectorization", "div2k", "connectivity", "strategies"
};

void print_usage(const char* program) {
    std::cerr << "Usage: " << program << " <experiment> [<experiment> ...]\n"
              << "Experiments: correctness, all";
    for (const std::string& e : EXPERIMENTS) std::cerr << ", " << e;
    std::cerr << "\n";
}

bool is_valid(const std::string& name) {
    if (name == "correctness" || name == "all") return true;
    for (const std::string& e : EXPERIMENTS)
        if (e == name) return true;
    return false;
}

void run_experiment(const std::string& name, const std::string& base, const std::string& out,
                    const std::vector<cv::Mat>& images) {
    const std::string k = std::to_string(K);

    if (name == "scaling")
        run_scaling(images, K, RUNS, { 1, 2, 3, 4, 5, 6, 7, 8, 16 },
                    out + "/dataset_K" + k + ".csv");
    else if (name == "scheduling")
        run_scheduling(load_images(base, { "val" }), K, RUNS, { 4, 8 },
                       out + "/scheduling_K" + k + ".csv");
    else if (name == "sync")
        run_sync(load_images(base, { "val" }), K, RUNS, { 1, 2, 4, 8 },
                 out + "/sync_K" + k + ".csv");
    else if (name == "vectorization")
        run_vectorization(load_images(base, { "val" }), K, RUNS, { 1, 2, 4, 8, 16 },
                          out + "/vectorization_" + std::string(SIMD_MODE_NAME) + "_K" + k + ".csv");
    else if (name == "div2k")
        run_div2k(base, out, RUNS);
    else if (name == "connectivity")
        run_connectivity(images, K, RUNS, { 1, 2, 4, 8, 16 },
                         out + "/connectivity_K" + k + ".csv");
    else if (name == "strategies")
        run_strategies(load_images(base, { "val" }), { 500, 2000 }, RUNS, { 1, 2, 4, 8, 16 },
                       out + "/strategies.csv");
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    std::vector<std::string> requested;
    for (int i = 1; i < argc; i++) {
        std::string name = argv[i];
        if (!is_valid(name)) {
            std::cerr << "Unknown experiment: " << name << "\n";
            print_usage(argv[0]);
            return 1;
        }
        if (name == "all") requested.insert(requested.end(), EXPERIMENTS.begin(), EXPERIMENTS.end());
        else if (name != "correctness") requested.push_back(name);
    }

    const std::string base = PROJECT_DIR;
    const std::string out  = base + "/output/csv";
    fs::create_directories(out);

    std::vector<cv::Mat> images = load_images(base, { "train", "val" });
    if (images.empty()) {
        std::cerr << "No images found in " << base << "/archive/images/\n";
        return 1;
    }
    long long total_pixels = 0;
    for (const cv::Mat& img : images) total_pixels += static_cast<long long>(img.cols) * img.rows;
    std::cout << "Dataset: " << images.size() << " images, "
              << total_pixels / 1.0e6 << " Mpixel,  K = " << K << "\n\n";

    omp_set_num_threads(8);
    omp_set_schedule(omp_sched_dynamic, 8);
    if (!check_dataset(images, K)) {
        std::cerr << "Parallel versions are not correct: timings skipped.\n";
        return 1;
    }

    for (const std::string& name : requested)
        run_experiment(name, base, out, images);

    return 0;
}
