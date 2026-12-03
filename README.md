# Parallel SLIC superpixels (OpenMP + SIMD)

Sequential and parallel implementations of SLIC superpixel segmentation in C++20,
parallelized with OpenMP and vectorized with `#pragma omp simd`.

## Layout

| Folder | Content |
|---|---|
| `include/` | `slic.h` (public interface), `slic_internal.h`, `slic_variants.h` |
| `src/` | the algorithm: sequential, AoS, SoA, connectivity, experimental variants |
| `bench/` | timing, correctness checks, datasets, experiments, `main.cpp` |
| `plots/` | `plots.py`: figures and LaTeX tables from the CSV files |
| `output/csv/` | results of the experiments |

## Build

```bash
cmake -B cmake-build-release -DCMAKE_BUILD_TYPE=Release            # SIMD build (default)
cmake -B cmake-build-release-scalar -DCMAKE_BUILD_TYPE=Release -DSIMD_MODE=none
cmake --build cmake-build-release
```

## Run

```bash
./cmake-build-release/slic_bench correctness        # correctness check only
./cmake-build-release/slic_bench scaling            # one experiment
./cmake-build-release/slic_bench scheduling sync    # several experiments
./cmake-build-release/slic_bench all                # every experiment
```

Experiments: `scaling`, `scheduling`, `sync`, `vectorization`, `div2k`, `connectivity`,
`strategies`. The correctness check always runs first. Run without thread binding
(`OMP_PLACES` and `OMP_PROC_BIND` unset) and on AC power, as in the report.

## Datasets

- BSDS500: `archive/images/{train,val}/*.jpg`
- DIV2K validation set: `archive_div2k/DIV2K_valid_HR/*.png`
