# LISA Galactic Double-White-Dwarf Population Synthesis Simulation (Sequential C, OpenMP, and MPI)

**Course:** CSC 718 — Parallel Computing (Dr. Mehmood, Dakota State University)  
**Author:** Samuel Hartpence  
**Date:** December 11, 2026  

---

## 1. Overview & Problem-Generation Procedure

This repository contains modernized Sequential C, OpenMP (shared-memory), and MPI (distributed-memory) implementations of a Monte Carlo astrophysical population-synthesis simulation originally developed under Dr. Matthew J. Benacquista (Benacquista et al., 2003) to model Galactic double-white-dwarf binary populations for the Laser Interferometer Space Antenna (LISA).

### Input Data & Synthetic Population Generation
The simulation does **not** require external astrophysical catalog input files; instead, it generates synthetic populations directly from analytical probability distributions based on the Nelemans binary population synthesis model:
* **Configuration Inputs (Optional / CLI-Controlled):** Simulation parameters—total binary count ($N_b$), master random seed ($s$), frequency cutoff, and output file path—are passed directly via command-line arguments (with built-in defaults matching `input.txt` / `sim.cfg`).
* **Per-Binary Monte Carlo Procedure (`simulate_single_binary()`):**
  1. Initializes an independent, deterministic **SplitMix64** PRNG stream keyed to `(master_seed, global_binary_index)` and uses a **Box–Muller** polar transformation for Gaussian variates.
  2. Selects a white-dwarf population pairing and samples component masses ($M_1, M_2$).
  3. Samples an initial orbital period and evaluates gravitational-wave merger and frequency-cutoff constraints via **rejection sampling** (repeating candidate generation until a physically valid binary is accepted).
  4. Samples Galactic spatial coordinates $(x, y, z)$, orbital inclination/orientation angles, and initial orbital phase.
  5. Outputs a 9-double-precision parameter record per accepted binary into an indexed global catalog (preceded by an 18-line metadata header).

---

## 2. Target Computing Environments

To separate shared-memory and distributed-memory scaling behavior from single-core hardware/compiler differences, each parallel implementation was benchmarked on its dedicated PowerCyber Lab environment alongside a platform-matched sequential baseline:

| Specification | Shared-Memory OpenMP VM | Distributed-Memory MPI Cluster (`Rushmore`) |
| :--- | :--- | :--- |
| **Nodes / Topology** | Single multicore VM (`OpenMP VM`) | `RushmoreNFS` (head/NFS node) + 4 worker nodes (`Lincoln`, `Washington`, `Roosevelt`, `Jefferson`) |
| **Processor** | Intel Xeon 6728P (8 vCPUs / cores) | Intel Xeon 6728P (1 vCPU per node; 4 compute vCPUs total) |
| **Memory & Storage** | 31 GiB shared RAM; local disk | 3.8 GiB RAM per node; shared NFS (`~/nfs/CSC718/lisa_sim`) |
| **OS & Toolchain** | Ubuntu 20.04 LTS, GCC (`-O3 -march=native -fopenmp`) | Ubuntu 20.04 LTS, GCC 9.4.0 + MPICH / Hydra 3.3.2 (`-O3`) |

---

## 3. Exact Build Commands

All binaries link the C math library (`-lm`). Run these commands in the source directory (`~/lisa_sim`):

### Sequential Baseline (OpenMP VM — Host-Tuned)
```bash
gcc -O3 -march=native -Wall -Wextra generate_parametersv4.c -o generate_parametersv4 -lm
```

### Sequential Baseline (Rushmore MPI Cluster — Portable)
```bash
gcc -O3 -Wall -Wextra generate_parametersv4.c -o generate_parametersv4 -lm
```

### OpenMP Shared-Memory Implementation
```bash
gcc -O3 -march=native -fopenmp -Wall -Wextra generate_parametersv4_omp.c -o generate_parametersv4_omp -lm
```

### MPI Distributed-Memory Implementation
```bash
mpicc -O3 -Wall -Wextra generate_parametersv4_mpi.c -o generate_parametersv4_mpi -lm
```

---

## 4. Exact Run Commands & Required Arguments

### Common Command-Line Arguments
| Flag | Description | Example / Default |
| :--- | :--- | :--- |
| `-n <N>` | Number of accepted double-white-dwarf binaries to generate ($N_b$) | `-n 100000` (verify), `-n 2000000`, `-n 10000000` |
| `-s <seed>` | Master 64-bit random seed for deterministic SplitMix64 streams | `-s 12345` |
| `-o <path>` | Output catalog file path (18-line header + $N_b$ records) | `-o omp_check.dat` |
| `--overwrite` | Overwrite output file if it already exists | Required when reusing output paths |
| `--no-io` | Disable result gathering (`MPI_Gatherv`) and disk output for compute-only timing | Used for pure compute scaling sweeps (`no_io`) |

### Sequential Execution
```bash
# Compute-only benchmark (Nb = 10,000,000)
./generate_parametersv4 -n 10000000 -s 12345 --no-io

# End-to-end execution with full ASCII catalog output
./generate_parametersv4 -n 10000000 -s 12345 -o /tmp/lisa_seq.dat --overwrite
```

### OpenMP Execution (with Thread Pinning & Dynamic Scheduling)
```bash
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_SCHEDULE="dynamic,64"
export OMP_NUM_THREADS=8   # Tested across W in {1, 4, 8, 16}

# Compute-only benchmark (Nb = 10,000,000)
./generate_parametersv4_omp -n 10000000 -s 12345 --no-io

# End-to-end execution with full ASCII catalog output
./generate_parametersv4_omp -n 10000000 -s 12345 -o /tmp/lisa_omp.dat --overwrite
```

### MPI Execution on Rushmore Cluster
`machinefile.dsu` lists the four 1-vCPU worker nodes (`Lincoln`, `Washington`, `Roosevelt`, `Jefferson`). Launch from `RushmoreNFS`:
```bash
# Compute-only benchmark (P = 4 ranks, 1 rank per compute node)
mpirun --hostfile machinefile.dsu -np 4 ./generate_parametersv4_mpi -n 10000000 -s 12345 --no-io

# End-to-end execution (Compute + MPI_Gatherv + Rank 0 disk I/O; tested across P in {4, 8, 16})
mpirun --hostfile machinefile.dsu -np 4 ./generate_parametersv4_mpi -n 10000000 -s 12345 -o /tmp/lisa_mpi.dat --overwrite
```

---

## 5. Process, Thread, and Scheduling Parameters

* **OpenMP Configuration:**
  * **Thread Counts ($W$):** $\{1, 4, 8, 16\}$ threads on an 8-vCPU VM ($W = 16$ evaluates $2\times$ hypervisor/OS oversubscription).
  * **Scheduling Policy:** `dynamic` with chunk size `64` (`schedule(runtime)` with `OMP_SCHEDULE="dynamic,64"`), dynamically balancing rejection-sampling variance across threads.
  * **Thread Affinity:** `OMP_PROC_BIND=close` and `OMP_PLACES=cores` to prevent thread migration across virtual cores.
* **MPI Configuration:**
  * **Rank Counts ($P$):** $\{1, 4, 8, 16\}$ MPI ranks across 4 worker nodes ($P = 4$ maps 1 rank/node; $P = 8$ and $P = 16$ place 2 and 4 ranks/node via round-robin hostfile scheduling).
  * **Decomposition:** Static contiguous block partitioning (`N / P` binaries per rank, with remainder `N % P` distributed one each to ranks `0 .. (N % P) - 1`).
  * **Data Collection:** Custom contiguous datatype (`MPI_Type_contiguous(9, MPI_DOUBLE, ...)`) gathered onto Rank 0 via `MPI_Gatherv`.
* **GPU Configuration:** Not applicable (CPU-only OpenMP and MPI study).

---

## 6. Correctness-Verification Procedure

Because SplitMix64 PRNG streams are bound to `(master_seed, global_binary_index)` rather than thread ID or MPI rank, all implementations must produce identical physical records regardless of concurrency level.

1. **Generate Reference Catalogs ($N_b = 100,000$, `seed = 12345`, `with_io`):**
   ```bash
   ./generate_parametersv4 -n 100000 -s 12345 -o seq_check.dat --overwrite
   OMP_NUM_THREADS=4 ./generate_parametersv4_omp -n 100000 -s 12345 -o omp_check.dat --overwrite
   mpirun --hostfile machinefile.dsu -np 4 ./generate_parametersv4_mpi -n 100000 -s 12345 -o mpi_check.dat --overwrite
   ```
2. **Verify Line Counts & Header Metadata:**  
   Each catalog contains exactly `100,018` lines (`18` `#`-prefixed metadata header lines + `100,000` binary records).
3. **Byte-for-Byte Payload Verification (`diff -s` and `sha256sum`):**  
   Stripping `#` header lines (which record the implementation version string `4.0-C-SEQ`, `4.0-C-OMP`, or `4.0-C-MPI`) confirms bit-identical output across all 100,000 binary records across both VMs and compiler flag sets (logged in `verification_log.txt`):
   ```bash
   diff -s <(grep -v '^#' omp_results/seq_check.dat) <(grep -v '^#' omp_results/omp_check.dat)
   diff -s <(grep -v '^#' mpi_results/seq_check.dat) <(grep -v '^#' mpi_results/mpi_check.dat)
   diff -s <(grep -v '^#' omp_results/omp_check.dat) <(grep -v '^#' mpi_results/mpi_check.dat)
   ```

---

## 7. Timing Methodology & Platform-Matched Baselines

* **Timers:** High-resolution wall-clock timers (`omp_get_wtime()` in Sequential/OpenMP; `MPI_Wtime()` with `MPI_Barrier` synchronization in MPI) isolate setup, parallel compute kernel, `MPI_Gatherv` communication, and disk I/O stages.
* **Timing Modes:**
  * `no_io` (`--no-io`): Measures pure parallel binary-generation compute time.
  * `with_io`: Measures complete end-to-end wall-clock runtime including `MPI_Gatherv` collection (MPI) and sequential ASCII file serialization by the main thread / Rank 0.
* **Statistical Aggregation:** Every benchmark configuration was executed for **3 independent trials** (with a 15-trial replication sweep at $N_b = 10^7$ `no_io` on OpenMP), and the **median** runtime was reported to filter transient hypervisor jitter.
* **Platform-Matched Baselines:** Because the OpenMP binary used `-march=native` on an 8-vCPU VM (`T_seq = 724.56 s` at $N_b = 2 \times 10^6$; `3606.23 s` at $N_b = 10^7$) while Rushmore used portable `-O3` on a 1-vCPU node (`T_seq = 1508.89 s` at $N_b = 2 \times 10^6$; `7537.97 s` at $N_b = 10^7$), speedup ($S_p = T_{\text{seq}} / T_p$) and parallel efficiency ($E_p = S_p / P \times 100\%$) were computed strictly against each environment's own sequential baseline (`1_seq`).

---

## 8. Assumptions, Limitations, and Execution Requirements

* **Asymmetric Physical Core Limits:** The OpenMP VM provides **8 physical compute vCPUs**, whereas the Rushmore cluster provides **4 physical compute vCPUs** (`1 vCPU × 4 worker nodes`; `RushmoreNFS` serves only as head/NFS node). Consequently, $P = 8$ and $P = 16$ on MPI evaluate $2\times$ and $4\times$ node oversubscription rather than 8- or 16-node physical scaling.
* **Compiler Flag Asymmetry:** `-march=native` was enabled on the OpenMP VM (`AVX-512`/`AVX2` + `FMA`) while portable `-O3` was used on Rushmore, accounting for the ~2.09× baseline single-core speed difference.
* **Centralized Serial Output:** Formatted ASCII catalog output is serialized through the root thread or Rank 0 (`MPI_Gatherv` + `fprintf`). While negligible at $N_b = 10^7$ (<1.3% on OpenMP; 1.72% on MPI at $P = 4$), centralized text output becomes a bottleneck under MPI oversubscription (12.02% overhead at $P = 16$) and would limit scaling for $N_b \ge 10^8$ without parallel binary **MPI-IO**.
* **Reproducible RNG Scope:** Deterministic per-index SplitMix64 seeding was implemented specifically to guarantee bit-identical verification across concurrency levels; production astrophysical ensembles should vary master seeds across independent catalog realizations.