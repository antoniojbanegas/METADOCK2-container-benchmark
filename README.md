# METADOCK 2 — Container Performance on Heterogeneous Platforms

Research artifacts accompanying the manuscript **Performance Impact of Containerized METADOCK 2 on Heterogeneous Platforms**, by Antonio Jesús Banegas-Luna, Baldomero Imbernón Tudela, Carlos Martínez-Cortés, José Maria Cecilia and Horacio Pérez-Sánchez, submitted to the *Journal of Universal Computer Science (J.UCS)*.

This repository provides the available software, container recipes, molecular inputs, execution scripts, docking outputs and performance-analysis resources associated with the study. Its purpose is to facilitate inspection of the experimental workflow, reproduction of the reported descriptive performance statistics, and independent execution of the docking workloads on compatible NVIDIA GPU systems.

## Experimental design

The study compares native execution with Docker, Singularity and Apptainer on four heterogeneous CPU–GPU platforms:

| Platform | NVIDIA GPU |
| --- | --- |
| Cajal | GeForce RTX 3090 |
| Torrevieja | GeForce RTX 4090 |
| Venus | A100 |
| Jupiter | RTX PRO 6000 Blackwell Max-Q |

Eight receptor–ligand complexes are evaluated: `1B9J`, `1ELW`, `2B6N`, `2OXW`, `2OY2`, `3BS4`, `3GQ1` and `3TDD`. Three metaheuristic configurations (M1, M2 and M3) represent different computational workloads. The original study reports ten executions per condition. The available spreadsheet contains 384 aggregated execution times (four platforms × four execution environments × eight complexes × three configurations), yielding 288 container-to-native overhead estimates.

The benchmark concerns individual molecular docking workloads, not large-library throughput, multi-node scalability or Kubernetes orchestration.

## Repository structure

```text
.
├── apptainer/                  # Apptainer definition, image and launcher
├── docker/                     # Dockerfile, build and execution scripts
├── metadock_excel_analysis/    # Performance data and analysis script
├── metadock_shuttle/           # METADOCK 2 source, dependencies and configurations
├── outputs/                    # Available molecular docking outputs
├── peptidos/                   # Prepared receptor and ligand MOL2 files
├── singularity/                # Singularity definition, image and launcher
└── README.md
```

sif files for Singularity can be obtained from the corresponding links provided in the text files.

### Software and inputs

- `metadock_shuttle/`: C++/CUDA source code, Makefile, OpenBabel resources, force-field data, native launch scripts and configuration files (`config-bd-1.met`, `config-bd-2.met`, `config-bd-3.met`).
- `peptidos/`: prepared receptor and ligand structures in MOL2 format. The seven regular-size complexes use names such as `1B9J_receptor.mol2` and `1B9J_peptide_charges.mol2`; the large 3TDD complex uses `3tdd_rec.mol2` and `3tdd_lig.mol2`.
- `outputs/`: recovered docking outputs, including energies and generated molecular conformations. These files are not a complete archive of every original experimental run.
- `docker/`, `singularity/` and `apptainer/`: container-specific resources and launchers. Large SIF images may be distributed separately through the release assets or a linked archive.

### Performance data and analysis

```text
metadock_excel_analysis/
├── README.md
├── singularity.xlsx             # Original experimental workbook (place here)
├── analyze_excel.py
└── results/
    ├── aggregate_times.csv
    ├── individual_overheads.csv
    ├── runtime_summary.csv
    ├── platform_summary.csv
    ├── transfer_times.csv
    ├── figure5_descriptive.pdf
    └── figure5_descriptive.png
```

The workbook is the reference dataset for the reported aggregate performance results. The `PARA PAPER` worksheet contains the execution times; `VENUS` contains the native and Docker transfer measurements. The workbook also contains docking-score data.

## Requirements for executing docking workloads

- Linux on a compatible x86-64 system with an NVIDIA GPU and compatible host driver.
- CUDA Toolkit and a compatible C++ compiler, GNU Make and OpenBabel dependencies for native compilation.
- Docker with NVIDIA GPU support (NVIDIA Container Toolkit), Singularity or Apptainer, depending on the execution environment.
- Sufficient GPU memory, disk space and computational time for the selected complex. In particular, 3TDD is a substantially more demanding workload.

The manuscript reports GCC 12.3.0 with `-O3` and CUDA Toolkit 11.8 for compilation, and an Ubuntu 22.04/CUDA 11.8 container baseline. The recovered Docker and Apptainer recipes currently reference CUDA 12.3, whereas the recovered Singularity recipe references CUDA 11.8. These recipes should not be treated as verified copies of the original experimental images. See **Artifact provenance and limitations** below.

## Running METADOCK 2

The following instructions describe the available execution workflow. They have not been independently validated on all four experimental platforms. Before running, review the Makefile, configuration files and launcher paths for your system. The supplied Makefile targets `sm_75`, `sm_80` and `sm_86`; compilation for other GPU architectures may require changes and an appropriate toolkit.

### Native execution

From the repository root:

```bash
cd metadock_shuttle
make
```

The build must produce the executable `energy` and the CUDA library `cuda_kernels.a` required by the container recipes. Verify the build and runtime library paths before proceeding. The native launcher `run-sin-colas-peptidos.sh` illustrates the complete set of docking workloads.

Example of a single docking calculation, from `metadock_shuttle/`, after configuring its dependencies and local paths:

```bash
mkdir -p pdbqt_dir ../new_runs/native/1B9J-M1
bash ./metadock.sh -BD config-bd-1.met force_field.dat pdbqt_dir \
  ../new_runs/native/1B9J-M1/ \
  ../peptidos/1B9J_receptor.mol2 \
  ../peptidos/1B9J_peptide_charges.mol2
```

The command uses the available M1 configuration; verify it against Table 2 of the manuscript before attempting to reproduce the original benchmark.

### Docker

The supplied Dockerfile copies `metadock_shuttle/` into `/opt`. Once the required binaries and dependencies have been prepared, the following command uses the repository root as the build context:

```bash
docker build -f docker/Dockerfile -t docker-metadock .
```

Use the Docker execution script as a reference for the application arguments, GPU access and bind mounts. Restrict GPU access according to local scheduler and security policies. Review the original build and cleanup scripts before using them.

### Singularity and Apptainer

Use the available SIF images if provided with the release. Otherwise, inspect the definition files `metadockOfficial.def` (Singularity) and `metadockapptainer.def` (Apptainer) and adapt their `%files` paths to the local repository layout. The required binaries and libraries must be present before building.

The original launchers use `singularity exec --nv` and `apptainer exec --nv`, respectively, to enable access to the NVIDIA GPU. Review the image paths, working directory, bind mounts and internal executable location before running them. The original image names in the launchers are `metadock2.sif` and `metadockApptainer.sif`.

### Preserving new measurements

Do not run the original launchers directly against the archived `outputs/` directory: METADOCK 2 and its scripts can overwrite existing results. Use a separate directory for each platform, runtime, receptor, configuration and repetition, and retain the complete standard output and error logs. Record the software versions, GPU identifier, random seed, image checksum and exact command for each run.

## Reproducing the performance analysis

This part of the repository can be used without compiling METADOCK 2 or accessing a GPU. It requires Python 3 and the packages `pandas`, `numpy`, `matplotlib` and `openpyxl`.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy matplotlib openpyxl
cd metadock_excel_analysis
python analyze_excel.py singularity.xlsx results
```

Place the original `singularity.xlsx` workbook inside `metadock_excel_analysis/` before running the command, or pass its actual path as the first argument. The script does not modify the workbook. Use a different output directory if you wish to preserve the distributed CSV files and figures unchanged.

For every platform, receptor and metaheuristic configuration, overhead is calculated relative to its matching native execution:

$$
O = 100\,\frac{T_{container}-T_{native}}{T_{native}}
$$

Positive values indicate longer execution times and negative values indicate shorter execution times. The aggregated overhead is an unweighted arithmetic mean of the individual overheads, with 24 estimates per platform–runtime combination and 96 per container technology. The analysis additionally reports absolute overhead, median, interquartile range and the percentages within the ±0.5% and ±1% intervals.

The regenerated descriptive results include 223 of 288 overhead estimates within ±1% (77.43%), 202 within ±0.5% (70.14%), a global mean signed overhead of −0.241% and a mean absolute overhead of 0.577%.

## Artifact provenance and limitations

The repository distinguishes reproduction of the published numerical analysis from exact replication of the original software environment and executions.

- The original workbook is the reference for the reported numerical results. The available docking outputs, source snapshot, container recipes and configuration files may include revisions made after the original experiments. They should not be interpreted as a complete, verified snapshot of every historical run.
- The recovered M1–M3 configuration files do not fully match the parameter sets in Table 2 of the manuscript. Consult Table 2 when reconstructing the original workloads; any reconstructed configuration should be identified as such and validated before use.
- The recovered configurations specify a fixed manual seed of 1, with automatic seed generation disabled. This documents the available files, not independently verified seed provenance for every historical run.
- The individual timings and standard deviations of the ten historical repetitions are not included in the currently available aggregate dataset. The analysis script therefore does not reconstruct repetitions or calculate repeated-run confidence intervals. Dispersion across benchmark configurations is distinct from measurement uncertainty within a condition.
- The available source includes GPU timing instrumentation. Its internal `Time Total FLEX` timer measures the flexible docking optimization region rather than the complete container lifecycle; its use for the published timing values should be confirmed before treating this as the original measurement protocol. The instrumented GPU regions can include preparation and allocation operations in addition to transfers.
- Exact replication depends on compatible GPU drivers, hardware, software versions, input structures and verified configurations. The source and container build workflow have not been independently validated on all four original platforms.

## Versioning and citation

For research use, cite the accompanying manuscript and the exact repository release or commit used. The versioned release should include the corresponding data and software artifacts, or explicit links to externally hosted container images, together with their SHA-256 checksums. Do not rely solely on a mutable branch for identifying an experimental version.

**Manuscript:** Banegas-Luna, A. J., Imbernón Tudela, B., Martínez-Cortés, C., Cecilia, J. M., and Pérez-Sánchez, H. *Performance Impact of Containerized METADOCK 2 on Heterogeneous Platforms*. Journal of Universal Computer Science (submitted manuscript).

**Original METADOCK 2 method:** Imbernón et al. (2021). *MetaDOCK 2: a high-throughput parallel metaheuristic scheme for molecular docking*. Bioinformatics, 37(11), 1515–1520.

## Licensing and contact

Software and third-party dependencies remain subject to their respective licenses. Consult the applicable license terms and permissions before redistribution or reuse. Availability in this repository does not imply a new license for third-party components.

For questions about the benchmark, data or execution workflow, please use the repository's issue tracker or contact the manuscript authors.
