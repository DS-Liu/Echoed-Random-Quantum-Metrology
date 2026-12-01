# Echoed Random Quantum Metrology

[![arXiv:2601.16026](https://img.shields.io/badge/arXiv-2601.16026-b31b1b.svg)](https://arxiv.org/abs/2601.16026)

Official simulation code for *Echoed Random Quantum Metrology*. An earlier version of the manuscript is available on [arXiv](https://arxiv.org/abs/2601.16026).

## Installation

The reference environment uses Python 3.13.2, MPICH 4.1.1, and mpi4py 4.0.3 on x86-64 Linux. Its Conda and pip dependencies are pinned in [environment.yml](environment.yml).

From the repository root, create and activate the environment.

```bash
conda env create -f environment.yml
conda activate metrology
```

The plotting scripts use LaTeX to render figure labels. Make sure the `latex` executable is on your `PATH`. The Python package versions are also listed in [requirements.txt](requirements.txt).

## Reproducing the figures

Figure numbers follow the revised manuscript and its supplementary material.

| Scripts | Main-text figure | Supplementary figures |
| --- | --- | --- |
| [fig2_statistics.py](fig2_statistics.py) | 2 | S2, S3 |
| [fig3.py](fig3.py) | 3 | S5 |
| [control_error.py](control_error.py) | 4a (control-error data) | — |
| [photon_loss.py](photon_loss.py) | 4 (photon-loss results) | S7 |
| [figS1.py](figS1.py) | — | S1 |
| [figS4.py](figS4.py) | — | S4 |
| [figS6_scan_epsilon__TwoPhotonDriving.py](figS6_scan_epsilon__TwoPhotonDriving.py) | — | S6 |

## Cluster jobs

Use the shell scripts (`*.sh`) to run simulations on the supercomputer at the University of Science and Technology of China (USTC).

## License

The code is released under the [MIT License](LICENSE).
