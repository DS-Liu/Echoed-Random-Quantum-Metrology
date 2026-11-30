# Echoed Random Quantum Metrology

[![arXiv:2601.16026](https://img.shields.io/badge/arXiv-2601.16026-b31b1b.svg)](https://arxiv.org/abs/2601.16026)

Official simulation code for *Echoed Random Quantum Metrology*. An earlier version of the manuscript is available on [arXiv](https://arxiv.org/abs/2601.16026).

## Installation

The Python package versions used for the simulations are listed in [requirements.txt](requirements.txt). Activate your Python environment and run the following command from the repository root.

```bash
python -m pip install -r requirements.txt
```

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
