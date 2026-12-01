# Echoed Random Quantum Metrology

Official simulation and plotting code for the revised manuscript and its supplementary material. An earlier version is available on [arXiv](https://arxiv.org/abs/2601.16026v1).

## Setup

Run all commands from the repository root. The [Conda environment](environment.yml) pins Python 3.13.2, MPICH 4.1.1, and mpi4py 4.0.3 on x86-64 Linux. The [Python package list](requirements.txt) is also available.

```bash
conda env create -f environment.yml
conda activate metrology
mkdir -p data figures
```

Plotting requires `latex` on your `PATH`.

## Reproduce a figure

Submit the job with `sbatch <job.sh>`, then run `python <script.py> <plot option>` once the job finishes. PDFs are saved in `figures/`. The Slurm settings target the USTC supercomputer. On other clusters, adjust the partition, QoS, and task count.

| Figure(s) | Slurm job | Python script and plot options |
| --- | --- | --- |
| 2, S2, S3 | [fig2_statistics.sh](fig2_statistics.sh) | [fig2_statistics.py](fig2_statistics.py) `--plot_fig2` `--plot_figS2` `--plot_figS3` |
| 3, S5 | [fig3.sh](fig3.sh) | [fig3.py](fig3.py) plots both during the job |
| 4a | [control_error.sh](control_error.sh) | [control_error.py](control_error.py) generates the control-error data |
| 4b, 4c | [Single-photon driving (4b)](photon_loss_SinglePhotonDriving.sh) · [Two-photon driving (4c)](photon_loss_TwoPhotonDriving.sh) | [photon_loss.py](photon_loss.py) `--plot_fig4` (all three panels) |
| S1 | [figS1.sh](figS1.sh) | [figS1.py](figS1.py) `--plot_figS1` |
| S4 | [figS4.sh](figS4.sh) | [figS4.py](figS4.py) `--plot_figS4` |
| S6 | [Two-photon drive scan](figS6_scan_epsilon__TwoPhotonDriving.sh) | [figS6_scan_epsilon__TwoPhotonDriving.py](figS6_scan_epsilon__TwoPhotonDriving.py) `--plot_figS6` |
| S7 | [Gc_vs_theta0.sh](Gc_vs_theta0.sh) | [photon_loss.py](photon_loss.py) `--plot_figS7` |

## License

[MIT License](LICENSE).
