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

## Plotting data

The numerical data used by the plotting scripts are available on [Zenodo (DOI 10.5281/zenodo.24789449)](https://doi.org/10.5281/zenodo.24789449).

Extract the downloaded files so that the `data/` directory sits next to `utils.py`. From the repository root, activate the environment described in [Setup](#setup). The plotting commands read the archived data and write the figures to `figures/`.

- **Figs. 2, S2 and S3** use the single-photon drive scan in `data/scan_epsilon__SinglePhotonDriving/`. **Fig. S6** uses the two-photon drive scan in `data/scan_epsilon__TwoPhotonDriving/`.
- **Fig. 3** reads `data/QFI_bounds.npz`. **Fig. S5** uses the saved probe states in `data/ensemble_psis.npy`.
- **Fig. 4a** uses the arrays in `data/control_error/`. **Figs. 4b, 4c and S7** use the arrays in `data/photon_loss/`.
- **Fig. S1** reads `Gc_depolarizing.npy`, `Gc_measurement.npy` and `Gq_measurement.npy` from `data/`. **Fig. S4** reads `subPlanckScale.npy` and `nonGaussian.npy` from the same directory.

For example, to redraw Fig. 3 and Fig. S5 from the saved results, run

```bash
mkdir -p figures
python -c "from fig3 import QFI_bound, phase; QFI_bound(run=False, plot=True); phase()"
```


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
