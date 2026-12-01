#!/bin/bash
#SBATCH -J Gc_vs_theta0
#SBATCH -o job-%j-%x.out -e job-%j-%x.out
#SBATCH -p CPU-192C768GB --qos=qos_cpu_192c768gb -n 102
export OMP_NUM_THREADS=1 # This is very important, otherwise the routine will run extremely slow.
##. /etc/profile.d/modules.sh

echo "Time is $(date), Directory is $PWD"
echo "This job runs on the following nodes: $SLURM_JOB_NODELIST"
echo "Allocated $SLURM_JOB_CPUS_PER_NODE cpu cores, $SLURM_NTASKS tasks in total."

mpiexec -n $SLURM_NTASKS python -m mpi4py.futures photon_loss.py --get_Gc_vs_theta0 --dim=170 --epsilon_index=6 --N=15 --tau=0.1 --driving_type='SinglePhotonDriving' --sample_index=0
mpiexec -n $SLURM_NTASKS python -m mpi4py.futures photon_loss.py --get_Gc_vs_theta0 --dim=170 --epsilon_index=10 --N=15 --tau=0.1 --driving_type='SinglePhotonDriving' --sample_index=0

mpiexec -n $SLURM_NTASKS python -m mpi4py.futures photon_loss.py --get_Gc_vs_theta0 --dim=200 --epsilon_index=13 --N=8 --tau=0.1 --driving_type='TwoPhotonDriving' --sample_index=0
mpiexec -n $SLURM_NTASKS python -m mpi4py.futures photon_loss.py --get_Gc_vs_theta0 --dim=200 --epsilon_index=10 --N=8 --tau=0.1 --driving_type='TwoPhotonDriving' --sample_index=0