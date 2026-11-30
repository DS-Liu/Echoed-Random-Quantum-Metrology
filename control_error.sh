#!/bin/bash
#SBATCH -J control_error
#SBATCH -o job-%j-%x.out -e job-%j-%x.out
#SBATCH -p CPU-192C768GB --qos=qos_cpu_192c768gb -n 251
##SBATCH -p test --qos=qos_test -n 128
export OMP_NUM_THREADS=1 # This is very important, otherwise the routine will run extremely slow.
##. /etc/profile.d/modules.sh

echo "Time is $(date), Directory is $PWD"
echo "This job runs on the following nodes: $SLURM_JOB_NODELIST"
echo "Allocated $SLURM_JOB_CPUS_PER_NODE cpu cores, $SLURM_NTASKS tasks in total."

export TMPDIR=$SLURM_SUBMIT_DIR/tmp_$SLURM_JOB_ID
mkdir -p $TMPDIR

mpiexec -n $SLURM_NTASKS python -m mpi4py.futures control_error.py --get_Gc_random --driving_type='SinglePhotonDriving' --dim=210 --epsilon=40 --N=75 --tau=0.02
mpiexec -n $SLURM_NTASKS python -m mpi4py.futures control_error.py --get_Gc_random --driving_type='TwoPhotonDriving' --dim=210 --epsilon=6 --N=40 --tau=0.02

rm -rf $TMPDIR