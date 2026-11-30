from functools import partial
from pathlib import Path
from argparse import ArgumentParser

import numpy as np
from mpi4py.futures import MPIPoolExecutor
from tqdm import tqdm

from utils import timing
from fig2_statistics import forward, Gq_Gc_thetab_QFI_CFI

path = Path('data/control_error')
path.mkdir(parents=True, exist_ok=True)


@timing
def get_Gc_random(driving_type, dim, epsilon, N, tau, clip):
    rng = np.random.default_rng(2029)
    driving_list = rng.uniform(-epsilon, epsilon, size=(2, N))
    np.save(f'data/control_error/drivinglist_{driving_type}_Randomzied_dim{dim}_epsilon{epsilon}_N{N}_tau{tau}.npy', driving_list)
    n_ev, psi0 = forward(dim, tau, driving_type, driving_list)
    Gc = Gq_Gc_thetab_QFI_CFI(psi0[-1])[1]
    print(f'Randomzied metrology without control error, nbar: {n_ev[-1]:.2f}, Gc: {Gc:.2f}')
    
    Delta_epsilon = epsilon * np.linspace(0, .03, 51)
    repeat = 1000
    dl = np.zeros((repeat, len(Delta_epsilon), 2, N))
    for i in range(repeat):
        for j in range(len(Delta_epsilon)):
            dl[i, j] = driving_list + rng.normal(loc=0, scale=Delta_epsilon[j], size=(2, N))
    if clip:
        dl = np.clip(dl, -epsilon, epsilon)
    
    psi0 = np.empty((repeat*len(Delta_epsilon)), dtype=object)
    Gc = np.zeros((repeat*len(Delta_epsilon)))
    with MPIPoolExecutor() as executor:
        result = executor.map(partial(forward, dim, tau, driving_type), dl.reshape(-1, 2, N))
        for i, res in enumerate(tqdm(result, total=repeat*len(Delta_epsilon), desc='forward')):
            _, _psi0 = res
            psi0[i] = _psi0[-1]

        result = executor.map(Gq_Gc_thetab_QFI_CFI, psi0)
        for i, res in enumerate(tqdm(result, total=repeat*len(Delta_epsilon), desc='Gc')):
            Gc[i] = res[1]
    Gc = Gc.reshape((repeat, len(Delta_epsilon)))
    np.save(f'data/control_error/Gc_{driving_type}_Randomized_dim{dim}_epsilon{epsilon}_N{N}_tau{tau}_clip{clip}.npy', Gc)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--get_Gc_random', action='store_true')
    parser.add_argument('--driving_type', choices=['SinglePhotonDriving', 'TwoPhotonDriving'])
    parser.add_argument('--dim', type=int)
    parser.add_argument('--epsilon', type=float)
    parser.add_argument('--N', type=int)
    parser.add_argument('--tau', type=float)
    parser.add_argument('--clip', action='store_true')
    args = parser.parse_args()

    if args.get_Gc_random:
        get_Gc_random(args.driving_type, args.dim, args.epsilon, args.N, args.tau, args.clip)