from functools import partial

import numpy as np
from qutip import num, destroy, basis, expect
from mpi4py.futures import MPIPoolExecutor
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from tqdm import tqdm

from utils import timing, figwidth_sc, mpl_rcParams
plt.rcParams.update(mpl_rcParams)

class Result:
    def __init__(self, psi, n_bar, n_var, Iq, Gq):
        self.psi = psi
        self.n_bar = n_bar
        self.n_var = n_var
        self.Iq = Iq
        self.Gq = Gq

def quantum_evolve(chi, tau, N, dim, u1_seq, u2_seq):
    n_op = num(dim)
    a = destroy(dim)

    psi = basis(dim, 0)
    for i in range(N):
        H = chi*n_op**2 + u1_seq[i]*(a.dag()+a) + 1j*u2_seq[i]*(a.dag()-a)
        psi = (-1j*H*tau).expm() * psi

        # ensure that the truncation dimension is large enough
        n_bar = expect(n_op, psi)
        n2_bar = expect(n_op**2, psi)
        n_var = n2_bar - n_bar**2
        assert n_bar + 3*np.sqrt(n_var) < dim, "Please increase the truncation dimension"
    Iq = 4*n_var
    Gq = n_var/n_bar

    return Result(psi, n_bar, n_var, Iq, Gq)

def Iq_upperbound(tau, epsilon, N): # analytical upper bound of Iq
    Iq = 4 * 2/3*(epsilon*tau)**2*N * (1 + 2/3*(N-1)*(epsilon*tau)**2)
    return Iq

def Iq_lowerbound(tau, epsilon, N, gamma): # analytical lower bound of Iq
    Iq = 4 * 2/3*(epsilon*tau)**2*N * (1 - gamma + 2/3*(N-1)*(epsilon*tau)**2)
    return Iq

def E_nbar_analytical(tau, epsilon, N): # analytical expression for average nbar
    nbar = 2/3*(epsilon*tau)**2*N
    return nbar

@timing
def QFI_bound(run=True, plot=True):
    '''plot the upper bound and lower bound of E[I_q].'''
    tau = 0.01
    epsilon = 10

    if run:
        n_samples = 1000
        chi = 1
        dim = 100
        rng = np.random.default_rng(2026)
        repeat = 10

        N = [600, 800, 1000, 1200, 1400, 1600]
        with MPIPoolExecutor() as executor:
            E_nbars_repeat = []
            E_Iqs_repeat = []
            for _ in tqdm(range(repeat)):
                E_nbars = []
                E_Iqs = []
                for n in N:
                    u1 = rng.uniform(-epsilon, epsilon, size=(n_samples, n))
                    u2 = rng.uniform(-epsilon, epsilon, size=(n_samples, n))
                    results = list(executor.map(partial(quantum_evolve, chi, tau, n, dim), u1, u2))
                    nbars = [res.n_bar for res in results]
                    Iqs = [res.Iq for res in results]
                    E_nbars.append(np.mean(nbars))
                    E_Iqs.append(np.mean(Iqs))
                
                E_nbars_repeat.append(E_nbars)
                E_Iqs_repeat.append(E_Iqs)

            np.savez(f'data/QFI_bounds.npz', N=N, E_nbars=E_nbars_repeat, E_Iqs=E_Iqs_repeat)

    if plot:
        fig, axs = plt.subplots(1, 2, layout='constrained', figsize=(figwidth_sc, figwidth_sc*.4))
        data = np.load(f'data/QFI_bounds.npz')
        E_nbars_mean = data['E_nbars'].mean(axis=0)
        E_nbars_std = data['E_nbars'].std(axis=0)
        E_Iqs_mean = data['E_Iqs'].mean(axis=0)
        E_Iqs_std = data['E_Iqs'].std(axis=0)

        E_nbar_analytic = [E_nbar_analytical(tau, epsilon, n) for n in data['N']]
        axs[0].plot(data['N'], E_nbar_analytic, 'g--')
        axs[0].errorbar(data['N'], E_nbars_mean, E_nbars_std, fmt='gs', ms=2)
        axs[0].grid(True, alpha=0.3)
        axs[0].set_xlim(590, 1610)
        axs[0].set_ylim(3, 11)
        axs[0].xaxis.set_minor_locator(MultipleLocator(100))
        axs[0].yaxis.set_minor_locator(MultipleLocator(1))
        axs[0].set_xlabel(r'$N$')
        axs[0].set_ylabel(r'$\mathbb{E}[\langle\hat{n}\rangle]$')
        axs[0].text(-.18, 0.9, 'a', transform=axs[0].transAxes, ha='center', fontweight='bold')

        N = np.arange(590, 1610)
        Iq_ubounds = [Iq_upperbound(tau, epsilon, n) for n in N]
        Iq_lbounds = [Iq_lowerbound(tau, epsilon, n, gamma=2) for n in N]
        axs[1].fill_between(N, Iq_ubounds, Iq_lbounds, color='g', alpha=0.6, edgecolor='none')

        axs[1].errorbar(data['N'], E_Iqs_mean, E_Iqs_std, fmt='gs', ms=2)
        axs[1].set_yscale('log')
        axs[1].grid(True, alpha=0.3)
        axs[1].set_xlim(590, 1610)
        axs[1].xaxis.set_minor_locator(MultipleLocator(100))
        axs[1].set_xlabel(r'$N$')
        axs[1].set_ylabel(r'$\mathbb{E}[I_\mathrm{q}]$')
        axs[1].text(-.28, 0.9, 'b', transform=axs[1].transAxes, ha='center', fontweight='bold')
        
        fig.savefig('figures/QFI_bound.pdf', bbox_inches='tight')


if __name__=='__main__':
    QFI_bound(run=True, plot=True)