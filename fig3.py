from functools import partial

import numpy as np
from qutip import num, destroy, basis, expect, wigner
from mpi4py.futures import MPIPoolExecutor
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from tqdm import tqdm
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
from matplotlib.ticker import FormatStrFormatter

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
        axs[1].grid(True, alpha=0.3)
        axs[1].set_xlim(590, 1610)
        axs[1].xaxis.set_minor_locator(MultipleLocator(100))
        axs[1].set_xlabel(r'$N$')
        axs[1].set_ylabel(r'$\mathbb{E}[I_\mathrm{q}]$')
        axs[1].text(-.28, 0.9, 'b', transform=axs[1].transAxes, ha='center', fontweight='bold')

        fig.savefig('figures/fig3.pdf', bbox_inches='tight')

def ensemble(run=True, plot=False):
    # numerically test that the photon number distribution of the ensemble average follows a thermal distribution
    chi = 1
    tau = 0.01
    N = 1600
    dim = 100
    epsilon = 10
    n_samples = 1000
    
    if run:
        rng = np.random.default_rng(2026)
        u1_seq = rng.uniform(-epsilon, epsilon, size=(n_samples, N))
        u2_seq = rng.uniform(-epsilon, epsilon, size=(n_samples, N))

        with MPIPoolExecutor() as executor:
            results = executor.map(partial(quantum_evolve, chi, tau, N, dim), u1_seq, u2_seq)
            psis = np.array([result.psi for result in results], dtype=object)
            np.save('data/ensemble_psis.npy', psis)

    if plot:
        psis = np.load('data/ensemble_psis.npy', allow_pickle=True)
        rho = sum([psi*psi.dag() for psi in psis]) / len(psis)
        
        x = np.linspace(-10, 10, 300)
        W = wigner(rho, x, x)        

        ps = [np.abs(psi.full().flatten())**2 for psi in psis]
        p_ensemble = np.mean(ps, axis=0)
        nbar = np.sum(np.arange(dim) * p_ensemble)
        n2_bar = np.sum(np.arange(dim)**2 * p_ensemble)
        n_var = n2_bar - nbar**2
        print(f'Ensemble nbar: {nbar:.2f}, Variance: {n_var:.2f}')
        p_thermal = (1/(1+nbar)) * (nbar/(1+nbar))**np.arange(dim)

        fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
        axs[0].plot(np.arange(dim), p_thermal, color='k', lw=1.5, label='Thermal Distribution')
        axs[0].scatter(np.arange(dim), p_ensemble, s=2, color='r', label='Ensemble Distribution', zorder=10)
        axs[0].set_xlim(0, 100)
        axs[0].set_xlabel('$n$')
        axs[0].set_ylabel('$P(n)$')
        axs[0].legend()
        axs[0].grid(True, alpha=0.3)

        axs[1].contourf(x, x, W, levels=100, cmap='bwr', vmin=-np.max(np.abs(W)), vmax=np.max(np.abs(W)))
        axs[1].set_xlabel('$x$')
        axs[1].set_ylabel('$p$')
        axs[1].set_aspect('equal')
        fig.savefig('figures/ensemble_distribution.pdf', bbox_inches='tight')

def phase():
    '''Numerically test the uniformity of the phase distribution of the probe states.'''
    psis = np.load('data/ensemble_psis.npy', allow_pickle=True)
    psis = np.array([psi.full().flatten() for psi in psis])
    phis = np.angle(psis)
    phis = np.mod(phis, 2 * np.pi) # transform to [0, 2π)

    fig = plt.figure(figsize=(10, 4), layout='constrained')
    gs = GridSpec(3, 4, figure=fig)

    # create subplots with shared y-axis
    axs = np.empty((2, 4), dtype=object)
    axs[0, 0] = fig.add_subplot(gs[0, 0])
    for i in range(2):
        for j in range(4):
            if i == 0 and j == 0:
                continue
            axs[i, j] = fig.add_subplot(gs[i, j], sharey=axs[0, 0])
    
    # plot the first 8 subplots (phase distribution histograms)
    for idx in range(8):
        i = idx // 4
        j = idx % 4
        axs[i, j].hist(phis[:, idx] / np.pi, bins=50, density=True, alpha=0.7)
        axs[i, j].set_xlabel(rf'$\phi_{idx}/\pi$')
        axs[i, j].set_xlim(0, 2)
        axs[i, j].yaxis.set_minor_locator(MultipleLocator(0.1))
        if j == 0:
            axs[i, j].set_ylabel('Density')
        axs[i, j].grid(True, alpha=0.3)
        axs[i, j].xaxis.set_major_formatter(FormatStrFormatter('%g'))

    # plot the third row, spanning four columns: phase of the first sample as a function of n
    ax_phase = fig.add_subplot(gs[2, :])
    ax_phase.scatter(np.arange(len(phis[0])), phis[0] / np.pi, s=4)
    ax_phase.set_xlabel('$n$')
    ax_phase.set_ylabel(r'$\phi_n/\pi$')
    ax_phase.set_xlim(0, 100)
    ax_phase.set_ylim(0, 2)

    fig.savefig('figures/figS5.pdf', bbox_inches='tight')

if __name__=='__main__':
    QFI_bound(run=True, plot=True)
    ensemble(run=True, plot=False)
    phase()