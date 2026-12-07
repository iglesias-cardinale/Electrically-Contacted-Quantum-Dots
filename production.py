import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
from tqdm import tqdm
import pandas as pd
import os

### Simulation parameters
batch_size=10
num_batches = 100 // batch_size

N = 3
Gamma = 0.8 #800ps
t = np.linspace(-12/Gamma, 10/Gamma, 500)
shape = 'gaussian' #'Gaussian' 
type = 'onesandtwos' # 'ones' or 'twos' or 'onesandtwos'
superradiance = False
binsize = 1/(100)
kappa = 0.0002


edges = np.arange(t.min(), t.max()+ binsize, binsize)
bin_centers = 0.5 * (edges[:-1] + edges[1:])

dims = [2]*N
g = qt.basis(2,0)
psi0 = qt.tensor([g]*N)

total_trajectories = 0
total_excitations = 0
total_emissions = 0

### --- Operator and Excitation Functions --- ###
def embed(op, subsystem): #Helper
    ops = [qt.qeye(d) for d in dims]
    ops[subsystem] = op
    return qt.tensor(ops)
def sig_plus(alpha): #σ+
    return embed(qt.create(2), alpha)
def sig_minus(alpha): #σ-
    return embed(qt.destroy(2), alpha)
def sig_z(alpha): #σz
    return embed(-qt.sigmaz(), alpha)
def sig_x(alpha): #σx
    return embed(qt.sigmax(), alpha)
def c(i,j): #σi+ ⊗ σj-
    return sig_plus(i)*sig_minus(j)

def gaussian(t, args):
    return args["amplitude"]*np.exp(-(t-args["shift"])**2/(2*args["fwhm"]**2))

### --- Decay Operators --- ###
jump_ops = []
jump_type = []

one_photon_noint_jumpers = [np.sqrt(Gamma)*sig_minus(i) for i in range(N)]
one_photon_int_jumpers = [np.sqrt(Gamma)*np.sum([sig_minus(i) for i in range(N)])]
two_photon_jumpers = [np.sqrt(kappa*Gamma)*sig_minus(i)*sig_minus(j) for i in range(N) for j in range(N) if i<j]

if type == 'ones':
    jump_ops = one_photon_noint_jumpers + one_photon_int_jumpers if superradiance else one_photon_noint_jumpers
    jump_type += ['one']*len(one_photon_noint_jumpers) + ['one']*len(one_photon_int_jumpers) if superradiance else ['one']*len(one_photon_noint_jumpers)
elif type == 'twos':
    jump_ops = two_photon_jumpers
    jump_type = ['two']*len(two_photon_jumpers)
elif type == 'onesandtwos':
    jump_ops = one_photon_noint_jumpers + two_photon_jumpers  + one_photon_int_jumpers if superradiance else one_photon_noint_jumpers + two_photon_jumpers
    jump_type += ['one']*len(one_photon_noint_jumpers) + ['one']*len(one_photon_int_jumpers) + ['two']*len(two_photon_jumpers) if superradiance else ['one']*len(one_photon_noint_jumpers) + ['two']*len(two_photon_jumpers)

### --- Excitation Operators --- ###
if shape == 'gaussian':
    args = {"amplitude": 1,          #For Gaussian Pulse Shape
            "shift":     0,
            "fwhm":      3}
    Omega = gaussian

excitations = [[sig_plus(i), Omega] for i in range(N)]

jump_ops += excitations
jump_type += ['exc']*len(excitations)


### Produce and Save Data

accumulator_filename = shape + '_' + type + f"_N{N}_binsize{binsize}_kappa{kappa}_accumulator.npz"

if os.path.exists(accumulator_filename):
    print("Loading existing accumulator file")

    data = np.load(accumulator_filename)

    one_photon_total = data["one_photon_total"].copy()
    two_photon_total = data["two_photon_total"].copy()
    total_trajectories = int(data["total_trajectories"])
    total_excitations = data["total_excitations"].copy()
    total_emissions = data["total_emissions"].copy()

    # Optional consistency checks
    assert np.allclose(data["bin_edges"], edges)
    assert float(data["binsize"]) == binsize

    data.close()

else:
    print("Creating new accumulator file")

    n_bins = len(bin_centers)
    one_photon_total = np.zeros(n_bins, dtype=np.int64)
    two_photon_total = np.zeros(n_bins, dtype=np.int64)
    total_trajectories = 0

for batch in tqdm(range(num_batches), desc="Processing Batches"):
    output = qt.mcsolve(H=0*qt.qeye([2]*N),
                    state=psi0,
                    tlist=t,
                    c_ops=jump_ops,
                    e_ops=[],
                    args=args,
                    ntraj=batch_size,
                    options={"map": "parallel", "progress_bar": '', "method": "adams"})
    output_which = output.col_which
    output_times = output.col_times
    ones = []
    twos = []
    traj_idxs = np.arange(batch_size)
    
    for i, traj in enumerate(traj_idxs):
        traj_data = []
        excitation_data = []
        emission_data = []
        for j, which in enumerate(output_which[i]):
            time = output_times[i][j]
            traj_data.append((which, time))

            if jump_type[which] == 'exc':
                excitation_data.append((which, time))
                total_excitations += 1
            elif jump_type[which] == 'one':
                ones.append(time)
                total_emissions += 1
            elif jump_type[which] == 'two':
                twos.append(time)
                total_emissions += 1

    one_counts, _ = np.histogram(ones, bins=edges)
    two_counts, _ = np.histogram(twos, bins=edges)
    one_photon_total += one_counts
    two_photon_total += two_counts
    total_trajectories += batch_size

    np.savez(
        accumulator_filename,
        one_photon_total=one_photon_total,
        two_photon_total=two_photon_total,
        total_trajectories=total_trajectories,
        total_excitations=total_excitations,
        total_emissions=total_emissions,
        bin_edges=edges,
        binsize=binsize,
        )

print(f"Total Trajectories Processed: {total_trajectories}")
print(f"Total Excitations: {total_excitations}")
print(f"One-Photon Events: {one_photon_total.sum()}/{total_emissions} total emissions")
print(f"Two-Photon Events: {two_photon_total.sum()}/{total_emissions} total emissions")
print(f"Ratio : {two_photon_total.sum()/(one_photon_total.sum()*0.0007816):.4f}")