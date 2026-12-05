"""
QAOA for MaxCut — ECE420 final project starter code.

What this script does:
  1. Builds a small graph and brute-forces the true MaxCut (ground truth).
  2. Builds the QAOA circuit (ZZ cost layer + X mixer, repeated p times).
  3. Optimizes the angles (gamma, beta) on an ideal statevector simulator.
  4. Samples the optimized circuit on (a) an ideal simulator and
     (b) a noisy simulator using a real IBM device's noise model.
  5. Reports approximation ratio and P(optimal cut) for p = 1, 2, 3 and saves plots.

Run:  python qaoa_maxcut.py
Needs: pip install qiskit qiskit-aer qiskit-ibm-runtime networkx scipy matplotlib
"""

import itertools
import warnings

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.optimize import minimize

from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeNairobiV2  # 7-qubit IBM noise model

# ----------------------------------------------------------------------
# 1. Problem setup
# ----------------------------------------------------------------------
GRAPH = "3reg6"          # options: "ring4", "ring5", "3reg6"
P_VALUES = [1, 2, 3]     # number of QAOA layers to test
SHOTS = 4000
N_RESTARTS = 10          # random initial guesses per p (QAOA landscapes have local minima)
SEED = 42

rng = np.random.default_rng(SEED)
warnings.filterwarnings("ignore")  # hides harmless scipy sparse warnings from Aer


def make_graph(name):
    if name == "ring4":
        return nx.cycle_graph(4)
    if name == "ring5":
        return nx.cycle_graph(5)
    if name == "3reg6":
        return nx.random_regular_graph(3, 6, seed=SEED)
    raise ValueError(name)


G = make_graph(GRAPH)
n = G.number_of_nodes()
edges = list(G.edges())


def cut_value(bits):
    """bits: tuple/list of 0/1 with bits[i] = side of node i."""
    return sum(1 for i, j in edges if bits[i] != bits[j])


def bitstring_to_bits(s):
    """Qiskit bitstrings are little-endian: rightmost char is qubit 0."""
    return [int(c) for c in s[::-1]]


# Brute force the true answer (fine for n <= ~20)
max_cut = max(cut_value(b) for b in itertools.product([0, 1], repeat=n))
optimal_sets = {b for b in itertools.product([0, 1], repeat=n) if cut_value(b) == max_cut}
print(f"Graph: {GRAPH}, n={n}, edges={edges}")
print(f"Brute-force MaxCut = {max_cut}, number of optimal assignments = {len(optimal_sets)}")

# ----------------------------------------------------------------------
# 2. Cost Hamiltonian
#    Cut size  C = sum_{(i,j)} (1 - Z_i Z_j) / 2
#    Maximizing C  <=>  minimizing  H = sum_{(i,j)} Z_i Z_j
# ----------------------------------------------------------------------
pauli_terms = []
for i, j in edges:
    label = ["I"] * n
    label[i] = "Z"
    label[j] = "Z"
    pauli_terms.append(("".join(label)[::-1], 1.0))  # reverse for Qiskit qubit order
H_cost = SparsePauliOp.from_list(pauli_terms)


def expected_cut_from_H(h_val):
    """<C> = (|E| - <H>) / 2"""
    return (len(edges) - h_val) / 2


# ----------------------------------------------------------------------
# 3. Helpers: ideal expectation, sampling, metrics
# ----------------------------------------------------------------------
def ideal_energy(params, ansatz):
    bound = ansatz.assign_parameters(params)
    return Statevector(bound).expectation_value(H_cost).real


def optimize_angles(p):
    ansatz = QAOAAnsatz(cost_operator=H_cost, reps=p)
    flat = ansatz.decompose(reps=3)  # decompose once so each optimizer step is fast
    best = None
    for _ in range(N_RESTARTS):
        # params ordering in QAOAAnsatz: beta[0..p-1], gamma[0..p-1]
        x0 = rng.uniform(0, np.pi, size=ansatz.num_parameters)
        res = minimize(ideal_energy, x0, args=(flat,), method="COBYLA",
                       options={"maxiter": 500})
        if best is None or res.fun < best.fun:
            best = res
    return ansatz, best


def sample_metrics(counts):
    total = sum(counts.values())
    exp_cut = sum(cut_value(bitstring_to_bits(s)) * c for s, c in counts.items()) / total
    p_opt = sum(c for s, c in counts.items()
                if tuple(bitstring_to_bits(s)) in optimal_sets) / total
    return exp_cut / max_cut, p_opt


ideal_sim = AerSimulator(seed_simulator=SEED)
fake_backend = FakeNairobiV2()
noisy_sim = AerSimulator.from_backend(fake_backend, seed_simulator=SEED)
if n > fake_backend.num_qubits:
    raise ValueError(f"Graph has {n} nodes but {fake_backend.name} has only "
                     f"{fake_backend.num_qubits} qubits; pick a bigger fake backend.")


def run_counts(circuit, sim):
    tc = transpile(circuit, sim, optimization_level=1, seed_transpiler=SEED)
    return sim.run(tc, shots=SHOTS).result().get_counts(), tc


# ----------------------------------------------------------------------
# 4. Main loop over p
# ----------------------------------------------------------------------
results = {"p": [], "ideal_r": [], "ideal_popt": [], "noisy_r": [], "noisy_popt": [],
           "depth": [], "cx": []}

for p in P_VALUES:
    ansatz, best = optimize_angles(p)
    exp_cut_sv = expected_cut_from_H(best.fun)

    circ = ansatz.assign_parameters(best.x)
    circ.measure_all()

    ideal_counts, _ = run_counts(circ, ideal_sim)
    noisy_counts, tc_noisy = run_counts(circ, noisy_sim)
    r_i, po_i = sample_metrics(ideal_counts)
    r_n, po_n = sample_metrics(noisy_counts)

    ops = tc_noisy.count_ops()
    n_2q = ops.get("cx", 0) + ops.get("ecr", 0) + ops.get("cz", 0)

    print(f"\np = {p}")
    print(f"  optimized angles          : {np.round(best.x, 3)}")
    print(f"  statevector <C>/MaxCut    : {exp_cut_sv / max_cut:.3f}")
    print(f"  ideal sampled  r, P(opt)  : {r_i:.3f}, {po_i:.3f}")
    print(f"  noisy sampled  r, P(opt)  : {r_n:.3f}, {po_n:.3f}")
    print(f"  transpiled depth / 2q gates on {fake_backend.name}: {tc_noisy.depth()} / {n_2q}")

    for k, v in zip(results, [p, r_i, po_i, r_n, po_n, tc_noisy.depth(), n_2q]):
        results[k].append(v)

    if p == P_VALUES[-1]:
        last_ideal, last_noisy = ideal_counts, noisy_counts

# ----------------------------------------------------------------------
# 5. Plots for the report / slides
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

nx.draw(G, pos=nx.circular_layout(G), ax=axes[0], with_labels=True, node_color="#9ecae1", node_size=600)
axes[0].set_title(f"Graph ({GRAPH}), MaxCut = {max_cut}")

axes[1].plot(results["p"], results["ideal_r"], "o-", label="Ideal")
axes[1].plot(results["p"], results["noisy_r"], "s--", label=f"Noisy ({fake_backend.name})")
axes[1].axhline(0.878, color="gray", ls=":", label="Goemans–Williamson 0.878")
axes[1].set_xlabel("QAOA layers p")
axes[1].set_ylabel("Approximation ratio  <C>/C_max")
axes[1].set_xticks(results["p"])
axes[1].set_ylim(0.5, 1.02)
axes[1].legend()
axes[1].set_title("Approximation ratio vs p")

axes[2].plot(results["p"], results["ideal_popt"], "o-", label="Ideal")
axes[2].plot(results["p"], results["noisy_popt"], "s--", label="Noisy")
axes[2].set_xlabel("QAOA layers p")
axes[2].set_ylabel("P(sample an optimal cut)")
axes[2].set_xticks(results["p"])
axes[2].set_ylim(0, 1.02)
axes[2].legend()
axes[2].set_title("Probability of optimal solution")

plt.tight_layout()
plt.savefig(f"qaoa_results_{GRAPH}.png", dpi=200)

# Histogram of measured bitstrings at the largest p
keys = sorted(set(last_ideal) | set(last_noisy))
fig2, ax = plt.subplots(figsize=(max(8, len(keys) * 0.35), 4))
x = np.arange(len(keys))
ax.bar(x - 0.2, [last_ideal.get(k, 0) / SHOTS for k in keys], 0.4, label="Ideal")
ax.bar(x + 0.2, [last_noisy.get(k, 0) / SHOTS for k in keys], 0.4, label="Noisy")
ax.set_xticks(x)
ax.set_xticklabels([k + ("*" if tuple(bitstring_to_bits(k)) in optimal_sets else "")
                    for k in keys], rotation=90, fontsize=8)
ax.set_ylabel("Probability")
ax.set_title(f"Measured bitstrings at p = {P_VALUES[-1]}  (* = optimal cut)")
ax.legend()
plt.tight_layout()
plt.savefig(f"qaoa_histogram_{GRAPH}.png", dpi=200)

print(f"\nSaved qaoa_results_{GRAPH}.png and qaoa_histogram_{GRAPH}.png")
