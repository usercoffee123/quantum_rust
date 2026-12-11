import os
for k in ("OMP_NUM_THREADS","OMP_THREAD_LIMIT","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"): os.environ[k] = "1"

from collections import Counter
import json
import math
from statistics import median
from time import perf_counter

from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, amplitude_damping_error


def ghz(n, bits):
    q = QuantumCircuit(n, bits)
    q.h(0)
    for i in range(n - 1):
        q.cx(i, i+1)
    q.measure(range(bits), range(bits))
    return q


def repetition(d, rounds):
    q = QuantumCircuit(2*d-1, d-1)
    q.x(d//2)
    for _ in range(rounds):
        for i in range(d - 1):
            q.cx(i, d + i)
            q.cx(i + 1, d + i)
        q.measure(range(d,2*d-1),range(d-1))
        q.reset(range(d,2*d-1))
    return q


def nonclifford_line(n):
    q = QuantumCircuit(n, n)
    q.ry(.13, range(n))
    for offset in (0, 1):
        for i in range(offset, n-1, 2):
            q.cx(i,i+1)
        q.ry(.19, range(n))
        q.rz(.31, range(n))
    q.measure_all(inplace=True, add_bits=False)
    return q


def noisy_save(n):
    q = QuantumCircuit(n)
    q.x(range(n))
    q.save_expectation_value(Pauli("Z"), [0], "z")
    e=NoiseModel()
    e.add_all_qubit_quantum_error(amplitude_damping_error(.17, canonical_kraus=False), ["x"])
    return q,e

cases = [
    ("ghz15", ghz(15,15), ["statevector","matrix_product_state","stabilizer"]),
    ("ghz48", ghz(48,48), ["matrix_product_state","stabilizer"]),
    ("repetition13_6r", repetition(7,6), ["statevector","stabilizer"]),
    ("repetition41_6r", repetition(21,6), ["stabilizer"]),
    ("line40_depth2", nonclifford_line(40), ["matrix_product_state"]),
]
for name, circuit, methods in cases:
    shots=32 if name == "repetition13_6r" else 128 if name.startswith("repetition") else 256
    methods = {m: AerSimulator(method=m, device="CPU", max_parallel_threads=1, seed_simulator=456, enable_truncation=False) for m in methods}
    for backend in methods.values():
        res=backend.run(circuit,shots=shots,memory=True).result()
        assert res.success,res.status
    samples={m:[] for m in methods}
    result={}
    for i in range(5):
        opts=list(methods)
        opts=opts[i % len(opts):]+opts[:i % len(opts)]
        for method in opts:
            start=perf_counter()
            res=methods[method].run(circuit,shots=shots,memory=True).result()
            counts=res.get_counts()
            words=res.get_memory()
            samples[method].append(round((perf_counter()-start)*1000, 3))
            assert counts==Counter(words) and sum(counts.values())==shots
            if name.startswith("ghz"):
                assert set(counts) == {"0"*circuit.num_clbits, "1"*circuit.num_clbits},counts
            elif name.startswith("repetition"):
                d=(circuit.num_qubits+1)//2
                expected=f"{(3<<(d//2-1)):0{d-1}b}"
                assert counts == {expected: shots},counts
            meta = res.results[0].metadata
            result[method] = {"num_qubits":meta.get("num_qubits"),"actual_method":meta.get("method"),"shot_parallelism":meta.get("parallel_shots"),"state_parallelism":meta.get("parallel_state_update"),"support":len(counts)}
    print(json.dumps({"case":name,"num_qubits":circuit.num_qubits,"shots":shots,"timings_ms":samples,"median_ms":{m:median(v) for m,v in samples.items()},"metadata":result}),flush=True)

q, model = noisy_save(8)
methods = {m:AerSimulator(method=m, max_parallel_threads=1, device="CPU", noise_model=model, seed_simulator=456, enable_truncation=False)
           for m in ("density_matrix", "statevector")}
shot_settings={"density_matrix":1,"statevector":4096}
for m, backend in methods.items(): backend.run(q,shots=shot_settings[m]).result()
timings={m:[] for m in methods}
zs={}
for i in range(5):
    for m in list(methods)[::(-1)**i]:
        start=perf_counter()
        res=methods[m].run(q,shots=shot_settings[m]).result()
        zs[m]=res.data(0)["z"]
        timings[m].append(round((perf_counter()-start)*1000,3))
assert abs(zs["density_matrix"]+.66)<1e-10, zs
assert abs(zs["statevector"]+.66)<.05, zs
print(json.dumps({"case":"8q_density_matrix_demo","shots":shot_settings,"timings_ms":timings,"median_ms":{m:median(v) for m,v in timings.items()},"means":zs}),flush=True)
