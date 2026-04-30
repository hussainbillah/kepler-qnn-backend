"""
TRAINED QNN MODEL — Kepler Q-Max (Qiskit backend)
QNN with 9 entangling layers (RY/RZ + CNOT), 25 qubits.
"""
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
import numpy as np

TRAINED_PARAMETERS = np.array([5.856574,2.560996,3.452822,4.924401,4.042088,4.19697,4.166393,0.750169,0.439831,0.116248,1.913283,1.328468,2.903173,1.192195,1.865814,5.105802,5.231946,3.910516,5.829434,4.593439,1.221019,2.37304,4.732735,5.565568,6.274473,1.264838,5.632028,1.716779,5.78753,3.572028,3.793283,5.01533,2.396613,4.957047,0.48055,1.081561,2.759884,3.136259,5.287992,2.084536,6.012886,0.759625,1.122561,0.51285,1.066053,0.712498,2.311565,5.737445,0.331197,0.61362,4.871402,1.279885,0.804798,1.13735,0.252407,1.562368,3.767766,0.376671,5.534116,5.21219,6.020664,4.582969,1.784164,1.705808,2.807851,5.507988,0.590482,1.212815,0.172556,1.807851,1.674727,2.52232,4.639698,5.309746,1.906332,4.000558,3.676428,5.928646,3.979089,0.736532,2.216594,2.539047,5.99887,0.567897,6.176963,1.332463,5.067386,5.285475,2.543474,4.142679,5.535392,5.416571,6.026103,4.508408,5.31996,0.85893,5.090744,4.530588,4.366299,4.65932,6.171979,4.320512,5.50717,1.367863,5.733541,5.370367,4.67647,2.616085,4.157357,1.63352,0.420299,4.845386,1.083697,2.78772,3.954119,1.258668,1.360339,3.778291,1.169504,0.576703,5.78077,4.804755,1.777127,0.468436,0.061391,5.272725,4.467379,3.325289,1.060736,3.617884,3.850475,0.257529,0.903072,5.063708,3.145932,1.55797,3.097899,3.246293,4.445237,4.953559,0.742459,3.741403,0.207846,1.881276,6.0758,2.020016,3.787783,4.215062,3.462644,5.85863,1.279296,0.043074,1.049043,5.305841,3.850535,6.275933,6.04419,2.222589,4.313867,4.163166,1.481004,5.639188,1.393836,4.03831,3.878839,1.273973,5.39714,3.378728,0.05921,5.660196,3.391653,5.960814,2.759106,2.739315,1.802381,1.285087,1.301629,2.172587,2.009286,6.07843,6.127831,1.521159,4.863705,1.074518,4.290186,0.440372,3.380849,6.251361,2.72043,2.976516,6.118057,5.2049,4.646528,2.173713,3.372373,2.678271,4.865327,5.60128,3.530144,4.465506,3.183678,4.903055,4.578309,5.788947,5.495676,1.386118,6.118922,0.422208,2.38401,0.17517,5.436407,5.551789,4.668821,0.126996,4.419263,4.693434,3.269937,1.987022,5.443244,1.576652,5.06253,2.292126,1.026577,2.490521,2.667279,4.926498,1.337686,3.765249,1.580738,2.126742,0.693438,6.08614,3.427719,3.9669,5.668187,3.509133,2.767924,2.146154,3.960489,3.432084,6.194391,0.51696,6.062533,3.39983,2.350691,1.317956,4.32165,2.988317,1.560169,1.009584,3.430098,4.920187,1.437546,0.915701,1.489984,5.1173])

N_QUBITS = 25
N_LAYERS = 9


class TrainedQNNModel:
    def __init__(self, n_qubits=N_QUBITS, n_layers=N_LAYERS):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.params = TRAINED_PARAMETERS

    def build_circuit(self, x):
        qreg = QuantumRegister(self.n_qubits, "q")
        creg = ClassicalRegister(self.n_qubits, "c")
        qc = QuantumCircuit(qreg, creg)
        # Encode input
        for i, val in enumerate(x[: self.n_qubits]):
            qc.ry(float(val), qreg[i])
            qc.rz(float(val), qreg[i])
        # Variational layers
        idx = 0
        for _ in range(self.n_layers):
            for q in range(self.n_qubits):
                qc.ry(self.params[idx % len(self.params)], qreg[q]); idx += 1
                qc.rz(self.params[idx % len(self.params)], qreg[q]); idx += 1
            for q in range(self.n_qubits - 1):
                qc.cx(qreg[q], qreg[q + 1])
        return qc

    def predict(self, x):
        qc = self.build_circuit(x)
        qc.measure_all(add_bits=False)
        try:
            from qiskit_aer import AerSimulator
            sim = AerSimulator()
            from qiskit import transpile
            tqc = transpile(qc, sim)
            result = sim.run(tqc, shots=1024).result()
            counts = result.get_counts()
            top_bitstring = max(counts, key=counts.get)
            ones = top_bitstring.count("1")
            prediction = 1 if ones > self.n_qubits / 2 else 0
            confidence = counts[top_bitstring] / 1024.0
            return {
                "prediction": prediction,
                "confidence": confidence,
                "top_bitstring": top_bitstring,
                "backend": "qiskit",
            }
        except Exception as e:
            return {"error": str(e), "backend": "qiskit"}

    def draw(self, x=None):
        if x is None:
            x = [0.1] * self.n_qubits
        return str(self.build_circuit(x).draw(output="text"))
