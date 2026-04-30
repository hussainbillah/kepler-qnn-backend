"""
TRAINED QNN MODEL — Kepler Q-Max (PennyLane backend)
"""
import pennylane as qml
from pennylane import numpy as pnp
import numpy as np

N_QUBITS = 25
N_LAYERS = 9

TRAINED_PARAMETERS = pnp.array([5.856574,2.560996,3.452822,4.924401,4.042088,4.19697,4.166393,0.750169,0.439831,0.116248,1.913283,1.328468,2.903173,1.192195,1.865814,5.105802,5.231946,3.910516,5.829434,4.593439,1.221019,2.37304,4.732735,5.565568,6.274473,1.264838,5.632028,1.716779,5.78753,3.572028,3.793283,5.01533,2.396613,4.957047,0.48055,1.081561,2.759884,3.136259,5.287992,2.084536,6.012886,0.759625,1.122561,0.51285,1.066053,0.712498,2.311565,5.737445,0.331197,0.61362,4.871402,1.279885,0.804798,1.13735,0.252407,1.562368,3.767766,0.376671,5.534116,5.21219,6.020664,4.582969,1.784164,1.705808,2.807851,5.507988,0.590482,1.212815,0.172556,1.807851,1.674727,2.52232,4.639698,5.309746,1.906332,4.000558,3.676428,5.928646,3.979089,0.736532,2.216594,2.539047,5.99887,0.567897,6.176963,1.332463,5.067386,5.285475,2.543474,4.142679,5.535392,5.416571,6.026103,4.508408,5.31996,0.85893,5.090744,4.530588,4.366299,4.65932,6.171979,4.320512,5.50717,1.367863,5.733541,5.370367,4.67647,2.616085,4.157357,1.63352,0.420299,4.845386,1.083697,2.78772,3.954119,1.258668,1.360339,3.778291,1.169504,0.576703,5.78077,4.804755,1.777127,0.468436,0.061391,5.272725,4.467379,3.325289,1.060736,3.617884,3.850475,0.257529,0.903072,5.063708,3.145932,1.55797,3.097899,3.246293,4.445237,4.953559,0.742459,3.741403,0.207846,1.881276,6.0758,2.020016,3.787783,4.215062,3.462644,5.85863,1.279296,0.043074,1.049043,5.305841,3.850535,6.275933,6.04419,2.222589,4.313867,4.163166,1.481004,5.639188,1.393836,4.03831,3.878839,1.273973,5.39714,3.378728,0.05921,5.660196,3.391653,5.960814,2.759106,2.739315,1.802381,1.285087,1.301629,2.172587,2.009286,6.07843,6.127831,1.521159,4.863705,1.074518,4.290186,0.440372,3.380849,6.251361,2.72043,2.976516,6.118057,5.2049,4.646528,2.173713,3.372373,2.678271,4.865327,5.60128,3.530144,4.465506])

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev)
def quantum_circuit(inputs, weights):
    for q in range(N_QUBITS):
        qml.RY(inputs[q % len(inputs)], wires=q)
        qml.RZ(inputs[q % len(inputs)], wires=q)
    idx = 0
    for _ in range(N_LAYERS):
        for q in range(N_QUBITS):
            qml.RY(weights[idx % len(weights)], wires=q); idx += 1
            qml.RZ(weights[idx % len(weights)], wires=q); idx += 1
        for q in range(N_QUBITS - 1):
            qml.CNOT(wires=[q, q + 1])
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class PennyLaneQNNModel:
    def __init__(self):
        self.n_qubits = N_QUBITS
        self.n_layers = N_LAYERS
        self.weights = TRAINED_PARAMETERS

    def predict(self, x):
        x = np.array(x, dtype=np.float64)
        if len(x) < self.n_qubits:
            x = np.pad(x, (0, self.n_qubits - len(x)))
        x = x[: self.n_qubits]
        result = quantum_circuit(x, self.weights)
        expvals = [float(r) for r in result]
        mean_val = float(np.mean(expvals))
        return {
            "prediction": int(mean_val > 0),
            "confidence": float(abs(mean_val)),
            "expectation_values": expvals,
            "backend": "pennylane",
        }

    def draw(self):
        x = np.zeros(self.n_qubits)
        return qml.draw(quantum_circuit)(x, self.weights)
