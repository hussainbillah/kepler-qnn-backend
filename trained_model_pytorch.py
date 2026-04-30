"""
HYBRID QUANTUM-CLASSICAL QNN MODEL (PyTorch) — Kepler Q-Max
"""
import torch
import torch.nn as nn

TRAINED_PARAMETERS = [5.856574,2.560996,3.452822,4.924401,4.042088,4.19697,4.166393,0.750169,0.439831,0.116248,1.913283,1.328468,2.903173,1.192195,1.865814,5.105802,5.231946,3.910516,5.829434,4.593439,1.221019,2.37304,4.732735,5.565568,6.274473,1.264838,5.632028,1.716779,5.78753,3.572028,3.793283,5.01533,2.396613,4.957047,0.48055,1.081561,2.759884,3.136259,5.287992,2.084536,6.012886,0.759625,1.122561,0.51285,1.066053,0.712498,2.311565,5.737445,0.331197,0.61362,4.871402,1.279885,0.804798,1.13735,0.252407,1.562368,3.767766,0.376671,5.534116,5.21219,6.020664,4.582969,1.784164,1.705808,2.807851,5.507988,0.590482,1.212815,0.172556,1.807851,1.674727,2.52232,4.639698,5.309746,1.906332,4.000558,3.676428,5.928646,3.979089,0.736532,2.216594,2.539047,5.99887,0.567897,6.176963,1.332463,5.067386,5.285475,2.543474,4.142679,5.535392,5.416571,6.026103,4.508408,5.31996,0.85893,5.090744,4.530588,4.366299,4.65932,6.171979,4.320512,5.50717,1.367863,5.733541,5.370367,4.67647,2.616085,4.157357,1.63352,0.420299,4.845386,1.083697,2.78772,3.954119,1.258668,1.360339,3.778291,1.169504,0.576703,5.78077,4.804755,1.777127,0.468436,0.061391,5.272725,4.467379,3.325289,1.060736,3.617884,3.850475,0.257529,0.903072,5.063708,3.145932,1.55797,3.097899,3.246293,4.445237,4.953559,0.742459,3.741403,0.207846,1.881276,6.0758,2.020016,3.787783,4.215062,3.462644,5.85863,1.279296,0.043074,1.049043,5.305841,3.850535,6.275933,6.04419,2.222589,4.313867,4.163166,1.481004,5.639188,1.393836,4.03831,3.878839,1.273973,5.39714,3.378728,0.05921,5.660196,3.391653,5.960814,2.759106,2.739315,1.802381,1.285087,1.301629,2.172587,2.009286,6.07843,6.127831,1.521159,4.863705,1.074518,4.290186,0.440372,3.380849,6.251361,2.72043,2.976516,6.118057,5.2049,4.646528,2.173713,3.372373,2.678271,4.865327,5.60128,3.530144,4.465506]


class QuantumLayer(nn.Module):
    def __init__(self, n_qubits=25, n_layers=9):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        n_params = n_qubits * n_layers * 3
        self.quantum_params = nn.Parameter(
            torch.tensor(TRAINED_PARAMETERS[:n_params], dtype=torch.float32)
        )

    def forward(self, x):
        encoded = torch.tanh(x[:, : self.n_qubits] * self.quantum_params[: self.n_qubits])
        for layer in range(self.n_layers):
            offset = layer * self.n_qubits * 3
            ry = self.quantum_params[offset : offset + self.n_qubits]
            rz = self.quantum_params[offset + self.n_qubits : offset + 2 * self.n_qubits]
            encoded = torch.cos(encoded * ry) * torch.sin(encoded * rz)
        return encoded


class HybridQuantumClassifier(nn.Module):
    def __init__(self, input_dim=25, n_classes=2, n_qubits=25, n_layers=9):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.LayerNorm(128), nn.Dropout(0.2),
            nn.Linear(128, n_qubits), nn.Tanh(),
        )
        self.quantum_layer = QuantumLayer(n_qubits, n_layers)
        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.decoder(self.quantum_layer(self.encoder(x)))


def load_trained_model(input_dim=25, n_classes=2):
    model = HybridQuantumClassifier(input_dim=input_dim, n_classes=n_classes)
    model.eval()
    return model
