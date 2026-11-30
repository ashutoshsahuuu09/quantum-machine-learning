import pennylane as pq
import numpy as np

# Define a simple Variational Quantum Circuit (VQC)
# This is the fundamental building block of a Quantum Neural Network
n_qubits = 2
dev = pq.QuantumDevice(n_qubits)

# Define a circuit with rotatable parameters
def circuit(params, inputs):
    # This circuit takes inputs and applies rotation gates
    # The 'params' represent the weights of our "Quantum Neural Network"
    q_circuit = [
        pq.RX(params[0], wires=0),
        pq.RY(params[1], wires=1),
        pq.CNOT(wires=[0, 1]),
        pq.RZ(params[2], wires=0),
        pq.RZ(params[3], wires=1)
    ]
    return dev(q_circuit, inputs=inputs)

# Example of a simple cost function
def cost_function(params, x):
    # In a real QNN, this would be comparing output to a label
    out = circuit(params, x)
    return np.sum(np.square(out))

# Initial parameters (weights)
params = np.array([0.1, 0.2, 0.3, 0.4], requires_grad=True)
inputs = np.array([1.0, 0.0])

# Execute circuit and print state
print(f"Initial parameters: {params}")
print(f"Circuit output: {circuit(params, inputs)}")

# Conceptual Training Step
# In a full project, we would use pq.grad_eval to calculate gradients 
# and update params via an optimizer like Adam.
