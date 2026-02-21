import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

X = np.array([[0.05],
              [0.10]])
b1 = 0.5
b2 = 0.7

def tanh(x):
    return np.tanh(x)
W1 = np.random.uniform(-0.5, 0.5, (2, 2))
W2 = np.random.uniform(-0.5, 0.5, (2, 2))

Z1 = np.dot(W1, X) + b1
A1 = tanh(Z1)

Z2 = np.dot(W2, A1) + b2
A2 = tanh(Z2)

print("Hidden Layer Output:")
print(A1)
print("\nFinal Output of Network:")
print(A2)




input_layer = [(0, 2), (0, 1)]
hidden_layer = [(1, 2), (1, 1)]
output_layer = [(2, 2), (2, 1)]

fig, ax = plt.subplots()

for i in input_layer:
    for h in hidden_layer:
        ax.plot([i[0], h[0]], [i[1], h[1]])

for h in hidden_layer:
    for o in output_layer:
        ax.plot([h[0], o[0]], [h[1], o[1]])

for pos in input_layer:
    ax.add_patch(plt.Circle(pos, 0.1))
for pos in hidden_layer:
    ax.add_patch(plt.Circle(pos, 0.1))
for pos in output_layer:
    ax.add_patch(plt.Circle(pos, 0.1))


ax.text(1, 2, f"{A1[0][0]:.2f}", ha='center', va='center')
ax.text(1, 1, f"{A1[1][0]:.2f}", ha='center', va='center')

ax.text(2, 2, f"{A2[0][0]:.2f}", ha='center', va='center')
ax.text(2, 1, f"{A2[1][0]:.2f}", ha='center', va='center')

ax.set_xlim(-0.5, 2.5)
ax.set_ylim(0.5, 2.5)
ax.set_aspect('equal')
ax.axis('off')

plt.show()