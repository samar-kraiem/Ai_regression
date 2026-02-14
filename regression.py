import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv('data.csv')

# FIX 1: Remove rows with missing age
data = data.dropna(subset=['age'])

def loss_function(a, b, points):
    total_error = 0
    for i in range(len(points)):
        x = points.iloc[i].case
        y = points.iloc[i].age
        total_error += (y - (a*x + b)) ** 2
    return total_error / float(len(points))

def gradient_descent(ai, bi, points, l):
    a_gradient = 0
    b_gradient = 0
    n = int(len(points))

    for i in range(n):
        x = points.iloc[i].case
        y = points.iloc[i].age
        a_gradient += -(2/n) * x * (y - (ai * x + bi))
        b_gradient += -(2/n) * (y - (ai * x + bi))

    a = ai - a_gradient * l
    b = bi - b_gradient * l
    return a, b

a = 0
b = 0
l = 0.0001  # FIX 2: Much smaller learning rate (or normalize data)
epochs = 1000

for i in range(epochs):
    if i % 50 == 0:
        print(f"Epoch {i}: a={a:.4f}, b={b:.4f}")
    a, b = gradient_descent(a, b, data, l)

print(f"\nFinal: a={a:.4f}, b={b:.4f}")

# FIX 3: Correct plotting - use data.case for x values
plt.scatter(data.case, data.age, color="black", label='Data')
plt.plot(data.case, a * data.case + b, color="red", label=f'y = {a:.2f}x + {b:.2f}')
plt.xlabel('Case Number')
plt.ylabel('Age')
plt.legend()
plt.show()