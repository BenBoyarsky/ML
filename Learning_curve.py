import numpy as np
import matplotlib.pyplot as plt

def learning_curve(cost_values):
    num_iterations = len(cost_values)
    plt.plot(range(num_iterations), cost_values)
    plt.title("Learning Curve")
    plt.xlabel("Iterations")
    plt.ylabel("Cost")
    plt.show()