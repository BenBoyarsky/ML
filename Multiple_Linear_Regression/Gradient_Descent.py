#The purpose of this program is to verify that my gradient descent algorithm correctly identifies the weights and bias
#You input weights and a bias, noisy data is created around these parameters, then it runs gradient descent to find the
#parameters from the data

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import sys
from pathlib import Path
import ast
ml_folder = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ml_folder))
from Data_Creator import multiple_linear_data_creator
from Learning_curve import learning_curve
#Y, W are column vectors
#X is matrix w/ columns as features, and rows as individual samples

def mean_square_error(X: np.ndarray, Y: np.ndarray, W: np.ndarray, b):
    num_samples = X.shape[0]
    Y_pred = X @ W + b
    residual = Y_pred - Y
    return (1 / (2*num_samples)) * ((residual)**2).sum()

def mean_square_error_gradient(X: np.ndarray, Y: np.ndarray, W: np.ndarray, b) -> np.ndarray:
    num_samples, num_features = X.shape
    grad = np.zeros((num_features + 1, 1))

    Y_pred = X @ W + b
    residual = Y_pred - Y   
    grad[:-1] = (X.transpose() @ residual) / num_samples
    dJ_db = residual.mean()
    grad[-1] = dJ_db
    return grad

def gradient_descent(X: np.ndarray, Y: np.ndarray, W_in = None, b_in = 0, cost_function = mean_square_error, gradient_function = mean_square_error_gradient, alpha = 0.01, iterations = 10000, return_cost_history = False):
    num_samples, num_features = X.shape
    
    if W_in is None:
       W_in = np.zeros((num_features, 1))
    W_b = np.vstack((W_in, [[b_in]])).astype(float)

    W_history = [W_in]
    b_history = [b_in]
    cost_history = [cost_function(X, Y, W_in, b_in)]
    min_cost_index = 0
    for i in range(iterations):
        grad = gradient_function(X, Y, W_history[i], b_history[i])
        W_b -= alpha * grad
        W_history.append(W_b[:-1].copy())
        b_history.append(W_b[-1, 0])
        cost = cost_function(X, Y, W_b[:-1], W_b[-1])
        cost_history.append(cost)
        if cost < cost_history[min_cost_index]:
            min_cost_index = i + 1
    W_best = W_history[min_cost_index]
    b_best = b_history[min_cost_index]
    if return_cost_history == False:
        return W_best, b_best
    else:
        return W_best, b_best, cost_history

def mean_normalization(X: np.ndarray):
    min = []
    max = []
    mean = []
    R =[]
    for i in range(X.shape[1]):
        x_i = X[:, i]
        min.append(np.min(x_i))
        max.append(np.max(x_i))
        mean.append(x_i.mean())
        R.append(max[i]-min[i])
    X_scaled = (X - np.array(mean)) / np.array(R)
    return X_scaled, np.array(mean).reshape(-1, 1), np.array(R).reshape(-1, 1)

def inverse_mean_normalization_weights(W_scaled, b_scaled, means, ranges):
    W = W_scaled / ranges
    b = b_scaled - np.sum(W * means)
    return W, b

def gradient_descent_with_feature_scaling(X: np.ndarray, Y: np.ndarray, W_in = None, b_in = 0, cost_function = mean_square_error, gradient_function = mean_square_error_gradient, alpha = 0.01, iterations = 10000, return_cost_history = False):
    X_scaled, means, ranges = mean_normalization(X)
    num_samples, num_features = X.shape
    
    if W_in is None:
        W_in = np.zeros((num_features, 1))
    W_b = np.vstack((W_in, [[b_in]])).astype(float)

    W_history = [W_in]
    b_history = [b_in]
    cost_history = [cost_function(X_scaled, Y, W_in, b_in)]
    min_cost_index = 0
    for i in range(iterations):
        grad = gradient_function(X_scaled, Y, W_history[i], b_history[i])
        W_b -= alpha * grad
        W_history.append(W_b[:-1].copy())
        b_history.append(W_b[-1, 0])
        cost = cost_function(X_scaled, Y, W_b[:-1], W_b[-1])
        cost_history.append(cost)
        if cost < cost_history[min_cost_index]:
            min_cost_index = i + 1
    W_scaled_best = W_history[min_cost_index]
    b_scaled_best = b_history[min_cost_index]
    W_best, b_best = inverse_mean_normalization_weights(W_scaled_best, b_scaled_best, means, ranges)
    if return_cost_history == False:
        return W_best, b_best
    else:
        return W_best, b_best, cost_history

def main():
    print("=====Multiple Linear Regression Using Gradient Descent=====")
    weights_as_string = input("Weights [w1, w2, ...]: ")
    weights_as_list = ast.literal_eval(weights_as_string)
    W = np.array(weights_as_list).reshape(-1, 1)
    b = float(input("Bias: "))
    while True:
        see_learning_curve_as_str = input("See Learning Curve Y/N: ")
        if see_learning_curve_as_str.lower() == "y":
            see_learning_curve = True
            break
        elif see_learning_curve_as_str.lower() == "n":
            see_learning_curve = False
            break
        else:
            print("Must input Y or N. Try Again.")
    while True:
        use_feature_scaling = input("Use Feature Scaling Y/N: ")
        if use_feature_scaling.lower() == "y":
            use_feature_scaling = True
            break
        elif use_feature_scaling.lower() == "n":
            use_feature_scaling = False
            break
        else:
            print("Must input Y or N. Try Again.")

    X, Y = multiple_linear_data_creator(W, b, num_samples=1000)
    if use_feature_scaling:
        W_best, b_best, cost_history = gradient_descent_with_feature_scaling(X, Y, return_cost_history=True, iterations=10000)
    else:
        W_best, b_best, cost_history = gradient_descent(X, Y, return_cost_history=True, iterations=10000) 
    print("Best parameters: ")
    for i in range(W_best.shape[0]):
        print(f"w{i}: {np.round(W_best[i, 0], 2)}")
    print(f"b: {np.round(b_best, 2)}")
    if see_learning_curve:
            learning_curve(cost_history)

if __name__ == "__main__":
    main()