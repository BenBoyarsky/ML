import numpy as np
DEFAULT_TRAINING_ITERATIONS = 10000
DEFAULT_LEARNING_RATE = 1e-3

def sigmoid(z):
    return 1 / (1 + np.exp(-1*z))

def mean_NLL(X: np.ndarray, Y: np.ndarray, w, b):
    P = sigmoid(w * X + b)
    P = np.clip(P, 1e-15, 1-1e-15)
    cost = -1 * (Y * np.log(P) + (1-Y)*np.log(1 - P)).mean()
    return cost

def mean_NLL_gradient(X: np.ndarray, Y: np.ndarray, w, b):
    P = sigmoid(w * X + b)
    P = np.clip(P, 1e-15, 1-1e-15)
    dJ_dw = ((P - Y) * X).mean()
    dJ_db = (P - Y).mean()
    grad = np.array([[dJ_dw],
                     [dJ_db]])
    return grad

def gradient_descent(X: np.ndarray, Y: np.ndarray, w_in = 0, b_in = 0, cost_function = mean_NLL, gradient_function = mean_NLL_gradient, alpha = DEFAULT_LEARNING_RATE, iterations = DEFAULT_TRAINING_ITERATIONS, return_cost_history = False):
    w_history = [w_in]
    b_history = [b_in]
    cost_history = [cost_function(X, Y, w_in, b_in)]
    for i in range(iterations):
        grad = gradient_function(X, Y, w_history[i], b_history[i])
        w = w_history[i] - alpha * grad[0]
        b = b_history[i] - alpha * grad[1]
        w_history.append(w)
        b_history.append(b)
    return w_history[iterations], b_history[iterations]


