"""
Support Vector Machine from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - standardize_features
import numpy as np

def standardize_features(x):
    # TODO: rescale each column of x to have mean 0 and std 1 (leave zero-std columns alone).
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    for i in range (len(std)):
        if std[i] == 0:
            std[i] = 1.0
    return (x - mean)/std

# Step 2 - initialize_parameters
import numpy as np

def initialize_parameters(n_features):
    """Return a dict with 'w' of shape (n_features,) and scalar 'b'."""
    # TODO: create starting weights and bias for a linear SVM
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    return {"w": w, "b": b}

# Step 3 - compute_scores
import numpy as np

def compute_scores(x, params):
    """Return raw linear scores x @ w + b, shape (n_samples,)."""
    # TODO: score each example as a linear function of the current weights and bias.
    return x @ params['w'] + params['b']

# Step 4 - predict_from_scores
import numpy as np

def predict_from_scores(scores):
    # TODO: convert a 1-D array of raw scores into +1 / -1 class predictions.
    scores = np.asarray(scores)
    y_pred = np.where(scores >= 0, 1, -1)
    return y_pred

# Step 5 - hinge_loss_example
def hinge_loss_example(score, y):
    # TODO: return the hinge loss for a single example with raw score `score` and label y in {-1, +1}.
    return max(0.0, 1.0 - score*y)

# Step 6 - svm_objective
def svm_objective(x, y, params, reg_lambda):
    # TODO: return mean hinge loss over the dataset plus reg_lambda * (w dot w)
    n_samples, n_features = x.shape
    ans = 0.0
    score = compute_scores(x, params)
    for i in range (n_samples):
        ans += hinge_loss_example(score[i], y[i])
    ans = (ans/n_samples) + reg_lambda * (params['w'] @ params['w'])
    return ans

# Step 7 - compute_gradients
import numpy as np

def compute_gradients(x, y, params, reg_lambda):
    """Return {'dw': ndarray shape (n_features,), 'db': float} = gradient of svm_objective."""
    # TODO: compute the gradient of the SVM objective wrt params['w'] and params['b'].
    scores = compute_scores(x, params)
    m = 1.0 - y*scores 
    dw = 2 * reg_lambda * params['w']
    db = 0
    ans = np.zeros(params['w'].shape, dtype=float)
    n = x.shape[0]
    for i in range (n):
        if m[i] > 0:
            ans += y[i]*x[i]
            db += y[i]
    dw += -ans/n
    db = -db/n
    return {'dw': dw, 'db': float(db)}

# Step 8 - apply_update
def apply_update(params, grads, learning_rate):
    # TODO: return a new params dict after one gradient-descent step on 'w' and 'b'.
    w = params['w'] - learning_rate * grads['dw']
    b = params['b'] - learning_rate * grads['db']
    return {'w': w, 'b': b}

# Step 9 - train_svm
def train_svm(x, y, learning_rate, reg_lambda, n_epochs):
    # TODO: fit a linear SVM by repeatedly updating parameters over n_epochs passes.
    n_samples, n_features = x.shape
    params = initialize_parameters(n_features)
    for _ in range (n_epochs):
        gd = compute_gradients(x, y, params, reg_lambda)
        params = apply_update(params, gd, learning_rate)
    return params

# Step 10 - predict_labels
import numpy as np

def predict_labels(x, params):
    # TODO: return an array of {-1, +1} labels, one per row of x, using params['w'] and params['b'].
    scores = compute_scores(x, params)
    return predict_from_scores(scores)

# Step 11 - accuracy_score
import numpy as np

def accuracy_score(y_pred, y_true):
    # TODO: return the fraction of positions where y_pred equals y_true.
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    s = np.where(y_pred == y_true, 1, 0)
    return np.mean(s)

