import numpy as np
import keras as kr
from math import log
''' ==================== SET UP ==================== '''
IMAGE_SIZE_FLATTENED = 784 # DO NOT CHANGE
NUM_INPUTS = IMAGE_SIZE_FLATTENED # DO NOT CHANGE
NUM_OUTPUTS = 10 # DO NOT CHANGE

NUM_HIDDEN_LAYERS = 3 # MUST be 1 at minimum.
NUM_HIDDEN_NODES_PER_LAYER = 100
ALPHA = 0.01 # For leaky relu
LEARNING_RATE = 0.0001
EPOCHS = 10
VAL_SPLIT = 0.1 # % validation set split

''' ==================== HELPER METHODS ==================== '''

''' ONE HOT ENCODING '''
def one_hot_encode(target: int) -> np.ndarray:
    encoded = np.zeros(NUM_OUTPUTS)
    encoded[target] = 1
    return encoded

''' ACTIVATION FUNCTIONS '''
def leaky_relu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, ALPHA * x)

def d_leaky_relu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, 1, ALPHA)

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x)) # need subtract by np.max(x) to prevent overflow/underflow
    return e / np.sum(e)

''' LOSS FUNCTION '''
def cross_entropy_loss(predicted: np.ndarray, actual: int) -> float:
    return -1 * log(max(predicted[actual], 1e-15))

def d_cross_entropy_loss(predicted: np.ndarray, actual: int) -> np.ndarray:
    actual_encoded = one_hot_encode(actual)
    return predicted - actual_encoded

''' ==================== ALGORITHM ==================== '''
''' PASSFORWARD '''
def pass_forward(input: np.ndarray, hidden_layers: np.ndarray, 
                 output: np.ndarray, weights: np.ndarray, biases: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # inputs - first hidden layer
    hidden_layers[0] = np.dot(input, weights[0]) + biases[0]
    hidden_layers[0] = leaky_relu(hidden_layers[0])
    # hidden layer - hidden layer
    for i in range(1, NUM_HIDDEN_LAYERS):
        hidden_layers[i] = np.dot(hidden_layers[i-1], weights[i]) + biases[i]
        hidden_layers[i] = leaky_relu(hidden_layers[i])
    # hidden layer - output layer
    output = np.dot(hidden_layers[-1], weights[-1]) + biases[-1]
    output = softmax(output)

    return hidden_layers, output

''' BACKPROPOGATE '''
def back_propogate(input: np.ndarray, hidden_layers: np.ndarray, 
                   output: np.ndarray, weights: np.ndarray, 
                   biases: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    
    # weights output -> last hidden layer
    output_gradient = d_cross_entropy_loss(output, target)
    weights[-1] -= LEARNING_RATE * np.outer(hidden_layers[-1], output_gradient)
    biases[-1] -= LEARNING_RATE * output_gradient

    # propogate
    propagated = np.dot(weights[-1], output_gradient)

    # weights hidden layer -> hidden layer
    for i in range(NUM_HIDDEN_LAYERS - 1, 0, -1):
        hidden_gradient = d_leaky_relu(hidden_layers[i]) * propagated
        weights[i] -= LEARNING_RATE * np.outer(hidden_layers[i - 1], hidden_gradient)
        biases[i] -= LEARNING_RATE * hidden_gradient
        propagated = np.dot(weights[i], hidden_gradient)
    
    # weights first hidden layer -> input
    input_gradient = d_leaky_relu(hidden_layers[0]) * propagated
    weights[0] -= LEARNING_RATE * np.outer(input, input_gradient)
    biases[0] -= LEARNING_RATE * input_gradient

    return weights, biases

''' DATA INITALIZATION '''
# import
training_data, test_data = kr.datasets.mnist.load_data()

# training data
# split into features / targets
tr_features = training_data[0]
tr_targets = training_data[1]
# normalize features
tr_features = tr_features / 255.0
# section off validation set
val_size = int(len(tr_features) * VAL_SPLIT)
val_features = tr_features[:val_size]
val_targets  = tr_targets[:val_size]
# reassign features / targets after taking out validation set
tr_features  = tr_features[val_size:]
tr_targets   = tr_targets[val_size:]

# test data
# split into features / targets
te_features = test_data[0]
te_targets = test_data[1]
#normalize features
te_features = te_features / 255.0

''' NODE INITALIZATION '''
# 28 x 28 images flat
input = np.zeros(IMAGE_SIZE_FLATTENED)
# 10 outputs (digits 0 - 9)
output = np.zeros(NUM_OUTPUTS)
# NUM_HIDDEN_LAYERS layers * NUM_HIDDEN_NODES_PER_LAYER nodes
hidden_layers = np.zeros((NUM_HIDDEN_LAYERS, NUM_HIDDEN_NODES_PER_LAYER))

''' WEIGHT INITALIZATION '''
def he_weight_initalization(fan_in: int, fan_out: int) -> np.ndarray:
    return np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)

weights = []
# input - first hidden layer weights
weights.append(he_weight_initalization(NUM_INPUTS, NUM_HIDDEN_NODES_PER_LAYER))
# inner hidden layer(s)
for _ in range(NUM_HIDDEN_LAYERS - 1):
    weights.append(he_weight_initalization(NUM_HIDDEN_NODES_PER_LAYER, NUM_HIDDEN_NODES_PER_LAYER))
# last hidden layer - output
weights.append(he_weight_initalization(NUM_HIDDEN_NODES_PER_LAYER, NUM_OUTPUTS))

''' BIAS INITALIZATION '''
biases = []

# hidden layer(s)
for _ in range(NUM_HIDDEN_LAYERS):
    biases.append(np.zeros(NUM_HIDDEN_NODES_PER_LAYER))
# output layer
biases.append(np.zeros(NUM_OUTPUTS))

''' TRAIN '''
print("========== TRAINING ==========")

benchmark_history = [[], [], [], []] # tracker for loss and accuracy analysis

num_training_examples = len(tr_features)
for epoch in range(EPOCHS):
    # training set
    total_loss = 0
    correct = 0
    for i in range(num_training_examples):
        input = tr_features[i].flatten()
        # pass forward
        hidden_layers, output = pass_forward(input, hidden_layers, output, weights, biases)
        # calculate error
        total_loss += cross_entropy_loss(output, tr_targets[i])
        predicted = np.argmax(output)
        if predicted == tr_targets[i]:
            correct += 1
        # back propogate
        weights, biases = back_propogate(input, hidden_layers, output, weights, biases, tr_targets[i])
    
    # validation set
    val_total_loss = 0
    val_correct = 0
    num_validation_examples = len(val_features)
    for j in range(num_validation_examples):
        val_input = val_features[j].flatten()
        # pass forward
        hidden_layers, output = pass_forward(val_input, hidden_layers, output, weights, biases)
        # calculate error
        val_total_loss += cross_entropy_loss(output, val_targets[j])
        if np.argmax(output) == val_targets[j]:
            val_correct += 1
    
    # benchmarks
    loss = total_loss / num_training_examples
    accuracy = correct / num_training_examples
    val_loss = val_total_loss / num_validation_examples
    val_accuracy = val_correct / num_validation_examples
    
    benchmark_history[0].append(loss)
    benchmark_history[1].append(accuracy)
    benchmark_history[2].append(val_loss)
    benchmark_history[3].append(val_accuracy)

    print(f"Epoch {epoch}/{EPOCHS - 1} - loss: {loss:.4f} - acc: {accuracy * 100:.2f}% - val_loss: {val_loss:.4f} - val_acc: {val_accuracy * 100:.2f}%")

