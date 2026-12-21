# Digit Classifier
## Neural Network Built From Scratch
<em>Note: This project is a re-upload and was completed 05-28-2026.</em>

My machine learning course at UW-Milwaukee taught me the theory behind deep neural networks and 
how they are implemented through various class projects where I created neural networks with the Sklearn library. 
I wanted to take this a step further and challenge myself to implement a fully connected neural network from scratch to truly understand the architecture and backpropagation algorithm.

I decided to use the MNIST dataset for this project and designed a vanilla deep neural network with leaky relu and softmax activation functions and 
cross-entropy loss to classify digits 0-9 from 28x28 grayscale images (MNIST) with 95% accuracy.


## Analysis
Overall, my model was able to correctly classify 95.05% of the examples it was tested on. 

<div align="center">
  <img align="center" width="900" src="figures/loss-accuracy.png">
</div>

The figure above outlines the loss and accuracy measures at each epoch. 
I chose 10 epochs of training for this task because the validation and training sets for both loss and accuracy more or less converge at this epoch. 
In other words, continuing to train the model on more epochs would lead to overfitting, as the neural network would start to memorize the training data instead of generalize from it. 
This would cause training accuracy to balloon while overall accuracy decreases.

<div align="center">
  <img align="center" width="900" src="figures/misclassifications.png">
</div>

These two bar graphs show where the model struggled most, broken down by digit class. 
The left chart shows the raw count of wrong predictions per digit, while the right shows the percentage of wrong predictions per digit. 
Digits 0 and 1 were classified most accurately, each only contributing <4% to error. 
These digits have simple and distinct shapes, which likely made it easy for the neural network to pick up on their features. 
The model performed worst on digits 2, 7, 8, and 9, each contributing >13% to error.

<div align="center">
  <img align="center" width="900" src="figures/wrong-guesses.png">
</div>

Digging a little deeper, each of these bar graphs shows which digits the model incorrectly guessed for the four hardest digits: 2, 7, 8, and 9. 
Digit 2 was most often confused with an 8 (~24% of the time), which would resemble an 8 if its middle diagonal were closed into a loop. 
Digit 7 was significantly misclassified as a 9 (~47% of the time), 
likely because both digits share a similar structure of a downward diagonal line and the model had a hard time differentiating between the top horizontal line of a 7 and a top loop of a 9. 
Digit 8 was most often confused with a 3 (~24% of the time) and a 5 (~22% of the time): 
a 3 would closely resemble an 8 if a vertical stroke were added on the left side, and similarly a 5 would resemble an 8 if its middle diagonal were closed into a loop. 
Digit 9 was most frequently misclassified as a 4 (~34% of the time), 
likely because the two share a very similar closed upper loop connected by a vertical line.

All of the above bar graphs paint a bigger picture. 
While my model scores with 95.05% accuracy overall, 
it does not take into consideration the varation of error across digit classes. 
My model can handle simple, distinct digits like 0 and 1 but struggles with digits that share structual features. 
This pattern suggests that the representations my model abstracted may not have been descriptive enough to separate visually similar digits. 
It should also be noted that this was the outcome of this particular instance of training. 
Neural networks are not deterministic, meaning if I were to train the same model on the same dataset, it may or may not pick up on different features and struggle with other digits instead.

## Conclusion
There are several optimizations I could have implemented to improve my model further. 
One option would have been to use parametric ReLU (PReLU) instead of leaky ReLU. 
Unlike leaky ReLU, which binds the negative-slope coefficient to a single fixed value, 
PReLU allows the network to learn the coefficient during backpropagation, meaning each activation can tune itself to a value that minimizes the loss,  
rather than being stuck at a fixed constant I set arbitrarily.

Another improvement would have been incorporating randomized dropout during training. 
By randomly deactivating a different subset of neurons on each forward pass, 
the network is forced to learn more generalized representations of the data instead of relying on specific neurons to memorize training examples. 
This would have helped reduce overfitting and likely improved overall accuracy.

I could have also increased the number of hidden layers and the number of nodes in each hidden layer, 
which may have helped the model learn more abstract and descriptive features than it did.

Finally, implementing a convolutional neural network (CNN) instead would have been the most impactful change. 
My fully connected model can semi-accurately learn to detect abstract features like edges, curves, and shapes through its successive hidden layers, 
but it has no built-in way to recognize that a feature in one part of an image is the same as that feature somewhere else. 
CNNs achieve translational equivariance through the shared weights they use in convolutional filters. 
This would have made my model far better at classifying features regardless of where they appear in the image.

## Usage
To run on macOS and Linux:
```bash
./run.sh
```

To run on Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python nn.py
```
