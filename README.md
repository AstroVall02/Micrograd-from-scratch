This is my implementation of Andrej Karpathy's Micrograd, which is a scalar-valued autograd engine, which is modeled around PyTorch.
Link- https://www.youtube.com/watch?v=VMj-3S1tku0&list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ

NOTE: This lecture follow through came only AFTER a clear understanding of the underlying mathematical structure, for which I give credit to the 4-part video lecture series "Neural Networks" by 3Blue1Brown(Grant Sanderson).
Link- https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi

## The purpose of this build was to learn the actual mathematics and logic involved in the implementation of Neural Networks and to understand the core mechanics of why Machine Learning works.

### Concepts learnt during the course of this build-
1) Derivatives, partial derivatives and their actual physical meaning during implementation
2) Computational graphs to visualize a Neural Network
3) Forward pass through the graph to make a prediction
4) Backpropagation and the mathematics behind it (chain rule)
5) Implementation of an Artificial Neuron
6) Implementation of an MLP (Multi Layer Perceptron) with hidden layers
7) Implementation of a Loss Function using Mean Squared Error
8) Implementation of simple Gradient Descent to update the weights of various connections between neurons of various layers and minimize the Loss
9) Concept of Stochastic Gradient Descent

### Important bugs and issues fixed during this build-
1) Various operations on Value class objects requiring reverse operations as well (Ex: __mul__ requiring __rmul__)
2) Critical issue of Zeroing Gradients before every backpropagation step so that gradients from previous steps do not get accumulated, causing a massive step size (learning rate)
3) Import of additional python libraries, such as "random"
