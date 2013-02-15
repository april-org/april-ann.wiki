This page describe the utilities to build and train ANNs. Three main sections are written: the easy building procedure for MLPs, the training helpers, and finally the hard way to train any kind of ANN.

The easy approach: all-all MLP
==============================

The more simple kind of ANN is a Multilayer Perceptron (MLP) where each layer is fully connected with the next layer (feed-forward, all-all connections).

Building the MLP: `ann.mlp.all_all.generate`
--------------------------------------------

The first step is to generate the ANN using the function `ann.mlp.all_all.generate(table)` which receives a table with this fields:

- `topology`: is a string like "120 inputs 256 logistic 50 linear 100 tanh 10 softmax", where is described the size of each layer and the activation function. The first activation is always `input`, and the rest could be one of: `logistic`, `linear`, `tanh`, `softmax`. The `softmax` is restricted to be always at the output layer (which is the last layer of the description string).

- `bunch_size`: the bunch of patterns that will be used for update once time the weights (mini-batch).

- `w` and `oldw` fields: are optional. They are matrices (`matrix` instances) with ALL weights of the MLP. The weights are ordered by neurons, and the first weight of each neuron is its bias.

- `random`, `inf`, `sup`, and `use_fanin` fields: are needed if you don't supply `w` field. The `random` is an instance of a `random(seed)`, `inf` and `sup` are a multiplicative factors (numbers) used for define the initial range of the weights, and `use_fanin` is a boolean field which indicates if uses or not fanin in order to initilize the weights.

If `use_fanin=true`, the uniform distribution of weights will be: [ inf/sqrt(fanin), sup/sqrt(fanin) ]. In other case, the initial range will be [inf, sup].

Error functions
---------------

Three main error functions are implemented: mean square error (MSE), simplified form of cross-entropy, and full form of cross-entropy. However, cross-entropy like functions could be specialized for logistic or softmax output:

- `ann.error_functions.mse()` returns an instance of the MSE error function.

- `ann.error_functions.cross_entropy()` returns an instance of the simplified version of cross-entropy.

- `ann.error_functions.full_cross_entropy()` returns an instance of the full version of cross-entropy.

- `ann.error_functions.logistic_cross_entropy()` returns an instance of the simp. version of cross-entropy, but specialized to logistic or softmax outputs.

- `ann.error_functions.full_logistic_cross_entropy()` returns an instance of the full version of cross-entropy, but specialized to logistic or softmax outputs.

In order to select the error function, ANN objects implements the method:

```Lua
thenet = ann.mlp.all_all.generate(........)
thenet:set_error_function(ann.error_functions.mse())
```

Activation functions
--------------------

linear

logistic

tanh

softmax

Training facilities and algorithms
==================================

stopping criterions

training algorithms: cross-validation

ANN from scratch (the hard way)
===============================