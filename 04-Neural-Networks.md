This page describe the utilities to build and train ANNs. Three main sections are written: the easy building procedure for MLPs, the training helpers, and finally the hard way to train any kind of ANN.

The easy way: all-all MLP
=========================

The more simple kind of ANN is a Multilayer Perceptron (MLP) where each layer is fully connected with the next layer (feed-forward, all-all connections).

Building the MLP: `ann.mlp.all_all.generate`
--------------------------------------------

```Lua
-- randomly initilized, using fan-in
thenet = ann.mlp.all_all.generate{
  topology  = "256 inputs 128 tanh 10 softmax",
  use_fanin = true,
  inf       = -0.1,
  sup       =  0.1,
  random    = random(9876)
}

-- using a previous weights matrix
wmatrix = matrix(.....) -- where the weights are stored
thenet = ann.mlp.generate{
  topology  = "256 inputs 128 tanh 10 softmax",
  w         = wmatrix,
}
```

The first step is to generate the ANN using the function `ann.mlp.all_all.generate(table)` which receives a table with this fields:

- `topology`: is a string like "120 inputs 256 logistic 50 linear 100 tanh 10 softmax", where is described the size of each layer and the activation function. The first activation is always `input`, and the rest could be one of: `logistic`, `linear`, `tanh`, `softmax`. The `softmax` is restricted to be always at the output layer (which is the last layer of the description string).

- `bunch_size`: the bunch of patterns that will be used for update once time the weights (mini-batch).

- `w` and `oldw` fields: are optional. They are matrices (`matrix` instances) with ALL weights of the MLP. The weights are ordered by neurons, and the first weight of each neuron is its bias.

- `random`, `inf`, `sup`, and `use_fanin` fields: are needed if you don't supply `w` field. The `random` is an instance of a `random(seed)`, `inf` and `sup` are a multiplicative factors (numbers) used for define the initial range of the weights, and `use_fanin` is a boolean field which indicates if uses or not fanin in order to initilize the weights.

If `use_fanin=true`, the uniform distribution of weights will be: [ inf/sqrt(fanin), sup/sqrt(fanin) ]. In other case, the initial range will be [inf, sup].

Load and save: `ann.mlp.all_all.load` and `ann.mlp.all_all.save`
----------------------------------------------------------------

```Lua
-- saves weights using binary option and also keep weights of previous iteration (for momentum term)
ann.mlp.all_all.save(thenet, "net_filename.net", "binary", "old")
-- saves weights using ascii option
ann.mlp.all_all.save(thenet, "net_filename.net", "ascii", "old")

-- loads weights from a filename, second argument is bunch_size
thenet = ann.mlp.all_all.load("net_filename.net", 32)
```

Error functions: `ann.error_functions`
--------------------------------------

```Lua
thenet:set_error_function(ann.error_functions.mse())
```

Three main error functions are implemented: mean square error (MSE), simplified form of cross-entropy, and full form of cross-entropy. However, cross-entropy like functions could be specialized for logistic or softmax output:

- `ann.error_functions.mse()` returns an instance of the MSE error function.

- `ann.error_functions.cross_entropy()` returns an instance of the simplified version of cross-entropy.

- `ann.error_functions.full_cross_entropy()` returns an instance of the full version of cross-entropy.

- `ann.error_functions.logistic_cross_entropy()` returns an instance of the simp. version of cross-entropy, but specialized to logistic or softmax outputs.

- `ann.error_functions.full_logistic_cross_entropy()` returns an instance of the full version of cross-entropy, but specialized to logistic or softmax outputs.

Set and get of hyperparameters: `thenet:set_option`
---------------------------------------------------

```Lua
thenet:set_option("learning_rate", number)
thenet:set_option("momentum", number)
thenet:set_option("weight_decay", number)
```

Training facilities and algorithms
==================================

Two training methods are implemented:

- `ann.train_wo_validation`: Trains an ANN without validation, for a minimum number of epochs and until the improvement in training was less than a given value. It receives a table and returns the BEST ann found during training:

```Lua
best_net = ann.train_wo_validation{
  min_epochs =   10,
  max_epochs = 1000,
  ann        = thenet,
  training_table = { input_dataset  = train_input_dataset,
                     output_dataset = train_output_dataset },
  percentage_stopping_criterion = 0.01, -- 1%
  update_function = function(t)
{  current_epoch     = NUMBER,
                               train_error       = NUMBER,
                               train_improvement = NUMBER,
                               train_params      = TABLE WITH PARAMS OF
                                                   train_wo_validation FUNCTION}
    -- A FUNCTION WHICH RECEIVES A TABLE.
    -- USEFUL FOR UPDATE THINGS BETWEEN EPOCHS AND TO PRINT
    -- TO DISPLAY OR DISK.
  end
}
```

stopping criterions

training algorithms: cross-validation

ANN from scratch (the hard way)
===============================

Activation units: layers of neurons
-----------------------------------

Activation functions: how neurons activate
------------------------------------------

Connections: weights matrices (and bias vectors)
------------------------------------------------

Actions: what ANN do with units, functions, and connections
-----------------------------------------------------------