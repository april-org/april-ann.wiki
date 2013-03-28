This page describe the utilities to build and train ANNs. Three main sections are written: the easy building procedure for MLPs, the training helpers, and finally the hard way to train any kind of ANN.

The easy way: all-all MLP
=========================

The more simple kind of ANN is a Multilayer Perceptron (MLP) where each layer is fully connected with the next layer (feed-forward, all-all connections).

### Building the MLP: `ann.mlp.all_all.generate` ###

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

### Load and save: `ann.mlp.all_all.load` and `ann.mlp.all_all.save` ###

```Lua
-- saves weights using binary option and also keep weights of previous iteration (for momentum term)
ann.mlp.all_all.save(thenet, "net_filename.net", "binary", "old")
-- saves weights using ascii option
ann.mlp.all_all.save(thenet, "net_filename.net", "ascii", "old")

-- loads weights from a filename, second argument is bunch_size
thenet = ann.mlp.all_all.load("net_filename.net", 32)
```

### Error functions: `ann.error_functions` ###

```Lua
thenet:set_error_function(ann.error_functions.mse())
```

Three main error functions are implemented: mean square error (MSE), simplified form of cross-entropy, and full form of cross-entropy. However, cross-entropy like functions could be specialized for logistic or softmax output:

- `ann.error_functions.mse()` returns an instance of the MSE error function.

- `ann.error_functions.cross_entropy()` returns an instance of the simplified version of cross-entropy.

- `ann.error_functions.full_cross_entropy()` returns an instance of the full version of cross-entropy.

- `ann.error_functions.logistic_cross_entropy()` returns an instance of the simp. version of cross-entropy, but specialized to logistic or softmax outputs.

- `ann.error_functions.full_logistic_cross_entropy()` returns an instance of the full version of cross-entropy, but specialized to logistic or softmax outputs.

### Set and get of hyperparameters: `thenet:set_option` and `thenet:get_option`###

```Lua
thenet:set_option("learning_rate", number)
thenet:set_option("momentum", number)
thenet:set_option("weight_decay", number)
thenet:set_option("dropout", number)
thenet:set_option("dropout_seed", number)
thenet:set_option("neuron_squared_length_upper_bound", number)

lr      = thenet:get_option("learning_rate")
mt      = thenet:get_option("momentum")
wd      = thenet:get_option("weight_decay")
dp      = thenet:get_option("dropout")
dp_seed = thenet:get_option("dropout_seed")
squarep = thenet:get_option("neuron_squared_length_upper_bound")
```

Training facilities and algorithms
==================================

**NOTE** that this functions receive an ANN prepared to train, so you must properly setup it using `set_option` functions.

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
     -- table t = { current_epoch, train_error, train_improvement, train_params }
     printf("%d %f (%f) max epochs: %d\n",
            t.current_epoch, t.train_error, 
            t.train_improvement, train_params.max_epochs)
     -- t.train_params is the table that you use to execute train_wo_validation function
  end,
}
```

- `ann.train_crossvalidation`: Trains an ANN object using a training partition and a validation partition. Training is performed during a minimum number of epochs until certain stopping criterion is accomplished over the validation partition. It recieves a table and returns another table:

```Lua
training_data = {
  input_dataset  = training_input_dataset,
  output_dataset = training_output_dataset,
  shuffle        = random(SEED), -- SEED is a number
  replacement    = nil,          -- if needed
}
validation_data = {
  input_dataset  = validation_input_dataset,
  output_dataset = validation_output_dataset
}
result = ann.train_crossvalidation{
  ann = thenet,
  training_table     = training_data,
  validation_table   = validation_data,
  min_epochs         = 4,
  max_epochs         = 1000,
  stopping_criterion = FUNCTION EXPLAINED BELOW,
  update_function    =
  function(t) printf("%4d %.6f %.6f (%4d %.6f) max epochs: %d\n",
                     t.current_epoch,
                     t.train_error,
                     t.validation_error,
                     t.best_epoch,
                     t.best_val_error,
                     t.train_params.max_epochs)
     -- t.train_params is the table that you use to execute train_crossvalidation function
  end,
  validation_function = function(thenet, val_table)
                          -- by default is this. IT IS AN OPTIONAL FUNCTION
                          return thenet:validate_dataset(val_table)
                        end
}
print(result.best_net, result.best_val_error, result.best_epoch,
      result.last_train_error, result.last_val_error, result.last_epoch)
```

### Stopping criterions ###

For cross-validation scheme, exists two predefined stopping criterions, which are functors that return the function used as criterion:

- `ann.stopping_criterions.make_max_epochs_wo_imp_absolute`: which receives a constant indicating the maximum number of epochs without improve validation. A tipical value is between 10 and 20, depending in the task.

- `ann.stopping_criterions.make_max_epochs_wo_imp_relative`: which receives a constant indicating the maximum value for current_epoch/best_epoch. A tipical value for this is 2.

This two criterions could be used as this:

```Lua
result = ann.train_crossvalidation{
  ann = thenet,
  ...
  stopping_criterion = ann.stopping_criterions.make_max_epochs_wo_imp_relative(2),
  ...
}
```

Also you can create your own stopping criterion, which is a function which receives a table:

```Lua
result = ann.train_crossvalidation{
  ann = thenet,
  ...
  stopping_criterion = function(t)
    -- t contains this fields:
    --   * current_epoch
    --   * best_epoch
    --   * best_val_error
    --   * train_error
    --   * validation_error
    --   * train_params
    return true IF ANY CRITERIA USING t TABLE FIELDS
  end,
  ...
}
```

ANN from scratch (the hard way)
===============================

ANNs are implemented over three kind of objects which define the two main operations of an ANN: forward step (compute outputs) and backward step (update weights):

- Activation units: represent a layer of neurons, they C++ objects stored at the ANN object.

- Connections: weights matrices and bias vectors are considered connections, and they are stored together in a determined order. Normally, for all ANNs build using April facilities, the order is always { bias1, weights1, bias2, weights2, ...}, alternating bias and weights.

- Actions: are stored in an array which defines the order of execution of operations in the ANN. Exists different types of actions, to compute activation function, add bias vector to units sum, add dot product of inputs * weights for each unit sum, ...

Actions are the most important object, its order define the order of operations, and exists some function facilities implemented to ensure the correct use of actions. However, an expert ANN developer could mix them as they desire. 

It is possible to access to connections of an ANN using the function:

```Lua
ann:get_layer_connections(i)
```

where `i` is the position at the connections array.

Activation units: layers of neurons
-----------------------------------

Activation functions: how neurons activate
------------------------------------------

Connections: weights matrices (and bias vectors)
------------------------------------------------

Exists two type of connections objects. They are basically pure data (with minimum logic):

- Bias vectors: contain one weight for each neuron.

- Weight matrices: contain INPUTSxOUTPUTS weights.

Each of this objects complain the following interface:

```Lua
-- ann2 is an ANN object in Lua
-- cnn is a connection object in Lua
local cnn_clone = cnn:clone(ann2) -- returns a deep copy of cnn object for be used with ann2 object
cnn:load{
  w = weights_matrix (in row major),
  oldw = another_weights_matrix (in row major),
  first_pos = where is the first weight at the given matrix,
  column_size = the size of a column in the cnn object (internally, matrixes are stored in column major)
}
local w,oldw,size = cnn:weights() -- copies the weights to matrices and return them
                                  -- and the number of weights
local size = cnn:size() -- number of weights in the object
-- randomize_weights initialize the weights following uniform distribution at range [inf, sup]
cnn:randomize_weights{
  random = random(seed),
  inf = NUMBER,
  sup = NUMBER,
}
```

Connections are stored internally at column major, but externally they are viewed as row major. Therefore, the loaded and returned weights matrices has this format:

```
w(i1,o1)  w(i2,o1)  w(i3,o1)  ...
w(i1,o2)  w(i2,o2)  w(i3,o2)  ...
...       ...       ...
```

where `w(a,b)` is the weight which connects input `a` with output `b`. Be sure that your matrices has this format.

Actions: what ANN do with units, functions, and connections
-----------------------------------------------------------