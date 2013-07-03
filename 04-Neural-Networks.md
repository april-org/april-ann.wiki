This page describe the utilities to build and train ANNs. Four main sections are
written: a desciprion of ANN concepts in April-ANN, the easy building procedure
for MLPs, the training helpers, and finally the manual way to train any kind of
ANN.

ANN components
==============

Inspired by other toolkits (as Torch 9 or pyBrain), ANNs are described as a
composition of blocks call ANN components, so one component is a neural network
itself. A list of all available components appears executing:

```Lua
april_help("ann.components")
```

Nevertheless, the composition procedure will be explained later. An ANN
component is identified by a name string (which will be automatically generated
if not given). The name must be unique. Some components contains weights in
their core, which are estimated by gradient descent algorithm
(backpropagation). Connection weights objects are identified by a weights name
parameter, which could be reused. If two components have the same weights name,
then they share the same connections object.

All components have an input and output size, which defines the number of weights
(if needed) and the fan-in/fan-out of the component. Components need to be
build (build method) once they are constructed. Build procedure allocates
memory for connections and checks input/output sizes of components.

More accurate description is available at `april_help`, but don't be affraid, the next
section presents an abstraction for train MLPs which automatically does a lot of
this work:

```Lua
april_help("ann.components.base")
april_help("ann.components.base.build")
```

The easy way: all-all MLP
=========================

The simpliest kind of ANN is a Multilayer Perceptron (MLP) where each layer is
fully connected with the next layer (feed-forward, all-all connections).

### Building the MLP: `ann.mlp.all_all.generate` ###

The method `generate` returns an special component object, which cannot be
modified. Actually, it is a Lua table formed by an `ann.components.stack`
instance and other information useful to load and save the MLPs, and it
implements wrapper Lua functions to ANN component methods.

```Lua
-- creates an ANN component for a MLP with the given description
thenet = ann.mlp.all_all.generate("256 inputs 128 tanh 10 log_softmax")

-- creates an instance of a trainer object for previous ANN component,
-- using the multi-class cross-entropy loss function (for 10 output units),
-- and using a bunch_size of 32. Loss function and bunch_size are optional.
trainer = trainable.supervised_trainer(thenet,
				       ann.loss.multi_class_cross_entropy(10),
				       32)

-- builds the component contained into trainer object
trainer:build()

-- initializes the weights randomly, using fan-in and fan-out
trainer:randomize_weights{
  random      = random(1234),
  inf         = -0.1,
  sup         =  0.1,
  use_fanin   = true,
  use_fanout  = true,
}
```

As said before, each component has a unique name, and if needed a weights
name. The next code iterates over all components:

```Lua
> for name,c in trainer:iterate_components() do print(name,c) end
actf1	instance 0x7fc3e94850a0 of ann.components.base
actf2	instance 0x7fc3e9485550 of ann.components.base
b1	instance 0x7fc3e9484f80 of ann.components.base
b2	instance 0x7fc3e9485410 of ann.components.base
c1	instance 0x7fc3e9484a10 of ann.components.base
layer1	instance 0x7fc3e9484e80 of ann.components.base
layer2	instance 0x7fc3e9485310 of ann.components.base
w1	instance 0x7fc3e9484ee0 of ann.components.base
w2	instance 0x7fc3e9485370 of ann.components.base
```

The MLP is composed by 9 components, two activation functions (actf1 and actf2),
two bias components (b1 and b2), one stack component which works as a container
(c1), two hyperplane components containing one bias and one dot_product each one
(layer1 and layer2), and finally two dot_product components (w1 and w2) which
contains weight matrixes.

It is also possible to iterate over all weigths names:

```Lua
> for name,connections in trainer:iterate_weights() do print(name,connections) end
b1	instance 0x7f8563c11630 of ann.connections
b2	instance 0x7f8563c120c0 of ann.connections
w1	instance 0x7f8563c11500 of ann.connections
w2	instance 0x7f8563c111a0 of ann.connections
```

So, our MLP contains two bias vectors (b1 and b2, corresponding with b1 and b2
components), and two weights matrixes (w1 and w2, corresponding with w1 and w2
components). All MLPs generated automatically assign this names to its
components and weights.


One time the component is build by using a trainer instance, the trainer exposes
two interesting methods `trainer:component(COMPONENT_NAME_STRING)` which returns
the component given its name, and `trainer:weights(WEIGTHS_NAME_STRING)` which
returns the connection weigths object given its weigths_name attribute.

More info about `trainable.supervised_trainer` doing:

```Lua
april_help("trainable.supervised_trainer")
```

### Load and save ###

Two save/load schemes are implemented for all-all MLPs. The first is related to
the component all-all (generated throught function `ann.mlp.all_all.generate`).
The second is related to the `trainable.supervised_trainer` object, and will
be detailed in following sections.

#### All-All component save and load: `ann.mlp.all_all.load` and `ann.mlp.all_all.save` ####

This two functions can store and load from a file the component generated via
`ann.mlp.all_all.generate` function. It only works with this kind of object.
The save function has the precondition of a build component. The load function
loads the weights and returns a built component.

```Lua
-- saves weights using binary option and also keep weights
-- of previous iteration (for momentum term)
ann.mlp.all_all.save(thenet, "net_filename.net", "binary")
-- saves weights using ascii option
ann.mlp.all_all.save(thenet, "net_filename.net", "ascii")

-- loads weights from a filename, and returns a built component
thenet = ann.mlp.all_all.load("net_filename.net")

-- in any case, it is possible to instantiate a trainer, with MSE loss function
-- asking the component for the number of output units, and with 32 bunch_size
-- parameter
trainer = trainable.supervised_trainer(thenet,
                                       ann.loss.mse(thenet:get_output_size()),
				       32)
```

#### Save and load via `trainable.supervised_trainer` ####

Save and load via `trainable` writes to disk the model, weights, loss function,
and bunch size (note that this list could be larger in the future). The object
must be at build state before save, and load returns a built `trainable` object:

```Lua
thenet  = any ann component (even an instance of ann.mlp.all_all)
trainer = trainable.supervised_trainer(thenet, loss_function, bunch_size)
trainer:build()

-- save method
trainer:save("net_filename.net", "binary")

-- load method, loss function and bunch_size could be overwritten optionally.
-- If not given the load method uses which objects saved at the file.
trainer = trainable.supervised_trainer.load("net_filename.net")
```

### Loss functions: `ann.loss` ###

The loss function is used to train the ANNs via gradient descent
algorithm. Trainer objects needs an instance of a loss function to perform
training, being a very useful abstraction of standard training procedures.

Detailed information about loss functions is in:

```Lua
april_help("ann.loss")
```

The loss function could be set at trainer constructor, or using the method
set_loss_function:

```Lua
trainer:set_loss_function(ann.loss.mse())
```

Three main error functions are implemented: mean square error (MSE), two class
cross-entropy, and multi-class cross-entropy. Note that cross-entropy like
functions are specialized for log_logistic or log_softmax output activation
functions:

- `ann.loss.mse(SIZE)` returns an instance of the MSE error function for SIZE neurons.

- `ann.loss.cross_entropy(SIZE)` returns an instance of the two-class
cross-entropy. It only works for `SIZE=1` (you can instantiate it with different
sizes, but it will fail during training). It only works with `log_logistic`
output activation function.

- `ann.loss.multi_class_cross_entropy(SIZE)` returns an instance of the
multi-class cross-entropy.  The parameter must be `SIZE>2`, so for two-class
problems only one output unit with cross-entropy is needed. It only works with
`log_logistic` or `log_softmax` output activation function (its better to use
`log_softmax`).

### Set and get of hyperparameters: `thenet:set_option` and `thenet:get_option`###

Any component could be parametrized to use different hyperparameters. However,
as was stated at the introduction, an ANN component is a composition of several
components, so the parametrization of a parent component implies the same
parametrization for the child components. It is possible to parametrize a child
component without affect the parents. In order to parametrize a component, you
can use `trainer:component(NAME)` to get the component which you want to modify:


```Lua
-- in this case, thenet is the parent component, so the parameters are
-- set for all child components
thenet:set_option("learning_rate", number)
thenet:set_option("momentum", number)
thenet:set_option("weight_decay", number)
-- for dropout (see dropout http://www.cs.toronto.edu/~nitish/msc_thesis.pdf)
thenet:set_option("max_norm_penalty", number)
thenet:set_option("dropout_seed", number)
-- dropout is a very especial option, it modifies training, but also modifies
-- validation (or test) phase. Also it must be applied carefully to not apply
-- dropout at the output of your model. Dropout is applied to
-- activation_function_components. A function like this will help to not apply
-- it to the output activation function:
function set_dropout(trainer)
  -- max is the number of components which has a name match with the string "actf.*"
  local max=trainer:count_components("^actf.*$")
  for name,component in trainer:iterate_components("^actf.*$") do
    -- "actf"..max is the output activation function component, so we avoid it
    if name ~= "actf"..max then component:set_option("dropout_factor", 0.5) end
  end
end

-- be carefull with get_option method, if you do a get from a parent component,
-- it only returns the value of the first child component
lr      = thenet:get_option("learning_rate")
mt      = thenet:get_option("momentum")
wd      = thenet:get_option("weight_decay")
maxnorm = thenet:get_option("max_norm_penalty")
```


Training facilities and algorithms
==================================

**NOTE** that this functions receive an ANN prepared to train, so you must
  properly setup it using `set_option` functions.

The `trainable.supervised_trainer` object implements a lot of methods to
train ANNs automatically. See `april_help("trainable.supervised_trainer")`
for more details.

Two training methods are implemented:

- `train_wo_validation`: Trains an ANN without validation, for a minimum number of epochs and until the improvement in training was less than a given value. It receives a table and returns the BEST ann found during training:

```Lua
best = trainer:train_wo_validation{
  min_epochs =   10,
  max_epochs = 1000,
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
-- best is an instance of trainable.supervised_trainer
```

- `ann.train_holdout_validation`: Trains an ANN object using a training
  partition and a validation partition. Training is performed during a minimum
  number of epochs until certain stopping criterion is accomplished over the
  validation partition. It recieves a table and returns another table:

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
result = trainer:train_holdout_validation{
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
print(result.best, result.best_val_error, result.best_epoch,
      result.last_train_error, result.last_val_error, result.last_epoch)
-- result.best is an instance of trainable.supervised_trainer
```

### Custom training and validation functions

Previous methods allow the definition of custom training and validation functions.
The parameters table allows the definition of fields:

- `training_function`: it is a Lua function which receives as parameter the trainer and the field `training_table`.
- `validation_function`: it is a Lua function which receives as parameter the trainer and the field `validation_table`.

By default, the training and validation functions are `trainable.supervised_trainer.train_dataset` and
`trainable.supervised_trainer.validate_dataset` respectively. The next example show how to develop sequential trainining and validation functions over datasets.

```Lua
training_function = function(trainer, tr_table)
  -- ANNs work over dataset.token, we need a wrapper to convert dataset.matrix into dataset.token
  local input_dataset  = dataset.token.wrapper(tr_table.input_dataset)
  local output_dataset = dataset.token.wrapper(tr_table.output_dataset)
  local bunch_size     = tr_table.bunch_size or trainer.bunch_size or 32
  local nump           = input_dataset:numPatterns()
  self.loss_function:reset()
  for i=1,input_dataset:numPatterns(),bunch_size do
    local last = math.min(i+bunch_size-1, nump)
    local bunch_indexes = {}
    -- WARNING, we use j-1 because in getPatternBunch the indexes begins in 0 (it is a C++ function)
    for j=i,last do table.insert(bunch_indexes, j-1) end
    -- two bunches of patterns
    local input_bunch  = input_dataset:getPatternBunch(bunch_indexes)
    local output_bunch = output_dataset:getPatternBunch(bunch_indexes)
    -- we use the trainer method train_step
    trainer:train_step(input_bunch, output_bunch)
    if i%100 == 0 then collectgarbage("collect") end -- It is better to collectgarbage every K patterns
  end
  collectgarbage("collect")
  return trainer.loss_function:get_accum_loss() -- it is important to return the LOSS of the epoch
end

validation_function = function(trainer, va_table)
  -- ANNs work over dataset.token, we need a wrapper to convert dataset.matrix into dataset.token
  local input_dataset  = dataset.token.wrapper(va_table.input_dataset)
  local output_dataset = dataset.token.wrapper(va_table.output_dataset)
  local bunch_size     = va_table.bunch_size or trainer.bunch_size or 32
  local nump           = input_dataset:numPatterns()
  self.loss_function:reset()
  for i=1,input_dataset:numPatterns(),bunch_size do
    local last = math.min(i+bunch_size-1, nump)
    local bunch_indexes = {}
    -- WARNING, we use j-1 because in getPatternBunch the indexes begins in 0 (it is a C++ function)
    for j=i,last do table.insert(bunch_indexes, j-1) end
    -- two bunches of patterns
    local input_bunch  = input_dataset:getPatternBunch(bunch_indexes)
    local output_bunch = output_dataset:getPatternBunch(bunch_indexes)
    -- we use the trainer method validate_step
    trainer:validate_step(input_bunch, output_bunch)
    if i%100 == 1 then collectgarbage("collect") end -- It is better to collectgarbage every K patterns
  end
  collectgarbage("collect")
  return trainer.loss_function:get_accum_loss() -- it is important to return the LOSS of the epoch
end

result = trainer:train_holdout_validation{
  ...
  training_function = training_function,
  validation_function = validation_function,
  ...
}
```

More sophisticated functions could be developed if you change `train_step` and `validate_step` by
your own functions. Please, if you want to do custom development, first read carefully
the ANNs from scratch documentation and the `packages/ann/trainable/trainable.lua` script.

One easy possibility is to use different loss function in validation, as for example compute
classification error, using method `use_dataset`:

```Lua
validation_function = function(trainer, va_table)
  local hyp_dataset = trainer:use_dataset{ input_dataset = va_table.input_dataset }
  local num_errors = 0
  for ipat,pat in hyp_dataset:patterns() do
    local _,hyp = table.max(pat)
    local _,tgt = table.max( va_table.output_dataset:getPattern(ipat) )
    if hyp ~= tgt then num_errors = num_errors + 1 end
  end
  return num_errors / va_table.input_dataset:numPatterns()
end
```

### Stopping criteria ###

For holdout-validation scheme, exists two predefined stopping criteria, which
are function builders (they return the function used as criterion):

- `trainable.stopping_criteria.make_max_epochs_wo_imp_absolute`: which
  receives a constant indicating the maximum number of epochs without improve
  validation. A tipical value is between 10 and 20, depending in the task.

- `trainable.stopping_criteria.make_max_epochs_wo_imp_relative`: which
  receives a constant indicating the maximum value for
  current_epoch/best_epoch. A tipical value for this is 2.

This two criteria could be used as this:

```Lua
result = trainer:train_holdout_validation{
  ...
  stopping_criterion = trainable.stopping_criteria.make_max_epochs_wo_imp_relative(2),
  ...
}
```

Also you can create your own stopping criterion, which is a function which
receives a table:

```Lua
result = trainer:train_holdout_validation{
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

ANNs are implemented as a composition of components which implements define the
three main operations of an ANN: forward step (compute outputs) and backprop
step (gradient computation), and update step (update the weights).
All components are child classes of `ann.components.base`.
See `april_help("ann.components.base")` for more documentation.

Connection weigths object: weights matrices and bias vectors
------------------------------------------------------------

Components which require weights has internally an `ann.connections` instance.
This object are reserved calling the build method of the components (or using
the build method of a trainer), and are identified by the weigths_name property,
so components with the same weigths_name share the same connections object.

This objects are basically pure data (with minimum logic), and are defined
by an INPUTxOUTPUT size, so:

- Bias vectors: has INPUT=1 and OUTPUT=number of neurons.

- Weight matrices: contain INPUTSxOUTPUTS weights.

Each of this objects complain the following interface:

```Lua
-- cnn is a connection object in Lua
local cnn_clone = cnn:clone() -- returns a deep copy of cnn object
cnn:load{
  w = weights_matrix (in row major),
  oldw = another_weights_matrix (in row major),
  first_pos = where is the first weight at the given matrix,
  column_size = the size of a column in the cnn object (internally, matrixes are stored in column major)
}
local w,oldw,size = cnn:weights() -- copies the weights to matrices and return them
                                  -- and the number of weights
local size = cnn:size() -- number of weights in the object
local input_size = cnn:get_input_size()
local output_size = cnn:get_output_size()
-- randomize_weights initialize the weights following uniform distribution at range [inf, sup]
cnn:randomize_weights{
  random = random(seed),
  inf = NUMBER,
  sup = NUMBER,
}
```

Connections are stored internally at column major, but externally they are
viewed as row major. Therefore, the loaded and returned weights matrices has
this format:

```
w(i1,o1)  w(i2,o1)  w(i3,o1)  ...
w(i1,o2)  w(i2,o2)  w(i3,o2)  ...
...       ...       ...
```

where `w(a,b)` is the weight which connects input `a` with output `b`. Be sure
that your matrices has this format.