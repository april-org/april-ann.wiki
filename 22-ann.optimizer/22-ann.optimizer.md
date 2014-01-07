## Introduction

Related with the module `require("aprilann.ann.optimizer")`.

The optimizer is an object which implements the learning algorithm. Every class
in `ann.optimizer` is an optimizer. Several learning hyperparameters are available,
depending in the selected optimizer. This learning hyperparameters are known as
*options*, and could be set **globally** (to all the connection weight layers of
the ANN), or **layerwise** (to a concrete connection weights object, identified
by its name). Optimizers implement the following API.

### Interface of `ann.optimizer` classes

#### `other = opt:clone()`

Returns a deep copy of the caller object.

#### `value = opt:get_option(option)`

Return the *global* value of a given learning `option` name.

#### `opt:set_option(option, value)`

Sets the *global* value of a given learning `option` name.
  
#### `opt:set_layerwise_option(layer, option, value)`

Sets a *layerwise* `option` for the given `layer` name.
  
#### `value = opt:get_layerwise_option(layer, option)`

Returns the *layerwise* `option` of the given `layer` name.
  
#### `value = opt:get_option_of(layer, option)`

Returns the option which is applicable to the given `layer` name. If a
*layerwise* option was previously defined, the method returns its
value. Otherwise, the value of the *global* option will be returned.

#### `loss,gradients = opt:execute(eval,cnn)`

This is the core function of optimizer objects. It receives two parameters, and
return the same values as returned by `eval` function. The parameters are:
  
- `eval` is a Lua function which returns at least the first two
  parameters of the list below. This function could return more values, all of
  them will be returned by the call to execute:
          
    1. The loss of a bunch of data (a mini-batch).
  
    2. A gradients matrix dictionary (as returned by ANN components method
    `compute_gradients()`). It could be a `matrix`, a table of names=>`matrix`,
    or a `matrix.dict` instance.

- `cnn` a dictionary of matrices with the connection weight objects, as the
  dictionary returned by ANN components method `copy_weights()`. It could be a
  `matrix`, a table of names=>`matrix`, or a `matrix.dict` instance.
  
## Coupling ANNs with optimizer

### Using a `trainer` object

The `trainable.supervised_trainer` class is the default coupling
between the optimizer, the ANN component and the loss function. The optimizer
could be set at the constructor:

```Lua
> trainer = trainable.supervised_trainer(ann_component, ann.loss.mse(),
                                       bunch_size, ann.optimizer.sgd())
```

The hyperparemters of `optimizer` objects can be modified by the `trainer`
object:

- `trainer:set_option(option,value)`: sets a global learning option value.

- `value=trainer:get_option(option)`: gets a global learning option value.

- `trainer:set_layerwise_option(layer_match,option,value)`: sets a
  layerwise learning option value of all the connection weight objects whose
  name *matches* the given `layer_match` Lua pattern string.
  
- `value=trainer:get_option_of(layer,option)`: gets the option value
  applicable to the given layer.

```Lua
trainer = trainable.supervised_trainer(ann_component, ann.loss.mse(),
                                       bunch_size, ann.optimizer.sgd())
trainer:build()
trainer:set_option("learning_rate", number)
trainer:set_option("momentum", number)
trainer:set_option("weight_decay", number)
trainer:set_option("max_norm_penalty", number)
trainer:set_option("L1_norm", number)
-- regularization is recommended to not be applied at bias connections
trainer:set_layerwise_option("b.*", "weight_decay", 0.0)
trainer:set_layerwise_option("b.*", "L1_norm", 0.0)
trainer:set_layerwise_option("b.*", "max_norm_penalty", 0.0)
```

### From the *scratch*

First, you need to construct the ANN component, the loss function and
the optimizer instance:

```Lua
local thenet = ann.mlp.all_all.generate("256 inputs 128 tanh 10 log_softmax")
local thenet,cnns = thenet:build()
local loss = ann.loss.multi_class_cross_entropy()
local opt  = ann.optimizer.sgd()
```

The `opt` object requires configuration of its hyper-parameters:

```Lua
opt:set_option("learning_rate", 0.01)
opt:set_option("momentum",      0.01)
opt:set_option("weight_decay",  1e-04)
for _,b in ipairs{ "b1", "b2" } do
  opt:set_layerwise_option(b, "weight_decay", 0)
end
```

The initialization of the weights is required:

```Lua
local rnd = random(1234)
for _,w in pairs(cnns) do w:uniformf(-0.1,0.1,rnd) end
```

The data loading procedure, which could be implemented using `dataset`,
will decalare four basic datasets, the input/output for training and
validation. The function `load_input_output(...)` is an abstraction
here, you will need to implement the procedure of loading your required
datasets:

```Lua
local train_input_ds,train_output_ds = load_input_output(training)
local val_input_ds,val_output_ds     = load_input_output(validation)
```

The training and validation functions are needed. This two functions can
use the helper `trainable.dataset_pair_iterator(...)`, which traverses
a pair of `dataset` instances, and returns an iterator which produces
input/output `tokens`.

```Lua
local weight_grads = matrix.dict() -- upvalue of train function
local train = function(thenet,data,loss,opt)
  loss:reset()
  for input,target in trainable.dataset_pair_iterator(data) do
    local tr_loss,_,tr_matrix =
      opt:execute(function(it)
                    thenet:reset(it)
                    local out = thenet:forward(input)
                    local tr_loss,tr_matrix = loss:compute_loss(out,target)
                    if not tr_loss then return nil end -- sanity check
                    thenet:backprop(loss:gradient(out,target))
                    for _,w in pairs(weight_grads) do w:zeros() end
                    weight_grads = thenet:compute_gradients(weight_grads)
                    return tr_loss,weight_grads,tr_matrix
                  end,
                  cnns)
    loss:accum_loss(tr_loss,tr_matrix)
  end
  local tr,_=loss:get_accum_loss()
  return tr
end
--
local validate = function(thenet,data,loss)
  loss:reset()
  for input,target in trainable.dataset_pair_iterator(data) do
    thenet:reset()
    local out = thenet:forward(input)
    loss:accum_loss(loss:compute_loss(out,target))
  end
  local va,_=loss:get_accum_loss()
  return va
end
```

Finally, the main training loop, could be implemented using the
`trainable.train_holdout_validation` class:

```Lua
local stopping_criterion =
    trainable.stopping_criteria.make_max_epochs_wo_imp_relative(2)
train_func = trainable.train_holdout_validation{
  min_epochs = 100,
  max_epochs = 1000,
  stopping_criterion = stopping_criterion
}
while train_func:execute(function()
                           local tr_loss = train(thenet,training_data,loss,opt)
                           local va_loss = validate(thenet,validation_data,loss)
                           return thenet,tr_loss,va_loss
                         end) do
  print(train_func:get_state_string())
end
```

The best ANN can be retrieved from `train_func` by doing:

```Lua
local best_net = train_func:get_state_table().best
```

All this code could be modified in order to research new machine
learning methods. For example, a new regularization technique could
be implemented inside the `opt:execute` call, modifying the weight
gradients before given it to the optimizer.

## Stochastic Gradient Descent

The `ann.optimizer.sgd` class trains the neural network following the
*Stochastic Grandient Descent* algorithm. It incorporates regularization and
momentum hyperparameters.

```Lua
> opt = ann.optimizer.sgd()
> loss,gradients = opt:execute(function()
                                 -- HERE YOUR CODE
                                 return loss,gradients
                               end,
                               -- The connections
                               cnns)
```

Its options are (default values are indicated with `=` symbol):

- `learning_rate`: the learning rate controls the portion of the gradient used
  to update the weights.

- `momentum=0`: is a inertial hyperparameter which applies a portion of the
  weight update in the previous iteration.
  
- `weight_decay=0`: a L2 regularization term.

- `L1_norm=0`: a L1 regularization term, a naive implementation with ZERO
  truncation to avoid ZERO cross.

- `max_norm_penalty=0`: a constrain penalty based on the two-norm of the
  weights.

The algorithm uses the following learning rule:

`w = lr'*grad(L)/grad(w') + momentum*(w' - w'') + (1 - weight_decay)*w' + L1_norm*sign(w')`

where `w`, `w'` and `w''` are the weight values at next, current, and previous
iterations; `lr'` is the `learning_rate`, and `grad(L)/grad(w')` is the gradient
of the loss function at the given weight.  After this learning rule, the
constraint `max_norm_penalty` is applied, forcing the 2-norm of the input
weights of every neuron to be less than the given parameter.

```Lua
> opt = ann.optimizer.sgd() -- an instance
```

## Resilient backpropagation (RProp)

The `ann.optimizer.rprop` class trains the neural network following the [*RProp*](https://en.wikipedia.org/wiki/Rprop)
algorithm. It incorporates an option to set the number of iterations done with
every mini-batch of patterns. This optimizer has a step size hyperparameter for
each weight parameter in the model. All options are global, layer-wise options
doesn't make sense here.

```Lua
> opt = ann.optimizer.rprop()
> loss,gradients = opt:execute(function()
                                 -- HERE YOUR CODE
                                 return loss,gradients
                               end,
                               -- The connections
                               cnns)
```

Its options are (default values are indicated with `=` symbol):

- `initial_step=0.1`: the initial step size of every weight.

- `eta_plus=1.2`: value which controls how much proportion is the step increased
  when the gradient sign is the same between two iterations.
  
- `eta_minus=0.5`: value which controls how much proportion is the step
  decreased when the gradient sign changes between two iterations.
  
- `max_step=50`: the maximum value for the weight step hyperparameter.

- `min_step=1e-05`: the minimum value for the weight step hyperparameter.

- `niter=1`: the number of iterations done with one mini-batch of patterns.

The algorithm modifies the `step(i)` parameter of a weight at iteration `i`:

```
          | step(i-1) * eta_minus, iff sign(grad(w')/grad(L)) <> sign(grad(w'')/grad(L))
step(i) = | step(i-1) * eta_plus,  iff sign(grad(w')/grad(L)) == sign(grad(w'')/grad(L))
```

It updates the weight following this equation:

```
w = w' - sign(grad(w')/grad(L)) * step(i)
```

In the above equations, `w`, `w'` and `w''` are the weight values at next,
current, and previous iterations and `sign(grad(.)/grad(L))` is the sign of the
gradient of the loss function at the given weight. Note that the `step` is
saturated with the values `max_step` and `min_step`.

```Lua
> opt = ann.optimizer.rprop() -- an instance
```

## Conjugate Gradient (CG)

The `ann.optimizer.cg` class trains the neural network following the [*CG*](https://en.wikipedia.org/wiki/Conjugate_gradient)
algorithm. It is a second order Hessian Free optimizer. Its convergence is
usually faster than SGD algorithm.

```Lua
> opt = ann.optimizer.cg()
> loss,gradients = opt:execute(function()
                                 -- HERE YOUR CODE
                                 return loss,gradients
                               end,
                               -- The connections
                               cnns)
```

Its options are (default values are indicated with `=` symbol):

- `rho=0.01`: Constant for Wolf-Powell conditions (*global option*).
- `sig=0.5`: Constant for Wolf-Powell conditions (*global option*).
- `int=0.1`: Reevaluation limit (*global option*).
- `ext=3`: Maximum number of extrapolations (*global option*).
- `max_iter`: Maximum number of iterations (*global option*).
- `max_eval=1.25*max_iter`: Maximum number of evaluations (*global option*).
- `ratio=100`: Maximum slope ratio (*global option*).
- `weight_decay`: Weights L2 regularization (*global and layer-wise option*).
- `L1_norm`: Weight L1 regularization (*global and layer-wise option*).
- `max_norm_penalty`: Weight max norm upper bound (*global and layer-wise
  option*).

This implementation is rewrite of Torch 7
[optim package](https://github.com/torch/optim/blob/master/cg.lua), which is a
rewrite of `minimize.m` written by Carl E. Rasmussen.

```Lua
> opt = ann.optimizer.cg() -- an instance
```

## Quickprop

The `ann.optimizer.quickprop` class trains the neural network following the
[*Quickprop*](https://en.wikipedia.org/wiki/Quickprop) algorithm.
It is a second order optimizer which uses
a quadratic approximation to speed-up the learning convergence. It is usually faster than
SGD, but can suffer of chaotic oscillations.

```Lua
> opt = ann.optimizer.quickprop()
> loss,gradients = opt:execute(function()
                                 -- HERE YOUR CODE
                                 return loss,gradients
                               end,
                               -- The connections
                               cnns)
```

Its options are (default values are indicated with `=` symbol):

- `learning_rate`: It is mandatory to be given.
- `mu=1.75`: Maximum growth factor.
- `epsilon=1e-04`: Bootstrap factor.
- `max_step=1000`: Maximum step value.
- `weight_decay`: Weights L2 regularization.
- `L1_norm`: Weight L1 regularization.
- `max_norm_penalty`: Weight max norm upper bound.

```Lua
> opt = ann.optimizer.quickprop() -- an instance
```