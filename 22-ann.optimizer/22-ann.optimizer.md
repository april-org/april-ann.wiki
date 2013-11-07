Related with the module `require("aprilann.ann.optimizer")`.

The optimizer is an object which implements the learning algorithm. Every class
in `ann.optimizer` is an optimizer. Several learning hyperparameters are available,
depending in the selected optimizer. This learning hyperparameters are known as
*options*, and could be set **globally** (to all the connection weight layers of
the ANN), or **layerwise** (to a concrete connection weights object, identified
by its name). Optimizers implement the following API:

- `other = optimizer:clone()`: returns a deep copy of the caller object.

- `value = optimizer:get_option(name)`: return the *global* value of a given
  learning option name.

- `optimizer:set_option(name, value)`: sets the *global* value of a given
  learning option name.
  
- `optimizer:set_layerwise_option(layer_name, option_name, value)`: sets a
  *layerwise* option.
  
- `value = optimizer:get_layerwise_option(layer_name, option_name)`: returns the
  *layerwise* option of the given.
  
- `value = optimizer:get_option_of(layer_name, option_name)`: returns the option
  which is applicable to the given `layer_name`. If a *layerwise* option was
  previously defined, the method returns its value. Otherwise, the value of the
  *global* option will be returned.

## Trainer set and get of hyperparameters###

The hyperparemters of `optimizer` objects can be modified by the `trainer`
object:

- `trainer:set_option(name,value)`: sets a global learning option value.

- `value=trainer:get_option(name)`: gets a global learning option value.

- `trainer:set_layerwise_option(layer_name_match,option_name,value)`: sets a
  layerwise learning option value of all the connection weight objects whose
  name *matches* the given `layer_name_match` Lua pattern string.
  
- `value=trainer:get_option_of(layer_name,option_name)`: gets the option value
  applicable to the given layer.

Additionally, some ANN components has some internal parameters which are
configurable via `trainer` objects:

- `trainer:set_component_option(component_name_match,option_name,value)`: sets
  the option of a given `component_name_match` Lua pattern string.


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

-- for dropout (see dropout http://www.cs.toronto.edu/~nitish/msc_thesis.pdf)

-- dropout is a very especial option, it modifies training, but also modifies
-- validation (or test) phase. Also it must be applied carefully to not apply
-- dropout at the output of your model. Dropout is applied to
-- activation_function_components. A function like this will help to not apply
-- it to the output activation function:
trainer:set_component_option("actf.*", "dropout_seed",  number)
trainer:set_component_option("actf.*", "dropout_factor", 0.5)
trainer:set_component_option(last_actf_name, "dropout_factor", 0.0)
```

## Available optimizers

### Stochastic Gradient Descent

The `ann.optimizer.sgd` class trains the neural network following the
*Stochastic Grandient Descent* algorithm. It incorporates regularization and
momentum hyperparameters. Its options are (default values are indicated with `=`
symbol):

- `learning_rate`: the learning rate controls the portion of the gradient used
  to update the weights. This value is smoothed depending in the `bunch_size`
  and in the number `K` of times that a weight connections object is shared
  between different components. The smoothing value:
  `learning_rate/sqrt(bunch_size+K)`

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
iterations; `lr'` is the `learning_rate` smoothed as explained above, and
`grad(L)/grad(w')` is the gradient of the loss function at the given weight.
After this learning rule, the constraint `max_norm_penalty` is applied, forcing
the 2-norm of the input weights of every neuron to be less than the given
parameter.

```Lua
> opt = ann.optimizer.sgd() -- an instance
```

### Resilient backpropagation (RProp)

The `ann.optimizer.rprop` class trains the neural network following the *RProp*
algorithm. It incorporates an option to set the number of iterations done with
every mini-batch of patterns. This optimizer has a step size hyperparameter for
each weight parameter in the model. All options are global, layer-wise options
doesn't make sense here. Its options are (default values are indicated with `=`
symbol):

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

### Conjugate Gradient (CG)

The `ann.optimizer.cg` class trains the neural network following the *CG*
algorithm. It is a second order Hessian Free optimizer. Its convergence is
usually faster than SGD algorithm. Its options are (default values are indicated
with `=` symbol):

- `rho=0.01`: Constant for Wolf-Powell conditions (*global option*).
- `sig=0.5`: Constant for Wolf-Powell conditions (*global option*).
- `int=0.1`: Reevaluation limit (*global option*).
- `ext=3`: Maximum number of extrapolations (*global option*).
- `max_iter`: Maximum number of iterations (*global option*).
- `max_eval=1.25*max_iter`: Maximum number of evaluations (*global option*).
- `ratio=100`: Maximum slope ratio (*global option*).
- `momentum`: Momentum, inertial factor (*global and layer-wise option*).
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
