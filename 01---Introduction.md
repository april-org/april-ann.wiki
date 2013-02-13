April-ANN is an Artificial Neural Networks toolkit, which is part of bigger pattern recognition, the April toolkit (A Pattern Recognizer In Lua).

Simple Lua scripts could be implemented to run ANNs experiments. We will begin with the classic XOR problem.

XOR problem
-----------

The code described here is at the repo path `EXAMPLES/xor.lua`. First, we need to create an ANN
object which will be trained:

```Lua
thenet = ann.mlp.all_all.generate{
  topology   =  "2 inputs 2 logistic 1 logistic",
  random     =  random(1234),
  use_fanin  =  false,
  inf        = -0.1,
  sup        =  0.1,
  bunch_size =  1 }
```

The object `thenet` is a Multilayer Perceptron (MLP) with 2 inputs, a hidden layer with 2 neurons with logistic activation function, and 1 outpu neuron with logistic activation function. Some activation functions are available: logistic, tanh, linear, softmax. The weights of `thenet` will be initialized uniformly in the range \\([inf, sup]\\), using the given `random` object, using 1234 as seed for `random` object. It is also possible to indicate if you want to initialitze weights using fanin of each neuron, if true, the range will be $[\frac{inf}{\sqrt{fanin}}, \frac{sup}{\sqrt{fanin}]$. The `bunch_size` parameter indicates the bunch of patterns that will be learned at one training step (mini-batch).

Second, we need to configure some hyperparmeters of the ANN:

```Lua
thenet:set_option("learning_rate", 1.0)
thenet:set_option("momentum",      0.5)
thenet:set_option("weight_decay",  1e-05)
```

Also it is possible to modify the error function used at gradient computation:

```Lua
thenet:set_error_function(ann.error_functions.mse())
```

By default, the error function is the Mean Square Error (MSE), so this command will not affect the execution of the script. Other error functions are available: `cross_entropy`, `logistic_cross_entropy`, `full_cross_entropy`, `full_logistic_cross_entropy`, which are deatiled at the Wiki.

Data to train the ANN is needed, so it is possible to build XOR problem on a `matrix` and use it as training `datasets`:

```Lua
m_xor = matrix.fromString[[
    4 3
    ascii
    0 0 0
    0 1 1
    1 0 1
    1 1 0
]]
ds_input  = dataset.matrix(m_xor, {patternSize={1,2}})
ds_output = dataset.matrix(m_xor, {offset={0,2}, patternSize={1,1}})
```

The variable `m_xor` is a matrix object, loaded from the given string. `ds_input` is a `dataset.matrix` object, which traverses the matrix by rows, computing a sliding window of `patternSize={1,2}`. The desired output of the ANN is another `dataset.matrix`, but in this case computing the sliding window with size $(1,1)$ and skipping the first two columns `offset={0,2}`.

Finally, we need to train the ANN:

```Lua
rnd = random(523)
for i=1,10000 do
  local error = thenet:train_dataset{ input_dataset  = ds_input,
				      output_dataset = ds_output,
				      shuffle        = rnd }
  print(i, error)
end
```

This code trains the ANN for 10,000 epochs, feding the ANN with `input_dataset` and using as desired output the given `output_dataset`. Patterns will be shuffled with the given `random` object at option `shuffle`.

This simple example gives you some insight about how to use April-ANN toolkit, but it is not useful in a bit more complicated problems. Next section will explain DIGITS problem, which trains an ANN to classify handwritten digits.