April-ANN is an Artificial Neural Networks toolkit, which is part of a bigger pattern recognizer, the April toolkit (A Pattern Recognizer In Lua).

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

The object `thenet` is a Multilayer Perceptron (MLP) with 2 inputs, a hidden layer with 2 neurons with logistic activation function, and 1 output neuron with logistic activation function. Some activation functions are available: logistic, tanh, linear, softmax. The weights of `thenet` will be initialized uniformly in the range [inf, sup], using the given `random` object, using 1234 as seed for `random` object. It is also possible to indicate if you want to initialize weights using fanin of each neuron, if true, the range will be [inf/sqrt{fanin}, sup/sqrt{fanin}]. The `bunch_size` parameter indicates the bunch of patterns that will be learned at one training step (mini-batch).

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

By default, the error function is the Mean Square Error (MSE), so this command will not affect the execution of the script. Other error functions are available: `cross_entropy`, `logistic_cross_entropy`, `full_cross_entropy`, `full_logistic_cross_entropy`, which are detailed at the Wiki.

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

The variable `m_xor` is a matrix object, loaded from the given string. `ds_input` is a `dataset.matrix` object, which traverses the matrix by rows, computing a sliding window of `patternSize={1,2}`. The desired output of the ANN is another `dataset.matrix`, but in this case computing the sliding window with size (1,1) and skipping the first two columns `offset={0,2}`.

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

This code trains the ANN for 10,000 epochs, feeding the ANN with `input_dataset` and using as desired output the given `output_dataset`. Patterns will be shuffled with the given `random` object at option `shuffle`.

This simple example gives you some insight about how to use April-ANN toolkit, but it is not useful in a bit more complicated problems. Next section will explain DIGITS problem, which trains an ANN to classify handwritten digits.

DIGITS task
-----------

The task aborded at this section is classification of handwritten digits. The code is at `EXAMPLES/digits.lua' , and could be executed following this command: `april-ann digits.lua`.
This task uses as data a large PNG image with handwritten digits ordered by columns and rows. Each columns corresponds to each digit class (from 0 to 9), and each row contains 10 examples (one for each class). There are 1000 patterns (100 for each clasS). So, first the image is loaded using this code, and converted to a matrix where 0 represents white color and 1 represents black color:

```Lua
digits_image = ImageIO.read(string.get_path(arg[0]).."digits.png")
m1           = digits_image:to_grayscale():invert_colors():matrix()
```

This code uses `ImageIO.read` function to load the PNG image (you need to compile libpng package), and uses `string.get_path` function in order to find where the file is located. The image is converted to grayscale, colors are inverted to be 0=white and 1=black, and finally the corresponding matrix of this image is generated.

Second, the training input and output dataset are generated following this code:

```Lua
-- TRAINING --
train_input  = dataset.matrix(m1,
			      {
				patternSize = {16,16},
				offset      = {0,0},
				numSteps    = {80,10},
				stepSize    = {16,16},
				orderStep   = {1,0}
			      })
-- a simple matrix for the desired output
m2 = matrix(10,{1,0,0,0,0,0,0,0,0,0})
-- a circular dataset which advances with step -1
train_output = dataset.matrix(m2,
			      {
				patternSize = {10},
				offset      = {0},
				numSteps    = {800},
				stepSize    = {-1},
				circular    = {true}
			      })
```
This is a more complicated example of how to create datasets from matrices. The variable `train_input` is a `dataset.matrix` generated by a sliding-window of size 16x16 (the size of one digit), which moves in steps of 16x16 (first 16 in columns, and when arrive to the end it moves 16 in rows and returns to column 0). The number of patterns (`numSteps`) is 80 by rows and 10 by columns. The output dataset needs an special matrix which contains only one 1 and 9 zeroes, so the 1 on each pattern will correspond to its class. The `dataset.matrix` in this case slides backwards (`stepSize={-1}`), so the 1 moves forward, and is circular (window positions out of the matrix take the values of the opposite matrix positions). It has 800 patterns (80x10).

For validation datasets the script is coded similarly:

```Lua
-- VALIDATION --
val_input = dataset.matrix(m1,
			   {
			     patternSize = {16,16},
			     offset      = {1280,0},
			     numSteps    = {20,10},
			     stepSize    = {16,16},
			     orderStep   = {1,0}
			   })
val_output   = dataset.matrix(m2,
			      {
				patternSize = {10},
				offset      = {0},
				numSteps    = {200},
				stepSize    = {-1},
				circular    = {true}
			      })
```

However, in this case the `val_input` dataset needs the option parameter `offset` to not be 0, because validation patterns are the 200 last patterns (it begins at image row position 1280). The first 800 digits are used for training.

The MLP is generated following same steps as for XOR, but in this case the topology description string uses tanh for activation of hidden layer, and softmax for activation of output layer. In this case the `use_fanin` flag is set to true, and the error function is `logistic_cross_entropy`, which is a version of cross-entropy error function, but which is mathematically simplified when softmax or logistic are output activation functions (if you try other output you must use `cross_entropy` or `mse`):

```Lua
thenet = ann.mlp.all_all.generate{
  bunch_size  = 32,
  topology    = "256 inputs 128 tanh 10 softmax",
  random      = random(52324),
  use_fanin   = true,
  inf         = -1,
  sup         =  1,
}
thenet:set_option("learning_rate", 0.01)
thenet:set_option("momentum",      0.01)
thenet:set_option("weight_decay",  1e-05)
thenet:set_error_function(ann.error_functions.logistic_cross_entropy())
```

For training, it is needed to declare a table which contains the pair input/output datasets and some specific parameters (i.e. shuffle):

```Lua
training_data = {
  input_dataset  = train_input,
  output_dataset = train_output,
  shuffle        = random(25234),
}

validation_data = {
  input_dataset  = val_input,
  output_dataset = val_output,
}
```

The final snippet code train the MLP using cross-validation, following a stopping criterion which depends on the relative value between current_epoch/best_validation_epoch: when this proportion is greater than 2 the training is stopped (that is, MLP training will stop at 200 epochs if the last best validation epoch is greater than 100; MLP training will stop at 400 epochs if the last best validation epoch is greater than 200). Stopping criterion is selected using function helper `ann.stopping_criterions.make_max_epochs_wo_imp_relative`, and the MLP is trained using the function `ann.train_crossvalidation`. This last function receives a table which fields are self-explanatory, and follows a cross-validation algorithm, and after each epoch executes `update_function` for output facilities and other kind of computation that the user will need.

```Lua
clock = util.stopwatch()
clock:go()
print("# Epoch Training  Validation")
stopping_criterion = ann.stopping_criterions.make_max_epochs_wo_imp_relative(2)
result = ann.train_crossvalidation{ ann = thenet,
				    training_table     = training_data,
				    validation_table   = validation_data,
                                    min_epochs         = 4,
				    max_epochs         = 1000,
				    stopping_criterion = stopping_criterion,
				    update_function    =
				      function(t) printf("%4d %.6f %.6f (%4d %.6f)\n",
							 t.current_epoch,
							 t.train_error,
							 t.validation_error,
							 t.best_epoch,
							 t.best_val_error) end }
-- validation_function = 
--   function(thenet, t)
--     return thenet:validate_dataset(t)
--   end
clock:stop()
cpu,wall   = clock:read()
num_epochs = result.last_epoch
printf("# Wall total time: %.3f    per epoch: %.3f\n", wall, wall/num_epochs)
printf("# CPU  total time: %.3f    per epoch: %.3f\n", cpu, cpu/num_epochs)
printf("# Validation error: %f", result.best_val_error)
```

Final remarks
-------------

This introduction explains you the basic steps to write and execute scripts for pattern recognition using ANNs and the toolkit April-ANN. Please, feel free to use this scripts as initial template for yours ;)