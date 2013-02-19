Stacked Denoising Auto-Encoders (SDAE) are a kind of deep neural network which is pre-trained following greedy layerwise algorithm but introducing at noise input of each layerwise auto-encoder. Some function facilities are implemented to help with the training of SDAE.

Greedy layerwise pre-training of SDAE
=====================================

Greedy layerwise pre-training consists in train each pair of layers, from input to output, in a greedy way (see [Paper SDAE, 2010, Vincent Pascal et al.](http://jmlr.csail.mit.edu/papers/volume11/vincent10a/vincent10a.pdf)).
Pre-training receives as input a table with parameters of training algorithm. For example, a table like this:

```Lua
params_pretrain = {
  -- input_dataset and distribution fields must not be together 
  input_dataset         = train_input_dataset,
  distribution          = { {input_dataset = ...., prob = NUMBER}, {input_dataset=..., prob=...}, ...},
  replacement           = nil,  -- if you want random replacement sampling at each epoch
  shuffle_random        = random(1234),
  perturbation_random   = random(4567),
  weights_random        = random(7890),
  var                   = 0.00, -- variance of Gaussian noise
  salt_noise_percentage = 0.10, -- percentage of inputs which will be set to ZERO (salt noise)
  layers                = {
    { size= 256, actf="logistic"}, -- this is the input size and actf is used at reconstruction
    { size= 256, actf="logistic"},
    { size= 128, actf="logistic"},
    { size=  32, actf="logistic"},
  }, 
  bunch_size            = 64,
  learning_rate         = 0.01,
  momentum              = 0.02,
  weight_decay          = 1e-05,
  min_epochs            = 5,     -- min epochs for pre-training of each pair of layers
  max_epochs            = 200,   -- max epochs for pre-training of each pair of layers
  pretraining_percentage_stopping_criterion = 0.01, -- bound for percentage of improvement
                                                    -- to stop training
  supervised_layer      = { size = 10, actf = "softmax" }, -- pre-train supervised layer
  output_datasets       = { train_output }, -- output_datasets for supervised pre-training
}
```

Fields `supervised_layer` and `output_datasets` are optional. If they are given, the last layer will be pre-trained in a supervised manner. Anyway, rest of layers are pre-trained in a unsupervised manner.

If field `input_dataset` is supplied, then `distribution` field is forbidden and, in case of pre-train supervised layer, `output_datasets` table must contain only one element.

If field `distribution` is supplied, then `input_dataset` is forbidden and, in case of pre-train supervised layer, `output_datasets` table has the same number of items than `distribution` table. In this last case, each item `output_datasets[i]` is the corresponding supervised output dataset for each item of `distribution[i].input_dataset`.

Ths table is used passed as argument to the algorithm:

```Lua
sdae_table,deep_classifier = ann.autoencoders.greedy_layerwise_pretraining(params_pretrain)
```

This function returns one or two tables:

- `sdae_table = { bias={ ... }, weights={ ... } }`: which contains bias and weights of each unsupervised pre-trained layer.

- `deep_classifier`: only if you decide to pre-train supervised layer, this ANN object will be returned. It could be used to fine-tuning training.

### Building codifier from SDAE table ###

```Lua
codifier_net = ann.autoencoders.build_codifier_from_sdae_table(sdae_table,
							       bunch_size,
							       layers)
```

The codifier is the SDAE without the supervised layer at output. Needs the same `layers` definition as greedy pre-trainig function. Returns an ANN object which could receive a pattern as input and produces its encoding.

### Fine-tunning supervised deep ANN ###

The supervised deep ANN could be fine-tuned using cross-validation training algorithm.

### Fine-tunning of SDAE encoding ###

It is also possible to fine-tuned the encoding of the SDAE deep ANN:

```Lua
sdae = ann.autoencoders.sdae_finetunning(sdae_table,
                                         params_sdae_finetunning)
-- the codifier could be extracted from a fine-tuned SDAE
codifier_net = ann.autoencoders.build_codifier_from_sdae(sdae,
							 bunch_size,
							 layers)
```

`params_sda_finetunning` is a table similar with `params_pretraining`, but includes validation partition for fine-tuned with cross-validation. This is an example:

```Lua
params_sdae_finetunning = {
  input_dataset         = train_input,
  - A new field, with the validation input dataset
  val_input_dataset     = val_input,
  replacement           = nil,
  shuffle_random        = random(1234),
  perturbation_random   = random(4567),
  weights_random        = random(7890),
  var                   = 0.02,
  salt_noise_percentage = 0.10,
  layers                = layers,
  bunch_size            = bunch_size,
  learning_rate         = 0.01,
  momentum              = 0.02,
  weight_decay          = 1e-05,
  min_epochs            =   5,
  max_epochs            = 200,
  -- This is a new field, which is the stopping_criterion of cross-validation training algorithm
  stopping_criterion=ann.stopping_criterions.make_max_epochs_wo_imp_relative(2),
}
```

### Compute encoding ###

With a trained SDAE (without supervised layer), it is possible to compute encodings of input patterns using this function:

```Lua
encoded_dataset = ann.autoencoders.encode_dataset(codifier_net, input_dataset)
```
