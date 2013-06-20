
1. [Is it possible to use a larger bunch_size at validation step?](99-FAQ#is-it-possible-to-use-a-larger-bunch_size-at-validation-step)

##### Is it possible to use a larger `bunch_size` at validation step?

Yes, it is. A field `bunch_size` could be defined at the table received by
`train_dataset` and `validate_dataset` methods of `trainable.supervised_trainer`
objects:

```Lua
trainer:train_dataset{
  input_dataset  = in_ds,
  output_dataset = out_ds,
  shuffle        = random_object,
  bunch_size     = 32, -- TRAINING BUNCH SIZE
}
trainer:validate_dataset{
  input_dataset  = in_ds,
  output_dataset = out_ds,
  bunch_size     = 1024, -- VALIDATION BUNCH SIZE
}
```
