Related with the module `require("aprilann.trainable")`

## Code snippets for hand manipulation of ANN components

```Lua
function my_train_function(ann_component,
                           input_dataset_matrix, output_dataset_matrix,
                           rnd, bunch_size,
                           loss)
  local input_dataset_token  = dataset.token.wrapper(input_dataset_matrix)
  local output_dataset_token = dataset.token.wrapper(output_dataset_matrix)
  -- generates a shuffled array of pattern indexes
  local indexes = rnd:shuffle(input_dataset_token:numPatterns())
  -- set loss to zero
  loss:reset()
  for i=1,#indexes,bunch_size do
    -- the current bunch slice
    local bunch = table.slice(indexes,
                              i, math.min(i+bunch_size-1,
                                          input_dataset_token:numPatterns())
    -- get pattern bunch from input and output datasets
    local input_bunch  = input_dataset_token:getPatternBunch(bunch)
    local target_bunch = output_dataset_token:getPatternBunch(bunch)
    -- release component tokens
    ann_component:reset()
    -- forward and backprop at the same instruction line
    ann_component:backprop( loss:gradient( ann_component:forward(input_bunch),
                                           target_bunch ) )
    ann_component:update()
    -- add loss to the loss function accumulator
    loss:loss(output, target_bunch)
  end
  -- the function returns the accumulated loss of all trained patterns
  return loss:get_accum_loss()
end
```
