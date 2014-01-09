## Introduction

Package `stats` could be loaded via the standalone binary, or in Lua with
`require("aprilann.stats)`.

This package contains utilities for statistical purposes.

## Mean and variance class: `stats.mean_var`

This class is useful to compute mean and variance over a large number of elements in an efficient way,
following (this method)[http://www.johndcook.com/standard_deviation.html] to avoid instability.
This class has the following methods:

- `obj=stats.mean_var()` it is a constructor which builds an instance.

- `obj = obj:add(number)` a method for adds a number to the set. It returns the
  caller object.

- `obj = obj:add(iterator)` a method which adds the sequence of numbers returned
by the given iterator function. It returns the caller object.

- `obj = obj:add(table)` a method which adds all the elements of the given table
(as array) to the set.  The elements could be numbers or functions. It returns
the caller object.

- `mean,variance = obj:compute()` computes and returns the accumulated mean and
variance from all the calls to `add` method.

- `number = obj:size()` returns the number of elements added.

- `obj = obj:clear()` re-initializes the object.

```Lua
> obj = stats.mean_var()
> obj:add(4)
> obj:add(10)
> print(obj:compute())
7	18
> obj:add({2,8,6,24})
> print(obj:compute())
9	62
> obj:add( pairs({ a=2, b=10 }) )
> print(obj:compute())
8.25	50.785714285714
> print(obj:size())
8
```

## `a,b = stats.confidence_interval(data [, confidence=0.95 ])`

This function receives a table with data (**the data must be sorted before**)
and returns the confidence interval for the given `confidence` value.
It returns two numbers, the left limit, and the right limit, being the
interval `[a,b]`. An example is shown at the next function documentation.

## `table = stats.bootstrap_resampling{ ... }`

This function receives a population of data, performs a random resampling of
the data and computes a given aggregation function. The procedure is repeated
several times (bootstrapping technique), and the function returns a table with
the aggregation computed for all the repetitions.

The function receives a table with this fields:

- `population_size=number` the size of the population.

- `repetitions=number` the number of repetitions of the procedure.

- `sampling=function` a function which returns a random sample from the
  population.

- `initial=function` a function which returns the initial value of the
  aggregated.
  
- `reducer=function` a function which receives (at least) two values, the
  aggregated and the value returned by the `sampling` function, and returns
  a new aggregated value.
  
- `postprocess=function` an **optional** field with a function which takes
  the aggregated computed at the end of a repetition, and post-process in the
  desired way to return the value. By default it is the identity function.

- `verbose=false` an **optional** boolean indicating if you want or not a
  verbose output. By default it is `false`.
  
The following example takes `1000` random values and performs bootstrap
resampling over them, computing the mean of the resampled population:

```Lua
local rnd = random(567)
-- the random population
local errors = iterator(range(1,1000)):
map(function()return rnd:randNorm(0.0,1.0)end):table()

-- executes the bootstrap resampling function
local resampled_data = stats.bootstrap_resampling{
  population_size = #errors,
  repetitions     = 1000,
  sampling        = function() return rnd:choose(errors) end,
  initial         = function() return stats.mean_var() end,
  reducer         = function(acc,v) return acc:add(v) end,
  postprocess     = function(acc) return acc:compute() end,
}
-- the data needs to be sorted
table.sort(resampled_data, function(a,b) return a[1] < b[1] end)
-- the 95% confidence interval is computed, being the range [a,b]
local a,b = stats.confidence_interval(resampled_data, 0.95)
```

## `stats.confusion_matrix`

## `T,P,R = stats.iterative_pca{ X=matrix, K=number, ... }`

Implementation of PCA-GS algorithm, an iterative efficient algorithm for PCA
computation. This code is translated from GSL CBLAS implementation of the paper
*[Parallel GPU Implementation of Iterative PCA Algorithms, M. Andrecut](http://arxiv.org/pdf/0811.1081.pdf)*.
The function receives a table with the following fields:

- `X=matrix`: a MxN `matrix`, M number of patterns, N pattern size.

- `K=number`: the number of components that you want to compute, K <= N.

- `max_iter=number`: the maximum number of iterations computing every
  component. It is an **optional** parameter, by default it is `max_iter=10000`.

- `epsilon=number` the convergence criterion. It is an **optional** parameter,
  by default it is `epsilon=1e-07`.

The function returns three matrices:

- The `T` scores matrix, with size MxK.

- The `P` loads matrix, with size  NxK.

- The `R` residuals matrix, with size MxN.
