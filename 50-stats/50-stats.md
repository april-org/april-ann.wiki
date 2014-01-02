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

- `obj:clear()` re-initializes the object.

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
