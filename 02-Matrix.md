## Introduction

A matrix is a multidimensional float container. The data could be stored following `row-major` or `col-major` orders, but from the outside there is no difference for the user. However, CUBLAS implementation of fast mathematical operations are only allowed in `col-major` order.

From Lua, a matrix is declared using one of the two available constructors:

```Lua
> m1 = matrix(3,3) -- this is a 3x3 matrix of floats
> -- It is also possible to receive a table with data (in row-major order)
> m2 = matrix(3,3, {1, 2, 3, 4, 5, 6, 7, 8, 9})
> -- and this is the col-major constructor
> m3 = matrix.col_major(3,3, {1, 2, 3, 4, 5, 6, 7, 8, 9})
> print(m2)
1 2 3
4 5 6
7 8 9
# Matrix of size [3,3] in row_major [0x23d5b20 data= 0x23d5e90]
> print(m3)
1 2 3
4 5 6
7 8 9
# Matrix of size [3,3] in col_major [0x23d62c0 data= 0x23d6630]
```

Observe that `print` function shows the same for `m2` and `m3`, but internally the data is in different
order. The pretty print of a matrix shows the data and a commented line with the size of the matrix
and two memory pointers values, the first is the pointer to the C++ object related with the given matrix,
and the second is a pointer to the C++ data object where values are stored.

The matrix and its data is separated to allow the declaration of sub-matrices:

```
> m4 = m2:slice({2,1},{1,3})
> print(m4)
4 5 6
# Matrix of size [1,3] in row_major [0x2218a90 data= 0x23d5e90]
```

In this case, the matrix `m4` is a slice which begins at position `{2,1}` of matrix `m2`, and has
sizes `{1,3}` in each dimension. Note that the matrix pointer is different, but the data pointer is the
same as for `m2` (any change to `m4` will be reflected at `m2`.)

Besides, it is possible to do a sub-matrix cloning the data (deep copy) if you add to `slice` method
a new boolean argument with `true` value:

```
> m5 = m2:slice({2,1},{1,3}, true)
> print(m5)
4 5 6
# Matrix of size [1,3] in row_major [0x220c6f0 data= 0x2250d60]
```

## Basic `matrix` methods

-clonning-

clone

fill

zeros

ones

rewrap

slice

size

get

set

diag

clamp

adjust_range

dim

stride

raw_get

raw_set

toString

fromString

toFilename

fromFilename

matrix.loadfile

matrix.savefile

toTable

## Fast mathematical operations

operators +, -, *, /

methods: mul, add, sub

## BLAS interface

axpy

gemv

gemm

ger

norm2

dot

scal

copy

## Component-wise operations

tanh

log

log1p

exp

pow

sqrt

min

max

cmul

sum
