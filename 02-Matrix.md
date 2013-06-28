## Introduction

A matrix is a multidimensional float container. The data could be stored following `row_major` or `col_major` orders, but from the outside there is no difference for the user. However, CUBLAS implementation of fast mathematical operations are only allowed in `col-major` order.

Matrices in `col_major` are used as input and output of ANN components. **WARNING!!!** because of the
`col_major` nature of ANNs, the your data is interpreted as transposed, which is very important
when your data matrix has more than one dimension. This issue will be discussed properly on  ANN related wiki pages.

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

**NOTICE**: All **in-place** matrix methods which modifies the data return the caller matrix,
so it is possible to chain a sequence of transformations.

## Basic `matrix` methods

#### `matrix.clone`

It allows to clone matrices (deep copy). Besides, this method allows to change major order of data (`row_major` or `col_major`):

```Lua
> a = matrix(2,3,{1,2,3, 4,5,6}) -- row major matrix
> b = a:clone()                  -- clone (or deep copy) of a
> c = a:clone("col_major")       -- clone of a in col major order
```

#### `matrix.fill`

This is an **in-place** method which sets all components to a given value.

```Lua
> a = matrix(2,3):fill(4) -- a 2x3 matrix filled with 4
> print(a)
4 4 4
4 4 4
# Matrix of size [2,3] in row_major [0x26ff9b0 data= 0x26ffa20]
```

#### `matrix.zeros`

This is equivalent to `m:fill(0)`

#### `matrix.ones`

This is equivalent to `m:fill(1)`

#### `matrix.rewrap`

This method only works if the data is contiguous in memory. The caller matrix is reinterpreted
as if it was of another number of dimensions and sizes. A different matrix instance is returned,
but the data pointer is shared.

```Lua
> a = matrix(2,3,{1,2,3, 4,5,6})
> print(a)
1 2 3
4 5 6
# Matrix of size [2,3] in row_major [0x2700850 data= 0x2700900]
> b = a:rewrap(3,2)
> print(b)
1 2
3 4
5 6
# Matrix of size [3,2] in row_major [0x2701360 data= 0x2700900]
```

#### `matrix.slice`

This methods produces a sub-matrix of the caller matrix. By default, the returned sub-matrix shares
the data pointer with the caller, but it is also possible to do a deep copy sub-matrix. The syntax is:

```
obj:slice(pos_table, size_table [, clone=false] )
```

being `pos_table` a Lua table with the position of first element (starting at 1, not 0), and `size_table` a Lua table with the size of each dimension. The last argument, `clone`, is an optional boolean (by default `false`) indicating if the resulting matrix will be a clone or not.

```Lua
> a = matrix(3,4,{1,2,3,4, 5,6,7,8, 10,11,12,13}) -- row major matrix
> print(a)
1 2 3 4
5 6 7 8
10 11 12 13
# Matrix of size [3,4] in row_major [0x2706530 data= 0x2706b00]
> b = a:slice({2,1},{2,2}) -- slice at position (2,1) with size 2x2
> print(b)
5 6
10 11
# Matrix of size [2,2] in row_major [0x2707cd0 data= 0x2706b00]
> b = a:slice({2,1},{2,2}, true) -- same slice as before but making a clone (deep copy)
> print(b)
5 6
10 11
# Matrix of size [2,2] in row_major [0x2708a20 data= 0x2708ad0]
```

#### `matrix.size`

This method returns the number of elements in the matrix.

```Lua
> a = matrix(3,4,{1,2,3,4, 5,6,7,8, 10,11,12,13})
> print(a:size())
12
```

### `matrix.get`

This method returns the value of a given matrix position.
```Lua
> a = matrix(3,4,{1,2,3,4, 5,6,7,8, 10,11,12,13})
> print(a:get(1,1))
1
> print(a:get(2,3))
7
```

### `matrix.set`

This method sets the value of a matrix position.

```Lua
> a = matrix(3,4,{1,2,3,4, 5,6,7,8, 10,11,12,13})
> print(a)
> a:set(2,3, 10000)
> print(a)
1 2 3 4
5 6 10000 8
10 11 12 13
# Matrix of size [3,4] in row_major [0x27093d0 data= 0x2709960]
```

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