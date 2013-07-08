## Introduction

A matrix is a multidimensional float container. The data could be stored
following `row_major` or `col_major` orders, but from the outside there is no
difference for the user. However, CUBLAS implementation of fast mathematical
operations are only allowed in `col_major` order.

Matrices in `col_major` are used as input and output of ANN
components. **WARNING!!!** because of the `col_major` nature of ANNs, the data
is interpreted as transposed, which is very important when your data matrix has
more than one dimension. This issue will be discussed properly on ANN related
wiki pages.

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

Observe that `print` function shows the same for `m2` and `m3`, but internally
the data is in different order. The pretty print of a matrix shows the data and
a commented line with the size of the matrix and two memory pointers values, the
first is the pointer to the C++ object related with the given matrix, and the
second is a pointer to the C++ data object where values are stored.

The matrix and its data is separated to allow the declaration of sub-matrices:

```
> m4 = m2:slice({2,1},{1,3})
> print(m4)
4 5 6
# Matrix of size [1,3] in row_major [0x2218a90 data= 0x23d5e90]
```

In this case, the matrix `m4` is a slice which begins at position `{2,1}` of
matrix `m2`, and has sizes `{1,3}` in each dimension. Note that the matrix
pointer is different, but the data pointer is the same as for `m2` (any change
to `m4` will be reflected at `m2`.)

Besides, it is possible to do a sub-matrix cloning the data (deep copy) if you
add to `slice` method a new boolean argument with `true` value:

```
> m5 = m2:slice({2,1},{1,3}, true)
> print(m5)
4 5 6
# Matrix of size [1,3] in row_major [0x220c6f0 data= 0x2250d60]
```

**NOTICE**: All **in-place** matrix methods which modifies the data return the
caller matrix, so it is possible to chain a sequence of transformations.

## Basic `matrix` methods

#### `matrix.dim`

It returns the size of matrix dimensions. Without arguments, it returns a Lua
table with the sizes. If an argument is given, it returns the size of the given
dimension (starting at 1).

```Lua
> a = matrix(4,3,2)
> print(a:dim())
table: 0x23a4780
> print(table.concat(a:dim(), " "))
4 3 2
> print(a:dim(1), a:dim(2), a:dim(3))
4	3	2
```

#### `matrix.get`

This method returns the value of a given matrix position.
```Lua
> a = matrix(3,4,{1,2,3,4, 5,6,7,8, 10,11,12,13})
> print(a:get(1,1))
1
> print(a:get(2,3))
7
```

#### `matrix.set`

This method sets the value of a matrix position, and returns the caller matrix,
allowing a sequence of sets.

```Lua
> a = matrix(3,4,{1,2,3,4, 5,6,7,8, 10,11,12,13})
> print(a)
> a:set(2,3, 10000)
> a:set(2,4, 500):set(4,1, 200)
> print(a)
1 2 3 4
5 6 10000 500
200 11 12 13
# Matrix of size [3,4] in row_major [0x27093d0 data= 0x2709960]
```

#### `matrix.clone`

It allows to clone matrices (deep copy). Besides, this method allows to change
major order of data (`row_major` or `col_major`):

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

This method only works if the data is contiguous in memory. The caller matrix is
reinterpreted as if it was of another number of dimensions and sizes. A
different matrix instance is returned, but the data pointer is shared.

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

This methods produces a sub-matrix of the caller matrix. By default, the
returned sub-matrix shares the data pointer with the caller, but it is also
possible to do a deep copy sub-matrix. The syntax is:

```
obj:slice(pos_table, size_table [, clone=false] )
```

being `pos_table` a Lua table with the position of first element (starting at 1,
not 0), and `size_table` a Lua table with the size of each dimension. The last
argument, `clone`, is an optional boolean (by default `false`) indicating if the
resulting matrix will be a clone or not.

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

#### `matrix.diag`

This method sets the matrix diagonal components to a given value, modifiying
**in-place** the callse matrix.  For any number of dimensions, the diagonal are
whose components which positions are equals at all dimensions.

```Lua
> a = matrix(3,3,3):ones():diag(5)
> print(a)

# pos [1,1,1]
5 1 1
1 1 1
1 1 1

# pos [2,1,1]
1 1 1
1 5 1
1 1 1

# pos [3,1,1]
1 1 1
1 1 1
1 1 5
# Matrix of size [3,3,3] in row_major [0x1718f10 data= 0x1718d50]
```

#### `matrix.clamp`

This method clamps the matrix components to a given range [min,max], modifying
the matrix **in-place**.  The caller matrix instance is returned.

```Lua
> a = matrix(3,3,{1,2,3,4,5,6,7,8,9})
> print(a)
1 2 3
4 5 6
7 8 9
# Matrix of size [3,3] in row_major [0xe56a30 data= 0xe56f40]
> a:clamp(3,6)
> print(a)
3 3 3
4 5 6
6 6 6
# Matrix of size [3,3] in row_major [0xe56a30 data= 0xe56f40]
```

#### `matrix.adjust_range`

This method modifies **in-place** the matrix components, interpolating the
values to be in the given range [min,max]. The caller matrix is returned.

```Lua
> a = matrix(3,3,{1,2,3,4,5,6,7,8,9})
> a:adjust_range(3,6)
> print(a)
3 3.375 3.75
4.125 4.5 4.875
5.25 5.625 6
# Matrix of size [3,3] in row_major [0x25cca30 data= 0x25ccf40]
> print(a:adjust_range(0,1))
0 0.125 0.25
0.375 0.5 0.625
0.75 0.875 1
# Matrix of size [3,3] in row_major [0x25cca30 data= 0x25ccf40]
> print(a:adjust_range(1,9))
1 2 3
4 5 6
7 8 9
# Matrix of size [3,3] in row_major [0x25cca30 data= 0x25ccf40]
```

## Matrix serialization

#### `matrix.toString`

This method returns a Lua string which represents the caller matrix. It receives
an optional argument indicating if the matrix data will be stored in `ascii` or
`binary` format (by default `ascii`).

```Lua
> a = matrix(3,5):ones()
> print(a)
1 1 1 1 1
1 1 1 1 1
1 1 1 1 1
# Matrix of size [3,5] in row_major [0xd80a10 data= 0xd815d0]
> print(a:toString())
3 5
ascii row_major
1 1 1 1 1 1 1 1 1
1 1 1 1 1 1 

> print(a:toString("ascii"))
3 5
ascii row_major
1 1 1 1 1 1 1 1 1
1 1 1 1 1 1 

> print(a:toString("binary"))
3 5
binary row_major
8Ffe98Ffe98Ffe98Ffe98Ffe98Ffe98Ffe98Ffe98Ffe98Ffe98Ffe98Ffe98Ffe98Ffe98Ffe9
```

#### `matrix.fromString`

This method loads a matrix from a Lua string generated by method `matrix.toString`.

```Lua
> a = matrix.fromString[[3 5
>> ascii row_major
>> 1 1 1 1 1 1 1 1 1
>> 1 1 1 1 1 1 
>> ]]
> print(a)
1 1 1 1 1
1 1 1 1 1
1 1 1 1 1
# Matrix of size [3,5] in row_major [0xd983b0 data= 0xdfe5c0]
```

#### `matrix.toFilename`

This method stores a matrix in a given filename. It also receives an optional
argument with `ascii` or `binary` (by default `ascii`).

```Lua
> a = matrix(3,3)
> a:toFilename("a.mat", "binary")
```

#### `matrix.fromFilename`

This method loads a matrix from a given filename, expecting the format used by
`matrix.toFilename` method.

```Lua
> a = matrix.fromFilename("a.mat")
```

#### `matrix.savefile`

This method allows to loads the matrix from a filename (similar to
`matrix.toFilename`), but it supports ".gz" extensions for compressed files (if
gzio package is compiled). **NOTE!** this method is not useful to load *HUGE*
matrices, because it first loads the matrix into a Lua string.

```Lua
> matrix.savefile(a, "a.mat.gz", "binary")
```

#### `matrix.loadfile`

This method allows to store the matrix in a filename (similar to `matrix.fromFilename`), but
it supports ".gz" extensions for compressed files (if gzio package is compiled). **NOTE!** this
method is not useful to load *HUGE* matrices, because it first converts the matrix to a Lua string.

```Lua
> a = matrix.loadfile("a.mat.gz")
```

#### `matrix.toTable`

This method returns a plain Lua table (one-dimensional table) which contains the matrix
data in `row_order`, as expected by `matrix` constructors.

```Lua
> a = matrix(3,2,{1,2,3,4,5,6})
> print(a)
1 2
3 4
5 6
# Matrix of size [3,2] in row_major [0x9ddce0 data= 0x9ddd30]
> t = a:toTable()
> print(table.concat(t, " "))
1 2 3 4 5 6
```

## Low-level matrix access

These methods allows raw accessing of matrix components.

#### `matrix.size`

This method returns the number of elements in the matrix.

```Lua
> a = matrix(3,4,{1,2,3,4, 5,6,7,8, 10,11,12,13})
> print(a:size())
12
```

#### `matrix.stride`

This method is similar to `matrix.dim`, but returning the stride of the
dimension (the offset between elements at each dimension)

```Lua
> a = matrix(4,3,2)
> print(a:stride())
table: 0x23a5fe0
> print(table.concat(a:stride(), " "))
6 2 1
> print(a:stride(1), a:stride(2), a:stride(3))
6	2	1
> a = matrix.col_major(4,3,2)
> print(a:stride(1), a:stride(2), a:stride(3))
1	4	12
```

#### `matrix.offset`

It returns the offset from data first position. Only sub-matrices has an offset!=0.

```Lua
> a = matrix(2,3)
> print(a:offset())
0
> b = a:slice({2,1},{1,1})
> print(b:offset())
3
```

#### `matrix.raw_get`

It receives a raw position at the underlying data pointer, and returns its
value.  It is useful to combine `stride` and `offset` methods in order to
compute the raw position.

```Lua
> a = matrix(3,2, {1,2,3,4,5,6})
> print(a)
1 2
3 4
5 6
# Matrix of size [3,2] in row_major [0x144fce0 data= 0x144fd90]
> print(a:raw_get(a:offset() + a:stride(1)*1 + a:stride(2)*0), a:get(2,1))
3	3
```

**NOTE!** that the strides are multiplied by matrix position minus 1.

#### `matrix.raw_set`

It receives a raw position at the underlying data pointer and a number. The
given position is set to given number value.  It is useful to combine `stride`
and `offset` methods in order to compute the raw position.

```Lua
> a = matrix(3,2, {1,2,3,4,5,6})
> print(a)
1 2
3 4
5 6
# Matrix of size [3,2] in row_major [0x144fce0 data= 0x144fd90]
> a:raw_set(a:offset() + a:stride(1)*1 + a:stride(2)*0, 10) -- equivalent to a:set(2,1, 10)
> print(a)
1 2
10 4
5 6
# Matrix of size [3,2] in row_major [0x144fce0 data= 0x144fd90]
```

**NOTE!** that the strides are multiplied by matrix position minus 1.

## Fast mathematical operations

This operations uses standard Lua math operators for friendly user interaction,
but they work with BLAS API for best performance. However, all this operations
return a new instantiated matrix, for best performance it is recommended to use
directly the BLAS interface.

The operators binary +, -, *, /, and unary operators -, ^, are implemented as
algebraic operations. The + and - operators only work when the matrices
has the same sizes:

```Lua
> a= matrix(3,3,3,{1,2,3,4,5,6,7,8,9,
                   10,11,12,13,14,15,16,17,18,
                   19,20,21,22,23,24,25,26,27})
> print(a+a)

# pos [1,1,1]
2 4 6
8 10 12
14 16 18

# pos [2,1,1]
20 22 24
26 28 30
32 34 36

# pos [3,1,1]
38 40 42
44 46 48
50 52 54
# Matrix of size [3,3,3] in row_major [0x1196d90 data= 0x1196e40]
> print(a-a)

# pos [1,1,1]
0 0 0
0 0 0
0 0 0

# pos [2,1,1]
0 0 0
0 0 0
0 0 0

# pos [3,1,1]
0 0 0
0 0 0
0 0 0
# Matrix of size [3,3,3] in row_major [0x1198d80 data= 0x1198a50]
```

The operator * only works with vectors or bi-dimensional matrices. If needed,
you can `rewrap` the matrix data before the operation. Depending on the
dimension of the two matrices, the multiplication could be:

- A **dot product** between two vectors: when the two matrices are
  unidimensional vectors, or matrices with only one row:

```Lua
> a, b = matrix(4,{1,2,3,4}), matrix(4,{5,6,7,8})
> print(a*b)
70
# Matrix of size [1] in row_major [0xfa9230 data= 0xfc2300]
> a, b = matrix(1,4,{1,2,3,4}), matrix(1,4,{5,6,7,8})
> print(a*b)
70
# Matrix of size [1] in row_major [0xfbeff0 data= 0x10b52b0]
```

- An **outter product** between two vectors: when the first matrix is a column
  vector, and the second matrix is a unidimensional matrix or a bi-dimensional
  matrix (row or column vector).

```Lua
> a = matrix(4,{1,2,3,4})
> b = matrix(4,1,{5,6,7,8})
> print(b*a)
5 10 15 20
6 12 18 24
7 14 21 28
8 16 24 32
# Matrix of size [4,4] in row_major [0x1001940 data= 0x1176a80]
```

- A **matrix-vector product** when the first matrix is a bi-dimensional matrix
  and the second is a vector. The output has the same number of dimensions as
  the given vector.

```Lua
> a = matrix(2,2,{1,2,3,4})
> b = matrix(2,{5,6})
> print(a*b)
17 39
# Matrix of size [2] in row_major [0x105baa0 data= 0xfe80f0]
> b = matrix(1,2,{5,6})
> print(a*b)
17
39
# Matrix of size [2,1] in row_major [0x107e3c0 data= 0x107fb30]
> b = matrix(2,1,{5,6})
> print(a*b)
17
39
# Matrix of size [2,1] in row_major [0x10c4700 data= 0x10c6890]
```

- A **matrix-matrix product** when the two matrices are bi-dimensional and
  not vectors.

```Lua
> a=matrix(3,2,{1,2,3,4,5,6})
> b=matrix(2,4,{1,2,3,4,5,6,7,8})
> print(a*b)
11 14 17 20
23 30 37 44
35 46 57 68
# Matrix of size [3,4] in row_major [0x1114270 data= 0x11165d0]
```

A multiplication by a scalar is also possible, if you multiply one matrix by
one number.

```Lua
> a=matrix(3,2,{1,2,3,4,5,6})
> print(a*5)
5 10
15 20
25 30
# Matrix of size [3,2] in row_major [0x10f2160 data= 0x10d14e0]
```

The operator / is allowed only with scalars, and is the same as multiply by the
inverted scalar.

The operator ^ is also allowed only with scalars.

The unary operator - is equivalent to multiply by -1.

## BLAS interface

The most efficient way to do operations if using the BLAS interface directly.
All the methods are prepared to adjust the BLAS operations to the given
matrices, so you don't need to be worried about strides and sizes.

All of this methods are **in-place**, so they modify the caller object,
and returns it to allow operation sequences.

#### `matrix.axpy`

The AXPY operation computes addition of vectors:

`Y = alpha * X + Y`

The method receives two positional parameters: the alpha scalar and the matrix X. The X
and Y matrix sizes must be equals, and the number of dimensions is not a
problem. This method interprets all the data as a sequence, calling several
times to AXPY BLAS function if necessary:

```Lua
> a = matrix(4,{1,2,3,4})
> b = matrix(4,{5,6,7,8})
> a:axpy(2.0, b)
> print(a)
11 14 17 20
# Matrix of size [4] in row_major [0x107e3c0 data= 0x1110970]
> a = matrix(2,2,2,{1,2,3,4,5,6,7,8})
> b = matrix(2,2,2,{9,10,11,12,13,14,15,16})
> a:axpy(1.0, b)
> print(a)

# pos [1,1,1]
10 12
14 16

# pos [2,1,1]
18 20
22 24
# Matrix of size [2,2,2] in row_major [0xfb1f40 data= 0x1056f00]
```

#### `matrix.gemv`

The GEMV operation computes matrix-vector multiplication:

`Y = beta * Y + alpha * op(A) * X`

being Y the caller matrix (a vector), A another matrix, and X a vector
(unidimensional matrix, or bi-dimensional with one row (or one column)), and
beta and alpha are scalars. The op(A) is transposition operation.

The method receives a table with:

- `A` field, the other matrix.

- `X` field, the vector.

- `alpha` field, the scalar

- `beta` field, the other scalar.

- `trans_A` field, a boolean which indicates if the A matrix will be transposed
  or not. It is optional, by default is `false`.

```Lua
> a = matrix(3,2,{1,2, 3,4, 5,6})
> b = matrix(2,{7,8})
> c = matrix(3)
> c:gemv{ A=a, X=b, alpha=2, beta=0 }
> print(c)
46 106 166
# Matrix of size [3] in row_major [0xfbeff0 data= 0xfaf640]
```

#### `matrix.gemm`

The GEMM operation computes matrix-matrix multiplication:

`Y = beta * Y + alpha * op(A) * op(B)`

being Y the caller matrix (a vector), A another matrix, and B a matrix, and beta
and alpha are scalars. The op(A) and op(B) are transposition operations.

The method receives a table with:

- `A` field, the other matrix.

- `B` field, the vector.

- `alpha` field, the scalar

- `beta` field, the other scalar.

- `trans_A` field, a boolean which indicates if the A matrix will be transposed
  or not. It is optional, by default is `false`.

- `trans_B` field, a boolean which indicates if the B matrix will be transposed
  or not. It is optional, by default is `false`.

```Lua
> a = matrix(3,2,{1,2, 3,4, 5,6})
> b = matrix(4,2,{7,8, 9,10, 11,12, 13,14})
> c = matrix(3,4):ones()
> c:gemm{ A=a, B=b, alpha=1, beta=1, trans_B=true}
> print(c)
24 30 36 42
54 68 82 96
84 106 128 150
# Matrix of size [3,4] in row_major [0x1452a20 data= 0x144cbf0]
```

#### `matrix.ger`

The GER operation computes outter product of vectors:

`Z = Z + alpha * X * Y'`

being Z the caller matrix (a squared matrix), X and Y two vectors, and beta
and alpha are scalars. The Y vector is transposed.

```Lua
> a = matrix(3,{1,2,3})
> b = matrix(3,{4,5,6})
> c = matrix(3,3):zeros()
> c:ger{ X=a, Y=b, alpha=2 }
> print(c)
8 10 12
16 20 24
24 30 36
# Matrix of size [3,3] in row_major [0x1f06b20 data= 0x1f18080]
```

#### `matrix.dot`

The DOT operation computes the dot-product of two vectors, the caller matrix and
a given matrix.  It returns a number.

```Lua
> a = matrix(3,{1,2,3})
> b = matrix(3,{4,5,6})
> print(a*b)
32
# Matrix of size [1] in row_major [0x1f4ffe0 data= 0x2076e20]
```

#### `matrix.scal`

The SCAL operation computes the multiplication of a matrix by a scalar.

```Lua
> a = matrix(3,{1,2,3})
> a:scal(4)
> print(a)
4 8 12
# Matrix of size [3] in row_major [0x1f3b230 data= 0x201e9a0]
```

#### `matrix.copy`

The COPY operation copies the content of a given matrix in the caller matrix
object.

```Lua
> a = matrix(3,3,{1,2,3,4,5,6,7,8,9})
> b = matrix(3,3):fill(5)
> a:copy(b)
> print(a)
5 5 5
5 5 5
5 5 5
# Matrix of size [3,3] in row_major [0x1f7e870 data= 0x1f49ef0]
> a = matrix(3,3,{1,2,3,4,5,6,7,8,9})
> b = matrix(2,2,{1,2,3,4})
> c = a:slice({2,1},{2,2})
> c:copy(b)
> print(a)
1 2 3
1 2 6
3 4 9
# Matrix of size [3,3] in row_major [0x1fb64e0 data= 0x1fbd600]
```

## Component-wise operations

This operations are applied **in-place** and over all the components of
the caller matrix. If it is possible, the caller matrix is returned.

#### `matrix.tanh`

Computes the TANH function of all the components.

#### `matrix.log`

Computes the LOG function of all the components.

#### `matrix.log1p`

Computes the LOG1P function of all the components.

#### `matrix.exp`

Computes the EXP function of all the components.

#### `matrix.pow`

Computes the POWER of all the components by a given scalar.

#### `matrix.sqrt`

Computes the SQRT function of all the components.

#### `matrix.cmul`

Computes a component-wise multiplication between the caller and a given matrix.

## Matrix level operations

This operations are applied taking into account all the data at the matrix.

#### `matrix.min`

Returns the minimum and its position in the matrix.

```Lua
> a = matrix(3,4,{1,2,3,4,5,6,7,12,9,10,11,8})
> print(a:min())
1	1
```

#### `matrix.max`

Returns the maximum and its position in the matrix.

```Lua
> a = matrix(3,4,{1,2,3,4,5,6,7,12,9,10,11,8})
> print(a:max())
12	8
```

#### `matrix.sum`

Computes the sum of all the components of the caller matrix, and returns its
value.

#### `matrix.norm2`

The NORM2 operation computes the euclidean norm of the caller matrix.
It returns a number.

```Lua
> a = matrix(2,2,2,{1,2,3,4,5,6,7,8})
> print(a:norm2())
14.282856941223
```