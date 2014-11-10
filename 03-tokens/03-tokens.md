## Introduction

Package `tokens` could be loaded via the standalone binary, or in Lua with
`require("aprilann.tokens")`.

A `Token` is an abstract C++ class which has different specializations for
different tasks and purposes. This class and its specializations are binded
to Lua, allowing Lua scripts to be a glue language between C++ algorithms which
are developed over the `Token` abstraction.

In this way, the current implementation of Artificial Neural Networks (ANNs)
receives as input a token and produce a as output a token. Normally, for ANNs,
this token contains a `matrix`, but it is also possible to wrap `matrix.sparse`
objects and token vectors. Every ANN component checks the token type, and
specialized computations could be done depending in the token type.

From Lua side, `matrix` instances can be given and taken as tokens.

## Abstract class: `tokens.base`

This class defines the basic interface shared for all token types. It is an
abstract class which couldn't be instantiated in Lua. If you try, you will see
the following message:

```Lua
> tokens.base()
tokens.base:tokens.base: Abstract class!!!
stack traceback:
	[C]: in function 'base'
	stdin:1: in main chunk
	[C]: in ?
```

Usually, C++ method calls return an instance to the class `tokens.base`, but in
some cases it is possible to transform the generic reference to any of the child
classes, or in other cases, it is possible to retrieve the contained data.

### Interface methods

The following methods are in the generic interface of `tokens.base` class.

#### `token = t:clone()`

The method clone is implemented in all the tokens, and returns a **deep copy**
of the caller.

#### `token = t:get_matrix()`

If the caller token is a token matrix, it will be transformed and the underlying
`matrix` or `matrix.sparse` will be retrieved and returned. Otherwise, this
method returns a `nil`.

#### `token = t:convert_to_bunch_vector()`

Converts the caller token in a vector of tokens (bunch of tokens), if it is
possible, and returns a reference to the specialized class. If the caller
couldn't be converted, the method returns `nil`.

## Token types

### Token matrix: `tokens.matrix`

This is the most important token in ANNs. Basically it is a wrapper over a
`matrix`. It is possible to retrieve the underlying `matrix` by calling the
method `t:get_matrix()`.

```Lua
> m = matrix(3,4):linear()
> = m
 0           1           2           3
 4           5           6           7
 8           9           10          11
# Matrix of size [3,4] in row_major [0x10485b0 data= 0xf097c0]
> t = tokens.matrix(m)
> = t
instance 0xee2490 of tokens.matrix
> m2 = t:get_matrix()
> = m2
 0           1           2           3
 4           5           6           7
 8           9           10          11
# Matrix of size [3,4] in row_major [0x10485b0 data= 0xf097c0]
```

### Token sparse matrix: `tokens.sparse_matrix`

This is token contains a `matrix.sparse` instance, which is very useful for ANN
tasks where its input patterns are sparse matrices, like in [Natural Language
Processing](http://www.scholarpedia.org/article/Neural_net_language_models).
It is possible to retrieve the underlying `matrix` by calling the method
`t:get_matrix()`.

```Lua
> m = matrix.sparse.diag{1,2,3,4}
> = m
 1           0           0           0
 0           2           0           0
 0           0           3           0
 0           0           0           4
# SparseMatrix of size [4,4] in csr [0x169c480 data= 0x1746890 0x174ee30 0x174fa10], 4 non-zeros
> t = tokens.sparse_matrix(m)
> = t
instance 0x1637960 of tokens.sparse_matrix
> m2 = t:get_matrix()
> = m2
 1           0           0           0
 0           2           0           0
 0           0           3           0
 0           0           0           4
# SparseMatrix of size [4,4] in csr [0x169c480 data= 0x1746890 0x174ee30 0x174fa10], 4 non-zeros
```

### Token bunch vector: `tokens.vector.bunch`

The token bunch vector is an array of tokens. Some ANN components allow to
receive a vector of tokens which could contain sparse vectors.

```Lua
> t = tokens.vector.bunch()
> t = tokens.vector.bunch(10)
> t = tokens.vector.bunch{ t1, t2, ... }
```

#### `t = t:clear()`

#### `number = t:size()`

#### `t = t:set(position, token)`

```Lua
> = t:set(1, tokens.matrix(matrix(2,3):linear()))
```

#### `t = t:push_back(token)`

```Lua
> = t:push_back(tokens.matrix(matrix(1,2):linear()))
```

#### `token = t:at(position)`

```Lua
> = t:at(1)
> = t:at(2)
```

#### `lua iterator = t:iterate()`

```Lua
> for i,v in t:iterate() do print(i) print(v) end
```
