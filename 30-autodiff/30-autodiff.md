## Introduction

Related with package `require("aprilann.autodiff")`.

The `autodiff` package is an **in-development** package, which adds
[automatic differentiation](https://en.wikipedia.org/wiki/Automatic_differentiation)
to April-ANN toolkit. It is inspired into
[Theano](http://www.deeplearning.net/software/theano/), but, in this case, using
Lua and April-ANN matrix library instead of tensors in Python.

This packages works over three main data types: constants, scalars, matrices.
For example, the addition of two scalars will need the following code:

```Lua
> AD = autodiff -- for simplicity
> a,b = AD.scalar('a b')
> c = a + b
> = c
(+ a b)
```

Every expression is stored as a graph of dependencies between operations and its
arguments. Every symbol (like `a`, `b` or `c`) is a special Lua table. Symbols
has a name, in the case of ground symbols (like `a` or `b`), its name is the
symbol itself. In the case of operations (like `c`), the name is what you
see when you do `print(c)`.

```Lua
> = a.name,b.name,c.name
a   b   (+ a b)
```

A symbol only exists once, so, if you declare another symbol with the same name,
or the same operation, it will be a reference to the first symbol declaration.
They are exactly the same variable. In this way, the computation is performed in
a symbolic graph, and the use of *memoization* allows to ensures that every
operation is only computed once, even if it is repeated several times.

However, depending in the declaration order, the same operation could be
represented in different ways. It is possible to optimize the graph applying
basic arithmetic properties.

```Lua
> d = c + b + a
> = d
(+ (+ (+ a b) b) a)
> e = AD.optimize(d)
> = e
(+ (* 2 a) (* 2 b))
```

It is possible to operate with Lua numbers, which are automatically coerced into
`autodiff.constant` symbol:

```Lua
> f = 4*b*a/b + 2
> = f
(+ (* (* (* 4 b) a) (^ b -1)) 2)
> = AD.optimize(f)
(+ (* 4 a) 2)
```

Math operators are overloaded using Lua metamethods, so it is possible to do
use math operators in a standard way: addition, subtraction, multiplication,
division, power, unary minus. Nevertheless, this operations are defined as
functions in `autodiff` package.

```Lua
> op = AD.op    -- for simplicity
> c = AD.op.div( AD.op.add(a,b), 4)
> = c
(* (+ a b) 0.25)
```

Constants are automatically folded, performing constant operations. Subtraction
is transformed in addition with multiplication by -1. Division is transformed
into multiplication with power by -1. This reduces a lot the simplification
effort.

```Lua
> c = a/b - a
(+ (* (^ b -1) a) (* -1 a))
```

But this transformations makes difficult to follow the printed string. It is
possible to produce a graph in [dot format](http://www.graphviz.org/).

```Lua
> AD.dot_graph(c, "mygraph.dot")
```

The most interesting thing is the *automatic differentiation* procedure, which
receives a list of variables w.r.t differentiate. The function returns a
variable number of arguments, one graph for each differentiated variable.

```Lua
> c = a * b
> da,db = AD.diff(c, {a,b})
> = da
b
> = db
a
```

Any graph could be evaluated with a given instantiation of its internal ground
variables.

```Lua
> c = a * b
> = c:eval{ a=5, b=2 }
10
> = da:eval{ a=3, b=2 }
2
> = db:eval{ a=3, b=2 }
3
```

Additionally, it is possible to **compile** several graphs together, sharing the
computation of equal operations. The compilation procedure automatically applies
the optimization function to the given graphs. It receives the list of graphs
(symbols) which you want to compile together, and a list of input variables (in
order). Optionally it is possible to give a dictionary Lua table with values
which will be shared between the compiled function and the caller Lua virtual
machine.

```Lua
> -- AD.func does the compilation
> my_func1 = AD.func({ c, da, db }, { a,b })
> = my_func1(2,5)
10    5     2
> shared = { b=4 }
> my_func2 = AD.func({ c, da, db }, { a }, shared)
> = my_func2(2) -- 2 * 4
8     4     2
> shared.b = 10
> = my_func2(2) -- 2 * 10
20    10    2
```

## Functionality

## Symbols

### Constants

### Scalars

### Matrices

### Other data types

## Gradient descent learning

