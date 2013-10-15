Package `random` could be loaded via the standalone binary, or in Lua with
`require("aprilann.random)`.

The `random` class is useful to generate pseudo-random numbers, and is widely
used by ANN components and other classes of April-ANN. It is based on
[Mersenne Twister](http://en.wikipedia.org/wiki/Mersenne_twister), basically it
is a binding of the original C++ code of Mersenne Twister.

`random` contains the following methods:

- `obj = random( [seed] )`: a constructor of the object. The parameter is
optional, if not given, it is taken from the current time of the machine. If
given, it could be:
    - a seed `number` for the initialization of the random generator;
    - a `table` with seeds for the initialization of the random generator.

- `number = obj:rand( [number] )`: returns a double random number in the
interval `[0,n]`, being `n` the given parameter. If not given any parameter, by
default `n=1`.

- `number = obj:randExc( [number] )`: returns a double random number in the
interval
`[0,n)`, being `n` the given parameter. If not given any parameter, by default `n=1`.

- `number = obj:randDblExc( [number] )`: returns a double random number in the
interval `(0,n)`, being `n` the given parameter. If not given any parameter, by
default `n=1`.

- `number = obj:randInt( [x, [ y ] ] )`: returns an integer random number in the
interval `[x,y]`. If only one argument is given, then the interval will be
`[0,x]`. If zero argument are given, the interval will be `[0,2^32-1]`.

- `table = obj:shuffle(N)`: returns a table with size `N`, which is a
permutation of the indices of an N-sized array.

- `table = obj:shuffle(table)`: returns a random permutation of the given table
  array.

- `number = obj:choose(size)`: returns a random element for an array of the
given `size`. It is equivalent to `obj:randInt(1,size)`.

- `number = obj:randNorm(mean,variance)`: returns a random number sampled from a
Gaussian with the given `mean` and `variance` parameters.

- `obj:seed(number)`: modifies the seed, see the constructor.

- `obj:seed(table)`: modifies the seed, see the constructor.

- `table = obj:toTable()`: serializes the object state to a table.

- `obj:fromTable(table)`: loads the object state from the given table.
