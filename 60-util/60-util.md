List of utilities added to Lua for scripting purposes.

## Random numbers generator: `random` class

Package `random` could be loaded via the standalone binary, or in Lua with
`require("aprilann.random)`.

The `random` class is useful to generate pseudo-random numbers, and is widely used by
ANN components and other classes of April-ANN. It is based on [Mersenne Twister](http://en.wikipedia.org/wiki/Mersenne_twister), basically it is a binding of the original
C++ code of Mersenne Twister.

`random` contains the following methods:

- `obj = random( [seed] )`: a constructor of the object. The parameter is optional, if not
given, it is taken from the current time of the machine. If given, it could be:
    - a seed `number` for the initialization of the random generator;
    - a `table` with seeds for the initialization of the random generator.

- `number = obj:rand( [number] )`: returns a double random number in the interval `[0,n]`, being `n` the
given parameter. If not given any parameter, by default `n=1`.

- `number = obj:randExc( [number] )`: returns a double random number in the interval `[0,n)`, being `n` the
given parameter. If not given any parameter, by default `n=1`.

- `number = obj:randDblExc( [number] )`: returns a double random number
in the interval `(0,n)`, being `n` the
given parameter. If not given any parameter, by default `n=1`.

- `number = obj:randInt( [x, [ y ] ] )`: returns an integer
random number in the interval `[x,y]`. If only one argument is given, then the interval will be
`[0,x]`. If zero argument are given, the interval will be `[0,2^32-1]`.

- `table = obj:shuffle(size)`: returns a table with the given `size` parameter, which is a permutation
of the indices of an array with the same `size`.

- `table = obj:shuffle(table)`: returns a random permutation of the given table array.

- `number = obj:choose(size)`: returns a random element for an array of the given `size`. It is
equivalent to `obj:randInt(1,size)`.

- `number = obj:randNorm(mean,variance)`: returns a random number sampled from a Gaussian with the
given `mean` and `variance` parameters.

- `obj:seed(number)`: modifies the seed, see the constructor.

- `obj:seed(table)`: modifies the seed, see the constructor.

- `table = obj:toTable()`: serializes the object state to a table.

- `obj:fromTable(table)`: loads the object state from the given table.

## Command options parser: `cmdOpt` class

Package `cmdOpt` could be loaded via the standalone binary, or in Lua with
`require("aprilann.cmdOpt)`.

## Complex number data-type

Package `math` could be loaded via the standalone binary, or in Lua with
`require("aprilann.math)`.

The `complex` is a new kind of data added binded from C++, which could be used with `matrixComplex`
and has available math operations in Lua and using CBLAS interface.

**IMPORTANT** as the `complex` data-type is a C++ object, it is available via a reference pointer,
be careful because the assignation is done by reference, not by content.

### Construction

Exists two possible constructors:

```Lua
> c = complex(2,-1) -- 2 is real part, -1 is imaginary part
> print(c)
 2-1i
>
> -- the string is parsed in C++, worst performance than previous constructor
> c = complex("2+4i")
> print(c)
 2+4i
```

### Math operations

The opreators '==', '*', '/', '+', '-' are defined to work with `complex` objects. If the other operand
is a *number*, it is converted to a complex with only real part. If the other operand is a *string*,
it will be converted to a complex number using the constructor from string.

Other math methods:

- `self = c:conj()` conjugates the given object. It is done **in-place**,
so the object will be modified. Returns the caller object (self).

- `real,imaginary = c:plane()` returns the real and imaginary part.

- `number = c:real()` returns the real part of the number.

- `number = c:img()` returns the real part of the number.

- `abs,angle = c:polar()` returns the abs and angle of its polar form.

- `number = c:abs()` returns the 2-norm of the caller complex number.

- `number = c:angle()` returns the angle of its polar form.

- `other_complex = c:exp()` returns the exponential (e^z) of the caller complex number.

- `number = c:sqrt()` returns the square-root of the caller complex number.

```Lua
> c1 = complex(1,2)
> c2 = complex(-4,-5)
> print(c1+c2)
 -3-3i
> print(c1*c2)
 6-13i
> print(c1-c2)
 5+7i
> print(c1:exp(), c2:exp())
 1.46869+2.47173i	-0.0119719+0.0175633i
> print(c1:abs(), c2:abs())
2.2360680103302	6.403124332428
```

### Other methods

- `other = c:clone()` produces a new `complex` instance which has the same content as the caller.

## `gzio` class, GZip files

Package `gzio` could be loaded via the standalone binary, or in Lua with
`require("aprilann.gzio)`.

**NOTE** that `io.open` is overwritten by April-ANN to automatically open gzipped files by using `gzio`
class, if the filename has `.gz` extension.

The `gzio` class is compatible with standard Lua `file`. See [Lua documentation](http://www.lua.org/manual/5.2/manual.html#pdf-file:close) for more details

- `obj = gzio.open(path,mode="r")` constructs the object and opens the given path using the given mode.

- `obj = io.open(path,mode="r")` opens the given path using the given mode, and returns a
`gzio` object if the file has `.gz` extension, otherwise it returns a Lua `file`.

- `obj:close()` closes the file.

- `obj:flush()` flushes the file.

- `position = obj:seek(whence="cur",offset=0)` moves the cursor from the given base position `whence` plus
the given `offset`. The `whence` could be "cur" or "set", the "end" value is forbidden in ZLib. It returns
the position of the cursor at the file.

- `value,... = obj:read(format="*l", ...)` reads a sequence of values from the file, following the given
format strings.
    - "*l" reads a line.
    - "*n" reads a number.
    - "*a" reads the whole file.
    - NUMBER reads a string with a maximum of NUMBER bytes.

- `obj:write(value, ...)` write the given sequence of values to the file. A valid value is a `string`
or a `number`.

- `iterator = obj:lines(...)` returns an iterator which read by lines following the given
values, by default "*l". The file is not closed at end.

- `iterator = io.lines(path, ..)` returns an iterator which traverse the given path by lines,
following the given values, by default "*l". Read Lua documentation for details. This function
uses `gzio` object if the file has `.gz` extension, otherwise it uses the standard `io.lines`.

## `tar` class, TAR files

## April-ANN Lua classes

April-ANN adds to Lua Object-Oriented (OO) programming with simple hieritance. The following
functions allows to declare new classes, produce object instatiation, and so on.

- `methods,class_metatable=class(classname [, parentclass ] )`:
This function recieves a Lua string name (with dots if you want), and an optional parentclass table,
and creates the given table associated with classname string generating metatable and indexes for
interpret the given classname as an OO-class. It returns two tables, the first one must be the place
where object methods will be written, and the second one is the metatable of the class which will
be the place where define `__call` constructor method.
If you want to add methods to the metatable of the class instances, use the table
`classname.meta_instance`, but be careful, because the meta-method `__index` is reserved by
April-ANN, if you overwrite it, the `class` won't work.
The `class` function esay creates sub-classes of other pure Lua classes. For C++ binded
classes, a call to `class_wrapper` function will be needed at the end of the constructor.
Doing this, you could rewrite any function of the original C++ binding.

```Lua
> local methods, class_metatable = class("mytable.myclass") -- mytable.myclass is now a Class
> -- this is the constructor of myclass
> function class_metatable:__call() return class_instance({}, self) end
> function methods:foo() print("bar") end
> myobject = mytable.myclass() -- an instance of previous class
> myobject:foo()
bar
> local child_methods, child_class_metatable = class("mytable.mychild",mytable.myclass)
> function child_class_metatable:__call() return class_instance({},self) end
> mychild = mytable.mychild()
> mychild:foo()
bar
>
> -- the operator # could be overwritten by adding __len function
> -- to the meta_instance table
> function mytable.myclass.meta_instance:__len() return 10 end
```

- `table = class_instance(table, class_table [, nil_safe ])`
This function receives a table, a class table, and an optional nil_safe boolean, and
sets the metatable of the given table to be an instance of the given class_table.

```Lua
> obj = class_instance(obj, mytable.myclass)
```

- `boolean = is_class( class_table)`
Returns `true` if the given table is a class.

- `boolean = isa( object_instance_table, base_class_table )`
This function returns true if the given object_instance_table is actually an instance of
base_class_table.

```Lua
> print( isa( obj, mytable.myclass ))
true
> print( isa( {}, mytable.myclass ))
false
```

- `table = class_wrapper(object,table)`
Returns the given table but converted in a wrapper of the object instance of a class. If no table is
given, then a new table will be returned.
It could be a C++ binded class or a pure Lua class, but it is only useful for binded C++ classes
because their instances are userdata, not tables, and you couldn't overwrite functions. For pure
Lua classes this function is useless, because you could overwrite any function in any moment.
The returned table overwrites all the functions and methods of the given object,
even for its super-classes, implementing closures
which are equivalent to the original methods and functions, but they could be overwritten by the user.
At the end, the table is assigned to be a derived class of the given object class.
The given table could be a Lua object (class instance), but then, the class must be non-derived
(when calling `class` function, super-class is non given).

```Lua
> m = matrix(2,2):uniformf()
> print(m)
 0.785659    0.0457928 
 0.682056    0.516731  
# Matrix of size [2,2] in row_major [0x17fe120 data= 0x1631ab0]
> obj = class_wrapper(m)
> print(obj)
 0.785659    0.0457928 
 0.682056    0.516731  
# Matrix of size [2,2] in row_major [0x17fe120 data= 0x1631ab0]
> print(isa(obj,matrix))
true
> print(obj:get(1,1))
0.78565871715546
> -- implementing a new get method
> function obj:get(a,b) print("ITS ME") return m:get(a,b) end
> print(obj:get(1,1))
ITS ME
0.78565871715546
```

- `whatever = class_get_value_of_key(class_table, key_string)`
It returns the value associated with the given `key_string` in the given `class_table`. Normally,
the value will be a function, but it could be anything. This function only works with values associated
with class instances, not with static values in the `class_table`.

```Lua
> print(class_get_value_of_key(matrix, "sqrt"))
function: 0x4f7630
```

- `class_extension(class, key_string, value)`
Extends a class (C++ or Lua class) by adding the given key,value pair. It is useful to
add your own pure Lua functions, or to overwrite existing methods.
This function could be combined with the previous one, allowing to overwrite calling the original
method.

```Lua
> class_extension(matrix, "lua_test", function(self) print(self) end)
> m = matrix(2,2):linear()
> m:lua_test()
 0           1         
 2           3         
# Matrix of size [2,2] in row_major [0x1e16960 data= 0x1e16a60]
>
> old_value = class_get_value_of_key(matrix, "linear")
> class_extension(matrix, "linear", function(self,...) print("HELLO") old_value(self,...) end)
> m = matrix(2,2)
> m:linear()
HELLO
> print(m)
 0           1         
 2           3         
# Matrix of size [2,2] in row_major [0x1f08cc0 data= 0x1f08dc0]
```

- `string = get_object_id(obj)`
This function returns the id of the given object. This is equals to `type(obj)` when `obj` is
a class (C++ or Lua class). **NOTE** that it is better to use `isa` function if what you want
is type-checking.

## Functions

Package `util` could be loaded via the standalone binary, or in Lua with
`require("aprilann.util)`.

### Functional programming extensions

Lua ha been extended by the addition of new functions which works
on the top of Lua iterators. Basic concepts as *map*, *reduce*, and
*filter* has been implemented.

#### `whatever = reduce(function, initial_value, iterator)`

The `reduce` function applies a `function` operator by pairs of
values, the first argument is the accumulated value of the reduction
until current iteration, and the second argument is value at current
iteration. If the iterator returns two or more elements every time it
is called, the second will be taken.

```Lua
> value = reduce(math.min, math.huge, ipairs({4, 2, 1, 10}))
> print(value)
1
> value = reduce(function(acc,v) return acc*2+v end, 0, string.gmatch("01101", "." ))
> print(value)
13
```

#### `apply(func, iterator)`

Applies a function to all the elements produced by the iterator. The function
is called passing all the elements returned by one iterator call.

```Lua
> t = { "a", "c", 3, 2 }
> apply(function(i,v1,v2) print(i,v1,v2) end, multiple_ipairs(t,t))
1	a       a
2	c       c
3	3       3
4	2       2
```

#### `table = map(func, iterator)`

Returns a table which is the result of apply the given function over
all the items of the given iterator function.

```Lua
> tmapped = map(math.mul(2), ipairs({1, 2, 3, 4}))
> print(table.concat(tmapped, " "))
2 4 6 8
```

#### `table = map2(func, iterator)`

The same as the previous, but given the function the pair key,value.

```Lua
> tmapped = map2(function(k,v) return k+v*2 end, ipairs({1, 2, 3, 4}))
> print(table.concat(tmapped, " "))
3 6 9 12
```

#### `table = mapn(func, iterator)`

The same as the previous, but given the function all the elements returned by
the iterator at each iteration.

```Lua
> tmapped = mapn(function(idx, ...) return table.pack(...) end,
>>          multiple_ipairs({1, 2, 3, 4},{5, 6, 7, 8}))
> for i,v in ipairs(tmapped) do print(i, table.concat(v, " ")) end
1	1 5
2	2 6
3	3 7
4	4 8
```

#### `table = filter(func, iterator)`

Returns a table which contains only the elements produced by the iterator
which were evaluated with true by the given `func` function. The function
receives only one value.

```Lua
> t = filter(function(v) return v%2 == 0 end, ipairs{1,2,3,4,5,6,7})
> print(table.concat(t, " "))
2 4 6
```

#### `another_iterator = iterable_map(func, iterator)`

Returns an iterator which every time is called maps the given function `func` using the
given `iterator`. It allows multiple returned values from the given `iterator` (`map` and `map2`
only allow pairs key,value).

Additionally, using `coroutine.yield(...)`, the mapping function could return more than one
set of values at each iteration, allowing the implementation of ConcatMap iterators.

```Lua
> -- standard map using iterable_map
> t = { Lemon = "sour", Cake = "nice", }
> for ingredient, modifier, taste in iterable_map(function(a, b)
>                                          return a:lower(),"slightly",b:upper()
>                                        end, pairs(t)) do
>   print(ingredient .." is ".. modifier .. " " .. taste)
> end
lemon is slightly SOUR
cake is slightly NICE
> 
> -- ConcatMap iterator using iterable_map
> t = { Lemon = "sour", Cake = "nice", }
> for ingredient, modifier, taste in iterable_map(function(a, b)
>>                                         coroutine.yield(a:lower(),"very",b:upper())
>>                                         return a, "slightly", b
>>                                       end, pairs(t)) do
>>  print(ingredient .." is ".. modifier .. " " .. taste)
>> end
cake is very NICE
Cake is slightly nice
lemon is very SOUR
Lemon is slightly sour
```

The following example uses this function to extract all the words contained in a file:

```Lua
> for str in iterable_map(function(line)
>>                           for _,str in ipairs(string.tokenize(line)) do
>>                             coroutine.yield(str)
>>                           end
>>                         end, io.lines("AUTHORS.txt")) do
>>  print(str)
>> end
In
this
project
has
been
worked:
-
Salvador
España
Boquera
-
Jorge
Gorbe
Moya
-
Adrián
Palacios
Corella
-
Joan
Pastor
Pellicer
-
Francisco
Zamora
Martínez
```

**This function is taken from [http://www.corsix.org/content/mapping-and-lua-iterators](http://www.corsix.org/content/mapping-and-lua-iterators)**.

#### `another_iterator = iterable_filter(func, iterator)`

Returns an iterator which every time is called filters using the given function `func` the
elements produced by the given `iterator`.
It allows multiple returned values from the given `iterator`.

```Lua
> for v in iterable_filter(function(key,value) return value%2==0 end,
>>                         ipairs{1,2,3,4,5,6,7}) do
>>  print(v)
>> end
2
4
6
```

#### `iterator` class

The `iterator` class is developed to provide an easy and natural interface
with previous functions. `iterator` class is a wrapper of Lua iterators
which has declared the following methods:

- `obj = iterator(Lua iterator)`: the constructor receives an iterator,
as for example the output of `ipairs` function, and returns an instance
of `iterator` class.

- `Lua iterator = obj:get()`: returns the current state of the underlying
Lua iterator.

- `Lua iterator = obj()`: the same as previous method.

- `iterator = obj:map(func)`: this method is a wrapper of `iterable_map` function,
and returns an instance of `iterator` class.

- `iterator = obj:filter(func)`: this method is a wrapper of `iterable_filter` function,
and returns an instance of `iterator` class.

- `whatever = obj:reduce(func, initial_value)`: this method is a wrapper of
  `reduce` function.

- `obj:apply(func)`: this method is a wrapper of `apply` function.

- `obj:concat(sep1,sep2)`: concats all the elements using `sep1` and `sep2` strings.
`sep1` is used to concat the elements of one iterator call. `sep2` is used
to concat the elements between different iterations. By default, empty
string will be used when `sep1` and `sep2` are `nil`. If only `sep1` is given,
therefore `sep2=sep1`.

- `obj:field(...)`: this method receives a list of keys. It expects the
  underlying iterator to produce a list of tables.  It returns an iterator which
  filters all the tables in the list taken the values at given keys, and returns a flatten list of values.
  There is an example below the following method.

- `obj:select(...)`: this method receives a list of numbers.  It returns an
  iterator which selects only the output variables produced by the iterator at
  the given position numbers.

```Lua
> layers = { { size=10 }, { size=100 } }
> iterator(ipairs(layers)):select(2):field("size"):apply(print)
10
100
```

- `obj:enumerate()`: enumerates the returned values, adding at first position a number.

- `table = obj:table()`: returns a table with all the iterator values,
  using as key the first produced value, and the rest as value.
  If only one value is produced, the table will be indexed as an array.


```Lua
> t = { "one", "two", "three" }
> p = iterator(ipairs(t)):map(function(k,v) return v,k end):table()
> iterator(pairs(p)):apply(print)
one	    1
two	    2
three	3
```

- `obj:iterate(func)`: traverses the `obj` iterator feding the given function with all the
element values. The given `func` is expected to return an iterator over the given element. It is useful
to do things like word counting:

```Lua
> out =  iterator(io.lines("AUTHORS.txt")):
>> iterate(function(line) return string.gmatch(line, "[^\r\n\t ]+") end):
>> reduce(function(acc,w) acc[w] = (acc[w] or 0) + 1 return acc end,{})
> iterator(pairs(out)):apply(print)
has	1
Pastor	1
In	1
worked:	1
Palacios	1
-	5
España	1
Boquera	1
Joan	1
Francisco	1
Adrián	1
Martínez	1
been	1
Pellicer	1
Jorge	1
Zamora	1
Corella	1
this	1
Moya	1
Gorbe	1
Salvador	1
project	1
```

Using objects of this class, it is possible to produce code like this:

```Lua
-- This example computes the dot product of two array tables. math.mul and math.sum are
-- auxiliary functions implemented in April-ANN for the fast development of reductions.
> v = iterator(multiple_ipairs({1,2,3},{4,5,6})):select(2,3):
>>    map(math.mul()):
>>    reduce(math.add(), 0)
> print(v)
32
>
> -- The following code is equivalent without using iterator class
> v = reduce(function(a,b) return a+b end, 0,
>>           iterable_map(function(k,a,b) return a*b end,
>>                        multiple_ipairs({1,2,3},{4,5,6})))
> print(v)
32
```

### Basic functions

#### `april_list(table)`

This function is this piece of code: `for i,v in pairs(table) do print(i,v) end`

#### `april_help(string)`

Shows the documentation of the class, method, function, or table, given its Lua string name.

#### `april_dir(string)`

This is a the same has `april_help`, but less verbose.

#### `luatype(whatever)`

The original `type` function is replaced by April-ANN with a new function which returns the
object id if it is a class instance. If you need to know the *exact* type given by Lua, this
function is what you need.

#### `boolean = check_version(major,minor,commit)`

Checks if the version of the software is major.minor with the given commit,
returning true if success, and returning false and showing a message in stderr
otherwise.

#### `april_print_script_header(arg, file=stdout)`

This function writes at the given file (or stdout if not given) the given arg table (normally the arg received by the script), besides information about the HOST where the script is executed and the
current DATETIME:

```Lua
> april_print_script_header({ [0]="hello" })
# HOST:	 django
# DATE:	 dv jul  5 14:16:53 CEST 2013
# CMD: 	 hello 
```

#### `iterator,s,v = multiple_ipairs(...)`

Returns an iterator which traverses a several number of tables. If they don't have the
same size, the remaining elements will be `nil`, ensuring that in all the iterations
the number of returned elements is equals to the maximum size of given tables.

```Lua
> for i,a,b,c in multiple_ipairs({1,2,3,4},{1,2},{3,4,5}) do print(i,a,b,c) end
1	1	1	3
2	2	2	4
3	3	nil	5
4	4	nil	nil
```

#### `table = glob(...)`

Returns a list of filenames which match all the wildcard arguments received by the function.

```Lua
> -- prints the name of all the files which have .lua or .h extensions
> for i,filename in ipairs(glob("*.lua", "*.h")) do print(filename) end
```

#### `parallel_foreach(num_processes, array, func [, serializer ] )`

Executes a function over the given array table, but forking the calling process in
`num_processes`, improving the performance of the operation. **NOTE** that the parallelization
is performed forking the caller process, so all child processes could access to the memory variables
assigned and allocated before the fork, but they **don't share** the memory. This function is useful
to execute works which produces its results to a external storage (not in memory).

```Lua
> t = map(function(v)return v end, range(1,10))
> parallel_foreach(2, t, function(value) print(value*100) end)
200
400
600
800
1000
100
300
500
700
900
```

Additionally, if the last argument is given, this function can serialize the output of each process
to a temporal file, and at the end, deserialize the content to the original process. This is
useful when the overhead of serialization-deserialization procedure is less than the computing
power needed by the processes. In this case, `serializer` will receive the output of
`func`, and must produce as result a string which represents in Lua the given output value.

```Lua
> t = map(function(v)return v end, range(1,10))
> ret = parallel_foreach(2, t,
>>                       function(value) return value*100 end,
>>		         function(v) return string.format("%d",v) end)
> print(table.concat(ret, "\n"))
100
200
300
400
500
600
700
800
900
1000
```

#### `clrscr()`

Clears the screen.

#### `printf(...)`

Equivalent to C `printf` function.

#### `fprintf(file,...)`

Idem, but for the C `fprintf` function.

#### `range(inf,sup, step=1 )`

This function returns an iterator which starts at `inf`, ends at `sup`, and performs steps
of the given `step` size.

```
> for i in range(10,20,2) do print(i) end
10
12
14
16
18
20
```

#### `major,minor,commit = util.version()`

Returns the version numbers.

#### `util.omp_set_num_threads(number)`

Modifies the number of threads for OMP.

```
> util.omp_set_num_threads(8)
```

#### `number = util.omp_get_num_threads()`

Returns the number of threads used by OMP.

```
> print(util.omp_get_num_threads())
8
```

### Math table extensions

#### `number = math.add(a,b)`
Returns `a+b`. If called with only one argument (math.add(10)) it is taken,
and a function is returned, which computes the addition between the argument (10) of
`math.add` and the argument of the returned function. `a=nil`is forbidden.
If none argument is given, then it returns a function which receives two arguments and computes
the addition. This last option is more efficient in reduction loops.

#### `number = math.sub(a,b)`
Returns `a-b`. If called with only one argument (math.sub(10)) it is taken as the `a` argument,
and a function is returned, which computes `a-b`, being `b` the argument of the function.
If `a` is nil, then it returns a function which computes `a-b` being `a` the argument of the function.
If none argument is given, then it returns a function which receives two arguments and computes
the subtraction. This last option is more efficient in reduction loops.

#### `number = math.mul(a,b)`
Returns `a*b`. If called with only one argument (math.mul(10)) it is taken,
and a function is returned, which computes the multiplication between the argument (10) of
`math.mul` and the argument of the returned function.
If none argument is given, then it returns a function which receives two arguments and computes
the multiplication. This last option is more efficient in reduction loops.

#### `number = math.div(a,b)`
Returns `a/b`. If called with only one argument (math.div(10)) it is taken as the `a` argument,
and a function is returned, which computes `a/b`, being `b` the argument of the function.
If `a` is nil, then it returns a function which computes `a/b` being `a` the argument of the function.
If none argument is given, then it returns a function which receives two arguments and computes
the division. This last option is more efficient in reduction loops.


#### `number = math.round(number)`

Returns the rounding integer number for the given real number.

#### `number = math.clamp(value,lower,upper)`

Clamp the given value to be between [lower,upper], if it is out of the range, it is forced to
be at the limit.

```Lua
> print(math.clamp(15,3,6), math.clamp(0,3,6), math.clamp(4,3,6))
6        3        4
```

#### `mean,total = math.mean(t, ini=1, fin=#t)`

Computes the mean, and returns the mean and the sum of all the elements of the given table `t`
(an array).

#### `stddev,total = math.std(t, ini=1, fin=#t)`

Computes the stddev, and returns the stddev and the sum of all the elements of the given table `t`
(an array).

#### `median = math.median(t, ini=1, fin=#t)`

Computes and returns the median of the given table `t` (an array).

### String table extensions

#### `string = string.truncate(str, columns, prefix)`

#### `string = string.basename(path)`

Returns the basename (the last filename) of a given path.

```Lua
> print(string.basename("/a/path/to/my/file.txt"))
file.txt
```

#### `string,string = string.remove_extension(path)`

Removes the extension of the filename in the given path, and returns the path without the extension
and the extension string.

```Lua
> print(string.remove_extension("/a/path/to/my/file.txt"))
/a/path/to/my/file	txt
```

#### `string = string.get_extension(path)`

Returns only the extension of the given path string.

```Lua
> print(string.get_extension("/a/path/to/my/file.txt"))
txt
```

#### `string = string.get_path(path_with_filename, sep)`

Returns the path, removing the basename.

```Lua
> print(string.get_path("/a/path/to/my/file.txt"))
/a/path/to/my/
```

#### `string = string.lines_of(string)`

Returns an iterator function which traverses the given string splited by newline character.

```Lua
> for line in string.lines_of("one\ntwo") do print(line) end
one
two
```

#### `iterator = string.chars_of(s)`

Returns an iterator function which traverses the given string splited by chars.

```Lua
> for i,ch in string.chars_of("one two") do print(i,ch) end
1	o
2	n
3	e
4	 
5	t
6	w
7	o
```

#### `table = string.tokenize(str,sep=' \t\n\r')`

Returns a table with the string tokenized using the given `sep` set of characters.

```Lua
> for i,token in ipairs(string.tokenize(" one\ntwo\tthree four", "\t\n ")) do print(i,token) end
1	one
2	two
3	three
4	four
> for i,token in ipairs(string.tokenize(" one\ntwo\tthree four", "\n ")) do print(i,token) end
1	one
2	two	three
3	four
```

#### `table = string.tokenize_width(str,width=1)`

#### `string.join = table.concat`

The `string.join` function is equivalent to Lua `table.concat` function.

### Table table extensions

#### `table = table.insert(table,value)`

The original `table.insert` function was replaced with a new one which returns
the table given as first argument. It is combinable with `reduce` function.

#### `table.luainsert(table,value)`

The original Lua `table.insert` function.

#### `table.clear(table)`

Removes all the elements of a table, but it doesn't forces Lua to deallocate the memory. This
function is useful if you want to reuse a table variable several times inside a loop, it is better
to clear the table than to allocate a new one table.

```Lua
> t = {}
> for i=1,1000 do table.clear(t) STUFF USING t end
```

#### `table.unpack_on(table, dest_table)`

This function puts the fields of the given table at the table `dest_table`. It is useful to put
table fields on the global scope of Lua.

```Lua
> print(a, b, c)
nil	nil	nil
> t = { a=1, b=2, c=3 }
> table.unpack_on(t, _G)
> print(a, b, c)
1	2	3
```

#### `table = table.invert(table)`

Returns the table resulting from the inversion of key,value pairs of the given table argument.

```Lua
> t = { "a", "b", "c" }
> t_inv = table.invert(t)
> for i,v in pairs(t_inv) do print(i,v) end
a	1
c	3
b	2
```

#### `table = table.slice(t, ini, fin)`

Returns from the given table the slice of elements starting at `ini` and finishing at `fin`.

```Lua
> t = { 1, 2, 3, 4, 5, 6, 7, 8, 9 }
> print(unpack(table.slice(t, 2, 4)))
2	3	4
```

#### `key = table.search_key_from_value(table,value)`

This function searchs a value at the given table and returns its key. If the value is repeated
(obviously using different keys), any of the possible keys will be returned, but it is not
possible to determine which one.

```Lua
> print(table.search_key_from_value({ a=15, b=12 }, 12))
b
```

#### `whatever = table.reduce(table,function,initial_value)`

Equivalent to `reduce(function, initial_value, pairs(table))`.

#### `table = table.imap(table,function)`

Equivalent to `map(function, ipairs(table))`.

#### `table = table.map(table,function)`

Equivalent to `map(function, pairs(table))`.

#### `table = table.imap2(table,function)`

Equivalent to `map2(function, ipairs(table))`.

#### `table = function table.map2(table,function)`

Equivalent to `map2(function, pairs(table))`.

#### `table = table.ifilter(table,function)`

This functions traverses the given table as an array (using ipairs function), and returns
a new table which contains only the elements where the given function returns true. The function
is called passing the pair key,value as two arguments.

#### `table = table.filter(table,function)`

Idem as the previous one but for general tables (using pairs functions).

#### `table = table.join(t1,t2)`

Returns a table which is the concatenation of the two given tables.

```Lua
> t = table.join({1,2,3}, {10,11,12})
> print(table.concat(t, " "))
1 2 3 10 11 12
```

#### `table = table.deep_copy(table)`

Returns a table which is a deep copy of the Lua data-values contained at the given table, and a
shallow copy (copied by reference) of its C++ references.

#### `table = table.linearize(table)`

Converts an unsorted dictionary in an array, throwing away the keys. The
order of the array is not determined.

#### `string = table.tostring(table)`

This function converts the given table to a string which contains the table values, and which
could be loaded as a Lua chunk. It only works with tables which doesn't contain C++ references.

```Lua
> t = { 1, 2, a={ ["foo"] = "bar" } }
>  print(table.tostring(t))
{
[1]=1,[2]=2,["a"]=
{
["foo"]="bar"
}
}
```

#### `number,index = table.max(table)`

This function returns the maximum value and the index of the key which contains it. The table
is traversed using pairs function.

#### `number,index = table.min(table)`

This function returns the minimum value and the index of the key which contains it. The table
is traversed using pairs function.

#### `index = table.argmax(table)`

This function is equivalent to `table.max` returning only the index.

#### `index = table.argmin(table)`

This function is equivalent to `table.min` returning only the index.

### Io table extensions

#### `iterator = io.uncommented_lines( [filename] )`

Returns a function iterator which traverses the given filename (if not given, it uses `io.stdin`),
removing the lines which begins with `#` symbol.

```Lua
> for line io.uncommented_lines() do STUFF end
```

## April-ANN table stats

Package `stats` could be loaded via the standalone binary, or in Lua with
`require("aprilann.stats)`.

This table contains utilities for statistical purposes.

### Mean and variance class: `stats.mean_var`

This class is useful to compute mean and variance over a large number of elements in an efficient way,
following (this method)[http://www.johndcook.com/standard_deviation.html] to avoid instability.
This class has the following methods:

- `obj=stats.mean_var()` it is a constructor which builds an instance.
- `obj = obj:add(number)` a method for adds a number to the set. It returns the caller object.
- `obj = obj:add(iterator)` a method which adds the sequence of numbers returned by the
given iterator function. It returns the caller object.
- `obj = obj:add(table)` a method which adds all the elements of the given table (as array) to the set.
The elements could be numbers or functions. It returns the caller object.
- `mean,variance = obj:compute()` computes and returns the accumulated mean and variance from all the
calls to `add` method.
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

### Mutual information functions: `stats.MI`

Package `stats.MI` could be loaded via the standalone binary, or in Lua with
`require("aprilann.stats.MI)`.

The table `stats.MI` contains functions useful to compute the
[Mutual Information](http://en.wikipedia.org/wiki/Mutual_information) between matrices of data.
It has the following functions:

- `number = stats.MI.entropy(matrix, histogram, levels=256)` this function receives
three optional arguments. The first two are related to
the set of data from computing the entropy. One of them must be given,
the other must be `nil`. The third argument is by default 256, and is only useful if the `matrix` is given,
and indicates the number of levels for the histogram computation.
    - If the `matrix` argument is given, a histogram is computed to estimate the probability distribution
of the data, using the given number of `levels`, 256 by default.
    - If the `histogram` argument is given, the function takes this histogram as the source for the
probability distribution estimation.
- `MI,NMI = stats.MI.mutual_information(matrix1, matrix2, levels=256)` this function computes the amount
of information mutually shared by the given two matrices of data, using `levels` for the histogram
computation. The two matrices will be reinterpreted as a linear sequence of data, so the must have
exactly the same size, and is recommended both matrices to being a vector of data, so multi-dimensional
feature vectors are not allowed. The function returns the *Mutual Information*, and the *Normalized Mutual
Information*.

```Lua
> m1 = matrix(1,10):linear(1)
> m2 = matrix(1,10)
> m2:slice({1,1},{1,5}):linear(2)
> m2:slice({1,6},{1,5}):linear(2)
> print(m1)
 1          2          3          4          5          6          7          8          9          10        
# Matrix of size [1,10] in row_major [0x260dae0 data= 0x260dbc0]
> print(m2)
 2          3          4          5          6          2          3          4          5          6         
# Matrix of size [1,10] in row_major [0x260e280 data= 0x260de70]
> print(stats.MI.mutual_information(m1,m2))
2.321927794305	1.6989699041453
```

### `stats.confusion_matrix`

### `T,P,R = stats.iterative_pca{ X=matrix, K=number, ... }`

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

## Miscellaneous classes

Package `util` could be loaded via the standalone binary, or in Lua with
`require("aprilann.util)`.

### `util.stopwatch`

### `util.vector_uint`

### `util.vector_float`
