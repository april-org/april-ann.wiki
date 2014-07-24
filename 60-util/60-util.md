## Introduction

Package `util` could be loaded via the standalone binary, or in Lua with
`require("aprilann.util)`. This package is the most important and dangerous. It
extends standard Lua tables with new functionalities, and adds several utilities
at GLOBALs table.

List of utilities added to Lua for scripting purposes.

## APRIL-ANN Lua classes

APRIL-ANN adds to Lua Object-Oriented (OO) programming with simple hieritance. The following
functions allows to declare new classes, produce object instantiation, and so on.

- `methods,class_metatable=class(classname [, parentclass ] )`:
This function recieves a Lua string name (with dots if you want), and an optional parentclass table,
and creates the given table associated with classname string generating metatable and indexes for
interpret the given classname as an OO-class. It returns two tables, the first one must be the place
where object methods will be written, and the second one is the metatable of the class which will
be the place where define `__call` constructor method.
If you want to add methods to the metatable of the class instances, use the table
`classname.meta_instance`, but be careful, because the meta-method `__index` is reserved by
APRIL-ANN, if you overwrite it, the `class` won't work.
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

- `whatever = class_get(class_table, key_string)`
It returns the value associated with the given `key_string` in the given `class_table`. Normally,
the value will be a function, but it could be anything. This function only works with values associated
with class instances, not with static values in the `class_table`.

```Lua
> print(class_get(matrix, "sqrt"))
function: 0x4f7630
```

- `whatever = class_get_value_of_key(class_table, key_string)`
A synonym of previous method.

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
> old_value = class_get(matrix, "linear")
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

The `iterator` class is developed to provide an easy and natural interface with
previous and newer functions. The most important advantage is that `iterator`
class relies always in Lua iterators, so, it is **lazy** in the way that the
code is not executed *until* the iterator is *traversed*. `iterator` class is a
wrapper of Lua iterators.

The following methods returns an iterator object or a Lua iterator:

- `obj = iterator(Lua iterator)`: the constructor receives an iterator,
as for example the output of `ipairs` function, and returns an instance
of `iterator` class.

```Lua
> it = iterator(ipairs{ 1, 2, 3})
```

- `Lua iterator = obj:get()`: returns the current state of the underlying
Lua iterator.

- `Lua iterator = obj()`: the same as previous method.

```Lua
> it = iterator(ipairs{ 1, 2, 3})
> for k,v in it() do print(k,v) end
1	1
2	2
3	3
```

- `iterator = obj:map(func)`: this method is a wrapper of `iterable_map` function,
and returns an instance of `iterator` class.

```Lua
> it = iterator(ipairs{ 1, 2, 3}):map(function(k,v) return v*2 end)
> for v in it() do print(v) end
2
4
6
```

- `iterator = obj:filter(func)`: this method is a wrapper of `iterable_filter` function,
and returns an instance of `iterator` class.

```Lua
> it = iterator(range(1,50)):filter(function(n) return (n%10)==0 end)
> for v in it() do print(v) end
10
20
30
40
50
```

- `iterator = obj:field(...)`: this method receives a list of keys. It expects
  the underlying iterator to produce a list of tables.  It returns an iterator
  which filters all the tables in the list taken the values at given keys, and
  returns a flatten list of values.  There is an example below the following
  method.

- `iterator = obj:select(...)`: this method receives a list of numbers.  It
  returns an iterator which selects only the output variables produced by the
  iterator at the given position numbers.

```Lua
> layers = { { size=10 }, { size=100 } }
> iterator(ipairs(layers)):select(2):field("size"):apply(print)
10
100
```

- `iterator = obj:enumerate()`: enumerates the returned values, adding at first
  position a number.
 
```Lua
> iterator(pairs{ a=4, b=3 }):enumerate():apply(print)
1	a	4
2	b	3
```

- `iterator = obj:iterate(func)`: this method is an specialization of `map`
method for applying Lua iterator functions to each element of `obj`. The given
`func` is expected to return an iterator over the given element. It is useful to
do things like word counting:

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

- `iterator = obj:call(funcname, ...)`: this method is a map over all the
  values by calling the method `funcname` (a string) using the given arguments.
  Because it is a method, the first argument of `funcname` will be each iterator
  value.

```Lua
> for k in iterator(ipairs({ "h", "w" })):select(2):call("toupper"):get() do
    print(k)
  end
H
W
```

The following methods are **finalizers**, so, they return
a value, not an iterator:

- `whatever = obj:reduce(func, initial_value)`: this method is a wrapper of
  `reduce` function.
  
```Lua
> = iterator(range(1,50)):reduce(function(acc,a) return acc+a end, 0)
1275
> = iterator(range(1,50)):reduce(math.add(), 0)
1275
```

- `obj:apply(func)`: this method is a wrapper of `apply` function.

```Lua
> iterator(range(1,50)):filter(function(n) return (n%10)==0 end):apply(print)
10
20
30
40
50
```

- `string = obj:concat(sep1,sep2)`: concats all the elements using `sep1` and
`sep2` strings.  `sep1` is used to concat the elements of one iterator
call. `sep2` is used to concat the elements between different iterations. By
default, empty string will be used when `sep1` and `sep2` are `nil`. If only
`sep1` is given, therefore `sep2=sep1`.

```Lua
> = iterator(range(1,50)):filter(function(n) return (n%10)==0 end):concat(" ")
10 20 30 40 50
```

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

Using objects of this class, it is possible to produce code like this:

```Lua
-- This example computes the dot product of two array tables. math.mul and math.sum are
-- auxiliary functions implemented in APRIL-ANN for the fast development of reductions.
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

#### `april_help(obj)`

Shows the documentation of the object given as argument. If the object is a
class, you can access to instance methods by using `..` operator:

```
> -- using .. operator to access instance method get_state_table
> april_help(trainable.train_holdout_validation.."get_state_table")
method  Returns the state table of the training

description: Returns the state table of the training

outputs:
	             best Best trained model
	       best_epoch Best epoch
	   best_val_error Best epoch validation loss
	    current_epoch Current epoch
	             last Last trained model
	      train_error Train loss
	 validation_error Validation loss

> -- showing help of the given class
> april_help(trainable.train_holdout_validation)
ID: trainable.train_holdout_validation
class  Training class using holdout validation

description: This training class defines a train_func which follows a training
             schedule based on validation error or in number of epochs. Method
             execute receives a function which trains one epoch and returns the
             trainer object, the training loss and the validation loss. This
             method returns true in case the training continues, or false if the
             stop criterion is true.

...
```

#### `april_dir(string)`

This is a the same has `april_help`, but less verbose.

#### `luatype(whatever)`

The original `type` function is replaced by APRIL-ANN with a new function which returns the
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

#### `parallel_foreach(num_processes, array or number, func [, serializer ] )`

Executes a function over the given array table or the given number of
repetitions, but forking the calling process in `num_processes`, improving the
performance of the operation. **NOTE** that the parallelization is performed
forking the caller process, so all child processes could access to the memory
variables assigned and allocated before the fork, but they **don't share** the
memory. This function is useful to execute works which produces its results to a
external storage (not in memory).

```Lua
> t = map(function(v)return v end, 10)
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
> ret = parallel_foreach(2, 10, function(value) return value*100 end,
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

#### `number or function = math.add( [ a [,b ] ] )`

The returning value depends in the number of arguments:

- `math.add()`: returns a function which receives two arguments and computes its
  addition.
  
- `math.add(a)`: returns a function which receives one argument and computes its
  addition with `a`

- `math.add(nil,b)`: forbidden.
  
- `math.add(a,b)`: returns the result of `a+b`.

```Lua
> = math.add(2,3)
5
> f = math.add()
> = f(2,3)
5
> f = math.add(2)
> f(3)
5
```

#### `number or function = math.sub( a | nil , b | nil )`

The returning value depends in the number of arguments:

- `math.sub()`: returns a function which receives two arguments and computes its
  substraction.
  
- `math.sub(a)`: returns a function which receives the number `n` and computes 
 `a-n`.

- `math.sub(nil,b)`: returns a function which receives the number `n` and computes 
 `n-b`.
  
- `math.sub(a,b)`: returns the result of `a-b`.

```Lua
> = math.sub(2,3)
-1
> f = math.sub()
> = f(2,3)
-1
> f = math.sub(2)
> f(3)
-1
> f = math.sub(nil, 3)
> f(2)
-1
```

#### `number or function = math.mul( [ a [,b ] ] )`

The returning value depends in the number of arguments:

- `math.mul()`: returns a function which receives two arguments and computes its
  multiplication.
  
- `math.mul(a)`: returns a function which receives one argument and computes its
  multiplication with `a`

- `math.mul(nil,b)`: forbidden.
  
- `math.mul(a,b)`: returns the result of `a*b`.

```Lua
> = math.mul(2,3)
6
> f = math.mul()
> = f(2,3)
6
> f = math.mul(2)
> f(3)
6
```

#### `number or function = math.div( a | nil, b | nil )`

The returning value depends in the number of arguments:

- `math.div()`: returns a function which receives two arguments and computes its
  division.
  
- `math.div(a)`: returns a function which receives the number `n` and computes 
 `a/n`.

- `math.div(nil,b)`: returns a function which receives the number `n` and computes 
 `n/b`.
  
- `math.div(a,b)`: returns the result of `a/b`.

```Lua
> = math.div(2,3)
0.66666666666667
> f = math.div()
> = f(2,3)
0.66666666666667
> f = math.div(2)
> f(3)
0.66666666666667
> f = math.div(nil, 3)
> f(2)
0.66666666666667
```

#### `number or function = math.eq( [ a [,b ] ] )`

The returning value depends in the number of arguments:

- `math.eq()`: returns a function which receives two arguments and computes its
  equality function.
  
- `math.eq(a)`: returns a function which receives one argument and computes its
  equality with `a`

- `math.eq(nil,b)`: forbidden.
  
- `math.eq(a,b)`: returns the result of `a==b`.

#### `number or function = math.lt( a | nil, b | nil )`

The returning value depends in the number of arguments:

- `math.lt()`: returns a function which receives two arguments and computes its
  less than inequality.
  
- `math.lt(a)`: returns a function which receives the number `n` and computes 
 `a<n`.

- `math.lt(nil,b)`: returns a function which receives the number `n` and computes 
 `n<b`.
  
- `math.lt(a,b)`: returns the result of `a<b`.

#### `number or function = math.le( a | nil, b | nil )`

The returning value depends in the number of arguments:

- `math.le()`: returns a function which receives two arguments and computes its
  less than or equal inequality.
  
- `math.le(a)`: returns a function which receives the number `n` and computes 
 `a<=n`.

- `math.le(nil,b)`: returns a function which receives the number `n` and computes 
 `n<=b`.
  
- `math.le(a,b)`: returns the result of `a<=b`.

#### `number or function = math.gt( a | nil, b | nil )`

The returning value depends in the number of arguments:

- `math.gt()`: returns a function which receives two arguments and computes its
  greater than inequality.
  
- `math.gt(a)`: returns a function which receives the number `n` and computes 
 `a>n`.

- `math.gt(nil,b)`: returns a function which receives the number `n` and computes 
 `n>b`.
  
- `math.gt(a,b)`: returns the result of `a>b`.

#### `number or function = math.le( a | nil, b | nil )`

The returning value depends in the number of arguments:

- `math.ge()`: returns a function which receives two arguments and computes its
  greater than or equal inequality.
  
- `math.ge(a)`: returns a function which receives the number `n` and computes 
 `a>=n`.

- `math.ge(nil,b)`: returns a function which receives the number `n` and computes 
 `n>=b`.
  
- `math.ge(a,b)`: returns the result of `a>=b`.

#### `number or function = math.land( [ a [,b ] ] )`

The returning value depends in the number of arguments:

- `math.land()`: returns a function which receives two arguments and computes its
  and function.
  
- `math.land(a)`: returns a function which receives one argument and computes its
  and with `a`

- `math.land(nil,b)`: forbidden.
  
- `math.land(a,b)`: returns the result of `a and b`.

#### `number or function = math.lor( [ a [,b ] ] )`

The returning value depends in the number of arguments:

- `math.lor()`: returns a function which receives two arguments and computes its
  or function.
  
- `math.lor(a)`: returns a function which receives one argument and computes its
  or with `a`

- `math.lor(nil,b)`: forbidden.
  
- `math.lor(a,b)`: returns the result of `a or b`.

#### `number or function = math.lnot( [ a ] )`

The returning value depends in the number of arguments:

- `math.lnot()`: returns a function which receives one argument and computes its
  not function.
  
- `math.lnot(a)`: returns the result of `not a`.

#### `number = math.round(number)`

Returns the rounding integer number for the given real number.

```Lua
> = math.round(4/3)
1
```

#### `number = math.clamp(value,lower,upper)`

Clamp the given value to be between [lower,upper], if it is out of the range, it is forced to
be at the limit.

```Lua
> print(math.clamp(15,3,6), math.clamp(0,3,6), math.clamp(4,3,6))
6        3        4
```

#### `mean,total = math.mean(t, ini=1, fin=#t)`

Computes the mean, and returns the mean and the sum of all the elements of the
given table `t` (an array).

#### `stddev,total = math.std(t, ini=1, fin=#t)`

Computes the stddev, and returns the stddev and the sum of all the elements of
the given table `t` (an array).

#### `median = math.median(t, ini=1, fin=#t)`

Computes and returns the median of the given table `t` (an array). The table
needs to be sorted.

### String table extensions

#### Operator `%`

Inspired in penlight library, a Python-like operator `%` has been defined. It allows
to produce formatted strings, and implements map-like substitutions:

```Lua
> = "$obj1 = %.4f\n$obj2 = %.4f" % {20.4, 12.36, obj1="cat", obj2="dog"}
cat = 20.4000
dog = 12.3600
```

#### `string = str:truncate(columns, prefix)`

#### `string = path:basename()`

Returns the basename (the last filename) of a given path.

```Lua
> print(("/a/path/to/my/file.txt"):basename())
file.txt
```

#### `string,string = path:remove_extension()`

Removes the extension of the filename in the given path, and returns the path without the extension
and the extension string.

```Lua
> print(("/a/path/to/my/file.txt"):remove_extension())
/a/path/to/my/file	txt
```

#### `string = path:get_extension()`

Returns only the extension of the given path string.

```Lua
> print(("/a/path/to/my/file.txt"):get_extension())
txt
```

#### `string = path_with_filename:get_path(sep)`

Returns the path, removing the basename.

```Lua
> print(("/a/path/to/my/file.txt"):get_path())
/a/path/to/my/
```

#### `string = str:lines_of()`

Returns an iterator function which traverses the given string splited by newline character.

```Lua
> for line in ("one\ntwo"):lines_of() do print(line) end
one
two
```

#### `iterator = str:chars_of()`

Returns an iterator function which traverses the given string splited by chars.

```Lua
> for i,ch in ("one two"):chars_of() do print(i,ch) end
1	o
2	n
3	e
4	 
5	t
6	w
7	o
```

#### `table = str:tokenize(sep=' \t\n\r')`

Returns a table with the string tokenized using the given `sep` set of characters.

```Lua
> for i,token in ipairs((" one\ntwo\tthree four"):tokenize("\t\n ")) do print(i,token) end
1	one
2	two
3	three
4	four
> for i,token in ipairs(string.tokenize(" one\ntwo\tthree four", "\n ")) do print(i,token) end
1	one
2	two	three
3	four
```

#### `table = str:tokenize_width(width=1)`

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

## Miscellaneous classes

### `util.stopwatch`

### `util.vector_uint`

### `util.vector_float`
