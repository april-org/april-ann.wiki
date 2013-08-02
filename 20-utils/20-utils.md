List of utilities added to Lua for scripting purposes.

## Functions

### Basic functions

#### `april_list(table)`

This function is this piece of code: `for i,v in pairs(table) do print(i,v) end`

#### `april_help(string)`

Shows the documentation of the class, method, function, or table, given its Lua string name.

#### `april_dir(string)`

This is a the same has `april_help`, but less verbose.

#### `class(classname [, parentclass ] )`

This method recieves a Lua string name (with dots if you want), and an optional parentclass table,
and crates the given table associated with classname string generating metatable and indexes for
interpret the given classname as a OO-class:

```Lua
> class("mytable.myclass") -- mytable.myclass is now a Class
> -- this is the constructor of myclass
> function mytable.myclass:__call() return class_instance({}, self) end
> myobject = mytable.myclass() -- an instance of previous class
```

#### `table = class_instance(table, class_table [, nil_safe ])`

This function receives a table, a class table, and an optional nil_safe boolean, and
sets the metatable of the given table to be an instance of the given class_table.

```Lua
> obj = class_instance(obj, mytable.myclass)
```

#### `boolean = isa( object_instance_table, base_class_table )`

This function returns true if the given object_instance_table is a actually an instance of
base_class_table.

```Lua
> print( isa( obj, mytable.myclass ))
true
> print( isa( {}, mytable.myclass ))
false
```

#### `april_print_script_header(arg, file=stdout)`

This function writes at the given file (or stdout if not given) the given arg table (normally the arg received by the script), besides information about the HOST where the script is executed and the
current DATETIME:

```Lua
> april_print_script_header({ [0]="hello" })
# HOST:	 django
# DATE:	 dv jul  5 14:16:53 CEST 2013
# CMD: 	 hello 
```

#### `whatever = reduce(function, initial_value, iterator_func)`

```Lua
> value = reduce(math.min, INFINITY, ipairs({4, 2, 1, 10}))
> print(value)
1
> value = reduce(function(acc,v) return acc*2+v end, 0, string.gmatch("01101", "." ))
> print(value)
13
```

#### `apply(func, iterator_func)`

Applies a function to all the elements returned by the iterator function. The function
is called passing the pair key,value returned by the iterator. If only one of them is present,
the other will be `nil`.

```Lua
> t = { "a", "c", 3, 2 }
> apply(function(i,v) print(i,v) end, ipairs(t))
1	a
2	c
3	3
4	2
```

#### `table = map(func, iterator_func)`

Returns a table which is the result of apply the given function over
all the items of the given iterator function.

```Lua
> tmapped = map(function(v) return v*2 end, ipairs({1, 2, 3, 4}))
> print(table.concat(tmapped, " "))
2 4 6 8
```

#### `table = map2(func, iterator_func)`

The same as the previous, but given the function the pair key,value.

```Lua
> tmapped = map2(function(k,v) return k+v*2 end, ipairs({1, 2, 3, 4}))
> print(table.concat(tmapped, " "))
3 6 9 12
```

#### `table = glob(...)`

#### `parallel_foreach(num_processes, list, func)`

#### `clrscr()`

#### `printf(...)`

#### `fprintf(file,...)`

#### `range(inf,sup,step)`

#### `util.omp_set_num_threads(number)`

#### `number = util.omp_get_num_threads()`

### Math table extensions

#### `number = math.round(number)`

#### `number = math.clamp(value,lower,upper)`

#### `mean,total = math.mean(t, ini=1, fin=#t)`

#### `stddev,total = math.std(t, ini=1, fin=#t)`

### String table extensions

#### `string = string.truncate(str, columns, prefix)`

#### `string = string.basename(path)`

#### `string = string.remove_extension(path)`

#### `string = string.get_extension(path)`

#### `string = string.get_path(path_with_filename, sep)`

#### `string = string.lines_of(string)`

#### `iterator = string.chars_of(s)`

#### `table = string.tokenize(str,sep=' \t')`

#### `table = string.tokenize_width(str,width=1)`

#### `string.join = table.concat`

### Table table extensions

#### `table.clear(table)`

#### `table.unpack_on(table, dest_table)`

#### `table = table.invert(table)`

#### `table = table.slice(t, ini, fin)`

#### `key = table.search_key_from_value(table,value)`

#### `whatever = table.reduce(table,function,initial_value)`

#### `table = table.imap(table,function)`

Equivalent to `map(function, ipairs(table))`.

#### `table = table.map(table,function)`

Equivalent to `map(function, pairs(table))`.

#### `table = table.imap2(table,function)`

Equivalent to `map2(function, ipairs(table))`.

#### `table = function table.map2(table,function)`

Equivalent to `map2(function, pairs(table))`.

#### `table = table.ifilter(table,function)`

#### `table = function table.filter(table,function)`
      
#### `table = table.join(t1,t2)`

#### `table = table.deep_copy(table)`

#### `table = table.linearize(table)`

#### `string = table.tostring(table)`

#### `number,index = table.max(table)`

#### `number,index = table.min(table)`

#### `index = table.argmax(table)`

#### `index = table.argmin(table)`

### Io table extensions

#### `iterator = io.uncommented_lines(filename)`

## Classes

### `random`

### `util.stopwatch`

### `util.vector_uint`

### `util.vector_float`

### `stats.mean_var`

### `stats.mean_var`

### `stats.confusion_matrix`