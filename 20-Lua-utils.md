List of utilities added to Lua for scripting purposes.

#### `april_list(table)`

#### `april_help(string)`

#### `class(classname, parentclass)`

#### `table = class_instance(obj, class, nil_safe)`

#### `boolean isa( object_instance, base_class_table )`

#### `april_dir(string)`

#### `april_print_script_header(arg,file)`

#### `table = map(func, iterator_func, ...)`

#### `table = map2(func, iterator_func, ...)`

#### `table = glob(...)`

#### `parallel_foreach(num_processes, list, func)`

#### `clrscr()`

#### `printf(...)`

#### `fprintf(file,...)`

#### `range(inf,sup,step)`

#### `number = math.round(number)`

#### `number = math.clamp(value,lower,upper)`

#### `mean,total = math.mean(t, ini=1, fin=#t)`

#### `stddev,total = math.std(t, ini=1, fin=#t)`

#### `string = string.truncate(str, columns, prefix)

#### `string = string.basename(path)`

#### `string = string.remove_extension(path)`

#### `string = string.get_extension(path)`

#### `string = string.get_path(path_with_filename, sep)`

#### `string = string.lines_of(string)`

#### `iterator = string.chars_of(s)`

#### `table = string.tokenize(str,sep=' \t')`

#### `table = string.tokenize_width(str,width=1)`

#### `string.join = table.concat`

#### `table.clear(table)`

#### `table.unpack_on(table, dest_table)`

#### `table = table.invert(table)`

#### `table = table.slice(t, ini, fin)`

#### `key = table.search_key_from_value(table,value)`

#### `table = table.imap(table,function)`

#### `table = table.map(table,function)`

#### `table = table.imap2(table,function)`

#### `table = function table.map2(table,function)`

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

#### `iterator = io.uncommented_lines(filename)`
