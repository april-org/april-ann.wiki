The *MAT-file format* belongs to Matlab software. We follow this
[documentation](http://www.mathworks.com/help/pdf_doc/matlab/matfile_format.pdf)
to implement this loader. Saving is not available.

Currently, only **Cell Arrays**, **Structures**, and **Numeric Matrices** could
be loaded, all of them only in **binary** format. Compression is allowed. All
the data must follow the guidelines described at the documentation.

## Test files

We use three test files (test1.mat, test2.mat, and test3.mat) produced by
the following Matlab commands:

### test 1

```
> x = [ -1.34187  -1.77726  -1.73478  ...
> -0.932328  0.59467  0.332692 ...
> ...
> ];
> save("test1.mat", "x")
```

### test 2

```
> A = [ 1 2 3; 4 5 6 ];
> B = [ 7 8 9; 10 11 12 ];
> C = { A, B };
> save("test2.mat", "C")
```

### test 3

```
> X.w = 1
> X.y = 2
> X.z = 3
> save("test3.mat", "X")
```

## Basic operations

The *MAT-file* could be loaded using the function `matlab.read`. This function
shows at the screen commented lines which indicates the kind of data loaded and
the name of the variables. All the Matlab variables will be allocated at a Lua
table, indexed by the name of the variable.

```Lua
> a_table = matlab.read("test1.mat", false) -- the false is optional
# Loading matrix float element: 	x
> print(a_table.x)
 1.34187    -1.77726    -1.73478    ...
-0.932328    0.59467     0.332692   ...
-0.254006   -2.86238     0.877438   ...
 ...         ...         ...        ...
```

It is possible to add an **optional boolean second argument** to `matlab.read`
indicating that the matrices (only float matrices) must be loaded in `col_major`
order. If not given, it is taken as `false`.

It is also possible to print all the info contained at the table using
the `print` or `tostring` functions. The following example shows
the `print` function for a *Cell Array*.

```Lua
> a_table = matlab.read("test2.mat")
# Loading cell array element:  	C   instance 0x2774c60 of matlab.cell_array
> print(a_table)
# Loading matrix float element: 	
# Loading matrix float element: 	
# name= 'C', type= table
# C [1,1]={
# name= nil, type= matrix
 1           2           3         
 4           5           6         
# Matrix of size [2,3] in row_major [0x27a0340 data= 0x26cf9c0]
# }
# C [1,2]={
# name= nil, type= matrix
 7           8           9         
 10          11          12        
# Matrix of size [2,3] in row_major [0x283c6a0 data= 0x26e4a40]
# }
```

## Loading matrices

When a *MAT-file* with MAT-matrix variables is loaded, every MAT-matrix is
converted to *April-ANN* `matrix` objects. Three special kind of matrices
are available for **double**, **int32** and **char** MAT-matrices.

### `matrixDouble`

`matrixDouble` is the type of matrices for double data loaded from MAT-files.
This kind of matrices don't accept mathematical operations, but yes structural
operations as `select`, `slice`, etc.

It is also possible to convert this matrix in an standard float `matrix` using
the method `to_float([false])`, which returns the same matrix but casting the
data to float. It receives an **optional boolean argument**, which indicates if
the resulting matrix will be in `col_major`. If not given, it is taken as
`false`.

```Lua
> m = matrixDouble(2,3,{1,2,3,4,5,6})
> print(m)
          1           2           3
          4           5           6
# MatrixDouble of size [2,3] [0x2512c70 data= 0x251ad70]
> print(m:to_float(true))
 1           2           3         
 4           5           6         
# Matrix of size [2,3] in col_major [0x25142b0 data= 0x251adf0]
```

### `matrixInt32`

`matrixInt32` is the type of matrices for integer data loaded from MAT-files.
This kind of matrices don't accept mathematical operations, but yes structural
operations as `select`, `slice`, etc.

It is also possible to convert this matrix in an standard float `matrix` using
the method `to_float([false])`, which returns the same matrix but casting the
data to float. It receives an **optional boolean argument**, which indicates if
the resulting matrix will be in `col_major`. If not given, it is taken as
`false`.

```Lua
> m = matrixInt32(2,3,{1,2,3,4,5,6})
> print(m)
          1           2           3
          4           5           6
# MatrixInt32 of size [2,3] [0x2512c70 data= 0x251ad70]
> print(m:to_float(true))
 1           2           3         
 4           5           6         
# Matrix of size [2,3] in col_major [0x25142b0 data= 0x251adf0]
```

### `matrixChar`

`matrixInt32` is the type of matrices for char data loaded from MAT-files.
This kind of matrices don't accept mathematical operations, but yes structural
operations as `select`, `slice`, etc.

Exists an special method, `to_string_table()`, which converts the matrix
in a table of strings, concatenating the chars in `row_major` order.

```Lua
> m = matrixChar(2,2, { "h","ola" })
> print(m)
[1,1] = h
[1,2] = o
[2,1] = l
[2,2] = a
# MatrixChar of size [2,2] [0x12c3310 data= 0x12c3410]
> print(unpack(m:to_string_table()))
ho	la
```

## Loading *Cell Arrays*

If any of the variables is a *Cell Array*, it becomes a Lua object (a table with
methamethods) which has the following methods:

- `table = c:dim()` returns a table with the size of each dimension of the array.

- `number = c:dim(number)` returns the size of the given dimension (starging in
  1)

- `element = c:get(p1,p2,...,pn)` returns the element at the position
  (p1,p2,...,pn), where element could be a `matrix`, `matrixChar`,
  `matrixInt32`, `cell_array`, or `structure`, depending on the class of data.


```Lua
> a_table = matlab.read("test2.mat")
# Loading cell array element:  	C   instance 0x2774c60 of matlab.cell_array
> print(a_table.C:get(1,1))
# Loading matrix float element: 	
 1           2           3         
 4           5           6         
# Matrix of size [2,3] in row_major [0x27a0340 data= 0x26cf9c0]
> print(a_table.C:get(1,2))
# Loading matrix float element: 	
 7           8           9         
 10          11          12        
# Matrix of size [2,3] in row_major [0x283c6a0 data= 0x26e4a40]
```

The following methods are for low-level access, which could be useful to do a loop over all the elements:

- `number = c:size()` returns the number of elements at the array.

- `element = c:raw_get(number)` returns the element at `row_major` sorted position `number`, being
number between `0` and `c:size()-1`. The number is the position of the element if all elements where
sorted as a continuous array.

- `table = c:compute_coords(number)` returns the coordinate position of a given raw position number.
As previous method, the number must be between `0` and `c:size()-1`.

```Lua
> a_table = matlab.read("test2.mat")
# Loading cell array element:  	C   instance 0x2774c60 of matlab.cell_array
> C = a_table.C
> for i=0,C:size()-1 do e=C:raw_get(i)print("COORDS",unpack(C:compute_coords(i)))print(e)end
# Loading matrix float element: 	
COORDS         1	1
 1           2           3         
 4           5           6         
# Matrix of size [2,3] in row_major [0x1904b20 data= 0x18c90f0]
# Loading matrix float element: 	
COORDS         1	2
 7           8           9         
 10          11          12        
# Matrix of size [2,3] in row_major [0x19054e0 data= 0x18caed0]
```

## Loading *Structures*

The *Structures* are transformed in Lua tables (as dictionaries), indexed by the
name of the fields, and as values the corresponding elements. As before, the
elements could be any kind of `matrix`, `cell_array`, or `structure`.

```Lua
> a_table = matlab.read("test3.mat")
# Loading structure element:  	X	y	instance 0xd99700 of matlab.tagged_element
# Loading matrix float element: 	
# Loading structure element:  	X	w	instance 0xd99660 of matlab.tagged_element
# Loading matrix float element: 	
# Loading structure element:  	X	z	instance 0xd99780 of matlab.tagged_element
# Loading matrix float element: 	
> print(a_table.X.y)
 2         
# Matrix of size [1,1] in row_major [0xd999c0 data= 0xd99690]
> print(a_table.X.w)
 1         
# Matrix of size [1,1] in row_major [0xd99b60 data= 0xd99c20]
> print(a_table.X.z)
 3         
# Matrix of size [1,1] in row_major [0xd99d30 data= 0xd99df0]
```