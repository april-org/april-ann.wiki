The `dataset` table is a namespace and a Lua abstract class which adds an abstraction layer of set of patterns to the multi-dimensional matrices. It is also possible to do patterns pre-processing and, union and join operations of different datasets, an identity matrix dataset, and so on.

Every dataset implements following methods:

- `ds:numPatterns()`, it returns the number of patterns in the given `ds` dataset.
- `ds:patternSize()`, it returns the size of one pattern.
- `ds:getPattern(i)`, it receives a number between 1 and numPatterns(), and returns a table with the i-th pattern.
- `ds:putPattern(i,t)`, it receives a number between 1 and numPatterns(), and a table with patternSize() numbers, and overwrites the i-th pattern with the given table.
- `ds:patterns()`, an iterator function to use in Lua `for` statements: `for i,t in ds:patterns() do ... end`.
- `ds:mean()`, it returns the mean per each pattern component.
- `ds:mean_deviation()`, it returns the mean and standard deviation per each pattern component.
- `ds:min_max()`, it returns the minimum and maximum value of the dataset.
- `ds:normalize_mean_deviation()`, it receives two tables of patternSize length, the first with means, and the second with standard deviations, and the method normalizes the data substracting mean and dividing by
standard deviation.
- `ds:toMatrix()`, it returns a `matrix` object which contains all dataset patterns (numPatterns rows
and patternSize columns).

## `dataset.matrix`

This is the most important kind of dataset, allowing to create patterns moving a multi-dimensional window through a `matrix` object:

```Lua
xor_in = matrix(4,2, {0,0,
                      0,1,
                      1,0,
                      1,1})
xor_out = matrix(4, {0, 1, 1, 0})
-- by default, dataset.matrix traverses the matrix by rows
ds_xor_in  = dataset.matrix(xor_in)
ds_xor_out = dataset.matrix(xor_out)
```

For a given matrix with dimensions n1,n2,...,nk, by default the dataset contains
n1 number of patterns with size n2 x ... x nk. For a bidimensional matrix it is
a row-major order traversal. For a vector, it is the traversal of all its elements:

```Lua
> a = matrix(2, 2, {1,2,3,4})
> b = dataset.matrix(a)
> for i,j in b:patterns() do print(table.concat(j,",")) end
1,2
3,4
> a = matrix(2,2,2,{1,2,3,4,5,6,7,8})
> b = dataset.matrix(a)
> for i,j in b:patterns() do print(table.concat(j,",")) end
1,2,3,4
5,6,7,8
> a = matrix(4,{1,2,3,4})
> b = dataset.matrix(a)
> for i,j in b:patterns() do print(table.concat(j,",")) end
1
2
3
4
```

## `dataset.identity`

## `dataset.indexed`

## `dataset.join`

## `dataset.union`

## `dataset.slice`

## `dataset.contextualizer`

## `dataset.perturbation`

## `dataset.salt_noise`
