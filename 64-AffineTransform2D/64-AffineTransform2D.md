## Introduction

This package is avaialable as `require("aprilann.AffineTransform2D")`.

## `AffineTransform2D` class


### Constructor

```Lua
> AffineTransform2D()
> AffineTransform2D(matrix)
```

### `obj = obj:accumulate(other)`

### `obj = obj:rotate(angle [, center_x, center_y ])`

### `obj = obj:scale(sx, sy)`

### `obj = obj:translate(x, y)`

### `obj = obj:shear(angle_x, angle_y)`

### `dstx,dsty = obj:transform(x, y)`
