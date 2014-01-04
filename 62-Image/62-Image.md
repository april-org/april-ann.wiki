## Introduction

This package is available with `require("aprilann.Image")`.

Two globals are declared in this package: `Image` and `ImageRGB`.

## `Image` class

The `Image` class allows to work with gray-scale images. Every image contains
an underlying `matrix` instance (floats).

### Constructor: `img = Image(matrix)`

The constructor receives a `matrix` where the image is contained. This matrix
must be **simple**, that is, contiguous in memory, and in `row_major`. Given a
matrix with data, it is possible to load an `Image` with:

```Lua
> m = matrix(100,100)
> -- make a gradient
> for sw in m:sliding_window():iterate() do sw:linear():adjust_range(0,1) end
> -- constructor for Image
> img = Image(m)
> = img
instance 0x9e4f20 of Image
> -- you can see the image writing it with ImageIO
> ImageIO.write(img, "gradient.png")
```

### `Image = img:crop(string)`

This method allows to select a portion of an `Image`, and returns a new instance
which **references** the given portion. The crop is given by using a string
(like in *convert* command), with the following format:
`<width>x<height>{+-}<x>{+-}<y>`.

```Lua
> img2 = img:crop("20x20+10+10")
```

### `Image = img:crop(width, height, offsetx, offsety)`

Similar to previous one, but given the crop using four arguments.

```Lua
> img2 = img:crop(20, 20, 10, 10)
```

### `matrix = img:matrix()`

This method returns the underlying `matrix`.

```Lua
> m2 = img:matrix()
> = m2
...
# Matrix of size [100,100] in row_major [0xc552a0 data= 0xc54e70]
> = m -- the matrix references the original
...
# Matrix of size [100,100] in row_major [0xc552a0 data= 0xc54e70]
```

### `width,height,offsetx,offsety = img:geometry()`

This method returns the geometry information of the image.

```Lua
> = img2:geometry()
20	20	10	10
```

### `number = img:getpixel(x,y)`

This method returns the given position (x,y) pixel value.

### `img:putpixel(x,y,number)`

This method assigns the given value at the given (x,y) pixel position.

### `Image = img:clone()`

This method returns a **deep-copy** of the caller object.

### `matrix = img:projection_h()`

This method returns the horizontal projection of the caller object.

### `matrix = img:projection_v()`

This method returns the vertical projection of the caller object.

### `Image = img:shear_h(angle, [, units="rad" [, WHITE=0.0 ] ] )

This method returns an `Image` which is a
[shear transformation](https://en.wikipedia.org/wiki/Shear_mapping) with the
given `angle`. Optionally, a **second argument** could be given indicating with
the string `rad`, `deg` or `grad` the angle unit, by default it is `rad`. The
**thrird argument** is also optional, and it indicates which pixel value is
taken as white color, by default is `0.0`.

```Lua
> img_sh = img:shear_h(0.1)
> ImageIO.write(img_sh, "sheared.png")
```

### `img:shear_h_inplace(angle, [, units="rad" [, WHITE=0.0 ] ] )`

This method applies the same transformation as the `img:shear_h(...)`, but
instead of returning a new `Image`, the transformation is performed
**in-place**.

### `w,h,x,y = img:min_bounding_box(threshold)`

This method returns the bounding box of the caller object, using `threshold`
for deciding when a value is considered as background or not.

### `img:copy(Image, dest_x, dest_y)`

This method copies the given `Image` in the given (dest_x,dest_y) position
of the caller object.

### `Image = img:substract(Image)`

This method applies image substraction.

### `ìmg:threshold(low, high)`

This method transforms **in-place** the caller object with the given
range for black/white thresholding.

### `Image = img:rotate90cw(param)`

This method returns a new `Image` which is a rotation of 90º in clock-wise
direction (if `param=1`) or in counter-clock-wise (if `param=-1`) of the
caller object.

### `Image = img:invert_colors()` 

This method returns an image with the colors inverted.

### `Image = img:remove_blank_coluns()`

### `Image = img:add_rows(top, bottom, value)`

### `Image = img:convolution5x5(table [, default_value ])`

### `Image = img:resize(x,y)`

### `Image,x,y = img:affine_transform(AffineTransform2D, default_value)`

### `ImageRGB = img:to_RGB()`

### `matrix = img:comb_lineal_forward(x, y, w, h, w2, h2, LinearCombConFloat)`
