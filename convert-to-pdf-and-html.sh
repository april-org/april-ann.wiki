#!/bin/bash
list=`for i in ??-*; do ls $i/??-*md; done`
echo $list
pandoc \
    --toc \
    --toc-depth=2 \
    --number-sections \
    -V geometry:margin=1in \
    pdfhead.md $list license.md \
    --chapters \
    -o WIKI.pdf

pandoc \
    --toc \
    --toc-depth=2 \
    --self-contained \
    --number-sections \
    --standalone \
    pdfhead.md $list license.md \
    -o WIKI.html
