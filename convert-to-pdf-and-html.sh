#!/bin/bash
list=`for i in ??-*; do ls $i/??-*md; done`
echo $list
pandoc \
    --toc \
    --number-sections \
    -V documentclass=report \
    -V geometry:margin=1in \
    pdfhead.md $list license.md \
    -o WIKI.pdf

pandoc \
    --toc \
    --self-contained \
    --number-sections \
    --standalone \
    pdfhead.md $list license.md \
    -o WIKI.html
