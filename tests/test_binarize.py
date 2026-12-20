import numpy as np
from pdf_lighten import adaptive_binarize

def test_binarize_detects_dark_text():
    gray=np.full((101,101),255,dtype=np.uint8); gray[45:55,45:55]=0
    ink=adaptive_binarize(gray)
    assert ink[50,50]==1 and ink[0,0]==0
