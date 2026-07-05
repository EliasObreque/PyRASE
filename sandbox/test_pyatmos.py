"""
Created by Elias Obreque
Date: 05/06/2026
email: els.obrq@gmail.com
"""
import os
os.environ['ENABLE_IERS_LOAD'] = 'false'
from pyatmos import read_sw_nrlmsise00, nrlmsise00, jb2008

FILE_PATH = os.path.dirname(os.path.realpath(__file__))
sw_file = os.path.join(FILE_PATH, '../core', 'sw_data', 'SW-All.csv')

swdata = read_sw_nrlmsise00(sw_file)
print(swdata.shape)