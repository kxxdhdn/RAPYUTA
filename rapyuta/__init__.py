# Licensed under a 3-clause BSD style license - see LICENSE

import sys
import os.path
import numpy as np

## Add rapyuta root to $PATH
rapyroot = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, rapyroot)

## Local
from .version import __version__, release_date
import utbox as UT

## rapyuta splash (logo + version)
f = open(rapyroot+'/lib/logo/rapyuta.txt', 'r')
lines = UT.streplace(f.readlines(),[('\n','')])
lines.append(
    "                          "
    f"Version {__version__} ({release_date})"
)
f.close()
width = 78
pad = int(np.floor(UT.term_width - width)/2)
UT.print_text(
    lines,color='Green',back_color='Black', weight='Bold', 
    bottom=1, pad=pad, width=width, blink=True
)
print('')

def version_control():
    '''
	Version control

    '''
    version = __version__
    if 'dev' in version:
        version = 'latest'
    else:
        version = f'v{__version__} ({release_date})'

    print(version)

def boost_rapyuta():
	'''
	Booster

	'''
	print("\nHouston, Tranquility Base here. The Eagle has landed.\n")

if __name__ == '__main__':
    
    boost_rapyuta()
