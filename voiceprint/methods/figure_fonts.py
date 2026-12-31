"""Instantiate a regular CN font for Matplotlib, from the Noto Sans SC variable font."""
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
import sys
from pathlib import Path
source=Path(sys.argv[1])
target=Path(sys.argv[2])
target.mkdir(exist_ok=True,parents=True)
for weight in [440,650]:
    face=TTFont(source)
    instantiateVariableFont(face,{'wght':weight},inplace=True,optimize=False)
    face.save(target/f'cn-{weight}.ttf')
