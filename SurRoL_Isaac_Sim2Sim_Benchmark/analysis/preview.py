from PIL import Image
from pathlib import Path as P
from zipfile import ZipFile
import re
base=P('reproducibility')
z=ZipFile(next(P('presentation').glob('*.pptx')))
for k in range(1,15):
 assert len(z.read('ppt/notesSlides/notesSlide%d.xml'%k))>600
for ix,files in enumerate([[base/('slide%d.png'%k) for k in range(14)],[x for x in base.glob('*.png') if not x.stem.startswith(('slide','pdf','mont'))]]):
 img=Image.new('RGB',(1080,210*((len(files)+2)//3)),'#ccc')
 for j,p in enumerate(files):
  im=Image.open(p);im.thumbnail((356,206));img.paste(im,(j%3*360,j//3*210))
 img.save(base/('mont%d.png'%ix))

