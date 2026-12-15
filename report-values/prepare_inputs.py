"""Freeze visually reviewed PDF image labels before model inference."""
from pathlib import Path
import json, hashlib
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'inputs'
OUT.mkdir(exist_ok=True)
records=[]
def add(name, source, category, box, group, kind='photograph', crop=None, counts=None, note=''):
    image=Image.open(ROOT/'source/images'/source).convert('RGB')
    if crop: image=image.crop(crop)
    image.save(OUT/(name+'.png'))
    records.append(dict(id=name,image='inputs/'+name+'.png',source='source/images/'+source,
        category=category,box=box,physical_group=group,kind=kind,crop=crop,
        visible_counts=counts or {},reference_note=note,
        sha256=hashlib.sha256((OUT/(name+'.png')).read_bytes()).hexdigest()))
    draw=ImageDraw.Draw(image); draw.rectangle(box,outline='red',width=2)
    image.save(OUT/(name+'-reference.jpg'))
add('p39-gear-upright','p039-img01-x123.jpeg','spur_gear',[23,79,160,218],'four-hole-gear',crop=(0,0,181,242),counts={'hole_count':4},note='Repeated scene in PDF page 52; approximate manual box.')
add('p39-gear-front','p039-img01-x123.jpeg','spur_gear',[62,73,146,166],'four-hole-gear',crop=(185,0,366,242),counts={'hole_count':4},note='Repeated scene in PDF page 49; approximate manual box.')
add('p39-gear-side','p039-img01-x123.jpeg','spur_gear',[80,59,106,222],'four-hole-gear',crop=(370,0,541,242),note='Narrow side view; tooth and hole counts not visually independently labelled.')
add('p49-gear-front','p049-img01-x151.jpeg','spur_gear',[150,226,449,523],'four-hole-gear',counts={'hole_count':4},note='Repeated scene of composite page 39 front view; approximate manual box.')
add('p52-gear-upright','p052-img01-x168.jpeg','spur_gear',[68,132,281,317],'four-hole-gear',counts={'hole_count':4},note='Repeated scene of composite page 39 upright view; approximate manual box.')
add('p53-bearing','p053-img01-x172.jpeg','bearing',[96,166,137,211],'bearing',note='Visible ball count not independently resolvable at embedded PDF resolution.')
add('p54-spur-gear','p054-img01-x176.jpeg','spur_gear',[65,163,143,244],'small-spur-gear',note='Old terminal tooth count is a prediction, not independent ground truth.')
for i in range(9):
    source=f'p051-img{i+1:02}-x{157+i}.png'
    im=Image.open(ROOT/'source/images'/source).convert('RGB')
    # Rendered geometry has a uniform background; box is reviewed below, not used in inference.
    import numpy as np
    a=np.asarray(im).astype(float)
    background=np.median(np.concatenate([a[0],a[-1],a[:,0],a[:,-1]]),axis=0)
    mask=np.linalg.norm(a-background,axis=2)>35
    y,x=np.where(mask)
    box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
    original=['flange']*3+['stepped_shaft']*3+['bearing']*3
    category='unknown' if original[i]=='stepped_shaft' else original[i]
    add(f'p51-render-{i+1:02}',source,category,box,f'old-render-{i+1}',kind='rendered_old_reconstruction',
        note=f'Old {original[i]} reconstruction image, not source RGB or reference CAD. Shaft maps to unknown in four-class scope. Background-derived box for diagnostic scoring only.')
data=dict(protocol='Labels and approximate image boxes visually reviewed before inference. No independent physical measurements, masks, total teeth, or CAD. Repeated scenes are not independent samples.',images=records)
(ROOT/'references.json').write_text(json.dumps(data,indent=2))
(ROOT/'references.sha256').write_text(hashlib.sha256((ROOT/'references.json').read_bytes()).hexdigest())
print(len(records),'inputs frozen')
