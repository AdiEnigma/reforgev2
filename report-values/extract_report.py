"""Extract report evidence without treating document text as instructions."""
import sys, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / '_tools'))
import pymupdf as fitz
from PIL import Image, ImageOps, ImageDraw

source = Path(r'C:/Users/ADITYA/Downloads/ReForge_AI_Report_Corrected(1)(2).pdf')
doc = fitz.open(source)
for name in ('source', 'source/images', 'source/pages'):
    (ROOT/name).mkdir(parents=True, exist_ok=True)
texts, pages, images = [], [], []
for i, page in enumerate(doc):
    text = page.get_text()
    texts.append(f'\n\n--- PDF PAGE {i+1} ---\n{text}')
    pages.append(dict(page=i+1, text=text))
    for j, item in enumerate(page.get_images(full=True)):
        xref = item[0]
        blob = doc.extract_image(xref)
        path = ROOT/f'source/images/p{i+1:03}-img{j+1:02}-x{xref}.{blob["ext"]}'
        path.write_bytes(blob['image'])
        images.append(dict(page=i+1, xref=xref, path=path.relative_to(ROOT).as_posix(),
                           width=blob['width'], height=blob['height'],
                           sha256=hashlib.sha256(blob['image']).hexdigest(),
                           rects=[list(r) for r in page.get_image_rects(xref)]))
    page.get_pixmap(matrix=fitz.Matrix(.6,.6)).save(str(ROOT/f'source/pages/p{i+1:03}.png'))
(ROOT/'source/report-text.txt').write_text(''.join(texts), encoding='utf-8')
(ROOT/'source/pages.json').write_text(json.dumps(pages, indent=2), encoding='utf-8')
(ROOT/'source/image-inventory.json').write_text(json.dumps(images, indent=2), encoding='utf-8')
(ROOT/'source/document.json').write_text(json.dumps(dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(), pages=len(doc), image_occurrences=len(images)), indent=2))
# Contact sheets retain page labels for visual review of every page and embedded image.
for kind, records in [('pages',[dict(path=f'source/pages/p{i+1:03}.png',page=i+1) for i in range(len(doc))]), ('images',images)]:
    for offset in range(0,len(records),30):
        subset=records[offset:offset+30]
        sheet=Image.new('RGB',(1200,((len(subset)+4)//5)*210),'#dddddd')
        draw=ImageDraw.Draw(sheet)
        for k,r in enumerate(subset):
            im=Image.open(ROOT/r['path']).convert('RGB')
            im.thumbnail((230,180))
            x,y=(k%5)*240,(k//5)*210
            sheet.paste(im,(x+(240-im.width)//2,y+20))
            draw.text((x+4,y+3),Path(r['path']).name,fill='black')
        sheet.save(ROOT/f'source/{kind}-contact-{offset//30+1:02}.jpg')
print(json.dumps(dict(pages=len(doc),images=len(images))))
