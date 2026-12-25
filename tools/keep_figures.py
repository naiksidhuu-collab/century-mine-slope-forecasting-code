"""Keep each figure on the same page as its caption: set keep-with-next on paragraphs that hold an image. Usage: python keep_figures.py file.docx"""
import sys, docx
d = docx.Document(sys.argv[1]); n = 0
for p in d.paragraphs:
    if p._p.xpath('.//w:drawing'): p.paragraph_format.keep_with_next = True; n += 1
d.save(sys.argv[1]); print(n, 'figure paragraphs kept with their captions')
