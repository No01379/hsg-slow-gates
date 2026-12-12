import re, os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

GREEK = {r'\alpha':'α',r'\beta':'β',r'\gamma':'γ',r'\delta':'δ',r'\Delta':'Δ',r'\epsilon':'ε',
         r'\varepsilon':'ε',r'\theta':'θ',r'\lambda':'λ',r'\mu':'μ',r'\pi':'π',r'\rho':'ρ',
         r'\sigma':'σ',r'\tau':'τ',r'\phi':'φ',r'\varphi':'φ',r'\omega':'ω',r'\Sigma':'Σ'}
OPS = {r'\odot':'⊙',r'\otimes':'⊗',r'\cdot':'·',r'\times':'×',r'\le':'≤',r'\leq':'≤',
       r'\ge':'≥',r'\geq':'≥',r'\ne':'≠',r'\neq':'≠',r'\in':'∈',r'\to':'→',r'\mapsto':'↦',
       r'\approx':'≈',r'\ldots':'…',r'\dots':'…',r'\infty':'∞',r'\partial':'∂',r'\circ':'∘',
       r'\ll':'≪',r'\gg':'≫',r'\pm':'±',r'\arg\max':'argmax',r'\arg\min':'argmin',r'\min':'min',r'\max':'max',r'\ln':'ln',r'\log':'log',
       r'\exp':'exp',r'\quad':'  ',r'\qquad':'    ',r'\sqrt':'√',r'\sum':'Σ',r'\prod':'∏',
       r'\equiv':'≡',r'\sim':'∼',r'\simeq':'≃',r'\propto':'∝',r'\subset':'⊂',r'\subseteq':'⊆',
       r'\cup':'∪',r'\cap':'∩',r'\emptyset':'∅',r'\forall':'∀',r'\exists':'∃',r'\mid':'|',
       r'\Vert':'‖',r'\|':'‖',r'\langle':'⟨',r'\rangle':'⟩',r'\nabla':'∇',r'\perp':'⊥',
       r'\leftarrow':'←',r'\rightarrow':'→',r'\Rightarrow':'⇒',r'\Leftrightarrow':'⇔',
       r'\mathbf':'',r'\mathcal':'',r'\hat':'',r'\bar':'',r'\tilde':'',r'\mathrm':'',
       r'\prime':'′',r'\ast':'∗',r'\star':'⋆',r'\ell':'ℓ',r'\hbar':'ℏ'}

def tex2uni(s):
    s=s.strip()
    s=s.replace(r'\{','\x01').replace(r'\}','\x02')
    if s.startswith('$'): s=s[1:]
    if s.endswith('$'): s=s[:-1]
    # 先清掉间距与定界命令（避免 \le 吃掉 \left 的前两个字符）
    s=s.replace(r'\leftarrow','←').replace(r'\rightarrow','→').replace(r'\Leftarrow','⇐').replace(r'\Rightarrow','⇒')
    s=re.sub(r'\\\\\[\d*\.?\d*pt\]',' ',s)
    for cmd in [r'\left',r'\right',r'\!',r'\,',r'\;',r'\:',r'\quad',r'\qquad',r'\displaystyle']:
        s=s.replace(cmd,' ')
    # cases 环境
    m=re.search(r'\\begin\{cases\}(.*?)\\end\{cases\}', s, re.S)
    if m:
        body=m.group(1)
        body=re.sub(r'\\\\\s*\[[^\]]*\]',' ',body)
        rows=[r.strip() for r in body.split(r'\\') if r.strip()]
        out=[]
        for r in rows:
            r=re.sub(r'^\s*\[[^\]]*\]\s*','',r)
            if '&' in r:
                val,cond=r.split('&',1); out.append(f"{val.strip()} if {cond.strip().rstrip(',')} ")
            else: out.append(r.rstrip(','))
        s=s[:m.start()]+'; '.join(out)+s[m.end():]
    s=re.sub(r'\\mathrm\{([^{}]*)\}',r'\1',s)
    s=re.sub(r'\\text\{([^{}]*)\}',r'\1',s)
    s=re.sub(r'\\mathbb\{([^{}]*)\}',r'\1',s)
    s=re.sub(r'\\operatorname\{([^{}]*)\}',r'\1',s)
    for k,v in sorted({**OPS,**GREEK}.items(),key=lambda x:-len(x[0])): s=s.replace(k,v)
    for _ in range(4):
        s=re.sub(r'_\{([^{}]*)\}',r'_\1',s)
        s=re.sub(r'\^\{([^{}]*)\}',r'^\1',s)
        s=re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}',r'(\1)/(\2)',s)
        s=re.sub(r'\\dfrac\{([^{}]*)\}\{([^{}]*)\}',r'(\1)/(\2)',s)
    s=re.sub(r'\\tfrac\{([^{}]*)\}\{([^{}]*)\}',r'(\1)/(\2)',s)
    s=re.sub(r'_\{([^{}]*)\}',r'_\1',s); s=re.sub(r'\^\{([^{}]*)\}',r'^\1',s)
    s=re.sub(r'\\[a-zA-Z]+','',s)
    s=s.replace('{','').replace('}','').replace('\\','')
    s=s.replace('`','')
    s=re.sub(r'\s+',' ',s)
    return s.replace('\x01','{').replace('\x02','}').strip()

def add_inline(p, text, bold=False, italic=False):
    """支持 **粗体**、*斜体*、$公式$ 的嵌套。"""
    text = text.replace('`', '')
    for part in re.split(r'(\*\*.+?\*\*)', text):
        if not part: continue
        if part.startswith('**') and part.endswith('**') and len(part) > 4:
            add_inline(p, part[2:-2], bold=True, italic=italic); continue
        for tk in re.split(r'(\$[^$]+\$|\*[^*]+\*)', part):
            if not tk: continue
            if tk.startswith('$') and tk.endswith('$') and len(tk) > 2:
                mm=re.fullmatch(r'\$\^\{(.+)\}\$', tk)
                if mm:
                    r = p.add_run(mm.group(1)); r.font.superscript = True; r.bold = bold
                else:
                    r = p.add_run(tex2uni(tk)); r.italic = True; r.bold = bold
            elif tk.startswith('*') and tk.endswith('*') and len(tk) > 2:
                add_inline(p, tk[1:-1], bold=bold, italic=True)
            else:
                for seg in re.split(r'(\^[A-Za-z0-9,*]+)', tk):
                    if not seg: continue
                    if seg.startswith('^') and len(seg) > 1:
                        r = p.add_run(seg[1:]); r.font.superscript = True
                        r.bold = bold; r.italic = italic
                    else:
                        r = p.add_run(seg); r.bold = bold; r.italic = italic

doc=Document()
st=doc.styles['Normal']; st.font.name='Calibri'; st.font.size=Pt(10.5)
st.paragraph_format.space_after=Pt(6); st.paragraph_format.line_spacing=1.15
for sec in doc.sections:
    sec.left_margin=sec.right_margin=Cm(2.2); sec.top_margin=sec.bottom_margin=Cm(2.0)

import sys
src=sys.argv[1] if len(sys.argv)>1 else 'MANUSCRIPT_merged.md'
lines=open(src).read().split('\n')
i=0
while i<len(lines):
    ln=lines[i]; s=ln.strip()
    if not s: i+=1; continue
    if s=='---': i+=1; continue
    # 标题
    m=re.match(r'^(#{1,4})\s+(.*)',s)
    if m:
        lvl=len(m.group(1)); txt=m.group(2)
        if lvl==1:
            h=doc.add_heading('',level=0); add_inline(h,txt)
            for r in h.runs: r.font.size=Pt(16)
        else:
            h=doc.add_heading('',level=min(lvl-1,4)); add_inline(h,txt)
        i+=1; continue
    # 公式块
    if s=='$$':
        buf=[]; i+=1
        while i<len(lines) and lines[i].strip()!='$$':
            buf.append(lines[i]); i+=1
        i+=1
        raw=' '.join(buf)
        tag=re.search(r'\\tag\{([0-9a-zA-Z]+)\}',raw)
        body=re.sub(r'\\tag\{[0-9a-zA-Z]+\}','',raw)
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        r=p.add_run(tex2uni(body)); r.italic=True; r.font.size=Pt(11)
        if tag: p.add_run('    (%s)'%tag.group(1))
        continue
    # 图片
    m=re.match(r'!\[Figure (\d+)\]\(([^)]+)\)',s)
    if m:
        path=m.group(2)
        if os.path.exists(path):
            p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(path,width=Cm(15.5))
        i+=1; continue
    # 表格
    if s.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].strip().startswith('|'):
            rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')]); i+=1
        rows=[r for r in rows if not all(re.fullmatch(r':?-{2,}:?',c) or c=='' for c in r)]
        if rows:
            ncol=max(len(r) for r in rows)
            t=doc.add_table(rows=0,cols=ncol); t.style='Light Grid Accent 1'; t.alignment=WD_TABLE_ALIGNMENT.CENTER
            for ri,row in enumerate(rows):
                cells=t.add_row().cells
                for ci in range(ncol):
                    txt=row[ci] if ci<len(row) else ''
                    pr=cells[ci].paragraphs[0]
                    add_inline(pr,txt,bold=(ri==0))
                    for r in pr.runs: r.font.size=Pt(9)
        continue
    # 引用块
    if s.startswith('>'):
        inner=s.lstrip('> ').strip()
        if inner.startswith('$$') and inner.endswith('$$'):
            raw=inner.strip('$')
            tag=re.search(r'\\tag\{([0-9a-zA-Z]+)\}',raw)
            body=re.sub(r'\\tag\{[0-9a-zA-Z]+\}','',raw)
            p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.left_indent=Cm(0.8)
            r=p.add_run(tex2uni(body)); r.italic=True; r.font.size=Pt(11)
            if tag: p.add_run('    (%s)'%tag.group(1))
        else:
            p=doc.add_paragraph(); p.paragraph_format.left_indent=Cm(0.8)
            add_inline(p,inner,italic=True)
        i+=1; continue
    # 列表
    if re.match(r'^[-*]\s',s) or re.match(r'^\d+\.\s',s):
        txt=re.sub(r'^([-*]|\d+\.)\s+','',s)
        style='List Number' if re.match(r'^\d+\.',s) else 'List Bullet'
        p=doc.add_paragraph(style=style); add_inline(p,txt); i+=1; continue
    # 图注/表注
    if re.match(r'^\*\*(Figure|Table) \d', s):
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before=Pt(4); p.paragraph_format.space_after=Pt(10)
        add_inline(p,s)
        for r in p.runs: r.font.size=Pt(9)
        i+=1; continue
    # 普通段
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    add_inline(p,s); i+=1

out=(sys.argv[2] if len(sys.argv)>2 else 'MANUSCRIPT.docx')
doc.save(out)
print('saved',out,os.path.getsize(out),'bytes')
