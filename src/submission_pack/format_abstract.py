"""Create a one-page Word manuscript containing only the approved submission fields."""
from pathlib import Path
import inspect
import sys
import json
from zipfile import ZipFile
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SRC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SRC))
from check_abstract import ROOT,PACK,HEADINGS,check,parse,require,sha


def call(fn,*a,**kw):
    inspect.signature(fn).bind(*a,**kw)
    return fn(*a,**kw)


def main():
    text=(ROOT/"ABSTRACT_DRAFT.md").read_text(encoding="utf-8-sig")
    check(text)
    fields=parse(text)
    doc=call(Document)
    settings=doc.settings.element
    for prior in settings.findall(qn("w:autoHyphenation")):
        settings.remove(prior)
    off=call(OxmlElement,"w:autoHyphenation",attrs={qn("w:val"):"0"})
    call(settings.insert_element_before,off,"w:consecutiveHyphenLimit","w:hyphenationZone",
         "w:characterSpacingControl","w:compat")
    sec=doc.sections[0]
    sec.page_width,sec.page_height=Inches(8.5),Inches(11)
    sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
    for name,size,bold in [("Normal",12,False),("Title",17,True)]:
        st=doc.styles[name]
        st.font.name="Times New Roman"
        st.font.size=Pt(size)
        st.font.bold=bold
        st.font.color.rgb=RGBColor(0,0,0)
        for element in st.element.xpath("./w:rPr/w:rFonts"):
            for attr in list(element.attrib):
                if "theme" in attr.lower():
                    element.attrib.pop(attr)
        for border in st.element.xpath("./w:pPr/w:pBdr/w:bottom"):
            border.set(qn("w:val"),"nil")
        fmt=st.paragraph_format
        fmt.space_before=Pt(0)
        fmt.space_after=Pt(6)
        fmt.line_spacing=1.08
    def paragraph(style="Normal",center=False,after=6):
        p=call(doc.add_paragraph,style=style)
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after=Pt(after)
        p.paragraph_format.line_spacing=1.02 if style=="Title" else 1.08
        p.paragraph_format.keep_together=True
        return p
    def run(p,t,size=12,bold=False,underline=False,italic=False):
        r=call(p.add_run,t)
        r.font.name="Times New Roman"
        r.font.size=Pt(size)
        r.bold=bold
        r.underline=underline
        r.italic=italic
        return r
    p=paragraph(center=True,after=8)
    run(p,"Track: ",11,True)
    run(p,fields["Track"],11)
    run(paragraph("Title",True,7),fields["Title"],17,True)
    run(paragraph(center=True,after=2),fields["Author"],12,True,True)
    run(paragraph(center=True,after=11),fields["Affiliation"],11,italic=True)
    for heading in HEADINGS:
        p=paragraph()
        run(p,heading+": ",bold=True)
        run(p,fields[heading])
    p=paragraph(after=0)
    run(p,"Keywords: ",11,True)
    run(p,fields["Keywords"],11)
    doc.core_properties.author=fields["Author"]
    doc.core_properties.title=fields["Title"]
    doc.core_properties.subject=fields["Track"]
    doc.core_properties.keywords=fields["Keywords"]
    doc.core_properties.comments=""
    f=PACK/"THRIVE_2027_ABSTRACT_FORMATTED.docx"
    call(doc.save,str(f))
    with ZipFile(f) as z:
        require(z.testzip() is None,"Word archive error")
    actual=call(Document,str(f))
    flags=actual.settings.element.findall(qn("w:autoHyphenation"))
    require(len(flags)==1 and flags[0].get(qn("w:val"))=="0","Automatic hyphenation enabled")
    require("95% CI +4.01 to +7.29" in fields["Results"],"Incorrect CI sign")
    require("(no human subjects or hospital records)" in fields["Methods"].partition(".")[0],
            "Missing first-sentence Methods disclosure")
    expected=["Track: "+fields["Track"],fields["Title"],fields["Author"],fields["Affiliation"]]
    expected.extend(k+": "+fields[k] for k in (*HEADINGS,"Keywords"))
    require([p.text for p in actual.paragraphs]==expected,"Word text differs")
    require(actual.paragraphs[2].runs[0].underline is True,"Presenter underline")
    require(not actual.tables and not actual.inline_shapes,"Unexpected figures or tables")
    (PACK/"THRIVE_2027_ABSTRACT.txt").write_text("\n\n".join(expected)+"\n",encoding="utf8")
    info=dict(sha256=sha(f),bytes=f.stat().st_size,author=fields["Author"],presenter_underlined=True,
              text_matches=True,auto_hyphenation=False,body_headings=list(HEADINGS),tables=0,figures=0)
    (PACK/"qa/docx_checks.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info)


if __name__=="__main__":
    main()
