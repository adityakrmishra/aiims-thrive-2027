"""Build the THRIVE form and portal blocks offline from the frozen abstract.

Run with python -B src/submission_pack/build_official_form.py in an environment
with python-docx 1.2.0. Supply THRIVE_MOBILE in +91-XXXXXXXXXX format for
the private copy and set THRIVE_EMAIL for the contact email. Omitted fields
use placeholders. Keep the generated form and its preview local.
"""
import inspect
import json
import os
import re
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Pt, Inches, Mm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

from integrity import R, P, B, protected, sha, need, read
sys.path.insert(0, str(R/"src"))
from check_abstract import HEADINGS, FIELDS, lengths

SRC = R/"ABSTRACT_DRAFT.md"
PROTOCOL = R/"EXPERIMENT_PROTOCOL.md"
DOCX = P/"THRIVE_2027_OFFICIAL_ABSTRACT_SUBMISSION.docx"
PORTAL = P/"PORTAL_COPY_PASTE.txt"
CHECKS = B/"official_form_verification.json"
EVENT = "THRIVE 2027 – Global Summit on Research, Innovation & Healthcare Transformation"
ORG = "Department of Biophysics, AIIMS New Delhi"
SCHOOL = "Chhatrapati Shahu Ji Maharaj Government Polytechnic, Balrampur"
DESIGNATION = "Diploma Student (Electronics Engineering)"
EMAIL = os.environ.get("THRIVE_EMAIL", "email@example.org")
PREFERENCE = "[X] Oral   [ ] Poster   [ ] No Preference"
PROOF = "https://github.com/adityakrmishra/aiims-thrive-2027"
PROOF_LABEL = "Code, Data & Reproducibility Proofs: "


def mobile_number():
    mobile=os.environ.get("THRIVE_MOBILE", "+91-XXXXXXXXXX")
    need(re.fullmatch(r"\+91-(?:[0-9]{10}|X{10})",mobile) is not None,
         "Expected THRIVE_MOBILE in +91-XXXXXXXXXX format")
    return mobile


def call(fn,*args,**kwargs):
    inspect.signature(fn).bind(*args,**kwargs)
    return fn(*args,**kwargs)


def check_inputs():
    recorded=read(P/"integrity.json")["intentional_updates"]
    docs={f.name:sha(f) for f in (SRC,PROTOCOL)}
    for name,h in docs.items():
        need(h==recorded[name]["new_sha256"],"Unverified source "+name)
    snapshot=read(B/"protected_at_start.json")["protected"]
    need(len(snapshot)==181 and protected()==snapshot,"Protected file mismatch")
    return docs


def source():
    raw=SRC.read_text(encoding="utf-8-sig").rstrip("\n")
    sections=[s.partition(": ") for s in raw.split("\n\n")]
    need(tuple(k for k,_,v in sections)==tuple(FIELDS),"Source structure changed")
    need(all(sep and v and v==v.strip() and "\n" not in v for k,sep,v in sections),"Malformed fields")
    f={k:v for k,_,v in sections}
    need(f["Author"]=="Aditya Kumar Mishra" and SCHOOL in f["Affiliation"],"Byline")
    need(f["Track"]=="Artificial Intelligence in Healthcare","Track")
    body=raw[raw.index("Background: "):raw.index("\n\nKeywords: ")]
    need(body=="\n\n".join(k+": "+f[k] for k in HEADINGS),"Body delimiters")
    counts=lengths(f)
    title=len(f["Title"].split())
    need(counts==read(P/"abstract_checks.json")["body_counts"],"Counts differ from verified source")
    need(title<=25 and len(body.split())==counts["whitespace"]["including_headings"]
         and counts["hyphens_split_stress_test"]["including_headings"]<=298,"Length")
    need(3<=len(f["Keywords"].split(";"))<=5,"Keyword count")
    return f,body,counts,title


def element(tag, **values):
    node=call(OxmlElement,"w:"+tag)
    for attr,v in values.items():
        node.set(qn("w:"+attr),str(v))
    return node


def word(f,mobile):
    doc=call(Document)
    sec=doc.sections[0]
    sec.page_width,sec.page_height=Mm(210),Mm(297)
    sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(.75)
    sec.header_distance=sec.footer_distance=Inches(.3)
    settings=doc.settings.element
    for old in settings.findall(qn("w:autoHyphenation")):
        settings.remove(old)
    call(settings.insert_element_before,element("autoHyphenation",val=0),
         "w:consecutiveHyphenLimit","w:hyphenationZone","w:characterSpacingControl","w:compat")
    for style in ("Normal","Title","Heading 1","Heading 2"):
        st=doc.styles[style]
        st.font.name="Times New Roman"
        st.font.size=Pt(11)
        st.font.bold=style!="Normal"
        st.font.color.rgb=RGBColor(0,0,0)
        for fonts in st.element.xpath("./w:rPr/w:rFonts"):
            for a in list(fonts.attrib):
                if "theme" in a.lower():
                    del fonts.attrib[a]
        for node in st.element.xpath("./w:pPr/w:pBdr|./w:rPr/w:spacing|./w:rPr/w:kern"):
            node.getparent().remove(node)
        fmt=st.paragraph_format
        fmt.line_spacing=1.08
        fmt.space_before=fmt.space_after=Pt(0)
    expected=[]

    def para(parts, *, center=False, style="Normal", before=0, after=0, keep=False, rule=False):
        p=call(doc.add_paragraph,style=style)
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        fmt=p.paragraph_format
        fmt.space_before,fmt.space_after=Pt(before),Pt(after)
        fmt.keep_with_next=keep
        fmt.keep_together=True
        fmt.widow_control=True
        fmt.line_spacing=1.08
        pr=p._p.get_or_add_pPr()
        call(pr.insert_element_before,element("suppressAutoHyphens",val=1),"w:spacing","w:ind","w:jc")
        if rule:
            borders=element("pBdr")
            borders.append(element("bottom",val="single",sz=5,space=3,color="87929B"))
            call(pr.insert_element_before,borders,"w:suppressAutoHyphens","w:spacing","w:jc")
        for text,flags in parts:
            run=call(p.add_run,text)
            run.font.name="Times New Roman"
            run.font.size=Pt(11)
            run.bold="b" in flags
            run.italic="i" in flags
            run.underline="u" in flags
        expected.append("".join(text for text,_ in parts))
        return p

    para([("OFFICIAL ABSTRACT TEMPLATE","b")],center=True,after=3,keep=True)
    para([(EVENT,"b")],center=True,after=1,keep=True)
    para([(ORG,"i")],center=True,after=5,keep=True)
    para([("ABSTRACT SUBMISSION FORM","b")],center=True,style="Title",rule=True,after=13,keep=True)
    para([("Scientific Track: ","b"),(f["Track"],"")],after=3,keep=True)
    para([("Title (Max 25 Words): ","b"),(f["Title"],"b")],after=9,keep=True)
    para([("Presenting Author:","b")],style="Heading 1",after=2,keep=True)
    para([("Name: ","b"),(f["Author"],"u")],after=2,keep=True)
    institution=para([("Designation: ","b"),(DESIGNATION,""),("   |   ",""),("Institution: ","b"),(SCHOOL,"")],
                     after=3,keep=True)
    # Wrap the institution beneath its label while keeping the first line flush left.
    institution.paragraph_format.left_indent=Pt(272)
    institution.paragraph_format.first_line_indent=Pt(-272)
    para([("Email: ","b"),(EMAIL,""),("   |   ",""),("Mobile: ","b"),(mobile,"")],after=5,keep=True)
    para([("Affiliations: ","b"),(f["Affiliation"],"")],rule=True,after=13)
    for k in HEADINGS:
        para([(k+":","b")],style="Heading 1",after=2,keep=True)
        para([(f[k],"")],after=8)
    para([("Keywords (3–5): ","b"),(f["Keywords"],"")],before=2,after=5,keep=True)
    para([("Preferred Presentation: ","b"),(PREFERENCE,"")],keep=True,after=5)
    proof=para([(PROOF_LABEL,"b"),(PROOF,"u")])
    link=call(OxmlElement,"w:hyperlink")
    link.set(qn("r:id"),call(doc.part.relate_to,PROOF,RT.HYPERLINK,is_external=True))
    link.append(proof.runs[-1]._r)
    proof._p.append(link)
    doc.core_properties.title=f["Title"]
    doc.core_properties.author=f["Author"]
    doc.core_properties.keywords=f["Keywords"]
    doc.core_properties.subject=f["Track"]
    doc.core_properties.comments=""
    out=BytesIO()
    call(doc.save,out)
    return out.getvalue(),expected


def verify_word(data,expected,f):
    with ZipFile(BytesIO(data)) as z:
        need(z.testzip() is None,"Bad Word archive")
        xml=ET.fromstring(z.read("word/document.xml"))
        settings=ET.fromstring(z.read("word/settings.xml"))
        flags=settings.findall(qn("w:autoHyphenation"))
        need(len(flags)==1 and flags[0].get(qn("w:val"))=="0","Automatic hyphenation")
        ps=xml.find(qn("w:body")).findall(qn("w:p"))
        actual=["".join(n.text or "" for n in p.iter(qn("w:t"))) for p in ps]
        need(actual==expected,"Unexpected change in Word text")
        need(actual[9].endswith("Mobile: "+mobile_number()),"Mobile field")
        need(actual[9].startswith("Email: "+EMAIL+"   |   "),"Email field")
        need(actual[22:]==["Preferred Presentation: "+PREFERENCE,PROOF_LABEL+PROOF],"Footer")
        link=ps[-1].find(qn("w:hyperlink"))
        rels=ET.fromstring(z.read("word/_rels/document.xml.rels"))
        need(link is not None and any(r.get("Id")==link.get(qn("r:id")) and
             r.get("Target")==PROOF and r.get("TargetMode")=="External" and
             r.get("Type")==RT.HYPERLINK for r in rels),"Proof link target")
        for index,key in enumerate(HEADINGS):
            need(actual[11+index*2]==key+":" and actual[12+index*2]==f[key],"Body mismatch "+key)
        for i,key,label in [(4,"Track","Scientific Track: "),(5,"Title","Title (Max 25 Words): "),
                           (7,"Author","Name: "),(10,"Affiliation","Affiliations: "),
                           (21,"Keywords","Keywords (3–5): ")]:
            need(actual[i]==label+f[key],"Field mismatch "+key)
        need(all(p.find(".//"+qn("w:br")) is None for p in ps),"Manual breaks")
    reopened=call(Document,BytesIO(data))
    need([p.text for p in reopened.paragraphs]==expected,"Reopened text differs")
    need(reopened.paragraphs[7].runs[1].underline is True,"Author underline")
    need(all(r.font.size.pt==11 and r.font.name=="Times New Roman"
             for p in reopened.paragraphs for r in p.runs),"Font")
    sec=reopened.sections[0]
    need(all(v.inches==.75 for v in (sec.left_margin,sec.right_margin,sec.top_margin,sec.bottom_margin)),
         "Margins")
    need(not reopened.tables and not reopened.inline_shapes,"Unexpected table or figure")
    return len(expected)


def main():
    started=datetime.now().astimezone().isoformat()
    before=check_inputs()
    f,body,counts,title=source()
    payload,expected=word(f,mobile_number())
    verify_word(payload,expected,f)
    white=counts["whitespace"]["including_headings"]
    conservative=counts["hyphens_split_stress_test"]["including_headings"]
    portal=(f"Abstract Title\n{title} / 25 words\n\n{f['Title']}\n\n"
            "Abstract Body Summary\n"
            f"Whitespace count {white} / 300 words. Conservative hyphen-split count {conservative} / 300 words. "
            "Both include the five section headings.\n\n"+body+"\n")
    DOCX.write_bytes(payload)
    if not PORTAL.exists() or PORTAL.read_bytes()!=portal.encode("utf-8"):
        PORTAL.write_bytes(portal.encode("utf-8"))
    n=verify_word(DOCX.read_bytes(),expected,f)
    blocks=PORTAL.read_bytes().decode("utf-8").split("\n\n",3)
    need(blocks[1]==f["Title"] and blocks[3]==body+"\n","Portal text differs")
    need(before==check_inputs(),"Sources changed")
    result=dict(started=started,verified_at=datetime.now().astimezone().isoformat(),status="passed",
        source_sha256=before,protected_files_checked_before_and_after=181,changed_protected_files=[],
        words=dict(title=title,body=counts),form_paragraphs=n,verbatim_fields=list(f),
        underlined_presenter=True,automatic_hyphenation=False,selection="Oral",
        mobile_is_placeholder=mobile_number().endswith("XXXXXXXXXX"),
        mobile="placeholder" if mobile_number().endswith("XXXXXXXXXX") else "provided_via_env",
        proof_url=PROOF,proof_link_target_verified=True,proof_outside_body=True,
        paper="A4",margins_inches=0.75,font="Times New Roman 11 pt",portal_body_verbatim=True,
        outputs={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in (DOCX,PORTAL)})
    CHECKS.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
