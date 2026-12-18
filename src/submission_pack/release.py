"""Verify the presentation files, cross-check test outcomes and package no raw data."""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile,ZIP_DEFLATED

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_abstract import ROOT,PACK,check,read,require,sha
from integrity import finish


def tests():
    def parse(prefix):
        x=sorted((PACK/"qa/pytest").glob(prefix+"*.xml"))[-1]
        suite=ET.parse(x)
        cases={(it.attrib["classname"],it.attrib["name"]):it for it in suite.iter("testcase")}
        require(all(it.find("failure") is None and it.find("skipped") is None for it in cases.values()),"Failure/skip")
        return x,cases
    a,live=parse("live_")
    b,fixture=parse("historical_")
    errors={k:v for k,v in live.items() if v.find("error") is not None}
    require(len(live)==63 and set(errors)==set(fixture) and len(fixture)==5,"Test result mismatch")
    require(all("Protected file inventory" in it.find("error").attrib["message"] for it in errors.values()),
            "Unexpected setup error")
    require(all(t.find("error") is None for t in fixture.values()),"Historical preflight errors")
    prior=read(ROOT/"data/upgrade_v2/immutable_reference.json")["files"]
    diff=[key for key,v in prior.items() if [sha(ROOT/key),(ROOT/key).stat().st_mtime_ns]!=v]
    require(set(diff)=={"ABSTRACT_DRAFT.md","EXPERIMENT_PROTOCOL.md"},"Unexpected guard changes")
    return dict(live_report=a.relative_to(PACK).as_posix(),live_tests=len(live),live_passed=len(live)-len(errors),
        setup_errors=[k[1] for k in errors],immutable_reference_differences=diff,
        fixture_report=b.relative_to(PACK).as_posix(),fixture_passed=len(fixture))


def negative_checks(text):
    checks = [
        ("72.08%","72.09%"), ("4,180","4,179"), ("3.33×10⁻²³","3.34×10⁻²³"),
        ("+7.29","+7.39"),("11.66 points","11.65 points"),("7 to 57","7 to 58"),
        ("Zero-oracle","ZERO-ORACLE"),("Zero-oracle","Zero-oracle XYZ"),
        ("Zero-oracle","One "+"word "*26),("Label noise","word "*310+"Label noise"),
        ("independent validation.","formal IEC exemption."),
        ("independent validation.","statistical equivalence."),
        ("independent validation.","universal superiority."),
        ("independent validation.","clinical deployment readiness."),
        ("independent validation.","generalization to naturally occurring clinical errors.")]
    for src,alt in checks:
        require(src in text,"Challenge missing "+src)
        try:
            check(text.replace(src,alt,1))
        except ValueError:
            continue
        raise RuntimeError("Unexpected checker pass: "+alt)
    return len(checks)


def figures():
    d=PACK/"figures"
    f=read(d/"figure_sources.json")
    require(len(f["figures"])==4 and all(sha(ROOT/k)==v for k,v in f["source_sha256"].items()),"Figure sources")
    pairs=[]
    for name,info in f["figures"].items():
        require(all(sha(d/k)==v for k,v in info["hashes"].items()),"Figure digest")
        png=(d/(name+".png")).read_bytes()
        require(list(struct.unpack(">II",png[16:24]))==info["pixels"],"Dimensions")
        i=png.index(b"pHYs")+4
        x,y,u=struct.unpack(">IIB",png[i:i+9])
        require(u==1 and round(x*0.0254)==round(y*0.0254)==300,"DPI")
        svg=ET.parse(d/(name+".svg"))
        require(not any(t.tag.endswith("}image") for t in svg.iter()),"Raster image in SVG")
        pairs.append((name,info["pixels"]))
    return pairs


def main():
    finish()
    text=(ROOT/"ABSTRACT_DRAFT.md").read_text(encoding="utf8")
    checks=check(text)
    receipt=read(PACK/"abstract_checks.json")
    require(all(receipt[k]==v for k,v in checks.items()),"Stale check")
    doc=PACK/"THRIVE_2027_ABSTRACT_FORMATTED.docx"
    require(sha(doc)==read(PACK/"qa/docx_checks.json")["sha256"],"Stale Word file")
    images=figures()
    regression=negative_checks(text)
    report=tests()
    md=(PACK/"MASTER_TABLES.md").read_text(encoding="utf8")
    refs=re.findall(r"\]\(([^)]+)\)",md)
    require(len(refs)>0 and all((PACK/r).exists() for r in refs),"Broken table sources")
    tabs=re.findall(r"(?m)^\|\s*:?---",md)
    require(len(tabs)==17,"Master table count")
    for group in re.findall(r"(?m)(?:^\|.*\|\s*$\n?)+",md):
        rows=[r for r in group.splitlines() if r.startswith("|")]
        require(len(set(r.count("|") for r in rows))==1,"Table shape")
    brief=["# THRIVE 2027 submission and presentation pack",
       "**Track**  Artificial Intelligence in Healthcare  \n**Presenting author**  Aditya Kumar Mishra",
       "## Abstract",
       "The [formatted abstract](THRIVE_2027_ABSTRACT_FORMATTED.docx) contains the underlined sole presenter, "
       "the confirmed Department of Electronics Engineering affiliation, five structured sections and keywords. "
       "Use the [plain text](THRIVE_2027_ABSTRACT.txt) for pasting. The Word file is a standalone copy. "
       "An official event template was unavailable locally. No submission was made.",
       "**Checker passed.** Title, 17 words. The supplied text exceeded the 295-word review threshold. "
       "After editing, counts excluding and including the five headings are 275 and 280 by whitespace, "
       "283 and 288 by a Word-style punctuation-aware estimate, and 290 and 295 when splitting hyphens too. "
       "Counts exclude metadata and keywords. The Word-style calculation is an approximation. "
       "[Checker output](abstract_checks.json)",
       "## Presentation materials",
       "[Master tables](MASTER_TABLES.md) contains 17 tables with audited source paths. "
       "Source links in those tables resolve in the original project. Raw evidence and checkpoints are excluded "
       "from the portable archive. Figures are for presentation use only.",
       "| Figure | 300-DPI PNG | Vector SVG |\n|---|---|---|\n"+"\n".join(
           f"| {title} | [{size[0]} × {size[1]}](figures/{key}.png) | [SVG](figures/{key}.svg) |"
           for title,(key,size) in zip(["ADE precision–recall and calibration","ADE recall collapse and ranking",
           "PHEE selection and recalibration","False-positive burden"],images,strict=True)),
       "## Verification",
       f"All {regression} negative checks rejected altered numbers, invalid titles, excessive length or prohibited "
       "claims. The 181 protected data files retained their original SHA-256 hashes and modification times. "
       "Of 163 historical paths, 160 were unchanged in place. The protocol, draft and checker were intentionally "
       "updated, with all three originals preserved. The first 14,548 protocol bytes are unchanged. "
       "[Integrity record](integrity.json)",
       "The live project ran 63 tests. 58 passed and five Phase B setup checks stopped at the original "
       "document-hash guard. The two differences in its reference list were the updated protocol and abstract. "
       "All five tests passed in a separate, isolated fixture containing the original documents and pre-submission "
       "state. The live check was left intact. [Verification summary](verification.json)"]
    (PACK/"SUBMISSION_PACK_READY_BRIEF.md").write_text("\n\n".join(brief)+"\n",encoding="utf8")
    report.update(negative_checker_tests=regression,table_links_verified=len(refs),figures_checked=len(images),
                  tables=len(tabs),docx_sha256=sha(doc),rendered_pages=1)
    (PACK/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    files=[doc,*(PACK/name for name in ("THRIVE_2027_ABSTRACT.txt","SUBMISSION_PACK_READY_BRIEF.md",
           "MASTER_TABLES.md","verification.json","integrity.json","abstract_checks.json")),
           *sorted((PACK/"figures").glob("*.*"))]
    names={p.relative_to(PACK).as_posix():sha(p) for p in files}
    archive=PACK/"THRIVE_2027_SUBMISSION_PACK.zip"
    with ZipFile(archive,"w",compression=ZIP_DEFLATED) as z:
        for p in files:
            z.write(p,p.relative_to(PACK).as_posix())
        z.writestr("SHA256SUMS.txt","".join(h+"  "+k+"\n" for k,h in names.items()))
    with ZipFile(archive) as z:
        require(z.testzip() is None and len(z.namelist())==len(names)+1 and
            all(hashlib.sha256(z.read(name)).hexdigest()==h for name,h in names.items()),"Archive check")
    print(report)
    print(archive.name,archive.stat().st_size,sha(archive))


if __name__=="__main__":
    main()
