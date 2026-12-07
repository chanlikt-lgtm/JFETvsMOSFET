"""Small, native-OMML repair for Pandoc roman words in LibreOffice.

Call normalize_roman_math(doc._element) once near the end of build_word.py.
This changes no formula characters or mathematical structures. It groups
adjacent roman letters into one run and makes their normal-text intent explicit.
It does not attempt to work around LibreOffice's formula font-size limitation.
"""
from lxml import etree
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def _roman_letter_run(run):
    if run.tag != qn("m:r"):
        return False
    pr, text = run.find(qn("m:rPr")), run.find(qn("m:t"))
    if pr is None or text is None or not (text.text or "").isalpha():
        return False
    style = pr.find(qn("m:sty"))
    # Preserve blackboard-bold, script, and other mathematical alphabets.
    return (style is not None and style.get(qn("m:val")) == "p"
            and pr.find(qn("m:scr")) is None)


def _properties_signature(run):
    # Do not combine adjacent letters with different formatting.
    return tuple(etree.tostring(node, method="c14n") if node is not None else b""
                 for node in (run.find(qn("m:rPr")), run.find(qn("w:rPr"))))


def _normal_text(run):
    pr = run.find(qn("m:rPr"))
    if pr is None:
        pr = OxmlElement("m:rPr")
        run.insert(0, pr)
    normal = pr.find(qn("m:nor"))
    if normal is None:
        normal = OxmlElement("m:nor")
        literal = pr.find(qn("m:lit"))
        pr.insert(list(pr).index(literal) + 1 if literal is not None else 0,
                  normal)
    else:
        normal.attrib.pop(qn("m:val"), None)


def normalize_roman_math(element, preserve_math_spaces=True):
    """Repair plain roman words while retaining editable Word equations.

    This is deliberately restricted to alphabetic runs already marked plain by
    Pandoc (m:sty='p', no m:scr). Variables, numbers, operators, fractions,
    superscripts, subscripts, and script alphabets keep their structures/styles.
    Adjacent plain-letter runs are merged only inside the same math parent and
    only when their run properties match. Explicit math spaces are marked normal
    text so LibreOffice does not discard them.
    """
    text_before = "".join(node.text or "" for node in element.iter(qn("m:t")))
    math_before = sum(1 for _ in element.iter(qn("m:oMath")))
    stats = {"merged_letter_runs": 0, "normal_roman_runs": 0,
             "preserved_space_runs": 0}
    for parent in list(element.iter()):
        previous = None
        for run in list(parent):
            if not _roman_letter_run(run):
                previous = None
                continue
            if (previous is not None
                    and _properties_signature(previous) == _properties_signature(run)):
                previous.find(qn("m:t")).text += run.find(qn("m:t")).text
                parent.remove(run)
                stats["merged_letter_runs"] += 1
            else:
                previous = run
    for run in element.iter(qn("m:r")):
        if _roman_letter_run(run):
            _normal_text(run)
            stats["normal_roman_runs"] += 1
        text = run.find(qn("m:t"))
        if (preserve_math_spaces and text is not None and text.text
                and text.text.isspace()):
            _normal_text(run)
            text.set(qn("xml:space"), "preserve")
            stats["preserved_space_runs"] += 1
    assert "".join(node.text or "" for node in element.iter(qn("m:t"))) == text_before
    assert sum(1 for _ in element.iter(qn("m:oMath"))) == math_before
    return stats
