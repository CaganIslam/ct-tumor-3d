"""Flag lesions of the target organs mentioned in radiology report text.

Usage:
    python src/report_flags.py --text "Left adrenal nodule, 1.4 cm, likely adenoma."
    python src/report_flags.py --selftest

For each target organ (adrenal, spleen) the result is "positive" (a lesion is
mentioned), "negative" (the organ is mentioned without a lesion, or the lesion
is negated) or "absent" (not mentioned). The rule is deliberately simple and
conservative: it serves the report-guided scope of the region finder, where a
false "positive" only removes an organ from the training loss, while a false
"negative" would teach the model that an unlabeled lesion is background.
"""
import argparse
import json
import re

ORGANS = {
    "adrenal": r"adrenal",
    "spleen": r"\bspleen\b|\bsplenic\b",
}
LESION = (r"nodul|mass|masses|lesion|adenoma|myelolipoma|cyst|hypodens|hypoattenuat|hyperdens|"
          r"hemangioma|metasta|tumou?r|neoplas|carcinoma|lymphoma|infarct|abscess|granuloma|"
          r"pheochromocytoma|incidentaloma|enhancing focus|focal")
NEGATION = r"\b(no|without|negative for|not seen|absent|resolved|free of)\b"
NORMAL = r"unremarkable|normal|within normal limits|no acute"


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.;\n])\s+|\n", text) if s.strip()]


HEADER = re.compile(r"(?:^|(?<=[.\n]))\s*([a-z][a-z /,&-]{2,40}):")


def segments(text):
    """Split report text at section headers such as "Spleen:" or "ADRENALS:".

    Returns (header, body) pairs; header is "" for text before the first header.
    """
    low = text.lower()
    marks = [(m.start(), m.end(), m.group(1)) for m in HEADER.finditer(low)]
    out, prev_end, prev_head = [], 0, ""
    for start, end, head in marks:
        if start > prev_end or prev_head:
            out.append((prev_head, low[prev_end:start]))
        prev_end, prev_head = end, head
    out.append((prev_head, low[prev_end:]))
    return out


def flag(text):
    result = {}
    for organ, pat in ORGANS.items():
        state = "absent"
        for head, body in segments(text):
            for s in sentences(body):
                if not (re.search(pat, s) or re.search(pat, head)):
                    continue
                if state == "absent":
                    state = "negative"
                for m in re.finditer(LESION, s):
                    before = s[:m.start()]
                    clause = re.split(r"[,:]| but | however ", before)[-1]
                    if re.search(NEGATION, clause):
                        continue
                    state = "positive"
                    break
                if state == "positive":
                    break
            if state == "positive":
                break
        result[organ] = state
    return result


CASES = [
    ("Adrenal glands: Unremarkable.", "negative", "absent"),
    ("1.4 cm left adrenal nodule, likely adenoma.", "positive", "absent"),
    ("No adrenal mass.", "negative", "absent"),
    ("Spleen: Normal in size. Small hypodensity, too small to characterize.", "absent", "positive"),
    ("LIVER: Unremarkable. SPLEEN: Normal. ADRENALS: 2 cm left nodule.", "positive", "negative"),
    ("ADRENALS: Normal. KIDNEYS: Simple cyst on the left.", "negative", "absent"),
    ("Spleen: Normal in size with a small hypodensity, too small to characterize.", "absent", "positive"),
    ("The spleen is unremarkable. Bilateral adrenal thickening without nodule.", "negative", "negative"),
    ("Splenic granulomas.", "absent", "positive"),
    ("Spleen and adrenal glands are normal.", "negative", "negative"),
    ("Right adrenal myelolipoma. No focal splenic lesion.", "positive", "negative"),
]


def selftest():
    bad = 0
    for text, adr, spl in CASES:
        got = flag(text)
        ok = got == {"adrenal": adr, "spleen": spl}
        bad += not ok
        print("ok " if ok else "BAD", text, got)
    assert bad == 0, f"{bad} cases failed"
    print("selftest ok:", len(CASES), "cases")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--text")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        return selftest()
    print(json.dumps(flag(a.text or "")))


if __name__ == "__main__":
    main()
