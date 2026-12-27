r"""Build the Springer LNCS version (paper_lncs/, TAIMMA 2027 / Springer CCIS) from the IEEE version (paper_overleaf/).
Text, numbers and tables are copied unchanged; only layout is adapted for one column:
  figure*/table* -> figure/table, Figs. 2-4 -> their LNCS-width versions, other half-width figures -> 0.68 textwidth, tables in \scriptsize with tighter columns and
  scaled down only if still wider than the text block. paper_lncs/main.tex (title page, keywords, bib style) is kept
  as written by hand and never overwritten. Run after scripts/21_paper_numbers.py or any edit in paper_overleaf/.
usage: python scripts/28_to_lncs.py"""
import os, re, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, DST = os.path.join(ROOT, "paper_overleaf"), os.path.join(ROOT, "paper_lncs")
SKIP = {"main.tex"}                                   # LNCS front matter is maintained by hand


def to_lncs(name, text):
    text = text.replace("figure*", "figure").replace("table*", "table")
    text = text.replace(r"width=\columnwidth", r"width=0.68\textwidth")
    # Figs. 2-4: versions drawn at the LNCS text width, text prints at 8-9 pt (scripts/29_paper_figures_embed.py)
    for fig in ("tb_primary", "sc_contrast", "sc_line"):
        text = re.sub(rf"width=(0\.68)?\\textwidth\]\{{{fig}\}}", rf"width=\\textwidth]{{{fig}_lncs}}", text)
    text = text.replace(r"$\Delta = \CHtwo$", r"\mbox{$\Delta = \CHtwo$}")   # no line break after "="
    if name.startswith("tab_"):                       # supplement tables stay as they are (article class)
        text = text.replace(r"\centering\footnotesize", r"\centering\scriptsize")
        text = re.sub(r"\\setlength\{\\tabcolsep\}\{\d+pt\}", r"\\setlength{\\tabcolsep}{3pt}", text)
        text = re.sub(r"\\begin\{tabular\}(\{[^}]*\})", r"\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}\1", text)
        text = text.replace(r"\end{tabular}", r"\end{tabular}\end{adjustbox}")
    if name == "supplement.tex":                      # LNCS numbers tables and sections with arabic numerals
        for roman, arabic in (("I", "1"), ("II", "2"), ("III", "3"), ("IV", "4"), ("V", "5"), ("VI", "6")):
            text = re.sub(rf"(Table|Section)~{roman}\b", rf"\1~{arabic}", text)
    return text


def main():
    os.makedirs(DST, exist_ok=True)
    for name in sorted(os.listdir(SRC)):
        src = os.path.join(SRC, name)
        if name.endswith(".tex") and name not in SKIP:
            text = open(src, encoding="utf-8").read()
            open(os.path.join(DST, name), "w", encoding="utf-8", newline="\n").write(to_lncs(name, text))
        elif name == "refs.bib":                      # Springer style: DOI only when an entry has one; no URL for proceedings papers
            entries = open(src, encoding="utf-8").read().split("\n@")
            entries = [re.sub(r"^\s*url\s*=.*\n", "", e, flags=re.M) if re.search(
                r"^\s*doi\s*=|proceedings\.neurips\.cc|proceedings\.mlr\.press|openreview\.net", e, re.M) else e
                       for e in entries]
            entries = [re.sub(r"(booktitle\s*=\s*\{[^\n]*?) \((NeurIPS|ICLR|ICML|ICTAI|ESANN|SSCI|I2MTC|IRSEC|PHM)\)", r"\1", e)
                       for e in entries]                # no acronyms in parentheses next to the year
            open(os.path.join(DST, name), "w", encoding="utf-8", newline="\n").write("\n@".join(entries))
        elif name == "figs":
            shutil.copytree(src, os.path.join(DST, "figs"), dirs_exist_ok=True)
    print("paper_lncs/ updated from paper_overleaf/ (main.tex kept)")


if __name__ == "__main__":
    main()
