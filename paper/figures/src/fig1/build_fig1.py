#!/usr/bin/env python3
"""Build Fig. 1: pictures, drawing, checks, PDF, editable PowerPoint and preview.

    FIGGENIE=<path to skills/figgenie-paper-diagram> python build_fig1.py <empty work directory>

Needs the FigGenie skill (github.com/Sleepy-Avacado/FigGenie-paper-diagram-skill) with Playwright's Chromium, numpy,
Pillow and python-pptx.
"""
import copy
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from pptx import Presentation

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1]
TOOLS = Path(os.environ["FIGGENIE"]) / "scripts"


def run(script, *arguments, cwd):
    subprocess.run([sys.executable, str(script), *map(str, arguments)], cwd=cwd, check=True)


def clean_deck(path):
    """No theme shadows, no template author, and italic k and alpha as in the PDF."""
    deck = Presentation(path)
    slide = deck.slides[0]
    for reference in slide.element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef"):
        reference.set("idx", "0")
    for box in slide.element.iter("{http://schemas.openxmlformats.org/presentationml/2006/main}sp"):
        for run_ in list(box.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}r")):
            label = run_.find("{*}t")
            if not label.text.startswith("k(\u03b1)"):
                continue
            for part in re.findall("k|\u03b1|[^k\u03b1]+", label.text):
                piece = copy.deepcopy(run_)
                piece.find("{*}t").text = part
                piece.find("{*}rPr").set("i", "1" if part in "k\u03b1" else "0")
                run_.addprevious(piece)
            run_.getparent().remove(run_)
    properties = deck.core_properties
    properties.author = properties.last_modified_by = properties.comments = ""
    deck.save(path)


def build(work, sources, name, *scripts):
    """Run the scripts in the folder `sources`, check their drawing and write every format of the figure `name`."""
    work.mkdir(parents=True, exist_ok=True)
    for script in scripts:
        run(sources / script, work, cwd=work)
    run(TOOLS / "spec_validate.py", "spec.json", cwd=work)
    run(TOOLS / "check.py", "fig.svg", "--spec", "spec.json", cwd=work)
    run(TOOLS / "embed_fonts.py", "fig.svg", "-o", "fig.final.svg", cwd=work)
    run(TOOLS / "export_pdf.py", "fig.final.svg", "-o", "fig.pdf", cwd=work)
    run(TOOLS / "svg2pptx.py", "fig.final.svg", "--spec", "spec.json", "--force", cwd=work)
    clean_deck(work / "fig.final.pptx")
    run(TOOLS / "pptx_check.py", "fig.final.pptx", cwd=work)
    for source, target in (("fig.pdf", FIGURES / f"{name}.pdf"), ("fig.png", FIGURES / "preview" / f"{name}.png"),
                           ("fig.final.svg", sources / f"{name}.svg"), ("fig.final.pptx", sources / f"{name}.pptx")):
        shutil.copyfile(work / source, target)
        print("wrote", target.relative_to(FIGURES))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), HERE, "fig1_framework", "compose_images.py", "make_fig1.py")
