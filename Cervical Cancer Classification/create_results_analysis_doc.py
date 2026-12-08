"""Create the Results and Analysis section for the cervical cell classification study."""
from pathlib import Path
import csv
import shutil
import zipfile

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "Cervical_Cell_Classification_Results_and_Analysis.docx"
ASSETS = ROOT / "results_analysis_assets"
OOF_FIGURES = ROOT / "paper_figures" / "oof_confusion_matrices"
CONFIDENCE_CURVES = ROOT / "paper_figures" / "oof_confidence_curves.png"
SOURCE_DOC = Path("/Users/mayureshkasabe/Downloads/Cervical Cancer Deep Learning Model.docx")
CSV_PATH = Path("/Users/mayureshkasabe/Downloads/paper_model_comparison.csv")

NAVY, BLUE, GRID = "17365D", "EAF2F8", "D9D9D9"


def set_cell_shading(cell, fill):
    props = cell._tc.get_or_add_tcPr()
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), fill)
    props.append(shade)


def set_cell_border(cell, color=GRID):
    props = cell._tc.get_or_add_tcPr()
    borders = props.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        props.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        edge_el = borders.find(qn(f"w:{edge}"))
        if edge_el is None:
            edge_el = OxmlElement(f"w:{edge}")
            borders.append(edge_el)
        edge_el.set(qn("w:val"), "single")
        edge_el.set(qn("w:sz"), "6")
        edge_el.set(qn("w:color"), color)


def set_cell_margin(cell, top=100, start=115, bottom=100, end=115):
    props = cell._tc.get_or_add_tcPr()
    margins = props.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        props.append(margins)
    for side, amount in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        el = margins.find(qn(f"w:{side}"))
        if el is None:
            el = OxmlElement(f"w:{side}")
            margins.append(el)
        el.set(qn("w:w"), str(amount))
        el.set(qn("w:type"), "dxa")


def set_cell_width(cell, inches):
    props = cell._tc.get_or_add_tcPr()
    width = props.find(qn("w:tcW"))
    if width is None:
        width = OxmlElement("w:tcW")
        props.append(width)
    width.set(qn("w:w"), str(int(inches * 1440)))
    width.set(qn("w:type"), "dxa")


def prevent_row_split(row):
    props = row._tr.get_or_add_trPr()
    props.append(OxmlElement("w:cantSplit"))


def add_run(paragraph, text, *, bold=False, italic=False, size=11, color=None):
    run = paragraph.add_run(text)
    run.bold, run.italic = bold, italic
    run.font.name, run.font.size = "Aptos", Pt(size)
    run._element.rPr.rFonts.set(qn("w:ascii"), "Aptos")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Aptos")
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return run


def add_body(doc, text, *, after=7):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    add_run(p, text)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.space_before = Pt(13 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(6)
    add_run(p, text, bold=True, size=14 if level == 1 else 12)
    return p


def extract_assets():
    ASSETS.mkdir(exist_ok=True)
    with zipfile.ZipFile(SOURCE_DOC) as source:
        for index in range(1, 10):
            with source.open(f"word/media/image{index}.png") as src, (ASSETS / f"image{index}.png").open("wb") as dst:
                shutil.copyfileobj(src, dst)


def metrics():
    selected = {"accuracy", "macro_precision", "macro_recall", "macro_f1"}
    values = {}
    with CSV_PATH.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["metric"] in selected:
                values.setdefault(row["model"], {})[row["metric"]] = float(row["mean"])
    order = [("densenet121", "DenseNet-121"), ("efficientnet_b0", "EfficientNet-B0"),
             ("resnet18", "ResNet-18"), ("convnext_tiny", "ConvNeXt-Tiny")]
    return [(name, values[key]) for key, name in order]


def add_results_table(doc):
    add_heading(doc, "Primary Cross Validation Results")
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(5)
    add_run(p, "Table 1. Model performance from five-fold source-group-aware cross-validation.", italic=True, size=10)
    table = doc.add_table(rows=1, cols=5)
    table.autofit = False
    widths = [1.75, 1.12, 1.12, 1.12, 1.12]
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score"]
    for i, label in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_cell_width(cell, widths[i]); set_cell_shading(cell, NAVY); set_cell_border(cell); set_cell_margin(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_run(p, label, bold=True, size=10, color="FFFFFF")
    prevent_row_split(table.rows[0])
    for index, (name, values) in enumerate(metrics()):
        row = table.add_row()
        fill = "FFFFFF" if index % 2 == 0 else BLUE
        content = [name, *(f"{values[m] * 100:.2f}%" for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1"))]
        for i, text in enumerate(content):
            cell = row.cells[i]
            set_cell_width(cell, widths[i]); set_cell_shading(cell, fill); set_cell_border(cell); set_cell_margin(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_run(p, text, bold=(index == 0), size=10)
        prevent_row_split(row)
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(9); p.paragraph_format.line_spacing = 1.15
    add_run(p, "Description. ", bold=True)
    add_run(p, "The table reports the primary evaluation results. Accuracy is the proportion of correct predictions, whereas precision, recall, and F1-score are macro-averaged across all five cell classes. DenseNet-121 produced the highest observed accuracy and macro F1-score (96.52%). EfficientNet-B0 and ResNet-18 followed closely, while ConvNeXt-Tiny remained above 95% across all reported metrics. Because each result is averaged across five source-group-aware folds, these values are suitable for model comparison and are distinct from training-time diagnostic measures.")


def add_figure(doc, path, caption, description, width):
    figure = doc.add_paragraph(); figure.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure.paragraph_format.space_before = Pt(5); figure.paragraph_format.space_after = Pt(2)
    figure.add_run().add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(3)
    add_run(cap, caption, italic=True, size=9.5)
    desc = doc.add_paragraph(); desc.paragraph_format.space_after = Pt(9); desc.paragraph_format.line_spacing = 1.1
    add_run(desc, "Description. ", bold=True, size=10)
    add_run(desc, description, size=10)


def add_image_grid(doc, items, *, columns, image_width, labels):
    """Add a compact grid of images, followed by a collective caption and description."""
    rows = (len(items) + columns - 1) // columns
    grid = doc.add_table(rows=rows, cols=columns)
    grid.autofit = False
    cell_width = 6.96 / columns
    for index, (filename, label) in enumerate(zip(items, labels)):
        cell = grid.cell(index // columns, index % columns)
        set_cell_width(cell, cell_width); set_cell_border(cell); set_cell_margin(cell, 75, 75, 75, 75)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        image_p = cell.paragraphs[0]
        image_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image_p.paragraph_format.space_after = Pt(2)
        image_path = filename if isinstance(filename, Path) else ASSETS / filename
        image_p.add_run().add_picture(str(image_path), width=Inches(image_width))
        label_p = cell.add_paragraph()
        label_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        label_p.paragraph_format.space_after = Pt(0)
        add_run(label_p, label, italic=True, size=8.5)
    for row in grid.rows:
        prevent_row_split(row)
    return grid


def add_collective_caption(doc, caption, description):
    cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(4); cap.paragraph_format.space_after = Pt(4)
    add_run(cap, caption, italic=True, size=10)
    desc = doc.add_paragraph(); desc.paragraph_format.space_after = Pt(8); desc.paragraph_format.line_spacing = 1.15
    add_run(desc, "Description. ", bold=True)
    add_run(desc, description)


def configure(doc):
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin, section.bottom_margin = Inches(0.65), Inches(0.65)
    section.left_margin, section.right_margin = Inches(0.72), Inches(0.72)
    styles = doc.styles
    styles["Normal"].font.name, styles["Normal"].font.size = "Aptos", Pt(11)
    styles["Title"].font.name, styles["Title"].font.size, styles["Title"].font.bold = "Aptos Display", Pt(21), True
    title_ppr = styles["Title"].element.find(qn("w:pPr"))
    if title_ppr is not None:
        border = title_ppr.find(qn("w:pBdr"))
        if border is not None:
            title_ppr.remove(border)
    for style_name in ("Heading 1", "Heading 2"):
        styles[style_name].font.name = "Aptos"
        styles[style_name].font.color.rgb = RGBColor(0, 0, 0)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run(footer, "Cervical Cell Classification Study", size=9, color="555555")


def main():
    extract_assets()
    doc = Document(); configure(doc)
    title = doc.add_paragraph(style="Title"); title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(5)
    add_run(title, "Results and Analysis for Cervical Cell Classification", bold=True, size=21)
    subtitle = doc.add_paragraph(); subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(13)
    add_run(subtitle, "Five Fold Group Aware Cross Validation and Qualitative Model Interpretation", size=11, color="555555")
    add_body(doc, "This section reports the final model-comparison results and presents qualitative visual analyses. The cross-validation table and out-of-fold confusion matrices are the primary quantitative evidence because every image is predicted by a fold that did not train on its source group. Grad-CAM visualizations are used to inspect where DenseNet-121 focuses when predicting each cell class.")
    add_results_table(doc)
    add_heading(doc, "Interpretation of Quantitative Results")
    add_body(doc, "The narrow range of scores across the four models suggests that transfer learning is effective for this image-classification task. DenseNet-121 was selected for detailed interpretation because it achieved the best observed macro F1-score while retaining balanced macro precision and recall. The overlap of model performance should be interpreted cautiously: this experiment establishes comparative performance on SIPaKMeD, not clinical deployment readiness.")

    doc.add_page_break()
    add_heading(doc, "Out of Fold Confusion Matrices")
    add_body(doc, "Each confusion matrix aggregates predictions from all five held-out cross-validation folds. The true cell class is shown on the vertical axis and the predicted class on the horizontal axis. Every image is represented once and was evaluated by a model that did not train on its source group. Darker diagonal cells indicate correct classifications; off-diagonal cells show the classes that were confused.")
    add_image_grid(
        doc,
        [
            OOF_FIGURES / "convnext_tiny_oof_confusion_matrix.png",
            OOF_FIGURES / "densenet121_oof_confusion_matrix.png",
            OOF_FIGURES / "efficientnet_b0_oof_confusion_matrix.png",
            OOF_FIGURES / "resnet18_oof_confusion_matrix.png",
        ],
        columns=2,
        image_width=2.85,
        labels=["(a) ConvNeXt-Tiny", "(b) DenseNet-121", "(c) EfficientNet-B0", "(d) ResNet-18"],
    )
    add_collective_caption(
        doc,
        "Figure 1. Out-of-fold confusion matrices for the four evaluated models.",
        "Each matrix combines all 4,049 out-of-fold predictions, so no image was assessed by a fold that trained on its source group. Across the four models, most values lie on the main diagonal, indicating that the predicted class generally matches the true class. The limited off-diagonal entries occur mainly among Dyskeratotic, Koilocytotic, and Metaplastic cells, which have visually similar cytological characteristics. Parabasal and Superficial-Intermediate cells show comparatively better separation.",
    )

    doc.add_page_break()
    add_heading(doc, "Confidence Threshold Analysis")
    add_body(doc, "The following curves examine how model behaviour changes when a prediction is accepted only if its maximum softmax confidence is at least the selected threshold. They were calculated from the same out-of-fold predictions used for the final confusion matrices. At a threshold t, precision is the proportion of accepted predictions that are correct, recall is the proportion of all images that are correctly accepted, and F1-score is the harmonic mean of these values.")
    add_figure(
        doc,
        CONFIDENCE_CURVES,
        "Figure 2. Out-of-fold precision, recall, and F1-score as a function of the classification-confidence threshold.",
        "At low thresholds, all predictions are retained, so recall and F1-score reflect the overall out-of-fold results. As the threshold increases, low-confidence predictions are excluded. Precision generally increases because the retained subset becomes more reliable, whereas recall decreases because fewer images are accepted. The F1-score identifies the threshold range that best balances reliability and retained coverage. These curves support transparent threshold selection for future decision-support studies, but the default argmax classifier remains the primary evaluation setting reported in Table 1.",
        width=6.85,
    )

    doc.add_page_break()
    add_heading(doc, "Grad CAM Visual Interpretation")
    add_body(doc, "Grad-CAM overlays class-specific importance on the original cell image. The visualizations below use DenseNet-121 and its final convolutional representation. Warm colours indicate regions that made a stronger positive contribution to the predicted class score, while cool colours indicate lower influence. These figures provide qualitative interpretability and should not be treated as a clinical explanation on their own.")
    add_image_grid(
        doc,
        ["image1.png", "image8.png", "image9.png", "image2.png", "image7.png"],
        columns=5,
        image_width=1.20,
        labels=["(a) Dyskeratotic", "(b) Koilocytotic", "(c) Metaplastic", "(d) Parabasal", "(e) Superficial-Intermediate"],
    )
    add_collective_caption(
        doc,
        "Figure 3. DenseNet-121 Grad-CAM visualizations for the five cell classes.",
        "Warm colours indicate image regions that contributed more strongly to the selected class score, while cool colours indicate lower contribution. Across the five examples, the strongest activations are concentrated over visible cellular structures, particularly the nucleus and surrounding cytoplasm, rather than being uniformly distributed over the background. This supports qualitative inspection of the model's attention, but does not by itself establish clinical validity or causal reasoning.",
    )

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
