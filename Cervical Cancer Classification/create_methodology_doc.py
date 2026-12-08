"""Build the methodology section document for the cervical cell classification study."""
from pathlib import Path
import csv

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "methodology_build"
OUTPUT = ROOT / "Cervical_Cell_Classification_Methodology.docx"
ARCHITECTURE = Path("/Users/mayureshkasabe/Downloads/Review 2.pdf (1).png")
CSV_PATH = Path("/Users/mayureshkasabe/Downloads/paper_model_comparison.csv")

NAVY = "17365D"
LIGHT_BLUE = "EAF2F8"
PALE = "F7F9FB"
GRID = "D9D9D9"


def set_cell_shading(cell, fill):
    props = cell._tc.get_or_add_tcPr()
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), fill)
    props.append(shade)


def set_cell_border(cell, color=GRID):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = qn(f"w:{edge}")
        el = borders.find(tag)
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "6")
        el.set(qn("w:color"), color)


def set_cell_margin(cell, top=100, start=120, bottom=100, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    mar = tc_pr.first_child_found_in("w:tcMar")
    if mar is None:
        mar = OxmlElement("w:tcMar")
        tc_pr.append(mar)
    for side, val in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            mar.append(node)
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")


def set_table_width(cell, inches):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(inches * 1440)))
    tc_w.set(qn("w:type"), "dxa")


def prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def add_text(paragraph, text, bold=False, italic=False, size=None, color=None):
    run = paragraph.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    run.font.name = "Aptos"
    return run


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.space_before = Pt(13 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(5)
    add_text(p, text, bold=True, size=14 if level == 1 else 12, color="000000")
    return p


def add_body(doc, text, before=0, after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    add_text(p, text, size=11)
    return p


def math_run(text):
    run = OxmlElement("m:r")
    rpr = OxmlElement("m:rPr")
    font = OxmlElement("w:rFonts")
    font.set(qn("w:ascii"), "Cambria Math")
    font.set(qn("w:hAnsi"), "Cambria Math")
    rpr.append(font)
    run.append(rpr)
    text_node = OxmlElement("m:t")
    text_node.text = text
    run.append(text_node)
    return run


def math_script(base, sub=None, sup=None):
    if sub is not None and sup is not None:
        node = OxmlElement("m:sSubSup")
        base_tag, sub_tag, sup_tag = "m:e", "m:sub", "m:sup"
        for tag, value in ((base_tag, base), (sub_tag, sub), (sup_tag, sup)):
            child = OxmlElement(tag); child.append(math_run(value)); node.append(child)
        return node
    if sub is not None:
        node = OxmlElement("m:sSub")
        for tag, value in (("m:e", base), ("m:sub", sub)):
            child = OxmlElement(tag); child.append(math_run(value)); node.append(child)
        return node
    node = OxmlElement("m:sSup")
    for tag, value in (("m:e", base), ("m:sup", sup)):
        child = OxmlElement(tag); child.append(math_run(value)); node.append(child)
    return node


def math_fraction(numerator, denominator):
    fraction = OxmlElement("m:f")
    for tag, content in (("m:num", numerator), ("m:den", denominator)):
        child = OxmlElement(tag)
        if isinstance(content, list):
            for item in content:
                child.append(math_run(item) if isinstance(item, str) else item)
        else:
            child.append(math_run(content))
        fraction.append(child)
    return fraction


def add_equation(doc, parts):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    math_para = OxmlElement("m:oMathPara")
    math = OxmlElement("m:oMath")
    for part in parts:
        math.append(math_run(part) if isinstance(part, str) else part)
    math_para.append(math)
    p._p.append(math_para)
    return p


def get_metrics():
    needed = {"accuracy", "macro_precision", "macro_recall", "macro_f1"}
    records = {}
    with CSV_PATH.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["metric"] in needed:
                records.setdefault(row["model"], {})[row["metric"]] = float(row["mean"])
    order = [("densenet121", "DenseNet-121"), ("efficientnet_b0", "EfficientNet-B0"),
             ("resnet18", "ResNet-18"), ("convnext_tiny", "ConvNeXt-Tiny")]
    return [(label, records[key]) for key, label in order]


def add_results_table(doc):
    doc.add_page_break()
    heading = add_heading(doc, "Model Comparison Results", 1)
    heading.paragraph_format.keep_with_next = True
    caption = doc.add_paragraph()
    caption.paragraph_format.space_after = Pt(5)
    add_text(caption, "Table 1. Macro-averaged results from five-fold source-group-aware cross-validation.", italic=True, size=10)
    table = doc.add_table(rows=1, cols=5)
    table.autofit = False
    widths = [1.75, 1.12, 1.12, 1.12, 1.12]
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score"]
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_table_width(cell, widths[i]); set_cell_shading(cell, NAVY); set_cell_border(cell); set_cell_margin(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_text(p, header, bold=True, size=10, color="FFFFFF")
    prevent_row_split(table.rows[0])
    for row_index, (label, values) in enumerate(get_metrics()):
        cells = table.add_row().cells
        fill = "FFFFFF" if row_index % 2 == 0 else LIGHT_BLUE
        values_row = [label, *(f"{100 * values[m]:.2f}%" for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1"))]
        for i, value in enumerate(values_row):
            cell = cells[i]
            set_table_width(cell, widths[i]); set_cell_shading(cell, fill); set_cell_border(cell); set_cell_margin(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_text(p, value, bold=(row_index == 0), size=10)
        prevent_row_split(table.rows[-1])
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(5); p.paragraph_format.line_spacing = 1.15
    add_text(p, "Interpretation. ", bold=True, size=11)
    add_text(p, "DenseNet-121 achieved the highest observed macro F1-score (96.52%) and accuracy (96.52%). All models produced consistently high macro-averaged precision and recall, indicating balanced performance across the five classes. The reported values are averaged across five source-group-aware folds; they should be interpreted as comparative estimates rather than proof of clinical superiority.", size=11)


def configure(doc):
    section = doc.sections[0]
    section.top_margin = Inches(0.65); section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.72); section.right_margin = Inches(0.72)
    section.page_width = Inches(8.5); section.page_height = Inches(11)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Aptos"; normal.font.size = Pt(11); normal.font.color.rgb = RGBColor(0, 0, 0)
    for name in ("Heading 1", "Heading 2"):
        styles[name].font.name = "Aptos"; styles[name].font.color.rgb = RGBColor(0, 0, 0)
    title = styles["Title"]
    title.font.name = "Aptos Display"; title.font.size = Pt(21); title.font.bold = True; title.font.color.rgb = RGBColor(0, 0, 0)
    title_ppr = title.element.find(qn("w:pPr"))
    if title_ppr is not None:
        title_border = title_ppr.find(qn("w:pBdr"))
        if title_border is not None:
            title_ppr.remove(title_border)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text(footer, "Cervical Cell Classification Study", size=9, color="555555")


def main():
    doc = Document()
    configure(doc)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(5)
    add_text(title, "Methodology for Cervical Cell Image Classification", bold=True, size=21)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(13)
    add_text(subtitle, "SIPaKMeD Dataset  •  Transfer Learning  •  Group Aware Cross Validation", size=11, color="555555")

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8); p.paragraph_format.line_spacing = 1.15
    add_text(p, "This methodology evaluates four pretrained convolutional neural networks for five-class cervical cell image classification. The pipeline uses the SIPaKMeD dataset, controlled image preprocessing and augmentation, source-group-aware validation, and Grad-CAM-based visual interpretation. The aim is to compare models fairly while reducing leakage from visually related images.", size=11)

    add_heading(doc, "Proposed System Architecture", 1)
    fig = doc.add_paragraph(); fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fig.paragraph_format.space_after = Pt(2)
    fig.add_run().add_picture(str(ARCHITECTURE), width=Inches(6.75))
    caption = doc.add_paragraph(); caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_after = Pt(8)
    add_text(caption, "Figure 1. End-to-end system architecture for five-class cervical cell image classification.", italic=True, size=10)
    add_body(doc, "The system begins with 4,049 SIPaKMeD cell images from five morphological classes: Dyskeratotic, Koilocytotic, Metaplastic, Parabasal, and Superficial-Intermediate. Images are resized and normalized before being passed to four transfer-learning backbones: ConvNeXt-Tiny, EfficientNet-B0, ResNet-18, and DenseNet-121. Each backbone outputs a feature representation that is mapped to one of the five study classes. The normal, abnormal, and benign labels shown in the architecture provide a clinical grouping for presentation; the trained task remains a five-class classification problem.")

    add_heading(doc, "Image Preprocessing and Augmentation", 1)
    add_body(doc, "All images are converted to RGB and resized to 224 × 224 pixels. Evaluation images are normalized using ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). During training only, random horizontal flipping, random rotation within ±10 degrees, and mild brightness, contrast, and saturation jitter are applied. These transformations increase visual diversity while preserving the diagnostic cell morphology.")

    add_heading(doc, "Model Training and Validation", 1)
    add_body(doc, "The models are initialized with ImageNet-pretrained weights from the PyTorch model library. The final classification layer of every backbone is replaced with a five-output layer. Training uses AdamW optimization with a learning rate of 1 × 10⁻⁴ and weight decay of 1 × 10⁻⁴. Cross-entropy loss is minimized, and macro F1-score on the validation partition is used for checkpoint selection and early stopping, with a maximum of 50 epochs and patience of 10 epochs.")
    add_body(doc, "To prevent related cells from appearing in both training and testing, evaluation uses five-fold stratified group cross-validation. A source group is derived from the common filename prefix of related images. Each group remains entirely within one fold, while class proportions are preserved as far as possible. This protocol reports performance on approximately 4,049 images while guarding against optimistic estimates caused by source-group leakage.")

    add_heading(doc, "Learning Objective", 1)
    add_body(doc, "For an image x, the network produces logits z for C = 5 classes. The softmax function converts these logits into class probabilities, and cross-entropy compares the predicted distribution with the one-hot ground-truth label y.")
    add_equation(doc, ["p(c|x) = ", math_fraction([math_script("e", sup="zᶜ")], [math_script("∑", sub="j=1", sup="C"), math_script("e", sup="zʲ")])])
    add_equation(doc, [math_script("ℒ", sub="CE"), " = −", math_script("∑", sub="c=1", sup="C"), math_script("y", sub="c"), " log p(c|x)"])

    add_heading(doc, "Evaluation Metrics", 1)
    add_body(doc, "Performance is reported using macro-averaged precision, recall, and F1-score, together with accuracy. Macro averaging gives every class equal weight, which is useful when reporting balanced performance across cell types. TP, TN, FP, and FN denote true positive, true negative, false positive, and false negative predictions, respectively.")
    add_equation(doc, ["Precision = ", math_fraction("TP", "TP + FP"), "     Recall = ", math_fraction("TP", "TP + FN")])
    add_equation(doc, [math_script("F", sub="1"), " = 2 · ", math_fraction("Precision · Recall", "Precision + Recall"), "     Accuracy = ", math_fraction("TP + TN", "TP + TN + FP + FN")])

    add_results_table(doc)

    add_heading(doc, "Grad CAM Based Model Interpretation", 1)
    add_body(doc, "Grad-CAM is applied to DenseNet-121, the model with the highest observed macro F1-score, to make individual predictions easier to inspect. For a predicted class c, gradients of the pre-softmax class score yᶜ are back-propagated to the final convolutional feature maps Aᵏ. In this implementation, the target layer is DenseNet-121's features.norm5 layer, which represents the final convolutional feature representation before the classifier.")
    add_body(doc, "The gradients are spatially averaged to obtain an importance weight αᶜₖ for each feature map. These weights are combined with the feature maps and passed through ReLU to form a class-discriminative heatmap.")
    add_equation(doc, [math_script("α", sub="k", sup="c"), " = ", math_fraction("1", "Z"), " ∑ᵢ ∑ⱼ ", math_fraction(["∂", math_script("y", sup="c")], ["∂", math_script("A", sub="ij", sup="k")])])
    add_equation(doc, [math_script("L", sub="Grad-CAM", sup="c"), " = ReLU(", math_script("∑", sub="k"), " ", math_script("α", sub="k", sup="c"), math_script("A", sup="k"), ")"])
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(4); p.paragraph_format.line_spacing = 1.15
    add_text(p, "Why Grad-CAM is used. ", bold=True, size=11)
    add_text(p, "The resulting heatmap is overlaid on the original cell image to show the regions that most influenced the selected class score. It helps determine whether the model focuses on meaningful cellular structures, such as the nucleus and surrounding cytoplasm, rather than slide borders or background artefacts. Grad-CAM therefore provides qualitative interpretability for the proposed system; it does not by itself establish clinical validity or causal reasoning.", size=11)

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
