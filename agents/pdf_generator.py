from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import Table
import os


def generate_pdf(report, image_path, heatmap_path):

    pdf_path = "static/medical_report.pdf"
    doc = SimpleDocTemplate(pdf_path)

    elements = []
    styles = getSampleStyleSheet()

    # Title
    elements.append(Paragraph("<b>AI-Assisted Medical Imaging Report</b>", styles["Title"]))
    elements.append(Spacer(1, 0.3 * inch))

    # Report Table Data
    data = [
        ["Imaging Modality", report["modality"]],
        ["Region Examined", report["region"]],
        ["Identified Issue", report["problem"]],
        ["Severity", report["severity"]],
        ["Confidence", f"{report['confidence']} %"],
        ["Pneumonia Probability", f"{report['pneumonia_prob']} %"],
        ["Normal Probability", f"{report['normal_prob']} %"],
        ["Next Steps", report["next_steps"]],
        ["Treatment Guidance", report["treatment"]],
    ]

    table = Table(data, colWidths=[2.5 * inch, 4 * inch])
    table.setStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('VALIGN', (0, 0), (-1, -1), 'TOP')
    ])

    elements.append(table)
    elements.append(Spacer(1, 0.5 * inch))

    # Add Images
    if os.path.exists(image_path):
        elements.append(Paragraph("<b>Original Scan</b>", styles["Heading3"]))
        elements.append(Image(image_path, width=4 * inch, height=4 * inch))
        elements.append(Spacer(1, 0.3 * inch))

    if os.path.exists(heatmap_path):
        elements.append(Paragraph("<b>AI Attention Map (Grad-CAM)</b>", styles["Heading3"]))
        elements.append(Image(heatmap_path, width=4 * inch, height=4 * inch))
        elements.append(Spacer(1, 0.3 * inch))

    doc.build(elements)

    return pdf_path