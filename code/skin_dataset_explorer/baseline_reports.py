from __future__ import annotations

import io
from datetime import datetime
import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from openpyxl.styles import Alignment, Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


TEMPLATE_ROWS = [
    [1, "Image-only", "Ảnh tổn thương da", "Nhãn phân loại", "Baseline ảnh", "Accuracy, F1, AUC"],
    [2, "Metadata-only", "Metadata lâm sàng", "Nhãn phân loại", "Đánh giá vai trò metadata", "Accuracy, F1, AUC"],
    [3, "Image + metadata", "Ảnh + metadata", "Nhãn phân loại", "Baseline hợp nhất", "Accuracy, F1, AUC"],
    [4, "Multi-task", "Ảnh + metadata", "Nhiều đầu ra", "Baseline học đa nhiệm", "AUC, Dice/IoU nếu có mask"],
]
TEMPLATE_COLUMNS = ["STT", "Nhóm mô hình", "Đầu vào", "Đầu ra", "Vai trò", "Chỉ số đánh giá"]


def template_table(): return pd.DataFrame(TEMPLATE_ROWS, columns=TEMPLATE_COLUMNS)


def _shade(cell, fill="D9EAF7"):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement("w:shd"); shd.set(qn("w:fill"),fill); tcPr.append(shd)


def _run(paragraph, text, bold=False, size=12):
    run=paragraph.add_run(str(text)); run.bold=bold; run.font.name="Times New Roman"; run._element.rPr.rFonts.set(qn("w:eastAsia"),"Times New Roman"); run.font.size=Pt(size)


def _table(doc, df):
    table=doc.add_table(rows=1,cols=len(df.columns)); table.style="Table Grid"; table.alignment=WD_TABLE_ALIGNMENT.CENTER
    for i,col in enumerate(df.columns):
        cell=table.rows[0].cells[i]; _shade(cell); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER; p=cell.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER; _run(p,col,True)
    for values in df.fillna("").itertuples(index=False,name=None):
        cells=table.add_row().cells
        for i,value in enumerate(values): cells[i].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER; _run(cells[i].paragraphs[0],value)
    return table


def build_training_docx(result):
    doc=Document(); sec=doc.sections[0]; sec.top_margin=sec.bottom_margin=Cm(1.7); sec.left_margin=sec.right_margin=Cm(1.5)
    style=doc.styles["Normal"]; style.font.name="Times New Roman"; style._element.rPr.rFonts.set(qn("w:eastAsia"),"Times New Roman"); style.font.size=Pt(12)
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; _run(p,"BÁO CÁO XÂY DỰNG BASELINE",True,16)
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; _run(p,result["config"]["dataset_name"],True,14)
    doc.add_paragraph(f"Ngày tạo: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    doc.add_heading("Sản phẩm 2.2. Bảng baseline dự kiến",1); _table(doc,template_table())
    doc.add_heading("1. Cấu hình thực nghiệm",1)
    cfg=result["config"]
    config_df=pd.DataFrame([["Mô hình",cfg["model_key"]],["Số epoch",cfg["epochs"]],["Batch size",cfg["batch_size"]],["Learning rate",cfg["learning_rate"]],["Pretrained ImageNet","Có" if cfg["pretrained"] else "Không"],["Thiết bị",result["device"]],["Số mẫu training",result["train_rows"]],["Số mẫu validation",result["validation_rows"]]],columns=["Thông số","Giá trị"])
    _table(doc,config_df)
    doc.add_heading("2. Kết quả tốt nhất",1)
    metrics=pd.DataFrame([[k, f"{v:.4f}" if isinstance(v,float) else v] for k,v in result["metrics"].items()],columns=["Chỉ số","Kết quả"]); _table(doc,metrics)
    doc.add_paragraph(f"Epoch tốt nhất: {result['best_epoch']}")
    doc.add_heading("3. Lịch sử huấn luyện",1); _table(doc,pd.DataFrame(result["history"]).round(4))
    buffer=io.BytesIO(); doc.save(buffer); return buffer.getvalue()


def build_training_xlsx(result):
    output=io.BytesIO()
    with pd.ExcelWriter(output,engine="openpyxl") as writer:
        template_table().to_excel(writer,sheet_name="Baseline_du_kien",index=False)
        pd.DataFrame([result["config"]]).to_excel(writer,sheet_name="Cau_hinh",index=False)
        pd.DataFrame([result["metrics"]]).to_excel(writer,sheet_name="Ket_qua",index=False)
        pd.DataFrame(result["history"]).to_excel(writer,sheet_name="Lich_su",index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes="A2"
            for c in ws[1]: c.font=Font(name="Times New Roman",size=12,bold=True); c.fill=PatternFill("solid",fgColor="D9EAF7"); c.alignment=Alignment(horizontal="center",wrap_text=True)
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width=min(max(12,max(len(str(c.value or "")) for c in col)+2),40)
    return output.getvalue()


def build_training_pdf(result):
    regular, bold = "Helvetica", "Helvetica-Bold"
    try:
        pdfmetrics.registerFont(TTFont("DejaVuSans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
        pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
        regular, bold = "DejaVuSans", "DejaVuSans-Bold"
    except Exception:
        pass
    output=io.BytesIO(); doc=SimpleDocTemplate(output,pagesize=landscape(A4),leftMargin=1.2*cm,rightMargin=1.2*cm,topMargin=1.2*cm,bottomMargin=1.2*cm)
    styles=getSampleStyleSheet(); title=ParagraphStyle("t",parent=styles["Title"],fontName=bold,fontSize=16,alignment=TA_CENTER,spaceAfter=8); heading=ParagraphStyle("h",parent=styles["Heading2"],fontName=bold,fontSize=12,spaceBefore=8,spaceAfter=5); body=ParagraphStyle("b",parent=styles["BodyText"],fontName=regular,fontSize=8,leading=10)
    story=[Paragraph("BÁO CÁO XÂY DỰNG BASELINE",title),Paragraph(result["config"]["dataset_name"],title),Paragraph("Sản phẩm 2.2. Bảng baseline dự kiến",heading)]
    base=template_table(); data=[[Paragraph(str(c),body) for c in base.columns]]+[[Paragraph(str(v),body) for v in row] for row in base.values]
    table=Table(data,colWidths=[1.1*cm,3.7*cm,4.1*cm,3.8*cm,4.3*cm,4.8*cm],repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#D9EAF7")),("GRID",(0,0),(-1,-1),.5,colors.black),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4)])); story += [table,Spacer(1,10),Paragraph("Kết quả tốt nhất",heading)]
    metric_data=[[Paragraph("Chỉ số",body),Paragraph("Kết quả",body)]]+[[Paragraph(k,body),Paragraph(f"{v:.4f}" if isinstance(v,float) else str(v),body)] for k,v in result["metrics"].items()]
    mt=Table(metric_data,colWidths=[8*cm,5*cm]); mt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#D9EAF7")),("GRID",(0,0),(-1,-1),.5,colors.black),("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
    story += [mt,Spacer(1,8),Paragraph(f"Epoch tốt nhất: {result['best_epoch']}; training: {result['train_rows']} mẫu; validation: {result['validation_rows']} mẫu.",body)]
    doc.build(story); return output.getvalue()
