"""
PDF Report Generator for Lung Cancer Classification.
Generates professional medical-style reports with predictions and visualizations.
"""
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List
import io
import base64

sys.path.insert(0, str(Path(__file__).parent))

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    PageBreak, HRFlowable
)
from reportlab.graphics.shapes import Drawing, Rect
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.charts.legends import Legend
from PIL import Image as PILImage
import numpy as np

from src.config import CLASS_NAMES, CLASS_COLORS


class ReportGenerator:
    """Generate professional PDF reports for lung cancer predictions."""
    
    def __init__(self, output_dir: str = "reports"):
        """
        Initialize the report generator.
        
        Args:
            output_dir: Directory to save generated reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.styles = getSampleStyleSheet()
        self._create_custom_styles()
        
    def _create_custom_styles(self):
        """Create custom paragraph styles."""
        self.styles.add(ParagraphStyle(
            name='ReportTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            textColor=colors.HexColor('#1a1a2e'),
            alignment=1  # Center
        ))
        
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=16,
            spaceBefore=20,
            spaceAfter=10,
            textColor=colors.HexColor('#667eea')
        ))
        
        self.styles.add(ParagraphStyle(
            name='SubHeader',
            parent=self.styles['Heading3'],
            fontSize=12,
            spaceBefore=10,
            spaceAfter=5,
            textColor=colors.HexColor('#333333')
        ))
        
        self.styles.add(ParagraphStyle(
            name='BodyText',
            parent=self.styles['Normal'],
            fontSize=10,
            spaceBefore=5,
            spaceAfter=5,
            textColor=colors.HexColor('#444444')
        ))
        
        self.styles.add(ParagraphStyle(
            name='Disclaimer',
            parent=self.styles['Normal'],
            fontSize=8,
            textColor=colors.HexColor('#888888'),
            alignment=1
        ))
        
        self.styles.add(ParagraphStyle(
            name='ResultHighlight',
            parent=self.styles['Normal'],
            fontSize=14,
            textColor=colors.HexColor('#e74c3c'),
            fontName='Helvetica-Bold',
            alignment=1
        ))
        
    def _create_header(self, canvas, doc):
        """Add header to each page."""
        canvas.saveState()
        canvas.setFillColor(colors.HexColor('#667eea'))
        canvas.rect(0, A4[1] - 50, A4[0], 50, fill=1, stroke=0)
        
        canvas.setFillColor(colors.white)
        canvas.setFont('Helvetica-Bold', 14)
        canvas.drawString(1*cm, A4[1] - 32, "🫁 Lung Cancer Classification Report")
        
        canvas.setFont('Helvetica', 9)
        canvas.drawRightString(A4[0] - 1*cm, A4[1] - 32, 
                               f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        canvas.restoreState()
        
    def _create_footer(self, canvas, doc):
        """Add footer to each page."""
        canvas.saveState()
        canvas.setFillColor(colors.HexColor('#cccccc'))
        canvas.setFont('Helvetica', 8)
        canvas.drawCentredString(
            A4[0]/2, 30,
            f"Page {doc.page} | For Research Purposes Only | Not for Clinical Diagnosis"
        )
        canvas.restoreState()
        
    def _add_image(self, image_data, width=4*inch, height=4*inch) -> Optional[Image]:
        """Convert image data to ReportLab Image."""
        try:
            if isinstance(image_data, np.ndarray):
                pil_img = PILImage.fromarray(image_data)
            elif isinstance(image_data, PILImage.Image):
                pil_img = image_data
            else:
                return None
                
            # Save to bytes
            img_buffer = io.BytesIO()
            pil_img.save(img_buffer, format='PNG')
            img_buffer.seek(0)
            
            return Image(img_buffer, width=width, height=height)
        except Exception as e:
            print(f"Error adding image: {e}")
            return None
            
    def _create_probability_table(self, probabilities: Dict) -> Table:
        """Create a styled table showing class probabilities."""
        # Table data
        data = [['Classification', 'Probability', 'Confidence']]
        
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        
        for cls, prob in sorted_probs:
            confidence_bar = '█' * int(prob * 20) + '░' * (20 - int(prob * 20))
            data.append([cls, f'{prob*100:.2f}%', confidence_bar])
        
        table = Table(data, colWidths=[2.5*inch, 1*inch, 2*inch])
        
        # Style
        style = TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('TOPPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f5f5f5')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.white),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f9f9f9')]),
        ])
        
        # Highlight top prediction
        style.add('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#e8f5e9'))
        style.add('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold')
        
        table.setStyle(style)
        return table
        
    def generate_report(
        self,
        prediction: Dict,
        original_image: Optional[np.ndarray] = None,
        gradcam_image: Optional[np.ndarray] = None,
        patient_id: str = None,
        notes: str = None,
        filename: str = None
    ) -> str:
        """
        Generate a comprehensive PDF report.
        
        Args:
            prediction: Prediction results dictionary
            original_image: Original input image
            gradcam_image: GradCAM visualization
            patient_id: Optional patient identifier
            notes: Additional notes
            filename: Output filename (auto-generated if None)
            
        Returns:
            Path to the generated PDF file
        """
        # Generate filename
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            patient_str = f"_{patient_id}" if patient_id else ""
            filename = f"lung_cancer_report{patient_str}_{timestamp}.pdf"
            
        output_path = self.output_dir / filename
        
        # Create document
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            topMargin=60,
            bottomMargin=50,
            leftMargin=50,
            rightMargin=50
        )
        
        # Build content
        story = []
        
        # Title
        story.append(Spacer(1, 20))
        story.append(Paragraph("Lung Cancer Classification Report", self.styles['ReportTitle']))
        story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#667eea')))
        story.append(Spacer(1, 20))
        
        # Patient/Study Information
        story.append(Paragraph("Study Information", self.styles['SectionHeader']))
        
        info_data = [
            ['Report ID:', datetime.now().strftime('%Y%m%d%H%M%S')],
            ['Date:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            ['Patient ID:', patient_id or 'Not Specified'],
            ['Analysis Type:', 'AI-Assisted Lung Classification'],
        ]
        
        info_table = Table(info_data, colWidths=[1.5*inch, 4*inch])
        info_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#667eea')),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(info_table)
        story.append(Spacer(1, 20))
        
        # Primary Diagnosis
        story.append(Paragraph("Primary Finding", self.styles['SectionHeader']))
        story.append(Spacer(1, 10))
        
        diagnosis_text = f"<b>{prediction['predicted_class']}</b>"
        story.append(Paragraph(diagnosis_text, self.styles['ResultHighlight']))
        
        confidence_text = f"Confidence: {prediction['confidence']*100:.1f}%"
        story.append(Paragraph(confidence_text, self.styles['BodyText']))
        story.append(Spacer(1, 20))
        
        # Class Probabilities
        story.append(Paragraph("Classification Probabilities", self.styles['SectionHeader']))
        story.append(self._create_probability_table(prediction['probabilities']))
        story.append(Spacer(1, 20))
        
        # Images
        if original_image is not None or gradcam_image is not None:
            story.append(Paragraph("Image Analysis", self.styles['SectionHeader']))
            
            images_row = []
            
            if original_image is not None:
                img = self._add_image(original_image, width=2.5*inch, height=2.5*inch)
                if img:
                    images_row.append([img, 'Original Image'])
                    
            if gradcam_image is not None:
                img = self._add_image(gradcam_image, width=2.5*inch, height=2.5*inch)
                if img:
                    images_row.append([img, 'GradCAM Visualization'])
                    
            if images_row:
                img_data = [[row[0] for row in images_row]]
                caption_data = [[Paragraph(row[1], self.styles['BodyText']) for row in images_row]]
                
                all_data = img_data + caption_data
                img_table = Table(all_data)
                img_table.setStyle(TableStyle([
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ]))
                story.append(img_table)
                story.append(Spacer(1, 20))
        
        # Notes
        if notes:
            story.append(Paragraph("Additional Notes", self.styles['SectionHeader']))
            story.append(Paragraph(notes, self.styles['BodyText']))
            story.append(Spacer(1, 20))
        
        # Classification Guide
        story.append(PageBreak())
        story.append(Paragraph("Classification Reference Guide", self.styles['SectionHeader']))
        
        class_descriptions = [
            ("Normal Lung Tissue", "No abnormalities detected. Lung tissue appears healthy."),
            ("Benign Lung Tumors", "Non-cancerous growths that typically don't spread."),
            ("Malignant Lung Tumors", "Cancerous tumors requiring immediate attention."),
            ("Lung Adenocarcinoma", "Most common type of lung cancer, originating in mucus-producing glands."),
            ("Squamous Cell Carcinoma", "Cancer in the thin, flat cells lining the bronchial tubes."),
            ("Large Cell Carcinoma", "Fast-growing cancer that can appear in any part of the lung."),
        ]
        
        for name, desc in class_descriptions:
            story.append(Paragraph(f"<b>{name}</b>", self.styles['SubHeader']))
            story.append(Paragraph(desc, self.styles['BodyText']))
        
        story.append(Spacer(1, 30))
        
        # Disclaimer
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cccccc')))
        story.append(Spacer(1, 10))
        disclaimer = """
        <b>DISCLAIMER:</b> This report is generated by an AI-based classification system for 
        research and educational purposes only. It should NOT be used as a substitute for 
        professional medical diagnosis. Always consult with qualified healthcare professionals 
        for medical decisions. The developers assume no liability for decisions made based on this report.
        """
        story.append(Paragraph(disclaimer, self.styles['Disclaimer']))
        
        # Build PDF
        doc.build(story, onFirstPage=self._on_page, onLaterPages=self._on_page)
        
        print(f"✅ Report generated: {output_path}")
        return str(output_path)
    
    def _on_page(self, canvas, doc):
        """Called for each page."""
        self._create_header(canvas, doc)
        self._create_footer(canvas, doc)


def generate_report(
    prediction: Dict,
    original_image: Optional[np.ndarray] = None,
    gradcam_image: Optional[np.ndarray] = None,
    patient_id: str = None,
    output_dir: str = "reports"
) -> str:
    """
    Convenience function to generate a PDF report.
    
    Args:
        prediction: Prediction dictionary
        original_image: Original input image
        gradcam_image: GradCAM visualization
        patient_id: Patient identifier
        output_dir: Output directory
        
    Returns:
        Path to generated PDF
    """
    generator = ReportGenerator(output_dir)
    return generator.generate_report(
        prediction=prediction,
        original_image=original_image,
        gradcam_image=gradcam_image,
        patient_id=patient_id
    )


if __name__ == "__main__":
    # Demo report generation
    demo_prediction = {
        "predicted_class": "Lung Adenocarcinoma",
        "predicted_index": 3,
        "confidence": 0.87,
        "probabilities": {
            "Normal Lung Tissue": 0.02,
            "Benign Lung Tumors": 0.03,
            "Malignant Lung Tumors": 0.05,
            "Lung Adenocarcinoma": 0.87,
            "Squamous Cell Carcinoma": 0.02,
            "Large Cell Carcinoma": 0.01
        }
    }
    
    print("Generating demo report...")
    report_path = generate_report(
        prediction=demo_prediction,
        patient_id="DEMO-001"
    )
    print(f"Demo report saved to: {report_path}")
