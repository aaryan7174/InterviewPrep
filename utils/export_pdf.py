"""
PDF Export for Interview Feedback
"""

from typing import Dict, List, Any, Optional
from datetime import datetime
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


class PDFExporter:
    """Export interview feedback to PDF"""
    
    def __init__(self):
        """Initialize PDF exporter"""
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Setup custom paragraph styles"""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f4788'),
            spaceAfter=30,
            alignment=TA_CENTER
        ))
        
        # Heading style
        self.styles.add(ParagraphStyle(
            name='CustomHeading',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2c5aa0'),
            spaceAfter=12,
            spaceBefore=12
        ))
        
        # Score style
        self.styles.add(ParagraphStyle(
            name='ScoreStyle',
            parent=self.styles['Normal'],
            fontSize=14,
            textColor=colors.HexColor('#4a90e2'),
            spaceAfter=6
        ))
    
    def export_feedback(self, evaluation: Dict[str, Any], session_info: Dict[str, Any],
                        output_path: Optional[str] = None) -> str:
        """
        Export interview feedback to PDF
        
        Args:
            evaluation: Evaluation dictionary from evaluator
            session_info: Session information (role, date, etc.)
            output_path: Optional output file path
            
        Returns:
            Path to generated PDF file
        """
        if not output_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"interview_feedback_{timestamp}.pdf"
        
        # Create PDF document
        doc = SimpleDocTemplate(output_path, pagesize=letter)
        story = []
        
        # Title
        title = Paragraph("AI Interview Feedback Report", self.styles['CustomTitle'])
        story.append(title)
        story.append(Spacer(1, 0.2*inch))
        
        # Session Information
        story.append(self._create_session_info(session_info))
        story.append(Spacer(1, 0.3*inch))
        
        # Overall Score
        story.append(self._create_overall_score(evaluation))
        story.append(Spacer(1, 0.3*inch))
        
        # Detailed Scores
        story.append(self._create_detailed_scores(evaluation))
        story.append(Spacer(1, 0.3*inch))
        
        # STAR Analysis
        if evaluation.get("star_analysis"):
            story.append(self._create_star_analysis(evaluation["star_analysis"]))
            story.append(Spacer(1, 0.3*inch))
        
        # Speech Analysis
        if evaluation.get("speech_analysis"):
            story.append(self._create_speech_analysis(evaluation["speech_analysis"]))
            story.append(Spacer(1, 0.3*inch))
        
        # Strengths
        story.append(self._create_section("Strengths", evaluation.get("strengths", [])))
        story.append(Spacer(1, 0.2*inch))
        
        # Weaknesses
        story.append(self._create_section("Areas for Improvement", evaluation.get("weaknesses", [])))
        story.append(Spacer(1, 0.2*inch))
        
        # Actionable Improvements
        story.append(self._create_section("Actionable Improvements", evaluation.get("improvements", [])))
        story.append(Spacer(1, 0.3*inch))
        
        # Sample Improved Response
        if evaluation.get("sample_improved_response"):
            story.append(self._create_sample_response(evaluation["sample_improved_response"]))
            story.append(Spacer(1, 0.3*inch))
        
        # Summary
        if evaluation.get("summary"):
            story.append(self._create_summary(evaluation["summary"]))
        
        # Build PDF
        doc.build(story)
        
        return output_path
    
    def _create_session_info(self, session_info: Dict) -> Paragraph:
        """Create session information section"""
        role = session_info.get("role", "Unknown Role")
        date = session_info.get("date", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        
        info_text = f"""
        <b>Interview Role:</b> {role}<br/>
        <b>Date:</b> {date}
        """
        
        return Paragraph(info_text, self.styles['Normal'])
    
    def _create_overall_score(self, evaluation: Dict) -> Table:
        """Create overall score table"""
        overall_score = evaluation.get("overall_score", 0)
        
        # Color based on score
        if overall_score >= 80:
            color = colors.HexColor('#4caf50')  # Green
        elif overall_score >= 60:
            color = colors.HexColor('#ff9800')  # Orange
        else:
            color = colors.HexColor('#f44336')  # Red
        
        data = [
            ['Overall Score', f'{overall_score:.1f}/100']
        ]
        
        table = Table(data, colWidths=[4*inch, 2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), color),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 18),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('TOPPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.white)
        ]))
        
        return table
    
    def _create_detailed_scores(self, evaluation: Dict) -> Table:
        """Create detailed scores table"""
        scores = evaluation.get("scores", {})
        
        data = [['Category', 'Score']]
        for category, score in scores.items():
            category_name = category.replace('_', ' ').title()
            data.append([category_name, f'{score:.1f}/100'])
        
        table = Table(data, colWidths=[4*inch, 2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c5aa0')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')])
        ]))
        
        heading = Paragraph("<b>Detailed Scores</b>", self.styles['CustomHeading'])
        return [heading, Spacer(1, 0.1*inch), table]
    
    def _create_star_analysis(self, star_analysis: Dict) -> List:
        """Create STAR framework analysis section"""
        detected = star_analysis.get("detected", False)
        recommendation = star_analysis.get("recommendation", "")
        
        status = "✓ Detected" if detected else "✗ Not Detected"
        status_color = colors.HexColor('#4caf50') if detected else colors.HexColor('#f44336')
        
        heading = Paragraph("<b>STAR Framework Analysis</b>", self.styles['CustomHeading'])
        
        status_text = f'<font color="{status_color.hexval()}"><b>Status:</b> {status}</font>'
        status_para = Paragraph(status_text, self.styles['Normal'])
        
        rec_text = f"<b>Recommendation:</b> {recommendation}"
        rec_para = Paragraph(rec_text, self.styles['Normal'])
        
        return [heading, Spacer(1, 0.1*inch), status_para, Spacer(1, 0.05*inch), rec_para]
    
    def _create_speech_analysis(self, speech_analysis: Dict) -> List:
        """Create speech pattern analysis section"""
        heading = Paragraph("<b>Speech Pattern Analysis</b>", self.styles['CustomHeading'])
        
        filler_ratio = speech_analysis.get("filler_ratio", 0)
        hesitation = speech_analysis.get("hesitation_score", 0)
        monotony = speech_analysis.get("monotony_score", 0)
        
        analysis_text = f"""
        <b>Filler Word Ratio:</b> {filler_ratio:.1%}<br/>
        <b>Hesitation Score:</b> {hesitation:.2f}/1.0<br/>
        <b>Monotony Score:</b> {monotony:.2f}/1.0
        """
        analysis_para = Paragraph(analysis_text, self.styles['Normal'])
        
        recommendations = speech_analysis.get("recommendations", [])
        rec_items = []
        if recommendations:
            rec_text = "<b>Recommendations:</b><br/>"
            for rec in recommendations:
                rec_text += f"• {rec}<br/>"
            rec_para = Paragraph(rec_text, self.styles['Normal'])
            rec_items = [Spacer(1, 0.1*inch), rec_para]
        
        return [heading, Spacer(1, 0.1*inch), analysis_para] + rec_items
    
    def _create_section(self, title: str, items: List[str]) -> List:
        """Create a section with bullet points"""
        heading = Paragraph(f"<b>{title}</b>", self.styles['CustomHeading'])
        
        if not items:
            content = Paragraph("No items to display.", self.styles['Normal'])
            return [heading, Spacer(1, 0.1*inch), content]
        
        content_text = ""
        for item in items:
            content_text += f"• {item}<br/>"
        
        content = Paragraph(content_text, self.styles['Normal'])
        
        return [heading, Spacer(1, 0.1*inch), content]
    
    def _create_sample_response(self, sample: str) -> List:
        """Create sample improved response section"""
        heading = Paragraph("<b>Sample Improved Response</b>", self.styles['CustomHeading'])
        
        # Truncate if too long
        if len(sample) > 500:
            sample = sample[:500] + "..."
        
        sample_text = f'<i>"{sample}"</i>'
        sample_para = Paragraph(sample_text, self.styles['Normal'])
        
        return [heading, Spacer(1, 0.1*inch), sample_para]
    
    def _create_summary(self, summary: str) -> List:
        """Create summary section"""
        heading = Paragraph("<b>Summary</b>", self.styles['CustomHeading'])
        summary_para = Paragraph(summary, self.styles['Normal'])
        
        return [heading, Spacer(1, 0.1*inch), summary_para]


