from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT

# Read markdown file
with open('Project_Capabilities_Summary.md', 'r', encoding='utf-8') as f:
    md_content = f.read()

# Create Document
doc = Document()

# Parse markdown and add to document
lines = md_content.split('\n')
in_code_block = False
code_block = []

for line in lines:
    if line.startswith('# '):
        p = doc.add_heading(line[2:], level=1)
        p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    elif line.startswith('## '):
        doc.add_heading(line[3:], level=2)
    elif line.startswith('### '):
        doc.add_heading(line[4:], level=3)
    elif line.startswith('#### '):
        doc.add_heading(line[5:], level=4)
    elif line.startswith('```'):
        if not in_code_block:
            in_code_block = True
            code_block = []
        else:
            in_code_block = False
            if code_block:
                p = doc.add_paragraph('\n'.join(code_block))
                p.style = 'Normal'
                for run in p.runs:
                    run.font.name = 'Courier New'
                    run.font.size = Pt(9)
    elif in_code_block:
        code_block.append(line)
    elif line.startswith('- '):
        p = doc.add_paragraph(line[2:], style='List Bullet')
    elif line and line[0].isdigit() and '. ' in line[:3]:
        # Numbered list
        idx = line.index('. ')
        p = doc.add_paragraph(line[idx+2:], style='List Number')
    elif line.strip() == '':
        # Empty line
        pass
    else:
        # Regular paragraph
        if line.strip():
            doc.add_paragraph(line)

# Save document
doc.save('Project_Capabilities_Summary.docx')
print('✓ Document created successfully: Project_Capabilities_Summary.docx')
