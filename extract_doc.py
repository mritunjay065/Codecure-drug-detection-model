from docx import Document
import os

# Get the path correctly
docx_path = os.path.join(os.path.expanduser('~'), 'OneDrive', 'Desktop', 'codecure', 'CodeCure_TrackA_Complete_Documentation.docx')
doc = Document(docx_path)

# Extract all text from the document
full_text = []
for para in doc.paragraphs:
    if para.text.strip():
        full_text.append(para.text)

# Also extract from tables if any
for table in doc.tables:
    for row in table.rows:
        for cell in row.cells:
            if cell.text.strip():
                full_text.append(cell.text)

# Write to a text file
with open('CodeCure_Documentation.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(full_text))

print("Documentation extracted successfully!")
print(f"Total lines: {len(full_text)}")
print("\nFirst 60 lines:")
print('\n'.join(full_text[:60]))
