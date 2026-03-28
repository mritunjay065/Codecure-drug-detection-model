from docx import Document
import os

try:
    # List files in current directory
    cwd = os.getcwd()
    print(f"Current working directory: {cwd}")
    print("\nFiles in current directory:")
    for f in os.listdir(cwd):
        print(f"  {f}")
    
    # Find the docx file
    docx_file = None
    for f in os.listdir(cwd):
        if f.endswith('.docx'):
            docx_file = f
            break
    
    if not docx_file:
        print("No .docx file found!")
        exit(1)
    
    print(f"\nOpening: {docx_file}")
    doc = Document(docx_file)
    
    # Extract all text
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)
    
    # Extract from tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    full_text.append(cell.text)
    
    # Write to file
    with open('CodeCure_Documentation.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(full_text))
    
    print(f"\nDocumentation extracted successfully!")
    print(f"Total lines: {len(full_text)}")
    print("\n===== FIRST 80 LINES =====\n")
    print('\n'.join(full_text[:80]))

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
