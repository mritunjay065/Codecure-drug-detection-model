import zipfile
import xml.etree.ElementTree as ET
import re

docx_file = "temp_doc.docx"

try:
    with zipfile.ZipFile(docx_file, 'r') as zip_ref:
        xml_content = zip_ref.read('word/document.xml').decode('utf-8')
    
    # Parse XML
    root = ET.fromstring(xml_content)
    
    # Extract all text
    namespaces = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    
    paragraphs = root.findall('.//w:p', namespaces)
    
    all_text = []
    for para in paragraphs:
        texts = para.findall('.//w:t', namespaces)
        para_text = ''.join([t.text if t.text else '' for t in texts])
        all_text.append(para_text)
    
    # Write to file
    with open('CodeCure_Documentation.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_text))
    
    print(f"Successfully extracted {len(all_text)} lines")
    print("\n===== CONTENT (FIRST 120 LINES) =====\n")
    for line in all_text[:120]:
        if line.strip():
            print(line)
    
except Exception as e:
    import traceback
    print(f"Error: {e}")
    traceback.print_exc()
