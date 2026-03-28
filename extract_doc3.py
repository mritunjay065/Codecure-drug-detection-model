import zipfile
import xml.etree.ElementTree as ET

docx_file = "CodeCure_TrackA_Complete_Documentation.docx"

try:
    with zipfile.ZipFile(docx_file, 'r') as zip_ref:
        # Read the main document XML
        xml_content = zip_ref.read('word/document.xml')
        
    # Parse XML
    root = ET.fromstring(xml_content)
    
    # Extract all text
    # Namespaces in Word documents
    namespaces = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    
    paragraphs = root.findall('.//w:p', namespaces)
    print(f"Found {len(paragraphs)} paragraphs")
    
    all_text = []
    for para in paragraphs:
        texts = para.findall('.//w:t', namespaces)
        para_text = ''.join([t.text for t in texts if t.text])
        if para_text.strip():
            all_text.append(para_text)
    
    print("\n===== EXTRACTED CONTENT (FIRST 100 LINES) =====\n")
    for i, line in enumerate(all_text[:100]):
        print(line)
        
    # Save to file
    with open('CodeCure_Documentation.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_text))
        
    print(f"\n\nTotal lines extracted: {len(all_text)}")
    print("Saved to CodeCure_Documentation.txt")
    
except Exception as e:
    import traceback
    print(f"Error: {e}")
    traceback.print_exc()
