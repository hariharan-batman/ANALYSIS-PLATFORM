"""Fix indentation issues in page1.py and page14.py"""

def fix_indentation(file_path, start_line, end_line):
    """Add 4 spaces to all lines between start_line and end_line that have content"""
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    modified_count = 0
    for i in range(start_line - 1, min(end_line, len(lines))):
        line = lines[i]
        # Skip empty lines or lines with only whitespace
        if line.strip() == '':
            continue
        # Add 4 spaces to the beginning of any non-empty line
        lines[i] = '    ' + line
        modified_count += 1
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print(f"Modified {modified_count} lines in {file_path}")
    return modified_count

# Fix page1.py (lines 1664-2127)
print("Fixing page1.py...")
count1 = fix_indentation(r"d:\notes\app\pages\page1.py", 1664, 2127)

# Fix page14.py (lines 2326-2800)  
print("Fixing page14.py...")
count2 = fix_indentation(r"d:\notes\app\pages\page14.py", 2326, 2800)

print(f"\nTotal lines fixed: {count1 + count2}")
print("Done!")
