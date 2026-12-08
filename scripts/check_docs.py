"""Check selected writing rules. This is not a complete STE language audit."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

def prose(path):
    text = path.read_text()
    if path.suffix == '.tex':
        text = text.split(r'\begin{document}', 1)[-1]
        for environment in ('equation', 'align', 'tabularx', 'verbatim', 'center', 'thebibliography'):
            text = re.sub(r'\\begin\{' + environment + r'\}.*?\\end\{' + environment + r'\}', ' ', text, flags=re.S)
        text = re.sub(r'\\\[.*?\\\]|\$.*?\$', ' SYMBOL ', text, flags=re.S)
        text = re.sub(r'\\(?:subsection|section)\*?\{[^}]*\}', '\n', text)
        text = re.sub(r'\\(?:code|url)\{[^}]*\}', ' IDENTIFIER ', text)
        text = re.sub(r'\\[A-Za-z]+\*?(?:\[[^]]*\])?', ' ', text)
        text = re.sub(r'\{[^{}]*\\[^{}]*\}', ' ', text)
    else:
        text = re.sub(r'```.*?```', ' ', text, flags=re.S)
        text = '\n'.join(line for line in text.splitlines() if not line.startswith(('#', '|', '- [')))
        text = re.sub(r'`[^`]*`', ' IDENTIFIER ', text)
        text = re.sub(r'https?://\S+', ' URL ', text)
    return text

def main():
    errors = []
    for name in ('README.md', 'AGENTS.md', 'docs/UR5e_Technical_Report.tex'):
        text = prose(ROOT / name)
        text = re.sub(r"\b\d+(?:\.\d+)+\b", "VERSION", text)
        for sentence in re.split(r'(?<!\d)[.!?](?!\d)', text):
            words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", sentence)
            if len(words) > 25:
                errors.append(f'{name}: {len(words)} words: ' + ' '.join(words[:18]))
        for word in ('colour', 'behaviour', 'centre', 'centered seated', 'bottom seating achieved'):
            if re.search(r'\b' + word + r'\b', text, re.I):
                errors.append(f'{name}: check inconsistent term: {word}')
    for message in errors:
        print(message)
    if errors:
        raise SystemExit(1)
    print('Selected sentence and terminology checks passed. Full STE compliance is not established.')

if __name__ == '__main__':
    main()
