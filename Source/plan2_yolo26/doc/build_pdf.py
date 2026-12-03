# -*- coding: utf-8 -*-
"""将 README.md 生成为 PDF(放到本 doc 目录)。

方案: Markdown -> HTML(带中文/表格/代码样式) -> Chrome/Edge 无头打印 PDF。
用法: python build_pdf.py
"""

import os
import subprocess
import sys

import markdown

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
MD_PATH = os.path.join(ROOT, "README.md")
HTML_PATH = os.path.join(BASE, "_readme.html")
PDF_PATH = os.path.join(BASE, "README.pdf")

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<style>
  @page {{ size: A4; margin: 16mm 14mm; }}
  body {{ font-family: "Microsoft YaHei","微软雅黑","SimSun",sans-serif;
          font-size: 10.5pt; line-height: 1.7; color: #222; }}
  h1 {{ font-size: 19pt; border-bottom: 2px solid #333; padding-bottom: 6px; }}
  h2 {{ font-size: 15pt; border-bottom: 1px solid #bbb; padding-bottom: 4px; margin-top: 22px; }}
  h3 {{ font-size: 12.5pt; margin-top: 16px; }}
  p, li {{ font-size: 10.5pt; }}
  code {{ font-family: Consolas,"Courier New",monospace; background: #f2f2f2;
          padding: 1px 4px; border-radius: 3px; font-size: 9.5pt; }}
  pre {{ background: #f6f8fa; border: 1px solid #ddd; border-radius: 5px;
         padding: 8px 10px; overflow-x: auto; page-break-inside: avoid; }}
  pre code {{ background: none; padding: 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 8px 0; page-break-inside: avoid; }}
  th, td {{ border: 1px solid #ccc; padding: 5px 8px; font-size: 10pt; text-align: left; }}
  th {{ background: #f0f0f0; }}
  blockquote {{ color: #555; border-left: 4px solid #ddd; margin: 8px 0; padding: 2px 12px; }}
  hr {{ border: none; border-top: 1px solid #ddd; margin: 16px 0; }}
</style></head>
<body>
{body}
</body></html>
"""


def find_browser():
    for b in BROWSERS:
        if os.path.exists(b):
            return b
    return None


def main():
    if not os.path.exists(MD_PATH):
        print("README.md not found:", MD_PATH)
        sys.exit(1)
    browser = find_browser()
    if not browser:
        print("Chrome/Edge not found; install one to print PDF.")
        sys.exit(1)

    body = markdown.markdown(
        open(MD_PATH, encoding="utf-8").read(),
        extensions=["extra", "toc", "sane_lists"],
    )
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(TEMPLATE.format(body=body))

    url = "file:///" + HTML_PATH.replace("\\", "/")
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--print-to-pdf=" + PDF_PATH,
        url,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if not os.path.exists(PDF_PATH):
        print("PDF generation failed:\n", r.stdout, r.stderr)
        sys.exit(1)
    try:
        os.remove(HTML_PATH)
    except OSError:
        pass
    print("PDF ->", PDF_PATH, "(%.0f KB)" % (os.path.getsize(PDF_PATH) / 1024))


if __name__ == "__main__":
    main()
