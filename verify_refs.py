"""Look up each @misc entry's title on arXiv (public titles only) and print best match + year. Manual compare of output."""
import subprocess, re, urllib.request, urllib.parse, time, xml.etree.ElementTree as ET, difflib, sys
b = open("paper/refs.bib").read()
for m in re.finditer(r"@misc\{(\w+),\s*title = \{\{(.*?)\}\}", b, re.S):
    k, ti = m.group(1), re.sub(r"\\&", "&", m.group(2)).strip()
    q = urllib.parse.quote(f'ti:"{ti}"'); u = f"https://export.arxiv.org/api/query?search_query={q}&max_results=1"
    try:
        x = ET.fromstring(subprocess.run(["curl","-sS","--max-time","30",u],capture_output=True,check=True).stdout); ns = {"a": "http://www.w3.org/2005/Atom"}; e = x.find("a:entry", ns)
        if e is None: print(k, "NOT FOUND", ti); continue
        t2 = " ".join(e.find("a:title", ns).text.split()); y = e.find("a:published", ns).text[:4]; r = difflib.SequenceMatcher(None, ti.lower(), t2.lower()).ratio()
        print(f"{k:22s} sim={r:.2f} arxiv_year={y}  {t2[:80]}")
    except Exception as ex: print(k, "ERR", ex)
    time.sleep(3)
