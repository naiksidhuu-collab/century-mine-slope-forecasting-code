"""Check every reference-list entry of the manuscript against Crossref (or DataCite for Zenodo DOIs) metadata.
Writes references/REFERENCE_VERIFICATION.csv. Metadata only: whether a source supports the sentence that cites it is
not checked here and is recorded as such.  Usage: python -I tools/verify_references.py <manuscript.md> <out.csv>"""
import sys, re, json, csv, time, unicodedata, urllib.request, urllib.parse
MS, OUT = sys.argv[1], sys.argv[2]
txt = open(MS, encoding='utf-8').read()
refs = [l[2:].strip() for l in txt.split('\n# References')[-1].split('\n') if l.startswith('- ')] if '\n# References' in txt else []
if not refs:
    sec = re.split(r'\n#+ *References *\n', txt)[-1]; refs = [l[2:].strip() for l in sec.split('\n') if l.startswith('- ')]
def norm(s): return re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKD', s or '').encode('ascii', 'ignore').decode().lower())
def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'reference-check/1.0'})
    for i in range(6):
        try: return json.load(urllib.request.urlopen(req, timeout=30))
        except Exception as e: err = e; time.sleep(5)
    raise err
rows = []
body = txt.split('References')[0]
for r in refs:
    m = re.match(r'(.+?), (\d{4})[a-z]?\. (.+)', r); first = r.split(',')[0]; year = m.group(2) if m else ''
    key = f"{first} {year}"
    doi = re.search(r'https://doi\.org/(\S+)', r); url = re.search(r'https?://\S+', r)
    cited = bool(re.search(re.escape(first.split()[-1] if ' ' in first else first) + r'.{0,80}?' + year, body))
    row = dict(citation_key=key, full_reference=r, doi_or_url=(doi.group(1) if doi else (url.group(0) if url else '')),
               cited_in_text='yes' if cited else 'NO', verification_source='', existence='', metadata='', claim_support='not checked (metadata only; see SCIENTIFIC_DECISIONS.md)', required_correction='')
    if doi:
        d = doi.group(1).rstrip('.')
        try:
            if d.startswith('10.5281/'):
                j = get('https://api.datacite.org/dois/' + urllib.parse.quote(d))['data']['attributes']
                t = j['titles'][0]['title']; y = str(j.get('publicationYear')); au = j['creators'][0].get('familyName') or j['creators'][0]['name']; src = 'DataCite'; cont=''
            else:
                j = get('https://api.crossref.org/works/' + urllib.parse.quote(d))['message']
                t = (j.get('title') or [''])[0]; y = str((j.get('published-print') or j.get('issued') or {}).get('date-parts', [['']])[0][0]); au = (j.get('author') or [{}])[0].get('family', ''); src = 'Crossref'
                cont = ' '.join(filter(None, [ (j.get('container-title') or [''])[0], j.get('volume',''), j.get('page','') or j.get('article-number','')]))
            row['verification_source'] = f'{src} {d} (checked {time.strftime("%Y-%m-%d")})'; row['existence'] = 'exists'
            prob = []
            if norm(t)[:40] not in norm(r): prob.append(f'title per {src}: "{t}"')
            if y != year: prob.append(f'year per {src}: {y}')
            if norm(au) not in norm(first): prob.append(f'first author per {src}: {au}')
            if src == 'Crossref':
                vol = j.get('volume'); pg = (j.get('page') or j.get('article-number') or '').split('-')[0]
                if vol and not re.search(r'\b' + re.escape(vol) + r'\b', r): prob.append(f'volume per Crossref: {vol}')
                if pg and pg not in r: prob.append(f'first page/article per Crossref: {pg}')
                if j.get('update-to') or any(u.get('type') in ('retraction', 'correction') for u in j.get('updated-by', []) if isinstance(u, dict)): prob.append('Crossref lists an update (correction or retraction): check')
            row['metadata'] = 'matches' if not prob else 'MISMATCH'; row['required_correction'] = '; '.join(prob)
        except Exception as e:
            row['existence'] = 'NOT VERIFIABLE'; row['verification_source'] = f'lookup failed: {type(e).__name__}'
        time.sleep(1.0)
    else:
        row['existence'] = 'NOT VERIFIABLE by DOI'; row['verification_source'] = 'no DOI; stable URL given' if url else 'no DOI or URL'
    rows.append(row)
import os
cs = os.path.join(os.path.dirname(OUT), 'claim_support.csv')
if os.path.exists(cs):   # claim-support review (by hand from full text or abstract; see the how_checked column)
    C = {r['citation_key']: r for r in csv.DictReader(open(cs, encoding='utf-8'))}
    for r in rows:
        c = C.get(r['citation_key'])
        if c: r['claim_support'] = c['claim_support'] + ' — ' + c['how_checked']
with open(OUT, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# in-text citations with no reference-list entry
names = {norm(r['citation_key'].split()[0]) + r['citation_key'].split()[-1] for r in rows}
miss = sorted({f'{a} {y}' for a, y in re.findall(r"([A-Z][\w\-]+)(?: et al\.| and [A-Z][\w\-]+)?,? \(?(\d{4})[a-z]?\)?", body) if 1900 < int(y) < 2030 and norm(a) + y not in names and a not in ('Table','Figure','Section','February','March','April','May','June','July','August','January','December','Supplementary','From','Since','By','In','On','Before','After','Eq','The')})
print('In-text citations with no list entry (check by hand; may include dates):', miss)
for r in rows: print(r['citation_key'], '|', r['cited_in_text'], '|', r['existence'], '|', r['metadata'], '|', r['required_correction'][:150])
