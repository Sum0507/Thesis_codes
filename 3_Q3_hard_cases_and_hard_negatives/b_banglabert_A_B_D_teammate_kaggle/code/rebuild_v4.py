# Rebuild bangla_clean_v4.csv (14,114 rows) from bangla_clean_14133.csv + a small patch (the v4 cleaning edits)
import re, json, lzma, base64, glob, hashlib, pandas as pd
def pre(s):
    s = str(s)
    s = re.sub('[“”„‟″«»‘’\']', '"', s)
    s = re.sub('[​‌‍⁠﻿­]', '', s)
    s = re.sub(r'\[\s*(cite:?)?\s*[০-৯0-9]+\s*\]', '', s)
    return re.sub(r'\s+', ' ', s).strip()
def rebuild(src_csv, patch_b64_path):
    a = pd.read_csv(src_csv); A = [pre(t) for t in a.text]
    p = json.loads(lzma.decompress(base64.b85decode(open(patch_b64_path).read().strip())))
    rows = []
    paraset = {j: (pid, ps) for j, pid, ps in zip(p['para']['p'], p['para']['pid'], p['para']['ps'])}
    for j, o in enumerate(p['ops']):
        if o is None: t, i = p['un'][str(j)], None
        elif isinstance(o, int): t, i = A[o], o
        else:
            i, s, out, q = o[0], A[o[0]], [], 0
            for e in o[1]:
                out.append(s[q:e[0]]); out.append(e[2] if len(e) == 3 else ''); q = e[1]
            out.append(s[q:]); t = ''.join(out)
        r = dict(raw_id=j, text=t, label=int(a.label[i]) if i is not None else None,
                 generator=a.generator[i] if i is not None else None, source_file=a.source_file[i] if i is not None else None)
        ov = p['ov'].get(str(j), {})
        if 'l' in ov: r['label'] = ov['l']
        if 'g' in ov: r['generator'] = ov['g']
        if 's' in ov: r['source_file'] = ov['s']
        r['subset'] = 'paraphrase' if j in paraset else 'main'
        r['pair_id'], r['pair_sim'] = paraset.get(j, (None, None))
        rows.append(r)
    d = pd.DataFrame(rows); d['word_count'] = d.text.str.split().str.len()
    return d
if __name__ == '__main__':
    import sys
    d = rebuild(sys.argv[1], sys.argv[2]); d.to_csv(sys.argv[3], index=False)
    print('rebuilt', d.shape, d.subset.value_counts().to_dict(), 'text md5', hashlib.md5('\n'.join(d.text).encode()).hexdigest())
