# Fetches straight from the GDC whatever the Xena hub refuses to serve (BRCA mRNA and methylation).
# Run in a new cell ABOVE Cell 5:   %run -i gdc_download.py
# It only creates missing files, in the same format as Cell 5, so Cell 5 then skips them. Safe to stop and rerun.
import io, json, re, tarfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd, requests

GDC_API = globals().get("GDC_API", "https://api.gdc.cancer.gov"); GDC_XENA = globals().get("GDC_XENA", "https://gdc.xenahubs.net/download/")
GDC_WORKERS = 4                                    # downloads at the same time; lower it to 2 if you see many retries
GDC_KIND = {
    "mRNA": dict(data_type="Gene Expression Quantification", suffix="augmented_star_gene_counts.tsv", xena="star_counts", batch=40, dtype=np.float32),
    "methylation": dict(data_type="Methylation Beta Value", suffix="level3betas.txt", xena="methylation450", batch=15, dtype=np.float16)}

def gdc_xena_ok(omic, proj):
    """Is Xena serving this file right now? Reads 100 bytes."""
    try:
        with requests.get(f"{GDC_XENA}TCGA-{proj}.{GDC_KIND[omic]['xena']}.tsv.gz", headers={"Range": "bytes=0-99"}, stream=True, timeout=60) as r: return r.status_code in (200, 206)
    except requests.RequestException: return False

def gdc_list(omic, proj):
    """One file per patient and tissue: 01 = tumour, 06 = metastasis (SKCM only), 11 = normal. Same rule as Cell 5."""
    k = GDC_KIND[omic]; want = {"cases.project.project_id": f"TCGA-{proj}", "data_type": k["data_type"], "access": "open"}
    if omic == "methylation": want["platform"] = "illumina human methylation 450"
    flt = {"op": "and", "content": [{"op": "in", "content": {"field": a, "value": [b]}} for a, b in want.items()]}
    r = requests.post(f"{GDC_API}/files", json=dict(filters=flt, fields="file_id,file_name,file_size,cases.samples.submitter_id", size=5000, format="json"), timeout=120); r.raise_for_status()
    by = {}
    for h in sorted(r.json()["data"]["hits"], key=lambda h: h["file_name"]):
        if h["file_name"].endswith(k["suffix"]): by.setdefault(h["cases"][0]["samples"][0]["submitter_id"], h)
    out = {}
    for c in sorted(by):
        m = re.match(r"^(\w+-\w+-\w+)-(\d{2})[A-Z]?$", c)
        if not m: continue
        donor, code = m.groups(); cls = "Normal" if code == "11" else proj if code == "01" or (code == "06" and proj == "SKCM") else None
        if cls: out.setdefault(f"{donor}-{code}", (c, f"{donor}-{code}", donor, cls, by[c]))
    return list(out.values())

def gdc_parse(omic, raw):
    if omic == "mRNA":
        skip = 1 if raw.read(1) == b"#" else 0; raw.seek(0)                     # first line is "# gene-model: ..."
        d = pd.read_csv(raw, sep="\t", skiprows=skip, usecols=["gene_id", "unstranded"]); d = d[d.gene_id.str.startswith("ENSG")]
        if d.unstranded.isna().any(): raise ValueError("unreadable counts")
        return d.gene_id.to_numpy(str), np.log2(d.unstranded.to_numpy(np.float64) + 1).astype(np.float32)
    d = pd.read_csv(raw, sep="\t", header=None, names=["probe", "beta"], dtype=str, keep_default_na=False)
    return d.probe.to_numpy(str), pd.to_numeric(d.beta, errors="coerce").to_numpy(np.float32)          # "NA" becomes missing

def gdc_batch(omic, items, part):
    """Download one batch and save it as samples x features. Returns megabytes received."""
    for k in range(12):
        try:
            r = requests.post(f"{GDC_API}/data", json={"ids": [q[4]["file_id"] for q in items]}, timeout=(30, 300)); r.raise_for_status()
            name = {q[4]["file_name"]: i for i, q in enumerate(items)}; rows, feats = [None] * len(items), None
            with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:*") as tf:
                for mem in tf:
                    i = name.get(Path(mem.name).name)
                    if i is None or not mem.isfile(): continue
                    f, v = gdc_parse(omic, io.BytesIO(tf.extractfile(mem).read())); feats = f if feats is None else feats
                    if not np.array_equal(f, feats):
                        ix = pd.Index(f).get_indexer(feats)
                        if (ix < 0).any(): raise ValueError("files list different features")
                        v = v[ix]
                    rows[i] = v
            if any(v is None for v in rows): raise ValueError("incomplete batch")
            tmp = part.with_suffix(".tmp.npz"); np.savez(tmp, X=np.stack(rows).astype(GDC_KIND[omic]["dtype"]), feats=feats, samples=np.array([q[1] for q in items])); tmp.replace(part); return len(r.content) / 1e6
        except (requests.RequestException, tarfile.TarError, EOFError, OSError, ValueError) as e:
            if k == 11: raise
            print(f"    batch {part.stem}: {type(e).__name__}, retrying", flush=True); time.sleep(10 * (k + 1))

def gdc_get(omic, proj):
    items = gdc_list(omic, proj); b = GDC_KIND[omic]["batch"]; assert items, f"no {omic} files listed for {proj}"
    jobs = [(items[s:s + b], RAW / f"gdc_{omic}_{proj}_{s // b:03d}.npz") for s in range(0, len(items), b)]; todo = [j for j in jobs if not j[1].exists()]
    print(f"{proj} {omic}: {len(items)} samples, {len(todo)} of {len(jobs)} batches to download", flush=True); t = time.time(); mb = 0
    with ThreadPoolExecutor(GDC_WORKERS) as ex:
        fut = [ex.submit(gdc_batch, omic, *j) for j in todo]
        try:
            for n, f in enumerate(as_completed(fut), 1):
                mb += f.result(); el = time.time() - t
                if n % 5 == 0 or n == len(todo): print(f"    {n}/{len(todo)} batches, {mb:.0f} MB, {mb / el:.1f} MB/s, about {el / n * (len(todo) - n) / 60:.0f} min left for {proj}", flush=True)
        except BaseException:
            for f in fut: f.cancel()
            raise
    feats, X = None, []
    for its, p in jobs:
        with np.load(p) as z:
            assert z["samples"].tolist() == [q[1] for q in its], f"{p.name} is out of date: delete it and rerun"
            feats = z["feats"] if feats is None else feats; x = z["X"]
            if not np.array_equal(z["feats"], feats): ix = pd.Index(z["feats"]).get_indexer(feats); assert (ix >= 0).all(); x = x[:, ix]
            X.append(x)
    A = np.concatenate(X); del X
    np.save(RAW / f"{omic}_{proj}_f.npy", feats); pd.DataFrame([q[:4] for q in items], columns=["column", "sample", "donor", "cls"]).to_csv(RAW / f"{omic}_{proj}.csv", index=False)
    tmp = RAW / f"{omic}_{proj}.tmp.npy"; np.save(tmp, np.ascontiguousarray(A.T)); tmp.replace(RAW / f"{omic}_{proj}.npy")          # written last: marks the file as complete
    print(f"  {proj:5s} {omic:12s} {len(feats):7d} features x {len(items):5d} samples  (from the GDC)", flush=True)
    for _, p in jobs: p.unlink()

if (OUT / f"processed_{N_PCS}.npz").exists(): print("Processed data found, nothing to download")
elif DEMO: print("Demo mode: nothing to download")
else:
    for _o in ("mRNA", "methylation"):
        for _p in PROJECTS:
            if (RAW / f"{_o}_{_p}.npy").exists(): continue
            if gdc_xena_ok(_o, _p): print(f"{_p} {_o}: Xena is serving it, Cell 5 will download it"); continue
            gdc_get(_o, _p)
    print("DONE. Now run Cell 5 and everything below it.")
