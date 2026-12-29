# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.23.14",
#     "anywidget>=0.11.0",
#     "genome-spy-python[arrow]==0.11.0",
#     "wigglystuff>=0.5.9",
#     "pyBigWig>=0.3.24",
#     "alphagenome==2.1.0",
#     "oxbow==0.8.2",
#     "numpy>=2.3,<3",
#     "pandas>=3.0.0",
#     "pyarrow>=18.0.0",
#     "plotly>=6.1.2",
#     "polars>=1.42.0",
#     "epifolio[tcpa] @ git+https://github.com/abdenlab/epifolio-notebooks.git#subdirectory=lib",
# ]
#
# [tool.marimo.runtime]
# output_max_bytes = 50_000_000
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Epifolio Atlas")


@app.cell(hide_code=True)
def _():
    # Prefer the repository's own lib/src (the IntOGen compendium ships in its assets).
    import sys
    from pathlib import Path

    _lib_src = Path(__file__).resolve().parents[1] / "lib" / "src"
    if _lib_src.exists() and str(_lib_src) not in sys.path:
        sys.path.insert(0, str(_lib_src))


@app.cell(hide_code=True)
def _():
    import functools
    import gzip
    import io
    import json
    import threading
    import time
    import urllib.request as urlreq

    import genome_spy as gs
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyBigWig
    import wigglystuff.parallel_coords as _pc
    from wigglystuff import ParallelCoordinates as _HiPlotCoords

    # HiPlot draws its own row number ("uid") as an axis; the widget offers no option to hide it. This copy of the
    # widget's script sets HiPlot's parallel-plot "hide" state next to the height it already sets. If a wigglystuff
    # release changes that line, the stock script is used unchanged (the uid axis then shows again).
    _js = (_pc.Path(_pc.__file__).parent / "static" / "parallel-coords.js").read_text()
    _anchor = "v[`${Oi.DefaultPlugins.PARALLEL_PLOT}.height`]=P,"

    class ParallelCoordinates(_HiPlotCoords):
        _esm = _js.replace(_anchor, _anchor + 'v[`${Oi.DefaultPlugins.PARALLEL_PLOT}.hide`]=["uid","from_uid"],', 1) if _js.count(_anchor) == 1 else _js

    import epifolio.cnv as cnv
    from epifolio import asset_path
    from epifolio.colors import load_color_map
    from epifolio.embedding import build_strip_color_lookup, coerce_visible_features, prepare_embedding_for_display, prepare_embedding_sample_frame
    from epifolio.metadata import build_metadata_views, metadata_presentation
    from epifolio.metadata import metadata_tooltips as build_metadata_tooltips
    from epifolio.nmf import build_metadata_strips, component_color_sequence, nmf_activity_heatmap, sample_sort_order

    return (
        ParallelCoordinates,
        asset_path,
        build_metadata_strips,
        build_metadata_tooltips,
        build_metadata_views,
        build_strip_color_lookup,
        cnv,
        component_color_sequence,
        functools,
        go,
        gs,
        gzip,
        io,
        json,
        load_color_map,
        metadata_presentation,
        mo,
        nmf_activity_heatmap,
        np,
        pa,
        pd,
        pl,
        pq,
        prepare_embedding_for_display,
        prepare_embedding_sample_frame,
        pyBigWig,
        sample_sort_order,
        threading,
        time,
        urlreq,
    )


@app.cell(hide_code=True)
def _(asset_path, component_color_sequence, load_color_map):
    # ---- Hosted Epifolio payloads and streamed public resources (nothing is written to disk) ----
    EPIFOLIO = "https://projects.abdenlab.org/itcr/epifolio"
    EMBEDDINGS = f"{EPIFOLIO}/embeddings"
    METADATA = f"{EPIFOLIO}/metadata"
    # One NMF model drives the whole funnel; its PCA counterpart is used in step 2.
    _NMF_NB = f"{EPIFOLIO}/notebooks/nmf_explorer"
    MODELS = {
        "CN-aware adjusted": {"nmf": "adjusted", "pca": "adjusted", "meta": f"{_NMF_NB}/cn-aware-adjusted/adjusted_nmf_k24_metadata_sorted.csv"},
        "CN-aware unadjusted": {"nmf": "confounded", "pca": "confounded", "meta": f"{_NMF_NB}/cn-aware-unadjusted/confounded_nmf_k24_metadata_sorted.csv"},
        "Canonical": {"nmf": "tcga.atac", "pca": "tcga.atac", "meta": f"{_NMF_NB}/canonical/tcga_atac_nmf_k24_metadata_sorted.csv"},
    }
    # Clinical lenses for the Clinical tab: which fields become HiPlot axes (unified_clinical_metadata.csv).
    LENSES = {
        "Pathology": ["primary_diagnosis", "ajcc_pathologic_stage", "ajcc_pathologic_t", "ajcc_pathologic_n", "ajcc_pathologic_m", "tumor_grade", "residual_disease"],
        "Molecular": ["molecular_subtype", "subtype_method", "receptor_status", "brca_ic10", "msi_mantis_score", "msi_sensor_score"],
        "Clinical course": ["vital_status", "os_time_months", "treatment_outcomes", "received_chemotherapy", "received_radiation", "received_hormone_therapy", "prior_malignancy"],
        "Demographics & exposure": ["gender", "race", "ethnicity", "age_at_diagnosis_years", "smoking_status", "pack_years_smoked"],
    }
    CYTOBAND_URL = "https://genomespy.app/data/genomes/hg38/cytoBand.hg38.txt"
    REFSEQ_URL = "https://genomespy.app/data/genomes/hg38/refSeq_genes_scored_compressed.hg38.txt"
    FASTA_URL = "https://data.genomespy.app/genomes/hg38/hg38.fa"
    ENCODE = "https://www.encodeproject.org"
    TCGA_BW = "https://users.abdenlab.org/voy/itcr/epifolio/data/TCGA/ATAC_bigwigs"

    # IntOGen driver compendium (release 2023-05-31, CC0), shipped in the epifolio assets.
    INTOGEN_TSV = asset_path("data", "intogen", "Compendium_Cancer_Genes.tsv")
    INTOGEN_RELEASE = "IntOGen 2023-05-31"
    # Epifolio cohort -> IntOGen TCGA cohort. IntOGen uses its own tumor codes; this is a name lookup only.
    INTOGEN_COHORT = {
        "ACC": "TCGA_WXS_ACC", "BLCA": "TCGA_WXS_BLCA", "BRCA": "TCGA_WXS_BRCA", "CESC": "TCGA_WXS_CESC",
        "CHOL": "TCGA_WXS_CHOL", "COAD": "TCGA_WXS_COADREAD", "ESCA": "TCGA_WXS_ESCA", "GBM": "TCGA_WXS_GBM",
        "HNSC": "TCGA_WXS_HNSC", "KIRC": "TCGA_WXS_CCRCC", "KIRP": "TCGA_WXS_PRCC", "LGG": "TCGA_WXS_LGGNOS",
        "LIHC": "TCGA_WXS_HCC", "LUAD": "TCGA_WXS_LUAD", "LUSC": "TCGA_WXS_LUSC", "MESO": "TCGA_WXS_PLMESO",
        "PCPG": "TCGA_WXS_PGNG", "PRAD": "TCGA_WXS_PRAD", "SKCM": "TCGA_WXS_MEL", "STAD": "TCGA_WXS_STAD",
        "TGCT": "TCGA_WXS_MGCT", "THCA": "TCGA_WXS_WDTC", "UCEC": "TCGA_WXS_UCEC",
    }

    # ---- Epifolio palettes (same sources and order as the genome workbench) ----
    CN_LEVELS = ["0", "1", "2", "3", "4", "5", "6+", "Unmapped"]
    _cn_map = load_color_map(asset_path("conf", "copy_number_color_map.json"))
    CN_COLORS = [_cn_map.get(k, "#d4d4d8") for k in CN_LEVELS]
    PROGRAMS = [f"NMF{i}" for i in range(1, 25)]
    NMF_COLORS = component_color_sequence(load_color_map(asset_path("conf", "nmf_component_color_map.json")), len(PROGRAMS))
    CANCER_COLORS = load_color_map(asset_path("conf", "cancer_type_color_map.json"))
    # The same map keyed by plain cohort codes too (the file uses e.g. GBMx, OVxx).
    CANCER_COLORS_ANY = {**{k.rstrip("x"): v for k, v in CANCER_COLORS.items()}, **CANCER_COLORS}
    CCRE_CLASSES = {
        "PLS": "#ff0000",
        "pELS": "#ffa700",
        "dELS": "#ffcd00",
        "CA-H3K4me3": "#ffaaaa",
        "CA-CTCF": "#00b0f0",
        "CA-TF": "#be28e5",
        "CA": "#808080",
        "TF": "#d876ec",
    }
    GIEMSA = {
        "gneg": "#f5f5f4",
        "gpos25": "#d6d3d1",
        "gpos50": "#a8a29e",
        "gpos75": "#78716c",
        "gpos100": "#44403c",
        "acen": "#dc2626",
        "gvar": "#cbd5e1",
        "stalk": "#94a3b8",
    }
    BASE_COLORS = {"A": "#109648", "C": "#255C99", "G": "#F7B32B", "T": "#D62839"}
    NO_READ = -9.99  # cnv.SENTINEL (-10) marks cCREs with no ATAC-seq reads

    # ---- Read budgets ----
    BLOCK = 16_384  # detail-parquet row block read (and cached) at a time
    LOCUS_PAD = 25_000  # bp shown either side of a driver gene and its rE2G-linked enhancers
    LOCUS_NO_LINKS = 150_000  # bp either side of a gene with no rE2G links in this tissue
    LOCUS_MAX = 6_000_000  # widest locus window loaded at once
    HEATMAP_CELLS = 400_000  # selected samples x cCREs pushed to the ATAC heatmap
    MOTIF_CCRE_MAX = 300  # cCREs whose motif instances are read in one go (byte-range reads)
    SETTLE_S = 0.2

    # Cancer cell-line ENCODE ChromBPNet models, per cohort, keyed by their source ENCODE experiment: candidates in
    # order of preference (the first one with both a contribution bigWig and a motif bigBed is used) and what to keep
    # in mind when reading the first one. Only lines of the cohort's lineage are listed; a cohort without one shows no
    # cell-line model rather than an unrelated line.
    CELL_LINE_MODELS = {
        "BRCA": (["ENCSR422SUG"], "MCF-7: luminal, ER+"),
        "COAD": (["ENCSR872WGW"], "HCT116: MSI-high (most TCGA COAD is MSS)"),
        "LUAD": (["ENCSR220ASC", "ENCSR032RGS"], "A549: KRAS/STK11/KEAP1-mutant adenocarcinoma"),
        "LUSC": (["ENCSR265TEK"], "NCI-H226: squamous histology; ATCC also lists mesothelioma"),
        "LIHC": (["ENCSR042AWH", "ENCSR291GJU"], "HepG2: hepatoblastoma-derived"),
        "PRAD": (["ENCSR499ASS"], "PC-3: AR-negative, neuroendocrine-like"),
        "CESC": (["ENCSR959ZXU"], "HeLa-S3: adenocarcinoma, HPV18 (most CESC is squamous)"),
        "KIRC": (["ENCSR037PGI", "ENCSR515EWI"], "786-O: VHL-null clear-cell RCC"),
        "KIRP": (["ENCSR257BGZ"], "ACHN: papillary RCC"),
        "GBM": (["ENCSR932KWJ"], "A172: glioblastoma"),
        "LGG": (["ENCSR809CEA"], "H4: neuroglioma, a proxy (no IDH-mutant line)"),
        "SKCM": (["ENCSR000FEK", "ENCSR000EPV"], "SK-MEL-5: melanoma"),
        "TGCT": (["ENCSR000EPS"], "NT2/D1: embryonal carcinoma (non-seminoma)"),
        "MESO": (["ENCSR265TEK"], "NCI-H226: mesothelioma origin per ATCC (also listed as squamous)"),
        "PCPG": (["ENCSR009KWQ", "ENCSR946MVP"], "BE2C: neuroblastoma, a sympathoadrenal proxy"),
    }

    def cancer_color(code: str) -> str:
        for k in (code, f"{code}x", f"{code}xx"):
            if k in CANCER_COLORS:
                return CANCER_COLORS[k]
        return "#9ca3af"

    return (
        BASE_COLORS,
        BLOCK,
        CANCER_COLORS,
        CANCER_COLORS_ANY,
        CCRE_CLASSES,
        CELL_LINE_MODELS,
        CN_COLORS,
        CN_LEVELS,
        CYTOBAND_URL,
        EMBEDDINGS,
        ENCODE,
        FASTA_URL,
        GIEMSA,
        HEATMAP_CELLS,
        INTOGEN_COHORT,
        INTOGEN_RELEASE,
        INTOGEN_TSV,
        LENSES,
        LOCUS_MAX,
        LOCUS_NO_LINKS,
        LOCUS_PAD,
        METADATA,
        MODELS,
        MOTIF_CCRE_MAX,
        NMF_COLORS,
        NO_READ,
        PROGRAMS,
        REFSEQ_URL,
        SETTLE_S,
        TCGA_BW,
    )


@app.cell(hide_code=True)
def _(
    ENCODE,
    INTOGEN_TSV,
    TCGA_BW,
    cnv,
    functools,
    gzip,
    io,
    json,
    mo,
    pl,
    pyBigWig,
    urlreq,
):
    # ---- External atlases: ENCODE ChromBPNet models, ENCODE-rE2G links, TCGA bigWigs, IntOGen ----
    def _get(url: str, headers: dict | None = None, timeout: int = 60) -> bytes:
        req = urlreq.Request(url, headers={"User-Agent": "epifolio-notebook", **(headers or {})})
        with urlreq.urlopen(req, timeout=timeout) as r:
            return r.read()

    def _encode_json(path: str) -> dict:
        return json.loads(_get(f"{ENCODE}{path}", {"Accept": "application/json"}))

    @mo.cache
    def read_chrombpnet_index() -> pl.DataFrame:
        """ENCODE's released GRCh38 ChromBPNet models: one row per (source experiment, model annotation)."""
        hits = _encode_json(
            "/search/?type=Annotation&annotation_type=ChromBPNet-model&status=released&assembly=GRCh38&limit=all&format=json"
            "&field=accession&field=experimental_input&field=assay_term_name&field=biosample_ontology.term_name"
        ).get("@graph", [])
        rows = [
            {
                "experiment_accession": exp.strip("/").split("/")[-1],
                "annotation_accession": a["accession"],
                "assay_term_name": (a.get("assay_term_name") or [None])[0],
                "biosample": (a.get("biosample_ontology") or {}).get("term_name"),
            }
            for a in hits
            for exp in a.get("experimental_input") or []
        ]
        return pl.DataFrame(rows, schema={"experiment_accession": pl.String, "annotation_accession": pl.String, "assay_term_name": pl.String, "biosample": pl.String})

    @functools.lru_cache(maxsize=32)
    def resolve_model(experiment: str) -> dict | None:
        """ENCODE experiment -> its ENCODE ChromBPNet model annotation -> streamable bigWig/bigBed URLs.
        An experiment can have more than one annotation (HepG2 ENCSR291GJU has one without motif instances);
        the first with both a contribution bigWig and a motif bigBed is used."""
        rows = read_chrombpnet_index().filter(pl.col("experiment_accession") == experiment)
        if rows.height == 0:
            return None
        wanted = {
            "counts sequence contribution scores": "contrib",
            "normalized bias-corrected predicted signal profile": "pred",
            "sequence motifs instances": "motifs",
        }
        out = {}
        for row in rows.iter_rows(named=True):
            ann = _encode_json(f"/annotations/{row['annotation_accession']}/?format=json&frame=embedded")
            out = {
                "experiment": experiment,
                "annotation": row["annotation_accession"],
                "biosample": row["biosample"],
                "assay": row["assay_term_name"] or "",
            }
            for f in ann.get("files", []):
                key = wanted.get(f.get("output_type"))
                if key and f.get("file_format") in ("bigWig", "bigBed") and f.get("status") == "released":
                    out[key] = (f.get("cloud_metadata") or {}).get("url")
                    if key == "motifs":
                        out["motifs_file"] = f.get("accession")
            if out.get("contrib") and out.get("motifs"):
                break
        return out

    @functools.lru_cache(maxsize=16)
    def resolve_e2g(tissue: str) -> tuple[dict | None, pl.DataFrame | None]:
        """ENCODE-rE2G thresholded enhancer->gene links for a tissue (smallest released bedpe)."""
        q = (
            "/search/?type=Annotation&annotation_type=element+gene+regulatory+interaction+predictions"
            f"&biosample_ontology.term_name={urlreq.quote(tissue)}&status=released&format=json&limit=50"
            "&field=accession&field=description&field=files.accession&field=files.file_format"
            "&field=files.output_type&field=files.file_size&field=files.cloud_metadata"
        )
        hits = _encode_json(q).get("@graph", [])
        hits = sorted(hits, key=lambda a: not str(a.get("description", "")).startswith("ENCODE-rE2G"))
        for ann in hits:
            beds = [f for f in ann.get("files", []) if f.get("output_type") == "thresholded links" and f.get("file_format") == "bedpe"]
            if not beds:
                continue
            f = min(beds, key=lambda x: x.get("file_size") or 1e18)
            raw = gzip.decompress(_get((f.get("cloud_metadata") or {}).get("url"), timeout=120))
            links = (
                pl.read_csv(
                    io.BytesIO(raw),
                    separator="\t",
                    has_header=False,
                    new_columns=["chrom", "start", "end", "chrom2", "tss", "tss_end", "name", "score", "s1", "s2"],
                    schema_overrides={"start": pl.Int64, "end": pl.Int64, "tss": pl.Int64, "score": pl.Float32},
                )
                .filter(pl.col("chrom").is_in(cnv.CHROMS))
                .with_columns(pl.col("name").str.split("|").list.first().alias("gene"))
                .select("chrom", "start", "end", "tss", "gene", "score")
            )
            return {"annotation": ann["accession"], "description": ann.get("description", "")}, links
        return None, None

    @functools.lru_cache(maxsize=1)
    def _tcga_bw_index() -> dict:
        return json.loads(_get(f"{TCGA_BW}.json"))

    @functools.lru_cache(maxsize=64)
    def resolve_bigwigs(biosample: str, encff: str | None) -> dict:
        """Streamable signal bigWigs for a focus tumor (TCGA ATAC replicates) and its matched ENCODE normal.
        A missing replicate or normal repeats the first replicate's URL, which the track filters out."""
        p = biosample.split("-")
        files = _tcga_bw_index().get(f"{p[0]}-{p[-2]}-{p[-1]}", [])
        if not files:
            return {}
        t = [f"{TCGA_BW}/{f}" for f in files]
        normal = None
        if encff:
            hits = _encode_json(f"/search/?type=File&accession={encff}&field=cloud_metadata.url&format=json").get("@graph", [])
            normal = (hits[0].get("cloud_metadata") or {}).get("url") if hits else None
        return {"tumorBw1": t[0], "tumorBw2": t[1] if len(t) > 1 else t[0], "normalBw": normal or t[0]}

    @mo.cache
    def read_intogen() -> pl.DataFrame:
        """IntOGen Compendium_Cancer_Genes.tsv, TCGA cohorts only, as published."""
        return pl.read_csv(INTOGEN_TSV, separator="\t", infer_schema_length=10_000).filter(pl.col("COHORT").str.starts_with("TCGA_"))

    @functools.lru_cache(maxsize=8)
    def _bigbed(url: str):
        return pyBigWig.open(url)

    MOTIF_FIELDS = ["name", "score", "strand", "thickStart", "thickEnd", "itemRgb",
                    "category", "confidence", "head", "tfmodisco_pattern", "motif_cluster"]

    def read_motifs(url: str, intervals: list[tuple[str, int, int, str]]) -> pl.DataFrame:
        """Motif instances (ENCODE ChromBPNet BED9+5 bigBed) inside each interval, read by byte range.
        A lookup only: rows are returned exactly as the file stores them."""
        bb = _bigbed(url)
        rows = []
        for chrom, s, e, key in intervals:
            for ms, me, rest in bb.entries(chrom, int(s), int(e)) or []:
                f = rest.split("\t")
                rows.append({"cCRE": key, "chrom": chrom, "start": ms, "end": me, **dict(zip(MOTIF_FIELDS, f))})
        cols = ["cCRE", "chrom", "start", "end", "name", "strand", "category", "confidence", "head", "tfmodisco_pattern", "motif_cluster"]
        if not rows:
            return pl.DataFrame(schema={c: (pl.Int64 if c in ("start", "end") else pl.String) for c in cols})
        return pl.DataFrame(rows).select(cols)

    return (
        read_chrombpnet_index,
        read_intogen,
        read_motifs,
        resolve_bigwigs,
        resolve_e2g,
        resolve_model,
    )


@app.cell(hide_code=True)
def _(
    BLOCK,
    CN_LEVELS,
    CYTOBAND_URL,
    EMBEDDINGS,
    REFSEQ_URL,
    cnv,
    functools,
    io,
    json,
    mo,
    np,
    pl,
    pq,
    urlreq,
):
    # ---- Epifolio CNV x ATAC payload. Only the sample index is read at start-up; the rest on first use. ----
    with mo.status.spinner(title="Opening the Epifolio CNV × ATAC payload…"):
        DATA = cnv.open_dataset([cnv.source(n) for n in (cnv.TRACKS, cnv.DISTRIBUTIONS)])
        cnv.assert_edges_match(DATA.schema_for("index"))
        DETAIL = cnv.load_detail_index(DATA.schema_for("2"))

    @mo.cache
    def read_samples() -> pl.DataFrame:
        """One row per tumor aliquot, with a short unique label for heatmap rows (workbench convention)."""
        df = (
            pl.scan_parquet(DATA.source_for("index"))
            .select(
                "biosample", "patient_id", "cancer", "sex", "age", "diagnosis",
                "encode_tissue", "healthy_status", "healthy_column", "encode_encff",
            )
            .unique("biosample")
            .collect()
            .with_columns(
                pl.col("cancer").str.strip_chars_end("x").alias("cohort"),
                pl.col("biosample").str.split("-").list.slice(1, 4).list.join("-").alias("sample16"),
                pl.col("biosample").map_elements(lambda b: DETAIL.columns.get(b), return_dtype=pl.String).alias("column"),
            )
            .filter(pl.col("column").is_not_null())
            .sort("cohort", "biosample")
        )
        short = df["cohort"] + " " + df["sample16"].str.split("-").list.slice(2, 2).list.join("-")
        df = df.with_columns(short.alias("_s"))
        return df.with_columns(
            pl.when(pl.len().over("_s") > 1)
            .then(pl.col("_s") + " #" + (pl.int_range(pl.len()).over("_s") + 1).cast(pl.String))
            .otherwise(pl.col("_s"))
            .alias("label")
        ).drop("_s")

    @mo.cache
    def read_ccre_base() -> pl.DataFrame:
        """Every cCRE in detail-tier row order (genome order), with class and genome-linear start."""
        coords = pl.scan_parquet(DETAIL.src).select("reference_index", "chrom", "start", "end", pl.col("ccre_id").alias("rDHS")).collect()
        meta = pl.scan_parquet(f"{EMBEDDINGS}/adjusted.nmf.ccre.pq").select("rDHS", "cCRE", "class").collect()
        return coords.join(meta, on="rDHS", how="left", maintain_order="left").with_columns(
            (pl.col("chrom").replace_strict(cnv.CHROM_OFFSET, default=None, return_dtype=pl.Int64) + pl.col("start")).alias("lin")
        )

    @mo.cache
    def read_cohort_cn() -> pl.DataFrame:
        """All tumors' ASCAT copy number as run-length segments in genome order (as in the workbench)."""
        base = read_ccre_base()
        ref_idx = base["reference_index"].to_numpy()
        chrom = base["chrom"].to_numpy()
        starts = base["start"].to_numpy()
        ends = base["end"].to_numpy()
        chrom_breaks = np.flatnonzero(chrom[1:] != chrom[:-1]) + 1
        src = cnv.membership_source()
        if src.startswith("http"):
            with urlreq.urlopen(src) as r:
                src = io.BytesIO(r.read())
        pf = pq.ParquetFile(src)
        meta = {k.decode(): v.decode() for k, v in (pf.metadata.metadata or {}).items()}
        declared = [cnv.cn_label(v) for v in json.loads(meta.get("cn_order", "[]"))]
        if meta.get("schema_version") != cnv.MEMBERSHIP_SCHEMA_VERSION or declared != CN_LEVELS:
            raise ValueError("cCRE membership artifact does not match the notebook contract")
        label = dict(read_samples().select("biosample", "label").iter_rows())
        parts = []
        for batch in pf.iter_batches(batch_size=4, columns=["biosample", "copy_number_code"]):
            names = batch.column(0).to_pylist()
            col = batch.column(1)
            vals = col.values.to_numpy(zero_copy_only=False)
            off = col.offsets.to_numpy()
            for i, b in enumerate(names):
                if b not in label:
                    continue
                codes = vals[off[i] : off[i + 1]][ref_idx]
                i0 = np.union1d(np.concatenate(([0], np.flatnonzero(codes[1:] != codes[:-1]) + 1)), chrom_breaks)
                i1 = np.concatenate((i0[1:], [len(codes)])) - 1
                parts.append(
                    pl.DataFrame(
                        {
                            "chrom": chrom[i0],
                            "start": starts[i0].astype(np.int32),
                            "end": ends[i1].astype(np.int32),
                            "code": codes[i0].astype(np.int8),
                            "label": [label[b]] * len(i0),
                            "biosample": [b] * len(i0),
                        }
                    )
                )
        return pl.concat(parts).with_columns(
            pl.col("code").cast(pl.Int64).replace_strict(dict(enumerate(CN_LEVELS)), return_dtype=pl.String).alias("copy_number")
        )

    @functools.lru_cache(maxsize=8)
    def read_block(block: int, cols: tuple[str, ...]) -> pl.DataFrame:
        """Selected tumor / normal z columns for one block of detail rows."""
        return pl.scan_parquet(DETAIL.src).slice(block * BLOCK, BLOCK).select(list(cols)).collect()

    def read_rows(i0: int, i1: int, cols: list[str]) -> pl.DataFrame:
        """Detail rows [i0, i1) for the given z columns, read in cached blocks."""
        cols = tuple(sorted(set(cols)))
        b0, b1 = i0 // BLOCK, (i1 - 1) // BLOCK
        blk = pl.concat([read_block(b, cols) for b in range(b0, b1 + 1)])
        return blk.slice(i0 - b0 * BLOCK, i1 - i0)

    @functools.lru_cache(maxsize=4)
    def read_w_rows(model_file: str, rdhs: tuple[str, ...]) -> pl.DataFrame:
        """NMF cCRE loadings (W) for the given cCREs only, as stored."""
        return pl.scan_parquet(f"{EMBEDDINGS}/{model_file}.nmf.ccre.pq").filter(pl.col("rDHS").is_in(list(rdhs))).collect()

    @mo.cache
    def read_genes() -> pl.DataFrame:
        return (
            pl.read_csv(
                REFSEQ_URL,
                separator="\t",
                has_header=False,
                new_columns=["symbol", "chrom", "start", "length", "strand", "score", "exons"],
                schema_overrides={"start": pl.Int64, "length": pl.Int64, "score": pl.Int64},
            )
            .filter(pl.col("chrom").is_in(cnv.CHROMS))
            .with_columns((pl.col("start") + pl.col("length")).alias("end"))
        )

    @mo.cache
    def read_cytobands() -> pl.DataFrame:
        return pl.read_csv(
            CYTOBAND_URL, separator="\t", has_header=False, new_columns=["chrom", "chromStart", "chromEnd", "name", "gieStain"]
        ).filter(pl.col("chrom").is_in(cnv.CHROMS))

    @functools.cache
    def read_rppa():
        """TCPA RPPA500-TCGA protein levels (RBN, level 4), read on first use from the hosted store, in memory only.

        Returns the tumor × antibody matrix, each tumor's TCGA code, and one row per antibody with a verified
        target: its display label and curated gene symbols (a multi-target antibody lists several)."""
        from epifolio.tcpa.loaders import load_tcga_rppa500

        _, expr, obs, _ = load_tcga_rppa500()
        meta = expr.attrs["feature_metadata"]
        meta = meta.loc[meta["annotation_status"].eq("verified")]
        antibodies = pl.DataFrame(
            {
                "antibody": meta.index.astype(str).tolist(),
                # R-style labels prefix a leading digit with "x" (x14-3-3-beta, x4E-BP1); show them as published.
                "label": [l[1:] if l[:1] == "x" and l[1:2].isdigit() else l for l in meta["display_label"].astype(str)],
                "gene": [json.loads(g) if isinstance(g, str) and g.startswith("[") else [] for g in meta["gene_symbols"]],
            }
        )
        return expr.loc[:, meta.index], obs["Tumor"].astype(str), antibodies

    with mo.status.spinner(title="Reading the sample index…"):
        SAMPLES = read_samples()
    return (
        DETAIL,
        SAMPLES,
        read_ccre_base,
        read_cohort_cn,
        read_cytobands,
        read_genes,
        read_rows,
        read_rppa,
        read_w_rows,
    )


@app.cell(hide_code=True)
def _(mo, read_rppa):
    # Start reading TCPA RPPA500-TCGA (~3 s) in the background as the notebook opens, so the Drivers violins are
    # usually ready by the time that tab is reached. A marimo thread, so the read runs in this cell's context.
    import concurrent.futures as _cf

    RPPA_JOB = _cf.Future()

    def _load():
        try:
            RPPA_JOB.set_result(read_rppa())
        except BaseException as _e:  # handed to whoever waits on the result
            RPPA_JOB.set_exception(_e)

    mo.Thread(target=_load, daemon=True).start()
    return (RPPA_JOB,)


@app.cell(hide_code=True)
def _(
    METADATA,
    asset_path,
    build_metadata_tooltips,
    json,
    metadata_presentation,
    pd,
):
    # ---- Clinical metadata and heatmap strips (same files and conventions as the NMF / PCA explorers) ----
    strip_cfg = json.loads(asset_path("conf", "nmf_strips.json").read_text())
    strip_specs = strip_cfg.get("HEATMAP_STRIPS", [])
    strip_unknown_color = strip_cfg.get("STRIP_UNKNOWN_COLOR", "#CCCCCC")
    strip_metadata = (
        pd.read_csv(f"{METADATA}/strip.corces_submitter_metadata.csv")
        .drop_duplicates(subset=[strip_cfg.get("STRIP_METADATA_ID_COLUMN", "submitter_id")])
        .rename(columns={strip_cfg.get("STRIP_METADATA_ID_COLUMN", "submitter_id"): "patient_id"})
    )
    clinical_metadata = pd.read_csv(f"{METADATA}/unified_clinical_metadata.csv").merge(strip_metadata, on="patient_id", how="left")
    metadata_tooltips = build_metadata_tooltips(pd.read_csv(f"{METADATA}/unified_clinical_metadata_dictionary.csv"))
    metadata_groups, base_tooltips, wrapped_columns, format_mapping = metadata_presentation()
    return (
        base_tooltips,
        clinical_metadata,
        format_mapping,
        metadata_groups,
        metadata_tooltips,
        strip_metadata,
        strip_specs,
        strip_unknown_color,
        wrapped_columns,
    )


@app.cell(hide_code=True)
def _(mo):
    # Optional start state from the URL (?cohorts=BRCA&genes=GATA3,FOXA1&program=NMF7&focus=...) or CLI args.
    # Read once to seed the controls; every later choice is the user's.
    def _seed() -> dict:
        out = {}
        for src in (mo.cli_args(), mo.query_params()):
            try:
                for k in ("cohorts", "genes", "program", "focus", "model"):
                    v = src.get(k)
                    if v:
                        out[k] = v if isinstance(v, str) else ",".join(v)
            except Exception:
                pass
        return out

    SEED = _seed()
    return (SEED,)


@app.cell(hide_code=True)
def _(INTOGEN_RELEASE, mo):
    mo.md(
        "# Epifolio Atlas\n\n"
        "Which regulatory elements around a cancer driver gene differ in accessibility between tumor and normal tissue? "
        "Epifolio enables comparison of chromatin accessibility in TCGA tumors with matched normal tissue at the ENCODE cCREs "
        "flanking driver genes from IntOGen, a compendium of genes whose somatic mutations show signals of positive selection "
        "in tumors. Each element is annotated with its predicted target genes and TF motifs.\n\n"
        f"<span style='font-size:.8rem;opacity:.75'><i>Sources: {INTOGEN_RELEASE} (Martínez-Jiménez et al., Nat Rev Cancer 2020) · "
        "ENCODE cCREs v4 (Moore et al., Nature 2026) · ENCODE-rE2G (Gschwind et al., Nature 2026) · "
        "ENCODE ChromBPNet (Pampari et al., bioRxiv 2024)</i></span>"
    )


@app.cell(hide_code=True)
def _(MODELS, PROGRAMS, SEED, mo):
    # ---- Step 1 controls ----
    model_dd = mo.ui.dropdown(
        options=list(MODELS), value=SEED.get("model") if SEED.get("model") in MODELS else "CN-aware adjusted", label="NMF model"
    )
    sort_dd = mo.ui.dropdown(options=["component", "cancer_type", "organ_system", "alphabetical"], value="component", label="Sort tumors by")
    program_dd = mo.ui.dropdown(
        options=["—"] + PROGRAMS,
        value=SEED.get("program") if SEED.get("program") in PROGRAMS else "—",
        label="Program (optional)",
    )
    return model_dd, program_dd, sort_dd


@app.cell(hide_code=True)
def _(
    CELL_LINE_MODELS,
    INTOGEN_COHORT,
    SAMPLES,
    SEED,
    mo,
    pl,
    read_chrombpnet_index,
    read_intogen,
):
    # ---- Door 1: the cancer table. Every cohort is listed, however small. ----
    _models = {
        a: f"{b} ({(c or '?').removesuffix('-seq')})"
        for a, b, c in read_chrombpnet_index().select("experiment_accession", "biosample", "assay_term_name").iter_rows()
    }
    _n_drivers = dict(read_intogen().group_by("COHORT").len().iter_rows())
    cohort_table_df = (
        SAMPLES.group_by("cohort")
        .agg(
            pl.col("sample16").n_unique().alias("ATAC tumors"),
            pl.col("patient_id").n_unique().alias("patients"),
            pl.col("encode_tissue").drop_nulls().unique().sort().str.join("; ").alias("matched normal (ENCODE)"),
        )
        .with_columns(
            pl.col("matched normal (ENCODE)").replace("", "—"),
            pl.col("cohort").replace_strict(
                {c: _models.get(exps[0], exps[0]) for c, (exps, _) in CELL_LINE_MODELS.items()}, default="none of this lineage"
            ).alias("cell-line model"),
            pl.col("cohort").replace_strict(INTOGEN_COHORT, default="—").alias("IntOGen cohort"),
        )
        .with_columns(pl.col("IntOGen cohort").replace_strict(_n_drivers, default=0, return_dtype=pl.Int64).alias("IntOGen drivers"))
        .sort("cohort")
    )
    _seed = [c.strip() for c in SEED.get("cohorts", "").split(",") if c.strip()]
    cohort_table = mo.ui.table(
        cohort_table_df,
        selection="multi",
        initial_selection=[i for i, c in enumerate(cohort_table_df["cohort"].to_list()) if c in _seed],
        page_size=25,
        show_column_summaries=False,
        label="Door 1 · pick cancers",
    )
    return (cohort_table,)


@app.cell(hide_code=True)
def _(EMBEDDINGS, MODELS, model_dd, pd, pl):
    # ---- NMF sample activities (H) as proportions, labeled exactly as in the NMF explorer ----
    _src = MODELS[model_dd.value]
    _h = pd.read_parquet(f"{EMBEDDINGS}/{_src['nmf']}.nmf.sample.pq")
    h_sample_ids = _h["sample"].astype(str).tolist()
    _raw = _h[[c for c in _h.columns if c.startswith("NMF")]].to_numpy(dtype=float)
    H_prop = _raw / _raw.sum(axis=1, keepdims=True)
    _ct = pd.read_csv(_src["meta"]).set_index("sample_id")["cancer_type"]
    h_cancer = [str(_ct.get(s, "Unknown")) for s in h_sample_ids]
    h_frame = pl.DataFrame({"sample16": h_sample_ids, "cancer_type": h_cancer})
    return H_prop, h_cancer, h_frame, h_sample_ids


@app.cell(hide_code=True)
def _(mo):
    # Samples brushed on the heatmap; kept as state so redrawing the figure does not lose them.
    get_brushed, set_brushed = mo.state([])
    return get_brushed, set_brushed


@app.cell(hide_code=True)
def _(cohort_table, get_brushed, h_frame, pl):
    # ---- The step-1 selection: brushed heatmap columns, else every tumor of the picked cancers ----
    _picked = cohort_table.value["cohort"].to_list() if cohort_table.value is not None and len(cohort_table.value) else []
    _brushed = list(get_brushed())
    if _brushed:
        selected_ids = _brushed
        selection_source = f"{len(_brushed)} tumors brushed on the NMF heatmap"
    elif _picked:
        selected_ids = h_frame.filter(pl.col("cancer_type").is_in(_picked))["sample16"].to_list()
        selection_source = f"all {len(selected_ids)} tumors of {', '.join(_picked)}"
    else:
        selected_ids = []
        selection_source = "nothing selected yet"
    return selected_ids, selection_source


@app.cell(hide_code=True)
def _(
    CANCER_COLORS,
    H_prop,
    NMF_COLORS,
    build_metadata_strips,
    h_cancer,
    h_sample_ids,
    mo,
    nmf_activity_heatmap,
    np,
    sample_sort_order,
    selected_ids,
    sort_dd,
    strip_metadata,
    strip_specs,
    strip_unknown_color,
):
    # ---- Door 2: the NMF activity heatmap with the NMF explorer's inputs; unselected tumors are dimmed in every row ----
    _strips = build_metadata_strips(
        strip_specs,
        h_sample_ids,
        strip_metadata,
        id_column="patient_id",
        cancer_color_map=CANCER_COLORS,
        unknown_color=strip_unknown_color,
    )
    _organ = next((s for s in _strips if s.label == "Organ System"), None)
    _order = sample_sort_order(sort_dd.value, H_prop, h_sample_ids, cancer_types=h_cancer, group_values=_organ.values if _organ else None)
    _sel = set(selected_ids)
    _fig = nmf_activity_heatmap(
        H_prop,
        h_sample_ids,
        component_colors=NMF_COLORS,
        sample_order=_order,
        column_tick_labels=h_cancer,
        strips=_strips,
        highlight_mask=[1 if s in _sel else 0 for s in h_sample_ids],
    )
    if _sel:
        _out = np.array([h_sample_ids[i] not in _sel for i in _order], dtype=int)
        _edges = np.flatnonzero(np.diff(np.concatenate(([0], _out, [0]))))
        for _a, _b in zip(_edges[::2], _edges[1::2]):
            _fig.add_shape(
                type="rect", xref="x", yref="paper", x0=_a - 0.5, x1=_b - 0.5, y0=0, y1=1,
                fillcolor="white", opacity=0.75, line_width=0, layer="above",
            )
    _fig.update_layout(dragmode="select", height=880)
    heatmap_plot = mo.ui.plotly(_fig)
    return (heatmap_plot,)


@app.cell
def _(get_brushed, h_sample_ids, heatmap_plot, set_brushed):
    # Box-select on the heatmap -> sample IDs (the x value of every selected point).
    _known = set(h_sample_ids)
    _ids = sorted({str(p.get("x")) for p in (heatmap_plot.value or []) if isinstance(p, dict) and str(p.get("x")) in _known})
    if _ids and _ids != list(get_brushed()):
        set_brushed(_ids)


@app.cell
def _(mo, set_brushed):
    clear_brush_btn = mo.ui.button(label="Clear heatmap brush", on_click=lambda _: set_brushed([]), kind="neutral")
    return (clear_brush_btn,)


@app.cell
def _(EMBEDDINGS, MODELS, model_dd, pd, prepare_embedding_sample_frame):
    pca_frame = prepare_embedding_sample_frame(pd.read_parquet(f"{EMBEDDINGS}/{MODELS[model_dd.value]['pca']}.pca.sample.pq"))
    return (pca_frame,)


@app.cell
def _(LENSES, mo):
    lens_dd = mo.ui.dropdown(options=list(LENSES), value="Pathology", label="Lens")
    return (lens_dd,)


@app.cell
def _(LENSES, mo, pca_frame):
    # Extra parallel-coordinate axes: the PCA file's own PCs beyond PC1-3 (in order), then every lens field.
    _pcs = sorted((c for c in pca_frame.columns if c.startswith("PC") and c[2:].isdigit()), key=lambda c: int(c[2:]))
    _opts = {c: c for c in _pcs[3:]} | {f"{_lens}: {_f}": _f for _lens, _fields in LENSES.items() for _f in _fields}
    add_axes = mo.ui.multiselect(options=_opts, value=[], label="Add axes")
    return (add_axes,)


@app.cell
def _(clinical_metadata, mo, strip_specs):
    # Color by: only fields epifolio already has colors for (the cancer type map and the NMF heatmap strips),
    # the same list for every cancer. Lens fields are axes, not colors: they have no epifolio palette.
    _opts = {"Cancer type": "Cancer Type"}
    for _spec in strip_specs:
        if _spec["column"] != "cohort" and _spec["column"] in clinical_metadata.columns:
            _opts[_spec.get("label", _spec["column"])] = _spec["column"]
    color_dd = mo.ui.dropdown(options=_opts, value="Cancer type", label="Color by")
    return (color_dd,)


@app.cell
def _(
    CANCER_COLORS_ANY,
    H_prop,
    LENSES,
    PROGRAMS,
    ParallelCoordinates,
    add_axes,
    build_strip_color_lookup,
    clinical_metadata,
    color_dd,
    h_sample_ids,
    lens_dd,
    mo,
    pca_frame,
    pd,
    prepare_embedding_for_display,
    program_dd,
    selected_ids,
    strip_specs,
    strip_unknown_color,
):
    # ---- Selected tumors on the published PCA (PC1-3 by default) against the chosen lens's clinical fields ----
    pca_display_df, _colors = prepare_embedding_for_display(pca_frame, clinical_metadata, color_dd.value, CANCER_COLORS_ANY)
    if color_dd.value != "Cancer Type":
        # Strip fields: epifolio's strip palette for that field, as the NMF heatmap strips draw it.
        _colors = build_strip_color_lookup(
            pca_display_df["Color Label"].tolist(), color_dd.value, {s["column"]: s for s in strip_specs}, CANCER_COLORS_ANY, strip_unknown_color
        )
    _sel = set(selected_ids)
    # Axes: PC1-3 and any added PCs (in PC order), the focused NMF program's share, the lens's fields, then added fields.
    _added = list(add_axes.value)
    _pc_axes = sorted({"PC1", "PC2", "PC3", *(a for a in _added if a.startswith("PC") and a[2:].isdigit())}, key=lambda c: int(c[2:]))
    _axes = [c for c in _pc_axes if c in pca_display_df.columns]
    if program_dd.value in PROGRAMS:
        _share = pd.Series(H_prop[:, PROGRAMS.index(program_dd.value)], index=h_sample_ids)
        pca_display_df[f"{program_dd.value} share"] = pca_display_df["Sample ID"].astype(str).map(_share)
        _axes.append(f"{program_dd.value} share")
    # Only the selected tumors are drawn (every tumor when nothing is selected yet).
    _shown = pca_display_df[pca_display_df["Sample ID"].astype(str).isin(_sel)] if _sel else pca_display_df
    # Lens fields that can split the drawn tumors (two or more reported values); added fields are always drawn.
    _lens = [c for c in LENSES[lens_dd.value] if c in _shown.columns and _shown[c].dropna().nunique() >= 2]
    _extra = [c for c in _added if c not in _pc_axes and c not in _lens and c in _shown.columns]
    _fields = _lens + _extra
    _frame = _shown[["Color Label", *_axes, *_fields]].copy()
    for _c in _fields:
        if pd.api.types.is_bool_dtype(_frame[_c]) or not pd.api.types.is_numeric_dtype(_frame[_c]):
            _frame[_c] = _frame[_c].astype("string").fillna("not reported")
    # ParallelCoordinates draws columns right to left, so pass them reversed to read left to right.
    _frame = _frame[list(reversed(_frame.columns))]
    pca_widget = mo.ui.anywidget(ParallelCoordinates(_frame, color_by="Color Label", color_map=_colors, height=460))
    # The widget reports a brush as row positions in _frame; these are the tumors at those positions.
    pca_ids = _shown["Sample ID"].astype(str).tolist()
    return pca_display_df, pca_ids, pca_widget


@app.cell
def _(pca_ids, pca_widget, selected_ids):
    # ---- The refined group: brushed rows, kept to the step-1 selection when there is one ----
    _ids = pca_ids  # the tumors drawn in the plot, in the order the widget's row positions refer to
    _f = [i for i in (pca_widget.value.get("filtered_indices") or []) if 0 <= i < len(_ids)]
    _brushed = [_ids[i] for i in _f] if _f and len(_f) < len(_ids) else []
    _sel = set(selected_ids)
    if _brushed:
        refined_ids = [s for s in _brushed if not _sel or s in _sel]
        refine_note = f"{len(refined_ids)} of {len(_sel) or len(_ids)} tumors kept by the HiPlot brush"
    else:
        refined_ids = list(selected_ids)
        refine_note = "no HiPlot brush: the step-1 selection is carried forward unchanged"
    return refine_note, refined_ids


@app.cell
def _(
    LENSES,
    base_tooltips,
    build_metadata_views,
    format_mapping,
    metadata_groups,
    metadata_tooltips,
    mo,
    pca_display_df,
    pd,
    refined_ids,
    wrapped_columns,
):
    # ---- Clinical: the group's pathology / molecular / clinical labels (counts), and the full tables ----
    _df, _dups, metadata_summary = build_metadata_views(pca_display_df, refined_ids or None)
    _rows = []
    for _lens, _cols in LENSES.items():
        for _c in _cols:
            if _c not in _df.columns or not _df[_c].notna().any():
                continue
            _v = _df[_c]
            if pd.api.types.is_numeric_dtype(_v) and not pd.api.types.is_bool_dtype(_v) and _v.nunique() > 12:
                _rows.append({"lens": _lens, "field": _c, "value": f"median {_v.median():.2f} (IQR {_v.quantile(0.25):.2f}–{_v.quantile(0.75):.2f})", "tumors": int(_v.notna().sum()), "share": f"{_v.notna().mean():.0%} reported"})
            else:
                for _val, _n in _v.astype("string").fillna("not reported").value_counts().items():
                    _rows.append({"lens": _lens, "field": _c, "value": str(_val), "tumors": int(_n), "share": f"{_n / len(_v):.0%}"})
    _labels = pd.DataFrame(_rows, columns=["lens", "field", "value", "tumors", "share"])
    _tips = {**metadata_tooltips, **base_tooltips}

    def _table(df, columns, label):
        cols = [c for c in columns if c in df.columns]
        return mo.ui.table(
            df[cols],
            pagination=True,
            page_size=12,
            show_data_types=False,
            show_column_summaries=False,
            freeze_columns_left=[c for c in ["Sample ID", "patient_id"] if c in cols],
            wrapped_columns=[c for c in wrapped_columns if c in cols],
            header_tooltip={c: _tips[c] for c in cols if c in _tips},
            format_mapping={c: format_mapping[c] for c in cols if c in format_mapping},
            max_height=520,
            label=label,
            selection=None,
        )

    clinical_views = {
        "Label summary": mo.ui.tabs(
            {lens: mo.ui.table(_labels[_labels["lens"] == lens].drop(columns="lens"), selection=None, page_size=10, show_column_summaries=False, max_height=420) for lens in LENSES}
        )
    } | {name: _table(_df, cols, name) for name, cols in metadata_groups.items()}
    return clinical_views, metadata_summary


@app.cell
def _(LENSES, SAMPLES, color_dd, lens_dd, mo, pca_display_df, pl, refined_ids):
    # ---- Patients: one row per tumor the brush keeps; clicking a row makes that tumor the focus in Locus ----
    _first = SAMPLES.group_by("sample16", maintain_order=True).agg(pl.col("label").first()).to_pandas().set_index("sample16")["label"]
    _keep = pca_display_df[pca_display_df["Sample ID"].astype(str).isin(set(refined_ids))].copy()
    _keep.insert(0, "tumor", _keep["Sample ID"].astype(str).map(_first))
    _keep = _keep[_keep["tumor"].notna()]
    _color_col = [] if color_dd.value == "Cancer Type" else [color_dd.value]
    _cols = ["tumor", "Sample ID", "Cancer Type", *_color_col, *[c for c in LENSES[lens_dd.value] if c in _keep.columns and _keep[c].notna().any()]]
    patients_frame = _keep
    patients_table = mo.ui.table(
        _keep[list(dict.fromkeys(_cols))].reset_index(drop=True),
        selection="single",
        page_size=8,
        show_column_summaries=False,
        show_data_types=False,
        freeze_columns_left=["tumor"],
        max_height=360,
        label="Click a tumor to make it the focus tumor in Locus",
    )
    return patients_frame, patients_table


@app.cell
def _(mo, patients_frame, patients_table, pd, set_clicked_focus):
    # The clicked patient: focus tumor for Locus, and the full stored record shown under the table.
    patient_card = None
    _v = patients_table.value
    if _v is not None and len(_v):
        _label = str(_v["tumor"].iloc[0])
        set_clicked_focus(_label)
        _row = patients_frame[patients_frame["tumor"] == _label].iloc[0]
        _rec = pd.DataFrame(
            [(k, str(v)) for k, v in _row.items() if k not in ("Color Label",) and not str(k).startswith("PC") and pd.notna(v) and str(v) != ""],
            columns=["field", "value"],
        )
        patient_card = mo.vstack(
            [
                mo.md(f"**{_label}** is now the focus tumor in Locus. Its stored record:"),
                mo.ui.table(_rec, selection=None, page_size=12, show_column_summaries=False, show_data_types=False, max_height=360),
            ]
        )
    return (patient_card,)


@app.cell
def _(INTOGEN_COHORT, SEED, h_frame, mo, pl, read_intogen, refined_ids):
    # ---- Step 3: IntOGen drivers of the refined group's cancers, as published ----
    _cohorts = h_frame.filter(pl.col("sample16").is_in(refined_ids))["cancer_type"].unique().sort().to_list()
    _rev = {v: k for k, v in INTOGEN_COHORT.items()}
    intogen_rows = (
        read_intogen()
        .filter(pl.col("COHORT").is_in([INTOGEN_COHORT[c] for c in _cohorts if c in INTOGEN_COHORT]))
        .with_columns(pl.col("COHORT").replace_strict(_rev, default=None).alias("cancer"))
        .select(
            pl.col("SYMBOL").alias("gene"),
            "cancer",
            pl.col("COHORT").alias("IntOGen cohort"),
            pl.col("ROLE").alias("role"),
            (pl.col("%_SAMPLES_COHORT") * 100).round(1).alias("% mutated (IntOGen cohort)"),
            pl.col("SAMPLES").cast(pl.Int64).alias("mutated samples"),
            pl.col("TOTAL_SAMPLES").alias("cohort size"),
            pl.col("METHODS").alias("methods"),
            pl.col("QVALUE_COMBINATION").alias("q (combination)"),
        )
        .sort(["cancer", "% mutated (IntOGen cohort)"], descending=[False, True])
    )
    intogen_cancers = _cohorts
    _seed = [g.strip() for g in SEED.get("genes", "").split(",") if g.strip()]
    driver_table = mo.ui.table(
        intogen_rows,
        selection="multi",
        initial_selection=[i for i, g in enumerate(intogen_rows["gene"].to_list()) if g in _seed],
        page_size=15,
        show_column_summaries=False,
        label="Pick driver genes to open in the browser",
        format_mapping={"q (combination)": "{:.1e}"},
    )
    # Several cancers: which cohorts list each gene (a lookup of the same rows).
    intogen_grid = (
        intogen_rows.select("gene", "cancer", "role")
        .pivot(on="cancer", index="gene", values="role", aggregate_function="first")
        .sort("gene")
        if len(_cohorts) > 1 and intogen_rows.height
        else None
    )
    return driver_table, intogen_cancers, intogen_grid, intogen_rows


@app.cell(hide_code=True)
def _(CANCER_COLORS_ANY, RPPA_JOB, functools, go, np, pl):
    # ---- The RPPA violins above the drivers table, built once per (cancers, drivers) and reused on every
    # return to the tab. TCPA RPPA500-TCGA protein levels of the listed drivers in every tumor of the chosen
    # cancers; IntOGen role as background bands (a gene with different roles in the chosen cancers is "mixed").
    # One cancer: violins colored by role; several: colored by cancer. Nothing measured: None. ----
    _ROLE_COLORS = {"Act": "#c2410c", "LoF": "#1d4ed8", "ambiguous": "#71717a", "mixed": "#7e22ce"}

    def _norm(text):
        return "".join(ch for ch in text.lower() if ch.isalnum())

    @functools.cache
    def rppa_figure(cancers: tuple, drivers: tuple):
        """drivers: (gene, cancer, role, % mutated) rows of the drivers table."""
        expr, tumor, antibodies = RPPA_JOB.result()
        drv = pl.DataFrame(list(drivers), schema=["gene", "cancer", "role", "pct"], orient="row")
        genes = (
            drv.group_by("gene")
            .agg(pl.col("pct").max(), pl.col("role").unique().sort().alias("roles"))
            .with_columns(pl.when(pl.col("roles").list.len() == 1).then(pl.col("roles").list.first()).otherwise(pl.lit("mixed")).alias("group"))
            .sort(["pct", "gene"], descending=[True, False])
        )
        order = {g: i for i, g in enumerate(_ROLE_COLORS)}
        cols = (
            antibodies.explode("gene")
            .join(genes.select("gene", "group", pl.int_range(pl.len()).alias("_rank")), on="gene", how="inner")
            .with_columns(pl.col("group").replace_strict(order).alias("_g"))
            .sort(["_g", "_rank", "label"])
        )
        present = [c for c in cancers if c in set(tumor.tolist())]
        if not cols.height or not present:
            return None
        # The antibody alone when it already names its gene (EGFR_pY1068, ATM_pS1981), else with the gene (p53 (TP53)).
        cols = cols.with_columns(
            pl.struct("gene", "label").map_elements(
                lambda r: r["label"] if _norm(r["label"]).startswith(_norm(r["gene"])) else f"{r['label']} ({r['gene']})",
                return_dtype=pl.String,
            ).alias("x")
        )
        # Long form straight from the matrix (row-major: each tumor's antibodies in turn); NaN = not measured.
        keep = tumor.isin(present).to_numpy()
        abs_used = list(dict.fromkeys(cols["antibody"].to_list()))
        values = expr.loc[keep, abs_used].to_numpy(dtype="float64")
        long = (
            pl.DataFrame(
                {
                    "_cancer": np.repeat(tumor[keep].to_numpy(), len(abs_used)),
                    "antibody": np.tile(np.array(abs_used, dtype=object), int(keep.sum())),
                    "y": values.ravel(),
                }
            )
            .with_columns(pl.col("y").fill_nan(None))
            .drop_nulls("y")
            .join(cols.select("antibody", "x", "group", "_g", "_rank"), on="antibody", how="inner")
        )
        cats = cols["x"].to_list()
        single = len(present) == 1
        fig = go.Figure()
        for key in (list(dict.fromkeys(cols["group"].to_list())) if single else present):
            d = long.filter(pl.col("group" if single else "_cancer") == key)
            if not d.height:
                continue
            color = _ROLE_COLORS[key] if single else CANCER_COLORS_ANY.get(key, "#64748b")
            fig.add_violin(
                x=d["x"].to_list(), y=d["y"].to_numpy(), name=key, legendgroup=key,
                offsetgroup="all" if single else key,
                fillcolor=color, opacity=0.85, line=dict(color="#334155", width=0.8),
                box_visible=True, meanline_visible=False, points=False, spanmode="hard",
            )
        # Role bands behind the violins, named at the top; categories sit at 0, 1, 2… on the x axis.
        groups = cols["group"].to_list()
        start = 0
        for i in range(1, len(groups) + 1):
            if i == len(groups) or groups[i] != groups[start]:
                fig.add_shape(type="rect", xref="x", yref="paper", x0=start - 0.5, x1=i - 0.5, y0=0, y1=1,
                              fillcolor=_ROLE_COLORS[groups[start]], opacity=0.07, line_width=0, layer="below")
                fig.add_annotation(x=(start + i - 1) / 2, y=1, xref="x", yref="paper", yanchor="bottom", showarrow=False,
                                   text=f"<b>{groups[start]}</b>", font=dict(size=11, color=_ROLE_COLORS[groups[start]]))
                start = i
        # A few extreme tumors would flatten every violin: the axis spans the 0.5–99.5th percentile.
        lo, hi = np.quantile(long["y"].to_numpy(), [0.005, 0.995])
        pad = 0.08 * (hi - lo)
        fig.update_layout(
            violinmode="group", violingap=0.15, violingroupgap=0.05,
            height=380, template="plotly_white", margin=dict(l=55, r=10, t=64, b=10), font=dict(size=11),
            title=dict(
                text=f"Protein levels (TCPA RPPA) · {cols['gene'].n_unique()} of {genes.height} drivers measured",
                font=dict(size=13),
            ),
            yaxis=dict(title="RPPA level (RBN, level 4)", range=[lo - pad, hi + pad]),
            xaxis=dict(categoryorder="array", categoryarray=cats, tickangle=-35),
            legend=dict(orientation="h", yanchor="bottom", y=1.06, x=1, xanchor="right", font=dict(size=10)),
        )
        return fig

    return (rppa_figure,)


@app.cell(hide_code=True)
def _(intogen_cancers, intogen_rows, mo, pl, rppa_figure, tabs):
    # ---- Shown above the drivers table while that tab is open; a cached figure when nothing changed ----
    rppa_view = None
    if tabs.value == "4 · Drivers" and intogen_rows.height:
        _drivers = tuple(intogen_rows.select("gene", "cancer", "role", pl.col("% mutated (IntOGen cohort)")).rows())
        try:
            with mo.status.spinner(title="Reading TCPA RPPA500-TCGA protein levels…"):
                rppa_view = rppa_figure(tuple(intogen_cancers), _drivers)
        except ImportError:
            raise  # a missing package is an environment error, not missing data: let marimo report it
        except Exception as _e:
            # The hosted store could not be read (network, server); the drivers table still works.
            rppa_view = mo.md(f"<span style='font-size:.8rem;opacity:.7'>TCPA RPPA500-TCGA could not be read ({_e}).</span>")
    return (rppa_view,)


@app.cell(hide_code=True)
def _(mo):
    get_locus_visit, visit_locus = mo.state(0)
    return get_locus_visit, visit_locus


@app.cell(hide_code=True)
def _(get_locus_visit, mo):
    # Only explicit navigation from an Elements row recreates the tab strip.
    tabs = mo.ui.tabs({k: "" for k in ("1 · Cancers", "2 · NMF atlas", "3 · Clinical", "4 · Drivers", "5 · Locus", "6 · Elements", "7 · Trail")},
                      value="5 · Locus" if get_locus_visit() else "1 · Cancers")
    return (tabs,)


@app.cell(hide_code=True)
def _(driver_table, mo, program_dd, refined_ids, selection_source, tabs):
    _genes = driver_table.value["gene"].unique().to_list() if driver_table.value is not None and len(driver_table.value) else []
    mo.vstack(
        [
            mo.Html(
                "<div style='font-size:.8rem;opacity:.8'>"
                f"{selection_source} → <b>{len(refined_ids)}</b> tumors carried forward"
                + (f" · program <b>{program_dd.value}</b>" if program_dd.value != "—" else "")
                + f" · genes <b>{', '.join(_genes) or '—'}</b></div>"
            ),
            tabs,
        ]
    )


@app.cell(hide_code=True)
def _(cohort_table, mo, tabs):
    # The entry table must remain available even when a Locus resource fails.
    mo.vstack([
        mo.md("<span style='font-size:.8rem;opacity:.7'>Tick cancers to take all of their tumors, or brush tumors on the NMF atlas.</span>"),
        cohort_table,
    ]) if tabs.value == "1 · Cancers" else None
    return


@app.cell(hide_code=True)
def _(CELL_LINE_MODELS, SAMPLES, mo, pl, resolve_bigwigs, resolve_model):
    # ---- Start-up track URLs. GenomeSpy needs a real file behind every bigWig / bigBed track, so the browser
    # starts on the workbench's default BRCA tumor and MCF-7 model; those tracks stay hidden until a focus is chosen.
    _first = SAMPLES.filter((pl.col("cohort") == "BRCA") & pl.col("healthy_column").is_not_null())
    _row = (_first if _first.height else SAMPLES).row(0, named=True)
    with mo.status.spinner(title="Preparing the genome browser…"):
        try:
            _bw = resolve_bigwigs(_row["biosample"], _row["encode_encff"])
        except Exception:
            _bw = {}
        try:
            _m = resolve_model(CELL_LINE_MODELS["BRCA"][0][0]) or {}
        except Exception:
            _m = {}
    INITIAL_URLS = {
        **_bw,
        "contribUrl": _m.get("contrib") or "",
        "motifUrl": _m.get("motifs") or "",
        "cmpUrl": _m.get("contrib") or "",
        "cmpMotifUrl": _m.get("motifs") or "",
    }
    return (INITIAL_URLS,)


@app.cell(hide_code=True)
def _():
    from epifolio import alphagenome as ag

    return (ag,)


@app.cell(hide_code=True)
def _(
    BASE_COLORS,
    CCRE_CLASSES,
    CN_COLORS,
    CN_LEVELS,
    FASTA_URL,
    GIEMSA,
    INITIAL_URLS,
    NMF_COLORS,
    PROGRAMS,
    ag,
    gs,
):
    # ---- The GenomeSpy specification (tracks as in the genome workbench), built once per session ----

    _c, _s, _e = "chr10", 7_750_000, 8_650_000
    INITIAL_DOMAIN = [{"chrom": _c, "pos": _s}, {"chrom": _c, "pos": _e}]
    _link = {"domain": {"param": "nav", "initial": INITIAL_DOMAIN}}

    def X(pos="start", chrom="chrom", axis=None):
        return {"chrom": chrom, "pos": pos, "type": "locus", "scale": _link, "axis": axis}

    def X2(pos="end", chrom="chrom"):
        return {"chrom": chrom, "pos": pos}

    def title(text):
        return {"text": text, "style": "overlay-title"}

    _cn_scale = {"domain": CN_LEVELS, "range": CN_COLORS}

    overview = {
        "name": "overview",
        "height": 26,
        "resolve": {"scale": {"x": "excluded"}},
        "params": [
            {
                "name": "nav",
                "push": "outer",
                "persist": False,
                "select": {"type": "interval", "encodings": ["x"], "mark": {"fill": "#2563eb", "fillOpacity": 0.15, "stroke": "#1d4ed8", "strokeWidth": 1.2}},
            }
        ],
        "layer": [
            {
                "data": {"name": "overview_cn"},
                "mark": {"type": "rect", "minWidth": 0.5},
                "encoding": {
                    "x": {"chrom": "chrom", "pos": "start", "type": "locus", "scale": {"zoom": False}, "axis": {"orient": "top", "title": None, "chromTicks": True, "chromLabels": True}},
                    "x2": X2(),
                    "color": {"field": "copy_number", "type": "nominal", "scale": _cn_scale, "legend": None},
                    "tooltip": [{"field": "chrom", "title": "Chrom"}, {"field": "start", "title": "Start"}, {"field": "end", "title": "End"}, {"field": "copy_number", "title": "Focus tumor CN"}],
                },
            },
            # The chromosome holding the middle of the view, boxed (GenomeSpy's genome-overview recipe: one
            # axisGenome row per chromosome, kept by the live bounds of the nav brush; no data from Python).
            {
                "data": {"lazy": {"type": "axisGenome", "channel": "x"}},
                "transform": [
                    {
                        "type": "filter",
                        "expr": "selectionBounds(nav, 'x') != null"
                        " && datum.continuousStart <= (selectionBounds(nav, 'x')[0] + selectionBounds(nav, 'x')[1]) / 2"
                        " && (selectionBounds(nav, 'x')[0] + selectionBounds(nav, 'x')[1]) / 2 < datum.continuousEnd",
                    }
                ],
                "mark": {"type": "rect", "fillOpacity": 0, "stroke": "#0f172a", "strokeWidth": 1.5, "clip": False, "tooltip": None},
                "encoding": {
                    "x": {"field": "continuousStart", "type": "locus", "scale": {"zoom": False}, "axis": None},
                    "x2": {"field": "continuousEnd"},
                },
            },
        ],
    }

    cyto = {
        "name": "cytobands",
        "height": 14,
        "data": {"name": "cyto"},
        "encoding": {"x": X("chromStart", axis={"orient": "top", "title": None}), "x2": X2("chromEnd")},
        "layer": [
            {
                "mark": {"type": "rect", "stroke": "#a8a29e", "strokeWidth": 0.3},
                "encoding": {
                    "color": {"field": "gieStain", "type": "nominal", "scale": {"domain": list(GIEMSA), "range": list(GIEMSA.values())}, "legend": None},
                    "tooltip": [{"field": "chrom", "title": "Chrom"}, {"field": "name", "title": "Band"}],
                },
            },
            {
                "transform": [{"type": "filter", "expr": "datum.gieStain == 'gneg' || datum.gieStain == 'gpos25'"}],
                "mark": {"type": "text", "size": 9, "color": "#1f2937", "tooltip": None},
                "encoding": {"text": {"field": "name"}},
            },
        ],
    }

    genes = {
        "name": "genes",
        "height": 44,
        "data": {"name": "genes"},
        "transform": [
            {"type": "linearizeGenomicCoordinate", "chrom": "chrom", "pos": ["start", "end"], "as": ["_start", "_end"]},
            {"type": "collect", "sort": {"field": ["_start"]}},
            # HiGlass-style: one row per strand (+ above, − below); genes of one strand may overlap in their row.
            {"type": "formula", "expr": "datum.strand == '-' ? 1 : 0", "as": "_lane"},
        ],
        "encoding": {
            "y": {"field": "_lane", "type": "index", "axis": None, "scale": {"domain": [0, 2], "zoom": False, "paddingInner": 0.45, "paddingOuter": 0.25}},
            # Strand color for the body, exons, arrowheads and labels alike.
            "color": {"field": "strand", "type": "nominal", "scale": {"domain": ["+", "-"], "range": ["#2563eb", "#dc2626"]}, "legend": None},
        },
        "layer": [
            # Gene body with open chevrons every ~40 px pointing along the strand (GenomeSpy's arrow-transcript style).
            {
                "mark": {"type": "arrow", "style": "arrow-transcript", "headSpacing": 40, "headWidth": 5, "minStemLength": 0},
                "encoding": {
                    "x": {"field": "_start", "type": "locus", "scale": _link, "axis": None},
                    "x2": {"field": "_end"},
                    "direction": {"field": "strand", "type": "nominal", "scale": {"domain": ["+", "-"], "range": ["forward", "reverse"]}},
                    "tooltip": [{"field": "symbol", "title": "Gene"}, {"field": "strand", "title": "Strand"}, {"field": "start", "title": "Start"}, {"field": "end", "title": "End"}],
                },
            },
            {
                "transform": [{"type": "flattenCompressedExons", "start": "_start"}],
                "mark": {"type": "rect", "minWidth": 0.5, "minOpacity": 0.5, "tooltip": None},
                "encoding": {"x": {"field": "exonStart", "type": "locus", "axis": None}, "x2": {"field": "exonEnd"}},
            },
            # A filled head just past the 3′ end (stem hidden), drawn over the exons.
            {
                "mark": {"type": "arrow", "stem": False, "headPlacement": "outside", "size": 2, "headWidth": 4, "headAngle": 35, "tooltip": None},
                "encoding": {
                    "x": {"field": "_start", "type": "locus", "axis": None},
                    "x2": {"field": "_end"},
                    "direction": {"field": "strand", "type": "nominal", "scale": {"domain": ["+", "-"], "range": ["forward", "reverse"]}},
                },
            },
            {
                "transform": [
                    {"type": "measureText", "field": "symbol", "fontSize": 10, "as": "_tw"},
                    {"type": "filterScoredLabels", "lane": "_lane", "score": "score", "pos": "_start", "pos2": "_end", "asMidpoint": "_mid", "width": "_tw", "padding": 6},
                ],
                "mark": {"type": "text", "size": 10, "dy": -7, "tooltip": None},
                "encoding": {"x": {"field": "_mid", "type": "locus", "axis": None}, "text": {"field": "symbol"}},
            },
        ],
    }

    links = {
        "name": "links",
        "height": 48,
        "title": title("Enhancer -> gene - ENCODE-rE2G (focus tumor's tissue)"),
        "data": {"name": "links"},
        "transform": [
            {"type": "formula", "expr": "0", "as": "_base"},
            {"type": "formula", "expr": "1", "as": "_apex"},
            {"type": "formula", "expr": "max(0.06, min(1, (datum.score - 0.18) / 0.72))", "as": "_op"},
        ],
        "mark": {"type": "link", "linkShape": "dome", "orient": "vertical", "clampApex": True, "color": "#2563eb", "size": 1.5, "minPickingSize": 5},
        "encoding": {
            "x": X("mid"),
            "x2": X2("tss"),
            "y": {"field": "_base", "type": "quantitative", "scale": {"domain": [0, 1]}, "axis": None},
            "y2": {"field": "_apex"},
            "opacity": {"field": "_op", "type": "quantitative", "scale": None},
            "tooltip": [
                {"field": "gene", "title": "Target gene"},
                {"field": "score", "title": "rE2G score", "format": ".3f"},
                {"field": "cell", "title": "Tissue"},
                {"field": "start", "title": "Enhancer start"},
                {"field": "end", "title": "Enhancer end"},
                {"field": "tss", "title": "Gene TSS"},
            ],
        },
    }

    # cCREs; the class chips of step 5 set classKey ("" = all classes).
    ccre_strip = {
        "name": "ccre_strip",
        "height": 24,
        "title": title("ENCODE v4 cCREs"),
        "data": {"name": "ccres"},
        "transform": [{"type": "filter", "expr": "classKey == '' || indexof(split(classKey, '|'), datum.class) >= 0"}],
        "encoding": {"x": X(), "x2": X2()},
        "layer": [
            {
                "mark": {"type": "rect", "minWidth": 1.5, "minOpacity": 0.85},
                "encoding": {
                    "color": {"field": "class", "type": "nominal", "scale": {"domain": list(CCRE_CLASSES), "range": list(CCRE_CLASSES.values())}, "legend": None},
                    "tooltip": [
                        {"field": "cCRE", "title": "cCRE"},
                        {"field": "class", "title": "ENCODE class"},
                        {"field": "nmf", "title": "Dominant program"},
                        {"field": "copy_number", "title": "Focus ASCAT CN"},
                        {"field": "tumor_z", "title": "Focus tumor z", "format": ".2f"},
                    ],
                },
            },
            # The Elements selection, outlined.
            {
                "transform": [{"type": "filter", "expr": "pickKey != '' && indexof(split(pickKey, '|'), datum.cCRE) >= 0"}],
                "mark": {"type": "rect", "filled": False, "stroke": "#111827", "strokeWidth": 1.5, "minWidth": 3, "tooltip": None},
            },
        ],
    }

    ascat = {
        "name": "ascat",
        "height": 10,
        "data": {"name": "segments"},
        "mark": {"type": "rect", "minWidth": 0.5},
        "encoding": {
            "x": X(),
            "x2": X2(),
            "color": {"field": "copy_number", "type": "nominal", "scale": _cn_scale, "legend": None},
            "tooltip": [{"field": "start", "title": "Segment start"}, {"field": "end", "title": "Segment end"}, {"field": "copy_number", "title": "Focus ASCAT CN"}],
        },
    }

    def bw_track(name, label, height, url_param, hide_expr, color, tip):
        return {
            "name": name,
            "height": height,
            "title": title(label),
            "data": {"lazy": {"type": "bigwig", "url": {"expr": url_param}, "pixelsPerBin": 2}},
            "transform": [{"type": "filter", "expr": hide_expr}] if hide_expr else [],
            "mark": {"type": "rect", "minWidth": 0.5, "color": color},
            "encoding": {
                "x": X(),
                "x2": X2(),
                "y": {"field": "score", "type": "quantitative", "title": None, "scale": {"zero": True}, "axis": {"tickCount": 3}},
                "y2": {"datum": 0},
                "tooltip": [{"field": "score", "title": tip, "format": ".2f"}],
            },
        }

    _tumor_tip = "Normalized insertions / 100 bp"
    tumor = bw_track("tumor", "Focus tumor - TCGA ATAC, normalized Tn5 insertions (100-bp bins) - replicate T1", 48, "tumorBw1", "hasTumor", "#1e293b", _tumor_tip)
    tumor_t2 = bw_track("tumor_t2", "Focus tumor - replicate T2 (empty when the tumor has one replicate)", 40, "tumorBw2", "hasTumor && tumorBw2 != tumorBw1", "#1e293b", _tumor_tip)
    normal = bw_track("normal", "Matched ENCODE normal - ATAC fold change", 40, "normalBw", "hasTumor && normalBw != tumorBw1", "#64748b", "Normal ATAC fold change")

    nmf = {
        "name": "nmf",
        "height": 56,
        "title": title("NMF cCRE loadings (W) - stacked top programs ('Only program' below filters them)"),
        "data": {"name": "nmf_stack"},
        "transform": [{"type": "filter", "expr": "progFocus == 'all' || datum.nmf == progFocus"}],
        "mark": {"type": "rect", "minWidth": 1, "minOpacity": 0.8},
        "encoding": {
            "x": X(),
            "x2": X2(),
            "y": {"field": "y1", "type": "quantitative", "title": None, "scale": {"zero": True}, "axis": {"tickCount": 2}},
            "y2": {"field": "y0"},
            "color": {"field": "nmf", "type": "nominal", "scale": {"domain": PROGRAMS, "range": NMF_COLORS}, "legend": None},
            "tooltip": [{"field": "cCRE", "title": "cCRE"}, {"field": "nmf", "title": "Program"}, {"field": "weight", "title": "W", "format": ".3f"}, {"field": "rank", "title": "Rank in cCRE"}],
        },
    }

    def heat_y(rows_param):
        return {
            "field": "label",
            "type": "nominal",
            "scale": {"domain": {"expr": rows_param}, "paddingInner": 0, "paddingOuter": 0},
            "axis": {"title": None, "labelFontSize": 8, "labelOverlap": "greedy", "labelSeparation": 2, "ticks": False},
        }

    def focus_outline(rows_param):
        return {
            "data": {"values": [{}]},
            "transform": [{"type": "formula", "expr": "focusLab", "as": "label"}, {"type": "filter", "expr": f"indexof({rows_param}, datum.label) >= 0"}],
            "mark": {"type": "rect", "filled": False, "stroke": "#00e676", "strokeWidth": 1.5, "tooltip": None},
            "encoding": {"y": heat_y(rows_param)},
        }

    cohort_atac = {
        "name": "cohort_atac",
        "height": 200,
        "title": title("Selected tumors - ATAC z per cCRE, with their matched normals (click a row to focus that tumor)"),
        "layer": [
            {
                "data": {"name": "cohort_atac"},
                "transform": [{"type": "filter", "expr": "indexof(atacRows, datum.label) >= 0"}],
                "mark": {"type": "rect", "minWidth": 1, "minOpacity": 0.9},
                "encoding": {
                    "x": X(),
                    "x2": X2(),
                    "y": heat_y("atacRows"),
                    "color": {"field": "z", "type": "quantitative", "scale": {"domain": {"expr": "[-zMax, zMax]"}, "clamp": True, "range": ["#e5e5e5", "#171717"]}, "legend": None},
                    "tooltip": [{"field": "label", "title": "Sample"}, {"field": "z", "title": "ATAC z", "format": ".2f"}, {"field": "cCRE", "title": "cCRE"}],
                },
            },
            focus_outline("atacRows"),
        ],
    }

    cohort_cn = {
        "name": "cohort_cn",
        "height": 140,
        "title": title("Selected tumors - ASCAT copy number"),
        "layer": [
            {
                "data": {"name": "cohort_cn"},
                "transform": [{"type": "filter", "expr": "indexof(cohortRows, datum.label) >= 0"}],
                "mark": {"type": "rect", "minWidth": 0.5},
                "encoding": {
                    "x": X(),
                    "x2": X2(),
                    "y": heat_y("cohortRows"),
                    "color": {"field": "copy_number", "type": "nominal", "scale": _cn_scale, "legend": None},
                    "tooltip": [{"field": "label", "title": "Tumor"}, {"field": "copy_number", "title": "ASCAT CN"}, {"field": "start", "title": "Segment start"}, {"field": "end", "title": "Segment end"}],
                },
            },
            focus_outline("cohortRows"),
        ],
    }

    def dynseq(name, url_param, label, color, flag):
        _bars = {"unitsPerPixel": [0.8, 0.3], "values": [1, 0]}
        _letters = {"unitsPerPixel": [0.8, 0.3], "values": [0, 1]}
        y = {"field": "score", "type": "quantitative", "title": None, "axis": {"tickCount": 2}}
        return {
            "name": name,
            "height": 54,
            "title": title(label),
            "layer": [
                {"data": {"values": [{}]}, "mark": {"type": "rule", "color": "#cbd5e1", "tooltip": None}, "encoding": {"y": {"datum": 0, "type": "quantitative"}}},
                {
                    "opacity": _bars,
                    "data": {"lazy": {"type": "bigwig", "url": {"expr": url_param}, "pixelsPerBin": 1}},
                    "transform": [{"type": "filter", "expr": flag}],
                    "mark": {"type": "rect", "minWidth": 0.5, "color": color},
                    "encoding": {"x": X(), "x2": X2(), "y": y, "y2": {"datum": 0}, "tooltip": [{"field": "score", "title": "Contribution", "format": ".4f"}]},
                },
                {
                    "opacity": _letters,
                    "data": {"lazy": {"type": "indexedFasta", "url": FASTA_URL}},
                    "transform": [
                        {"type": "flattenSequence", "field": "sequence", "as": ["rawPos", "base"]},
                        {"type": "formula", "expr": "upper(datum.base)", "as": "base"},
                        {"type": "formula", "expr": "datum.start + datum.rawPos", "as": "pos"},
                        {
                            "type": "coordinateLookup",
                            "from": {
                                "data": {"lazy": {"type": "bigwig", "url": {"expr": url_param}, "pixelsPerBin": 1}},
                                "transform": [{"type": "formula", "expr": "datum.start", "as": "pos"}],
                            },
                            "key": ["chrom", "pos"],
                            "values": ["score"],
                        },
                        {"type": "filter", "expr": "isValid(datum.score)"},
                        {"type": "filter", "expr": flag},
                    ],
                    "mark": {"type": "text", "logoLetters": True, "squeeze": True, "fitToBand": True, "paddingX": 0, "paddingY": 0},
                    "encoding": {
                        "x": X("pos"),
                        "y": {"datum": 0, "type": "quantitative"},
                        "y2": {"field": "score"},
                        "text": {"field": "base"},
                        "color": {"field": "base", "type": "nominal", "scale": {"domain": list(BASE_COLORS), "range": list(BASE_COLORS.values())}, "legend": None},
                        "tooltip": [{"field": "base", "title": "Base"}, {"field": "score", "title": "Contribution", "format": ".4f"}],
                    },
                },
            ],
        }

    def motif_track(name, url_param, label, color, text_color, flag):
        return {
            "name": name,
            "height": 20,
            "title": title(label),
            "data": {"lazy": {"type": "bigbed", "url": {"expr": url_param}}},
            "transform": [{"type": "filter", "expr": flag}],
            "encoding": {"x": X("chromStart", axis={"title": None}), "x2": X2("chromEnd")},
            "layer": [
                {"mark": {"type": "rect", "minWidth": 1, "color": color, "opacity": 0.35}, "encoding": {"tooltip": [{"field": "name", "title": "Motif"}]}},
                {"mark": {"type": "text", "size": 9, "squeeze": True, "color": text_color, "tooltip": None}, "encoding": {"text": {"field": "name"}}},
            ],
        }

    # One cCRE selection, brushed (shift+drag) on any of these tracks: each pushes into the top-level "sel", so
    # GenomeSpy keeps a single shared interval and a new brush anywhere replaces the last one.
    for _view in (ccre_strip, cohort_atac, tumor, tumor_t2, normal):
        _view["params"] = [{"name": "sel", "push": "outer", "select": {"type": "interval", "encodings": ["x"]}}]

    _params = [
        {"name": "nav"},
        {"name": "sel"},
        {"name": "progFocus", "value": "all", "bind": {"input": "select", "options": ["all"] + PROGRAMS, "name": "Only program "}},
        # Heatmap contrast: higher contrast narrows the z range spread over light gray -> black (zMax 8 down to 0.5).
        {"name": "contrast", "value": 7.5, "bind": {"input": "range", "min": 1, "max": 8.5, "step": 0.5, "name": "Heatmap contrast "}},
        {"name": "zMax", "expr": "9 - contrast"},
        {"name": "cohortKey", "value": ""},
        {"name": "atacKey", "value": ""},
        {"name": "cohortRows", "expr": "split(cohortKey, '|')"},
        {"name": "atacRows", "expr": "split(atacKey, '|')"},
        {"name": "focusLab", "value": ""},
        {"name": "classKey", "value": ""},
        {"name": "pickKey", "value": ""},
        *[{"name": k, "value": INITIAL_URLS.get(k, "")} for k in ("contribUrl", "motifUrl", "cmpUrl", "cmpMotifUrl", "tumorBw1", "tumorBw2", "normalBw")],
        # Track switches: off until a focus tumor provides its own files.
        {"name": "hasTumor", "value": False},
        {"name": "hasTissue", "value": False},
        {"name": "hasCell", "value": False},
    ]
    # Keep category order and colors stable across pans, even for a single allele.
    variant_palettes = {
        "match": {"TCGA": "#94a3b8", "Corces": "#2563eb", "Selected": "#0d9488", "Focus": "#d97706"},
        "variant_type": {"SNV": "#2563eb", "MNV": "#7c3aed", "Insertion": "#0f766e",
                         "Deletion": "#dc2626", "Delins": "#d97706", "Other": "#94a3b8"},
        "effect": {"Stop/frameshift": "#dc2626", "Splice site": "#7c3aed", "Missense": "#ea580c",
                   "In-frame": "#eab308", "UTR": "#2563eb", "Synonymous": "#0d9488", "Intronic": "#7dd3fc",
                   "Intergenic": "#64748b", "Other": "#a16207", "Unknown": "#cbd5e1"},
        "context": {**CCRE_CLASSES, "Multiple": "#312e81", "Outside": "#94a3b8", "Unknown": "#e2e8f0"},
        "recurrence": {"1": "#93c5fd", "2-4": "#3b82f6", "5-9": "#1d4ed8", "10+": "#172554"},
    }
    _params.extend([
        {"name": "variantField", "value": "match"},
        {"name": "variantDomain", "value": list(variant_palettes["match"])},
        {"name": "variantRange", "value": list(variant_palettes["match"].values())},
    ])
    _guide = {"orient": "top", "direction": "horizontal", "symbolSize": 75, "symbolStrokeWidth": 0, "offset": 3}
    # One marker per allele. Scope and carrier counts follow the focus cancer, never the heatmap row order.
    mutations = {
        "name": "mutations",
        "height": 42,
        "data": {"name": "mutations"},
        "transform": [{"type": "formula", "expr": "datum[variantField]", "as": "_color"}],
        # GenomeSpy sorts by genomic position. Draw the focus last even when
        # adjacent variants coincide at the current zoom level.
        "layer": [
            {"transform": [{"type": "filter", "expr": "!datum.focus"}],
             "mark": {"type": "point", "minPickingSize": 8}},
            {"transform": [{"type": "filter", "expr": "datum.focus"}],
             "mark": {"type": "point", "minPickingSize": 8, "stroke": "#0f172a", "strokeWidth": 1.6}},
        ],
        "encoding": {
            "x": X(),
            "y": {"field": "lane", "type": "quantitative", "scale": {"domain": [0, 1]}, "axis": None},
            "shape": {"field": "source", "type": "nominal",
                      "legend": {**_guide, "title": "Source", "symbolFillColor": "#475569"},
                      "scale": {"domain": ["Open TCGA", "WGS", "Both"], "range": ["circle", "diamond", "square"]}},
            "size": {"field": "carriers", "type": "quantitative", "scale": {"type": "sqrt", "range": [24, 140]}, "legend": None},
            "color": {
                "field": "_color", "type": "nominal", "legend": {**_guide, "title": "Somatic variants"},
                "scale": {"domain": {"expr": "variantDomain"}, "range": {"expr": "variantRange"}},
            },
            "tooltip": [{"field": k, "title": t} for k, t in (
                ("variant_id", "hg38 · allele"), ("source", "Source"), ("match", "Patient group"),
                ("gene", "Gene"), ("consequence", "Reported consequences"), ("effect", "Display group"),
                ("context", "cCRE overlap"), ("elements", "Focus cCREs"), ("targets", "rE2G targets"),
                ("kind", "Type"), ("carriers", "Distinct patients"), ("open_count", "Open"), ("wgs_count", "WGS"), ("shared_count", "Shared"), ("corces", "Corces patients"),
                ("selected", "Selected patients"), ("focus", "Focus patient"), ("sample_match", "Same sample and vial"),
            )],
        },
    }
    # The focus tumor's junctions share the ASCAT scale. Fold ends only for drawing;
    # both endpoints retain the same selectable junction id.
    _sv_color = {
        "field": "svtype", "type": "nominal",
        "legend": {**_guide, "title": "Focus WGS junctions", "symbolType": "square", "symbolOpacity": 1},
        "scale": {"domain": ["DEL", "DUP", "INV", "BND", "INS", "Other"],
                  "range": ["#2563eb", "#dc2626", "#7c3aed", "#64748b", "#0f766e", "#94a3b8"]},
    }
    _tip = [{"field": k, "title": t} for k, t in (
        ("svtype", "Type"), ("a", "Breakpoint A"), ("b", "Partner"), ("status", "Pairing"),
        ("sample", "Focus match"), ("caller", "Caller"), ("filters", "Filter"), ("support", "Tumor support"),
    )]
    _ends = [
        {"type": "regexFold", "columnRegex": ["^chrom(1|2)$", "^bp(1|2)$", "^strand(1|2)$", "^lo(1|2)$", "^hi(1|2)$"],
         "asKey": "endpoint", "asValue": ["chr", "pos", "side", "low", "high"]},
        {"type": "filter", "expr": "datum.geometry == 'link' || datum.endpoint == '1'"},
    ]
    _hover = {"param": "svHover", "empty": False}
    _sv = {
        "name": "sv_junctions", "height": 82, "visible": {"expr": "showSV"},
        "data": {"name": "junctions"}, "encoding": {"color": _sv_color},
        "layer": [
            {"transform": [*_ends, {"type": "filter", "expr": "datum.high > datum.low"}],
             "mark": {"type": "rect", "minWidth": 1, "opacity": 0.14, "tooltip": None},
             "encoding": {"x": X("low", "chr"), "x2": X2("high", "chr")}},
            {"transform": [{"type": "filter", "expr": "datum.geometry == 'link'"}],
             "params": [{"name": "svHover", "select": {"type": "point", "on": "mouseover"}, "persist": False}],
             "mark": {"type": "link", "linkShape": "arc", "minArcHeight": 5, "minPickingSize": 7,
                      "arcFadingDistance": {"expr": "[height - 16, height]"}, "noFadingOnSecondPass": True, "clip": True},
             "encoding": {
                 "x": {**X("bp1", "chrom1"), "band": 0}, "x2": {**X2("bp2", "chrom2"), "band": 0},
                 "order": {"condition": {**_hover, "value": 1}, "value": 0},
                 "size": {"condition": [{**_hover, "value": 3}], "value": 1.5},
                 "opacity": {"condition": [{**_hover, "value": 1}], "value": 0.7}, "tooltip": _tip}},
            {"transform": [*_ends, {"type": "filter", "expr": "datum.side == '+' || datum.side == '-'"}],
             "mark": {"type": "rule", "y": 0, "yOffset": -1, "size": 2.5},
             "encoding": {"x": {**X("pos", "chr"), "band": 0}, "x2": {**X2("pos", "chr"), "band": 0},
                          "xOffset": {"field": "side", "type": "nominal", "legend": None,
                                      "scale": {"domain": ["-", "+"], "range": [9, -9]}}, "tooltip": _tip}},
            {"transform": [{"type": "filter", "expr": "datum.geometry == 'single'"}],
             "mark": {"type": "point", "shape": "diamond", "size": 56, "minPickingSize": 8},
             "encoding": {"x": {**X("bp1", "chrom1"), "band": 0}, "tooltip": _tip}},
        ],
    }
    # A long-running marimo process can retain the old schema after an upgrade.
    # Keep its original Locus tracks usable until a fresh server loads the raster renderer.
    ag_supported = hasattr(gs, "RasterProps")
    _params.append({"name": "showSV", "value": False})
    if ag_supported:
        _params.extend({"name": k, "value": v} for k, v in ag.DEFAULTS.items())
    # Reference -> selected tumors -> focus tumor -> loadings -> sequence models.
    TRACK_ORDER = [
        cyto, genes, links, ccre_strip, mutations, *(ag.tracks(X, X2) if ag_supported else []),
        cohort_atac, cohort_cn, *([_sv] if ag_supported else []), ascat, tumor, tumor_t2, normal, nmf,
        dynseq("dynseq", "contribUrl", "Matched-normal ChromBPNet contribution scores (dynseq letters below ~300 bp)", "#0f766e", "hasTissue"),
        motif_track("motifs", "motifUrl", "Matched-normal ChromBPNet predicted motifs", "#0d9488", "#134e4a", "hasTissue"),
        dynseq("dynseq_cmp", "cmpUrl", "Cell-line ChromBPNet contribution scores", "#b45309", "hasCell"),
        motif_track("motifs_cmp", "cmpMotifUrl", "Cell-line ChromBPNet predicted motifs", "#d97706", "#78350f", "hasCell"),
    ]
    BROWSER_SPEC = {
        "assembly": "hg38",
        "datasets": {k: [] for k in ("cyto", "genes", "overview_cn", "segments", "ccres", "nmf_stack", "cohort_cn", "cohort_atac", "links", "mutations", "junctions", *(ag.DATASETS if ag_supported else []))},
        "params": _params,
        "resolve": {"scale": {"x": "independent"}},
        "spacing": 6,
        "vconcat": [overview, {"spacing": 4, "resolve": {"scale": {"x": "shared", "y": "independent", "color": "independent"}}, "vconcat": TRACK_ORDER}],
    }
    return BROWSER_SPEC, ag_supported, variant_palettes


@app.cell(hide_code=True)
def _(mo):
    # Browser-originated state: the cCRE selection (interval or click), a clicked heatmap row, and the settled view.
    get_sel, set_sel = mo.state(None)
    get_clicked_focus, set_clicked_focus = mo.state(None)
    get_view, set_view = mo.state(None)
    # What is loaded into the browser: {"chrom", "lo", "hi", "note", "ccres", "stream_note"}.
    get_loaded, set_loaded = mo.state(None)
    LOADED: dict = {"locus": None, "range": None}  # plain bookkeeping, read without creating dependencies
    return (
        LOADED,
        get_clicked_focus,
        get_loaded,
        get_sel,
        get_view,
        set_clicked_focus,
        set_loaded,
        set_sel,
        set_view,
    )


@app.cell(hide_code=True)
def _(
    BROWSER_SPEC,
    LOADED: dict,
    SAMPLES,
    SETTLE_S,
    ag,
    ag_supported,
    cnv,
    gs,
    mo,
    pa,
    pl,
    read_cytobands,
    set_clicked_focus,
    set_sel,
    set_view,
    threading,
    time,
):
    # ---- Mount GenomeSpy exactly once. Nothing reactive is read here, so no control re-runs this cell. ----
    _DICT_COLS = {"chrom", "class", "copy_number", "nmf", "cell", "label", "gene"}

    def to_arrow(df: pl.DataFrame) -> pa.Table:
        # GenomeSpy's Arrow reader wants utf8 (not string_view); repeated text goes as dictionaries.
        t = df.to_arrow().combine_chunks()
        cols, fields = [], []
        for col, f in zip(t.columns, t.schema):
            if f.name in _DICT_COLS or pa.types.is_dictionary(f.type):
                typ = pa.dictionary(pa.int32(), pa.string())
                col = col.cast(pa.string()).cast(typ)
            elif pa.types.is_string_view(f.type) or pa.types.is_large_string(f.type):
                typ = pa.string()
                col = col.cast(typ)
            else:
                typ = f.type
            cols.append(col)
            fields.append(pa.field(f.name, typ))
        return pa.Table.from_arrays(cols, schema=pa.schema(fields))

    browser = gs.TopLevelSpec.from_dict(BROWSER_SPEC, validate=True).widget(
        inline=True,
        enable_click_events=True,
        parameter_names=["nav", "sel", "cohortKey", "atacKey", "focusLab", "classKey", "pickKey", "progFocus", "contribUrl", "motifUrl", "cmpUrl", "cmpMotifUrl", "tumorBw1", "tumorBw2", "normalBw", "hasTumor", "hasTissue", "hasCell", "showSV", "variantField", "variantDomain", "variantRange", *(ag.DEFAULTS if ag_supported else [])],
    )

    _last_variants = {}

    def push(name: str, df: pl.DataFrame) -> None:
        if name in ("mutations", "junctions"):
            if name in _last_variants and _last_variants[name].equals(df):
                return
            browser.set_dataset(name, to_arrow(df))
            _last_variants[name] = df
        else:
            browser.set_dataset(name, to_arrow(df))

    ag_layers = ag.Layers()
    # Initial empty cCRE filters already match the spec. Sending them before
    # the widget mounts would replace the pending driver navigation.
    _desired: dict = {"classKey": "", "pickKey": ""}
    _desired.update({p["name"]: p["value"] for p in BROWSER_SPEC["params"] if p["name"].startswith("variant")})

    def set_params(**values) -> None:
        # Python-owned parameters are kept as one desired state; "nav" and "sel" are sent only when asked for. The
        # widget re-applies every value it is sent, so keeping either would undo the user's later pans or brushes.
        _once = {k: v for k, v in values.items() if k in ("nav", "sel")}
        if not _once and all(_desired.get(k) == v for k, v in values.items()):
            return
        _desired.update({k: v for k, v in values.items() if k not in _once})
        browser.parameter_values = {**_desired, **_once}

    def go_to(chrom: str, start: int, end: int) -> None:
        off = cnv.CHROM_OFFSET[chrom]
        set_params(nav={"type": "interval", "intervals": {"x": [off + int(start), off + int(end)]}})

    def lin_to_pos(x: float) -> tuple[str, int]:
        for c in reversed(cnv.CHROMS):
            if x >= cnv.CHROM_OFFSET[c]:
                return c, int(x - cnv.CHROM_OFFSET[c])
        return "chr1", int(x)

    def brush_to_sel(iv):
        # cCREs are loaded one chromosome at a time, so a brush across a chromosome boundary keeps only its part
        # on the loaded chromosome (it would otherwise pair one chromosome's start with another's end).
        lo, hi = iv
        if LOADED["range"] is not None and lin_to_pos(lo)[0] != lin_to_pos(hi)[0]:
            _c = LOADED["range"][0]
            _lo, _hi = max(lo, cnv.CHROM_OFFSET[_c]), min(hi, cnv.CHROM_OFFSET[_c] + cnv.CHROM_SIZES[_c] - 1)
            if _lo <= _hi:
                lo, hi = _lo, _hi
        return (*lin_to_pos(lo), lin_to_pos(hi)[1], "brushed interval")

    push("cyto", read_cytobands())

    def interval_of(v):
        if isinstance(v, dict):
            v = (v.get("intervals") or {}).get("x")
        if isinstance(v, (list, tuple)) and len(v) == 2 and v[0] is not None:
            a, b = v
            if isinstance(a, dict):
                a = cnv.CHROM_OFFSET[a["chrom"]] + a["pos"]
                b = cnv.CHROM_OFFSET[b["chrom"]] + b["pos"]
            return float(min(a, b)), float(max(a, b))
        return None

    # GenomeSpy publishes sel on every animation frame; only the settled value reaches marimo.
    # One worker thread is started here, inside the cell, so it carries marimo's context; widget
    # callbacks only record the latest value and wake it (a thread started from a callback would not).
    _settle = {"due": 0.0, "sel": None, "last": None, "view": None, "last_view": None, "nav_at": 0.0, "sel_at": 0.0}
    _lock = threading.Lock()
    _wake = threading.Event()

    def _worker() -> None:
        while True:
            _wake.wait()
            while True:
                with _lock:
                    wait = _settle["due"] - time.monotonic()
                if wait <= 0:
                    break
                time.sleep(wait)
            with _lock:
                sel, _settle["sel"] = _settle["sel"], None
                view, _settle["view"] = _settle["view"], None
                _wake.clear()
            if sel is not None:
                set_sel(sel)
            if view is not None:
                set_view(view)

    mo.Thread(target=_worker, daemon=True).start()

    def _on_params(change):
        vals = dict(change.get("new") or {})
        iv = interval_of(vals.get("sel"))
        nv = interval_of(vals.get("nav"))
        woke = False
        with _lock:
            if iv and iv != _settle["last"]:
                _now = time.monotonic()
                _settle.update(sel=brush_to_sel(iv), last=iv, due=_now + SETTLE_S, sel_at=_now)
                woke = True
            # Every pan / zoom frame updates nav; only the settled view reaches marimo, to stream that region.
            if nv and nv != _settle["last_view"]:
                _settle.update(view=nv, last_view=nv, due=time.monotonic() + SETTLE_S, nav_at=time.monotonic())
                woke = True
        if woke:
            _wake.set()

    _labels = set(SAMPLES["label"].to_list())
    get_mutation, select_variant = mo.state(None)
    def clear_variant():
        select_variant(None)
        browser.clicked_datum = {}

    dismiss_mutation = mo.ui.button(label="Close variant", on_click=lambda _: clear_variant())

    _NO_SEL = {"type": "interval", "intervals": {"x": None}}  # an inactive interval: removes the brush

    def _drop_brush() -> None:
        # Remove the drawn brush and forget it, so brushing the same interval again still counts.
        with _lock:
            _settle.update(sel=None, last=None)
        set_params(sel=_NO_SEL)

    def clear_sel() -> None:
        _drop_brush()
        set_sel(None)

    def _on_click(_change):
        # Releasing a pan or a shift+drag brush also reports a click: a click right after the view moved is a pan,
        # and one right after the brush moved ends that brush; neither is a pick.
        _now = time.monotonic()
        if _now - _settle["nav_at"] < 0.6 or _now - _settle["sel_at"] < 0.6:
            return
        d = dict(browser.clicked_datum or {})
        if d.get("variant_id"):
            select_variant(d["variant_id"])  # independent of the cCRE brush and focus
            return
        if d.get("label") in _labels:
            set_clicked_focus(d["label"])  # a heatmap row
            return
        if "class" in d and d.get("chrom") and d.get("start") is not None:
            # One selection at a time: a clicked cCRE replaces any brush.
            _drop_brush()
            set_sel((d["chrom"], int(d["start"]), int(d["end"]), f"clicked cCRE {d.get('cCRE') or ''}".strip()))

    browser.observe(_on_params, names=["parameter_values"])
    browser.observe(_on_click, names=["click_revision"])
    return ag_layers, browser, clear_sel, clear_variant, dismiss_mutation, get_mutation, go_to, push, select_variant, set_params


@app.cell(hide_code=True)
def _(driver_table, mo):
    # ---- Step 4 controls: which driver locus, and which selected tumor is the focus ----
    _genes = driver_table.value["gene"].unique(maintain_order=True).to_list() if driver_table.value is not None and len(driver_table.value) else []
    locus_dd = mo.ui.dropdown(options=_genes, value=_genes[0] if _genes else None, label="Driver locus")
    # Any RefSeq gene or a region, typed: overrides the driver dropdown while it holds text; clear it to go back.
    gene_search = mo.ui.text(placeholder="MYC or chr8:127.7–127.8M", label="…or any gene / region", debounce=True)
    return gene_search, locus_dd


@app.cell(hide_code=True)
def _(SAMPLES, SEED, get_clicked_focus, mo, pl, refined_ids):
    # A heatmap click changes the focus without recreating the gene/region input.
    locus_tumors = SAMPLES.filter(pl.col("sample16").is_in(refined_ids)).sort("cohort", "label")
    _labels = locus_tumors["label"].to_list()
    _want = get_clicked_focus() or next((label for label in _labels if SEED.get("focus") and SEED["focus"] in label), None)
    focus_dd = mo.ui.dropdown(options=_labels, value=_want if _want in _labels else (_labels[0] if _labels else None), label="Focus tumor", searchable=True)
    return focus_dd, locus_tumors


@app.cell(hide_code=True)
def _(
    CELL_LINE_MODELS,
    DETAIL,
    SAMPLES,
    focus_dd,
    mo,
    pl,
    read_chrombpnet_index,
    resolve_bigwigs,
    resolve_e2g,
    resolve_model,
    set_params,
):
    # ---- Focus tumor: its bigWigs, its tissue's rE2G links, and its two sequence models ----
    focus_row, models, e2g_meta, e2g_links = None, {}, None, None
    if focus_dd.value is not None:
        focus_row = SAMPLES.filter(pl.col("label") == focus_dd.value).row(0, named=True)
        _ids = set(read_chrombpnet_index()["experiment_accession"].to_list())
        _h = DETAIL.healthy.get(focus_row["biosample"])
        # Matched-normal model: the ENCODE ChromBPNet model of the very ENCODE normal the z-scores use. Cell-line model: the
        # first candidate of the cohort's lineage that has both ChromBPNet files. Either may be absent; it is then
        # reported as such, never replaced by an unrelated model.
        _normal = _h[2:] if _h and _h[2:] in _ids else None
        _cands, _note = CELL_LINE_MODELS.get(focus_row["cohort"], ([], ""))

        def _resolve(exp):
            try:
                return resolve_model(exp) or {}
            except Exception as _e:
                return {"error": str(_e)}

        with mo.status.spinner(title="Resolving the focus tumor's tracks and models…"):
            try:
                _bw = resolve_bigwigs(focus_row["biosample"], focus_row["encode_encff"])
            except Exception:
                _bw = {}
            models["matched normal"] = _resolve(_normal) if _normal else {}
            models["cell line"] = next(
                (_m for _m in map(_resolve, _cands) if _m.get("contrib") and _m.get("motifs")), {}
            )
            # The cohort note describes the first candidate; a fallback (e.g. Caki2 for KIRC) is shown without it.
            # A copy, so the cached resolve_model result is never changed.
            if models["cell line"]:
                models["cell line"] = {**models["cell line"], "note": _note if models["cell line"].get("experiment") == _cands[0] else ""}
            try:
                e2g_meta, e2g_links = resolve_e2g(focus_row["encode_tissue"]) if focus_row["encode_tissue"] else (None, None)
            except Exception as _e:
                e2g_meta, e2g_links = {"error": str(_e)}, None
        _t, _cl = models.get("matched normal") or {}, models.get("cell line") or {}
        _urls = {
            "contribUrl": _t.get("contrib"),
            "motifUrl": _t.get("motifs"),
            "cmpUrl": _cl.get("contrib"),
            "cmpMotifUrl": _cl.get("motifs"),
            **_bw,
        }
        # A missing file keeps the previous (valid) URL and switches its track off.
        set_params(
            focusLab=focus_row["label"],
            hasTumor=bool(_bw),
            hasTissue=bool(_t.get("contrib") and _t.get("motifs")),
            hasCell=bool(_cl.get("contrib") and _cl.get("motifs")),
            **{k: v for k, v in _urls.items() if v},
        )
    return e2g_links, e2g_meta, focus_row, models


@app.cell(hide_code=True)
def _(
    LOCUS_MAX,
    LOCUS_NO_LINKS,
    LOCUS_PAD,
    cnv,
    e2g_links,
    gene_search,
    locus_dd,
    pl,
    read_genes,
):
    # ---- The locus window: the driver gene plus every rE2G-linked enhancer of it, padded ----
    def _window(_gene):
        _chrom, _lo, _hi = _gene["chrom"], int(_gene["start"]), int(_gene["end"])
        _lk = e2g_links.filter((pl.col("gene") == locus_gene) & (pl.col("chrom") == _chrom)) if e2g_links is not None else None
        if _lk is not None and _lk.height:
            _lo, _hi = min(_lo, int(_lk["start"].min())) - LOCUS_PAD, max(_hi, int(_lk["end"].max())) + LOCUS_PAD
            locus_note = f"{locus_gene} and its {_lk.height} rE2G-linked enhancers"
        else:
            _lo, _hi = _lo - LOCUS_NO_LINKS, _hi + LOCUS_NO_LINKS
            locus_note = f"{locus_gene} ± {LOCUS_NO_LINKS // 1000} kb (no rE2G links to it in this tissue)"
        _lo = max(0, _lo)
        if _hi - _lo > LOCUS_MAX:
            _mid = (_lo + _hi) // 2
            _lo, _hi = _mid - LOCUS_MAX // 2, _mid + LOCUS_MAX // 2
            locus_note += f" (trimmed to {LOCUS_MAX / 1e6:.0f} Mb)"
        return (_chrom, _lo, _hi), locus_note

    def _region(_text):
        # "chr8:127,700,000-127,800,000", "8:127.7-127.8M", "chrX 1.2M" (one position opens ± LOCUS_NO_LINKS).
        import re as _re

        _m = _re.fullmatch(
            r"(?:CHR)?([0-9]{1,2}|X|Y)\s*[:\s]\s*([\d.,]+)\s*([KM]B?)?(?:\s*[-–—]\s*([\d.,]+)\s*([KM]B?)?)?",
            _text,
        )
        if _m is None or f"chr{_m[1]}" not in cnv.CHROM_SIZES:
            return None
        _unit = {"K": 1_000, "M": 1_000_000}

        def _bp(_num, _suffix):
            return int(float(_num.replace(",", "")) * _unit.get((_suffix or "B")[0], 1))

        try:
            _chrom, _a = f"chr{_m[1]}", _bp(_m[2], _m[3] or _m[5])
            _b = _bp(_m[4], _m[5]) if _m[4] else None
        except ValueError:
            return None
        _size = cnv.CHROM_SIZES[_chrom]
        _lo, _hi = (min(_a, _b), max(_a, _b)) if _b is not None else (_a - LOCUS_NO_LINKS, _a + LOCUS_NO_LINKS)
        _lo, _hi = max(0, _lo), min(_size, max(_hi, _lo + 1))
        _note = "typed region"
        if _hi - _lo > LOCUS_MAX:
            _mid = (_lo + _hi) // 2
            _lo, _hi = max(0, _mid - LOCUS_MAX // 2), min(_size, _mid + LOCUS_MAX // 2)
            _note += f" (trimmed to {LOCUS_MAX / 1e6:.0f} Mb)"
        return (_chrom, _lo, _hi), _note

    locus, locus_note = None, ""
    # A typed region, else a typed gene (matched without case, then shown by its RefSeq symbol), wins over the
    # driver dropdown. A region has no gene, so nothing is treated as "the driver" downstream.
    _typed = gene_search.value.strip().upper()
    _r = _region(_typed) if _typed else None
    if _r is not None:
        locus_gene = ""
        locus, locus_note = _r
    else:
        locus_gene = _typed or locus_dd.value or ""
        _g = read_genes().filter(pl.col("symbol").str.to_uppercase() == locus_gene.upper()).sort("score", descending=True)
        if _g.height:
            locus_gene = _g["symbol"][0]
            locus, locus_note = _window(_g.row(0, named=True))
    return locus, locus_gene, locus_note


@app.cell(hide_code=True)
def _(
    DETAIL,
    HEATMAP_CELLS,
    MODELS,
    NO_READ,
    PROGRAMS,
    cnv,
    e2g_links,
    focus_row,
    locus_tumors,
    mo,
    model_dd,
    np,
    pl,
    program_dd,
    push,
    read_ccre_base,
    read_cohort_cn,
    read_genes,
    read_rows,
    read_w_rows,
    set_params,
):
    # ---- Read a window of the genome and push it into the running browser (no recomputation) ----
    def load_window(_chrom, _lo, _hi):
        with mo.status.spinner(title=f"Reading cCREs, copy number and ATAC z for {_chrom}:{_lo:,}–{_hi:,}…"):
            _base = read_ccre_base()
            _off = cnv.CHROM_OFFSET[_chrom]
            _lin = _base["lin"].to_numpy()
            _i0, _i1 = (int(v) for v in np.searchsorted(_lin, [_off + _lo, _off + _hi]))
            _sl = _base.slice(_i0, _i1 - _i0)
            _cn = read_cohort_cn()

            # Heatmap rows: the selected tumors, each cohort preceded by its matched normal(s) (workbench convention).
            _rows = []
            for _cohort in locus_tumors["cohort"].unique(maintain_order=True).to_list():
                _sub = locus_tumors.filter(pl.col("cohort") == _cohort)
                for _h in sorted({DETAIL.healthy.get(b) for b in _sub["biosample"]} - {None}):
                    _t = _sub.filter(pl.col("healthy_column") == _h)["encode_tissue"].first() or _h[2:]
                    _rows.append((f"normal {_cohort}: {_t} {_h[2:]}", _h))
                _rows += [(r["label"], r["column"]) for r in _sub.iter_rows(named=True)]
            _healthy = DETAIL.healthy.get(focus_row["biosample"])
            _cols = list(dict.fromkeys([c for _, c in _rows] + [focus_row["column"]] + ([_healthy] if _healthy else [])))
            _n = _i1 - _i0
            _z = read_rows(_i0, _i1, _cols) if _n > 0 else None

        heatmap_note = ""
        if _n > 0 and _rows:
            _keep = _rows
            if len(_rows) * _n > HEATMAP_CELLS:
                _keep = _rows[: max(1, HEATMAP_CELLS // _n)]
                heatmap_note = f"ATAC heatmap shows the first {len(_keep)} of {len(_rows)} rows ({_n:,} cCREs in the window)."
            # Cohorts can share an ENCODE normal: read each column once, then index rows into it (as in the workbench).
            _cols_u = list(dict.fromkeys(c for _, c in _keep))
            _at = {c: i for i, c in enumerate(_cols_u)}
            _mat = _z.select(_cols_u).to_numpy().T[[_at[c] for _, c in _keep]]
            _r, _c = np.nonzero(_mat > NO_READ)
            push(
                "cohort_atac",
                pl.DataFrame(
                    {
                        "chrom": _sl["chrom"].gather(_c),
                        "start": _sl["start"].gather(_c).cast(pl.Int32),
                        "end": _sl["end"].gather(_c).cast(pl.Int32),
                        "cCRE": _sl["cCRE"].fill_null("").gather(_c),
                        "label": pl.Series([lab for lab, _ in _keep]).gather(_r),
                        "z": _mat[_r, _c].astype(np.float32),
                    }
                ),
            )
            set_params(atacKey="|".join(lab for lab, _ in _keep))

        # Copy number of the selected tumors, and of the focus tumor (overview + per-cCRE CN).
        _labels = locus_tumors["label"].to_list()
        push("cohort_cn", _cn.filter(pl.col("label").is_in(_labels) & (pl.col("chrom") == _chrom) & (pl.col("end") >= _lo) & (pl.col("start") <= _hi)).select("chrom", "start", "end", "copy_number", "label"))
        set_params(cohortKey="|".join(_labels))
        _fseg = _cn.filter(pl.col("biosample") == focus_row["biosample"])
        push("overview_cn", _fseg.select("chrom", "start", "end", "copy_number"))
        push("segments", _fseg.filter((pl.col("chrom") == _chrom) & (pl.col("end") >= _lo) & (pl.col("start") <= _hi)).select("chrom", "start", "end", "copy_number"))

        # cCREs with the focus tumor's values and their dominant program (top W, as in the workbench).
        _w = read_w_rows(MODELS[model_dd.value]["nmf"], tuple(_sl["rDHS"].drop_nulls().to_list()))
        _W = _sl.select("rDHS").join(_w, on="rDHS", how="left", maintain_order="left").select(PROGRAMS).fill_null(0).to_numpy().astype(np.float32)
        _dom = np.where(_W.max(1) > 0, np.asarray(PROGRAMS, dtype=object)[_W.argmax(1)], "none") if _n else np.array([], dtype=object)
        locus_ccres = (
            _sl.select("cCRE", "rDHS", "chrom", pl.col("start").cast(pl.Int32), pl.col("end").cast(pl.Int32), "class")
            .with_columns(
                (_z[focus_row["column"]] if _n else pl.Series([], dtype=pl.Float32)).cast(pl.Float32).alias("tumor_z"),
                ((_z[_healthy] if _healthy else pl.lit(None)) if _n else pl.Series([], dtype=pl.Float32)).cast(pl.Float32).alias("healthy_z"),
                pl.Series("nmf", _dom.tolist(), dtype=pl.String),
            )
            .join_asof(
                _fseg.filter(pl.col("chrom") == _chrom).select(pl.col("start").cast(pl.Int32).alias("_s"), "copy_number").sort("_s"),
                left_on="start",
                right_on="_s",
            )
            .drop("_s")
            .with_columns(pl.col("copy_number").fill_null("Unmapped"))
        )
        push("ccres", locus_ccres.drop("rDHS").with_columns(((pl.col("start") + pl.col("end")) // 2).cast(pl.Int32).alias("mid")))
        # Stacked loadings: each cCRE's top four programs, largest at the bottom.
        _k = 4
        _order = np.argsort(-_W, axis=1)[:, :_k]
        _vals = np.take_along_axis(_W, _order, axis=1)
        _tops = np.cumsum(_vals, axis=1)
        _ri = np.repeat(np.arange(_n), _k)
        _ok = _vals.ravel() > 0
        _ri, _ok_order = _ri[_ok], _order.ravel()[_ok]
        push(
            "nmf_stack",
            pl.DataFrame(
                {
                    "cCRE": _sl["cCRE"].gather(_ri),
                    "chrom": _sl["chrom"].gather(_ri),
                    "start": _sl["start"].gather(_ri).cast(pl.Int32),
                    "end": _sl["end"].gather(_ri).cast(pl.Int32),
                    "nmf": np.asarray(PROGRAMS, dtype=object)[_ok_order],
                    "weight": _vals.ravel()[_ok],
                    "y0": (_tops - _vals).ravel()[_ok],
                    "y1": _tops.ravel()[_ok],
                    "rank": np.tile(np.arange(1, _k + 1), _n)[_ok].astype(np.int8),
                }
            ),
        )
        # A tissue without rE2G links sends an empty table, so the previous tissue's links never stay on screen.
        _links = e2g_links if e2g_links is not None else pl.DataFrame(schema={"chrom": pl.String, "start": pl.Int64, "end": pl.Int64, "tss": pl.Int64, "gene": pl.String, "score": pl.Float32})
        push(
            "links",
            _links.filter((pl.col("chrom") == _chrom) & (pl.col("end") >= _lo - 1_000_000) & (pl.col("start") <= _hi + 1_000_000))
            .with_columns(((pl.col("start") + pl.col("end")) // 2).alias("mid"), pl.lit(focus_row["encode_tissue"] or "").alias("cell"))
            .select(*[pl.col(c).cast(pl.Int32) for c in ("start", "end", "mid", "tss")], "chrom", "gene", "score", "cell"),
        )
        push("genes", read_genes().filter((pl.col("chrom") == _chrom) & (pl.col("end") >= _lo - 2_000_000) & (pl.col("start") <= _hi)).drop("length"))
        set_params(progFocus=program_dd.value if program_dd.value in PROGRAMS else "all")
        return heatmap_note, locus_ccres

    return (load_window,)


@app.cell(hide_code=True)
def _(LOADED: dict, go_to, load_window, locus, set_loaded):
    # ---- A new driver locus loads its window and jumps there; any other change (focus tumor, tumors,
    # NMF model, program) reloads what is on screen without moving the view ----
    if locus is None:
        LOADED.update(locus=None, range=None)
        set_loaded(None)
    else:
        _new_locus = locus != LOADED["locus"]
        _c, _lo, _hi = locus if _new_locus or LOADED["range"] is None else LOADED["range"]
        _note, _ccres = load_window(_c, _lo, _hi)
        LOADED.update(locus=locus, range=(_c, _lo, _hi))
        set_loaded({"chrom": _c, "lo": _lo, "hi": _hi, "note": _note, "ccres": _ccres, "stream_note": ""})
        if _new_locus:
            go_to(_c, _lo, _hi)


@app.cell(hide_code=True)
def _(
    LOADED: dict,
    LOCUS_MAX,
    cnv,
    get_loaded,
    get_view,
    load_window,
    set_loaded,
):
    # ---- Stream: once the settled view leaves the loaded range, load the view plus half its width each side ----
    _v = get_view()
    if _v is not None and LOADED["range"] is not None:

        def _pos(x):
            for _c in reversed(cnv.CHROMS):
                if x >= cnv.CHROM_OFFSET[_c]:
                    return _c, int(x - cnv.CHROM_OFFSET[_c])
            return "chr1", int(x)

        (_ca, _a), (_cb, _b) = _pos(_v[0]), _pos(_v[1])
        _lc, _llo, _lhi = LOADED["range"]
        _inside = _ca == _cb == _lc and _a >= _llo and _b <= _lhi
        if not _inside:
            if _ca != _cb or _b - _a > LOCUS_MAX:
                _cur = get_loaded() or {}
                set_loaded({**_cur, "stream_note": f"Zoom in to one chromosome and ≤ {LOCUS_MAX / 1e6:.0f} Mb to load cCREs, heatmaps and loadings for the view."})
            else:
                _pad = (_b - _a) // 2
                _lo = max(0, _a - _pad)
                _hi = min(cnv.CHROM_SIZES[_ca], _b + _pad, _lo + LOCUS_MAX)
                _note, _ccres = load_window(_ca, _lo, _hi)
                LOADED.update(range=(_ca, _lo, _hi))
                set_loaded({"chrom": _ca, "lo": _lo, "hi": _hi, "note": _note, "ccres": _ccres, "stream_note": ""})


@app.cell(hide_code=True)
def _(get_loaded, pl):
    # ---- What the Elements tab and the header read: the cCREs of whatever window is loaded ----
    _l = get_loaded()
    if _l is None:
        heatmap_note, loaded_note = "", ""
        locus_ccres = pl.DataFrame(schema={"cCRE": pl.String, "rDHS": pl.String, "chrom": pl.String, "start": pl.Int32, "end": pl.Int32, "class": pl.String, "tumor_z": pl.Float32, "healthy_z": pl.Float32, "nmf": pl.String, "copy_number": pl.String})
    else:
        heatmap_note, locus_ccres = _l["note"], _l["ccres"]
        loaded_note = f"loaded {_l['chrom']}:{_l['lo']:,}–{_l['hi']:,} ({locus_ccres.height:,} cCREs), follows the view" + (f" · {_l['stream_note']}" if _l.get("stream_note") else "")
    return heatmap_note, loaded_note, locus_ccres


@app.cell(hide_code=True)
def _(
    clear_pick_btn,
    e2g_meta,
    focus_dd,
    focus_row,
    gene_search,
    heatmap_note,
    loaded_note,
    locus,
    locus_dd,
    locus_gene,
    locus_note,
    mo,
    models,
    tabs,
):
    # ---- Step 4 header: what the browser is showing and where it came from ----
    def _model_txt(m, tag):
        m = m or {}
        if m.get("annotation"):
            return (
                f"{tag}: {m['biosample']} - {m.get('assay', '')} - "
                f"<a href='https://www.encodeproject.org/annotations/{m['annotation']}/' target='_blank'>ChromBPNet {m['annotation']}</a>"
                + (f" - motifs <a href='https://www.encodeproject.org/files/{m['motifs_file']}/' target='_blank'>{m['motifs_file']}</a>" if m.get("motifs_file") else "")
                + (f" <i>({m['note']})</i>" if m.get("note") else "")
            )
        return f"{tag}: none" + (" of this lineage in ENCODE" if tag.startswith("Cell") else " (no matched normal)")

    if locus is None or focus_row is None:
        _why = (
            "Tick driver genes in Drivers to open their loci here, or type any gene above."
            if not locus_gene
            else f"{locus_gene} is not in the RefSeq gene track." if focus_row is not None
            else "No selected tumor has ATAC data in the payload."
        )
        _status = mo.md(f"<span style='opacity:.6'>{_why}</span>")
    else:
        _e2g = (
            f"<a href='https://www.encodeproject.org/annotations/{e2g_meta['annotation']}/' target='_blank'>ENCODE-rE2G</a> {focus_row['encode_tissue']}"
            if isinstance(e2g_meta, dict) and e2g_meta.get("annotation")
            else "no ENCODE-rE2G links for this tissue"
        )
        _c, _s, _e = locus
        _status = mo.Html(
            "<div style='font-size:.76rem;opacity:.75;line-height:1.5'>"
            f"Opened at {locus_note}: {_c}:{_s:,}–{_e:,} · {loaded_note} · focus <b>{focus_row['label']}</b> ({focus_row['diagnosis']}) · "
            f"{_e2g}<br>{_model_txt(models.get('matched normal'), 'Matched normal')} · {_model_txt(models.get('cell line'), 'Cell line')}"
            + (f"<br>{heatmap_note}" if heatmap_note else "")
            + "</div>"
        )
    # The browser itself is mounted once in its own cell (below) and never re-rendered: GenomeSpy cannot be
    # rebuilt over its live datasets. This cell only shows or hides it by styling its wrapper.
    _show = tabs.value == "5 · Locus" and locus is not None and focus_row is not None
    _toggle = mo.Html(
        "<style>#epifolio-atlas-browser{"
        + ("" if _show else "position:absolute;left:-20000px;top:0;width:1400px;visibility:hidden;pointer-events:none")
        + "}</style>"
    )
    mo.vstack(
        [mo.hstack([locus_dd, gene_search, focus_dd, clear_pick_btn], justify="start", gap=0.8, align="end"), _status, _toggle]
    ) if tabs.value == "5 · Locus" else _toggle


@app.cell(hide_code=True)
def _(clear_variant, mo, set_ag_saved):
    # Only this notebook session owns the token, cached blocks and background jobs.
    from epifolio import somatic

    # The Connect/Disconnect controls replace themselves via their own callbacks.
    get_access, set_access = mo.state((None, ""), allow_self_loops=True)
    get_wgs_batch, set_wgs_batch = mo.state(None)
    get_sv_pin, set_sv_pin = mo.state(None)

    def disconnect_gdc():
        _session, _ = get_access()
        if _session:
            _session.close()
        set_access((None, ""))
        set_wgs_batch(None)
        set_sv_pin(None)
        clear_variant()
        set_ag_saved(None)

    def _switch(value):
        if value == "Open TCGA":
            disconnect_gdc()
        else:
            clear_variant()
            set_sv_pin(None)
            set_ag_saved(None)

    variant_source = mo.ui.dropdown({"Open TCGA": "Open TCGA", "WGS · GDC token required": "WGS",
                                     "Both · GDC token required": "Both"}, value="Open TCGA", label="Variants", on_change=_switch)
    variant_color = mo.ui.dropdown({
        "Cohort membership": "match", "Variant type": "variant_type", "Functional consequence": "effect",
        "Regulatory context": "context", "Recurrence": "recurrence",
    }, value="Cohort membership", label="Color by")
    retry_mutations = mo.ui.run_button(label="Retry mutations", kind="neutral")
    return (disconnect_gdc, get_access, get_sv_pin, get_wgs_batch, retry_mutations, set_access,
            set_sv_pin, set_wgs_batch, somatic, variant_color, variant_source)


@app.cell(hide_code=True)
def _(set_params, variant_color, variant_palettes):
    # Only change GenomeSpy parameters. No data request, dataset replacement or navigation.
    _colors = variant_palettes[variant_color.value]
    set_params(variantField=variant_color.value, variantDomain=list(_colors), variantRange=list(_colors.values()))


@app.cell(hide_code=True)
def _(ag_supported, mo, somatic, variant_source):
    wgs_mode = variant_source.value != "Open TCGA"
    _scopes = ["Focus", "Selected", "Corces", "Off"] if wgs_mode else ["TCGA", "Corces", "Selected", "Focus", "Off"]
    mutation_scope = mo.ui.dropdown(_scopes, value=_scopes[0], label="Scope")
    wgs_small = mo.ui.multiselect(list(somatic.SMALL), value=[somatic.SMALL[0]], label="Small variants")
    wgs_sv = mo.ui.multiselect(list(somatic.STRUCTURAL) if ag_supported else [], value=["Manta"] if ag_supported else [],
                               label="Structural variants" if ag_supported else "Restart with GenomeSpy 0.11 for SVs")
    wgs_pass = mo.ui.checkbox(True, label="PASS only")
    wgs_types = mo.ui.multiselect(list(somatic.SV_TYPES), value=list(somatic.SV_TYPES), label="Show SV classes")
    return mutation_scope, wgs_mode, wgs_pass, wgs_small, wgs_sv, wgs_types


@app.cell(hide_code=True)
def _(disconnect_gdc, get_access, mo, set_access, somatic):
    gdc, _error = get_access()

    def _connect(values):
        if not values:
            return
        _paste, _file = values["paste"].strip(), values["upload"]
        if bool(_paste) == bool(_file):
            set_access((None, "Paste one token or upload one token file."))
            return
        try:
            _token = _paste or _file[0].contents.decode("utf-8-sig").strip()
            set_access((somatic.GDC(_token), ""))
        except ValueError:
            set_access((None, "Expected a plain-text GDC token."))

    if gdc is None:
        _inputs = mo.md("{paste} &nbsp; {upload}").batch(
            paste=mo.ui.text(kind="password", label="GDC token"),
            upload=mo.ui.file(multiple=False, max_size=65536, label="Or upload token"),
        )
        _form = _inputs.form(submit_button_label="Connect", clear_on_submit=True, bordered=False, on_change=_connect)
        gdc_controls = mo.vstack([mo.md("Use a trusted local session. Access is checked on the first regional read."),
                                  _form, *([mo.md(_error)] if _error else [])])
    else:
        gdc_controls = mo.ui.button(label="Disconnect GDC", on_click=lambda _: disconnect_gdc())
    return gdc, gdc_controls


@app.cell(hide_code=True)
def _(SAMPLES, focus_row, locus_tumors, mo, mutation_scope, pl, somatic, wgs_mode, wgs_small, wgs_sv):
    # A new file selection always resets the explicit multi-participant load.
    wgs_files, wgs_summary, wgs_picker = [], "", None
    if wgs_mode and focus_row and mutation_scope.value != "Off":
        _cohort = focus_row["cohort"]
        _home = pl.col("cohort") == _cohort
        _target = {"Corces": SAMPLES.filter(_home)["patient_id"],
                   "Selected": locus_tumors.filter(_home)["patient_id"],
                   "Focus": [focus_row["patient_id"]]}[mutation_scope.value]
        _people = {somatic.participant(p) for p in _target}
        _workflows = list(wgs_small.value) + list(wgs_sv.value)
        try:
            _files = somatic.catalog().filter(
                (pl.col("cancer_type") == _cohort) & pl.col("tcga_participant_id").is_in(sorted(_people))
                & pl.col("workflow_type").is_in(_workflows)
            )
            _count = _files["tcga_participant_id"].n_unique()
            wgs_files = _files.to_dicts()
            wgs_summary = f"{_cohort} · {_count}/{len(_people)} participants with selected WGS files · {len(wgs_files)} files"
            if not _workflows:
                wgs_summary = "Choose at least one workflow."
            elif not wgs_files:
                wgs_summary += " · No indexed files for this selection."
            elif _files.select("tcga_participant_id", "workflow_type").is_duplicated().any():
                wgs_summary += " · Multiple files per participant. Counts use unique patients. Vials may differ."
                if mutation_scope.value == "Focus":
                    _opts = {f"{f['workflow_type']} · {f['file_id'][:8]}": f["file_id"] for f in wgs_files}
                    wgs_picker = mo.ui.multiselect(_opts, value=list(_opts), label="Focus files · GDC ID prefix", full_width=True)
        except (OSError, pl.exceptions.PolarsError):
            wgs_summary = "WGS catalog unavailable. Check the Epifolio data assets."
    wgs_load = mo.ui.button(label="Load selected files", value=0, on_click=lambda n: n+1)
    return wgs_files, wgs_load, wgs_picker, wgs_summary


@app.cell(hide_code=True)
def _(focus_row, gdc, gdc_controls, locus, mo, mutation_scope, tabs, variant_color, variant_source, wgs_load, wgs_files, wgs_mode,
      wgs_pass, wgs_picker, wgs_small, wgs_summary, wgs_sv, wgs_types):
    _out = None
    if tabs.value == "5 · Locus" and focus_row is not None and locus is not None:
        _show = wgs_mode and mutation_scope.value != "Off"
        _items = [variant_source, mutation_scope]
        if mutation_scope.value != "Off":
            _items.extend([variant_color, mo.md("<small>Outline = focus participant · size = distinct patients · missing calls do not establish wild type</small>")])
        if wgs_mode and gdc:
            _items.append(gdc_controls)
        _lines = [mo.hstack(_items, justify="start", align="end", wrap=True)]
        if mutation_scope.value != "Off":
            _lines.append(mo.md("**Click a variant** to inspect it and explore predicted effects of eligible public alleles with **AlphaGenome 2**. "
                                "Click a cCRE or **Shift+drag** a region, then open **6 · Elements** for overlapping variants and junctions."))
        if gdc is None:
            _lines.append(mo.md("<small>WGS requires approved GDC access and a [GDC token](https://portal.gdc.cancer.gov/). "
                                "Paste it or upload a token file after choosing WGS or Both.</small>"))
        if _show:
            _lines.append(mo.hstack([wgs_small, wgs_sv, wgs_pass], justify="start", align="end", wrap=True))
            if wgs_picker is not None:
                _lines.append(wgs_picker)
            _lines.append(mo.md(f"<small>{wgs_summary}</small>"))
            if gdc is None:
                _lines.append(gdc_controls)
            elif mutation_scope.value != "Focus" and wgs_files and not wgs_load.value:
                _lines.append(wgs_load)
            if gdc and wgs_sv.value:
                _lines.append(mo.hstack([wgs_types, mo.md("<small>Focus junctions · shaded intervals show uncertainty</small>")],
                    align="end", justify="start", wrap=True))
        _out = mo.vstack(_lines, gap=0.35)
    _out
    return


@app.cell(hide_code=True)
def _(cnv, focus_row, gdc, get_view, locus, mo, mutation_scope, retry_mutations, set_wgs_batch,
      somatic, tabs, wgs_files, wgs_load, wgs_mode, wgs_picker):
    # No dependency on PASS, class filters, clicked marks, or AlphaGenome.
    wgs_key, wgs_request = None, []
    if gdc and wgs_mode:
        _view = get_view()
        _window = somatic.window(_view, cnv.CHROM_OFFSET) if _view else locus
        _allowed = mutation_scope.value == "Focus" or wgs_load.value
        if (tabs.value in ("5 · Locus", "6 · Elements") and locus and focus_row and _allowed and _window and
                0 < _window[2] - _window[1] <= somatic.MAX_SPAN and mo.app_meta().mode != "script"):
            wgs_request = [f for f in wgs_files if wgs_picker is None or f["file_id"] in wgs_picker.value]
            if wgs_request:
                _window = somatic.tile_window(*_window, cnv.CHROM_SIZES[_window[0]])
                wgs_key = (gdc.epoch, tuple(f["file_id"] for f in wgs_request), _window)
        if tabs.value == "6 · Elements":
            # Only a read already started by Locus may complete in Elements.
            if not gdc.current(wgs_key):
                wgs_key, wgs_request = None, []
        else:
            if retry_mutations.value:
                set_wgs_batch(None)
            gdc.request(wgs_key, wgs_request, _window, set_wgs_batch, mo.Thread, retry_mutations.value, include_loaded=True)
    return wgs_key, wgs_request


@app.cell(hide_code=True)
def _(gdc, get_wgs_batch, wgs_key, wgs_pass, wgs_request):
    _batch = get_wgs_batch()
    wgs_loaded = []
    wgs_records, wgs_status, wgs_error = [], "", ""
    if wgs_key:
        if not _batch or _batch[0] != wgs_key:
            wgs_status = f"Reading {len(wgs_request)} indexed WGS files…"
        else:
            _, _rows, _patients, _errors, _loaded_ids = _batch
            wgs_loaded = [f for f in wgs_request if f["file_id"] in _loaded_ids]
            wgs_records = [r for r in _rows if not wgs_pass.value or r["filter"] == []]
            wgs_status = (f"WGS · {len(wgs_request)-len(_errors)}/{len(wgs_request)} files read · "
                          f"{_patients} participant{'s' if _patients != 1 else ''} queried · "
                          f"{gdc.received / 1024**2:.2f} MiB this session")
            if _errors:
                wgs_error = f"{len(_errors)} files unavailable · " + " · ".join(sorted(set(_errors)))
    return wgs_error, wgs_loaded, wgs_records, wgs_status


@app.cell(hide_code=True)
def _():
    # Session-local, single-window cache. Elements may only reuse a matching Locus read.
    public_cache = {}
    return (public_cache,)


@app.cell(hide_code=True)
def _(SAMPLES, cnv, focus_row, public_cache, get_view, locus, locus_tumors,
      mutation_scope, pl, retry_mutations, somatic, tabs, variant_source, wgs_records, wgs_error, wgs_status):
    # Follow the settled view, including pans inside the padded cCRE window. Never move the browser.
    _scope = mutation_scope.value
    _active = tabs.value in ("5 · Locus", "6 · Elements") and focus_row is not None and locus is not None
    mutation_window, open_ready = None, False
    _calls = somatic.empty_window()
    _issues = []
    mutation_error = ""
    mutation_note = ""
    if _active and _scope != "Off":
        _view = get_view()
        _win = somatic.window(_view, cnv.CHROM_OFFSET) if _view else locus
        if not _win or _win[2] - _win[1] > somatic.MAX_SPAN:
            mutation_note = "Zoom to one chromosome and ≤2 Mb for somatic variants."
        else:
            _cohort = focus_row["cohort"]
            _home = pl.col("cohort") == _cohort
            _panel = set(SAMPLES.filter(_home)["patient_id"])
            _selected = set(locus_tumors.filter(_home)["patient_id"])
            mutation_window = _win
            _key = (_cohort, *_win)
            _locus = tabs.value == "5 · Locus"
            if _locus and retry_mutations.value:
                public_cache.clear()
            _public = variant_source.value != "WGS" and (_locus or _key in public_cache)
            if _public or wgs_records:
                try:
                    _calls = somatic.read_window(
                        *_key, _panel, _selected, focus_row["patient_id"], focus_row["sample16"],
                        issues=_issues, public=_public, public_cache=public_cache, wgs=wgs_records)
                    open_ready = _public and _key in public_cache
                except (OSError, RuntimeError, ValueError) as _exc:
                    mutation_error = f"Mutations unavailable · {_exc}"
                mutation_note = (
                    f"{_cohort} · {_calls.height} alleles · {(_calls['corces'] > 0).sum()} in Corces · "
                    f"{(_calls['selected'] > 0).sum()} in selection · {_calls['focus'].sum()} in focus"
                )
    mutation_rows = somatic.visible(_calls, _scope)
    if mutation_note and _scope != "Off" and _calls.height:
        mutation_note += f" · {mutation_rows.height} shown"
    if _active and _scope != "Off" and variant_source.value != "WGS":
        _issues.append("UCSC/GDC 2019")
    if wgs_status:
        _issues.append(wgs_status)
    if wgs_error:
        mutation_error = " · ".join(filter(None, (mutation_error, wgs_error)))
    mutation_note = " · ".join(filter(None, [mutation_note, *_issues]))
    return mutation_error, mutation_note, mutation_rows, mutation_window, open_ready


@app.cell(hide_code=True)
def _(e2g_links, get_loaded, locus_ccres, mutation_rows, pl, push, somatic):
    _loaded = get_loaded()
    _region = (_loaded["chrom"], _loaded["lo"], _loaded["hi"]) if _loaded else None
    if locus_ccres.is_empty():
        allele_hits = pl.DataFrame(schema={"variant_id": pl.String, "_key": pl.String})
    else:
        _elements = locus_ccres.with_columns(pl.coalesce("cCRE", "rDHS").alias("_key"))
        allele_hits = somatic.element_overlaps(mutation_rows, _elements)
    variant_display_rows = somatic.decorate(mutation_rows, locus_ccres, e2g_links, _region, overlaps=allele_hits)
    push("mutations", variant_display_rows.drop("callers", "filters"))
    return allele_hits, variant_display_rows


@app.cell(hide_code=True)
def _(cnv, dismiss_mutation, focus_row, get_ag_saved, get_mutation, get_view, locus, mo, mutation_error, mutation_note, mutation_rows, mutation_scope, pl, retry_mutations, tabs):
    _out = None
    ag_pick = None
    if tabs.value == "5 · Locus" and locus is not None and focus_row is not None:
        _parts = []
        if mutation_error:
            _parts.extend([mo.md(mutation_error), retry_mutations])
        if mutation_note:
            _parts.append(mo.md(f"<small>{mutation_note}</small>"))
        _hit = mutation_rows.filter(pl.col("variant_id") == (get_mutation() or ""))
        _saved = get_ag_saved()
        if _hit.height == 1:
            ag_pick = _hit.row(0, named=True)
        elif (
            _saved and _saved[1] is not None and get_view()
            and _saved[0][:2] == (focus_row["label"], get_mutation())
            and _saved[3][:2] == (locus, mutation_scope.value)
        ):
            # Keep a submitted allele pinned while exploring nearby genes.
            _pinned = _saved[3][2]
            _offset = cnv.CHROM_OFFSET[_pinned["chrom"]]
            _left, _right = get_view()
            if _right <= _offset + _pinned["start"] or _left >= _offset + _pinned["end"]:
                ag_pick = _pinned
                _parts.append(mo.md("**Pinned variant outside view**"))
        if ag_pick:
            _r = ag_pick
            _description = " · ".join(filter(None, (_r["variant_id"], _r.get("gene"), (_r.get("consequence") or "").replace("_", " "),
                f"{_r['carriers']} distinct patients", _r.get("callers"), _r.get("filters"))))
            if _r.get("wgs_count"):
                _description += f" · open {_r['open_count']} / WGS {_r['wgs_count']} / shared {_r['shared_count']}"
            if _r.get("source") == "WGS":
                _description += " · Controlled WGS allele stays local"
                ag_pick = None
            _parts.append(mo.plain_text(_description))
            _parts.append(dismiss_mutation)
        _out = mo.hstack(_parts, justify="start", align="center", wrap=True, gap=0.8) if _parts else None
    _out
    return (ag_pick,)


@app.cell(hide_code=True)
def _(cnv, focus_row, get_view, locus, mo, mutation_scope, pl, push, set_params, somatic, tabs, wgs_key,
      wgs_records, wgs_sv, wgs_types):
    _win = somatic.window(get_view(), cnv.CHROM_OFFSET) if get_view() else locus
    _active = bool(tabs.value in ("5 · Locus", "6 · Elements") and wgs_key and wgs_sv.value and wgs_types.value
                   and _win and focus_row and mutation_scope.value != "Off")
    junction_rows = somatic.empty_junctions()
    _summary = None
    if _active and wgs_records:
        _by_patient = {}
        for _record in wgs_records:
            if _record["caller"] in somatic.STRUCTURAL:
                _by_patient.setdefault(_record["patient"], []).append(_record)
        _focus = somatic.participant(focus_row["patient_id"])
        _carriers = 0
        for _patient, _calls in _by_patient.items():
            _rows = somatic.junctions(_calls, *_win, _patient, focus_row["sample16"])
            _rows = _rows.filter(pl.col("svtype").is_in(wgs_types.value))
            _carriers += int(not _rows.is_empty())
            if _patient == _focus:
                junction_rows = _rows
        if mutation_scope.value != "Focus" and tabs.value == "5 · Locus":
            _summary = mo.md(f"<small>Participants with junctions in view · {_carriers} "
                             f"· focus junctions shown · {junction_rows.height}</small>")
    push("junctions", junction_rows)
    set_params(showSV=_active and not junction_rows.is_empty())
    _summary
    return (junction_rows,)


@app.cell(hide_code=True)
def _(cnv, dismiss_mutation, focus_row, get_mutation, get_sv_pin, get_view, go_to, junction_rows, locus,
      mo, pl, set_sv_pin, somatic, tabs, wgs_key, wgs_pass, wgs_types):
    _out = None
    _id = get_mutation() or ""
    if _id.startswith("SV:") and wgs_key and focus_row and tabs.value == "5 · Locus":
        _context = (wgs_key[:2], focus_row["label"], locus, _id, wgs_pass.value, tuple(wgs_types.value))
        _pin = get_sv_pin()
        _hit = junction_rows.filter(pl.col("variant_id") == _id)
        _original = _pin if _pin and _pin[0] == _context else None
        # Keep A and B stable even if the partner chromosome reports the reverse mate.
        _sv = _original[1] if _original else (_hit.row(0, named=True) if _hit.height else None)
        if _sv:
            _home = _original[2] if _original else (somatic.window(get_view(), cnv.CHROM_OFFSET) if get_view() else locus)
            def _jump(chrom, bp):
                set_sv_pin((_context, _sv, _home))
                go_to(chrom, max(0, bp-50000), min(cnv.CHROM_SIZES[chrom], bp+50000))

            _buttons = []
            for _n in (1, 2):
                _chr, _bp = _sv[f"chrom{_n}"], _sv[f"bp{_n}"]
                if _chr in cnv.CHROM_SIZES and 0 <= _bp < cnv.CHROM_SIZES[_chr]:
                    _buttons.append(mo.ui.button(label="View A" if _n==1 else "View B",
                        on_click=lambda _, c=_chr, p=_bp: _jump(c, p)))
            if _original and _home:
                _buttons.append(mo.ui.button(label="Return", on_click=lambda _: go_to(*_home)))
            _width = _sv["bp2"] - _sv["bp1"] if _sv["geometry"] == "link" else 0
            _pad = max(100, _width // 10)
            if _sv["svtype"] in ("DEL", "DUP", "INV") and 0 < _width <= somatic.MAX_SPAN - 2*_pad:
                def _span(_):
                    set_sv_pin((_context, _sv, _home))
                    go_to(_sv["chrom1"], max(0, _sv["bp1"]-_pad), min(cnv.CHROM_SIZES[_sv["chrom1"]], _sv["bp2"]+_pad))
                _buttons.append(mo.ui.button(label="Show span", on_click=_span))
            _event = _sv["event_id"]
            _related = junction_rows.filter(pl.col("event_id") == _event).height if _event else 0
            _text = (f"{_sv['svtype']} · {_sv['caller']} · {_sv['a']} → {_sv['b']} · {_sv['status']} · "
                     f"{_sv['sample']} · {_sv['filters']} · tumor support {_sv['support']}")
            if _related > 1:
                _text += f" · {_related} junctions in this event in view"
            _out = mo.hstack([mo.plain_text(_text), *_buttons, dismiss_mutation], align="center", justify="start", wrap=True)
    _out
    return


@app.cell(hide_code=True)
def _(ag, mo):
    _assays = {
        "Hi-C / Micro-C contacts": "CONTACT_MAPS", "RNA-seq": "RNA_SEQ", "ATAC-seq": "ATAC",
        "DNase": "DNASE", "CAGE": "CAGE", "TF binding": "CHIP_TF", "Histone marks": "CHIP_HISTONE",
        "CpG methylation": "METHYLATION", "Splice sites": "SPLICE_SITES", "Splice site usage": "SPLICE_SITE_USAGE",
        "Splice junctions": "SPLICE_JUNCTIONS", "Single-cell ATAC": "SC_ATAC",
        "Single-cell gene expression": "SC_GENE_EXPRESSION",
    }
    ag_key = mo.ui.text(kind="password", label="AlphaGenome API key")
    ag_load = mo.ui.run_button(label="Load reference tissues and cells")
    ag_outputs = mo.ui.multiselect(_assays, value=list(_assays)[:3], label="Assays", full_width=True)
    ag_length = mo.ui.dropdown(ag.LENGTHS, value="131,072 bp", label="Window")
    get_ag_catalog, set_ag_catalog = mo.state((None, None))
    get_ag_saved, set_ag_saved = mo.state(None)
    ag_clear = mo.ui.button(label="Clear results", on_click=lambda _: set_ag_saved(None))
    return ag_clear, ag_key, ag_length, ag_load, ag_outputs, get_ag_catalog, get_ag_saved, set_ag_catalog, set_ag_saved


@app.cell(hide_code=True)
def _(ag, ag_key, ag_load, mo, set_ag_catalog):
    if ag_load.value and mo.app_meta().mode != "script":
        try:
            with mo.status.spinner(title="Loading AlphaGenome reference conditions…"):
                set_ag_catalog((ag.conditions(ag_key.value), None))
        except (ag.PredictionError, ValueError) as _exc:
            set_ag_catalog((None, str(_exc)))
    return


@app.cell(hide_code=True)
def _(get_ag_catalog, mo):
    ag_catalog, ag_catalog_error = get_ag_catalog()
    if ag_catalog is None:
        ag_condition = mo.ui.text(label="Or enter a condition ID", placeholder="e.g. EFO:0002784")
    else:
        _choices = {f"{r.name} · {r.biosample_type} · {r.condition}": r.condition for r in ag_catalog.itertuples()}
        ag_condition = mo.ui.dropdown(_choices, searchable=True, label="Reference tissue, cell type or cell line", full_width=True)
    return ag_catalog_error, ag_condition


@app.cell(hide_code=True)
def _(ag_catalog_error, ag_condition, ag_key, ag_length, ag_load, ag_outputs, ag_pick, ag_supported, focus_row, gs, mo):
    # Bind the run button to this visible allele and configuration. No key in the result identity.
    ag_target = None
    if ag_supported and ag_pick and ag_condition.value and ag_outputs.value:
        ag_target = (focus_row["label"], ag_pick["variant_id"], ag_condition.value.strip(), tuple(ag_outputs.value), ag_length.value)
    ag_submit = mo.ui.run_button(label="Predict both alleles", kind="success", disabled=not (ag_target and ag_key.value.strip()))
    _out = None
    if ag_pick and not ag_supported:
        _out = mo.callout(mo.md(
            f"**AlphaGenome tracks need genome-spy-python 0.11.0.** This server loaded {gs.__version__}. "
            "Restart it with `uv run marimo run --no-sandbox notebooks/epifolio_atlas.py`."
        ), kind="warn")
    elif ag_pick:
        _out = mo.vstack([
            mo.md("**AlphaGenome 2** · Compare predicted reference and alternate alleles in a human reference context. These are model predictions, independent of the patient's measured tracks."),
            mo.hstack([ag_key, ag_load, mo.md("[Get a key](https://alphagenome.google/)")], justify="start", align="end", wrap=True),
            *([mo.callout(mo.md(ag_catalog_error), kind="warn")] if ag_catalog_error else []),
            ag_condition,
            ag_outputs,
            mo.hstack([ag_length, ag_submit], justify="start", align="end"),
            mo.md("<small>Use a trusted local session. Predict sends the verified hg38 allele, interval, condition and selected assays to AlphaGenome. Patient and sample identifiers stay local.</small>"),
        ], gap=0.45)
    _out
    return ag_submit, ag_target


@app.cell(hide_code=True)
def _(ag, ag_key, ag_pick, ag_submit, ag_target, locus, mo, mutation_scope, set_ag_saved):
    ag_attempt = bool(ag_submit.value and ag_target and ag_pick and mo.app_meta().mode != "script")
    if ag_attempt:
        from epifolio.somatic import normalize_variant as _normalize

        try:
            with mo.status.spinner(title="Checking hg38 and predicting both alleles…"):
                _pos, _ref, _alt = _normalize(ag_pick)
                _, _, _condition, _outputs, _length = ag_target
                _result = ag.predict(
                    ag_key.value, chrom=ag_pick["chrom"], pos1=_pos, ref=_ref, alt=_alt,
                    condition=_condition, outputs=_outputs, length=_length,
                )
            set_ag_saved((ag_target, _result, None, (locus, mutation_scope.value, ag_pick)))
        except (ag.PredictionError, ValueError) as _exc:
            set_ag_saved((ag_target, None, str(_exc)))
        except OSError:
            set_ag_saved((ag_target, None, "Could not verify the hg38 reference. Retry when GenomeSpy is reachable."))
    return (ag_attempt,)


@app.cell(hide_code=True)
def _(ag_pick, ag_target, get_ag_saved):
    ag_result = ag_error = None
    _saved = get_ag_saved()
    if ag_pick and _saved and _saved[0] == ag_target:
        _, ag_result, ag_error = _saved[:3]
    return ag_error, ag_result


@app.cell(hide_code=True)
def _(ag, cnv, get_ag_saved, go_to, mo):
    # These controls depend only on a new prediction, never on a browser pan.
    _saved = get_ag_saved()
    _result = _saved[1] if _saved else None
    _options = ag.channels(_result.prediction) if _result else {}
    _maps, ag_labels, _initial = ag.choices(_options)
    ag_contacts = mo.ui.dropdown(_maps, value=next(iter(_maps), None), allow_select_none=True, searchable=True, label="Contact map")
    ag_channels = mo.ui.multiselect(
        ag_labels, value=_initial, max_selections=ag.SLOTS, full_width=True,
        label=f"Visible channels · up to {ag.SLOTS} · training support",
    )
    ag_mode = mo.ui.radio({"All": "All", "REF": "REF", "ALT": "ALT", "ALT − REF": "Delta"}, value="All", inline=True)

    def _show_interval(_):
        if _result:
            _iv = _result.interval
            go_to(_iv.chromosome, max(0, _iv.start), min(cnv.CHROM_SIZES[_iv.chromosome], _iv.end))

    ag_zoom = mo.ui.button(label="Show interval", on_click=_show_interval)
    return ag_channels, ag_contacts, ag_labels, ag_mode, ag_zoom


@app.cell(hide_code=True)
def _(ag_channels, ag_contacts, ag_labels, ag_layers, ag_mode, ag_result, browser, cnv, get_view, push, set_params):
    _labels = {v: k for k, v in ag_labels.items()}
    ag_messages = ag_layers.update(
        ag_result, [(_labels[c], c) for c in ag_channels.value], ag_contacts.value,
        ag_mode.value, get_view(), cnv.CHROM_OFFSET, browser, push, set_params,
    )
    return (ag_messages,)


@app.cell(hide_code=True)
def _(ag_channels, ag_clear, ag_contacts, ag_error, ag_messages, ag_mode, ag_result, ag_zoom, mo):
    _out = None
    if ag_error:
        _out = mo.callout(mo.md(ag_error), kind="warn")
    elif ag_result is not None:
        _iv = ag_result.interval
        _items = [
            mo.md(f"**{ag_result.variant}** · {ag_result.condition} · hg38 {_iv.chromosome}:{_iv.start + 1:,}–{_iv.end:,} · {ag_result.version}"),
            *[mo.callout(mo.md(w), kind="warn") for w in (*ag_result.warnings, *ag_messages)],
        ]
        if ag_channels.options:
            _items.append(ag_channels)
        _items.append(mo.hstack([
            *([ag_contacts] if ag_contacts.options else []), ag_mode, ag_zoom, ag_clear,
        ], justify="start", align="center", wrap=True))
        if not ag_channels.value and not ag_contacts.value:
            _items.append(mo.md("No channels visible. Choose a channel above to display its predictions."))
        else:
            _items.append(mo.md("<small>Predictions below the mutation track · paired scales for REF and ALT · green for gain and rose for loss in ALT − REF.</small>"))
            if ag_contacts.value and ag_mode.value == "All":
                _items.append(mo.md("<small>Contact maps show the near-diagonal region. Select a single view to expand the triangle.</small>"))
        _out = mo.vstack(_items, gap=0.45)
    _out
    return


@app.cell(hide_code=True)
def _(CCRE_CLASSES, CN_COLORS, CN_LEVELS, NMF_COLORS, PROGRAMS, browser, mo):
    # ---- The genome browser, displayed once by a cell with no reactive inputs, so it is never re-mounted ----
    def _sw(c, t):
        return (
            "<span style='display:inline-flex;align-items:center;gap:2px;margin-right:6px'>"
            f"<span style='width:9px;height:9px;background:{c};display:inline-block;border-radius:2px'></span>{t}</span>"
        )

    _legend = (
        "<div style='font-size:0.72rem;opacity:.85;line-height:1.5'>"
        + "<b>ASCAT CN</b> " + "".join(_sw(c, t) for t, c in zip(CN_LEVELS, CN_COLORS))
        + " &nbsp;<b>NMF</b> " + "".join(_sw(c, t.removeprefix("NMF")) for t, c in zip(PROGRAMS, NMF_COLORS))
        + " &nbsp;<b>ATAC z</b> " + _sw("#e5e5e5", "low") + _sw("#7e7e7e", "0") + _sw("#171717", "high")
        + " &nbsp;<b>cCRE</b> " + "".join(_sw(c, t) for t, c in CCRE_CLASSES.items())
        + "<br><span style='opacity:.7'>scroll = zoom · drag = pan · <b>shift+drag</b> on the cCRE, ATAC heatmap or accessibility tracks, or click a cCRE = select cCREs (one selection at a time) · "
        "click a heatmap row = focus that tumor</span></div>"
    )
    mo.Html(f"<div id='epifolio-atlas-browser'>{mo.as_html(browser).text}{_legend}</div>")


@app.cell(hide_code=True)
def _(ag, ag_channels, ag_labels, ag_result, mo):
    # Keep sortable feature values below the browser, off the viewport update path.
    _tables = {}
    if ag_result is not None:
        for _label, _channel in ag_labels.items():
            if _channel in ag_channels.value and _channel[0] in {"SPLICE_JUNCTIONS", "SC_GENE_EXPRESSION"}:
                try:
                    _rows = ag.feature_table(ag_result.prediction, _channel, ag_result.variant)
                except ValueError:
                    continue  # The track displays the validation error above.
                if _rows.height:
                    _tables[_label] = mo.ui.table(_rows, selection=None, page_size=8, label="All features · hg38 BED coordinates")
    mo.accordion(_tables) if _tables else None
    return


@app.cell(hide_code=True)
def _(CCRE_CLASSES, mo):
    class_chips = mo.ui.multiselect(options=list(CCRE_CLASSES), value=[], label="cCRE classes")
    return (class_chips,)



@app.cell(hide_code=True)
def _(clear_sel, mo, set_zpick):
    clear_pick_btn = mo.ui.button(label="Clear selection", kind="neutral", on_click=lambda _: (clear_sel(), set_zpick([])))
    return (clear_pick_btn,)


@app.cell(hide_code=True)
def _(class_chips, get_sel, locus_ccres, pl, set_params, set_zpick):
    # ---- Elements selection: the browser's interval or click ----
    set_params(classKey="|".join(class_chips.value))
    set_zpick([])  # a new set of cCREs starts with no scatter pick
    _sel = get_sel()
    _browser = []
    if _sel is not None:
        _c, _a, _b, _how = _sel
        _browser = locus_ccres.filter((pl.col("chrom") == _c) & (pl.col("end") > _a) & (pl.col("start") < _b))["rDHS"].to_list()
    sel_ccres = locus_ccres.filter(pl.col("rDHS").is_in(_browser))
    if class_chips.value:
        sel_ccres = sel_ccres.filter(pl.col("class").is_in(class_chips.value))
    set_params(pickKey="|".join(sel_ccres["cCRE"].drop_nulls().to_list()))
    if _sel is None:
        sel_note = "Shift+drag on the cCRE, ATAC heatmap or accessibility tracks in Locus, or click a cCRE there"
    else:
        sel_note = f"{sel_ccres.height} cCRE{'s' if sel_ccres.height != 1 else ''} ({_how} {_c}:{_a:,}–{_b:,})"
    return sel_ccres, sel_note


@app.cell(hide_code=True)
def _(MOTIF_CCRE_MAX, mo, models, pl, read_motifs, sel_ccres, tabs):
    # ---- Step 6 data: motif instances inside the selected cCREs (byte-range bigBed reads, both models) ----
    # Each model named by the ENCODE motif file it reads, e.g. "ENCODE normal - ENCFF082RKG (breast epithelium) - ATAC-seq".
    model_labels = {
        _k: f"ENCODE {'normal' if _k == 'matched normal' else 'cell line'} - {_m.get('motifs_file') or _m.get('annotation', '?')} ({_m.get('biosample')}) - {_m.get('assay', '')}"
        for _k, _m in models.items()
        if _m.get("motifs")
    }
    motif_rows, motif_note = None, ""
    if tabs.value == "6 · Elements" and sel_ccres.height:
        _iv = [(r["chrom"], r["start"], r["end"], r["cCRE"] or r["rDHS"]) for r in sel_ccres.head(MOTIF_CCRE_MAX).iter_rows(named=True)]
        _parts = []
        with mo.status.spinner(title=f"Reading motif instances in {len(_iv)} cCREs…"):
            for _k, _m in models.items():
                if _m.get("motifs"):
                    _parts.append(read_motifs(_m["motifs"], _iv).with_columns(pl.lit(model_labels[_k]).alias("model"), pl.lit(_k).alias("source")))
        motif_rows = pl.concat(_parts) if _parts else None
        if motif_rows is not None:
            # "unvalidated" calls carry no TF assignment and are left out; other non-canonical calls
            # (tandem repeats, high-GC/AT, low complexity) are kept.
            motif_rows = motif_rows.filter(pl.col("name").str.split("_").list.first() != "unvalidated")
        motif_note = f"first {MOTIF_CCRE_MAX} of {sel_ccres.height} cCREs" if sel_ccres.height > MOTIF_CCRE_MAX else f"{len(_iv)} cCREs"
    return model_labels, motif_note, motif_rows


@app.cell(hide_code=True)
def _(mo, motif_rows, pl):
    # Motif families present in the selection (the part of the name before "_pos"/"_neg", as stored).
    _fam = (
        sorted(motif_rows.select(pl.col("name").str.split("_").list.first()).to_series().unique().to_list())
        if motif_rows is not None and motif_rows.height
        else []
    )
    family_filter = mo.ui.multiselect(options=_fam, value=[], label="Motif families")
    return (family_filter,)


@app.cell(hide_code=True)
def _(e2g_links, family_filter, motif_rows, pl, sel_ccres):
    # ---- One row per selected element: stored fields, its rE2G targets, and the motif families inside it.
    # The same facts in long form (elem_targets, elem_motifs) feed the Summary charts. ----
    _base = sel_ccres.with_columns(pl.col("cCRE").fill_null(pl.col("rDHS")).alias("_key"))
    _t = _base.select("_key", "chrom", "start", "end")
    if e2g_links is not None and _t.height:
        _lk = e2g_links.filter(pl.col("chrom").is_in(_t["chrom"].unique().implode()))
        elem_targets = (
            _t.join(_lk, on="chrom", how="inner")
            .filter((pl.col("start_right") <= pl.col("end")) & (pl.col("end_right") >= pl.col("start")))
            .group_by("_key", "gene")
            .agg(pl.col("score").max())
        )
    else:
        elem_targets = pl.DataFrame(schema={"_key": pl.String, "gene": pl.String, "score": pl.Float64})
    _targets = elem_targets.group_by("_key").agg(
        (pl.col("gene") + " (" + pl.col("score").round(2).cast(pl.String) + ")").sort().str.join(", ").alias("rE2G targets")
    )
    motif_view = None
    if motif_rows is not None and motif_rows.height:
        motif_view = motif_rows.with_columns(pl.col("name").str.split("_").list.first().alias("family"))
        if family_filter.value:
            motif_view = motif_view.filter(pl.col("family").is_in(family_filter.value))
        _fam = (
            motif_view.with_columns(pl.when(pl.col("source") == "matched normal").then(pl.lit("matched-normal motifs")).otherwise(pl.lit("cell-line motifs")).alias("_m"))
            .group_by("cCRE", "_m")
            .agg(pl.col("family").unique().sort().str.join(", "))
            .pivot(on="_m", index="cCRE", values="family")
            .rename({"cCRE": "_key"})
        )
    else:
        _fam = pl.DataFrame(schema={"_key": pl.String})
    elem_motifs = (
        motif_view.select(pl.col("cCRE").alias("_key"), "family", "source").unique()
        if motif_view is not None
        else pl.DataFrame(schema={"_key": pl.String, "family": pl.String, "source": pl.String})
    )
    elem_base = _base
    if family_filter.value and motif_view is not None:
        elem_base = _base.filter(pl.col("_key").is_in(motif_view["cCRE"].unique().implode()))
    elements_view = (
        _base.join(_targets, on="_key", how="left")
        .join(_fam, on="_key", how="left")
        .with_columns(pl.col("_key").alias("cCRE"))
        .drop("_key", "rDHS")
        .rename({"nmf": "program", "tumor_z": "focus tumor z", "healthy_z": "normal z", "copy_number": "focus CN"})
    )
    if family_filter.value and motif_view is not None:
        elements_view = elements_view.filter(pl.col("cCRE").is_in(motif_view["cCRE"].unique().implode()))
    for _c in ("matched-normal motifs", "cell-line motifs"):
        if _c not in elements_view.columns:
            elements_view = elements_view.with_columns(pl.lit(None, dtype=pl.String).alias(_c))
    elements_view = elements_view.with_columns(pl.col("rE2G targets", "matched-normal motifs", "cell-line motifs").fill_null("—"))
    # ENCODE cCRE v4 accessions (EH38E…) have a SCREEN page; the column sits right after the ID.
    elements_view = elements_view.with_columns(
        pl.when(pl.col("cCRE").str.starts_with("EH38E")).then(pl.col("cCRE")).alias("ENCODE SCREEN")
    ).select("cCRE", "ENCODE SCREEN", pl.exclude("cCRE", "ENCODE SCREEN"))
    return elem_base, elem_motifs, elem_targets, elements_view, motif_view


@app.cell(hide_code=True)
def _(mo):
    # What splits the "cCREs by class" bars.
    summary_split = mo.ui.dropdown(
        options=["Target gene (rE2G)", "NMF program", "TF family", "Focus copy number", "cCRE class"],
        value="Target gene (rE2G)",
        label="Split bars by",
    )
    return (summary_split,)


@app.cell(hide_code=True)
def _(mo):
    # cCREs picked (lasso / box) on the tumor-vs-normal scatter; kept as state so redrawing the figure keeps them.
    get_zpick, set_zpick = mo.state([])
    return get_zpick, set_zpick


@app.cell(hide_code=True)
def _(mo):
    element_tab = mo.ui.tabs({k: "" for k in ("Elements", "Small variants", "SVs", "Motif instances")})
    variant_area = mo.ui.dropdown(["Selected interval", "Selected cCREs", "Scatter pick"],
                                  value="Selected interval", label="Show variants in")
    element_filter = mo.ui.dropdown(["All", "With variants", "With focus variants", "With SV breakpoints", "With SV spans"],
                                    value="All", label="Element rows")
    mark_focus = mo.ui.checkbox(False, label="Outline focus variants")
    mark_breaks = mo.ui.checkbox(False, label="Outline SV breakpoints")
    return element_tab, variant_area, element_filter, mark_focus, mark_breaks


@app.cell(hide_code=True)
def _(allele_hits, elem_base, focus_row, gdc, get_sel, junction_rows, mutation_error, mutation_scope,
      mutation_window, open_ready, somatic, tabs, variant_display_rows, variant_source, wgs_loaded,
      wgs_mode, wgs_status, wgs_types):
    # Only intersect data already acquired in Locus. Motif and scatter controls never fetch variants.
    selection_data, element_counts, selection_status = None, None, ""
    small_ready, sv_ready = False, False
    _sel = get_sel()
    if tabs.value == "6 · Elements" and _sel and focus_row:
        _chrom, _lo, _hi, _ = _sel
        _notes = [f"{variant_source.value} · {mutation_scope.value} · {focus_row['label']}"]
        if mutation_scope.value == "Off":
            _notes.append("Variants are off in Locus.")
        elif not mutation_window:
            _notes.append("Open Locus and zoom to one chromosome within 2 Mb to load variants.")
        elif _lo >= _hi or mutation_window[0] != _chrom or mutation_window[2] <= _lo or mutation_window[1] >= _hi:
            _notes.append("Selection outside the loaded variant window. Return to Locus to select the region again.")
        else:
            _left, _right = max(_lo, mutation_window[1]), min(_hi, mutation_window[2])
            if (_left, _right) != (_lo, _hi):
                _notes.append(f"Partial selection · only {_chrom}:{_left:,}–{_right:,} loaded.")
            _wgs_small = any(f["workflow_type"] in somatic.SMALL for f in wgs_loaded)
            small_ready = open_ready or _wgs_small
            sv_ready = bool(wgs_types.value) and any(
                f["workflow_type"] in somatic.STRUCTURAL and
                f["tcga_participant_id"] == somatic.participant(focus_row["patient_id"]) for f in wgs_loaded)
            if wgs_mode:
                _notes.append(wgs_status or ("WGS requires a GDC token in Locus." if gdc is None
                                             else "No WGS files loaded for this selection. Check Locus."))
            if mutation_error:
                _notes.append(mutation_error)
            if not small_ready and not sv_ready:
                _notes.append("No matching variant data loaded.")
            else:
                selection_data = somatic.selection_overlaps(
                    variant_display_rows, allele_hits, junction_rows, elem_base, (_chrom, _left, _right))
                element_counts = somatic.element_counts(elem_base, *selection_data[2:],
                                                       public=open_ready, wgs=_wgs_small, structural=sv_ready)
        selection_status = " · ".join(_notes)
    return element_counts, selection_data, selection_status, small_ready, sv_ready


@app.cell(hide_code=True)
def _(element_counts, element_filter, elements_view, get_zpick, pl, selection_data, variant_area):
    # Filter the allele and junction rows by stable keys, never by the displayed row order.
    element_rows = elements_view
    _pick = set(get_zpick()) & set(element_rows["cCRE"].to_list())
    if _pick:
        element_rows = element_rows.filter(pl.col("cCRE").is_in(sorted(_pick)))
    selected_variants = selected_svs = None
    overlapping_count = 0
    if selection_data is not None:
        _alleles, _svs, _small_hits, _sv_hits = selection_data
        element_rows = element_rows.join(element_counts, left_on="cCRE", right_on="_key", how="left", maintain_order="left")
        _require = {"With variants": "Variants", "With focus variants": "Focus variants",
                    "With SV breakpoints": "SV breakpoints", "With SV spans": "SV spans"}.get(element_filter.value)
        if _require:
            element_rows = element_rows.filter(pl.col(_require) > 0)
        if variant_area.value != "Selected interval":
            _keys = element_counts
            if _require:
                _keys = _keys.filter(pl.col(_require) > 0)
            if variant_area.value == "Scatter pick":
                _keys = _keys.filter(pl.col("_key").is_in(sorted(_pick)))
            _small_hits = _small_hits.join(_keys, on="_key", how="semi")
            _sv_hits = _sv_hits.join(_keys, on="_key", how="semi")
        _how = "left" if variant_area.value == "Selected interval" else "inner"
        _ids = _small_hits.group_by("variant_id").agg(pl.col("_key").unique().sort().str.join(", ").alias("Selected cCREs"))
        selected_variants = (_alleles.join(_ids, on="variant_id", how=_how)
                             .with_columns(pl.col("Selected cCREs").fill_null("—")).sort("start", "variant_id"))
        _relations = {"Breakpoint cCREs": pl.col("breakpoints") > 0, "Span overlaps cCREs": pl.col("span"),
                      "Fully enclosed cCREs": pl.col("encompassed"), "Confidence interval cCREs": pl.col("uncertain")}
        _links = _sv_hits.group_by("variant_id").agg(
            pl.col("_key").filter(_match).sort().str.join(", ").alias(_label) for _label, _match in _relations.items()
        )
        selected_svs = (_svs.join(_links, on="variant_id", how=_how)
                        .with_columns(pl.col(list(_relations)).replace("", "—").fill_null("—")).sort("bp1", "variant_id"))
        overlapping_count = len(set(_small_hits["_key"]) | set(_sv_hits["_key"]))
    return element_rows, overlapping_count, selected_variants, selected_svs


@app.cell(hide_code=True)
def _(mo, pl, selected_svs, selected_variants, small_ready, sv_ready):
    small_table = junction_table = None
    def _table(rows):
        return mo.ui.table(rows, selection="single", hidden_columns=["variant_id"], show_download=False,
                           show_column_summaries=False, show_data_types=False, page_size=10, max_height=450)
    if small_ready and selected_variants.height:
        small_table = _table(selected_variants.select(
            "variant_id", pl.format("{}:{}", "chrom", pl.col("start")+1).alias("hg38 start"),
            "ref", "alt", "gene", "consequence", "Selected cCREs", "context", "source", "carriers", "focus",
            "sample_match", "open_count", "wgs_count", "shared_count", "elements", "targets", "callers", "filters"
        ).rename({"carriers":"Patients", "sample_match":"Same sample/vial", "elements":"Focus cCREs · ATAC z · CN",
                  "targets":"rE2G targets", "context":"cCRE class", "open_count":"Open", "wgs_count":"WGS", "shared_count":"Shared"}))
    if sv_ready and selected_svs.height:
        junction_table = _table(selected_svs.select(
            "variant_id", "svtype", "a", "b", "Breakpoint cCREs", "Span overlaps cCREs",
            "Fully enclosed cCREs", "Confidence interval cCREs", "breakpoints", "span", "encompassed",
            "uncertain", "caller", "support", "filters", "sample", "status"
        ).rename({"svtype":"Type", "a":"A", "b":"B", "breakpoints":"Ends in interval", "span":"Span overlaps",
                  "encompassed":"Encloses interval", "uncertain":"CI overlaps", "sample":"Sample match"}))
    return junction_table, small_table


@app.cell(hide_code=True)
def _(element_tab, junction_table, mo, pl, select_variant, selected_svs, selected_variants, small_table,
      sv_ready, small_ready, visit_locus):
    variant_panel = None
    if element_tab.value in ("Small variants", "SVs"):
        _sv = element_tab.value == "SVs"
        _table = junction_table if _sv else small_table
        _ready = sv_ready if _sv else small_ready
        _parts = []
        if not _ready:
            _parts.append(mo.md("No focus SV data loaded. Choose a WGS structural workflow in Locus." if _sv
                                else "No small-variant data loaded. Check the source and scope in Locus."))
        elif _table is None:
            _parts.append(mo.md("No matching calls in the loaded data for this selection."))
        else:
            _parts.extend([mo.md("Select a junction to inspect its breakpoints in Locus." if _sv else
                                 "Select a row to inspect it in Locus. Only eligible public alleles can be sent to AlphaGenome 2."), _table])
            if _table.value is not None and len(_table.value):
                _id = _table.value["variant_id"][0]
                _rows = selected_svs if _sv else selected_variants
                _match = _rows.filter(pl.col("variant_id") == _id)
                if _match.height == 1:
                    _row = _match.row(0, named=True)
                    def _open(_, key=_id):
                        select_variant(key)
                        visit_locus(lambda n: n+1)
                    if _sv:
                        _text = f"{_row['svtype']} · {_row['a']} → {_row['b']} · {_row['caller']} · {_row['status']}"
                        _action = "View breakpoints in Locus"
                    else:
                        _text = f"{_id} · {_row['gene'] or '—'} · {_row['consequence'] or 'Unannotated'} · {_row['elements']}"
                        _action = "View in Locus"
                        if _row["source"] == "WGS":
                            _text += " · Controlled WGS allele stays local"
                        else:
                            _action = "Explore with AlphaGenome 2 in Locus"
                    _parts.extend([mo.plain_text(_text), mo.ui.button(label=_action, on_click=_open)])
        variant_panel = mo.vstack(_parts)
    return (variant_panel,)


@app.cell(hide_code=True)
def _(
    CCRE_CLASSES,
    CN_COLORS,
    CN_LEVELS,
    MOTIF_CCRE_MAX,
    NMF_COLORS,
    NO_READ,
    PROGRAMS,
    elem_base,
    elem_motifs,
    elem_targets,
    element_counts,
    get_zpick,
    go,
    locus_gene,
    mark_breaks,
    mark_focus,
    mo,
    model_labels,
    pl,
    sel_ccres,
    summary_split,
    tabs,
):
    # ---- Summary of the selected cCREs: counts by class (split by one stored field), tumor vs normal
    # accessibility, and the predicted TF motif families. Everything is read from what the tables hold. ----
    summary_view, summary_note, z_plot = None, "", None
    if tabs.value == "6 · Elements" and elem_base.height:
        _QUAL = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#17becf"]
        _GRAY, _LIGHT = "#a1a1aa", "#e4e4e7"
        _TOP = len(_QUAL)
        _layout = dict(template="plotly_white", margin=dict(l=50, r=10, t=40, b=40), font=dict(size=11), legend=dict(font=dict(size=10)))
        _present = set(elem_base["class"].drop_nulls().to_list())
        _classes = [c for c in CCRE_CLASSES if c in _present] + sorted(_present - set(CCRE_CLASSES))
        _driver = locus_gene
        # cCREs whose motif instances were read (the motif read stops at MOTIF_CCRE_MAX, in selection order).
        _read = set(sel_ccres.head(MOTIF_CCRE_MAX).select(pl.col("cCRE").fill_null(pl.col("rDHS")))["cCRE"].to_list())
        # cCREs with reads in both the focus tumor and its matched normal (values at or below NO_READ mean no reads).
        _valid = (pl.col("tumor_z") > NO_READ) & pl.col("healthy_z").is_not_null() & (pl.col("healthy_z") > NO_READ)
        _b = elem_base.with_columns(pl.when(_valid).then(pl.col("tumor_z") - pl.col("healthy_z")).alias("_dz"))
        # The scatter pick narrows both bar charts (and the Elements table); the scatter itself keeps every cCRE.
        _pick = set(get_zpick()) & set(_b["_key"].to_list())
        _bb = _b.filter(pl.col("_key").is_in(list(_pick))) if _pick else _b
        _of = f"{len(_pick)} of {elem_base.height} selected cCREs (picked on the scatter)" if _pick else f"{elem_base.height} selected cCREs"

        def _top(long, none_label, other_label, first=None):
            # The most frequent values keep their own color; the rest become "other", then "none".
            _n = long.filter(pl.col("value").is_not_null()).group_by("value").agg(pl.col("_key").n_unique().alias("n")).sort(["n", "value"], descending=[True, False])
            _vals = _n["value"].to_list()
            if first in _vals:
                _vals = [first] + [v for v in _vals if v != first]
            _keep = _vals[:_TOP]
            long = long.with_columns(
                pl.when(pl.col("value").is_null()).then(pl.lit(none_label))
                .when(pl.col("value").is_in(_keep)).then(pl.col("value"))
                .otherwise(pl.lit(other_label)).alias("value")
            )
            _cmap = {v: c for v, c in zip(_keep, _QUAL)} | {other_label: _GRAY, none_label: _LIGHT}
            return long, _cmap

        _split = summary_split.value
        _multi = ""
        _keys = _bb.select("_key", "class")
        if _split == "cCRE class":
            _long = _keys.with_columns(pl.col("class").alias("value"))
            _cmap = dict(CCRE_CLASSES)
        elif _split == "NMF program":
            _long = _bb.select("_key", "class", pl.col("nmf").fill_null("none").alias("value"))
            _cmap = dict(zip(PROGRAMS, NMF_COLORS)) | {"none": _GRAY}
        elif _split == "Focus copy number":
            _long = _bb.select("_key", "class", pl.col("copy_number").fill_null("Unmapped").alias("value"))
            _cmap = dict(zip(CN_LEVELS, CN_COLORS))
        elif _split == "Target gene (rE2G)":
            _long, _cmap = _top(
                _keys.join(elem_targets.select("_key", pl.col("gene").alias("value")), on="_key", how="left"),
                "no rE2G link", "other genes", first=_driver,
            )
            _multi = "A cCRE linked to several genes counts once per gene, so a bar can be taller than its number of cCREs."
        else:  # TF family
            _long, _cmap = _top(
                _keys.join(elem_motifs.select("_key", pl.col("family").alias("value")).unique(), on="_key", how="left"),
                "no motif hit", "other families",
            )
            _long = _long.with_columns(pl.when(~pl.col("_key").is_in(list(_read))).then(pl.lit("motifs not read")).otherwise(pl.col("value")).alias("value"))
            _cmap = _cmap | {"motifs not read": "#f4f4f5"}
            _multi = "A cCRE holding several motif families counts once per family, so a bar can be taller than its number of cCREs."
        _counts = _long.group_by("class", "value").agg(pl.col("_key").n_unique().alias("n"))
        _order = [v for v in _cmap if v in set(_counts["value"].to_list())] + sorted(set(_counts["value"].to_list()) - set(_cmap))
        _fig_class = go.Figure()
        for _v in _order:
            _c = dict(_counts.filter(pl.col("value") == _v).select("class", "n").iter_rows())
            _fig_class.add_bar(
                x=_classes, y=[_c.get(k, 0) for k in _classes], name=_v, marker_color=_cmap.get(_v, _GRAY),
                hovertemplate=f"%{{x}} · {_v}: %{{y}} cCREs<extra></extra>",
            )
        _fig_class.update_layout(
            barmode="stack", height=380, title=dict(text=f"{_of} by class, split by {_split.lower()}", font=dict(size=13)),
            yaxis_title="cCREs", **_layout,
        )
        if _split == "cCRE class":
            _fig_class.update_layout(showlegend=False)

        # Tumor vs normal: one dot per cCRE with reads in both, colored by class; the diagonal is "no change".
        _tg = elem_targets.group_by("_key").agg((pl.col("gene") + " (" + pl.col("score").round(2).cast(pl.String) + ")").sort().str.join(", ").alias("targets"))
        _sc = _b.filter(pl.col("_dz").is_not_null()).join(_tg, on="_key", how="left").with_columns(pl.col("targets").fill_null("—"), pl.col("nmf").fill_null("none"))
        if element_counts is not None:
            _sc = _sc.join(element_counts, on="_key", how="left", maintain_order="left")
        _sc = _sc.with_columns(
            (pl.col("Focus variants").fill_null(0) > 0 if element_counts is not None and mark_focus.value else pl.lit(False)).alias("_focus"),
            (pl.col("SV breakpoints").fill_null(0) > 0 if element_counts is not None and mark_breaks.value else pl.lit(False)).alias("_break"))
        _fig_z = go.Figure()
        for _k in _classes:
            _d = _sc.filter(pl.col("class") == _k)
            if _d.height:
                _fig_z.add_scatter(
                    x=_d["healthy_z"].to_list(), y=_d["tumor_z"].to_list(), mode="markers", name=_k,
                    marker=dict(color=CCRE_CLASSES.get(_k, _GRAY), size=7, opacity=0.8,
                                line=dict(width=[2 if a or b else 0.5 for a,b in _d.select("_focus","_break").iter_rows()],
                                          color=["#7c3aed" if a and b else "#dc2626" if b else "#0f172a" if a else "#ffffff"
                                                 for a,b in _d.select("_focus","_break").iter_rows()])),
                    customdata=_d.select("_key", "nmf", "targets").rows(),
                    # "cCRE=%{…}": marimo returns each "name=%{…}" part of the template as a field of a selected point.
                    hovertemplate="cCRE=%{customdata[0]}<br>tumor z %{y:.2f} · normal z %{x:.2f}<br>%{customdata[1]} · %{customdata[2]}<extra></extra>",
                    # The pick stays drawn across redraws: picked points solid, the rest faded.
                    selectedpoints=[i for i, k in enumerate(_d["_key"].to_list()) if k in _pick] if _pick else None,
                    selected=dict(marker=dict(opacity=1)),
                    unselected=dict(marker=dict(opacity=0.15)),
                )
        if _sc.height:
            _lo = float(min(_sc["healthy_z"].min(), _sc["tumor_z"].min()))
            _hi = float(max(_sc["healthy_z"].max(), _sc["tumor_z"].max()))
            _fig_z.add_shape(type="line", x0=_lo, y0=_lo, x1=_hi, y1=_hi, line=dict(color=_GRAY, dash="dot", width=1))
        _fig_z.update_layout(
            height=380, title=dict(text=f"Focus tumor vs matched normal ATAC z ({_sc.height} of {_b.height} cCREs have both)", font=dict(size=13)),
            xaxis_title="matched normal ATAC z", yaxis_title="focus tumor ATAC z", dragmode="lasso", **_layout,
        )
        z_plot = mo.ui.plotly(_fig_z)

        # Predicted TFs: how many selected cCREs hold each motif family, and which ENCODE ChromBPNet model calls it.
        _fig_tf = None
        if elem_motifs.height:
            _src = (elem_motifs.filter(pl.col("_key").is_in(list(_pick))) if _pick else elem_motifs).group_by("_key", "family").agg(pl.col("source").unique().alias("s")).with_columns(
                pl.when(pl.col("s").list.len() > 1).then(pl.lit("both"))
                .otherwise(pl.col("s").list.first()).alias("source")
            )
            _tot = _src.group_by("family").agg(pl.col("_key").n_unique().alias("n")).sort(["n", "family"], descending=[True, False]).head(25)
            _fams = list(reversed(_tot["family"].to_list()))
            _cnt = _src.filter(pl.col("family").is_in(_fams)).group_by("family", "source").agg(pl.len().alias("n"))
            # Legend: each model named by its ENCODE motif file, e.g. "ENCODE normal only - ENCFF082RKG (breast epithelium) - ATAC-seq".
            _only = {k: v.replace(" - ", " only - ", 1) for k, v in model_labels.items()}
            _fig_tf = go.Figure()
            for _s, _name, _col in (
                ("both", "Both", "#7e22ce"),
                ("matched normal", _only.get("matched normal", "ENCODE normal only"), "#0d9488"),
                ("cell line", _only.get("cell line", "ENCODE cell line only"), "#d97706"),
            ):
                _c = dict(_cnt.filter(pl.col("source") == _s).select("family", "n").iter_rows())
                _fig_tf.add_bar(
                    y=_fams, x=[_c.get(f, 0) for f in _fams], orientation="h", name=_name, marker_color=_col,
                    hovertemplate=f"%{{y}} · {_name}: %{{x}} cCREs<extra></extra>",
                )
            _fig_tf.update_layout(
                barmode="stack", height=max(280, 22 * len(_fams) + 120),
                title=dict(text=f"ChromBPNet predicted TF motif families in {len(_read & set(elem_base['_key'].to_list()))} read cCREs (top {len(_fams)})" + (" · scatter pick" if _pick else ""), font=dict(size=13)),
                xaxis_title="cCREs with an instance", **_layout,
            )
            _fig_tf.update_layout(margin=dict(l=50, r=10, t=80, b=40), legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=10)))
        summary_note = " ".join(
            x for x in (
                _multi,
                "TF families are ENCODE ChromBPNet predictions for the matched normal tissue and cell line.",
                "Lasso or box points on the scatter to narrow both bar charts and the Elements table; Clear selection resets it.",
            ) if x
        )
        summary_view = mo.vstack(
            [
                mo.hstack([_fig_class, z_plot], widths=[1, 1], gap=1),
                _fig_tf if _fig_tf is not None else mo.md("<span style='font-size:.8rem;opacity:.7'>No motif instances in the selected cCREs.</span>"),
            ]
        )
    return summary_note, summary_view, z_plot


@app.cell(hide_code=True)
def _(get_zpick, set_zpick, z_plot):
    # Lasso / box on the scatter -> picked cCREs. The empty value of a freshly redrawn scatter never clears them.
    _keys = sorted({str(p["cCRE"]) for p in ((z_plot.value if z_plot is not None else None) or []) if isinstance(p, dict) and p.get("cCRE")})
    if _keys and _keys != list(get_zpick()):
        set_zpick(_keys)


@app.cell(hide_code=True)
def _(
    INTOGEN_RELEASE,
    PROGRAMS,
    add_axes,
    clear_brush_btn,
    clinical_views,
    color_dd,
    driver_table,
    heatmap_plot,
    intogen_cancers,
    intogen_grid,
    lens_dd,
    metadata_summary,
    mo,
    model_dd,
    patient_card,
    patients_table,
    pca_ids,
    pca_widget,
    program_dd,
    refine_note,
    rppa_view,
    sort_dd,
    tabs,
):
    def _hint(text):
        return mo.md(f"<span style='font-size:.8rem;opacity:.7'>{text}</span>")

    _out = None
    _t = tabs.value
    if _t == "2 · NMF atlas":
        _prog = f" · {program_dd.value} is row <i>Comp {PROGRAMS.index(program_dd.value)}</i>" if program_dd.value in PROGRAMS else ""
        _out = mo.vstack(
            [
                mo.hstack([model_dd, sort_dd, program_dd, clear_brush_btn], justify="start", gap=0.8, align="end"),
                _hint(f"Box-select columns to pick tumors (overrides the cancer table){_prog}"),
                heatmap_plot,
            ]
        )
    elif _t == "3 · Clinical":
        _out = mo.vstack(
            [
                mo.hstack([lens_dd, color_dd, add_axes], justify="start", gap=0.8, align="end"),
                _hint(
                    f"{model_dd.value} PCA · lens fields are the axes; colors come from epifolio's cancer-type and strip palettes · "
                    f"selected tumors only · brush an axis to refine · {refine_note}"
                ),
                pca_widget if len(pca_ids) >= 2 else _hint("Select at least two tumors to compare."),
                mo.hstack(
                    [
                        mo.stat(metadata_summary["sample_count"], label="Tumors", bordered=True),
                        mo.stat(metadata_summary["unique_patient_count"], label="Patients", bordered=True),
                        mo.stat(metadata_summary["cancer_type_count"], label="Cancer types", bordered=True),
                    ],
                    widths=[1, 1, 1],
                ),
                mo.ui.tabs({"Patients": mo.vstack([patients_table, *([patient_card] if patient_card is not None else [])]), **clinical_views}),
            ]
        )
    elif _t == "4 · Drivers":
        if not intogen_cancers:
            _out = _hint("Pick tumors first (tabs 1–3).")
        else:
            _out = mo.vstack(
                [
                    _hint(f"{INTOGEN_RELEASE} drivers for {', '.join(intogen_cancers)} · % mutated: share of tumors in IntOGen's TCGA whole-exome cohort with a somatic mutation in the gene · tick genes to open them in Locus"),
                    *([rppa_view] if rppa_view is not None else []),
                    mo.ui.tabs({"Drivers": driver_table, "By cancer": mo.ui.table(intogen_grid, selection=None, page_size=15)})
                    if intogen_grid is not None
                    else driver_table,
                ]
            )
    _out


@app.cell(hide_code=True)
def _(
    class_chips,
    clear_pick_btn,
    driver_table,
    element_counts,
    element_filter,
    element_rows,
    element_tab,
    family_filter,
    focus_row,
    get_zpick,
    go,
    locus,
    mark_breaks,
    mark_focus,
    metadata_summary,
    mo,
    model_dd,
    motif_note,
    motif_rows,
    motif_view,
    pl,
    program_dd,
    refine_note,
    sel_note,
    selected_svs,
    selected_variants,
    selection_status,
    selection_source,
    small_ready,
    summary_note,
    summary_split,
    summary_view,
    sv_ready,
    tabs,
    variant_area,
    variant_panel,
    overlapping_count,
    wgs_mode,
):
    def _hint(text):
        return mo.md(f"<span style='font-size:.8rem;opacity:.7'>{text}</span>")

    _out = None
    _t = tabs.value
    if _t == "6 · Elements":
        # Only cCREs with reads in both the focus tumor and its matched normal are on the scatter, so a pick keeps only those.
        _extra, _highlights = [], []
        if selection_status:
            _extra.append(mo.plain_text(selection_status))
        if element_counts is not None:
            _stats = []
            if small_ready:
                _stats.append(f"**{selected_variants.height}** small alleles · **{selected_variants['focus'].sum()}** in focus")
            if sv_ready:
                _stats.append(f"**{selected_svs.height}** focus junction calls · **{selected_svs['breakpoints'].sum()}** ends in interval")
            _stats.append(f"**{overlapping_count}** overlapping cCRE{'s' if overlapping_count != 1 else ''}")
            _extra.append(mo.hstack([variant_area, mo.md(" · ".join(_stats))], justify="start", align="center", wrap=True))
            if variant_area.value == "Scatter pick" and not get_zpick():
                _extra.append(_hint("Lasso points on the accessibility scatterplot to select cCREs."))
            _note = "Counts use loaded calls only. Missing counts indicate unavailable data."
            if small_ready:
                _note += " Shared alleles count once."
            if sv_ready:
                _note += " Focus junctions count separately per file, including repeats across workflows. Indexed reads can miss distant breakpoints."
            _extra.append(_hint(_note))
            def _bars(rows, field, title):
                _counts = rows.group_by(field).len().sort("len")
                _fig = go.Figure(go.Bar(y=_counts[field].to_list(), x=_counts["len"].to_list(), orientation="h",
                                        text=_counts["len"].to_list(), marker_color="#0f766e"))
                _fig.update_layout(title=dict(text=title, font=dict(size=13)), height=250, template="plotly_white",
                                   margin=dict(l=10,r=15,b=20,t=36), yaxis=dict(automargin=True), xaxis=dict(rangemode="tozero"))
                return _fig
            _figures = []
            if small_ready and selected_variants.height:
                _figures.extend([_bars(selected_variants, "effect", "Small alleles by consequence"),
                                 _bars(selected_variants, "context", "Small alleles by cCRE class")])
            if sv_ready and selected_svs.height:
                _figures.append(_bars(selected_svs, "svtype", "Focus junctions by type"))
            if _figures:
                _extra.append(mo.accordion({"Variant summary": mo.hstack(_figures, widths="equal")}))
            if summary_view is not None:
                _legend = [label for enabled, label in [(small_ready, "Black · focus allele"), (sv_ready, "Red · breakpoint"),
                                                         (small_ready and sv_ready, "Purple · both")] if enabled]
                _highlights.append(mo.hstack([*([mark_focus] if small_ready else []), *([mark_breaks] if sv_ready else []),
                                               _hint(" &nbsp; ".join(_legend))],
                                              align="center", justify="start", wrap=True))
        if element_tab.value == "Elements":
            _table = mo.ui.table(
                element_rows, selection=None, page_size=12, show_column_summaries=False, max_height=520,
                show_download=not wgs_mode or element_counts is None,
                format_mapping={"ENCODE SCREEN": lambda v: mo.Html(
                    f"<a href='https://screen.wenglab.org/GRCh38/ccre/{v}' target='_blank' rel='noopener' "
                    "style='color:#2563eb;text-decoration:underline'>Inspect on SCREEN ↗</a>"
                ) if v else "—"},
            )
            _right = mo.vstack([*([element_filter] if element_counts is not None else []),
                                *([_hint("Showing the scatter pick.")] if get_zpick() else []), _table])
        elif element_tab.value == "Motif instances":
            _right = (mo.ui.table(motif_view.select("model", "family", pl.exclude("model", "family", "source")),
                                  selection=None, page_size=12, show_column_summaries=False, max_height=520)
                      if motif_view is not None else _hint("No motif instances read yet. Select cCREs first."))
        else:
            _right = variant_panel
        _out = mo.vstack(
            [
                mo.hstack(
                    [class_chips, family_filter, summary_split, clear_pick_btn],
                    justify="start",
                    gap=0.8,
                    align="end",
                    wrap=True,
                ),
                _hint(
                    "ENCODE cCREs v4 (Moore et al., <i>Nature</i> 2026) in the loaded driver locus · "
                    f"{sel_note} · ENCODE ChromBPNet motif instances read for {motif_note or 'no cCREs yet'} (unvalidated calls left out)"
                ),
                *([] if locus is not None else [_hint("Open a driver locus first.")]),
                *_extra,
                *_highlights,
                *([summary_view, _hint(summary_note)] if summary_view is not None else []),
                element_tab,
                _right,
            ]
        )
    elif _t == "7 · Trail":
        _genes = driver_table.value["gene"].unique().to_list() if driver_table.value is not None and len(driver_table.value) else []
        _c, _s, _e = locus or ("—", 0, 0)
        _out = mo.vstack(
            [
                mo.md(
                    "\n".join(
                        [
                            f"1. **Tumors** · {model_dd.value} NMF · {selection_source}" + (f" · {program_dd.value}" if program_dd.value != "—" else ""),
                            f"2. **Clinical** · {refine_note} · {metadata_summary['sample_count']} tumors · {metadata_summary['cancer_types_label']}",
                            f"3. **Drivers** · {', '.join(_genes) or '—'}",
                            f"4. **Locus** · {_c}:{_s:,}–{_e:,} · focus {focus_row['label'] if focus_row else '—'}",
                            f"5. **Elements** · {sel_note}" + (f" · {', '.join(class_chips.value)}" if class_chips.value else ""),
                            f"6. **Motifs** · {motif_rows.height if motif_rows is not None else 0} instances"
                            + (f" · {', '.join(family_filter.value)}" if family_filter.value else ""),
                        ]
                    )
                ),
                mo.ui.text_area(placeholder="Your note", full_width=True, rows=4),
            ]
        )
    _out


if __name__ == "__main__":
    app.run()
