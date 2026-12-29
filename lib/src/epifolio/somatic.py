"""Windowed public TCGA and authenticated GDC WGS calls for the Atlas Locus browser.

The bigBed holds project-level MAF calls, not sequencing coverage. No listed
carrier means no call in this source. Patient membership alone does not imply
the same sample, and a sample match does not establish the same aliquot.
"""

from __future__ import annotations

import math
import re
import ssl
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from uuid import UUID, uuid4
from collections.abc import Mapping
from functools import lru_cache
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import polars as pl
import pyBigWig

from epifolio.tcga import patient_id_from_sample_id

COHORTS = frozenset(
    "ACC BLCA BRCA CESC CHOL COAD ESCA GBM HNSC KIRC KIRP LGG LIHC LUAD LUSC MESO "
    "PCPG PRAD SKCM STAD TGCT THCA UCEC".split()
)
_FASTA = "https://data.genomespy.app/genomes/hg38/hg38.fa"
_UCSC = "https://hgdownload.soe.ucsc.edu/gbdb/hg38/gdcCancer"
MAX_SPAN = 2_000_000
_TILE = 256_000
_SAMPLE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-\d\d[A-Z](?:-|$)")
_SCHEMA = {
    "cohort": pl.String,
    "chrom": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
    "variant_id": pl.String,
    "ref": pl.String,
    "alt": pl.String,
    "kind": pl.String,
    "gene": pl.String,
    "consequence": pl.String,
    "rsid": pl.String,
    "source_count": pl.Int64,
    "carriers": pl.Int64,
    "corces": pl.Int64,
    "selected": pl.Int64,
    "focus": pl.Boolean,
    "sample_match": pl.Boolean,
    "source": pl.String,
    "open_count": pl.Int64,
    "wgs_count": pl.Int64,
    "shared_count": pl.Int64,
    "callers": pl.String,
    "filters": pl.String,
}
_COLUMNS = {
    "sampleCount",
    "Hugo_Symbol",
    "Variant_Classification",
    "Variant_Type",
    "Reference_Allele",
    "Tumor_Seq_Allele1",
    "Tumor_Seq_Allele2",
    "dbSNP_RS",
    "Tumor_Sample_Barcode",
}


def empty_window() -> pl.DataFrame:
    """Return an empty table with the same Arrow-compatible types as a populated view."""
    return pl.DataFrame(schema=_SCHEMA)


def _fields(sql: bytes | str | None) -> list[str]:
    if isinstance(sql, bytes):
        sql = sql.decode("utf-8")
    names = re.findall(r"^\s*\S+\s+(\w+)\s*;", sql or "", flags=re.MULTILINE)
    if (
        names[:3] != ["chrom", "chromStart", "chromEnd"]
        or len(names) != len(set(names))
        or not _COLUMNS.issubset(names[3:])
    ):
        raise ValueError("UCSC somatic bigBed schema changed. Cannot identify alleles safely.")
    return names[3:]


@lru_cache(maxsize=24)
def _endpoint(cohort: str, minute: int) -> str:
    """Check actual range support before entering libBigWig's long connection timeout."""
    context = ssl.create_default_context()
    # Some system trust stores lack the European mirror's issuer.
    try:
        import certifi
    except ImportError:
        pass
    else:
        context.load_verify_locations(cafile=certifi.where())
    for host in (_UCSC, _UCSC.replace("hgdownload.", "hgdownload-euro.")):
        url = f"{host}/{cohort}.bb"
        try:
            req = Request(url, headers={"Range": "bytes=0-3", "Accept-Encoding": "identity"})
            with urlopen(req, timeout=4, context=context) as response:
                if response.status == 206 and response.read(4) == bytes.fromhex("ebf28987"):
                    return url
        except OSError:
            continue
    raise OSError("Neither UCSC download server returned the expected bigBed header.")


@lru_cache(maxsize=12)
def _region(cohort: str, chrom: str, left: int, right: int):
    """Cache only public annotations and sample keys. Never cache user selections."""
    if not pyBigWig.remote:
        raise RuntimeError("This pyBigWig build lacks remote URL support.")
    with pyBigWig.open(_endpoint(cohort, int(time.monotonic() // 60))) as bb:
        if not bb.isBigBed():
            raise ValueError("Expected UCSC somatic bigBed.")
        fields = _fields(bb.SQL())
        size = bb.chroms().get(chrom)
        if not size or left >= size:
            raise ValueError("Chromosome or interval unavailable in UCSC somatic track.")
        entries = bb.entries(chrom, left, min(size, right)) or []

    rows, excluded = [], []
    for a, b, rest in entries:
        values = rest.split("\t")
        if len(values) != len(fields):
            excluded.append((a, b))
            continue
        data = dict(zip(fields, values, strict=True))
        barcodes = [s.strip() for s in data["Tumor_Sample_Barcode"].split(",")]
        ref, alt = data["Reference_Allele"], data["Tumor_Seq_Allele2"]
        if (
            data["sampleCount"] != str(len(barcodes))
            or not all(_SAMPLE.match(s) for s in barcodes)
            or data["Tumor_Seq_Allele1"] != ref
            or not ref
            or not alt
            or ref == alt
        ):
            excluded.append((a, b))
            continue
        samples = frozenset(s[:16] for s in barcodes)
        call = dict(
            cohort=cohort,
            chrom=chrom,
            start=a,
            end=b,
            variant_id=f"{cohort}:{chrom}:{a + 1}:{ref}>{alt}",
            ref=ref,
            alt=alt,
            kind=data["Variant_Type"],
            gene=data["Hugo_Symbol"],
            consequence=data["Variant_Classification"],
            rsid=data["dbSNP_RS"],
            source_count=len(barcodes),
        )
        rows.append((call, samples))
    return rows, excluded


def participant(value: str) -> str:
    # The Atlas patient_id includes a cohort prefix, unlike sample16.
    patient = patient_id_from_sample_id(value)
    if not patient or not re.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", patient):
        raise ValueError("Expected TCGA participant barcode.")
    return patient


def public_region(cohort, chrom, start, end):
    if cohort not in COHORTS or not 0 <= start < end or end - start > MAX_SPAN:
        raise ValueError("Unsupported TCGA cohort or window.")
    return _region(cohort, chrom, start // _TILE * _TILE, ((end - 1) // _TILE + 1) * _TILE)


def read_window(
    cohort: str,
    chrom: str,
    start: int,
    end: int,
    corces: set[str],
    selected: set[str],
    focus: str,
    sample16: str,
    *,
    issues: list[str] | None = None,
    public: bool = True,
    wgs=(),
    public_cache=None,
) -> pl.DataFrame:
    """Query an hg38 BED window, intersect patient IDs and drop carrier identities.

    corces, selected and focus accept TCGA IDs with or without cohort prefixes.
    sample16 identifies the sample including the vial. No identifier, exposure
    or clinical field from a mutation record is returned to the widget.
    Pass issues to report omitted malformed records. Otherwise fail closed.
    An optional session dictionary retains only the last successful public window.
    """
    if public and cohort not in COHORTS:
        raise ValueError("No UCSC somatic track for this cohort.")
    if not 0 <= start < end or end - start > MAX_SPAN:
        raise ValueError("Select a nonempty single-chromosome interval up to 2 Mb.")
    corces, selected = set(map(participant, corces)), set(map(participant, selected))
    focus = participant(focus) if focus else ""
    calls, excluded = [], []
    if public:
        try:
            key = (cohort, chrom, start, end)
            if public_cache is not None and key in public_cache:
                calls, excluded = public_cache[key]
            else:
                calls, excluded = public_region(*key)
                if public_cache is not None:
                    public_cache.clear()
                    public_cache[key] = calls, excluded
        except (OSError, RuntimeError, ValueError):
            if issues is None or not wgs:
                raise
            issues.append("UCSC unavailable · showing WGS only.")
    skipped = sum(a < end and b > start for a, b in excluded)
    if skipped:
        warning = f"Excluded {skipped} malformed UCSC record(s) in view. Counts may be incomplete."
        if issues is None:
            raise ValueError(warning)
        issues.append(warning)
    regional = (record for record in wgs if record["chrom"] == chrom)
    return _aggregate(calls, regional, cohort, start, end, corces, selected, focus, sample16)


def window(view, offsets):
    """Convert the settled GenomeSpy domain to a single, bounded half-open interval."""
    start, end = math.floor(view[0]), math.ceil(view[1])
    if start < 0 or not 0 < end - start <= MAX_SPAN:
        return None
    if any(start < offset < end for offset in offsets.values()):
        return None
    chrom = next(c for c in reversed(offsets) if start >= offsets[c])
    return chrom, start - offsets[chrom], end - offsets[chrom]


_TYPES = {
    "SNP": "SNV",
    "SNV": "SNV",
    "DNP": "MNV",
    "TNP": "MNV",
    "ONP": "MNV",
    "MNP": "MNV",
    "MNV": "MNV",
    "INS": "Insertion",
    "DEL": "Deletion",
    "DELINS": "Delins",
}
# Priority is for one marker color only. Preserve all transcript terms for inspection.
_EFFECTS = {
    "Stop/frameshift": {
        "nonsense_mutation",
        "stop_gained",
        "frameshift_variant",
        "frame_shift_ins",
        "frame_shift_del",
    },
    "Splice site": {"splice_site", "splice_donor_variant", "splice_acceptor_variant"},
    "Missense": {"missense_mutation", "missense_variant"},
    "In-frame": {"in_frame_ins", "in_frame_del", "inframe_insertion", "inframe_deletion"},
    "UTR": {"3'utr", "5'utr", "3_prime_utr_variant", "5_prime_utr_variant"},
    "Synonymous": {"silent", "synonymous_variant"},
    "Intronic": {"intron", "intron_variant"},
    "Intergenic": {"igr", "intergenic_variant"},
}


def _effect(terms):
    values = set(re.split(r"[,;&|]\s*", (terms or "").lower())) - {"", ".", "-", "unknown"}
    if not values:
        return "Unknown"
    return next((label for label, group in _EFFECTS.items() if group & values), "Other")


def visible(calls: pl.DataFrame, scope: str) -> pl.DataFrame:
    """Color by the closest patient match. Draw focus calls last in dense regions."""
    if scope == "Off":
        calls, scope = calls.clear(), "TCGA"
    field = {"TCGA": "carriers", "Corces": "corces", "Selected": "selected", "Focus": "focus"}[
        scope
    ]
    return (
        calls.filter(pl.col(field).cast(pl.Boolean))
        .sort("focus", "selected", "corces", "carriers")
        .with_columns(
            pl.col("kind").replace_strict(_TYPES, default="Other").alias("variant_type"),
            pl.col("consequence")
            .map_elements(_effect, return_dtype=pl.String, skip_nulls=False)
            .alias("effect"),
            pl.when(pl.col("carriers") == 1)
            .then(pl.lit("1"))
            .when(pl.col("carriers") < 5)
            .then(pl.lit("2-4"))
            .when(pl.col("carriers") < 10)
            .then(pl.lit("5-9"))
            .otherwise(pl.lit("10+"))
            .alias("recurrence"),
            # Stack different alleles at the same coordinate without shifting their genome positions.
            (
                (pl.col("variant_id").rank("ordinal").over("chrom", "start") - 0.5)
                / pl.len().over("chrom", "start")
            ).alias("lane"),
            pl.when("focus")
            .then(pl.lit("Focus"))
            .when(pl.col("selected") > 0)
            .then(pl.lit("Selected"))
            .when(pl.col("corces") > 0)
            .then(pl.lit("Corces"))
            .otherwise(pl.lit("TCGA"))
            .alias("match"),
        )
    )


def interval_element(region):
    """Treat the brush as one interval, including bases outside annotated elements."""
    chrom, start, end = region
    return pl.DataFrame({"chrom": [chrom], "start": [start], "end": [end], "_key": ["interval"]})


def _overlap(left, right):
    return left.join_where(
        right.rename({"start": "_lo", "end": "_hi"}),
        pl.col("start") < pl.col("_hi"),
        pl.col("end") > pl.col("_lo"),
    )


def element_overlaps(calls, elements):
    """One row per allele/element. Both MAF insertion flanks must be inside."""
    spans = calls.select("variant_id", "chrom", "start", "end", "kind")
    return (
        _overlap(spans, elements)
        .filter(
            (pl.col("chrom") == pl.col("chrom_right"))
            & (
                (pl.col("kind") != "INS")
                | ((pl.col("start") >= pl.col("_lo")) & (pl.col("end") <= pl.col("_hi")))
            )
        )
        .drop("chrom_right")
    )


def junction_overlaps(junctions, elements):
    """Count each endpoint once. A link between breakends alone implies no affected span."""
    regions = elements.select("_key", "chrom", "start", "end")
    parts = []
    for n in (1, 2):
        bp, lo, hi = (pl.col(f"{k}{n}") for k in ("bp", "lo", "hi"))
        # Search the reported position and its confidence bounds together.
        ends = junctions.select(
            "variant_id",
            chrom=pl.col(f"chrom{n}"),
            pos=bp,
            lo=lo,
            hi=hi,
            start=pl.min_horizontal(bp, lo),
            end=pl.max_horizontal(bp + 1, hi),
        )
        parts.append(
            _overlap(ends, regions).select(
                "variant_id",
                "_key",
                "chrom",
                "chrom_right",
                endpoint=((pl.col("pos") >= pl.col("_lo")) & (pl.col("pos") < pl.col("_hi"))).cast(
                    pl.Int64
                ),
                uncertain=(pl.col("hi") > pl.col("lo"))
                & (pl.col("hi") > pl.col("_lo"))
                & (pl.col("lo") < pl.col("_hi")),
                span=pl.lit(False),
                encompassed=pl.lit(False),
            )
        )
    spans = junctions.filter(
        (pl.col("geometry") == "link")
        & (pl.col("chrom1") == pl.col("chrom2"))
        & pl.col("svtype").is_in(["DEL", "DUP", "INV"])
    ).select("variant_id", chrom="chrom1", start="bp1", end="bp2")
    parts.append(
        _overlap(spans, regions).select(
            "variant_id",
            "_key",
            "chrom",
            "chrom_right",
            endpoint=pl.lit(0, dtype=pl.Int64),
            uncertain=pl.lit(False),
            span=pl.lit(True),
            encompassed=(pl.col("start") <= pl.col("_lo")) & (pl.col("end") >= pl.col("_hi")),
        )
    )
    return (
        pl.concat(parts)
        .filter(
            (pl.col("chrom") == pl.col("chrom_right"))
            & ((pl.col("endpoint") > 0) | pl.col("span") | pl.col("uncertain"))
        )
        .group_by("variant_id", "_key")
        .agg(
            pl.col("endpoint").sum().alias("breakpoints"),
            pl.col("span", "encompassed", "uncertain").any(),
        )
    )


def selection_overlaps(calls, hits, junctions, elements, interval):
    """Intersect the brush independently of the selected cCREs, including empty intergenic brushes."""
    brush = interval_element(interval)
    variants = calls.join(
        element_overlaps(calls, brush).select("variant_id"), on="variant_id", how="semi"
    )
    region_hits = junction_overlaps(junctions, brush).drop("_key")
    svs = junctions.join(region_hits, on="variant_id", how="inner")
    small_hits = (
        hits.select("_key", "variant_id")
        .unique()
        .join(elements.select("_key"), on="_key", how="semi")
        .join(
            variants.select("variant_id", "open_count", "wgs_count", "focus", "effect"),
            on="variant_id",
        )
    )
    sv_hits = junction_overlaps(svs, elements)
    return variants, svs, small_hits, sv_hits


def element_counts(elements, small_hits, sv_hits, *, public, wgs, structural):
    """Keep a missing source null. Count a shared allele once in the total."""
    counts = small_hits.group_by("_key").agg(
        pl.len().alias("Variants"),
        pl.col("focus").sum().alias("Focus variants"),
        (pl.col("open_count") > 0).sum().alias("Open"),
        (pl.col("wgs_count") > 0).sum().alias("WGS"),
        pl.col("effect").unique().sort().str.join(", ").alias("Consequences"),
    )
    structural_counts = sv_hits.group_by("_key").agg(
        pl.col("breakpoints").sum().alias("SV breakpoints"),
        pl.col("span").sum().alias("SV spans"),
        pl.col("uncertain").sum().alias("SV confidence intervals"),
    )
    ready = {
        "Variants": public or wgs,
        "Focus variants": public or wgs,
        "Open": public,
        "WGS": wgs,
        "SV breakpoints": structural,
        "SV spans": structural,
        "SV confidence intervals": structural,
    }
    return (
        elements.select("_key")
        .join(counts, on="_key", how="left")
        .join(structural_counts, on="_key", how="left")
        .with_columns(
            [
                pl.col(k).fill_null(0) if ok else pl.lit(None, dtype=pl.Int64).alias(k)
                for k, ok in ready.items()
            ]
        )
    )


def decorate(calls, ccres, links, region, *, overlaps=None):
    """Attach resident focus cCREs and their rE2G targets to the display only."""
    chrom, lo, hi = region or ("", 0, 0)
    # An insertion is between the two MAF flanking bases. Require the junction
    # to lie inside an element, so neither adjacent flank alone counts.
    spans = calls.select("variant_id", "chrom", "start", "end", "kind").filter(
        pl.col("chrom") == chrom
    )
    fallback = (
        pl.when((pl.col("chrom") == chrom) & (pl.col("start") >= lo) & (pl.col("end") <= hi))
        .then(pl.lit("Outside"))
        .otherwise(pl.lit("Unknown"))
    )
    elements = ccres.filter(pl.col("chrom") == chrom)
    if spans.is_empty() or elements.is_empty():
        return calls.with_columns(
            fallback.alias("context"), pl.lit("—").alias("elements"), pl.lit("—").alias("targets")
        )

    hits = element_overlaps(spans, elements) if overlaps is None else overlaps
    hits = hits.with_columns(
        pl.col("class").fill_null("Unknown"),
        pl.coalesce("cCRE", "rDHS", pl.lit("—")).alias("_id"),
    )
    if links is not None and hits.height:
        local = links.filter(
            (pl.col("chrom") == chrom)
            & (pl.col("start") < hits["_hi"].max())
            & (pl.col("end") > hits["_lo"].min())
        ).select("start", "end", "gene")
        found = _overlap(hits.select("_id", start="_lo", end="_hi").unique(), local)
        targets = found.group_by("_id").agg(
            pl.col("gene").drop_nulls().unique().sort().str.join(", ").alias("targets")
        )
        hits = hits.join(targets, on="_id", how="left")
    else:
        hits = hits.with_columns(pl.lit("Unavailable").alias("targets"))
    notes = (
        hits.sort("_lo", "_hi")
        .group_by("variant_id")
        .agg(
            pl.when(pl.col("class").n_unique() > 1)
            .then(pl.lit("Multiple"))
            .otherwise(pl.col("class").first())
            .alias("context"),
            pl.format(
                "{} ({}) · ATAC z {} · CN {}",
                "_id",
                "class",
                pl.col("tumor_z").round(2).cast(pl.String).fill_null("—"),
                pl.col("copy_number").fill_null("—"),
            )
            .str.join("; ")
            .alias("elements"),
            pl.col("targets").drop_nulls().unique().sort().str.join("; "),
        )
    )
    return calls.join(notes, on="variant_id", how="left", maintain_order="left").with_columns(
        pl.col("context").fill_null(fallback),
        pl.col("elements", "targets").replace("", "—").fill_null("—"),
    )


@lru_cache(maxsize=1)
def _index() -> dict[str, tuple[int, ...]]:
    with urlopen(f"{_FASTA}.fai", timeout=15) as response:
        data = response.read(1_000_001)
    if len(data) > 1_000_000:
        raise OSError("Unexpected hg38 FASTA index size.")
    return {
        chrom: tuple(map(int, fields))
        for chrom, *fields in (line.split("\t") for line in data.decode("ascii").splitlines())
    }


@lru_cache(maxsize=128)
def hg38(chrom: str, start: int, end: int) -> str:
    """Read a short BED interval, rejecting ignored, stale or partial range responses."""
    index = _index()
    if chrom not in index:
        raise ValueError("Unknown hg38 chromosome.")
    size, offset, bases, width = index[chrom]
    if not 0 <= start < end <= size or end - start > 100_000:
        raise ValueError("Invalid hg38 reference interval.")

    def byte(pos):
        return offset + (pos // bases) * width + pos % bases

    first, last = byte(start), byte(end - 1)
    req = Request(_FASTA, headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=15) as response:
        content_range = response.headers.get("Content-Range", "")
        if response.status != 206 or not content_range.startswith(f"bytes {first}-{last}/"):
            raise OSError("hg38 reference server did not honor the requested range.")
        data = response.read(last - first + 2)
    seq = b"".join(data.splitlines()).decode("ascii").upper()
    if len(data) != last - first + 1 or len(seq) != end - start:
        raise OSError("Incomplete hg38 reference sequence.")
    return seq


def normalize_variant(row: Mapping) -> tuple[int, str, str]:
    """Validate a UCSC MAF record and return left-aligned, 1-based VCF alleles.

    UCSC stores MAF start minus one and MAF end. Insertions span the two
    flanking bases. Deletions span exactly the deleted sequence. See
    https://docs.gdc.cancer.gov/Data/File_Formats/MAF_Format/ and
    https://github.com/mskcc/vcf2maf/blob/main/maf2vcf.pl
    """
    chrom, start, end = row["chrom"], int(row["start"]), int(row["end"])
    ref, alt, kind = row["ref"], row["alt"], row["kind"]
    if (
        start < 0
        or end <= start
        or ref == alt
        or not all(re.fullmatch(r"[ACGT]+|-", allele) for allele in (ref, alt))
    ):
        raise ValueError("Expected an unambiguous variant with distinct alleles.")
    if kind == "INS":
        if ref != "-" or end - start != 2:
            raise ValueError("Expected a MAF insertion with two flanking bases.")
        start += 1  # insertion point immediately after the left flank
        ref = ""
    elif kind == "DEL":
        if alt != "-" or end - start != len(ref):
            raise ValueError("Deletion span does not match the deleted allele.")
        alt = ""
    elif (
        kind not in {"SNP", "DNP", "TNP", "ONP", "MNP"}
        or {"SNP": 1, "DNP": 2, "TNP": 3}.get(kind, len(ref)) != len(ref)
        or "-" in (ref, alt)
        or len(ref) != len(alt)
        or end - start != len(ref)
    ):
        raise ValueError("Unsupported somatic allele type or span.")

    left = max(0, start - 256) if not (ref and alt) else start
    seq = hg38(chrom, left, end)
    if ref and seq[start - left :] != ref:
        raise ValueError("UCSC REF does not match hg38. Prediction blocked.")
    # Trim shared suffixes, extending left one base whenever either allele
    # becomes empty. This also rolls pure indels left through tandem repeats.
    while True:
        if not ref or not alt:
            if start == 0:
                anchor = hg38(chrom, len(ref), len(ref) + 1)
                ref, alt = ref + anchor, alt + anchor
                break
            if start == left:
                left = max(0, start - 1024)
                seq = hg38(chrom, left, start)
            start -= 1
            anchor = seq[start - left]
            ref, alt = anchor + ref, anchor + alt
        if ref[-1] != alt[-1]:
            break
        ref, alt = ref[:-1], alt[:-1]
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt, start = ref[1:], alt[1:], start + 1
    if not re.fullmatch("[ACGT]+", ref + alt):
        raise ValueError("Ambiguous hg38 anchor base.")
    return start + 1, ref, alt


SMALL = (
    "GATK4 MuTect2 Annotation",
    "VarScan2 Annotation",
    "SvABA Indel Annotation",
    "GATK4 MuTect2",
    "VarScan2",
    "CaVEMan",
    "Pindel",
    "SvABA Indel",
)
STRUCTURAL = ("Manta", "BRASS", "SvABA")
SV_TYPES = ("DEL", "DUP", "INV", "BND", "INS", "Other")
_BLOCK = 65536
_INFO = [
    "SVTYPE",
    "END",
    "MATEID",
    "EVENT",
    "CIPOS",
    "CIEND",
    "IMPRECISE",
    "INV3",
    "INV5",
    "SVLEN",
    "CSQ",
    "ANN",
    "SYMBOL",
    "Gene",
    "Gene_name",
]


@lru_cache(maxsize=1)
def catalog():
    """Public file metadata only. The catalog lacks tumor vial/aliquot identities."""
    from epifolio import asset_path

    return pl.read_parquet(asset_path("data", "tcga_variant_files.parquet"))


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        # Never let urllib forward the token to a different host.
        return None


class GDC:
    """One local user's authenticated reader. No process-wide cache or disk files."""

    def __init__(self, token):
        token = token.strip()
        if not token or not token.isascii() or not token.isprintable() or len(token) > 65536:
            raise ValueError("Enter a single GDC token.")
        self._token = token
        self._open = build_opener(_NoRedirect).open
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=4)
        self._blocks = lru_cache(maxsize=1024)(self._fetch)
        self._windows = lru_cache(maxsize=48)(self._scan)
        self._key = None
        self._generation = 0
        self.epoch = uuid4().hex
        self.requests = self.received = 0

    def close(self):
        with self._lock:
            self._generation += 1
            self._key = self._token = None
            self._pool.shutdown(wait=False)
            self._blocks.cache_clear()
            self._windows.cache_clear()

    def _fetch(self, uid, start):
        if not self._token:
            raise OSError("Disconnected")
        url = "https://api.gdc.cancer.gov/data/" + str(UUID(uid))
        req = Request(
            url,
            headers={
                "X-Auth-Token": self._token,
                "Accept-Encoding": "identity",
                "Range": f"bytes={start}-{start + _BLOCK - 1}",
            },
        )
        with self._open(req, timeout=15) as response:
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if (
                response.status != 206
                or not match
                or response.headers.get("Content-Encoding", "identity").lower() != "identity"
            ):
                raise OSError("GDC ignored the range request")
            first, last, size = map(int, match.groups())
            if first != start or start >= size or last != min(size, start + _BLOCK) - 1:
                raise OSError("GDC returned a mismatched range")
            data = response.read(last - first + 2)
        if len(data) != last - first + 1 or not self._token:
            raise OSError("Incomplete GDC response")
        with self._lock:
            self.requests += 1
            self.received += len(data)
        return data, size

    def stream(self, uid, size=None):
        # Oxbow opens several cursors and requests 1 MiB per read. Share the
        # bounded block store across cursors, leaving seek/tell to fsspec.
        from fsspec.spec import AbstractBufferedFile

        if not self._token:
            raise OSError("Disconnected")
        if size is None:
            size = self._blocks(uid, 0)[1]
            if size > 16 * 1024**2:
                raise OSError("Tabix index exceeds the in-memory limit")

        class Cursor(AbstractBufferedFile):
            def read(cursor, length=-1):
                if length is None or length < 0:
                    raise OSError("Unbounded reads disabled")
                return super().read(min(length, 16384, _BLOCK - cursor.tell() % _BLOCK))

            def _fetch_range(cursor, start, end):
                if not self._token:
                    raise OSError("Disconnected")
                offset = start % _BLOCK
                data, total = self._blocks(uid, start - offset)
                if total != size:
                    raise OSError("File size differs from catalog")
                return data[offset : offset + end - start]

        return Cursor(None, uid, size=size, cache_type="none")

    def scan(self, file, chrom, start, end):
        if not self._token or not 0 <= start < end or end - start > MAX_SPAN + 2 * _TILE:
            raise ValueError("Invalid WGS window")
        if not re.fullmatch(r"chr(?:[1-9]|1[0-9]|2[0-2]|X|Y|M)", chrom):
            raise ValueError("Unsupported chromosome")
        return self._windows(
            file["file_id"],
            file["index_file_id"],
            file["file_size"],
            file["tcga_participant_id"],
            file["workflow_type"],
            chrom,
            start,
            end,
        )

    def _scan(self, uid, index, size, patient, caller, chrom, start, end):
        import oxbow

        # Surface HTTP access errors before the Rust parser wraps them. These
        # two header blocks are reused by the VCF and index cursors below.
        if self._blocks(uid, 0)[1] != size:
            raise OSError("File size differs from catalog")
        self._blocks(index, 0)
        source = oxbow.from_vcf(
            lambda: self.stream(uid, size),
            index=lambda: self.stream(index),
            compression="bgzf",
            coords="01",
            regions=f"{chrom}:[{start},{end})",
            info_fields=_INFO,
            samples=None,
        )
        names = source.samples
        tumors = [
            n
            for n in names
            if n.upper() in ("TUMOR", "TUMOUR")
            or (
                _SAMPLE.match(n)
                and n[:12] == patient
                and n[13:15] in {"01", "02", "03", "04", "05", "06", "07", "08", "09", "40"}
            )
        ]
        tumor = tumors[0] if len(tumors) == 1 else ""
        sample = tumor[:16] if _SAMPLE.match(tumor) else ""
        if tumor and caller in STRUCTURAL:
            source = source.with_samples([tumor], genotype_fields=["PR", "SR"])
        rows = source.to_polars().to_dicts()
        for r in rows:
            support = (r.pop("samples", None) or {}).get(tumor) or {}
            r.update(
                patient=patient,
                sample=sample,
                file_id=uid,
                caller=caller,
                info=r.get("info") or {},
                support=support,
            )
        return rows

    def current(self, key):
        with self._lock:
            return bool(self._token and key is not None and key == self._key)

    def request(self, key, files, window, publish, thread, retry=False, *, include_loaded=False):
        """Only the latest viewport may update the UI. Filters use the resident records."""
        with self._lock:
            if key == self._key and not retry:
                return
            self._generation += 1
            generation = self._generation
            self._key = key
            if key is None or not self._token:
                return

        expired = threading.Event()

        def read(file):
            if generation != self._generation:
                return None, "Cancelled"
            if expired.is_set():
                return None, "Access denied or token expired"
            try:
                return self.scan(file, *window), ""
            except HTTPError as err:
                if err.code == 401:
                    expired.set()
                return None, "Access denied or token expired" if err.code in (
                    401,
                    403,
                ) else "GDC request failed"
            except ImportError:
                return None, "Oxbow unavailable"
            except Exception:
                # Third-party errors can contain credential-bearing headers or VCF rows.
                return None, "GDC range or VCF/index read failed"

        def worker():
            records, patients, errors, loaded = [], set(), [], set()
            # All viewports share the same concurrency limit, even on rapid pans.
            with self._lock:
                if generation != self._generation or not self._token:
                    return
                jobs = self._pool.map(read, files)
            for file, (rows, error) in zip(files, jobs, strict=True):
                if generation != self._generation:
                    return
                if error:
                    errors.append(error)
                else:
                    patients.add(file["tcga_participant_id"])
                    loaded.add(file["file_id"])
                    records.extend(rows)
            with self._lock:
                if generation == self._generation and self._token:
                    batch = (key, records, len(patients), errors)
                    publish((*batch, loaded) if include_loaded else batch)

        thread(target=worker, daemon=True).start()


def _small_calls(records, cohort):
    """Trim VCF padding to the public MAF geometry. Never look up a reference on pan."""
    for r in records:
        if r["caller"] in STRUCTURAL:
            continue
        for allele in r["alt"] or ():
            start, ref, alt = r["pos"], r["ref"], allele
            if not ref or not alt or ref == alt or not re.fullmatch("[ACGT]+", ref + alt):
                continue
            while ref and alt and ref[0] == alt[0]:
                ref, alt, start = ref[1:], alt[1:], start + 1
            while ref and alt and ref[-1] == alt[-1]:
                ref, alt = ref[:-1], alt[:-1]
            end = start + len(ref)
            if not ref:
                start, end, ref, kind = start - 1, start + 1, "-", "INS"
            elif not alt:
                alt, kind = "-", "DEL"
            elif len(ref) == len(alt):
                kind = {1: "SNP", 2: "DNP", 3: "TNP"}.get(len(ref), "MNP")
            else:
                kind = "DELINS"
            info = r["info"]
            annotations = []
            for field in ("CSQ", "ANN"):
                raw = info.get(field) or []
                for entry in [raw] if isinstance(raw, str) else raw:
                    for item in (entry or "").split(","):
                        parts = item.split("|")
                        if len(parts) > 1 and parts[0] in (alt, allele):
                            annotations.append(parts)
            gene = info.get("SYMBOL") or info.get("Gene_name") or info.get("Gene") or ""
            if isinstance(gene, list):
                gene = gene[0] if gene else ""
            yield (
                dict(
                    cohort=cohort,
                    chrom=r["chrom"],
                    start=start,
                    end=end,
                    ref=ref,
                    alt=alt,
                    kind=kind,
                    gene=", ".join(sorted({p[3] for p in annotations if len(p) > 3 and p[3]}))
                    or gene,
                    consequence=", ".join(sorted({p[1] for p in annotations if p[1]})),
                    rsid=next((i for i in r["id"] or () if re.fullmatch(r"rs\d+", i)), ""),
                    source_count=0,
                    variant_id=f"WGS:{cohort}:{r['chrom']}:{start + 1}:{ref}>{alt}",
                ),
                r,
            )


def _aggregate(calls, wgs, cohort, start, end, corces, selected, focus, sample16):
    # Keep carrier identities private until after the union, even when multiple
    # callers and both sources report the same allele.
    grouped = {}

    def group(call):
        key = (call["chrom"], call["start"], call["end"], call["ref"], call["alt"])
        if key not in grouped:
            # Public rows may belong to the shared UCSC cache. Never modify those.
            grouped[key] = (call.copy(), set(), set(), set(), set())
        else:
            retained = grouped[key][0]
            for field in ("gene", "consequence"):
                terms = (retained.get(field) or "") + ", " + (call.get(field) or "")
                retained[field] = ", ".join(
                    sorted({t.strip() for t in terms.split(",") if t.strip()})
                )
        return grouped[key]

    for call, samples in calls:
        group(call)[1].update(samples)
    for call, record in _small_calls(wgs, cohort):
        _, _, carriers, callers, filters = group(call)
        carriers.add(record["sample"] or record["patient"])
        callers.add(record["caller"].removesuffix(" Annotation"))
        filters.add(_filter(record))

    rows = []
    for call, samples, wgs_samples, callers, filters in grouped.values():
        if call["start"] >= end or call["end"] <= start:
            continue
        opened = {s[:12] for s in samples}
        sequenced = {s[:12] for s in wgs_samples}
        patients = opened | sequenced
        rows.append(
            dict(
                **call,
                carriers=len(patients),
                corces=len(patients & corces),
                selected=len(patients & selected),
                focus=focus in patients,
                sample_match=sample16 in samples or sample16 in wgs_samples,
                source=("Both" if opened else "WGS") if sequenced else "Open TCGA",
                open_count=len(opened),
                wgs_count=len(sequenced),
                shared_count=len(opened & sequenced),
                callers=", ".join(sorted(callers)),
                filters=", ".join(sorted(filters)),
            )
        )
    return pl.DataFrame(rows, schema=_SCHEMA)


def _filter(record):
    flags = record["filter"]
    return "Unfiltered" if flags is None else (", ".join(flags) or "PASS")


_JUNCTION = {
    "variant_id": pl.String,
    "event_id": pl.String,
    "caller": pl.String,
    "svtype": pl.String,
    "geometry": pl.String,
    "chrom1": pl.String,
    "bp1": pl.Int64,
    "strand1": pl.String,
    "chrom2": pl.String,
    "bp2": pl.Int64,
    "strand2": pl.String,
    "lo1": pl.Int64,
    "hi1": pl.Int64,
    "lo2": pl.Int64,
    "hi2": pl.Int64,
    "a": pl.String,
    "b": pl.String,
    "status": pl.String,
    "support": pl.String,
    "filters": pl.String,
    "sample": pl.String,
}


def _bounds(pos, ci):
    if isinstance(ci, list) and len(ci) >= 2 and None not in ci[:2]:
        return max(0, pos + ci[0]), pos + ci[1] + 1
    return pos, pos


def junctions(records, chrom, start, end, focus, sample16=""):
    """One row per adjacency. EVENT may group several MATEID pairs (e.g. an inversion)."""
    from uuid import NAMESPACE_URL, uuid5

    focus = participant(focus) if focus else ""
    calls = [r for r in records if r["caller"] in STRUCTURAL and r["patient"] == focus]
    by_id = {(r["file_id"], i): r for r in calls for i in r["id"] or ()}
    rows = {}
    for r in calls:
        info, uid = r["info"], r["file_id"]
        for n, alt in enumerate(r["alt"] or ()):
            kind = info.get("SVTYPE") or (
                "BND" if "[" in alt or "]" in alt else alt.strip("<>").split(":")[0]
            )
            if kind not in SV_TYPES:
                kind = "Other"
            ids = r["id"] or []
            mates = info.get("MATEID") or []
            if isinstance(mates, str):
                mates = [mates]
            mid = mates[n] if n < len(mates) else None
            mate = by_id.get((uid, mid))
            reciprocal = (mate["info"].get("MATEID") or []) if mate else []
            if isinstance(reciprocal, str):
                reciprocal = [reciprocal]
            paired = bool(set(ids).intersection(reciprocal))
            name = ids[0] if ids else ""
            pair = (
                sorted((name, mid))
                if name and mid
                else [name, r["chrom"], r["pos"], alt, info.get("END")]
            )
            event = str(info.get("EVENT") or "")
            key = "SV:" + uuid5(NAMESPACE_URL, repr((uid, pair))).hex
            if key in rows:
                continue
            c1, p1 = r["chrom"], r["pos"] + 1
            c2, p2 = c1, info.get("END")
            s1, s2 = {"DEL": ("+", "-"), "DUP": ("-", "+")}.get(kind, ("", ""))
            if info.get("INV3") or info.get("INV5"):
                kind = "INV"
                s1 = s2 = "+" if info.get("INV3") else "-"
            ci1, ci2 = info.get("CIPOS"), info.get("CIEND")
            status = "Reported interval"
            bnd = re.search(r"([\[\]])([^:\[\]]+):(\d+)\1", alt)
            if bnd:
                c2, p2 = bnd[2], int(bnd[3])
                s1 = "-" if bnd.start() == 0 else "+"
                s2 = "+" if bnd[1] == "]" else "-"
                status = "Partner from ALT · mate not loaded"
                if paired:
                    c2, p2 = mate["chrom"], mate["pos"] + 1
                    ci2 = mate["info"].get("CIPOS")
                    status = "Reciprocal mates"
            elif kind == "INS" or not p2 or kind == "BND":
                status = "Insertion site" if kind == "INS" else "Unresolved partner"
                c2, p2 = "", 0
            if info.get("IMPRECISE"):
                status += " · imprecise"
            # Positions in labels are VCF 1-based. Plot the interbase junction:
            # after the anchor for +, before it for a left-facing BND.
            x1 = p1 - int(bool(bnd) and s1 == "-")
            x2 = p2 - int(bool(bnd) and s2 == "-")
            if (c1 != chrom and c2 == chrom) or (c1 == c2 and x1 > x2):
                c1, c2, p1, p2, x1, x2, s1, s2, ci1, ci2 = c2, c1, p2, p1, x2, x1, s2, s1, ci2, ci1
            link = c1 == c2 and x2 > x1
            if c1 != chrom or x1 >= end or (x2 if link else x1) < start:
                continue
            lo1, hi1 = _bounds(x1, ci1)
            lo2, hi2 = _bounds(x2, ci2)
            support = r.get("support") or {}
            evidence = " · ".join(
                f"{k} {v[1]}"
                for k, v in support.items()
                if k in ("PR", "SR") and isinstance(v, list) and len(v) > 1 and v[1] is not None
            )
            sample = "Participant only"
            if r["sample"]:
                sample = (
                    "Same sample and vial"
                    if r["sample"] == sample16
                    else "Different sample or vial"
                )
            rows[key] = dict(
                variant_id=key,
                event_id=uuid5(NAMESPACE_URL, uid + event).hex if event else "",
                caller=r["caller"],
                svtype=kind,
                geometry="link" if link else "single",
                chrom1=c1,
                bp1=x1,
                strand1=s1,
                chrom2=c2,
                bp2=x2,
                strand2=s2,
                lo1=lo1,
                hi1=hi1,
                lo2=lo2,
                hi2=hi2,
                a=f"{c1}:{p1:,} {s1}",
                b=f"{c2}:{p2:,} {s2}" if c2 else "—",
                status=status,
                support=evidence or "Unavailable",
                filters=_filter(r),
                sample=sample,
            )
    return pl.DataFrame(list(rows.values()), schema=_JUNCTION).sort("bp1", "bp2")


def empty_junctions():
    return pl.DataFrame(schema=_JUNCTION)


def tile_window(chrom, start, end, size):
    # Fetch one flanking base for VCF indel padding at tile boundaries.
    return (
        chrom,
        max(0, start // _TILE * _TILE - 1),
        min(size, ((end - 1) // _TILE + 1) * _TILE + 1),
    )
