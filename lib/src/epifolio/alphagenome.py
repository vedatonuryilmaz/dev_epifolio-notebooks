"""AlphaGenome 2 requests and GenomeSpy layers for the Atlas notebook.

Atlas checks the public hg38 allele before prediction. Only conditions() and
predict() make remote requests. Results hold no client or credentials.
Genomic intervals and Arrow rows use half-open BED coordinates.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from importlib.metadata import version

import grpc
import numpy as np
import pandas as pd
import polars as pl
from alphagenome.data import genome
from alphagenome.models.v2 import dna_client, model_condition

from epifolio.cnv import CHROM_SIZES

# Expose the paired outputs supported with reference conditions.
OUTPUTS = tuple(
    kind.name
    for kind in dna_client.OutputType
    if kind.name not in {"CELL_EMBEDDINGS", "SC_GENE_EXPRESSION_DENOISED"}
)
LENGTHS = {f"{length:,} bp": length for length in dna_client.SUPPORTED_SEQUENCE_LENGTHS.values()}
_MODEL = dna_client.ModelVersion.ALL_FOLDS


@dataclass(frozen=True)
class Result:
    prediction: dna_client.VariantOutput
    variant: genome.Variant
    interval: genome.Interval
    condition: str
    outputs: tuple[str, ...]
    warnings: tuple[str, ...]
    version: str


class PredictionError(RuntimeError):
    """Safe to show in notebook output."""


def _request(action, operation):
    # gRPC and SDK errors can contain requests or credentials. Do not forward
    # exception text, tracebacks or metadata to the notebook.
    try:
        return operation()
    except grpc.FutureTimeoutError:
        message = "The connection timed out. Check network access."
    except grpc.RpcError as exc:
        status = exc.code() if isinstance(exc, grpc.Call) else None
        message = {
            grpc.StatusCode.UNAUTHENTICATED: "Check the API key.",
            grpc.StatusCode.PERMISSION_DENIED: "Check API key access.",
            grpc.StatusCode.RESOURCE_EXHAUSTED: "Quota reached. Try again later.",
            grpc.StatusCode.INVALID_ARGUMENT: "Check the allele, condition and selected outputs.",
            grpc.StatusCode.UNAVAILABLE: "The service is unavailable. Try again later.",
            grpc.StatusCode.DEADLINE_EXCEEDED: "The request timed out.",
        }.get(status, "The service could not complete the request.")
    except Exception:
        message = "Check the connection, API key and SDK version."
    raise PredictionError(f"AlphaGenome 2 {action} failed. {message}")


def _client(api_key: str):
    if not api_key or not api_key.strip():
        raise ValueError("Enter an AlphaGenome API key.")
    if not re.fullmatch(r"[!-~]+", api_key.strip()):
        raise ValueError("Check the key for spaces or invalid characters.")
    return _request(
        "connection",
        lambda: dna_client.create(api_key.strip(), model_version=_MODEL, timeout=35),
    )


def conditions(api_key: str) -> pd.DataFrame:
    """Retrieve human reference conditions and their best per-modality support."""
    client = _client(api_key)
    data = _request("condition lookup", client.supported_conditions)
    if data.empty or not {"condition", "biosample_name"}.issubset(data.columns):
        raise PredictionError("No named human reference conditions were returned.")
    rename = {"biosample_name": "name", **{name.lower(): name for name in OUTPUTS}}
    return (
        data.rename(columns=rename)
        .reindex(columns=["condition", "name", "biosample_type", *OUTPUTS])
        .fillna("unknown")
        .sort_values(["name", "condition"], ignore_index=True)
    )


def predict(
    api_key: str,
    *,
    chrom: str,
    pos1: int,
    ref: str,
    alt: str,
    outputs,
    condition: str,
    length: int = dna_client.SEQUENCE_LENGTH_1MB,
) -> Result:
    """Predict both alleles in one call."""
    if not condition:
        raise ValueError("Choose a biological condition.")
    try:
        model_condition.from_str(condition)
    except (ValueError, KeyError, TypeError):
        raise ValueError("Use a valid AlphaGenome condition identifier.") from None
    outputs = tuple(dict.fromkeys(outputs))
    if not outputs or not set(outputs).issubset(OUTPUTS):
        raise ValueError("Choose at least one valid prediction output for this condition.")
    if length not in LENGTHS.values():
        raise ValueError("Unsupported prediction interval length.")
    if (
        not re.fullmatch(r"chr(?:[1-9]|1[0-9]|2[0-2]|X|Y)", chrom)
        or pos1 < 1
        or ref == alt
        or not all(re.fullmatch("[ACGT]+", s) for s in (ref, alt))
        or max(len(ref), len(alt)) > length // 2
    ):
        raise ValueError("Expected a normalized hg38 variant within the chosen interval.")
    variant = genome.Variant(chrom, pos1, ref, alt)
    start = variant.start - length // 2
    interval = genome.Interval(chrom, start, start + length)
    client = _client(api_key)
    prediction = _request(
        "prediction",
        lambda: client.predict_variant(
            interval=interval,
            variant=variant,
            requested_outputs=[dna_client.OutputType[name] for name in outputs],
            condition=condition,
        ),
    )
    warnings = []
    paired = []
    for name in outputs:
        if any(
            getattr(allele, name.lower(), None) is None
            for allele in (prediction.reference, prediction.alternate)
        ):
            warnings.append(f"{name} was missing for one or both alleles.")
        else:
            paired.append(name)
    if not paired:
        raise PredictionError("AlphaGenome returned no paired predictions for these outputs.")

    return Result(
        prediction,
        variant,
        interval,
        condition,
        tuple(paired),
        tuple(warnings),
        f"AlphaGenome 2 · {_MODEL.name} · SDK {version('alphagenome')}",
    )


# Paired channels, bounded signals and feature tables.
Channel = tuple[str, int]
Region = tuple[int, int]
_BIN_SCHEMA = {
    "chrom": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
    "ref": pl.Float64,
    "alt": pl.Float64,
    "delta": pl.Float64,
}
_REF, _ALT, _LOSS, _GAIN = "#237884", "#c97117", "#c23b59", "#10776e"
_UNITS = {
    "CHIP_HISTONE": "Fold over control",
    "CHIP_TF": "Fold over control",
    "METHYLATION": "Methylated fraction",
    "SPLICE_SITES": "Probability",
    "SPLICE_SITE_USAGE": "Usage fraction",
    "RNA_SEQ": "Normalized RNA",
    "ATAC": "Insertion signal",
    "SC_ATAC": "Insertion signal",
    "DNASE": "Insertion signal",
    "CAGE": "Normalized reads",
}


def _metadata(track):
    return track.track_metadata if hasattr(track, "gene_metadata") else track.metadata


def channels(output: dna_client.VariantOutput) -> dict[str, Channel]:
    """Map unique display labels to modality + column, preserving native ordering."""
    options = {}
    for modality in dna_client.OutputType:
        track = output.reference.get(modality)
        if (
            track is None
            or output.alternate.get(modality) is None
            or modality.name == "CELL_EMBEDDINGS"
        ):
            continue
        for i, row in enumerate(_metadata(track).to_dict("records")):
            fields = [modality.name]
            for key in (
                "transcription_factor",
                "histone_mark",
                "splice_site_type",
                "name",
                "strand",
                "imputation_mode",
            ):
                value = row.get(key)
                if isinstance(value, str) and value not in ("", ".") and value not in fields:
                    fields.append(value)
            label = " · ".join(fields)
            if label in options:
                label += f" [{i + 1}]"
            options[label] = (modality.name, i)
    return options


def _pair(output, channel, variant):
    kind, col = channel
    a, b = (getattr(side, kind.lower()) for side in (output.reference, output.alternate))
    if a is None or b is None or not _metadata(a).equals(_metadata(b)):
        raise ValueError("Missing or inconsistent REF/ALT channels.")
    if not 0 <= col < len(_metadata(a)):
        raise ValueError("Unknown channel.")
    if a.interval != b.interval or (a.interval and a.interval.chromosome != variant.chromosome):
        raise ValueError("REF and ALT must cover the same locus.")
    if kind in _UNITS or kind == "CONTACT_MAPS":
        if a.interval is None or a.resolution != b.resolution or a.values.shape != b.values.shape:
            raise ValueError("REF and ALT tracks have incompatible genomic bins.")
    return a, b


def _bounds(track, region, trim=0):
    """Return bin indices overlapping the viewport, clipped to measured positions."""
    lo, hi = region or (track.interval.start, track.interval.end)
    start, res = track.interval.start, track.resolution
    left = max(0, (lo - start) // res)
    right = min(len(track.values) - trim, (hi - start + res - 1) // res)
    return left, right if lo < hi else left


def _binned(a, b, col, variant, region):
    # Align a single ALT channel *before* clipping. Ignore trailing synthetic
    # zeros after insertions. Deletions are zero-filled per the SDK convention.
    trim = 0
    if variant.is_indel and a.resolution == 1:
        b = b.filter_tracks(np.arange(b.num_tracks) == col).align_alternate(variant)
        trim = max(0, len(variant.alternate_bases) - len(variant.reference_bases))
        alt = b.values[:, 0]
    else:
        alt = b.values[:, col]
    left, right = _bounds(a, region, trim)
    if left >= right:
        return pl.DataFrame(schema=_BIN_SCHEMA)
    width = (right - left + 2047) // 2048
    first = np.arange(left, right, width)
    last = np.minimum(first + width, right)
    ref = a.values[left:right, col]
    alt = alt[left:right]
    valid = np.isfinite(ref) & np.isfinite(alt)
    count = np.add.reduceat(valid, first - left)

    def means(values):
        sums = np.add.reduceat(np.where(valid, values, 0), first - left, dtype=np.float64)
        return np.divide(sums, count, out=np.full_like(sums, np.nan), where=count > 0)

    ref_mean, alt_mean = means(ref), means(alt)
    return pl.DataFrame(
        {
            "chrom": variant.chromosome,
            "start": a.interval.start + first * a.resolution,
            "end": a.interval.start + last * a.resolution,
            "ref": ref_mean,
            "alt": alt_mean,
            "delta": alt_mean - ref_mean,
        },
        schema=_BIN_SCHEMA,
    ).filter(pl.col("delta").is_finite())


def feature_table(
    output: dna_client.VariantOutput,
    channel: Channel,
    variant: genome.Variant,
    *,
    region: Region | None = None,
) -> pl.DataFrame:
    """All paired genes or union junctions ranked by absolute change, with BED spans."""
    kind, col = channel
    if kind in _UNITS or kind == "CONTACT_MAPS":
        return pl.DataFrame()
    a, b = _pair(output, channel, variant)
    junctions = kind == "SPLICE_JUNCTIONS"

    def values(track):
        if junctions:
            # The SDK supplies reference-coordinate junctions even for indels.
            return {
                (j.start, j.end, j.strand): v
                for j, v in zip(track.junctions, track.values[:, col], strict=True)
                if not region or (j.start < region[1] and j.end > region[0])
            }
        metadata = track.gene_metadata
        strand = track.track_metadata.iloc[col]["strand"]
        return {
            g.gene_id: v
            for g, v in zip(metadata.itertuples(), track.values[:, col], strict=True)
            if (strand not in ("+", "-") or getattr(g, "strand", strand) == strand)
            and (not region or (g.Start < region[1] and g.End > region[0]))
        }

    ref, alt = values(a), values(b)
    keys = ref.keys() | alt.keys() if junctions else ref.keys() & alt.keys()
    if not keys:
        return pl.DataFrame()
    ordered = sorted(keys, key=lambda k: (-abs(alt.get(k, 0) - ref.get(k, 0)), k))
    if junctions:
        labels = [f"{s + 1:,}–{e:,} ({strand})" for s, e, strand in ordered]
        spans = ordered
    else:
        genes = {g.gene_id: g for g in a.gene_metadata.itertuples()}
        names = [getattr(genes[k], "gene_name", None) for k in ordered]
        labels = [
            f"{name} · {k}" if isinstance(name, str) and name else k
            for name, k in zip(names, ordered, strict=True)
        ]
        spans = [(genes[k].Start, genes[k].End, getattr(genes[k], "strand", ".")) for k in ordered]
    starts, ends, strands = zip(*spans, strict=True)
    x, y = (np.array([d.get(k, 0) for k in ordered], dtype=np.float64) for d in (ref, alt))
    return pl.DataFrame(
        {
            "feature": labels,
            "chrom": variant.chromosome,
            "start": starts,
            "end": ends,
            "strand": strands,
            "ref": x,
            "alt": y,
            "delta": y - x,
            "overlaps_variant": (np.array(starts) < variant.end) & (np.array(ends) > variant.start),
        }
    ).filter(pl.col("delta").is_finite())


# GenomeSpy signal rows.
_FEATURES = {"SC_GENE_EXPRESSION": "Gene CPM", "SPLICE_JUNCTIONS": "Junction signal"}
_SIGNAL_SCHEMA = {
    **_BIN_SCHEMA,
    "feature": pl.String,
    "junction": pl.Boolean,
    "direction": pl.String,
}


def _empty_signal() -> pl.DataFrame:
    """Keep the Arrow layout stable across assay changes and empty views."""
    return pl.DataFrame(schema=_SIGNAL_SCHEMA)


def _signal_defaults(slot: int) -> dict:
    p = f"ag{slot}"
    return {
        p + "Ready": False,
        p + "Delta": False,
        p + "Title": "",
        p + "Min": 0.0,
        p + "Max": 1.0,
        p + "Limit": 1.0,
    }


def _signal_payload(slot, output, channel, variant, region, label):
    """Build one channel in half-open reference coordinates, with joint allele scales."""
    kind, col = channel
    comparable = True
    if kind in _FEATURES:
        data = feature_table(output, channel, variant, region=region)
        unit = _FEATURES[kind]
    elif kind in _UNITS:
        ref, alt = _pair(output, channel, variant)
        data = _binned(ref, alt, col, variant, region)
        comparable = not variant.is_indel or ref.resolution == 1
        unit = _UNITS[kind]
        if not comparable:
            # Coarse ALT bins for indels use an allele-relative grid. Never send a difference.
            data = data.with_columns(pl.lit(None, dtype=pl.Float64).alias("delta"))
            unit += " | allele-relative bins"
        elif variant.is_indel:
            unit += " | aligned ALT"
        data = data.with_columns(pl.lit("Bin mean").alias("feature"))
    else:
        raise ValueError("Expected a signal, gene or splice junction channel.")
    if data.is_empty():
        return _empty_signal(), _signal_defaults(slot)
    data = (
        data.with_columns(
            pl.lit(kind == "SPLICE_JUNCTIONS").alias("junction"),
            pl.when(pl.col("delta") < 0)
            .then(pl.lit("Loss"))
            .when(pl.col("delta") > 0)
            .then(pl.lit("Gain"))
            .alias("direction"),
        )
        .select(*_SIGNAL_SCHEMA)
        .cast(_SIGNAL_SCHEMA)
        .sort("start", "end")
    )
    low = min(0.0, data["ref"].min(), data["alt"].min())
    high = max(0.0, data["ref"].max(), data["alt"].max())
    p = f"ag{slot}"
    label = label.replace(" · ", " | ")
    params = {
        p + "Ready": True,
        p + "Delta": comparable,
        p + "Title": f"{slot + 1} | {label} | {unit}",
        p + "Min": low,
        p + "Max": high if high > low else 1.0,
        p + "Limit": data["delta"].abs().max() or 1.0,
    }
    return data, params


def _signal_tracks(slot, X, X2):
    """Declare the strips once. Use the same shared genomic scale as the mutation strip."""
    p = f"ag{slot}"
    dataset = {"name": f"ag_signal_{slot}"}
    guide = {
        "data": {"values": [{}]},
        "mark": {"type": "rule", "color": "#64748b", "opacity": 0.8, "tooltip": None},
        "encoding": {"x": {"type": "locus", "datum": {"expr": "agVariantPos"}, "axis": None}},
    }
    result = []
    for mode, color in (("REF", _REF), ("ALT", _ALT), ("Delta", _GAIN)):
        delta = mode == "Delta"
        field = mode.lower()
        name = "ALT - REF" if delta else mode
        ready = f"{p}Delta" if delta else f"{p}Ready"
        domain = f"[-{p}Limit, {p}Limit]" if delta else f"[{p}Min, {p}Max]"
        y = {
            "type": "quantitative",
            "axis": {"title": None, "tickCount": 2},
            "scale": {"domain": {"expr": domain}, "nice": False},
        }
        encoding = {
            "x": X(),
            "x2": X2(),
            "color": {"value": color},
            "tooltip": [
                {"field": "feature", "title": "Feature"},
                {"field": "start", "title": "Start (BED)"},
                {"field": "end", "title": "End"},
                {"field": field, "title": name, "format": ".5g"},
            ],
        }
        if delta:
            encoding["color"] = {
                "field": "direction",
                "type": "nominal",
                "legend": None,
                "scale": {"domain": ["Loss", "Gain"], "range": [_LOSS, _GAIN]},
            }
        bars = {
            "data": dataset,
            "transform": [{"type": "filter", "expr": f"!datum.junction && datum.{field} != 0"}],
            "mark": {"type": "rect", "minWidth": 0.5},
            "encoding": {**encoding, "y": {**y, "field": field}, "y2": {"datum": 0}},
        }
        arcs = {
            "data": dataset,
            "transform": [{"type": "filter", "expr": f"datum.junction && datum.{field} != 0"}],
            "mark": {
                "type": "link",
                "linkShape": "dome",
                "orient": "vertical",
                "size": 1.5,
                "minPickingSize": 4,
                "clampApex": True,
            },
            "encoding": {**encoding, "y": {**y, "field": field}, "y2": {"datum": 0}},
        }
        result.append(
            {
                "name": f"ag_signal_{slot}_{field}",
                "height": 46,
                "title": {
                    "text": {"expr": f"'{name} | ' + {p}Title"},
                    "anchor": "start",
                    "fontSize": 11,
                    "offset": 3,
                },
                "visible": {"expr": f"{ready} && (agMode == 'All' || agMode == '{mode}')"},
                "layer": [bars, arcs, guide],
            }
        )
    return result


# Native triangular contact maps.
_CONTACT_DEFAULTS = {
    "agContacts": False,
    "agContactDelta": False,
    "agContactLimit": 1.0,
    "agContactDeltaLimit": 1.0,
}


def _guide(x, y):
    """Follow one row or column through the variant on the projected triangle."""
    return {
        "mark": {
            "type": "rule",
            "color": "#334155",
            "strokeDash": [3, 3],
            "clip": True,
            "tooltip": None,
        },
        "encoding": {
            "x": {"field": x, "type": "locus", "axis": None},
            "y": {"field": y, "type": "locus"},
            "x2": {"field": "anchor"},
            "y2": {"field": "anchor"},
        },
    }


def _contact_tracks() -> list[dict]:
    """Share the Atlas locus axis, and use identical diverging scales for REF and ALT."""
    views = []
    for mode in ("REF", "ALT", "Delta"):
        difference = mode == "Delta"
        limit = "agContactDeltaLimit" if difference else "agContactLimit"
        ready = "agContactDelta" if difference else "agContacts"
        label = "ALT - REF" if difference else mode
        raster = {
            "mark": "raster",
            "encoding": {
                "x": {"dimension": "column", "type": "locus", "axis": None},
                "y": {"dimension": "row", "type": "locus"},
                "color": {
                    "field": mode.lower(),
                    "type": "quantitative",
                    "scale": {
                        "domain": {"expr": f"[-{limit}, 0, {limit}]"},
                        "range": ["#c23b59", "#fbfaf7", "#10776e"],
                    },
                    "legend": None,
                },
            },
        }
        views.append(
            {
                "name": f"ag_contacts_{mode.lower()}",
                "visible": {"expr": f"{ready} && (agMode == 'All' || agMode == '{mode}')"},
                "title": {
                    "text": f"AlphaGenome 2 | contacts | {label} | log-fold over expectation",
                    "anchor": "start",
                    "fontSize": 11,
                    "offset": 3,
                },
                "height": {"expr": "agMode == 'All' ? 180 : max(180, width / 2)"},
                "projection": "triangle",
                "data": {"name": "ag_contacts"},
                # A hidden view can still process live data. No delta field exists for indels.
                "transform": [{"type": "filter", "expr": "datum.hasDelta"}] if difference else [],
                "layer": [raster, _guide("left", "anchor"), _guide("anchor", "right")],
            }
        )
    return views


def _cells(matrix: np.ndarray) -> list:
    """GenomeSpy reads JSON null as missing. JSON cannot transport NaN or infinity."""
    flat = matrix.ravel()
    if np.isfinite(flat).all():
        return flat.tolist()
    return np.where(np.isfinite(flat), flat, None).tolist()


def _limit(matrix: np.ndarray) -> float:
    finite = matrix[np.isfinite(matrix)]
    if not finite.size:
        raise ValueError("No finite contact values in the predicted interval.")
    return max(float(np.abs(finite).max()), 1e-10)


def _contact_payload(output, channel, variant, offsets) -> tuple[list[dict], dict]:
    """Build one resident, row-major tile for set_dataset('ag_contacts', ..., format='records')."""
    if channel[0] != "CONTACT_MAPS":
        raise ValueError("Choose a contact map channel.")
    a, b = _pair(output, channel, variant)
    chrom, start = a.interval.chromosome, a.interval.start
    if a.values.ndim != 3 or chrom not in offsets or chrom not in CHROM_SIZES:
        raise ValueError("Expected square contact maps on an hg38 chromosome.")
    step = int(a.resolution)
    # Keep whole native bins only. Padded flanks would spill onto adjacent chromosomes
    # after converting to GenomeSpy's linear coordinates.
    left = max(0, -(start // step))
    right = min(len(a.values), (CHROM_SIZES[chrom] - start) // step)
    if right <= left:
        raise ValueError("No complete contact bins on the selected chromosome.")
    axis = {
        "origin": int(offsets[chrom] + start + left * step),
        "step": step,
        "count": right - left,
    }
    ref, alt = (t.values[left:right, left:right, channel[1]] for t in (a, b))
    params = {
        **_CONTACT_DEFAULTS,
        "agContacts": True,
        "agContactLimit": max(_limit(ref), _limit(alt)),
    }
    fields = {"ref": _cells(ref), "alt": _cells(alt)}
    if not variant.is_indel:
        delta = alt - ref
        params.update(agContactDelta=True, agContactDeltaLimit=_limit(delta))
        fields["delta"] = _cells(delta)
    tile = {
        "dimensions": {"column": axis, "row": axis},
        "fields": fields,
        "left": axis["origin"],
        "right": axis["origin"] + step * axis["count"],
        "anchor": int(offsets[chrom] + variant.start),
        "hasDelta": params["agContactDelta"],
    }
    return [tile], params


# The widget's view tree is fixed. Reuse a small number of rows across all returned channels.
SLOTS = 12
DATASETS = ["ag_contacts", *(f"ag_signal_{i}" for i in range(SLOTS))]
DEFAULTS = {"agMode": "All", "agVariantPos": 0, **_CONTACT_DEFAULTS}
for _slot in range(SLOTS):
    DEFAULTS.update(_signal_defaults(_slot))


def tracks(X, X2):
    return _contact_tracks() + [view for i in range(SLOTS) for view in _signal_tracks(i, X, X2)]


def choices(channels):
    """Start with one representative per assay. All returned channels remain selectable."""
    maps, rows, first = {}, {}, {}
    for label, channel in channels.items():
        if channel[0] == "CONTACT_MAPS":
            maps[label] = channel
        else:
            rows[label] = channel
            first.setdefault(channel[0], label)
    return maps, rows, list(first.values())[:SLOTS]


class Layers:
    """Per-widget state. Update only changed datasets, never repeat an inference."""

    def __init__(self):
        self._result = None
        self._map = None
        self._rows = {}
        self._params = DEFAULTS.copy()
        self._warnings = {}

    def update(self, result, rows, contact, mode, view, offsets, browser, push, set_params):
        if result is None and self._result is None:
            return []
        changed = self._result is not result
        params = self._params
        params["agMode"] = mode
        region = None
        if result is not None:
            iv, variant = result.interval, result.variant
            offset = offsets[iv.chromosome]
            params["agVariantPos"] = offset + variant.start
            lo, hi = max(0, iv.start), iv.end
            if view is not None:
                lo = max(lo, math.floor(view[0] - offset))
                hi = min(hi, math.ceil(view[1] - offset))
            if lo < hi:
                region = lo, hi
        else:
            contact = None
        # A native contact tile covers the entire predicted interval. GenomeSpy clips
        # it on the GPU. Resending it on every pan costs up to ~16 MB per redraw.
        if contact != self._map or (changed and contact is not None):
            self._warnings.pop("map", None)
            records, config = [], _CONTACT_DEFAULTS
            if contact is not None:
                try:
                    records, config = _contact_payload(result.prediction, contact, variant, offsets)
                except ValueError as exc:
                    self._warnings["map"] = str(exc)
            browser.set_dataset("ag_contacts", records, format="records")
            params.update(config)
            self._map = contact
        active = dict(enumerate(rows)) if region else {}
        for i in sorted(self._rows.keys() | active.keys()):
            if i not in active:
                self._warnings.pop(i, None)
                push(f"ag_signal_{i}", _empty_signal())
                params.update(_signal_defaults(i))
                del self._rows[i]
                continue
            label, channel = active[i]
            key = (channel, region)
            if not changed and self._rows.get(i) == key:
                continue
            self._warnings.pop(i, None)
            try:
                frame, config = _signal_payload(
                    i, result.prediction, channel, variant, region, label
                )
                if frame.is_empty():
                    self._warnings[i] = f"{label} · no features in view."
            except ValueError as exc:
                frame, config = _empty_signal(), _signal_defaults(i)
                self._warnings[i] = f"{label} · {exc}"
            push(f"ag_signal_{i}", frame)
            params.update(config)
            self._rows[i] = key
        self._result = result
        # Outside the interval, hide the resident matrix without unloading it.
        visible = params if region else {**params, "agContacts": False, "agContactDelta": False}
        set_params(**visible)
        messages = list(self._warnings.values())
        if result is not None:
            if not region:
                messages.append("Outside the prediction window. Choose Show interval to return.")
            if variant.is_indel:
                messages.append(
                    "Indel · contacts and coarse bins are allele-relative. Only aligned differences are shown."
                )
        return messages
