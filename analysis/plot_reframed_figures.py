#!/usr/bin/env python3
"""Render the four main figures for the chain-continuity reframing."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_DIR = Path(__file__).resolve().parent
PDB_ROOT = Path(__file__).resolve().parents[1] / "simulation" / "inputs"
REV_ANALYSIS = Path(__file__).resolve().parents[1] / "revision_analysis"
for _p in (str(HERE), str(PAPER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.legend import Legend
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from scipy.spatial import cKDTree

import run_balanced_analysis as base
import run_paper_analysis as legacy
from publication_style import FONT, OCT4_REGIONS, MED1_REGIONS, CONDITIONS, LAYERS, D90_CONTOUR, DNA_METRIC_COLOR
from publication_style import AXIS_LABEL_SIZE, TICK_LABEL_SIZE, LEGEND_SIZE, PANEL_LABEL_SIZE


PAPER_OUTPUT = PAPER_DIR / "outputs"
TABLES = PAPER_OUTPUT / "tables"
ORIG_MAIN_FIGURES = PAPER_OUTPUT / "cache" / "figure_exports" / "FIG-10-10" / "structures"
OUTPUT = HERE / "outputs"
MAIN_FIGURES = OUTPUT / "main"
REF_311_COLOR = "#6E6E6E"
PRIMARY_DNA_PAIRS = [
    ("M0O100", "M0O100D1", "0% MED1"),
    ("M10O90", "M10O90D1", "10% MED1"),
    ("M20O80", "M20O80D1", "20% MED1"),
    ("M50O0_142mM", "M50O0D1_142mM", "pure MED1 (142 mM)"),
]
PRIMARY_DNA_SYSTEMS = [pair[1] for pair in PRIMARY_DNA_PAIRS]
ALL_DNA_SYSTEMS = [pair[1] for pair in PRIMARY_DNA_PAIRS]
ALL_DNA_LABELS = [
    "OCT4-\nonly",
    "10%\nMED1",
    "20%\nMED1",
    "MED1-\nonly",
]
ALL_DNA_COLORS = [
    base.COLORS["OCT4"],
    base.COLORS["mixed"],
    "#9B6D00",
    base.COLORS["MED1"],
]
DNA_CONFORMATION_SYSTEMS = ["D1", *ALL_DNA_SYSTEMS]
DNA_CONFORMATION_LABELS = ["DNA\nonly", "OCT4-\nonly", "10%\nMED1", "20%\nMED1", "MED1-\nonly"]
DNA_CONFORMATION_COLORS = [base.COLORS["DNA"], *ALL_DNA_COLORS]
FIG2_DNA_LABELS = ["OCT4-\nonly", "10%\nMED1", "20%\nMED1", "MED1-\nonly"]
REV_TASKS_DIR = Path(__file__).resolve().parents[1] / "simulation" / "revision" / "tasks"
SELECTED_142MM_JSON = OUTPUT / "selected_142mM_snapshots.json"
SELECTED_SPLIT_JSON = OUTPUT / "selected_split_snapshots.json"
SPLIT_EXTRA_PROFILES_CSV = OUTPUT / "split_c518_c1171_radial_profiles_group.csv"
SPLIT4_SYSTEMS = [
    "M10O90D1",
    "M10O90D1-S2_c518",
    "M10O90D1-S2",
    "M10O90D1-S2_c1171",
]
SPLIT4_SHORT_LABELS = ["Full", "S2(518)", "S2(807)", "S2(1171)"]
SPLIT4_TICK_LABELS = ["Full", "S2\n(518)", "S2\n(807)", "S2\n(1171)"]
SPLIT4_SNAP_LABELS = ["Full", "S2(518)", "S2(807)", "S2(1171)"]
SPLIT4_COLORS = [
    base.COLORS["mixed"],   # #007C83
    OCT4_REGIONS[1],        # #367FA5
    "#9B6D00",              # ochre
    base.COLORS["MED1"],    # #C05A24
]
SPLIT4_LINESTYLES = ["-", "--", "-.", (0, (1.4, 0.9))]
# DNA conditions use unfilled/forest-green bars, separate from protein colors.
FIG2_CONDITION_COLORS = CONDITIONS
SPLIT_D0 = ["M10O90", "M10O90-S2", "M10O90-S4"]
SPLIT_D1 = ["M10O90D1", "M10O90D1-S2", "M10O90D1-S4"]
SPLIT_LABELS = ["Full", "Split-2", "Split-4"]
LEGEND_FONT = FontProperties(family=FONT, size=LEGEND_SIZE, weight="normal")
D90_CONTOUR_COLOR = D90_CONTOUR
OCT4_REGION_COLORS = OCT4_REGIONS
MED1_REGION_COLORS = MED1_REGIONS
# Physical clear space between row contents, including ticks and axis labels.
# Panel letters sit in the left gutter and do not add vertical padding.
# Reuse pack_figure_rows for subsequent figures; change this value to tune spacing.
FIGURE_ROW_GAP_PT = 6.0
FIG1_STRUCTURE_GAP_PT = 6.0
# Helvetica-compatible regular/bold fonts reproduce the reference figure's
# typography while allowing Unicode labels and embedded, portable PDF text.
FIG1_FONT = FONT


def apply_reference_typography(fig: plt.Figure) -> None:
    """Keep the approved Figure 1 font and size hierarchy across main figures."""
    for text in fig.findobj(Text):
        text.set_fontfamily(FONT)
        if text.get_gid() == "panel-letter":
            text.set_fontsize(PANEL_LABEL_SIZE)
            text.set_fontweight("bold")
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(AXIS_LABEL_SIZE)
        ax.yaxis.label.set_fontsize(AXIS_LABEL_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, width=0.65, length=3.0)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
    for legend in fig.findobj(Legend):
        for text in legend.get_texts():
            text.set_fontsize(LEGEND_SIZE)
            text.set_fontweight("normal")


def pack_figure_columns(
    fig: plt.Figure,
    groups: list[list[plt.Axes]],
    width_ratios: list[float],
    *,
    left: float = 0.015,
    right: float = 0.985,
    margin_pt: float = 18.0,
    gap_pt: float = 12.0,
) -> None:
    """Place columns using the space actually occupied by their visible labels."""
    point_width = 72.0 * fig.get_figwidth()
    row_left = left + margin_pt / point_width
    row_right = right - margin_pt / point_width
    gap = gap_pt / point_width
    ratios = np.asarray(width_ratios, dtype=float)
    # A shorter plotting width can make an x label protrude; remeasure after
    # each placement so that the final gaps include these labels as well.
    for _ in range(8):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        extents = []
        for group in groups:
            box = Bbox.union([_axes_content_bbox(ax, renderer) for ax in group])
            box = box.transformed(fig.transFigure.inverted())
            position = group[0].get_position()
            extents.append((position.x0 - box.x0, box.x1 - position.x1))
        available = row_right - row_left - gap * (len(groups) - 1) - sum(sum(e) for e in extents)
        widths = available * ratios / ratios.sum()
        if np.any(widths <= 0):
            raise ValueError("Figure columns do not fit their typography")
        content_left = row_left
        for group, width, (left_extent, right_extent) in zip(groups, widths, extents):
            for ax in group:
                position = ax.get_position()
                ax.set_position([content_left + left_extent, position.y0, width, position.height])
            content_left += left_extent + width + right_extent + gap
    # Keep the first panel letter in the same gutter as the snapshot row.
    first = groups[0][0]
    for text in first.texts:
        if text.get_gid() == "panel-letter":
            position = first.get_position()
            text.set_x((left - position.x0) / position.width)


def _axes_content_bbox(ax: plt.Axes, renderer) -> Bbox:
    """Measure visible content without counting empty schematic axes as content."""
    if ax.axison:
        extra_artists = [
            artist for artist in ax.get_default_bbox_extra_artists()
            if artist.get_gid() != "panel-letter"
        ]
        return ax.get_tightbbox(renderer, bbox_extra_artists=extra_artists)
    boxes = []
    for artist in [*ax.texts, *ax.lines, *ax.patches, *ax.collections, *ax.images]:
        if artist.get_visible() and artist.get_gid() != "panel-letter":
            box = artist.get_tightbbox(renderer)
            if box is not None and np.isfinite(box.extents).all():
                boxes.append(box)
    boxes.extend(_axes_content_bbox(child, renderer) for child in ax.child_axes)
    return Bbox.union(boxes) if boxes else ax.get_window_extent(renderer)


def pack_figure_rows(
    fig: plt.Figure,
    rows: list[list[plt.Axes]],
    *,
    gap_pt: float | None = None,
    resize: bool = False,
) -> None:
    """Pack completed rows with a fixed gap in points, preserving panel sizes.

    Call after drawing labels and inset axes. Supply all axes in each row,
    including twins. With resize=True, also trim unused vertical canvas space.
    """
    gap_inches = (FIGURE_ROW_GAP_PT if gap_pt is None else gap_pt) / 72.0
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [
        Bbox.union([_axes_content_bbox(ax, renderer) for ax in row]).transformed(
            fig.dpi_scale_trans.inverted()
        )
        for row in rows
    ]
    positions = [[(ax, ax.get_position().frozen()) for ax in row] for row in rows]
    old_height = fig.get_figheight()
    new_height = old_height
    row_top = boxes[0].y1
    if resize:
        margin_inches = 0.03
        new_height = (
            sum(box.height for box in boxes)
            + gap_inches * (len(rows) - 1)
            + 2 * margin_inches
        )
        row_top = new_height - margin_inches
        fig.set_size_inches(fig.get_figwidth(), new_height, forward=True)
    for box, row_positions in zip(boxes, positions):
        row_bottom = row_top - box.height
        shift = row_bottom - box.y0
        for ax, position in row_positions:
            ax.set_position(
                [
                    position.x0,
                    (position.y0 * old_height + shift) / new_height,
                    position.width,
                    position.height * old_height / new_height,
                ]
            )
        row_top = row_bottom - gap_inches
    fig.canvas.draw()


def load_tables() -> dict[str, pd.DataFrame]:
    names = [
        "balanced_cluster_repeat",
        "balanced_cluster_group",
        "balanced_frame_repeat",
        "balanced_frame_group",
        "balanced_framewise_network_contacts_DNA",
        "balanced_framewise_clusters",
        "balanced_paired",
        "system_design",
        "trajectory_manifest",
        "mechanism_framewise",
        "mechanism_repeat",
        "mechanism_group",
        "mechanism_radial_histogram_group",
        "mechanism_radial_histogram_repeat",
        "mechanism_split_effects_repeat",
        "mechanism_split_did_group",
        "definition_audit_mask_transfer_group",
        "definition_audit_mask_transfer_repeat",
        "definition_audit_mask_decomposition_repeat",
        "definition_audit_radial_paired_repeat",
        "DNA_conformation_with_D1_by_replicate",
    ]
    tables = {name: pd.read_csv(TABLES / f"{name}.csv") for name in names}
    base.validate_sampling(tables["balanced_framewise_network_contacts_DNA"])
    base.validate_sampling(tables["mechanism_framewise"])
    if not tables["DNA_conformation_with_D1_by_replicate"]["n_frames"].eq(base.N_SAMPLED_FRAMES).all():
        raise RuntimeError("DNA conformation tables have inconsistent sampling")
    tables["pure_med1_repeat"] = pd.read_csv(
        REV_ANALYSIS / "R2_3_slab_and_conc/tables/r2_3_pure_med1_by_replicate.csv"
    )
    tables["pure_med1_flink"] = pd.read_csv(
        REV_ANALYSIS / "R2_3_slab_and_conc/tables/r2_3_pure_med1_f_linked_radial_group.csv"
    )
    tables["r1_1_profiles"] = pd.read_csv(
        REV_ANALYSIS / "R1_1_radial_density/tables/r1_1_radial_profiles_group.csv"
    )
    tables["r1_1_scalar_repeat"] = pd.read_csv(
        REV_ANALYSIS / "R1_1_radial_density/tables/r1_1_scalar_summary_by_replicate.csv"
    )
    tables["r1_4_layers_repeat"] = pd.read_csv(
        REV_ANALYSIS / "R1_4_bridging/tables/r1_4_c1171_layers_reach_by_replicate.csv"
    )
    tables["r1_4_flink"] = pd.read_csv(
        REV_ANALYSIS / "R1_4_bridging/tables/r1_4_c1171_f_linked_radial_group.csv"
    )
    if SPLIT_EXTRA_PROFILES_CSV.exists():
        tables["split_extra_profiles"] = pd.read_csv(SPLIT_EXTRA_PROFILES_CSV)
    return tables


def replicate_offsets(n: int, width: float = 0.035) -> np.ndarray:
    return np.linspace(-width, width, n) if n > 1 else np.zeros(1)


def draw_x_axis_break(ax: plt.Axes, x: float, *, linewidth: float = 1.0) -> None:
    """Mark the compressed interval before the separate MED1-only reference."""
    transform = ax.get_xaxis_transform()
    ax.plot(
        [x - 1.45, x + 1.45],
        [0, 0],
        transform=transform,
        color="white",
        linewidth=2.8,
        solid_capstyle="butt",
        clip_on=False,
        zorder=9,
    )
    for offset in (-0.65, 0.65):
        ax.plot(
            [x + offset - 0.28, x + offset + 0.28],
            [-0.018, 0.018],
            transform=transform,
            color="black",
            linewidth=linewidth,
            clip_on=False,
            zorder=10,
        )


def draw_mean_sd(
    ax: plt.Axes,
    x: float,
    values: np.ndarray,
    color: str,
    *,
    marker: str = "D",
    zorder: int = 4,
) -> None:
    ax.errorbar(
        x,
        np.mean(values),
        yerr=np.std(values, ddof=1),
        fmt=marker,
        color=color,
        markeredgecolor="black",
        markeredgewidth=0.8,
        elinewidth=0.75,
        capsize=2.8,
        zorder=zorder,
    )


def styled_legend(ax: plt.Axes, *args, **kwargs):
    """Use title-matched black typography and keep placement explicit."""
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("prop", LEGEND_FONT)
    kwargs.setdefault("labelcolor", "#111111")
    return ax.legend(*args, **kwargs)


def draw_panel_label(
    ax: plt.Axes,
    label: str,
    *,
    x: float = -0.10,
    y: float = 1.02,
    align_x_fig: float | None = None,
) -> None:
    """Add a panel letter without creating a subplot title."""
    if align_x_fig is not None:
        position = ax.get_position()
        x = (align_x_fig - position.x0) / position.width
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=PANEL_LABEL_SIZE,
        fontweight="bold",
        clip_on=False,
        gid="panel-letter",
    )


def draw_projected_d90_contour(
    ax: plt.Axes,
    snapshot: dict[str, object],
    d90_nm: float,
    *,
    show_key: bool = False,
    key_label: str = r"projected $d_{90}$ contour",
) -> None:
    """Overlay the projected envelope of the nearest-DNA d90 shell."""
    nodes = np.asarray(snapshot["nodes"])
    types = np.asarray(snapshot["types"])
    traces = snapshot["projected_traces"]
    dna_traces = [
        np.asarray(traces[int(node)])[:, :2]
        for node, type_id in zip(nodes, types)
        if int(type_id) == base.TYPE_DNA
    ]
    if not dna_traces:
        raise ValueError("A d90 contour requires a DNA-containing snapshot")

    dna_points = np.vstack(dna_traces)
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x = np.linspace(x_min, x_max, 360)
    y = np.linspace(y_min, y_max, 360)
    xx, yy = np.meshgrid(x, y)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    projected_distance = cKDTree(dna_points).query(grid_points)[0].reshape(xx.shape)
    if not (float(projected_distance.min()) < d90_nm < float(projected_distance.max())):
        raise ValueError(
            f"Projected d90 contour ({d90_nm:.2f} nm) falls outside the snapshot view"
        )

    # A thin white underlay separates the black geometric contour from beads.
    ax.contour(
        xx,
        yy,
        projected_distance,
        levels=[d90_nm],
        colors=["white"],
        linewidths=1.65,
        alpha=0.90,
        zorder=5.1,
    )
    ax.contour(
        xx,
        yy,
        projected_distance,
        levels=[d90_nm],
        colors=[D90_CONTOUR_COLOR],
        linewidths=0.85,
        linestyles=[(0, (3.0, 2.0))],
        alpha=0.98,
        zorder=5.2,
    )
    if show_key:
        key = ax.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    color=D90_CONTOUR_COLOR,
                    lw=0.85,
                    ls=(0, (3.0, 2.0)),
                    label=key_label,
                )
            ],
            loc="lower right",
            bbox_to_anchor=(0.985, 0.02),
            borderaxespad=0,
            handlelength=1.7,
            handletextpad=0.35,
            prop=FontProperties(family=FONT, size=7.0),
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.84,
        )
        key.set_zorder(7)


def select_matched_snapshot(
    framewise: pd.DataFrame,
    systems: list[str],
) -> pd.DataFrame:
    """Choose one common repeat/frame without looking at rendered structures."""
    metrics = ["direct_largest_protein_fraction", "PP_edge_density"]
    candidates = framewise[framewise["system"].isin(systems)].copy()
    centers = candidates.groupby("system", observed=True)[metrics].median()
    scales = candidates.groupby("system", observed=True)[metrics].std(ddof=1).clip(lower=1e-8)
    ranked: list[tuple[float, str, int]] = []
    for (replicate, frame), group in candidates.groupby(["replicate", "frame"], observed=True):
        if set(group["system"]) != set(systems):
            continue
        score = 0.0
        for row in group.itertuples(index=False):
            score += sum(
                abs((float(getattr(row, metric)) - centers.loc[row.system, metric]) / scales.loc[row.system, metric])
                for metric in metrics
            )
        score += 0.05 * abs(float(group["time_us"].iloc[0]) - 3.0)
        ranked.append((score, str(replicate), int(frame)))
    if not ranked:
        raise RuntimeError(f"No matched snapshot for {systems}")
    _, replicate, frame = min(ranked)
    return candidates[
        (candidates["replicate"] == replicate) & (candidates["frame"] == frame)
    ].copy()


def select_radial_snapshot(
    extension_framewise: pd.DataFrame,
    system: str,
) -> pd.Series:
    candidates = extension_framewise[extension_framewise["system"] == system].copy()
    metrics = ["DNA_linked_bead_all_q90_nm", "DNA_linked_physical_fraction"]
    score = np.zeros(len(candidates), dtype=float)
    for metric in metrics:
        center = candidates[metric].median()
        scale = max(float(candidates[metric].std(ddof=1)), 1e-8)
        score += np.abs(candidates[metric] - center) / scale
    score += 0.05 * np.abs(candidates["time_us"] - 3.0)
    return candidates.iloc[int(np.argmin(score))]


def select_matched_mechanism_snapshot(
    extension_framewise: pd.DataFrame,
) -> pd.DataFrame:
    """Select one common Full/Split-2 frame using direct-contact metrics."""
    metrics = [
        "MED1_parent_mean_partner_number",
        "DNA_linked_physical_fraction",
    ]
    candidates = extension_framewise[
        extension_framewise["system"].isin(SPLIT_D1[:2])
    ].copy()
    centers = candidates.groupby("system", observed=True)[metrics].median()
    scales = (
        candidates.groupby("system", observed=True)[metrics]
        .std(ddof=1)
        .clip(lower=1e-8)
    )
    ranked: list[tuple[float, str, int]] = []
    for (replicate, frame), group in candidates.groupby(
        ["replicate", "frame"], observed=True
    ):
        if set(group["system"]) != set(SPLIT_D1[:2]):
            continue
        score = 0.0
        for row in group.itertuples(index=False):
            score += sum(
                abs(
                    (float(getattr(row, metric)) - centers.loc[row.system, metric])
                    / scales.loc[row.system, metric]
                )
                for metric in metrics
            )
        score += 0.05 * abs(float(group["time_us"].iloc[0]) - 3.0)
        ranked.append((score, str(replicate), int(frame)))
    if not ranked:
        raise RuntimeError("No common corrected Full/Split mechanism snapshot exists")
    score, replicate, frame = min(ranked)
    selected = candidates[
        (candidates["replicate"] == replicate)
        & (candidates["frame"] == frame)
    ].copy()
    selected["condition"] = selected["system"].map(
        dict(zip(SPLIT_D1, SPLIT_LABELS))
    )
    selected["selection_score"] = score
    selected["selection_rule"] = (
        "one matched +DNA repeat/frame minimizing pooled standardized distance "
        "from system medians of external MED1 partner number and DNA-linked "
        "protein fraction; weak 3-us preference"
    )
    order = {label: index for index, label in enumerate(SPLIT_LABELS)}
    return selected.sort_values(
        "condition", key=lambda values: values.map(order)
    ).reset_index(drop=True)


def select_displayed_mechanism_snapshots(
    extension_framewise: pd.DataFrame,
) -> pd.DataFrame:
    """Choose a representative Full view distinct from the displayed Split-2 view."""
    matched = select_matched_mechanism_snapshot(extension_framewise)
    split_row = matched[matched["condition"] == "Split-2"].iloc[[0]].copy()
    split_pair = (str(split_row.iloc[0]["replicate"]), int(split_row.iloc[0]["frame"]))

    metrics = [
        "continuity_block_residue_LCC_fraction",
        "DNA_linked_bead_all_q90_nm",
    ]
    full_candidates = extension_framewise[
        extension_framewise["system"] == SPLIT_D1[0]
    ].copy()
    full_candidates = full_candidates[
        ~(
            (full_candidates["replicate"].astype(str) == split_pair[0])
            & (full_candidates["frame"].astype(int) == split_pair[1])
        )
    ].copy()
    score = np.zeros(len(full_candidates), dtype=float)
    for metric in metrics:
        center = full_candidates[metric].median()
        scale = max(float(full_candidates[metric].std(ddof=1)), 1e-8)
        score += np.abs(full_candidates[metric] - center) / scale
    score += 0.05 * np.abs(full_candidates["time_us"] - 3.0)
    full_row = full_candidates.iloc[[int(np.argmin(score))]].copy()
    full_row["condition"] = "Full"
    full_row["selection_score"] = float(np.min(score))
    full_row["selection_rule"] = (
        "Full snapshot nearest the Full medians of corrected fixed-block residue "
        "LCC and unified DNA-linked bead d90, excluding the displayed Split-2 "
        "repeat/frame; weak 3-us preference"
    )
    split_row["selection_rule"] = (
        "Split-2 snapshot from the matched mechanism screen; displayed Full "
        "snapshot selected separately"
    )
    return pd.concat([full_row, split_row], ignore_index=True, sort=False)


def _draw_pdb_model_fallback(
    ax: plt.Axes,
    coordinates: np.ndarray,
    regions: list[tuple[int, int]],
    colors: list[str],
    y_offset: float,
) -> np.ndarray:
    """PCA fallback when the documented PyMOL renderer is unavailable."""
    projected = legacy.project_model_coordinates(coordinates)
    projected -= projected.mean(axis=0)
    projected[:, 1] += y_offset
    segment_colors = np.full(len(projected) - 1, "#B8BEC7", dtype=object)
    segment_widths = np.full(len(projected) - 1, 0.85)
    for (start, end), color in zip(regions, colors):
        segment_colors[start - 1 : end - 1] = color
        segment_widths[start - 1 : end - 1] = 1.8
    for index, (start, stop) in enumerate(zip(projected[:-1], projected[1:])):
        ax.plot(
            [start[0], stop[0]],
            [start[1], stop[1]],
            color=segment_colors[index],
            lw=segment_widths[index],
            solid_capstyle="round",
            zorder=1,
        )
    sample = np.unique(np.linspace(0, len(projected) - 1, min(120, len(projected))).astype(int))
    bead_colors = np.full(len(projected), "#B8BEC7", dtype=object)
    for (start, end), color in zip(regions, colors):
        bead_colors[start - 1 : end] = color
    ax.scatter(
        projected[sample, 0],
        projected[sample, 1],
        s=7,
        color=bead_colors[sample],
        edgecolor="black",
        linewidth=0.15,
        zorder=2,
    )
    return projected


def draw_input_conformations(
    ax: plt.Axes,
    med1_coordinates: np.ndarray,
    oct4_coordinates: np.ndarray,
    med1_colors: list[str],
    oct4_colors: list[str],
) -> None:
    """Display OCT4 and MED1 side by side at a common spatial magnification."""
    pymol_images = [
        ORIG_MAIN_FIGURES / "fig1_panel_b_oct4_pymol.png",
        ORIG_MAIN_FIGURES / "fig1_panel_b_med1_pymol.png",
    ]
    scale_metadata = ORIG_MAIN_FIGURES / "fig1_panel_b_scale.json"
    if all(path.exists() for path in pymol_images) and scale_metadata.exists():
        metadata = json.loads(scale_metadata.read_text())
        views = np.asarray([metadata["views"][protein] for protein in ["oct4", "med1"]])
        if not metadata["orthoscopic"] or not np.allclose(
            views[:, [9, 10, 11, 17]], views[0, [9, 10, 11, 17]]
        ):
            raise ValueError("Fig.1B protein renders must use the same orthographic camera scale")
        images = [plt.imread(path) for path in pymol_images]
        width, height = metadata["image_size_px"]
        if any(image.shape[:2] != (height, width) for image in images):
            raise ValueError("Fig.1B protein renders must have the same pixel dimensions")

        # Crop background independently, then use ONE inches-per-source-pixel
        # factor for both panels. Equal-sized axes with separate crops would
        # incorrectly enlarge OCT4; proportional axes preserve the camera scale.
        cropped_images = []
        padding_px = 8
        for image in images:
            rows, columns = np.where(np.any(image[..., :3] < 0.985, axis=2))
            cropped_images.append(
                image[
                    max(0, rows.min() - padding_px):min(height, rows.max() + padding_px + 1),
                    max(0, columns.min() - padding_px):min(width, columns.max() + padding_px + 1),
                ]
            )
        position = ax.get_position()
        panel_width = position.width * ax.figure.get_figwidth()
        panel_height = position.height * ax.figure.get_figheight()
        image_height = panel_height - 13.0 / 72.0  # protein-name strip
        gap_inches = FIG1_STRUCTURE_GAP_PT / 72.0
        inches_per_pixel = min(
            (panel_width - gap_inches) / sum(image.shape[1] for image in cropped_images),
            image_height / max(image.shape[0] for image in cropped_images),
        )
        group_width = (
            sum(image.shape[1] for image in cropped_images) * inches_per_pixel + gap_inches
        )
        left = (panel_width - group_width) / 2
        for name, image in zip(["OCT4", "MED1"], cropped_images):
            display_width = image.shape[1] * inches_per_pixel
            display_height = image.shape[0] * inches_per_pixel
            bounds = [
                left / panel_width,
                (image_height - display_height) / (2 * panel_height),
                display_width / panel_width,
                display_height / panel_height,
            ]
            image_ax = ax.inset_axes(bounds)
            image_ax.imshow(image)
            image_ax.set_axis_off()
            ax.text(
                (left + display_width / 2) / panel_width,
                0.97,
                name,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.4,
            )
            left += display_width + gap_inches
        ax.set_axis_off()
        return

    warnings.warn(
        "Shared-scale PyMOL renders missing; using the deterministic PCA fallback. "
        "Run render_fig1_panel_b.pml with PyMOL to replace it.",
        stacklevel=2,
    )
    image_bounds = [(0.0, 0.0, 0.5, 0.92), (0.5, 0.0, 0.5, 0.92)]
    for x, name in [(0.25, "OCT4"), (0.75, "MED1")]:
        ax.text(x, 0.97, name, transform=ax.transAxes, ha="center", va="top", fontsize=8.4)
    image_axes = []
    projected_models = []
    for bounds, coordinates, regions, colors in zip(
        image_bounds,
        [oct4_coordinates, med1_coordinates],
        [legacy.OCT4_NATIVE_REGIONS, legacy.MED1_NATIVE_REGIONS],
        [oct4_colors, med1_colors],
    ):
        image_ax = ax.inset_axes(bounds)
        projected_models.append(
            _draw_pdb_model_fallback(image_ax, coordinates, regions, colors, y_offset=0.0)
        )
        image_axes.append(image_ax)
    lower = np.min(np.vstack(projected_models), axis=0)
    upper = np.max(np.vstack(projected_models), axis=0)
    padding = np.maximum((upper - lower) * 0.08, 1.0)
    for image_ax in image_axes:
        image_ax.set_xlim(float(lower[0] - padding[0]), float(upper[0] + padding[0]))
        image_ax.set_ylim(float(lower[1] - padding[1]), float(upper[1] + padding[1]))
        image_ax.set_aspect("equal", adjustable="box")
        image_ax.set_axis_off()
    scale_x = float(lower[0] + 0.04 * (upper[0] - lower[0]))
    scale_y = float(lower[1] + 0.07 * (upper[1] - lower[1]))
    image_axes[0].plot([scale_x, scale_x + 10.0], [scale_y, scale_y], color="#111111", lw=1.5, zorder=3)
    image_axes[0].text(scale_x + 5.0, scale_y + 1.0, "10 nm", ha="center", va="bottom", fontsize=7.0)
    ax.set_axis_off()


def draw_sequence_region_map(
    ax: plt.Axes,
    name: str,
    length: int,
    charge: str,
    regions: list[tuple[int, int]],
    region_colors: list[str],
    residue_ticks: list[int],
    tick_alignments: dict[int, str] | None = None,
    region_labels: list[str] | None = None,
) -> None:
    """Draw a thin sequence bar with residue boundary ticks on one baseline."""
    # Layout reference: Boija et al., Cell (2018), Figure 4A.
    # https://doi.org/10.1016/j.cell.2018.10.042
    left, right = 0.045, 0.965
    bottom, height = 0.57, 0.16
    span = right - left
    ax.add_patch(
        plt.Rectangle(
            (left, bottom),
            span,
            height,
            transform=ax.transAxes,
            facecolor="#F0F0F0",
            edgecolor="none",
        )
    )
    for (start, end), color in zip(regions, region_colors):
        # Inclusive, one-based residue intervals occupy their exact fraction
        # of the sequence; every partition has the same height.
        x_start = left + span * (start - 1) / length
        width = span * (end - start + 1) / length
        ax.add_patch(
            plt.Rectangle(
                (x_start, bottom),
                width,
                height,
                transform=ax.transAxes,
                facecolor=color,
                edgecolor="black",
                linewidth=0.45,
            )
        )
    ax.add_patch(
        plt.Rectangle(
            (left, bottom),
            span,
            height,
            transform=ax.transAxes,
            facecolor="none",
            edgecolor="#666666",
            linewidth=0.65,
        )
    )
    ax.text(
        0.0,
        0.94,
        f"{name} ({charge})  ·  {length} aa",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        fontweight="bold",
    )
    tick_alignments = tick_alignments or {}
    region_ends = {end for _, end in regions}
    for residue in residue_ticks:
        # Put ticks on partition edges, including the full sequence termini.
        edge = residue if residue in region_ends or residue == length else residue - 1
        x = left + span * edge / length
        ax.plot(
            [x, x],
            [bottom, bottom - 0.035],
            transform=ax.transAxes,
            color="#666666",
            lw=0.55,
        )
        ax.text(
            x,
            bottom - 0.055,
            str(residue),
            transform=ax.transAxes,
            ha=tick_alignments.get(residue, "center"),
            va="top",
            fontsize=7.0,
        )
    if region_labels:
        ax.legend(
            handles=[Patch(facecolor=color, edgecolor="black", linewidth=0.45, label=label)
                     for color, label in zip(region_colors, region_labels)],
            loc="upper left",
            bbox_to_anchor=(left, 0.33),
            ncols=1 if len(region_labels) == 2 else len(region_labels),
            fontsize=LEGEND_SIZE,
            frameon=False,
            borderaxespad=0,
            handlelength=0.9,
            handleheight=0.6,
            handletextpad=0.45,
            labelspacing=0.2,
            columnspacing=0.8,
        )
    ax.set_axis_off()


def draw_original_object_panels(fig: plt.Figure, spec) -> tuple[float, list[plt.Axes]]:
    """Draw the two protein maps and their corresponding input conformations."""
    root = PDB_ROOT
    med1_colors = MED1_REGION_COLORS
    oct4_colors = OCT4_REGION_COLORS
    med1_coordinates, _ = legacy.read_pdb_bead_coordinates(
        root / "work/input-pdb/MED1-alphafold.pdb", "CA"
    )
    oct4_coordinates, _ = legacy.read_pdb_bead_coordinates(
        root / "work/input-pdb/OCT4.pdb", "CA"
    )
    med1_charge = sum(
        legacy.AA_CHARGE.get(name, 0.0)
        for name in legacy.read_residue_names(
            root / "work/input-pdb/MED1-alphafold.pdb"
        )
    )
    oct4_charge = sum(
        legacy.AA_CHARGE.get(name, 0.0)
        for name in legacy.read_residue_names(root / "work/input-pdb/OCT4.pdb")
    )

    # One compact sequence-map column followed by two equal structure columns.
    grid = spec.subgridspec(1, 3, width_ratios=[1.08, 1.0, 1.0], wspace=0.025)
    # Give both protein maps equal halves of the row, avoiding empty space
    # below a tightly packed schematic block while the structures fill the row.
    sequence_grid = grid[0, 0].subgridspec(2, 1, hspace=0.0)
    sequence_axes = [fig.add_subplot(sequence_grid[row, 0]) for row in range(2)]
    conformation_ax = fig.add_subplot(grid[0, 1:])
    draw_sequence_region_map(
        sequence_axes[0],
        "OCT4",
        base.OCT4_LENGTH,
        f"{oct4_charge:+g} e".replace("-", "−"),
        legacy.OCT4_NATIVE_REGIONS,
        oct4_colors,
        [1, 136, 217, 234, 286, 360],
        tick_alignments={217: "right", 234: "left", 286: "left"},
        region_labels=["POU-specific", "POU-homeodomain"],
    )
    draw_sequence_region_map(
        sequence_axes[1],
        "MED1",
        base.MED1_LENGTH,
        f"{med1_charge:+g} e",
        legacy.MED1_NATIVE_REGIONS,
        med1_colors,
        [1, 77, 518, 1581],
        tick_alignments={1: "right", 77: "left"},
        region_labels=["M1", "M2", "M3", "M4"],
    )
    draw_input_conformations(
        conformation_ax,
        med1_coordinates,
        oct4_coordinates,
        med1_colors,
        oct4_colors,
    )
    a_label_x_fig = (
        sequence_axes[0].get_position().x0
        - 0.12 * sequence_axes[0].get_position().width
    )
    label_offset = (
        0.02 * conformation_ax.get_position().height / sequence_axes[0].get_position().height
    )
    draw_panel_label(sequence_axes[0], "A", x=-0.12, y=1.0 + label_offset)
    draw_panel_label(conformation_ax, "B", x=0.14, y=1.02)
    return a_label_x_fig, [*sequence_axes, conformation_ax]


def draw_object_models(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    x = np.linspace(0.20, 0.92, 500)
    med1_y = 0.78 + 0.025 * np.sin(11 * np.pi * x) + 0.012 * np.sin(31 * np.pi * x)
    ax.plot(x, med1_y, color=base.COLORS["MED1"], lw=2.0)
    for start, stop in [(77, 232), (252, 274), (287, 349), (361, 518)]:
        left = 0.20 + (start - 1) / base.MED1_LENGTH * 0.72
        right = 0.20 + stop / base.MED1_LENGTH * 0.72
        ax.plot([left, right], [0.78, 0.78], color="#8E3340", lw=5.0, solid_capstyle="round")
    ax.text(0.02, 0.79, "MED1", fontweight="bold", va="center")
    ax.text(0.20, 0.69, "1,581 residues; long multiregion chain", fontsize=7.1, color="#555555")

    ax.plot([0.20, 0.92], [0.47, 0.47], color=base.COLORS["OCT4"], lw=2.0)
    pou_specific_left = 0.20 + (136 - 1) / base.OCT4_LENGTH * 0.72
    pou_specific_width = (217 - 136 + 1) / base.OCT4_LENGTH * 0.72
    pou_homeo_left = 0.20 + (234 - 1) / base.OCT4_LENGTH * 0.72
    pou_homeo_width = (286 - 234 + 1) / base.OCT4_LENGTH * 0.72
    ax.add_patch(FancyBboxPatch((pou_specific_left, 0.425), pou_specific_width, 0.09, boxstyle="round,pad=0.01", facecolor="#5C88B7", edgecolor="black"))
    ax.add_patch(FancyBboxPatch((pou_homeo_left, 0.425), pou_homeo_width, 0.09, boxstyle="round,pad=0.01", facecolor="#8067B7", edgecolor="black"))
    ax.text(0.02, 0.47, "OCT4", fontweight="bold", va="center")
    ax.text(0.20, 0.35, "360 residues; POU-specific and homeodomains", fontsize=7.1, color="#555555")

    dna_x = np.linspace(0.20, 0.92, 200)
    ax.plot(dna_x, 0.17 + 0.018 * np.sin(12 * np.pi * dna_x), color=base.COLORS["DNA"], lw=1.7)
    ax.plot(dna_x, 0.13 + 0.018 * np.sin(12 * np.pi * dna_x + np.pi), color=base.COLORS["DNA"], lw=1.7)
    ax.text(0.02, 0.15, "dsDNA", fontweight="bold", va="center")
    ax.text(0.20, 0.04, "200 bp; 400 coarse-grained beads", fontsize=7.1, color="#555555")
    base.set_panel_title(ax, "A", "Coarse-grained simulation objects", label_x=-0.02)


def draw_design_matrix(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.02, 0.69, 0.96, 0.25, "Composition", "100 protein chains\n0–50% MED1\nfixed residue concentration"),
        (0.02, 0.37, 0.96, 0.25, "DNA addition", "matched protein coordinates and seed\n−DNA  →  +1 dsDNA\n0%, 10%, 20%, and pure-MED1 backgrounds"),
        (0.02, 0.05, 0.96, 0.25, "Chain continuity", "10 MED1 parents + 90 OCT4\nFull  →  Split-2  →  Split-4\nfixed 100-parent / 130-block views"),
    ]
    colors = ["#FBEAEC", "#EAF5E8", "#F3ECF7"]
    for (x, y, width, height, heading, body), color in zip(boxes, colors):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.012", facecolor=color, edgecolor="#B8B8B8", linewidth=0.7))
        ax.text(x + 0.025, y + height - 0.055, heading, fontweight="bold", fontsize=8.3, va="top")
        ax.text(x + 0.46, y + height / 2, body, fontsize=7.0, va="center", linespacing=1.22)
    base.set_panel_title(ax, "B", "Matched simulation designs", label_x=-0.02)


def plot_figure1(tables: dict[str, pd.DataFrame], out: Path) -> None:
    """Use the reference's Helvetica style without changing other figures."""
    with plt.rc_context({
        "font.family": FIG1_FONT,
        "mathtext.rm": FIG1_FONT,
        "mathtext.it": FIG1_FONT + ":italic",
        "mathtext.bf": FIG1_FONT + ":bold",
        "mathtext.cal": FIG1_FONT,
        "pdf.use14corefonts": False,
        "pdf.fonttype": 42,
    }):
        _plot_figure1(tables, out)


def _plot_figure1(tables: dict[str, pd.DataFrame], out: Path) -> None:
    cluster_group = tables["balanced_cluster_group"]
    cluster_group = cluster_group[np.isclose(cluster_group["cutoff_nm"], base.PRIMARY_CUTOFF_NM)].set_index("system")
    cluster_repeat = tables["balanced_cluster_repeat"]
    cluster_repeat = cluster_repeat[np.isclose(cluster_repeat["cutoff_nm"], base.PRIMARY_CUTOFF_NM)]
    frame_group = tables["balanced_frame_group"].set_index("system")
    frame_repeat = tables["balanced_frame_repeat"]
    pure_med1_rep = tables["pure_med1_repeat"]
    m142_rep = pure_med1_rep[pure_med1_rep["system"] == "M50O0_142mM"].set_index("replicate").reindex(base.REPEATS)
    m311_lcc_rep = cluster_repeat[cluster_repeat["system"] == "M50O0"].set_index("replicate").reindex(base.REPEATS)["largest_cluster_fraction"].to_numpy(float)
    m311_free_rep = cluster_repeat[cluster_repeat["system"] == "M50O0"].set_index("replicate").reindex(base.REPEATS)["monomer_fraction"].to_numpy(float)
    m311_deg_rep = frame_repeat[frame_repeat["system"] == "M50O0"].set_index("replicate").reindex(base.REPEATS)["MED1_mean_degree"].to_numpy(float)
    m142_lcc_rep = m142_rep["direct_lcc_frac"].to_numpy(float)
    m142_free_rep = m142_rep["free_chain_frac"].to_numpy(float)
    m142_deg_rep = m142_rep["deg_MED1"].to_numpy(float)

    design = tables["system_design"]
    x_map = base.composition_x(design)
    med1_only_x = 62.0
    x_map["M50O0_142mM"] = med1_only_x
    x_map["M50O0"] = med1_only_x
    matched_systems = [*base.COMPOSITION_SYSTEMS, "M50O0_142mM"]
    x = np.asarray([x_map[system] for system in matched_systems])

    fig = plt.figure(figsize=(7.20, 6.11), constrained_layout=False)
    # Stage panel sizes here; pack_figure_rows sets the final physical gaps.
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[0.85, 1.87],
        left=0.055,
        right=0.99,
        bottom=0.045,
        top=0.982,
        hspace=0.12,
    )
    aligned_panel_x, object_axes = draw_original_object_panels(fig, outer[0, 0])
    results_grid = outer[1, 0].subgridspec(
        2,
        1,
        height_ratios=[0.78, 1.10],
        hspace=0.22,
    )
    metric_grid = results_grid[0, 0].subgridspec(1, 2, wspace=0.47)
    axes = [fig.add_subplot(metric_grid[0, col]) for col in range(2)]

    ax = axes[0]
    values = np.append(
        cluster_group.loc[list(base.COMPOSITION_SYSTEMS), "largest_cluster_fraction_mean"].to_numpy(float),
        float(m142_lcc_rep.mean()),
    )
    errors = np.append(
        cluster_group.loc[list(base.COMPOSITION_SYSTEMS), "largest_cluster_fraction_sd"].to_numpy(float),
        float(m142_lcc_rep.std(ddof=1)),
    )
    free_values = np.append(
        cluster_group.loc[list(base.COMPOSITION_SYSTEMS), "monomer_fraction_mean"].to_numpy(float),
        float(m142_free_rep.mean()),
    )
    free_errors = np.append(
        cluster_group.loc[list(base.COMPOSITION_SYSTEMS), "monomer_fraction_sd"].to_numpy(float),
        float(m142_free_rep.std(ddof=1)),
    )
    ax.plot(x, values, color="black", lw=1.05, zorder=1)
    ax.errorbar(x, values, yerr=errors, fmt="none", ecolor="black", elinewidth=0.75, capsize=2.8, zorder=2)
    ax.scatter(x, values, s=24, color="black", edgecolor="black", linewidth=0.55, zorder=4)
    for index, system in enumerate(matched_systems):
        repeat_values = (
            m142_lcc_rep
            if system == "M50O0_142mM"
            else cluster_repeat[cluster_repeat["system"] == system]["largest_cluster_fraction"].to_numpy(float)
        )
        ax.scatter(x[index] + replicate_offsets(len(repeat_values), 0.28), repeat_values, s=14, facecolor="white", edgecolor="black", linewidth=0.65, zorder=5)
    # (Only concentration-matched 141.70 mM data shown in main text)

    tick_positions = [0, 10, 20, 30, 40, 50, med1_only_x]
    tick_labels = ["OCT4-\nonly", "10", "20", "30", "40", "50", "MED1-\nonly"]
    ax.set_xticks(tick_positions, tick_labels)
    ax.set(xlabel="MED1 molecule fraction (%)", ylabel="LCC fraction", xlim=(-2, 68), ylim=(0, 1.04))
    ax.tick_params(axis="x", labelsize=7.0, pad=2)
    free_ax = ax.twinx()
    free_ax.plot(x, free_values, color="black", lw=1.0, ls="--", zorder=1)
    free_ax.errorbar(x, free_values, yerr=free_errors, fmt="none", ecolor="black", elinewidth=0.75, capsize=2.8, zorder=2)
    free_ax.scatter(x, free_values, s=25, facecolor="white", edgecolor="black", marker="s", linewidth=0.65, zorder=4)
    for index, system in enumerate(matched_systems):
        repeat_values = (
            m142_free_rep
            if system == "M50O0_142mM"
            else cluster_repeat[cluster_repeat["system"] == system]["monomer_fraction"].to_numpy(float)
        )
        free_ax.scatter(x[index] + replicate_offsets(len(repeat_values), 0.28), repeat_values, s=14, facecolor="white", edgecolor="black", marker="s", linewidth=0.65, zorder=5)
    free_ax.set(ylabel="Free-chain fraction", ylim=(0, 0.38))
    free_ax.yaxis.labelpad = 5.5
    free_ax.spines["right"].set_visible(True)
    draw_x_axis_break(free_ax, 56.0, linewidth=0.65)
    draw_x_axis_break(ax, 56.0, linewidth=0.65)
    curve_legend_style = {
        "prop": FontProperties(family=FIG1_FONT, size=8.4, weight="normal"),
        "frameon": False,
        "borderaxespad": 0,
        "handlelength": 1.4,
        "handletextpad": 0.4,
    }
    ax.legend(
        handles=[
            Line2D(
                [0], [0], color="black", lw=1.05, marker="o",
                markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.85,
                markersize=4.5, label="LCC",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.08, 0.33),
        **curve_legend_style,
    )
    free_ax.legend(
        handles=[
            Line2D(
                [0], [0], color="black", lw=1.0, ls="--", marker="s",
                markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.85,
                markersize=4.5, label="Free chain",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.08, 0.89),
        **curve_legend_style,
    )
    ax = axes[1]
    for metric, molecule, color in [
        ("OCT4_mean_degree", "OCT4", base.COLORS["OCT4"]),
        ("MED1_mean_degree", "MED1", base.COLORS["MED1"]),
    ]:
        systems = [
            system
            for system in base.COMPOSITION_SYSTEMS
            if np.isfinite(frame_group.loc[system, f"{metric}_mean"])
        ]
        means = [float(frame_group.loc[system, f"{metric}_mean"]) for system in systems]
        sds = [float(frame_group.loc[system, f"{metric}_sd"]) for system in systems]
        positions = [x_map[system] for system in systems]
        if molecule == "MED1":
            systems = [*systems, "M50O0_142mM"]
            means.append(float(m142_deg_rep.mean()))
            sds.append(float(m142_deg_rep.std(ddof=1)))
            positions.append(med1_only_x)
        ax.plot(positions, means, color=color, lw=1.05, zorder=1)
        ax.errorbar(positions, means, yerr=sds, fmt="none", ecolor=color, elinewidth=0.75, capsize=2.8, zorder=2)
        ax.scatter(
            positions,
            means,
            s=24,
            color=color,
            edgecolor="black",
            linewidth=0.55,
            label=f"Partners per {molecule} chain",
            zorder=4,
        )
        for system in systems:
            repeat_values = (
                m142_deg_rep
                if system == "M50O0_142mM"
                else frame_repeat[frame_repeat["system"] == system][metric].dropna().to_numpy(float)
            )
            ax.scatter(x_map[system] + replicate_offsets(len(repeat_values), 0.24), repeat_values, s=13, facecolor="white", edgecolor=color, linewidth=0.6, zorder=5)

    ax.set_xticks(tick_positions, tick_labels)
    ax.set(xlabel="MED1 molecule fraction (%)", ylabel="Partners per chain", xlim=(-2, 68), ylim=(0.78, 3.65))
    ax.tick_params(axis="x", labelsize=7.0, pad=2)
    draw_x_axis_break(ax, 56.0, linewidth=0.65)
    oct4_legend = ax.legend(
        handles=[
            Line2D(
                [0], [0], color=base.COLORS["OCT4"], lw=1.05, marker="o",
                markerfacecolor="white", markeredgecolor=base.COLORS["OCT4"], markeredgewidth=0.85,
                markersize=4.5, label="Partners per OCT4 chain",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.08, 0.16),
        **curve_legend_style,
    )
    ax.add_artist(oct4_legend)
    ax.legend(
        handles=[
            Line2D(
                [0], [0], color=base.COLORS["MED1"], lw=1.05, marker="o",
                markerfacecolor="white", markeredgecolor=base.COLORS["MED1"], markeredgewidth=0.85,
                markersize=4.5, label="Partners per MED1 chain",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.08, 0.87),
        **curve_legend_style,
    )

    # Follow the reference's light axes and larger, consistent sans-serif labels.
    for metric_ax in [*axes, free_ax]:
        metric_ax.tick_params(axis="both", labelsize=8.5, width=0.65, length=3.0)
        metric_ax.xaxis.label.set_size(10.0)
        metric_ax.yaxis.label.set_size(10.0)
        for spine in metric_ax.spines.values():
            spine.set_linewidth(0.65)

    # Center the complete C/D content, including the two y axes in C. Equal
    # plotting widths, 10 pt between labels, and 18 pt at both outer edges avoid
    # crowding the canvas or reserving excess space between these panels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    row_groups = [[axes[0], free_ax], [axes[1]]]
    side_extents = []
    for metric_ax, group in zip(axes, row_groups):
        content = Bbox.union([_axes_content_bbox(item, renderer) for item in group])
        content = content.transformed(fig.transFigure.inverted())
        position = metric_ax.get_position()
        side_extents.append((position.x0 - content.x0, content.x1 - position.x1))
    margin = 18.0 / (72.0 * fig.get_figwidth())
    gap = 10.0 / (72.0 * fig.get_figwidth())
    row_left, row_right = aligned_panel_x + margin, outer.right - margin
    plot_width = (row_right - row_left - gap - sum(sum(extent) for extent in side_extents)) / 2
    content_left = row_left
    for metric_ax, group, (left_extent, right_extent) in zip(axes, row_groups, side_extents):
        position = metric_ax.get_position()
        for item in group:
            item.set_position([content_left + left_extent, position.y0, plot_width, position.height])
        content_left += left_extent + plot_width + right_extent + gap
    draw_panel_label(axes[0], "C", align_x_fig=aligned_panel_x)
    draw_panel_label(axes[1], "D", x=-0.11)

    structure_grid = results_grid[1, 0].subgridspec(1, 4, wspace=0.0)
    manifest = tables["trajectory_manifest"]
    framewise = tables["balanced_framewise_network_contacts_DNA"]
    sel_142 = json.loads(SELECTED_142MM_JSON.read_text(encoding="utf-8"))
    structure_systems = [
        ("M0O100", "OCT4-only"),
        ("M10O90", "10% MED1"),
        ("M50O50", "50% MED1"),
        ("M50O0_142mM", "MED1-only"),
    ]
    snapshot_axes = []
    for index, (system, label) in enumerate(structure_systems):
        if system == "M50O0_142mM":
            srow = sel_142["M50O0_142mM"]
            rep_name = str(srow["replicate"])
            frame_idx = int(srow["frame"])
            task = base.Task(
                system="M50O0_142mM",
                replicate=rep_name,
                n_med1=50,
                n_oct4=0,
                n_dna=0,
                med1_fragments=1,
                box_nm=97.482739,
                path=REV_TASKS_DIR / rep_name / "M50O0_142mM",
            )
            snapshot = base.build_spatial_snapshot(task, frame_idx, mode="full_system")
        else:
            selection = base.select_snapshot(framewise, system)
            task = base.get_task(manifest, system, str(selection["replicate"]))
            snapshot = base.build_spatial_snapshot(task, int(selection["frame"]), mode="full_system")
        ax = fig.add_subplot(structure_grid[0, index])
        snapshot_axes.append(ax)
        base.draw_spatial_snapshot(
            ax,
            snapshot,
            task.box_nm / 2,
            scale_bar_inset_nm=0.09 * task.box_nm,
            show_scale_bar=index == 0,
        )
        ax.set_title("")
        ax.text(
            0.035,
            0.965,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.0},
            zorder=6,
        )
        if index == 0:
            draw_panel_label(ax, "E", y=1.01, align_x_fig=aligned_panel_x)
    pack_figure_rows(fig, [object_axes, [*axes, free_ax], snapshot_axes], resize=True)
    base.save_figure(fig, out / "fig1_model_design_composition")


def draw_bar_summary(
    ax: plt.Axes,
    x: float,
    values: np.ndarray,
    color: str,
    *,
    width: float = 0.28,
    facecolor: str | None = None,
    hatch: str | None = None,
    marker: str = "o",
) -> None:
    """Draw a mean bar under its SD and independently initialized trajectories."""
    bar_facecolor = color if facecolor is None else facecolor
    ax.bar(
        x,
        float(np.mean(values)),
        width=width,
        facecolor=to_rgba(bar_facecolor, 0.90),
        edgecolor="black",
        linewidth=1.05,
        hatch=hatch,
        zorder=1,
    )
    ax.errorbar(
        x,
        float(np.mean(values)),
        yerr=float(np.std(values, ddof=1)),
        fmt="none",
        color="black",
        elinewidth=1.05,
        capsize=2.4,
        zorder=3,
    )
    ax.scatter(
        x + replicate_offsets(len(values), 0.075),
        values,
        s=19,
        facecolor="white",
        edgecolor="#333333",
        marker=marker,
        linewidth=0.75,
        zorder=5,
    )


def plot_paired_dna_bars(
    ax: plt.Axes,
    paired: pd.DataFrame,
    metric: str,
    ylabel: str,
    ylim: tuple[float, float],
    panel: str,
) -> None:
    """Compare matched −DNA and +DNA formulations without trajectory connectors."""
    table = paired[
        (paired["metric"] == metric)
        & np.isclose(paired["cutoff_nm"], base.PRIMARY_CUTOFF_NM)
    ]
    for index, (_, _, label) in enumerate(PRIMARY_DNA_PAIRS):
        sub = table[table["comparison"] == label].set_index("replicate").reindex(base.REPEATS)
        draw_bar_summary(ax, index - 0.16, sub["without_DNA"].to_numpy(float), FIG2_CONDITION_COLORS["without_DNA"], width=0.28)
        draw_bar_summary(ax, index + 0.16, sub["with_DNA"].to_numpy(float), FIG2_CONDITION_COLORS["with_DNA"], width=0.28)
    ax.set_xticks(np.arange(len(PRIMARY_DNA_PAIRS)), FIG2_DNA_LABELS)
    ax.tick_params(axis="x", labelsize=7.0, pad=1.0)
    ax.set(ylabel=ylabel, ylim=ylim, xlim=(-0.55, len(PRIMARY_DNA_PAIRS) - 0.45))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    draw_panel_label(ax, panel, x=-0.14)


def plot_partner_species_rows(
    med1_ax: plt.Axes,
    oct4_ax: plt.Axes,
    repeat: pd.DataFrame,
) -> None:
    """Show DNA effects on each chain species in aligned upper and lower rows."""
    partner_ylim = (0, 7.0)
    partner_yticks = np.arange(0, 7, 2)
    for ax, metric, ylabel in [
        (med1_ax, "MED1_protein_mean_degree", "Partners per MED1 chain"),
        (oct4_ax, "OCT4_protein_mean_degree", "Partners per OCT4 chain"),
    ]:
        for index, (without, with_dna, _) in enumerate(PRIMARY_DNA_PAIRS):
            without_values = (
                repeat[repeat["system"] == without]
                .set_index("replicate")
                .reindex(base.REPEATS)[metric]
                .to_numpy(float)
            )
            with_values = (
                repeat[repeat["system"] == with_dna]
                .set_index("replicate")
                .reindex(base.REPEATS)[metric]
                .to_numpy(float)
            )
            if not np.isfinite(without_values).all() and not np.isfinite(with_values).all():
                continue
            if not np.isfinite(without_values).all() or not np.isfinite(with_values).all():
                raise RuntimeError(
                    f"Incomplete paired partner values for {without}/{with_dna} {metric}"
                )

            without_x, with_x = index - 0.14, index + 0.14
            for x_value, values, color in [
                (without_x, without_values, FIG2_CONDITION_COLORS["without_DNA"]),
                (with_x, with_values, FIG2_CONDITION_COLORS["with_DNA"]),
            ]:
                mean = float(values.mean())
                sd = float(values.std(ddof=1))
                ax.bar(
                    x_value,
                    mean,
                    width=0.21,
                    facecolor=to_rgba(color, 0.90),
                    edgecolor="black",
                    linewidth=1.05,
                    zorder=2,
                )
                ax.errorbar(
                    x_value,
                    mean,
                    yerr=sd,
                    fmt="none",
                    color="black",
                    elinewidth=1.05,
                    capsize=2.0,
                    zorder=3,
                )
                ax.scatter(
                    x_value + replicate_offsets(len(values), 0.045),
                    values,
                    s=12,
                    facecolor="white",
                    edgecolor="black",
                    linewidth=0.6,
                    zorder=4,
                )

        ax.set(
            ylim=partner_ylim,
            xlim=(-0.55, len(PRIMARY_DNA_PAIRS) - 0.45),
            yticks=partner_yticks,
            ylabel=ylabel.replace(" per ", " per\n"),
        )
        ax.yaxis.label.set_color("black")
        ax.yaxis.label.set_size(7.4)
        ax.yaxis.label.set_rotation(90)
        ax.yaxis.label.set_horizontalalignment("center")
        ax.yaxis.label.set_verticalalignment("center")
        ax.yaxis.label.set_linespacing(1.05)
        ax.yaxis.set_label_coords(-0.135, 0.5)
        ax.tick_params(axis="y", colors="black", labelsize=7.0, length=2.0, pad=2.0)
        ax.set_xticks(np.arange(len(PRIMARY_DNA_PAIRS)), FIG2_DNA_LABELS)
        ax.tick_params(axis="x", colors="black", labelsize=7.0, length=2.0, pad=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    med1_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    draw_panel_label(med1_ax, "B", x=-0.20)

def plot_dna_association_bars(ax: plt.Axes, repeat: pd.DataFrame) -> None:
    for index, system in enumerate(PRIMARY_DNA_SYSTEMS):
        sub = repeat[repeat["system"] == system].set_index("replicate").reindex(base.REPEATS)
        for offset, metric, color, marker in zip(
            [-0.27, 0, 0.27],
            ["DNA_direct_physical_fraction", "DNA_second_physical_fraction", "DNA_third_plus_physical_fraction"],
            LAYERS, ["o", "s", "^"]):
            draw_bar_summary(ax, index + offset, sub[metric].to_numpy(float),
                             color, width=0.22, marker=marker)
    ax.set_xticks(range(len(PRIMARY_DNA_SYSTEMS)), FIG2_DNA_LABELS)
    ax.tick_params(axis="x", labelsize=7.0, pad=1.0)
    ax.set(ylabel="Fraction of protein chains", ylim=(0, 0.8), yticks=np.linspace(0, 0.8, 5), xlim=(-0.55, len(PRIMARY_DNA_SYSTEMS) - 0.45))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    styled_legend(ax, handles=[Patch(facecolor=to_rgba(c, 0.90), edgecolor="black", linewidth=1.05, label=label)
        for c, label in zip(LAYERS, ["Direct", "2nd", "3rd+"])],
        loc="upper left", prop=FontProperties(family=FONT, size=7.0),
        handlelength=1.2, handletextpad=0.35)
    draw_panel_label(ax, "C", x=-0.17)


def plot_dna_rg_line(
    ax: plt.Axes,
    table: pd.DataFrame,
) -> None:
    x = np.arange(len(DNA_CONFORMATION_SYSTEMS), dtype=float)
    axes = [
        (
            ax, "DNA_Rg_nm", "black", "o", r"DNA $R_g$ (nm)", (16.4, 18.18),
            "-", [16.5, 17.0, 17.5, 18.0], r"DNA $R_g$", "upper left", (0.07, 0.985),
        ),
        (
            ax.twinx(),
            "DNA_Ree_nm",
            "black",
            "s",
            "DNA end-to-end distance (nm)",
            (49.0, 66.5),
            "--",
            [50.0, 55.0, 60.0, 65.0],
            "DNA end-to-end distance",
            "lower right",
            (0.98, 0.045),
        ),
    ]
    for axis, metric, color, marker, ylabel, ylim, linestyle, yticks, legend_label, legend_loc, legend_anchor in axes:
        values_array = np.asarray(
            [
                table[table["system"] == system]
                .set_index("replicate")
                .reindex(base.REPEATS)[metric]
                .to_numpy(float)
                for system in DNA_CONFORMATION_SYSTEMS
            ],
            dtype=float,
        )
        means = values_array.mean(axis=1)
        sds = values_array.std(axis=1, ddof=1)
        axis.plot(x, means, color=color, lw=1.45, ls=linestyle, zorder=1)
        axis.errorbar(x, means, yerr=sds, fmt="none", color=color, elinewidth=1.05, capsize=2.3, zorder=2)
        mean_facecolor = DNA_METRIC_COLOR if marker == "o" else "white"
        axis.scatter(x, means, s=26, marker=marker, facecolor=mean_facecolor, edgecolor="black", linewidth=0.75, zorder=4)
        for index, values in enumerate(values_array):
            axis.scatter(
                index + replicate_offsets(len(values), 0.075),
                values,
                s=18,
                marker=marker,
                facecolor="white",
                edgecolor=DNA_METRIC_COLOR,
                linewidth=0.7,
                zorder=5,
            )
        axis.set(ylabel=ylabel, ylim=ylim, yticks=yticks)
        axis.yaxis.label.set_color(color)
        axis.tick_params(axis="y", colors=color, labelsize=7.0)
        axis.legend(
            handles=[
                Line2D(
                    [0], [0], color=color, ls=linestyle, marker=marker,
                    markerfacecolor=mean_facecolor, markeredgecolor="black",
                    markersize=4.5, label=legend_label,
                ),
            ],
            loc=legend_loc,
            bbox_to_anchor=legend_anchor,
            prop=FontProperties(family=FONT, size=7.1),
            frameon=False,
            borderaxespad=0,
            handlelength=1.4,
            handletextpad=0.4,
        )
    ax.spines["left"].set_color("black")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax_right = axes[1][0]
    ax_right.spines["right"].set_color("black")
    ax_right.spines["right"].set_visible(True)
    ax_right.spines["top"].set_visible(False)
    ax_right.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.set_xticks(range(len(DNA_CONFORMATION_SYSTEMS)), DNA_CONFORMATION_LABELS)
    ax.set_xlim(-0.45, len(DNA_CONFORMATION_SYSTEMS) - 0.55)
    ax.tick_params(axis="x", labelsize=7.0, pad=1.0)
    draw_panel_label(ax, "D", x=-0.17)


def plot_figure2(tables: dict[str, pd.DataFrame], out: Path) -> None:
    fig = plt.figure(figsize=(7.20, 4.95), constrained_layout=False)
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.15, 1],
        left=0.085,
        right=0.93,
        bottom=0.13,
        top=0.97,
        hspace=0.35,
    )
    upper_metrics = outer[0, 0].subgridspec(1, 2, wspace=0.35)
    lower_metrics = outer[1, 0].subgridspec(1, 2, wspace=0.35)
    axes = [
        fig.add_subplot(upper_metrics[0, 0]),
        fig.add_subplot(lower_metrics[0, 0]),
        fig.add_subplot(lower_metrics[0, 1]),
    ]
    partner_rows = upper_metrics[0, 1].subgridspec(2, 1, hspace=0.14)
    med1_partner_ax = fig.add_subplot(partner_rows[0, 0])
    oct4_partner_ax = fig.add_subplot(partner_rows[1, 0], sharex=med1_partner_ax)

    pure_med1 = tables["pure_med1_repeat"]
    m142_d0 = pure_med1[pure_med1["system"] == "M50O0_142mM"].set_index("replicate").reindex(base.REPEATS)
    m142_d1 = pure_med1[pure_med1["system"] == "M50O0D1_142mM"].set_index("replicate").reindex(base.REPEATS)

    paired = tables["balanced_paired"].copy()
    paired_142 = [
        {
            "comparison": "pure MED1 (142 mM)",
            "replicate": rep,
            "cutoff_nm": base.PRIMARY_CUTOFF_NM,
            "metric": "largest_cluster_fraction",
            "without_DNA": float(m142_d0.loc[rep, "direct_lcc_frac"]),
            "with_DNA": float(m142_d1.loc[rep, "direct_lcc_frac"]),
        }
        for rep in base.REPEATS
    ]
    paired = pd.concat([paired, pd.DataFrame(paired_142)], ignore_index=True)

    frame_repeat_ext = tables["balanced_frame_repeat"].copy()
    frame_142_rows = []
    for sys_name, df_src in [("M50O0_142mM", m142_d0), ("M50O0D1_142mM", m142_d1)]:
        for rep in base.REPEATS:
            frame_142_rows.append(
                {
                    "system": sys_name,
                    "replicate": rep,
                    "MED1_protein_mean_degree": float(df_src.loc[rep, "deg_MED1"]),
                    "OCT4_protein_mean_degree": np.nan,
                }
            )
    frame_repeat_ext = pd.concat([frame_repeat_ext, pd.DataFrame(frame_142_rows)], ignore_index=True)

    mech_repeat_ext = tables["mechanism_repeat"].copy()
    mech_142_rows = [
        {
            "system": "M50O0D1_142mM",
            "replicate": rep,
            "DNA_direct_physical_fraction": float(m142_d1.loc[rep, "direct_frac"]),
            "DNA_second_physical_fraction": float(m142_d1.loc[rep, "second_frac"]),
            "DNA_third_plus_physical_fraction": float(m142_d1.loc[rep, "third_plus_frac"]),
        }
        for rep in base.REPEATS
    ]
    mech_repeat_ext = pd.concat([mech_repeat_ext, pd.DataFrame(mech_142_rows)], ignore_index=True)

    dna_conf_ext = tables["DNA_conformation_with_D1_by_replicate"].copy()
    dna_142_rows = [
        {
            "system": "M50O0D1_142mM",
            "replicate": rep,
            "DNA_Rg_nm": float(m142_d1.loc[rep, "dna_rg_nm"]),
            "DNA_Ree_nm": float(m142_d1.loc[rep, "dna_e2e_nm"]),
        }
        for rep in base.REPEATS
    ]
    dna_conf_ext = pd.concat([dna_conf_ext, pd.DataFrame(dna_142_rows)], ignore_index=True)

    plot_paired_dna_bars(axes[0], paired, "largest_cluster_fraction", "LCC fraction", (0, 1.06), "A")
    axes[0].set_yticks(np.linspace(0, 1, 5))
    plot_partner_species_rows(
        med1_partner_ax,
        oct4_partner_ax,
        frame_repeat_ext,
    )
    styled_legend(
        axes[0],
        handles=[
            Patch(facecolor=to_rgba(FIG2_CONDITION_COLORS["without_DNA"], 0.90), edgecolor="black", linewidth=1.05, label="−DNA"),
            Patch(facecolor=to_rgba(FIG2_CONDITION_COLORS["with_DNA"], 0.90), edgecolor="black", linewidth=1.05, label="+DNA"),
        ],
        loc="upper left",
        ncols=2,
        prop=FontProperties(family=FONT, size=7.0, weight="normal"),
        handlelength=1.2,
        handletextpad=0.35,
    )
    plot_dna_association_bars(axes[1], mech_repeat_ext)
    plot_dna_rg_line(axes[2], dna_conf_ext)
    dna_right_ax = fig.axes[-1]
    dna_right_ax.set_ylabel("DNA end-to-end\ndistance (nm)")
    apply_reference_typography(fig)
    for ax_x in [axes[0], oct4_partner_ax, axes[1], axes[2]]:
        ax_x.tick_params(axis="x", labelsize=7.2)
    pack_figure_columns(fig, [[axes[0]], [med1_partner_ax, oct4_partner_ax]], [1, 1], gap_pt=18)
    pack_figure_columns(fig, [[axes[1]], [axes[2], dna_right_ax]], [1, 1], gap_pt=18)
    pack_figure_rows(
        fig,
        [[axes[0], med1_partner_ax, oct4_partner_ax], [axes[1], axes[2], dna_right_ax]],
        gap_pt=14,
        resize=True,
    )
    base.save_figure(fig, out / "fig2_DNA_addition_network_response")


def plot_figure3(tables: dict[str, pd.DataFrame], out: Path) -> pd.DataFrame:
    fig = plt.figure(figsize=(7.20, 5.05), constrained_layout=False)
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[0.84, 1.24],
        left=0.055,
        right=0.995,
        bottom=0.055,
        top=0.975,
        hspace=0.08,
    )
    top = outer[0, 0].subgridspec(
        1,
        3,
        width_ratios=[1.46, 1.06, 0.98],
        wspace=0.40,
    )
    radial_rows = top[0, 0].subgridspec(2, 1, hspace=0.14, height_ratios=[0.90, 1.10])
    g_ax = fig.add_subplot(radial_rows[0, 0])
    f_ax = fig.add_subplot(radial_rows[1, 0], sharex=g_ax)

    profiles = tables["r1_1_profiles"]
    pure_flink = tables["pure_med1_flink"]
    pure_med1_rep = tables["pure_med1_repeat"]

    # Top of A: accessible-volume-normalized species enrichment g_all(r) (all residues)
    for system, ls in [("M10O90D1", "-"), ("M20O80D1", "--")]:
        sub = profiles[(profiles["system"] == system) & (profiles["r_center_nm"] >= 1.5) & (profiles["r_center_nm"] <= 39.5)].sort_values("r_center_nm")
        r = sub["r_center_nm"].to_numpy(float)
        for sp, color in [("OCT4", base.COLORS["OCT4"]), ("MED1", base.COLORS["MED1"])]:
            mean = sub[f"{sp}_all_enrichment_mean"].to_numpy(float)
            sd = sub[f"{sp}_all_enrichment_sd"].to_numpy(float)
            g_ax.plot(r, mean, color=color, lw=1.35, ls=ls, zorder=3)
            if ls == "-":
                g_ax.fill_between(r, np.maximum(mean - sd, 1e-2), mean + sd, color=color, alpha=0.14, lw=0, zorder=1)
    g_ax.axhline(1.0, color="#888888", lw=0.75, ls=":", zorder=0)
    g_ax.set_yscale("log")
    g_ax.set(ylabel=r"$g_{\mathrm{all}}(r)$", xlim=(0, 40), ylim=(0.45, 58.0), yticks=[1, 10])
    g_ax.set_yticklabels(["1", "10"])
    g_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    g_ax.spines["top"].set_visible(False)
    g_ax.spines["right"].set_visible(False)
    styled_legend(
        g_ax,
        handles=[
            Line2D([0], [0], color=base.COLORS["OCT4"], lw=1.35, ls="-", label="OCT4 (10%)"),
            Line2D([0], [0], color=base.COLORS["MED1"], lw=1.35, ls="-", label="MED1 (10%)"),
            Line2D([0], [0], color=base.COLORS["OCT4"], lw=1.35, ls="--", label="OCT4 (20%)"),
            Line2D([0], [0], color=base.COLORS["MED1"], lw=1.35, ls="--", label="MED1 (20%)"),
        ],
        loc="upper right",
        bbox_to_anchor=(1.0, 1.05),
        ncols=2,
        columnspacing=0.55,
        handlelength=1.10,
        handletextpad=0.28,
        labelspacing=0.14,
        borderaxespad=0.05,
        prop=FontProperties(family=FONT, size=6.2, weight="normal"),
    )
    draw_panel_label(g_ax, "A", x=-0.19)

    # Bottom of A: DNA-linked residue fraction f_linked(r) across compositions
    flink_specs = [
        ("M0O100D1", ALL_DNA_COLORS[0], "-", "OCT4-only"),
        ("M10O90D1", ALL_DNA_COLORS[1], "-", "10% MED1"),
        ("M20O80D1", ALL_DNA_COLORS[2], "-", "20% MED1"),
    ]
    for system, color, ls, label in flink_specs:
        sub = profiles[(profiles["system"] == system) & (profiles["r_center_nm"] <= 39.5)].sort_values("r_center_nm")
        r = sub["r_center_nm"].to_numpy(float)
        mean = sub["ALL_f_linked_mean"].to_numpy(float)
        sd = sub["ALL_f_linked_sd"].to_numpy(float)
        f_ax.plot(r, mean, color=color, lw=1.35, ls=ls, label=label, zorder=3)
        f_ax.fill_between(r, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=color, alpha=0.14, lw=0, zorder=1)
    for system, color, ls, label in [
        ("M50O0D1_142mM", ALL_DNA_COLORS[3], "-", "MED1-only"),
    ]:
        sub = pure_flink[(pure_flink["system"] == system) & (pure_flink["r_nm"] <= 39.5)].sort_values("r_nm")
        r = sub["r_nm"].to_numpy(float)
        mean = sub["f_linked_mean"].to_numpy(float)
        sd = sub["f_linked_sd"].to_numpy(float)
        f_ax.plot(r, mean, color=color, lw=1.35, ls=ls, label=label, zorder=3)
        f_ax.fill_between(r, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=color, alpha=0.14, lw=0, zorder=1)
    f_ax.set(
        xlabel="Nearest-DNA distance (nm)",
        ylabel=r"$f_{\mathrm{linked}}(r)$",
        xlim=(0, 40),
        ylim=(-0.03, 1.07),
        yticks=[0.0, 0.5, 1.0],
    )
    f_ax.spines["top"].set_visible(False)
    f_ax.spines["right"].set_visible(False)
    styled_legend(
        f_ax,
        loc="lower left",
        bbox_to_anchor=(0.01, -0.02),
        ncols=1,
        handlelength=1.0,
        handletextpad=0.25,
        labelspacing=0.08,
        borderaxespad=0.10,
        prop=FontProperties(family=FONT, size=6.2, weight="normal"),
    )

    q90_ax = fig.add_subplot(top[0, 1])
    extension_repeat = tables["mechanism_repeat"]
    m142_d1_rep = pure_med1_rep[pure_med1_rep["system"] == "M50O0D1_142mM"].set_index("replicate").reindex(base.REPEATS)
    q90_means = []
    for index, (system, color) in enumerate(zip(ALL_DNA_SYSTEMS, ALL_DNA_COLORS)):
        if system == "M50O0D1_142mM":
            values = m142_d1_rep["MED1_linked_d90"].to_numpy(float)
        else:
            sub = extension_repeat[extension_repeat["system"] == system].set_index("replicate").reindex(base.REPEATS)
            values = sub["DNA_linked_bead_all_q90_nm"].to_numpy(float)
        q90_means.append(float(values.mean()))
        q90_ax.scatter(index + replicate_offsets(3, 0.05), values, s=21, facecolor="white", edgecolor=color, marker="o", linewidth=0.75, zorder=6)
        draw_mean_sd(q90_ax, index, values, color, marker="o")
    q90_ax.plot(range(len(ALL_DNA_SYSTEMS)), q90_means, color="#333333", lw=1.05, zorder=1)
    q90_ax.set_xticks(range(len(ALL_DNA_LABELS)), ALL_DNA_LABELS)
    q90_ax.tick_params(axis="x", labelsize=7.2)
    q90_ax.set(ylabel=r"$d_{90}$ from DNA (nm)", ylim=(10, 46.5), xlim=(-0.45, len(ALL_DNA_LABELS) - 0.55))
    draw_panel_label(q90_ax, "B", x=-0.19)

    species_q90_ax = fig.add_subplot(top[0, 2])
    mixed_systems = ["M10O90D1", "M20O80D1"]
    mixed_labels = ["10%\nMED1", "20%\nMED1"]
    for index, (system, color) in enumerate(zip(mixed_systems, ALL_DNA_COLORS[1:3])):
        sub = extension_repeat[extension_repeat["system"] == system].set_index("replicate").reindex(base.REPEATS)
        for offset, protein_type, marker in [
            (-0.10, "OCT4", "^"),
            (0.10, "MED1", "s"),
        ]:
            values = sub[f"DNA_linked_bead_{protein_type}_q90_nm"].to_numpy(float)
            species_q90_ax.scatter(index + offset + replicate_offsets(3, 0.02), values, s=20, facecolor="white", edgecolor=color, marker=marker, linewidth=0.75, zorder=6)
            draw_mean_sd(species_q90_ax, index + offset, values, color, marker=marker)
    species_q90_ax.set_xticks(range(len(mixed_labels)), mixed_labels)
    species_q90_ax.set(ylabel=r"$d_{90}$ from DNA (nm)", ylim=(17, 42.5), xlim=(-0.45, 1.45))
    styled_legend(
        species_q90_ax,
        handles=[
            Line2D([0], [0], marker="^", color="none", markeredgecolor="black", markerfacecolor="white", label="OCT4 beads"),
            Line2D([0], [0], marker="s", color="none", markeredgecolor="black", markerfacecolor="white", label="MED1 beads"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.02, 0.995),
        handlelength=1.0,
        handletextpad=0.30,
        labelspacing=0.18,
    )
    draw_panel_label(species_q90_ax, "C", x=-0.22)

    structure = outer[1, 0].subgridspec(1, 4, wspace=0.045)
    extension_frame = tables["mechanism_framewise"]
    manifest = tables["trajectory_manifest"]
    sel_142 = json.loads(SELECTED_142MM_JSON.read_text(encoding="utf-8"))
    selected_rows = []
    snapshot_axes = []
    snapshot_systems = ["M0O100D1", "M10O90D1", "M20O80D1", "M50O0D1_142mM"]
    snapshot_labels = [
        "OCT4-only +DNA",
        "10% MED1 +DNA",
        "20% MED1 +DNA",
        "MED1-only +DNA",
    ]
    common_half_span = max(
        float(
            manifest.loc[
                manifest["system"].isin(snapshot_systems[:3]), "box_nm"
            ].max()
        )
        / 2,
        97.482739 / 2.0,
    )
    for index, (system, label) in enumerate(zip(snapshot_systems, snapshot_labels)):
        if system == "M50O0D1_142mM":
            srow = sel_142["M50O0D1_142mM"]
            selected_rows.append(dict(srow))
            rep_name = str(srow["replicate"])
            frame_idx = int(srow["frame"])
            d90_val = float(srow["DNA_linked_bead_all_q90_nm"])
            task = base.Task(
                system="M50O0D1_142mM",
                replicate=rep_name,
                n_med1=50,
                n_oct4=0,
                n_dna=1,
                med1_fragments=1,
                box_nm=97.482739,
                path=REV_TASKS_DIR / rep_name / "M50O0D1_142mM",
            )
            snapshot = base.build_spatial_snapshot(task, frame_idx, mode="DNA_linked_component")
        else:
            row = select_radial_snapshot(extension_frame, system)
            selected_rows.append(row.to_dict())
            d90_val = float(row["DNA_linked_bead_all_q90_nm"])
            task = base.get_task(manifest, system, str(row["replicate"]))
            snapshot = base.build_spatial_snapshot(task, int(row["frame"]), mode="DNA_linked_component")
        ax = fig.add_subplot(structure[0, index])
        snapshot_axes.append(ax)
        base.draw_spatial_snapshot(
            ax,
            snapshot,
            common_half_span,
            show_scale_bar=index == 0,
        )
        draw_projected_d90_contour(
            ax,
            snapshot,
            d90_val,
            show_key=index == 0,
            key_label="Projected contour",
        )
        ax.set_title("")
        ax.text(
            0.03,
            0.965,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.0},
            zorder=6,
        )
        if index == 0:
            draw_panel_label(ax, "D", y=1.01, align_x_fig=0.015)
    apply_reference_typography(fig)
    q90_ax.tick_params(axis="x", labelsize=7.2)
    for leg, sz in [
        (g_ax.get_legend(), 6.2),
        (f_ax.get_legend(), 6.2),
        (species_q90_ax.get_legend(), 7.0),
    ]:
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(sz)
    pack_figure_columns(fig, [[g_ax, f_ax], [q90_ax], [species_q90_ax]], [1.46, 1.06, 0.98])
    pack_figure_rows(fig, [[g_ax, f_ax, q90_ax, species_q90_ax], snapshot_axes], gap_pt=14, resize=True)
    base.save_figure(fig, out / "fig3_DNA_centered_spatial_reach")
    return pd.DataFrame(selected_rows)


def draw_split2_med1_inset(ax: plt.Axes) -> None:
    """Draw the MED1 domain bar with all three single-bond cleavage sites (518, 807, 1171)."""
    from matplotlib.patches import Rectangle

    length = base.MED1_LENGTH
    ax.set(xlim=(-30, length + 30), ylim=(0.0, 1.20))
    ax.axis("off")
    ax.add_patch(
        Rectangle((0, 0.35), length, 0.28, facecolor="#E6E6E6", edgecolor="#666666", lw=0.55)
    )
    for (start, stop), color in zip(legacy.MED1_NATIVE_REGIONS, MED1_REGION_COLORS):
        ax.add_patch(
            Rectangle((start - 1, 0.35), stop - start + 1, 0.28, facecolor=color, edgecolor="none")
        )
    ax.text(
        length / 2,
        0.99,
        "MED1 cleavage sites",
        ha="center",
        va="bottom",
        fontsize=6.4,
        fontweight="bold",
        color="#333333",
    )
    for cut_pos, cut_color in zip([518, 807, 1171], SPLIT4_COLORS[1:]):
        ax.add_patch(
            Rectangle((cut_pos - 16, 0.31), 32, 0.36, facecolor="white", edgecolor="none", zorder=4)
        )
        ax.annotate(
            "",
            (cut_pos, 0.67),
            (cut_pos, 0.93),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 0.85,
                "mutation_scale": 5.2,
                "shrinkA": 0,
                "shrinkB": 0,
                "color": cut_color,
            },
            zorder=5,
        )
        ax.text(
            cut_pos,
            0.24,
            str(cut_pos),
            ha="center",
            va="top",
            fontsize=6.0,
            color=cut_color,
            fontweight="bold",
        )


def plot_split_radial_profiles(
    g_ax: plt.Axes,
    f_ax: plt.Axes,
    r1_1_profiles: pd.DataFrame,
    extra_profiles: pd.DataFrame,
    r1_4_flink: pd.DataFrame,
) -> None:
    """Compare volume-normalized all-residue g_all(r) and DNA-linked f_linked(r) across Full & 3 Split-2 cuts."""
    for system, label, color, ls in zip(
        SPLIT4_SYSTEMS, SPLIT4_SHORT_LABELS, SPLIT4_COLORS, SPLIT4_LINESTYLES
    ):
        src_g = extra_profiles if system in ("M10O90D1-S2_c518", "M10O90D1-S2_c1171") else r1_1_profiles
        sub_g = src_g[
            (src_g["system"] == system)
            & (src_g["r_center_nm"] >= 1.5)
            & (src_g["r_center_nm"] <= 39.5)
        ].sort_values("r_center_nm")
        r_g = sub_g["r_center_nm"].to_numpy(float)
        g_mean = sub_g["ALL_all_enrichment_mean"].to_numpy(float)
        g_sd = sub_g["ALL_all_enrichment_sd"].to_numpy(float)
        g_ax.plot(r_g, g_mean, color=color, linestyle=ls, lw=1.35, label=label, zorder=3)
        if system == "M10O90D1":
            g_ax.fill_between(
                r_g,
                np.maximum(g_mean - g_sd, 1e-2),
                g_mean + g_sd,
                color=color,
                alpha=0.14,
                lw=0,
                zorder=1,
            )

        sub_f = r1_4_flink[
            (r1_4_flink["system"] == system)
            & (r1_4_flink["species"] == "ALL")
            & (r1_4_flink["r_nm"] <= 39.5)
        ].sort_values("r_nm")
        r_f = sub_f["r_nm"].to_numpy(float)
        f_mean = sub_f["f_linked_mean"].to_numpy(float)
        f_sd = sub_f["f_linked_sd"].to_numpy(float)
        f_ax.plot(r_f, f_mean, color=color, linestyle=ls, lw=1.35, label=label, zorder=3)
        f_ax.fill_between(
            r_f,
            np.clip(f_mean - f_sd, 0, 1),
            np.clip(f_mean + f_sd, 0, 1),
            color=color,
            alpha=0.12,
            lw=0,
            zorder=1,
        )

    g_ax.axhline(1.0, color="#888888", lw=0.75, ls=":", zorder=0)
    g_ax.set_yscale("log")
    g_ax.set(ylabel=r"$g_{\mathrm{all}}(r)$", xlim=(0, 40), ylim=(0.5, 55.0), yticks=[1, 10])
    g_ax.set_yticklabels(["1", "10"])
    g_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    g_ax.spines["top"].set_visible(False)
    g_ax.spines["right"].set_visible(False)
    styled_legend(
        g_ax,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.05),
        ncols=2,
        columnspacing=0.55,
        handlelength=1.15,
        handletextpad=0.28,
        labelspacing=0.14,
        borderaxespad=0.05,
        prop=FontProperties(family=FONT, size=6.2, weight="normal"),
    )
    draw_panel_label(g_ax, "B", x=-0.19)

    f_ax.set(
        xlabel="Nearest-DNA distance (nm)",
        ylabel=r"$f_{\mathrm{linked}}(r)$",
        xlim=(0, 40),
        ylim=(-0.03, 1.07),
        yticks=[0.0, 0.5, 1.0],
    )
    f_ax.spines["top"].set_visible(False)
    f_ax.spines["right"].set_visible(False)


def plot_split_neighbor_counts(
    ax: plt.Axes,
    layers_repeat: pd.DataFrame,
) -> None:
    """Compare absolute direct, second, and third-plus neighbor counts across Full and all 3 Split-2 cuts."""
    metrics = ["direct_all_n", "second_all_n", "third_plus_all_n"]
    offsets = [-0.285, -0.095, 0.095, 0.285]
    bar_w = 0.175
    for index, metric in enumerate(metrics):
        for s_idx, (system, color, offset) in enumerate(zip(SPLIT4_SYSTEMS, SPLIT4_COLORS, offsets)):
            values = (
                layers_repeat[layers_repeat["system"] == system]
                .set_index("replicate")
                .reindex(base.REPEATS)[metric]
                .to_numpy(float)
            )
            mean = float(values.mean())
            sd = float(values.std(ddof=1))
            x_pos = index + offset
            ax.bar(
                x_pos,
                mean,
                width=bar_w,
                color=to_rgba(color, 0.88),
                edgecolor="black",
                linewidth=0.75,
                zorder=2,
            )
            ax.errorbar(
                x_pos,
                mean,
                yerr=sd,
                fmt="none",
                ecolor="black",
                elinewidth=0.75,
                capsize=1.8,
                capthick=0.75,
                zorder=4,
            )
            ax.scatter(
                x_pos + replicate_offsets(len(values), 0.032),
                values,
                s=11,
                facecolor="white",
                edgecolor="black",
                linewidth=0.60,
                zorder=6,
            )
    ax.set_xticks(range(3), ["direct", "2nd", "3rd+"])
    ax.set(
        ylabel="Protein chains per frame",
        ylim=(0, 43.0),
        xlim=(-0.52, 2.52),
    )
    ax.tick_params(axis="x", labelsize=7.2)
    styled_legend(
        ax,
        handles=[
            Patch(
                facecolor=to_rgba(color, 0.88),
                edgecolor="black",
                linewidth=0.75,
                label=label,
            )
            for color, label in zip(SPLIT4_COLORS, SPLIT4_SHORT_LABELS)
        ],
        loc="upper left",
        bbox_to_anchor=(0.33, 0.58),
        ncols=2,
        columnspacing=0.55,
        handlelength=0.95,
        handletextpad=0.28,
        labelspacing=0.16,
        borderaxespad=0.0,
        prop=FontProperties(family=FONT, size=6.2, weight="normal"),
    )
    inset = ax.inset_axes([0.33, 0.65, 0.66, 0.30], zorder=8)
    draw_split2_med1_inset(inset)
    draw_panel_label(ax, "A", x=-0.17)


def plot_split_d90(ax: plt.Axes, layers_repeat: pd.DataFrame) -> None:
    """Compare all-protein vs DNA-linked d90 across Full and all 3 Split-2 cuts."""
    all_means = []
    linked_means = []
    for index, (system, color) in enumerate(zip(SPLIT4_SYSTEMS, SPLIT4_COLORS)):
        sub = (
            layers_repeat[layers_repeat["system"] == system]
            .set_index("replicate")
            .reindex(base.REPEATS)
        )
        all_vals = sub["ALL_all_d90"].to_numpy(float)
        linked_vals = sub["ALL_linked_d90"].to_numpy(float)
        all_means.append(float(all_vals.mean()))
        linked_means.append(float(linked_vals.mean()))

        ax.scatter(
            index + replicate_offsets(len(all_vals), 0.06),
            all_vals,
            s=18,
            facecolor="white",
            edgecolor=REF_311_COLOR,
            marker="s",
            linewidth=0.75,
            zorder=6,
        )
        draw_mean_sd(ax, index, all_vals, REF_311_COLOR, marker="s", zorder=4)

        ax.scatter(
            index + replicate_offsets(len(linked_vals), 0.06),
            linked_vals,
            s=18,
            facecolor="white",
            edgecolor=color,
            marker="o",
            linewidth=0.75,
            zorder=6,
        )
        draw_mean_sd(ax, index, linked_vals, color, marker="o", zorder=4)

    xs = np.arange(len(SPLIT4_SYSTEMS))
    ax.plot(xs, all_means, color=REF_311_COLOR, lw=1.05, ls=":", zorder=1)
    ax.plot(xs, linked_means, color="#222222", lw=1.10, ls="-", zorder=1)

    ax.set_xticks(xs, SPLIT4_TICK_LABELS)
    ax.set(ylabel=r"$d_{90}$ from DNA (nm)", ylim=(13.5, 45.5), xlim=(-0.48, 3.48))
    ax.tick_params(axis="x", labelsize=7.2)
    styled_legend(
        ax,
        handles=[
            Line2D(
                [0], [0],
                color=REF_311_COLOR,
                ls=":",
                marker="s",
                markerfacecolor="white",
                markeredgecolor=REF_311_COLOR,
                markeredgewidth=0.95,
                markersize=4.3,
                label="All protein",
            ),
            Line2D(
                [0], [0],
                color="#222222",
                ls="-",
                marker="o",
                markerfacecolor="white",
                markeredgecolor="#222222",
                markeredgewidth=0.95,
                markersize=4.3,
                label="DNA-linked",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        handlelength=1.15,
        handletextpad=0.30,
        labelspacing=0.16,
        prop=FontProperties(family=FONT, size=6.6, weight="normal"),
    )
    draw_panel_label(ax, "C", x=-0.22)


def plot_figure4(tables: dict[str, pd.DataFrame], out: Path) -> pd.DataFrame:
    fig = plt.figure(figsize=(7.20, 5.05), constrained_layout=False)
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[0.84, 1.24],
        left=0.055,
        right=0.995,
        bottom=0.055,
        top=0.975,
        hspace=0.08,
    )
    data_grid = outer[0, 0].subgridspec(
        1,
        3,
        width_ratios=[1.30, 1.24, 1.12],
        wspace=0.40,
    )
    layers_repeat = tables["r1_4_layers_repeat"]
    ax_a = fig.add_subplot(data_grid[0, 0])
    radial_rows = data_grid[0, 1].subgridspec(2, 1, hspace=0.14, height_ratios=[0.96, 1.04])
    ax_b_top = fig.add_subplot(radial_rows[0, 0])
    ax_b_bot = fig.add_subplot(radial_rows[1, 0], sharex=ax_b_top)
    ax_c = fig.add_subplot(data_grid[0, 2])
    plot_split_neighbor_counts(ax_a, layers_repeat)
    plot_split_radial_profiles(
        ax_b_top,
        ax_b_bot,
        tables["r1_1_profiles"],
        tables["split_extra_profiles"],
        tables["r1_4_flink"],
    )
    plot_split_d90(ax_c, layers_repeat)

    structure = outer[1, 0].subgridspec(1, 4, wspace=0.045)
    matched = select_matched_mechanism_snapshot(tables["mechanism_framewise"])
    full_row = matched[matched["system"] == "M10O90D1"].iloc[0]
    s807_row = matched[matched["system"] == "M10O90D1-S2"].iloc[0]
    sel_split = json.loads(SELECTED_SPLIT_JSON.read_text(encoding="utf-8"))
    manifest = tables["trajectory_manifest"]
    snapshot_axes = []
    selected_rows = []
    common_half_span = max(
        float(manifest.loc[manifest["system"].isin(SPLIT_D1[:2]), "box_nm"].max()) / 2.0,
        41.5,
    )
    snap_specs = [
        ("M10O90D1", "Full", "orig", full_row),
        ("M10O90D1-S2_c518", "S2(518)", "rev", sel_split["M10O90D1-S2_c518"]),
        ("M10O90D1-S2", "S2(807)", "orig", s807_row),
        ("M10O90D1-S2_c1171", "S2(1171)", "rev", sel_split["M10O90D1-S2_c1171"]),
    ]
    for index, (system, label, src, row_obj) in enumerate(snap_specs):
        if src == "orig":
            selected_rows.append(row_obj.to_dict())
            rep_name = str(row_obj["replicate"])
            frame_idx = int(row_obj["frame"])
            d90_val = float(row_obj["DNA_linked_bead_all_q90_nm"])
            task = base.get_task(manifest, system, rep_name)
        else:
            selected_rows.append(dict(row_obj))
            rep_name = str(row_obj["replicate"])
            frame_idx = int(row_obj["frame"])
            d90_val = float(row_obj["DNA_linked_bead_all_q90_nm"])
            task = base.Task(
                system=system,
                replicate=rep_name,
                n_med1=10,
                n_oct4=90,
                n_dna=1,
                med1_fragments=2,
                box_nm=82.668,
                path=REV_TASKS_DIR / rep_name / system,
            )
        snapshot = base.build_spatial_snapshot(
            task,
            frame_idx,
            mode="DNA_linked_component",
        )
        ax = fig.add_subplot(structure[0, index])
        snapshot_axes.append(ax)
        base.draw_spatial_snapshot(
            ax,
            snapshot,
            common_half_span,
            show_scale_bar=index == 0,
        )
        draw_projected_d90_contour(
            ax,
            snapshot,
            d90_val,
            show_key=index == 0,
            key_label="Projected contour",
        )
        ax.set_title("")
        ax.text(
            0.03,
            0.965,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.0},
            zorder=6,
        )
        if index == 0:
            draw_panel_label(ax, "D", y=1.01, align_x_fig=0.015)

    apply_reference_typography(fig)
    ax_a.tick_params(axis="x", labelsize=7.2)
    ax_c.tick_params(axis="x", labelsize=7.0)
    for leg, sz in [
        (ax_a.get_legend(), 6.2),
        (ax_b_top.get_legend(), 6.2),
        (ax_c.get_legend(), 6.6),
    ]:
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(sz)
    pack_figure_columns(fig, [[ax_a], [ax_b_top, ax_b_bot], [ax_c]], [1.30, 1.24, 1.12])
    pack_figure_rows(fig, [[ax_a, ax_b_top, ax_b_bot, ax_c], snapshot_axes], gap_pt=14, resize=True)
    base.save_figure(fig, out / "fig4_MED1_chain_continuity")
    return pd.DataFrame(selected_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", type=int, default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="DCDReader currently makes independent timesteps")
    warnings.filterwarnings("ignore", message="Unknown element .*", category=UserWarning)
    tables = load_tables()
    out = MAIN_FIGURES
    out.mkdir(parents=True, exist_ok=True)
    base.configure_style()
    selections = []
    if 1 in args.figures:
        plot_figure1(tables, out)
    if 2 in args.figures:
        plot_figure2(tables, out)
    if 3 in args.figures:
        fig3_selection = plot_figure3(tables, out)
        copy = fig3_selection.copy()
        copy.insert(0, "figure", "Fig3")
        selections.append(copy)
    if 4 in args.figures:
        fig4_selection = plot_figure4(tables, out)
        copy = fig4_selection.copy()
        copy.insert(0, "figure", "Fig4")
        selections.append(copy)
    if selections:
        selection_table = pd.concat(selections, ignore_index=True, sort=False)
        if "frame" in selection_table:
            selection_table["frame"] = pd.to_numeric(
                selection_table["frame"], errors="coerce"
            ).astype("Int64")
        selection_table.to_csv(OUTPUT / "reframed_main_snapshot_selection.csv", index=False)
    print(f"Wrote main figures {args.figures} to {out}")


if __name__ == "__main__":
    main()
