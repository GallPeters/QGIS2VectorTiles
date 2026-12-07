"""
flattened_rule.py

FlattenedRule — shared data-transfer object (dataclass) that carries a
flattened QGIS rule together with its source layer and export dataset path.
Imported by RulesFlattener, RulesExporter, and TilesStyler.
"""

from dataclasses import dataclass
from typing import Optional, Union

from qgis.core import (
    QgsPalLayerSettings, QgsRuleBasedRenderer, QgsRuleBasedLabeling, QgsSymbolLayer, QgsVectorLayer,
)

from .config import _FIELD_PREFIX

# Marker line placements exported as points ("p" rule attribute): one rule
# per placement, its markers drawn at the points.
MARKER_FIRST_VERTEX = 1
MARKER_LAST_VERTEX = 2
MARKER_CENTRAL_POINT = 3
MARKER_ALL_VERTICES = 4
MARKER_INNER_VERTICES = 5
MARKER_SEGMENT_CENTERS = 6

# An outline line layer made from an offset fill (RulesFlattener) carries
# the fill's offset, as JSON, in an inactive data-defined property of this
# key (a fill colour, which a line never reads; inactive, so not exported
# as a field): the style converter draws the outline translated by it, as
# the fill. Its id would be simpler, but QGIS gives symbol layers new ids.
OFFSET_PROPERTY = QgsSymbolLayer.Property.PropertyFillColor

# A layer drawn as a heatmap becomes one rule whose (placeholder) marker
# carries the heatmap's settings, as JSON, in an inactive data-defined
# property of this key (its shape name, which the placeholder never reads);
# its size property, when active, is the weight. The style converter draws
# it as a MapLibre heatmap layer.
HEATMAP_PROPERTY = QgsSymbolLayer.Property.PropertyName

# A point cluster renderer becomes its own rules, for the points drawn
# alone, plus one drawing every point with the cluster symbol, whose symbol
# layers carry the clustering distance, as JSON, in an inactive
# data-defined property of this key (its "enabled", which a rule's symbol
# layers never read inactive). The tiles then hold, per zoom level, one point
# per cluster and the points left alone (GDALTilesGenerator).
CLUSTER_PROPERTY = QgsSymbolLayer.Property.PropertyLayerEnabled
# A point displacement renderer's own label rule (its label attribute)
# carries the displacement settings, as JSON, in an inactive data-defined
# property of this key (whether to draw its callout: it has none).
DISPLACEMENT_LABEL_PROPERTY = QgsPalLayerSettings.Property.CalloutDraw
# The number of points in a cluster, in the tiles.
CLUSTER_SIZE_FIELD = f"{_FIELD_PREFIX}_cluster_size"
# The radius (screen pixels) of a displaced group's circle, in the tiles.
DISPLACEMENT_RADIUS_FIELD = f"{_FIELD_PREFIX}_displacement_radius"
# A point displacement renderer's label's anchor (the side of its point it
# is drawn on, as a MapLibre text-anchor), in the tiles.
DISPLACEMENT_ANCHOR_FIELD = f"{_FIELD_PREFIX}_displacement_anchor"

# The style's metadata key holding, by dataset, the tile layer of another
# dataset it is written into (the style converter draws both as one layer).
TILE_LAYERS_KEY = "q2vt:tile-layers"

# The zoom level a grouping renderer's points were grouped for, in the
# highest zoom's tiles, which hold one copy per zoom level shown beyond them
# (QGIS groups them again at each scale); the style draws the copy of the
# zoom level it is drawn at (group_zoom_filter).
GROUP_ZOOM_FIELD = f"{_FIELD_PREFIX}_group_zoom"


def group_sources(style_layers) -> dict:
    """The datasets of point grouping renderers, by name, from their style
    layers' metadata: a point cluster renderer's cluster symbol
    ("q2vt:cluster", the distance: role "cluster"), a point displacement
    renderer's circle, centre symbol and labels ("q2vt:displacement":
    roles "circle", "center" and "label")."""
    sources = {}
    for layer_def in style_layers:
        meta = layer_def.get("metadata") or {}
        name = layer_def.get("source-layer")
        if not name:
            continue
        if meta.get("q2vt:cluster"):
            sources[name] = {"role": "cluster", "distance": meta["q2vt:cluster"]}
        elif meta.get("q2vt:displacement"):
            sources[name] = meta["q2vt:displacement"]
    return sources


def group_of(name: str, sources: dict) -> "str | None":
    """The dataset whose points (every point of the layer) group a
    dataset's: a cluster's or a displacement's circle or centre symbol
    dataset, for itself, its layer's labels of the displacement renderer
    and its layer's other point datasets (its points, alone or moved);
    else None."""
    import re  # pylint: disable=import-outside-toplevel

    def part(pattern: str, dataset: str) -> str:
        match = re.match(pattern, dataset)
        return match.group(1) if match else dataset
    groups = [g for g, meta in sources.items() if meta.get("role") != "label"]
    if name in groups:
        return name
    if name in sources:  # A displacement renderer's labels.
        return next((g for g in groups if part(r"(l\d+)t", g) == part(r"(l\d+)t", name)), None)
    if re.search(r"t00\w*c00", name):  # The layer's points.
        return next((g for g in groups if part(r"(l\d+t\d\d)", g) == part(r"(l\d+t\d\d)", name)), None)
    return None


def group_zoom_filter(top_zoom: int, last_zoom: int) -> list:
    """A grouped layer's filter: in the tiles of ``top_zoom`` (the highest),
    the copy of its points grouped for the zoom level drawn (up to
    ``last_zoom``, the dataset's); lower tiles' points have no copies."""
    return ["any", ["!", ["has", GROUP_ZOOM_FIELD]],
            ["==", ["get", GROUP_ZOOM_FIELD], ["max", top_zoom, ["min", last_zoom, ["floor", ["zoom"]]]]]]


def _grouping_settings(symbol) -> "dict | None":
    """The point grouping settings a symbol carries (see CLUSTER_PROPERTY)."""
    import json  # pylint: disable=import-outside-toplevel
    try:
        prop = symbol.symbolLayer(0).dataDefinedProperties().property(CLUSTER_PROPERTY)
        if prop is None or prop.isActive() or not prop.staticValue():
            return None
        data = json.loads(prop.staticValue())
        return data if isinstance(data, dict) and "tolerance" in data else None
    except (AttributeError, RuntimeError, ValueError, TypeError):
        return None


def cluster_settings(symbol) -> "dict | None":
    """The clustering settings a symbol carries (see CLUSTER_PROPERTY)."""
    data = _grouping_settings(symbol)
    return data if data is not None and "role" not in data else None


def displacement_label_settings(label_settings) -> "dict | None":
    """The point displacement settings a point displacement renderer's own
    label rule carries (see DISPLACEMENT_LABEL_PROPERTY)."""
    import json  # pylint: disable=import-outside-toplevel
    try:
        prop = label_settings.dataDefinedProperties().property(DISPLACEMENT_LABEL_PROPERTY)
        if prop is None or prop.isActive() or not prop.staticValue():
            return None
        data = json.loads(prop.staticValue())
        return data if isinstance(data, dict) and data.get("role") == "label" else None
    except (AttributeError, RuntimeError, ValueError, TypeError):
        return None


def displacement_settings(symbol) -> "dict | None":
    """The point displacement settings a symbol carries: a point
    displacement renderer's centre symbol (role "center") or its circle
    (role "circle") carries them as a cluster symbol carries its own (see
    CLUSTER_PROPERTY)."""
    data = _grouping_settings(symbol)
    return data if data is not None and "role" in data else None


def pinned_field(label_field: str) -> str:
    """The dataset field flagging (1) the labels of a label text field
    placed at their data-defined position (X, Y)."""
    return label_field.replace(f"{_FIELD_PREFIX}_label", f"{_FIELD_PREFIX}_pinned", 1)


def marker_angle_field(symbol_layer_index: int) -> str:
    """The dataset field holding a marker line's per-point rotation."""
    return f"{_FIELD_PREFIX}_marker_angle_{int(symbol_layer_index):02d}"


@dataclass
class FlattenedRule:
    """A flattened rule with inherited properties from parent hierarchy."""

    rule: Union[QgsRuleBasedLabeling.Rule, QgsRuleBasedRenderer.Rule]
    layer: QgsVectorLayer
    output_dataset: Optional[str] = ""
    # In a dataset shared by rules differing by filter: this rule's number
    # (its rows' q2vt_rule value); None when the dataset is its own.
    member: Optional[int] = None
    # A label rule split by a renderer rule: that renderer rule, and the
    # label's own filter (without the renderer's). Such a label can be drawn
    # from the renderer rule's rows (see RulesExporter._attach_label).
    renderer: Optional["FlattenedRule"] = None
    label_filter: Optional[str] = None
    # A rule split into zoom bands by its @map_scale expressions: the number
    # its bands share (they may share a dataset, see RulesExporter).
    band_group: Optional[int] = None
    # A zoom band starting between two zoom levels (where its results start):
    # the zoom whose scale its @map_scale expressions stand for; None when
    # that is its first zoom level ("o").
    scale_zoom: Optional[int] = None
    # A label placed at its data-defined position: the X and Y expressions
    # (before the export rewrites the properties to read exported fields).
    label_position: Optional[tuple] = None

    def map_scale(self) -> str:
        """The scale @map_scale stands for in this rule's expressions."""
        from .zoom_levels import ZoomLevels  # pylint: disable=import-outside-toplevel
        zoom = self.scale_zoom if self.scale_zoom is not None else self.get_attr("o")
        return str(ZoomLevels.zoom_to_scale(zoom))

    def get_attr(self, char: str) -> Optional[int]:
        """Extract rule attribute from description by character prefix."""
        desc = self.rule.description()
        start = desc.find(char) + 1
        if start == 0:
            return None
        return int(desc[start : start + 2])

    def set_attr(self, char: str, value: int, geom_generator=None):
        """Set rule attribute in description."""
        value = int(value)
        new_attr = f"{char}{value:02d}"
        current = self.get_attr(char)

        desc = self.rule.description()
        if current is not None:
            old_attr = f"{char}{current:02d}"
            desc = desc.replace(old_attr, new_attr)
        else:
            desc = f"{desc}{new_attr}"

        self.rule.setDescription(desc)
        self.output_dataset = desc

        i = desc.find("s")
        if i >= 0 and geom_generator:
            self.output_dataset = self.output_dataset.replace(desc[i : i + 3], "s00")

    def get_description(self):
        """Construct rule description for labeling or renderer rule."""
        geom_desc = {0:'point', 1:'line', 2:'polygon', 3:'unknown'}
        lyr_name = f'layer: {self.layer.name() or self.layer.id()}'
        rule_type = f'type: {"symbology" if self.get_attr("t") == 0 else "labeling"}'
        rule_index = f'index: level {self.get_attr("d")} number {self.get_attr("r") + 1}'
        source_geom = geom_desc.get(self.get_attr("g"))
        target_geom = geom_desc.get(self.get_attr("c"))
        if source_geom == target_geom:
            geom_desc_str = 'conversion: none'
        else:
            geom_desc_str = f'conversion: {source_geom} to {target_geom}'
        return  "'{" + f'{lyr_name},{rule_type},{rule_index},{geom_desc_str}' + "}'"


def keeps_line_direction(layer_def: dict) -> bool:
    """Whether a style layer needs the lines of its dataset as they are,
    not joined where they touch (GDALTilesGenerator._vrt_layer_block):
    a line drawn along its direction (an offset, a pattern or a gradient,
    which joining may reverse), or symbols that do: icons along the line
    (arrows), labels placed at a point of each line, labels not kept
    upright. Labels along a line, kept upright, are drawn alike from the
    joined line (one per joined line, as QGIS's "merge connected lines")."""
    kind = layer_def.get("type")
    if kind == "line":
        paint = layer_def.get("paint", {})
        return any(paint.get(key) not in (None, 0) for key in ("line-offset", "line-pattern", "line-gradient"))
    if kind != "symbol":
        return False
    layout = layer_def.get("layout", {})
    return ("icon-image" in layout
            or layout.get("symbol-placement", "point") not in ("line", "line-center")
            or layout.get("text-keep-upright") is False)
