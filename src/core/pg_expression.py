"""
pg_expression.py

PgCompiler — translates QGIS expressions into PostgreSQL / PostGIS SQL that
computes what QGIS computes, for the live tiles (live_sql.py).

QGIS and PostgreSQL differ in many small ways: QGIS writes numbers as text
in their shortest form (1e+06), rounds halves away from zero, divides
integers into reals, compares a number with a text as numbers, takes 'abc'
as true... The SQL follows QGIS, through typed translation (every value
carries its kind) and the q2vt.* helper functions (live_sql_library.py),
which also never raise where QGIS gives NULL: an error would fail a whole
tile, where QGIS loses one value.

Anything without a faithful translation raises NotTranslatable, naming
what; the layer then stays in the static tiles.

Depends on: nothing of the plugin's (qgis.core only)
"""

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from qgis.core import (
    QgsExpression,
    QgsExpressionNode,
    QgsExpressionNodeBinaryOperator,
    QgsExpressionNodeUnaryOperator,
    QgsGeometry,
    QgsStyle,
)
from qgis.PyQt.QtCore import QDate, QDateTime, QTime
from qgis.PyQt.QtGui import QColor


class NotTranslatable(Exception):
    """An expression (or part of one) PostgreSQL can't compute as QGIS does."""


# Kinds of values. Comparisons give "tvl" (QGIS's 1 / 0 / NULL: as text "1"),
# boolean fields and literals "bool" (as text "true"). Arrays are "array:<kind>".
INT, REAL, TEXT, BOOL, TVL, GEOM, NULL = "int", "real", "text", "bool", "tvl", "geom", "null"
DATE, DATETIME, TIME, COLOR = "date", "datetime", "time", "color"
_NUMERIC = (INT, REAL)
_PG_TYPE = {INT: "bigint", REAL: "double precision", TEXT: "text", BOOL: "boolean", TVL: "boolean",
            GEOM: "geometry", DATE: "date", DATETIME: "timestamp", TIME: "time", COLOR: "text"}


@dataclass(frozen=True)
class Sql:
    """A translated value: its SQL, its kind, and for geometries their SRID
    (None: unknown or none, as geometries QGIS makes from coordinates)."""
    sql: str
    kind: str
    srid: Optional[int] = None


def array_of(kind: str) -> str:
    return f"array:{kind}"


def element_kind(kind: str) -> Optional[str]:
    return kind[6:] if kind.startswith("array:") else None


def map_of(kind: str) -> str:
    """Maps are jsonb objects of one kind of value ("map:<kind>")."""
    return f"map:{kind}"


def value_kind(kind: str) -> Optional[str]:
    return kind[4:] if kind.startswith("map:") else None


def quote_literal(text: str) -> str:
    """A PostgreSQL string literal (standard_conforming_strings: only ' doubles)."""
    return "'" + str(text).replace("'", "''") + "'"


def quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _float(value: float) -> str:
    if value != value or value in (float("inf"), float("-inf")):
        return "NULL::double precision"
    return f"{value!r}::double precision"


class PgCompiler:
    """Translate QGIS expressions over one row source.

    ``fields``: QGIS field name -> (SQL column reference, kind).
    ``geometry``: the row's geometry (EPSG:``srid``).
    ``variables``: variable name -> Sql (@geometry, @id, the export's own);
    ``constants``: the global and project variables' values, as the export
    evaluates them; any other variable is NULL there, and here.
    ``value_maps``: field name -> {stored value: shown value}, for
    represent_value().
    ``source``: the feature as QGIS reads it (whole, in its layer's CRS),
    which $geometry, $area, $length, $perimeter, $x, $y... read in a rule's
    expressions (source_geometry.py does the same for the static tiles);
    None: ``geometry``. compile_on_parts() compiles the export's own
    geometry expressions, which read ``geometry``.
    ``measure``: how QGIS measures $area, $length and $perimeter
    (measure_spec()); None: planar, in the geometry's units.
    """

    _Node = QgsExpressionNode.NodeType
    _Bin = QgsExpressionNodeBinaryOperator.BinaryOperator
    _Un = QgsExpressionNodeUnaryOperator.UnaryOperator

    def __init__(self, fields: Dict[str, Tuple[str, str]], geometry: str, srid: int,
                 variables: Optional[Dict[str, Sql]] = None,
                 value_maps: Optional[Dict[str, Dict[str, str]]] = None,
                 constants: Optional[Dict[str, object]] = None,
                 source: Optional[Sql] = None, measure: Optional["MeasureSpec"] = None):
        self.fields = {name.lower(): (name, ref, kind) for name, (ref, kind) in fields.items()}
        self.source = source
        self.measure = measure
        self._on_parts = False
        self.geometry = Sql(geometry, GEOM, srid)
        self.srid = srid
        self.variables: Dict[str, Sql] = dict(variables or {})
        self.variables.setdefault("geometry", self.geometry)
        self.constants = dict(constants or {})
        for name, value in self.constants.items():
            if name not in self.variables:
                try:
                    self.variables[name] = self._literal(value)
                except NotTranslatable:
                    pass
        self.value_maps = value_maps or {}
        self._expressions: List[QgsExpression] = []  # Keeps parsed trees alive.
        self._aliases = 0  # Numbers the subqueries' aliases, unique in an expression.
        self._functions: Dict[str, Callable] = {}
        for name in dir(self):
            if name.startswith("_fn_"):
                self._functions[name[4:]] = getattr(self, name)
        self._functions.update({
            "$geometry": self._fn_dollar_geometry, "$area": self._fn_dollar_area,
            "$length": self._fn_dollar_length, "$perimeter": self._fn_dollar_perimeter,
            "$x": self._fn_dollar_x, "$y": self._fn_dollar_y, "$id": self._fn_dollar_id,
            "$currentfeature": self._fn_dollar_feature, "$x_at": self._fn_x_at, "$y_at": self._fn_y_at,
            "$z": self._fn_dollar_z,
        })

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------
    def compile(self, expression: str) -> Sql:
        """Any expression's value."""
        return self._node(self._root(expression))

    def compile_on_parts(self, expression: str) -> Sql:
        """An expression of the export's own (a geometry expression): its
        $geometry is the row's part, as in the static tiles."""
        self._on_parts = True
        try:
            return self.compile(expression)
        finally:
            self._on_parts = False

    def _source(self) -> Sql:
        """What $geometry reads: the feature as QGIS reads it, or the part."""
        if self._on_parts or self.source is None:
            return self.geometry
        return self.source

    def condition(self, expression: str) -> str:
        """A filter: true exactly where QGIS selects a row."""
        return f"COALESCE({self.truth(self.compile(expression))}, false)"

    def value(self, expression: str, field_type: int) -> str:
        """An output field's value, converted as QGIS converts it into a
        field of that type (QMetaType code: 1 bool, 2 int, 4 long long,
        6 double, 10 text; others text)."""
        return self.convert(self.compile(expression), field_type)

    def convert(self, value: Sql, field_type: int) -> str:
        if field_type == 1:
            return self.truth(value)
        if field_type in (2, 3, 4, 5):
            return self.to_qint(value)
        if field_type == 6:
            return self.to_num(value)
        return self.to_text(value)

    def _root(self, expression: str):
        expr = QgsExpression(expression)
        if expr.hasParserError():
            raise NotTranslatable(f"expression not valid: {expr.parserErrorString()}")
        if expr.rootNode() is None:
            raise NotTranslatable("empty expression")
        self._expressions.append(expr)
        return expr.rootNode()

    # ------------------------------------------------------------------
    # Conversions between kinds (as QGIS converts values)
    # ------------------------------------------------------------------
    def to_text(self, v: Sql) -> str:
        k = v.kind
        if k == TEXT or k == COLOR:
            return v.sql
        if k == INT:
            return f"({v.sql})::text"
        if k == REAL:
            return f"q2vt.qstr({v.sql})"
        if k == BOOL:
            return f"(CASE WHEN {v.sql} THEN 'true' WHEN NOT {v.sql} THEN 'false' END)"
        if k == TVL:
            return f"(CASE WHEN {v.sql} THEN '1' WHEN NOT {v.sql} THEN '0' END)"
        if k == NULL:
            return "NULL::text"
        if k == DATE:
            return f"to_char({v.sql}, 'YYYY-MM-DD')"
        if k == DATETIME:
            return f"to_char({v.sql}, 'YYYY-MM-DD\"T\"HH24:MI:SS.MS')"
        if k == TIME:
            return f"to_char({v.sql}, 'HH24:MI:SS.MS')"
        if k.startswith("array:"):
            # QGIS writes an array as its values joined by commas.
            return f"array_to_string({self._text_array(v)}, ',')"
        raise NotTranslatable(f"a {k} value used as text")

    def to_num(self, v: Sql) -> str:
        k = v.kind
        if k == REAL:
            return v.sql
        if k == INT:
            return f"({v.sql})::double precision"
        if k in (TEXT, COLOR):
            return f"q2vt.num({v.sql})"
        if k in (BOOL, TVL):
            return f"(CASE WHEN {v.sql} THEN 1.0 WHEN NOT {v.sql} THEN 0.0 END)"
        if k == NULL:
            return "NULL::double precision"
        raise NotTranslatable(f"a {k} value used as a number")

    def to_int(self, v: Sql) -> str:
        """A whole number where QGIS takes one (e.g. an array index):
        reals rounded, as QVariant does."""
        k = v.kind
        if k == INT:
            return v.sql
        if k == REAL:
            return f"q2vt.qround({v.sql})"
        if k in (TEXT, COLOR):
            return f"q2vt.qround(q2vt.num({v.sql}))"
        if k in (BOOL, TVL):
            return f"(CASE WHEN {v.sql} THEN 1 WHEN NOT {v.sql} THEN 0 END)::bigint"
        if k == NULL:
            return "NULL::bigint"
        raise NotTranslatable(f"a {k} value used as a whole number")

    def to_qint(self, v: Sql) -> str:
        """A value written into an integer field (QgsField::convertCompatible)."""
        return self.to_int(v)

    def truth(self, v: Sql) -> str:
        """QGIS's truth of a value: NULL unknown, numbers non-zero, text
        neither empty, 'false' nor a zero."""
        k = v.kind
        if k in (BOOL, TVL):
            return v.sql
        if k in _NUMERIC:
            return f"(({v.sql}) <> 0)"
        if k in (TEXT, COLOR):
            return f"q2vt.truth({v.sql})"
        if k == NULL:
            return "NULL::boolean"
        if k == GEOM:
            return f"(({v.sql}) IS NOT NULL AND NOT ST_IsEmpty({v.sql}))"
        if k.startswith("array:"):
            return f"(cardinality({v.sql}) > 0)"
        if k in (DATE, DATETIME, TIME):
            return f"(({v.sql}) IS NOT NULL)"
        raise NotTranslatable(f"a {k} value used as a condition")

    def to_geom(self, v: Sql, srid: Optional[int] = None) -> Sql:
        if v.kind == NULL:
            return Sql("NULL::geometry", GEOM, srid)
        if v.kind != GEOM:
            raise NotTranslatable(f"a {v.kind} value used as a geometry")
        return v

    def as_kind(self, v: Sql, kind: str) -> str:
        if kind == v.kind:
            return v.sql
        if kind == TEXT:
            return self.to_text(v)
        if kind == REAL:
            return self.to_num(v)
        if kind == INT:
            return self.to_int(v)
        if kind in (BOOL, TVL):
            return self.truth(v)
        if v.kind == NULL:
            pg = _PG_TYPE.get(kind)
            if pg:
                return f"NULL::{pg}"
            if kind.startswith("array:"):
                return f"NULL::{self._pg_array_type(kind)}"
            if kind.startswith("map:"):
                return "NULL::jsonb"
        if kind == GEOM:
            return self.to_geom(v).sql
        raise NotTranslatable(f"a {v.kind} value where a {kind} is needed")

    def common_kind(self, values: Sequence[Sql]) -> str:
        """The kind several values (if / CASE / coalesce branches) share."""
        kinds = {v.kind for v in values if v.kind != NULL}
        if not kinds:
            return NULL
        if len(kinds) == 1:
            return kinds.pop()
        if kinds <= {INT, REAL}:
            return REAL
        if kinds <= {BOOL, TVL}:
            return TVL
        if kinds <= {TEXT, COLOR}:
            return TEXT
        if any(k == GEOM or k.startswith(("array:", "map:")) for k in kinds):
            raise NotTranslatable("branches of different kinds of value")
        return TEXT

    def _pg_array_type(self, kind: str) -> str:
        element = element_kind(kind)
        if element is None or element.startswith("array:"):
            raise NotTranslatable("arrays of arrays")
        return f"{_PG_TYPE.get(element, 'text')}[]"

    def _text_array(self, v: Sql) -> str:
        element = element_kind(v.kind)
        if element in (TEXT, COLOR):
            return v.sql
        if element == INT:
            return f"({v.sql})::text[]"
        return (f"ARRAY(SELECT {self.to_text(Sql('e', element))} "
                f"FROM unnest({v.sql}) WITH ORDINALITY AS u(e, o) ORDER BY o)")

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------
    def _node(self, node) -> Sql:
        t = node.nodeType()
        if t == self._Node.ntLiteral:
            return self._literal(node.value())
        if t == self._Node.ntColumnRef:
            return self._column(node.name())
        if t == self._Node.ntUnaryOperator:
            return self._unary(node)
        if t == self._Node.ntBinaryOperator:
            return self._binary(node)
        if t == self._Node.ntInOperator:
            return self._in(node)
        if t == self._Node.ntFunction:
            return self._function(node)
        if t == self._Node.ntCondition:
            return self._case(node)
        if t == self._Node.ntIndexOperator:
            return self._index(node)
        if t == getattr(self._Node, "ntBetweenOperator", None):
            return self._between(node)
        raise NotTranslatable(f"expression part {node.dump()}")

    def _literal(self, value) -> Sql:
        if value is None:
            return Sql("NULL", NULL)
        if isinstance(value, bool):
            return Sql("true" if value else "false", BOOL)
        if isinstance(value, int):
            return Sql(f"{value}::bigint", INT)
        if isinstance(value, float):
            return Sql(_float(value), REAL)
        if isinstance(value, str):
            return Sql(f"{quote_literal(value)}::text", TEXT)
        if isinstance(value, QDateTime):
            return Sql(f"timestamp {quote_literal(value.toString('yyyy-MM-dd HH:mm:ss.zzz'))}", DATETIME)
        if isinstance(value, QDate):
            return Sql(f"date {quote_literal(value.toString('yyyy-MM-dd'))}", DATE)
        if isinstance(value, QTime):
            return Sql(f"time {quote_literal(value.toString('HH:mm:ss.zzz'))}", TIME)
        if isinstance(value, QColor):
            return Sql(quote_literal(f"{value.red()},{value.green()},{value.blue()},{value.alpha()}"), COLOR)
        if isinstance(value, QgsGeometry):
            return Sql(f"ST_GeomFromText({quote_literal(value.asWkt())})", GEOM)
        if isinstance(value, (list, tuple)):
            return self._array([self._literal(v) for v in value])
        if hasattr(value, "isNull") and value.isNull():  # A NULL QVariant.
            return Sql("NULL", NULL)
        raise NotTranslatable(f"a value of type {type(value).__name__}")

    def _column(self, name: str) -> Sql:
        entry = self.fields.get(name.lower())
        if entry is None:
            # QGIS evaluates a field the layer lacks as NULL.
            return Sql("NULL", NULL)
        return Sql(entry[1], entry[2])

    def _unary(self, node) -> Sql:
        operand = self._node(node.operand())
        if node.op() == self._Un.uoNot:
            return Sql(f"(NOT {self.truth(operand)})", TVL)
        if operand.kind == INT:
            return Sql(f"(-({operand.sql}))", INT)
        return Sql(f"(-({self.to_num(operand)}))", REAL)

    def _binary(self, node) -> Sql:
        op = node.op()
        b = self._Bin
        left, right = self._node(node.opLeft()), self._node(node.opRight())
        if op == b.boAnd:
            return Sql(f"({self.truth(left)} AND {self.truth(right)})", TVL)
        if op == b.boOr:
            return Sql(f"({self.truth(left)} OR {self.truth(right)})", TVL)
        if op in (b.boEQ, b.boNE, b.boLT, b.boLE, b.boGT, b.boGE, b.boIs, b.boIsNot):
            return self._compare(op, left, right)
        if op in (b.boLike, b.boNotLike, b.boILike, b.boNotILike):
            keyword = {b.boLike: "LIKE", b.boNotLike: "NOT LIKE",
                       b.boILike: "ILIKE", b.boNotILike: "NOT ILIKE"}[op]
            return Sql(f"({self.to_text(left)} {keyword} {self.to_text(right)})", TVL)
        if op == b.boRegexp:
            return Sql(f"q2vt.regexp_test({self.to_text(left)}, {self.to_text(right)})", TVL)
        if op == b.boConcat:
            return Sql(f"({self.to_text(left)} || {self.to_text(right)})", TEXT)
        if op == b.boPlus and left.kind in (TEXT, COLOR) and right.kind in (TEXT, COLOR):
            return Sql(f"({left.sql} || {right.sql})", TEXT)  # QGIS joins two texts.
        if op in (b.boPlus, b.boMinus, b.boMul):
            sign = {b.boPlus: "+", b.boMinus: "-", b.boMul: "*"}[op]
            if (left.kind in (DATE, DATETIME) or right.kind in (DATE, DATETIME)):
                raise NotTranslatable("arithmetic on dates")
            if left.kind == INT and right.kind == INT:
                return Sql(f"({left.sql} {sign} {right.sql})", INT)
            return Sql(f"({self.to_num(left)} {sign} {self.to_num(right)})", REAL)
        if op == b.boDiv:
            return Sql(f"q2vt.div({self.to_num(left)}, {self.to_num(right)})", REAL)
        if op == b.boIntDiv:
            return Sql(f"q2vt.intdiv({self.to_num(left)}, {self.to_num(right)})", INT)
        if op == b.boMod:
            if left.kind == INT and right.kind == INT:
                return Sql(f"q2vt.imod({left.sql}, {right.sql})", INT)
            return Sql(f"q2vt.fmod({self.to_num(left)}, {self.to_num(right)})", REAL)
        if op == b.boPow:
            return Sql(f"q2vt.pow({self.to_num(left)}, {self.to_num(right)})", REAL)
        raise NotTranslatable(f"operator {node.text()}")

    def _compare(self, op, left: Sql, right: Sql) -> Sql:
        b = self._Bin
        sign = {b.boEQ: "=", b.boNE: "<>", b.boLT: "<", b.boLE: "<=", b.boGT: ">", b.boGE: ">=",
                b.boIs: "IS NOT DISTINCT FROM", b.boIsNot: "IS DISTINCT FROM"}[op]
        texts = (TEXT, COLOR)
        if {left.kind, right.kind} & set(texts) and {left.kind, right.kind} & set(_NUMERIC):
            # A number and a text: as numbers if the text is one, else as texts.
            text = left if left.kind in texts else right
            number = right if text is left else left
            n = f"q2vt.num({text.sql})"
            as_numbers = (f"({n} {sign} {self.to_num(number)})" if text is left
                          else f"({self.to_num(number)} {sign} {n})")
            as_texts = (f'({text.sql} COLLATE "C" {sign} {self.to_text(number)})' if text is left
                        else f'({self.to_text(number)} COLLATE "C" {sign} {text.sql})')
            return Sql(f"(CASE WHEN {n} IS NOT NULL OR ({text.sql}) IS NULL THEN {as_numbers} "
                       f"ELSE {as_texts} END)", TVL)
        a, c = self._comparable(left, right)
        if sign in ("<", "<=", ">", ">=") and left.kind in texts and right.kind in texts:
            a = f'{a} COLLATE "C"'
        return Sql(f"({a} {sign} {c})", TVL)

    def _comparable(self, left: Sql, right: Sql) -> Tuple[str, str]:
        """Both sides as QGIS compares them: two texts as text, numbers (and
        a number with a text) as numbers, else as text."""
        kinds = {left.kind, right.kind} - {NULL}
        if not kinds:
            return "NULL::text", "NULL::text"
        if kinds <= {INT}:
            return self.as_kind(left, INT), self.as_kind(right, INT)
        if kinds <= {TEXT, COLOR}:
            return self.as_kind(left, TEXT), self.as_kind(right, TEXT)
        if kinds & set(_NUMERIC) and kinds <= {INT, REAL, TEXT, COLOR, BOOL, TVL}:
            return self.to_num(left), self.to_num(right)
        if kinds <= {BOOL, TVL}:
            return self.truth(left), self.truth(right)
        if kinds <= {DATE, DATETIME}:
            if kinds == {DATE}:
                return f"({left.sql})::date", f"({right.sql})::date"
            return f"({left.sql})::timestamp", f"({right.sql})::timestamp"
        if kinds == {GEOM}:
            return f"ST_AsBinary({left.sql})", f"ST_AsBinary({right.sql})"
        return self.to_text(left), self.to_text(right)

    def _in(self, node) -> Sql:
        value = self._node(node.node())
        items = [self._node(n) for n in node.list().list()]
        kind = INT if value.kind == INT and all(i.kind in (INT, NULL) for i in items) else (
            REAL if value.kind in _NUMERIC or all(i.kind in _NUMERIC + (NULL,) for i in items) else TEXT)
        left = self.as_kind(value, kind) if value.kind != NULL else "NULL"
        listed = ", ".join(self.as_kind(i, kind) if i.kind != NULL else "NULL" for i in items)
        keyword = "NOT IN" if node.isNotIn() else "IN"
        return Sql(f"({left} {keyword} ({listed}))", TVL)

    def _between(self, node) -> Sql:
        value = self._node(node.node())
        low, high = self._node(node.lowerBound()), self._node(node.higherBound())
        a, lo = self._comparable(value, low)
        _, hi = self._comparable(value, high)
        keyword = "NOT BETWEEN" if node.negate() else "BETWEEN"
        return Sql(f"({a} {keyword} {lo} AND {hi})", TVL)

    def _case(self, node) -> Sql:
        branches = [(self._node(w.whenExp()), self._node(w.thenExp())) for w in node.conditions()]
        otherwise = self._node(node.elseExp()) if node.elseExp() is not None else Sql("NULL", NULL)
        values = [then for _, then in branches] + [otherwise]
        kind = self.common_kind(values)
        if kind == NULL:
            return Sql("NULL", NULL)
        parts = [f"WHEN {self.truth(when)} THEN {self.as_kind(then, kind)}" for when, then in branches]
        return Sql(f"(CASE {' '.join(parts)} ELSE {self.as_kind(otherwise, kind)} END)", kind,
                   self._srid_of(values))

    def _index(self, node) -> Sql:
        # PyQGIS has no class for this node: its parts are read from its text.
        text = node.dump()
        if not text.endswith("]"):
            raise NotTranslatable(f"expression part {text}")
        depth, cut = 0, -1
        for i in range(len(text) - 1, -1, -1):
            if text[i] == "]":
                depth += 1
            elif text[i] == "[":
                depth -= 1
                if depth == 0:
                    cut = i
                    break
        if cut <= 0:
            raise NotTranslatable(f"expression part {text}")
        container = self._node(self._root(text[:cut]))
        index = self._node(self._root(text[cut + 1:-1]))
        element = element_kind(container.kind)
        if element is None:
            raise NotTranslatable("map values (by key)")
        return Sql(f"q2vt.array_get({container.sql}, {self.to_int(index)})", element)

    @staticmethod
    def _srid_of(values: Sequence[Sql]) -> Optional[int]:
        srids = {v.srid for v in values if v.kind == GEOM}
        return srids.pop() if len(srids) == 1 else None

    # ------------------------------------------------------------------
    # Functions
    # ------------------------------------------------------------------
    def _function(self, node) -> Sql:
        name = QgsExpression.Functions()[node.fnIndex()].name().lower()
        args = node.args().list() if node.args() is not None else []
        handler = self._functions.get(name)
        if handler is None:
            raise NotTranslatable(f"function {name}()")
        try:
            return handler(args)
        except (IndexError, ValueError, TypeError, KeyError, AttributeError) as e:
            # Arguments the translation doesn't expect: the layer stays in the
            # static tiles rather than failing the export.
            raise NotTranslatable(f"{name}() with these arguments") from e

    def _args(self, args, count: Optional[int] = None) -> List[Sql]:
        values = [self._node(a) for a in args]
        if count is not None and len(values) < count:
            raise NotTranslatable("missing arguments")
        return values

    @staticmethod
    def _static(node):
        """A node's value if it is a literal (QGIS folds constant parts)."""
        if node.nodeType() == QgsExpressionNode.NodeType.ntLiteral:
            return node.value()
        if node.hasCachedStaticValue():
            return node.cachedStaticValue()
        return None

    def _alias(self, prefix: str) -> str:
        self._aliases += 1
        return f"{prefix}{self._aliases}"

    def _bind(self, name: str, value: Sql, body):
        """``body`` compiled with the variable ``name`` set to ``value``.
        A value used more than once is computed once, in a subquery: pasted
        at each use, nested variables would double the SQL at each level."""
        if _SIMPLE_SQL.fullmatch(value.sql):
            return self._compiled_with(name, value, body)
        alias = self._alias("q2vt_w")
        ref = f"{alias}.v"
        result = self._compiled_with(name, Sql(ref, value.kind, value.srid), body)
        uses = result.sql.count(ref)
        if uses == 0:
            return result
        if uses == 1:
            return Sql(result.sql.replace(ref, f"({value.sql})"), result.kind, result.srid)
        typed = value.sql if value.kind == NULL else f"({value.sql})::{self._sql_type(value.kind)}"
        return Sql(f"(SELECT {result.sql} FROM (SELECT {typed} AS v) AS {alias})", result.kind, result.srid)

    def _sql_type(self, kind: str) -> str:
        if kind.startswith("map:"):
            return "jsonb"
        if kind.startswith("array:"):
            return "geometry[]" if element_kind(kind) == GEOM else self._pg_array_type(kind)
        return _PG_TYPE[kind]

    def _compiled_with(self, name: str, value: Sql, body) -> Sql:
        previous = self.variables.get(name)
        self.variables[name] = value
        try:
            return self._node(body)
        finally:
            if previous is None:
                self.variables.pop(name, None)
            else:
                self.variables[name] = previous

    # --- variables and the feature ---

    def _fn_var(self, args):
        name = self._static(args[0])
        if not isinstance(name, str):
            raise NotTranslatable("a variable named by an expression")
        value = self.variables.get(name)
        if value is None:
            if name in ("feature", "cluster_size"):
                return Sql("NULL", NULL)
            # Not set where the export evaluates expressions: NULL there too.
            return Sql("NULL", NULL)
        return value

    def _fn_with_variable(self, args):
        name = self._static(args[0])
        if not isinstance(name, str):
            raise NotTranslatable("with_variable() of a computed name")
        value = self._node(args[1])
        return self._bind(name, value, args[2])

    def _fn_dollar_geometry(self, args):
        return self._source()

    def _fn_dollar_id(self, args):
        value = self.variables.get("id")
        if value is None:
            raise NotTranslatable("$id")
        return value

    def _fn_dollar_feature(self, args):
        raise NotTranslatable("the whole feature as a value")

    def _fn_attribute(self, args):
        name_node = args[-1]
        name = self._static(name_node)
        if not isinstance(name, str):
            raise NotTranslatable("attribute() of a computed name")
        if len(args) == 2:
            feature = args[0]
            if not (feature.nodeType() == self._Node.ntFunction and QgsExpression.Functions()[
                    feature.fnIndex()].name().lower() in ("$currentfeature", "var")):
                raise NotTranslatable("attribute() of another feature")
        return self._column(name)

    def _fn_represent_value(self, args):
        node = args[0]
        if node.nodeType() != self._Node.ntColumnRef:
            raise NotTranslatable("represent_value() of an expression")
        value = self._column(node.name())
        mapping = self.value_maps.get(node.name())
        if not mapping:
            return Sql(self.to_text(value), TEXT)
        text = self.to_text(value)
        cases = " ".join(f"WHEN {quote_literal(k)} THEN {quote_literal(v)}" for k, v in mapping.items())
        return Sql(f"(CASE {text} {cases} ELSE {text} END)", TEXT)

    def _fn_eval(self, args):
        source = self._static(args[0])
        node = args[0]
        if source is None and node.nodeType() == self._Node.ntFunction and QgsExpression.Functions()[
                node.fnIndex()].name().lower() == "var":
            name = self._static(node.args().list()[0])
            source = self.constants.get(name) if isinstance(name, str) else None
            if source is None and isinstance(name, str) and name not in self.variables:
                return Sql("NULL", NULL)  # eval(NULL)
        if not isinstance(source, str):
            raise NotTranslatable("eval() of a computed expression")
        return self.compile(source)

    _CONVERSIONS = ("to_int", "to_real", "to_date", "to_datetime", "to_time", "to_decimal")

    def _fn_try(self, args):
        # q2vt.* helpers return NULL where QGIS fails. The errors try()
        # catches in practice are failed conversions (to_int('a')): NULL
        # from a value that isn't, there, takes the fallback.
        value = self._node(args[0])
        if len(args) < 2 or args[1] is None:
            return value
        node = args[0]
        if (node.nodeType() != self._Node.ntFunction
                or QgsExpression.Functions()[node.fnIndex()].name().lower() not in self._CONVERSIONS):
            return value
        source = self._node(node.args().list()[0])
        fallback = self._node(args[1])
        kind = self.common_kind([value, fallback])
        if kind == NULL:
            return Sql("NULL", NULL)
        return Sql(f"(CASE WHEN ({source.sql}) IS NOT NULL AND ({value.sql}) IS NULL "
                   f"THEN {self.as_kind(fallback, kind)} ELSE {self.as_kind(value, kind)} END)", kind)

    # --- conditionals ---

    def _rounded_truth(self, v: Sql) -> str:
        """The truth if() and to_bool() take: a real is rounded to a whole
        number first (QVariant::toBool), so 0.3 is false there."""
        if v.kind == REAL:
            return f"(abs({v.sql}) >= 0.5)"
        return self.truth(v)

    def _fn_if(self, args):
        cond, yes = self._node(args[0]), self._node(args[1])
        no = self._node(args[2]) if len(args) > 2 else Sql("NULL", NULL)
        kind = self.common_kind([yes, no])
        if kind == NULL:
            return Sql("NULL", NULL)
        return Sql(f"(CASE WHEN {self._rounded_truth(cond)} THEN {self.as_kind(yes, kind)} "
                   f"ELSE {self.as_kind(no, kind)} END)", kind, self._srid_of([yes, no]))

    def _fn_coalesce(self, args):
        values = self._args(args)
        kind = self.common_kind(values)
        if kind == NULL:
            return Sql("NULL", NULL)
        return Sql(f"COALESCE({', '.join(self.as_kind(v, kind) for v in values)})", kind,
                   self._srid_of(values))

    def _fn_nullif(self, args):
        value, other = self._args(args, 2)
        a, b = self._comparable(value, other)
        return Sql(f"(CASE WHEN {a} = {b} THEN NULL ELSE {value.sql} END)", value.kind, value.srid)

    # --- conversions ---

    def _fn_to_string(self, args):
        return Sql(self.to_text(self._node(args[0])), TEXT)

    def _fn_to_int(self, args):
        value = self._node(args[0])
        if value.kind in (TEXT, COLOR):
            return Sql(f"q2vt.text_int({value.sql})", INT)  # '3.7' is not a whole number.
        return Sql(self.to_int(value), INT)

    def _fn_to_real(self, args):
        return Sql(self.to_num(self._node(args[0])), REAL)

    def _fn_to_bool(self, args):
        # to_bool(NULL) is false in QGIS.
        return Sql(f"COALESCE({self._rounded_truth(self._node(args[0]))}, false)", BOOL)

    def _fn_to_date(self, args):
        value = self._node(args[0])
        if value.kind == DATE:
            return value
        if value.kind == DATETIME:
            return Sql(f"({value.sql})::date", DATE)
        if len(args) > 1 and self._static(args[1]) not in (None, ""):
            raise NotTranslatable("to_date() with a format")
        return Sql(f"q2vt.to_date({self.to_text(value)})", DATE)

    def _fn_to_datetime(self, args):
        value = self._node(args[0])
        if value.kind == DATETIME:
            return value
        if value.kind == DATE:
            return Sql(f"({value.sql})::timestamp", DATETIME)
        if len(args) > 1 and self._static(args[1]) not in (None, ""):
            raise NotTranslatable("to_datetime() with a format")
        return Sql(f"q2vt.to_datetime({self.to_text(value)})", DATETIME)

    def _fn_to_time(self, args):
        value = self._node(args[0])
        if value.kind == TIME:
            return value
        if value.kind == DATETIME:
            return Sql(f"({value.sql})::time", TIME)
        if len(args) > 1 and self._static(args[1]) not in (None, ""):
            raise NotTranslatable("to_time() with a format")
        return Sql(f"q2vt.to_time({self.to_text(value)})", TIME)

    # --- math ---

    def _math1(self, sql_fn: str, args, kind=REAL):
        return Sql(f"{sql_fn}({self.to_num(self._node(args[0]))})", kind)

    def _fn_abs(self, args):
        value = self._node(args[0])
        if value.kind == INT:
            return Sql(f"abs({value.sql})", INT)
        return Sql(f"abs({self.to_num(value)})", REAL)

    def _fn_round(self, args):
        value = self._node(args[0])
        if len(args) > 1:
            places = self._node(args[1])
            return Sql(f"q2vt.round_to({self.to_num(value)}, {self.to_int(places)})", REAL)
        if value.kind == INT:
            return value
        return Sql(f"q2vt.qround({self.to_num(value)})", INT)

    def _fn_floor(self, args):
        return self._math1("floor", args)

    def _fn_ceil(self, args):
        return self._math1("ceil", args)

    def _fn_sqrt(self, args):
        return Sql(f"q2vt.sqrt({self.to_num(self._node(args[0]))})", REAL)

    def _fn_exp(self, args):
        return self._math1("q2vt.exp", args)

    def _fn_ln(self, args):
        return Sql(f"q2vt.ln({self.to_num(self._node(args[0]))})", REAL)

    def _fn_log10(self, args):
        return Sql(f"q2vt.log10({self.to_num(self._node(args[0]))})", REAL)

    def _fn_log(self, args):
        base, value = self._args(args, 2)
        return Sql(f"q2vt.logb({self.to_num(base)}, {self.to_num(value)})", REAL)

    def _fn_pi(self, args):
        return Sql("pi()", REAL)

    def _fn_sin(self, args):
        return self._math1("sin", args)

    def _fn_cos(self, args):
        return self._math1("cos", args)

    def _fn_tan(self, args):
        return self._math1("tan", args)

    def _fn_asin(self, args):
        return Sql(f"q2vt.asin({self.to_num(self._node(args[0]))})", REAL)

    def _fn_acos(self, args):
        return Sql(f"q2vt.acos({self.to_num(self._node(args[0]))})", REAL)

    def _fn_atan(self, args):
        return self._math1("atan", args)

    def _fn_atan2(self, args):
        y, x = self._args(args, 2)
        return Sql(f"atan2({self.to_num(y)}, {self.to_num(x)})", REAL)

    def _fn_degrees(self, args):
        return self._math1("degrees", args)

    def _fn_radians(self, args):
        return self._math1("radians", args)

    def _minmax(self, fn: str, args):
        values = self._args(args)
        if all(v.kind == INT for v in values):
            return Sql(f"{fn}({', '.join(v.sql for v in values)})", INT)
        return Sql(f"{fn}({', '.join(self.to_num(v) for v in values)})", REAL)

    def _fn_max(self, args):
        if len(args) == 1:
            raise NotTranslatable("the max() aggregate")
        return self._minmax("GREATEST", args)

    def _constant_aggregate(self, name: str, args):
        """An aggregate of a constant (over the layer, by any group or filter):
        that constant wherever the layer has rows, as QGIS gives it."""
        value = self._static(args[0]) if args else None
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise NotTranslatable(f"the {name}() aggregate (over the whole layer)")
        return self._literal(value)

    def _fn_maximum(self, args):
        return self._constant_aggregate("maximum", args)

    def _fn_minimum(self, args):
        return self._constant_aggregate("minimum", args)

    def _fn_mean(self, args):
        return self._constant_aggregate("mean", args)

    def _fn_median(self, args):
        return self._constant_aggregate("median", args)

    def _fn_majority(self, args):
        return self._constant_aggregate("majority", args)

    def _fn_minority(self, args):
        return self._constant_aggregate("minority", args)

    def _fn_min(self, args):
        if len(args) == 1:
            raise NotTranslatable("the min() aggregate")
        return self._minmax("LEAST", args)

    def _fn_clamp(self, args):
        low, value, high = self._args(args, 3)
        # LEAST / GREATEST skip NULLs; QGIS gives NULL.
        if all(v.kind == INT for v in (low, value, high)):
            a, v, b, kind = low.sql, value.sql, high.sql, INT
        else:
            a, v, b, kind = self.to_num(low), self.to_num(value), self.to_num(high), REAL
        return Sql(f"(CASE WHEN ({a}) IS NULL OR ({v}) IS NULL OR ({b}) IS NULL THEN NULL "
                   f"ELSE LEAST(GREATEST({v}, {a}), {b}) END)", kind)

    def _fn_scale_linear(self, args):
        v, dmin, dmax, rmin, rmax = (self.to_num(a) for a in self._args(args, 5))
        return Sql(f"q2vt.scale_linear({v}, {dmin}, {dmax}, {rmin}, {rmax})", REAL)

    def _fn_scale_exp(self, args):
        v, dmin, dmax, rmin, rmax, e = (self.to_num(a) for a in self._args(args, 6))
        return Sql(f"q2vt.scale_exp({v}, {dmin}, {dmax}, {rmin}, {rmax}, {e})", REAL)

    def _fn_scale_polynomial(self, args):
        return self._fn_scale_exp(args)

    def _fn_scale_exponential(self, args):
        v, dmin, dmax, rmin, rmax, e = (self.to_num(a) for a in self._args(args, 6))
        return Sql(f"q2vt.scale_exponential({v}, {dmin}, {dmax}, {rmin}, {rmax}, {e})", REAL)

    def _fn_rand(self, args):
        raise NotTranslatable("rand() (a new value at each drawing)")

    # --- text ---

    def _text1(self, sql_fn: str, args, kind=TEXT):
        return Sql(f"{sql_fn}({self.to_text(self._node(args[0]))})", kind)

    def _fn_upper(self, args):
        return self._text1("q2vt.upper", args)

    def _fn_lower(self, args):
        return self._text1("q2vt.lower", args)

    def _fn_title(self, args):
        return self._text1("q2vt.title", args)

    def _fn_trim(self, args):
        return self._text1("q2vt.trim", args)

    def _fn_ltrim(self, args):
        value = self._node(args[0])
        chars = self.to_text(self._node(args[1])) if len(args) > 1 else "' '"
        return Sql(f"ltrim({self.to_text(value)}, {chars})", TEXT)

    def _fn_rtrim(self, args):
        value = self._node(args[0])
        chars = self.to_text(self._node(args[1])) if len(args) > 1 else "' '"
        return Sql(f"rtrim({self.to_text(value)}, {chars})", TEXT)

    def _fn_length(self, args):
        value = self._node(args[0])
        if value.kind == GEOM:
            return Sql(f"ST_Length({value.sql})", REAL)
        return Sql(f"char_length({self.to_text(value)})", INT)

    def _fn_char_length(self, args):
        return Sql(f"char_length({self.to_text(self._node(args[0]))})", INT)

    def _fn_substr(self, args):
        value = self._node(args[0])
        start = self.to_int(self._node(args[1]))
        length = self.to_int(self._node(args[2])) if len(args) > 2 else "NULL::bigint"
        return Sql(f"q2vt.substr({self.to_text(value)}, {start}, {length})", TEXT)

    def _fn_left(self, args):
        value, n = self._args(args, 2)
        return Sql(f"q2vt.left({self.to_text(value)}, {self.to_int(n)})", TEXT)

    def _fn_right(self, args):
        value, n = self._args(args, 2)
        return Sql(f"q2vt.right({self.to_text(value)}, {self.to_int(n)})", TEXT)

    def _fn_replace(self, args):
        values = self._args(args)
        if len(values) == 2:
            raise NotTranslatable("replace() with a map")
        value, before, after = values
        if element_kind(before.kind) is not None:
            if element_kind(after.kind) is None:
                return Sql(f"q2vt.replace_each({self.to_text(value)}, {self._text_array(before)}, "
                           f"ARRAY[{self.to_text(after)}])", TEXT)
            return Sql(f"q2vt.replace_each({self.to_text(value)}, {self._text_array(before)}, "
                       f"{self._text_array(after)})", TEXT)
        return Sql(f"replace({self.to_text(value)}, {self.to_text(before)}, {self.to_text(after)})", TEXT)

    def _fn_regexp_replace(self, args):
        value, pattern, replacement = self._args(args, 3)
        return Sql(f"q2vt.regexp_replace({self.to_text(value)}, {self.to_text(pattern)}, "
                   f"{self.to_text(replacement)})", TEXT)

    def _fn_regexp_substr(self, args):
        value, pattern = self._args(args, 2)
        return Sql(f"q2vt.regexp_substr({self.to_text(value)}, {self.to_text(pattern)})", TEXT)

    def _fn_regexp_match(self, args):
        value, pattern = self._args(args, 2)
        return Sql(f"q2vt.regexp_match({self.to_text(value)}, {self.to_text(pattern)})", INT)

    def _fn_regexp_matches(self, args):
        values = self._args(args, 2)
        empty = self.to_text(values[2]) if len(values) > 2 else "''::text"
        return Sql(f"q2vt.regexp_matches({self.to_text(values[0])}, {self.to_text(values[1])}, {empty})",
                   array_of(TEXT))

    def _fn_strpos(self, args):
        value, part = self._args(args, 2)
        return Sql(f"strpos({self.to_text(value)}, {self.to_text(part)})", INT)

    def _fn_concat(self, args):
        values = self._args(args)
        return Sql(f"concat({', '.join(self.to_text(v) for v in values)})", TEXT)

    def _fn_format(self, args):
        values = self._args(args)
        texts = ", ".join(self.to_text(v) for v in values[1:])
        rest = f", VARIADIC ARRAY[{texts}]::text[]" if texts else ", VARIADIC ARRAY[]::text[]"
        return Sql(f"q2vt.format({self.to_text(values[0])}{rest})", TEXT)

    def _fn_lpad(self, args):
        value, width, fill = self._args(args, 3)
        return Sql(f"q2vt.lpad({self.to_text(value)}, {self.to_int(width)}, {self.to_text(fill)})", TEXT)

    def _fn_rpad(self, args):
        value, width, fill = self._args(args, 3)
        return Sql(f"q2vt.rpad({self.to_text(value)}, {self.to_int(width)}, {self.to_text(fill)})", TEXT)

    def _fn_char(self, args):
        return Sql(f"q2vt.chr({self.to_int(self._node(args[0]))})", TEXT)

    def _fn_ascii(self, args):
        return Sql(f"NULLIF(ascii({self.to_text(self._node(args[0]))}), 0)", INT)

    def _fn_format_number(self, args):
        value = self._node(args[0])
        places = self.to_int(self._node(args[1])) if len(args) > 1 else "0"
        if len(args) > 2 and self._static(args[2]) not in (None, ""):
            raise NotTranslatable("format_number() in a named language")
        return Sql(f"q2vt.format_number({self.to_num(value)}, {places})", TEXT)

    def _fn_format_date(self, args):
        value = self._node(args[0])
        pattern = self._static(args[1])
        if not isinstance(pattern, str):
            raise NotTranslatable("format_date() with a computed format")
        if len(args) > 2 and self._static(args[2]) not in (None, ""):
            raise NotTranslatable("format_date() in a named language")
        if value.kind in (TEXT, COLOR):
            value = Sql(f"q2vt.to_datetime({value.sql})", DATETIME)
        elif value.kind == DATE:
            value = Sql(f"({value.sql})::timestamp", DATETIME)
        elif value.kind == TIME:
            value = Sql(f"(date '2000-01-01' + {value.sql})", DATETIME)
        if value.kind not in (DATETIME, NULL):
            raise NotTranslatable("format_date() of a non-date")
        return Sql(f"to_char({value.sql}, {quote_literal(_qt_date_format(pattern))})", TEXT)

    def _fn_repeat(self, args):
        value, count = self._args(args, 2)
        text, n = self.to_text(value), self.to_int(count)
        # NULL for no repetition (QGIS); at most 100 million characters.
        return Sql(f"(CASE WHEN ({n}) > 0 THEN repeat({text}, LEAST({n}, 100000000 / GREATEST(char_length({text}), 1))"
                   f"::integer) END)", TEXT)

    def _fn_concat_ws(self, args):
        values = self._args(args, 1)
        texts = [self.to_text(v) for v in values[1:]]
        joined = f"concat_ws(COALESCE({self.to_text(values[0])}, ''){''.join(', ' + t for t in texts)})"
        if not texts:
            return Sql("NULL::text", TEXT)
        return Sql(f"(CASE WHEN COALESCE({', '.join(texts)}) IS NOT NULL THEN {joined} END)", TEXT)

    def _fn_substr_count(self, args):
        values = self._args(args, 2)
        text, part = self.to_text(values[0]), self.to_text(values[1])
        overlapping = self._static(args[2]) if len(args) > 2 else False
        if overlapping not in (True, False, 0, 1, None):
            raise NotTranslatable("substr_count() with a computed overlapping option")
        if overlapping:
            count = (f"(SELECT count(*) FROM generate_series(1, char_length({text}) - char_length({part}) + 1) AS i "
                     f"WHERE substr({text}, i, char_length({part})) = {part})")
        else:
            count = f"((char_length({text}) - char_length(replace({text}, {part}, ''))) / char_length({part}))"
        return Sql(f"(CASE WHEN ({text}) IS NULL OR ({part}) IS NULL THEN NULL WHEN char_length({part}) = 0 "
                   f"THEN 0 ELSE {count} END)::bigint", INT)

    def _fn_hamming_distance(self, args):
        a, b = (self.to_text(v) for v in self._args(args, 2))
        return Sql(f"(CASE WHEN char_length({a}) = char_length({b}) THEN (SELECT count(*) FROM "
                   f"generate_series(1, char_length({a})) AS i WHERE substr({a}, i, 1) <> substr({b}, i, 1)) END)", INT)

    def _fn_md5(self, args):
        return Sql(f"md5({self.to_text(self._node(args[0]))})", TEXT)

    def _fn_sha256(self, args):
        return Sql(f"encode(sha256(convert_to({self.to_text(self._node(args[0]))}, 'UTF8')), 'hex')", TEXT)

    def _fn_hash(self, args):
        value = self._node(args[0])
        method = self._static(args[1]) if len(args) > 1 else None
        method = method.lower() if isinstance(method, str) else None
        if method == "md5":
            return self._fn_md5(args[:1])
        if method in ("sha224", "sha256", "sha384", "sha512"):
            return Sql(f"encode({method}(convert_to({self.to_text(value)}, 'UTF8')), 'hex')", TEXT)
        raise NotTranslatable("hash() with this method")

    def _fn_to_base64(self, args):
        text = self.to_text(self._node(args[0]))
        return Sql(f"translate(encode(convert_to({text}, 'UTF8'), 'base64'), E'\\n', '')", TEXT)

    def _fn_wordwrap(self, args):
        raise NotTranslatable("wordwrap()")

    def _fn_soundex(self, args):
        raise NotTranslatable("soundex()")

    def _fn_levenshtein(self, args):
        raise NotTranslatable("levenshtein()")

    # --- dates ---

    def _fn_now(self, args):
        return Sql("LOCALTIMESTAMP(3)", DATETIME)

    def _date_part(self, part: str, args):
        value = self._node(args[0])
        if value.kind in (TEXT, COLOR):
            value = Sql(f"q2vt.to_datetime({value.sql})", DATETIME)
        if value.kind not in (DATE, DATETIME, TIME, NULL):
            raise NotTranslatable(f"{part} of a non-date")
        return Sql(f"(extract({part} FROM {value.sql}))::bigint", INT)

    def _fn_year(self, args):
        return self._date_part("year", args)

    def _fn_month(self, args):
        return self._date_part("month", args)

    def _fn_day(self, args):
        return self._date_part("day", args)

    def _fn_hour(self, args):
        return self._date_part("hour", args)

    def _fn_minute(self, args):
        return self._date_part("minute", args)

    def _fn_second(self, args):
        value = self._date_part("second", args)
        return Sql(value.sql.replace("(extract(second FROM", "floor(extract(second FROM", 1), INT)

    def _fn_make_time(self, args):
        h, m, sec = self._args(args, 3)
        hi, mi, si = self.to_int(h), self.to_int(m), self.to_num(sec)
        return Sql(f"(CASE WHEN ({hi}) BETWEEN 0 AND 23 AND ({mi}) BETWEEN 0 AND 59 AND ({si}) >= 0 AND ({si}) < 60 "
                   f"THEN make_time(({hi})::integer, ({mi})::integer, floor({si}) + floor((({si}) - floor({si})) * 1000) / 1000) END)",
                   TIME)

    def _fn_datetime_from_epoch(self, args):
        value = self.to_int(self._node(args[0]))
        zone = _local_time_zone()
        if zone is None:
            raise NotTranslatable("datetime_from_epoch() without a known time zone")
        return Sql(f"(to_timestamp(({value})::numeric / 1000) AT TIME ZONE {quote_literal(zone)})", DATETIME)

    def _fn_day_of_week(self, args):
        return self._date_part("dow", args)

    def _fn_week(self, args):
        return self._date_part("week", args)

    def _fn_make_date(self, args):
        y, m, d = (self.to_int(a) for a in self._args(args, 3))
        return Sql(f"q2vt.make_date({y}, {m}, {d})", DATE)

    def _fn_make_datetime(self, args):
        y, m, d, h, mi, s = self._args(args, 6)
        return Sql(f"q2vt.make_datetime({self.to_int(y)}, {self.to_int(m)}, {self.to_int(d)}, "
                   f"{self.to_int(h)}, {self.to_int(mi)}, {self.to_num(s)})", DATETIME)

    def _fn_epoch(self, args):
        value = self._node(args[0])
        if value.kind not in (DATE, DATETIME, NULL):
            raise NotTranslatable("epoch() of a non-date")
        # QGIS reads the date and time in the exporting machine's time zone.
        zone = _local_time_zone()
        if zone is None:
            raise NotTranslatable("epoch() without a known time zone")
        return Sql(f"(extract(epoch FROM (({value.sql})::timestamp AT TIME ZONE {quote_literal(zone)})) * 1000)::bigint",
                   INT)

    # --- arrays ---

    def _array(self, values: List[Sql]) -> Sql:
        kind = self.common_kind(values) if values else TEXT
        if kind == NULL:
            kind = TEXT
        if kind == GEOM:
            return Sql(f"ARRAY[{', '.join(v.sql for v in values)}]::geometry[]", array_of(GEOM))
        pg = _PG_TYPE.get(kind)
        if pg is None:
            raise NotTranslatable("arrays of this kind")
        items = ", ".join(self.as_kind(v, kind) if v.kind != NULL else "NULL" for v in values)
        return Sql(f"ARRAY[{items}]::{pg}[]", array_of(kind))

    def _fn_array(self, args):
        return self._array(self._args(args))

    def _need_array(self, value: Sql) -> str:
        element = element_kind(value.kind)
        if element is None:
            if value.kind == NULL:
                return TEXT
            raise NotTranslatable("an array function on a non-array")
        return element

    def _fn_array_length(self, args):
        value = self._node(args[0])
        self._need_array(value)
        return Sql(f"cardinality({value.sql})", INT)

    def _fn_array_get(self, args):
        container, index = self._args(args, 2)
        element = self._need_array(container)
        return Sql(f"q2vt.array_get({container.sql}, {self.to_int(index)})", element)

    def _fn_array_first(self, args):
        value = self._node(args[0])
        return Sql(f"({value.sql})[1]", self._need_array(value))

    def _fn_array_last(self, args):
        value = self._node(args[0])
        return Sql(f"({value.sql})[cardinality({value.sql})]", self._need_array(value))

    def _fn_array_contains(self, args):
        container, item = self._args(args, 2)
        element = self._need_array(container)
        value = self.as_kind(item, element) if item.kind != NULL else "NULL"
        return Sql(f"(CASE WHEN ({value}) IS NOT NULL THEN COALESCE({value} = ANY({container.sql}), false) END)", TVL)

    def _fn_array_find(self, args):
        container, item = self._args(args, 2)
        element = self._need_array(container)
        value = self.as_kind(item, element) if item.kind != NULL else "NULL"
        return Sql(f"(CASE WHEN ({value}) IS NOT NULL THEN COALESCE(array_position({container.sql}, {value}) - 1, -1) END)",
                   INT)

    def _fn_array_to_string(self, args):
        values = self._args(args)
        container = values[0]
        self._need_array(container)
        delimiter = self.to_text(values[1]) if len(values) > 1 else "','"
        empty = self.to_text(values[2]) if len(values) > 2 else "''"
        # Empty texts are written as the empty value too.
        items = self._text_array(container)
        return Sql(f"(CASE WHEN ({container.sql}) IS NOT NULL THEN array_to_string(ARRAY(SELECT NULLIF(e, '') "
                   f"FROM unnest({items}) WITH ORDINALITY AS u(e, o) ORDER BY o), {delimiter}, {empty}) END)", TEXT)

    def _fn_string_to_array(self, args):
        values = self._args(args)
        delimiter = self.to_text(values[1]) if len(values) > 1 else "','"
        empty = self.to_text(values[2]) if len(values) > 2 else "''"
        return Sql(f"q2vt.string_to_array({self.to_text(values[0])}, {delimiter}, {empty})", array_of(TEXT))

    def _fn_array_cat(self, args):
        values = self._args(args)
        kinds = {self._need_array(v) for v in values}
        if len(kinds) == 1:
            element = kinds.pop()
            return Sql(" || ".join(f"({v.sql})" for v in values), array_of(element))
        return Sql(" || ".join(f"({self._text_array(v)})" for v in values), array_of(TEXT))

    def _fn_array_append(self, args):
        container, item = self._args(args, 2)
        element = self._need_array(container)
        value = self.as_kind(item, element) if item.kind != NULL else "NULL"
        return Sql(f"(CASE WHEN ({value}) IS NOT NULL THEN array_append({container.sql}, {value}) END)", container.kind)

    def _fn_array_prepend(self, args):
        container, item = self._args(args, 2)
        element = self._need_array(container)
        value = self.as_kind(item, element) if item.kind != NULL else "NULL"
        return Sql(f"(CASE WHEN ({value}) IS NOT NULL THEN array_prepend({value}, {container.sql}) END)", container.kind)

    def _fn_array_distinct(self, args):
        value = self._node(args[0])
        self._need_array(value)
        return Sql(f"q2vt.array_distinct({value.sql})", value.kind)

    def _fn_array_reverse(self, args):
        value = self._node(args[0])
        self._need_array(value)
        return Sql(f"ARRAY(SELECT e FROM unnest({value.sql}) WITH ORDINALITY AS u(e, o) ORDER BY o DESC)",
                   value.kind)

    def _fn_array_sort(self, args):
        value = self._node(args[0])
        element = self._need_array(value)
        ascending = self._static(args[1]) if len(args) > 1 else True
        order = "ASC" if ascending in (True, None, 1) else "DESC"
        # Texts in QGIS's (locale-aware) order: letters before their case.
        other = "DESC" if order == "ASC" else "ASC"
        key = f'q2vt.lower(e) COLLATE "C" {order}, e COLLATE "C" {other}' if element == TEXT else f"e {order}"
        return Sql(f"ARRAY(SELECT e FROM unnest({value.sql}) AS u(e) ORDER BY {key})", value.kind)

    def _fn_array_slice(self, args):
        container, start, stop = self._args(args, 3)
        self._need_array(container)
        return Sql(f"q2vt.array_slice({container.sql}, {self.to_int(start)}, {self.to_int(stop)})",
                   container.kind)

    def _numbers(self, container: Sql) -> Optional[str]:
        """An array's numbers, as rows "x" (QGIS's sums and means skip texts)."""
        element = self._need_array(container)
        if element in _NUMERIC:
            return f"unnest({container.sql}) AS u(x)"
        if element in (TEXT, NULL):
            return None
        raise NotTranslatable("number functions on arrays of this kind")

    def _array_stat(self, args, aggregate: str) -> Sql:
        rows = self._numbers(self._node(args[0]))
        if rows is None:
            return Sql("NULL::double precision", REAL)
        return Sql(f"(SELECT {aggregate} FROM {rows})", REAL)

    def _fn_array_sum(self, args):
        return self._array_stat(args, "sum(x::double precision)")

    def _fn_array_mean(self, args):
        return self._array_stat(args, "avg(x::double precision)")

    def _fn_array_median(self, args):
        return self._array_stat(args, "percentile_cont(0.5) WITHIN GROUP (ORDER BY x::double precision)")

    def _array_extreme(self, args, fn: str) -> Sql:
        container = self._node(args[0])
        element = self._need_array(container)
        if element not in (INT, REAL, TEXT, DATE, DATETIME, TIME):
            raise NotTranslatable(f"array_{fn}() of arrays of this kind")
        a = container.sql
        if element == TEXT:
            # QGIS's (locale-aware) order, as array_sort().
            order = ('q2vt.lower(x) COLLATE "C" ASC, x COLLATE "C" DESC' if fn == "min"
                     else 'q2vt.lower(x) COLLATE "C" DESC, x COLLATE "C" ASC')
            value = f"(SELECT x FROM unnest({a}) AS u(x) WHERE x IS NOT NULL ORDER BY {order} LIMIT 1)"
        else:
            value = f"(SELECT {fn}(x) FROM unnest({a}) AS u(x))"
        if fn == "min":  # A NULL is the smallest value (QGIS).
            value = f"(CASE WHEN array_position({a}, NULL) IS NULL THEN {value} END)"
        return Sql(value, element)

    def _fn_array_min(self, args):
        return self._array_extreme(args, "min")

    def _fn_array_max(self, args):
        return self._array_extreme(args, "max")

    def _fn_array_majority(self, args):
        container = self._node(args[0])
        option = self._static(args[1]) if len(args) > 1 else "all"
        element = self._need_array(container)
        counts = (f"(SELECT x, count(*) AS n FROM unnest({container.sql}) AS u(x) "
                  f"WHERE x IS NOT NULL GROUP BY x) AS c")
        if option == "real_majority":
            return Sql(f"(SELECT c.x FROM {counts} WHERE c.n * 2 > cardinality({container.sql}))", element)
        if option == "median" and element in _NUMERIC:
            return Sql(f"(SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY c.x::double precision) FROM {counts} "
                       f"WHERE c.n = (SELECT max(m.n) FROM {counts.replace(' AS c', ' AS m')}))", REAL)
        # "all" and "any" follow QGIS's hash order.
        raise NotTranslatable(f"array_majority() with the {option!r} option")

    def _same_arrays(self, a: Sql, b: Sql) -> Tuple[str, str, str]:
        """Two arrays of one element kind (texts if their kinds differ)."""
        ka, kb = self._need_array(a), self._need_array(b)
        if ka == kb or b.kind == NULL:
            return a.sql, f"({b.sql})::{self._sql_type(a.kind)}" if b.kind == NULL else b.sql, a.kind
        if a.kind == NULL:
            return f"({a.sql})::{self._sql_type(b.kind)}", b.sql, b.kind
        if {ka, kb} <= set(_NUMERIC):
            return f"({a.sql})::double precision[]", f"({b.sql})::double precision[]", array_of(REAL)
        return self._text_array(a), self._text_array(b), array_of(TEXT)

    def _fn_array_count(self, args):
        container, item = self._args(args, 2)
        element = self._need_array(container)
        value = self.as_kind(item, element) if item.kind != NULL else "NULL"
        return Sql(f"(CASE WHEN ({value}) IS NOT NULL AND ({container.sql}) IS NOT NULL THEN "
                   f"(SELECT count(*) FROM unnest({container.sql}) AS u(x) WHERE x = {value}) END)", INT)

    def _fn_array_all(self, args):
        a, b = self._args(args, 2)
        x, y, _ = self._same_arrays(a, b)
        return Sql(f"(({x}) @> ({y}))", TVL)

    def _fn_array_intersect(self, args):
        a, b = self._args(args, 2)
        x, y, _ = self._same_arrays(a, b)
        return Sql(f"(({x}) && ({y}))", TVL)

    def _fn_array_remove_all(self, args):
        container, item = self._args(args, 2)
        element = self._need_array(container)
        value = self.as_kind(item, element) if item.kind != NULL else f"NULL::{self._sql_type(element)}"
        return Sql(f"(CASE WHEN ({container.sql}) IS NOT NULL THEN ARRAY(SELECT x FROM unnest({container.sql}) "
                   f"WITH ORDINALITY AS u(x, o) WHERE x IS DISTINCT FROM {value} ORDER BY o) END)",
                   container.kind)

    def _fn_array_remove_at(self, args):
        container, index = self._args(args, 2)
        self._need_array(container)
        i, a = self.to_int(index), container.sql
        return Sql(f"(CASE WHEN ({a}) IS NOT NULL AND ({i}) IS NOT NULL THEN ARRAY(SELECT x FROM unnest({a}) "
                   f"WITH ORDINALITY AS u(x, o) WHERE o - 1 <> CASE WHEN ({i}) < 0 THEN cardinality({a}) + ({i}) "
                   f"ELSE ({i}) END ORDER BY o) END)", container.kind)

    def _fn_array_insert(self, args):
        container, index, item = self._args(args, 3)
        element = self._need_array(container)
        value = self.as_kind(item, element) if item.kind != NULL else f"NULL::{self._sql_type(element)}"
        i, a = self.to_int(index), container.sql
        pos = f"GREATEST(LEAST({i}, cardinality({a})), 0)"
        return Sql(f"(CASE WHEN ({a}) IS NOT NULL AND ({i}) IS NOT NULL AND ({value}) IS NOT NULL THEN "
                   f"({a})[1:{pos}] || ARRAY[{value}] || ({a})[{pos} + 1:cardinality({a})] END)", container.kind)

    def _fn_array_replace(self, args):
        values = self._args(args, 2)
        container = values[0]
        element = self._need_array(container)
        if len(values) == 2:
            mapping = values[1]
            if value_kind(mapping.kind) is None:
                raise NotTranslatable("array_replace() without a map")
            items = self._text_array(container)
            return Sql(f"(CASE WHEN ({items}) IS NOT NULL AND ({mapping.sql}) IS NOT NULL THEN "
                       f"ARRAY(SELECT CASE WHEN jsonb_exists({mapping.sql}, x) THEN {mapping.sql} ->> x ELSE x END "
                       f"FROM unnest({items}) WITH ORDINALITY AS u(x, o) ORDER BY o) END)", array_of(TEXT))
        before, after = values[1], values[2]
        if element_kind(before.kind) is not None:
            if element_kind(after.kind) is not None:
                b, c, kind = self._same_arrays(before, after)
                a, b, kind = self._same_arrays(container, Sql(b, kind))
                a, c, kind = self._same_arrays(Sql(a, kind), Sql(c, kind))
                return Sql(f"(CASE WHEN cardinality({b}) = cardinality({c}) THEN ARRAY(SELECT CASE WHEN "
                           f"array_position({b}, x) IS NOT NULL THEN ({c})[array_position({b}, x)] ELSE x END "
                           f"FROM unnest({a}) WITH ORDINALITY AS u(x, o) ORDER BY o) END)", kind)
            a, b, kind = self._same_arrays(container, before)
            value = self.as_kind(after, element_kind(kind)) if after.kind != NULL else "NULL"
            return Sql(f"(CASE WHEN ({value}) IS NOT NULL THEN ARRAY(SELECT CASE WHEN x = ANY({b}) THEN {value} "
                       f"ELSE x END FROM unnest({a}) WITH ORDINALITY AS u(x, o) ORDER BY o) END)", kind)
        kind = element if after.kind in (element, NULL) and before.kind in (element, NULL) else TEXT
        a = container.sql if kind == element else self._text_array(container)
        if before.kind == NULL or after.kind == NULL:
            return Sql(f"NULL::{self._sql_type(array_of(kind))}", array_of(kind))
        b, c = self.as_kind(before, kind), self.as_kind(after, kind)
        return Sql(f"(CASE WHEN ({b}) IS NOT NULL AND ({c}) IS NOT NULL THEN ARRAY(SELECT CASE WHEN x = {b} "
                   f"THEN {c} ELSE x END FROM unnest({a}) WITH ORDINALITY AS u(x, o) ORDER BY o) END)", array_of(kind))

    def _fn_array_prioritize(self, args):
        a, b = self._args(args, 2)
        x, y, kind = self._same_arrays(a, b)
        return Sql(f"(CASE WHEN ({x}) IS NOT NULL AND ({y}) IS NOT NULL THEN ARRAY(SELECT e FROM unnest({x}) "
                   f"WITH ORDINALITY AS u(e, o) ORDER BY array_position({y}, e) NULLS LAST, o) END)", kind)

    # --- maps ---

    def _map_value(self, v: Sql, kind: str) -> str:
        if kind == TEXT:
            return f"to_jsonb({self.to_text(v)})"
        return f"to_jsonb({self.as_kind(v, kind)})"

    def _fn_map(self, args):
        values = self._args(args)
        if len(values) % 2:
            raise NotTranslatable("map() of an odd number of arguments")
        keys, items = values[0::2], values[1::2]
        kind = self.common_kind(items) if items else TEXT
        if kind == NULL:
            kind = TEXT
        if kind == TVL:
            kind = BOOL
        if kind not in (INT, REAL, TEXT, BOOL):
            raise NotTranslatable("maps of this kind of value")
        pairs = ", ".join(f"{self.to_text(k)}, {self._map_value(v, kind)}" for k, v in zip(keys, items))
        # Any NULL argument makes it NULL (QGIS).
        guard = " OR ".join(f"({v.sql}) IS NULL" for v in values)
        built = f"jsonb_build_object({pairs})" if pairs else "'{}'::jsonb"
        return Sql(f"(CASE WHEN {guard} THEN NULL ELSE {built} END)" if guard else built, map_of(kind))

    def _need_map(self, value: Sql) -> str:
        kind = value_kind(value.kind)
        if kind is None:
            if value.kind == NULL:
                return TEXT
            raise NotTranslatable("a map function on a non-map")
        return kind

    def _from_json(self, sql: str, kind: str) -> str:
        return f"({sql})::{_PG_TYPE[kind]}" if kind != TEXT else sql

    def _fn_map_get(self, args):
        m, key = self._args(args, 2)
        kind = self._need_map(m)
        return Sql(self._from_json(f"({m.sql}) ->> {self.to_text(key)}", kind), kind)

    def _fn_map_exist(self, args):
        m, key = self._args(args, 2)
        self._need_map(m)
        return Sql(f"jsonb_exists({m.sql}, {self.to_text(key)})", TVL)

    def _fn_map_akeys(self, args):
        m = self._node(args[0])
        self._need_map(m)
        return Sql(f"(CASE WHEN ({m.sql}) IS NOT NULL THEN ARRAY(SELECT k FROM jsonb_object_keys({m.sql}) AS u(k) "
                   f"ORDER BY k COLLATE \"C\") END)", array_of(TEXT))

    def _fn_map_avals(self, args):
        m = self._node(args[0])
        kind = self._need_map(m)
        return Sql(f"(CASE WHEN ({m.sql}) IS NOT NULL THEN ARRAY(SELECT {self._from_json('v', kind)} FROM "
                   f"jsonb_each_text({m.sql}) AS u(k, v) ORDER BY k COLLATE \"C\") END)", array_of(kind))

    def _fn_map_insert(self, args):
        m, key, value = self._args(args, 3)
        kind = self._need_map(m)
        if value.kind != kind and not (value.kind == TVL and kind == BOOL):
            kind = TEXT  # Any value reads back as text.
        k, v = self.to_text(key), self._map_value(value, kind)
        return Sql(f"(CASE WHEN ({k}) IS NOT NULL AND ({value.sql}) IS NOT NULL THEN "
                   f"({m.sql}) || jsonb_build_object({k}, {v}) END)", map_of(kind))

    def _fn_map_delete(self, args):
        m, key = self._args(args, 2)
        self._need_map(m)
        return Sql(f"(({m.sql}) - {self.to_text(key)})", m.kind)

    def _fn_map_concat(self, args):
        values = self._args(args)
        kinds = {self._need_map(v) for v in values}
        kind = kinds.pop() if len(kinds) == 1 else TEXT
        return Sql(" || ".join(f"({v.sql})" for v in values), map_of(kind))

    def _fn_generate_series(self, args):
        values = self._args(args)
        step = values[2] if len(values) > 2 else Sql("1", INT)
        # QGIS gives NULL for a zero step and a range the step can't walk.
        if all(v.kind == INT for v in values[:2]) and step.kind == INT:
            a, b, c = values[0].sql, values[1].sql, step.sql
            series, kind = f"ARRAY(SELECT generate_series({a}, {b}, {c}))", INT
        else:
            a, b, c = self.to_num(values[0]), self.to_num(values[1]), self.to_num(step)
            series = (f"ARRAY(SELECT generate_series(({a})::numeric, ({b})::numeric, "
                      f"({c})::numeric)::double precision)")
            kind = REAL
        return Sql(f"(CASE WHEN ({c}) > 0 AND ({a}) <= ({b}) OR ({c}) < 0 AND ({a}) >= ({b}) "
                   f"THEN {series} END)", array_of(kind))

    def _fn_array_foreach(self, args):
        container = self._node(args[0])
        element = self._need_array(container)
        u = self._alias("q2vt_u")
        item = self._compiled_with("element", Sql(f"{u}.e", element, container.srid), args[1])
        return self._array_select(item, f"unnest({container.sql}) WITH ORDINALITY AS {u}(e, o)", f"ORDER BY {u}.o")

    def _fn_array_filter(self, args):
        container = self._node(args[0])
        element = self._need_array(container)
        u = self._alias("q2vt_u")
        keep = self._compiled_with("element", Sql(f"{u}.e", element, container.srid), args[1])
        limit = f" LIMIT {self.to_int(self._node(args[2]))}" if len(args) > 2 and self._static(args[2]) else ""
        return Sql(f"ARRAY(SELECT {u}.e FROM unnest({container.sql}) WITH ORDINALITY AS {u}(e, o) "
                   f"WHERE {self.truth(keep)} ORDER BY {u}.o{limit})", container.kind)

    def _array_select(self, item: Sql, source: str, order: str) -> Sql:
        if item.kind == GEOM:
            return Sql(f"ARRAY(SELECT {item.sql} FROM {source} {order})", array_of(GEOM))
        if item.kind == NULL:
            return Sql(f"ARRAY(SELECT NULL::text FROM {source} {order})", array_of(TEXT))
        pg = _PG_TYPE.get(item.kind)
        if pg is None:
            raise NotTranslatable("arrays of this kind")
        return Sql(f"ARRAY(SELECT ({item.sql})::{pg} FROM {source} {order})", array_of(item.kind))

    # --- colours (as QGIS's "r,g,b,a" text) ---

    def _fn_color_rgb(self, args):
        r, g, b = (self.to_num(a) for a in self._args(args, 3))
        return Sql(f"q2vt.rgb(q2vt.color_rgba({r}, {g}, {b}, 255))", COLOR)

    def _fn_color_rgba(self, args):
        r, g, b, a = (self.to_num(v) for v in self._args(args, 4))
        return Sql(f"q2vt.color_rgba({r}, {g}, {b}, {a})", COLOR)

    def _fn_color_hsl(self, args):
        h, s, l = (self.to_num(a) for a in self._args(args, 3))
        return Sql(f"q2vt.rgb(q2vt.color_hsla({h}, {s}, {l}, 255))", COLOR)

    def _fn_color_hsla(self, args):
        h, s, l, a = (self.to_num(v) for v in self._args(args, 4))
        return Sql(f"q2vt.color_hsla({h}, {s}, {l}, {a})", COLOR)

    def _fn_color_hsv(self, args):
        h, s, v = (self.to_num(a) for a in self._args(args, 3))
        return Sql(f"q2vt.rgb(q2vt.color_hsva({h}, {s}, {v}, 255))", COLOR)

    def _fn_color_hsva(self, args):
        h, s, v, a = (self.to_num(x) for x in self._args(args, 4))
        return Sql(f"q2vt.color_hsva({h}, {s}, {v}, {a})", COLOR)

    def _fn_color_cmyk(self, args):
        c, m, y, k = (self.to_num(x) for x in self._args(args, 4))
        return Sql(f"q2vt.rgb(q2vt.color_cmyka({c}, {m}, {y}, {k}, 255))", COLOR)

    def _fn_color_cmyka(self, args):
        c, m, y, k, a = (self.to_num(x) for x in self._args(args, 5))
        return Sql(f"q2vt.color_cmyka({c}, {m}, {y}, {k}, {a})", COLOR)

    def _fn_color_part(self, args):
        color, part = self._args(args, 2)
        exact = "true" if _color_parts_exact() else "false"
        return Sql(f"q2vt.color_part({self.to_text(color)}, {self.to_text(part)}, {exact})", REAL)

    def _fn_set_color_part(self, args):
        color, part, value = self._args(args, 3)
        return Sql(f"q2vt.set_color_part({self.to_text(color)}, {self.to_text(part)}, {self.to_num(value)})",
                   COLOR)

    def _fn_darker(self, args):
        color, factor = self._args(args, 2)
        return Sql(f"q2vt.darker({self.to_text(color)}, {self.to_num(factor)})", COLOR)

    def _fn_lighter(self, args):
        color, factor = self._args(args, 2)
        return Sql(f"q2vt.lighter({self.to_text(color)}, {self.to_num(factor)})", COLOR)

    def _fn_color_mix_rgb(self, args):
        a, b, ratio = self._args(args, 3)
        return Sql(f"q2vt.color_mix({self.to_text(a)}, {self.to_text(b)}, {self.to_num(ratio)})", COLOR)

    def _fn_color_mix(self, args):
        return self._fn_color_mix_rgb(args)

    def _fn_ramp_color(self, args):
        name = self._static(args[0])
        value = self.to_num(self._node(args[1]))
        ramp = None
        if isinstance(name, str):
            ramp = QgsStyle.defaultStyle().colorRamp(name)
        if ramp is None:
            raise NotTranslatable("ramp_color() of a ramp not in the style library")
        # The ramp sampled finely (QGIS interpolates its own stops; 256
        # samples are the same colour to the eye and in 8-bit values).
        samples = []
        for i in range(257):
            c = ramp.color(i / 256)
            samples.append(f"{c.red()},{c.green()},{c.blue()},{c.alpha()}")
        array = "ARRAY[" + ", ".join(quote_literal(s) for s in samples) + "]"
        return Sql(f"q2vt.ramp_sample({array}, {value})", COLOR)

    def _fn_project_color(self, args):
        raise NotTranslatable("project_color()")

    # --- geometry ---

    def _geom(self, node) -> Sql:
        return self.to_geom(self._node(node))

    def _same_srid(self, a: Sql, b: Sql) -> Tuple[str, str, Optional[int]]:
        """Two geometries in one SRID: one made from coordinates (none) takes
        the other's, as QGIS ignores CRSs in these functions."""
        if a.srid == b.srid:
            return a.sql, b.sql, a.srid
        if a.srid is None:
            return f"ST_SetSRID({a.sql}, {b.srid})", b.sql, b.srid
        if b.srid is None:
            return a.sql, f"ST_SetSRID({b.sql}, {a.srid})", a.srid
        return a.sql, f"ST_SetSRID({b.sql}, {a.srid})", a.srid

    def _g1(self, sql_fn: str, args, kind=GEOM, extra: str = ""):
        g = self._geom(args[0])
        return Sql(f"{sql_fn}({g.sql}{extra})", kind, g.srid if kind == GEOM else None)

    def _g2(self, sql_fn: str, args, kind=GEOM):
        a, b = self._geom(args[0]), self._geom(args[1])
        x, y, srid = self._same_srid(a, b)
        return Sql(f"{sql_fn}({x}, {y})", kind, srid if kind == GEOM else None)

    def _measured(self, kind: str) -> Sql:
        """$area / $length / $perimeter as QGIS measures them (q2vt_measure
        of source_geometry.py): on the ellipsoid if the project has one, else
        planar in the layer CRS's units; in the project's units; 0 for a
        geometry of another type."""
        g = self._source().sql
        dimension = 1 if kind == "length" else 2
        fn = {"area": "ST_Area", "length": "ST_Length", "perimeter": "ST_Perimeter"}[kind]
        spec = self.measure if not self._on_parts else None
        if spec is None:
            value = f"{fn}({g})"
        else:
            factor = spec.area_factor if kind == "area" else spec.length_factor
            if spec.geographic_srid is not None:
                value = f"{fn}(geography(ST_Transform({g}, {spec.geographic_srid})), true)"
            else:
                value = f"{fn}({g})"
            if factor != 1:
                value = f"{value} * {factor!r}"
        return Sql(f"(CASE WHEN ({g}) IS NULL THEN NULL WHEN ST_Dimension({g}) = {dimension} "
                   f"THEN {value} ELSE 0.0 END)", REAL)

    def _fn_dollar_area(self, args):
        return self._measured("area")

    def _fn_dollar_length(self, args):
        return self._measured("length")

    def _fn_dollar_perimeter(self, args):
        return self._measured("perimeter")

    def _fn_dollar_x(self, args):
        return Sql(f"q2vt.dollar_x({self._source().sql})", REAL)

    def _fn_dollar_y(self, args):
        return Sql(f"q2vt.dollar_y({self._source().sql})", REAL)

    def _vertex(self, args) -> str:
        """The vertex of $x_at(i) (the feature's) or x_at(geometry, i): 0-based,
        negative from the end; as q2vt.point_n's."""
        g = self._geom(args[0]).sql if len(args) > 1 else self._source().sql
        i = self.to_int(self._node(args[-1]))
        return f"q2vt.point_n({g}, CASE WHEN ({i}) >= 0 THEN ({i}) + 1 ELSE ({i}) END)"

    def _fn_x_at(self, args):
        return Sql(f"ST_X({self._vertex(args)})", REAL)

    def _fn_y_at(self, args):
        return Sql(f"ST_Y({self._vertex(args)})", REAL)

    def _fn_z_at(self, args):
        return Sql(f"ST_Z({self._vertex(args)})", REAL)

    def _fn_m_at(self, args):
        return Sql(f"ST_M({self._vertex(args)})", REAL)

    def _fn_dollar_z(self, args):
        return Sql(f"q2vt.dollar_z({self._source().sql})", REAL)

    def _vertex_range(self, args, fn: str, axis: str) -> Sql:
        g = self._geom(args[0]).sql
        return Sql(f"(SELECT {fn}({axis}(d.geom)) FROM ST_DumpPoints({g}) AS d)", REAL)

    def _fn_z_min(self, args):
        return self._vertex_range(args, "min", "ST_Z")

    def _fn_z_max(self, args):
        return self._vertex_range(args, "max", "ST_Z")

    def _fn_m_min(self, args):
        return self._vertex_range(args, "min", "ST_M")

    def _fn_m_max(self, args):
        return self._vertex_range(args, "max", "ST_M")

    def _fn_is_multipart(self, args):
        g = self._geom(args[0]).sql
        return Sql(f"(ST_GeometryType({g}) IN ('ST_MultiPoint', 'ST_MultiLineString', 'ST_MultiPolygon', "
                   f"'ST_GeometryCollection'))", TVL)

    def _fn_equals(self, args):
        return self._g2("ST_OrderingEquals", args, TVL)

    def _fn_relate(self, args):
        a, b = self._geom(args[0]), self._geom(args[1])
        x, y, _ = self._same_srid(a, b)
        if len(args) < 3:
            return Sql(f"ST_Relate({x}, {y})", TEXT)
        pattern = self.to_text(self._node(args[2]))
        # An invalid pattern is false (QGIS), not an error.
        return Sql(f"(CASE WHEN ({x}) IS NULL OR ({y}) IS NULL OR ({pattern}) IS NULL THEN NULL "
                   f"WHEN ({pattern}) ~ '^[TF*012]{{9}}$' THEN ST_Relate({x}, {y}, {pattern}) ELSE false END)", TVL)

    def _fn_closest_point(self, args):
        return self._g2("ST_ClosestPoint", args)

    def _fn_union(self, args):
        return self._g2("ST_Union", args)

    def _fn_line_substring(self, args):
        g = self._geom(args[0])
        start, end = (self.to_num(v) for v in self._args(args[1:], 2))
        return Sql(f"q2vt.line_substring({g.sql}, {start}, {end})", GEOM, g.srid)

    def _fn_roundness(self, args):
        g = self._geom(args[0]).sql
        return Sql(f"(CASE WHEN ST_GeometryType({g}) = 'ST_Polygon' OR ST_GeometryType({g}) = 'ST_MultiPolygon' "
                   f"AND ST_NumGeometries({g}) = 1 THEN 4 * pi() * ST_Area({g}) / NULLIF(ST_Perimeter({g}) ^ 2, 0) END)",
                   REAL)

    def _fn_length3d(self, args):
        g = self._geom(args[0]).sql
        return Sql(f"(CASE WHEN ST_Dimension({g}) = 1 THEN ST_3DLength({g}) END)", REAL)

    def _fn_densify_by_distance(self, args):
        g = self._geom(args[0])
        distance = self.to_num(self._node(args[1]))
        return Sql(f"(CASE WHEN ({distance}) > 0 THEN ST_Segmentize({g.sql}, {distance}) END)", GEOM, g.srid)

    def _fn_affine_transform(self, args):
        values = self._args(args, 6)
        g = self.to_geom(values[0])
        dx, dy, angle, sx, sy = (self.to_num(v) for v in values[1:6])
        dz = self.to_num(values[6]) if len(values) > 6 else "0"
        if len(values) > 7 and self._static(args[7]) not in (0, 0.0, None):
            raise NotTranslatable("affine_transform() of M values")
        sz = self.to_num(values[8]) if len(values) > 8 else "1"
        if len(values) > 9 and self._static(args[9]) not in (1, 1.0, None):
            raise NotTranslatable("affine_transform() of M values")
        # Scaled, turned anticlockwise, then moved (QGIS).
        r = f"radians({angle})"
        return Sql(f"ST_Affine({g.sql}, ({sx}) * cos({r}), -({sy}) * sin({r}), 0, ({sx}) * sin({r}), "
                   f"({sy}) * cos({r}), 0, 0, 0, {sz}, {dx}, {dy}, {dz})", GEOM, g.srid)

    def _points(self, values: List[Sql]) -> Tuple[List[str], Optional[int]]:
        geoms = [self.to_geom(v) for v in values]
        return [g.sql for g in geoms], self._srid_of(geoms)

    def _fn_make_square(self, args):
        (a, b), srid = self._points(self._args(args, 2)[:2])
        return Sql(f"q2vt.square({a}, {b})", GEOM, srid)

    def _fn_make_triangle(self, args):
        (a, b, c), srid = self._points(self._args(args, 3)[:3])
        return Sql(f"(CASE WHEN ST_GeometryType({a}) = 'ST_Point' AND ST_GeometryType({b}) = 'ST_Point' AND "
                   f"ST_GeometryType({c}) = 'ST_Point' THEN ST_MakePolygon(ST_MakeLine(ARRAY[{a}, {b}, {c}, {a}])) END)",
                   GEOM, srid)

    def _fn_make_rectangle_3points(self, args):
        values = self._args(args, 3)
        (a, b, c), srid = self._points(values[:3])
        option = self.to_int(values[3]) if len(values) > 3 else "0"
        return Sql(f"q2vt.rectangle_3points({a}, {b}, {c}, ({option}) = 1)", GEOM, srid)

    def _fn_make_regular_polygon(self, args):
        values = self._args(args, 3)
        (c, r), srid = self._points(values[:2])
        option = self.to_int(values[3]) if len(values) > 3 else "0"
        return Sql(f"q2vt.regular_polygon({c}, {r}, {self.to_int(values[2])}, ({option}) = 1)", GEOM, srid)

    def _fn_area(self, args):
        return self._g1("ST_Area", args, REAL)

    def _fn_perimeter(self, args):
        return self._g1("ST_Perimeter", args, REAL)

    def _fn_x(self, args):
        return self._g1("q2vt.x", args, REAL)

    def _fn_y(self, args):
        return self._g1("q2vt.y", args, REAL)

    def _fn_z(self, args):
        return self._g1("q2vt.dollar_z", args, REAL)

    def _fn_m(self, args):
        g = self._geom(args[0]).sql
        return Sql(f"(CASE WHEN ST_GeometryType({g}) IN ('ST_Point', 'ST_MultiPoint') AND NOT ST_IsEmpty({g}) "
                   f"THEN ST_M(ST_GeometryN({g}, 1)) END)", REAL)

    def _fn_x_min(self, args):
        return self._g1("ST_XMin", args, REAL)

    def _fn_x_max(self, args):
        return self._g1("ST_XMax", args, REAL)

    def _fn_y_min(self, args):
        return self._g1("ST_YMin", args, REAL)

    def _fn_y_max(self, args):
        return self._g1("ST_YMax", args, REAL)

    def _fn_bounds_width(self, args):
        g = self._geom(args[0])
        return Sql(f"(ST_XMax({g.sql}) - ST_XMin({g.sql}))", REAL)

    def _fn_bounds_height(self, args):
        g = self._geom(args[0])
        return Sql(f"(ST_YMax({g.sql}) - ST_YMin({g.sql}))", REAL)

    def _fn_centroid(self, args):
        return self._g1("q2vt.centroid", args)

    def _fn_point_on_surface(self, args):
        return self._g1("q2vt.point_on_surface", args)

    def _fn_pole_of_inaccessibility(self, args):
        g = self._geom(args[0])
        tolerance = self.to_num(self._node(args[1]))
        return Sql(f"q2vt.pole_of_inaccessibility({g.sql}, {tolerance})", GEOM, g.srid)

    def _fn_boundary(self, args):
        return self._g1("q2vt.boundary", args)

    def _fn_bounds(self, args):
        return self._g1("q2vt.bounds", args)

    def _fn_envelope(self, args):
        return self._g1("ST_Envelope", args)

    def _fn_convex_hull(self, args):
        return self._g1("ST_ConvexHull", args)

    def _fn_buffer(self, args):
        g = self._geom(args[0])
        distance = self.to_num(self._node(args[1]))
        segments = self.to_int(self._node(args[2])) if len(args) > 2 else "8"
        defaults = {3: ("round",), 4: ("round",), 5: (2, 2.0)}
        for i, accepted in defaults.items():
            if len(args) > i and str(self._static(args[i])).lower() not in [str(a) for a in accepted]:
                raise NotTranslatable("buffer() with cap or join styles")
        return Sql(f"q2vt.buffer({g.sql}, {distance}, {segments})", GEOM, g.srid)

    def _fn_single_sided_buffer(self, args):
        g = self._geom(args[0])
        distance = self.to_num(self._node(args[1]))
        segments = self.to_int(self._node(args[2])) if len(args) > 2 else "8"
        return Sql(f"(CASE WHEN ST_Dimension({g.sql}) = 1 THEN q2vt.single_sided_buffer({g.sql}, {distance}, "
                   f"{segments}) END)", GEOM, g.srid)

    def _fn_offset_curve(self, args):
        g = self._geom(args[0])
        distance = self.to_num(self._node(args[1]))
        segments = self.to_int(self._node(args[2])) if len(args) > 2 else "8"
        join = self.to_int(self._node(args[3])) if len(args) > 3 else "1"
        miter = self.to_num(self._node(args[4])) if len(args) > 4 else "2.0"
        return Sql(f"q2vt.offset_curve({g.sql}, {distance}, {segments}, {join}, {miter})", GEOM, g.srid)

    def _fn_intersection(self, args):
        return self._g2("q2vt.intersection", args)

    def _fn_difference(self, args):
        return self._g2("q2vt.difference", args)

    def _fn_sym_difference(self, args):
        return self._g2("ST_SymDifference", args)

    def _fn_combine(self, args):
        return self._g2("ST_Union", args)

    def _fn_intersects(self, args):
        return self._g2("ST_Intersects", args, TVL)

    def _fn_contains(self, args):
        return self._g2("ST_Contains", args, TVL)

    def _fn_within(self, args):
        return self._g2("ST_Within", args, TVL)

    def _fn_touches(self, args):
        return self._g2("ST_Touches", args, TVL)

    def _fn_crosses(self, args):
        return self._g2("ST_Crosses", args, TVL)

    def _fn_overlaps(self, args):
        return self._g2("ST_Overlaps", args, TVL)

    def _fn_disjoint(self, args):
        return self._g2("ST_Disjoint", args, TVL)

    def _fn_intersects_bbox(self, args):
        a, b = self._geom(args[0]), self._geom(args[1])
        x, y, _ = self._same_srid(a, b)
        return Sql(f"ST_Intersects({x}, ST_Envelope({y}))", TVL)

    def _fn_distance(self, args):
        return self._g2("ST_Distance", args, REAL)

    def _fn_shortest_line(self, args):
        return self._g2("ST_ShortestLine", args)

    def _fn_hausdorff_distance(self, args):
        return self._g2("ST_HausdorffDistance", args, REAL)

    def _fn_transform(self, args):
        g = self._geom(args[0])
        source, target = self._static(args[1]), self._static(args[2])
        src, dst = _epsg(source), _epsg(target)
        if src is None or dst is None:
            raise NotTranslatable("transform() between CRSs other than EPSG codes")
        sql = g.sql if g.srid == src else f"ST_SetSRID({g.sql}, {src})"
        return Sql(f"q2vt.transform({sql}, {dst})", GEOM, dst)

    def _fn_make_point(self, args):
        values = self._args(args, 2)
        coords = ", ".join(self.to_num(v) for v in values[:4])
        fn = {2: "ST_MakePoint", 3: "ST_MakePoint", 4: "ST_MakePoint"}[min(len(values), 4)]
        return Sql(f"{fn}({coords})", GEOM)

    def _fn_make_point_m(self, args):
        x, y, m = self._args(args, 3)
        return Sql(f"ST_MakePointM({self.to_num(x)}, {self.to_num(y)}, {self.to_num(m)})", GEOM)

    def _fn_make_line(self, args):
        values = self._args(args)
        if len(values) == 1 and element_kind(values[0].kind) == GEOM:
            return Sql(f"q2vt.make_line({values[0].sql})", GEOM)
        geoms = [self.to_geom(v) for v in values]
        srid = self._srid_of(geoms)
        return Sql(f"q2vt.make_line(ARRAY[{', '.join(g.sql for g in geoms)}]::geometry[])", GEOM, srid)

    def _fn_make_polygon(self, args):
        values = [self.to_geom(v) for v in self._args(args)]
        rings = ", ".join(v.sql for v in values[1:])
        holes = f", ARRAY[{rings}]::geometry[]" if rings else ""
        return Sql(f"ST_MakePolygon(q2vt.as_ring({values[0].sql}){holes})", GEOM, values[0].srid)

    def _fn_make_circle(self, args):
        center = self._geom(args[0])
        radius = self.to_num(self._node(args[1]))
        segments = self.to_int(self._node(args[2])) if len(args) > 2 else "36"
        return Sql(f"q2vt.make_circle({center.sql}, {radius}, {segments})", GEOM, center.srid)

    def _fn_geom_from_wkt(self, args):
        return Sql(f"q2vt.geom_from_wkt({self.to_text(self._node(args[0]))})", GEOM)

    def _fn_geom_from_wkb(self, args):
        raise NotTranslatable("geom_from_wkb()")

    def _fn_geom_to_wkt(self, args):
        g = self._geom(args[0])
        precision = self.to_int(self._node(args[1])) if len(args) > 1 else "8"
        return Sql(f"q2vt.geom_to_wkt({g.sql}, {precision})", TEXT)

    def _fn_is_empty(self, args):
        g = self._geom(args[0])
        return Sql(f"ST_IsEmpty({g.sql})", TVL)

    def _fn_is_empty_or_null(self, args):
        g = self._node(args[0])
        if g.kind == NULL:
            return Sql("true", TVL)
        g = self.to_geom(g)
        return Sql(f"(({g.sql}) IS NULL OR ST_IsEmpty({g.sql}))", TVL)

    def _fn_is_valid(self, args):
        return self._g1("ST_IsValid", args, TVL)

    def _fn_is_closed(self, args):
        return self._g1("q2vt.is_closed", args, TVL)

    def _fn_make_valid(self, args):
        return self._g1("ST_MakeValid", args)

    def _fn_start_point(self, args):
        return self._g1("q2vt.start_point", args)

    def _fn_end_point(self, args):
        return self._g1("q2vt.end_point", args)

    def _fn_point_n(self, args):
        g = self._geom(args[0])
        return Sql(f"q2vt.point_n({g.sql}, {self.to_int(self._node(args[1]))})", GEOM, g.srid)

    def _fn_num_points(self, args):
        return self._g1("ST_NPoints", args, INT)

    def _fn_num_geometries(self, args):
        return self._g1("q2vt.num_geometries", args, INT)

    def _fn_geometry_n(self, args):
        g = self._geom(args[0])
        n = self.to_int(self._node(args[1]))
        return Sql(f"(CASE WHEN ST_NumGeometries({g.sql}) IS NOT NULL AND GeometryType({g.sql}) LIKE 'MULTI%' "
                   f"OR GeometryType({g.sql}) = 'GEOMETRYCOLLECTION' THEN ST_GeometryN({g.sql}, "
                   f"LEAST(GREATEST({n}, -1), 2147483647)::integer) END)", GEOM, g.srid)

    def _fn_num_rings(self, args):
        g = self._geom(args[0])
        return Sql(f"(CASE WHEN ST_Dimension({g.sql}) = 2 THEN ST_NRings({g.sql}) END)", INT)

    def _fn_num_interior_rings(self, args):
        g = self._geom(args[0])
        return Sql(f"(CASE WHEN ST_Dimension({g.sql}) = 2 THEN ST_NRings({g.sql}) - ST_NumGeometries({g.sql}) END)",
                   INT)

    def _fn_exterior_ring(self, args):
        return self._g1("ST_ExteriorRing", args)

    def _fn_interior_ring_n(self, args):
        g = self._geom(args[0])
        return Sql(f"ST_InteriorRingN({g.sql}, {self.to_int(self._node(args[1]))}::integer)", GEOM, g.srid)

    def _fn_nodes_to_points(self, args):
        g = self._geom(args[0])
        ignore_closing = self.truth(self._node(args[1])) if len(args) > 1 else "false"
        return Sql(f"q2vt.nodes_to_points({g.sql}, {ignore_closing})", GEOM, g.srid)

    def _fn_collect_geometries(self, args):
        values = self._args(args)
        if len(values) == 1 and element_kind(values[0].kind) == GEOM:
            return Sql(f"q2vt.collect({values[0].sql})", GEOM)
        geoms = [self.to_geom(v) for v in values]
        return Sql(f"q2vt.collect(ARRAY[{', '.join(g.sql for g in geoms)}]::geometry[])", GEOM,
                   self._srid_of(geoms))

    def _fn_line_interpolate_point(self, args):
        g = self._geom(args[0])
        return Sql(f"q2vt.line_interpolate_point({g.sql}, {self.to_num(self._node(args[1]))})", GEOM, g.srid)

    def _fn_line_interpolate_angle(self, args):
        g = self._geom(args[0])
        d = self.to_num(self._node(args[1]))
        # 0 on a point or past the line's end, as in QGIS.
        return Sql(f"(CASE WHEN ({g.sql}) IS NOT NULL AND ({d}) IS NOT NULL THEN "
                   f"COALESCE(q2vt.line_interpolate_angle({g.sql}, {d}), 0.0) END)", REAL)

    def _fn_line_locate_point(self, args):
        a, b = self._geom(args[0]), self._geom(args[1])
        x, y, _ = self._same_srid(a, b)
        return Sql(f"(CASE WHEN ST_Dimension({x}) = 1 THEN q2vt.line_locate_point({x}, {y}) END)", REAL)

    def _fn_angle_at_vertex(self, args):
        g = self._geom(args[0])
        v = self.to_int(self._node(args[1]))
        return Sql(f"(CASE WHEN ({g.sql}) IS NOT NULL AND ({v}) IS NOT NULL THEN "
                   f"COALESCE(q2vt.angle_at_vertex({g.sql}, {v}), 0.0) END)", REAL)

    def _lines_only(self, sql_fn: str, args) -> Sql:
        """A line function: NULL for other geometries, as in QGIS."""
        g = self._geom(args[0])
        return Sql(f"(CASE WHEN ST_Dimension({g.sql}) = 1 THEN {sql_fn}({g.sql}) END)", GEOM, g.srid)

    def _fn_line_merge(self, args):
        return self._lines_only("ST_LineMerge", args)

    def _fn_reverse(self, args):
        g = self._geom(args[0])
        # A multipoint or multipolygon stays as it is (its parts aren't curves).
        return Sql(f"(CASE WHEN ST_Dimension({g.sql}) = 1 THEN ST_Reverse({g.sql}) WHEN ST_GeometryType({g.sql}) "
                   f"IN ('ST_MultiPoint', 'ST_MultiPolygon') THEN {g.sql} END)",
                   GEOM, g.srid)

    def _fn_simplify(self, args):
        g = self._geom(args[0])
        return Sql(f"ST_Simplify({g.sql}, {self.to_num(self._node(args[1]))})", GEOM, g.srid)

    def _fn_simplify_vw(self, args):
        g = self._geom(args[0])
        return Sql(f"ST_SimplifyVW({g.sql}, power({self.to_num(self._node(args[1]))}, 2))", GEOM, g.srid)

    def _fn_smooth(self, args):
        g = self._geom(args[0])
        iterations = self.to_int(self._node(args[1])) if len(args) > 1 else "1"
        for i, default in ((2, 0.25), (3, -1), (4, 180)):
            if len(args) > i and self._static(args[i]) not in (default, float(default)):
                raise NotTranslatable("smooth() with an offset, minimum length or angle")
        return Sql(f"ST_ChaikinSmoothing({g.sql}, LEAST(GREATEST({iterations}, 1), 5)::integer, "
                   f"ST_Dimension({g.sql}) <> 2)", GEOM, g.srid)

    def _fn_translate(self, args):
        g = self._geom(args[0])
        dx, dy = self.to_num(self._node(args[1])), self.to_num(self._node(args[2]))
        return Sql(f"ST_Translate({g.sql}, {dx}, {dy})", GEOM, g.srid)

    def _fn_rotate(self, args):
        g = self._geom(args[0])
        angle = self.to_num(self._node(args[1]))
        if len(args) > 2 and self._node(args[2]).kind != NULL:
            center = self._geom(args[2])
            _, c, _ = self._same_srid(g, center)
            return Sql(f"ST_Rotate({g.sql}, -radians({angle}), {c})", GEOM, g.srid)
        return Sql(f"ST_Rotate({g.sql}, -radians({angle}), q2vt.bounds_center({g.sql}))", GEOM, g.srid)

    def _fn_scale(self, args):
        g = self._geom(args[0])
        sx, sy = self.to_num(self._node(args[1])), self.to_num(self._node(args[2]))
        if len(args) > 3 and self._node(args[3]).kind != NULL:
            center = self._geom(args[3])
            _, c, _ = self._same_srid(g, center)
        else:
            c = f"q2vt.bounds_center({g.sql})"
        return Sql(f"ST_Scale({g.sql}, ST_MakePoint({sx}, {sy}), {c})", GEOM, g.srid)

    def _fn_azimuth(self, args):
        return self._g2("q2vt.azimuth", args, REAL)

    def _fn_project(self, args):
        g = self._geom(args[0])
        distance = self.to_num(self._node(args[1]))
        azimuth = self.to_num(self._node(args[2])) if len(args) > 2 else "pi() / 2"
        if len(args) > 3:
            elevation = self._static(args[3])
            if not isinstance(elevation, (int, float)) or abs(elevation - 1.5707963267948966) > 1e-12:
                raise NotTranslatable("project() with an elevation")
        return Sql(f"(CASE WHEN GeometryType({g.sql}) = 'POINT' THEN ST_Translate({g.sql}, "
                   f"{distance} * sin({azimuth}), {distance} * cos({azimuth})) END)", GEOM, g.srid)

    def _fn_flip_coordinates(self, args):
        return self._g1("ST_FlipCoordinates", args)

    def _fn_force_rhr(self, args):
        return self._g1("ST_ForcePolygonCW", args)

    def _fn_force_polygon_cw(self, args):
        return self._g1("ST_ForcePolygonCW", args)

    def _fn_force_polygon_ccw(self, args):
        return self._g1("ST_ForcePolygonCCW", args)

    def _fn_minimal_circle(self, args):
        g = self._geom(args[0])
        segments = self.to_int(self._node(args[1])) if len(args) > 1 else "36"
        return Sql(f"ST_MinimumBoundingCircle({g.sql}, GREATEST(({segments}) / 4, 1)::integer)", GEOM, g.srid)

    def _fn_oriented_bbox(self, args):
        return self._g1("ST_OrientedEnvelope", args)

    def _fn_concave_hull(self, args):
        g = self._geom(args[0])
        ratio = self.to_num(self._node(args[1]))
        holes = self.truth(self._node(args[2])) if len(args) > 2 else "false"
        return Sql(f"ST_ConcaveHull({g.sql}, {ratio}, {holes})", GEOM, g.srid)

    def _fn_delaunay_triangulation(self, args):
        return self._g1("ST_DelaunayTriangles", args)

    def _fn_straight_distance_2d(self, args):
        g = self._geom(args[0])
        return Sql(f"(CASE WHEN GeometryType({g.sql}) = 'LINESTRING' THEN "
                   f"ST_Distance(ST_StartPoint({g.sql}), ST_EndPoint({g.sql})) END)", REAL)

    def _fn_sinuosity(self, args):
        g = self._geom(args[0])
        return Sql(f"(CASE WHEN GeometryType({g.sql}) = 'LINESTRING' THEN q2vt.div(ST_Length({g.sql}), "
                   f"ST_Distance(ST_StartPoint({g.sql}), ST_EndPoint({g.sql}))) END)", REAL)

    def _fn_geometry_type(self, args):
        return self._g1("q2vt.geometry_type", args, TEXT)

    def _fn_close_line(self, args):
        return self._g1("q2vt.close_line", args)

    def _fn_segments_to_lines(self, args):
        return self._g1("q2vt.segments_to_lines", args)

    def _fn_extend(self, args):
        g = self._geom(args[0])
        start, end = self.to_num(self._node(args[1])), self.to_num(self._node(args[2]))
        return Sql(f"q2vt.extend({g.sql}, {start}, {end})", GEOM, g.srid)

    def _fn_main_angle(self, args):
        return self._g1("q2vt.main_angle", args, REAL)

    def _fn_inclination(self, args):
        raise NotTranslatable("inclination()")


# SQL cheap enough to repeat at each use of a variable: a column, a literal.
_SIMPLE_SQL = re.compile(r"""(?:[A-Za-z_][\w.]*|"(?:[^"]|"")*"|b\."(?:[^"]|"")*"|NULL|true|false"""
                         r"""|-?[0-9.]+(?:e[-+]?[0-9]+)?|'(?:[^']|'')*')(?:::[a-z ]+(?:\[\])?)?""")


@dataclass(frozen=True)
class MeasureSpec:
    """How QGIS measures a layer's features: on the ellipsoid of the
    geographic CRS ``geographic_srid`` (None: planar, in the layer CRS's
    units), the results multiplied into the project's units."""
    geographic_srid: Optional[int]
    length_factor: float
    area_factor: float


# QGIS ellipsoid acronyms and the EPSG ellipsoids they are.
_ELLIPSOID_ACRONYMS = {"WGS84": 7030, "GRS80": 7019, "INTL": 7022, "CLRK66": 7008, "CLRK80": 7012,
                       "BESSEL": 7004, "KRASS": 7024, "AIRY": 7001, "MOD_AIRY": 7002, "WGS72": 7043}


def measure_spec(measure: Tuple[str, str, int, int]) -> MeasureSpec:
    """A MeasureSpec from a rule group's measure (layer CRS, project
    ellipsoid, distance unit, area unit: RulesExporter._measure)."""
    from qgis.core import Qgis, QgsCoordinateReferenceSystem, QgsUnitTypes
    crs_text, ellipsoid, distance_unit, area_unit = measure
    distance_unit, area_unit = Qgis.DistanceUnit(int(distance_unit)), Qgis.AreaUnit(int(area_unit))
    if ellipsoid:
        # An EPSG ellipsoid 70NN is the ellipsoid of geographic CRS 40NN
        # ("unknown datum based upon" it), which PostGIS's geography
        # measures on; others are measured on WGS 84's (within 0.1 %).
        code = None
        match = re.fullmatch(r"EPSG:(70\d\d)", ellipsoid.strip(), re.IGNORECASE)
        if match:
            code = int(match.group(1))
        else:
            code = _ELLIPSOID_ACRONYMS.get(ellipsoid.strip().upper())
        geographic = 4326 if code in (None, 7030) else 4000 + code - 7000
        return MeasureSpec(geographic,
                           QgsUnitTypes.fromUnitToUnitFactor(Qgis.DistanceUnit.Meters, distance_unit),
                           QgsUnitTypes.fromUnitToUnitFactor(Qgis.AreaUnit.SquareMeters, area_unit))
    crs = QgsCoordinateReferenceSystem(crs_text)
    if not crs.isValid():
        crs = QgsCoordinateReferenceSystem.fromWkt(crs_text)
    units = crs.mapUnits() if crs.isValid() else Qgis.DistanceUnit.Meters
    return MeasureSpec(None, QgsUnitTypes.fromUnitToUnitFactor(units, distance_unit),
                       QgsUnitTypes.fromUnitToUnitFactor(QgsUnitTypes.distanceToAreaUnit(units), area_unit))


_EXACT_COLOR_PARTS: List[bool] = []


def _color_parts_exact() -> bool:
    """Whether this QGIS's color_part() gives fractions (QGIS 4) rather
    than whole numbers (QGIS 3): asked of QGIS itself, once."""
    if not _EXACT_COLOR_PARTS:
        value = QgsExpression("color_part('10,200,30', 'hue')").evaluate()
        _EXACT_COLOR_PARTS.append(isinstance(value, float) and value != round(value))
    return _EXACT_COLOR_PARTS[0]


def _local_time_zone() -> Optional[str]:
    """The machine's time zone (IANA id), which QGIS reads dates in."""
    try:
        from qgis.PyQt.QtCore import QTimeZone
        zone = bytes(QTimeZone.systemTimeZoneId()).decode("ascii")
    except Exception:  # noqa: BLE001
        return None
    return zone if re.fullmatch(r"[A-Za-z0-9_+\-]+(?:/[A-Za-z0-9_+\-]+)*", zone or "") else None


def _epsg(authid) -> Optional[int]:
    if isinstance(authid, str):
        match = re.fullmatch(r"\s*EPSG:(\d+)\s*", authid, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


# Qt date format tokens and their PostgreSQL to_char equivalents, longest first.
_QT_DATE_TOKENS = [
    ("dddd", "FMDay"), ("ddd", "Dy"), ("dd", "DD"), ("d", "FMDD"),
    ("MMMM", "FMMonth"), ("MMM", "Mon"), ("MM", "MM"), ("M", "FMMM"),
    ("yyyy", "YYYY"), ("yy", "YY"),
    ("HH", "HH24"), ("H", "FMHH24"), ("hh", "HH24"), ("h", "FMHH24"),
    ("mm", "MI"), ("m", "FMMI"), ("ss", "SS"), ("s", "FMSS"),
    ("zzz", "MS"), ("z", "FMMS"), ("AP", "AM"), ("ap", "am"), ("A", "AM"), ("a", "am"),
]


def _qt_date_format(pattern: str) -> str:
    """A Qt date format (QDateTime::toString) as a to_char() format."""
    # With AM / PM in the format, h and hh are the 12-hour clock.
    unquoted = re.sub(r"'[^']*'?", "", pattern)
    twelve = bool(re.search(r"[aA]", unquoted))
    out, i = [], 0
    while i < len(pattern):
        if pattern[i] == "'":
            end = pattern.find("'", i + 1)
            if end < 0:
                end = len(pattern)
            text = pattern[i + 1:end] or "'"
            out.append('"' + text.replace('"', '\\"') + '"')
            i = end + 1
            continue
        for token, pg in _QT_DATE_TOKENS:
            if pattern.startswith(token, i):
                if twelve and token in ("hh", "h"):
                    pg = pg.replace("HH24", "HH12")
                out.append(pg)
                i += len(token)
                break
        else:
            ch = pattern[i]
            out.append(f'"{ch}"' if ch.isalpha() else ch)
            i += 1
    return "".join(out)
