"""
Draw a Flume System's graph matching the publication style for the conference paper.

Each analysis is a rounded frame around a rounded inner box holding its name.
The frame shows the node type (analysis or top-level analysis); the inner box
shows the class of the analysis (e.g. an Amigo block type), or repeats the
frame color. A legend of colored swatches is drawn below the graph.

Usage
-----
    from styled_dag import draw_dag
    draw_dag(system, style, "output/my_dag")

``style`` is a dict with these entries (see buckling/buckling.py for an
example):

    graph, node, top_level_node, edge
        graphviz attributes (https://graphviz.org/doc/info/attrs.html) of the
        graph, the frames of all nodes, the frames of top-level analyses
        (applied over "node") and the edges. The frame uses "color",
        "fillcolor", "penwidth", "fontname" and "fontsize".
    node_types
        {AnalysisClass: {"color": c}}: inner box border color c (and fill c
        tinted by "inner_tint", unless a "fillcolor" is given) for instances of
        that class. Other nodes repeat their frame color.
    node_labels
        {obj_name: display text}; "\\n" starts a new line.
    inner_tint
        Amount of the inner box color kept when tinting it toward white for
        its fill (like TikZ's color!25 for 0.25).
    inner_box
        Geometry in points: "penwidth" of the inner box, "gap" between the
        frame and the inner box, "padding" around the text, and the inner
        box's "min_width" / "min_height".
    legend
        {text: swatch}, in the order shown. A swatch is
            {"color": c}                  an inner box with border c (c may be
                                          a list, giving one swatch each)
            {"color": c, "frame": True}   a frame of color c around a white box
        plus optional "node_type": AnalysisClass, to show the entry only if
        the graph has a node of that class, and "row": n, to put it in legend
        row n (default 0). Each row is centered under the graph.
    legend_gap
        Space in points between the graph and the legend.

Graphviz draws rounded corners with a fixed radius of ~12 pt, so draw at a
large scale (e.g. 3x the TikZ sizes) and scale the vector output down.
"""

from html import escape

import graphviz as gv


def draw_dag(system, style, filename, format="pdf"):
    """Render ``system``'s graph in ``style`` to ``filename``.``format``."""
    graph = gv.Digraph(
        name=system.sys_name.upper(),
        graph_attr=style["graph"],
        node_attr=style["node"],
        edge_attr=style["edge"],
    )

    nodes, edges = [], {}
    for analysis in system.top_level_analysis_list:
        stack = analysis.stack if hasattr(analysis, "stack") else analysis._make_stack()
        if not analysis.connected:
            analysis.analyze()

        for i, sub in enumerate(stack):
            if sub not in nodes:
                nodes.append(sub)
                frame = dict(style["node"])
                if sub in system.top_level_analysis_list:
                    frame.update(style["top_level_node"])
                inner = {}
                for cls, attrs in style["node_types"].items():
                    if isinstance(sub, cls):
                        inner.update(attrs)
                text = style["node_labels"].get(sub.obj_name, sub.obj_name)
                graph.node(
                    sub.obj_name,
                    _node_label(
                        text, frame, inner, style["inner_tint"], style["inner_box"]
                    ),
                    shape="plain",
                    style="solid",
                    fontname=frame.get("fontname", "Helvetica"),
                )

            # One edge per (source, target) pair, however many variables it carries
            if i > 0 and hasattr(sub, "connects"):
                for source in sub.connects.values():
                    edges[source.obj_name, sub.obj_name] = None

    for source, target in edges:
        graph.edge(source, target)

    # Drop legend entries for classes that are not in this graph
    legend = {
        text: attrs
        for text, attrs in style["legend"].items()
        if "node_type" not in attrs
        or any(isinstance(n, attrs["node_type"]) for n in nodes)
    }
    if legend:
        graph.attr(label=_legend_label(style, legend), labelloc="b", labeljust="c")

    graph.render(filename=filename, cleanup=True, format=format)
    return graph


def _tint(color, amount):
    """
    Opaque ``#RRGGBB`` color: ``color`` mixed with white, keeping ``amount`` (0
    to 1) of the color. A ``#RRGGBBAA`` color uses its alpha as the amount.
    """
    hexes = color.lstrip("#")
    if len(hexes) == 8:
        amount = int(hexes[6:], 16) / 255
    return "#" + "".join(
        f"{round(255 - amount * (255 - int(hexes[i:i + 2], 16))):02X}"
        for i in (0, 2, 4)
    )


def _node_label(text, frame, inner, tint, box):
    """HTML-like label of a node: a rounded frame around a rounded inner box holding the text."""
    inner_color = inner.get("color", frame.get("color", "black"))
    if "fillcolor" in inner:
        inner_fill = _tint(inner["fillcolor"], 1.0)
    else:
        inner_fill = _tint(inner_color, tint)
    width = max(1, round(float(frame.get("penwidth", 1))))
    inner_width = max(1, round(float(box.get("penwidth", 1))))
    size = ""
    if box.get("min_width"):
        size += f' WIDTH="{round(float(box["min_width"]))}"'
    if box.get("min_height"):
        size += f' HEIGHT="{round(float(box["min_height"]))}"'
    lines = "<BR/>".join(escape(line) for line in text.split("\n"))
    return (
        f'<<TABLE STYLE="rounded" BORDER="{width}" COLOR="{frame.get("color", "black")}" '
        f'BGCOLOR="{frame.get("fillcolor", "white")}" CELLBORDER="0" '
        f'CELLSPACING="{round(float(box.get("gap", 3)))}" CELLPADDING="0"><TR><TD>'
        f'<TABLE STYLE="rounded" BORDER="{inner_width}" COLOR="{inner_color}" '
        f'BGCOLOR="{inner_fill}" CELLBORDER="0" CELLSPACING="0" '
        f'CELLPADDING="{round(float(box.get("padding", 5)))}">'
        f"<TR><TD{size}>{lines}</TD></TR></TABLE>"
        f"</TD></TR></TABLE>>"
    )


def _legend_label(style, legend):
    """HTML-like graph label holding the legend: one centered block of swatches per row."""
    node = style["node"]
    frame_width = max(1, round(float(node.get("penwidth", 1))))
    inner_width = max(1, round(float(style["inner_box"].get("penwidth", 1))))
    # Swatch size scales with the font (about 1.75 x 1.05 em, like the TikZ legends)
    fontsize = float(node.get("fontsize", 14))
    sw_w, sw_h = round(1.75 * fontsize), round(1.05 * fontsize)
    inset = round(0.25 * fontsize)
    size = f'WIDTH="{sw_w}" HEIGHT="{sw_h}" FIXEDSIZE="TRUE"'
    spacing = round(0.3 * fontsize)

    entries = []
    for text, attrs in legend.items():
        colors = (
            attrs["color"] if isinstance(attrs["color"], list) else [attrs["color"]]
        )
        swatches = ""
        for color in colors:
            if attrs.get("frame"):
                # Frame (color at 50%) around a white interior; the inset is
                # measured from the outer edge, like the TikZ frame swatches
                gap = max(1, inset - frame_width)
                swatches += (
                    f'<TD {size}><TABLE STYLE="rounded" BORDER="{frame_width}" COLOR="{color}" '
                    f'BGCOLOR="{color}80" CELLBORDER="0" CELLSPACING="{gap}" CELLPADDING="0">'
                    f'<TR><TD BGCOLOR="white" STYLE="rounded" '
                    f'WIDTH="{max(1, sw_w - 2 * (frame_width + gap))}" '
                    f'HEIGHT="{max(1, sw_h - 2 * (frame_width + gap))}" FIXEDSIZE="TRUE">'
                    f"</TD></TR></TABLE></TD>"
                )
            else:
                swatches += (
                    f'<TD BGCOLOR="{_tint(color, style["inner_tint"])}" COLOR="{color}" '
                    f'BORDER="{inner_width}" STYLE="rounded" {size}></TD>'
                )
        entries.append((int(attrs.get("row", 0)), swatches, text))

    # Each row is a block between two empty cells: graphviz stretches a table
    # to fill its cell, and the empty cells take up the extra width instead,
    # so the block keeps its natural width and is centered
    rows = ""
    for row in sorted({r for r, _, _ in entries}):
        cells = ""
        for i, (_, swatches, text) in enumerate(e for e in entries if e[0] == row):
            if i:  # space between entries (none at the ends, so rows center)
                cells += f'<TD WIDTH="{round(fontsize)}"></TD>'
            cells += (
                f'<TD><TABLE BORDER="0" CELLSPACING="{spacing}" CELLPADDING="0"><TR>'
                f'{swatches}</TR></TABLE></TD><TD ALIGN="LEFT">{escape(text)}</TD>'
            )
        rows += (
            '<TR><TD><TABLE BORDER="0" CELLSPACING="0" CELLPADDING="0"><TR><TD></TD><TD>'
            f'<TABLE BORDER="0" CELLSPACING="{spacing}" CELLPADDING="0"><TR>{cells}</TR></TABLE>'
            "</TD><TD></TD></TR></TABLE></TD></TR>"
        )

    font = f'FACE="{node.get("fontname", "Helvetica")}" POINT-SIZE="{node.get("fontsize", 14)}"'
    gap = round(float(style["legend_gap"]))
    return (
        f'<<FONT {font}><TABLE BORDER="0" CELLSPACING="0" CELLPADDING="0">'
        + (f'<TR><TD HEIGHT="{gap}"></TD></TR>' if gap else "")
        + rows
        + "</TABLE></FONT>>"
    )
