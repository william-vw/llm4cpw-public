#!/usr/bin/env python3
"""
Add bpmn:incoming / bpmn:outgoing child elements to a BPMN file.

For every <bpmn:sequenceFlow id=F sourceRef=S targetRef=T> the script:
  * adds  <bpmn:outgoing>F</bpmn:outgoing>  to the element whose id == S
  * adds  <bpmn:incoming>F</bpmn:incoming>  to the element whose id == T

Usage:
    python add_incoming_outgoing.py input.bpmn [output.bpmn]

If no output path is given, "<input>.fix.bpmn" is written next to the input.
Requires lxml:  pip install lxml
"""

import sys
from lxml import etree

# The BPMN 2.0 "MODEL" namespace that the bpmn: prefix maps to.
BPMN_NS = "http://www.omg.org/spec/BPMN/20100524/MODEL"

# Diagram-interchange namespaces used by add_dummy_di().
BPMNDI_NS = "http://www.omg.org/spec/BPMN/20100524/DI"
DI_NS = "http://www.omg.org/spec/DD/20100524/DI"
DC_NS = "http://www.omg.org/spec/DD/20100524/DC"

TASK_TYPES = {
    "task", "userTask", "serviceTask", "scriptTask", "businessRuleTask",
    "manualTask", "sendTask", "receiveTask", "subProcess", "callActivity",
    "transaction", "adHocSubProcess",
}
EVENT_TYPES = {
    "startEvent", "endEvent", "intermediateCatchEvent",
    "intermediateThrowEvent", "boundaryEvent",
}
GATEWAY_TYPES = {
    "exclusiveGateway", "parallelGateway", "inclusiveGateway",
    "eventBasedGateway", "complexGateway",
}
DATA_TYPES = {"dataObjectReference", "dataStoreReference"}
FLOW_TYPES = {"sequenceFlow", "messageFlow", "association"}

# Standard BPMN shape sizes (width, height), keyed by local element tag name.
_SHAPE_SIZES = {
    **{t: (100, 80) for t in TASK_TYPES},
    **{t: (36, 36) for t in EVENT_TYPES},
    **{t: (50, 50) for t in GATEWAY_TYPES},
    **{t: (36, 50) for t in DATA_TYPES},
}

_GRID_COLUMNS = 6
_COLUMN_SPACING = 150
_ROW_SPACING = 120


def _local_name(el):
    return etree.QName(el).localname


def _add_sub(parent, kind, flow_id):
    """Add <bpmn:{kind}>flow_id</bpmn:{kind}> to parent, unless it's already there."""
    tag = f"{{{BPMN_NS}}}{kind}"
    for existing in parent.findall(tag):
        if existing.text == flow_id:
            return False
    el = etree.SubElement(parent, tag)
    el.text = flow_id
    return True


def add_incoming_outgoing(in_path, out_path):
    parser = etree.XMLParser(remove_blank_text=False)
    tree = etree.parse(in_path, parser)

    root = tree.getroot()

    by_id = {}
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        el_id = el.get("id")
        if el_id is not None:
            by_id.setdefault(el_id, el)

    for flow in root.iter(f"{{{BPMN_NS}}}sequenceFlow"):
        flow_id = flow.get("id")
        source_ref = flow.get("sourceRef")
        target_ref = flow.get("targetRef")

        if not flow_id:
            print("sequenceFlow without id, skipped")
            continue

        source = by_id.get(source_ref)
        if source is None:
            print(f"{flow_id}: sourceRef '{source_ref}' not found")
        else:
            _add_sub(source, "outgoing", flow_id)

        target = by_id.get(target_ref)
        if target is None:
            print(f"{flow_id}: targetRef '{target_ref}' not found")
        else:
            _add_sub(target, "incoming", flow_id)

    tree.write(out_path, xml_declaration=True, encoding="UTF-8", pretty_print=True)


def add_dummy_di(in_path, out_path, columns=_GRID_COLUMNS):
    """Add a placeholder bpmndi:BPMNDiagram section to a DI-less BPMN file.

    This does not compute a real layout - it walks the top-level flow nodes
    of <bpmn:process> in document order and places them on a naive grid
    (fixed spacing, standard size per element type), then connects
    sequenceFlow/messageFlow/association edges with a straight 2-point
    waypoint from the source shape's right edge to the target shape's left
    edge. That's enough for DI-aware consumers (which otherwise skip any
    element without bounds/waypoints) to render something, without claiming
    to be a meaningful diagram layout.

    If the file already has a BPMNPlane, it's left untouched (nothing is
    written twice) and the function returns False. Nested elements (e.g.
    inside an expanded subProcess) and pool/lane containers are not laid
    out - this only covers a single top-level process.
    """
    parser = etree.XMLParser(remove_blank_text=False)
    tree = etree.parse(in_path, parser)
    root = tree.getroot()

    if root.find(f".//{{{BPMNDI_NS}}}BPMNPlane") is not None:
        print("BPMN file already has a BPMNPlane, skipped")
        tree.write(out_path, xml_declaration=True, encoding="UTF-8", pretty_print=True)
        return False

    process = root.find(f"{{{BPMN_NS}}}process")
    if process is None:
        raise ValueError("no bpmn:process element found")

    shape_nodes = [el for el in process if _local_name(el) in _SHAPE_SIZES]
    edge_nodes = [el for el in process if _local_name(el) in FLOW_TYPES]

    bounds_by_id = {}
    for i, el in enumerate(shape_nodes):
        width, height = _SHAPE_SIZES[_local_name(el)]
        col, row = i % columns, i // columns
        bounds_by_id[el.get("id")] = (col * _COLUMN_SPACING, row * _ROW_SPACING, width, height)

    diagram = etree.SubElement(
        root,
        f"{{{BPMNDI_NS}}}BPMNDiagram",
        nsmap={"bpmndi": BPMNDI_NS, "di": DI_NS, "dc": DC_NS},
    )
    diagram.set("id", "BPMNDiagram_dummy")

    plane = etree.SubElement(diagram, f"{{{BPMNDI_NS}}}BPMNPlane")
    plane.set("id", "BPMNPlane_dummy")
    plane.set("bpmnElement", process.get("id"))

    for el in shape_nodes:
        el_id = el.get("id")
        x, y, width, height = bounds_by_id[el_id]
        shape = etree.SubElement(plane, f"{{{BPMNDI_NS}}}BPMNShape")
        shape.set("id", f"{el_id}_di")
        shape.set("bpmnElement", el_id)
        bounds_el = etree.SubElement(shape, f"{{{DC_NS}}}Bounds")
        bounds_el.set("x", str(x))
        bounds_el.set("y", str(y))
        bounds_el.set("width", str(width))
        bounds_el.set("height", str(height))

    for el in edge_nodes:
        el_id = el.get("id")
        source_bounds = bounds_by_id.get(el.get("sourceRef"))
        target_bounds = bounds_by_id.get(el.get("targetRef"))
        if source_bounds is None or target_bounds is None:
            print(f"{el_id}: sourceRef/targetRef not laid out, edge skipped")
            continue

        sx, sy, sw, sh = source_bounds
        tx, ty, tw, th = target_bounds
        edge = etree.SubElement(plane, f"{{{BPMNDI_NS}}}BPMNEdge")
        edge.set("id", f"{el_id}_di")
        edge.set("bpmnElement", el_id)
        wp1 = etree.SubElement(edge, f"{{{DI_NS}}}waypoint")
        wp1.set("x", str(sx + sw))
        wp1.set("y", str(sy + sh / 2))
        wp2 = etree.SubElement(edge, f"{{{DI_NS}}}waypoint")
        wp2.set("x", str(tx))
        wp2.set("y", str(ty + th / 2))

    tree.write(out_path, xml_declaration=True, encoding="UTF-8", pretty_print=True)
    return True

# ---------------------------------------------------------------------------
# pm4py workaround: intermediate events
# ---------------------------------------------------------------------------

def intermediate_events_to_tasks(src_path, dst_path):
    """
    Write a copy of the BPMN file at src_path to dst_path in which every
    intermediateCatchEvent / intermediateThrowEvent is rewritten as a task
    (same id, name and flows; event definitions are dropped).

    pm4py.convert_to_petri_net() silently ignores any node that is not a task,
    start/end event or gateway. An intermediate event on a path therefore
    breaks the path in the resulting net (e.g. a parallel branch no longer
    reaches its join), which makes LTL checks give wrong answers.

    Returns the number of events rewritten.
    """
    tree = etree.parse(str(src_path))
    root = tree.getroot()
    count = 0
    for ev in list(root.iter()):
        if not isinstance(ev.tag, str):
            continue
        if _local_name(ev) not in ("intermediateCatchEvent", "intermediateThrowEvent"):
            continue
        ev.tag = etree.QName(BPMN_NS, "task")
        for child in list(ev):
            if _local_name(child).endswith("EventDefinition"):
                ev.remove(child)
        count += 1

    tree.write(str(dst_path), xml_declaration=True, encoding="UTF-8")
    return count


def remove_loops(src_path, dst_path):
    """
    Write a copy of the BPMN file at src_path to dst_path in which every
    loop-back sequence flow is removed, so that the model is acyclic.

    Loop-back flows are the back edges of a depth-first search over the
    sequence flows, starting at the start events (an edge into a node that is
    still on the DFS stack). Every loop thus runs at most once; the
    branch that would have repeated is pruned (see below). This is a deliberate simplification
    applied to all models alike: with loops, a branch that spins forever
    starves the other parallel branches (or the end of the process) and
    makes "eventually" constraints fail on runs no real process instance
    follows.

    Returns the number of flows removed.
    """
    tree = etree.parse(str(src_path))
    root = tree.getroot()
    ns = {"b": BPMN_NS}
    flows = list(root.iterfind(".//b:sequenceFlow", ns))
    out = {}
    for f in flows:
        out.setdefault(f.get("sourceRef"), []).append(f)

    starts = [e.get("id") for e in root.iterfind(".//b:startEvent", ns)]
    state = {}                 # node id -> 1 (on stack) / 2 (done)
    back = []
    for st in starts:
        if st in state:
            continue
        state[st] = 1
        stack = [(st, iter(out.get(st, [])))]
        while stack:
            node, it = stack[-1]
            for f in it:
                tgt = f.get("targetRef")
                if state.get(tgt) == 1:
                    back.append(f)
                elif tgt not in state:
                    state[tgt] = 1
                    stack.append((tgt, iter(out.get(tgt, []))))
                    break
            else:
                state[node] = 2
                stack.pop()

    removed = list(back)
    for f in back:
        f.getparent().remove(f)

    # The branch that led back now ends in a dead end: a token entering it would
    # be lost and the process could never finish. Prune such branches (nodes
    # without outgoing flows, other than end events), repeatedly, back to the
    # decision that entered the loop.
    alive = [f for f in flows if f not in removed]
    node_tags = TASK_TYPES | EVENT_TYPES | GATEWAY_TYPES
    nodes = {e.get("id"): e for e in root.iter()
             if isinstance(e.tag, str) and _local_name(e) in node_tags and e.get("id")}
    while True:
        has_out = {f.get("sourceRef") for f in alive}
        dead = [i for i, e in nodes.items()
                if i not in has_out and _local_name(e) != "endEvent"]
        if not dead:
            break
        for i in dead:
            nodes[i].getparent().remove(nodes[i])
            del nodes[i]
        for f in [f for f in alive if f.get("targetRef") in dead]:
            f.getparent().remove(f)
            alive.remove(f)
            removed.append(f)

    ids = {f.get("id") for f in removed}
    # drop the matching <incoming>/<outgoing> references, if the file has them
    for el in list(root.iter()):
        if isinstance(el.tag, str) and _local_name(el) in ("incoming", "outgoing") and (el.text or "").strip() in ids:
            el.getparent().remove(el)

    tree.write(str(dst_path), xml_declaration=True, encoding="UTF-8")
    return len(back)


def prepare_for_checking(src_path, dst_path):
    """
    The preprocessing applied to every BPMN model before it is converted to a
    Petri net for constraint checking: intermediate events become tasks
    (intermediate_events_to_tasks) and loops are removed (remove_loops).
    Returns (number of events rewritten, number of loop-back flows removed).
    """
    import os, tempfile
    fd, mid = tempfile.mkstemp(suffix=".bpmn")
    os.close(fd)
    try:
        n_ev = intermediate_events_to_tasks(src_path, mid)
        n_loops = remove_loops(mid, dst_path)
    finally:
        os.unlink(mid)
    return n_ev, n_loops
