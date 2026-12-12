#!/usr/bin/env python3
"""
Remove a set of activities from a BPMN file.

For every activity removed, its incoming and outgoing sequence flows go with it (and so do its diagram shape and
the references to it: <incoming>/<outgoing> of its neighbours, lane references, simulation info).

If this leaves no more activities between an XOR split and its matching XOR merge, the two gateways are removed
as well, together with everything left between them (empty nested gateways); this is recursive: an enclosing XOR
split/merge pair that is left without activities is removed too. The same goes for parallel (AND) split/merge pairs. A branch that ends up without anything between
its split and merge (as the branch of a removed activity does) is dropped rather than turned into a skip: after
removing "A" from an exclusive choice between "A" and "B", only "B" remains.

Reconnecting: the removed activities and gateway pairs leave a gap in the sequence they were in, e.g. `T1 -> A -> T2`, or `T1 -> split -> (A | skip) ->
merge -> T2`; to keep the model connected, the flows of what lies before and after the gap are joined (`T1 -> T2`),
except for the dropped branches mentioned above.

An "activity" is a task, user/service/send/receive/manual/business-rule/script task, call activity or
sub-process. The merge of a split is assumed to be simply the next merge of the same kind (XOR or parallel;
inclusive gateways are left alone) that its branches reach without meeting an activity; gateways in between
count as nested blocks. Anything else that sits between the two gateways (an activity, an intermediate event)
is content and keeps the pair; only gateways are removed along with the pair. A pair that is left with a single
branch is not removed: it still has content.

Usage:
  python reduce_model.py in.bpmn -a "Task A" -a "Task B" -o out.bpmn
  python reduce_model.py in.bpmn --activities-file names.txt -o out.bpmn     # one name per line
Without -o the result is written to <in>_removed.bpmn.
"""

import argparse
import re
import sys
from pathlib import Path

from lxml import etree

BPMN = "http://www.omg.org/spec/BPMN/20100524/MODEL"
BPMNDI = "http://www.omg.org/spec/BPMN/20100524/DI"
DC = "http://www.omg.org/spec/DD/20100524/DC"
DI = "http://www.omg.org/spec/DD/20100524/DI"

ACTIVITY_TAGS = {"task", "userTask", "serviceTask", "sendTask", "receiveTask", "manualTask", "businessRuleTask",
                 "scriptTask", "callActivity", "subProcess", "adHocSubProcess", "transaction"}
GATEWAY_TAGS = {"exclusiveGateway", "inclusiveGateway", "parallelGateway", "eventBasedGateway", "complexGateway"}
FLOW_NODE_TAGS = ACTIVITY_TAGS | GATEWAY_TAGS | {"startEvent", "endEvent", "intermediateCatchEvent",
                                                 "intermediateThrowEvent", "boundaryEvent"}
PAIRED_GATEWAY_TAGS = {"exclusiveGateway", "parallelGateway"}  # the gateways whose empty split/merge pairs are removed
SCOPE_TAGS = {"process", "subProcess", "adHocSubProcess", "transaction"}


def q(tag):
    return f"{{{BPMN}}}{tag}"


def local(element):
    return etree.QName(element).localname


def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip().casefold()


# ── a scope (process or sub-process) as a graph ─────────────────────────────────────────────────────────────────

class Scope:
    """The flow nodes and sequence flows directly inside a process / sub-process element."""

    def __init__(self, element):
        self.element = element
        self.nodes = {e.get("id"): e for e in element if etree.QName(e).namespace == BPMN
                      and local(e) in FLOW_NODE_TAGS}
        self.flows = {}  # id -> [source id, target id, element or None for a flow added by this script]
        for e in element:
            if etree.QName(e).namespace == BPMN and local(e) == "sequenceFlow":
                self.flows[e.get("id")] = [e.get("sourceRef"), e.get("targetRef"), e]
        # roles of the gateways in the model as it was given: a split has several outgoing flows, a merge
        # several incoming ones
        self.split_role = {n for n in self.nodes if local(self.nodes[n]) in GATEWAY_TAGS and self.out_degree(n) >= 2}
        self.merge_role = {n for n in self.nodes if local(self.nodes[n]) in GATEWAY_TAGS and self.in_degree(n) >= 2}
        self.removed_nodes = set()
        self.added_flows = []
        self.dropped_branches = {}  # split -> merges of the branches from it that were dropped

    def out_flows(self, node):
        return [f for f, (s, t, _) in self.flows.items() if s == node]

    def in_flows(self, node):
        return [f for f, (s, t, _) in self.flows.items() if t == node]

    def out_degree(self, node):
        return len(self.out_flows(node))

    def in_degree(self, node):
        return len(self.in_flows(node))

    def successors(self, node):
        return [self.flows[f][1] for f in self.out_flows(node)]

    def tag(self, node):
        return local(self.nodes[node])

    # ── removal ─────────────────────────────────────────────────────────────────────────────────────────────

    def is_branch(self, source, target):
        """A flow from a split gateway straight to a merge gateway is a branch of its own: a branch whose content
        is gone is dropped, not kept as a skip."""
        return source in self.split_role and target in self.merge_role

    def remove_node(self, node):
        """Remove the node and all flows to and from it, and join the flows before and after it."""
        sources = [self.flows[f][0] for f in self.in_flows(node)]
        targets = [self.flows[f][1] for f in self.out_flows(node)]
        self.removed_nodes.add(node)
        for flow in self.in_flows(node) + self.out_flows(node):
            del self.flows[flow]
        self.close_gap(sources, targets)

    def close_gap(self, sources, targets):
        """The nodes `sources` led to what has been removed, and it led to `targets`: join them (unless already
        joined). A branch from a split straight to a merge is not joined but dropped, and
        remembered: if it was the last one, its split has no branch left to find its merge by."""
        for source in sources:
            for target in targets:
                if source in self.removed_nodes or target in self.removed_nodes or source == target:
                    continue
                if self.is_branch(source, target):
                    self.dropped_branches.setdefault(source, set()).add(target)
                elif not any(s == source and t == target for s, t, _ in self.flows.values()):
                    flow = f"Flow_removed_{len(self.added_flows) + 1}"
                    self.flows[flow] = [source, target, None]
                    self.added_flows.append(flow)

    # ── empty gateway pairs ─────────────────────────────────────────────────────────────────────────────────

    def block_end(self, split, region, pairs):
        """The merge of the block opened by the `split` gateway: the next merge of the same kind that all its
        branches reach without meeting anything but gateways; None if a branch meets an activity (or any other
        node), or the branches end in different places. The gateways passed are added to `region`, and the
        (split, merge) pairs of the block and of the blocks in it to `pairs`."""
        kind = self.tag(split)
        branches = self.successors(split)
        if branches:
            ends = {self.branch_end(branch, kind, region, pairs) for branch in branches}
        else:  # all branches are gone: the merge they led to was remembered
            ends = {m for m in self.dropped_branches.get(split, ()) if m not in self.removed_nodes}
        if len(ends) != 1 or None in ends:
            return None
        end = ends.pop()
        region.add(end)
        pairs.append((split, end))
        return end

    def branch_end(self, node, kind, region, pairs):
        """The merge of `kind` that the path starting at `node` comes to through gateways only (a block of
        gateways in the way is passed as a whole); None if it meets something else."""
        while True:
            if node in region or self.tag(node) not in GATEWAY_TAGS:
                return None
            if node in self.merge_role and self.tag(node) == kind:
                return node
            region.add(node)
            if node in self.split_role:  # a block in the way: continue after its merge
                node = self.block_end(node, region, pairs)
                if node is None:
                    return None
            following = self.successors(node)
            if len(following) != 1:
                return None
            node = following[0]

    def remove_empty_blocks(self):
        """Remove the XOR and parallel blocks that have nothing left between their split and merge (and the empty
        blocks in them); repeated until nothing changes. Returns the number of gateway pairs removed, per kind of
        gateway: {"exclusiveGateway": n, ...}."""
        counts, changed = {}, True
        while changed:
            changed = False
            for split in sorted(self.split_role - self.removed_nodes):
                if self.tag(split) not in PAIRED_GATEWAY_TAGS:
                    continue
                region, pairs = {split}, []
                merge = self.block_end(split, region, pairs)
                if merge is None:
                    continue
                if any(self.flows[f][0] not in region for n in region - {split} for f in self.in_flows(n)):
                    continue  # something else comes in to the block: not a block of its own
                sources = [self.flows[f][0] for f in self.in_flows(split)]
                targets = [self.flows[f][1] for f in self.out_flows(merge)]
                for node in region:
                    for flow in self.in_flows(node) + self.out_flows(node):
                        del self.flows[flow]
                    self.removed_nodes.add(node)
                self.close_gap([s for s in sources if s not in region], [t for t in targets if t not in region])
                for pair_split, _ in pairs:
                    counts[self.tag(pair_split)] = counts.get(self.tag(pair_split), 0) + 1
                changed = True
        return counts


# ── applying the changes to the XML ─────────────────────────────────────────────────────────────────────────────

def remove_references(root, removed_ids):
    """Remove everything that refers to a removed element: lane references, simulation info, diagram shapes."""
    for ref in list(root.iter(q("flowNodeRef"))):
        if (ref.text or "").strip() in removed_ids:
            ref.getparent().remove(ref)
    for element in list(root.iter()):
        parent = element.getparent()
        if parent is None:
            continue
        if element.get("elementId") in removed_ids and etree.QName(parent).localname == "elements":
            parent.remove(element)  # e.g. qbp:element in the simulation info
        elif etree.QName(element).namespace == BPMNDI and element.get("bpmnElement") in removed_ids:
            parent.remove(element)


def shape_bounds(root, element_id):
    for shape in root.iter(f"{{{BPMNDI}}}BPMNShape"):
        if shape.get("bpmnElement") == element_id:
            bounds = shape.find(f"{{{DC}}}Bounds")
            if bounds is not None:
                return tuple(float(bounds.get(k)) for k in ("x", "y", "width", "height"))
    return None


def add_diagram_edge(root, flow_id, source, target):
    """Add a BPMNEdge for a new flow, from the right of the source shape to the left of the target shape."""
    s, t = shape_bounds(root, source), shape_bounds(root, target)
    plane = root.find(f".//{{{BPMNDI}}}BPMNPlane")
    if s is None or t is None or plane is None:
        return
    edge = etree.SubElement(plane, f"{{{BPMNDI}}}BPMNEdge", bpmnElement=flow_id, id=f"{flow_id}_di")
    start = (s[0] + s[2], s[1] + s[3] / 2) if t[0] >= s[0] + s[2] else (s[0] + s[2] / 2, s[1] + s[3])
    end = (t[0], t[1] + t[3] / 2) if t[0] >= s[0] + s[2] else (t[0] + t[2] / 2, t[1])
    points = [start]
    if t[0] >= s[0] + s[2] and abs(start[1] - end[1]) > 1:
        middle = (start[0] + end[0]) / 2
        points += [(middle, start[1]), (middle, end[1])]
    points.append(end)
    for x, y in points:
        etree.SubElement(edge, f"{{{DI}}}waypoint", x=f"{x:g}", y=f"{y:g}")


def apply_scope(root, scope):
    """Write the changes made to `scope` to the XML: removed nodes and flows, new flows, incoming/outgoing."""
    element = scope.element
    removed_ids = set(scope.removed_nodes)

    for node in scope.removed_nodes:
        element.remove(scope.nodes[node])

    # sequence flows: the removed ones go, new ones are added after the last existing flow
    kept = set(scope.flows)
    for flow_id, (s, t, e) in {f: v for f, v in scope.flows.items()}.items():
        if e is None:
            new = etree.SubElement(element, q("sequenceFlow"), id=flow_id, sourceRef=s, targetRef=t)
            last = [c for c in element if etree.QName(c).namespace == BPMN and local(c) == "sequenceFlow"]
            if last:
                last[-1].addnext(new)
            else:
                element.append(new)
            scope.flows[flow_id][2] = new
            add_diagram_edge(root, flow_id, s, t)
    for e in list(element):
        if etree.QName(e).namespace == BPMN and local(e) == "sequenceFlow" and e.get("id") not in kept:
            element.remove(e)
            removed_ids.add(e.get("id"))

    # <incoming>/<outgoing> of the remaining nodes, and a default flow that was removed
    for node_id, node in scope.nodes.items():
        if node_id in scope.removed_nodes:
            continue
        for tag, flows in (("incoming", scope.in_flows(node_id)), ("outgoing", scope.out_flows(node_id))):
            old = [c for c in node if c.tag == q(tag)]
            if not old and not any(c.tag == q("incoming") or c.tag == q("outgoing") for c in node):
                continue  # this file does not use them
            position = node.index(old[0]) if old else len(node)
            for c in old:
                node.remove(c)
            for i, flow in enumerate(flows):
                child = etree.SubElement(node, q(tag))
                child.text = flow
                node.insert(position + i, child)
        if node.get("default") and node.get("default") not in kept:
            del node.attrib["default"]
    return removed_ids


# ── main ────────────────────────────────────────────────────────────────────────────────────────────────────────

def find_activities(root, names):
    """{scope element: set of node ids} of the activities to remove, and the names that matched nothing."""
    wanted = {normalize(n): n for n in names}
    found, matched = {}, set()
    for scope_element in root.iter():
        if etree.QName(scope_element).namespace != BPMN or local(scope_element) not in SCOPE_TAGS:
            continue
        for e in scope_element:
            if etree.QName(e).namespace != BPMN or local(e) not in ACTIVITY_TAGS:
                continue
            key = normalize(e.get("name"))
            if key in wanted:
                found.setdefault(scope_element, set()).add(e.get("id"))
                matched.add(key)
    return found, [original for key, original in wanted.items() if key not in matched]


def reduce_model(tree, names):
    """Remove the activities with the given names from the BPMN tree, and the gateway pairs left empty. A name
    that matches no activity is reported (printed), not an error.
    Returns (number of activities removed, {kind of gateway: number of pairs removed})."""
    root = tree.getroot() if hasattr(tree, "getroot") else tree
    found, missing = find_activities(root, names)
    for name in missing:
        print(f"activity not found: {name!r}")

    removed_ids, activities, pairs = set(), 0, {}
    for scope_element in list(root.iter()):
        if etree.QName(scope_element).namespace != BPMN or local(scope_element) not in SCOPE_TAGS:
            continue
        targets = found.get(scope_element, set())
        scope = Scope(scope_element)
        for node in sorted(targets):
            scope.remove_node(node)
        activities += len(targets)
        for kind, n in scope.remove_empty_blocks().items():
            pairs[kind] = pairs.get(kind, 0) + n
        if scope.removed_nodes:
            removed_ids |= apply_scope(root, scope)
            removed_ids |= scope.removed_nodes
    remove_references(root, removed_ids)
    return activities, pairs


def reduce_file(bpmn, out, names):
    """Write a copy of the BPMN file `bpmn` to `out`, without the activities `names` (see reduce_model).
    Returns (number of activities removed, {kind of gateway: number of pairs removed})."""
    tree = etree.parse(str(bpmn))
    result = reduce_model(tree, names)
    tree.write(str(out), xml_declaration=True, encoding="UTF-8")
    return result


# ── Specific to our experiment ───────────────────────────────────────────────
# For the CPW "Stroke 4", the constraints are checked on a reduced model: the mapped model without the activities
# listed in data/prmt/knowledge/reduce/Stroke4.reduce.txt (one name per line). Used by pipeline.py (step 3b) and
# recompute_scores.py, so that both do the same.
REDUCE_CPW = "Stroke 4"
REDUCE_NAMES_FILE = Path(__file__).resolve().parent / "data" / "prmt" / "knowledge" / "reduce" / "Stroke4.reduce.txt"


def experiment_reduced_model(mapped_bpmn):
    """(Specific to our experiment, see REDUCE_CPW.) Create `<mapped_bpmn>-reduced.bpmn` and its SVG next to
    the mapped model. Returns (path of the reduced BPMN, activities removed, {gateway kind: pairs removed})."""
    from libs.bpmn_to import bpmn_to_svg  # only needed here
    mapped_bpmn = str(mapped_bpmn)
    names = [line.strip() for line in REDUCE_NAMES_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    reduced = f"{mapped_bpmn[:-5]}-reduced.bpmn"
    n_act, n_pairs = reduce_file(mapped_bpmn, reduced, names)
    bpmn_to_svg(reduced, f"{reduced[:-5]}.svg")
    return reduced, n_act, n_pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bpmn", help="the BPMN file")
    parser.add_argument("-a", "--activity", action="append", default=[],
                        help="name of an activity to remove (repeatable; case and extra whitespace are ignored)")
    parser.add_argument("--activities-file", help="file with the names of the activities to remove, one per line")
    parser.add_argument("-o", "--out", help="output file (default: <bpmn>_removed.bpmn)")
    args = parser.parse_args(argv)

    names = list(args.activity)
    if args.activities_file:
        names += [line.strip() for line in Path(args.activities_file).read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    if not names:
        parser.error("no activities given (-a or --activities-file)")

    source = Path(args.bpmn)
    tree = etree.parse(str(source))
    activities, pairs = reduce_model(tree, names)

    out = Path(args.out) if args.out else source.with_name(source.stem + "_removed" + source.suffix)
    tree.write(str(out), xml_declaration=True, encoding="UTF-8")
    print(f"removed {activities} activities, {pairs.get('exclusiveGateway', 0)} XOR and "
          f"{pairs.get('parallelGateway', 0)} parallel gateway pairs; saved to {out}")


if __name__ == "__main__":
    main()
