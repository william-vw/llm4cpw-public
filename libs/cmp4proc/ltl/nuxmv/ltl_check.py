"""
bpmn_ltl_checker.py

End-to-end BPMN + LTL validation:

    BPMN
      ↓
    PM4Py
      ↓
    Petri net
      ↓
    PM4Py reachability graph
      ↓
    nuXmv model
      ↓
    LTL model checking
      ↓
    TRUE / FALSE + counterexample

Requirements
------------
pip install -U pm4py

nuXmv must also be installed:
https://nuxmv.fbk.eu/

Example
-------
python bpmn_ltl_checker.py check model.bpmn

Or, if nuXmv is not on PATH:

python bpmn_ltl_checker.py check model.bpmn --nuxmv /path/to/nuXmv

To check whether one set of LTL constraints implies another,
independent of any BPMN model (each file holds a JSON/YAML list of
constraint dicts, same schema as CONSTRAINTS above):

python bpmn_ltl_checker.py implies constraints_a.yaml constraints_b.yaml
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import tempfile
import pm4py
from libs.bpmn_utils import prepare_for_checking

from pm4py.objects.petri_net.utils import reachability_graph

from libs.cmp4proc.check_result import CheckResult, ConstraintResult


# ============================================================
# Configuration
# ============================================================

# Define your constraints here.
#
# These use the ORIGINAL BPMN activity labels, not nuXmv names.
#
# Supported:
#
#   response:
#       Whenever A occurs, B eventually occurs afterwards.
#       G(A -> F B)
#
#   precedence:
#       B may occur only if A occurred previously.
#       G(B -> Y(O A))
#
#   existence:
#       A must occur at least once.
#       F A
#
#   absence:
#       A must never occur.
#       G !A
#
#   succession:
#       combines response(A,B) and precedence(A,B)
#

CONSTRAINTS = [

    # Example:
    #
    # {
    #     "name": "sepsis_requires_antibiotics",
    #     "type": "response",
    #     "a": "Identify sepsis",
    #     "b": "Administer antibiotics",
    # },

    # Example:
    #
    # {
    #     "name": "culture_before_antibiotics",
    #     "type": "precedence",
    #     "a": "Take blood culture",
    #     "b": "Administer antibiotics",
    # },

]


# ============================================================
# Data structures
# ============================================================

@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    event: str
    original_activity: Optional[str]


@dataclass
class Model:
    states: List[str]
    initial_state: str
    final_state: Optional[str]
    edges: List[Edge]
    terminal_states: Set[str]
    activity_symbols: Dict[str, str]


# ============================================================
# nuXmv identifier generation
# ============================================================

def sanitize_identifier(text: str) -> str:
    """
    Convert arbitrary text into an identifier that is safe for nuXmv.
    """

    value = re.sub(r"[^A-Za-z0-9_]", "_", text.upper())
    value = re.sub(r"_+", "_", value).strip("_")

    if not value:
        value = "ACTIVITY"

    return value


def create_activity_symbols(labels: Set[str]) -> Dict[str, str]:
    """
    Map BPMN activity labels to unique nuXmv constants.

    Example:

        "Administer antibiotics"
            ->
        EV_ADMINISTER_ANTIBIOTICS
    """

    result = {}
    used = {
        "EV_NONE",
        "EV_TAU",
        "EV_END",
        "EV_DEADLOCK",
    }

    for label in sorted(labels):

        base = "EV_" + sanitize_identifier(label)
        symbol = base
        counter = 2

        while symbol in used:
            symbol = f"{base}_{counter}"
            counter += 1

        result[label] = symbol
        used.add(symbol)

    return result


# ============================================================
# 1. BPMN -> Petri net -> PM4Py reachability graph
# ============================================================

def load_petri_net(source_file: str, verbose: bool = True):
    """The Petri net (net, initial marking, final marking) of a .bpmn or .pnml file."""

    suffix = Path(source_file).suffix.lower()

    if suffix == ".bpmn":
        if verbose:
            print("[1] Reading BPMN model")
        # pm4py silently drops intermediate events (breaking the paths through
        # them), and unbounded loops starve parallel branches in LTL checks:
        # see bpmn_utils.prepare_for_checking
        with tempfile.TemporaryDirectory() as tmp:
            clean = str(Path(tmp) / "clean.bpmn")
            n_ev, n_loops = prepare_for_checking(source_file, clean)
            if verbose and (n_ev or n_loops):
                print(f"    Rewrote {n_ev} intermediate event(s) as tasks, removed {n_loops} loop-back flow(s)")
            bpmn = pm4py.read_bpmn(clean)
        if verbose:
            print("[2] Converting BPMN to Petri net")
        return pm4py.convert_to_petri_net(bpmn)

    if suffix == ".pnml":
        if verbose:
            print("[1] Reading PNML Petri net")
        return pm4py.read_pnml(source_file, auto_guess_final_marking=True)

    raise ValueError(
        f"Unsupported input file type '{suffix}': expected .bpmn or .pnml"
    )


def construct_model(source_file: str, verbose: bool = True) -> Model:
    """
    Build the explicit model (reachability graph) of a BPMN/PNML file. The silent (tau) steps of the net are
    steps of their own (EV_TAU); formulas that count steps with X have to be made independent of them (see
    skip_silent_steps()).
    """

    net, initial_marking, final_marking = load_petri_net(source_file, verbose)

    if verbose:
        print(
            f"    Places:      {len(net.places)}\n"
            f"    Transitions: {len(net.transitions)}"
        )

    # --------------------------------------------------------
    # Keep mapping from Petri transition IDs to BPMN labels.
    #
    # Invisible transitions have label=None.
    # --------------------------------------------------------

    transition_labels = {}

    visible_labels = set()

    for transition in net.transitions:

        transition_labels[str(transition.name)] = (
            str(transition.label)
            if transition.label is not None
            else None
        )

        if transition.label is not None:
            visible_labels.add(str(transition.label))

    activity_symbols = create_activity_symbols(visible_labels)

    if verbose:
        print("[3] Constructing PM4Py reachability graph")

    # Important:
    #
    # use_trans_name=True makes transition.name contain the
    # Petri-net transition ID. We use this ID to recover its
    # BPMN activity label from transition_labels.
    #
    # PM4Py itself explores the reachable markings here.

    rg = reachability_graph.construct_reachability_graph(
        net,
        initial_marking,
        use_trans_name=True,
    )

    if verbose:
        print(
            f"    Reachable markings: {len(rg.states)}\n"
            f"    Reachability edges: {len(rg.transitions)}"
        )

    # --------------------------------------------------------
    # Assign simple deterministic state names:
    #
    #     S0, S1, S2, ...
    # --------------------------------------------------------

    sorted_states = sorted(
        rg.states,
        key=lambda s: str(s.name)
    )

    state_ids = {
        state: f"S{i}"
        for i, state in enumerate(sorted_states)
    }

    # PM4Py constructs reachability state names from the
    # representation of their underlying markings.

    initial_pm_name = reachability_graph.staterep(
        repr(initial_marking)
    )

    final_pm_name = reachability_graph.staterep(
        repr(final_marking)
    )

    initial_candidates = [
        state
        for state in sorted_states
        if state.name == initial_pm_name
    ]

    if not initial_candidates:
        raise RuntimeError(
            "Could not identify initial marking in "
            "PM4Py reachability graph."
        )

    initial_state = state_ids[initial_candidates[0]]

    final_candidates = [
        state
        for state in sorted_states
        if state.name == final_pm_name
    ]

    final_state = (
        state_ids[final_candidates[0]]
        if final_candidates
        else None
    )

    if final_state is None and verbose:
        print(
            "WARNING: The Petri-net final marking is not reachable."
        )

    # --------------------------------------------------------
    # Translate reachability graph transitions
    # --------------------------------------------------------

    edges = []

    states_with_outgoing = set()

    for transition in rg.transitions:

        source = state_ids[transition.from_state]
        target = state_ids[transition.to_state]

        states_with_outgoing.add(source)

        petri_transition_name = str(transition.name)

        activity = transition_labels.get(
            petri_transition_name
        )

        if activity is None:
            event = "EV_TAU"
        else:
            event = activity_symbols[activity]

        edges.append(
            Edge(
                source=source,
                target=target,
                event=event,
                original_activity=activity,
            )
        )

    states = list(state_ids.values())

    terminal_states = (
        set(states) - states_with_outgoing
    )

    return Model(
        states=states,
        initial_state=initial_state,
        final_state=final_state,
        edges=edges,
        terminal_states=terminal_states,
        activity_symbols=activity_symbols,
    )


# ============================================================
# 2. LTL constraint compiler
# ============================================================

def activity(
    activity_symbols: Dict[str, str],
    label: str,
) -> str:
    """
    Convert an activity label into an LTL atomic proposition.
    """

    if label not in activity_symbols:

        available = "\n".join(
            f"    - {x}"
            for x in sorted(activity_symbols)
        )

        raise ValueError(
            f"Activity '{label}' was not found.\n"
            f"Available activities:\n{available}"
        )

    symbol = activity_symbols[label]

    return f"(event = {symbol})"


def substitute_activities(activity_symbols: Dict[str, str], formula: str) -> str:
    """
    Expand the placeholders of a formula that is otherwise in nuXmv syntax (as written by
    convert_constraints.py with the nuxmv syntax):

      - "quoted task label"  ->  (event = EV_TASK)
      - @end                 ->  (event = EV_END), i.e. the process has ended

    The operators are not touched: the formula must already use nuXmv's (`!`, `&`, `|`, X for one step, ...).
    """

    formula = re.sub(
        r'"([^"]+)"',
        lambda match: activity(activity_symbols, match.group(1)),
        formula,
    )
    return formula.replace("@end", "(event = EV_END)")


def compile_constraint(
    activity_symbols: Dict[str, str],
    constraint: dict,
) -> str:

    constraint_type = constraint["type"].lower()

    if constraint_type == "response":

        a = activity(activity_symbols, constraint["a"])
        b = activity(activity_symbols, constraint["b"])

        return f"G ({a} -> F {b})"

    elif constraint_type == "precedence":

        a = activity(activity_symbols, constraint["a"])
        b = activity(activity_symbols, constraint["b"])

        # nuXmv supports past-time LTL.
        #
        # Y = yesterday / previous state
        # O = once
        #
        # Therefore:
        #
        # G(B -> Y(O A))
        #
        # means every B requires A to have occurred strictly
        # before it.

        return f"G ({b} -> Y (O {a}))"

    elif constraint_type == "existence":

        a = activity(activity_symbols, constraint["a"])

        return f"F {a}"

    elif constraint_type == "absence":

        a = activity(activity_symbols, constraint["a"])

        return f"G !{a}"

    elif constraint_type == "succession":

        a = activity(activity_symbols, constraint["a"])
        b = activity(activity_symbols, constraint["b"])

        response = f"G ({a} -> F {b})"
        precedence = f"G ({b} -> Y (O {a}))"

        return f"({response}) & ({precedence})"

    elif constraint_type == "raw":

        # Advanced escape hatch: an arbitrary formula in nuXmv syntax, with "quoted task labels" and @end
        # (see substitute_activities()), e.g. as written by convert_constraints.py with the nuxmv syntax.

        return substitute_activities(activity_symbols, constraint["formula"])

    else:
        raise ValueError(
            f"Unknown constraint type: {constraint_type}"
        )


# ============================================================
# 3. PM4Py reachability graph -> nuXmv
# ============================================================

def generate_nuxmv_model(
    model: Model,
    constraints: List[dict],
) -> str:

    # --------------------------------------------------------
    # Collect all event constants
    # --------------------------------------------------------

    event_values = {
        "EV_NONE",
        "EV_TAU",
        "EV_END",
        "EV_DEADLOCK",
    }

    for edge in model.edges:
        event_values.add(edge.event)

    # --------------------------------------------------------
    # Group outgoing transitions by state
    # --------------------------------------------------------

    outgoing: Dict[str, List[Edge]] = {
        state: []
        for state in model.states
    }

    for edge in model.edges:
        outgoing[edge.source].append(edge)

    # --------------------------------------------------------
    # Generate nuXmv
    # --------------------------------------------------------

    lines = []

    lines.append("MODULE main")
    lines.append("")

    lines.append("VAR")

    lines.append(
        "    state : {"
        + ", ".join(model.states)
        + "};"
    )

    lines.append(
        "    event : {"
        + ", ".join(sorted(event_values))
        + "};"
    )

    # --------------------------------------------------------
    # Initial state
    # --------------------------------------------------------

    lines.append("")
    lines.append("INIT")

    lines.append(
        f"    state = {model.initial_state} "
        f"& event = EV_NONE"
    )

    # --------------------------------------------------------
    # Transition relation
    #
    # An event describes the transition that has JUST executed.
    #
    # For example:
    #
    # S1 --Administer antibiotics--> S2
    #
    # becomes:
    #
    # next(state) = S2 &
    # next(event) = EV_ADMINISTER_ANTIBIOTICS
    #
    # This couples the state change and event atomically.
    # --------------------------------------------------------

    lines.append("")
    lines.append("TRANS")

    cases = []

    for state in model.states:

        state_edges = outgoing[state]

        alternatives = []

        for edge in state_edges:

            alternatives.append(
                "("
                f"next(state) = {edge.target} "
                f"& next(event) = {edge.event}"
                ")"
            )

        # ----------------------------------------------------
        # BPMN/Petri-net executions are finite, whereas
        # standard LTL uses infinite executions.
        #
        # Terminal markings are therefore given self-loops.
        #
        # Correct final marking:
        #
        #     END, END, END, ...
        #
        # Other deadlocks:
        #
        #     DEADLOCK, DEADLOCK, ...
        # ----------------------------------------------------

        if not alternatives:

            if state == model.final_state:
                terminal_event = "EV_END"
            else:
                terminal_event = "EV_DEADLOCK"

            alternatives.append(
                "("
                f"next(state) = {state} "
                f"& next(event) = {terminal_event}"
                ")"
            )

        rhs = " | ".join(alternatives)

        cases.append(
            f"        state = {state} : ({rhs});"
        )

    lines.append("    case")

    lines.extend(cases)

    lines.append("        TRUE : FALSE;")
    lines.append("    esac")

    # --------------------------------------------------------
    # LTL specifications
    # --------------------------------------------------------

    lines.append("")
    lines.append("-- =============================================")
    lines.append("-- LTL constraints")
    lines.append("-- =============================================")

    for constraint in constraints:

        name = sanitize_identifier(
            constraint["name"]
        )

        formula = compile_constraint(
            model.activity_symbols,
            constraint,
        )

        lines.append("")
        lines.append(
            f"-- {constraint['name']}"
        )

        lines.append(
            f"LTLSPEC NAME {name} := {formula};"
        )

    return "\n".join(lines)


# ============================================================
# 4. Run nuXmv
# ============================================================

def run_nuxmv(
    smv_file: str,
    nuxmv_command: str,
) -> Tuple[int, str]:

    executable = shutil.which(nuxmv_command)

    if executable is None:

        # Allow an explicit path as well.

        path = Path(nuxmv_command)

        if path.exists():
            executable = str(path)
        else:
            raise RuntimeError(
                "nuXmv was not found.\n\n"
                "Install nuXmv and put it on PATH, or use:\n\n"
                "    --nuxmv /path/to/nuXmv"
            )

    result = subprocess.run(
        [executable, smv_file],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    return result.returncode, result.stdout


# ============================================================
# 5. Parse verification results
# ============================================================

def print_results(output: str) -> None:

    print()
    print("=" * 70)
    print("LTL VERIFICATION RESULTS")
    print("=" * 70)

    # nuXmv outputs lines such as:
    #
    # -- specification NAME := ... is true
    #
    # or
    #
    # -- specification NAME := ... is false

    matches = re.findall(
        r"-- specification (.*?) is (true|false)",
        output,
        flags=re.IGNORECASE,
    )

    if matches:

        for specification, result in matches:

            result = result.upper()

            if result == "TRUE":
                marker = "[PASS]"
            else:
                marker = "[FAIL]"

            print(
                f"{marker} {specification.strip()}"
            )

    else:
        print(
            "Could not automatically parse individual results."
        )

    if re.search(
        r"\bis false\b",
        output,
        flags=re.IGNORECASE,
    ):

        print()
        print("=" * 70)
        print("COUNTEREXAMPLE")
        print("=" * 70)

        # nuXmv automatically includes a counterexample for
        # violated LTL specifications.

        trace_position = output.find(
            "Trace Description:"
        )

        if trace_position >= 0:
            print(
                output[trace_position:].strip()
            )
        else:
            print(output)

    else:

        print()
        print("No violated LTL properties found.")


# ============================================================
# Diagnostic output
# ============================================================

def print_model_summary(model: Model) -> None:

    print()
    print("=" * 70)
    print("ACTIVITY MAPPING")
    print("=" * 70)

    for label, symbol in sorted(
        model.activity_symbols.items()
    ):

        print(
            f"{label:<45} -> {symbol}"
        )

    print()
    print("=" * 70)
    print("REACHABILITY GRAPH")
    print("=" * 70)

    print(
        f"States:        {len(model.states)}"
    )

    print(
        f"Transitions:   {len(model.edges)}"
    )

    print(
        f"Initial state: {model.initial_state}"
    )

    print(
        f"Final state:   {model.final_state}"
    )

    print(
        f"Terminal states: "
        f"{len(model.terminal_states)}"
    )


# ============================================================
# 6. LTL constraint-set implication checking
#
# Checks whether one constraint set (A) logically implies another
# (B) -- i.e. whether every trace satisfying all of A also satisfies
# all of B -- without reference to any particular BPMN model.
#
# This works by model-checking on a "universal" nuXmv model: a
# module whose only variable is the `event` enum, left completely
# unconstrained (no TRANS). With nothing restricting next(event),
# its traces are every possible infinite sequence over the given
# activities, so checking `(&A) -> (&B)` on it is equivalent to
# checking that implication as an LTL validity (true on all traces),
# i.e. semantic entailment between the two constraint sets.
# ============================================================

def generate_universal_model(
    activity_symbols: Dict[str, str],
) -> List[str]:
    """
    Build the VAR block of a free/universal nuXmv model: an `event`
    variable with no TRANS, so it can take on any value at any step.
    """

    event_values = {"EV_NONE"} | set(activity_symbols.values())

    lines = []

    lines.append("MODULE main")
    lines.append("")
    lines.append("VAR")

    lines.append(
        "    event : {"
        + ", ".join(sorted(event_values))
        + "};"
    )

    return lines


def generate_implication_model(
    constraints_a: List[dict],
    constraints_b: List[dict],
) -> Tuple[str, Dict[str, str]]:
    """
    Generate a universal nuXmv model plus LTLSPECs checking whether
    constraints_a (taken together) imply constraints_b: one combined
    spec, and one spec per individual constraint in B for diagnostics
    (so a FALSE result also tells you *which* constraint in B isn't
    covered by A).

    Returns (smv_text, {spec_name: original constraint name in B}).
    """

    labels: Set[str] = set()

    for constraint in constraints_a + constraints_b:
        for key in ("a", "b"):
            if key in constraint:
                labels.add(constraint[key])

    activity_symbols = create_activity_symbols(labels)

    lines = generate_universal_model(activity_symbols)

    formulas_a = [
        compile_constraint(activity_symbols, constraint)
        for constraint in constraints_a
    ]

    combined_a = (
        " & ".join(f"({formula})" for formula in formulas_a)
        if formulas_a
        else "TRUE"
    )

    lines.append("")
    lines.append("-- =============================================")
    lines.append("-- Implication check: A -> B")
    lines.append("-- =============================================")

    spec_names: Dict[str, str] = {}

    if constraints_b:

        combined_b = " & ".join(
            f"({compile_constraint(activity_symbols, constraint)})"
            for constraint in constraints_b
        )

        lines.append("")
        lines.append(
            f"LTLSPEC NAME A_IMPLIES_B := ({combined_a}) -> ({combined_b});"
        )

        spec_names["A_IMPLIES_B"] = "(combined) A implies B"

    for constraint in constraints_b:

        name = "A_IMPLIES_" + sanitize_identifier(constraint["name"])
        formula = compile_constraint(activity_symbols, constraint)

        lines.append("")
        lines.append(f"-- A implies: {constraint['name']}")
        lines.append(
            f"LTLSPEC NAME {name} := ({combined_a}) -> ({formula});"
        )

        spec_names[name] = constraint["name"]

    return "\n".join(lines), spec_names


def check_implication(
    constraints_a: List[dict],
    constraints_b: List[dict],
    output_smv: str = "implication_check.smv",
    nuxmv_command: str = "nuXmv",
) -> None:
    """
    Check whether constraint set A implies constraint set B using
    nuXmv, over a universal model spanning every activity referenced
    by either set. Prints PASS/FAIL per spec (see print_results) and,
    for any FAILing spec, the counterexample trace nuXmv reports --
    a concrete run that satisfies A but violates the corresponding
    part of B.
    """

    if not constraints_a and not constraints_b:
        print("WARNING: both constraint sets are empty.")
        return

    smv, spec_names = generate_implication_model(
        constraints_a,
        constraints_b,
    )

    Path(output_smv).write_text(smv, encoding="utf-8")

    print(f"[*] Universal implication model written to {output_smv}")

    exit_code, output = run_nuxmv(output_smv, nuxmv_command)

    print_results(output)

    if exit_code != 0:

        print()
        print("nuXmv returned an error:")
        print(output)

        sys.exit(exit_code)


# ============================================================
# Library entry point
# ============================================================

@dataclass
class NuxmvConstraintResult(ConstraintResult):
    formula: Optional[str] = None  # the nuXmv formula that was checked; None if it could not be compiled
    counterexample: Optional[str] = None  # nuXmv's trace for a violated constraint, if it gave one


@dataclass
class NuxmvCheckResult(CheckResult):
    model: Model
    smv_path: str


def _split_results(output: str) -> List[Tuple[bool, str]]:
    """(holds, counterexample trace) of every specification in the output of nuXmv, in order. The trace of a
    violated specification is the text that follows its result line, up to the next result line."""

    matches = list(re.finditer(
        r"-- specification (.*?)\s+is (true|false)", output, flags=re.IGNORECASE
    ))

    results = []

    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(output)
        holds = match.group(2).lower() == "true"
        results.append((holds, "" if holds else output[match.end():end].strip()))

    return results


def uses_next(formula: str) -> bool:
    """Whether a compiled formula uses the X (next) operator, i.e. whether it counts steps."""
    return re.search(r"\bX\b", formula) is not None


# ------------------------------------------------------------
# Making a formula independent of the silent steps
#
# The model has the silent (tau) steps of the Petri net as steps of their own. Formulas that count steps with X
# (`X "A"`: "A is the first task"; `"T" & X @end`: "T is the last task") would then depend on how many silent
# steps (gateways, ...) happen to lie in between. Instead of contracting the silent steps out of the (explicit)
# model, which can make it many times larger, the formula is rewritten to only look at the visible steps. With
#
#     SKIP(f) = TAU U (VIS & f')        "f' at the current position, after any silent steps"
#
# (VIS = !(event = EV_TAU), left out if f' can only hold at a visible position anyway, e.g. an event atom):
#
#     X f      ->  X SKIP(f)
#     F f      ->  F SKIP(f)
#     G f      ->  G SKIP(f)
#     f U g    ->  (VIS -> f') U SKIP(g)
#
# the atoms and the boolean operators stay. The left side of U cannot use SKIP: at a silent step right before the
# visible step that satisfies g, SKIP(f) would look at that very step, where f need not hold. The initial state
# (EV_NONE) is a visible one. A formula without X does not depend on the silent steps and is left as it is.
# ------------------------------------------------------------

_TOKEN = re.compile(r"\s*(\(event = EV_\w+\)|<->|->|[()!&|]|[A-Za-z_]\w*)")
_TAU = "(event = EV_TAU)"
_UNARY_OPS = {"X", "F", "G", "Y", "Z", "O", "H"}


def _parse(formula: str):
    """Parse a formula in nuXmv syntax, with the activities already substituted (`(event = EV_X)`), into nested
    tuples: ("atom", text), ("not", f), (op, f) for the temporal unary operators, (op, f, g) for the binary ones.
    Precedence as in nuXmv: ! and the unary temporal operators, then U/V, &, |, ->, <->."""

    tokens = _TOKEN.findall(formula)
    if "".join(tokens).replace(" ", "") != re.sub(r"\s+", "", formula):
        raise ValueError(f"cannot parse formula: {formula}")
    position = 0

    def peek():
        return tokens[position] if position < len(tokens) else None

    def take(expected=None):
        nonlocal position
        token = peek()
        if token is None or (expected is not None and token != expected):
            raise ValueError(f"cannot parse formula (expected {expected or 'more'}, got {token}): {formula}")
        position += 1
        return token

    def binary(next_level, operators, right_assoc=False):
        def parse():
            left = next_level()
            while peek() in operators:
                op = take()
                right = parse() if right_assoc else next_level()
                left = (op, left, right)
            return left
        return parse

    def unary():
        token = take()
        if token == "!":
            return ("not", unary())
        if token in _UNARY_OPS:
            return (token, unary())
        if token == "(":
            inner = iff()
            take(")")
            return inner
        if token.startswith("(event = EV_"):
            return ("atom", token)
        if token in ("TRUE", "FALSE"):
            return ("atom", token)
        raise ValueError(f"cannot parse formula (unexpected {token}): {formula}")

    until = binary(unary, ("U", "V"))
    conj = binary(until, ("&",))
    disj = binary(conj, ("|",))
    implies = binary(disj, ("->",), right_assoc=True)
    iff = binary(implies, ("<->",))

    tree = iff()
    if peek() is not None:
        raise ValueError(f"cannot parse formula (trailing {peek()}): {formula}")
    return tree


def _unparse(tree) -> str:
    kind = tree[0]
    if kind == "atom":
        return tree[1]
    if kind == "not":
        return f"!{_unparse(tree[1])}"
    if len(tree) == 2:
        return f"{kind} {_unparse(tree[1])}"
    return f"({_unparse(tree[1])} {kind} {_unparse(tree[2])})"


def _implies_visible(tree) -> bool:
    """Whether a formula can only hold at a visible position (an event atom, or a combination of those)."""
    kind = tree[0]
    if kind == "atom":
        return tree[1] not in (_TAU, "TRUE", "FALSE") and tree[1].startswith("(event = EV_")
    if kind == "&":
        return _implies_visible(tree[1]) or _implies_visible(tree[2])
    if kind == "|":
        return _implies_visible(tree[1]) and _implies_visible(tree[2])
    return False


def _after_silent(tree):
    """`f` at the current position, after skipping any silent steps: TAU U (VIS & f). The VIS is left out if
    `f` can only hold at a visible position anyway."""
    if not _implies_visible(tree):
        tree = ("&", ("not", ("atom", _TAU)), tree)
    return ("U", ("atom", _TAU), tree)


def _skip_silent(tree):
    kind = tree[0]
    if kind == "atom":
        return tree
    if kind == "not":
        return ("not", _skip_silent(tree[1]))
    if kind in ("&", "|", "->", "<->"):
        return (kind, _skip_silent(tree[1]), _skip_silent(tree[2]))
    if kind in ("X", "F", "G"):
        return (kind, _after_silent(_skip_silent(tree[1])))
    if kind == "U":
        # the left side has to hold at the visible positions before the right side does; it cannot skip ahead
        # like the others: at a silent step right before the visible step of the right side, it would be
        # looking at that very step
        return ("U", ("->", ("not", ("atom", _TAU)), _skip_silent(tree[1])), _after_silent(_skip_silent(tree[2])))
    if kind in ("Y", "O"):
        # past operators are only used as Y (O a), which does not depend on the silent steps in between
        return (kind, _skip_silent(tree[1]))
    raise ValueError(f"operator {kind} is not supported when skipping silent steps")


def skip_silent_steps(formula: str) -> str:
    """The formula (nuXmv syntax, activities substituted) rewritten so that only the visible steps count; see
    above. Formulas that do not use X are returned as they are."""
    if not uses_next(formula):
        return formula
    return _unparse(_skip_silent(_parse(formula)))


def _check_group(
    model: Model,
    items: List[Tuple[int, dict, str]],
    smv_path: str,
    nuxmv_command: str,
) -> Dict[int, NuxmvConstraintResult]:
    """Check the compiled constraints `items` (index, constraint, formula) on `model` in one nuXmv run; the
    results by index. The specs are written in order, so the results of nuXmv are matched back by position."""

    Path(smv_path).write_text(
        generate_nuxmv_model(model, [constraint for _, constraint, _ in items]), encoding="utf-8"
    )

    exit_code, output = run_nuxmv(smv_path, nuxmv_command)
    parsed = _split_results(output)

    if len(parsed) != len(items):
        raise RuntimeError(
            f"nuXmv gave {len(parsed)} results for {len(items)} constraints "
            f"(exit code {exit_code}):\n\n{output}"
        )

    return {
        i: NuxmvConstraintResult(
            name=constraint["name"], holds=holds, formula=formula, counterexample=trace or None
        )
        for (i, constraint, formula), (holds, trace) in zip(items, parsed)
    }


def check_constraints(
    source_file: str,
    constraints: Union[List[dict], str],
    nuxmv_command: str = "nuXmv",
    output_smv: Optional[str] = None,
    verbose: bool = False,
    skip_silent: bool = True,
) -> NuxmvCheckResult:
    """
    Library entry point, the nuXmv counterpart of ltl/lola/ltl_check.check_constraints: check the .bpmn or
    .pnml file `source_file` against `constraints`, a list of constraint dicts or the path of a JSON/YAML file
    holding it. Its raw formulas must be in nuXmv syntax, with "quoted task labels" and @end (see
    substitute_activities()): generate them with convert_constraints.py (`-s nuxmv`); the constraint files of
    this repo are in LoLA syntax and are not valid here.

    The model is the reachability graph of the net, with the silent steps of the net as steps of their own.
    With `skip_silent`, the formulas that count steps (use X) are rewritten so that only the visible steps count
    (skip_silent_steps()); the others are not affected by the silent steps. The nuXmv model is written to
    `output_smv` (default: next to the source file, "<stem>.smv"); all constraints are checked in a single
    nuXmv run.

    Returns a NuxmvCheckResult with one NuxmvConstraintResult per constraint, in order. Like the LoLA checker,
    this never raises for a failing constraint; a constraint that cannot be compiled (e.g. it names an unknown
    task) fails, with the reason in its `error`. Only genuine errors (bad input, nuXmv missing or failing)
    raise.
    """

    if isinstance(constraints, str):
        constraints = load_constraints_file(constraints)

    model = construct_model(source_file, verbose=verbose)

    if output_smv is None:
        output_smv = str(Path(source_file).with_suffix(".smv"))

    results: Dict[int, NuxmvConstraintResult] = {}
    compiled: List[Tuple[int, dict, str]] = []  # (index, constraint, formula)

    for i, constraint in enumerate(constraints):
        try:
            formula = compile_constraint(model.activity_symbols, constraint)
            if skip_silent:
                formula = skip_silent_steps(formula)
        except Exception as e:
            results[i] = NuxmvConstraintResult(name=constraint["name"], holds=False, error=str(e))
            continue
        # the spec is written as compiled: it is the formula that is checked
        compiled.append((i, {**constraint, "type": "raw", "formula": formula}, formula))

    if compiled:
        results.update(_check_group(model, compiled, output_smv, nuxmv_command))

    ordered = [results[i] for i in range(len(constraints))]

    if verbose:
        for result in ordered:
            print(f"{'[PASS]' if result.holds else '[FAIL]'} {result.name}"
                  + (f": {result.error}" if result.error else ""))

    return NuxmvCheckResult(results=ordered, pnml_path=None, model=model, smv_path=output_smv)


# ============================================================
# Main pipeline
# ============================================================

def validate(
    bpmn_file: str,
    constraints: List[dict],
    output_smv: str,
    nuxmv_command: str,
) -> None:

    # --------------------------------------------------------
    # BPMN
    #     ↓
    # Petri net
    #     ↓
    # Reachability graph
    # --------------------------------------------------------

    model = construct_model(
        bpmn_file
    )

    print_model_summary(model)

    if not constraints:

        print()
        print(
            "WARNING: CONSTRAINTS is empty. "
            "Add at least one LTL constraint."
        )

        return

    # --------------------------------------------------------
    # Reachability graph
    #     ↓
    # nuXmv model
    # --------------------------------------------------------

    smv = generate_nuxmv_model(
        model,
        constraints,
    )

    Path(output_smv).write_text(
        smv,
        encoding="utf-8",
    )

    print()
    print(
        f"[4] nuXmv model written to {output_smv}"
    )

    # --------------------------------------------------------
    # nuXmv
    #     ↓
    # LTL verification
    # --------------------------------------------------------

    print("[5] Running nuXmv")

    exit_code, output = run_nuxmv(
        output_smv,
        nuxmv_command,
    )

    print_results(output)

    if exit_code != 0:

        print()
        print("nuXmv returned an error:")
        print(output)

        sys.exit(exit_code)


def load_constraints_file(path: str) -> List[dict]:
    """
    Load a list of constraint dicts (same schema as CONSTRAINTS
    above) from a JSON or YAML file, chosen by extension.
    """

    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")

    if file_path.suffix.lower() in (".yaml", ".yml"):

        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "Reading .yaml/.yml constraint files requires PyYAML "
                "(pip install pyyaml)."
            ) from exc

        data = yaml.safe_load(text)

    else:
        data = json.loads(text)

    if not isinstance(data, list):
        raise ValueError(
            f"{path}: expected a JSON/YAML list of constraint dicts, "
            f"got {type(data).__name__}"
        )

    return data


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Validate a BPMN process model against LTL constraints, "
            "or check whether one set of LTL constraints implies "
            "another."
        )
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --------------------------------------------------------
    # check: BPMN model vs. the CONSTRAINTS list
    # --------------------------------------------------------

    check_parser = subparsers.add_parser(
        "check",
        help="Validate a BPMN model against the CONSTRAINTS list.",
    )

    check_parser.add_argument(
        "bpmn",
        help="Path to BPMN 2.0 XML file",
    )

    check_parser.add_argument(
        "--nuxmv",
        default="nuXmv",
        help=(
            "nuXmv executable or path "
            "(default: nuXmv)"
        ),
    )

    check_parser.add_argument(
        "--smv",
        default="generated_model.smv",
        help=(
            "Generated nuXmv model "
            "(default: generated_model.smv)"
        ),
    )

    # --------------------------------------------------------
    # implies: constraint set A vs. constraint set B
    # --------------------------------------------------------

    implies_parser = subparsers.add_parser(
        "implies",
        help=(
            "Check whether constraint set A implies constraint set "
            "B, independent of any BPMN model."
        ),
    )

    implies_parser.add_argument(
        "constraints_a",
        help=(
            "Path to a JSON/YAML file holding constraint set A "
            "(a list of constraint dicts)."
        ),
    )

    implies_parser.add_argument(
        "constraints_b",
        help=(
            "Path to a JSON/YAML file holding constraint set B "
            "(a list of constraint dicts)."
        ),
    )

    implies_parser.add_argument(
        "--nuxmv",
        default="nuXmv",
        help=(
            "nuXmv executable or path "
            "(default: nuXmv)"
        ),
    )

    implies_parser.add_argument(
        "--smv",
        default="implication_check.smv",
        help=(
            "Generated nuXmv model "
            "(default: implication_check.smv)"
        ),
    )

    args = parser.parse_args()

    if args.command == "check":

        validate(
            bpmn_file=args.bpmn,
            constraints=CONSTRAINTS,
            output_smv=args.smv,
            nuxmv_command=args.nuxmv,
        )

    elif args.command == "implies":

        constraints_a = load_constraints_file(args.constraints_a)
        constraints_b = load_constraints_file(args.constraints_b)

        check_implication(
            constraints_a=constraints_a,
            constraints_b=constraints_b,
            output_smv=args.smv,
            nuxmv_command=args.nuxmv,
        )


if __name__ == "__main__":
    main()