#!/usr/bin/env python3
# batch_runner.py
"""
Headless batch runner — invokes pipeline.py the same way streamlit_runner.py
does (build a JSON manifest, launch `python -u pipeline.py --batch-manifest ...`
as a subprocess, stream its stdout), without needing the Streamlit UI.

Run with:  OPENAI_API_KEY=sk-... python batch_runner.py
"""

import re
import json
import os
import subprocess
import sys
import tempfile
import argparse

# ── Constants (mirrors streamlit_runner.py) ─────────────────────────────────
MAX_WORKERS           = 1
NR_RUNS               = 1
ONLY_SUCCESSFUL       = True
MAX_RETRY_MULTIPLIER  = 3

# ── Manifest — one GPTDirect run over real CPWs ─────────────────────────────
MANIFESTS = {
    'GPTDirect': {
        "framework":            "GPTDirect",
        "runs":                 NR_RUNS,
        "name":                 "Run",
        "model":                "gpt-5.6-low",
        "mapping_model":        "gpt-5.6-low",
        "use_dedup":            False,
        "only_successful":      ONLY_SUCCESSFUL,
        "max_retry_multiplier": MAX_RETRY_MULTIPLIER,
        "gpt_direct_retry_mode": "repair"
    }
}

INSTRUCT_TMPL_CONFIG = {        
        "{syntax rules}": os.path.join('data', 'prmt', "rules", "bpmn syntax.txt"),
        "{general modelling rules}": os.path.join('data', 'prmt', "rules", "general modelling.txt"),
        "{cpw modelling rules}": os.path.join('data', 'prmt', "rules", "cpw modelling.txt"),
        "{knowledge statements}": lambda cpw: os.path.join('data', 'prmt', "knowledge", f"{cpw}.txt")
}

INPUT_TMPL_CONFIG = {
    "{cpw text}":  lambda cpw: os.path.join('data', "cpw", f"{cpw}.txt")
}


# placeholder for the task labels (data/prmt/knowledge/tasks/<cpw>.tasks.txt) in the
# instruction templates (see section_pattern)
TASKS_PLACEHOLDER = "{task labels}"

# placeholder for the extra instructions of the CPW (data/prmt/knowledge/instructs/<cpw>.instruct.txt); left out
# (with its heading) if the CPW has no such file
INSTRUCTIONS_PLACEHOLDER = "{instructions}"


def section_pattern(placeholder):
    """Regex matching `placeholder` in a template, with its "- ..." heading line and the blank lines before it."""
    return re.compile(r"\n*(?:^-[^\n]*\n)?" + re.escape(placeholder), re.MULTILINE)


def has_content(path):
    return os.path.isfile(path) and os.path.getsize(path) > 0


def main(sys_config, cpw, prompt_config, verbose=False, runs=NR_RUNS, flag=None):
    system = sys_config['system']; model = sys_config['model']
    id = f"{cpw}-{system}_{model.replace("-", "_")}".lower()
    if prompt_config['incl_model_guide']:
        id += "-mg"
    if prompt_config['incl_knowl']:
        id += "-ks"
    if prompt_config['incl_vocab']:
        id += "-vo"
    if flag:
        # keep the folder name filesystem-safe; the db stores the flag unchanged
        id += "-" + re.sub(r"[^\w.-]+", "_", flag)
    if prompt_config.get('optim_prmt'):
        id += "-opt"

    # choose the instruction template
    tmpl_suffix = ""
    if prompt_config['incl_model_guide']:
        tmpl_suffix += "-mg"
    if prompt_config['incl_knowl']:
        tmpl_suffix += "-ks"

    instruct_tmpl = os.path.join('data', 'prmt', f"instruct_tmpl{tmpl_suffix}.txt")
    with open(instruct_tmpl, "r", encoding="utf-8") as f:
        tmpl_text = f.read()

    tasks_path = os.path.join('data', 'prmt', "knowledge", "tasks", f"{cpw}.tasks.txt")
    if prompt_config['incl_vocab']:
        if TASKS_PLACEHOLDER not in tmpl_text:
            print(f"Cannot include tasks: {instruct_tmpl} has no {TASKS_PLACEHOLDER} placeholder.")
            return 1
        if not has_content(tasks_path):
            print(f"Cannot include tasks: {tasks_path} is missing or empty.")
            return 1

    # an optimized prompt takes the constraint statements from <cpw>-op.txt
    knowl_suffix = "-op" if prompt_config.get('optim_prmt') else ""
    knowl_path = os.path.join('data', 'prmt', "knowledge", f"{cpw}{knowl_suffix}.txt")
    if prompt_config['incl_knowl'] and not has_content(knowl_path):
        print(f"Cannot include knowledge statements: {knowl_path} is missing or empty.")
        return 1

    # root                             = "out"
    root                             = os.path.join("out")
    exp_dir                          = os.path.join(root, id)
    if os.path.exists(exp_dir):
        pass
        # print(f"experiment directory already exists: {exp_dir}")
        # return 1
    else:
        os.mkdir(exp_dir)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("Set OPENAI_API_KEY before running batch_runner.py")

    env = os.environ.copy()
    env["OPENAI_API_KEY"]           = api_key
    # structural similarity is only reproducible with a fixed string-hash seed (see compute_scores.py);
    # a value already in the environment wins, as there
    env.setdefault("PYTHONHASHSEED", "0")

    # - given the CPW & LLM, setup parameters
    llm_man = MANIFESTS[system]
    cur_man = llm_man.copy()
    cur_man['id']                   = id
    cur_man['cpw']                  = cpw
    cur_man["model"]                = model
    cur_man["runs"]                 = runs

    # instantiate prompts; optional sections without content (tasks if not requested, instructions if the CPW has
    # none) are left out of the template
    instruct_config = dict(INSTRUCT_TMPL_CONFIG)
    instructions_path = os.path.join('data', 'prmt', "knowledge", "instructs", f"{cpw}.instruct.txt")
    omitted = []
    instruct_config["{knowledge statements}"] = knowl_path
    if prompt_config['incl_vocab']:
        instruct_config[TASKS_PLACEHOLDER] = tasks_path
    else:
        omitted.append(TASKS_PLACEHOLDER)
    if has_content(instructions_path):
        instruct_config[INSTRUCTIONS_PLACEHOLDER] = instructions_path
    else:
        omitted.append(INSTRUCTIONS_PLACEHOLDER)
    omitted = [ph for ph in omitted if ph in tmpl_text]
    if omitted:
        # use a copy of the template without those sections
        for placeholder in omitted:
            tmpl_text = section_pattern(placeholder).sub("", tmpl_text)
        instruct_tmpl = os.path.join(exp_dir, os.path.basename(instruct_tmpl))
        with open(instruct_tmpl, "w", encoding="utf-8") as f:
            f.write(tmpl_text)

    input_tmpl = os.path.join('data', 'prmt', "input_tmpl.txt")

    # resolve per-CPW paths; pipeline.py instantiates these into each run folder
    def _resolve(config):
        return {term: (path(cpw) if callable(path) else path) for term, path in config.items()}

    task_templates = [
        { "tmpl": instruct_tmpl, "subst": _resolve(instruct_config), "out": "instruct.txt" },
        { "tmpl": input_tmpl,    "subst": _resolve(INPUT_TMPL_CONFIG),    "out": "input.txt" },
    ]

    # set reference BPMN
    cur_man["task_templates"]       = task_templates
    cur_man["gold_bpmn_filename"]   = f"{cpw}.bpmn"
    cur_man["gold_bpmn"]            = os.path.join("data", "ref", cur_man["gold_bpmn_filename"])
    cur_man["ltl_cnstr_filename"]   = f"{cpw}.json"
    cur_man["ltl_cnstr"]            = os.path.join("data", "prmt", "knowledge", "cnstrs", cur_man["ltl_cnstr_filename"])
    cur_man["cnstr_ontology"]       = os.path.join("data", "prmt", "knowledge", "cnstrs", "constraints.owl")

    # experiment-specific files
    manifest_path                   = os.path.join(exp_dir, "batch_manifest.json")
    #results_db                      = os.path.join(exp_dir, f"{cpw}.sqlite")
    results_db                      = os.path.join(root, f"results_db.sqlite")

    # print(cur_man)

    # store manifest
    cur_man = [ cur_man ] # TODO
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(cur_man, f, indent=2)

    cmd = [
        "python", "-u", "pipeline.py",
        "--batch-manifest",       manifest_path,
        "--max-workers",          str(MAX_WORKERS),
        "--results-db",           results_db,
        "--output-dir",           exp_dir,
        "--max-retry-multiplier", str(MAX_RETRY_MULTIPLIER),
        "--verbose",              str(verbose)
    ]
    if prompt_config['incl_model_guide']:
        cmd.append("--incl-model-guide")
    if prompt_config['incl_knowl']:
        cmd.append("--incl-knowl")
    if prompt_config['incl_vocab']:
        cmd.append("--incl-vocab")
    if prompt_config.get('optim_prmt'):
        cmd.append("--optim-prmt")
    if prompt_config.get('no_struct'):
        cmd.append("--no-struct")
    if prompt_config.get('no_cnstr'):
        cmd.append("--no-cnstr")
    if ONLY_SUCCESSFUL:
        cmd.append("--only-successful")
    if flag is not None:
        cmd += ["--flag", str(flag)]

    print(f"Launching: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env,
    )

    batch_id = None
    for raw_line in proc.stdout:
        line = raw_line.rstrip()
        print(line)

        m = re.match(r"BATCH_ID (\w+)", line)
        if m:
            batch_id = m.group(1)

        m = re.search(r"PROGRESS (\d+)/(\d+)", line)
        if m:
            x, y = int(m.group(1)), int(m.group(2))
            print(f"  -> progress: {x}/{y}")

    proc.wait()

    if proc.returncode not in (0, None):
        print(f"Pipeline exited with code {proc.returncode}.")
    if batch_id:
        print(f"Batch complete. batch_id={batch_id}  db={results_db}")

    return proc.returncode or 0

def parse_args():
    p = argparse.ArgumentParser(description="Run a batch pipeline job for a given CPW.")
    p.add_argument("-c", "--cpw", help="CPW identifier (matches data/cpw/<cpw>.txt), or a comma-separated list of them")
    p.add_argument("-mg", "--incl_model_guide", type=bool, nargs='?', const=True, default=False, help="Include modelling guidelines")
    p.add_argument("-ks", "--incl_knowl", type=bool, nargs='?', const=True, default=False, help="Include knowledge statements")
    p.add_argument("-vo", "--incl_vocab", type=bool, nargs='?', const=True, default=False, help="Include the vocabulary of task labels (data/prmt/knowledge/tasks/<cpw>.tasks.txt)")
    p.add_argument("-op", "--optim_prmt", action="store_true", help="The prompt is optimized: with -ks, the constraint statements are read from data/prmt/knowledge/<cpw>-op.txt; recorded in the 'optim_prmt' column of the results db, and '-opt' is appended to the run folder name")
    p.add_argument("-s", "--system", help=f"System identifier, i.e., one of {','.join(MANIFESTS.keys())}")
    p.add_argument("-m", "--model", help=f"Foundational model suffixed by effort (e.g., gpt-5.4-medium)")
    p.add_argument("-r", "--runs", type=int, default=NR_RUNS, help=f"Number of successful runs per CPW (default {NR_RUNS})")
    p.add_argument("-v", "--verbose", type=bool, nargs='?', const=True, default=False, help="Print detailed step stdouts (pipeline)")
    p.add_argument("--no-struct", action="store_true", help="Skip the structural comparison with the reference model")
    p.add_argument("--no-cnstr", action="store_true", help="Skip the constraint checking (LTL and other constraints)")
    p.add_argument("-f", "--flag", default=None, help="Free-form flag stored in the 'flag' column of each run in the results db")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys_config = { 'system': args.system, 'model': args.model }
    prompt_config = { 'incl_model_guide': args.incl_model_guide, 'incl_knowl': args.incl_knowl, 'incl_vocab': args.incl_vocab,
                     'optim_prmt': args.optim_prmt, 'no_struct': args.no_struct, 'no_cnstr': args.no_cnstr }

    cpws = [cpw.strip() for cpw in args.cpw.split(",") if cpw.strip()]
    exit_code = 0
    for cpw in cpws:
        print(f"\n\n=== CPW: {cpw} ===")
        exit_code = main(sys_config, cpw, prompt_config, args.verbose, args.runs, args.flag) or exit_code
    sys.exit(exit_code)
