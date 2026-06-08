#!/usr/bin/env python3
"""
detect.py - Stand-alone AI-involvement detector.

Signature-first: an explicit tool footer/email is PROOF and names the tool. The
PyTorch model (detector/ai_model.pt, sitting next to this file) and the style
indicators are SUPPORTING evidence with a stated probability - never sole proof.

Usage:
    python detect.py <file-or-folder> [more ...]
    python detect.py <path> --git
    python detect.py <path> --json
    python detect.py <path> --model /path/to/ai_model.pt

Verdict tiers (honest by design):
    CONFIRMED  an explicit AI-tool signature is present  -> proof; tool named.
    SUSPECTED  no signature, but strong style indicators + high model P(AI).
    POSSIBLE   a few weak style indicators.
    CLEAN      no AI indicators found  (NOT proof of human authorship).

This script depends on the indicator scanner (Ai-Code-Analyzer.py). It looks for
it next to this file first, then in the parent repo. The model is produced by the
parent's train_model.py, which saves straight into this folder.
"""
import os
import sys
import json
import argparse
import subprocess
import importlib.util
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_analyzer():
    """Locate Ai-Code-Analyzer.py: colocated with this file, else in the parent repo."""
    for cand in (SCRIPT_DIR / 'Ai-Code-Analyzer.py', REPO_ROOT / 'Ai-Code-Analyzer.py'):
        if cand.exists():
            return cand
    sys.exit("[detect] Could not find Ai-Code-Analyzer.py (looked in this folder and "
             f"its parent: {SCRIPT_DIR}, {REPO_ROOT}). It is required for scanning.")


analyzer = _load('aca', _find_analyzer())

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_TORCH:
    class Net(nn.Module):  # must mirror train_model.Net
        def __init__(self, n_in, n_out, hidden=32):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(hidden, n_out))

        def forward(self, x):
            return self.net(x)


def load_model(path):
    if not HAVE_TORCH or not path.exists():
        return None
    ck = torch.load(path, weights_only=False)
    model = Net(len(ck['features']), len(ck['classes']))
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return {'model': model, 'features': ck['features'], 'classes': ck['classes'],
            'mean': ck['mean'], 'std': ck['std']}


def feature_vector(findings, features):
    counts = Counter(f['indicator'] for f in findings)
    total, distinct = sum(counts.values()), len(counts)
    vec = []
    for name in features:
        if name == '_total_hits':
            vec.append(total)
        elif name == '_distinct_indicators':
            vec.append(distinct)
        else:
            vec.append(counts.get(name, 0))
    return vec


def model_probs(M, findings):
    if M is None:
        return None
    x = torch.tensor([feature_vector(findings, M['features'])], dtype=torch.float32)
    xn = (x - M['mean']) / M['std']
    with torch.no_grad():
        p = torch.softmax(M['model'](xn), 1)[0]
    return {c: float(p[i]) for i, c in enumerate(M['classes'])}


def assess(findings, attribution, probs):
    """Return (tier, p_ai). Signature => CONFIRMED proof; else graded suspicion."""
    p_ai = (probs or {}).get('ai')
    if attribution:
        return 'CONFIRMED', (p_ai if p_ai is not None else 1.0)
    if not findings:
        return 'CLEAN', (p_ai if p_ai is not None else 0.0)
    verdict, _score = analyzer.file_verdict(findings)
    if verdict == 'STRONG' or (p_ai is not None and p_ai >= 0.60):
        return 'SUSPECTED', p_ai
    return 'POSSIBLE', p_ai


TIER_ORDER = {'CONFIRMED': 0, 'SUSPECTED': 1, 'POSSIBLE': 2, 'CLEAN': 3}


# ---- git-history attribution: the footers/emails AI tools sign commits with ----
def find_git_repos(paths):
    """Find git repo roots at/under the given paths."""
    repos = []
    seen = set()
    for raw in paths:
        root = Path(analyzer._clean_path_arg(raw))
        if not root.exists():
            continue
        if (root / '.git').exists():
            rp = root.resolve()
            if rp not in seen:
                seen.add(rp)
                repos.append(root)
            continue
        for dp, dn, _ in os.walk(root):
            if '.git' in dn:
                rp = Path(dp).resolve()
                if rp not in seen:
                    seen.add(rp)
                    repos.append(Path(dp))
                dn[:] = []  # do not descend into a repo
            else:
                dn[:] = [d for d in dn if d not in analyzer.IGNORED_PARTS]
    return repos


def git_attribute(repo, max_commits):
    """Match TOOL_SIGNATURES against author/committer names+emails and commit bodies.

    Returns {tool: [commit_count, example_snippet]}. This is proof-grade: it reads
    what the tool actually wrote into the repo's history."""
    fmt = '%an%x1f%ae%x1f%cn%x1f%ce%x1f%B'
    try:
        out = subprocess.run(
            ['git', '-C', str(repo), 'log', '-z', f'--format={fmt}', '-n', str(max_commits)],
            capture_output=True, text=True, errors='ignore', timeout=90)
    except Exception:
        return {}, 0
    if out.returncode != 0:
        return {}, 0
    records = [r for r in out.stdout.split('\x00') if r.strip()]
    hits = {}
    for rec in records:
        hay = rec.replace('\x1f', ' ')
        matched_specific = False
        for tool, rx in analyzer.TOOL_SIGNATURES.items():
            if tool == 'Unspecified AI':
                continue
            m = rx.search(hay)
            if m:
                matched_specific = True
                e = hits.setdefault(tool, [0, analyzer._collapse(m.group(0))])
                e[0] += 1
        if not matched_specific:
            m = analyzer.TOOL_SIGNATURES['Unspecified AI'].search(hay)
            if m:
                e = hits.setdefault('Unspecified AI', [0, analyzer._collapse(m.group(0))])
                e[0] += 1
    return hits, len(records)


def run(paths, model_path, as_json, git=False, git_max=4000):
    M = load_model(model_path)
    extensions = set(analyzer.TARGET_EXTENSIONS)
    files = analyzer.gather_files([analyzer._clean_path_arg(p) for p in paths], extensions)

    results = []
    tally = Counter()
    tools = Counter()
    for fp in files:
        findings, attribution = analyzer.analyze_file(fp)
        probs = model_probs(M, findings)
        tier, p_ai = assess(findings, attribution, probs)
        tally[tier] += 1
        for t in attribution:
            tools[t] += 1
        if tier != 'CLEAN':
            results.append({
                'file': analyzer._display_path(fp), 'tier': tier,
                'tools': list(attribution), 'signature': next(iter(attribution.values()), ''),
                'p_ai': p_ai, 'tells': sorted({f['indicator'] for f in findings}),
                'n_findings': len(findings),
            })

    results.sort(key=lambda r: (TIER_ORDER[r['tier']], -(r['p_ai'] or 0)))

    # ---- git-history attribution (proof) ----
    git_repos = []          # [(display, {tool:[count,ex]}, n_commits)]
    git_tools = Counter()   # tool -> repos proven
    if git:
        for repo in find_git_repos(paths):
            hits, ncommits = git_attribute(repo, git_max)
            git_repos.append((analyzer._display_path(repo), hits, ncommits))
            for tool in hits:
                git_tools[tool] += 1

    if as_json:
        print(json.dumps({
            'files_scanned': len(files),
            'summary': dict(tally),
            'confirmed_tools_in_source': dict(tools),
            'git_history': [
                {'repo': d, 'commits_scanned': n,
                 'tools': {t: {'commits': c[0], 'example': c[1]} for t, c in h.items()}}
                for d, h, n in git_repos
            ] if git else None,
            'model': str(model_path) if M else None,
            'results': results,
        }, indent=2))
        return

    print("=" * 74)
    print("[*] AI INVOLVEMENT DETECTION")
    print(f"    model: {'loaded ' + model_path.name if M else 'NONE (signatures+indicators only)'}")
    print("=" * 74)
    for r in results:
        if r['tier'] == 'CONFIRMED':
            print(f"\n[CONFIRMED] {r['file']}")
            print(f"            PROOF: {', '.join(r['tools'])}  ::  \"{r['signature']}\"")
        else:
            pa = f"{r['p_ai'] * 100:.0f}%" if r['p_ai'] is not None else "n/a"
            print(f"\n[{r['tier']:<9}] {r['file']}   model P(AI)={pa}")
            tells = ', '.join(r['tells'][:6]) + (' ...' if len(r['tells']) > 6 else '')
            print(f"            {r['n_findings']} style tell(s): {tells}")

    if git:
        print("\n" + "=" * 74)
        print("[#] GIT HISTORY ATTRIBUTION (commit footers / author emails = proof)")
        print("=" * 74)
        if not git_repos:
            print("    No git repositories found under the given path(s).")
        for d, h, n in git_repos:
            if h:
                tag = ', '.join(f"{t} ({c[0]} commit{'s' if c[0] != 1 else ''})" for t, c in h.items())
                print(f"\n  [PROVEN] {d}   ({n} commit(s) scanned)")
                print(f"           {tag}")
                for t, c in h.items():
                    print(f"             - {t}: \"{c[1]}\"")
            else:
                shallow = " (shallow clone - only 1 commit of history)" if n <= 1 else ""
                print(f"\n  [clean ] {d}   ({n} commit(s) scanned){shallow}")

    print("\n" + "=" * 74)
    print("[v] VERDICT")
    print("=" * 74)
    print(f"    Files scanned ............... {len(files)}")
    print(f"    CONFIRMED (tool signature) .. {tally['CONFIRMED']}")
    print(f"    SUSPECTED (style, P(AI) hi) . {tally['SUSPECTED']}")
    print(f"    POSSIBLE  (weak style) ...... {tally['POSSIBLE']}")
    print(f"    CLEAN     (no indicators) ... {tally['CLEAN']}")
    if git:
        proven = sum(1 for _d, h, _n in git_repos if h)
        print(f"    GIT-PROVEN repos ............ {proven} / {len(git_repos)}")

    proof = bool(tools) or bool(git_tools)
    if proof:
        print("\n    >> AI INVOLVEMENT IS CONFIRMED  (irrefutable - the tool signed its own work):")
        for t, n in tools.most_common():
            print(f"      - {t}: {n} source file(s)")
        for t, n in git_tools.most_common():
            print(f"      - {t}: signed commits in {n} repo(s)")
    else:
        print("\n    >> No tool signature found in source" + (" or git history" if git else "") + ".")
        print("       SUSPECTED/POSSIBLE are statistical indications from style, NOT proof.")
        if not git:
            print("       Re-run with --git to check commit history (where tools usually sign).")
    print("=" * 74)
    print("NOTE: CONFIRMED/PROVEN = proof. SUSPECTED/POSSIBLE = probability, not proof. CLEAN means")
    print("      no indicators fired - it does NOT prove a human wrote it (most AI code leaves no tell).")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Detect AI involvement in code (signature-first).")
    ap.add_argument('paths', nargs='+', help="files and/or folders to scan")
    ap.add_argument('--model', default=str(SCRIPT_DIR / 'ai_model.pt'),
                    help="path to the trained model (default: ai_model.pt next to this script)")
    ap.add_argument('--json', action='store_true', dest='as_json')
    ap.add_argument('--git', action='store_true',
                    help="also scan git commit history for tool signatures (the real proof)")
    ap.add_argument('--git-max', type=int, default=4000,
                    help="max commits to scan per repo (default 4000)")
    args = ap.parse_args()
    run(args.paths, Path(args.model), args.as_json, git=args.git, git_max=args.git_max)
