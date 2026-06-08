#!/usr/bin/env python3
"""
train.py - Aggregate Ai-Code-Analyzer scan logs and (re)build the training report.

Triggered automatically by Ai-Code-Analyzer.py after each scan (unless --no-learn),
and runnable standalone:

    python train.py            # full report to stdout + logs/training_report.txt
    python train.py --quiet    # write files only, one-line summary to stderr

Beyond raw frequency, this computes AI-vs-HUMAN *discrimination*: now that logs/
can contain scans of known AI-generated codebases (labelled in logs/labels.json),
it measures how much more often each indicator fires in AI code than human code.
An indicator with high "lift" is a real tell; one near 1.0x is just noise.
"""
import sys
import re
import json
import importlib.util
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
LOGS_DIR = SCRIPT_DIR / 'logs'
ANALYZER = SCRIPT_DIR / 'Ai-Code-Analyzer.py'

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

_FINDING_RE = re.compile(r'^\s*Line\s+(\d+)\s*\|\s*(\w+)\s*\|\s*method:\s*(.+?)\s*$')


def indicator_confidence():
    """Pull the indicator->confidence map from the analyzer so the report stays in sync."""
    try:
        spec = importlib.util.spec_from_file_location('aca', ANALYZER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return {k: v['confidence'] for k, v in mod.INDICATORS.items()}
    except Exception:
        return {}


_VERDICT_RE = re.compile(r'^VERDICT:\s*(STRONG|MODERATE|WEAK)')
_VERDICT_VAL = {'STRONG': 3, 'MODERATE': 2, 'WEAK': 1}


def parse_log(path):
    """Return (target, files_analyzed, findings, verdicts) for a .log/.json scan log.

    verdicts = list of per-flagged-file verdict values (STRONG=3/MODERATE=2/WEAK=1),
    used to measure detection accuracy against labelled classes."""
    target, analyzed, findings, verdicts = '', 0, [], []
    try:
        if path.suffix.lower() == '.json':
            data = json.loads(path.read_text(encoding='utf-8', errors='ignore'))
            target = data.get('target', '')
            analyzed = int(data.get('files_analyzed', 0) or 0)
            for fr in data.get('files', []):
                v = _VERDICT_VAL.get(str(fr.get('verdict', '')).upper())
                if v:
                    verdicts.append(v)
                for x in fr.get('findings', []):
                    findings.append({'file': fr.get('file', ''),
                                     'indicator': x.get('indicator', ''),
                                     'match': x.get('match', ''),
                                     'context': x.get('snippet', '') or x.get('match', '')})
        else:
            cur_file, cur = '', None
            for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
                if line.startswith('Target'):
                    target = line.split(':', 1)[1].strip()
                elif line.startswith('Files analyzed'):
                    try:
                        analyzed = int(line.split(':', 1)[1].strip())
                    except ValueError:
                        pass
                elif line.startswith('FILE'):
                    cur_file = line.split(':', 1)[1].strip()
                    cur = None
                elif _VERDICT_RE.match(line):
                    verdicts.append(_VERDICT_VAL[_VERDICT_RE.match(line).group(1)])
                else:
                    m = _FINDING_RE.match(line)
                    if m:
                        cur = {'file': cur_file, 'indicator': m.group(3), 'match': '', 'context': ''}
                        findings.append(cur)
                    elif cur is not None:
                        s = line.strip()
                        if s.startswith('Match'):
                            cur['match'] = s.split(':', 1)[1].strip()
                        elif s.startswith('Context'):
                            cur['context'] = s.split(':', 1)[1].strip()
    except Exception:
        pass
    return target, analyzed, findings, verdicts


def load_labels():
    """Load (or seed) logs/labels.json mapping target paths to the 'ai' / 'human' classes."""
    f = LOGS_DIR / 'labels.json'
    if not f.exists():
        template = {
            "_comment": ("Classify scan targets by path substring (case-insensitive). "
                         "Precedence ai > tool > human. 'ai' = AI-generated code, "
                         "'tool' = source of AI coding tools (claude-code, cursor, ...), "
                         "'human' = hand-written baseline (default). Edit to match your data."),
            "ai": ["Training Data"],
            "tool": ["Vibe Coding Tools"],
            "human": []
        }
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(template, indent=2), encoding='utf-8')
        except Exception:
            pass
        return template
    try:
        return json.loads(f.read_text(encoding='utf-8'))
    except Exception:
        return {"ai": [], "human": []}


def load_suppressions():
    """Read curated suppression substrings from logs/suppressions.txt (mirrors the scanner),
    so the training report reflects what a suppressed scan would actually show."""
    f = LOGS_DIR / 'suppressions.txt'
    items = []
    if f.exists():
        for line in f.read_text(encoding='utf-8', errors='ignore').splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                items.append(line.lower())
    return items


def is_suppressed(finding, suppressions):
    if not suppressions:
        return False
    hay = (finding.get('match', '') + ' ' + finding.get('context', '')).lower()
    return any(s in hay for s in suppressions)


def classify(target, labels):
    """Map a scan target to a class. Precedence: ai > tool > human (default).

    'ai'   = code generated BY an AI (positive samples, e.g. Training Data).
    'tool' = source code OF an AI coding tool (Cursor/claude-code/copilot/...);
             reveals the conventions and signatures of the AI-coding ecosystem.
    'human'= conventional, hand-written baseline (everything else)."""
    t = (target or '').lower()
    for s in labels.get('ai', []):
        if s and s.lower() in t:
            return 'ai'
    for s in labels.get('tool', []):
        if s and s.lower() in t:
            return 'tool'
    for s in labels.get('human', []):
        if s and s.lower() in t:
            return 'human'
    return 'human'  # default: treat unlabelled targets as the human baseline


def collect():
    """Parse all logs, dedupe to the latest log per target, and return (latest, log_count)."""
    log_files = [p for p in sorted(LOGS_DIR.rglob('*'))
                 if p.is_file() and p.suffix.lower() in {'.log', '.json'}
                 and p.name != '.training_state.json']
    latest = {}  # target -> (mtime, target, analyzed, findings, verdicts)
    for p in log_files:
        target, analyzed, findings, verdicts = parse_log(p)
        if not target:
            continue
        mt = p.stat().st_mtime
        if target not in latest or mt >= latest[target][0]:
            latest[target] = (mt, target, analyzed, findings, verdicts)
    return latest, len(log_files), log_files


def drop_ancestor_targets(latest, labels):
    """Resolve overlapping parent/child scans, class-aware.

    Two passes:
      1) Drop a parent that contains a *different-class* descendant (e.g. a human-
         labelled "Code Stuff" that holds an "ai" subfolder) - it would contaminate.
      2) Among survivors, drop a child whose *same-class* ancestor also survives -
         the comprehensive parent already covers it (avoids double-counting and
         keeps a full pure-class parent like all of Training Data intact)."""
    def norm(t):
        return t.replace('/', '\\').rstrip('\\').lower()
    norms = {t: norm(t) for t in latest}

    def is_anc(a, b):  # a is an ancestor of b
        return a != b and norms[b].startswith(norms[a] + '\\')

    survivors = {t: v for t, v in latest.items()
                 if not any(is_anc(t, o) and classify(o, labels) != classify(t, labels)
                            for o in latest)}
    keep = {t: v for t, v in survivors.items()
            if not any(is_anc(o, t) and classify(o, labels) == classify(t, labels)
                       for o in survivors)}
    return keep


def update_state(log_files):
    state_file = LOGS_DIR / '.training_state.json'
    try:
        prev = json.loads(state_file.read_text(encoding='utf-8'))
    except Exception:
        prev = {}
    new_state, changed = {}, 0
    for p in log_files:
        st = p.stat()
        key = str(p.relative_to(LOGS_DIR))
        sig = [int(st.st_mtime), st.st_size]
        new_state[key] = sig
        if prev.get(key) != sig:
            changed += 1
    try:
        state_file.write_text(json.dumps(new_state), encoding='utf-8')
    except Exception:
        pass
    return changed


def main():
    quiet = '--quiet' in sys.argv
    if not LOGS_DIR.exists():
        if not quiet:
            print('[train] No logs/ folder - nothing to train on.', file=sys.stderr)
        return

    conf = indicator_confidence()
    labels = load_labels()
    suppressions = load_suppressions()
    latest_all, n_logs, log_files = collect()
    n_targets_all = len(latest_all)
    latest = drop_ancestor_targets(latest_all, labels)
    changed = update_state(log_files)
    suppressed = 0

    overall_hits = Counter()
    overall_files = defaultdict(set)
    overall_ctx = defaultdict(Counter)
    class_analyzed = Counter()
    class_targets = defaultdict(set)
    class_flagged = defaultdict(lambda: defaultdict(set))  # class -> indicator -> {(target,file)}
    class_hits = defaultdict(Counter)

    for _mt, target, analyzed, findings, _verdicts in latest.values():
        cls = classify(target, labels)
        class_analyzed[cls] += analyzed
        class_targets[cls].add(target)
        for fd in findings:
            ind = fd['indicator']
            if not ind:
                continue
            if is_suppressed(fd, suppressions):
                suppressed += 1
                continue
            overall_hits[ind] += 1
            overall_files[ind].add((target, fd['file']))
            if fd['context']:
                overall_ctx[ind][fd['context'][:90]] += 1
            class_hits[cls][ind] += 1
            class_flagged[cls][ind].add((target, fd['file']))

    ai_tot = class_analyzed['ai']
    tool_tot = class_analyzed['tool']
    hu_tot = class_analyzed['human']

    # ---- Detection accuracy of the style-only verdict (no signatures) ----
    # Ground truth from the class-resolved targets: known-AI files vs human files.
    acc_ai_n, acc_ai_v, acc_ai_targets = 0, [], []
    acc_hu_n, acc_hu_v = 0, []
    for (_m, t, a, _f, v) in latest.values():
        c = classify(t, labels)
        if c == 'ai':
            acc_ai_n += a
            acc_ai_v += v
            acc_ai_targets.append(t)
        elif c == 'human':
            acc_hu_n += a
            acc_hu_v += v
    acc_ai_target = ', '.join(acc_ai_targets)

    def _rate(verdicts, total, thr):
        return 100.0 * sum(1 for x in verdicts if x >= thr) / total if total else 0.0

    def _pct(cls, ind, tot):
        return 100.0 * len(class_flagged[cls][ind]) / tot if tot else 0.0

    def _lift(num, den):
        return (num / den) if den > 0 else (float('inf') if num > 0 else 0.0)

    disc_rows = []
    inds = set(list(class_hits['ai']) + list(class_hits['tool']) + list(class_hits['human']))
    for ind in inds:
        ai_pct = _pct('ai', ind, ai_tot)
        tool_pct = _pct('tool', ind, tool_tot)
        hu_pct = _pct('human', ind, hu_tot)
        ai_lift = _lift(ai_pct, hu_pct)
        tool_lift = _lift(tool_pct, hu_pct)
        disc_rows.append((ai_lift, ai_pct, tool_pct, hu_pct, tool_lift, ind))
    # Rank by AI lift (then AI%), so the strongest AI-generated-code tells sort first.
    disc_rows.sort(key=lambda r: (1e9 if r[0] == float('inf') else r[0], r[1]), reverse=True)

    out = []
    out.append('=' * 72)
    out.append('AI CODE ANALYZER - TRAINING REPORT (aggregated from logs/)')
    out.append('=' * 72)
    out.append(f"Updated         : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    out.append(f"Logs processed  : {n_logs}  ({n_targets_all} target(s) -> "
               f"{len(latest)} after dropping parent-overlap scans; new/changed: {changed})")
    if suppressions:
        out.append(f"Suppressed      : {suppressed} finding(s) via logs/suppressions.txt "
                   f"({len(suppressions)} rule(s))")
    out.append('')
    out.append('LABELLED CLASSES (edit logs/labels.json to refine):')
    for cls in ('ai', 'tool', 'human'):
        out.append(f"  {cls:<6}: {len(class_targets[cls])} target(s), {class_analyzed[cls]} files analyzed")
        for t in sorted(class_targets[cls]):
            out.append(f"           - {t}")
    out.append('')

    out.append('CLASS DISCRIMINATION  (% of files in each class flagged; lift = class%/human%):')
    out.append('  ai = AI-generated code   tool = AI-tool source   human = hand-written baseline')
    out.append(f"  {'indicator':<30}{'conf':<7}{'AI %':>7}{'tool %':>8}{'human %':>9}{'AIlift':>8}{'toollift':>10}")
    out.append('  ' + '-' * 79)
    if ai_tot == 0:
        out.append('  (no AI-labelled logs - add the AI codebase to logs/labels.json "ai" list)')
    if tool_tot == 0:
        out.append('  (no tool-labelled logs - scan F:\\...\\Vibe Coding Tools to populate the tool class)')
    for ai_lift, ai_pct, tool_pct, hu_pct, tool_lift, ind in disc_rows:
        als = 'inf' if ai_lift == float('inf') else f"{ai_lift:.1f}x"
        tls = 'inf' if tool_lift == float('inf') else f"{tool_lift:.1f}x"
        out.append(f"  {ind:<30}{conf.get(ind, '?'):<7}{ai_pct:6.1f}%{tool_pct:7.1f}%"
                   f"{hu_pct:8.1f}%{als:>8}{tls:>10}")
    out.append('  READING: high AIlift = tell of AI-GENERATED code. high toollift = convention of')
    out.append('  the AI-tooling ecosystem. high on BOTH = general AI signal; AI-only = generation tell.')
    out.append('')

    out.append('DETECTION ACCURACY  (style-only verdict on files WITHOUT a tool signature):')
    if acc_ai_n and acc_hu_n:
        out.append(f"  ground truth: {acc_ai_n} known-AI files (in {len(acc_ai_targets)} "
                   f"labelled scan(s)) vs {acc_hu_n} human-baseline files")
        out.append(f"  {'call AI when verdict >=':<26}{'AI caught':>11}{'AI missed':>11}{'human FP':>10}{'bal.acc':>9}")
        out.append('  ' + '-' * 65)
        for name, thr in (('WEAK  (any tell)', 1), ('MODERATE (signal>=4)', 2), ('STRONG', 3)):
            rec = _rate(acc_ai_v, acc_ai_n, thr)
            fpr = _rate(acc_hu_v, acc_hu_n, thr)
            bal = (rec + (100 - fpr)) / 2
            out.append(f"  {name:<26}{rec:>10.1f}%{100 - rec:>10.1f}%{fpr:>9.1f}%{bal:>8.1f}%")
        out.append('  recall = % of known-AI files flagged; human FP = % of hand-written files flagged;')
        out.append('  bal.acc = (recall + specificity)/2. Style alone is high-precision, low-recall -')
        out.append('  trust a STRONG flag, but absence of a flag does NOT mean human-written.')
    else:
        out.append('  (need both an "ai" and a "human" labelled scan to measure accuracy)')
    out.append('')

    out.append('INDICATOR FREQUENCY  (raw hits across deduped logs):')
    for ind, n in overall_hits.most_common():
        out.append(f"  {n:>6} hits / {len(overall_files[ind]):>4} file(s)  [{conf.get(ind, '?'):<6}] {ind}")
    if not overall_hits:
        out.append('  (no findings recorded)')
    out.append('')
    out.append('TOP REPEATED CONTEXTS PER INDICATOR  (false-positive candidates):')
    for ind, _ in overall_hits.most_common():
        top = overall_ctx[ind].most_common(6)
        if not top:
            continue
        out.append(f"  [{ind}]")
        for ctx, c in top:
            out.append(f"      {c:>4}x  {ctx}")
    out.append('')

    report = '\n'.join(out)
    (LOGS_DIR / 'training_report.txt').write_text(report, encoding='utf-8')

    # Suggested suppressions: heavily repeated, non-High contexts that don't discriminate.
    suggestions = []
    for ind, ctxs in overall_ctx.items():
        if conf.get(ind) == 'High':
            continue
        for ctx, c in ctxs.items():
            if c >= 4 and len(ctx) >= 8:
                suggestions.append((c, ctx))
    suggestions.sort(reverse=True)
    sug = ["# Suggested suppression substrings (review, then copy wanted lines into",
           "# suppressions.txt). A finding is dropped when its match/context contains one.", ""]
    sug += [f"# {c:>4}x : {ctx}" for c, ctx in suggestions[:60]]
    (LOGS_DIR / 'suppressions.suggested.txt').write_text("\n".join(sug), encoding='utf-8')

    if quiet:
        print(f"[train] retrained from {len(latest)} target(s) ({changed} new/changed log(s)).",
              file=sys.stderr)
    else:
        print(report)
        if disc_rows and ai_tot:
            top = ', '.join(f"{ind} ({'inf' if r[0] == float('inf') else f'{r[0]:.1f}x'})"
                            for r in disc_rows[:4])
            print(f"\n[train] Strongest AI discriminators: {top}")


if __name__ == '__main__':
    main()
