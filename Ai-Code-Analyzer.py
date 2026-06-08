import os
import sys
import re
import csv
import json
import argparse
import subprocess
from datetime import datetime
from collections import Counter, defaultdict
from pathlib import Path

# Make sure we can print emoji / box-drawing snippets on any console without crashing.
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

# Directory of this script; default logs are written to <script dir>/logs/.
SCRIPT_DIR = Path(__file__).resolve().parent

# Weighting used for the per-file verdict and summary ranking.
CONFIDENCE_WEIGHT = {'High': 3, 'Medium': 2, 'Low': 1}

# Emoji / pictographs that AI tooling sprinkles through comments and logs.
# Training note: the broad 2600-27BF / 2B00-2BFF ranges matched typographic
# symbols humans use in shader UIs (music notes ♫, stars ★, arrows ➜), so we
# now use the true-emoji plane plus a curated allowlist of AI-favoured symbols.
EMOJI_CLASS = (r"[\U0001F000-\U0001FAFF"
               r"⁉‼™ℹ☑☔☕☠⚠⚡"
               r"✅✔✖✨✳✴❓❕❗"
               r"➕➖➗➡❌❎⬅⬆⬇⭐⭕]")

# --------------------------------------------------------------------------
# Code-aware detectors (used instead of a flat regex for the two indicators
# that produced the most false positives on real third-party source).
#
# Training note: on real Unity/Rust projects the old flat-regex versions of
# "Over-Commentary" and "Narrating Comments" fired thousands of times on
# license headers, XML-doc (/// <summary>) and ordinary, accurate human
# comments. These detectors skip documentation/license/URL lines and require
# tighter conditions so a genuine AI tell is needed to trigger.
# --------------------------------------------------------------------------

# Lines that are documentation, not casual commentary.
_DOC_LINE_RE = re.compile(r'^\s*(?:///|//!|/\*\*|/\*!|\*/|\*\s|\*$|#!|#\s*region|#\s*endregion|=begin|=end)')
# Markup/structured doc tags (XML-doc, JSDoc, Doxygen, etc.).
_DOC_TAG_RE = re.compile(r'</?(?:summary|param|returns?|remarks|example|exception|typeparam|see|inheritdoc)\b|@(?:param|returns?|throws|brief|author|since|deprecated|see|example)\b', re.I)
# License / provenance boilerplate that legitimately spans many comment lines.
_LICENSE_RE = re.compile(r'copyright|licen[sc]e|spdx|permission is hereby|all rights reserved|redistribution|warranty', re.I)
_URL_RE = re.compile(r'https?://|www\.')
# C/preprocessor-style directives that look like "#word".
_DIRECTIVE_RE = re.compile(r'^(?:include|define|undef|ifn?def|if|else|elif|endif|pragma|region|endregion|error|warning|line|import|using|nullable)\b')
_CODE_KEYWORD_RE = re.compile(
    r'\b(?:return|if|else|for|while|switch|case|break|continue|var|let|const|'
    r'int|uint|float|double|bool|void|new|public|private|static|struct|class|'
    r'fixed[234]?|half[234]?|float[234]?)\b')


def _looks_like_code(body):
    """True if a comment body is actually commented-out source code, not prose.

    Catches the common shader/Rust cases that used to inflate Over-Commentary and
    Narrating Comments: //return float4(...);  //#pragma ...  //uint x = id * 3;"""
    b = body.strip()
    if not b:
        return False
    # A nested comment marker or preprocessor directive (//#pragma, // //code, #define).
    if b[0] in '#/':
        return True
    # Statement-ish: ends with a code terminator.
    if b.endswith((';', '{', '}', ')', ',')):
        return True
    # Starts with an identifier directly applied/assigned: foo(  a.b =  arr[i]=
    if re.match(r'[A-Za-z_][\w\.]*(?:\[[^\]]*\])?\s*[\(=]', b):
        return True
    # A code keyword paired with an operator/terminator (e.g. "return x", "int n =").
    if _CODE_KEYWORD_RE.search(b) and re.search(r'[=;(){}]|\breturn\b', b):
        return True
    return False


def _pure_comment(line):
    """If the whole (trimmed) line is a single-line // or # comment, return its body, else None.

    A `#` immediately followed by a keyword (no space) is a C/C++/HLSL/shader
    preprocessor directive (#define, #include, #pragma), NOT a comment — while
    "# Import the os module" (with a space) is a genuine Python/shell comment."""
    t = line.strip()
    if t.startswith('//'):
        return t[2:].strip()
    if t.startswith('#'):
        rest = t[1:]
        # `#[derive(...)]` / `#![...]` are Rust attributes and `#!` is a shebang -
        # not comments. A directive keyword (#define, #pragma) isn't a comment either.
        if not rest or rest[0] in '![' or _DIRECTIVE_RE.match(rest):
            return None
        return rest.strip()
    return None


def _is_doc_or_license(line, body):
    return bool(_DOC_LINE_RE.match(line) or _DOC_TAG_RE.search(body)
                or _LICENSE_RE.search(body) or _URL_RE.search(body))


def detect_over_commentary(lines, threshold=5):
    """Flag runs of >= threshold consecutive *conversational* comment lines.

    Documentation, license headers, directives and commented-out code break the
    run and are never counted, which is what separates AI line-by-line narration
    from normal doc blocks."""
    hits = []
    run_start = None
    run_len = 0

    def flush():
        nonlocal run_start, run_len
        if run_start is not None and run_len >= threshold:
            hits.append((run_start, lines[run_start].strip()))
        run_start = None
        run_len = 0

    for i, line in enumerate(lines):
        body = _pure_comment(line)
        conversational = False
        if body:
            # Require real prose: skip docs/license/URLs, directives, commented-out
            # code, and decorative rule lines ("# ─────", "// =====") with no words.
            if not (_is_doc_or_license(line, body)
                    or _DIRECTIVE_RE.match(body)
                    or _looks_like_code(body)
                    or sum(c.isalpha() for c in body) < 3):
                conversational = True
        if conversational:
            if run_start is None:
                run_start = i
            run_len += 1
        else:
            flush()
    flush()
    return hits


# A comment that *narrates a trivial mechanical operation* — the actual AI tell,
# as opposed to a human comment explaining domain logic.
_NARRATE_RE = re.compile(
    r"^(?:import(?:ing)?|define|defining|declare|declaring|initiali[sz]e|initiali[sz]ing|"
    r"instantiate|instantiating|loop(?:ing)? through|iterate over|iterating over|"
    r"return(?:ing)?|print(?:ing)?|increment|decrement|append(?:ing)?|call the|"
    r"create a new instance|now (?:we|let'?s)|(?:first|next|then|finally|lastly),)\b",
    re.I)


def _next_code_line(lines, start):
    """Return the next non-blank line if it is code (not a comment), else None."""
    for j in range(start, min(start + 4, len(lines))):
        t = lines[j].strip()
        if not t:
            continue
        return None if _pure_comment(lines[j]) is not None else t
    return None


def detect_narrating_comments(lines, max_words=6):
    """Flag short comments that narrate the very next line of code.

    Requires: trivial narration verb at the start, <= max_words words, not a
    doc comment, and an actual line of code immediately after — so accurate,
    detailed human comments ("// Check if glyph is in the font asset") don't fire."""
    hits = []
    for i, line in enumerate(lines):
        body = _pure_comment(line)
        if not body or _DOC_LINE_RE.match(line):
            continue
        if not _NARRATE_RE.match(body):
            continue
        # Skip commented-out code like "//return float4(...);" or "//define X".
        if _looks_like_code(body):
            continue
        if len(body.rstrip('.').split()) > max_words:
            continue
        if _next_code_line(lines, i + 1) is None:
            continue
        hits.append((i, line.strip()))
    return hits


# Static patterns that map to AI coding behaviors.
# Each indicator: regex, human description, and a confidence band (High/Medium/Low).
INDICATORS = {
    # ---- High confidence: these almost never appear in deliberate human code ----
    'Conversational Leakage': {
        # \bhere'?s\b avoids matching the "here's" inside "There's"; the object is
        # restricted to code-ish nouns so "Here's the hierarchy" (human) won't match.
        'regex': r"\b(?:certainly|of course|sure thing|great question)[!,]|\bhere'?s (?:the |an? |your )?(?:updated|refactored|revised|corrected|fixed|complete|full|final|modified|improved|following )*(?:code|implementation|function|method|class|script|solution|snippet|example|version|fix|approach|refactor)\b|i hope this helps|let me know if|as an ai(?: language model)?|feel free to (?:reach out|contact|ask|let me know|modify|customize|adjust|tweak)|i'?m sorry,? but|i (?:cannot|can'?t) (?:assist|help|provide|fulfill)|happy to (?:help|assist)|hope (?:this|that) helps",
        'desc': 'Chat-assistant phrasing leaked into the file (e.g. "Certainly!", "Here\'s the updated code").',
        'confidence': 'High',
    },
    'Knowledge Cutoff Leakage': {
        'regex': r"as of my (?:last )?(?:knowledge|training)(?: cutoff| update)?|my (?:knowledge|training) (?:cutoff|data)|i (?:was|am) trained (?:on|up to)|based on my training data|up to my last update",
        'desc': 'Model self-references about training data or knowledge cutoffs.',
        'confidence': 'High',
    },
    'AI Tool Signature': {
        # Signatures harvested from the AI-tool source corpus (Vibe Coding Tools):
        # the exact footers/emails Claude Code, Codex, Gemini CLI, Task Master, etc.
        # stamp into generated code & commits. noreply@anthropic/openai.com are
        # vendor markers; generic github-actions[bot]@users.noreply is NOT matched.
        'regex': r"generated (?:by|with|using) \[?(?:chat\s?gpt|gpt-?[0-9]|claude(?: code)?|codex|copilot|gemini(?: cli)?|cursor|aider|devin|bard|task\s?master|llm|an? (?:ai|llm))"
                 r"|co-?authored-?by:?\s*(?:claude|codex|cursor|copilot|gemini|aider|devin|cline|gpt-?\d|chat\s?gpt|task\s?master)\b"
                 r"|\bnoreply@(?:anthropic|openai)\.com\b"
                 r"|(?:claude|codex|cursor|gemini-cli|copilot|aider|devin)\[bot\]@"
                 r"|\U0001F916\s*generated with"
                 r"|github copilot"
                 r"|written by (?:chat\s?gpt|claude|copilot|codex|cursor|ai)"
                 r"|\bai[- ]generated\b"
                 r"|powered by (?:gpt|chat\s?gpt|openai|claude|anthropic)",
        'desc': 'Explicit attribution to an AI model/tool (Claude Code, Codex, Gemini CLI, etc.).',
        'confidence': 'High',
    },
    'Placeholder Values': {
        # Bare "placeholder" removed: it is a normal UI API term (inputField.placeholder,
        # React placeholder={...}). We only match it as an explicit placeholder *value*.
        'regex': r"your[_\- ]?(?:api[_\- ]?key|token|secret|password|username|email|domain)|<your[_\- ][^>]{0,30}>|example\.com|user@example|john(?:doe|\.doe|@)|jane(?:doe|\.doe)|lorem ipsum|['\"](?:placeholder|changeme|your[_\- ]\w+|insert[_\- ]\w+)['\"]|\bchange[_\- ]?me\b|insert[_\- ]your|replace[_\- ](?:this|with your)|\bx{6,}\b|sk-[a-z0-9]{16,}|todo:?\s*replace",
        'desc': 'Throwaway placeholder data (your_api_key, example.com, lorem ipsum, "changeme").',
        'confidence': 'High',
    },
    'Context Window Truncation': {
        'regex': r"(?:#|//)\s*\.\.\.\s*(?:existing|rest of|remaining|previous|other|same)\b|(?:#|//)\s*rest of (?:the )?(?:code|file|function|method|logic)(?: (?:as before|here|unchanged|remains the same|goes here))?|(?:#|//)\s*\.\.\.\s*\(.*\)|(?:#|//)\s*(?:other|remaining) (?:methods|functions|code|imports)(?: (?:here|omitted|unchanged))?|(?:#|//)\s*(?:code )?unchanged|/\*\s*\.\.\.\s*\*/|(?:#|//)\s*same as (?:before|above)|(?:#|//)\s*\.\.\.\s*$",
        'desc': 'Truncation markers showing a snippet was cropped ("... rest of code unchanged ...").',
        'confidence': 'High',
    },

    # ---- Medium confidence: strong stylistic tells, occasional false positives ----
    'Over-Commentary': {
        # Code-aware: runs of conversational comments, skipping docs/license/directives.
        'func': detect_over_commentary,
        'desc': 'Dense blocks of 5+ consecutive conversational comments (AI hyper-explanation).',
        'confidence': 'Medium',
    },
    'Narrating Comments': {
        # Code-aware: short comment that mirrors the trivial operation on the next line.
        # Training lift was 0.8x (slightly MORE common in human shader code than AI),
        # so it is a weak signal -> Low confidence.
        'func': detect_narrating_comments,
        'desc': 'Short comments that narrate the very next line ("# Import the os module", "# Loop through items").',
        'confidence': 'Low',
    },
    'AI Boilerplate Phrasing': {
        # Dropped "note: this" - it matched ordinary human "// Note: This ..." comments.
        'regex': r"\bfor (?:simplicity|brevity|demonstration|illustration)(?:'?s sake| purposes)?|in a (?:real[- ]world|production)(?: scenario| environment| application| setting)?|this is (?:just )?a (?:simple|basic|minimal|trivial) (?:example|implementation|version)|for (?:production|real) use|in this example,? we|disclaimer:|for (?:educational|illustrative) purposes",
        'desc': 'Tutorial-style hedging ("for simplicity", "in a real-world scenario", "this is a basic example").',
        'confidence': 'Medium',
    },
    'Emoji Usage': {
        'regex': EMOJI_CLASS,
        'desc': 'Emoji / pictographs embedded in source, comments, or strings.',
        'confidence': 'Medium',
    },
    'Markdown Leakage': {
        'regex': r"^[ \t]*```",
        'desc': 'Markdown code-fence (```) left in a source file from a copy-paste out of chat.',
        'confidence': 'Medium',
    },
    'Superficial Error Handling': {
        'regex': r"except\s+(?:Exception|BaseException)?\s*:\s*pass|except\s*:\s*pass|catch\s*\([^)]*\)\s*\{\s*\}|catch\s*\([^)]*\)\s*\{\s*//[^\n]*\n?\s*\}|rescue\s*=>\s*\w+\s*\n\s*end",
        'desc': 'Empty/generic try-catch blocks that swallow errors without logging.',
        # Training lift 0.0x in AI (200+ hits were human Python); a generic code smell,
        # not an AI tell -> Low confidence.
        'confidence': 'Low',
    },
    'AI Placeholder Hallucination': {
        'regex': r"import\s+nonexistent|from\s+\S+\s+import\s+\w*_mock|(?:#|//)\s*todo:?\s*implement|raise NotImplementedError|throw new (?:Error|NotImplementedException)\(\s*[\"']not implemented|pass\s*#\s*(?:placeholder|implement|todo)|(?:#|//)\s*your code here|(?:#|//)\s*implementation (?:goes )?here",
        'desc': 'Skeleton stubs or references to fictional modules ("# TODO: implement", "your code here").',
        'confidence': 'Medium',
    },
    'Hardcoded Credentials': {
        'regex': r"(?:api_key|secret|password|bearer_token|auth_token)\s*=\s*['\"][a-zA-Z0-9_\-]{16,}['\"]",
        'desc': 'Hardcoded tokens/credentials inlined to make code "just run".',
        'confidence': 'Medium',
    },

    # ---- Low confidence: weak signals, only meaningful in aggregate ----
    'Step-Numbered Comments': {
        'regex': r"^[ \t]*(?:#|//)\s*step\s*\d+\b",
        'desc': 'Numbered "Step N" comment scaffolding.',
        'confidence': 'Low',
    },
    'Self-Describing Comments': {
        # Anchored to line start (so trailing comments after code don't match) and
        # (?<!/) blocks /// XML-doc; documentation that describes a member isn't an AI tell.
        'regex': r"^[ \t]*(?:\"\"\"|'''|#(?!!)|(?<!/)//(?![/!*]))\s*this (?:function|method|class|module|script|file|code|program) (?:will |is |does |takes |returns |handles |performs |creates |defines )",
        'desc': 'Non-doc comments that restate the obvious ("This function returns the sum...").',
        'confidence': 'Low',
    },
    'Hedging Language': {
        # Bare "should work" removed (Rust .expect("...should work") etc.); kept the
        # subject-led hedges that read like assistant chatter.
        'regex': r"\b(?:this should (?:work|now work|be fine|do it)|that should (?:work|do it)|you (?:may|might) want to|depending on your (?:needs|setup|use case|requirements)|adjust (?:this|the|as) (?:accordingly|needed)|make sure to (?:replace|update) (?:this|the|your|it)|in a real (?:world )?(?:app|application|scenario|project))\b",
        'desc': 'Tentative assistant hedging ("this should work", "you may want to", "adjust accordingly").',
        'confidence': 'Low',
    },
    'Generic Placeholder Names': {
        # Dropped bare bar/baz usage (too common) and foo(...) calls (matched .NET
        # "int Foo(T t)" / "value.Foo(0)" doc examples). Keep assignments and the
        # def/fn/class declaration forms, which are genuine placeholder-name tells.
        'regex': r"\b(?:foo|qux|quux)\b\s*(?::?=)|(?:def|fn|function|func|class|struct)\s+(?:foo|bar|baz)\b|\bfoobar\b|\bmy_(?:variable|var|list|dict|function|func|string|number|value|object|obj|data|array)\b|\bsample_(?:data|value|input)\b|\bdummy_\w+",
        'desc': 'Tutorial-grade identifiers (foo/bar/baz, my_variable, sample_data).',
        'confidence': 'Low',
    },
}

# Default file types to scan. Extend at runtime with --ext.
TARGET_EXTENSIONS = {'.py', '.js', '.ts', '.tsx', '.jsx', '.go', '.java', '.cs',
                     '.cpp', '.c', '.h', '.hpp', '.rb', '.php', '.rs', '.kt', '.swift',
                     '.shader', '.cginc', '.hlsl', '.glsl', '.sh', '.sql'}

IGNORED_PARTS = {'.git', 'node_modules', '__pycache__', 'venv', '.venv', 'env',
                 'dist', 'build', '.next', '.idea', '.vscode', 'target', 'out',
                 'vendor', 'coverage', 'bin', 'obj',
                 # Unity-generated / third-party caches (never hand-authored code):
                 'Library', 'PackageCache', 'Temp', 'Logs', '.vs'}

# How many findings to print per indicator per file before collapsing the rest.
MAX_SNIPPETS_PER_INDICATOR = 4


def _collapse(text, limit=100):
    """Flatten matched text to a single trimmed line for logging."""
    s = re.sub(r'\s+', ' ', text).strip()
    return s if len(s) <= limit else s[:limit - 3] + '...'


# --------------------------------------------------------------------------
# Tool attribution: name the specific AI tool that produced a file, by the
# explicit fingerprints harvested from the Vibe Coding Tools corpus. These are
# the exact footers / bot emails / attribution lines each tool stamps in.
# Order matters: specific tools are checked first; "Unspecified AI" is only a
# fallback when a generic AI marker is present but no specific tool matched.
# --------------------------------------------------------------------------
TOOL_SIGNATURES = {
    # NOTE: "powered by X" / "built with X" are deliberately excluded - they mean
    # the app USES that vendor's API, not that the tool AUTHORED the code.
    'Claude / Claude Code': re.compile(
        r"co-?authored-?by:?\s*claude|\U0001F916\s*generated with \[?claude code"
        r"|\bnoreply@anthropic\.com\b|claude[-\w.]*@anthropic\.com"
        r"|generated (?:by|with) claude(?: code)?|written by claude|claude\[bot\]@", re.I),
    'OpenAI Codex / GPT': re.compile(
        r"co-?authored-?by:?\s*(?:codex|chat\s?gpt|gpt-?\d)|\bnoreply@openai\.com\b"
        r"|generated (?:by|with) (?:codex|chat\s?gpt|gpt-?\d)|written by codex|codex\[bot\]@", re.I),
    'GitHub Copilot': re.compile(
        r"github copilot|copilot\[bot\]@|generated (?:by|with) (?:github )?copilot"
        r"|written by copilot", re.I),
    'Google Gemini': re.compile(
        r"gemini-cli\[bot\]@|co-?authored-?by:?\s*gemini"
        r"|generated (?:by|with) gemini(?: cli)?", re.I),
    'Cursor': re.compile(
        r"co-?authored-?by:?\s*cursor|generated (?:by|with) cursor"
        r"|made with cursor|@cursor\.(?:com|sh)", re.I),
    'Task Master': re.compile(
        r"\U0001F916\s*generated with \[?task\s?master"
        r"|generated by task\s?master|co-?authored-?by:?\s*task\s?master", re.I),
    'Other agent (Devin/Cline/aider/Windsurf/Roo)': re.compile(
        r"co-?authored-?by:?\s*(?:devin|cline|aider|windsurf|roo)"
        r"|generated (?:by|with) (?:devin|cline|aider|windsurf|roo code)|aider\.chat", re.I),
    'Unspecified AI': re.compile(
        r"\bai[- ]generated\b|generated (?:by|with) (?:an? )?(?:ai|llm)"
        r"|written by (?:an? )?ai", re.I),
}


def attribute_tools(content):
    """Return {tool_name: matched_snippet} for every tool whose fingerprint appears.

    Definitive, signature-based attribution. Empty when the file carries no tool
    footer (most generated code only carries the footer in its git commit, not
    the source) - in that case the file is AI-likely by style but unattributed."""
    hits = {}
    for tool, rx in TOOL_SIGNATURES.items():
        if tool == 'Unspecified AI':
            continue
        m = rx.search(content)
        if m:
            hits[tool] = _collapse(m.group(0))
    if not hits:
        m = TOOL_SIGNATURES['Unspecified AI'].search(content)
        if m:
            hits['Unspecified AI'] = _collapse(m.group(0))
    return hits


def analyze_file(file_path, min_weight=1):
    """Return (findings, attribution) for a single file.

    findings    = list of indicator hits.
    attribution = {tool_name: matched_snippet} from explicit signatures (may be {})."""
    results = []
    try:
        content = file_path.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        # Skip unreadable or corrupted files silently.
        return results, {}

    lines = content.splitlines()

    def add(line_num, matched):
        snippet = lines[line_num - 1].strip() if 0 < line_num <= len(lines) else 'End of file'
        if len(snippet) > 120:
            snippet = snippet[:117] + '...'
        results.append({
            'indicator': name,
            'confidence': confidence,
            'line': line_num,
            'description': info['desc'],
            'match': _collapse(matched),
            'snippet': snippet,
        })

    for name, info in INDICATORS.items():
        confidence = info['confidence']
        if CONFIDENCE_WEIGHT[confidence] < min_weight:
            continue

        # Code-aware indicators provide a callable over the line list.
        if 'func' in info:
            try:
                for idx, matched in info['func'](lines):
                    add(idx + 1, matched)
            except Exception:
                pass
            continue

        # Regex indicators run over the whole file content.
        try:
            matches = re.finditer(info['regex'], content, re.MULTILINE | re.IGNORECASE)
        except re.error:
            continue
        for match in matches:
            line_num = content.count('\n', 0, match.start()) + 1
            add(line_num, match.group(0))
    return results, attribute_tools(content)


def file_verdict(findings):
    """Roughly classify how strongly a file looks AI-generated."""
    distinct = {f['indicator'] for f in findings}
    high = sum(1 for n in distinct if INDICATORS[n]['confidence'] == 'High')
    score = sum(CONFIDENCE_WEIGHT[f['confidence']] for f in findings)
    if high >= 2 or score >= 8:
        return 'STRONG', score
    if high >= 1 or score >= 4:
        return 'MODERATE', score
    return 'WEAK', score


def iter_target_files(path, extensions):
    """Recursively yield scannable files under a directory.

    Uses os.walk and prunes IGNORED_PARTS directories in place, so we never
    descend into them (huge speedup on Unity projects with a Library/ tree).
    The chosen root itself is never pruned, so pointing the scanner directly at
    e.g. Library/PackageCache still works - only ignored folders *nested* inside
    the scan target are skipped."""
    for dirpath, dirnames, filenames in os.walk(path):
        # Prune ignored subdirectories before descending into them.
        dirnames[:] = [d for d in dirnames if d not in IGNORED_PARTS]
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in extensions:
                yield Path(dirpath) / fn


def _display_path(p):
    """Path relative to the current directory when possible, else absolute."""
    p = p.resolve()
    try:
        return str(p.relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def gather_files(paths, extensions):
    """Expand a mix of files and directories into a deduped list of files to scan.

    Directories are walked recursively (respecting IGNORED_PARTS, extension filter).
    A file given explicitly is always scanned, even if its extension is not in the
    default set."""
    seen = set()
    files = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            print(f"[-] Warning: '{raw}' does not exist - skipping.", file=sys.stderr)
            continue
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(p)
        elif p.is_dir():
            for f in iter_target_files(p, extensions):
                rp = f.resolve()
                if rp not in seen:
                    seen.add(rp)
                    files.append(f)
    return files


def load_suppressions():
    """Read curated suppression substrings from logs/suppressions.txt (one per line)."""
    sup_file = SCRIPT_DIR / 'logs' / 'suppressions.txt'
    items = []
    if sup_file.exists():
        for line in sup_file.read_text(encoding='utf-8', errors='ignore').splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                items.append(line.lower())
    return items


def _suppressed(finding, suppressions):
    if not suppressions:
        return False
    hay = (finding['match'] + ' ' + finding['snippet']).lower()
    return any(s in hay for s in suppressions)


def _clean_path_arg(s):
    """Strip stray surrounding quotes/whitespace (e.g. a trailing \" from cmd's `\\"`)."""
    return s.strip().strip('"').strip("'").strip()


def run_scan(paths, extensions, min_weight=1, as_json=False, log_path=None,
             suppressions=None):
    suppressions = suppressions or []
    paths = [_clean_path_arg(p) for p in paths]
    files = gather_files(paths, extensions)

    file_reports = []          # list of (display, findings, verdict, score, attribution)
    indicator_counts = Counter()
    indicator_files = defaultdict(set)
    attribution_files = defaultdict(set)   # tool -> {display}
    attribution_example = {}               # tool -> example snippet
    total_files_scanned = 0
    total_findings = 0
    suppressed_count = 0

    for file_item in files:
        total_files_scanned += 1
        findings, attribution = analyze_file(file_item, min_weight=min_weight)
        if suppressions:
            kept = [f for f in findings if not _suppressed(f, suppressions)]
            suppressed_count += len(findings) - len(kept)
            findings = kept
        if not findings:
            continue
        disp = _display_path(file_item)
        verdict, score = file_verdict(findings)
        file_reports.append((disp, findings, verdict, score, attribution))
        total_findings += len(findings)
        for f in findings:
            indicator_counts[f['indicator']] += 1
            indicator_files[f['indicator']].add(disp)
        for tool, example in attribution.items():
            attribution_files[tool].add(disp)
            attribution_example.setdefault(tool, example)

    # Highest-signal files first.
    file_reports.sort(key=lambda r: r[3], reverse=True)

    target_label = ' , '.join(_display_path(Path(p)) for p in paths) or '(none)'
    attribution = (attribution_files, attribution_example)

    if as_json:
        _print_json(target_label, file_reports, indicator_counts, indicator_files,
                    total_files_scanned, total_findings, attribution)
    else:
        _print_human(target_label, file_reports, indicator_counts, indicator_files,
                     total_files_scanned, total_findings, attribution)
        if suppressed_count:
            print(f"    - Suppressed (logs/suppressions.txt) ... {suppressed_count}")

    if log_path is not None:
        write_log(log_path, target_label, file_reports, indicator_counts, indicator_files,
                  total_files_scanned, total_findings, attribution)
        print(f"[*] Detailed log written to: {log_path.resolve()}", file=sys.stderr)

    return total_files_scanned, total_findings


def _print_human(target_label, file_reports, indicator_counts, indicator_files,
                 total_files_scanned, total_findings, attribution=None):
    attribution_files, attribution_example = attribution or (defaultdict(set), {})
    print("=" * 72)
    print(f"[+] Starting Scan on Target: {target_label}")
    print("=" * 72)

    for rel, findings, verdict, score, attrib in file_reports:
        tag = f" <- {', '.join(attrib)}" if attrib else ""
        print(f"\n[!] {verdict:<8} (signal {score:>2})  {rel}{tag}")
        # Group by indicator so output stays readable.
        by_indicator = defaultdict(list)
        for f in findings:
            by_indicator[f['indicator']].append(f)
        for name, items in by_indicator.items():
            conf = INDICATORS[name]['confidence']
            print(f"    [{conf:<6}] {name}  ({len(items)} hit{'s' if len(items) != 1 else ''})")
            print(f"             Reason: {items[0]['description']}")
            for f in items[:MAX_SNIPPETS_PER_INDICATOR]:
                print(f"             - L{f['line']}: \"{f['snippet']}\"")
            extra = len(items) - MAX_SNIPPETS_PER_INDICATOR
            if extra > 0:
                print(f"             - (+{extra} more)")

    print("\n" + "=" * 72)
    print("[#] Indicator Breakdown (most frequent first)")
    print("=" * 72)
    if indicator_counts:
        for name, count in indicator_counts.most_common():
            conf = INDICATORS[name]['confidence']
            nfiles = len(indicator_files[name])
            print(f"    {count:>5} hits / {nfiles:>3} file(s)  [{conf:<6}] {name}")
    else:
        print("    No indicators detected.")

    print("\n" + "=" * 72)
    print("[@] Tool Attribution (by explicit signature)")
    print("=" * 72)
    if attribution_files:
        for tool, fileset in sorted(attribution_files.items(), key=lambda kv: -len(kv[1])):
            ex = attribution_example.get(tool, "")
            print(f"    {len(fileset):>4} file(s)  {tool}")
            print(f"               e.g. \"{ex}\"")
    else:
        print("    No explicit tool signatures found.")
        print("    (Files flagged above are AI-likely by style, but carry no tool footer")
        print("     to name the author - signatures usually live in git commits, not source.)")

    strong = sum(1 for r in file_reports if r[2] == 'STRONG')
    moderate = sum(1 for r in file_reports if r[2] == 'MODERATE')
    weak = sum(1 for r in file_reports if r[2] == 'WEAK')

    print("\n" + "=" * 72)
    print("[v] Scan Complete.")
    print(f"    - Files Analyzed ............ {total_files_scanned}")
    print(f"    - Files With Indicators ..... {len(file_reports)}")
    print(f"    - Total Indicator Hits ...... {total_findings}")
    print(f"    - Attributed To Tool ........ {len(set().union(*attribution_files.values())) if attribution_files else 0}")
    print(f"    - Flagged: STRONG {strong} | MODERATE {moderate} | WEAK {weak}")
    print("=" * 72)


def build_payload(target_label, file_reports, indicator_counts, indicator_files,
                  total_files_scanned, total_findings, attribution=None):
    """Assemble the structured result used for JSON output and the JSON log."""
    attribution_files, attribution_example = attribution or (defaultdict(set), {})
    return {
        'target': target_label,
        'generated': datetime.now().isoformat(timespec='seconds'),
        'files_analyzed': total_files_scanned,
        'files_with_indicators': len(file_reports),
        'total_findings': total_findings,
        'indicator_summary': {
            name: {'hits': count, 'files': len(indicator_files[name]),
                   'confidence': INDICATORS[name]['confidence']}
            for name, count in indicator_counts.most_common()
        },
        'tool_attribution': {
            tool: {'files': len(fs), 'example': attribution_example.get(tool, '')}
            for tool, fs in sorted(attribution_files.items(), key=lambda kv: -len(kv[1]))
        },
        'files': [
            {'file': rel, 'verdict': verdict, 'signal': score,
             'attributed_tools': list(attrib), 'findings': findings}
            for rel, findings, verdict, score, attrib in file_reports
        ],
    }


def _print_json(target_label, file_reports, indicator_counts, indicator_files,
                total_files_scanned, total_findings, attribution=None):
    payload = build_payload(target_label, file_reports, indicator_counts, indicator_files,
                            total_files_scanned, total_findings, attribution)
    print(json.dumps(payload, indent=2))


def write_log(log_path, target_label, file_reports, indicator_counts, indicator_files,
              total_files_scanned, total_findings, attribution=None):
    """Write a detailed findings log. Format is inferred from the file suffix:
    .json -> structured JSON, .csv -> one row per finding, otherwise text."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = log_path.suffix.lower()
    if suffix == '.json':
        _write_log_json(log_path, target_label, file_reports, indicator_counts,
                        indicator_files, total_files_scanned, total_findings, attribution)
    elif suffix == '.csv':
        _write_log_csv(log_path, file_reports)
    else:
        _write_log_text(log_path, target_label, file_reports, indicator_counts,
                        indicator_files, total_files_scanned, total_findings, attribution)


def _write_log_json(log_path, target_label, file_reports, indicator_counts,
                    indicator_files, total_files_scanned, total_findings, attribution=None):
    payload = build_payload(target_label, file_reports, indicator_counts, indicator_files,
                            total_files_scanned, total_findings, attribution)
    log_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def _write_log_csv(log_path, file_reports):
    with open(log_path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['file', 'line', 'confidence', 'indicator', 'reason',
                         'match', 'snippet', 'file_verdict', 'file_signal', 'attributed_tools'])
        for rel, findings, verdict, score, attrib in file_reports:
            tools = '; '.join(attrib)
            for f in sorted(findings, key=lambda x: x['line']):
                writer.writerow([rel, f['line'], f['confidence'], f['indicator'],
                                 f['description'], f['match'], f['snippet'],
                                 verdict, score, tools])


def _write_log_text(log_path, target_label, file_reports, indicator_counts,
                    indicator_files, total_files_scanned, total_findings, attribution=None):
    attribution_files, attribution_example = attribution or (defaultdict(set), {})
    out = []
    out.append("=" * 72)
    out.append("AI CODE USAGE SCAN LOG")
    out.append("=" * 72)
    out.append(f"Generated      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    out.append(f"Target         : {target_label}")
    out.append(f"Files analyzed : {total_files_scanned}")
    out.append(f"Files flagged  : {len(file_reports)}")
    out.append(f"Total hits     : {total_findings}")
    out.append("")
    out.append("Detection methods (legend):")
    for name, info in INDICATORS.items():
        out.append(f"  [{info['confidence']:<6}] {name} :: {info['desc']}")

    out.append("")
    out.append("=" * 72)
    out.append("FINDINGS  (one entry per detection)")
    out.append("=" * 72)
    if not file_reports:
        out.append("\nNo indicators detected.")
    for rel, findings, verdict, score, attrib in file_reports:
        out.append("")
        out.append(f"FILE   : {rel}")
        out.append(f"VERDICT: {verdict} (signal {score})")
        if attrib:
            out.append(f"TOOL   : {', '.join(attrib)}")
        out.append("-" * 72)
        for f in sorted(findings, key=lambda x: x['line']):
            out.append(f"  Line {f['line']:<6} | {f['confidence']:<6} | method: {f['indicator']}")
            out.append(f"    Reason : {f['description']}")
            out.append(f"    Match  : {f['match']}")
            out.append(f"    Context: {f['snippet']}")

    out.append("")
    out.append("=" * 72)
    out.append("INDICATOR BREAKDOWN (most frequent first)")
    out.append("=" * 72)
    if indicator_counts:
        for name, count in indicator_counts.most_common():
            conf = INDICATORS[name]['confidence']
            out.append(f"  {count:>5} hits / {len(indicator_files[name]):>3} file(s)  "
                       f"[{conf:<6}] {name}")
    else:
        out.append("  No indicators detected.")

    out.append("")
    out.append("=" * 72)
    out.append("TOOL ATTRIBUTION (by explicit signature)")
    out.append("=" * 72)
    if attribution_files:
        for tool, fs in sorted(attribution_files.items(), key=lambda kv: -len(kv[1])):
            out.append(f"  {len(fs):>4} file(s)  {tool}  ::  e.g. {attribution_example.get(tool, '')}")
    else:
        out.append("  No explicit tool signatures found (AI-likely by style, author unattributed).")
    out.append("")

    log_path.write_text("\n".join(out), encoding='utf-8')


# --------------------------------------------------------------------------
# Learning: re-read the logs/ folder (recursively) for new scan data and roll
# it up into logs/training_report.txt. This surfaces which indicators fire most
# (i.e. likely false positives) and proposes suppression candidates, so the
# heuristics can keep improving from real runs over time.
# --------------------------------------------------------------------------
_LOG_FINDING_RE = re.compile(r'^\s*Line\s+(\d+)\s*\|\s*(\w+)\s*\|\s*method:\s*(.+?)\s*$')


def parse_log_file(path):
    """Yield finding dicts from a .log (text) or .json scan log."""
    findings = []
    try:
        if path.suffix.lower() == '.json':
            data = json.loads(path.read_text(encoding='utf-8', errors='ignore'))
            target = data.get('target', '')
            for fr in data.get('files', []):
                for x in fr.get('findings', []):
                    findings.append({'target': target, 'file': fr.get('file', ''),
                                     'indicator': x.get('indicator', ''),
                                     'match': x.get('match', ''),
                                     'context': x.get('snippet', '')})
        else:
            target = ''
            cur_file = ''
            cur = None
            for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
                if line.startswith('Target'):
                    target = line.split(':', 1)[1].strip()
                elif line.startswith('FILE'):
                    cur_file = line.split(':', 1)[1].strip()
                    cur = None
                else:
                    m = _LOG_FINDING_RE.match(line)
                    if m:
                        cur = {'target': target, 'file': cur_file,
                               'indicator': m.group(3), 'match': '', 'context': ''}
                        findings.append(cur)
                    elif cur is not None:
                        s = line.strip()
                        if s.startswith('Match'):
                            cur['match'] = s.split(':', 1)[1].strip()
                        elif s.startswith('Context'):
                            cur['context'] = s.split(':', 1)[1].strip()
    except Exception:
        pass
    return findings


def learn_from_logs(verbose=True):
    """Re-scan logs/ for new data and (re)write the aggregated training report."""
    logs_dir = SCRIPT_DIR / 'logs'
    if not logs_dir.exists():
        if verbose:
            print("[learn] No logs/ folder yet - nothing to learn from.", file=sys.stderr)
        return

    state_file = logs_dir / '.training_state.json'
    report_file = logs_dir / 'training_report.txt'
    suggest_file = logs_dir / 'suppressions.suggested.txt'
    skip_names = {state_file.name, 'suppressions.txt'}

    try:
        prev_state = json.loads(state_file.read_text(encoding='utf-8'))
    except Exception:
        prev_state = {}

    log_files = [p for p in sorted(logs_dir.rglob('*'))
                 if p.is_file() and p.suffix.lower() in {'.log', '.json'}
                 and p.name not in skip_names]

    new_state, new_or_changed = {}, []
    for p in log_files:
        st = p.stat()
        key = str(p.relative_to(logs_dir))
        sig = [int(st.st_mtime), st.st_size]
        new_state[key] = sig
        if prev_state.get(key) != sig:
            new_or_changed.append(key)

    ind_hits = Counter()
    ind_files = defaultdict(set)
    ind_ctx = defaultdict(Counter)
    targets = set()
    for p in log_files:
        for fd in parse_log_file(p):
            ind = fd['indicator']
            if not ind:
                continue
            ind_hits[ind] += 1
            ind_files[ind].add((fd['target'], fd['file']))
            ctx = fd.get('context') or fd.get('match') or ''
            if ctx:
                ind_ctx[ind][ctx[:90]] += 1
            if fd['target']:
                targets.add(fd['target'])

    out = []
    out.append("=" * 72)
    out.append("AI CODE ANALYZER - TRAINING REPORT (aggregated from logs/)")
    out.append("=" * 72)
    out.append(f"Updated         : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    out.append(f"Logs processed  : {len(log_files)}  (new/changed this run: {len(new_or_changed)})")
    out.append(f"Distinct targets: {len(targets)}")
    out.append("")
    out.append("INDICATOR FREQUENCY  (raw hits across all logs; high = likely noisy):")
    for ind, n in ind_hits.most_common():
        conf = INDICATORS.get(ind, {}).get('confidence', '?')
        out.append(f"  {n:>6} hits / {len(ind_files[ind]):>4} file(s)  [{conf:<6}] {ind}")
    if not ind_hits:
        out.append("  (no findings recorded in any log)")
    out.append("")
    out.append("TOP REPEATED CONTEXTS PER INDICATOR  (false-positive candidates):")
    for ind, _ in ind_hits.most_common():
        top = ind_ctx[ind].most_common(6)
        if not top:
            continue
        out.append(f"  [{ind}]")
        for ctx, c in top:
            out.append(f"      {c:>4}x  {ctx}")
    out.append("")
    report_file.write_text("\n".join(out), encoding='utf-8')

    # Propose suppression substrings from frequently repeated non-High contexts.
    suggestions = []
    for ind, ctxs in ind_ctx.items():
        if INDICATORS.get(ind, {}).get('confidence') == 'High':
            continue
        for ctx, c in ctxs.items():
            if c >= 4 and len(ctx) >= 8:
                suggestions.append((c, ctx))
    suggestions.sort(reverse=True)
    sug = ["# Suggested suppression substrings (review, then copy the ones you want",
           "# into logs/suppressions.txt). A finding is dropped when its match or",
           "# context contains one of those substrings.", ""]
    sug += [f"# {c:>4}x : {ctx}" for c, ctx in suggestions[:60]]
    suggest_file.write_text("\n".join(sug), encoding='utf-8')

    state_file.write_text(json.dumps(new_state), encoding='utf-8')

    if verbose:
        print(f"[learn] Re-read logs/: {len(log_files)} logs "
              f"({len(new_or_changed)} new/changed). Report: {report_file.resolve()}",
              file=sys.stderr)
        if ind_hits:
            top3 = ", ".join(f"{i} ({n})" for i, n in ind_hits.most_common(3))
            print(f"[learn] Noisiest indicators so far: {top3}", file=sys.stderr)


def trigger_training(verbose=True):
    """Run the external trainer (train.py) if present, else fall back to built-in learn.

    This is what 're-train' means for the scanner: after a scan it hands off to
    train.py, which aggregates logs/ and rebuilds the training report (including
    AI-vs-human discrimination from labelled logs)."""
    trainer = SCRIPT_DIR / 'train.py'
    if trainer.exists():
        try:
            cmd = [sys.executable, str(trainer)] + ([] if verbose else ['--quiet'])
            subprocess.run(cmd, check=False)
            return
        except Exception as exc:
            print(f"[train] external trainer failed ({exc}); using built-in.", file=sys.stderr)
    learn_from_logs(verbose=verbose)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Scan files and folders (recursively) for indicators of AI-generated code.")
    parser.add_argument('paths', nargs='*',
                        help="One or more files and/or directories to scan. Directories "
                             "are walked recursively.")
    parser.add_argument('--ext', action='append', default=[], metavar='.ext',
                        help="Add an extra file extension to scan (repeatable), e.g. --ext .vue")
    parser.add_argument('--min-confidence', choices=['low', 'medium', 'high'],
                        default='low',
                        help="Only report indicators at or above this confidence (default: low)")
    parser.add_argument('--list-indicators', action='store_true',
                        help="Print the indicator catalog and exit")
    parser.add_argument('--json', action='store_true', dest='as_json',
                        help="Emit machine-readable JSON to stdout instead of a report")
    parser.add_argument('--log', metavar='PATH', default=None,
                        help="Write a detailed findings log to PATH. Format is inferred "
                             "from the extension: .json, .csv, or text (default). "
                             "If omitted, a timestamped .log file is written to the "
                             "script's logs/ folder; use --no-log to disable.")
    parser.add_argument('--no-log', action='store_true',
                        help="Do not write any log file")
    parser.add_argument('--learn', action='store_true',
                        help="Re-train: hand off to train.py to aggregate logs/ and refresh "
                             "logs/training_report.txt. With no paths, only this runs. "
                             "It also runs automatically after each scan unless --no-learn.")
    parser.add_argument('--no-learn', action='store_true',
                        help="Skip re-reading logs/ after scanning")
    args = parser.parse_args()

    if args.list_indicators:
        print(f"{'CONFIDENCE':<10} INDICATOR")
        print("-" * 72)
        for name, info in sorted(INDICATORS.items(),
                                 key=lambda kv: -CONFIDENCE_WEIGHT[kv[1]['confidence']]):
            print(f"{info['confidence']:<10} {name}")
            print(f"{'':<10} {info['desc']}")
        sys.exit(0)

    # Learn-only mode: no scan targets, just (re)train from the logs folder.
    if not args.paths:
        if args.learn:
            trigger_training(verbose=True)
            sys.exit(0)
        parser.error("provide one or more files/folders to scan "
                     "(or use --learn / --list-indicators)")

    extensions = set(TARGET_EXTENSIONS)
    for e in args.ext:
        extensions.add(e if e.startswith('.') else '.' + e)

    min_weight = CONFIDENCE_WEIGHT[args.min_confidence.capitalize()]

    if args.no_log:
        log_path = None
    elif args.log:
        log_path = Path(args.log)
    else:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_path = SCRIPT_DIR / 'logs' / f"ai_scan_{stamp}.log"

    suppressions = load_suppressions()

    run_scan(args.paths, extensions, min_weight=min_weight, as_json=args.as_json,
             log_path=log_path, suppressions=suppressions)

    # Hand off to the trainer to re-train from logs/ (now including the log we just wrote).
    # Quiet by default after a scan (one stderr line); use `--learn` for the full report.
    if not args.no_learn:
        trigger_training(verbose=False)
