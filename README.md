# AiCodeDetector
Its a toolset designed to train, create and detect Ai usage in code bases

# AI Involvement Detector

A signature-first detector for AI-generated / AI-assisted code. It answers one
question about a file, folder, or repo: **is there AI involvement, and can it be
proven?**

It is deliberately honest about the difference between *proof* and *probability*:

- An explicit AI-tool **signature** (a commit footer like `Generated with Claude
  Code`, or a tool author email) is **proof** — it names the tool.
- Everything else (writing style, comment patterns, error-handling shape) is
  **supporting evidence** with a stated probability. It is never treated as proof.

---

## What's in this folder

| File | Purpose |
|------|---------|
| `detect.py` | The detector CLI (this is the whole product). |
| `ai_model.pt` | The trained PyTorch classifier it consumes. Produced by `../train_model.py`. |
| `README.md` | This file. |

`detect.py` reuses the indicator scanner `Ai-Code-Analyzer.py` from the parent
folder, so keep this folder inside the project. It looks for the analyzer next to
itself first, then one directory up.

---

## Requirements

- **Python 3.9+**
- **PyTorch** (`pip install torch`) — *optional*. Without it the detector still
  runs on signatures + style indicators; you just lose the model's `P(AI)` score.
- **git** on PATH — only needed for `--git` history attribution.

---

## Quick start

```bash
# Scan a folder (style + model + in-source signatures)
python detect.py "F:\Projects\Code Stuff\Training Data\TCKR"

# The real proof: also read git commit history for tool signatures
python detect.py "F:\path\to\repo" --git

# A single file
python detect.py path\to\file.py

# Machine-readable output
python detect.py path\to\repo --json
```

Run it from anywhere; paths can be relative or absolute.

---

## Command usage

```
python detect.py <file-or-folder> [more paths ...] [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `paths` | (required) | One or more files/folders to scan. |
| `--git` | off | Also scan each repo's commit history for tool signatures. This is where AI tools usually sign their work, so it is the strongest proof. |
| `--git-max N` | `4000` | Max commits to scan per repo. |
| `--json` | off | Emit a JSON report instead of the human-readable one. |
| `--model PATH` | `ai_model.pt` (this folder) | Use a different trained model. |

---

## Verdict tiers

Per file:

| Tier | Meaning |
|------|---------|
| **CONFIRMED** | An explicit AI-tool signature is present. Proof; the tool is named. |
| **SUSPECTED** | No signature, but strong style indicators and/or high model `P(AI)` (>= 60%). |
| **POSSIBLE** | A few weak style indicators. |
| **CLEAN** | No indicators fired. **This does NOT prove a human wrote it** — most AI code leaves no tell. |

The final summary only declares **AI INVOLVEMENT IS CONFIRMED** when a real
signature is found in source or git history. SUSPECTED/POSSIBLE counts are
reported as statistical indications, not proof.

---

## Example output

```
==========================================================================
[*] AI INVOLVEMENT DETECTION
    model: loaded ai_model.pt
==========================================================================

[CONFIRMED] src/app.py
            PROOF: Claude Code  ::  "Generated with Claude Code"

[SUSPECTED] src/util.py   model P(AI)=82%
            7 style tell(s): Emoji Usage, Over-Commentary, Narrating Comments ...

==========================================================================
[v] VERDICT
==========================================================================
    Files scanned ............... 132
    CONFIRMED (tool signature) .. 1
    SUSPECTED (style, P(AI) hi) . 9
    POSSIBLE  (weak style) ...... 23
    CLEAN     (no indicators) ... 99

    >> AI INVOLVEMENT IS CONFIRMED  (irrefutable - the tool signed its own work):
      - Claude Code: 1 source file(s)
```

---

## Where the model comes from

This is a **binary `ai` vs `human` classifier**. The professional Vibe Coding
Tools (claude-code, gemini-cli, codex, ...) plus genuine human OSS form the
`human` baseline; vibe-coded projects are `ai`. It learns the weighting of the
style indicators that best separates the two.

To (re)train and refresh `ai_model.pt`, use the lab scripts in the parent folder:

```bash
# from the parent (Python Scripts) directory
python Ai-Code-Analyzer.py <path>                 # scan -> writes logs/
python train_model.py --flagged-only --select-by macro_f1   # train -> detector/ai_model.pt
python train_model.py --flagged-only --resume --forever --select-by macro_f1   # keep improving until Ctrl+C
```

`train_model.py` writes the best-on-validation model straight into this folder, so
`detect.py` always picks up the latest. Labels live in `../logs/labels.json`.

---

## Honest limitations

- **CLEAN is not exoneration.** Clean, well-written AI code often trips no style
  indicator. Absence of a tell is not evidence of a human author.
- **Style is probabilistic.** Professional human code and AI code share many
  surface features; the model gives a probability, not a verdict.
- **Signatures are the only proof.** Use `--git` whenever you can — a tool's own
  commit footer is the one thing that can't be argued with.
