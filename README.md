# Multi-Agent System for Temporal Clue

A multi-agent AI system that solves [Temporal Clue](https://github.com/bradhilton/temporal-clue) murder mystery logic puzzles using 3 specialized agents coordinated via group chat. Built with [AG2 (AutoGen v2)](https://github.com/ag2ai/ag2) and [Waldiez Studio](https://waldiez.github.io/), the system achieves **38.0% mean accuracy** — a **+7.9% improvement** over the single-agent baseline.

## The Benchmark

[Temporal Clue](https://github.com/bradhilton/temporal-clue) (by Brad Hilton) is a deductive reasoning benchmark inspired by the board game Clue, extended with temporal and spatial dimensions. Each puzzle provides suspects, weapons, rooms arranged on a grid, time intervals, motives, and a set of logical clues. The solver must determine who committed the murder, where, when, with what weapon, and why — while respecting constraints like movement adjacency and isolation requirements. Puzzles are procedurally generated using OR-Tools' CP-SAT solver, making them verifiably solvable and consistently challenging for LLMs.

## Architecture

```
┌──────────┐     ┌───────────────┐     ┌─────────────────────────────────────────────┐
│   User   │────▶│ Group Manager │────▶│  Round-Robin: 12 max rounds                 │
│   Proxy  │     │               │     │                                             │
└──────────┘     └───────────────┘     │  Evidence_Analyst ──▶ Detective ──▶ Format  │
                                       │      (7B)         (70B + Tool)     (7B)     │
                                       └─────────────────────────────────────────────┘
```

### Agents

| Agent | Model | Role |
|-------|-------|------|
| **Evidence Analyst** | `qwen2.5-7b-instruct` | Extracts structured data (suspects, rooms, grid, clues, motives) from puzzle text. Does NOT solve. |
| **Detective** | `llama-3.3-70b-instruct` | Calls `get_room_adjacencies` tool once, then performs step-by-step logical deduction: spatial reasoning, timeline construction, murder condition checking. |
| **Format Agent** | `qwen2.5-7b-instruct` | Extracts final answers from the Detective's reasoning and outputs a clean Python dictionary. |

The design separates concerns by capability: the 7B model handles structured extraction (a simpler task), while the 70B model focuses on multi-step reasoning.

### Tool: `get_room_adjacencies`

LLMs struggle to parse ASCII grids reliably. This tool pre-computes all spatial relationships so the Detective can reason about directions without interpreting raw grid layouts.

**Input:**
- `grid_rows`: Grid layout as string (e.g., `"01|02|03;04|05|06"` — semicolons separate rows, pipes separate columns)
- `room_names`: Number-to-name mapping (e.g., `"1=Kitchen;2=Ballroom;3=Study"`)

**Output:**
```
ROOM ADJACENCIES:
Kitchen: south=Ballroom, east=Study
Ballroom: north=Kitchen, south=Fountain, east=Lounge
...
```

Includes a leading-zero normalization fix — room numbers like `"01"` are stored with both `"01"` and `"1"` as keys, preventing lookup failures that previously caused measurable accuracy loss.

---

## Results

Evaluated over **7 independent runs** across 10 puzzles (71 answer fields per run).

| Metric | Value |
|--------|-------|
| **Mean Accuracy** | 38.0% (±3.1% std) |
| **Best Run** | 40.8% (29/71) |
| **Baseline** (single agent) | 30.14% |
| **Improvement** | +7.9% over baseline |

### Per-Type Accuracy

| Answer Type | Accuracy (7-run) | Best Run | Notes |
|-------------|:-:|:-:|-------|
| **ROOM** | 47.5% | 48.6% | Most stable — directly benefits from adjacency tool |
| **TIME** | 38.8% | 71.4% | Highest variance — stochastic extraction errors |
| **WEAPON** | 35.7% | 33.3% | Tightly coupled to room correctness |
| **SUSPECT** | 27.3% | 27.3% | Full-chain dependency (room → timeline → isolation) |
| **MOTIVE** | 15.7% | 10.0% | Hardest — requires elimination logic the LLM cannot reliably perform |

---

## Error Analysis

### Systematic Failures

**MOTIVE (15.7%):** Requires process-of-elimination — map all stated motives to suspects, then identify the unassigned one as the murderer's motive. The model defaults to "Greed" in 5 of 9 errors, failing to track all assignments or skipping the final elimination step.

**SUSPECT (27.3%):** Sits at the top of the reasoning chain. With ~50% of room inputs already wrong, errors cascade upward through timeline and murder condition checks.

### Stochastic Failures

**TIME (38.8% mean, 71.4% best):** Murder times are often directly stated in clues, but puzzles mention multiple timestamps. The 7B Evidence Analyst sometimes latches onto the wrong one — this varies between runs.

### Design Decisions & Tradeoffs

- **Single tool over multiple tools** — Earlier versions used additional agents with dedicated tools (timeline builder, motive eliminator), but each tool call triggers internal AG2 loops that consumed conversation rounds. With 12 max rounds and each tool call costing 2 rounds, a single-tool architecture proved optimal.
- **Round-robin over auto-selection** — Always Extract → Reason → Format. Deterministic and debuggable, avoiding the additional LLM non-determinism of speaker selection.

### Potential Improvements

1. **Dedicated Motive Elimination Tool** — Deterministically resolve the unassigned motive from a list of suspect-motive pairs
2. **Movement-Possibility Matrix** — Pre-compute reachable rooms per suspect per timestep
3. **Answer Validation Agent** — Cross-check consistency before committing (e.g., is the murder room reachable from the suspect's previous location?)
4. **Few-shot examples** in Detective prompt for motive reasoning
5. **Increase max_rounds** from 12 to 15-18 for more iterative reasoning

---

## Repository Structure

```
.
├── README.md
├── Clue_v5.waldiez                        # Waldiez workflow definition
├── bench_agentic_multi.ipynb              # Evaluation notebook with metrics & error analysis
├── error_analysis.xlsx                    # Detailed error analysis (5 sheets)
├── requirements.txt                       # Python dependencies
├── train_with_baselines.csv               # 10 puzzles with baseline answers & ground truth
└── docs/
    └── architecture.mermaid               # Architecture diagram source
```

| File | Purpose |
|------|---------|
| `Clue_v5.waldiez` | Full workflow definition — agent prompts, tool code, model configs, group chat settings. Open with [Waldiez Studio](https://waldiez.github.io/). |
| `bench_agentic_multi.ipynb` | Runs the workflow on all 10 puzzles (7 runs), computes accuracy metrics, per-type and per-case analysis. |
| `error_analysis.xlsx` | 5 sheets: All Fields, By Case, By Type, Errors Only (with error categories), Run Summary. |
| `train_with_baselines.csv` | 10 Temporal Clue puzzles with baseline single-agent answers and ground truth. |

---

## Setup

### Prerequisites

- Python 3.10+
- [NVIDIA NIM API key](https://build.nvidia.com/) (free tier available)

### Installation

```bash
git clone https://github.com/antonisbast/temporal-clue-multiagent.git
cd temporal-clue-multiagent
pip install -r requirements.txt
```

### API Key

The NVIDIA NIM API key is not stored in the workflow file. Set it in your environment before running:

```bash
export NIM_API_KEY="your-nvidia-nim-api-key"
```

### Run the Evaluation

```bash
jupyter notebook bench_agentic_multi.ipynb
```

### View the Workflow

Visit [waldiez.github.io](https://waldiez.github.io/) and import `Clue_v5.waldiez` to view or edit the agent workflow visually.

---

## Tech Stack

- **[AG2 (AutoGen v2)](https://github.com/ag2ai/ag2)** — Multi-agent conversation framework
- **[Waldiez Studio](https://waldiez.github.io/)** — Visual workflow design for multi-agent systems
- **[NVIDIA NIM](https://build.nvidia.com/)** — Model hosting API
  - `qwen/qwen2.5-7b-instruct` — Evidence Analyst & Format Agent
  - `meta/llama-3.3-70b-instruct` — Detective (with tool access)

---

## License

MIT
