# 🔍 Multi-Agent System for Temporal Clue

A multi-agent AI system built with [Waldiez Studio](https://waldiez.github.io/) and [AG2 (AutoGen v2)](https://github.com/ag2ai/ag2) to solve **Temporal Clue** murder mystery logic puzzles. The system uses 3 specialized agents in a group chat with round-robin coordination to achieve **38.0% mean accuracy** — a **+7.9% improvement** over the single-agent baseline.

> 📚 Developed as Assignment 2 for *Advanced Topics in Deep Learning (AIDL_B02)* at the MSc in Artificial Intelligence and Deep Learning program.

---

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
| **Detective** | `meta/llama-3.3-70b-instruct` | Calls `get_room_adjacencies` tool once, then performs step-by-step logical deduction: spatial reasoning, timeline construction, murder condition checking. |
| **Format Agent** | `qwen2.5-7b-instruct` | Extracts final answers (A., B., C., ...) from the Detective's reasoning and outputs a clean Python dictionary. |

### Tool: `get_room_adjacencies`

Each puzzle includes an ASCII grid showing the spatial layout of rooms. Clues reference directions (e.g., *"Mrs. White was just east of the Ballroom"*), so resolving them requires knowing each room's neighbors. LLMs struggle with parsing ASCII grids reliably, so this tool **pre-computes all spatial relationships**.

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

The tool includes a **leading-zero fix** — room numbers like `"01"` are stored with both `"01"` and `"1"` as keys, preventing lookup failures that previously caused several percentage points of accuracy loss.

---

## Results

Evaluated over **7 independent runs** across 10 puzzles (71 answer fields per run).

| Metric | Value |
|--------|-------|
| **Mean Accuracy** | 38.0% (±3.1% std) |
| **Best Run** | 40.8% (29/71) |
| **Baseline** (single agent) | 30.14% |
| **Improvement** | **+7.9%** over baseline |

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

### Systematic Failures (consistent across all runs)

**MOTIVE (15.7%):** Requires process-of-elimination — map all stated motives to suspects, then identify the unassigned one as the murderer's motive. The model defaults to "Greed" in 5 of 9 errors, failing to track all "motivated by" statements or skipping the final elimination step.

**SUSPECT (27.3%):** Sits at the top of the reasoning chain. Depends on correct room assignments, timeline, and murder conditions. With ~50% of room inputs already wrong, errors cascade upward. Monsieur Brunette was never identified across 3 cases — possible name-frequency bias.

### Stochastic Failures (high variance between runs)

**TIME (38.8% mean, 71.4% best):** Murder times are often directly stated in clues, but puzzles mention multiple timestamps. The 7B Evidence Analyst sometimes latches onto the wrong one — this varies randomly between runs.

### Key Design Lessons

- **Multi-tool scaling fails in AG2 group chat** — Earlier versions used additional agents with dedicated tools (timeline builder, motive eliminator), but each tool call triggers internal loops that consumed all conversation rounds, forcing a simpler single-tool architecture.
- **Tool calls cost 2 rounds each** — Call + response returns to the same agent. With 12 max rounds, every tool call is expensive. Single call at start was optimal.
- **7B extracts, 70B reasons** — Separation of concerns: extraction is a simpler task suited to the smaller model, freeing the 70B for complex deduction.
- **Round-robin is deterministic** — Always Extract → Reason → Format. Repeatable and debuggable, unlike auto-selection which adds LLM non-determinism.

### Proposed Improvements

1. **Dedicated Motive Elimination Tool** — Deterministically find the unassigned motive from a list of suspect-motive pairs
2. **Movement-Possibility Matrix** — Pre-compute which rooms each suspect can physically reach at each timestep
3. **Answer Validation Agent** — Cross-check consistency before committing (e.g., is the murder room reachable from the suspect's previous location?)
4. **Few-shot examples** in Detective prompt for motive reasoning
5. **Increase max_rounds** from 12 to 15-18 for more iterative reasoning

---

## Repository Structure

```
.
├── README.md                              # This file
├── Clue_v5.waldiez                        # Waldiez workflow definition (required deliverable)
├── bench_agentic_multi.ipynb              # Evaluation notebook with metrics & error analysis
├── error_analysis.xlsx                    # Detailed error analysis (5 sheets)
├── requirements.txt                       # Python dependencies
├── train_with_baselines.csv               # Dataset with baseline answers (10 puzzles)
└── docs/
    └── architecture.mermaid               # Architecture diagram source
```

### File Descriptions

| File | Purpose |
|------|---------|
| `Clue_v5.waldiez` | Full workflow definition — agent prompts, tool code, model configs, group chat settings. Open with [Waldiez Studio](https://waldiez.github.io/). |
| `bench_agentic_multi.ipynb` | Runs the workflow on all 10 puzzles (7 runs), computes accuracy metrics, includes per-type and per-case analysis. |
| `error_analysis.xlsx` | 5 sheets: All Fields, By Case, By Type, Errors Only (with error categories & analysis notes), Run Summary. |
| `train_with_baselines.csv` | 10 Temporal Clue puzzles with baseline single-agent answers and ground truth. |

---

## Setup & Reproduction

### Prerequisites

- Python 3.10+
- [NVIDIA NIM API key](https://build.nvidia.com/) (free tier available)
- [Waldiez](https://github.com/waldiez/waldiez) (`pip install waldiez`)

### API key handling (important)

For security, the NVIDIA NIM API key is **not** stored in [Clue_v5.waldiez](Clue_v5.waldiez). Set it in your environment before running the workflow or notebook:

```bash
export NIM_API_KEY="your-nvidia-nim-api-key"
```

Waldiez/AG2 will read `NIM_API_KEY` from the environment at runtime.

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/temporal-clue-multiagent.git
cd temporal-clue-multiagent
pip install -r requirements.txt
```

### Set your API key

```bash
export NIM_API_KEY="your-nvidia-nim-api-key"
```

### Run the evaluation

```bash
jupyter notebook bench_agentic_multi_Bastoulis.ipynb
```

### Open the workflow in Waldiez Studio

Visit [waldiez.github.io](https://waldiez.github.io/) and import `Clue_v5.waldiez` to view/edit the agent workflow visually.

---

## Tech Stack

- **[Waldiez Studio](https://waldiez.github.io/)** — Visual workflow design for multi-agent systems
- **[AG2 (AutoGen v2)](https://github.com/ag2ai/ag2)** — Multi-agent conversation framework
- **[NVIDIA NIM](https://build.nvidia.com/)** — Model hosting API
  - `qwen/qwen2.5-7b-instruct` — Evidence Analyst & Format Agent
  - `meta/llama-3.3-70b-instruct` — Detective (with tool access)
- **Python** — Evaluation, metrics, data analysis

---

## Acknowledgments

Assignment designed by **Panagiotis Kasnesis** for the *Advanced Topics in Deep Learning (AIDL_B02)* course.  
Temporal Clue puzzle dataset from [ounospanas/AIDL_B02](https://github.com/ounospanas/AIDL_B02).

---

## License

This project is part of an academic assignment. Code and analysis are provided for educational purposes.
