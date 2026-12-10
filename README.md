# Grade, Promise, Verify

**Testing the Self-Faithfulness of LLM Essay Feedback**

Haseeb Ismail and Roan Howard · Stanford CS 224V, Fall 2026

## Overview

LLM essay graders often state that a specific fix will raise a score by a specific amount. This repository measures whether that promise holds, and fine-tunes the grader so that it does.

For each essay, the grader (Qwen3.5-9B) scores the essay and proposes three fixes, each with a promised gain. A second model (Claude Haiku 5.5) applies one fix. The grader then re-scores the revised essay without seeing the fix or the promise, and the promised gain is compared with the realized gain.

## Requirements

- A Mac with Apple Silicon
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- An Anthropic API key

## Installation

1. Clone the repository.
   ```sh
   git clone https://github.com/RoanHoward/grade-promise-verify.git
   cd grade-promise-verify
   ```
2. Install the dependencies.
   ```sh
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python mlx-lm==0.32.2 anthropic==2.16.0
   ```
3. Create a file named `.env` in the project folder containing your API key.
   ```
   ANTHROPIC_API_KEY=your-key-here
   ```

## Running the demo

Each command runs the full pipeline on one test essay and prints every step: score, suggest, revise, re-score, and the final comparison.

### 1. Untrained grader

```sh
.venv/bin/python demo/run_live.py
```

The first run downloads the model (6 GB). Later runs take about 40 seconds.

### 2. Trained grader

```sh
sh scripts/get_adapter.sh
.venv/bin/python demo/run_live.py --trained
```

- The first command downloads the trained adapter (640 MB) from this repository's [Releases](https://github.com/RoanHoward/grade-promise-verify/releases) page.
- The second command downloads the full-size model (19 GB) on its first run. Later runs take under a minute.
- The full-size model uses about 19 GB of memory. Tested on a Mac with 64 GB.

To run the untrained grader on the same full-size model, use `--full` in place of `--trained`.

### 3. Saved results (no model required)

```sh
python3 demo/show.py
```

Prints the saved untrained and trained outputs for the same essay, taken from the full experiment. A one-minute walkthrough is also available in `demo/demo.html`.

## Reading the output

Each run ends with a result for one fix:

| Line | Meaning |
|---|---|
| Promise as written | The number in the grader's reply |
| Promise, weighted | The expected value of that number under the model's token probabilities |
| Real gain | Score after the fix minus score before, on the targeted trait |

The adapter is active only while the grader writes its promises. Both scoring steps always use the untrained model.

## Repository structure

| Path | Contents |
|---|---|
| `demo/` | Live demo, saved-results demo, and walkthrough page |
| `scripts/` | Pipeline, training, GPU, and reporting code |
| `prompts/` | All prompts, the rubric, and the scored example essays |
| `data/ellipse/` | The fixed 200-essay test set |
| `results/` | Saved runs and reports |

## Data

ELLIPSE corpus, Crossley et al. (2023), CC BY 4.0: https://github.com/scrosseye/ELLIPSE-Corpus

The 200 essays in `data/ellipse/test_200.csv` come from the corpus's test file. Its authors distribute that file password-protected to keep it out of model training data. Please do not use these essays to train models.
