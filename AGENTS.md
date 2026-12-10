# Project guidance

## Purpose

This is a personal educational project exploring all parts of LLM training:
tokenization, architectures, pretraining, fine-tuning, post-training, RL, and
related topics. The goal is understanding and interview preparation.

## Implementation style

- Keep code clean, minimal, readable, and easy to navigate.
- Prefer small explicit implementations over frameworks and abstractions until
  there is a concrete need for them.
- Use clear names and explain non-obvious mathematical or algorithmic choices.
- Make changes in focused increments that the user can inspect and understand.
- Add dependencies only when needed for the current learning task.
- Do not implement future training components merely to fill out the scaffold.

## Human-facing and agent-facing writing

- State mechanisms plainly. Avoid artificial contrasts such as "X, not Y"
  when Y is an unprompted misconception. Use contrasts for actual corrections
  or comparisons relevant to the reader's question.
- Keep tutorial prerequisites and depth consistent. For current model tutorials,
  assume familiarity with linear layers, activations and backpropagation;
  explain unfamiliar mechanisms such as MoE routing, dispatch, combination and
  routing gradients in detail. Adjust this baseline when the user asks.
- Put notebook code examples in executable code cells rather than fenced
  Markdown pseudocode. Use short Markdown cells for context and inline comments
  beside the code to explain the computational flow.
- Build notebook explanations from bite-size logical steps, showing each new
  operation's result in its own cell with native Jupyter expression output.
  Keep outputs close to the operation they explain; avoid long cells followed
  by several shape prints. Use inline comments for the computational flow.
  Once the pieces are established, combine them into larger cells, functions
  and classes. Prints are useful for loops and progress reporting.
- READMEs and user instructions are for the human reader: keep them short,
  readable, and easy to act on. Lead with prerequisites, exact commands, and
  where outputs go. Make the full workflow and each individual stage obvious.
- Keep the root README as a quick start; put stage-specific commands and options
  in the corresponding module README and link them. Avoid duplicate walkthroughs,
  implementation inventories, generic caveats, and historical detail.
- Agent-facing guidance (`AGENTS.md`) and session records (`PROGRESS.md`) may be
  dense and detailed when needed for continuity. Do not copy that detail into
  human-facing instructions. Put essential implementation explanations near code.
- When changing behavior, update the relevant short instructions; prefer links
  over expanding the root README. Do not hardcode changing experiment settings
  into prose when the config is the source of truth.

## Organization and references

- Reusable Python code belongs in `src/llm_training/`, grouped by training stage.
- Freeform explorations belong in the top-level `notebooks/` directory.
- `docs/` documents knowledge and work actually done, not suggestions, plans,
  or exercises. Create or expand knowledge docs only on direct user request.
- Store explicitly deferred exploration topics in `docs/explorations/README.md`.
  Keep each entry short: question, current blocker/context, and next experiment
  or source. This backlog is the exception to the completed-work-only docs rule;
  update it when the user parks or resumes a topic.
- Do not create speculative notes just because a topic was discussed or researched.
- Put requested examples and exercises in notebooks, with supporting references
  in their Markdown cells until documentation is explicitly requested.
- Keep notebook prose minimal and focused on running and understanding the code.
  Avoid unsolicited caveats, generic interpretation advice, and unnecessary
  explanations about comparisons or experimental limitations unless requested.
- When docs are requested, organize them to match the code and use
  `docs/note_template.md` as a starting point. Link modules to existing relevant
  notes in docstrings; do not create documentation just to supply a link.
- Record source URLs, the ideas used, implementation differences, and open
  questions. Distinguish reported results from locally observed results.
- Defer experiment-tracking infrastructure until an actual experiment needs it.
- Every new or materially changed training TOML config must include a nonempty
  top-level `description`. Explain the experiment's intent/question, the overall
  architecture, and why the main hyperparameters were chosen (including the
  baseline or prior experiment being reused). State the rationale, not just a list
  of settings or a filename. Update the description when the experiment changes.
  Preserve it in run metadata/checkpoints and the central experiment registry.
  Legacy checkpoint resumes may lack a description; do not invent historical intent.

## Preserve hands-on learning

- Basic verification is welcome: imports, syntax checks, and small focused
  tests or tiny smoke runs appropriate to the change.
- Leave substantial training, evaluation, sweeps, large downloads, and extended
  notebook execution for the user unless they explicitly ask you to run them.
- Provide exact commands or notebook entry points for work left to the user,
  with a brief explanation of what to inspect or learn.
- Be explicit about what was verified and what remains unrun. Never invent
  experiment outcomes.

## Session log and pushing

- Append a concise entry to `PROGRESS.md` after meaningful work in each session.
- Before pushing work, ensure the progress log includes the changes being
  pushed, verification performed, work left for the user, and next steps.
- Keep previous entries intact; avoid recording credentials or private data.
- Follow the user's current instructions if they change these preferences.
