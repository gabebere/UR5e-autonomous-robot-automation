# Project instructions

Build and test one useful increment at a time.
Use SI units and define each coordinate frame.
Explain the controller, actuator interface, and sensing assumptions.
Separate project code from imported models and simulator services.
Do not invent results or claim that simulation proves hardware performance.

## Documentation language

Use ASD-STE100 Simplified Technical English writing principles.
Use active voice and American English spelling.
Use one topic in each sentence and paragraph.
Use at most 20 words in a procedural sentence.
Use short descriptive sentences. Allow more words when an explanation needs them.
The report must explain methods and equations in plain technical English.
Do not include a writing-method or language-compliance section in the report.
Use one instruction in each procedural step.
Define each abbreviation before use.
Use the technical nouns in `docs/terminology.csv` consistently.
Keep required robotics terms. Do not replace them with vague words.
Do not claim full STE compliance without a complete dictionary and grammar audit.
Run `python scripts/check_docs.py` after document changes.

## Files and Git

Keep setup and use instructions in README.md.
Keep detailed theory, evidence, and limits in the LaTeX report.
Do not create duplicate Markdown documents.
Check Git status before edits. Preserve unrelated changes.
Use focused commits, branches, and pull requests.
Do not rewrite shared history or force push.
Update the report source and PDF together.
Keep generated run data in `results/`.
Keep selected published evidence in `benchmarks/recorded/`.
Do not commit credentials, environments, or downloaded model files.

## Verification

Run the checks that apply to each change.
Report passed, failed, and skipped checks separately.
Record versions, model revision, configuration, seeds, and source hashes.
Check contact forces, friction, limits, and timestep sensitivity.
Implement a classical baseline before a learned controller.
