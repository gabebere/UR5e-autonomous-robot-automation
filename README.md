# Reliable Robotic Manipulation

UR5e simulation with Cartesian feedback control, color sorting, and a force-monitored insertion test.

Author: Gabriel Berezovsky. This independent portfolio project has no company affiliation.

Version 1.0 is the completed simulation baseline.

![Sixteen blocks arranged in four stacks on a circular table](docs/figures/circular_16_final_oblique.png)

Final state from a verified simulation run.

## What works

| Demonstration | Implemented behavior | Current limit |
| --- | --- | --- |
| Pick and place | Grasp, lift, move, release, and check the result | Simplified sensing |
| Circular sorting | Move 8 or 16 blocks into four color stacks | Known block size and radial orientation |
| Peg insertion | Insert an aligned peg. Retract after a load-stop event. | Rigidly mounted peg. No alignment search. |

The project implements kinematics, a Cartesian controller, perception, task logic, and experiment checks.
MuJoCo computes the physics and sensor values.
MuJoCo Menagerie supplies the UR5e and Robotiq 2F-85 models.
The imported joint position servos compute actuator forces from our position targets.
We do not claim a custom torque controller or a learned policy.

## Read the report

- [Technical report (PDF)](docs/UR5e_Technical_Report.pdf)
- [Report source (LaTeX)](docs/UR5e_Technical_Report.tex)
- [Technical terms](docs/terminology.csv)

The report explains the project goals, methods, equations, measured results, and remaining limitations.
Before-and-after views and stack close-ups show how the blocks were organized.
The term list defines the robotics vocabulary.

## Install

Use Python 3.11 for the recorded environment.
Run these commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[sim]'
python scripts/fetch_models.py
```

The model script retrieves only the two required model directories.
It checks the asset revision before use.
It does not replace a populated model directory.
The original macOS demonstration uses the Conda environment `ur5e`.

## Run a demonstration

Use ordinary Python for these managed-viewer commands.

```bash
python -m ur5e_portfolio.circular_sorting --viewer --blocks 8 --seed 0 --speed 2
python -m ur5e_portfolio.assembly --viewer
python -m ur5e_portfolio.assembly --viewer --offset-mm 3
```

Press Space to pause or resume the viewer.
Close the window to stop the demonstration.
Use `--blocks 16` for four stacks of four blocks.
The `--speed 2` option changes viewer pacing. It does not change the physics timestep.
A new cloud Linux environment does not verify the macOS viewer.

For a test without a viewer, specify an output directory.

```bash
python -m ur5e_portfolio.assembly --offset-mm 3 --output results/assembly_offset
python -m unittest discover -s tests -v
```

## Recorded results

| Circular case, seed 0 | Simulation time | Largest XY error | Final stacks |
| --- | --- | --- | --- |
| 8 loose blocks | 404.732 s | 1.223 mm | Four stacks of 2 |
| 16 blocks in mixed pairs | 770.172 s | 7.656 mm | Four stacks of 4 |

Both records meet the 10 mm XY and 5 mm height criteria.
Both records show at least 2 s of final stability.
Recorded unexpected robot contacts, joint-limit violations, and simulator warnings are zero.
These are two deterministic cases. They do not establish a general success rate.

The centered insertion reaches a 15 mm target depth.
A 3 mm socket offset and a blocked opening cause a load stop.
The report distinguishes insertion depth from bottom seating.
The peg remains rigidly mounted. It is not a grasped workpiece.

`benchmarks/recorded/` contains selected historical evidence.
`results/` contains new local runs and is excluded from Git.
Historical results are not new CI results.

## Repository layout

| Directory | Contents |
| --- | --- |
| `src/ur5e_portfolio/` | Simulation application and control code |
| `tests/` | Mathematics and physical simulation checks |
| `docs/` | LaTeX report, PDF, figures, and term list |
| `benchmarks/recorded/` | Selected saved experiment records |
| `scripts/` | Model setup and document checks |
| `.github/` | Continuous integration and pull request template |
| `vendor/` | Downloaded external models, excluded from Git |
| `results/` | New experiment outputs, excluded from Git |

## Validate a change

```bash
python scripts/check_docs.py
python -m unittest discover -s tests -v
cd docs
latexmk -pdf -interaction=nonstopmode -halt-on-error UR5e_Technical_Report.tex
```

Simulation checks require MuJoCo and both model directories.
CI must report skipped checks separately from passed checks.
The document check detects long prose sentences and inconsistent terms.
It is not a complete STE dictionary or grammar checker.

## Development plan

1. Calibrate the force/torque sensor with known loads.
2. Add sensor validity checks and verify the final retreat pose.
3. Add force-responsive alignment and a bounded search.
4. Compare the new controller with the position baseline.
5. Add camera pose estimation and a physically grasped peg.
6. Add obstacle checks for every robot link and the held part.

Use development seeds to tune a controller.
Use separate test seeds to measure its performance.
Report failed attempts, force peaks, timeouts, and false success declarations.
Do not present an implemented feature until its checks pass.

## Work with GitHub

Create a branch for each change.
Use focused commits and a pull request.
Run the required checks before merging.
Keep the report source, PDF, and figures in the same change.
Do not commit credentials, the Conda environment, or external model files.

Repository: https://github.com/gabebere/UR5e-autonomous-robot-automation

The Git history preserves the recovered baseline and documentation changes.
Use a pull request to review each new change.

## External components and rights

Menagerie revision: `370c43965323c0944b433b202aac5058b5f907a9`.
Source: https://github.com/google-deepmind/mujoco_menagerie

The UR5e model and gripper model retain their upstream licenses.
The model setup script preserves their license files.
MuJoCo and the Python dependencies retain their own licenses.
No open-source license has been selected for the project-owned code.
Do not apply an upstream model license to the project code.
