# Reliable Robotic Manipulation

**UR5e — closed-loop control, motion planning, and autonomous recovery.**

An engineering portfolio project by Gabriel Berezovsky, developed to demonstrate
robotics engineering skills relevant to roles such as those at Intent Robotics.
This is an independent project, not an affiliation or a company assignment.

## Current state

The single-block demo physically grasps, lifts, transports and releases a block using
a mounted Robotiq 2F-85. A bounded supervisor detects an empty grasp and retries
using a refreshed object pose. Our independent FK/Jacobian and resolved-rate
controller drive the arm around the upstream model's existing position servos.
Earlier reaching, disturbance-response and kinematics experiments remain below.

The color-sorting milestone adds image-based perception and repeated physical
stacking. Collision-aware global planning, noisy/delayed image perception, custom torque control
and evaluation across randomized object/contact conditions remain pending.

Gabriel installed the simulator and assets through macOS Terminal. Use the Conda
environment `ur5e` (Python 3.11.18, MuJoCo 3.17.0); the default Xcode Python is
separate. Dependency requirements below are bounded, not a lock. Each tracking
run records installed distributions, source/model hashes and asset revision.
Freeze a tested environment before a final published benchmark.

## Assembly implementation — rigid-tool contact baseline

The first implementation is `ur5e_portfolio.assembly`: a 12 x 16 mm rectangular
peg rigidly mounted to the wrist, with a 13 x 17 mm actual opening made from
four solid socket walls. The peg tip descends 15 mm into the fixture. The tool
is a contact test fixture, **not a grasped part**. The gripper stays open; no
object grasp, compliant search, vision or jam recovery is claimed yet.

```bash
python -m ur5e_portfolio.assembly --viewer
python -m ur5e_portfolio.assembly --viewer --offset-mm 3
python -m ur5e_portfolio.assembly --viewer --blocked
python -m unittest discover -s tests -p test_assembly.py -v
```

Run the viewer with ordinary Python from the `ur5e` environment, as with the
sorting demos. The centred case inserts; the offset and blocked cases stop and
command a 15 mm upward retreat. The viewer holds the terminal state. Native GUI
execution of this new scene has not been visually confirmed in this session.
For saved data omit `--viewer` and pass a distinct `--output` directory.

This baseline reuses independent FK/Jacobian resolved-rate control and the
model's existing joint position servos. It lowers the tip reference at 3 mm/s.
The force/torque sensor is at the rigid peg mounting interface and measures
**the peg subtree only**, not the full gripper payload. World-frame external
loads are obtained by negating the parent-on-child wrench and compensating
the known 80 g peg's gravity and gravity moment. Torque is about the mount,
not the tip; a contact force has a substantial lever arm. Dynamic inertial
loads remain in these measurements; this is quasi-static compensation.

Raw wrench monitoring runs at the 1 ms physics cadence; reference updates are
100 Hz. After a 1 s settling interval, absolute axial force >10 N, lateral force
norm >5 N or mount torque norm >0.5 Nm requests a retreat and latches ABORT.
These are intervention thresholds, not guaranteed bounds on actual loads.
Initial movement remains bounded by the existing servo. No timestamped/dropout
sensor interface or filtered force controller is implemented at this stage.

Initial physical checks (single deterministic case each, not a robustness study):

| Case | Independent outcome | Peak resultant wrench force | Peak mount torque | Duration including final hold |
| --- | --- | --- | --- | --- |
| Centred, 1 ms | Seated, DONE | 0.901 N | 0.055 Nm | 15.36 s |
| 3 mm lateral offset, 1 ms | Load stop, ABORT | 6.506 N | 0.515 Nm | 10.35 s |
| Blocked opening, 1 ms | Load stop, ABORT | 5.433 N | 0.502 Nm | 10.28 s |
| Centred, 0.5 ms | Seated, DONE | 0.901 N | 0.055 Nm | 15.35 s |
| 3 mm lateral offset, 0.5 ms | Load stop, ABORT | 6.527 N | 0.517 Nm | 10.35 s |

Peaks include startup/inertial residuals, not just contact loads. The torque
threshold triggers before the axial force threshold in the failed cases;
overshoot is reported. Warnings are zero in these five trials. The task uses
nominal fixture coordinates, encoder-derived depth and measured wrench. Actual
offsets and true tool geometry are accessed only by scene generation/evaluation.
Evaluation checks terminal state, actual depth/XY/tilt, residual joint velocity,
obstruction configuration and warnings. Full peg-corner clearance, independent
support/dwell scoring, unexpected-contact accounting and force-limit event
classification should be strengthened before the held-out benchmark.

Four new checks passed: open collision geometry, static gravity compensation
at three orientations, physical centred/offset outcomes, and blocked-hole abort.
Six existing Jacobian tests also passed. Raw traces, summaries and the force/
torque/depth comparison are under `results/assembly_stage1`. The next stage is
force-responsive alignment/search; it must beat this baseline on paired cases.

## Planned milestone — force-guided assembly with autonomous recovery

Status: stages 1-2 have an initial rigid-tool baseline above; the broader
capability and benchmark below remain planned, not completed results.
Agreed direction: extend the UR5e project into a contact-guided assembly
workstation. First validate insertion; then add physical picking, vision,
obstacles and multi-part assembly. Existing sorting demos remain regression
baselines. No learned policy or LLM is required for this milestone.

### Demonstration and scope

The final demonstration picks a randomly oriented keyed peg, estimates a socket
pose, approaches it, detects rim contact, searches compliantly, inserts, releases
and verifies seating. It retracts or retries on a recoverable failure and stops
on excessive load, invalid sensing or exhausted attempts. A visible force trace
and state label explain its decisions.

First runnable experiment: a rigidly mounted test peg over one stationary socket
with an uncertain lateral location. This is a tool-contact fixture, not a
successful grasp. It deliberately isolates contact control before introducing
grasp slip. Begin with a rectangular peg and a matching opening: yaw matters,
and the socket can be built from explicit solid walls. Nominal starting design:
12 x 16 mm peg cross-section, 50 mm exposed length, 15 mm insertion depth,
1 mm total clearance per axis (0.5 mm per side). These are proposed parameters;
verify reachable poses and collisions before freezing the experiment. Start
without chamfers, then compare a separately documented chamfered fixture.

A hole must be a real empty collision volume surrounded by solids. Do not use
one concave mesh and assume its collision representation preserves the hole.
Check the compiled collision geometry, wall thickness, bottom depth and tool
clearance. No snapping, attractive insertion forces or success-triggered welds.

### Architecture and observations

Reuse the imported UR5e/Robotiq assets, ArmMapping, independent FK/Jacobian,
DLS Cartesian position servo and existing logging conventions. Keep sorting
defaults unchanged. Add modules only as their stages are implemented:

| File | Responsibility |
| --- | --- |
| assembly.py | Scene/configuration, insertion supervisor, CLI and trial runner |
| wrench_sensing.py | Wrist measurement, frame transforms, compensation, filtering and validity |
| admittance.py | Bounded force-responsive Cartesian reference update |
| assembly_benchmark.py | Paired trials, independent scoring, plots and provenance |
| tests/test_assembly.py | Geometry, sensing, controller and physical outcome checks |

Later split perception/planning only when necessary. Keep documentation here.
Separate immutable configuration, observation, controller output and evaluator
records; use small typed records rather than an application framework.

Controller inputs: encoders/velocities, timestamped wrist wrench, gripper
observations, and later camera-derived pose estimates with uncertainty.
Controller outputs: bounded Cartesian reference and gripper command, converted
to joint-position targets by the existing servo. No raw socket body coordinates,
contact geom IDs, peg true pose or evaluator success flags in task decisions.
A known nominal fixture pose is allowed as an explicit prior. Random offsets
are private to scene generation and scoring. Enforce this boundary through
interfaces and an information-isolation test.

Use a force/torque sensor across the actual tool mounting interface, expressed
in a declared sensor frame. A rigid tool still needs a parent-child sensing
interface. Transform wrenches with both rotation and moment-arm translation.
Subtract the predicted payload gravity wrench; validate no-contact baselines
over several tool orientations. First operate quasi-statically; assess motion
residuals before claiming dynamic compensation. Sensor readings include payload
loads, not only contact. Raw contact forces remain evaluator diagnostics.

### Control and recovery

The existing low-level model position actuators remain in use. This milestone
implements outer-loop admittance, not direct torque control or a claim of
hardware-grade impedance control. Proposed translational law:

M_a * dv/dt + D_a * v + K_a * (x - x_reference) = F_contact - F_target

Define wrench signs with physical push tests before tuning. Downward insertion
uses a small desired axial load, with lateral compliance and a bounded planar
search. Keep orientation fixed for the first translational-offset experiments;
add angular compliance only after wrench torque calibration. Choose virtual
mass/damping/stiffness together with the inner servo dynamics and sampling,
rather than treating the outer equation as independent of the actuator loop.
Include saturation, reference-lead bounds, anti-windup, sensor-age checks and
integrator reset on every mode change. Test energy growth/oscillation and actual
forces; command limits alone do not prove physical load bounds.

State sequence: APPROACH -> CONTACT -> SEARCH -> INSERT -> VERIFY -> RETRACT.
Recovery branches lead to UNLOAD/RETRACT -> REOBSERVE/RETRY, or ABORT.
Detect contact with filtered force and dwell/hysteresis. Detect a possible jam
from persistent load plus low measured axial progress; do not classify every
contact as a jam. Search expands from the estimated socket centre with a fixed
radius/time budget. Stop searching when sustained progress supports insertion.
Classify force transients, lost contact and sensor dropout separately.

Provisional limits for initial calibration: 2 N desired insertion load, 10 N
axial stop, 5 N lateral stop, 0.5 Nm torque stop, 5 mm search radius, two retries
and a 30 s insertion deadline. These are simulation starting values, not certified
hardware limits. Validate against peg mass, fixture geometry and measured
overshoot before adopting them. On a stop event unload before lateral motion;
a stale sensor cancels approach/search and permits only a defined bounded stop.
Record actual peak forces even when a stop acts too late.

Policy success uses encoder-derived tool progress relative to its own nominal
reference plus sustained acceptable load, later followed by camera verification
after release. The independent evaluator uses true relative geometry, attitude,
contact/support, velocity and a dwell period. Evaluate false success declarations
explicitly. For the rigid tool trial do not claim released-part stability.

### Ordered implementation and acceptance gates

| Stage | Deliverable | Gate before proceeding |
| --- | --- | --- |
| 0. Freeze baseline | Record environment/assets/source hashes; preserve sorting checks | Current source and trial configurations recoverable |
| 1. Fixture and sensor | Real socket walls, mounted peg, wrist sensor, known-pose approach | Opening unobstructed; reachable poses; force signs, moments and gravity validated; centred insertion physically seats |
| 2. Position baseline | Fixed nominal approach/insertion with load stop but no search | Centred case succeeds; offset/blocked cases fail honestly and terminate within budget |
| 3. Admittance and search | Bounded force feedback, axial progress checks, recovery | Paired offset trials improve completion without hiding force spikes; blocked hole aborts; stale sensing stops advance |
| 4. Randomized evaluation | Frozen controllers, held-out configurations, plots | Report every trial and uncertainty; inspect step/contact sensitivity before precision claims |
| 5. Grasped part and vision | Physically grasped peg, image pose/yaw, camera fixture estimate | Lift/retention verified; no object weld; success persists after release; compare against fixture baseline |
| 6. Workcell | Obstacles, multiple sockets/parts, reusable skills | Full-link and held-object approach checks; revalidate before execution; multi-step outcomes independently scored |

Implement stages 1-3 as the first coherent runnable demonstration, with stage 4
providing the evidence. Explain and review each stage with Gabriel before adding
the next major source of complexity. Do not postpone the first visible result
until the complete workcell is built.

### Reproducible experiment design

Use paired initial conditions for both controllers, including identical sensing
noise when enabled. Tune on development seeds 0-9; freeze gains and geometry
before testing. Initial held-out matrix: seeds 100-119, maximum lateral offsets
0, 1, 3 and 5 mm, both controllers (160 trials). Publish actual radial offsets,
not just distribution bounds. This is the first translational experiment;
orientation is held fixed and must not be represented as randomized robustness.

After that run succeeds, evaluate separate angular-offset, friction, sensor
noise/delay, gripper slip, moving-fixture and obstacle scenarios. Change one
factor at a time before combined stress tests. Use development runs to choose
credible ranges; freeze them before held-out evaluation. Do not imply that a
single successful seed demonstrates generalization.

Metrics: completion fraction with 95% Wilson interval, false-success fraction,
peak/95th-percentile axial and lateral forces, peak torque, force-limit events,
completion/timeout durations, search distance, retries and failure categories.
Report timeouts/failures explicitly; success-only timing is labeled as such.
Store configuration, seed, raw/compensated/filtered wrench, encoder states,
targets, estimated progress, mode transitions and independent outcome. Record
Python/dependency versions, asset revision, source hashes and timestep.

Numerical checks: repeat representative centred, rim-contact, jam and recovery
cases at 1 ms and 0.5 ms physics steps, with a fixed controller period; measure
penetration, solver warnings, force spikes and outcome differences. Vary contact
softness/friction in a small documented sensitivity set. The intended clearance
must be meaningful relative to contact penetration and perception uncertainty.

### Delivery and explanation

First deliver a live viewer entry point, trace plot and honest paired baseline
result. Then add a short recorded success/recovery example, failure example,
benchmark plot and concise technical explanation. Visual overlays must
distinguish estimated state from privileged evaluator diagnostics. Do not call
this reinforcement learning or an original insertion algorithm; the engineering
contribution is integration, implementation, failure handling and measured results.

Repository check at planning time: source files are untracked and no Git remote
is configured. Before publishing, establish a recoverable baseline and an
authorized remote, then use focused commits/PRs. Do not claim existing work is
committed. Keep results and code recoverable while Git setup remains pending.

## Circular table — blocks around the full 360 degrees

```bash
python -m ur5e_portfolio.circular_sorting --viewer --blocks 16 --seed 0 --speed 2
```

The tabletop is a true colliding cylinder, radius 0.78 m and height 0.18 m.
The robot is fixed at its centre **on** the tabletop, rather than intersecting it.
The robot-base world translation [0, 0, 0.18] m is included in our independent TCP
FK; the Jacobian is unchanged by a constant translation. Blocks occupy a ring
of radius approximately 0.48 m across all eight octants, including behind the
robot. Four color destinations lie at radius 0.65 m at 45, 135, 225 and 315 degrees.

`--blocks 8` starts eight loose blocks; `--blocks 16` starts eight two-block mixed
pairs, with four blocks of each color overall. The sixteen-block objective is
four four-block stacks. A twelve-loose-block configuration is also selectable,
but the reported physical validation below concerns eight and sixteen blocks.
All presets are seeded and use radial square-block orientations; arbitrary yaw
estimation is not implemented. The policy computes the corresponding gripper yaw
from the detected position angle. Block IDs, hidden labels and true coordinates
remain restricted to scene generation and independent evaluation.

The overhead RGB-D ray camera is reconfigured to 480 × 480 pixels, world position
[0, 0, 1.5] m and 70-degree vertical field of view. The detector uses an annular
workspace rather than the old front-table crop and accepts rotated square top
surfaces. Collision surfaces provide occlusion; depth and flat lighting remain
idealized. Image unprojection still uses calibrated pinhole geometry. If a pick
or placement cannot be observed, the supervisor can move to up to three alternate
observation poses before reporting failure.

The tool keeps a downward approach while its yaw rotates with its angle around
the base. Transit lifts to world z=0.52 m, moves radially outward and follows a
sampled polar arc before descending. The route avoids cutting across the central
area. The current angular branch is deliberately [0, 2π]; crossing that seam uses
the long arc to avoid accumulating base/wrist winding. Thus this first circular
baseline is conservative and can take several simulated minutes. It is not an
optimal route or a general full-link collision-free planner. The evaluator now
also checks non-gripper-internal robot self contacts. All original position/rate
limits remain; each route segment has a deadline and the task limit is 1800 s.

`--speed 2` requests 2× viewer pacing if the machine can keep up. It affects display
pacing only, not physics timestep, actuator properties, control limits or reported
simulation time. Space pauses. These headless physics runs do not establish native
window behavior; Gabriel should visually check the new scene with the command.

Reproduce physics and endpoint checks:

```bash
python -m ur5e_portfolio.circular_sorting --blocks 8 --output results/circular_8
python -m ur5e_portfolio.circular_sorting --blocks 16 --output results/circular_16
python -m ur5e_portfolio.circular_sorting --blocks 16 --check-reachability
python -m unittest discover -s tests -p 'test_circular_sorting.py' -v
```

Seed-0 physical results:

| Circular task | Result | Time incl. stability | Worst block XY error |
| --- | --- | --- | --- |
| Eight loose blocks, full ring | Four stable two-block color stacks | 404.73 s | 1.22 mm |
| Sixteen blocks in eight mixed pairs | Four stable four-block color stacks | 770.17 s | 7.66 mm |

Both had zero monitored robot/table, robot/nonselected-block and non-gripper-
internal self contacts, joint-limit violations or MuJoCo warnings. All final
levels had the proper physical support and stayed quiet/stable for 2 s. Minimum
observed TCP radius was approximately 0.469 m; no alternate camera view was needed.
The sixteen-block stacks show more lateral drift. They passed the unchanged 10 mm
placement criterion, but this is not equally precise stacking at all heights or
statistical reliability. Force-aware placement and better held-object centering
are reasonable next improvements. The circular route's long-arc angular-branch
choice also leaves considerable cycle-time improvement available.

Eighty selected automated checks passed, including a repeat of the full eight-
block circular episode. Three previously passed long tabletop episodes were not
repeated in this run; the validation manifest lists them. A separate configuration
check verified 2× viewer pacing and cleanup of its control callback without
opening a GUI. Executed circular-module snapshots are retained with each physical
run because the viewer-only speed option was added after these runs started.

Numerical 6D IK checks pass for every source pose and all highest-level goal poses
in the sixteen-block preset. Those are endpoint checks, not path collision proofs.
Separate tests check translated FK against MuJoCo, observation in every quadrant,
source placement in all eight octants, and central clearance of the sampled route.
The physical integration test sorts blocks from all eight octants and requires
actual support contacts, quiet stacks, two-second stability, and zero monitored
unexpected contacts/limit violations/warnings. This remains a classical controller
and task policy with idealized sensing, not a learned policy or hardware validation.

## Larger scene — sixteen blocks, buffer actions and local observation

```bash
python -m ur5e_portfolio.color_sorting --viewer --arrangement cluttered --destinations existing --observation local --seed 0
```

Sixteen blocks start in eight two-block mixed-color pairs. Four of each color
must end in four four-block stacks. There are no initially visible floor-level
anchor candidates. The classical supervisor first uncovers the front-row bases:
it observes an exposed elevated block, picks a free buffer pad at y=0.34 m,
physically moves the covering block there, and visually verifies that placement.
Only after camera detections establish one source-floor base per color does it
build the final stacks. Buffered blocks remain candidates and must later be
sorted too. They are never deleted, welded or teleported. Four source bases are
retained; temporary pads are excluded from anchor selection by this policy.
This is a deliberate source-base preservation strategy, not an optimal free-goal
rearrangement solver. Dense preset here means more blocks in eight structured
mixed piles, not arbitrary random heaps or all possible blocked grasps.

The camera and detector still only pass visible top-face color/position estimates.
No hidden labels/coordinates enter the supervisor. Its new buffer decision uses
visible height, front-row membership and observed buffer occupancy. Known task
configuration supplies total inventory, dimensions, front-row region and buffer
coordinates. If the scene offers no supported buffer action, it terminates with
an explicit failure instead of inventing a grasp or a hidden block identity.

`--observation local` replaces the repeated long return to PARK after release.
After lifting clear, the arm moves 0.11 m toward world -y from the placement
location and captures another image. If the expected placement or required
source/base detections are unavailable, it falls back to the original PARK view.
It still verifies each placement before selecting the next action. The initial
observation uses PARK in both modes. This is a visibility-conditioned waypoint
strategy, not general active-perception planning or collision-free path search.

The old twelve-block run spent 37.90 s in PARK returns and 47.09 s travelling
from the observation pose to picks, out of 196.73 s. With local observation,
that same seed-0 task passed in 153.83 s (about 22% less time), with eight moves
and the same joint/TCP speed limits. Use the paired commands below; keep separate
output directories to preserve the comparison:

```bash
python -m ur5e_portfolio.color_sorting --arrangement mixed --destinations existing --observation park --output results/color_sorting_mixed_existing
python -m ur5e_portfolio.color_sorting --arrangement mixed --destinations existing --observation local --output results/color_sorting_local
python -m ur5e_portfolio.color_sorting --arrangement cluttered --destinations existing --observation local --output results/color_sorting_clutter
```

Seed-0 physical results:

| Task | Observation policy | Blocks | Physical moves | Buffer placements | Time incl. stability |
| --- | --- | --- | --- | --- | --- |
| Mixed pairs + loose bases | PARK | 12 | 8 | 0 | 196.73 s |
| Same initial twelve-block scene | Local | 12 | 8 | 0 | 153.83 s |
| Eight mixed pairs, initially no floor anchors visible | Local + buffer preparation | 16 | 16 | 4 | 334.18 s |

Both new runs passed independent physical grading with zero monitored unexpected
robot/table or robot/nonselected-block contacts, joint-limit violations and
MuJoCo warnings. Maximum final XY error was 1.34 mm (twelve/local) and 1.87 mm
(sixteen/local). All final levels had the proper physical support and remained
quiet/stable for 2 s. No view fallback was needed in these two examples; a separate
occlusion regression test verifies fallback to PARK without advancing the count,
then terminal failure if that view also cannot verify the placement. These are
individual examples, not a reliability estimate across random clutter.

Validation completed after reconnecting: **77 distinct tests passed**, with no
skips. Twelve finished before the interruption; the remaining 65 passed in the
resumed run. The validation manifest and both logs are included with the sixteen-
block results. The physical integration test repeated the complete sixteen-block
episode successfully.

The sixteen-block preset uses a declared 0.43 m transit TCP height (previously
0.39 m for smaller tasks) to clear four-block stacks, and a 600 s task deadline.
Joint/TCP velocity limits and 18 s skill deadlines are unchanged. All final levels
must have the correct physical support, remain quiet and stable for 2 s, and pass
the independent collision/limit/warning checks. Local observation and buffer
choices are classical rules; learned high-level action selection remains a later
experiment. Rendering and sensing limitations of the earlier milestone still apply.

## Next milestone — mixed stacks and reusing existing bases

```bash
python -m ur5e_portfolio.color_sorting --viewer --arrangement mixed --destinations existing --seed 0
```

Twelve blocks begin as four loose blocks plus four two-block mixed-color stacks.
There are three blocks of each color; lower/upper colors differ in each initial
stack. Only eight usable top-face detections are initially available. The policy
must remove upper blocks and observe again to locate the newly exposed blocks.
The supplied inventory count is known; hidden block labels/coordinates are not
policy inputs. Colors/shades and small xy offsets are seeded.

The new `--destinations existing` option chooses one visible **floor-level** block
of each color as a stack base, using only camera detections. These four blocks
are retained; their estimated xy positions become the destinations, and the
visual patches move to mark them. Already stacked tops cannot be chosen as bases
because their hidden support colors have not been established. This structured
scene deliberately provides one visible loose block per color. If such anchors
are unavailable, the baseline reports `missing_visible_floor_anchor`; it does
not pretend to solve arbitrary clutter. Candidate picks exclude these protected
base locations. Destination height is updated after each visually verified
placement, while physical scoring independently checks all support levels.

The former fixed-zone behavior is still available. It originally moved the first
block of each color because all stacks had to end at designated patches, not
because it was doing an expensive collision search. For a task that allows stacks
anywhere appropriate, retaining existing blocks avoids those relocations.

Measured seed-0 comparisons (same initial scene within each row pair):

| Initial arrangement | Destination policy | Physical moves | Time including 2 s stability | Final stacks |
| --- | --- | --- | --- | --- |
| Eight separated blocks | Fixed patches | 8 | 202.02 s | Four × 2 blocks |
| Eight separated blocks | Existing floor blocks | 4 | 106.95 s | Four × 2 blocks |
| Twelve blocks, mixed pairs + loose blocks | Fixed patches | 12 | 294.10 s | Four × 3 blocks |
| Twelve blocks, mixed pairs + loose blocks | Existing floor blocks | 8 | 196.73 s | Four × 3 blocks |

Reusing bases reduced time by about 47% for eight blocks and 33% for twelve in
these examples. This changes the destination policy under a flexible stacking
objective; it does not beat the fixed-zone policy at its stricter original
fixed-location task. The new runs had zero monitored robot/table or
robot/nonselected-block contacts, joint-limit violations or MuJoCo warnings;
all final stacks had correct support contacts and remained quiet/stable for 2 s.
Worst horizontal error from selected destinations was 1.14 mm (eight/existing),
1.22 mm (twelve/existing), 1.37 mm (twelve/fixed). These are individual seeded
examples, not statistical reliability estimates. All 74 local tests pass.

```bash
python -m ur5e_portfolio.color_sorting --destinations existing --output results/color_sorting_existing
python -m ur5e_portfolio.color_sorting --arrangement mixed --destinations existing --output results/color_sorting_mixed_existing
python -m ur5e_portfolio.color_sorting --arrangement mixed --destinations fixed --output results/color_sorting_mixed_fixed
```

This milestone remains **classical decision logic**, not a reinforcement-learning
training result. Motion still uses conservative fixed-height transit segments,
not a global collision planner; collision monitoring is not the main source of
its runtime. Return-to-observation travel and conservative velocity limits take
much of the time. Camera lighting/depth and joint/pad observations remain idealized.
The structured buffer-action scene above extends this baseline. Arbitrary blocked
grasps and learned high-level action selection remain future experiments.

## Color sorting — first visual manipulation milestone

```bash
conda activate ur5e
python -m ur5e_portfolio.color_sorting --viewer --seed 0
```

Eight 60 g blocks (36 × 36 × 40 mm), two per color, start in separated rows.
Each block has a randomized shade of red, green, yellow or blue. The goal is four
physical two-block stacks at the colored destination patches. Space pauses;
Terminal prints the current skill and verified per-color placement counts. The
viewer holds the final state. The new scene still needs visual confirmation on
Gabriel's Mac; automated checks run its physics without opening a window.

The current implementation is a **classical baseline**, not a trained robot
policy. The agreed next stages are initially mixed stacks, denser randomized
clutter/buffer moves, then learned high-level action selection against this
baseline on held-out layouts. Grasping and joint control initially remain classical.

The policy repeats:

1. Park the arm and acquire an overhead RGB-D image.
2. Classify pixels by hue; separate connected regions using depth and horizontal
   top surfaces. Reject unknown/occluded/undersized regions. Use calibrated depth
   and known block dimensions to estimate visible block centers.
3. Select the nearest visible source block. Approach vertically, close, check
   bilateral pad force plus finger opening, lift, transfer and release.
4. Park again and visually verify the destination color and expected new height.
   Only then increment its placement count and choose another block.

No block IDs, assigned class labels or exact object coordinates are passed to
perception or the task policy. The camera internally uses geometry/albedo to
form images, as a simulator sensor must; only RGB/depth arrays leave it. The
supervisor gets detections, ideal joint encoders, finger opening and ideal pad
normal-force observations. Destinations, source region, total inventory, block
sizes and camera calibration are known configuration. Fully hidden colors are
not inferred. The camera initially uses 320 × 240 rays, 45-degree vertical FOV,
world position [0, 0.46, 1.0] m, looking down world -z. Optical depth is unprojected
through its pinhole intrinsics. It uses collision surfaces for robot occlusion,
flat albedo, ideal depth and no shadows/textures; it is a simplified RGB-D camera,
not photorealistic OpenGL rendering or calibrated hardware sensing.

The motion controller reuses the independent TCP-aware FK/Jacobian and bounded
100 Hz DLS method, with the upstream joint PD servos. Transit raises the TCP to
0.39 m, traverses, then descends. This is a conservative waypoint baseline,
**not a general collision-checked motion planner**. Independent scoring counts
unexpected robot/table and robot/nonselected-block contacts. Skill timeouts are
18 s, the task deadline is 300 s, and failed grasp/placement verification stops
this milestone rather than silently continuing. No object is welded or teleported.

Physical scoring uses ground truth separately: all eight blocks must be in the
correct color region, both levels occupied for each color, supported by the table
or the same-color lower block, stationary, and stable for two seconds. Simulator
warnings, joint-limit violations or unexpected monitored contacts reject the run.
This is stricter than accepting a visual report of success. It is not a continuous
collision guarantee or real-robot validation.

```bash
python -m ur5e_portfolio.color_sorting --seed 0 --output results/color_sorting
python -m ur5e_portfolio.color_sorting --seed 1 --output results/color_sorting_seed1
python -m unittest discover -s tests -v
open results/color_sorting/final_camera.png
```

Measured results (two example layouts, not a statistical success rate):

| Seed | Physical result | Simulation time, including final stability | Worst block XY error |
| --- | --- | --- | --- |
| 0 | Eight blocks, four stable two-block color stacks | 202.02 s | 1.31 mm |
| 1 | Eight blocks, four stable two-block color stacks | 204.35 s | 1.56 mm |

Both runs had zero monitored robot/table or robot/nonselected-block contacts,
joint-limit violations and simulator warnings. Every final block was quiet and
in contact with its expected support; the complete arrangement stayed valid for
2 s. Top-down final images show four top faces because the other four blocks
are underneath them. Source-level integration tests independently repeat seed 0
and check those physical outcomes. The two seeds vary shade, color assignment
and small xy offsets; they do not establish dense-clutter or mixed-stack ability.

Each run saves a physics trace, initial/final RGB-D arrays, annotated camera
images, detections and state transitions, physical grading, seed and source
hashes. Model assets use the same pinned Menagerie revision and licenses as the
single-block demo. Earlier unsuccessful debug runs are retained: a table edge
blocked the upper arm; after fixing clearance, same-colored stack side faces
confused the first detector. The fixes move the physical table edge and separate
horizontal surfaces by depth, without disabling collisions or reading object truth.

## Main demo — contact-based pick/place and failed-grasp recovery

Close the old viewer. From this project directory, run:

```bash
conda activate ur5e
python -m ur5e_portfolio.pick_place --viewer --displaced
```

Watch the orange block and green placement region. The first grasp uses a stale
nominal position: the block starts 90 mm away along world y. The arm closes on
empty space and attempts a lift. The supervisor checks the actual object height,
detects failure, opens, reads the object's exact simulated pose, then retries.
It verifies a sustained lift, transports, releases, retreats and verifies rest
on the table. The block is never teleported or attached to the gripper.

Space pauses/resumes; state transitions print in Terminal. The viewer holds the
final state rather than automatically resetting. For a normal first-attempt
grasp, omit `--displaced`. To see the displaced case terminate at the failed
lift, add `--no-retry`. This session checked the managed viewer's physics/control
callback through 25 simulated seconds without a GUI; visual confirmation of the
new scene still requires the Terminal command on Gabriel's Mac.

```bash
python -m ur5e_portfolio.pick_place --benchmark
open results/pick_place/comparison.png
python -m unittest discover -s tests -v
```

| Deterministic case | Outcome | Attempts | Simulation time | Final placement error |
| --- | --- | --- | --- | --- |
| Nominal block | Success | 1 | 14.18 s | 1.06 mm |
| Displaced block, retry disabled | Correctly reports failure: object did not lift | 1 | 5.79 s | Not placed |
| Displaced block, retry enabled | Success after failed grasp | 2 | 20.51 s | 1.11 mm |

Successful runs require object lift of at least 50 mm for 1 s, retention during
transport, then released table-supported placement within 20 mm of the resting
goal for 1 s, with translational speed below 20 mm/s and no pad contact. Bilateral
pad contact during lift is recorded and required as evidence. The complete trial
also rejects unexpected table contacts, joint-limit violations and MuJoCo warnings.
All three cases had zero unexpected table contacts, limit violations or warnings.
The supervisor permits one retry, a 7 s timeout per active skill and 30 s globally.
These three examples establish behavior in this scene, not a statistical success rate.

### Physical model and engineering checks

The external [MuJoCo Menagerie Robotiq model](https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/robotiq_2f85)
is BSD-2-Clause licensed; retain its license. We attach `2f85.xml` rigidly at the
arm's `attachment_site`, preserving the gripper's linkage, inertia, actuators and
pad collision geometry. Its standalone scene is not imported. Added gripper mass
is 1.0526 kg. The pinch TCP is 155.8 mm along the attachment frame's z axis;
our arm FK/Jacobian includes that offset and agrees with MuJoCo to floating-point
precision. The combined model has six arm joints, eight gripper hinge coordinates
and one free object: nq=21, nv=20, nu=7. Its three equality constraints are internal
gripper linkage constraints; none attaches the object.

The six arm commands are positions in radians. The separate upstream gripper
actuator accepts 0 (open) to 255 (close), a scaled tendon-position command, not
torque, fingertip force or an angle in radians. The 60 g block measures
36 × 36 × 40 mm. Object/table sliding friction is 0.6; upstream pad values 0.7/0.6
are unchanged. We use elliptic friction cones, impratio=10, implicitfast,
1 ms physics and a 100 Hz outer controller. Contact forces and pad penetration
are recorded alongside states, commands and object/TCP positions in the CSV logs.

An initial integration placed the displaced block but was graded failure because
the empty closing fingers contacted the table. Its logs and matching source are
preserved in `results/pick_place_initial_integration/`. Raising the grasp TCP
12 mm above the block center removed those contacts without changing collision
masks or increasing friction/force. A 0.5 ms timestep check retained nominal
success at 14.18 s and 1.062 mm placement error. Maximum pad penetration was
approximately 0.43 mm at 1 ms and 0.47 mm at 0.5 ms: these are compliant simulated
contacts, not measured real hardware behavior.

### New increment — timestamped position sensing

The object-position provider now feeds a reusable `PositionSensor` interface.
The default `--sensor ideal` retains noise-free observations for comparison.
For the imperfect-sensing demo:

```bash
python -m ur5e_portfolio.pick_place --viewer --displaced --sensor noisy --seed 0
python -m ur5e_portfolio.pick_place --benchmark --sensor noisy --seed 0 --output results/sensing
open results/sensing/comparison.png
python -m ur5e_portfolio.sensing_benchmark --seeds 0 1 2
python -m unittest discover -s tests -v
```

This is a **synthetic world-position sensor**, not camera rendering/detection.
The provider samples MuJoCo's object center and produces timestamped observations:
20 Hz, independent Gaussian position noise with 1 mm standard deviation per axis,
80 ms fixed latency, independent 10% dropout per capture, seeded NumPy RNG. These
are illustrative parameters, not a calibrated specification for real hardware.
The ideal mode samples at 100 Hz. Neither mode extrapolates delayed positions.
Velocity is estimated by a least-squares slope over up to 0.4 s of observations;
it is not taken from the object's true simulator velocity.

Lift checks, object retention, retry approach coordinates and placement decisions
use the latest fresh observation. Observation age is measured from capture time,
not delivery. Above 250 ms age, or before the first delivered reading, the task
stops advancing and commands the arm's measured joint position; the previous
finger command is retained. An uninterrupted 500 ms without fresh data causes
terminal `object_sensor_unavailable`. Dwell verification resets on missing data;
the global 30 s task deadline remains. This behavior is not a hardware safety
stop. Encoder/joint sensing remains ideal.

The displaced demo still deliberately uses stale nominal xy for its **first**
grasp, even though observations are available, to create a controlled failure.
After the failed lift, it reacquires using the sensor interface. Retry-on/off
trials use the same seed and sensing schedule until their trajectories diverge.
Only sensing varies across the three seeds; object geometry, mass, starting pose,
friction and environment remain fixed. This small experiment is not general
robustness validation.

Measured paired displaced-object trials (all failures retained):

| Sensing seed | Retry disabled | Retry enabled | Recovery cycle time | True placement error |
| --- | --- | --- | --- | --- |
| 0 | Failed lift detected | Success, second attempt | 20.53 s | 1.43 mm |
| 1 | Failed lift detected | Success, second attempt | 21.53 s | 0.66 mm |
| 2 | Failed lift detected | Success, second attempt | 20.55 s | 1.83 mm |

All six had zero unexpected table contacts. All 63 local tests passed, including
bounded failure under total sensor dropout and a policy test whose supplied
observation deliberately disagrees with object truth. These new runs used Linux,
Python 3.12, NumPy 2.3.5 and MuJoCo 3.17.0; exact versions/source hashes are saved
with the results. Earlier reported runs used Gabriel's macOS environment.

Ground truth stays in the sensor's simulated provider and the independent trial
logger/scorer. The policy no longer consults object velocity or pad/table contact
records when making task decisions. Physical grading still requires actual
sustained lift, transport retention, sustained quiet table-supported placement,
release and pad-contact evidence. A noisy apparent success can therefore be
graded failure, with `ground_truth_verification_failed`. CSV files distinguish
`observed_object_*`, observation timestamps/age and `object_*` ground truth.
The comparison plot shows observation error versus current truth (including lag)
and sample age, in addition to lift, placement and commands.

The controller uses fixed vertical grasps and predefined transit waypoints. It
is not vision or a general collision planner. Our contribution is model
integration, TCP-aware control, physical verification, bounded recovery, sensing
interface and reproducible evaluation. Imported models provide mechanical
geometry/parameters and MuJoCo solves the contact dynamics. Next: image-based
pose estimation through this interface, then broader object/obstacle trials.

## Earlier demo — adaptive Cartesian reaching

Close the old viewer and start the new demo from this project directory:

```bash
conda activate ur5e
python -m ur5e_portfolio.reaching --viewer
```

Green sphere and axes: observed target pose. Cyan sphere: actual tool mounting
point. Amber sphere: the original approach target. These markers are visual,
non-colliding references; they are not grasped objects or physical constraints.
The original robot collision/actuator model is retained.

| Simulated time | Event | What to watch |
| --- | --- | --- |
| 0–1 s | Hold home | Outer feedback corrects the initial gravity-related servo offset |
| 1 s | Begin reaching | Tool follows the first target while keeping its home orientation |
| 3 s | Target jumps approximately 91.65 mm | Controller changes direction toward the new green target |
| 6–6.2 s | Apply a 40 N world-x force to wrist-3 body at its COM | Real simulated deflection, followed by feedback recovery |
| 10–16 s | Return to home | Viewer repeats the full cycle without teleporting the arm |

Space pauses/resumes. Let the scene run to see each event. Viewer replay uses
approximate native wall-clock pacing; all event times refer to simulation time.
The managed-viewer callback completed a full 16 s cycle headlessly and returned
home. The new custom scene has not yet been visually confirmed. This session
cannot launch macOS windows reliably, so use the Terminal command above.

For comparison, run the same robot-pose feedback controller with its target
frozen at the beginning of approach:

```bash
python -m ur5e_portfolio.reaching --viewer --frozen-target
```

The frozen mode still has feedback and recovers from a push toward its original
goal. It ignores the target update, so it does not accomplish the changed task.
This comparison isolates target updating, not feedback versus no feedback.

### Measured results and reproduction

```bash
python -m ur5e_portfolio.reaching --benchmark
open results/cartesian_reaching/comparison.png
python -m unittest discover -s tests -v
```

The benchmark executes MuJoCo dynamics with 2 ms physics and a 100 Hz outer
controller for 10 s per trial. It compares both modes on four deterministic
scenarios. Success requires actual tool position within 2 mm and orientation
within 2 degrees of the current target throughout the final 0.5 s, with no
detected contacts, joint-limit violations or MuJoCo warnings.

| Scenario | Frozen target | Updated target |
| --- | --- | --- |
| Nominal fixed target | Success | Success, identical trajectory |
| Target moves at 3 s | Failure: remains 91.65 mm from the new target | Success; settles within the 2 mm / 2 degree band after 2.032 s |
| Force pulse only | Success after deflection | Success; same response as frozen mode |
| Target move plus force pulse | Failure: original target retained | Success; retargets and recovers after deflection |

These eight deterministic runs are examples, not statistical success rates.
All had zero detected contacts, joint-limit violations, force saturation samples
or simulator warnings. For the updated combined scenario, the 40 N pulse caused
about 3.48 mm peak target-position error after push onset. The 1 ms refinement
also succeeded, with retarget settling at 2.038 s versus 2.032 s at 2 ms. Raw
refinement data and its summary are alongside the main CSV logs. All 74 tests
pass, including rotation-log behavior near pi, reaching, retargeting, physical
push response, controller command-rate bounds and the earlier foundations.

The benchmark does not execute vision or inferred object poses. Both modes use
exact simulated joint observations and scheduled exact target coordinates, with
no sensor noise or delay. The trajectory comparison uses identical event times
and force pulses. Targets are not randomly sampled. The simulator's own tool
pose is used for evaluation, while the controller computes its pose/Jacobian
with our NumPy implementation from observed joint angles.

### What we implemented

The new outer feedback loop uses world position error and the SO(3) rotation
error `log(R_target @ R_actual.T)`. It requests bounded linear/angular velocities,
then uses damped least squares on the six-row Jacobian, with a declared 0.3 m
characteristic length to scale translation against rotation. It integrates joint
velocity requests into position commands for the upstream PD servos. Controller
settings and exact versions/model/source hashes are recorded in summary.json.

Joint command rates are capped at 0.4 rad/s; target linear/angular requests at
0.08 m/s and 0.3 rad/s. Commands stay inside model joint/actuator limits and
within a 0.15 rad lead over measured angles to bound accumulated command error.
Those are command constraints, not proof that actual speeds remain bounded
under external force. Acceleration/jerk limits and obstacle planning are absent.
The controller is a classical resolved-rate method; our contributions are the
integration, orientation feedback, target response, disturbance experiment and
measured comparisons. MuJoCo supplies rigid-body dynamics and the model supplies
its position actuators, meshes, collision geometry and physical parameters.

The manipulation demo above builds on this controller. The reference lessons
below are available when we need to inspect theory; they are not prerequisites
to repeating the current visible demo.

## Reference lessons — joint motion and kinematics

In macOS Terminal, from this project's directory:

```bash
conda activate ur5e
python -m ur5e_portfolio.live_demo
```

The live teaching demo repeats until you close its window: hold home for 1
simulated second, move for 3 s, hold for 1 s, return for 3 s, hold home for 2 s.
Space pauses/resumes using the native viewer. Rotate the camera to inspect the
motion, and leave actuator controls unchanged. This is live physics simulation,
not playback of recorded joint positions. It does not save benchmark results.

The command must currently be launched from Gabriel's Terminal: this session's
GUI launch could not connect to macOS window services. Gabriel confirmed that
the custom live demo opens and runs, as does the upstream standalone viewer.
The mjpython launcher also aborted before executing our script in this
session; the live demo uses managed-viewer mode with ordinary Python instead.
A successful headless run is different from a verified desktop window.

For a recorded experiment without a window:

```bash
python -m ur5e_portfolio.joint_tracking --output results/joint_tracking
python -m unittest discover -s tests -v
```

Inspect `results/joint_tracking/tracking.png` and `error.png`. The neighboring
CSV, NPZ and JSON files retain samples, configuration, installed dependency
versions, source hashes and model provenance.

### Lesson 1 — what are we commanding?

Our first question is: **can the arm follow a smoothly changing set of joint
angles, and how accurately does it do so?** The UR5e has six revolute joints.
Its configuration q contains six angles in radians. These angles are different
from the hand's position in space. Computing that position from angles is
forward kinematics, which we will implement after understanding this movement.

| Symbol | Plain meaning | Units |
| --- | --- | --- |
| q | Actual joint angles in the simulator | rad |
| q_ref | Angles we ask the robot to follow now | rad |
| qdot | Actual joint angular velocities | rad/s |
| e = q_ref - q | Tracking error | rad |
| tau | Actuator torque | N·m |

1. **Choose endpoints.** Reset to the external model's named home pose. Choose
   small offsets, validate joint/command limits and check this path for contact.
2. **Generate a trajectory.** Calculate a desired angle at every time step.
   Quintic interpolation joins the endpoints with continuous position, velocity
   and acceleration, and zero velocity/acceleration at both endpoints. This is
   a path in joint coordinates, not a straight line for the hand or a planner.
3. **Track the trajectory.** Send radians to named position actuators. Their
   existing feedback produces torque, and MuJoCo calculates the resulting motion.
   Before saturation, the model's servo is `tau = Kp*e - Kd*qdot`: position error
   provides restoring torque, while the velocity term damps motion. These servos
   are external model functionality, not our independently implemented controller.
4. **Measure the outcome.** Log q_ref and q at matching timestamps, plot their
   difference, and inspect contact, saturation, joint limits and residual error.

We use exact simulator state with no modeled encoder noise or latency yet.
Positive angle offsets follow each joint's model axis, not a world Cartesian
axis. Torque is limited by the model, and position commands are not torques.

Prediction to discuss: during motion, damping and dynamics can create lag.
During a hold, gravity can require nonzero error to generate supporting torque
when there is no explicit gravity feedforward. This is a possible mechanism;
we will test the cause by changing one term at a time in the control lesson.

### Lesson 2 — forward kinematics: angles to tool pose

Forward kinematics asks: given the six joint angles q, where is the tool and
which way is it pointing? It is a geometric calculation: no torques, masses,
gravity or time integration are needed. Tracking error only matters when choosing
whether to insert desired joint angles or actual measured angles into the map.

A coordinate frame is an origin plus three perpendicular unit axes. A point
expressed in tool coordinates is converted into world coordinates by:

```text
p_world = R_world_tool @ p_tool + t_world_tool
```

R is a 3x3 rotation matrix: its columns are the tool's x, y and z axes expressed
in world coordinates. t is the tool origin's world position in metres. Combine
them into one homogeneous transform so rotations and translations compose:

```text
T = [ R  t ]     (4x4)
    [ 0  1 ]

[p_world; 1] = world_T_tool @ [p_tool; 1]
```

The final row is `[0,0,0,1]`. A local origin has coordinates `[0,0,0]`, so its
world position is just t. R tells orientation, not an additional position.
For each body in the arm, first apply its fixed mounting transform, then its
joint rotation about the body's declared local axis. All hinge anchors and
reference angles are zero in this particular external model:

```text
world_T_tool = world_T_base @ base_T_shoulder(q1) @ ... @ wrist3_T_tool
parent_T_body(qi) = fixed_mount @ hinge_rotation(qi)
```

Order matters: matrix multiplication is not commutative. The tool mounting
transform must also be included. Our model's base frame is rotated 180 degrees
about world z; assuming it is the world frame would give the wrong answer.
This implementation follows MJCF frame definitions directly, rather than mixing
in a different DH frame convention.

`kinematics.py` implements the transform chain using NumPy and the standard
Rodrigues axis-angle rotation formula. Link offsets, fixed orientations and axes
are transcribed from the attributed Menagerie UR5e XML at the recorded revision.
It does not call MuJoCo kinematics or read its computed world poses. This is an
independent computation using shared model geometry, not independent validation
of manufacturer dimensions. The endpoint is attachment_site, not a gripper TCP.

Run the geometric experiment and open its teaching figure:

```bash
python -m ur5e_portfolio.kinematics_experiment
open results/forward_kinematics/home_frames.png
```

The figure connects body-frame origins, not mesh surfaces. Red/green/blue arrows
show local x/y/z axes at the world origin and tool. The purple point shows the
tool position after adding 15 degrees to joint 1, with all other angles unchanged.
The figure is a static geometric illustration, not a physics trajectory.

| Configuration | World x (m) | World y (m) | World z (m) |
| --- | --- | --- | --- |
| Exact model home keyframe | -0.133998 | 0.491999 | 0.488000 |
| Home plus 15 degrees at joint 1 | -0.256771 | 0.440554 | 0.488000 |

Notice that z is unchanged: the first joint rotates about a vertical axis.
This is our first geometric prediction to explain before adding the Jacobian.
The last joint provides another useful check: it changes orientation but not
this mounting site's position, because that point lies on the last joint axis.
That property need not hold for a future gripper point offset from the axis.

Validation used 100 seeded random configurations within model joint ranges plus
zero, home, trajectory goal and the +15-degree example: 104 tool-pose comparisons.
Maximum disagreement with MuJoCo was 4.88e-16 m in position and 9.00e-16 rad in
orientation (rounded upward). These are floating-point-scale differences between
two calculations of the same geometry, not physical robot accuracy. Random
configurations may collide: static FK does not certify collision-free or
reachable motion. Raw comparisons, seed, model/source hashes and poses are in
`results/forward_kinematics/poses.csv` and `summary.json`.

Tests also compare every body frame, check right-handed rotations, orthogonality,
full-revolution invariance, base rotation, the last-joint property and invalid
inputs. The full installed-environment suite now has 31 passing tests.

Learning checkpoint: identify R and t in one returned 4x4 matrix, explain the
coordinate frame of a point, and predict why the +15-degree example leaves z
unchanged. Next we will derive the Jacobian from these same joint axes/frames.

### Lesson 3 — the Jacobian: joint velocities to tool velocity

Forward kinematics gives a pose from angles. Its local rate-of-change map is
our world-frame geometric Jacobian, with linear velocity first:

```text
[v_world; omega_world] = J(q) @ qdot
```

J has six rows (three linear, three angular) and six columns (one per joint).
The top block has units m/rad; the bottom block rad/rad. With qdot in rad/s,
the outputs are m/s and rad/s. Angular velocity is a physical vector, not the
three derivatives of Euler angles. It is expressed in world axes here.

For revolute joint i, let a_i be its unit axis in world coordinates, o_i a
point on that axis, and p the tool mounting origin in world coordinates:

```text
J_linear[:, i] = cross(a_i, p - o_i)
J_angular[:, i] = a_i
```

This is standard rigid-body geometry, not a novel algorithm: a rotating joint
moves the tool tangentially around its axis, and contributes angular velocity
along that axis. Contributions from simultaneous joint velocities add. All
vectors must use the same frame. Our implementation uses the independent FK
frames and axes from the attributed external geometry. Because the joint anchors
are zero in this particular model, body origins are suitable o_i values. The
axis is unchanged by its own hinge rotation, so the corresponding rotated body
frame can express it in world coordinates. A model with different anchors needs
that assumption revisited.

At home, joint 1 is vertical and the tool is at about (-0.134, 0.492, 0.488) m.
Therefore its linear column is approximately (-0.492, -0.134, 0) m/rad. Set only
qdot_1=0.1 rad/s: the predicted linear velocity is (-0.0492, -0.0134, 0) m/s,
and angular velocity is (0,0,0.1) rad/s. Zero z velocity agrees with the circular
motion we discussed in Lesson 2. Joint 6 has a zero linear column for this
particular mounting point, but a nonzero angular column. A different gripper
point offset from that axis will generally have a different linear column.

The velocity relationship is instantaneous. For a short finite step, use
`delta_p approximately (J_linear @ qdot) * dt`.
In the single-joint example, the displacement prediction error was 25.50 micrometres
at dt=0.1 s, 0.255 micrometres at 0.01 s and 0.00255 micrometres at 0.001 s.
This is geometric linearization error, not simulated sensor noise or tracking
error. It shrinks approximately quadratically with step size in this example.

Run and inspect the two matrix blocks:

```bash
python -m ur5e_portfolio.jacobian_experiment
open results/jacobian/home_jacobian.png
```

Each plot column is one joint's contribution, and each row is a world component.
Multiplying a column by that joint's velocity gives its output contribution.
The heatmap blocks have separate color scales because their units differ.

Validation uses 100 random configurations (seed 42), zero, home and a regular
configuration: 103 cases. Maximum absolute component disagreement was below
1.45e-15 against MuJoCo and below 2.82e-10 against central differences of our FK
(step=1e-6 rad). For the angular finite-difference check we use
`Rdot @ R.T = skew(omega_world)`, not Euler-angle differences. The simulator
check calls mj_kinematics, mj_comPos and mj_jacSite, then selects arm DOF columns.
Raw matrices, errors, assumptions, seeds, source/model hashes and relevant
versions are in `results/jacobian/`. This is static kinematic validation, not a
physics rollout, successful controller or real-robot accuracy measurement.

A singularity means the joint effects become linearly dependent: certain desired
tool velocities cannot be generated instantaneously. We found rank 5 at q=0
and rank 6 at home. These are numerical ranks with absolute threshold 1e-10.
The report scales the linear rows by a declared characteristic length of 1 m
before SVD. Raw condition numbers mixing linear/angular units are not intrinsic
properties. We have not implemented singularity avoidance or inverse kinematics.

Are these calculations already available in simulators? Yes. MuJoCo provides
poses and [mj_jacSite](https://mujoco.readthedocs.io/en/3.17.0/APIreference/APIfunctions.html#mj-jacsite).
Isaac Sim's [articulation API](https://docs.isaacsim.omniverse.nvidia.com/latest/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html)
provides get_jacobian_matrices; the underlying [physics tensor API](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/runtime/source/omni.physics.tensors/docs/inverse_dynamics.html)
also documents get_jacobians. API names and conventions depend on version/layer.
Using these facilities is normal. Our independent version teaches and checks
frame conventions, tool reference point, units, column mapping and singularities;
it does not claim to outperform the simulator. Choosing task objectives,
controllers, collision handling and recovery policies remains engineering work.

Learning checkpoint: read column 1 of the home matrix and explain why its
linear z entry is zero. Next, use J to select joint velocities for a desired
tool velocity, with explicit behavior near singularities.

### Lesson 4 — position-only inverse kinematics

Now ask the inverse question: which joint angles put the tool at a chosen
world position? Our first target is the model home mounting point plus
`[0,0,0.05]` m: move the point 50 mm upward, keeping its target x/y unchanged.
The desired point is approximately (-0.133998, 0.491999, 0.538000) m. This first
solver controls position only; orientation is deliberately unconstrained.

At iteration k, calculate the current position with FK and the position error:

```text
e = target_position - FK(q).position
```

Use the top three rows of J, called Jp, to choose a small joint-angle correction.
Jp is 3x6, so it has no ordinary square inverse. We use the standard damped
least-squares (DLS) method, not a novel algorithm:

```text
delta_q = Jp.T @ solve(Jp @ Jp.T + lambda² I3, e)
q_next = q + delta_q
```

This minimizes `||Jp*delta_q-e||² + lambda²*||delta_q||²` before applying our
additional limits. It trades linearized position-error reduction against update
size. With Jp in m/rad and e in m, lambda has units m/rad and delta_q is in rad.
A positive lambda regularizes the solve near singularities, but does not guarantee
convergence or collision avoidance. We solve the linear system rather than
forming an explicit matrix inverse.

Our implementation limits the total update norm to 0.1 rad, projects candidate
angles into the intersection of model joint and actuator-command limits, and
backtracks until the true nonlinear FK position error decreases. After every
accepted update, recompute both FK and Jp at the new q. Default lambda=0.03 m/rad,
position tolerance=1e-5 m and budget=200 updates. These are declared experiment
settings, not optimized claims or manufacturer requirements.

Repeat until the point is sufficiently close, the budget is exhausted or the
solver stalls. A failed local solve is not a proof that no solution exists.
Different initial guesses and objectives can produce different joint solutions.
The returned angle sequence is an optimization history, not a timed trajectory
or a collision-checked robot path. Three updates do not mean three seconds or
three actuator commands. No physics is advanced by this experiment.

```bash
python -m ur5e_portfolio.ik_experiment
open results/position_ik/convergence.png
```

The measured upward example converged in 3 accepted updates. Its final position
residual was about 2.54e-7 m in our FK and in MuJoCo geometry. That small number
is a numerical geometric residual, not physical positioning accuracy or actual
servo tracking error. Tool orientation changed by 0.1200 rad (about 6.9 degrees)
because we did not constrain it. Holding orientation needs a full pose objective;
that is still pending.

The deliberately far target (10,10,10) m exhausted the 200-update budget and was
reported as failure. Locking every joint to its initial angle produced a stall,
also reported as failure. Logs for nominal and failed cases, settings, geometry
and source hashes, versions and convergence plot are in `results/position_ik/`.
All 40 tests pass, including local reachable targets, a singular starting pose,
bounded/monotonic updates, limits, invalid inputs and failure handling.

Learning checkpoint: explain why we recalculate the Jacobian after each update,
and why reaching the correct point does not guarantee correct tool orientation.
Next: add orientation to the IK objective, then check and time a path before
commanding the simulated robot. Joint limits alone are not collision checking.

### Step-by-step learning and implementation plan

Each lesson follows: state a question, predict behavior, derive the essential
mathematics, implement a small example, test nominal and failure behavior, inspect
results, and explain limitations. We discuss results before expanding scope.
Completed code does not automatically mean its concepts have been learned.

| Step | Learn | Build | Evidence / checkpoint | Status |
| --- | --- | --- | --- | --- |
| 0. Model and units | Joints, coordinate frames, actuator semantics | Load/reset UR5e; identify six joints and position commands | Repeatable reset; finite 10 s hold; explain radians versus torque and simulation versus real hardware | Headless checks pass; upstream viewer opened |
| 1. Joint motion | Quintic trajectories, feedback and tracking error | Existing-servo baseline; repeating demo and recorded run | Explain desired versus actual angles, damping and error plots; check contacts, limits and saturation | Recorded run passes; live demo confirmed by Gabriel; concept understood |
| 2. Forward kinematics | Rotation/translation composition: q to tool pose | Independently implement chain from declared model transforms/axes | Compare to MuJoCo at multiple configurations; explain world/base/tool frames | Implemented and checked; current learning step |
| 3. Jacobian | Joint velocity to tool linear/angular velocity | World geometric Jacobian | Checked against FK finite differences and MuJoCo; small-step and singularity checks | Implemented; current learning step |
| 4. Inverse kinematics | Desired tool pose to suitable joint angles | Bounded damped least squares | Position-only solution and failure cases checked; orientation, collision/path execution pending | Position-only implemented; current learning step |
| 5. Feedback control | Dynamics, gravity and disturbance rejection | Explicit torque-actuator variant; PD, then gravity feedforward | Compare errors, settling, disturbances and saturation against the existing baseline | Planned |
| 6. Gripper and skills | Contact physics and grasp verification | Mount two-finger gripper; reach, close, lift, transport, release | Check transforms/inertia/contact assumptions; verify sustained retention and placement; include failed grasps | Implemented for one block geometry; timestep/contact checks pass |
| 7. Approach, planning, recovery | Timestamped observations and changing scenes | Bounded approach, collision-checked paths, stop/reacquire/retry supervisor | Moved objects, stale data, blocked paths and unexpected obstacles; bounded retries and terminal failure | Failed-grasp retry implemented; general collision planning/perception pending |
| 8. Evaluation and portfolio | Baselines, uncertainty and reproducibility | Paired seeded trials, plots, video and frozen package | Predeclare success/failure; count all failures; explain measured original contributions and limitations | Planned |

Current product step: contact-based manipulation and failed-grasp recovery are
measured in physics. Next, expand paired trials before claiming robustness.
Detailed reference lessons remain available as needed.

### Current measured UR5e baseline

Validated 2026-11-23 in MuJoCo 3.17.0 against Menagerie revision
`370c43965323c0944b433b202aac5058b5f907a9`. The joint offsets from home are
`[0.25, 0.10, -0.15, 0.10, 0.15, -0.10]` rad in shoulder-pan, shoulder-lift,
elbow, wrist-1, wrist-2, wrist-3 order. The recorded trial holds 1 s, moves 3 s
and holds 1 s, using 2 ms physics/control periods and the model's implicitfast
integrator. Reference bounds (0.3 rad/s, 0.5 rad/s²) are project choices, not
manufacturer ratings. Tool positions use the upstream attachment_site in world
coordinates (metres); this is not a gripper TCP.

| Quantity | Measured result | Interpretation |
| --- | --- | --- |
| Largest absolute joint error during trial | 0.030264 rad (1.73 degrees) | Motion lag is visible |
| Worst error in final 0.25 s | 0.009992 rad (0.57 degrees) | Holding does not imply zero error |
| Detected contacts / joint-limit violations / force-limit samples | 0 / 0 / 0 | Only this model/path and sampled states |
| Simulator warnings | All zero | Numerical check, not real-world validation |
| Tests in installed simulator environment | 18 passed | Includes 10 s hold, reset/repeated-trial reproducibility, invalid commands and timestep comparison |

Acceptance was peak error <0.05 rad and final-window error <0.02 rad, with no
contacts, joint-limit violations, saturation or warnings. Moving RMSE/final
errors agree within 0.001 rad at 1 ms versus 2 ms timestep. Arm disturbances,
grasping, swept-volume guarantees and real-robot accuracy remain untested.

## Product requirements — referral demonstration

**Draft 0.12, 2026-11-23. Owner: Gabriel Berezovsky.** The audience is a robotics
engineer reviewing the work and Gabriel explaining it in an interview. This is
an independent portfolio, not an official take-home assignment.

### Problem and selected scope

Show that sensor observations can drive controlled physical actions, that the
system detects when an action becomes inappropriate, and that Gabriel can
explain its decisions, mathematics and limitations.

The supplied private conversation of 2026-11-22 motivates three priorities:
an explainable feedback controller, acting on sensor data, and final approach
with explicit handling of obstacles and measurement failures. A forklift task
was mentioned as an example, not provided as a formal specification. Simulator
brand was not a requirement. These are informal inputs, not verified company
requirements. Do not publish the transcript or unrelated private details.

**Selected task:** a UR5e approaches a tabletop object using feedback, then
grasps, lifts, transfers and releases it. The first robot release is narrower:
approach, stop and reacquire when observations or scene conditions change.
Keep MuJoCo. Defer a forklift platform, Isaac Sim, ROS 2, vision and learned
policies until the classical baseline works. Compare the same system with and
without monitoring/recovery to measure benefit and cost.

### Requirements and acceptance criteria

These are proposed targets, not achieved results. Freeze configuration and
success criteria before final evaluation; explain changes and rerun comparisons.

| ID | Requirement | Acceptance evidence |
| --- | --- | --- |
| R1 | Reproducible UR5e simulation | Identical reset twice; 10 s with finite state; record asset revision, timestep, frames, named joint mapping, limits and actuator semantics |
| R2 | Explainable feedback approach | Reach fixed tool pose within 5 mm and 2 degrees for 0.5 s; FK/model comparison and Jacobian finite-difference checks; report tracking errors |
| R3 | Separate sensing from evaluation truth | Policy receives timestamped observations; configurable delay, noise and dropout; no hidden ground-truth inputs; log acquisition and arrival times |
| R4 | Obstacle response | Test appearance inside and outside assumed stopping envelope; request braking or report infeasibility; check swept arm geometry, not only tool distance; target zero unintended collisions |
| R5 | Invalid/stale measurement response | Request braking within one control tick; measure actual stopping time/distance; define restart conditions |
| R6 | Bounded recovery | Detect moved target and failed lift; at most 2 retries and 30 s per trial; log trigger, decision and outcome; terminate on exhaustion |
| R7 | Physical grasp and placement | Lift object 50 mm for 1 s, retain it during transfer, release within 20 mm of target and observe it resting for 1 s; no artificial attachment |
| R8 | Reproducible comparison | After tuning, evaluate 30 paired seeds per scenario with recovery on/off; retain failures/timeouts; report counts, Wilson 95% intervals, paired outcome differences and cycle-time cost |
| R9 | Reviewable portfolio | Documented commands, frozen environment/configuration, raw logs, plots and a 60–90 s video including nominal, recovered and unrecoverable trials |
| R10 | Interview understanding | Derive controller, explain frames and actuator units, reproduce a failure, distinguish original implementation from external assets/frameworks |

### Release gates

| Gate | Deliverable | Exit evidence |
| --- | --- | --- |
| A — implemented | Scalar approach fixture, proportional position baseline, braking speed governor and stale-data interlock | Mathematical and behavioral tests; explicitly not a UR5e/forklift simulation |
| B — baseline implemented | Pinned arm model, headless loop, passive-viewer entry point, trajectory tracking | Local reset, finite-state, limits and tracking tests; passive-viewer command still needs user verification |
| C — referral robot demo, partial | Cartesian pose feedback, retargeting and force recovery implemented | Dynamic comparison passes; obstacle monitor, stale sensing and full arm collision-aware planning remain pending |
| D — manipulation | Integrated gripper, reach/grasp/lift/place, bounded recovery and replanning | R6–R8; contact-based success across seeded trials |
| E — portfolio | Frozen source/configuration and artifacts | R9–R10; repeat from clean setup |

Prioritize completing the next gate over adding features. No delivery date is
promised for the complete manipulation system. Current Cartesian-reaching logs
are dynamic UR5e simulation evidence; a recorded demo video is still pending.

### Architecture and mathematical choices

Keep simulation (observations/commands), algorithms (kinematics/control/plans),
skills (completion/failure) and experiments (perturbations/evaluation) separate
as they emerge. Do not create empty modules. The trajectory, scalar governor/experiment, named arm mapping, recorded joint
tracking and live demo exist; forward kinematics, the Jacobian and position-only IK are checked; task skills and planning are pending.

Start arm tracking with the upstream position servos, explicitly labeled.
Later introduce explicit torque control only after changing actuator semantics.
A planned baseline is `tau = Kp(q_ref-q) + Kd(qdot_ref-qdot) + g(q)`, with torque
saturation. Compare errors, settling, saturation and disturbances before adding
more model compensation. This equation does not describe the current simulator.

For Cartesian approach, plan damped least-squares IK with bounded increments.
Document orientation-error convention, translation/rotation weighting and
singularity/unreachable-goal handling. Check joint limits and collisions before
execution. IK convergence alone does not establish a collision-free path.

Intended supervisor states are approach, hold, reacquire, execute, verify,
recover and terminal failure. Restart requires fresh consistent observations
and path revalidation. The scalar fixture currently resumes on a single fresh
reading: hysteresis, fault latching and multi-sample gating are still pending.

Use world W (+z up), base B, tool T and object O. A transform `W_T_T` maps tool
coordinates into world coordinates. Record numerical mount transforms on model
integration. Use m, rad, s, kg, N and N·m. The scalar fixture has only one world
x axis increasing toward its target; it has no rotation.

### Standards context and risks

The supplied [ISO link](https://www.iso.org/standard/83545.html) identifies
ISO 3691-4:2023, concerning driverless industrial trucks and their systems.
That explains its relevance to a forklift example; it is not a UR5e design
specification. Only the public scope was consulted, not the complete standard.
No clause-level requirements, legal conclusions or compliance claims follow.
The braking equation below comes from constant-deceleration kinematics, not an
ISO clause. Software stopping logic here is not a certified protective function.

Dependency/model access is resolved in the installed Conda environment; GUI
launch from this session remains unverified. Contacts, friction and mount/frame
errors may dominate early manipulation failures. Start with known object pose
and simple geometry. Set arm limits, sensing distributions, collision margins
and controller period from model inspection and experiments. A scalar bound
cannot prove stopping of a multi-link arm or a robot with weaker braking or
moving obstacles. Any future physical implementation needs separate assessment
and validated protection.

## First feedback experiment: approach and braking

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src MPLCONFIGDIR=/tmp/ur5e-matplotlib python3 -m ur5e_portfolio.approach_experiment --output results/approach --plot
```

NumPy is required; `--plot` additionally needs Matplotlib. Outputs are six raw
CSV logs, JSON configuration/summary with versions/source hashes, and an optional
comparison plot. The experiment is deterministic: six runs are regression
examples, not statistical evidence from independent trials.

This is a scalar point starting at rest at x=0 with target x=1 m, not a UR5e or
forklift model. Both policies use proportional position feedback (gain 2/s), a
0.3 m/s speed cap and the same stale-sensor stop interlock. The governed policy
also limits speed from measured obstacle clearance.

With clearance d, observation age h, margin m, range-error reserve e, maximum
speed vmax, reaction budget L and assumed available deceleration a:

```text
D = d - m - e - vmax h
v L + v²/(2a) <= D
vcap = min(vmax, sqrt((a L)² + 2 a D) - a L), for D > 0
```

Invalid/stale observations or D <= 0 request zero speed. Code uses a rationalized
root for numerical stability. Reserving vmax h bounds motion since acquisition
only if the speed limit holds. Reaction time covers actuator delay plus one
controller tick. A zero command cannot guarantee avoidance when the robot is
already too fast, an obstacle appears too close, or actual braking is weaker.
This fixture does not yet diagnose infeasibility or model arm links.

The plant integrates acceleration-limited velocity tracking with 40 ms command
delay. Sensors sample every 20 ms and arrive 40 ms later; control runs every
10 ms. Scenarios are nominal approach, obstacle appearance at x=0.65 m and
t=0.6 s, and dropout from 1.2 to 1.8 s. No noise or weak-braking perturbation is
tested; the 5 mm uncertainty allowance is only a reserve. No restart latch exists.

Acceptance: nominal error <=5 mm at 8 s; governed obstacle clearance >=50 mm;
zero command on stale data and actual stopping during dropout. The baseline
is expected to cross the obstacle. With that persistent obstruction, successful
stopping is deliberately distinct from reaching the target or manipulation.

Measured on 2026-11-23 with Python 3.9.6 and NumPy 2.0.2: all 10 tests passed.
These are deterministic fixture results, with no arm dynamics or contact physics.

| Scenario | Position baseline | With obstacle speed governor |
| --- | --- | --- |
| Nominal | Reached target within 5 mm | Same trajectory and result |
| Persistent obstacle | Crossed obstacle location: failed trial | Stopped with 53.86 mm clearance; target remained blocked |
| Sensor dropout | Stopped and resumed on fresh sensing | Same response; both policies share the freshness interlock |

The scalar baseline continues through the obstacle because the fixture has no
contact response; collision means crossing the geometric obstacle location.
Thus its `reached_target` field is a position condition, not task success.
Raw data and source hashes are in `results/approach/summary.json` and neighboring
CSV files. Noise, insufficient stopping distance and weaker braking are untested.

## Intended demonstration

A UR5e with a two-finger gripper transfers objects between tabletop regions.
Objects vary in pose, mass, and friction. Selected trials introduce a displaced
object, failed grasp, or newly observed obstacle. The robot monitors execution,
recognizes failure, and selects a bounded retry, regrasp, or replan.

Begin with exact simulator state, explicitly described as privileged sensing.
Then add measurement noise and latency. Vision is a separate extension. Grasp
success must be assessed through sustained lift/transport and placement, rather
than merely issuing a close command. Avoid artificial attachment constraints
as evidence of a contact-based grasp.

## Milestones and evidence

| Stage | Implementation | Evidence required to advance |
| --- | --- | --- |
| 1. Simulation baseline | Load UR5e; reproduce reset; run joint trajectories with existing position servos | Finite state, consistent reset, tracking logs; inspect contacts and limits |
| 2. Kinematics and control | Implement forward kinematics, Jacobian, IK, then explicit joint feedback control | FK compared to model; Jacobian finite differences; tracking and disturbance tests |
| 3. Manipulation | Mount gripper, validate contacts, implement reach/grasp/lift/place skills | Sustained lift and placement; failure cases across seeded object poses |
| 4. Planning | Collision checking and a planner, followed by checked time parameterization | Collision-free paths, execution checks, planning time and failures |
| 5. Recovery | Failure detection and bounded autonomous recovery | Paired trials against the same system with recovery disabled |
| 6. Extensions | Imitation/RL, ROS 2, another robot | Evidence of a specific improvement over classical baselines |

Quintic interpolation is a trajectory primitive; it does not find a collision-free
path. The UR5e is a six-axis arm, but gripper integration adds joints and actuator
mapping requirements: never assume all generalized coordinates are arm joints.

## Technology and attribution

Start with Python, direct MuJoCo, NumPy, SciPy when needed, and Matplotlib.
Defer robosuite until its task abstractions or learning interfaces solve a
concrete need. Keep policy code independent of viewer and logging code.

Use the existing [MuJoCo Menagerie UR5e model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e)
as the proposed simulation asset, followed by its
[Robotiq 2F-85 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotiq_2f85).
Keep upstream attribution and per-model licenses when integrating or distributing
assets; record an exact upstream commit. These are external models, not original
mechanical models. Check the mounting transform, combined inertia, collision
geometry, and actuator semantics during integration.

The project's intended contributions are algorithm implementation, integration,
failure detection, recovery decisions, and reproducible evaluation. Attribute
standard algorithms as standard algorithms; describe what was independently
implemented and tested. MuJoCo supplies the physics solver.

## First mathematical building block

For joint endpoints q0 and q1, duration T, and s=t/T in [0,1]:

```text
q(t) = q0 + (q1 - q0) (10 s^3 - 15 s^4 + 6 s^5)
```

The six polynomial coefficients satisfy position, zero velocity, and zero
acceleration at both endpoints. Derivatives give rad/s and rad/s². Outside the
interval the implementation holds the corresponding endpoint. This is smooth
in position, velocity, and acceleration, but does not impose a jerk limit.

For each joint, peak speed is 1.875 |q1-q0| / T and peak acceleration is
(10 sqrt(3)/3) |q1-q0| / T². These relations will let us choose a duration from
limits; they are not yet enforced by the generator. It also does not handle
joint wrapping, torques, singularities, or collisions.

## Local setup

Python 3.11 is recommended; the mathematical component supports Python 3.9+.

```bash
conda create -n ur5e python=3.11 pip
conda activate ur5e
python -m pip install -e '.[sim]'
python -m unittest discover -s tests -v
```

For tests in an existing NumPy environment without installing the package:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Once network access is available, retrieve the upstream assets:

```bash
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git vendor/mujoco_menagerie
git -C vendor/mujoco_menagerie rev-parse HEAD
python -m mujoco.viewer --mjcf=vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml
```

This last command opens the upstream scene; it is not our controller or a
validated manipulation demo. A passive-viewer control loop on macOS must
use `mjpython`, per the [MuJoCo Python documentation](https://mujoco.readthedocs.io/en/stable/python.html).
Our joint-tracking baseline retains and explicitly labels upstream position
servos; the live demo uses a managed viewer with ordinary Python. Torque control requires deliberately changing that actuator
model; position commands are not torque commands.

## Experimental standard

Every published experiment records source revision and dirty state, model
revision, dependency versions, configuration, timestep, controller period, seeds,
and raw per-trial logs. Predefine success and timeout criteria. Count timeouts,
numerical failures, and exhausted recovery attempts as failures. Save plots from
raw data and report the number of trials and confidence intervals.

Track joint and tool errors, task success, placement error, cycle time, unintended
collisions, limit violations, planning time, recovery attempts, and recovery
success conditional on an actual failure. Compare recovery enabled/disabled on
identical disturbance seeds; include nominal performance and added cycle time.
Keep privileged ground truth used for evaluation separate from policy inputs.

Validate collision geometry, inertias, friction, actuator limits, solver settings,
and sensitivity to timestep before interpreting results physically. These checks
establish a defensible simulation study, not validation on a real UR5e.

## Repository workflow

Keep this README as the project narrative and AGENTS.md as contributor guidance.
Use focused commits and meaningful tests. CI includes mathematics/scalar checks
and a headless UR5e job with its model revision pinned; these workflows have not
run on GitHub. Simulator tests skip explicitly when dependencies/assets are
absent. The simulation CI job checks that both exist first. No remote is
connected. All 74 tests passed in the installed simulator environment.

Gabriel initialized Git from Terminal. Source files remain untracked; this
session's Git metadata access is read-only, so it cannot create a branch or
commit. Raw results are ignored by Git. Saved milestone packages exclude model
assets: obtain those separately and retain their upstream licenses.
