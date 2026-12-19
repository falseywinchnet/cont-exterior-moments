# Contact from Transported Exterior Moments

[Research page](https://falseywinchnet.github.io/cont-exterior-moments/) · [Read the paper](docs/paper.pdf) · [Inspect the missed crossing](https://falseywinchnet.github.io/cont-exterior-moments/#failure)

Continual Observable Node Transport (CONT) is a numerical method for computing contact and self-contact in deformable triangle meshes. This implementation advances the positions and velocities of an elastic shell using a single pressure evaluation per time step. A field of polarized exterior moments encodes the deformation. Its transpose returns pressure to the original material vertices, without forming a list of interacting primitives.

The repository accompanies a technical preprint. It contains the C++20 integrator, independently implemented geometric tests, saved motion sequences, numerical evidence and the complete LaTeX source.

The work bound controls the energy of the pressure impulse. Geometric separation requires an independent argument. An audit of the output trajectories certified 384 of 384 single-flight panel strikes and 123 of 128 strip trajectories over 42 steps. In the other five runs an edge pierced a face. At both 84 and 168 steps over the same interval the audit certified 126 of 128 strips, with two new failures at the finest step size.

## Quick start

The reference environment used C++20, Python 3.15 and NumPy 2.5.4 on macOS arm64. The files are ordinary source. The Python bridge uses a local shared library. In a new extraction, from this directory run

~~~sh
sh build.sh
python3 -B demo.py --check
python3 -B verify.py
~~~

The first command builds the library, checks raster support and verifies the finite strain bound against an independent two-triangle calculation. The strain test evaluates eight points on each of 20,000 proposed displacements, including near-flat deformations and large proposed changes. The demo closes a rolled sheet under its initial velocity. No geometric oracle or contact hint is read by the engine. The optional check runs only after the entire motion has been stored. The example accepted all 42 chords on the reference host. Use `--output motion.npz` to save a new trajectory. The verifier checks the supplied statistics, repeats exact algebra tests and reads each of the six illustrated motions.

For just the native interface use

~~~sh
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake
ctest --test-dir build/cmake --output-on-failure
~~~

The CMake library can also be passed to `engine.load(path)`. The shell build names a macOS or Linux shared library `build/libthin.so`. Only macOS arm64 was exercised here.

## Mechanical interface

[The header](native/thin.h) specifies the buffers, limits and return status. [The Python binding](engine.py) wraps their lifetime. Construct a plan with rest coordinates, positive vertex masses and consistently oriented material faces. The binding obtains unique edges and the oriented free boundary from those faces. Rebuild this incidence after a cut. Positions and rates are contiguous arrays of doubles with three columns.

~~~python
from engine import Plan, config
from folds import coil
from shell import Shell

rest, faces, x, v = coil()
body = Shell(rest, faces, density=1., shear=40., bulk=40., bend=.0005)
settings = config(h=.025, pitch=.18, gap=.04, e=1.)
with Plan(rest, body.mass, faces) as plan:
    x, v, receipt = plan.run(x, v, settings, material=True)
print(receipt.record())
~~~

- `thin_material` advances the shell by two smooth half steps around one pressure evaluation. It includes the strain upper bound.
- `thin_flight` uses a prescribed linear free continuation. It is useful for a prediction interval, including isolated points and strands.
- `ThinCapacity` specifies storage at construction. Arrays are reused. A nonzero status leaves the caller's outputs unchanged. The same plan can be used again. Increase capacities explicitly if the domain does not fit. The 1.5 GiB implementation cap applies to a plan. It is independent of the physical step.
- `loss` measures the mechanical energy decrease from the pressure pulse. `lower_loss` is its computed lower bound. `initial` and `final` include the whole requested step. `responses` counts nonzero field coordinates. It cannot be interpreted as a count of collisions.
- `chart=True` derives the principal normal and motion scale from the input. `kind='support'` uses the range of the uncertainty tensor. The alternative `'cov'` uses its trace-normalized value. The defaults are those used in the manuscript unless an experiment varies them.

## Reproduction

The static site lives in [docs](docs/). The recorded trajectories supply both the replay data and the orthographic views in Figure 1. The following commands rebuild the article and the research page from the stored results.

~~~sh
sh article/build.sh
cp article/cont.pdf docs/paper.pdf
python3 -B show/export.py
python3 -B show/plate.py
~~~

Open `docs/index.html` directly or serve the directory over HTTP. The page and its replays work offline.

The archive includes the original [measurements](evidence/), the [diagnostic recordings](show/data/) and [test logs](evidence/tests/). Running the full reproduction replaces measurements and recordings under the extraction. Use a separate copy if you want to retain the originals.

~~~sh
CONT_CHIP='your processor' sh reproduce.sh
~~~

This builds all seven arithmetic versions, verifies analytic strikes, runs both motion blocks with offline geometry, recomputes the higher-order proof, repeats every strip at half and quarter step sizes, compares the rough controls, records the demonstrations and repeats the rotating CPU comparison. Runtime and instruction counters vary with host, compiler and load. An independent re-extraction matched every stored mechanical record after removing timing fields and reproduced every replay array. The [second timing run](evidence/repeat/cost.json) is included for sensitivity. The process instruction counter returns zero when unavailable. `checks/benchmark.py` times setup separately and resets to the same physical input on each measurement. No storage capacity or field pitch is changed between implementations within a comparison. Do not infer a speedup over a detector with a different output.

To run instrumented checks use a Clang installation with ASan and UBSan. On hosts where leak detection is supported run

~~~sh
CXX=clang++ ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 sh sanitize.sh
~~~

The test stream is generated locally. It includes 4,908 checked calls from the analytic examples, first validation block, controls and multi-step strips. The program also tests failure recovery, nonfinite inputs, unsupported flags and insufficient workspace. The corpus is a native-endian temporary interchange internal to this test. Do not treat it as a portable input format.

## Map from the manuscript to the source

| Topic | Implementation |
| --- | --- |
| Material and free rim | [chain.py](chain.py), [native/thin.cpp](native/thin.cpp) |
| Coordinate frame and exact span construction | [chart.cpp](native/chart.cpp), [space.cpp](native/space.cpp) |
| Exterior coordinates and their transposes | [blade.hpp](native/blade.hpp) |
| Clock, finite pressure point and conormal | [pressure.cpp](native/pressure.cpp) |
| Default 14 + 18 polarized transfer | [polar.inc](native/polar.inc) |
| Work and angular projection | [return.cpp](native/return.cpp) |
| Material derivative and strain bound | [elastic.cpp](native/elastic.cpp), [work.cpp](checks/work.cpp) |
| Integer field certificate | [clipped.py](checks/clipped.py), [polynomial.py](checks/polynomial.py) |
| Independent exhaustive geometry | [interval.py](checks/interval.py), [swept.py](checks/swept.py) |
| Main validation and confirmation | [frozen.py](checks/frozen.py), [replication.py](checks/replication.py) |
| Fixed-horizon temporal refinement | [refine.py](checks/refine.py) |
| Timing and rough controls | [benchmark.py](checks/benchmark.py), [rough.py](checks/rough.py) |

`CONT_MODE` selects a compile-time arithmetic formulation. The controls are retained for comparison. Mode 0 is direct dense evaluation, 1 restricts the point field, 2 contracts the scalar line signal by trace, 3 transports the tangent approximately, 4 and 5 store 21 and 20 coefficients for that approximation, and 6 is the default polarized implementation. Modes 3 to 5 changed physical results on rough strikes. Their earlier measurements in `evidence/linear` are marked separately from the main evidence. The 20-coefficient minimality theorem concerns a static linear observable. The default's 32-entry tensor is for a richer query.

[The paper sources](article/) use Tectonic, NumPy and ReportLab. Run `sh article/build.sh` to regenerate the figures, table rows and PDF from the supplied data. The analytical tests and the ordinary build have no ReportLab or TeX dependency.

## Limits

The spatial support of a source is sampled. Motion of multiple pieces can cancel, and the time of a finite step is estimated from polarized endpoints. The field does not carry a pairwise nonpenetration barrier. The conservative pressure bound applies to the pulse. Smooth integration has its own stability requirements. Geometry refers to the chord between successive reported positions. The supplied cut is an input mesh, and no automatic tear or dry-friction law is implemented.

For an example of a real failure, see `show/data/failure.json` and its matching trajectory. Edge 11–12 pierces face 10–21–20 at step 38. The problem is present in the recorded numbers, independently of the drawing.
