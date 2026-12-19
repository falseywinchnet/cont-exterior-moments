#pragma once
#include "thin.h"
#include "modes.hpp"
#include "algebra.hpp"
#include <vector>

namespace thin {
using Key = uint32_t;
struct Vertex {
    Key id{};
};
struct Site {
    Key id{};
};
struct Primitive {
    Vertex a, b, c;
};
struct Rest {
    double invLength{}, skew{}, altitude{}, area{};
};

struct Motion {
    Vec start, delta;
    Vec middle() const { return start + .5 * delta; }
};

struct Body {
    Vec x, v, force;
    double mass{}, inverseValence{};
};

struct Inertia {
    Vec position, u, response, mode, returned, deltaX, deltaV;
    Symmetric normal;
    double density{}, time{}, amount{};
};

// One record per material quadrature point. A site never stores an
// address of a material primitive. site is a page index into the field.
struct Stencil {
    Key source{};
    Site site;
};
struct Tensor {
#if defined(CONT_COMPACT) && !defined(CONT_ADVECT)
#error "The compact field requires CONT_ADVECT"
#elif defined(CONT_POLAR)
    std::array<double, 32> a{};
#elif defined(CONT_PACKED)
    std::array<double, 20> a{};
#elif defined(CONT_COMPACT)
    std::array<double, 21> a{};
#else
    std::array<double, 36> a{};
#endif
};
struct Sample {
    Vec origin, mean, drift;
    double a{}, b{}, strength{}, time{}, power{}, span{}, covariance{}, budget{}, capacity{}, sum{};
    double leftLow{}, leftHigh{}, rightLow{}, rightHigh{};
    Key receipt{};
};
struct Tangent {
    Vec a, b, c;
};
struct Contribution {
    // At different stages these slots hold the start and change of
    // the translational covector, the three forces, then direction and shares.
    Tangent value;
    Vec carrier;
};
struct Part {
    Vec g;
    double mass{};
    Vertex vertex;
    Site site;
};
struct Pressure {
    double time{}, inertia{}, signal{}, second{}, loss{}, energy{};
};
struct Coframe {
    Vec u{1., 0., 0.}, v{0., 1., 0.}, n{0., 0., 1.};
    double factor = 1.;
    Vec image(Vec a) const { return {dot(u, a), dot(v, a), factor * dot(n, a)}; }
    Vec world(Vec a) const { return a.x * u + a.y * v + (a.z / factor) * n; }
};
struct Volume {
    Coframe frame{};
    Vec origin, spread;
    double pitch{};
    std::array<int, 3> shape{};
    size_t count{};
};
struct FaceWork {
    Vec tangentA, tangentB;
    std::array<Vec, 3> normal{};
};
struct Strain {
    std::array<Vec, 3> average{};
};
struct MeshData {
    std::vector<Primitive> faces, edges, rim;
    std::vector<Rest> rest;
};
struct Workspace {
    std::vector<Motion> motion, image;
    std::vector<Inertia> inertia;
    std::vector<FaceWork> gradients;
    std::vector<Strain> strain;
    std::vector<Key> page;
    std::vector<Tensor> tensors;
    std::vector<Sample> sites;
    std::vector<Stencil> stencil;
    std::vector<Part> charges;
    std::vector<Contribution> records;
    std::vector<Pressure> pressure;
    std::vector<Vertex> responding;
    size_t stored{}, stampCount{}, chargeCount{}, channels{}, live{};
};
struct Domain {
    MeshData mesh;
    Workspace work;
    std::vector<Body> bodies;
    double shear{}, bulk{}, bend{};
    ThinConfig config{};
    ThinStats stats{};
    Volume grid{};
};
enum class Grade { point, rim, face, line };

// Emission takes the mean free geometry. The page map is an address
// translation for fixed-width tensors. Entries never point to other rows.
Coframe chart(Domain& d);
int geometry(Domain& d);
int stencil(Domain& d, Grade grade);
int measure(Domain& d);
void response(Domain& d, double epoch);
int elastic(Domain& d, double& potential);
double capacity(Domain& d);
int advance(Domain& d, bool material);
} // namespace thin

struct ThinPlan {
    thin::Domain domain;
};
