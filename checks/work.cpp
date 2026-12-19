// Direct two-triangle calculation of the finite strain bound. The reference
// uses an orthonormal rest basis and expands the bend term as a difference
// between two area vectors. No sampling field or pressure data are needed.
#include "work.hpp"
#include <cstdio>
#include <memory>
#include <random>

namespace {
using namespace thin;
using Pose = std::array<Vec, 4>;

struct Shape {
    double potential{};
    double firstArea{}, secondArea{};
};
double stretching(const Domain& d, Vec u, Vec v, Vec n) {
    const double excess = length(n) - 1.;
    const double strain = length2(u) + length2(v) - 2. - std::log(length2(n));
    return .25 * (d.shear * strain + d.bulk * excess * excess);
}
Shape evaluate(const Domain& d, const Pose& x) {
    const Vec a = x[1] - x[0], b = x[3] - x[0], c = x[3] - x[2], e = x[1] - x[2];
    const Vec n = cross(a, b), m = cross(c, e);
    const double potential = stretching(d, a, b, n) + stretching(d, c, e, m) + .25 * d.bend * length2(n - m);
    return {potential, length(n), length(m)};
}

bool check(Domain& d, const Pose& x, const Pose& dx, const Pose& dv, double& worst, double& area) {
    d.work.live = x.size();
    double gain = 0.;
    for (Key i = 0; i < x.size(); ++i) {
        d.bodies[i].x = x[i];
        d.work.responding[i] = {i};
        d.work.inertia[i].deltaV = dv[i];
        d.work.inertia[i].deltaX = dx[i];
        gain += d.bodies[i].mass * length2(dv[i]);
    }
    const Shape start = evaluate(d, x);
    double initial = 0.;
    if (elastic(d, initial) != THIN_OK || !(std::abs(initial - start.potential) < 1.e-11 * (1. + initial)))
        return false;
    double first = 0.;
    for (size_t i = 0; i < x.size(); ++i)
        first -= dot(d.bodies[i].force, dx[i]);
    const double limit = capacity(d);
    if (!(limit > 0. && limit <= 1.))
        return false;
    for (int i = 1; i <= 8; ++i) {
        const double s = (static_cast<double>(i) / 8.) * limit;
        Pose y{};
        for (size_t j = 0; j < y.size(); ++j)
            y[j] = x[j] + s * dx[j];
        const Shape here = evaluate(d, y);
        const double margin = here.potential - start.potential - s * first - .5 * s * (1. - s) * gain;
        const double ratio = std::min(here.firstArea / start.firstArea, here.secondArea / start.secondArea);
        if (!(ratio >= .5 - 1.e-9 && margin <= 1.e-9 * (1. + start.potential)))
            return false;
        worst = std::max(worst, margin / (1. + start.potential));
        area = std::min(area, ratio);
    }
    return true;
}

Vec randomVector(std::mt19937_64& source) {
    std::uniform_real_distribution<double> draw(-1., 1.);
    const double a = draw(source), b = draw(source), c = draw(source);
    return {a, b, c};
}
} // namespace

int main() {
    using namespace thin;
    const std::array<double, 12> rest{0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.};
    const std::array<double, 4> masses{.4, 1., .2, .7};
    const std::array<Key, 6> indices{0, 1, 3, 2, 3, 1};
    const ThinMesh mesh{4,   2,   0,  0, indices.data(), nullptr, nullptr, rest.data(), masses.data(),
                        40., 40., .02};
    const ThinCapacity limits{100, 100, 100, 100};
    std::unique_ptr<ThinPlan, decltype(&thin_destroy)> p(thin_create(&mesh, &limits), &thin_destroy);
    if (!p)
        return 1;
    Domain& d = (*p).domain;
    std::mt19937_64 random(317856);
    std::uniform_real_distribution<double> logScale(-5., 1.);
    double worst = 0., area = 1.;
    for (int i = 0; i < 20000; ++i) {
        const double h = std::pow(10., logScale(random));
        const double step = std::pow(10., logScale(random));
        const double speed = std::pow(10., logScale(random));
        const double shear = std::pow(10., logScale(random));
        d.shear = 1. + 20. * shear;
        d.bulk = 1. + 40. * speed;
        d.bend = step * .1;
        Pose x{}, dx{}, dv{};
        for (size_t j = 0; j < 4; ++j) {
            const Vec noisy = read(rest, j) + .12 * randomVector(random);
            x[j] = {noisy.x, h * noisy.y, h * noisy.z};
            dx[j] = step * randomVector(random);
            dv[j] = speed * randomVector(random);
        }
        if (!check(d, x, dx, dv, worst, area))
            return 2;
    }
    std::printf(
        "160000 finite strain evaluations, max positive scaled residual %.10g, minimum area ratio %.10g\n",
        worst, area);
}
