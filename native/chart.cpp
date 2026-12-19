#include "work.hpp"
namespace thin {
namespace {
// Largest eigenvector of a positive semidefinite, trace-one matrix.
// At a repeated leading eigenvalue the dispersion forces unit stretch.
Vec principal(const Symmetric& a) {
    constexpr double third = 1. / 3.;
    const Vec u{a.xx - third, a.xy, a.xz};
    const Vec v{a.xy, a.yy - third, a.yz};
    const Vec w{a.xz, a.yz, a.zz - third};
    const double p = std::sqrt((length2(u) + length2(v) + length2(w)) / 6.);
    if (p < 1.e-14)
        return {0., 0., 1.};
    const double det = dot(u, cross(v, w));
    const double cosine = std::clamp(det / (2. * p * p * p), -1., 1.);
    const double shift = 2. * p * std::cos(std::acos(cosine) / 3.);
    const Vec x = u - Vec{shift, 0., 0.}, y = v - Vec{0., shift, 0.}, z = w - Vec{0., 0., shift};
    const Vec i = cross(x, y), j = cross(y, z), k = cross(z, x);
    Vec n = i;
    if (length2(j) > length2(n))
        n = j;
    if (length2(k) > length2(n))
        n = k;
    const double l = length(n);
    if (l <= 1.e-14)
        return {0., 0., 1.};
    return n / l;
}
} // namespace

Coframe chart(Domain& d) {
    const std::vector<Motion>& m = d.work.motion;
    Symmetric moment{};
    for (const Primitive& f : d.mesh.faces) {
        const Vec p = m[f.a.id].middle();
        const Vec n = cross(m[f.b.id].middle() - p, m[f.c.id].middle() - p);
        moment.add(n, 1.);
    }
    const double size = moment.xx + moment.yy + moment.zz;
    if (!(size > 0.))
        return {};
    const Vec n = principal(moment.divided(size));
    const double pitch = d.config.pitch;
    double dispersion = 0.;
#ifdef CONT_EXTENT
    Vec center{};
    double total = 0.;
    for (size_t i = 0; i < m.size(); ++i) {
        center += d.bodies[i].mass * m[i].middle();
        total += d.bodies[i].mass;
    }
    center = center / total;
    Symmetric covariance{};
    for (size_t i = 0; i < m.size(); ++i) {
        covariance.add(m[i].middle() - center, d.bodies[i].mass / total);
    }
#endif
    for (const Primitive& f : d.mesh.faces) {
        const Vec p = m[f.a.id].middle();
        const Vec pole = cross(m[f.b.id].middle() - p, m[f.c.id].middle() - p);
        dispersion += pitch * pitch * length2(cross(n, pole));
#ifdef CONT_EXTENT
        const Vec tilt = pole - dot(pole, n) * n;
        dispersion += std::max(0., dot(tilt, covariance.times(tilt)));
#endif
    }
    double lo = dot(m.front().delta, n), hi = lo;
    for (const Motion& e : m) {
        const double drift = dot(n, e.delta);
        lo = std::min(lo, drift);
        hi = std::max(hi, drift);
    }
    const double r = d.config.gap + .5 * (hi - lo);
    const double depth = std::sqrt(2. * dispersion / size + r * r / 16.);
    if (depth >= pitch)
        return {};
    const Vec anchor = std::abs(n.x) < .75 ? Vec{1., 0., 0.} : Vec{0., 1., 0.};
    const Vec axis = cross(n, anchor);
    const Vec u = axis / length(axis);
    return {u, cross(n, u), n, pitch / depth};
}
} // namespace thin
