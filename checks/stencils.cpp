// Independent dense SAT membership on cubical samples. No observations from
// this test are linked into the flight or the timing executable.
#include "work.hpp"
#include <cstdio>
#include <random>
namespace {
using namespace thin;

bool inside(Vec axis, Vec a, Vec b, Vec c, Vec half) {
    const double p = dot(axis, a), q = dot(axis, b), r = dot(axis, c);
    const double hi = dot(absolute(axis), half) + 1.e-14;
    return std::min({p, q, r}) <= hi && std::max({p, q, r}) >= -hi;
}

bool agrees(Vec a, Vec b, Vec c, Vec half) {
    const std::array<Vec, 3> axes{Vec{1., 0., 0.}, Vec{0., 1., 0.}, Vec{0., 0., 1.}};
    if (!inside(cross(b - a, c - a), a, b, c, half))
        return false;
    for (const Vec e : axes) {
        if (!inside(e, a, b, c, half))
            return false;
        if (!inside(cross(e, b - a), a, b, c, half))
            return false;
        if (!inside(cross(e, c - b), a, b, c, half))
            return false;
        if (!inside(cross(e, a - c), a, b, c, half))
            return false;
    }
    return true;
}

bool compare(Domain& d, Grade grade, const Primitive& part, size_t& examined) {
    if (stencil(d, grade) != THIN_OK)
        return false;
    const bool face = grade == Grade::face;
    const Volume& v = d.grid;
    const Vec half = Vec{.5, .5, .5} * v.pitch + (face ? 1. : .5) * v.spread;
    const Vec a = d.work.motion[part.a.id].middle();
    const Vec b = d.work.motion[part.b.id].middle();
    const Vec c = d.work.motion[part.c.id].middle();
    size_t n = 0;
    for (int z = 0; z < v.shape[2]; ++z) {
        for (int y = 0; y < v.shape[1]; ++y) {
            for (int x = 0; x < v.shape[0]; ++x) {
                const Vec local{.5 + x, .5 + y, .5 + z};
                const Vec p = v.origin + v.pitch * local;
                const bool included = agrees(a - p, b - p, c - p, half);
                ++examined;
                if (!included)
                    continue;
                const size_t j = n + (face ? d.bodies.size() : 0);
                if (j >= d.work.stored)
                    return false;
                const Stencil& t = d.work.stencil[j];
                if (t.source != 0 || length(d.work.sites[t.site.id].origin - p) > 1.e-12)
                    return false;
                ++n;
            }
        }
    }
    return n + (face ? d.bodies.size() : 0) == d.work.stored;
}
} // namespace

int main() {
    using namespace thin;
    Domain d{};
    d.config = {.185, .035, .02, 1., {.371, .281, .019}, THIN_ALL, 0, 0};
    d.bodies.resize(5);
    d.mesh.faces = {Primitive{{0}, {1}, {2}}};
    d.mesh.edges = {Primitive{{0}, {1}, {1}}};
    d.work.motion.resize(5);
    d.work.page.resize(65536);
    d.work.sites.resize(65536);
    d.work.stencil.resize(65536);
    std::mt19937_64 random(483192);
    std::uniform_real_distribution<double> pos(-1., 1.);
    size_t count = 0;
    for (int i = 0; i < 512; ++i) {
        for (Motion& m : d.work.motion) {
            m.start = {pos(random), pos(random), pos(random)};
            m.delta = .15 * Vec{pos(random), pos(random), pos(random)};
        }
        if (i % 2 == 0) {
            d.work.motion[1].start.x = d.work.motion[0].start.x;
            d.work.motion[1].delta.x = d.work.motion[0].delta.x;
        }
        if (i % 3 == 0) {
            d.work.motion[1].start.y = d.work.motion[0].start.y;
            d.work.motion[1].delta.y = d.work.motion[0].delta.y;
        }
        if (geometry(d) != THIN_OK)
            return 1;
        if (!compare(d, Grade::face, d.mesh.faces[0], count))
            return 2;
        if (!compare(d, Grade::line, d.mesh.edges[0], count))
            return 3;
    }
    std::printf("raster: 1024 stencils agree at %zu samples\n", count);
}
