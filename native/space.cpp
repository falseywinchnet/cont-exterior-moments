#include "work.hpp"
#include <limits>

namespace thin {
namespace {
constexpr size_t maxPlanes = 10;
constexpr double roundoff = 1.e-14;

// Centers (i+1/2,j+1/2,k+1/2) in units of the pitch. Each separating
// axis yields a pair of bounds on the x interval or one test per line.
struct Strip {
    double y{}, z{}, lower{}, upper{};
};
struct Footprint {
    Vec lo, hi;
    std::array<Strip, maxPlanes> across{}, flat{};
    size_t nAcross{}, nFlat{};

    void plane(Vec axis, Vec a, Vec b, Vec c, Vec half) {
        const double radius = dot(absolute(axis), half) + roundoff;
        const double d = dot(a, axis);
        const double e = dot(b, axis);
        const double f = dot(c, axis);
        const double low = std::min({d, e, f}) - radius;
        const double high = std::max({d, e, f}) + radius;
        if (std::abs(axis.x) < 1.e-28) {
            flat[nFlat++] = {axis.y, axis.z, low, high};
            return;
        }
        const double start = low / axis.x;
        const double end = high / axis.x;
        across[nAcross++] = {-axis.y / axis.x, -axis.z / axis.x, std::min(start, end), std::max(start, end)};
    }
    void segment(Vec a, Vec b, Vec c, Vec half) {
        const Vec u = b - a;
        plane({0., u.z, -u.y}, a, b, c, half);
        plane({-u.z, 0., u.x}, a, b, c, half);
        plane({u.y, -u.x, 0.}, a, b, c, half);
    }
    void interval(double y, double z, double& first, double& last) const {
        first = lo.x;
        last = hi.x;
        for (size_t i = 0; i < nFlat; ++i) {
            const Strip& s = flat[i];
            const double a = s.y * y + s.z * z;
            if (a < s.lower || a > s.upper) {
                first = 1.;
                last = 0.;
                return;
            }
        }
        for (size_t i = 0; i < nAcross; ++i) {
            const Strip& s = across[i];
            const double a = s.y * y + s.z * z;
            first = std::max(first, s.lower + a);
            last = std::min(last, s.upper + a);
        }
    }
};

int low(double x, int end) {
    return static_cast<int>(std::clamp(std::ceil(x), 0., static_cast<double>(end)));
}
int high(double x, int end) {
    return static_cast<int>(std::clamp(std::floor(x) + 1., 0., static_cast<double>(end)));
}

// The point pullback has support precisely on the image of the point map.
// A zero page is a zero coefficient of this linear operator.
template <bool Restrict> int row(Domain& d, Key source, int y, int z, int first, int last) {
    if (last <= first)
        return THIN_OK;
    Workspace& w = d.work;
    const Volume& volume = d.grid;
    const size_t span = static_cast<size_t>(last - first);
    if (span > w.stencil.size() - w.stored)
        return THIN_SIZE;
    const size_t line =
        static_cast<size_t>(z) * static_cast<size_t>(volume.shape[1]) + static_cast<size_t>(y);
    const size_t index = line * static_cast<size_t>(volume.shape[0]) + static_cast<size_t>(first);
#ifndef CONT_FULL_FIELD
    if constexpr (Restrict) {
        for (size_t i = 0; i < span; ++i) {
            const Key page = w.page[index + i];
            w.stencil[w.stored] = {source, {page}};
            w.stored += static_cast<size_t>(page != 0U);
        }
        return THIN_OK;
    }
#endif
    for (size_t i = 0; i < span; ++i) {
        Key& page = w.page[index + i];
        // Pages contain one fixed tensor, independent of multiplicity.
        if (page == 0) {
            if (w.stampCount + 1 >= w.sites.size())
                return THIN_SIZE;
            page = static_cast<Key>(++w.stampCount);
            const Vec k{static_cast<double>(first) + static_cast<double>(i) + .5, static_cast<double>(y) + .5,
                        static_cast<double>(z) + .5};
            w.sites[page] = {};
            w.sites[page].origin = volume.frame.world(volume.origin + volume.pitch * k);
        }
        w.stencil[w.stored + i] = {source, {page}};
    }
    w.stored += span;
    return THIN_OK;
}

template <int Dimension, bool Restrict = false>
int raster(Domain& d, Key source, Vec a, Vec b, Vec c, Vec pad) {
    const Volume& vol = d.grid;
    const Vec half = pad + Vec{.5, .5, .5} * vol.pitch;
    const Vec offset = vol.origin + Vec{.5, .5, .5} * vol.pitch;
    a -= offset;
    b -= offset;
    c -= offset;
    Footprint planes{};
    planes.lo = minimum(a, minimum(b, c)) - half;
    planes.hi = maximum(a, maximum(b, c)) + half;
    if constexpr (Dimension >= 1)
        planes.segment(a, b, c, half);
    if constexpr (Dimension == 2) {
        planes.segment(b, c, a, half);
        planes.segment(c, a, b, half);
        planes.plane(cross(b - a, c - a), a, b, c, half);
    }
    const int bottom = low(planes.lo.y / vol.pitch, vol.shape[1]);
    const int top = high(planes.hi.y / vol.pitch, vol.shape[1]);
    const int back = low(planes.lo.z / vol.pitch, vol.shape[2]);
    const int front = high(planes.hi.z / vol.pitch, vol.shape[2]);
    for (int k = back; k < front; ++k) {
        for (int j = bottom; j < top; ++j) {
            double start = 0., finish = 0.;
            planes.interval(vol.pitch * j, vol.pitch * k, start, finish);
            const int x0 = low(start / vol.pitch, vol.shape[0]);
            const int x1 = high(finish / vol.pitch, vol.shape[0]);
            const int status = row<Restrict>(d, source, j, k, x0, x1);
            if (status != THIN_OK)
                return status;
        }
    }
    return THIN_OK;
}

int vertices(Domain& d, bool extend) {
    const Volume& vol = d.grid;
    const std::vector<Motion>& x = d.config.chart ? d.work.image : d.work.motion;
    for (Key i = 0; i < x.size(); ++i) {
        const Vec a = x[i].middle();
        if (extend) {
            const int rc = raster<0>(d, i, a, a, a, .5 * vol.spread);
            if (rc != THIN_OK)
                return rc;
        } else {
            const Vec u = (a - vol.origin) / vol.pitch;
            const int j = static_cast<int>(std::floor(u.x));
            const int k = static_cast<int>(std::floor(u.y));
            const int l = static_cast<int>(std::floor(u.z));
            if (j < 0 || k < 0 || l < 0 || j >= vol.shape[0] || k >= vol.shape[1] || l >= vol.shape[2])
                return THIN_RANGE;
            const int rc = row<false>(d, i, k, l, j, j + 1);
            if (rc != THIN_OK)
                return rc;
        }
    }
    return THIN_OK;
}

template <int Dimension, bool Restrict>
int sections(Domain& d, std::span<const Primitive> faces, Vec spread) {
    const std::vector<Motion>& x = d.config.chart ? d.work.image : d.work.motion;
    for (Key i = 0; i < faces.size(); ++i) {
        const Primitive& f = faces[i];
        const Vec a = x[f.a.id].middle();
        const Vec b = x[f.b.id].middle();
        const Vec c = x[f.c.id].middle();
        const int status = raster<Dimension, Restrict>(d, i, a, b, c, spread);
        if (status != THIN_OK)
            return status;
    }
    return THIN_OK;
}
} // namespace

int geometry(Domain& d) {
    Volume& vol = d.grid;
    vol.frame = {};
    if (d.config.chart != 0) {
        vol.frame = chart(d);
        for (size_t i = 0; i < d.work.motion.size(); ++i) {
            const Motion& m = d.work.motion[i];
            d.work.image[i] = {vol.frame.image(m.start), vol.frame.image(m.delta)};
        }
    }
    d.stats.normal_pitch = d.config.pitch / vol.frame.factor;
    const std::vector<Motion>& x = d.config.chart ? d.work.image : d.work.motion;
    Vec lo = x.front().middle(), hi = lo;
    Vec down = x.front().delta, up = down;
    for (const Motion& m : x) {
        if (!bounded(m.start, 1.e17) || !bounded(m.delta, 1.e12))
            return THIN_RANGE;
        lo = minimum(lo, m.middle());
        hi = maximum(hi, m.middle());
        down = minimum(down, m.delta);
        up = maximum(up, m.delta);
    }
    const double gap = d.config.gap;
    vol.pitch = d.config.pitch;
    vol.spread = Vec{gap, gap, gap * vol.frame.factor} + .5 * (up - down);
    const Vec phase{d.config.phase[0], d.config.phase[1], d.config.phase[2]};
    vol.origin = lo - vol.pitch * phase;
    const Vec range = (hi - vol.origin) / vol.pitch;
    if (!bounded(range, 1.e8))
        return THIN_SIZE;
    vol.shape = {static_cast<int>(std::floor(range.x)) + 1, static_cast<int>(std::floor(range.y)) + 1,
                 static_cast<int>(std::floor(range.z)) + 1};
    size_t count = 1;
    for (const int length : vol.shape) {
        if (length <= 0 || static_cast<size_t>(length) > d.work.page.size() / count)
            return THIN_SIZE;
        count *= static_cast<size_t>(length);
    }
    vol.count = count;
    d.stats.voxels = count;
    return THIN_OK;
}

int stencil(Domain& d, Grade grade) {
    Workspace& w = d.work;
    std::fill_n(w.page.begin(), d.grid.count, 0U);
    w.stored = 0;
    w.stampCount = 0;
    int status = THIN_OK;
    switch (grade) {
    case Grade::point:
        status = vertices(d, true);
        break;
    case Grade::rim:
        status = vertices(d, false);
        if (status == THIN_OK)
            status = sections<1, true>(d, d.mesh.rim, d.grid.spread);
        break;
    case Grade::face:
        status = vertices(d, false);
        if (status == THIN_OK)
            status = sections<2, true>(d, d.mesh.faces, d.grid.spread);
        break;
    case Grade::line:
        status = sections<1, false>(d, d.mesh.edges, .5 * d.grid.spread);
        break;
    default:
        return THIN_ARGUMENT;
    }
    d.stats.peak_sites = std::max(d.stats.peak_sites, w.stampCount);
    d.stats.peak_emissions = std::max(d.stats.peak_emissions, w.stored);
    d.stats.writes += w.stored;
    return status;
}
} // namespace thin
