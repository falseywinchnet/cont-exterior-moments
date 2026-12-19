#include "blade.hpp"

namespace thin {
namespace {
struct Slice {
    size_t begin{}, end{};
};

template <Basis B, Pass P> void paint(Domain& d, Slice slice) {
    Workspace& w = d.work;
    std::fill_n(w.tensors.begin(), w.stampCount + 1, Tensor{});
    for (size_t i = slice.begin; i < slice.end; ++i) {
        const Stencil& q = w.stencil[i];
        const Sample& s = w.sites[q.site.id];
        const Primitive e = address<B>(d, q.source);
        const Tangent u = positions<B>(w, e, s.origin, tag<P>());
        const Tangent v = positions<B>(w, e, s.origin, epoch<P>(s));
        deposit<B>(w.tensors[q.site.id], u, v);
    }
}

template <Basis B> void roundoff(Sample& s, Tangent p, Tangent q) {
    const double r2 = std::max(radius2(p), radius2(q));
    if constexpr (B == Basis::point) {
        s.leftLow += 1.;
        s.leftHigh += r2;
    }
    if constexpr (B == Basis::line || B == Basis::rim) {
        s.rightLow += r2;
        s.rightHigh += r2 * r2;
    }
    if constexpr (B == Basis::plane) {
        s.rightLow += r2 * r2;
        s.rightHigh += r2 * r2 * r2;
    }
}

template <Basis B, Pass P, bool IsRim> void sample(Domain& d, Slice slice) {
    Workspace& w = d.work;
    for (size_t i = slice.begin; i < slice.end; ++i) {
        const Stencil& q = w.stencil[i];
        Sample& s = w.sites[q.site.id];
        Contribution& r = w.records[i];
        const Primitive e = address<B>(d, q.source);
        const Tangent u = positions<B>(w, e, s.origin, tag<P>());
        const Tangent v = positions<B>(w, e, s.origin, epoch<P>(s));
        const Evaluation z = readout<B>(w.tensors[q.site.id], u, v);
        if constexpr (P == Pass::start) {
            r.value.a = total(z.gradient);
            s.a += z.measure;
            s.strength += .5 * length(r.value.a);
            roundoff<B>(s, u, positions<B>(w, e, s.origin, 1.));
        }
        if constexpr (P == Pass::end)
            s.b += z.measure;
        if constexpr (P == Pass::reverse) {
            s.b += z.measure;
            r.value.b = total(z.gradient) - r.value.a;
            s.power += length2(r.value.a);
            s.span += length2(r.value.b);
            s.covariance += dot(r.value.a, r.value.b);
        }
        if constexpr (P == Pass::early) {
            if constexpr (IsRim)
                r.value = scale(z.gradient, 1. - s.time);
            else
                r.value = z.gradient;
        }
        if constexpr (P == Pass::late) {
            r.value.a += s.time * z.gradient.a;
            r.value.b += s.time * z.gradient.b;
            r.value.c += s.time * z.gradient.c;
        }
    }
}

template <Basis B, Pass P> void dual(Domain& d, Slice receiving, Slice emitting) {
    constexpr bool rim = B == Basis::rim;
    paint<B, P>(d, emitting);
    sample<Basis::point, P, rim>(d, receiving);
    if constexpr (P != Pass::end) {
        paint<Basis::point, P>(d, receiving);
        sample<B, P, rim>(d, emitting);
    }
}

template <Pass P> void square(Domain& d, Slice all) {
    paint<Basis::line, P>(d, all);
    sample<Basis::line, P, false>(d, all);
}

// Zero is the unmeasured page. A time in [0,1] belongs to the
// scalar pressure field. The two signed values are quadratic forms.
template <Grade G> void signedClock(Domain& d) {
    const double gap = d.config.gap;
    Workspace& w = d.work;
    for (size_t j = 1; j <= w.stampCount; ++j) {
        Sample& s = w.sites[j];
        if constexpr (G == Grade::line) {
            s.leftLow = s.rightLow;
            s.leftHigh = s.rightHigh;
        }
        const double error = 0x1p-45 * (s.leftLow * s.rightHigh + s.leftHigh * s.rightLow);
        const double rate = s.a - s.b;
        const bool approach = s.a > error && rate > 0. && s.strength > 0. && s.b <= gap * s.strength;
        const double r = s.a - gap * s.strength;
        s.time = unit(r / std::max(rate, 1.e-100));
        s.budget = static_cast<double>(approach);
        s.strength = 0.;
    }
}

void lowerClock(Domain& d) {
    const double gap = d.config.gap;
    Workspace& w = d.work;
    for (size_t j = 1; j <= w.stampCount; ++j) {
        Sample& s = w.sites[j];
        const double error = 0x1p-45 * (s.leftLow * s.rightHigh + s.leftHigh * s.rightLow);
        const double c = gap * s.strength / std::max(s.a, 1.e-100);
        s.budget = s.power * c * c;
        s.time = -s.covariance / std::max(s.span, 1.e-100);
        s.capacity = static_cast<double>(s.a > error && s.a > s.b && s.covariance < 0. && s.strength > 0.);
        s.strength = 0.;
    }
    for (size_t i = 0; i < w.stored; ++i) {
        Sample& s = w.sites[w.stencil[i].site.id];
        const Contribution& r = w.records[i];
        s.budget -= length2(r.value.a + s.time * r.value.b);
    }
    for (size_t j = 1; j <= w.stampCount; ++j) {
        Sample& s = w.sites[j];
        const double budget = std::max(s.budget, 0.);
        const double t = s.time - std::sqrt(budget / std::max(s.span, 1.e-100));
        s.budget = s.capacity * static_cast<double>(s.budget >= 0. && t <= 1.);
        s.time = unit(t);
    }
}

void points(Domain& d) {
    Workspace& w = d.work;
    for (size_t i = 0; i < w.stored; ++i) {
        const Stencil& q = w.stencil[i];
        const Motion& motion = w.motion[q.source];
        Sample& s = w.sites[q.site.id];
        const Vec v = motion.start - s.origin;
        s.mean += v;
        s.drift += motion.delta;
        const double r = std::max(length2(v), length2(v + motion.delta));
        s.leftLow += 1.;
        s.leftHigh += r;
        s.rightLow += 1.;
        s.rightHigh += r;
    }
    for (size_t i = 0; i < w.stored; ++i) {
        const Stencil& q = w.stencil[i];
        const Motion& motion = w.motion[q.source];
        Sample& s = w.sites[q.site.id];
        Contribution& r = w.records[i];
        const double n = s.leftLow;
        r.value.a = 2. * (n * (motion.start - s.origin) - s.mean);
        r.value.b = 2. * (n * motion.delta - s.drift);
        const double u = length2(r.value.a);
        const double z = dot(r.value.a, r.value.b);
        s.a += .5 * u / n;
        s.b += .5 * (u + z) / n;
        s.strength += .5 * length(r.value.a);
        s.power += u;
        s.span += length2(r.value.b);
        s.covariance += z;
    }
    lowerClock(d);
    for (size_t j = 1; j <= w.stampCount; ++j)
        w.sites[j].mean = {};
    for (size_t i = 0; i < w.stored; ++i) {
        const Sample& s = w.sites[w.stencil[i].site.id];
        Contribution& r = w.records[i];
        r.value = {r.value.a + s.time * r.value.b, {}, {}};
    }
}

#ifdef CONT_BOUNDARY
// The boundary tangent is the telescoping oriented sum of material edges.
// Use unit inward conormals for the strand component, leaving the normal
// response of a smooth interior to the surface terms.
void inward(Domain& d) {
    Workspace& w = d.work;
    for (Strain& s : w.strain) {
        s.average[1] = {};
        s.average[2] = {};
    }
    for (const Primitive& f : d.mesh.faces) {
        const Vec a = w.motion[f.a.id].middle();
        const Vec b = w.motion[f.b.id].middle();
        const Vec c = w.motion[f.c.id].middle();
        const Vec n = cross(b - a, c - a);
        w.strain[f.a.id].average[1] += b - c;
        w.strain[f.b.id].average[1] += c - a;
        w.strain[f.c.id].average[1] += a - b;
        w.strain[f.a.id].average[2] += n;
        w.strain[f.b.id].average[2] += n;
        w.strain[f.c.id].average[2] += n;
    }
    for (Strain& s : w.strain) {
        const Vec b = cross(s.average[2], s.average[1]);
        s.average[1] = b / std::max(length(b), 1.e-22);
        s.average[2] = {};
    }
    // At a boundary vertex at least one incident free edge is present.
    for (const Primitive& e : d.mesh.rim) {
        w.strain[e.a.id].average[2] = w.strain[e.a.id].average[1];
        w.strain[e.b.id].average[2] = w.strain[e.b.id].average[1];
    }
}

template <Basis B> double incidenceWeight(const Domain& d, const Primitive& e, Vec direction) {
    const Workspace& w = d.work;
    Vec inwardNormal = w.strain[e.a.id].average[2];
    if constexpr (B == Basis::rim) {
        inwardNormal += w.strain[e.b.id].average[2];
        const Vec diff = w.motion[e.a.id].middle() - w.motion[e.b.id].middle();
        const double a = dot(inwardNormal, diff) / std::max(1.e-30, length2(diff));
        inwardNormal -= a * diff;
        inwardNormal = inwardNormal / std::max(1.e-22, length(inwardNormal));
    }
    const double free = static_cast<double>(d.bodies[e.a.id].inverseValence == 0.);
    return std::max(free, dot(direction, inwardNormal));
}
#endif

template <Basis B, bool Lower = false> void supportWeights(Domain& d, Slice slice) {
    Workspace& w = d.work;
    const double inverse = 1. / (d.config.gap * d.config.gap);
    for (size_t i = slice.begin; i < slice.end; ++i) {
        const Stencil& q = w.stencil[i];
        Sample& s = w.sites[q.site.id];
        Contribution& r = w.records[i];
        const Vec force = total(r.value);
        const double magnitude = length(force);
        const double reciprocal = 1. / std::max(magnitude, 1.e-36);
        const Vec direction = force * reciprocal;
        Vec bary{1., 0., 0.};
        double acceptance = 1.;
        if constexpr (B != Basis::point) {
            const Primitive e = address<B>(d, q.source);
            const Tangent y = positions<B>(w, e, s.origin, s.time);
            const Vec rho = reciprocal * Vec{dot(r.value.a, direction), dot(r.value.b, direction),
                                             dot(r.value.c, direction)};
            const Vec positive = maximum({}, rho);
            bary = positive / std::max(positive.x + positive.y + positive.z, 1.e-36);
            const Vec diff = rho - bary;
            const Vec miss = diff.x * y.a + diff.y * y.b + diff.z * y.c;
            acceptance = std::sqrt(std::max(0., 1. - inverse * length2(miss)));
        }
#ifdef CONT_BOUNDARY
        if constexpr (Lower)
            acceptance *= incidenceWeight<B>(d, address<B>(d, q.source), direction);
#endif
        const double capacity = magnitude * acceptance;
        r.value.a = direction;
        r.value.b = capacity * bary;
        s.mean += capacity * direction;
        s.sum += capacity;
        s.strength += .5 * magnitude;
    }
}

template <Grade G> void capacities(Domain& d) {
    Workspace& w = d.work;
    const double gap = d.config.gap;
    for (size_t j = 1; j <= w.stampCount; ++j) {
        Sample& s = w.sites[j];
        const double aperture = .5 * (s.sum - length(s.mean));
        s.mean = s.mean / std::max(s.sum, 1.e-100);
        bool active = s.budget > 0. && aperture > 1.e-9 * s.strength;
        if constexpr (G == Grade::line || G == Grade::face) {
            active = active && s.b <= gap * aperture;
#ifndef CONT_SAME_CLOCK
            s.time = unit((s.a - gap * aperture) / std::max(s.a - s.b, 1.e-100));
#endif
        }
        s.capacity = static_cast<double>(active);
        s.receipt = 0;
    }
}

int include(Domain& d, Sample& s, Vertex v, Vec g) {
    Workspace& w = d.work;
    if (length2(g) <= 1.e-20 * s.strength * s.strength)
        return THIN_OK;
    if (w.chargeCount >= w.charges.size())
        return THIN_SIZE;
    if (!s.receipt) {
        s.receipt = static_cast<Key>(++w.channels);
        w.pressure[w.channels - 1] = {s.time};
    }
    w.charges[w.chargeCount++] = {g / s.strength, 0., v, {s.receipt - 1}};
    return THIN_OK;
}

// Store the nonzero differential at a material address in material order.
// The record has this address and one pressure coordinate. No other source
// of that coordinate is available from it.
template <Basis B> int collect(Domain& d, Slice slice) {
    Workspace& w = d.work;
    for (size_t i = slice.begin; i < slice.end; ++i) {
        const Stencil& q = w.stencil[i];
        Sample& s = w.sites[q.site.id];
        if (s.capacity == 0.)
            continue;
        const Contribution& r = w.records[i];
        const Vec dir = r.value.a - s.mean;
        const Primitive e = address<B>(d, q.source);
        int status = include(d, s, e.a, r.value.b.x * dir);
        if (status != THIN_OK)
            return status;
        if constexpr (B != Basis::point) {
            status = include(d, s, e.b, r.value.b.y * dir);
            if (status != THIN_OK)
                return status;
        }
        if constexpr (B == Basis::plane) {
            status = include(d, s, e.c, r.value.b.z * dir);
            if (status != THIN_OK)
                return status;
        }
    }
    return THIN_OK;
}

#if defined(CONT_ADVECT)
#include "advect.inc"
#ifdef CONT_COMPACT
#include "compact.inc"
#endif
#elif defined(CONT_POLAR)
#include "polar.inc"
#elif !defined(CONT_DIRECT_EDGE)
#include "edge.inc"
#endif

template <Grade G> int applyGrade(Domain& d) {
    const int code = stencil(d, G);
    if (code != THIN_OK)
        return code;
    const Slice all{0, d.work.stored};
    if constexpr (G == Grade::point) {
        points(d);
        supportWeights<Basis::point, true>(d, all);
        capacities<G>(d);
        return collect<Basis::point>(d, all);
    }
    if constexpr (G == Grade::line) {
#if defined(CONT_POLAR)
        axes(d);
        signedClock<G>(d);
        const Slice image = movingMoments(d);
#elif defined(CONT_COMPACT)
        lineMoments(d);
        lineSignals(d);
        signedClock<G>(d);
        const Slice image = all;
        lineFootprint(d);
#else
#if defined(CONT_ADVECT)
        paint<Basis::line, Pass::start>(d, all);
        traction<Basis::line>(d, all);
        tangentClock<G>(d);
        const Slice image = all;
        carry<Basis::line>(d, image);
#else
#ifdef CONT_DIRECT_EDGE
        square<Pass::start>(d, all);
        square<Pass::end>(d, all);
        signedClock<G>(d);
        const Slice image = all;
#else
        exposures(d, all);
        signedClock<G>(d);
        const Slice image = positivePart(d.work, all);
#endif
        square<Pass::early>(d, image);
#endif
        supportWeights<Basis::line>(d, image);
#endif
        capacities<G>(d);
        return collect<Basis::line>(d, image);
    }
    if constexpr (G == Grade::face || G == Grade::rim) {
        const Slice p{0, d.bodies.size()};
        const Slice other{p.end, all.end};
        constexpr Basis role = G == Grade::face ? Basis::plane : Basis::rim;
#ifdef CONT_ADVECT
        if constexpr (G == Grade::face) {
            paint<role, Pass::start>(d, other);
            traction<Basis::point>(d, p);
            paint<Basis::point, Pass::start>(d, p);
            traction<role>(d, other);
            tangentClock<G>(d);
            carry<role>(d, other);
        } else
#endif
        {
            dual<role, Pass::start>(d, p, other);
            if constexpr (G == Grade::face) {
                dual<role, Pass::end>(d, p, other);
                signedClock<G>(d);
            } else {
                dual<role, Pass::reverse>(d, p, other);
                lowerClock(d);
            }
            dual<role, Pass::early>(d, p, other);
            if constexpr (G == Grade::rim)
                dual<role, Pass::late>(d, p, other);
        }
        supportWeights<Basis::point, G == Grade::rim>(d, p);
        supportWeights<role, G == Grade::rim>(d, other);
        capacities<G>(d);
        const int status = collect<Basis::point>(d, p);
        if (status != THIN_OK)
            return status;
        return collect<role>(d, other);
    }
}
} // namespace

int measure(Domain& d) {
    Workspace& w = d.work;
    w.chargeCount = 0;
    w.channels = 0;
    int rc = geometry(d);
    if (rc != THIN_OK)
        return rc;
#ifdef CONT_BOUNDARY
    inward(d);
#endif
    if (d.config.channels & THIN_POINTS)
        rc = applyGrade<Grade::point>(d);
    if (rc == THIN_OK && (d.config.channels & THIN_RIM) && !d.mesh.rim.empty())
        rc = applyGrade<Grade::rim>(d);
    if (rc == THIN_OK && (d.config.channels & THIN_FACES) && !d.mesh.faces.empty())
        rc = applyGrade<Grade::face>(d);
    if (rc == THIN_OK && (d.config.channels & THIN_EDGES) && !d.mesh.edges.empty())
        rc = applyGrade<Grade::line>(d);
    d.stats.rows = w.chargeCount;
    d.stats.responses = w.channels;
    return rc;
}
} // namespace thin
