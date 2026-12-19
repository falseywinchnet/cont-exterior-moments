#include "work.hpp"
namespace thin {
namespace {
template <bool Change> Tangent shape(const Domain& d, size_t i) {
    const Primitive& f = d.mesh.faces[i];
    if constexpr (Change) {
        const std::vector<Inertia>& z = d.work.inertia;
        return {z[f.a.id].deltaX, z[f.b.id].deltaX, z[f.c.id].deltaX};
    }
    return {d.bodies[f.a.id].x, d.bodies[f.b.id].x, d.bodies[f.c.id].x};
}

struct Edges {
    Vec a, b;
};

Edges tangents(Tangent x, const Rest& r) {
    const Vec u = x.b - x.a;
    const Vec v = x.c - x.a;
    return {r.invLength * u, r.skew * u + r.altitude * v};
}

template <size_t N> void average(Domain& d) {
    Workspace& w = d.work;
    std::fill(w.strain.begin(), w.strain.end(), Strain{});
    for (size_t i = 0; i < d.mesh.faces.size(); ++i) {
        const Primitive& f = d.mesh.faces[i];
        for (size_t k = 0; k < N; ++k) {
            const Vec n = w.gradients[i].normal[k];
            w.strain[f.a.id].average[k] += n;
            w.strain[f.b.id].average[k] += n;
            w.strain[f.c.id].average[k] += n;
        }
    }
    for (size_t i = 0; i < d.bodies.size(); ++i) {
        const double inv = d.bodies[i].inverseValence;
        for (size_t k = 0; k < N; ++k)
            w.strain[i].average[k] = w.strain[i].average[k] * inv;
    }
}

int smooth(Domain& d, double h, double& potential) {
    for (Body& b : d.bodies) {
        b.v += (.5 * h / b.mass) * b.force;
        b.x += h * b.v;
    }
    const int rc = elastic(d, potential);
    if (rc != THIN_OK)
        return rc;
    for (Body& b : d.bodies)
        b.v += (.5 * h / b.mass) * b.force;
    return THIN_OK;
}

double kinetic(const Domain& d) {
    double energy = 0.;
    for (const Body& b : d.bodies)
        energy += b.mass * length2(b.v);
    return .5 * energy;
}
} // namespace

int elastic(Domain& d, double& potential) {
    Workspace& w = d.work;
    potential = 0.;
    for (Body& b : d.bodies)
        b.force = {};
    for (size_t i = 0; i < d.mesh.faces.size(); ++i) {
        const Edges u = tangents(shape<false>(d, i), d.mesh.rest[i]);
        w.gradients[i].tangentA = u.a;
        w.gradients[i].tangentB = u.b;
        w.gradients[i].normal[0] = cross(u.a, u.b);
    }
    average<1>(d);
    double smallest = 1.;
    for (size_t i = 0; i < d.mesh.faces.size(); ++i) {
        const Primitive& f = d.mesh.faces[i];
        const Rest& r = d.mesh.rest[i];
        const FaceWork& q = w.gradients[i];
        const Vec n = q.normal[0];
        const double area = length(n);
        smallest = std::min(smallest, area);
        const double j = std::max(area, 1.e-20);
        const double trace = length2(q.tangentA) + length2(q.tangentB);
        const double measure = trace - 2. - 2. * std::log(j);
        potential += .5 * r.area * (d.shear * measure + d.bulk * (j - 1.) * (j - 1.));
        Vec derivative = r.area * ((d.bulk * (j - 1.) - d.shear / j) / j) * n;
        for (const Vertex v : {f.a, f.b, f.c}) {
            const Vec residual = n - w.strain[v.id].average[0];
            const double b = d.bend * d.bodies[v.id].inverseValence;
            derivative += b * residual;
            potential += .5 * b * length2(residual);
        }
        const Vec u = d.shear * r.area * q.tangentA + cross(q.tangentB, derivative);
        const Vec v = d.shear * r.area * q.tangentB + cross(derivative, q.tangentA);
        const Vec first = r.invLength * u + r.skew * v;
        const Vec second = r.altitude * v;
        d.bodies[f.a.id].force += first + second;
        d.bodies[f.b.id].force -= first;
        d.bodies[f.c.id].force -= second;
    }
    if (!(smallest > 1.e-10 && std::isfinite(potential)))
        return THIN_RANGE;
    return THIN_OK;
}

// For the chord F+sH, the transported area vector is exactly
// n0+s*n1+s^2*n2. One norm bound controls the whole interval.
double capacity(Domain& d) {
    Workspace& w = d.work;
    double fall = 1.;
    for (size_t i = 0; i < d.mesh.faces.size(); ++i) {
        FaceWork& z = w.gradients[i];
        const Edges a = tangents(shape<true>(d, i), d.mesh.rest[i]);
        z.normal[1] = cross(a.a, z.tangentB) + cross(z.tangentA, a.b);
        z.normal[2] = cross(a.a, a.b);
        z.tangentA = a.a;
        z.tangentB = a.b;
        const Vec n = z.normal[0];
        const double u = std::max(0., -dot(n, z.normal[1]));
        const double v = std::max(0., -dot(n, z.normal[2]));
        fall = std::max(fall, 2. * (u + v) / length2(n));
    }
    const double limit = 1. / fall;
    average<3>(d);
    double bound = 0.;
    for (size_t i = 0; i < d.mesh.faces.size(); ++i) {
        const Primitive& f = d.mesh.faces[i];
        const FaceWork& z = w.gradients[i];
        const std::array<Vec, 3>& n = z.normal;
        const double j = length(n[0]);
        const double p = dot(n[0], n[1]) / j;
        const double q = dot(n[0], n[2]) / j;
        const double reach = length(n[1]) + limit * length(n[2]);
        const double floor = j - limit * (std::max(0., -p) + std::max(0., -q));
        const double upper = q + .5 * reach * reach / j;
        const double shift = std::min(reach, std::abs(p) + limit * std::max(std::abs(q), std::abs(upper)));
        const double first = d.bulk * (j - 1.) - d.shear / j;
        const double second = d.bulk + d.shear / (floor * floor);
        const double stretch = d.shear * (length2(z.tangentA) + length2(z.tangentB));
        bound += d.mesh.rest[i].area *
                 (stretch + 2. * std::max(first * q, first * upper) + second * shift * shift);
        for (const Vertex v : {f.a, f.b, f.c}) {
            const std::array<Vec, 3>& mean = w.strain[v.id].average;
            const Vec a = n[0] - mean[0], b = n[1] - mean[1], c = n[2] - mean[2];
            const double swing = length(b) + limit * length(c);
            bound += d.bend * d.bodies[v.id].inverseValence * (2. * dot(a, c) + swing * swing);
        }
    }
    double gain = 0.;
    for (size_t i = 0; i < w.live; ++i) {
        const Key v = w.responding[i].id;
        gain += d.bodies[v].mass * length2(w.inertia[v].deltaV);
    }
    if (gain == 0.)
        return 1.;
    const double fraction = gain / (gain + std::max(bound, 0.));
    return std::min(limit, fraction);
}

int advance(Domain& d, bool material) {
    const double h = d.config.step;
    double energy = 0.;
    d.stats.initial = kinetic(d);
    if (material) {
        int status = elastic(d, energy);
        if (status != THIN_OK)
            return status;
        d.stats.initial += energy;
        status = smooth(d, .5 * h, energy);
        if (status != THIN_OK)
            return status;
    }
    const double epoch = material ? .5 : 0.;
    Workspace& w = d.work;
    for (size_t i = 0; i < d.bodies.size(); ++i) {
        const Body& node = d.bodies[i];
        const Vec delta = h * node.v;
        w.motion[i] = {node.x - epoch * delta, delta};
    }
    const int code = measure(d);
    if (code != THIN_OK)
        return code;
    response(d, epoch);
    d.stats.fraction = 1.;
    if (w.live != 0) {
        const double fraction = material ? capacity(d) : 1.;
        d.stats.fraction = fraction;
        d.stats.lower_loss = fraction * d.stats.loss;
        const double before = kinetic(d) + energy;
        for (size_t i = 0; i < w.live; ++i) {
            const Key id = w.responding[i].id;
            const Inertia& z = w.inertia[id];
            d.bodies[id].x += fraction * z.deltaX;
            d.bodies[id].v += fraction * z.deltaV;
            d.stats.amplitude = std::max(d.stats.amplitude, fraction * length(z.deltaV));
        }
        if (material) {
            const int status = elastic(d, energy);
            if (status != THIN_OK)
                return status;
        }
        d.stats.loss = before - (kinetic(d) + energy);
    }
    if (material) {
        const int status = smooth(d, .5 * h, energy);
        if (status != THIN_OK)
            return status;
    } else {
        for (Body& b : d.bodies)
            b.x += h * b.v;
    }
    d.stats.final = kinetic(d) + energy;
    return THIN_OK;
}
} // namespace thin
