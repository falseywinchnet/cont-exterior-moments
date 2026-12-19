#include "work.hpp"

namespace thin {
namespace {
constexpr Symmetric identity{1., 0., 0., 1., 0., 1.};

// Split each mass between its nonzero pressure coordinates. The storage
// ordering is the material traversal order, never a list per spatial site.
void split(Domain& d) {
    Workspace& w = d.work;
    std::fill(w.inertia.begin(), w.inertia.end(), Inertia{});
    const std::span<Part> charges(w.charges.data(), w.chargeCount);
    for (Part& p : charges) {
        Inertia& q = w.inertia[p.vertex.id];
        p.mass = length(p.g);
        q.density += p.mass;
        q.time += p.mass * w.pressure[p.site.id].time;
    }
    w.live = 0;
    for (Key i = 0; i < w.inertia.size(); ++i) {
        Inertia& q = w.inertia[i];
        if (q.density > 0.) {
            q.time /= q.density;
            w.responding[w.live++] = {i};
        }
    }
    for (Part& p : charges) {
        const Key i = p.vertex.id;
        p.mass *= d.bodies[i].mass / w.inertia[i].density;
        w.pressure[p.site.id].inertia += length2(p.g) / p.mass;
    }
}

struct Frame {
    Vec x, v, a;
    double mass{};
    Gram gram{};
};

Frame reference(Domain& d, double epoch) {
    Workspace& w = d.work;
    Frame r{};
    const std::span<const Vertex> live(w.responding.data(), w.live);
    double time = 0.;
    for (const Vertex vertex : live) {
        const Body& b = d.bodies[vertex.id];
        r.mass += b.mass;
        r.v += b.mass * b.v;
        r.a += b.force;
        time += b.mass * w.inertia[vertex.id].time;
    }
    r.v = r.v / r.mass;
    r.a = r.a / r.mass;
    d.stats.pressure_time = time / r.mass;
    for (const Vertex vertex : live) {
        const Body& b = d.bodies[vertex.id];
        Inertia& z = w.inertia[vertex.id];
        const double shift = d.config.step * (z.time - epoch);
        z.position = b.x + shift * (b.v - r.v);
        r.x += b.mass * z.position;
        z.u = b.v + shift * (b.force / b.mass - r.a);
    }
    r.x = r.x / r.mass;
    Six f{};
    for (const Vertex vertex : live) {
        const Body& b = d.bodies[vertex.id];
        Inertia& z = w.inertia[vertex.id];
        z.position -= r.x;
        addMoment(f, z.position, b.mass * z.u);
        addGram(r.gram, z.position, identity, b.mass);
    }
    const Six mode = solve(r.gram, f);
    for (const Vertex vertex : live) {
        Inertia& z = w.inertia[vertex.id];
        z.u -= rigid(z.position, mode);
    }
    return r;
}

void local(Workspace& w) {
    const std::span<const Part> charges(w.charges.data(), w.chargeCount);
    const std::span<Pressure> field(w.pressure.data(), w.channels);
    for (const Part& p : charges)
        w.pressure[p.site.id].signal += dot(p.g, w.inertia[p.vertex.id].u);
    for (Pressure& v : field)
        v.signal /= v.inertia;
    for (const Part& p : charges)
        w.inertia[p.vertex.id].response += p.g * w.pressure[p.site.id].signal;
}

// Normal covariance of the unresolved pressure only. A duplicated reading
// of one isolated impact has zero splitting variance.
void covariance(Domain& d) {
    Workspace& w = d.work;
    const std::span<const Part> charges(w.charges.data(), w.chargeCount);
    const std::span<Pressure> field(w.pressure.data(), w.channels);
    const std::span<const Vertex> live(w.responding.data(), w.live);
    for (const Vertex i : live) {
        Inertia& z = w.inertia[i.id];
        z.response = z.response / d.bodies[i.id].mass;
    }
    for (const Part& p : charges) {
        const Inertia& q = w.inertia[p.vertex.id];
        Pressure& v = w.pressure[p.site.id];
        const Vec incoming = p.g * (v.signal / p.mass);
        v.loss += p.mass * length2(incoming - q.response);
        v.energy += p.mass * (length2(incoming) + length2(q.u));
    }
    for (Pressure& v : field)
        v.loss *= static_cast<double>(v.loss > 1.e-22 * v.energy);
    for (const Part& p : charges) {
        Inertia& z = w.inertia[p.vertex.id];
        const double weight = w.pressure[p.site.id].loss * p.mass;
        z.normal.add(p.g, weight / length2(p.g));
        z.amount += weight;
    }
    for (const Vertex i : live) {
        Inertia& z = w.inertia[i.id];
        z.normal = z.normal.divided(std::max(z.amount, 1.e-100));
    }
    if (d.config.span != 0) {
        for (const Vertex i : live) {
            Inertia& z = w.inertia[i.id];
            z.normal = support(z.normal);
        }
    }
}

void projectedMode(Domain& d, const Gram& metric) {
    Workspace& w = d.work;
    const std::span<const Vertex> live(w.responding.data(), w.live);
    Gram normal{};
    Six rhs{};
    for (const Vertex vertex : live) {
        const double m = d.bodies[vertex.id].mass;
        Inertia& z = w.inertia[vertex.id];
        z.mode = z.normal.times(z.u);
        addGram(normal, z.position, z.normal, m);
        addMoment(rhs, z.position, m * z.mode);
    }
    const Six correction = solve(normal, rhs);
    Six residue{};
    for (const Vertex vertex : live) {
        const double m = d.bodies[vertex.id].mass;
        Inertia& z = w.inertia[vertex.id];
        z.mode -= z.normal.times(rigid(z.position, correction));
        addMoment(residue, z.position, m * z.mode);
    }
    const Six balance = solve(metric, residue);
    for (const Vertex vertex : live) {
        Inertia& z = w.inertia[vertex.id];
        z.mode -= rigid(z.position, balance);
    }
}

void complete(Domain& d, const Gram& metric) {
    Workspace& w = d.work;
    const std::span<const Part> charges(w.charges.data(), w.chargeCount);
    const std::span<Pressure> field(w.pressure.data(), w.channels);
    const std::span<const Vertex> live(w.responding.data(), w.live);
    for (const Part& p : charges)
        w.pressure[p.site.id].second += dot(p.g, w.inertia[p.vertex.id].mode);
    for (Pressure& v : field)
        v.second /= v.inertia;
    double numerator = 0., denominator = 0., energy = 0.;
    for (const Part& p : charges) {
        const Pressure& v = w.pressure[p.site.id];
        Inertia& q = w.inertia[p.vertex.id];
        const Vec a = q.mode - p.g * (v.second / p.mass);
        const Vec b = q.u - p.g * (v.signal / p.mass);
        numerator += p.mass * dot(a, b);
        denominator += p.mass * length2(a);
        energy += p.mass * length2(q.u);
        q.returned += p.g * v.second;
    }
    double alpha = 0.;
    if (denominator > 1.e-23 * energy)
        alpha = numerator / denominator;
    Six rhs{};
    for (const Vertex vertex : live) {
        Inertia& z = w.inertia[vertex.id];
        const double m = d.bodies[vertex.id].mass;
        z.response += alpha * (z.mode - z.returned / m);
        addMoment(rhs, z.position, m * z.response);
    }
    const Six correction = solve(metric, rhs);
    for (const Vertex vertex : live) {
        Inertia& z = w.inertia[vertex.id];
        z.response -= rigid(z.position, correction);
    }
}
} // namespace

void response(Domain& d, double epoch) {
    Workspace& w = d.work;
    split(d);
    if (!w.live)
        return;
    const Frame f = reference(d, epoch);
    local(w);
    covariance(d);
    projectedMode(d, f.gram);
    complete(d, f.gram);

    const std::span<const Vertex> live(w.responding.data(), w.live);
    Vec drift{};
    for (const Vertex vertex : live) {
        const Body& b = d.bodies[vertex.id];
        Inertia& z = w.inertia[vertex.id];
        z.deltaV = -(1. + d.config.restitution) * z.response;
        z.deltaX = d.config.step * (1. - z.time) * z.deltaV;
        drift += b.mass * z.deltaX;
        const double shift = d.config.step * (z.time - epoch);
        const Vec incoming = b.v + shift * (b.force / b.mass - f.a);
        d.stats.loss -= b.mass * dot(z.deltaV, incoming + .5 * z.deltaV);
    }
    drift = drift / f.mass;
    const double span = d.config.step * (1. - epoch);
    for (const Vertex vertex : live) {
        Inertia& z = w.inertia[vertex.id];
        z.deltaX -= drift + span * z.deltaV;
    }
}
} // namespace thin
