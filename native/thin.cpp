#include "work.hpp"
#include <memory>
#include <new>

namespace {
using namespace thin;
constexpr size_t maxNodes = 200000;
constexpr size_t maxPrimitives = 1200000;
constexpr size_t maxBytes = size_t{1536} * 1024 * 1024;
constexpr size_t maxSlots = 100000000;

template <typename Item> bool addStorage(std::vector<Item>& v, size_t count, size_t& bytes) {
    if (count > (maxBytes - bytes) / sizeof(Item))
        return false;
    bytes += count * sizeof(Item);
    v.resize(count);
    return true;
}

bool allocate(Domain& d, const ThinMesh& mesh, const ThinCapacity& cap) {
    if (mesh.nodes == 0 || mesh.nodes > maxNodes || mesh.faces > maxPrimitives ||
        mesh.edges > maxPrimitives || mesh.rim > maxPrimitives)
        return false;
    for (size_t s : {cap.voxels, cap.sites, cap.emissions, cap.forces})
        if (!s || s > maxSlots)
            return false;
    size_t bytes = sizeof(ThinPlan);
    Workspace& w = d.work;
    if (!addStorage(d.bodies, mesh.nodes, bytes) || !addStorage(w.inertia, mesh.nodes, bytes) ||
        !addStorage(w.motion, mesh.nodes, bytes) || !addStorage(w.image, mesh.nodes, bytes) ||
        !addStorage(w.strain, mesh.nodes, bytes) || !addStorage(w.responding, mesh.nodes, bytes))
        return false;
    if (!addStorage(d.mesh.faces, mesh.faces, bytes) || !addStorage(d.mesh.edges, mesh.edges, bytes) ||
        !addStorage(d.mesh.rim, mesh.rim, bytes) || !addStorage(d.mesh.rest, mesh.faces, bytes) ||
        !addStorage(w.gradients, mesh.faces, bytes))
        return false;
    if (!addStorage(w.page, cap.voxels, bytes) || !addStorage(w.sites, cap.sites + 1, bytes) ||
        !addStorage(w.tensors, cap.sites + 1, bytes) || !addStorage(w.stencil, cap.emissions, bytes) ||
        !addStorage(w.records, cap.emissions, bytes) || !addStorage(w.charges, cap.forces, bytes) ||
        !addStorage(w.pressure, cap.forces, bytes))
        return false;
    d.stats.byte_capacity = bytes;
    return true;
}

bool segments(std::span<Primitive> out, const Key* source, size_t n) {
    if (out.empty())
        return true;
    if (!source)
        return false;
    const std::span<const Key> ids(source, 2 * out.size());
    for (size_t i = 0; i < out.size(); ++i) {
        const Key a = ids[2 * i], b = ids[2 * i + 1];
        if (a >= n || b >= n || a == b)
            return false;
        out[i] = {{a}, {b}, {b}};
    }
    return true;
}

bool parse(Domain& d, const ThinMesh& mesh) {
    if (!mesh.mass || !mesh.rest || (!mesh.face_ids && mesh.faces))
        return false;
    if (!(mesh.shear >= 0. && mesh.bulk >= 0. && mesh.bend >= 0. &&
          mesh.shear + mesh.bulk + mesh.bend <= 1.e8))
        return false;
    d.shear = mesh.shear;
    d.bulk = mesh.bulk;
    d.bend = mesh.bend;
    const std::span<const double> rest(mesh.rest, 3 * mesh.nodes);
    const std::span<const double> mass(mesh.mass, mesh.nodes);
    for (size_t i = 0; i < mesh.nodes; ++i) {
        if (!(mass[i] >= 1.e-12 && mass[i] <= 1.e10 && bounded(read(rest, i), 1.e5)))
            return false;
        d.bodies[i].mass = mass[i];
    }
    if (!segments(d.mesh.edges, mesh.edge_ids, mesh.nodes) || !segments(d.mesh.rim, mesh.rim_ids, mesh.nodes))
        return false;
    if (!mesh.faces)
        return true;
    const std::span<const Key> ids(mesh.face_ids, 3 * mesh.faces);
    for (size_t i = 0; i < mesh.faces; ++i) {
        const Key a = ids[3 * i], b = ids[3 * i + 1], c = ids[3 * i + 2];
        if (a >= mesh.nodes || b >= mesh.nodes || c >= mesh.nodes)
            return false;
        const Vec p = read(rest, a);
        const Vec u = read(rest, b) - p, v = read(rest, c) - p;
        const double x = length(u), j = length(cross(u, v));
        if (!(j > 1.e-12 && x > 1.e-10))
            return false;
        d.mesh.faces[i] = {{a}, {b}, {c}};
        d.mesh.rest[i] = {1. / x, -dot(u, v) / (x * j), x / j, .5 * j};
        d.bodies[a].inverseValence += 1.;
        d.bodies[b].inverseValence += 1.;
        d.bodies[c].inverseValence += 1.;
    }
    for (Body& b : d.bodies) {
        if (b.inverseValence > 0.)
            b.inverseValence = 1. / b.inverseValence;
    }
    return true;
}

bool valid(const ThinConfig& c) {
    if (!(c.pitch >= 1.e-7 && c.pitch <= 1.e5 && c.gap >= 1.e-12 && c.gap <= 1.e4 && c.step > 0. &&
          c.step <= 1000. && c.restitution >= 0. && c.restitution <= 1. && c.span <= 1 && c.chart <= 1 &&
          c.channels > 0 && c.channels <= THIN_ALL))
        return false;
    for (double f : c.phase)
        if (!(f >= 0. && f < 1.))
            return false;
    return true;
}

int submit(ThinPlan* plan, const ThinConfig* config, size_t n, const double* x, const double* v, double* y,
           double* w, ThinStats* result, bool material) {
    if (!plan || !config || !x || !v || !y || !w || !result || !valid(*config))
        return THIN_ARGUMENT;
    Domain& d = (*plan).domain;
    if (d.bodies.size() != n)
        return THIN_ARGUMENT;
    const std::span<const double> pos(x, 3 * n), vel(v, 3 * n);
    for (size_t i = 0; i < n; ++i) {
        Body& b = d.bodies[i];
        b.x = read(pos, i);
        b.v = read(vel, i);
        b.force = {};
        if (!bounded(b.x, 1.e5) || !bounded(b.v, 1.e5))
            return THIN_RANGE;
    }
    d.config = *config;
    const size_t bytes = d.stats.byte_capacity;
    d.stats = {};
    d.stats.byte_capacity = bytes;
    const int code = advance(d, material);
    if (code != THIN_OK)
        return code;
    Vec linear{}, angular{}, center{};
    for (size_t i = 0; i < n; ++i) {
        const Body& b = d.bodies[i];
        if (!bounded(b.x, 1.e6) || !bounded(b.v, 1.e6))
            return THIN_RANGE;
        const Vec a = read(pos, i), u = read(vel, i);
        linear += b.mass * (b.v - u);
        angular += b.mass * (cross(b.x, b.v) - cross(a, u));
        center += b.mass * (b.x - a - d.config.step * u);
    }
    d.stats.momentum = length(linear);
    d.stats.angular = length(angular);
    d.stats.center = length(center);
    if (!std::isfinite(d.stats.initial + d.stats.final + d.stats.loss + d.stats.lower_loss))
        return THIN_RANGE;
    const std::span<double> output(y, 3 * n), rate(w, 3 * n);
    for (size_t i = 0; i < n; ++i) {
        write(output, i, d.bodies[i].x);
        write(rate, i, d.bodies[i].v);
    }
    *result = d.stats;
    return THIN_OK;
}
} // namespace

extern "C" ThinPlan* thin_create(const ThinMesh* mesh, const ThinCapacity* capacity) {
    if (!mesh || !capacity)
        return nullptr;
    try {
        std::unique_ptr<ThinPlan> plan = std::make_unique<ThinPlan>();
        Domain& d = (*plan).domain;
        if (!allocate(d, *mesh, *capacity) || !parse(d, *mesh))
            return nullptr;
        return plan.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void thin_destroy(ThinPlan* plan) {
    delete plan;
}

extern "C" int thin_flight(ThinPlan* plan, const ThinConfig* config, size_t n, const double* x,
                           const double* v, double* y, double* w, ThinStats* stats) {
    try {
        return submit(plan, config, n, x, v, y, w, stats, false);
    } catch (...) {
        return THIN_MEMORY;
    }
}

extern "C" int thin_material(ThinPlan* plan, const ThinConfig* config, size_t n, const double* x,
                             const double* v, double* y, double* w, ThinStats* stats) {
    try {
        return submit(plan, config, n, x, v, y, w, stats, true);
    } catch (...) {
        return THIN_MEMORY;
    }
}
