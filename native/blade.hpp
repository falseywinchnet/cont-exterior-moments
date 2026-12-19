#pragma once
#include "work.hpp"

namespace thin {
enum class Basis { point, plane, rim, line };
enum class Pass { start, end, reverse, early, late };
using Form = std::array<double, 4>;
using Axis = std::array<double, 6>;
using PlaneMap = std::array<Vec, 4>;

inline Form point(Vec x) {
    return {x.x, x.y, x.z, 1.};
}
inline Form plane(Tangent z) {
    const Vec n = cross(z.b - z.a, z.c - z.a);
    return {n.x, n.y, n.z, -dot(n, z.a)};
}
inline Axis line(Tangent z) {
    const Vec u = z.b - z.a;
    const Vec m = cross(z.a, z.b);
    return {u.x, u.y, u.z, m.x, m.y, m.z};
}
inline Axis conjugate(Axis z) {
    return {z[3], z[4], z[5], z[0], z[1], z[2]};
}
inline PlaneMap normalMap(Tangent z) {
    const Vec e = z.b - z.a;
    return {Vec{0., -e.z, e.y}, Vec{e.z, 0., -e.x}, Vec{-e.y, e.x, 0.}, -cross(z.a, z.b)};
}

template <size_t N>
inline void add(Tensor& moment, const std::array<double, N>& left, const std::array<double, N>& right) {
    for (size_t i = 0; i < N; ++i)
        for (size_t j = 0; j < N; ++j)
            moment.a[i * N + j] += left[i] * right[j];
}

template <Basis B> inline void deposit(Tensor& m, Tangent first, Tangent last) {
    if constexpr (B == Basis::point)
        add(m, point(first.a), point(last.a));
    if constexpr (B == Basis::plane)
        add(m, plane(first), plane(last));
    if constexpr (B == Basis::line)
        add(m, conjugate(line(first)), conjugate(line(last)));
    if constexpr (B == Basis::rim) {
        const PlaneMap a = normalMap(first), b = normalMap(last);
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 4; ++j)
                m.a[4 * i + j] += dot(a[i], b[j]);
    }
}

template <size_t N>
inline std::array<double, N> action(const std::array<double, N>& input, const Tensor& moment) {
    std::array<double, N> out{};
    for (size_t i = 0; i < N; ++i)
        for (size_t j = 0; j < N; ++j)
            out[j] += input[i] * moment.a[i * N + j];
    return out;
}

struct Evaluation {
    double measure{};
    Tangent gradient{};
    Vec carrier{};
};

template <Basis B> inline Evaluation readout(const Tensor& m, Tangent first, Tangent last) {
    if constexpr (B == Basis::point) {
        const Form z = action(point(first.a), m);
        const Vec g{z[0], z[1], z[2]};
        const double value = dot(g, last.a) + z[3];
        return {value, {g, {}, {}}};
    }
    if constexpr (B == Basis::plane) {
        const Form z = action(plane(first), m);
        const Vec off = Vec{z[0], z[1], z[2]} - z[3] * last.a;
        const Vec u = last.b - last.a, v = last.c - last.a;
        const Vec b = cross(v, off);
        const Vec c = cross(off, u);
        const Vec a = -z[3] * cross(u, v) - b - c;
        return {0., {a, b, c}, {z[3], 0., 0.}};
    }
    if constexpr (B == Basis::rim) {
        const PlaneMap a = normalMap(first);
        PlaneMap q{};
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 4; ++j)
                q[j] += a[i] * m.a[4 * i + j];
        const Vec moment{q[1].z - q[2].y, q[2].x - q[0].z, q[0].y - q[1].x};
        const Vec g = moment - cross(last.b, q[3]);
        const Vec h = cross(last.a, q[3]) - moment;
        return {0., {g, h, {}}};
    }
    if constexpr (B == Basis::line) {
        const Axis z = action(line(first), m);
        const Vec u{z[0], z[1], z[2]};
        const Vec r{z[3], z[4], z[5]};
        const Vec a = 2. * (cross(last.b, r) - u);
        const Vec b = 2. * (u + cross(r, last.a));
        const double value = dot(last.b - last.a, u) + dot(cross(last.a, last.b), r);
        return {value, {a, b, {}}, r};
    }
}

template <Basis B> inline Primitive address(const Domain& d, Key id) {
    if constexpr (B == Basis::point)
        return {{id}, {id}, {id}};
    if constexpr (B == Basis::plane)
        return d.mesh.faces[id];
    if constexpr (B == Basis::rim)
        return d.mesh.rim[id];
    if constexpr (B == Basis::line)
        return d.mesh.edges[id];
}

template <Basis B> inline Tangent positions(const Workspace& w, const Primitive& e, Vec origin, double t) {
    const Motion& a = w.motion[e.a.id];
    Tangent result{};
    result.a = a.start - origin + t * a.delta;
    if constexpr (B != Basis::point) {
        const Motion& b = w.motion[e.b.id];
        result.b = b.start - origin + t * b.delta;
    }
    if constexpr (B == Basis::plane) {
        const Motion& c = w.motion[e.c.id];
        result.c = c.start - origin + t * c.delta;
    }
    return result;
}

inline Tangent scale(Tangent a, double u) {
    return {u * a.a, u * a.b, u * a.c};
}
inline Vec total(Tangent a) {
    return a.a + a.b + a.c;
}
inline double radius2(Tangent p) {
    return std::max({length2(p.a), length2(p.b), length2(p.c)});
}

template <Pass P> inline double epoch(const Sample& s) {
    if constexpr (P == Pass::start || P == Pass::reverse)
        return 0.;
    if constexpr (P == Pass::end)
        return 1.;
    return s.time;
}
template <Pass P> constexpr double tag() {
    if constexpr (P == Pass::reverse || P == Pass::late)
        return 1.;
    return 0.;
}
} // namespace thin
