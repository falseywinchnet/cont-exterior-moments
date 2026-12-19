#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace thin {
struct Vec {
    double x{}, y{}, z{};
    Vec& operator+=(Vec u) {
        x += u.x;
        y += u.y;
        z += u.z;
        return *this;
    }
    Vec& operator-=(Vec u) {
        x -= u.x;
        y -= u.y;
        z -= u.z;
        return *this;
    }
};
inline Vec operator+(Vec a, Vec b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec operator-(Vec a, Vec b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec operator-(Vec a) {
    return {-a.x, -a.y, -a.z};
}
inline Vec operator*(Vec a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}
inline Vec operator*(double s, Vec a) {
    return a * s;
}
inline Vec operator/(Vec a, double s) {
    return {a.x / s, a.y / s, a.z / s};
}
inline Vec product(Vec a, Vec b) {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
inline Vec minimum(Vec a, Vec b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline Vec maximum(Vec a, Vec b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
inline Vec absolute(Vec a) {
    return {std::abs(a.x), std::abs(a.y), std::abs(a.z)};
}
inline double dot(Vec a, Vec b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline double length2(Vec a) {
    return dot(a, a);
}
inline double length(Vec a) {
    return std::sqrt(length2(a));
}
inline Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double unit(double s) {
    return std::clamp(s, 0., 1.);
}
inline Vec read(std::span<const double> a, size_t i) {
    return {a[3 * i], a[3 * i + 1], a[3 * i + 2]};
}
inline void write(std::span<double> a, size_t i, Vec v) {
    a[3 * i] = v.x;
    a[3 * i + 1] = v.y;
    a[3 * i + 2] = v.z;
}
inline bool bounded(Vec a, double r) {
    return std::abs(a.x) <= r && std::abs(a.y) <= r && std::abs(a.z) <= r;
}

struct Symmetric {
    double xx{}, xy{}, xz{}, yy{}, yz{}, zz{};
    void add(Vec u, double s) {
        xx += s * u.x * u.x;
        xy += s * u.x * u.y;
        xz += s * u.x * u.z;
        yy += s * u.y * u.y;
        yz += s * u.y * u.z;
        zz += s * u.z * u.z;
    }
    Vec times(Vec u) const {
        return {xx * u.x + xy * u.y + xz * u.z, xy * u.x + yy * u.y + yz * u.z,
                xz * u.x + yz * u.y + zz * u.z};
    }
    Symmetric divided(double s) const { return {xx / s, xy / s, xz / s, yy / s, yz / s, zz / s}; }
};

// At most three independent directions at a material address. Pivoted
// Cholesky supplies the range without resolving a characteristic cubic.
inline Symmetric support(Symmetric a) {
    Symmetric p{};
    const double tol = (a.xx + a.yy + a.zz) * 1.e-9;
    for (size_t step = 0; step < 3; ++step) {
        const double pivot = std::max({a.xx, a.yy, a.zz});
        if (!(pivot > tol))
            break;
        Vec v{a.xy, a.yy, a.yz};
        if (pivot == a.xx)
            v = {a.xx, a.xy, a.xz};
        else if (pivot == a.zz)
            v = {a.xz, a.yz, a.zz};
        a.add(v, -1. / pivot);
        const Vec r = v - p.times(v);
        const double square = length2(r);
        if (!(square > tol * tol * 1.e-6))
            break;
        p.add(r, 1. / square);
    }
    return p;
}

// A rigid motion has six coordinates, with the first three translations.
using Six = std::array<double, 6>;
using Gram = std::array<Six, 6>;
inline Vec rigid(Vec x, const Six& a) {
    const Vec rotation = cross({a[3], a[4], a[5]}, x);
    return rotation + Vec{a[0], a[1], a[2]};
}
inline void addMoment(Six& out, Vec x, Vec impulse) {
    const Vec r = cross(x, impulse);
    out[0] += impulse.x;
    out[1] += impulse.y;
    out[2] += impulse.z;
    out[3] += r.x;
    out[4] += r.y;
    out[5] += r.z;
}
inline void addGram(Gram& out, Vec x, Symmetric a, double m) {
    const std::array<Vec, 6> g = {Vec{1., 0., 0.},    Vec{0., 1., 0.},    Vec{0., 0., 1.},
                                  Vec{0., -x.z, x.y}, Vec{x.z, 0., -x.x}, Vec{-x.y, x.x, 0.}};
    for (size_t i = 0; i < 6; ++i) {
        const Vec v = m * a.times(g[i]);
        for (size_t j = 0; j < 6; ++j)
            out[i][j] += dot(v, g[j]);
    }
}

// The right side belongs to the Gram range. Any solution gives the
// same projected field. At rank loss free coordinates stay zero.
inline Six solve(Gram a, Six b) {
    std::array<size_t, 6> index{};
    double scale = 0.;
    for (size_t i = 0; i < 6; ++i)
        scale = std::max(scale, a[i][i]);
    size_t rank = 0;
    for (size_t k = 0; k < 6; ++k) {
        size_t p = 0;
        for (size_t i = 1; i < 6; ++i)
            if (a[i][i] > a[p][p])
                p = i;
        const double diag = a[p][p];
        if (!(diag > 1.e-12 * scale))
            break;
        index[rank++] = p;
        for (size_t j = 0; j < 6; ++j)
            a[p][j] /= diag;
        b[p] /= diag;
        for (size_t i = 0; i < 6; ++i) {
            if (i == p)
                continue;
            const double coeff = a[i][p];
            for (size_t j = 0; j < 6; ++j)
                a[i][j] -= coeff * a[p][j];
            b[i] -= coeff * b[p];
        }
        for (size_t i = 0; i < 6; ++i)
            a[i][p] = 0.;
    }
    Six y{};
    for (size_t i = 0; i < rank; ++i)
        y[index[i]] = b[index[i]];
    return y;
}
} // namespace thin
