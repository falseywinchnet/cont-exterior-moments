// Exchange symmetry makes a lower-dimensional measurement possible.
// For S_ij = u_i.m_j + m_i.u_j and any time t,
//    sum S_ij S_ij(t) = 2 sum m_i(t) . sum S_ij u_j(t).
// The vector on the right is also the axis needed for translation.
inline void dyad(Tensor& m, size_t k, Vec a, Vec b) {
    m.a[k] += a.x * b.x;
    m.a[k + 1] += a.x * b.y;
    m.a[k + 2] += a.x * b.z;
    m.a[k + 3] += a.y * b.x;
    m.a[k + 4] += a.y * b.y;
    m.a[k + 5] += a.y * b.z;
    m.a[k + 6] += a.z * b.x;
    m.a[k + 7] += a.z * b.y;
    m.a[k + 8] += a.z * b.z;
}
inline Vec readBlock(const Tensor& z, size_t k, Vec a) {
    return {z.a[k] * a.x + z.a[k + 1] * a.y + z.a[k + 2] * a.z,
            z.a[k + 3] * a.x + z.a[k + 4] * a.y + z.a[k + 5] * a.z,
            z.a[k + 6] * a.x + z.a[k + 7] * a.y + z.a[k + 8] * a.z};
}
inline Vec initialAxis(const Tensor& z, Vec u, Vec m) {
    const Symmetric a{z.a[0], z.a[1], z.a[2], z.a[3], z.a[4], z.a[5]};
    const Vec c{z.a[6] * u.x + z.a[7] * u.y + z.a[8] * u.z, z.a[9] * u.x + z.a[10] * u.y + z.a[11] * u.z,
                z.a[12] * u.x + z.a[13] * u.y - (z.a[6] + z.a[10]) * u.z};
    return a.times(m) + c;
}

void axes(Domain& d) {
    Workspace& w = d.work;
    std::fill_n(w.tensors.begin(), w.stampCount + 1, Tensor{});
    for (size_t i = 0; i < w.stored; ++i) {
        const Stencil q = w.stencil[i];
        const Primitive e = d.mesh.edges[q.source];
        Tensor& z = w.tensors[q.site.id];
        const Motion& p = w.motion[e.a.id];
        const Motion& r = w.motion[e.b.id];
        const Vec o = w.sites[q.site.id].origin;
        const Vec a = p.start - o, b = r.start - o;
        const Vec u = b - a, m = cross(a, b);
        const Vec end = (b + r.delta) - (a + p.delta);
        z.a[0] += u.x * u.x;
        z.a[1] += u.x * u.y;
        z.a[2] += u.x * u.z;
        z.a[3] += u.y * u.y;
        z.a[4] += u.y * u.z;
        z.a[5] += u.z * u.z;
        z.a[6] += u.x * m.x;
        z.a[7] += u.x * m.y;
        z.a[8] += u.x * m.z;
        z.a[9] += u.y * m.x;
        z.a[10] += u.y * m.y;
        z.a[11] += u.y * m.z;
        z.a[12] += u.z * m.x;
        z.a[13] += u.z * m.y;
        dyad(z, 14, end, m);
        dyad(z, 23, end, u);
    }
    for (size_t i = 0; i < w.stored; ++i) {
        const Stencil q = w.stencil[i];
        Sample& s = w.sites[q.site.id];
        const Primitive e = d.mesh.edges[q.source];
        const Tensor& z = w.tensors[q.site.id];
        const Motion& p = w.motion[e.a.id];
        const Motion& r = w.motion[e.b.id];
        const Vec a = p.start - s.origin, b = r.start - s.origin;
        const Vec c = a + p.delta, f = b + r.delta;
        const Vec u = b - a, m = cross(a, b);
        const Vec first = initialAxis(z, u, m);
        const Vec last = readBlock(z, 14, u) + readBlock(z, 23, m);
        w.records[i].value.a = first;
        w.records[i].value.b = last;
        s.a += 2. * dot(first, m);
        s.b += 2. * dot(last, cross(c, f));
        s.strength += length(cross(u, first));
        const double r2 = std::max({length2(a), length2(b), length2(c), length2(f)});
        s.rightLow += r2;
        s.rightHigh += r2 * r2;
    }
}

// The tangent interpolates exactly. Only the quadratic moment of the
// second block still needs a spatial sum at the measured clock.
Slice movingMoments(Domain& d) {
    Workspace& w = d.work;
    size_t kept = 0;
    for (size_t i = 0; i < w.stored; ++i) {
        const Stencil q = w.stencil[i];
        const Sample& s = w.sites[q.site.id];
        const Tangent& p = w.records[i].value;
        const Vec axis = p.a + s.time * (p.b - p.a);
        w.records[kept].value.a = axis;
        w.stencil[kept] = q;
        kept += static_cast<size_t>(s.budget);
    }
    for (size_t i = 1; i <= w.stampCount; ++i)
        std::fill_n(w.tensors[i].a.begin(), 18, 0.);
    for (size_t i = 0; i < kept; ++i) {
        const Stencil q = w.stencil[i];
        const Primitive e = d.mesh.edges[q.source];
        const Sample& s = w.sites[q.site.id];
        Tensor& z = w.tensors[q.site.id];
        const Tangent start = positions<Basis::line>(w, e, s.origin, 0.);
        const Tangent now = positions<Basis::line>(w, e, s.origin, s.time);
        const Vec m = cross(now.a, now.b);
        dyad(z, 0, m, cross(start.a, start.b));
        dyad(z, 9, m, start.b - start.a);
    }
    const double inv = 1. / (d.config.gap * d.config.gap);
    for (size_t i = 0; i < kept; ++i) {
        const Stencil q = w.stencil[i];
        const Primitive e = d.mesh.edges[q.source];
        Sample& s = w.sites[q.site.id];
        const Tensor& z = w.tensors[q.site.id];
        const Tangent start = positions<Basis::line>(w, e, s.origin, 0.);
        const Tangent now = positions<Basis::line>(w, e, s.origin, s.time);
        const Vec v = readBlock(z, 0, start.b - start.a) + readBlock(z, 9, cross(start.a, start.b));
        const Vec axis = w.records[i].value.a;
        const Vec u = now.b - now.a;
        const Vec sum = 2. * cross(u, axis);
        const Vec atEnd = 2. * (v + cross(axis, now.a));
        const double mag = length(sum);
        const Vec direction = sum / std::max(mag, 1.e-36);
        const double b = dot(direction, atEnd) / std::max(mag, 1.e-36);
        const double end = unit(b);
        const double miss = b - end;
        const double weight = mag * std::sqrt(std::max(0., 1. - inv * length2(u) * (miss * miss)));
        w.records[i].value.a = direction;
        w.records[i].value.b = Vec{(1. - end) * weight, end * weight, 0.};
        s.mean += weight * direction;
        s.sum += weight;
        s.strength += .5 * mag;
    }
    return {0, kept};
}
