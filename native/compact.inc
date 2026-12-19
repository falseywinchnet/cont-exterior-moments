// A line is (u,m) with m = a x b. The Gram contraction uses two
// symmetric 3 by 3 blocks and one full 3 by 3 cross moment. Store
// only 6+6+8 coefficients when the zero trace identity is enabled.
inline void square3(Tensor& z, size_t at, Vec u) {
    z.a[at] += u.x * u.x;
    z.a[at + 1] += u.x * u.y;
    z.a[at + 2] += u.x * u.z;
    z.a[at + 3] += u.y * u.y;
    z.a[at + 4] += u.y * u.z;
    z.a[at + 5] += u.z * u.z;
}
inline Vec act3(const Tensor& z, size_t at, Vec u) {
    const Symmetric m{z.a[at], z.a[at + 1], z.a[at + 2], z.a[at + 3], z.a[at + 4], z.a[at + 5]};
    return m.times(u);
}
void lineMoments(Domain& d) {
    Workspace& w = d.work;
    std::fill_n(w.tensors.begin(), w.stampCount + 1, Tensor{});
    for (size_t i = 0; i < w.stored; ++i) {
        const Stencil& q = w.stencil[i];
        const Primitive e = d.mesh.edges[q.source];
        const Vec o = w.sites[q.site.id].origin;
        const Vec a = w.motion[e.a.id].start - o, b = w.motion[e.b.id].start - o;
        const Vec u = b - a, m = cross(a, b);
        Tensor& z = w.tensors[q.site.id];
        square3(z, 0, m);
        square3(z, 6, u);
        z.a[12] += m.x * u.x;
        z.a[13] += m.x * u.y;
        z.a[14] += m.x * u.z;
        z.a[15] += m.y * u.x;
        z.a[16] += m.y * u.y;
        z.a[17] += m.y * u.z;
        z.a[18] += m.z * u.x;
        z.a[19] += m.z * u.y;
#ifndef CONT_PACKED
        z.a[20] += m.z * u.z;
#endif
    }
}

void lineSignals(Domain& d) {
    Workspace& w = d.work;
    for (size_t i = 0; i < w.stored; ++i) {
        const Stencil& q = w.stencil[i];
        Sample& s = w.sites[q.site.id];
        const Primitive e = d.mesh.edges[q.source];
        const Tensor& z = w.tensors[q.site.id];
        const Motion& p = w.motion[e.a.id];
        const Motion& r = w.motion[e.b.id];
        const Vec a = p.start - s.origin, b = r.start - s.origin;
        const Vec u = b - a, m = cross(a, b);
        const Vec c0{z.a[12], z.a[13], z.a[14]};
        const Vec c1{z.a[15], z.a[16], z.a[17]};
#if defined(CONT_PACKED)
        const Vec c2{z.a[18], z.a[19], -z.a[12] - z.a[16]};
#else
        const Vec c2{z.a[18], z.a[19], z.a[20]};
#endif
        const Vec left = act3(z, 0, u) + Vec{dot(c0, m), dot(c1, m), dot(c2, m)};
        const Vec axis = act3(z, 6, m) + u.x * c0 + u.y * c1 + u.z * c2;
        const Vec totalForce = 2. * cross(u, axis);
        const Vec second = 2. * (left + cross(axis, a));
        const double magnitude = length(totalForce);
        const Vec dir = totalForce / std::max(magnitude, 1.e-36);
        const Vec translation = p.delta + r.delta;
        const double height = dot(second, dir);
        const Vec slope = 2. * cross(dir, axis);
        Contribution& c = w.records[i];
        c.value.a = dir;
        c.value.b = slope;
        c.value.c = {height, dot(slope, translation), magnitude};
        const double r2 = std::max({length2(a), length2(b), length2(a + p.delta), length2(b + r.delta)});
        s.rightLow += r2;
        s.rightHigh += r2 * r2;
        s.a += dot(u, left) + dot(m, axis);
        s.b += dot(totalForce, p.delta) + dot(second, r.delta - p.delta);
        s.mean += magnitude * translation;
        s.strength += .5 * magnitude;
    }
    for (size_t j = 1; j <= w.stampCount; ++j) {
        Sample& s = w.sites[j];
        s.b += s.a;
        s.drift = s.mean / std::max(2. * s.strength, 1.e-100);
        s.mean = {};
    }
}

void lineFootprint(Domain& d) {
    Workspace& w = d.work;
    const double inverse = 1. / (d.config.gap * d.config.gap);
    for (size_t i = 0; i < w.stored; ++i) {
        const Stencil& q = w.stencil[i];
        const Primitive& e = d.mesh.edges[q.source];
        Sample& s = w.sites[q.site.id];
        Contribution& r = w.records[i];
        const Vec measure = r.value.c;
        const Vec direction = r.value.a;
        const double magnitude = measure.z;
        const double travel = s.time * (measure.y - dot(r.value.b, s.drift));
        const double bary = (measure.x + travel) / std::max(magnitude, 1.e-36);
        const double end = unit(bary);
        const Motion& a = w.motion[e.a.id];
        const Motion& b = w.motion[e.b.id];
        const Vec axis = b.start - a.start + s.time * (b.delta - a.delta);
        const double miss = bary - end;
        const double level = 1. - inverse * (miss * miss) * length2(axis);
        const double load = magnitude * std::sqrt(std::max(0., level));
        r.value.b = {(1. - end) * load, end * load, 0.};
        s.mean += load * direction;
        s.sum += load;
        s.strength += .5 * magnitude;
    }
}
