// Tangent motion at a pressure site. The free velocity contracts the
// derivative of the same quadratic that supplies the normal impulse.
template <Basis B> void traction(Domain& d, Slice slice) {
    Workspace& w = d.work;
    for (size_t i = slice.begin; i < slice.end; ++i) {
        const Stencil& q = w.stencil[i];
        Sample& s = w.sites[q.site.id];
        Contribution& r = w.records[i];
        const Primitive e = address<B>(d, q.source);
        const Tangent u = positions<B>(w, e, s.origin, 0.);
        const Evaluation z = readout<B>(w.tensors[q.site.id], u, u);
        const Tangent g = z.gradient;
        r.value = g;
        r.carrier = z.carrier;
        const Vec a = w.motion[e.a.id].delta;
        const Vec b = w.motion[e.b.id].delta;
        const Vec c = w.motion[e.c.id].delta;
        Vec drift = a;
        if constexpr (B == Basis::plane)
            drift = (a + b + c) / 3.;
        if constexpr (B == Basis::line)
            drift = .5 * (a + b);
        const double magnitude = length(total(g));
        s.mean += magnitude * drift;
        s.strength += .5 * magnitude;
        s.a += z.measure;
        s.b += dot(g.a, a) + dot(g.b, b) + dot(g.c, c);
        roundoff<B>(s, u, positions<B>(w, e, s.origin, 1.));
    }
}

// Transport of the pressure foot. A common translation drops out.
// If both contributing pieces translate, the two tractions have
// equal magnitude, and twice the deviation gives the exact slip.
template <Basis B> void carry(Domain& d, Slice part) {
    Workspace& w = d.work;
    for (size_t i = part.begin; i < part.end; ++i) {
        const Stencil& q = w.stencil[i];
        const Sample& s = w.sites[q.site.id];
        Contribution& r = w.records[i];
        const Primitive e = address<B>(d, q.source);
        const Vec a = w.motion[e.a.id].delta;
        const Vec b = w.motion[e.b.id].delta;
        if constexpr (B == Basis::line) {
            const Vec relative = 2. * s.drift - (a + b);
            const Vec delta = (2. * s.time) * cross(relative, r.carrier);
            r.value.a -= delta;
            r.value.b += delta;
        } else {
            const Vec c = w.motion[e.c.id].delta;
            const Vec slip = (2. * s.time * r.carrier.x) * (s.drift - (a + b + c) / 3.);
            const Tangent initial = positions<B>(w, e, s.origin, 0.);
            const Vec left = cross(initial.c - initial.a, slip);
            const Vec right = cross(slip, initial.b - initial.a);
            r.value.a -= left + right;
            r.value.b += left;
            r.value.c += right;
        }
    }
}

template <Grade G> void tangentClock(Domain& d) {
    Workspace& w = d.work;
    for (size_t i = 1; i <= w.stampCount; ++i) {
        Sample& s = w.sites[i];
        s.b += s.a;
        s.drift = s.mean / std::max(2. * s.strength, 1.e-100);
        s.mean = {};
    }
    signedClock<G>(d);
}
