// At a site, T = sum J u(0) (J u(t))^T. With J exchanging the two
// three-vectors, E(t) is the Frobenius product <T, J T J>. This
// formula requires no return to the emitters to evaluate E(1).
inline double selfProduct(const Tensor& z) {
    double a = 0., b = 0.;
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            a += z.a[6 * i + j] * z.a[6 * (i + 3) + 3 + j];
            b += z.a[6 * i + j + 3] * z.a[6 * (i + 3) + j];
        }
    }
    return 2. * (a + b);
}

// The translational derivative of (b-a) . m + (a x b) . u is
// the cross product of the tangent and the second block of the dual.
void translation(Domain& d, Slice all) {
    Workspace& w = d.work;
    for (size_t i = all.begin; i < all.end; ++i) {
        const Stencil& q = w.stencil[i];
        const Primitive e = d.mesh.edges[q.source];
        Sample& s = w.sites[q.site.id];
        const Tangent start = positions<Basis::line>(w, e, s.origin, 0.);
        const Tangent end = positions<Basis::line>(w, e, s.origin, 1.);
        const Axis form = line(start);
        const Tensor& m = w.tensors[q.site.id];
        Vec r{};
        for (size_t j = 0; j < 6; ++j) {
            r.x += form[j] * m.a[6 * j + 3];
            r.y += form[j] * m.a[6 * j + 4];
            r.z += form[j] * m.a[6 * j + 5];
        }
        s.strength += length(cross(start.b - start.a, r));
        roundoff<Basis::line>(s, start, end);
    }
    for (size_t j = 1; j <= w.stampCount; ++j)
        w.sites[j].a = selfProduct(w.tensors[j]);
}

void exposures(Domain& d, Slice all) {
    Workspace& w = d.work;
    paint<Basis::line, Pass::start>(d, all);
    translation(d, all);
    paint<Basis::line, Pass::end>(d, all);
    for (size_t j = 1; j <= w.stampCount; ++j)
        w.sites[j].b = selfProduct(w.tensors[j]);
}

// The positive part is the constitutive support. Its zero differential
// has no contribution in the return. Keep the same material order.
Slice positivePart(Workspace& w, Slice all) {
    size_t kept = all.begin;
    for (size_t i = all.begin; i < all.end; ++i) {
        const Stencil q = w.stencil[i];
        w.stencil[kept] = q;
        kept += static_cast<size_t>(w.sites[q.site.id].budget);
    }
    return {all.begin, kept};
}
