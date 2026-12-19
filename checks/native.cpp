#include "thin.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <vector>

namespace {
using Plan = std::unique_ptr<ThinPlan, decltype(&thin_destroy)>;
using Count = std::uint32_t;
constexpr size_t expected = 1536 + 96 + 256 + 192 + 108 + 32 + 64 * 42;

bool boundary() {
    const std::array<double, 6> x{0., 0., 0., 0., 0., .4};
    const std::array<double, 6> v{0., 0., 1., 0., 0., -1.};
    const std::array<double, 2> m{1., 1.};
    ThinMesh mesh{2, 0, 0, 0, nullptr, nullptr, nullptr, x.data(), m.data(), 0., 0., 0.};
    ThinCapacity cap{256, 256, 256, 256};
    ThinConfig c{.2, .03, .3, 1., {.25, .35, .75}, THIN_POINTS, 1, 1};
    ThinStats s{};
    std::array<double, 6> y{11., 12., 13., 14., 15., 16.}, w{1., 2., 3., 4., 5., 6.};
    const std::array<double, 6> first = y, second = w;
    Plan p(thin_create(&mesh, &cap), &thin_destroy);
    if (!p)
        return false;
    s.voxels = 48192;
    c.pitch = 1.e-6;
    if (thin_flight(p.get(), &c, 2, x.data(), v.data(), y.data(), w.data(), &s) != THIN_SIZE)
        return false;
    c.pitch = 0.;
    if (thin_material(p.get(), &c, 2, x.data(), v.data(), y.data(), w.data(), &s) != THIN_ARGUMENT)
        return false;
    c.pitch = .2;
    c.channels = 0;
    if (thin_flight(p.get(), &c, 2, x.data(), v.data(), y.data(), w.data(), &s) != THIN_ARGUMENT)
        return false;
    c.channels = THIN_POINTS;
    std::array<double, 6> z = x;
    z[3] = std::numeric_limits<double>::quiet_NaN();
    if (thin_flight(p.get(), &c, 2, z.data(), v.data(), y.data(), w.data(), &s) != THIN_RANGE)
        return false;
    if (thin_flight(p.get(), &c, 1, x.data(), v.data(), y.data(), w.data(), &s) != THIN_ARGUMENT)
        return false;
    if (s.voxels != 48192 || first != y || second != w)
        return false;
    if (thin_flight(p.get(), &c, 2, x.data(), v.data(), y.data(), w.data(), &s) != THIN_OK)
        return false;
    if (std::abs(w[2] + 1.) > 1.e-11 || std::abs(w[5] - 1.) > 1.e-11)
        return false;
    for (const unsigned entry : {0U, 1U, 2U}) {
        ThinCapacity tiny = cap;
        switch (entry) {
        case 0:
            tiny.sites = 1;
            break;
        case 1:
            tiny.emissions = 1;
            break;
        case 2:
            tiny.forces = 1;
            break;
        default:
            return false;
        }
        Plan small(thin_create(&mesh, &tiny), &thin_destroy);
        if (!small)
            return false;
        if (thin_flight(small.get(), &c, 2, x.data(), v.data(), y.data(), w.data(), &s) != THIN_SIZE)
            return false;
    }
    mesh.nodes = std::numeric_limits<size_t>::max();
    Plan huge(thin_create(&mesh, &cap), &thin_destroy);
    if (huge)
        return false;
    mesh.nodes = 2;
    const std::array<Count, 2> invalid{0, 2};
    mesh.edges = 1;
    mesh.edge_ids = invalid.data();
    Plan out(thin_create(&mesh, &cap), &thin_destroy);
    if (out)
        return false;
    if (thin_create(nullptr, &cap) != nullptr)
        return false;
    thin_destroy(nullptr);
    return true;
}

template <typename T> bool load(std::ifstream& in, std::span<T> output) {
    if (output.empty())
        return true;
    const std::streamsize bytes = static_cast<std::streamsize>(output.size_bytes());
    in.read(reinterpret_cast<char*>(output.data()), bytes);
    return in.good();
}
struct Storage {
    std::vector<Count> f, e, b;
    std::vector<double> rest, mass, x, v, y, w, position, velocity;
    size_t count{};
    double largest{}, imbalance{}, gain{};
};

bool replay(std::ifstream& in, Storage& box) {
    std::array<Count, 12> c{};
    if (!load<Count>(in, std::span<Count>(c).first(1)))
        return false;
    if (c[0] == 0)
        return box.count == expected && in.peek() == std::char_traits<char>::eof();
    if (!load<Count>(in, std::span<Count>(c).subspan(1)))
        return false;
    if (c[0] > 1024 || c[1] > 8192 || c[2] > 8192 || c[3] > 8192 || c[4] > 1)
        return false;
    for (size_t i = 5; i <= 8; ++i)
        if (c[i] > 3000000)
            return false;
    std::array<double, 10> a{};
    if (!load<double>(in, a))
        return false;
    const size_t n = c[0];
    box.f.resize(3 * c[1]);
    box.e.resize(2 * c[2]);
    box.b.resize(2 * c[3]);
    if (!load<Count>(in, box.f) || !load<Count>(in, box.e) || !load<Count>(in, box.b))
        return false;
    box.rest.resize(3 * n);
    box.mass.resize(n);
    if (!load<double>(in, box.rest) || !load<double>(in, box.mass))
        return false;
    box.x.resize(3 * n);
    box.v.resize(3 * n);
    box.y.resize(3 * n);
    box.w.resize(3 * n);
    if (!load<double>(in, box.x) || !load<double>(in, box.v) || !load<double>(in, box.y) ||
        !load<double>(in, box.w))
        return false;
    box.position.resize(3 * n);
    box.velocity.resize(3 * n);
    const ThinMesh mesh{
        n,    c[1], c[2], c[3], box.f.data(), box.e.data(), box.b.data(), box.rest.data(), box.mass.data(),
        a[0], a[1], a[2]};
    const ThinCapacity cap{c[5] + 2048U, c[6] + 512U, 2 * c[7] + 2048U, 2 * c[8] + 2048U};
    const ThinConfig settings{a[3], a[4], a[5], a[6], {a[7], a[8], a[9]}, c[9], c[10], c[11]};
    Plan plan(thin_create(&mesh, &cap), &thin_destroy);
    if (!plan)
        return false;
    ThinStats s{};
    const decltype(&thin_flight) op = c[4] ? &thin_material : &thin_flight;
    const int code = op(plan.get(), &settings, n, box.x.data(), box.v.data(), box.position.data(),
                        box.velocity.data(), &s);
    if (code != THIN_OK)
        return false;
    for (size_t j = 0; j < 3 * n; ++j) {
        const double dx = std::abs(box.y[j] - box.position[j]);
        const double dv = std::abs(box.w[j] - box.velocity[j]);
        if (!std::isfinite(dx + dv))
            return false;
        box.largest = std::max({box.largest, dx, dv});
    }
    const double err = std::max({s.angular, s.center, s.momentum});
    box.imbalance = std::max(box.imbalance, err);
    box.gain = std::max(box.gain, s.lower_loss - s.loss);
    ++box.count;
    return true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 || !boundary())
        return 1;
    std::ifstream stream(argv[1], std::ios::binary);
    if (!stream)
        return 2;
    Storage box{};
    for (size_t i = 0; i <= expected; ++i) {
        if (!replay(stream, box)) {
            std::fprintf(stderr, "Native replay failed at %zu\n", i);
            return 3;
        }
    }
    std::printf("%zu native calls, largest state difference %.12g, largest momentum error %.12g, largest "
                "positive loss-bound residual %.12g\n",
                box.count, box.largest, box.imbalance, box.gain);
    if (box.count != expected || box.imbalance > 1.e-7 || box.gain > 1.e-7 || box.largest > 1.e-6)
        return 4;
    return 0;
}
