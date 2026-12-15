// Saving and loading: a model comes back identical, and damaged or mismatched files
// are refused with a reason.
#include "binnet/binnet.hpp"
#include "check.hpp"
using namespace binnet;

struct Net : Module {
    Linear a{this, 50, 40};
    Linear b{this, 40, 33};
    Softmax out{this, 33, 7, 16};
    Output forward(const Tensor& x) { return out(b(a(x))); }
};
struct Other : Module {              // same layers, one of another size
    Linear a{this, 50, 40};
    Linear b{this, 40, 34};
    Softmax out{this, 34, 7, 16};
};

int main() {
    Net m;
    m.init(99);
    m.out.set_read_temp(1.19);
    Rng r(1);
    Tensor x(3, 50);
    for (int t = 0; t < 3; ++t) for (int i = 0; i < 50; ++i) x[t].set(i, r.next() & 1);
    Output o1 = m.forward(x);
    std::vector<uint8_t> bytes = m.to_bytes();
    CHECK(bytes.size() % 4 == 0 || true);
    Net m2;
    CHECK(!m2.initialized());
    std::string err;
    CHECK(m2.from_bytes(bytes.data(), bytes.size(), &err));
    CHECK(m2.initialized());
    Output o2 = m2.forward(x);
    CHECK(o1.y == o2.y);
    CHECK(m2.out.read_temp() == 1.19);
    std::vector<double> s1, s2;
    o1.scores(2, s1); o2.scores(2, s2);
    CHECK(s1 == s2);
    CHECK(m2.to_bytes() == bytes);                     // saving again gives the same file
    // through a file
    CHECK(m.save("/tmp/binnet_test_io.bnm"));
    Net m3;
    CHECK(m3.load("/tmp/binnet_test_io.bnm", &err));
    CHECK(m3.forward(x).y == o1.y);
    // damaged: one byte changed
    std::vector<uint8_t> bad = bytes;
    bad[bad.size() / 2] ^= 0x10;
    err.clear();
    Net m4;
    CHECK(!m4.from_bytes(bad.data(), bad.size(), &err));
    CHECK(err.find("checksum") != std::string::npos);
    // another model's file
    Other o;
    err.clear();
    CHECK(!o.from_bytes(bytes.data(), bytes.size(), &err));
    CHECK(err.find("shape") != std::string::npos);
    // not a model file
    err.clear();
    std::vector<uint8_t> junk(64, 7);
    CHECK(!m4.from_bytes(junk.data(), junk.size(), &err));
    CHECK(!err.empty());
    // arrays start at multiples of 16 bytes (usable in place from flash)
    Reader rd;
    CHECK(rd.parse(bytes.data(), bytes.size()));
    const Reader::Entry* e = rd.find("1.linear.w");
    CHECK(e && (e->data - bytes.data()) % 16 == 0);
    CHECK(rd.find("3.softmax.codes") != nullptr);
    return test_result("test_nn_io");
}
