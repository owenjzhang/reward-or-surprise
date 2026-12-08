// Real FFT of length 360, hand-written for speed.
//
// Conventions match numpy.fft.rfft / numpy.fft.irfft(X, 360):
//   rfft:  X[k] = sum_n x[n] exp(-2 pi i k n / 360), k = 0..180
//   irfft: the inverse, including the 1/360 factor. The imaginary parts of
//          X[0] and X[180] are ignored, as in numpy.
// X is 2 * NC doubles, (re, im) interleaved. Functions are thread-safe, do not
// allocate, do not modify their input, and need no particular alignment. Input
// and output must not overlap.
//
// Method: the 360 reals are packed into 180 complex numbers z[n] = x[2n] + i x[2n+1],
// transformed by a complex FFT of length 180 = 5 * 4 * 3 * 3 (decimation in time,
// hard-coded radix-5/4/3 butterflies, precomputed twiddles), and unpacked into the
// 181 bins of the real transform. The inverse runs the same steps backwards and
// reuses the forward complex FFT with real and imaginary parts swapped.
//
// The _many variants transform two signals at a time, one per SIMD lane, so each
// arithmetic instruction does the work for both. Use them whenever there are
// several signals; an odd leftover signal falls back to the one-signal path.
#pragma once

#include <cmath>
#include <cstring>

namespace fft360 {

inline constexpr int N = 360;
inline constexpr int NC = 181;

namespace detail {

inline constexpr int H = 180;  // length of the complex FFT

typedef double v2d __attribute__((vector_size(16)));

template <class T>
struct cx {
    T r, i;
};
template <class T>
inline cx<T> operator+(cx<T> a, cx<T> b) { return {a.r + b.r, a.i + b.i}; }
template <class T>
inline cx<T> operator-(cx<T> a, cx<T> b) { return {a.r - b.r, a.i - b.i}; }
// a * (wr + i wi)
template <class T>
inline cx<T> mulw(cx<T> a, double wr, double wi) { return {a.r * wr - a.i * wi, a.r * wi + a.i * wr}; }

struct Tables {
    int perm[H];   // work-array position -> index into z (forward gather)
    int iperm[H];  // index into Z -> work-array position (inverse scatter)
    // Twiddles exp(-2 pi i r k / B) for the three twiddled stages, [r - 1][k].
    double w4r[3][5], w4i[3][5];      // radix 4, block 20
    double w3ar[2][20], w3ai[2][20];  // radix 3, block 60
    double w3br[2][60], w3bi[2][60];  // radix 3, block 180
    // Unpacking: exp(-2 pi i k / 360) / 2 (forward) and exp(+2 pi i k / 360) / 360 (inverse).
    double fr[91], fi[91];
    double qr[91], qi[91];

    void fill_perm(int pos, int len, int stride, int offset, int level) {
        static const int factors[4] = {3, 3, 4, 5};  // last stage first
        if (len == 1) {
            perm[pos] = offset;
            return;
        }
        const int p = factors[level], m = len / p;
        for (int r = 0; r < p; ++r) fill_perm(pos + r * m, m, stride * p, offset + r * stride, level + 1);
    }

    Tables() {
        const long double two_pi = 6.283185307179586476925286766559005768L;
        fill_perm(0, H, 1, 0, 0);
        for (int pos = 0; pos < H; ++pos) iperm[perm[pos]] = pos;
        for (int r = 1; r < 4; ++r)
            for (int k = 0; k < 5; ++k) {
                w4r[r - 1][k] = (double)std::cos(two_pi * (r * k) / 20);
                w4i[r - 1][k] = (double)-std::sin(two_pi * (r * k) / 20);
            }
        for (int r = 1; r < 3; ++r) {
            for (int k = 0; k < 20; ++k) {
                w3ar[r - 1][k] = (double)std::cos(two_pi * (r * k) / 60);
                w3ai[r - 1][k] = (double)-std::sin(two_pi * (r * k) / 60);
            }
            for (int k = 0; k < 60; ++k) {
                w3br[r - 1][k] = (double)std::cos(two_pi * (r * k) / 180);
                w3bi[r - 1][k] = (double)-std::sin(two_pi * (r * k) / 180);
            }
        }
        for (int k = 0; k <= 90; ++k) {
            const long double c = std::cos(two_pi * k / 360), s = std::sin(two_pi * k / 360);
            fr[k] = (double)(c / 2);
            fi[k] = (double)(-s / 2);
            qr[k] = (double)(c / 360);
            qi[k] = (double)(s / 360);
        }
    }
};

inline const Tables& tables() {
    static const Tables t;
    return t;
}

// Radix-5 butterfly, forward sign, inputs already twiddled.
template <class T>
inline void bf5(cx<T> a0, cx<T> a1, cx<T> a2, cx<T> a3, cx<T> a4, cx<T>& y0, cx<T>& y1, cx<T>& y2, cx<T>& y3,
                cx<T>& y4) {
    constexpr double c1 = 0.30901699437494742410229341718282;   // cos(2 pi / 5)
    constexpr double c2 = -0.80901699437494742410229341718282;  // cos(4 pi / 5)
    constexpr double s1 = 0.95105651629515357211643933337938;   // sin(2 pi / 5)
    constexpr double s2 = 0.58778525229247312916870595463907;   // sin(4 pi / 5)
    const cx<T> t1 = a1 + a4, t2 = a2 + a3, t3 = a1 - a4, t4 = a2 - a3;
    y0 = a0 + t1 + t2;
    const cx<T> m1{a0.r + c1 * t1.r + c2 * t2.r, a0.i + c1 * t1.i + c2 * t2.i};
    const cx<T> m2{a0.r + c2 * t1.r + c1 * t2.r, a0.i + c2 * t1.i + c1 * t2.i};
    const cx<T> n1{s1 * t3.r + s2 * t4.r, s1 * t3.i + s2 * t4.i};
    const cx<T> n2{s2 * t3.r - s1 * t4.r, s2 * t3.i - s1 * t4.i};
    y1 = {m1.r + n1.i, m1.i - n1.r};
    y4 = {m1.r - n1.i, m1.i + n1.r};
    y2 = {m2.r + n2.i, m2.i - n2.r};
    y3 = {m2.r - n2.i, m2.i + n2.r};
}

// Stages 2 to 4 of the complex FFT, in place on the permuted work arrays.
template <class T>
inline void stages234(T* __restrict re, T* __restrict im, const Tables& t) {
    // Radix 4, sub-blocks of 5.
    for (int base = 0; base < H; base += 20) {
        for (int k = 0; k < 5; ++k) {
            const int i0 = base + k, i1 = i0 + 5, i2 = i0 + 10, i3 = i0 + 15;
            const cx<T> a0{re[i0], im[i0]};
            const cx<T> a1 = mulw(cx<T>{re[i1], im[i1]}, t.w4r[0][k], t.w4i[0][k]);
            const cx<T> a2 = mulw(cx<T>{re[i2], im[i2]}, t.w4r[1][k], t.w4i[1][k]);
            const cx<T> a3 = mulw(cx<T>{re[i3], im[i3]}, t.w4r[2][k], t.w4i[2][k]);
            const cx<T> t0 = a0 + a2, t1 = a0 - a2, t2 = a1 + a3, t3 = a1 - a3;
            re[i0] = t0.r + t2.r;
            im[i0] = t0.i + t2.i;
            re[i2] = t0.r - t2.r;
            im[i2] = t0.i - t2.i;
            re[i1] = t1.r + t3.i;
            im[i1] = t1.i - t3.r;
            re[i3] = t1.r - t3.i;
            im[i3] = t1.i + t3.r;
        }
    }
    // Radix 3, sub-blocks of 20, then of 60.
    constexpr double h = 0.86602540378443864676372317075294;  // sin(2 pi / 3)
    for (int pass = 0; pass < 2; ++pass) {
        const int m = pass == 0 ? 20 : 60;
        const double* w1r = pass == 0 ? t.w3ar[0] : t.w3br[0];
        const double* w1i = pass == 0 ? t.w3ai[0] : t.w3bi[0];
        const double* w2r = pass == 0 ? t.w3ar[1] : t.w3br[1];
        const double* w2i = pass == 0 ? t.w3ai[1] : t.w3bi[1];
        for (int base = 0; base < H; base += 3 * m) {
            for (int k = 0; k < m; ++k) {
                const int i0 = base + k, i1 = i0 + m, i2 = i1 + m;
                const cx<T> a0{re[i0], im[i0]};
                const cx<T> a1 = mulw(cx<T>{re[i1], im[i1]}, w1r[k], w1i[k]);
                const cx<T> a2 = mulw(cx<T>{re[i2], im[i2]}, w2r[k], w2i[k]);
                const cx<T> t1 = a1 + a2, t2 = a1 - a2;
                const cx<T> mm{a0.r - 0.5 * t1.r, a0.i - 0.5 * t1.i};
                const cx<T> s{h * t2.r, h * t2.i};
                re[i0] = a0.r + t1.r;
                im[i0] = a0.i + t1.i;
                re[i1] = mm.r + s.i;
                im[i1] = mm.i - s.r;
                re[i2] = mm.r - s.i;
                im[i2] = mm.i + s.r;
            }
        }
    }
}

// Forward real transform. load(n) returns z[n] = (x[2n], x[2n+1]); store(k, X_k) writes bin k.
template <class T, class Load, class Store>
inline void forward(Load load, Store store) {
    const Tables& t = tables();
    T re[H], im[H];
    // Stage 1: radix 5 without twiddles, reading the input through the permutation.
    for (int b = 0; b < H; b += 5) {
        const int* p = t.perm + b;
        cx<T> y0, y1, y2, y3, y4;
        bf5(load(p[0]), load(p[1]), load(p[2]), load(p[3]), load(p[4]), y0, y1, y2, y3, y4);
        re[b] = y0.r, im[b] = y0.i;
        re[b + 1] = y1.r, im[b + 1] = y1.i;
        re[b + 2] = y2.r, im[b + 2] = y2.i;
        re[b + 3] = y3.r, im[b + 3] = y3.i;
        re[b + 4] = y4.r, im[b + 4] = y4.i;
    }
    stages234(re, im, t);
    // Unpack Z (length 180) into X (bins 0..180), two mirrored bins at a time.
    const T zero{};
    store(0, cx<T>{re[0] + im[0], zero});
    store(180, cx<T>{re[0] - im[0], zero});
    for (int k = 1; k < 90; ++k) {
        const int j = H - k;
        const cx<T> e{re[k] + re[j], im[k] - im[j]};
        const cx<T> o{re[k] - re[j], im[k] + im[j]};
        const cx<T> tt = mulw(o, t.fr[k], t.fi[k]);
        store(k, cx<T>{0.5 * e.r + tt.i, 0.5 * e.i - tt.r});
        store(j, cx<T>{0.5 * e.r - tt.i, -0.5 * e.i - tt.r});
    }
    store(90, cx<T>{re[90], -im[90]});
}

// Inverse real transform. load(k) returns bin k; store(n, z_n) writes (x[2n], x[2n+1]).
template <class T, class Load, class Store>
inline void inverse(Load load, Store store) {
    const Tables& t = tables();
    T re[H], im[H];
    // Pack X into Z / 180, written with real and imaginary parts swapped and in
    // permuted order, so the forward complex FFT below computes the inverse.
    {
        const T a = load(0).r, b = load(180).r;
        const int p = t.iperm[0];
        im[p] = (a + b) * (1.0 / 360);
        re[p] = (a - b) * (1.0 / 360);
    }
    for (int k = 1; k < 90; ++k) {
        const int j = H - k;
        const cx<T> xk = load(k), xj = load(j);
        const cx<T> e{(xk.r + xj.r) * (1.0 / 360), (xk.i - xj.i) * (1.0 / 360)};
        const cx<T> o = mulw(cx<T>{-(xk.i + xj.i), xk.r - xj.r}, t.qr[k], t.qi[k]);
        const int pk = t.iperm[k], pj = t.iperm[j];
        im[pk] = e.r + o.r;
        re[pk] = e.i + o.i;
        im[pj] = e.r - o.r;
        re[pj] = o.i - e.i;
    }
    {
        const cx<T> x90 = load(90);
        const int p = t.iperm[90];
        im[p] = x90.r * (1.0 / 180);
        re[p] = -x90.i * (1.0 / 180);
    }
    // Stage 1: radix 5 without twiddles, in place.
    for (int b = 0; b < H; b += 5) {
        cx<T> y0, y1, y2, y3, y4;
        bf5(cx<T>{re[b], im[b]}, cx<T>{re[b + 1], im[b + 1]}, cx<T>{re[b + 2], im[b + 2]},
            cx<T>{re[b + 3], im[b + 3]}, cx<T>{re[b + 4], im[b + 4]}, y0, y1, y2, y3, y4);
        re[b] = y0.r, im[b] = y0.i;
        re[b + 1] = y1.r, im[b + 1] = y1.i;
        re[b + 2] = y2.r, im[b + 2] = y2.i;
        re[b + 3] = y3.r, im[b + 3] = y3.i;
        re[b + 4] = y4.r, im[b + 4] = y4.i;
    }
    stages234(re, im, t);
    for (int n = 0; n < H; ++n) store(n, cx<T>{im[n], re[n]});
}

inline v2d load2(const double* p) {
    v2d v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
inline void store2(double* p, v2d v) { std::memcpy(p, &v, sizeof v); }

// Two signals at once: lane 0 is signal a, lane 1 is signal b.
inline void rfft_pair(const double* xa, const double* xb, double* Xa, double* Xb) {
    forward<v2d>(
        [=](int n) {
            const v2d va = load2(xa + 2 * n), vb = load2(xb + 2 * n);
            return cx<v2d>{__builtin_shufflevector(va, vb, 0, 2), __builtin_shufflevector(va, vb, 1, 3)};
        },
        [=](int k, cx<v2d> c) {
            store2(Xa + 2 * k, __builtin_shufflevector(c.r, c.i, 0, 2));
            store2(Xb + 2 * k, __builtin_shufflevector(c.r, c.i, 1, 3));
        });
}

inline void irfft_pair(const double* Xa, const double* Xb, double* xa, double* xb) {
    inverse<v2d>(
        [=](int k) {
            const v2d va = load2(Xa + 2 * k), vb = load2(Xb + 2 * k);
            return cx<v2d>{__builtin_shufflevector(va, vb, 0, 2), __builtin_shufflevector(va, vb, 1, 3)};
        },
        [=](int n, cx<v2d> c) {
            store2(xa + 2 * n, __builtin_shufflevector(c.r, c.i, 0, 2));
            store2(xb + 2 * n, __builtin_shufflevector(c.r, c.i, 1, 3));
        });
}

}  // namespace detail

inline void rfft(const double* x, double* X) {
    detail::forward<double>([=](int n) { return detail::cx<double>{x[2 * n], x[2 * n + 1]}; },
                            [=](int k, detail::cx<double> c) { X[2 * k] = c.r, X[2 * k + 1] = c.i; });
}

inline void irfft(const double* X, double* x) {
    detail::inverse<double>([=](int k) { return detail::cx<double>{X[2 * k], X[2 * k + 1]}; },
                            [=](int n, detail::cx<double> c) { x[2 * n] = c.r, x[2 * n + 1] = c.i; });
}

// Transform `count` signals stored back to back: x is count * N doubles,
// X is count * 2 * NC doubles.
inline void rfft_many(const double* x, double* X, int count) {
    int i = 0;
    for (; i + 1 < count; i += 2) detail::rfft_pair(x + i * N, x + (i + 1) * N, X + i * 2 * NC, X + (i + 1) * 2 * NC);
    if (i < count) rfft(x + i * N, X + i * 2 * NC);
}

inline void irfft_many(const double* X, double* x, int count) {
    int i = 0;
    for (; i + 1 < count; i += 2)
        detail::irfft_pair(X + i * 2 * NC, X + (i + 1) * 2 * NC, x + i * N, x + (i + 1) * N);
    if (i < count) irfft(X + i * 2 * NC, x + i * N);
}

// rfft, but only bins 0 .. band - 1 are computed and written (band <= 90).
// Those bins are identical to rfft's.
inline void rfft_low(const double* x, double* X, int band) {
    using namespace detail;
    const Tables& t = tables();
    double re[H], im[H];
    for (int b = 0; b < H; b += 5) {
        const int* p = t.perm + b;
        cx<double> y0, y1, y2, y3, y4;
        bf5(cx<double>{x[2 * p[0]], x[2 * p[0] + 1]}, cx<double>{x[2 * p[1]], x[2 * p[1] + 1]},
            cx<double>{x[2 * p[2]], x[2 * p[2] + 1]}, cx<double>{x[2 * p[3]], x[2 * p[3] + 1]},
            cx<double>{x[2 * p[4]], x[2 * p[4] + 1]}, y0, y1, y2, y3, y4);
        re[b] = y0.r, im[b] = y0.i;
        re[b + 1] = y1.r, im[b + 1] = y1.i;
        re[b + 2] = y2.r, im[b + 2] = y2.i;
        re[b + 3] = y3.r, im[b + 3] = y3.i;
        re[b + 4] = y4.r, im[b + 4] = y4.i;
    }
    stages234(re, im, t);
    X[0] = re[0] + im[0];
    X[1] = 0.0;
    for (int k = 1; k < band; ++k) {
        const int j = H - k;
        const cx<double> e{re[k] + re[j], im[k] - im[j]};
        const cx<double> o{re[k] - re[j], im[k] + im[j]};
        const cx<double> tt = mulw(o, t.fr[k], t.fi[k]);
        X[2 * k] = 0.5 * e.r + tt.i;
        X[2 * k + 1] = 0.5 * e.i - tt.r;
    }
}

// One pass, two transforms, one per SIMD lane:
//   x = irfft(X), exactly as above, and
//   zre[n] + i zim[n] = (1 / 360) sum_{k=0}^{179} (C[2k] + i C[2k+1]) exp(+2 pi i k n / 180),
// an inverse complex transform of length 180 (C is 360 doubles, (re, im) interleaved).
// With C[k] = A[k] + i B[k] for k < 90 and C[180 - k] = conj(A[k]) + i conj(B[k]),
// where A and B are the rfft spectra of two real signals a and b whose bins from 90
// up are zero, this gives zre[n] = a[2n] and zim[n] = b[2n]: both signals at every
// other sample, for about the price of one real transform.
// band (<= 90): bins of X from `band` up, and bins band .. 180 - band of C, are
// taken to be zero and are not read. Pass fft360::NC to read everything.
inline void irfft_with_icfft180(const double* X, const double* C, double* x, double* zre, double* zim,
                                int band = NC) {
    using namespace detail;
    const Tables& t = tables();
    v2d re[H], im[H];
    const double s = 1.0 / 360;
    // Lane 0: X packed as in inverse(). Lane 1: C / 360. Both with real and
    // imaginary parts swapped and in permuted order.
    {
        const double a = X[0], b = X[2 * 180];
        const int p = t.iperm[0];
        im[p] = v2d{(a + b) * s, C[0] * s};
        re[p] = v2d{(a - b) * s, C[1] * s};
    }
    const bool all = band > 90;
    const int low = all ? 90 : band;
    {
        // The first entry's lane 0 mixes bins 0 and 180; bin 180 is zero when band <= 90.
        const double a = X[0], b = all ? X[2 * 180] : 0.0;
        const int p = t.iperm[0];
        im[p] = v2d{(a + b) * s, C[0] * s};
        re[p] = v2d{(a - b) * s, C[1] * s};
    }
    for (int k = 1; k < low; ++k) {
        const int j = H - k;
        const int pk = t.iperm[k], pj = t.iperm[j];
        if (all) {
            const double xkr = X[2 * k], xki = X[2 * k + 1], xjr = X[2 * j], xji = X[2 * j + 1];
            const double er = (xkr + xjr) * s, ei = (xki - xji) * s;
            const double ar = -(xki + xji), ai = xkr - xjr;
            const double orr = ar * t.qr[k] - ai * t.qi[k], oi = ar * t.qi[k] + ai * t.qr[k];
            im[pk] = v2d{er + orr, C[2 * k] * s};
            re[pk] = v2d{ei + oi, C[2 * k + 1] * s};
            im[pj] = v2d{er - orr, C[2 * j] * s};
            re[pj] = v2d{oi - ei, C[2 * j + 1] * s};
        } else {
            // Bin 180 - k of X is zero.
            const double xkr = X[2 * k], xki = X[2 * k + 1];
            const double er = xkr * s, ei = xki * s;
            const double orr = -xki * t.qr[k] - xkr * t.qi[k], oi = xkr * t.qr[k] - xki * t.qi[k];
            im[pk] = v2d{er + orr, C[2 * k] * s};
            re[pk] = v2d{ei + oi, C[2 * k + 1] * s};
            im[pj] = v2d{er - orr, C[2 * j] * s};
            re[pj] = v2d{oi - ei, C[2 * j + 1] * s};
        }
    }
    const v2d zero = {0.0, 0.0};
    for (int k = low; k < 90; ++k) {
        const int pk = t.iperm[k], pj = t.iperm[H - k];
        im[pk] = re[pk] = im[pj] = re[pj] = zero;
    }
    {
        const int p = t.iperm[90];
        if (all) {
            im[p] = v2d{X[2 * 90] * (1.0 / 180), C[2 * 90] * s};
            re[p] = v2d{-X[2 * 90 + 1] * (1.0 / 180), C[2 * 90 + 1] * s};
        } else {
            im[p] = re[p] = zero;
        }
    }
    for (int b = 0; b < H; b += 5) {
        cx<v2d> y0, y1, y2, y3, y4;
        bf5(cx<v2d>{re[b], im[b]}, cx<v2d>{re[b + 1], im[b + 1]}, cx<v2d>{re[b + 2], im[b + 2]},
            cx<v2d>{re[b + 3], im[b + 3]}, cx<v2d>{re[b + 4], im[b + 4]}, y0, y1, y2, y3, y4);
        re[b] = y0.r, im[b] = y0.i;
        re[b + 1] = y1.r, im[b + 1] = y1.i;
        re[b + 2] = y2.r, im[b + 2] = y2.i;
        re[b + 3] = y3.r, im[b + 3] = y3.i;
        re[b + 4] = y4.r, im[b + 4] = y4.i;
    }
    stages234(re, im, t);
    for (int n = 0; n < H; ++n) {
        x[2 * n] = im[n][0];
        x[2 * n + 1] = re[n][0];
        zre[n] = im[n][1];
        zim[n] = re[n][1];
    }
}

}  // namespace fft360
