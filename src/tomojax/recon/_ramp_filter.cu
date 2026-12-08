// Ramp filtering of real rows by FFT convolution, one kernel per batch of rows.
//
// Defined before this file: L (the transform length, a power of two from 64 to
// 8192), LOG2L and PY (row pairs per block). Each block holds PY pairs of rows, and
// L / 8 threads transform each pair, 8 points per thread.
//
// Two real rows a and b travel as one complex row a + ib. The filter's spectrum K is
// real and even, so K (A + iB) transforms back to (k * a) + i (k * b). The inverse
// transform is the forward one of the conjugate. The rows' zero padding happens as
// they load, and only the requested window of columns is written.
//
// The transforms are Stockham passes of radix 8 (and one of radix 2 or 4). Between
// passes the points cross through shared memory, 2 L floats a pair.

#define P 8
#define LOG2P 3
#define TX (L / P)
// One point of padding per 16 spreads strided writes over the banks.
#define PAD(i) ((i) + ((i) >> 4))
#define SH (PAD(L - 1) + 1)  // points of shared memory a pair

__device__ __forceinline__ float2 cmul(float2 a, float2 b)
{
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// exp(-2 pi i e / 16) for e in 0..7: the eighth roots of unity are the even ones.
__device__ __forceinline__ float2 root16(int e)
{
    switch (e) {
    case 0: return make_float2(1.f, 0.f);
    case 1: return make_float2(0.92387953251128674f, -0.38268343236508978f);
    case 2: return make_float2(0.70710678118654752f, -0.70710678118654752f);
    case 3: return make_float2(0.38268343236508978f, -0.92387953251128674f);
    case 4: return make_float2(0.f, -1.f);
    case 5: return make_float2(-0.38268343236508978f, -0.92387953251128674f);
    case 6: return make_float2(-0.70710678118654752f, -0.70710678118654752f);
    default: return make_float2(-0.92387953251128674f, -0.38268343236508978f);
    }
}

__device__ __forceinline__ int reverse_bits(int i, int bits)
{
    return (int)(__brev((unsigned)i) >> (32 - bits));
}

// The N-point DFT of x in place, natural order in and out (N = 2, 4 or 8).
template <int N, int BITS>
__device__ __forceinline__ void dft(float2 (&x)[N])
{
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const int j = reverse_bits(i, BITS);
        if (j > i) { float2 s = x[i]; x[i] = x[j]; x[j] = s; }
    }
    #pragma unroll
    for (int stage = 0; stage < BITS; ++stage) {
        const int half = 1 << stage;
        #pragma unroll
        for (int start = 0; start < N; start += 2 * half) {
            #pragma unroll
            for (int k = 0; k < half; ++k) {
                const float2 w = root16(k * (8 / half));
                const float2 a = x[start + k], b = k == 0 ? x[start + k + half] : cmul(x[start + k + half], w);
                x[start + k] = make_float2(a.x + b.x, a.y + b.y);
                x[start + k + half] = make_float2(a.x - b.x, a.y - b.y);
            }
        }
    }
}

// One Stockham pass of radix R at stride NS. The thread holds points t + s TX in
// v[s]; butterfly k of the thread is j = t + k TX, made of points j + r L / R =
// v[k + r (P / R)]. Its outputs go to (j - j mod NS) R + j mod NS + r NS, back into
// the same slots of v. The return value is the first of those output indices.
template <int R, int BITS>
__device__ __forceinline__ void butterflies(float2 (&v)[P], int t, int ns, const float2* __restrict__ twiddle,
                                            int (&first)[P / R])
{
    constexpr int B = P / R;
    #pragma unroll
    for (int k = 0; k < B; ++k) {
        const int j = t + k * TX;
        const int jm = j & (ns - 1);
        float2 x[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) x[r] = v[k + r * B];
        if (ns > 1) {
            // exp(-2 pi i r jm / (ns R)) = twiddle[r jm L / (ns R)], as the product of
            // the powers 1, 2, 4 and 8 of twiddle[jm L / (ns R)] that make up r.
            const int step = jm * (L / (ns * R));
            #pragma unroll
            for (int bit = 0; (1 << bit) < R; ++bit) {
                const float2 w = __ldg(twiddle + ((step << bit) & (L - 1)));
                #pragma unroll
                for (int r = 1; r < R; ++r)
                    if (r & (1 << bit)) x[r] = cmul(x[r], w);
            }
        }
        dft<R, BITS>(x);
        #pragma unroll
        for (int r = 0; r < R; ++r) v[k + r * B] = x[r];
        first[k] = (j - jm) * R + jm;
    }
}

// Writes the pass's outputs to shared memory and reads back points t + s TX.
template <int R>
__device__ __forceinline__ void exchange(float2 (&v)[P], int t, int ns, const int (&first)[P / R], float2* buf)
{
    constexpr int B = P / R;
    __syncthreads();  // every thread has read the previous pass's points
    #pragma unroll
    for (int k = 0; k < B; ++k)
        #pragma unroll
        for (int r = 0; r < R; ++r) buf[PAD(first[k] + r * ns)] = v[k + r * B];
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < P; ++s) v[s] = buf[PAD(t + s * TX)];
}

template <int R, int BITS>
__device__ __forceinline__ void pass(float2 (&v)[P], int t, int ns, const float2* __restrict__ twiddle, float2* buf)
{
    int first[P / R];
    butterflies<R, BITS>(v, t, ns, twiddle, first);
    exchange<R>(v, t, ns, first, buf);
}

#define REM (LOG2L % LOG2P)
#define BITS_LAST (REM == 0 ? LOG2P : REM)
#define R_LAST (1 << BITS_LAST)

// The radix-P passes before the last one; v ends at stride ns.
__device__ __forceinline__ int leading_passes(float2 (&v)[P], int t, const float2* __restrict__ twiddle, float2* buf)
{
    int ns = 1;
    #pragma unroll
    for (int p = 0; p < (LOG2L - BITS_LAST) / LOG2P; ++p) {
        pass<P, LOG2P>(v, t, ns, twiddle, buf);
        ns *= P;
    }
    return ns;
}

extern "C" __global__ void __launch_bounds__(TX * PY) ramp_rows(
    const float* __restrict__ rows, const float* __restrict__ kernel, const float2* __restrict__ twiddle,
    float* __restrict__ out, int nrows, int n, int first, int count)
{
    extern __shared__ float2 shared[];
    float2* buf = shared + threadIdx.y * SH;
    const int t = threadIdx.x;
    const long a = 2 * ((long)blockIdx.x * PY + threadIdx.y), b = a + 1;
    const bool has_a = a < nrows, has_b = b < nrows;
    float2 v[P];
    #pragma unroll
    for (int s = 0; s < P; ++s) {
        const int i = t + s * TX;
        v[s] = make_float2(has_a && i < n ? __ldg(rows + a * n + i) : 0.f,
                           has_b && i < n ? __ldg(rows + b * n + i) : 0.f);
    }
    int ns = leading_passes(v, t, twiddle, buf);
    // The last pass leaves point t + s TX in v[s] already: no exchange.
    int start[P / R_LAST];
    butterflies<R_LAST, BITS_LAST>(v, t, ns, twiddle, start);
    // The spectrum, already divided by L, times the conjugate.
    #pragma unroll
    for (int s = 0; s < P; ++s) {
        const int i = t + s * TX;
        const float k = __ldg(kernel + min(i, L - i));
        v[s] = make_float2(k * v[s].x, -k * v[s].y);
    }
    ns = leading_passes(v, t, twiddle, buf);
    butterflies<R_LAST, BITS_LAST>(v, t, ns, twiddle, start);
    // Point i is column (i - first) mod L; row a is the real part, b minus the imaginary.
    #pragma unroll
    for (int k = 0; k < P / R_LAST; ++k)
        #pragma unroll
        for (int r = 0; r < R_LAST; ++r) {
            const int c = (start[k] + r * ns - first) & (L - 1);
            const float2 y = v[k + r * (P / R_LAST)];
            if (c < count) {
                if (has_a) out[a * count + c] = y.x;
                if (has_b) out[b * count + c] = -y.y;
            }
        }
}
