export module liffto:dct;
import :types;

using namespace rstd::prelude;

namespace liffto
{
constexpr double a = 0.35355339059327376220;
constexpr double b = 0.49039264020161522456;
constexpr double c = 0.46193976625564337806;
constexpr double d = 0.41573480615127261854;
constexpr double e = 0.27778511650980111237;
constexpr double f = 0.19134171618254488586;
constexpr double g = 0.09754516100806413392;

// basis[n][k] = cos((2n + 1)k pi / 16) / 2, with a further 1/sqrt(2) for k = 0.
constexpr array<array<double, 8>, 8> basis = {
    array<double, 8> { a, b, c, d, a, e, f, g },
    array<double, 8> { a, d, f, -g, -a, -b, -c, -e },
    array<double, 8> { a, e, -f, -b, -a, g, c, d },
    array<double, 8> { a, g, -c, -e, a, d, -f, -b },
    array<double, 8> { a, -g, -c, e, a, -d, -f, b },
    array<double, 8> { a, -e, -f, b, -a, -g, c, -d },
    array<double, 8> { a, -d, f, g, -a, b, -c, e },
    array<double, 8> { a, -b, c, -d, a, -e, f, -g },
};

constexpr auto transposed_basis = [] {
    array<array<f64, 8>, 8> transposed;
    for (usize y {}; y < usize(8); ++y)
        for (usize x {}; x < usize(8); ++x) transposed[x][y] = f64(basis[y][x]);
    return transposed;
}();

constexpr auto inverse_dc_sample(f64 dc) noexcept -> f64 {
    // Keep both products so rounding matches the separable transform.
    const auto horizontal = 0.0 + a * dc.to_primitive();
    return f64(0.0 + a * horizontal);
}

[[gnu::noinline]]
auto inverse_dc_only(const array<f64, 64>& coefficients, array<f64, 64>& samples) noexcept -> bool {
    for (usize k(1); k < usize(64); ++k)
        if (coefficients[k] != f64(0)) return false;
    const auto sample = inverse_dc_sample(coefficients[usize()]);
    for (auto& value : samples) value = sample;
    return true;
}

// Sharing a rounded product preserves the dense evaluation order when it cannot contract into FMA.
#if defined(__x86_64__) && ! defined(__FMA__) && ! defined(__FMA4__) && ! defined(__AVX512F__)
constexpr bool reuse_mirrored_products = true;
#else
constexpr bool reuse_mirrored_products = false;
#endif

static_assert([] {
    for (usize x {}; x < usize(4); ++x)
        for (usize k {}; k < usize(8); ++k) {
            const auto weight = basis[x][k];
            if (basis[usize(7) - x][k] != (k % usize(2) == usize() ? weight : -weight))
                return false;
        }
    return true;
}());

template<unsigned Rows, typename Output>
[[gnu::always_inline]]
inline void inverse_mirrored_rows(const array<f64, 64>& coefficients,
                                  const Output&         output) noexcept {
    array<array<double, 8>, Rows> horizontal;
    for (unsigned y = 0; y < Rows; ++y) {
        array<double, 4> low {}, high {};
        for (unsigned k = 0; k < 8; ++k) {
            const auto coefficient = coefficients[usize(y * 8 + k)].to_primitive();
            for (unsigned x = 0; x < 4; ++x) {
                const auto term = transposed_basis[usize(k)][usize(x)].to_primitive() * coefficient;
                low[usize(x)] += term;
                high[usize(x)] += k % 2 == 0 ? term : -term;
            }
        }
        for (unsigned x = 0; x < 4; ++x) {
            horizontal[usize(y)][usize(x)]     = low[usize(x)];
            horizontal[usize(y)][usize(7 - x)] = high[usize(x)];
        }
    }
    for (unsigned y = 0; y < 4; ++y) {
        array<double, 8> low {}, high {};
        for (unsigned k = 0; k < Rows; ++k) {
            const auto  weight = basis[usize(y)][usize(k)];
            const auto& source = horizontal[usize(k)];
            for (unsigned x = 0; x < 8; ++x) {
                const auto term = weight * source[usize(x)];
                low[usize(x)] += term;
                high[usize(x)] += k % 2 == 0 ? term : -term;
            }
        }
        output(y, low);
        output(7 - y, high);
    }
}

template<unsigned Rows>
[[gnu::always_inline]]
inline auto high_frequency_rows_zero(const array<f64, 64>& block) noexcept -> bool {
    const auto data    = block.as_slice();
    using FrequencyRow = rstd::simd::Simd<f64, 8>;
    constexpr usize lanes(8);
    const auto      zero = FrequencyRow::splat(f64());
    for (usize first(Rows * 8); first < usize(64); first += lanes)
        if (! (FrequencyRow::from_slice(data.subslice(first, lanes)) == zero)) return false;
    return true;
}

template<typename Transform>
[[gnu::always_inline]]
inline void inverse_mirrored(const array<f64, 64>& coefficients,
                             const Transform&      transform) noexcept {
    if (high_frequency_rows_zero<4>(coefficients)) {
        if (high_frequency_rows_zero<2>(coefficients))
            transform.template operator()<2>();
        else
            transform.template operator()<4>();
    } else {
        transform.template operator()<8>();
    }
}

struct ArrayOutput {
    array<f64, 64>& samples;

    void operator()(unsigned y, const array<double, 8>& row) const noexcept {
        for (unsigned x = 0; x < 8; ++x) samples[usize(y * 8 + x)] = f64(row[usize(x)]);
    }
};

#if defined(__clang__) && defined(__linux__) && defined(__x86_64__) && ! defined(__FMA__) && \
    ! defined(__FMA4__) && ! defined(__AVX512F__)
template<unsigned Rows>
[[gnu::always_inline]]
inline void inverse_avx2_rows(const array<f64, 64>& coefficients, mut_ref<f64[]> samples) noexcept {
    using HalfRow = rstd::simd::Simd<f64, 4>;
    using Row     = rstd::simd::Simd<f64, 8>;
    array<Row, Rows> horizontal;
    for (unsigned y = 0; y < Rows; ++y) {
        auto low = HalfRow::splat(f64()), high = low;
        for (unsigned k = 0; k < 8; ++k) {
            const auto weight = HalfRow::from_slice(transposed_basis[usize(k)].as_slice());
            const auto term   = weight * HalfRow::splat(coefficients[usize(y * 8 + k)]);
            low               = low + term;
            high              = high + (k % 2 == 0 ? term : -term);
        }
        horizontal[usize(y)] = low.concat(high.swizzle<3, 2, 1, 0>());
    }
    for (unsigned y = 0; y < 4; ++y) {
        auto low = Row::splat(f64()), high = low;
        for (unsigned k = 0; k < Rows; ++k) {
            const auto term = Row::splat(f64(basis[usize(y)][usize(k)])) * horizontal[usize(k)];
            low             = low + term;
            high            = high + (k % 2 == 0 ? term : -term);
        }
        low.copy_to_slice(samples.subslice(usize(y * 8), usize(8)));
        high.copy_to_slice(samples.subslice(usize((7 - y) * 8), usize(8)));
    }
}

[[gnu::target("avx2,no-fma")]]
void inverse_mirrored_avx2(const array<f64, 64>& coefficients, array<f64, 64>& samples) noexcept {
    inverse_mirrored(coefficients,
                     [&]<unsigned Rows> [[gnu::always_inline]]
                     () noexcept {
                         inverse_avx2_rows<Rows>(coefficients, samples.as_mut_slice());
                     });
}
#endif

template<unsigned Size>
struct ReducedBasis {
    static constexpr unsigned               frequencies = 8 - 7 / Size;
    array<unsigned, frequencies>            active {};
    array<array<double, frequencies>, Size> weights {};
};

template<unsigned Size>
constexpr auto reduced_basis() noexcept -> ReducedBasis<Size> {
    constexpr unsigned group = 8 / Size;
    ReducedBasis<Size> result;
    unsigned           used = 0;
    for (unsigned k = 0; k < 8; ++k) {
        // Averaging each group cancels every nonzero multiple of Size.
        if (k != 0 && k % Size == 0) continue;
        result.active[usize(used)] = k;
        for (unsigned n = 0; n < Size; ++n) {
            double sum = 0;
            for (unsigned i = 0; i < group; ++i) sum += basis[usize(n * group + i)][usize(k)];
            result.weights[usize(n)][usize(used)] = sum / group;
        }
        ++used;
    }
    return result;
}

// Transform rows into columns so the second pass uses the same contiguous reads.
static void forward_rows(const array<f64, 64>& input, array<f64, 64>& output) noexcept {
    for (unsigned y = 0; y < 8; ++y) {
        array<double, 4> sums, differences;
        for (unsigned x = 0; x < 4; ++x) {
            const auto left       = input[usize(y * 8 + x)].to_primitive();
            const auto right      = input[usize(y * 8 + 7 - x)].to_primitive();
            sums[usize(x)]        = left + right;
            differences[usize(x)] = left - right;
        }
        for (unsigned k = 0; k < 8; ++k) {
            const auto& values = k % 2 == 0 ? sums : differences;
            double      sum    = 0;
            for (unsigned x = 0; x < 4; ++x) sum += values[usize(x)] * basis[usize(x)][usize(k)];
            output[usize(k * 8 + y)] = f64(sum);
        }
    }
}

export void forward_dct_8x8(const array<f64, 64>& samples, array<f64, 64>& coefficients) noexcept {
    array<f64, 64> horizontal;
    forward_rows(samples, horizontal);
    forward_rows(horizontal, coefficients);
}

// A block with only a DC coefficient has the same value in every sample.
export constexpr auto inverse_dct_8x8_dc(f64 dc) noexcept -> f64 {
    return inverse_dc_sample(dc);
}

// Both blocks are row-major, with the DC coefficient at index zero.
export void inverse_dct_8x8(const array<f64, 64>& coefficients, array<f64, 64>& samples) noexcept {
    if (coefficients[usize(1)] == f64(0) && coefficients[usize(8)] == f64(0) &&
        inverse_dc_only(coefficients, samples)) [[unlikely]]
        return;
    if constexpr (reuse_mirrored_products) {
#if defined(__clang__) && defined(__linux__) && defined(__x86_64__) && ! defined(__FMA__) && \
    ! defined(__FMA4__) && ! defined(__AVX512F__)
        if (__builtin_cpu_supports("avx2")) {
            inverse_mirrored_avx2(coefficients, samples);
            return;
        }
#endif
        inverse_mirrored(coefficients,
                         [&]<unsigned Rows> [[gnu::always_inline]]
                         () noexcept {
                             inverse_mirrored_rows<Rows>(coefficients, ArrayOutput { samples });
                         });
        return;
    }
    array<array<double, 8>, 8> horizontal;
#if defined(__clang__) && defined(__AVX512F__)
    // Vectorizing across rows introduces strided gathers and scatters on AVX-512.
#pragma clang loop vectorize(disable)
#endif
    for (unsigned y = 0; y < 8; ++y) {
        array<double, 8> row {};
        for (unsigned k = 0; k < 8; ++k) {
            const auto coefficient = coefficients[usize(y * 8 + k)].to_primitive();
            for (unsigned x = 0; x < 8; ++x)
                row[usize(x)] += transposed_basis[usize(k)][usize(x)].to_primitive() * coefficient;
        }
        horizontal[usize(y)] = row;
    }
    for (unsigned y = 0; y < 8; ++y) {
        array<double, 8> row {};
        for (unsigned k = 0; k < 8; ++k) {
            const auto  weight = basis[usize(y)][usize(k)];
            const auto& source = horizontal[usize(k)];
            for (unsigned x = 0; x < 8; ++x) row[usize(x)] += weight * source[usize(x)];
        }
        for (unsigned x = 0; x < 8; ++x) samples[usize(y * 8 + x)] = f64(row[usize(x)]);
    }
}

// Emits rows in mirror pairs, starting with rows 0 and 7, for at most four frequency rows.
// Returns false without emitting rows if the sparse path cannot be used.
export template<typename Output>
[[gnu::always_inline]]
inline auto inverse_dct_8x8_sparse_rows(const array<f64, 64>& coefficients,
                                        const Output&         output) noexcept -> bool {
    if constexpr (reuse_mirrored_products) {
        if (! high_frequency_rows_zero<4>(coefficients)) return false;
        if (high_frequency_rows_zero<2>(coefficients))
            inverse_mirrored_rows<2>(coefficients, output);
        else
            inverse_mirrored_rows<4>(coefficients, output);
        return true;
    }
    return false;
}

template<unsigned Size, typename Read>
[[gnu::always_inline]]
inline void inverse_reduced_active(Read read, array<f64, Size * Size>& samples) noexcept {
    constexpr auto     reduced = reduced_basis<Size>();
    constexpr unsigned count   = reduced.frequencies;
    bool               has_ac  = false;
    for (unsigned v = 0; v < count && ! has_ac; ++v) {
        for (unsigned u = v == 0 ? 1u : 0u; u < count; ++u) {
            if (read(v, u) != f64(0)) {
                has_ac = true;
                break;
            }
        }
    }
    if (! has_ac) {
        const auto dc = read(0, 0) / f64(8);
        for (unsigned i = 0; i < Size * Size; ++i) samples[usize(i)] = dc;
        return;
    }

    array<array<double, Size>, count> horizontal;
    for (unsigned v = 0; v < count; ++v) {
        for (unsigned x = 0; x < Size; ++x) {
            double sum = 0;
            for (unsigned u = 0; u < count; ++u)
                sum += reduced.weights[usize(x)][usize(u)] * read(v, u).to_primitive();
            horizontal[usize(v)][usize(x)] = sum;
        }
    }
    for (unsigned y = 0; y < Size; ++y) {
        for (unsigned x = 0; x < Size; ++x) {
            double sum = 0;
            for (unsigned v = 0; v < count; ++v)
                sum += reduced.weights[usize(y)][usize(v)] * horizontal[usize(v)][usize(x)];
            samples[usize(y * Size + x)] = f64(sum);
        }
    }
}

// Equivalent to averaging each (8/Size) by (8/Size) group of the full inverse.
// Nonzero frequency indices divisible by Size may be omitted on either axis.
export template<unsigned Size>
    requires(Size == 1 || Size == 2 || Size == 4)
void inverse_dct_8x8_reduced(const array<f64, 64>&    coefficients,
                             array<f64, Size * Size>& samples) noexcept {
    if constexpr (Size == 1) {
        samples[usize(0)] = coefficients[usize(0)] / f64(8);
    } else {
        constexpr auto reduced = reduced_basis<Size>();
        inverse_reduced_active<Size>(
            [&](unsigned v, unsigned u) noexcept {
                return coefficients[usize(reduced.active[usize(v)] * 8 + reduced.active[usize(u)])];
            },
            samples);
    }
}

// Read coefficients at the active natural-order indices of the reduced transform.
export template<unsigned Size, typename Read>
    requires(Size == 2 || Size == 4)
void inverse_dct_8x8_reduced_from(Read read, array<f64, Size * Size>& samples) noexcept {
    constexpr auto                  reduced = reduced_basis<Size>();
    constexpr unsigned              count   = reduced.frequencies;
    array<array<f64, count>, count> coefficients;
    for (unsigned v = 0; v < count; ++v) {
        for (unsigned u = 0; u < count; ++u) {
            const auto natural = usize(reduced.active[usize(v)] * 8 + reduced.active[usize(u)]);
            coefficients[usize(v)][usize(u)] = read(natural);
        }
    }
    inverse_reduced_active<Size>(
        [&](unsigned v, unsigned u) noexcept {
            return coefficients[usize(v)][usize(u)];
        },
        samples);
}
} // namespace liffto
