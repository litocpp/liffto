export module liffto:dct;
import :types;

using namespace rstd::prelude;

namespace liffto
{
namespace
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
    array<array<double, 8>, 8> transposed;
    for (usize y {}; y < usize(8); ++y)
        for (usize x {}; x < usize(8); ++x) transposed[x][y] = basis[y][x];
    return transposed;
}();

[[gnu::noinline]]
auto inverse_dc_only(const array<f64, 64>& coefficients, array<f64, 64>& samples) noexcept -> bool {
    for (usize k(1); k < usize(64); ++k)
        if (coefficients[k] != f64(0)) return false;
    // Keep the two products so rounding matches the separable transform.
    const auto horizontal = 0.0 + a * coefficients[usize()].to_primitive();
    const auto sample     = f64(0.0 + a * horizontal);
    for (auto& value : samples) value = sample;
    return true;
}
} // namespace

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

// Both blocks are row-major, with the DC coefficient at index zero.
export void inverse_dct_8x8(const array<f64, 64>& coefficients, array<f64, 64>& samples) noexcept {
    if (coefficients[usize(1)] == f64(0) && coefficients[usize(8)] == f64(0) &&
        inverse_dc_only(coefficients, samples)) [[unlikely]]
        return;
    array<array<double, 8>, 8> horizontal;
    for (unsigned y = 0; y < 8; ++y) {
        array<double, 8> row {};
        for (unsigned k = 0; k < 8; ++k) {
            const auto coefficient = coefficients[usize(y * 8 + k)].to_primitive();
            for (unsigned x = 0; x < 8; ++x)
                row[usize(x)] += transposed_basis[usize(k)][usize(x)] * coefficient;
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

// Equivalent to averaging each (8/Size) by (8/Size) group of the full inverse.
// Nonzero frequency indices divisible by Size may be omitted on either axis.
export template<unsigned Size>
    requires(Size == 1 || Size == 2 || Size == 4)
void inverse_dct_8x8_reduced(const array<f64, 64>&    coefficients,
                             array<f64, Size * Size>& samples) noexcept {
    if constexpr (Size == 1) {
        samples[usize(0)] = coefficients[usize(0)] / f64(8);
    } else {
        constexpr auto     reduced = reduced_basis<Size>();
        constexpr unsigned count   = reduced.frequencies;
        bool               has_ac  = false;
        for (unsigned v = 0; v < count && ! has_ac; ++v) {
            const auto offset = reduced.active[usize(v)] * 8;
            for (unsigned u = v == 0 ? 1u : 0u; u < count; ++u) {
                if (coefficients[usize(offset + reduced.active[usize(u)])] != f64(0)) {
                    has_ac = true;
                    break;
                }
            }
        }
        if (! has_ac) {
            const auto dc = coefficients[usize(0)] / f64(8);
            for (unsigned i = 0; i < Size * Size; ++i) samples[usize(i)] = dc;
            return;
        }

        array<array<double, Size>, count> horizontal;
        for (unsigned v = 0; v < count; ++v) {
            const auto offset = reduced.active[usize(v)] * 8;
            for (unsigned x = 0; x < Size; ++x) {
                double sum = 0;
                for (unsigned u = 0; u < count; ++u) {
                    sum += reduced.weights[usize(x)][usize(u)] *
                           coefficients[usize(offset + reduced.active[usize(u)])].to_primitive();
                }
                horizontal[usize(v)][usize(x)] = sum;
            }
        }
        for (unsigned y = 0; y < Size; ++y) {
            for (unsigned x = 0; x < Size; ++x) {
                double sum = 0;
                for (unsigned v = 0; v < count; ++v) {
                    sum += reduced.weights[usize(y)][usize(v)] * horizontal[usize(v)][usize(x)];
                }
                samples[usize(y * Size + x)] = f64(sum);
            }
        }
    }
}
} // namespace liffto
