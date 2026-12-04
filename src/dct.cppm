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
constexpr double basis[8][8] = {
    { a, b, c, d, a, e, f, g },     { a, d, f, -g, -a, -b, -c, -e },
    { a, e, -f, -b, -a, g, c, d },  { a, g, -c, -e, a, d, -f, -b },
    { a, -g, -c, e, a, -d, -f, b }, { a, -e, -f, b, -a, -g, c, -d },
    { a, -d, f, g, -a, b, -c, e },  { a, -b, c, -d, a, -e, f, -g },
};
} // namespace

template<unsigned Size>
struct ReducedBasis {
    static constexpr unsigned frequencies = 8 - 7 / Size;
    unsigned                  active[frequencies] {};
    double                    weights[Size][frequencies] {};
};

template<unsigned Size>
constexpr auto reduced_basis() noexcept -> ReducedBasis<Size> {
    constexpr unsigned group = 8 / Size;
    ReducedBasis<Size> result;
    unsigned           used = 0;
    for (unsigned k = 0; k < 8; ++k) {
        // Averaging each group cancels every nonzero multiple of Size.
        if (k != 0 && k % Size == 0) continue;
        result.active[used] = k;
        for (unsigned n = 0; n < Size; ++n) {
            double sum = 0;
            for (unsigned i = 0; i < group; ++i) sum += basis[n * group + i][k];
            result.weights[n][used] = sum / group;
        }
        ++used;
    }
    return result;
}

// Both blocks are row-major, with the DC coefficient at index zero.
export void inverse_dct_8x8(const array<f64, 64>& coefficients, array<f64, 64>& samples) noexcept {
    double horizontal[8][8];
    for (unsigned y = 0; y < 8; ++y) {
        for (unsigned x = 0; x < 8; ++x) {
            double sum = 0;
            for (unsigned k = 0; k < 8; ++k) {
                sum += basis[x][k] * coefficients[usize(y * 8 + k)].to_primitive();
            }
            horizontal[y][x] = sum;
        }
    }
    for (unsigned y = 0; y < 8; ++y) {
        for (unsigned x = 0; x < 8; ++x) {
            double sum = 0;
            for (unsigned k = 0; k < 8; ++k) {
                sum += basis[y][k] * horizontal[k][x];
            }
            samples[usize(y * 8 + x)] = f64(sum);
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
        constexpr auto     reduced = reduced_basis<Size>();
        constexpr unsigned count   = reduced.frequencies;
        bool               has_ac  = false;
        for (unsigned v = 0; v < count && ! has_ac; ++v) {
            const auto offset = reduced.active[v] * 8;
            for (unsigned u = v == 0 ? 1u : 0u; u < count; ++u) {
                if (coefficients[usize(offset + reduced.active[u])] != f64(0)) {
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

        double horizontal[count][Size];
        for (unsigned v = 0; v < count; ++v) {
            const auto offset = reduced.active[v] * 8;
            for (unsigned x = 0; x < Size; ++x) {
                double sum = 0;
                for (unsigned u = 0; u < count; ++u) {
                    sum += reduced.weights[x][u] *
                           coefficients[usize(offset + reduced.active[u])].to_primitive();
                }
                horizontal[v][x] = sum;
            }
        }
        for (unsigned y = 0; y < Size; ++y) {
            for (unsigned x = 0; x < Size; ++x) {
                double sum = 0;
                for (unsigned v = 0; v < count; ++v) {
                    sum += reduced.weights[y][v] * horizontal[v][x];
                }
                samples[usize(y * Size + x)] = f64(sum);
            }
        }
    }
}
} // namespace liffto
