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
} // namespace liffto
