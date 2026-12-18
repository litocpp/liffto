export module liffto:kernels;
import :types;

using namespace rstd::prelude;
using rstd::size_t;

namespace liffto
{
struct Stage {
    size_t half {}, offset {};
};
template<Float T>
inline constexpr size_t lanes = sizeof(T) == 4 ? 4 : 2;

template<Float T>
using Pack = rstd::simd::Simd<T, lanes<T>>;

template<Float T, bool Vector, bool Inverse>
void             butterfly_stage(mut_ref<T[]> re, mut_ref<T[]> im, slice<T> wr, slice<T> wi) {
#pragma clang fp contract(off)
    const auto half = wr.len().to_primitive();
    const auto len  = re.len().to_primitive();
    if (half == 0 || half > len / 2 || len % (2 * half) != 0 || im.len() != re.len() ||
        wi.len() != wr.len())
        rstd::panic { "Invalid FFT stage length" };

    const auto* wr_data = wr.as_raw_ptr();
    const auto* wi_data = wi.as_raw_ptr();
    for (size_t base = 0; base < len; base += 2 * half) {
        size_t j = 0;
        if constexpr (Vector) {
            // Each block contains two complete halves and both twiddle slices cover one half.
            [[unsafe]] {
                auto* r = re.as_raw_ptr() + base;
                auto* i = im.as_raw_ptr() + base;
                for (; j + lanes<T> <= half; j += lanes<T>) {
                    auto ar = Pack<T>::load_unaligned(r + j);
                    auto ai = Pack<T>::load_unaligned(i + j);
                    auto br = Pack<T>::load_unaligned(r + half + j);
                    auto bi = Pack<T>::load_unaligned(i + half + j);
                    auto cr = Pack<T>::load_unaligned(wr_data + j);
                    auto ci = Pack<T>::load_unaligned(wi_data + j);
                    if constexpr (Inverse) ci = -ci;
                    auto tr = cr * br - ci * bi, ti = cr * bi + ci * br;
                    (ar + tr).store_unaligned(r + j);
                    (ai + ti).store_unaligned(i + j);
                    (ar - tr).store_unaligned(r + half + j);
                    (ai - ti).store_unaligned(i + half + j);
                }
            }
        }
        for (; j < half; ++j) {
            const usize lo(base + j), hi(base + half + j);
            T           ar = re[lo], ai = im[lo], br = re[hi], bi = im[hi];
            T           cr = wr[usize(j)], ci = Inverse ? -wi[usize(j)] : wi[usize(j)];
            T           tr = cr * br - ci * bi, ti = cr * bi + ci * br;
            re[lo] = ar + tr;
            im[lo] = ai + ti;
            re[hi] = ar - tr;
            im[hi] = ai - ti;
        }
    }
}

template<Float T, bool Vector>
void             multiply(mut_ref<T[]> re, mut_ref<T[]> im, slice<T> cr, slice<T> ci) {
#pragma clang fp contract(off)
    const auto count = cr.len().to_primitive();
    if (ci.len() != cr.len() || re.len() < cr.len() || im.len() < cr.len())
        rstd::panic { "Invalid FFT product length" };

    size_t j = 0;
    if constexpr (Vector) {
        // Only complete packs of the validated prefix are accessed here.
        [[unsafe]] {
            auto*       r       = re.as_raw_ptr();
            auto*       i       = im.as_raw_ptr();
            const auto* cr_data = cr.as_raw_ptr();
            const auto* ci_data = ci.as_raw_ptr();
            for (; j + lanes<T> <= count; j += lanes<T>) {
                auto ar = Pack<T>::load_unaligned(r + j), ai = Pack<T>::load_unaligned(i + j);
                auto br = Pack<T>::load_unaligned(cr_data + j);
                auto bi = Pack<T>::load_unaligned(ci_data + j);
                (ar * br - ai * bi).store_unaligned(r + j);
                (ar * bi + ai * br).store_unaligned(i + j);
            }
        }
    }
    for (; j < count; ++j) {
        T ar = re[usize(j)], ai = im[usize(j)];
        re[usize(j)] = ar * cr[usize(j)] - ai * ci[usize(j)];
        im[usize(j)] = ar * ci[usize(j)] + ai * cr[usize(j)];
    }
}
} // namespace liffto
