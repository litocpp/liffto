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
auto load(slice<T> values, size_t index) {
    return rstd::simd::Simd<T, lanes<T>>::from_slice(
        values.subslice(usize(index), usize(lanes<T>)));
}
template<Float T>
void store(mut_ref<T[]> values, size_t index, rstd::simd::Simd<T, lanes<T>> v) {
    v.copy_to_slice(values.subslice(usize(index), usize(lanes<T>)));
}

template<Float T, bool Vector, bool Inverse>
void butterfly(mut_ref<T[]> re, mut_ref<T[]> im, slice<T> wr, slice<T> wi, size_t half) {
#pragma clang fp contract(off)
    size_t j = 0;
    if constexpr (Vector) {
        for (; j + lanes<T> <= half; j += lanes<T>) {
            auto ar = load(re.as_ref(), j), ai = load(im.as_ref(), j),
                 br = load(re.as_ref(), half + j), bi = load(im.as_ref(), half + j);
            auto cr = load(wr, j), ci = load(wi, j);
            if constexpr (Inverse) ci = -ci;
            auto tr = cr * br - ci * bi, ti = cr * bi + ci * br;
            store(re, j, ar + tr);
            store(im, j, ai + ti);
            store(re, half + j, ar - tr);
            store(im, half + j, ai - ti);
        }
    }
    for (; j < half; ++j) {
        T ar = re[usize(j)], ai = im[usize(j)], br = re[usize(half + j)], bi = im[usize(half + j)];
        T cr = wr[usize(j)], ci = Inverse ? -wi[usize(j)] : wi[usize(j)];
        T tr = cr * br - ci * bi, ti = cr * bi + ci * br;
        re[usize(j)]        = ar + tr;
        im[usize(j)]        = ai + ti;
        re[usize(half + j)] = ar - tr;
        im[usize(half + j)] = ai - ti;
    }
}

template<Float T, bool Vector>
void multiply(mut_ref<T[]> re, mut_ref<T[]> im, slice<T> cr, slice<T> ci, size_t count) {
#pragma clang fp contract(off)
    size_t j = 0;
    if constexpr (Vector) {
        for (; j + lanes<T> <= count; j += lanes<T>) {
            auto ar = load(re.as_ref(), j), ai = load(im.as_ref(), j), br = load(cr, j),
                 bi = load(ci, j);
            store(re, j, ar * br - ai * bi);
            store(im, j, ar * bi + ai * br);
        }
    }
    for (; j < count; ++j) {
        T ar = re[usize(j)], ai = im[usize(j)];
        re[usize(j)] = ar * cr[usize(j)] - ai * ci[usize(j)];
        im[usize(j)] = ar * ci[usize(j)] + ai * cr[usize(j)];
    }
}
} // namespace liffto
