#pragma once

#include "kalma/mat.hpp"

namespace kalma {

template <typename T, std::size_t N, typename DerivFn>
constexpr Vec<T, N> rk4_step(DerivFn&& fn, T t, const Vec<T, N>& y, T dt) {
    const T half = static_cast<T>(0.5) * dt;
    const Vec<T, N> k1 = fn(t, y);
    const Vec<T, N> k2 = fn(t + half, y + half * k1);
    const Vec<T, N> k3 = fn(t + half, y + half * k2);
    const Vec<T, N> k4 = fn(t + dt, y + dt * k3);
    return y + (dt / T{6}) * (k1 + T{2} * k2 + T{2} * k3 + k4);
}

}  // namespace kalma
