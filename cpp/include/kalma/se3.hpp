#pragma once

#include "kalma/so3.hpp"

namespace kalma {

// se(3) with translation-first twist [rho(3), phi(3)]
template <typename T>
struct SE3 {
    SO3<T> rot = SO3<T>::identity();
    Vec<T, 3> t = Vec<T, 3>::zeros();

    static constexpr SE3 identity() { return SE3{}; }

    static SE3 exp(const Vec<T, 6>& xi) {
        const Vec<T, 3> rho{{xi[0], xi[1], xi[2]}};
        const Vec<T, 3> phi{{xi[3], xi[4], xi[5]}};
        const SO3<T> r = SO3<T>::exp(phi);
        const Vec<T, 3> trans = SO3<T>::left_jacobian(phi) * rho;
        return SE3{r, trans};
    }

    Vec<T, 6> log() const {
        const Vec<T, 3> phi = rot.log();
        const Vec<T, 3> rho = SO3<T>::left_jacobian_inv(phi) * t;
        return Vec<T, 6>{{rho[0], rho[1], rho[2], phi[0], phi[1], phi[2]}};
    }

    constexpr SE3 inverse() const {
        const SO3<T> r_inv = rot.inverse();
        return SE3{r_inv, -(r_inv.act(t))};
    }

    constexpr SE3 operator*(const SE3& o) const {
        return SE3{rot * o.rot, rot.act(o.t) + t};
    }

    constexpr Vec<T, 3> act(const Vec<T, 3>& p) const { return rot.act(p) + t; }
};

}  // namespace kalma
