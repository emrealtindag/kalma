#pragma once

#include <cmath>

#include "kalma/mat.hpp"

namespace kalma {

template <typename T>
struct SO3 {
    Mat<T, 3, 3> r = Mat<T, 3, 3>::identity();

    static constexpr SO3 identity() { return SO3{}; }

    static constexpr T taylor_angle() { return static_cast<T>(1e-3); }
    static constexpr T pi() { return static_cast<T>(3.14159265358979323846); }

    static SO3 exp(const Vec<T, 3>& phi) {
        const T theta = norm(phi);
        const Mat<T, 3, 3> k = skew(phi);
        T a{};
        T b{};
        if (theta < taylor_angle()) {
            const T t2 = theta * theta;
            const T t4 = t2 * t2;
            a = T{1} - t2 / T{6} + t4 / T{120};
            b = static_cast<T>(0.5) - t2 / T{24} + t4 / T{720};
        } else {
            a = std::sin(theta) / theta;
            b = (T{1} - std::cos(theta)) / (theta * theta);
        }
        return SO3{Mat<T, 3, 3>::identity() + a * k + b * (k * k)};
    }

    static Mat<T, 3, 3> left_jacobian(const Vec<T, 3>& phi) {
        const T theta = norm(phi);
        const Mat<T, 3, 3> k = skew(phi);
        T c1{};
        T c2{};
        if (theta < taylor_angle()) {
            const T t2 = theta * theta;
            const T t4 = t2 * t2;
            c1 = static_cast<T>(0.5) - t2 / T{24} + t4 / T{720};
            c2 = T{1} / T{6} - t2 / T{120} + t4 / T{5040};
        } else {
            const T t2 = theta * theta;
            c1 = (T{1} - std::cos(theta)) / t2;
            c2 = (theta - std::sin(theta)) / (t2 * theta);
        }
        return Mat<T, 3, 3>::identity() + c1 * k + c2 * (k * k);
    }

    static Mat<T, 3, 3> left_jacobian_inv(const Vec<T, 3>& phi) {
        const T theta = norm(phi);
        const Mat<T, 3, 3> k = skew(phi);
        T c{};
        if (theta < taylor_angle()) {
            const T t2 = theta * theta;
            c = T{1} / T{12} + t2 / T{720} + (t2 * t2) / T{30240};
        } else if (std::abs(pi() - theta) < static_cast<T>(1e-6)) {
            c = T{1} / (theta * theta);
        } else {
            c = T{1} / (theta * theta) - static_cast<T>(0.5) / (theta * std::tan(static_cast<T>(0.5) * theta));
        }
        return Mat<T, 3, 3>::identity() - static_cast<T>(0.5) * k + c * (k * k);
    }

    Vec<T, 3> log() const {
        const Vec<T, 3> v = vee_skew(r - r.transpose());
        const T sin_term = norm(v);
        const T cos_term = r(0, 0) + r(1, 1) + r(2, 2) - T{1};
        const T theta = std::atan2(sin_term, cos_term);
        if (theta < taylor_angle()) {
            const T t2 = theta * theta;
            const T c = static_cast<T>(0.5) + t2 / T{12} + T{7} * t2 * t2 / T{720};
            return c * v;
        }
        if (pi() - theta < static_cast<T>(1e-4)) {
            // shepperd quaternion extraction for singularity-free pi-neighborhood log
            const T tr = r(0, 0) + r(1, 1) + r(2, 2);
            T qw{}, qx{}, qy{}, qz{};
            if (tr > T{0}) {
                const T s = T{2} * std::sqrt(tr + T{1});
                qw = static_cast<T>(0.25) * s;
                qx = (r(2, 1) - r(1, 2)) / s;
                qy = (r(0, 2) - r(2, 0)) / s;
                qz = (r(1, 0) - r(0, 1)) / s;
            } else if (r(0, 0) > r(1, 1) && r(0, 0) > r(2, 2)) {
                const T s = T{2} * std::sqrt(T{1} + r(0, 0) - r(1, 1) - r(2, 2));
                qw = (r(2, 1) - r(1, 2)) / s;
                qx = static_cast<T>(0.25) * s;
                qy = (r(0, 1) + r(1, 0)) / s;
                qz = (r(0, 2) + r(2, 0)) / s;
            } else if (r(1, 1) > r(2, 2)) {
                const T s = T{2} * std::sqrt(T{1} + r(1, 1) - r(0, 0) - r(2, 2));
                qw = (r(0, 2) - r(2, 0)) / s;
                qx = (r(0, 1) + r(1, 0)) / s;
                qy = static_cast<T>(0.25) * s;
                qz = (r(1, 2) + r(2, 1)) / s;
            } else {
                const T s = T{2} * std::sqrt(T{1} + r(2, 2) - r(0, 0) - r(1, 1));
                qw = (r(1, 0) - r(0, 1)) / s;
                qx = (r(0, 2) + r(2, 0)) / s;
                qy = (r(1, 2) + r(2, 1)) / s;
                qz = static_cast<T>(0.25) * s;
            }
            if (qw < T{0}) {
                qw = -qw;
                qx = -qx;
                qy = -qy;
                qz = -qz;
            }
            const Vec<T, 3> qv{{qx, qy, qz}};
            const T qn = norm(qv);
            if (qn < static_cast<T>(1e-7)) return (T{2} / qw) * qv;
            const T ang = T{2} * std::atan2(qn, qw);
            return (ang / qn) * qv;
        }
        const T c = static_cast<T>(0.5) * theta / std::sin(theta);
        return c * v;
    }

    constexpr SO3 inverse() const { return SO3{r.transpose()}; }
    constexpr SO3 operator*(const SO3& o) const { return SO3{r * o.r}; }
    constexpr Vec<T, 3> act(const Vec<T, 3>& v) const { return r * v; }
};

}  // namespace kalma
