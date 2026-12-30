#pragma once

#include <cmath>

#include "kalma/so3.hpp"

namespace kalma {

// hamilton unit quaternion [w, x, y, z]
template <typename T>
struct UnitQuaternion {
    T w{T{1}};
    T x{T{0}};
    T y{T{0}};
    T z{T{0}};

    static constexpr UnitQuaternion identity() { return UnitQuaternion{}; }

    UnitQuaternion normalized() const {
        const T n = std::sqrt(w * w + x * x + y * y + z * z);
        return UnitQuaternion{w / n, x / n, y / n, z / n};
    }

    static UnitQuaternion from_rotvec(const Vec<T, 3>& phi) {
        const T theta = norm(phi);
        T c{};
        T s{};
        if (theta < static_cast<T>(1e-4)) {
            const T t2 = theta * theta;
            const T t4 = t2 * t2;
            c = T{1} - t2 / T{8} + t4 / T{384};
            s = static_cast<T>(0.5) - t2 / T{48} + t4 / T{3840};
        } else {
            const T half = static_cast<T>(0.5) * theta;
            c = std::cos(half);
            s = std::sin(half) / theta;
        }
        return UnitQuaternion{c, s * phi[0], s * phi[1], s * phi[2]}.normalized();
    }

    constexpr UnitQuaternion conjugate() const { return UnitQuaternion{w, -x, -y, -z}; }
    constexpr UnitQuaternion inverse() const { return conjugate(); }

    UnitQuaternion operator*(const UnitQuaternion& o) const {
        return UnitQuaternion{
            w * o.w - x * o.x - y * o.y - z * o.z,
            w * o.x + x * o.w + y * o.z - z * o.y,
            w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w,
        }.normalized();
    }

    constexpr Vec<T, 3> rotate(const Vec<T, 3>& v) const {
        const Vec<T, 3> u{{x, y, z}};
        const Vec<T, 3> uv = cross(u, v);
        return v + T{2} * (w * uv + cross(u, uv));
    }

    SO3<T> to_so3() const {
        Mat<T, 3, 3> r{};
        r(0, 0) = T{1} - T{2} * (y * y + z * z);
        r(0, 1) = T{2} * (x * y - w * z);
        r(0, 2) = T{2} * (x * z + w * y);
        r(1, 0) = T{2} * (x * y + w * z);
        r(1, 1) = T{1} - T{2} * (x * x + z * z);
        r(1, 2) = T{2} * (y * z - w * x);
        r(2, 0) = T{2} * (x * z - w * y);
        r(2, 1) = T{2} * (y * z + w * x);
        r(2, 2) = T{1} - T{2} * (x * x + y * y);
        return SO3<T>{r};
    }

    UnitQuaternion slerp(const UnitQuaternion& other, T alpha) const {
        T dot_q = w * other.w + x * other.x + y * other.y + z * other.z;
        UnitQuaternion q1 = other;
        if (dot_q < T{0}) {
            dot_q = -dot_q;
            q1 = UnitQuaternion{-other.w, -other.x, -other.y, -other.z};
        }
        if (dot_q > T{1} - static_cast<T>(1e-6)) {
            const T s0 = T{1} - alpha;
            return UnitQuaternion{
                s0 * w + alpha * q1.w,
                s0 * x + alpha * q1.x,
                s0 * y + alpha * q1.y,
                s0 * z + alpha * q1.z,
            }.normalized();
        }
        const T theta = std::acos(dot_q);
        const T sin_t = std::sin(theta);
        const T s0 = std::sin((T{1} - alpha) * theta) / sin_t;
        const T s1 = std::sin(alpha * theta) / sin_t;
        return UnitQuaternion{
            s0 * w + s1 * q1.w,
            s0 * x + s1 * q1.x,
            s0 * y + s1 * q1.y,
            s0 * z + s1 * q1.z,
        }.normalized();
    }
};

}  // namespace kalma
