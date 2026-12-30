#pragma once

#include <algorithm>
#include <cmath>

#include "kalma/so3.hpp"

namespace kalma {

template <typename T>
struct LeeOutput {
    T thrust{};
    Vec<T, 3> moment{};
};

template <typename T>
class LeeGeometricSE3 {
public:
    T mass{static_cast<T>(1.2)};
    Mat<T, 3, 3> inertia = Mat<T, 3, 3>::identity();
    Vec<T, 3> kp{{static_cast<T>(6.0), static_cast<T>(6.0), static_cast<T>(8.0)}};
    Vec<T, 3> kv{{static_cast<T>(4.0), static_cast<T>(4.0), static_cast<T>(5.0)}};
    Vec<T, 3> k_r{{static_cast<T>(2.5), static_cast<T>(2.5), static_cast<T>(1.0)}};
    Vec<T, 3> k_w{{static_cast<T>(0.35), static_cast<T>(0.35), static_cast<T>(0.2)}};
    T gravity{static_cast<T>(9.80665)};
    T max_thrust{static_cast<T>(30.0)};

    LeeOutput<T> compute(
        const Vec<T, 3>& p,
        const Vec<T, 3>& v,
        const SO3<T>& rot,
        const Vec<T, 3>& omega,
        const Vec<T, 3>& p_d,
        const Vec<T, 3>& v_d = Vec<T, 3>::zeros(),
        const Vec<T, 3>& a_d = Vec<T, 3>::zeros(),
        T yaw_d = T{0}
    ) const {
        const Vec<T, 3> e3{{T{0}, T{0}, T{1}}};
        const Vec<T, 3> e_p = p - p_d;
        const Vec<T, 3> e_v = v - v_d;
        const Vec<T, 3> f_des = -(kp.hadamard(e_p)) - kv.hadamard(e_v) + mass * (gravity * e3 + a_d);
        const T f_norm = norm(f_des);
        const Vec<T, 3> b3_d = (f_norm < static_cast<T>(1e-6)) ? e3 : (f_des * (T{1} / f_norm));

        T thrust = dot(f_des, rot.r.col(2));
        thrust = std::clamp(thrust, T{0}, max_thrust);

        Vec<T, 3> b1_c{{std::cos(yaw_d), std::sin(yaw_d), T{0}}};
        Vec<T, 3> b2_raw = cross(b3_d, b1_c);
        if (norm(b2_raw) < static_cast<T>(1e-5)) {
            b1_c = Vec<T, 3>{{T{1}, T{0}, T{0}}};
            b2_raw = cross(b3_d, b1_c);
            if (norm(b2_raw) < static_cast<T>(1e-5)) {
                b1_c = Vec<T, 3>{{T{0}, T{1}, T{0}}};
                b2_raw = cross(b3_d, b1_c);
            }
        }
        const Vec<T, 3> b2_d = b2_raw * (T{1} / norm(b2_raw));
        const Vec<T, 3> b1_d = cross(b2_d, b3_d);

        Mat<T, 3, 3> r_d{};
        for (std::size_t i = 0; i < 3; ++i) {
            r_d(i, 0) = b1_d[i];
            r_d(i, 1) = b2_d[i];
            r_d(i, 2) = b3_d[i];
        }

        const Mat<T, 3, 3> rt_rd = rot.r.transpose() * r_d;
        const Vec<T, 3> e_r = static_cast<T>(0.5) * vee_skew(r_d.transpose() * rot.r - rt_rd);
        const Vec<T, 3> e_w = omega;
        const Vec<T, 3> gyro = cross(omega, inertia * omega);
        const Vec<T, 3> moment = -(k_r.hadamard(e_r)) - k_w.hadamard(e_w) + gyro;
        return LeeOutput<T>{thrust, moment};
    }
};

}  // namespace kalma
