#pragma once

#include <algorithm>
#include <cmath>

#include "kalma/mat.hpp"

namespace kalma {

template <typename T>
struct MixerWrench {
    T thrust{};
    Vec<T, 3> moment{};
};

// quad-x motor allocation (flu body frame, matches kalma.embedded.QuadXMixer)
template <typename T>
class QuadXMixer {
public:
    T arm_length{static_cast<T>(0.25)};
    T k_yaw{static_cast<T>(0.02)};
    T f_min{T{0}};
    T f_max{static_cast<T>(10.0)};

    constexpr QuadXMixer(T arm_len, T ky = static_cast<T>(0.02), T mn = T{0}, T mx = static_cast<T>(10.0))
        : arm_length(arm_len), k_yaw(ky), f_min(mn), f_max(mx) {}

    MixerWrench<T> mix_forward(const Vec<T, 4>& f) const {
        const T d = arm_length / std::sqrt(T{2});
        return MixerWrench<T>{
            f[0] + f[1] + f[2] + f[3],
            Vec<T, 3>{{
                d * (-f[0] + f[1] + f[2] - f[3]),
                d * (-f[0] + f[1] - f[2] + f[3]),
                k_yaw * (f[0] + f[1] - f[2] - f[3]),
            }},
        };
    }

    Vec<T, 4> allocate(T thrust, const Vec<T, 3>& moment) const {
        const T d = arm_length / std::sqrt(T{2});
        const T t_part = static_cast<T>(0.25) * thrust;
        const T rx = moment[0] / (T{4} * d);
        const T ry = moment[1] / (T{4} * d);
        const T rz = moment[2] / (T{4} * k_yaw);
        return Vec<T, 4>{{
            std::clamp(t_part - rx - ry + rz, f_min, f_max),
            std::clamp(t_part + rx + ry + rz, f_min, f_max),
            std::clamp(t_part + rx - ry - rz, f_min, f_max),
            std::clamp(t_part - rx + ry - rz, f_min, f_max),
        }};
    }
};

}  // namespace kalma
