#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "kalma/fixed_wing.hpp"
#include "kalma/mat.hpp"
#include "kalma/pid.hpp"
#include "kalma/rk4.hpp"

namespace kalma {

template <typename T>
struct RoverState {
    T x{T{0}};
    T y{T{0}};
    T yaw{T{0}};
    T v{T{0}};
};

// nonlinear ackermann bicycle kinematics/dynamics integrated via rk4 + stanley tracker
template <typename T>
class AckermannRover {
public:
    T wheelbase{static_cast<T>(0.65)};
    T max_steer{static_cast<T>(0.58)};
    T max_accel{static_cast<T>(3.5)};
    T drag_coeff{static_cast<T>(0.12)};

    RoverState<T> step(const RoverState<T>& s, T accel_cmd, T steer_cmd, T dt) const {
        const T a_clamped = std::clamp(accel_cmd, -max_accel, max_accel);
        const T delta = std::clamp(steer_cmd, -max_steer, max_steer);
        const T tan_d = std::tan(delta);
        const T L = wheelbase;
        const T cd = drag_coeff;

        Vec<T, 4> y0{{s.x, s.y, s.yaw, s.v}};
        const Vec<T, 4> yn = rk4_step(
            [&](T, const Vec<T, 4>& q) {
                const T vel = q[3];
                return Vec<T, 4>{{
                    vel * std::cos(q[2]),
                    vel * std::sin(q[2]),
                    (vel / L) * tan_d,
                    a_clamped - cd * vel,
                }};
            },
            T{0},
            y0,
            dt
        );
        return RoverState<T>{yn[0], yn[1], wrap_angle_pi<T>(yn[2]), yn[3]};
    }
};

template <typename T>
class StanleyAutopilot {
public:
    T k_gain{static_cast<T>(1.8)};
    T k_soft{static_cast<T>(0.15)};
    T max_steer{static_cast<T>(0.58)};
    PID<T> speed_pid{static_cast<T>(2.4), static_cast<T>(0.45), static_cast<T>(0.08), static_cast<T>(-3.5), static_cast<T>(3.5)};

    T compute_steering(
        const RoverState<T>& s,
        const Vec<T, 2>& seg_a,
        const Vec<T, 2>& seg_b
    ) const {
        const T tx = seg_b[0] - seg_a[0];
        const T ty = seg_b[1] - seg_a[1];
        const T path_yaw = std::atan2(ty, tx);
        const T hdg_err = wrap_angle_pi<T>(path_yaw - s.yaw);
        const T rx = seg_a[0] - s.x;
        const T ry = seg_a[1] - s.y;
        const T cross_track = std::sin(path_yaw) * rx - std::cos(path_yaw) * ry;
        const T steer = wrap_angle_pi<T>(
            hdg_err - std::atan2(k_gain * cross_track, std::abs(s.v) + k_soft)
        );
        return std::clamp(steer, -max_steer, max_steer);
    }

    T compute_accel(T v_meas, T v_ref, T dt) {
        return speed_pid.step(v_ref - v_meas, dt);
    }
};

// dshot 16-bit frame encoder/decoder with 4-bit xor crc (no heap allocation)
inline constexpr std::uint16_t dshot_encode_u16(std::uint16_t throttle_11bit, bool telemetry = false) {
    const std::uint16_t thr = static_cast<std::uint16_t>(throttle_11bit & 0x07FFu);
    const std::uint16_t packet12 = static_cast<std::uint16_t>((thr << 1u) | (telemetry ? 1u : 0u));
    const std::uint16_t crc = static_cast<std::uint16_t>(
        (packet12 ^ (packet12 >> 4u) ^ (packet12 >> 8u)) & 0x0Fu
    );
    return static_cast<std::uint16_t>((packet12 << 4u) | crc);
}

inline constexpr bool dshot_decode_u16(std::uint16_t frame, std::uint16_t& throttle_out, bool& telemetry_out) {
    const std::uint16_t packet12 = static_cast<std::uint16_t>((frame >> 4u) & 0x0FFFu);
    const std::uint16_t crc_recv = static_cast<std::uint16_t>(frame & 0x0Fu);
    const std::uint16_t crc_exp = static_cast<std::uint16_t>(
        (packet12 ^ (packet12 >> 4u) ^ (packet12 >> 8u)) & 0x0Fu
    );
    if (crc_recv != crc_exp) return false;
    throttle_out = static_cast<std::uint16_t>((packet12 >> 1u) & 0x07FFu);
    telemetry_out = (packet12 & 1u) != 0u;
    return true;
}

}  // namespace kalma
