#pragma once

#include <algorithm>
#include <limits>

namespace kalma {

template <typename T>
class PID {
public:
    T kp{};
    T ki{};
    T kd{};
    T u_min{-std::numeric_limits<T>::infinity()};
    T u_max{std::numeric_limits<T>::infinity()};

    constexpr PID(T kp_, T ki_, T kd_, T u_min_, T u_max_)
        : kp(kp_), ki(ki_), kd(kd_), u_min(u_min_), u_max(u_max_) {}

    constexpr void reset() {
        integral_ = T{0};
        prev_error_ = T{0};
        has_prev_ = false;
    }

    constexpr T step(T error, T dt) {
        const T d_err = has_prev_ ? (error - prev_error_) / dt : T{0};
        prev_error_ = error;
        has_prev_ = true;

        const T cand_i = integral_ + error * dt;
        const T u_unsat = kp * error + ki * cand_i + kd * d_err;
        const bool sat_high = (u_unsat > u_max) && (error > T{0});
        const bool sat_low = (u_unsat < u_min) && (error < T{0});
        if (!(sat_high || sat_low)) {
            integral_ = cand_i;
            return std::clamp(u_unsat, u_min, u_max);
        }
        return std::clamp(kp * error + ki * integral_ + kd * d_err, u_min, u_max);
    }

private:
    T integral_{0};
    T prev_error_{0};
    bool has_prev_{false};
};

}  // namespace kalma
