#pragma once

#include <algorithm>
#include <cmath>

#include "kalma/mat.hpp"
#include "kalma/pid.hpp"
#include "kalma/so3.hpp"

namespace kalma {

template <typename T>
struct FixedWingParams {
    T mass{static_cast<T>(2.0)};
    Mat<T, 3, 3> inertia = []() {
        Mat<T, 3, 3> j = Mat<T, 3, 3>::zeros();
        j(0, 0) = static_cast<T>(0.08);
        j(1, 1) = static_cast<T>(0.12);
        j(2, 2) = static_cast<T>(0.18);
        return j;
    }();
    T wing_area{static_cast<T>(0.55)};
    T wingspan{static_cast<T>(2.2)};
    T chord{static_cast<T>(0.25)};
    T rho{static_cast<T>(1.225)};
    T c_l0{static_cast<T>(0.28)};
    T c_l_alpha{static_cast<T>(3.45)};
    T c_d0{static_cast<T>(0.03)};
    T c_d_alpha{static_cast<T>(0.30)};
    T c_m0{static_cast<T>(-0.02)};
    T c_m_alpha{static_cast<T>(-0.38)};
    T c_m_q{static_cast<T>(-3.6)};
    T c_l_p{static_cast<T>(-0.26)};
    T c_n_r{static_cast<T>(-0.35)};
    T c_l_da{static_cast<T>(0.08)};
    T c_m_de{static_cast<T>(-0.50)};
    T c_n_dr{static_cast<T>(-0.032)};
    T max_thrust{static_cast<T>(15.0)};
    T gravity{static_cast<T>(9.80665)};
};

template <typename T>
struct FixedWingState {
    Vec<T, 3> p{};
    Vec<T, 3> v{};
    SO3<T> rot = SO3<T>::identity();
    Vec<T, 3> omega{};
};

template <typename T>
struct FixedWingControls {
    T throttle{static_cast<T>(0.4)};
    T aileron{T{0}};
    T elevator{T{0}};
    T rudder{T{0}};
};

// nonlinear 6-dof fixed-wing aircraft integrated via rk4 on so(3) (flu body, enu z-up world)
template <typename T>
class FixedWing6DoF {
public:
    FixedWingParams<T> params{};
    Mat<T, 3, 3> j_inv = Mat<T, 3, 3>::identity();

    explicit FixedWing6DoF(const FixedWingParams<T>& p = FixedWingParams<T>{})
        : params(p), j_inv(invert3x3(p.inertia)) {}

    void forces_moments(
        const Vec<T, 3>& v_world,
        const SO3<T>& rot,
        const Vec<T, 3>& omega,
        T throttle,
        T aileron,
        T elevator,
        T rudder,
        const Vec<T, 3>& wind,
        Vec<T, 3>& f_world_out,
        Vec<T, 3>& m_body_out
    ) const {
        const Vec<T, 3> v_body = rot.inverse().act(v_world - wind);
        const T va = norm(v_body);
        const Vec<T, 3> f_grav{{T{0}, T{0}, -params.mass * params.gravity}};
        if (va < static_cast<T>(1e-3)) {
            f_world_out = rot.act(Vec<T, 3>{{throttle * params.max_thrust, T{0}, T{0}}}) + f_grav;
            m_body_out = Vec<T, 3>::zeros();
            return;
        }

        const T alpha = std::atan2(-v_body[2], v_body[0]);
        const T qbar = static_cast<T>(0.5) * params.rho * va * va;
        const T cl = params.c_l0 + params.c_l_alpha * alpha;
        const T cd = params.c_d0 + params.c_d_alpha * (alpha * alpha);
        const T lift = qbar * params.wing_area * cl;
        const T drag = qbar * params.wing_area * cd;

        const T ca = std::cos(alpha);
        const T sa = std::sin(alpha);
        const T fx = -drag * ca + lift * sa + throttle * params.max_thrust;
        const T fz = drag * sa + lift * ca;
        f_world_out = rot.act(Vec<T, 3>{{fx, T{0}, fz}}) + f_grav;

        // frd aerodynamic moment model transformed to flu body (+L, -M, -N)
        const T p_rate = omega[0];
        const T q_rate = -omega[1];
        const T r_rate = -omega[2];
        const T roll_frd = qbar * params.wing_area * params.wingspan *
            (params.c_l_p * (static_cast<T>(0.5) * params.wingspan * p_rate / va) + params.c_l_da * aileron);
        const T pitch_frd = qbar * params.wing_area * params.chord *
            (params.c_m0 + params.c_m_alpha * alpha +
             params.c_m_q * (static_cast<T>(0.5) * params.chord * q_rate / va) + params.c_m_de * elevator);
        const T yaw_frd = qbar * params.wing_area * params.wingspan *
            (params.c_n_r * (static_cast<T>(0.5) * params.wingspan * r_rate / va) + params.c_n_dr * rudder);
        m_body_out = Vec<T, 3>{{roll_frd, -pitch_frd, -yaw_frd}};
    }

    FixedWingState<T> step(
        const FixedWingState<T>& state,
        const FixedWingControls<T>& u,
        T dt,
        const Vec<T, 3>& wind = Vec<T, 3>::zeros()
    ) const {
        const T thr = std::clamp(u.throttle, T{0}, T{1});
        const T da = std::clamp(u.aileron, static_cast<T>(-0.5), static_cast<T>(0.5));
        const T de = std::clamp(u.elevator, static_cast<T>(-0.5), static_cast<T>(0.5));
        const T dr = std::clamp(u.rudder, static_cast<T>(-0.5), static_cast<T>(0.5));

        auto deriv = [&](const Vec<T, 3>& v, const SO3<T>& r, const Vec<T, 3>& w,
                         Vec<T, 3>& dp, Vec<T, 3>& dv, Vec<T, 3>& dw) {
            Vec<T, 3> fw{};
            Vec<T, 3> mb{};
            forces_moments(v, r, w, thr, da, de, dr, wind, fw, mb);
            dp = v;
            dv = fw * (T{1} / params.mass);
            dw = j_inv * (mb - cross(w, params.inertia * w));
        };

        const Vec<T, 3>& p0 = state.p;
        const Vec<T, 3>& v0 = state.v;
        const SO3<T>& r0 = state.rot;
        const Vec<T, 3>& w0 = state.omega;

        Vec<T, 3> kp1{}, kv1{}, kw1{};
        deriv(v0, r0, w0, kp1, kv1, kw1);
        const SO3<T> r1 = r0 * SO3<T>::exp(static_cast<T>(0.5) * dt * w0);
        const Vec<T, 3> w1 = w0 + static_cast<T>(0.5) * dt * kw1;

        Vec<T, 3> kp2{}, kv2{}, kw2{};
        deriv(v0 + static_cast<T>(0.5) * dt * kv1, r1, w1, kp2, kv2, kw2);
        const SO3<T> r2 = r0 * SO3<T>::exp(static_cast<T>(0.5) * dt * w1);
        const Vec<T, 3> w2 = w0 + static_cast<T>(0.5) * dt * kw2;

        Vec<T, 3> kp3{}, kv3{}, kw3{};
        deriv(v0 + static_cast<T>(0.5) * dt * kv2, r2, w2, kp3, kv3, kw3);
        const SO3<T> r3 = r0 * SO3<T>::exp(dt * w2);
        const Vec<T, 3> w3 = w0 + dt * kw3;

        Vec<T, 3> kp4{}, kv4{}, kw4{};
        deriv(v0 + dt * kv3, r3, w3, kp4, kv4, kw4);

        const T c6 = dt / T{6};
        FixedWingState<T> next{};
        next.p = p0 + c6 * (kp1 + T{2} * kp2 + T{2} * kp3 + kp4);
        next.v = v0 + c6 * (kv1 + T{2} * kv2 + T{2} * kv3 + kv4);
        next.omega = w0 + c6 * (kw1 + T{2} * kw2 + T{2} * kw3 + kw4);
        next.rot = r0 * SO3<T>::exp(c6 * (w0 + T{2} * w1 + T{2} * w2 + w3));
        return next;
    }
};

template <typename T>
constexpr T wrap_angle_pi(T angle) {
    const T pi_val = SO3<T>::pi();
    const T two_pi = T{2} * pi_val;
    T a = std::fmod(angle + pi_val, two_pi);
    if (a < T{0}) a += two_pi;
    return a - pi_val;
}

// tecs energy + banked-turn lateral autopilot for flu/enu fixed-wing aircraft
// note on flu euler conventions:
//   - roll > 0  (right wing down): turns right (decreasing enu yaw), driven by +aileron
//   - pitch > 0 (nose down in zyx flu): decreases altitude, whereas nose-up climb has pitch < 0;
//     in frd->flu aero mapping, negative elevator (de < 0) produces positive frd pitch-up moment (-M_flu < 0 -> nose up)
template <typename T>
class FixedWingAutopilot {
public:
    PID<T> energy_pid{static_cast<T>(0.018), static_cast<T>(0.004), static_cast<T>(0.002), static_cast<T>(-0.35), static_cast<T>(0.55)};
    PID<T> balance_pid{static_cast<T>(0.014), static_cast<T>(0.003), static_cast<T>(0.003), static_cast<T>(-0.32), static_cast<T>(0.32)};
    T trim_throttle{static_cast<T>(0.38)};
    T trim_elevator{static_cast<T>(-0.08)};
    T max_bank{static_cast<T>(0.62)};
    T kp_heading{static_cast<T>(1.35)};
    T kp_roll{static_cast<T>(1.45)};
    T kd_roll{static_cast<T>(0.22)};
    T kp_pitch{static_cast<T>(1.55)};
    T kd_pitch{static_cast<T>(0.28)};
    T kd_yaw{static_cast<T>(0.25)};
    T gravity{static_cast<T>(9.80665)};

    static void extract_euler_zyx(const Mat<T, 3, 3>& r, T& roll, T& pitch, T& yaw) {
        roll = std::atan2(r(2, 1), r(2, 2));
        const T sp = std::clamp(-r(2, 0), T{-1}, T{1});
        pitch = std::asin(sp);
        yaw = std::atan2(r(1, 0), r(0, 0));
    }

    FixedWingControls<T> compute_loiter(
        const FixedWingState<T>& state,
        const Vec<T, 2>& orbit_center,
        T orbit_radius,
        T target_alt,
        T target_va,
        T dt,
        T orbit_dir = T{1}  // +1 = ccw in enu, -1 = cw in enu
    ) {
        T roll{}, pitch{}, yaw{};
        extract_euler_zyx(state.rot.r, roll, pitch, yaw);

        const T va = std::max(norm(state.v), static_cast<T>(3.0));
        const T alt = state.p[2];

        // tecs specific energy & energy distribution errors
        const T e_cur = gravity * alt + static_cast<T>(0.5) * va * va;
        const T e_ref = gravity * target_alt + static_cast<T>(0.5) * target_va * target_va;
        const T b_cur = gravity * alt - static_cast<T>(0.5) * va * va;
        const T b_ref = gravity * target_alt - static_cast<T>(0.5) * target_va * target_va;

        const T throttle = std::clamp(trim_throttle + energy_pid.step(e_ref - e_cur, dt), T{0}, T{1});
        // positive climb_angle_cmd means nose up; in flu zyx euler, nose-up corresponds to pitch < 0
        const T climb_cmd = balance_pid.step(b_ref - b_cur, dt);
        const T pitch_des = -climb_cmd;

        // beard & mclain vector-field orbit guidance in enu
        const T dx = state.p[0] - orbit_center[0];
        const T dy = state.p[1] - orbit_center[1];
        const T d_rad = std::max(std::hypot(dx, dy), static_cast<T>(0.5));
        const T course_angle = std::atan2(dy, dx);
        const T k_orbit = static_cast<T>(2.2);
        const T psi_d = course_angle + orbit_dir * (SO3<T>::pi() * static_cast<T>(0.5) +
                        std::atan(k_orbit * (d_rad - orbit_radius) / std::max(orbit_radius, T{1})));

        const T ground_course = (std::hypot(state.v[0], state.v[1]) > T{1})
            ? std::atan2(state.v[1], state.v[0])
            : yaw;
        const T hdg_err = wrap_angle_pi<T>(psi_d - ground_course);

        // in flu/enu: positive yaw rate (+z) requires banking left (roll < 0)
        const T ff_bank = -orbit_dir * std::atan2(va * va, gravity * std::max(orbit_radius, T{5}));
        const T roll_des = std::clamp(ff_bank - kp_heading * hdg_err, -max_bank, max_bank);

        // flu moment mapping:
        //   +aileron -> +roll moment (+x_flu)
        //   -elevator -> nose-up moment (-y_flu -> decreases zyx pitch toward negative)
        const T aileron = std::clamp(
            kp_roll * (roll_des - roll) - kd_roll * state.omega[0],
            static_cast<T>(-0.45),
            static_cast<T>(0.45)
        );
        const T bank_ff = -static_cast<T>(0.18) * (roll * roll);
        const T elevator = std::clamp(
            trim_elevator + bank_ff + kp_pitch * (pitch_des - pitch) + kd_pitch * state.omega[1],
            static_cast<T>(-0.45),
            static_cast<T>(0.45)
        );
        const T coord_r = -(gravity / va) * std::tan(roll);
        const T rudder = std::clamp(
            -kd_yaw * (state.omega[2] - coord_r),
            static_cast<T>(-0.35),
            static_cast<T>(0.35)
        );

        return FixedWingControls<T>{throttle, aileron, elevator, rudder};
    }
};

}  // namespace kalma
