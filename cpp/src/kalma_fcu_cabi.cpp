#include <algorithm>
#include <cmath>
#include <cstdint>

#include "kalma/eskf.hpp"
#include "kalma/fixed_wing.hpp"
#include "kalma/lee_se3.hpp"
#include "kalma/mixer.hpp"
#include "kalma/rover.hpp"

#if defined(_WIN32)
#define KALMA_API __declspec(dllexport)
#else
#define KALMA_API __attribute__((visibility("default")))
#endif

namespace {

template <typename T>
struct QuadFCUInstance {
    kalma::ESKF<T> eskf;
    kalma::LeeGeometricSE3<T> ctrl;
    kalma::QuadXMixer<T> mixer;

    QuadFCUInstance(const double* init_p, const double* init_q_wxyz, double mass, const double* inertia_diag, double arm_len, double k_yaw, double max_thrust)
        : eskf(
              [&]() {
                  kalma::ESKFState<T> s{};
                  s.p = kalma::Vec<T, 3>{{static_cast<T>(init_p[0]), static_cast<T>(init_p[1]), static_cast<T>(init_p[2])}};
                  s.q = kalma::UnitQuaternion<T>{
                      static_cast<T>(init_q_wxyz[0]),
                      static_cast<T>(init_q_wxyz[1]),
                      static_cast<T>(init_q_wxyz[2]),
                      static_cast<T>(init_q_wxyz[3])
                  }.normalized();
                  s.cov = static_cast<T>(0.04) * kalma::Mat<T, 15, 15>::identity();
                  return s;
              }(),
              kalma::IMUNoiseModel<T>{}
          ),
          ctrl(),
          mixer(static_cast<T>(arm_len), static_cast<T>(k_yaw), T{0}, static_cast<T>(max_thrust * 0.25)) {
        ctrl.mass = static_cast<T>(mass);
        ctrl.max_thrust = static_cast<T>(max_thrust);
        ctrl.inertia = kalma::Mat<T, 3, 3>::zeros();
        ctrl.inertia(0, 0) = static_cast<T>(inertia_diag[0]);
        ctrl.inertia(1, 1) = static_cast<T>(inertia_diag[1]);
        ctrl.inertia(2, 2) = static_cast<T>(inertia_diag[2]);
        ctrl.kp = kalma::Vec<T, 3>{{static_cast<T>(8.5), static_cast<T>(8.5), static_cast<T>(11.0)}};
        ctrl.kv = kalma::Vec<T, 3>{{static_cast<T>(5.0), static_cast<T>(5.0), static_cast<T>(6.2)}};
        ctrl.k_r = kalma::Vec<T, 3>{{static_cast<T>(3.0), static_cast<T>(3.0), static_cast<T>(1.2)}};
        ctrl.k_w = kalma::Vec<T, 3>{{static_cast<T>(0.38), static_cast<T>(0.38), static_cast<T>(0.22)}};
    }

    void step_imu_and_control(
        const double* accel_meas,
        const double* gyro_meas,
        double dt,
        int has_pos_meas,
        const double* pos_meas,
        double pos_std,
        const double* ref_p,
        const double* ref_v,
        const double* ref_a,
        double ref_yaw,
        double* out_motors,
        std::uint16_t* out_dshot,
        double* out_est_state
    ) {
        const kalma::Vec<T, 3> acc{{static_cast<T>(accel_meas[0]), static_cast<T>(accel_meas[1]), static_cast<T>(accel_meas[2])}};
        const kalma::Vec<T, 3> gyr{{static_cast<T>(gyro_meas[0]), static_cast<T>(gyro_meas[1]), static_cast<T>(gyro_meas[2])}};
        eskf.predict(acc, gyr, static_cast<T>(dt));

        if (has_pos_meas != 0) {
            const kalma::Vec<T, 3> z{{static_cast<T>(pos_meas[0]), static_cast<T>(pos_meas[1]), static_cast<T>(pos_meas[2])}};
            const T var = static_cast<T>(pos_std * pos_std);
            eskf.update_position(z, var * kalma::Mat<T, 3, 3>::identity());
        }

        const auto& st = eskf.state;
        const kalma::Vec<T, 3> w_unbiased = gyr - st.bg;
        const kalma::Vec<T, 3> pd{{static_cast<T>(ref_p[0]), static_cast<T>(ref_p[1]), static_cast<T>(ref_p[2])}};
        const kalma::Vec<T, 3> vd{{static_cast<T>(ref_v[0]), static_cast<T>(ref_v[1]), static_cast<T>(ref_v[2])}};
        const kalma::Vec<T, 3> ad{{static_cast<T>(ref_a[0]), static_cast<T>(ref_a[1]), static_cast<T>(ref_a[2])}};

        const auto cmd = ctrl.compute(st.p, st.v, st.q.to_so3(), w_unbiased, pd, vd, ad, static_cast<T>(ref_yaw));
        const kalma::Vec<T, 4> m = mixer.allocate(cmd.thrust, cmd.moment);
        const T span = std::max(mixer.f_max - mixer.f_min, static_cast<T>(1e-6));

        for (std::size_t i = 0; i < 4; ++i) {
            out_motors[i] = static_cast<double>(m[i]);
            const T norm_t = std::clamp((m[i] - mixer.f_min) / span, T{0}, T{1});
            const auto thr11 = static_cast<std::uint16_t>(48.0 + static_cast<double>(norm_t) * (2047.0 - 48.0));
            out_dshot[i] = kalma::dshot_encode_u16(thr11, false);
        }

        // pack [p(3), v(3), q_wxyz(4), ba(3), bg(3), trace_cov(1)] = 17 doubles
        for (std::size_t i = 0; i < 3; ++i) {
            out_est_state[i] = static_cast<double>(st.p[i]);
            out_est_state[3 + i] = static_cast<double>(st.v[i]);
            out_est_state[10 + i] = static_cast<double>(st.ba[i]);
            out_est_state[13 + i] = static_cast<double>(st.bg[i]);
        }
        out_est_state[6] = static_cast<double>(st.q.w);
        out_est_state[7] = static_cast<double>(st.q.x);
        out_est_state[8] = static_cast<double>(st.q.y);
        out_est_state[9] = static_cast<double>(st.q.z);
        T tr = T{0};
        for (std::size_t i = 0; i < 15; ++i) tr += st.cov(i, i);
        out_est_state[16] = static_cast<double>(tr);
    }
};

struct FixedWingSession {
    kalma::FixedWing6DoF<double> plant{};
    kalma::FixedWingState<double> state{};
    kalma::FixedWingAutopilot<double> ap{};
    kalma::ESKF<double> eskf;

    FixedWingSession(const double* init_p, const double* init_v, double init_yaw)
        : plant(),
          state(),
          ap(),
          eskf(
              [&]() {
                  kalma::ESKFState<double> s{};
                  s.p = kalma::Vec<double, 3>{{init_p[0], init_p[1], init_p[2]}};
                  s.v = kalma::Vec<double, 3>{{init_v[0], init_v[1], init_v[2]}};
                  s.q = kalma::UnitQuaternion<double>::from_rotvec(kalma::Vec<double, 3>{{0.0, 0.0, init_yaw}});
                  s.cov = 0.08 * kalma::Mat<double, 15, 15>::identity();
                  return s;
              }(),
              kalma::IMUNoiseModel<double>{}
          ) {
        state.p = kalma::Vec<double, 3>{{init_p[0], init_p[1], init_p[2]}};
        state.v = kalma::Vec<double, 3>{{init_v[0], init_v[1], init_v[2]}};
        state.rot = kalma::SO3<double>::exp(kalma::Vec<double, 3>{{0.0, 0.0, init_yaw}});
    }
};

struct RoverSession {
    kalma::AckermannRover<double> plant{};
    kalma::RoverState<double> state{};
    kalma::StanleyAutopilot<double> ap{};
};

}  // namespace

extern "C" {

KALMA_API void* kalma_quad_fcu_create(
    int use_float_stm32,
    const double* init_p,
    const double* init_q_wxyz,
    double mass,
    const double* inertia_diag,
    double arm_len,
    double k_yaw,
    double max_thrust
) {
    if (use_float_stm32 != 0) {
        return new QuadFCUInstance<float>(init_p, init_q_wxyz, mass, inertia_diag, arm_len, k_yaw, max_thrust);
    }
    return new QuadFCUInstance<double>(init_p, init_q_wxyz, mass, inertia_diag, arm_len, k_yaw, max_thrust);
}

KALMA_API void kalma_quad_fcu_destroy(void* handle, int use_float_stm32) {
    if (!handle) return;
    if (use_float_stm32 != 0) {
        delete static_cast<QuadFCUInstance<float>*>(handle);
    } else {
        delete static_cast<QuadFCUInstance<double>*>(handle);
    }
}

KALMA_API void kalma_quad_fcu_step(
    void* handle,
    int use_float_stm32,
    const double* accel_meas,
    const double* gyro_meas,
    double dt,
    int has_pos_meas,
    const double* pos_meas,
    double pos_std,
    const double* ref_p,
    const double* ref_v,
    const double* ref_a,
    double ref_yaw,
    double* out_motors,
    std::uint16_t* out_dshot,
    double* out_est_state
) {
    if (use_float_stm32 != 0) {
        static_cast<QuadFCUInstance<float>*>(handle)->step_imu_and_control(
            accel_meas, gyro_meas, dt, has_pos_meas, pos_meas, pos_std, ref_p, ref_v, ref_a, ref_yaw,
            out_motors, out_dshot, out_est_state
        );
    } else {
        static_cast<QuadFCUInstance<double>*>(handle)->step_imu_and_control(
            accel_meas, gyro_meas, dt, has_pos_meas, pos_meas, pos_std, ref_p, ref_v, ref_a, ref_yaw,
            out_motors, out_dshot, out_est_state
        );
    }
}

KALMA_API void* kalma_fw_session_create(const double* init_p, const double* init_v, double init_yaw) {
    return new FixedWingSession(init_p, init_v, init_yaw);
}

KALMA_API void kalma_fw_session_destroy(void* handle) {
    delete static_cast<FixedWingSession*>(handle);
}

KALMA_API void kalma_fw_session_step(
    void* handle,
    const double* orbit_center,
    double orbit_radius,
    double target_alt,
    double target_va,
    double orbit_dir,
    const double* wind_world,
    const double* imu_noise_ag,
    int has_gps,
    const double* gps_noise,
    double dt,
    double* out_true_state,
    double* out_est_p,
    double* out_controls
) {
    auto* s = static_cast<FixedWingSession*>(handle);
    kalma::FixedWingState<double> est_fw{};
    est_fw.p = s->eskf.state.p;
    est_fw.v = s->eskf.state.v;
    est_fw.rot = s->eskf.state.q.to_so3();
    est_fw.omega = s->state.omega;

    const auto u = s->ap.compute_loiter(
        est_fw,
        kalma::Vec<double, 2>{{orbit_center[0], orbit_center[1]}},
        orbit_radius,
        target_alt,
        target_va,
        dt,
        orbit_dir
    );

    const kalma::Vec<double, 3> wind{{wind_world[0], wind_world[1], wind_world[2]}};
    kalma::Vec<double, 3> fw_force{}, mb{};
    s->plant.forces_moments(
        s->state.v, s->state.rot, s->state.omega, u.throttle, u.aileron, u.elevator, u.rudder, wind, fw_force, mb
    );
    const kalma::Vec<double, 3> g_vec{{0.0, 0.0, -s->plant.params.gravity}};
    const kalma::Vec<double, 3> a_world = fw_force * (1.0 / s->plant.params.mass);
    const kalma::Vec<double, 3> spec_body = s->state.rot.inverse().act(a_world - g_vec);
    const kalma::Vec<double, 3> acc_m{{
        spec_body[0] + imu_noise_ag[0],
        spec_body[1] + imu_noise_ag[1],
        spec_body[2] + imu_noise_ag[2],
    }};
    const kalma::Vec<double, 3> gyr_m{{
        s->state.omega[0] + imu_noise_ag[3],
        s->state.omega[1] + imu_noise_ag[4],
        s->state.omega[2] + imu_noise_ag[5],
    }};

    s->state = s->plant.step(s->state, u, dt, wind);
    s->eskf.predict(acc_m, gyr_m, dt);
    if (has_gps != 0) {
        const kalma::Vec<double, 3> z{{
            s->state.p[0] + gps_noise[0],
            s->state.p[1] + gps_noise[1],
            s->state.p[2] + gps_noise[2],
        }};
        s->eskf.update_position(z, 0.09 * kalma::Mat<double, 3, 3>::identity());
    }

    // out_true_state: [p(3), v(3), r_rowmajor(9), omega(3)] = 18 doubles
    for (std::size_t i = 0; i < 3; ++i) {
        out_true_state[i] = s->state.p[i];
        out_true_state[3 + i] = s->state.v[i];
        out_true_state[15 + i] = s->state.omega[i];
        out_est_p[i] = s->eskf.state.p[i];
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) out_true_state[6 + r * 3 + c] = s->state.rot.r(r, c);
    }
    out_controls[0] = u.throttle;
    out_controls[1] = u.aileron;
    out_controls[2] = u.elevator;
    out_controls[3] = u.rudder;
}

KALMA_API void* kalma_rover_create(double x0, double y0, double yaw0, double wheelbase) {
    auto* r = new RoverSession{};
    r->plant.wheelbase = wheelbase;
    r->state = kalma::RoverState<double>{x0, y0, yaw0, 0.0};
    return r;
}

KALMA_API void kalma_rover_destroy(void* handle) {
    delete static_cast<RoverSession*>(handle);
}

KALMA_API double kalma_rover_stanley_steer(
    void* handle,
    double est_x,
    double est_y,
    double est_yaw,
    double est_v,
    const double* seg_a,
    const double* seg_b
) {
    auto* r = static_cast<RoverSession*>(handle);
    const kalma::RoverState<double> est{est_x, est_y, est_yaw, est_v};
    return r->ap.compute_steering(
        est,
        kalma::Vec<double, 2>{{seg_a[0], seg_a[1]}},
        kalma::Vec<double, 2>{{seg_b[0], seg_b[1]}}
    );
}

KALMA_API void kalma_rover_step_plant(
    void* handle,
    double accel_cmd,
    double steer_cmd,
    double dt,
    double* out_state
) {
    auto* r = static_cast<RoverSession*>(handle);
    r->state = r->plant.step(r->state, accel_cmd, steer_cmd, dt);
    out_state[0] = r->state.x;
    out_state[1] = r->state.y;
    out_state[2] = r->state.yaw;
    out_state[3] = r->state.v;
}

KALMA_API std::uint16_t kalma_dshot_encode(std::uint16_t throttle_11bit, int telemetry) {
    return kalma::dshot_encode_u16(throttle_11bit, telemetry != 0);
}

}  // extern "C"
