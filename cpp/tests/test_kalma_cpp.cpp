#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "kalma/eskf.hpp"
#include "kalma/fixed_wing.hpp"
#include "kalma/lee_se3.hpp"
#include "kalma/mixer.hpp"
#include "kalma/pid.hpp"
#include "kalma/quaternion.hpp"
#include "kalma/rk4.hpp"
#include "kalma/rover.hpp"
#include "kalma/se3.hpp"
#include "kalma/so3.hpp"

using namespace kalma;

template <typename T>
void run_tests(T tol) {
    // so3 exp/log roundtrip
    const Vec<T, 3> phi{{static_cast<T>(0.3), static_cast<T>(-0.4), static_cast<T>(0.7)}};
    const SO3<T> r = SO3<T>::exp(phi);
    assert(norm(r.log() - phi) < tol);
    assert(norm((r * r.inverse()).log()) < tol);

    // quaternion consistency with so3
    const UnitQuaternion<T> q = UnitQuaternion<T>::from_rotvec(phi);
    const Vec<T, 3> v{{static_cast<T>(1.2), static_cast<T>(-0.5), static_cast<T>(0.7)}};
    assert(norm(q.rotate(v) - r.act(v)) < tol * T{5});
    assert(norm(q.slerp(q, static_cast<T>(0.5)).rotate(v) - q.rotate(v)) < tol * T{5});

    // se3 exp/log roundtrip
    const Vec<T, 6> xi{{
        static_cast<T>(0.5),
        static_cast<T>(-1.2),
        static_cast<T>(0.8),
        static_cast<T>(0.2),
        static_cast<T>(-0.3),
        static_cast<T>(0.5),
    }};
    assert(norm(SE3<T>::exp(xi).log() - xi) < tol);

    // rk4 on y' = y from 0 to 1
    Vec<T, 1> y{{T{1}}};
    const T dt = static_cast<T>(0.01);
    for (int i = 0; i < 100; ++i) {
        y = rk4_step([](T, const Vec<T, 1>& s) { return s; }, static_cast<T>(i) * dt, y, dt);
    }
    assert(std::abs(y[0] - static_cast<T>(2.718281828459045)) < static_cast<T>(1e-4));

    // quad-x mixer roundtrip
    QuadXMixer<T> mixer(static_cast<T>(0.25), static_cast<T>(0.02), T{0}, static_cast<T>(10.0));
    const Vec<T, 4> m_in{{static_cast<T>(3.0), static_cast<T>(2.5), static_cast<T>(2.0), static_cast<T>(3.5)}};
    const auto w = mixer.mix_forward(m_in);
    const Vec<T, 4> m_out = mixer.allocate(w.thrust, w.moment);
    assert(norm(m_out - m_in) < tol * T{10});

    // pid anti-windup step
    PID<T> pid(static_cast<T>(2.0), static_cast<T>(1.5), static_cast<T>(0.5), static_cast<T>(-2.0), static_cast<T>(2.0));
    const T u1 = pid.step(static_cast<T>(1.5), static_cast<T>(0.01));
    assert(u1 >= static_cast<T>(-2.0) && u1 <= static_cast<T>(2.0));

    // lee se3 hover equilibrium
    LeeGeometricSE3<T> ctrl;
    ctrl.inertia = Mat<T, 3, 3>::zeros();
    ctrl.inertia(0, 0) = static_cast<T>(0.01);
    ctrl.inertia(1, 1) = static_cast<T>(0.01);
    ctrl.inertia(2, 2) = static_cast<T>(0.02);
    const auto out = ctrl.compute(
        Vec<T, 3>{{T{0}, T{0}, T{1}}},
        Vec<T, 3>::zeros(),
        SO3<T>::identity(),
        Vec<T, 3>::zeros(),
        Vec<T, 3>{{T{0}, T{0}, T{1}}}
    );
    assert(std::abs(out.thrust - ctrl.mass * ctrl.gravity) < tol * T{20});
    assert(norm(out.moment) < tol);

    // 15-state eskf predict + update_position
    ESKFState<T> s0{};
    s0.cov = static_cast<T>(0.1) * Mat<T, 15, 15>::identity();
    ESKF<T> eskf(s0, IMUNoiseModel<T>{});
    eskf.predict(Vec<T, 3>{{static_cast<T>(0.5), static_cast<T>(-0.2), static_cast<T>(9.9)}},
                 Vec<T, 3>{{static_cast<T>(0.05), static_cast<T>(-0.03), static_cast<T>(0.1)}},
                 static_cast<T>(0.01));
    eskf.update_position(Vec<T, 3>{{static_cast<T>(0.01), T{0}, T{0}}},
                         static_cast<T>(0.01) * Mat<T, 3, 3>::identity());
    assert(std::isfinite(eskf.state.p[0]));
    assert(eskf.state.cov(0, 0) > T{0});

    // 6-dof fixed-wing aerodynamics + tecs/orbit autopilot stability check
    FixedWing6DoF<T> fw;
    FixedWingState<T> fws{};
    fws.p = Vec<T, 3>{{static_cast<T>(30.0), T{0}, static_cast<T>(25.0)}};
    fws.v = Vec<T, 3>{{T{0}, static_cast<T>(15.0), T{0}}};
    fws.rot = SO3<T>::exp(Vec<T, 3>{{T{0}, T{0}, static_cast<T>(1.5707963)}});
    FixedWingAutopilot<T> fw_ap;
    for (int k = 0; k < 50; ++k) {
        const auto u_fw = fw_ap.compute_loiter(
            fws,
            Vec<T, 2>{{T{0}, T{0}}},
            static_cast<T>(30.0),
            static_cast<T>(25.0),
            static_cast<T>(15.0),
            static_cast<T>(0.01)
        );
        fws = fw.step(fws, u_fw, static_cast<T>(0.01));
    }
    assert(std::isfinite(fws.p[0]) && fws.p[2] > static_cast<T>(22.0));

    // ackermann rover + stanley steering + dshot16 crc roundtrip
    AckermannRover<T> rover;
    StanleyAutopilot<T> r_ap;
    RoverState<T> rs{T{0}, static_cast<T>(0.4), T{0}, static_cast<T>(2.0)};
    for (int k = 0; k < 40; ++k) {
        const T delta = r_ap.compute_steering(rs, Vec<T, 2>{{T{0}, T{0}}}, Vec<T, 2>{{static_cast<T>(20.0), T{0}}});
        const T acc = r_ap.compute_accel(rs.v, static_cast<T>(2.5), static_cast<T>(0.02));
        rs = rover.step(rs, acc, delta, static_cast<T>(0.02));
    }
    assert(std::abs(rs.y) < static_cast<T>(0.35));

    const std::uint16_t dframe = dshot_encode_u16(1234u, true);
    std::uint16_t thr_dec = 0u;
    bool tel_dec = false;
    assert(dshot_decode_u16(dframe, thr_dec, tel_dec));
    assert(thr_dec == 1234u && tel_dec);
    assert(!dshot_decode_u16(static_cast<std::uint16_t>(dframe ^ 0x01u), thr_dec, tel_dec));
}

template <typename T>
void print_parity(const char* label) {
    const Vec<T, 3> phi{{static_cast<T>(0.3), static_cast<T>(-0.4), static_cast<T>(0.7)}};
    const Vec<T, 3> rv = SO3<T>::exp(phi).log();
    const Vec<T, 6> xi{{
        static_cast<T>(0.5),
        static_cast<T>(-1.2),
        static_cast<T>(0.8),
        static_cast<T>(0.2),
        static_cast<T>(-0.3),
        static_cast<T>(0.5),
    }};
    const Vec<T, 6> xir = SE3<T>::exp(xi).log();

    PID<T> pid(static_cast<T>(2.0), static_cast<T>(1.5), static_cast<T>(0.5), static_cast<T>(-5.0), static_cast<T>(5.0));
    pid.step(static_cast<T>(1.0), static_cast<T>(0.01));
    const T u_pid = pid.step(static_cast<T>(0.8), static_cast<T>(0.01));

    LeeGeometricSE3<T> ctrl;
    ctrl.inertia = Mat<T, 3, 3>::zeros();
    ctrl.inertia(0, 0) = static_cast<T>(0.01);
    ctrl.inertia(1, 1) = static_cast<T>(0.01);
    ctrl.inertia(2, 2) = static_cast<T>(0.02);
    const auto lee = ctrl.compute(
        Vec<T, 3>{{static_cast<T>(0.1), static_cast<T>(-0.2), static_cast<T>(0.9)}},
        Vec<T, 3>{{static_cast<T>(0.3), static_cast<T>(0.1), static_cast<T>(-0.1)}},
        SO3<T>::exp(Vec<T, 3>{{static_cast<T>(0.2), static_cast<T>(-0.1), static_cast<T>(0.05)}}),
        Vec<T, 3>{{static_cast<T>(0.1), static_cast<T>(-0.2), static_cast<T>(0.05)}},
        Vec<T, 3>{{T{0}, T{0}, T{1}}}
    );

    ESKFState<T> s0{};
    s0.cov = static_cast<T>(0.1) * Mat<T, 15, 15>::identity();
    ESKF<T> eskf(s0, IMUNoiseModel<T>{});
    eskf.predict(Vec<T, 3>{{static_cast<T>(0.5), static_cast<T>(-0.2), static_cast<T>(9.9)}},
                 Vec<T, 3>{{static_cast<T>(0.05), static_cast<T>(-0.03), static_cast<T>(0.1)}},
                 static_cast<T>(0.01));
    eskf.update_position(Vec<T, 3>{{static_cast<T>(0.02), static_cast<T>(-0.01), static_cast<T>(0.005)}},
                         static_cast<T>(0.04) * Mat<T, 3, 3>::identity());
    T cov_trace = T{0};
    for (std::size_t i = 0; i < 15; ++i) cov_trace += eskf.state.cov(i, i);

    std::cout << std::setprecision(16) << label;
    for (int i = 0; i < 3; ++i) std::cout << "," << rv[i];
    for (int i = 0; i < 6; ++i) std::cout << "," << xir[i];
    std::cout << "," << u_pid;
    std::cout << "," << lee.thrust;
    for (int i = 0; i < 3; ++i) std::cout << "," << lee.moment[i];
    for (int i = 0; i < 3; ++i) std::cout << "," << eskf.state.p[i];
    for (int i = 0; i < 3; ++i) std::cout << "," << eskf.state.v[i];
    std::cout << "," << cov_trace;
    std::cout << "\n";
}

int main(int argc, char** argv) {
    run_tests<double>(1e-12);
    run_tests<float>(1e-5f);
    if (argc > 1 && std::string(argv[1]) == "--parity") {
        print_parity<double>("double");
        print_parity<float>("float");
    } else {
        std::cout << "kalma cpp20 tests ok\n";
    }
    return 0;
}
