#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "kalma/lee_se3.hpp"
#include "kalma/pid.hpp"
#include "kalma/se3.hpp"
#include "kalma/so3.hpp"

using namespace kalma;

template <typename T>
void run_tests(T tol) {
    // so3 exp/log roundtrip
    const Vec<T, 3> phi{{static_cast<T>(0.3), static_cast<T>(-0.4), static_cast<T>(0.7)}};
    const SO3<T> r = SO3<T>::exp(phi);
    const Vec<T, 3> phi_rt = r.log();
    assert(norm(phi_rt - phi) < tol);

    // so3 inverse
    const SO3<T> eye = r * r.inverse();
    assert(norm(eye.log()) < tol);

    // se3 exp/log roundtrip
    const Vec<T, 6> xi{{
        static_cast<T>(0.5),
        static_cast<T>(-1.2),
        static_cast<T>(0.8),
        static_cast<T>(0.2),
        static_cast<T>(-0.3),
        static_cast<T>(0.5),
    }};
    const SE3<T> t = SE3<T>::exp(xi);
    const Vec<T, 6> xi_rt = t.log();
    assert(norm(xi_rt - xi) < tol);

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
    assert(std::abs(out.thrust - ctrl.mass * ctrl.gravity) < tol * static_cast<T>(20));
    assert(norm(out.moment) < tol);
}

template <typename T>
void print_parity(const char* label) {
    const Vec<T, 3> phi{{static_cast<T>(0.3), static_cast<T>(-0.4), static_cast<T>(0.7)}};
    const SO3<T> r = SO3<T>::exp(phi);
    const Vec<T, 3> rv = r.log();
    const Vec<T, 6> xi{{
        static_cast<T>(0.5),
        static_cast<T>(-1.2),
        static_cast<T>(0.8),
        static_cast<T>(0.2),
        static_cast<T>(-0.3),
        static_cast<T>(0.5),
    }};
    const SE3<T> tf = SE3<T>::exp(xi);
    const Vec<T, 6> xir = tf.log();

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

    std::cout << std::setprecision(16) << label;
    for (int i = 0; i < 3; ++i) std::cout << "," << rv[i];
    for (int i = 0; i < 6; ++i) std::cout << "," << xir[i];
    std::cout << "," << u_pid;
    std::cout << "," << lee.thrust;
    for (int i = 0; i < 3; ++i) std::cout << "," << lee.moment[i];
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
