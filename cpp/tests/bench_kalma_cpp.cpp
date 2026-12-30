#include <chrono>
#include <iostream>

#include "kalma/eskf.hpp"
#include "kalma/lee_se3.hpp"
#include "kalma/se3.hpp"
#include "kalma/so3.hpp"

using namespace kalma;

template <typename T>
__attribute__((noinline)) SO3<T> do_so3_step(const Vec<T, 3>& phi) {
    const SO3<T> r = SO3<T>::exp(phi);
    return SO3<T>::exp(r.log());
}

template <typename T>
__attribute__((noinline)) Vec<T, 6> do_se3_step(const Vec<T, 6>& xi) {
    return SE3<T>::exp(xi).log();
}

template <typename T>
__attribute__((noinline)) LeeOutput<T> do_lee_step(
    const LeeGeometricSE3<T>& ctrl,
    const Vec<T, 3>& p,
    const Vec<T, 3>& v,
    const SO3<T>& rot,
    const Vec<T, 3>& w,
    const Vec<T, 3>& pd
) {
    return ctrl.compute(p, v, rot, w, pd);
}

template <typename T>
void run_bench(const char* scalar_name) {
    using Clock = std::chrono::steady_clock;
    constexpr int iters = 50000;
    volatile T sink = T{0};

    // 1. so3 exp + log (feed back tiny delta so -O3 cannot hoist)
    {
        Vec<T, 3> phi{{static_cast<T>(0.3), static_cast<T>(-0.4), static_cast<T>(0.7)}};
        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            const SO3<T> r = SO3<T>::exp(phi);
            const Vec<T, 3> out = r.log();
            sink = sink + out[0];
            phi[0] = static_cast<T>(0.3) + static_cast<T>(1e-6) * static_cast<T>(i & 255);
            phi[1] = static_cast<T>(-0.4) + static_cast<T>(1e-6) * out[2];
        }
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
        std::cout << "so3_exp_log," << scalar_name << "," << ns << "\n";
    }

    // 2. se3 exp + log
    {
        Vec<T, 6> xi{{
            static_cast<T>(0.5),
            static_cast<T>(-1.2),
            static_cast<T>(0.8),
            static_cast<T>(0.2),
            static_cast<T>(-0.3),
            static_cast<T>(0.5),
        }};
        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            const Vec<T, 6> out = do_se3_step(xi);
            sink = sink + out[0];
            xi[0] = static_cast<T>(0.5) + static_cast<T>(1e-5) * static_cast<T>(i & 255);
            xi[3] = static_cast<T>(0.2) + static_cast<T>(1e-6) * out[4];
        }
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
        std::cout << "se3_exp_log," << scalar_name << "," << ns << "\n";
    }

    // 3. lee se3 geometric control step
    {
        LeeGeometricSE3<T> ctrl;
        ctrl.inertia = Mat<T, 3, 3>::zeros();
        ctrl.inertia(0, 0) = static_cast<T>(0.01);
        ctrl.inertia(1, 1) = static_cast<T>(0.01);
        ctrl.inertia(2, 2) = static_cast<T>(0.02);
        Vec<T, 3> p{{static_cast<T>(0.1), static_cast<T>(-0.2), static_cast<T>(0.9)}};
        Vec<T, 3> v{{static_cast<T>(0.3), static_cast<T>(0.1), static_cast<T>(-0.1)}};
        const SO3<T> rot = SO3<T>::exp(Vec<T, 3>{{static_cast<T>(0.2), static_cast<T>(-0.1), static_cast<T>(0.05)}});
        Vec<T, 3> w{{static_cast<T>(0.1), static_cast<T>(-0.2), static_cast<T>(0.05)}};
        const Vec<T, 3> pd{{T{0}, T{0}, T{1}}};
        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            const auto out = do_lee_step(ctrl, p, v, rot, w, pd);
            sink = sink + out.thrust + out.moment[0];
            p[0] = static_cast<T>(0.1) + static_cast<T>(1e-5) * static_cast<T>(i & 255);
            v[1] = static_cast<T>(0.1) + static_cast<T>(1e-6) * out.moment[1];
            w[2] = static_cast<T>(0.05) + static_cast<T>(1e-6) * out.thrust;
        }
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
        std::cout << "lee_se3_compute," << scalar_name << "," << ns << "\n";
    }

    // 4. 15-state eskf predict + update_position
    {
        constexpr int eskf_iters = 5000;
        ESKFState<T> s0{};
        s0.cov = static_cast<T>(0.1) * Mat<T, 15, 15>::identity();
        ESKF<T> eskf(s0, IMUNoiseModel<T>{});
        Vec<T, 3> acc{{static_cast<T>(0.2), static_cast<T>(-0.1), static_cast<T>(9.81)}};
        const Vec<T, 3> gyr{{static_cast<T>(0.02), static_cast<T>(-0.01), static_cast<T>(0.05)}};
        const Mat<T, 3, 3> r_pos = static_cast<T>(0.04) * Mat<T, 3, 3>::identity();
        Vec<T, 3> z{{static_cast<T>(0.01), T{0}, T{0}}};
        const auto t0 = Clock::now();
        for (int i = 0; i < eskf_iters; ++i) {
            eskf.predict(acc, gyr, static_cast<T>(0.01));
            eskf.update_position(z, r_pos);
            sink = sink + eskf.state.p[0];
            acc[0] = static_cast<T>(0.2) + static_cast<T>(1e-4) * static_cast<T>(i & 63);
            z[0] = eskf.state.p[0] + static_cast<T>(1e-3);
        }
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / eskf_iters;
        std::cout << "eskf_predict_update," << scalar_name << "," << ns << "\n";
    }
}

int main() {
    run_bench<double>("double");
    run_bench<float>("float");
    return 0;
}
