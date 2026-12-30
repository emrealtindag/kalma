#pragma once

#include <cmath>

#include "kalma/mat.hpp"
#include "kalma/quaternion.hpp"
#include "kalma/so3.hpp"

namespace kalma {

template <typename T>
struct IMUNoiseModel {
    T accel_noise_density{static_cast<T>(2.0e-3)};
    T gyro_noise_density{static_cast<T>(1.7e-4)};
    T accel_random_walk{static_cast<T>(3.0e-4)};
    T gyro_random_walk{static_cast<T>(2.0e-5)};
};

template <typename T>
struct ESKFState {
    Vec<T, 3> p{};
    Vec<T, 3> v{};
    UnitQuaternion<T> q = UnitQuaternion<T>::identity();
    Vec<T, 3> ba{};
    Vec<T, 3> bg{};
    Mat<T, 15, 15> cov = Mat<T, 15, 15>::identity();
};

// 15-state quaternion/so(3) error-state kalman filter (no heap allocation)
// error state order: [dp(3), dv(3), dtheta(3), dba(3), dbg(3)]
template <typename T>
class ESKF {
public:
    ESKFState<T> state{};
    IMUNoiseModel<T> imu_noise{};
    Vec<T, 3> gravity{{T{0}, T{0}, static_cast<T>(-9.80665)}};

    ESKF(const ESKFState<T>& init, const IMUNoiseModel<T>& noise)
        : state(init), imu_noise(noise) {}

    void predict(const Vec<T, 3>& accel, const Vec<T, 3>& gyro, T dt) {
        const Vec<T, 3> a_u = accel - state.ba;
        const Vec<T, 3> w_u = gyro - state.bg;
        const Mat<T, 3, 3> r_mat = state.q.to_so3().r;
        const Vec<T, 3> a_world = r_mat * a_u + gravity;
        const SO3<T> d_rot = SO3<T>::exp(w_u * dt);

        state.p = state.p + state.v * dt + (static_cast<T>(0.5) * dt * dt) * a_world;
        state.v = state.v + dt * a_world;
        state.q = state.q * UnitQuaternion<T>::from_rotvec(w_u * dt);

        Mat<T, 15, 15> f_x = Mat<T, 15, 15>::identity();
        const Mat<T, 3, 3> ra_skew = -(r_mat * skew(a_u)) * dt;
        const Mat<T, 3, 3> d_rot_t = d_rot.r.transpose();
        for (std::size_t i = 0; i < 3; ++i) {
            f_x(i, 3 + i) = dt;
            f_x(6 + i, 12 + i) = -dt;
            for (std::size_t j = 0; j < 3; ++j) {
                f_x(3 + i, 6 + j) = ra_skew(i, j);
                f_x(3 + i, 9 + j) = -r_mat(i, j) * dt;
                f_x(6 + i, 6 + j) = d_rot_t(i, j);
            }
        }

        Mat<T, 15, 15> p_new = f_x * state.cov * f_x.transpose();
        const T qa = imu_noise.accel_noise_density * imu_noise.accel_noise_density * dt;
        const T qg = imu_noise.gyro_noise_density * imu_noise.gyro_noise_density * dt;
        const T qba = imu_noise.accel_random_walk * imu_noise.accel_random_walk * dt;
        const T qbg = imu_noise.gyro_random_walk * imu_noise.gyro_random_walk * dt;
        for (std::size_t i = 0; i < 3; ++i) {
            p_new(3 + i, 3 + i) += qa;
            p_new(6 + i, 6 + i) += qg;
            p_new(9 + i, 9 + i) += qba;
            p_new(12 + i, 12 + i) += qbg;
        }
        state.cov = symmetrize(p_new);
    }

    void update_position(const Vec<T, 3>& pos_meas, const Mat<T, 3, 3>& r_pos) {
        Mat<T, 3, 3> s{};
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j) s(i, j) = state.cov(i, j) + r_pos(i, j);
        }
        s = symmetrize(s);
        const Mat<T, 3, 3> s_inv = invert3x3(s);

        // H = [I_3, 0_3x12], so P H^T is the first 3 columns of P
        Mat<T, 15, 3> k{};
        for (std::size_t r = 0; r < 15; ++r) {
            for (std::size_t c = 0; c < 3; ++c) {
                T acc = T{0};
                for (std::size_t m = 0; m < 3; ++m) acc += state.cov(r, m) * s_inv(m, c);
                k(r, c) = acc;
            }
        }

        // joseph-form covariance update
        Mat<T, 15, 15> i_kh = Mat<T, 15, 15>::identity();
        for (std::size_t r = 0; r < 15; ++r) {
            for (std::size_t c = 0; c < 3; ++c) i_kh(r, c) -= k(r, c);
        }
        Mat<T, 15, 15> p_upd = i_kh * state.cov * i_kh.transpose() + (k * r_pos) * k.transpose();
        p_upd = symmetrize(p_upd);

        const Vec<T, 3> innov = pos_meas - state.p;
        const Vec<T, 15> dx = k * innov;
        const Vec<T, 3> dtheta{{dx[6], dx[7], dx[8]}};
        state.p = state.p + Vec<T, 3>{{dx[0], dx[1], dx[2]}};
        state.v = state.v + Vec<T, 3>{{dx[3], dx[4], dx[5]}};
        state.q = state.q * UnitQuaternion<T>::from_rotvec(dtheta);
        state.ba = state.ba + Vec<T, 3>{{dx[9], dx[10], dx[11]}};
        state.bg = state.bg + Vec<T, 3>{{dx[12], dx[13], dx[14]}};

        // eskf attitude reset jacobian G = I (except G[6:9,6:9] = I - 0.5*skew(dtheta))
        Mat<T, 15, 15> g_reset = Mat<T, 15, 15>::identity();
        const Mat<T, 3, 3> att_block = Mat<T, 3, 3>::identity() - static_cast<T>(0.5) * skew(dtheta);
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j) g_reset(6 + i, 6 + j) = att_block(i, j);
        }
        state.cov = symmetrize(g_reset * p_upd * g_reset.transpose());
    }
};

}  // namespace kalma
