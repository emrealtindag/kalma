#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace kalma {

template <typename T, std::size_t N>
struct Vec {
    std::array<T, N> data{};

    constexpr T& operator[](std::size_t i) { return data[i]; }
    constexpr const T& operator[](std::size_t i) const { return data[i]; }

    static constexpr Vec zeros() { return Vec{}; }

    constexpr Vec operator+(const Vec& o) const {
        Vec out{};
        for (std::size_t i = 0; i < N; ++i) out[i] = data[i] + o[i];
        return out;
    }

    constexpr Vec operator-(const Vec& o) const {
        Vec out{};
        for (std::size_t i = 0; i < N; ++i) out[i] = data[i] - o[i];
        return out;
    }

    constexpr Vec operator-() const {
        Vec out{};
        for (std::size_t i = 0; i < N; ++i) out[i] = -data[i];
        return out;
    }

    constexpr Vec operator*(T s) const {
        Vec out{};
        for (std::size_t i = 0; i < N; ++i) out[i] = data[i] * s;
        return out;
    }

    constexpr Vec hadamard(const Vec& o) const {
        Vec out{};
        for (std::size_t i = 0; i < N; ++i) out[i] = data[i] * o[i];
        return out;
    }
};

template <typename T, std::size_t N>
constexpr Vec<T, N> operator*(T s, const Vec<T, N>& v) {
    return v * s;
}

template <typename T, std::size_t N>
constexpr T dot(const Vec<T, N>& a, const Vec<T, N>& b) {
    T acc = T{0};
    for (std::size_t i = 0; i < N; ++i) acc += a[i] * b[i];
    return acc;
}

template <typename T, std::size_t N>
T norm(const Vec<T, N>& v) {
    return std::sqrt(dot(v, v));
}

template <typename T>
constexpr Vec<T, 3> cross(const Vec<T, 3>& a, const Vec<T, 3>& b) {
    return Vec<T, 3>{{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    }};
}

template <typename T, std::size_t R, std::size_t C>
struct Mat {
    std::array<T, R * C> data{};

    constexpr T& operator()(std::size_t r, std::size_t c) { return data[r * C + c]; }
    constexpr const T& operator()(std::size_t r, std::size_t c) const { return data[r * C + c]; }

    static constexpr Mat zeros() { return Mat{}; }

    static constexpr Mat identity() {
        static_assert(R == C, "identity requires square matrix");
        Mat out{};
        for (std::size_t i = 0; i < R; ++i) out(i, i) = T{1};
        return out;
    }

    constexpr Mat<T, C, R> transpose() const {
        Mat<T, C, R> out{};
        for (std::size_t r = 0; r < R; ++r) {
            for (std::size_t c = 0; c < C; ++c) out(c, r) = (*this)(r, c);
        }
        return out;
    }

    constexpr Vec<T, R> col(std::size_t c) const {
        Vec<T, R> out{};
        for (std::size_t r = 0; r < R; ++r) out[r] = (*this)(r, c);
        return out;
    }

    constexpr Mat operator+(const Mat& o) const {
        Mat out{};
        for (std::size_t i = 0; i < R * C; ++i) out.data[i] = data[i] + o.data[i];
        return out;
    }

    constexpr Mat operator-(const Mat& o) const {
        Mat out{};
        for (std::size_t i = 0; i < R * C; ++i) out.data[i] = data[i] - o.data[i];
        return out;
    }

    constexpr Mat operator*(T s) const {
        Mat out{};
        for (std::size_t i = 0; i < R * C; ++i) out.data[i] = data[i] * s;
        return out;
    }

    constexpr Vec<T, R> operator*(const Vec<T, C>& v) const {
        Vec<T, R> out{};
        for (std::size_t r = 0; r < R; ++r) {
            T acc = T{0};
            for (std::size_t c = 0; c < C; ++c) acc += (*this)(r, c) * v[c];
            out[r] = acc;
        }
        return out;
    }

    template <std::size_t K>
    constexpr Mat<T, R, K> operator*(const Mat<T, C, K>& o) const {
        Mat<T, R, K> out{};
        for (std::size_t r = 0; r < R; ++r) {
            for (std::size_t k = 0; k < K; ++k) {
                T acc = T{0};
                for (std::size_t c = 0; c < C; ++c) acc += (*this)(r, c) * o(c, k);
                out(r, k) = acc;
            }
        }
        return out;
    }
};

template <typename T, std::size_t R, std::size_t C>
constexpr Mat<T, R, C> operator*(T s, const Mat<T, R, C>& m) {
    return m * s;
}

template <typename T>
constexpr Mat<T, 3, 3> skew(const Vec<T, 3>& v) {
    Mat<T, 3, 3> out{};
    out(0, 1) = -v[2];
    out(0, 2) = v[1];
    out(1, 0) = v[2];
    out(1, 2) = -v[0];
    out(2, 0) = -v[1];
    out(2, 1) = v[0];
    return out;
}

template <typename T>
constexpr Vec<T, 3> vee_skew(const Mat<T, 3, 3>& m) {
    return Vec<T, 3>{{
        static_cast<T>(0.5) * (m(2, 1) - m(1, 2)),
        static_cast<T>(0.5) * (m(0, 2) - m(2, 0)),
        static_cast<T>(0.5) * (m(1, 0) - m(0, 1)),
    }};
}

}  // namespace kalma
