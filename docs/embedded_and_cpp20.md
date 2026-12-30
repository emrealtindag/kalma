# embedded and header-only c++20 core

modules: `kalma.embedded`, `cpp/include/kalma/`.

## embedded flight utilities (`kalma.embedded`)

- `QuadXMixer` (exact 4x4 inverse) and `HexXMixer` (6-motor moore-penrose pseudoinverse) with thrust clamping.
- `pwm_to_normalized`, `normalized_to_pwm`, `dshot_encode`, `dshot_decode` (11-bit throttle, telemetry bit, 4-bit xor crc).
- `encode_mavlink_v2`, `decode_mavlink_v2`, `crc16_x25` (mcrf4xx checksum with `crc_extra`).
- `write_ulog` and `parse_ulog`: binary px4 ulog format (header, `'B'`, `'P'`, `'F'`, `'A'`, `'D'` records).
- `vibration_fft` and `dominant_frequency` (hann-windowed one-sided amplitude spectrum).

## no-malloc c++20 core (`cpp/include/kalma/`)

all headers rely solely on fixed-size `std::array<T, ...>` storage (zero heap allocation) and are parameterized over `T` (`double` for desktop/companion computers, `float` for stm32 cortex-m microcontrollers):

| header | contents |
| :--- | :--- |
| `mat.hpp` | `Vec<T, N>`, `Mat<T, R, C>`, `skew`, `vee_skew`, `symmetrize`, analytical `invert3x3` |
| `quaternion.hpp` | hamilton `UnitQuaternion<T>`, `from_rotvec`, `to_so3`, `slerp` |
| `so3.hpp` | `SO3<T>` with small-angle taylor and shepperd $\pi$-neighborhood `log` |
| `se3.hpp` | `SE3<T>` rigid transform (translation-first twist) |
| `rk4.hpp` | generic fixed-size `rk4_step<T, N>` |
| `pid.hpp` | anti-windup `PID<T>` |
| `mixer.hpp` | `QuadXMixer<T>` |
| `lee_se3.hpp` | `LeeGeometricSE3<T>` |
| `eskf.hpp` | 15-state `ESKF<T>` (joseph-form covariance update + reset jacobian) |

## benchmark: python vs c++20 (`-o3`)

compiled with `g++ -std=c++20 -O3 -Wall -Wextra -Werror` and anti-hoisting loop dependencies:

| operation | python (us) | c++20 double (us) | c++20 float (us) | speedup (double) |
| :--- | ---: | ---: | ---: | ---: |
| `so3_exp_log` | 27.82 | 0.081 | 0.073 | 344x |
| `se3_exp_log` | 60.58 | 0.093 | 0.107 | 648x |
| `lee_se3_compute` | 91.94 | 0.052 | 0.065 | 1772x |
| `eskf_predict_update` | 301.36 | 2.769 | 2.312 | 109x |

![python vs c++20 benchmark](../assets/cpp20_vs_python_benchmark.png)

## parity verification

`tests/test_cpp_parity.py` compiles `cpp/tests/test_kalma_cpp.cpp` with `-Wall -Wextra -Werror` and verifies output parity against python using per-type tolerances (`double < 1e-10`, `float < 1e-3`).

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Icpp/include cpp/tests/test_kalma_cpp.cpp -o test_kalma_cpp
./test_kalma_cpp
```
