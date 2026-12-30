/* Finish a pinhole + radial projection from camera coordinates.
   The camera transform itself stays in numpy (X @ R.T + t), so the result is
   bit-identical to the pure-numpy projection; only the per-point arithmetic
   (divide, distortion, intrinsics), which numpy does as many separate array
   passes, runs here in one pass. Compiled on first use when a C compiler is
   available; otherwise the numpy code is used. */
#include <stddef.h>
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
EXPORT void alignner_proj_finish(long long n, const double *Xc, double fx, double fy, double cx, double cy,
                                 double k1, double k2, double *u, double *v) {
    for (long long i = 0; i < n; i++) {
        double zc = Xc[3 * i + 2];
        double zs = zc > 1e-9 ? zc : 1e-9;
        double x = Xc[3 * i] / zs, y = Xc[3 * i + 1] / zs;
        double r2 = x * x + y * y;
        double d = 1.0 + k1 * r2 + k2 * r2 * r2;   /* left to right, as numpy evaluates it */
        u[i] = fx * x * d + cx;
        v[i] = fy * y * d + cy;
    }
}
