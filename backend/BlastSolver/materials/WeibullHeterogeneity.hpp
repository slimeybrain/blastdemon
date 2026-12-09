#ifndef BLAST_MATERIALS_WEIBULL_HETEROGENEITY_HPP
#define BLAST_MATERIALS_WEIBULL_HETEROGENEITY_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HD_WEIBULL_FUNC __host__ __device__ inline
#else
#define HD_WEIBULL_FUNC inline
#endif

namespace Blast::Materials {

// Deterministic SplitMix64 64-bit lattice mixer
HD_WEIBULL_FUNC uint64_t mixLattice64_3D(int ix, int iy, int iz, uint32_t salt) {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(ix)) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(iy)) * 0xBF58476D1CE4E5B9ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(iz)) * 0x94D049BB133111EBULL) ^
                 (static_cast<uint64_t>(salt) * 0xD6E8FEB86659FD93ULL);
    h ^= (h >> 30);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27);
    h *= 0x94D049BB133111EBULL;
    h ^= (h >> 31);
    return h;
}

// Moro (1995) rational inverse standard normal from one-sided tail probability p in (0, 0.5].
// Evaluating p in (0, 0.5] directly avoids FP32 mantissa loss near u -> 1 and provides full
// 24-bit precision across 10 orders of magnitude (p down to 1.16e-10, |z| up to 6.34).
HD_WEIBULL_FUNC float ndtriFromHalfTail(float p, bool positive) {
    const float pc = (p < 1.0e-11f) ? 1.0e-11f : ((p > 0.5f) ? 0.5f : p);
    const float y = 0.5f - pc;
    float z_abs = 0.0f;
    if (y <= 0.42f) {
        const float r = y * y;
        const float num = (((-25.44106049637f * r + 41.39119773534f) * r - 18.61500062529f) * r + 2.50662823884f) * y;
        const float den = (((3.13082909833f * r - 21.06224101826f) * r + 23.08336743743f) * r - 8.47351093090f) * r + 1.0f;
        z_abs = num / den;
    } else {
        const float s = logf(-logf(pc));
        z_abs = 0.3374754822726147f + s * (0.9761690190917186f + s * (
                0.1607979714918209f + s * (0.0276438810333863f + s * (
                0.0038405729373609f + s * (0.0003951896511919f + s * (
                0.0000321767881768f + s * (0.0000002888167364f + s * 0.0000003960315187f)))))));
    }
    return positive ? z_abs : -z_abs;
}

// Exact cancellation-free -ln(1 - Phi(z)) across both lower (z <= 0) and upper (z > 0) Weibull tails:
//   - z <= 0 (weakest-link lower tail u -> 0): u = 0.5 * erfc(-z / sqrt(2)), -ln(1 - u) = -log1pf(-u)
//   - z >  0 (strong upper tail 1 - u -> 0):   1 - u = 0.5 * erfc(z / sqrt(2)), -ln(1 - u) = -logf(1 - u)
HD_WEIBULL_FUNC float negLogOneMinusNormalCDF(float z) {
    if (z <= 0.0f) {
        const float u = fmaxf(1.0e-12f, 0.5f * erfcf(-z * 0.70710678f));
        return fmaxf(1.0e-12f, -log1pf(-u));
    }
    const float one_minus_u = fmaxf(1.0e-12f, 0.5f * erfcf(z * 0.70710678f));
    return -logf(one_minus_u);
}

HD_WEIBULL_FUNC float hashLatticeNormal3D(int ix, int iy, int iz, uint32_t salt) {
    const uint64_t h = mixLattice64_3D(ix, iy, iz, salt);
    const bool positive = ((h & 1ULL) != 0ULL);
    const float p = (static_cast<float>((h >> 33) & 0x7FFFFFFFULL) + 0.5f) * (0.5f / 2147483648.0f);
    return ndtriFromHalfTail(p, positive);
}

HD_WEIBULL_FUNC float hashLatticeNormal2D(int ix, int iy, uint32_t salt) {
    return hashLatticeNormal3D(ix, iy, 0x2F6E2B1, salt);
}

// Point-wise exact unit-variance C^2 quintic 3D Gaussian random field:
// Because corner values g_{abc} ~ i.i.d. N(0, 1), their trilinear-quintic combination
// divided by the exact point-wise weight Euclidean norm sqrt(sum W_{abc}^2) is
// STRICTLY N(0, 1) at every fractional position (fx, fy, fz) in [0, 1]^3.
HD_WEIBULL_FUNC float gaussianNoise3DQuintic(float px, float py, float pz, uint32_t salt) {
    const int ix = static_cast<int>(floorf(px));
    const int iy = static_cast<int>(floorf(py));
    const int iz = static_cast<int>(floorf(pz));
    const float fx = px - static_cast<float>(ix);
    const float fy = py - static_cast<float>(iy);
    const float fz = pz - static_cast<float>(iz);

    const float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    const float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
    const float uz = fz * fz * fz * (fz * (fz * 6.0f - 15.0f) + 10.0f);

    const float c000 = hashLatticeNormal3D(ix,     iy,     iz,     salt);
    const float c100 = hashLatticeNormal3D(ix + 1, iy,     iz,     salt);
    const float c010 = hashLatticeNormal3D(ix,     iy + 1, iz,     salt);
    const float c110 = hashLatticeNormal3D(ix + 1, iy + 1, iz,     salt);
    const float c001 = hashLatticeNormal3D(ix,     iy,     iz + 1, salt);
    const float c101 = hashLatticeNormal3D(ix + 1, iy,     iz + 1, salt);
    const float c011 = hashLatticeNormal3D(ix,     iy + 1, iz + 1, salt);
    const float c111 = hashLatticeNormal3D(ix + 1, iy + 1, iz + 1, salt);

    const float c00 = c000 + ux * (c100 - c000);
    const float c10 = c010 + ux * (c110 - c010);
    const float c01 = c001 + ux * (c101 - c001);
    const float c11 = c011 + ux * (c111 - c011);
    const float c0  = c00  + uy * (c10  - c00);
    const float c1  = c01  + uy * (c11  - c01);
    const float val = c0   + uz * (c1   - c0);

    const float vx = ux * ux + (1.0f - ux) * (1.0f - ux);
    const float vy = uy * uy + (1.0f - uy) * (1.0f - uy);
    const float vz = uz * uz + (1.0f - uz) * (1.0f - uz);
    const float norm = sqrtf(fmaxf(1.0e-6f, vx * vy * vz));
    return val / norm;
}

HD_WEIBULL_FUNC float gaussianNoise2DQuintic(float px, float py, uint32_t salt) {
    const int ix = static_cast<int>(floorf(px));
    const int iy = static_cast<int>(floorf(py));
    const float fx = px - static_cast<float>(ix);
    const float fy = py - static_cast<float>(iy);

    const float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    const float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);

    const float c00 = hashLatticeNormal2D(ix,     iy,     salt);
    const float c10 = hashLatticeNormal2D(ix + 1, iy,     salt);
    const float c01 = hashLatticeNormal2D(ix,     iy + 1, salt);
    const float c11 = hashLatticeNormal2D(ix + 1, iy + 1, salt);

    const float c0 = c00 + ux * (c10 - c00);
    const float c1 = c01 + ux * (c11 - c01);
    const float val = c0 + uy * (c1 - c0);

    const float vx = ux * ux + (1.0f - ux) * (1.0f - ux);
    const float vy = uy * uy + (1.0f - uy) * (1.0f - uy);
    const float norm = sqrtf(fmaxf(1.0e-6f, vx * vy));
    return val / norm;
}

// Resolve physical correlation length l_corr (meters):
//   1. Explicit weibull_corr_length > 0 (calibrated per material preset)
//   2. Explicit nonlocal_radius > 0
//   3. Physical material-scale fallback (2.0 mm default; gentle micro-coupon cap only when unset)
HD_WEIBULL_FUNC float resolvePhysicalWeibullCorrLength(
    float weibull_corr_length,
    float nonlocal_radius = 0.0f,
    float default_corr_length = 0.002f,
    float body_min_extent = 0.0f
) {
    if (weibull_corr_length > 1.0e-7f) {
        return weibull_corr_length;
    }
    if (nonlocal_radius > 1.0e-7f) {
        return nonlocal_radius;
    }
    float lc = (default_corr_length > 1.0e-7f) ? default_corr_length : 0.002f;
    if (body_min_extent > 1.0e-6f) {
        lc = fminf(lc, fmaxf(1.0e-5f, 0.20f * body_min_extent));
    }
    return lc;
}

// Scale- and mesh-independent 3D spatial Weibull heterogeneity multiplier w(x_rel):
//   - Evaluates in object-local coordinates (rx, ry, rz) for strict translation invariance.
//   - Anti-aliased spatial field wavelength L_field = max(l_corr_phys, 2.0 * h_elem):
//       * Resolved meshes (h_elem <= 0.5 * l_corr_phys): L_field == l_corr_phys (strictly independent of dx & PPC!).
//       * Coarse macro-meshes (h_elem > l_corr_phys):
//           - Ductile / RVE mode (V_ref <= 0): spatial averaging over N_rve = (h_elem / l_corr_phys)^3 grains
//             homogenizes variance via m_eff = m_w * (h_elem / l_corr_phys)^1.5 while preserving E[w] = eta_w.
//           - Brittle Griffith mode (V_ref > 0): weakest-link shape modulus m_eff = m_w is invariant, and
//             effective link volume V_link = max(V_rve, l_corr_phys^3) gives mesh-invariant specimen size scaling
//             (V_ref / V_specimen)^(1 / m_w) across both fine and coarse discretizations.
HD_WEIBULL_FUNC float computeSpatialWeibull3D(
    float rx, float ry, float rz,
    float V_elem,
    float h_elem,
    float weibull_modulus,
    float weibull_scale,
    float weibull_ref_volume,
    float l_corr_phys,
    uint32_t seed = 42u
) {
    if (weibull_modulus <= 0.001f) return 1.0f;

    const float l_phys = fmaxf(1.0e-6f, l_corr_phys > 1.0e-7f ? l_corr_phys : 0.002f);
    const float h_eff = (h_elem > 1.0e-7f)
        ? h_elem
        : ((V_elem > 1.0e-21f) ? cbrtf(V_elem) : l_phys);

    // Octave 2 runs at 2.03x spatial frequency; requiring L_field >= 2.0 * h_eff ensures
    // Octave 2 wavelength >= h_eff (zero sub-grid Nyquist white-noise aliasing on coarse meshes),
    // while for all resolved meshes (h_eff <= 0.5 * l_phys) L_field == l_phys identically.
    const float L_field = fmaxf(l_phys, 2.0f * h_eff);
    const float sx = rx / L_field;
    const float sy = ry / L_field;
    const float sz = rz / L_field;

    // Two independent non-axially rotated orthonormal lattices Q1 and Q2 AT THE SAME physical scale L_field:
    //   - Preserves a single well-defined physical correlation length l_corr (correlation vanishes identically
    //     for |dr| >= sqrt(3) * L_field, giving exact Griffith weakest-link self-similarity (V_1/V_2)^(1/m)),
    //   - Eliminates both sub-l_corr Nyquist spikes and super-l_corr specimen-wide drift,
    //   - Cancels cubic lattice orientation bias via equal 1/sqrt(2) superposition of two incommensurate 3D frames.
    const float q1x =  0.80473785f * sx - 0.31061722f * sy + 0.50587936f * sz;
    const float q1y =  0.50587936f * sx + 0.80473785f * sy - 0.31061722f * sz;
    const float q1z = -0.31061722f * sx + 0.50587936f * sy + 0.80473785f * sz;

    const float q2x =  0.36f * sx + 0.48f * sy - 0.80f * sz + 0.3719f;
    const float q2y = -0.80f * sx + 0.60f * sy               - 0.6180f;
    const float q2z =  0.48f * sx + 0.64f * sy + 0.60f * sz + 0.2414f;

    const uint32_t salt1 = 0x1A2B3C4Du ^ (seed * 0x9E3779B1u);
    const uint32_t salt2 = 0x5E6F7A8Bu ^ (seed * 0x85EBCA77u);
    const float z1 = gaussianNoise3DQuintic(q1x, q1y, q1z, salt1);
    const float z2 = gaussianNoise3DQuintic(q2x, q2y, q2z, salt2);

    // (1/sqrt(2))^2 + (1/sqrt(2))^2 = 0.5 + 0.5 = 1.0 -> z_norm is strictly N(0, 1) everywhere!
    const float z_norm = 0.70710678f * (z1 + z2);
    const float neg_ln_1mu = negLogOneMinusNormalCDF(z_norm);

    float m_eff = weibull_modulus;
    const float eta_w = (weibull_scale > 0.001f) ? weibull_scale : 1.0f;
    float size_scale = 1.0f;

    if (weibull_ref_volume > 1.0e-18f) {
        // Brittle Griffith weakest-link volume scaling:
        // Effective independent link volume is floored by the physical correlation volume l_phys^3
        // so refining dx < l_phys never causes unphysical (V_ref / V0)^(1/m) -> infinity blow-up.
        const float v_corr = l_phys * l_phys * l_phys;
        const float v_cell = fmaxf(V_elem, h_eff * h_eff * h_eff);
        const float v_link = fmaxf(v_cell, v_corr);
        if (v_link > 1.0e-21f) {
            size_scale = powf(weibull_ref_volume / v_link, 1.0f / m_eff);
        }
    } else if (h_eff > l_phys) {
        // Scale-free ductile RVE homogenization on coarse macro-meshes (h_eff > l_phys):
        // Variance across N_rve = (h_eff / l_phys)^3 correlation volumes averages down by 1 / sqrt(N_rve).
        const float ratio = h_eff / l_phys;
        m_eff = fminf(500.0f, weibull_modulus * ratio * sqrtf(ratio));
    }

    const float gamma_mean = tgammaf(1.0f + 1.0f / m_eff);
    const float w = (powf(neg_ln_1mu, 1.0f / m_eff) / gamma_mean) * eta_w * size_scale;
    return fminf(fmaxf(w, 0.15f), 3.00f);
}

// 2D counterpart with identical exact Gaussian-to-Weibull statistics and 2D RVE/Griffith area scaling
HD_WEIBULL_FUNC float computeSpatialWeibull2D(
    float rx, float ry,
    float A_elem,
    float h_elem,
    float weibull_modulus,
    float weibull_scale,
    float weibull_ref_area,
    float l_corr_phys,
    uint32_t seed = 42u
) {
    if (weibull_modulus <= 0.001f) return 1.0f;

    const float l_phys = fmaxf(1.0e-6f, l_corr_phys > 1.0e-7f ? l_corr_phys : 0.002f);
    const float h_eff = (h_elem > 1.0e-7f)
        ? h_elem
        : ((A_elem > 1.0e-18f) ? sqrtf(A_elem) : l_phys);

    const float L_field = fmaxf(l_phys, 2.0f * h_eff);
    const float sx = rx / L_field;
    const float sy = ry / L_field;

    // Two equal-weight non-axially rotated 2D orthonormal frames (31.7 deg and 67.4 deg) at scale L_field
    const float q1x =  0.85065081f * sx - 0.52573111f * sy;
    const float q1y =  0.52573111f * sx + 0.85065081f * sy;
    const float q2x =  0.38461538f * sx + 0.92307692f * sy + 0.3719f;
    const float q2y = -0.92307692f * sx + 0.38461538f * sy - 0.6180f;

    const uint32_t salt1 = 0x1A2B3C4Du ^ (seed * 0x9E3779B1u);
    const uint32_t salt2 = 0x5E6F7A8Bu ^ (seed * 0x85EBCA77u);
    const float z1 = gaussianNoise2DQuintic(q1x, q1y, salt1);
    const float z2 = gaussianNoise2DQuintic(q2x, q2y, salt2);

    const float z_norm = 0.70710678f * (z1 + z2);
    const float neg_ln_1mu = negLogOneMinusNormalCDF(z_norm);

    float m_eff = weibull_modulus;
    const float eta_w = (weibull_scale > 0.001f) ? weibull_scale : 1.0f;
    float size_scale = 1.0f;

    if (weibull_ref_area > 1.0e-18f) {
        // Using 3D-consistent correlation thickness l_phys lets standard 3D preset V_ref (m^3) work seamlessly in 2D!
        const float a_corr = l_phys * l_phys;
        const float a_cell = fmaxf(A_elem, h_eff * h_eff);
        const float v_link_3d = fmaxf(a_cell, a_corr) * l_phys;
        if (v_link_3d > 1.0e-21f) {
            size_scale = powf(weibull_ref_area / v_link_3d, 1.0f / m_eff);
        }
    } else if (h_eff > l_phys) {
        // 2D RVE homogenization across N_rve = (h_eff / l_phys)^2 correlation areas -> 1 / sqrt(N_rve) = l_phys / h_eff
        m_eff = fminf(500.0f, weibull_modulus * (h_eff / l_phys));
    }

    const float gamma_mean = tgammaf(1.0f + 1.0f / m_eff);
    const float w = (powf(neg_ln_1mu, 1.0f / m_eff) / gamma_mean) * eta_w * size_scale;
    return fminf(fmaxf(w, 0.15f), 3.00f);
}

} // namespace Blast::Materials

#endif // BLAST_MATERIALS_WEIBULL_HETEROGENEITY_HPP
