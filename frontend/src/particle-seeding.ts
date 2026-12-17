/**
 * Single source of truth for MPM particle lattice seeding resolution (Directive 6 / 12).
 *
 * PRECEDENCE (highest first) - one rule used by the serializer, the UI, and the tests:
 *
 *   1. MPMObject3D/2D node  (explicit override, else 'Default' / 0 = inherit)
 *   2. MPMDomain3D/2D node  (solver-level default)
 *   3. Solver fallback      ('Cartesian', 'Stairstepped', 8 for 3D / 4 for 2D)
 *
 * 'Default' (for particle_distribution / boundary_filling) or 0 / 'Default' / undefined (for ppc)
 * ALWAYS means "inherit from the MPM Domain". Any explicit value on an object (including 'Cartesian'
 * or 'Stairstepped' when the domain uses 'BlueNoise' or 'Partial') is ALWAYS honoured.
 *
 * This module is intentionally pure (no DOM, no state) so it can be unit-tested headless.
 */

export const PARTICLE_DISTRIBUTIONS = ['Cartesian', 'Hexagonal', 'Jittered', 'BlueNoise'] as const;
export type ParticleDistribution = typeof PARTICLE_DISTRIBUTIONS[number];

export const PARTICLE_DISTRIBUTION_INHERIT = 'Default';
export const PARTICLE_DISTRIBUTION_OPTIONS_INHERITING: readonly string[] = [
    PARTICLE_DISTRIBUTION_INHERIT,
    ...PARTICLE_DISTRIBUTIONS
];
export const PARTICLE_DISTRIBUTION_OPTIONS_EXPLICIT: readonly string[] = [...PARTICLE_DISTRIBUTIONS];
export const SOLVER_DEFAULT_PARTICLE_DISTRIBUTION: ParticleDistribution = 'Cartesian';

export const BOUNDARY_FILLINGS = ['Stairstepped', 'Partial'] as const;
export type BoundaryFilling = typeof BOUNDARY_FILLINGS[number];

export const BOUNDARY_FILLING_INHERIT = 'Default';
export const BOUNDARY_FILLING_OPTIONS_INHERITING: readonly string[] = [
    BOUNDARY_FILLING_INHERIT,
    ...BOUNDARY_FILLINGS
];
export const BOUNDARY_FILLING_OPTIONS_EXPLICIT: readonly string[] = [...BOUNDARY_FILLINGS];
export const SOLVER_DEFAULT_BOUNDARY_FILLING: BoundaryFilling = 'Stairstepped';

export const PPC_INHERIT = 0;

export type SeedingSource = 'object' | 'domain' | 'solver-default';

export interface ResolvedParticleDistribution {
    distribution: ParticleDistribution;
    source: SeedingSource;
}

export interface ResolvedBoundaryFilling {
    filling: BoundaryFilling;
    source: SeedingSource;
}

export interface ResolvedParticlePpc {
    ppc: number;
    source: SeedingSource;
}

const DIST_ALIASES: Record<string, ParticleDistribution> = {
    'cartesian': 'Cartesian',
    'hexagonal': 'Hexagonal',
    'jittered': 'Jittered',
    'bluenoise': 'BlueNoise',
    'blue noise': 'BlueNoise',
    'blue_noise': 'BlueNoise',
};

const FILL_ALIASES: Record<string, BoundaryFilling> = {
    'stairstepped': 'Stairstepped',
    'stair-stepped': 'Stairstepped',
    'partial': 'Partial',
};

export function isInheritSeedingValue(value: unknown): boolean {
    if (value === undefined || value === null || value === '') return true;
    const s = String(value).trim().toLowerCase();
    return s === '' || s === 'default' || s === 'inherit' || s === 'inherit domain';
}

export function isInheritPpc(value: unknown): boolean {
    if (isInheritSeedingValue(value)) return true;
    const n = Number(value);
    return !Number.isFinite(n) || n <= 0;
}

export function canonicalParticleDistribution(value: unknown, where: string): ParticleDistribution {
    const key = String(value).trim().toLowerCase();
    const hit = DIST_ALIASES[key];
    if (!hit) {
        throw new Error(
            `Unknown particle_distribution '${String(value)}' on ${where}. ` +
            `Valid: ${PARTICLE_DISTRIBUTIONS.join(', ')} (or 'Default' to inherit).`
        );
    }
    return hit;
}

export function canonicalBoundaryFilling(value: unknown, where: string): BoundaryFilling {
    const key = String(value).trim().toLowerCase();
    const hit = FILL_ALIASES[key];
    if (!hit) {
        throw new Error(
            `Unknown boundary_filling '${String(value)}' on ${where}. ` +
            `Valid: ${BOUNDARY_FILLINGS.join(', ')} (or 'Default' to inherit).`
        );
    }
    return hit;
}

export function resolveParticleDistribution(
    objectDist: unknown,
    domainDist: unknown,
    names: { object?: string; domain?: string } = {}
): ResolvedParticleDistribution {
    if (!isInheritSeedingValue(objectDist)) {
        return {
            distribution: canonicalParticleDistribution(objectDist, `object '${names.object ?? '?'}'`),
            source: 'object'
        };
    }
    if (!isInheritSeedingValue(domainDist)) {
        return {
            distribution: canonicalParticleDistribution(domainDist, `domain '${names.domain ?? '?'}'`),
            source: 'domain'
        };
    }
    return {
        distribution: SOLVER_DEFAULT_PARTICLE_DISTRIBUTION,
        source: 'solver-default'
    };
}

export function resolveBoundaryFilling(
    objectFill: unknown,
    domainFill: unknown,
    names: { object?: string; domain?: string } = {}
): ResolvedBoundaryFilling {
    if (!isInheritSeedingValue(objectFill)) {
        return {
            filling: canonicalBoundaryFilling(objectFill, `object '${names.object ?? '?'}'`),
            source: 'object'
        };
    }
    if (!isInheritSeedingValue(domainFill)) {
        return {
            filling: canonicalBoundaryFilling(domainFill, `domain '${names.domain ?? '?'}'`),
            source: 'domain'
        };
    }
    return {
        filling: SOLVER_DEFAULT_BOUNDARY_FILLING,
        source: 'solver-default'
    };
}

export function resolveParticlePpc(
    objectPpc: unknown,
    domainPpc: unknown,
    is2D: boolean = false
): ResolvedParticlePpc {
    if (!isInheritPpc(objectPpc)) {
        return {
            ppc: Math.max(1, Math.round(Number(objectPpc))),
            source: 'object'
        };
    }
    if (!isInheritPpc(domainPpc)) {
        return {
            ppc: Math.max(1, Math.round(Number(domainPpc))),
            source: 'domain'
        };
    }
    return {
        ppc: is2D ? 4 : 8,
        source: 'solver-default'
    };
}

/**
 * Derives the preview seeding cell size `dx` for `SPHDomain3D` when no `DomainMesh3D` is connected:
 *   `particle_spacing > 0 ? particle_spacing * Math.cbrt(ppc) : 0.02`
 */
export function resolveSPHPreviewCellSize(
    sphDomainParams: Record<string, any> | null | undefined,
    ppcOverride?: number
): number {
    const dp = Number(sphDomainParams?.particle_spacing ?? 0);
    const effPpc = (ppcOverride !== undefined && Number.isFinite(ppcOverride) && ppcOverride > 0)
        ? ppcOverride
        : resolveParticlePpc(undefined, sphDomainParams?.ppc, false).ppc;
    return (Number.isFinite(dp) && dp > 0) ? dp * Math.cbrt(Math.max(1, effPpc)) : 0.02;
}

export interface AutoFittedParticleBounds3D {
    xmin: number;
    xmax: number;
    ymin: number;
    ymax: number;
    zmin: number;
    zmax: number;
    dx: number;
    nx: number;
    ny: number;
    nz: number;
}

/**
 * Computes auto-fitted 3D spatial bounds and seeding cell size `dx` around `SPHObject3D` / `MPMObject3D`
 * nodes when an `SPHDomain3D` has no connected `DomainMesh3D`.
 */
export function computeSPHAutoFitBounds3D(
    sphDomainParams: Record<string, any> | null | undefined,
    objectNodes: ReadonlyArray<{ parameters?: Record<string, any> }>
): AutoFittedParticleBounds3D {
    let maxPpc = resolveParticlePpc(undefined, sphDomainParams?.ppc, false).ppc;
    for (const obj of objectNodes) {
        const op = resolveParticlePpc(obj.parameters?.ppc, sphDomainParams?.ppc, false).ppc;
        if (op > maxPpc) maxPpc = op;
    }
    const dx = resolveSPHPreviewCellSize(sphDomainParams, maxPpc);

    if (
        sphDomainParams &&
        sphDomainParams.xmin !== undefined && sphDomainParams.xmax !== undefined &&
        Number(sphDomainParams.xmax) > Number(sphDomainParams.xmin)
    ) {
        const xmin = Number(sphDomainParams.xmin);
        const xmax = Number(sphDomainParams.xmax);
        const ymin = Number(sphDomainParams.ymin ?? 0.0);
        const ymax = Number(sphDomainParams.ymax ?? 1.0);
        const zmin = Number(sphDomainParams.zmin ?? 0.0);
        const zmax = Number(sphDomainParams.zmax ?? 1.0);
        return {
            xmin, xmax, ymin, ymax, zmin, zmax, dx,
            nx: Math.max(1, Math.round((xmax - xmin) / dx)),
            ny: Math.max(1, Math.round((ymax - ymin) / dx)),
            nz: Math.max(1, Math.round((zmax - zmin) / dx))
        };
    }

    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;

    for (const obj of objectNodes) {
        const p = obj.parameters || {};
        if (p.visible === false || p.hidden === true) continue;
        const shape = String(p.shape_type || p.shape || 'Box');
        const px = Number(p.pos_x ?? p.x ?? 0.0);
        const py = Number(p.pos_y ?? p.y ?? 0.0);
        const pz = Number(p.pos_z ?? p.z ?? 0.0);
        let hx = 0.1, hy = 0.1, hz = 0.1;
        if (shape === 'Sphere' || shape === 'Circle') {
            const r = Math.max(dx, Number(p.radius ?? 0.1));
            hx = r; hy = r; hz = r;
        } else if (shape === 'Cylinder') {
            const r = Math.max(dx, Number(p.radius ?? 0.1));
            const h = Math.max(dx, Number(p.height ?? 0.2));
            const maxDim = Math.max(r, h * 0.5);
            const hasRot = (Number(p.rot_x || 0) !== 0 || Number(p.rot_y || 0) !== 0 || Number(p.rot_z || 0) !== 0);
            hx = hasRot ? maxDim : r;
            hy = hasRot ? maxDim : r;
            hz = hasRot ? maxDim : h * 0.5;
        } else {
            const sx = Math.max(dx, Number(p.size_x ?? p.lx ?? 0.2));
            const sy = Math.max(dx, Number(p.size_y ?? p.ly ?? 0.2));
            const sz = Math.max(dx, Number(p.size_z ?? p.lz ?? 0.2));
            const hasRot = (Number(p.rot_x || 0) !== 0 || Number(p.rot_y || 0) !== 0 || Number(p.rot_z || 0) !== 0);
            if (hasRot) {
                const diag = 0.5 * Math.sqrt(sx * sx + sy * sy + sz * sz);
                hx = diag; hy = diag; hz = diag;
            } else {
                hx = sx * 0.5; hy = sy * 0.5; hz = sz * 0.5;
            }
        }
        minX = Math.min(minX, px - hx); maxX = Math.max(maxX, px + hx);
        minY = Math.min(minY, py - hy); maxY = Math.max(maxY, py + hy);
        minZ = Math.min(minZ, pz - hz); maxZ = Math.max(maxZ, pz + hz);
    }

    if (!Number.isFinite(minX) || maxX <= minX) {
        minX = -0.5; maxX = 0.5;
        minY = -0.5; maxY = 0.5;
        minZ = -0.5; maxZ = 0.5;
    } else {
        const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 4 * dx);
        const pad = Math.max(2 * dx, span * 0.25);
        minX -= pad; maxX += pad;
        minY -= pad; maxY += pad;
        minZ -= pad; maxZ += pad;
    }

    return {
        xmin: minX, xmax: maxX,
        ymin: minY, ymax: maxY,
        zmin: minZ, zmax: maxZ,
        dx,
        nx: Math.max(1, Math.round((maxX - minX) / dx)),
        ny: Math.max(1, Math.round((maxY - minY) / dx)),
        nz: Math.max(1, Math.round((maxZ - minZ) / dx))
    };
}

export function describeResolvedParticleDistribution(r: ResolvedParticleDistribution): string {
    switch (r.source) {
        case 'object': return `${r.distribution} (set on object)`;
        case 'domain': return `${r.distribution} (inherited from domain)`;
        default: return `${r.distribution} (solver default)`;
    }
}

export function describeResolvedBoundaryFilling(r: ResolvedBoundaryFilling): string {
    switch (r.source) {
        case 'object': return `${r.filling} (set on object)`;
        case 'domain': return `${r.filling} (inherited from domain)`;
        default: return `${r.filling} (solver default)`;
    }
}

export function describeResolvedParticlePpc(r: ResolvedParticlePpc): string {
    switch (r.source) {
        case 'object': return `${r.ppc} PPC (set on object)`;
        case 'domain': return `${r.ppc} PPC (inherited from domain)`;
        default: return `${r.ppc} PPC (solver default)`;
    }
}
