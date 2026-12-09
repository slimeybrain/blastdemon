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
            `Unknown MPM particle_distribution '${String(value)}' on ${where}. ` +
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
            `Unknown MPM boundary_filling '${String(value)}' on ${where}. ` +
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
