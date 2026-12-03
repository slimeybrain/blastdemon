/**
 * Single source of truth for MPM transfer-scheme resolution (Directive 6 / 12).
 *
 * PRECEDENCE (highest first) - exactly one rule, used by the serializer, the UI and the tests:
 *
 *     1. MPMObject3D/2D node  `transfer_scheme`   (explicit scheme, else 'Default' = inherit)
 *     2. Material node        `transfer_scheme`   (explicit scheme, else 'Default' = inherit)
 *     3. MPMDomain node       `transfer_scheme`   (always an explicit scheme)
 *     4. Solver default       'BSpline'           (only reached if the domain value is missing/legacy 'Default')
 *
 * 'Default' (or undefined/empty) ALWAYS means "inherit from the next level down the list". An explicit
 * scheme is ALWAYS honoured - there is no hidden override anywhere else (the backend used to silently turn a
 * material-level 'BSpline' back into the domain scheme; that rule has been removed).
 *
 * This module is intentionally pure (no DOM, no state) so it can be unit-tested headless.
 */

export const TRANSFER_SCHEMES = ['BSpline', 'Radial MLS', 'Cubic BSpline', 'GIMP', 'Standard'] as const;
export type TransferScheme = typeof TRANSFER_SCHEMES[number];

export const TRANSFER_SCHEME_INHERIT = 'Default';

/** Options shown in a Material/Object dropdown (can inherit). */
export const TRANSFER_SCHEME_OPTIONS_INHERITING: readonly string[] = [TRANSFER_SCHEME_INHERIT, ...TRANSFER_SCHEMES];
/** Options shown in the MPM Domain dropdown (always explicit). */
export const TRANSFER_SCHEME_OPTIONS_EXPLICIT: readonly string[] = [...TRANSFER_SCHEMES];

export const SOLVER_DEFAULT_TRANSFER_SCHEME: TransferScheme = 'BSpline';

export type TransferSchemeSource = 'object' | 'material' | 'domain' | 'solver-default';

export interface ResolvedTransferScheme {
    scheme: TransferScheme;
    source: TransferSchemeSource;
}

/** Accepted spellings -> canonical scheme. Anything else is an error (never silently mapped). */
const ALIASES: Record<string, TransferScheme> = {
    'bspline': 'BSpline',
    'b-spline': 'BSpline',
    'radial mls': 'Radial MLS',
    'radialmls': 'Radial MLS',
    'cubic bspline': 'Cubic BSpline',
    'cubicbspline': 'Cubic BSpline',
    'gimp': 'GIMP',
    'standard': 'Standard',
};

export function isInheritScheme(value: unknown): boolean {
    return value === undefined || value === null || value === '' || value === TRANSFER_SCHEME_INHERIT;
}

/** Canonicalise an explicit scheme string. Throws on an unknown value (fail loudly, no silent BSpline). */
export function canonicalTransferScheme(value: unknown, where: string): TransferScheme {
    const key = String(value).trim().toLowerCase();
    const hit = ALIASES[key];
    if (!hit) {
        throw new Error(`Unknown MPM transfer scheme '${String(value)}' on ${where}. ` +
            `Valid: ${TRANSFER_SCHEMES.join(', ')} (or 'Default' to inherit).`);
    }
    return hit;
}

export function resolveTransferScheme(
    objectScheme: unknown,
    materialScheme: unknown,
    domainScheme: unknown,
    names: { object?: string; material?: string; domain?: string } = {}
): ResolvedTransferScheme {
    if (!isInheritScheme(objectScheme)) {
        return { scheme: canonicalTransferScheme(objectScheme, `object '${names.object ?? '?'}'`), source: 'object' };
    }
    if (!isInheritScheme(materialScheme)) {
        return { scheme: canonicalTransferScheme(materialScheme, `material '${names.material ?? '?'}'`), source: 'material' };
    }
    if (!isInheritScheme(domainScheme)) {
        return { scheme: canonicalTransferScheme(domainScheme, `domain '${names.domain ?? '?'}'`), source: 'domain' };
    }
    return { scheme: SOLVER_DEFAULT_TRANSFER_SCHEME, source: 'solver-default' };
}

/** Human-readable explanation, e.g. "GIMP (inherited from domain)". Used by the UI. */
export function describeResolvedTransferScheme(r: ResolvedTransferScheme): string {
    switch (r.source) {
        case 'object': return `${r.scheme} (set on object)`;
        case 'material': return `${r.scheme} (set on material)`;
        case 'domain': return `${r.scheme} (inherited from domain)`;
        default: return `${r.scheme} (solver default - domain has no scheme)`;
    }
}

/**
 * One-time legacy migration for a Material node.
 * Before schema v2 the backend treated a material-level 'BSpline' as "inherit the domain scheme" whenever the
 * domain was not BSpline, and older UI code stamped 'BSpline' onto materials. To preserve the effective behaviour
 * of every existing model exactly, a legacy material-level 'BSpline' becomes 'Default' (inherit).
 * Returns true if the value was changed.
 */
export function migrateLegacyMaterialTransferScheme(materialParams: Record<string, any>): boolean {
    if (materialParams['transfer_scheme'] === 'BSpline') {
        materialParams['transfer_scheme'] = TRANSFER_SCHEME_INHERIT;
        return true;
    }
    return false;
}

/** Current model schema version. Bump when adding another migration. */
export const MODEL_SCHEMA_VERSION = 2;
