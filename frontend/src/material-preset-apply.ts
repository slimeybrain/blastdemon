/**
 * Deterministic, history-independent preset application for Material nodes (Directive 6 / 12 / 15).
 *
 * THE BUG THIS PREVENTS
 * ---------------------
 * Presets used to be applied by overlaying only the keys a preset happens to define onto the node's current
 * parameters (`Object.assign(updates, presetData)`). Any key the preset did NOT define silently kept whatever the
 * previously selected material had (e.g. selecting Lead after Weldox 700E left Weldox's Johnson-Cook damage
 * constants on the "Lead" node). 101 of 248 presets produced a different node depending on what was selected
 * before them.
 *
 * THE RULE
 * --------
 * Selecting a preset produces EXACTLY   baseline  <-  preset   regardless of the node's previous contents:
 *   - every physics key that ANY preset can set (computed automatically, so new preset keys are covered with no
 *     code change) is first reset to an explicit baseline value;
 *   - the chosen preset's own values are then laid on top.
 * Keys that no preset defines at all (user-only switches such as erosion toggles) are never touched.
 *
 * This module is pure (no DOM / no state) so the regression tests can run it headless.
 */

import { MPM_MATERIAL_PRESETS } from './mpm-presets.js';

/** Keys that identify, describe or structurally select a material - never reset by the physics baseline. */
export const PRESET_NON_PHYSICS_KEYS: ReadonlySet<string> = new Set([
    'reference', 'category', 'provenance', 'test_method', 'description', 'notes', 'tags',
    'material_model', 'material_type', 'preset', 'base_preset', 'composition', 'name', 'color',
    'transfer_scheme', 'ale_mode_override', 'is_rigid', 'is_fixed',
    'solid_model', 'burn_model', 'product_model',
    'afterburn_provenance',
    'charge_target', 'seabed_target', 'ambient_air_target', 'water_target', 'domain_target', 'body_target',
]);

/**
 * Johnson-Cook fracture-locus neutral baseline when a preset carries NO D1..D5 data.
 *
 * In ConstitutiveDispatcher.hpp, whenever |jc_d1| > 0 or |jc_d2| > 0 the solver evaluates the authoritative
 * published Johnson-Cook locus directly without rescaling by failure_strain; when jc_d1 == 0 and jc_d2 == 0,
 * it falls back to the preset's calibrated uniaxial failure_strain with smooth Rice-Tracey triaxiality scaling.
 * Keeping all five neutral constants at 0.0 ensures history-independence without overriding failure_strain.
 */
export const JC_DAMAGE_NEUTRAL: Readonly<Record<string, number>> = {
    jc_d1: 0.0, jc_d2: 0.0, jc_d3: 0.0, jc_d4: 0.0, jc_d5: 0.0,
};

let cachedPhysicsKeys: string[] | null = null;

/** Union of every key any preset defines, minus identity/metadata keys. Computed once from the live preset table. */
export function getPresetPhysicsKeys(): readonly string[] {
    if (!cachedPhysicsKeys) {
        const keys = new Set<string>();
        for (const preset of Object.values(MPM_MATERIAL_PRESETS)) {
            for (const k of Object.keys(preset)) {
                if (!PRESET_NON_PHYSICS_KEYS.has(k)) keys.add(k);
            }
        }
        for (const k of Object.keys(JC_DAMAGE_NEUTRAL)) keys.add(k);
        cachedPhysicsKeys = Array.from(keys).sort();
    }
    return cachedPhysicsKeys;
}

/**
 * Baseline value for a physics key: the node-default table value if one exists, else the JC-neutral shape,
 * else `undefined` (key removed -> solver/UI treat it as "not applicable to this material").
 */
function baselineValue(key: string, baseline: Readonly<Record<string, any>>, presetData: Record<string, any>): any {
    // Hill48 reference yield tracks the preset's own yield stress (isotropic equivalent) unless the preset sets it.
    if (key === 'hill_sigma_y0' && presetData['yield_stress'] !== undefined) return presetData['yield_stress'];
    if (key in JC_DAMAGE_NEUTRAL) return JC_DAMAGE_NEUTRAL[key];
    return baseline[key];
}

/**
 * Apply a preset to a parameter dictionary in place: reset all preset-settable physics keys to the baseline, then
 * overlay the preset. Identity/metadata keys that the preset carries (provenance, test_method, solid_model, ...)
 * are copied exactly as before; `transfer_scheme` is NEVER copied from a preset (a material preset must not
 * decide the numerical scheme) and `reference`/`category` are handled by the caller.
 *
 * Idempotent: apply(apply(x, P), P) === apply(x, P), and apply(x, P) is independent of x's physics keys.
 */
export function applyPresetPhysicsToParameters(
    parameters: Record<string, any>,
    presetName: string,
    nodeDefaults: Readonly<Record<string, any>>
): boolean {
    const presetData = MPM_MATERIAL_PRESETS[presetName] as Record<string, any> | undefined;
    if (!presetData) return false;

    for (const key of getPresetPhysicsKeys()) {
        if (Object.prototype.hasOwnProperty.call(presetData, key)) {
            parameters[key] = presetData[key];
            continue;
        }
        const base = baselineValue(key, nodeDefaults, presetData);
        if (base === undefined) delete parameters[key];
        else parameters[key] = base;
    }

    for (const [k, v] of Object.entries(presetData)) {
        if (k === 'reference' || k === 'category' || k === 'transfer_scheme' || k === 'ale_mode_override') continue;
        if (PRESET_NON_PHYSICS_KEYS.has(k)) parameters[k] = v;
    }
    return true;
}

/**
 * Deterministic preset application for gas/explosive Material models (JWL Detonation Gas, Ideal Gas, Ideal Gas Charge).
 * Clears every preset-settable physics key not defined by the preset so stale solid or prior-explosive values
 * (e.g. steel density=7850 on Air, or TNT afterburn on a non-afterburning HE) can never survive a preset switch.
 * The caller's model-specific guaranteed-defaults block then fills in exact model defaults (e.g. ideal gas rho = P/(R*T)).
 */
export function applyNonSolidPresetPhysicsToParameters(
    parameters: Record<string, any>,
    presetName: string
): boolean {
    const presetData = MPM_MATERIAL_PRESETS[presetName] as Record<string, any> | undefined;
    if (!presetData) return false;

    for (const key of getPresetPhysicsKeys()) {
        if (Object.prototype.hasOwnProperty.call(presetData, key)) {
            parameters[key] = presetData[key];
        } else {
            delete parameters[key];
        }
    }

    for (const [k, v] of Object.entries(presetData)) {
        if (k === 'reference' || k === 'category' || k === 'transfer_scheme' || k === 'ale_mode_override') continue;
        if (PRESET_NON_PHYSICS_KEYS.has(k)) parameters[k] = v;
    }
    return true;
}

/** Returns true for 2D/3D particle object node types (MPMObject3D, SPHObject3D, MPMObject2D) that share constitutive presets. */
export function isParticleObjectPresetTarget(nodeType?: string | null): boolean {
    return nodeType === 'MPMObject3D' || nodeType === 'SPHObject3D' || nodeType === 'MPMObject2D';
}

/**
 * Applies any preset from mpm-presets.ts to a Material, MPMObject3D, SPHObject3D, or MPMObject2D parameter dictionary,
 * treating SPHObject3D identically to MPMObject3D while preserving per-object geometry and kinematic overrides.
 */
export function applyPresetToParticleOrMaterialParameters(
    nodeType: string,
    parameters: Record<string, any>,
    presetName: string,
    materialBaseline: Readonly<Record<string, any>>
): boolean {
    if (nodeType !== 'Material' && !isParticleObjectPresetTarget(nodeType)) {
        return false;
    }
    const presetData = MPM_MATERIAL_PRESETS[presetName] as Record<string, any> | undefined;
    if (!presetData) return false;
    const matModel = String(presetData.material_model || parameters['material_model'] || '');
    if (matModel === 'JWL Detonation Gas' || matModel === 'Ideal Gas' || matModel === 'Ideal Gas Charge') {
        return applyNonSolidPresetPhysicsToParameters(parameters, presetName);
    }
    return applyPresetPhysicsToParameters(parameters, presetName, materialBaseline);
}

/** Physics keys whose current value differs between two parameter dictionaries (used by tests and the audit tool). */
export function diffPhysicsKeys(a: Record<string, any>, b: Record<string, any>): string[] {
    const out: string[] = [];
    for (const k of getPresetPhysicsKeys()) {
        if (JSON.stringify(a[k]) !== JSON.stringify(b[k])) out.push(k);
    }
    return out;
}
