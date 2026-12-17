import { SimulationState, SimulationStatus, LayoutNode, PanelNode, SplitNode, LayoutDirection, PanelType, Model, Workspace, AppState, Node, Connection, NodeType, Port, ModelViewConfig, ModelViewCamera, ModelViewSlice, ModelViewToggles, isDomainMesh3DNode, isDomainMesh2DNode } from './types.js';
import {
    MPM_MATERIAL_PRESETS,
    getPresetsForConstitutiveModel,
    getDefaultPresetForModel,
    isIdealGasAirMaterial,
    isIdealGasChargeMaterial as isIdealGasChargeModel,
    isAnyExplosiveMaterial,
    isWaterMaterialModel,
    isGeomaterialModel,
    isFluidOrGasModel,
} from './mpm-presets.js';
import { isAirMaterialNode } from './serialization.js';
import { resolveParticleDistribution, resolveBoundaryFilling } from './particle-seeding.js';
import { classifyError, ModelErrorEntry } from './error-diagnostics.js';
import { canonicalizeQuantity, DEFAULT_QUANTITY_RANGES, getQuantityStyle, syncLegacyParamsToQuantityStyles } from './contour-style.js';
import { syncFEMPartAndNodeParams, sectionTypeToTopology, topologyToSectionType } from './fem-setup-types.js';
import { getParamKeysForNode, shouldSkipNodeParameter, getParameterInfo } from './parameter-definitions.js';
import { applyPresetPhysicsToParameters, applyNonSolidPresetPhysicsToParameters, JC_DAMAGE_NEUTRAL } from './material-preset-apply.js';
import { TRANSFER_SCHEME_INHERIT, MODEL_SCHEMA_VERSION, migrateLegacyMaterialTransferScheme, resolveTransferScheme, describeResolvedTransferScheme, ResolvedTransferScheme, isInheritScheme } from './transfer-scheme.js';
export { canonicalizeQuantity, DEFAULT_QUANTITY_RANGES };

/**
 * Safely interpret boolean or string-encoded ('Enabled'/'Disabled', 'true'/'false', 1/0) node parameters.
 * Never use raw `Boolean(val)` on node parameters, as `Boolean('Disabled') === true`.
 */
export function parseParamBool(value: any, defaultValue: boolean = false): boolean {
    if (value === undefined || value === null || value === '') return defaultValue;
    if (typeof value === 'boolean') return value;
    if (typeof value === 'number') return value !== 0;
    const s = String(value).trim().toLowerCase();
    if (s === 'true' || s === '1' || s === 'yes' || s === 'enabled' || s === 'on') return true;
    if (s === 'false' || s === '0' || s === 'no' || s === 'disabled' || s === 'off') return false;
    return defaultValue;
}

export interface MaterialPresetDiffItem {
    key: string;
    label: string;
    currentVal: any;
    standardVal: any;
}

export interface MaterialPresetDiff {
    basePreset: string | null;
    isModified: boolean;
    modifiedParams: MaterialPresetDiffItem[];
}

const PRESET_METADATA_KEYS = new Set([
    'reference', 'category', 'provenance', 'test_method', 'description', 'notes', 'tags',
    'material_model', 'material_type', 'preset', 'base_preset', 'composition', 'name', 'color',
    'transfer_scheme', 'ale_mode_override', 'is_rigid', 'is_fixed', 'smooth_plastic_strain', 'enable_crack_splitting', 'enable_gas_splitting', 'mpm_formulation', 'charge_target', 'seabed_target', 'ambient_air_target', 'water_target',
    'domain_target', 'body_target', 'afterburn_provenance'
]);

function getStandardPresetValue(presetData: Record<string, any>, key: string, matModel: string): any {
    if (presetData[key] !== undefined) return presetData[key];
    if (matModel === 'Ideal Gas' || matModel === 'Air') {
        if (key === 'initial_temperature') return presetData['atm_temperature'] ?? 288.15;
        if (key === 'ideal_gamma') return presetData['gamma'] ?? 1.4;
        if (key === 'gamma') return presetData['ideal_gamma'] ?? 1.4;
        if (key === 'density') {
            const p = Number(presetData['atm_pressure'] ?? 101325.0);
            const r = Number(presetData['ideal_R'] ?? 287.058);
            const t = Number(presetData['atm_temperature'] ?? 288.15);
            return p / (Math.max(1.0, r) * Math.max(1.0, t));
        }
    } else if (matModel === 'Ideal Gas Charge') {
        if (key === 'initial_temperature') {
            const e0 = Number(presetData['ideal_e_0'] ?? presetData['detonation_energy'] ?? 4.29e6);
            const g = Number(presetData['ideal_gamma'] ?? 1.4);
            const r = Number(presetData['ideal_R'] ?? 287.058);
            const cv = r / Math.max(0.01, g - 1.0);
            return e0 / cv;
        }
        if (key === 'detonation_energy') return presetData['ideal_e_0'] ?? presetData['detonation_energy'];
    } else if (matModel === 'JWL Detonation Gas' || matModel === 'JWL Charge') {
        if (key === 'density') return presetData['rho'] ?? presetData['density'];
        if (key === 'rho') return presetData['density'] ?? presetData['rho'];
        if (key === 'initial_temperature') return presetData['T_room'] ?? 293.0;
        if (key === 'afterburn_enabled') return false;
        if (key === 'afterburn_energy' || key === 'afterburn_fuel_fraction' || key === 'afterburn_stoich_ratio' || key === 'afterburn_tau_expansion') return 0.0;
        if (key === 'afterburn_ignition_temp') return 600.0;
        if (key === 'afterburn_tau_chem') return 1.0e-5;
        if (key === 'afterburn_c_edc') return 0.15;
        if (key === 'afterburn_ambient_o2_fraction') return 0.233;
    } else {
        if (key === 'initial_temperature') return presetData['T_room'] ?? presetData['davis_t0'] ?? 293.0;
        if (key in JC_DAMAGE_NEUTRAL) return JC_DAMAGE_NEUTRAL[key];
        if (key === 'hill_sigma_y0' && presetData['yield_stress'] !== undefined) return presetData['yield_stress'];
    }
    return undefined;
}

function valuesDiffer(a: any, b: any): boolean {
    if (typeof a === 'boolean' || typeof b === 'boolean') {
        return Boolean(a) !== Boolean(b);
    }
    const na = Number(a);
    const nb = Number(b);
    if (a !== '' && b !== '' && a !== null && b !== null && !isNaN(na) && !isNaN(nb)) {
        const tol = 1e-9 * Math.max(1.0, Math.abs(na), Math.abs(nb));
        return Math.abs(na - nb) > tol;
    }
    return String(a ?? '') !== String(b ?? '');
}

export function getMaterialPresetDiff(parameters: Record<string, any> | undefined): MaterialPresetDiff {
    if (!parameters) return { basePreset: null, isModified: false, modifiedParams: [] };
    const presetVal = parameters['preset'];
    const rawBase = parameters['base_preset'];
    const basePreset = (typeof rawBase === 'string' && rawBase !== 'Custom' && MPM_MATERIAL_PRESETS[rawBase])
        ? rawBase
        : (typeof presetVal === 'string' && presetVal !== 'Custom' && MPM_MATERIAL_PRESETS[presetVal] ? presetVal : null);

    if (!basePreset) {
        return {
            basePreset: null,
            isModified: presetVal === 'Custom',
            modifiedParams: []
        };
    }

    const presetData = MPM_MATERIAL_PRESETS[basePreset] as Record<string, any>;
    const matModel = String(parameters['material_model'] || 'Hypoelastic');
    const candidateKeys = getParamKeysForNode('Material', parameters);
    const modifiedParams: MaterialPresetDiffItem[] = [];

    for (const key of candidateKeys) {
        if (PRESET_METADATA_KEYS.has(key)) continue;
        if (shouldSkipNodeParameter(key, 'Material', parameters)) continue;
        const curVal = parameters[key];
        if (curVal === undefined) continue;
        const stdVal = getStandardPresetValue(presetData, key, matModel);
        if (stdVal === undefined) continue;
        if (valuesDiffer(curVal, stdVal)) {
            const info = getParameterInfo(key, 'Material');
            modifiedParams.push({
                key,
                label: info?.label || key,
                currentVal: curVal,
                standardVal: stdVal
            });
        }
    }

    return {
        basePreset,
        isModified: presetVal === 'Custom' || modifiedParams.length > 0,
        modifiedParams
    };
}

export function formatMaterialSummary(matNode: Node | undefined | null): string {
    if (!matNode) return 'Material';
    const p = matNode.parameters || {};
    const matModel = p['material_model'] || 'Material';
    const preset = p['preset'];
    const diff = getMaterialPresetDiff(p);
    if (diff.basePreset && (preset === 'Custom' || diff.modifiedParams.length > 0)) {
        return `${diff.basePreset} (Modified)`;
    }
    if (preset === 'Custom') {
        return `${matModel} (Custom)`;
    }
    return preset || p['composition'] || p['material_type'] || matModel;
}

function finalizeMaterialPresetState(parameters: Record<string, any>, updatedKey: string | undefined, isModifiedParam: boolean): void {
    if (updatedKey === 'preset' && parameters['preset'] === 'Custom') {
        delete parameters['base_preset'];
        delete parameters['reference'];
        delete parameters['test_method'];
        parameters['provenance'] = 'user';
        return;
    }
    const curPreset = parameters['preset'];
    if (typeof curPreset === 'string' && curPreset !== 'Custom' && MPM_MATERIAL_PRESETS[curPreset]) {
        parameters['base_preset'] = curPreset;
    }
    if (isModifiedParam) {
        const diff = getMaterialPresetDiff(parameters);
        if (diff.basePreset && diff.modifiedParams.length === 0) {
            parameters['preset'] = diff.basePreset;
            parameters['provenance'] = MPM_MATERIAL_PRESETS[diff.basePreset]?.provenance || 'experimental';
        } else {
            parameters['preset'] = 'Custom';
            parameters['provenance'] = 'user';
        }
    }
}

export function syncMPMMaterialParameters(node: Node, parameters: Record<string, any>, updatedKey?: string): void {
    if (node.type !== 'Material' && (node.type as any) !== 'MPMMaterialSteel' && (node.type as any) !== 'MPMMaterial' && (node.type as any) !== 'MaterialSteel') {
        return;
    }
    if (node.type !== 'Material') {
        node.type = 'Material';
    }

    // Normalize material_model from legacy material_type if not explicitly set
    if (parameters['material_model'] === undefined) {
        const legacyType = parameters['material_type'];
        if (legacyType === 'Air') {
            parameters['material_model'] = 'Ideal Gas';
        } else if (legacyType === 'JWL Charge') {
            parameters['material_model'] = 'JWL Detonation Gas';
        } else if (legacyType === 'Ideal Gas Charge') {
            parameters['material_model'] = 'Ideal Gas Charge';
        } else {
            parameters['material_model'] = 'Hypoelastic';
        }
    } else if (parameters['material_model'] === 'JWL Charge') {
        parameters['material_model'] = 'JWL Detonation Gas';
    } else if (parameters['material_model'] === 'Air') {
        parameters['material_model'] = 'Ideal Gas';
    }

    const modelName = parameters['material_model'];
    const validPresets = getPresetsForConstitutiveModel(modelName);

    // 1. High-Explosive JWL Detonation Gas
    if (modelName === 'JWL Detonation Gas') {
        parameters['material_type'] = 'JWL Charge';

        // Check if preset is valid or needs defaulting
        if (!parameters['preset'] || !validPresets.includes(parameters['preset'])) {
            const comp = parameters['composition'];
            if (comp && MPM_MATERIAL_PRESETS[comp]) {
                parameters['preset'] = comp;
            } else {
                parameters['preset'] = 'TNT (Trinitrotoluene)';
            }
        }

        const currentPreset = parameters['preset'];
        if (updatedKey === 'material_model' || updatedKey === 'preset' || (updatedKey === undefined && currentPreset !== 'Custom')) {
            if (currentPreset !== 'Custom' && MPM_MATERIAL_PRESETS[currentPreset]) {
                const pData = MPM_MATERIAL_PRESETS[currentPreset];
                applyNonSolidPresetPhysicsToParameters(parameters, currentPreset);
                parameters['provenance'] = pData.provenance || 'experimental';
                parameters['reference'] = pData.reference;
                if (pData.test_method) parameters['test_method'] = pData.test_method;
                parameters['initial_temperature'] = pData.T_room ?? 293.0;
                if (pData.composition) {
                    parameters['composition'] = pData.composition;
                }
                parameters['base_preset'] = currentPreset;
            }
        }

        // Enforce guaranteed defaults for JWL parameters
        if (parameters['rho'] === undefined) parameters['rho'] = 1630.0;
        if (parameters['detonation_energy'] === undefined) parameters['detonation_energy'] = 4.29e6;
        if (parameters['det_vel'] === undefined) parameters['det_vel'] = 6930.0;
        if (parameters['jwl_A'] === undefined) parameters['jwl_A'] = 373.77e9;
        if (parameters['jwl_B'] === undefined) parameters['jwl_B'] = 3.747e9;
        if (parameters['jwl_R1'] === undefined) parameters['jwl_R1'] = 4.15;
        if (parameters['jwl_R2'] === undefined) parameters['jwl_R2'] = 0.90;
        if (parameters['jwl_omega'] === undefined) parameters['jwl_omega'] = 0.35;
        if (!parameters['composition']) parameters['composition'] = 'TNT';

        if (parameters['afterburn_enabled'] === undefined) {
            if (currentPreset && MPM_MATERIAL_PRESETS[currentPreset]?.afterburn_enabled !== undefined) {
                parameters['afterburn_enabled'] = MPM_MATERIAL_PRESETS[currentPreset].afterburn_enabled;
                parameters['afterburn_energy'] = MPM_MATERIAL_PRESETS[currentPreset].afterburn_energy ?? 0.0;
                parameters['afterburn_fuel_fraction'] = MPM_MATERIAL_PRESETS[currentPreset].afterburn_fuel_fraction ?? 0.0;
                parameters['afterburn_stoich_ratio'] = MPM_MATERIAL_PRESETS[currentPreset].afterburn_stoich_ratio ?? 0.0;
                parameters['afterburn_ignition_temp'] = MPM_MATERIAL_PRESETS[currentPreset].afterburn_ignition_temp ?? 600.0;
                parameters['afterburn_tau_chem'] = MPM_MATERIAL_PRESETS[currentPreset].afterburn_tau_chem ?? 1.0e-5;
                parameters['afterburn_c_edc'] = MPM_MATERIAL_PRESETS[currentPreset].afterburn_c_edc ?? 0.15;
                parameters['afterburn_tau_expansion'] = MPM_MATERIAL_PRESETS[currentPreset].afterburn_tau_expansion ?? 0.0;
                parameters['afterburn_ambient_o2_fraction'] = MPM_MATERIAL_PRESETS[currentPreset].afterburn_ambient_o2_fraction ?? 0.233;
            } else {
                parameters['afterburn_enabled'] = false;
                parameters['afterburn_energy'] = 0.0;
                parameters['afterburn_fuel_fraction'] = 0.0;
                parameters['afterburn_stoich_ratio'] = 0.0;
                parameters['afterburn_ignition_temp'] = 600.0;
                parameters['afterburn_tau_chem'] = 1.0e-5;
                parameters['afterburn_c_edc'] = 0.15;
                parameters['afterburn_tau_expansion'] = 0.0;
                parameters['afterburn_ambient_o2_fraction'] = 0.233;
            }
        }

        const jwlKeys = [
            'rho', 'detonation_energy', 'det_vel', 'jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega',
            'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
            'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
            'afterburn_ambient_o2_fraction'
        ];
        finalizeMaterialPresetState(parameters, updatedKey, Boolean(updatedKey && jwlKeys.includes(updatedKey)));
        return;
    }

    // 2. Atmospheric & Ambient Air (Ideal Gas EOS)
    if (modelName === 'Ideal Gas') {
        parameters['material_type'] = 'Air';

        if (!parameters['preset'] || !validPresets.includes(parameters['preset'])) {
            parameters['preset'] = 'Air (Standard STP, gamma=1.4)';
        }

        const currentPreset = parameters['preset'];
        if (updatedKey === 'material_model' || updatedKey === 'preset' || (updatedKey === undefined && currentPreset !== 'Custom')) {
            if (currentPreset !== 'Custom' && MPM_MATERIAL_PRESETS[currentPreset]) {
                const pData = MPM_MATERIAL_PRESETS[currentPreset];
                applyNonSolidPresetPhysicsToParameters(parameters, currentPreset);
                parameters['provenance'] = pData.provenance || 'experimental';
                parameters['reference'] = pData.reference;
                if (pData.test_method) parameters['test_method'] = pData.test_method;
                parameters['initial_temperature'] = pData.atm_temperature ?? 288.15;
                parameters['base_preset'] = currentPreset;
            }
        }

        if (parameters['atm_pressure'] === undefined) parameters['atm_pressure'] = 101325.0;
        if (parameters['atm_temperature'] === undefined) parameters['atm_temperature'] = 288.15;
        if (parameters['initial_temperature'] === undefined) parameters['initial_temperature'] = parameters['atm_temperature'];
        if (parameters['gamma'] === undefined) parameters['gamma'] = 1.4;
        if (parameters['ideal_R'] === undefined) parameters['ideal_R'] = 287.058;

        if (updatedKey === 'gamma') {
            parameters['ideal_gamma'] = parameters['gamma'];
        } else if (updatedKey === 'ideal_gamma') {
            parameters['gamma'] = parameters['ideal_gamma'];
        } else if (parameters['ideal_gamma'] === undefined) {
            parameters['ideal_gamma'] = parameters['gamma'];
        }

        if (updatedKey === 'initial_temperature') {
            parameters['atm_temperature'] = parameters['initial_temperature'];
        } else if (updatedKey === 'atm_temperature') {
            parameters['initial_temperature'] = parameters['atm_temperature'];
        }

        const curT = Number(parameters['initial_temperature'] ?? parameters['atm_temperature'] ?? 288.15);
        const curR = Number(parameters['ideal_R'] ?? 287.058);
        if (
            updatedKey === 'atm_pressure' ||
            updatedKey === 'atm_temperature' ||
            updatedKey === 'initial_temperature' ||
            updatedKey === 'ideal_R' ||
            parameters['density'] === undefined
        ) {
            parameters['density'] = Number(parameters['atm_pressure']) / (Math.max(1.0, curR) * Math.max(1.0, curT));
        }
        parameters['ambient_p'] = parameters['atm_pressure'];
        parameters['ambient_rho'] = parameters['density'];

        const airKeys = ['atm_pressure', 'atm_temperature', 'initial_temperature', 'gamma', 'ideal_gamma', 'ideal_R', 'density'];
        finalizeMaterialPresetState(parameters, updatedKey, Boolean(updatedKey && airKeys.includes(updatedKey)));
        return;
    }

    // 3. Ideal Gas Blast Charge
    if (modelName === 'Ideal Gas Charge') {
        parameters['material_type'] = 'Ideal Gas Charge';

        if (!parameters['preset'] || !validPresets.includes(parameters['preset'])) {
            parameters['preset'] = 'TNT (Ideal Gas Equivalent)';
        }

        const currentPreset = parameters['preset'];
        if (updatedKey === 'material_model' || updatedKey === 'preset' || (updatedKey === undefined && currentPreset !== 'Custom')) {
            if (currentPreset !== 'Custom' && MPM_MATERIAL_PRESETS[currentPreset]) {
                const pData = MPM_MATERIAL_PRESETS[currentPreset];
                applyNonSolidPresetPhysicsToParameters(parameters, currentPreset);
                parameters['provenance'] = pData.provenance || 'experimental';
                parameters['reference'] = pData.reference;
                if (pData.test_method) parameters['test_method'] = pData.test_method;
                if (pData.composition) {
                    parameters['composition'] = pData.composition;
                }
                parameters['initial_temperature'] = undefined;
                parameters['base_preset'] = currentPreset;
            }
        }

        if (parameters['ideal_rho_0'] === undefined) parameters['ideal_rho_0'] = 1630.0;
        if (parameters['ideal_e_0'] === undefined) parameters['ideal_e_0'] = 4.29e6;
        if (parameters['ideal_gamma'] === undefined) parameters['ideal_gamma'] = 1.4;
        if (parameters['ideal_R'] === undefined) parameters['ideal_R'] = 287.058;
        if (!parameters['composition']) parameters['composition'] = 'TNT';

        const gammaVal = Number(parameters['ideal_gamma'] ?? 1.4);
        const gasR = Number(parameters['ideal_R'] ?? 287.058);
        const cv = gasR / Math.max(0.01, gammaVal - 1.0);

        if (parameters['initial_temperature'] === undefined) {
            parameters['initial_temperature'] = Number(parameters['ideal_e_0']) / cv;
        }

        if (updatedKey === 'ideal_e_0' || updatedKey === 'detonation_energy') {
            const e0 = Number(parameters[updatedKey]);
            parameters['ideal_e_0'] = e0;
            parameters['detonation_energy'] = e0;
            parameters['initial_temperature'] = e0 / cv;
        } else if (updatedKey === 'initial_temperature') {
            const T = Number(parameters['initial_temperature']);
            parameters['ideal_e_0'] = cv * T;
            parameters['detonation_energy'] = parameters['ideal_e_0'];
        } else if (updatedKey === 'ideal_gamma' || updatedKey === 'ideal_R') {
            parameters['initial_temperature'] = Number(parameters['ideal_e_0']) / cv;
            if (updatedKey === 'ideal_gamma') parameters['gamma'] = gammaVal;
        }

        const igKeys = ['ideal_rho_0', 'ideal_e_0', 'initial_temperature', 'ideal_gamma', 'ideal_R'];
        finalizeMaterialPresetState(parameters, updatedKey, Boolean(updatedKey && igKeys.includes(updatedKey)));
        return;
    }

    // 4. Solid Continuum Mechanics (MPM & FEM)
    delete parameters['material_type'];
    delete parameters['composition'];

    if (!parameters['preset'] || !validPresets.includes(parameters['preset'])) {
        parameters['preset'] = getDefaultPresetForModel(modelName);
    }

    const presetName = parameters['preset'];
    if (updatedKey === 'material_model' || updatedKey === 'preset' || (updatedKey === undefined && presetName !== 'Custom')) {
        if (presetName !== 'Custom' && MPM_MATERIAL_PRESETS[presetName]) {
            const presetData = MPM_MATERIAL_PRESETS[presetName];
            // Deterministic: baseline <- preset, independent of whatever material was selected before.
            // transfer_scheme is NOT a preset property: the node's own value (default 'Default' = inherit) is kept.
            applyPresetPhysicsToParameters(parameters, presetName, NODE_DEFAULT_PARAMETERS['Material']);
            if (parameters['transfer_scheme'] === undefined) parameters['transfer_scheme'] = TRANSFER_SCHEME_INHERIT;
            if (parameters['smooth_plastic_strain'] === undefined) parameters['smooth_plastic_strain'] = 'Default';
            if (parameters['enable_crack_splitting'] === undefined) parameters['enable_crack_splitting'] = 'Default';
            if (parameters['enable_gas_splitting'] === undefined) parameters['enable_gas_splitting'] = 'Default';
            if (parameters['mpm_formulation'] === undefined) parameters['mpm_formulation'] = 'Default';
            parameters['provenance'] = presetData.provenance || 'experimental';
            parameters['reference'] = presetData.reference;
            if (presetData.test_method) parameters['test_method'] = presetData.test_method;
            if (presetData.solid_model) parameters['solid_model'] = presetData.solid_model;
            if (presetData.burn_model) parameters['burn_model'] = presetData.burn_model;
            if (presetData.product_model) parameters['product_model'] = presetData.product_model;
            parameters['initial_temperature'] = presetData.T_room ?? presetData.davis_t0 ?? 293.0;
            parameters['base_preset'] = presetName;
        } else if (updatedKey === 'preset' && presetName === 'Custom') {
            finalizeMaterialPresetState(parameters, updatedKey, false);
        }
    } else {
        const materialKeys = [
            'enable_heterogeneity', 'weibull_modulus', 'weibull_scale', 'weibull_ref_volume', 'weibull_corr_length', 'weibull_seed',
            'enable_anisotropy', 'anisotropy_ratio', 'anisotropy_axis', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z',
            'density', 'youngs_modulus', 'poissons_ratio', 'yield_stress', 'hardening_modulus', 'cs_C', 'cs_P',
            'yeoh_c10', 'yeoh_c20', 'yeoh_c30', 'mr_c10', 'mr_c01', 'k_bulk',
            'soil_friction_angle', 'soil_cohesion', 'k0_earth_pressure',
            'friction_angle', 'cohesion', 'dilation_angle', 'tensile_cutoff',
            'dp_cohesion', 'dp_friction_angle', 'dp_dilatancy_angle', 'dp_tensile_cutoff', 'dp_hardening_modulus',
            'cap_X0', 'cap_W', 'cap_D1', 'cap_D2', 'cap_R',
            'hb_sigma_ci', 'hb_mi', 'hb_gsi', 'hb_D',
            'foam_plateau_stress', 'foam_densification_strain', 'foam_alpha', 'foam_hardening',
            'jh2_sigma_hel', 'jh2_p_hel', 'jh2_t_max', 'jh2_A', 'jh2_N', 'jh2_B', 'jh2_M', 'jh2_C',
            'jh2_D1', 'jh2_D2', 'jh2_K1', 'jh2_K2', 'jh2_K3', 'jh2_beta',
            'sg_Y0', 'sg_Ymax', 'sg_beta', 'sg_n', 'sg_bp', 'sg_bT',
            'cdp_f_t0', 'cdp_f_c0', 'cdp_g_f', 'cdp_l_ch',
            'hill_F', 'hill_G', 'hill_H', 'hill_L', 'hill_M', 'hill_N', 'hill_sigma_y0',
            'failure_strain', 'tensile_failure_stress',
            'enable_strain_erosion', 'erosion_strain', 'enable_stress_erosion', 'erosion_stress',
            'enable_timestep_erosion', 'timestep_erosion_factor',
            'enable_density_erosion', 'erosion_min_density', 'erosion_min_density_ratio', 'erode_to_fv_grid',
            'jc_A', 'jc_B', 'jc_n', 'jc_C', 'jc_m',
            'jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5', 'T_melt', 'T_room', 'initial_temperature', 'Cp',
            'mg_gamma0', 'mg_c0', 'mg_s',
            'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
            'rht_A', 'rht_N', 'rht_B', 'rht_M', 'rht_Q0', 'rht_BQ', 'rht_D1', 'rht_D2',
            'rht_p_crush', 'rht_p_lock', 'rht_alpha0', 'rht_n_comp', 'rht_betac', 'rht_deltat', 'rht_f_el_c',
            'kc_auto_generate', 'kc_a0', 'kc_a1', 'kc_a2', 'kc_a0y', 'kc_a1y', 'kc_a2y', 'kc_a1r', 'kc_a2r', 'kc_b1', 'kc_omega',
            'cscm_alpha', 'cscm_theta', 'cscm_lambda', 'cscm_beta', 'cscm_R', 'cscm_X0', 'cscm_W', 'cscm_D1', 'cscm_D2',
            'davis_c0', 'davis_s1', 'davis_gamma0', 'davis_cv', 'davis_t0', 'davis_rho0',
            'davis_a', 'davis_b', 'davis_k', 'davis_vc', 'davis_pc', 'davis_q_det',
            'crest_b1', 'crest_c1', 'crest_m1', 'crest_b2', 'crest_c2', 'crest_c3', 'crest_m2', 'crest_s0', 'crest_s_threshold', 'crest_awe_K0s', 'crest_awe_A1', 'crest_awe_A2', 'crest_awe_A3', 'crest_awe_B1', 'crest_awe_B2', 'crest_awe_B3', 'crest_awe_fc', 'crest_awe_delta', 'crest_awe_Gamma1', 'crest_awe_Gamma2', 'crest_awe_gamma00', 'crest_awe_m', 'crest_awe_c0', 'crest_awe_c1', 'crest_awe_c2', 'crest_awe_c3', 'crest_awe_c6', 'crest_awe_c8', 'crest_awe_c9', 'crest_awe_c10', 'crest_awe_c11', 'crest_awe_c12', 'crest_awe_c13',
            'det_vel', 'detonation_energy', 'burn_zone_cells', 'tau_burn_min',
            'jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega',
            'afterburn_enabled', 'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
            'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
            'afterburn_ambient_o2_fraction',
            'lt_I', 'lt_a', 'lt_b', 'lt_x', 'lt_G1', 'lt_c', 'lt_d', 'lt_y', 'lt_G2', 'lt_e', 'lt_g', 'lt_z',
            'lt_F_ig_max', 'lt_F_G1_max', 'lt_F_G2_min', 'jwlr_A', 'jwlr_B', 'jwlr_R1', 'jwlr_R2', 'jwlr_omega', 'jwlr_Cv', 'jwlr_T0',
            'directional_crack_band', 'nonlocal_radius',
            'enable_damage_erosion', 'max_damage', 'min_volume_ratio', 'max_volume_ratio', 'enable_cohesive_splitting', 'cohesive_fracture_energy',
            'tait_gamma', 'tait_B', 'tait_rho0', 'tait_c0', 'tait_p_cav', 'tait_p0', 'tait_viscosity', 'tait_gruneisen', 'tait_variant', 'tait_variant_str',
            'solid_model', 'burn_model', 'product_model'
        ];
        if (parameters['initial_temperature'] === undefined) {
            parameters['initial_temperature'] = parameters['T_room'] ?? 288.15;
        }
        if (updatedKey === 'initial_temperature') {
            parameters['T_room'] = parameters['initial_temperature'];
            if (parameters['davis_t0'] !== undefined) parameters['davis_t0'] = parameters['initial_temperature'];
        } else if (updatedKey === 'T_room') {
            parameters['initial_temperature'] = parameters['T_room'];
        }
        finalizeMaterialPresetState(parameters, updatedKey, Boolean(updatedKey && materialKeys.includes(updatedKey)));
    }

    if (modelName === 'JWL Programmed Burn') {
        if (!parameters['solid_model']) parameters['solid_model'] = 'Mie-Grüneisen Shock Reactant';
        if (!parameters['burn_model']) parameters['burn_model'] = 'Programmed Wavefront Burn';
        if (!parameters['product_model']) parameters['product_model'] = 'JWL Product Gas';
    } else if (modelName === 'Lee-Tarver Ignition & Growth') {
        if (!parameters['solid_model']) parameters['solid_model'] = 'Unreacted JWL (Lee-Tarver)';
        if (!parameters['burn_model']) parameters['burn_model'] = 'Lee-Tarver 3-Stage ODE';
        if (!parameters['product_model']) parameters['product_model'] = 'JWL Product Gas';
    } else if (modelName === 'CREST Reactive Burn') {
        if (!parameters['solid_model']) parameters['solid_model'] = 'Davis Solid Reactant';
        if (!parameters['burn_model']) parameters['burn_model'] = 'CREST Shock Entropy Kinetics';
        if (!parameters['product_model']) parameters['product_model'] = 'Davis Detonation Product';
    }

    // Ensure active pillar defaults are populated when switching or customizing
    const isEnergetic = ['JWL Programmed Burn', 'Lee-Tarver Ignition & Growth', 'CREST Reactive Burn', 'Davis Reactive Burn'].includes(modelName);
    if (isEnergetic) {
        const solid = parameters['solid_model'] || (modelName.includes('CREST') || modelName.includes('Davis') ? 'Davis Solid Reactant' : 'Mie-Grüneisen Shock Reactant');
        if (solid.includes('Davis')) {
            if (parameters['davis_c0'] === undefined) parameters['davis_c0'] = 2050.0;
            if (parameters['davis_s1'] === undefined) parameters['davis_s1'] = 2.12;
            if (parameters['davis_gamma0'] === undefined) parameters['davis_gamma0'] = 0.65;
            if (parameters['davis_cv'] === undefined) parameters['davis_cv'] = 1000.0;
            if (parameters['davis_t0'] === undefined) parameters['davis_t0'] = 293.0;
            if (parameters['davis_rho0'] === undefined) parameters['davis_rho0'] = parameters['density'] || 1895.0;
        } else if (solid.includes('JWL')) {
            // Unreacted JWL (Lee-Tarver): jwlr_* populated by the Lee-Tarver burn-model defaults below.
        } else {
            if (parameters['mg_c0'] === undefined) parameters['mg_c0'] = 2500.0;
            if (parameters['mg_s'] === undefined) parameters['mg_s'] = 1.5;
            if (parameters['mg_gamma0'] === undefined) parameters['mg_gamma0'] = 1.0;
        }

        const burn = parameters['burn_model'] || (modelName === 'Lee-Tarver Ignition & Growth' ? 'Lee-Tarver 3-Stage ODE' : (modelName === 'CREST Reactive Burn' ? 'CREST Shock Entropy Kinetics' : 'Programmed Wavefront Burn'));
        if (burn.includes('Lee-Tarver')) {
            if (parameters['det_vel'] === undefined) parameters['det_vel'] = 8800.0;
            if (parameters['detonation_energy'] === undefined) parameters['detonation_energy'] = 5.1686e6;
            if (parameters['lt_I'] === undefined) parameters['lt_I'] = 1.4e17;
            if (parameters['lt_a'] === undefined) parameters['lt_a'] = 0.0;
            if (parameters['lt_b'] === undefined) parameters['lt_b'] = 0.667;
            if (parameters['lt_x'] === undefined) parameters['lt_x'] = 20.0;
            if (parameters['lt_G1'] === undefined) parameters['lt_G1'] = 1.3e-14;
            if (parameters['lt_c'] === undefined) parameters['lt_c'] = 0.667;
            if (parameters['lt_d'] === undefined) parameters['lt_d'] = 0.277;
            if (parameters['lt_y'] === undefined) parameters['lt_y'] = 2.0;
            if (parameters['lt_G2'] === undefined) parameters['lt_G2'] = 4.0e-14;
            if (parameters['lt_e'] === undefined) parameters['lt_e'] = 0.333;
            if (parameters['lt_g'] === undefined) parameters['lt_g'] = 1.0;
            if (parameters['lt_z'] === undefined) parameters['lt_z'] = 2.0;
            if (parameters['lt_F_ig_max'] === undefined) parameters['lt_F_ig_max'] = 0.3;
            if (parameters['lt_F_G1_max'] === undefined) parameters['lt_F_G1_max'] = 0.5;
            if (parameters['lt_F_G2_min'] === undefined) parameters['lt_F_G2_min'] = 0.5;
            if (parameters['jwlr_A'] === undefined) parameters['jwlr_A'] = 7.32e14;
            if (parameters['jwlr_B'] === undefined) parameters['jwlr_B'] = -5.2654e9;
            if (parameters['jwlr_R1'] === undefined) parameters['jwlr_R1'] = 14.1;
            if (parameters['jwlr_R2'] === undefined) parameters['jwlr_R2'] = 1.41;
            if (parameters['jwlr_omega'] === undefined) parameters['jwlr_omega'] = 0.8867;
            if (parameters['jwlr_Cv'] === undefined) parameters['jwlr_Cv'] = 2.7806e6;
            if (parameters['jwlr_T0'] === undefined) parameters['jwlr_T0'] = 298.0;
            if (parameters['mixture_rule'] === undefined) parameters['mixture_rule'] = 'Pressure Equilibrium (Volume Additive)';
        } else if (burn.includes('CREST')) {
            if (parameters['crest_b1'] === undefined) parameters['crest_b1'] = 1.2e7;
            if (parameters['crest_c1'] === undefined) parameters['crest_c1'] = 0.67;
            if (parameters['crest_m1'] === undefined) parameters['crest_m1'] = 2.5;
            if (parameters['crest_b2'] === undefined) parameters['crest_b2'] = 3.5e6;
            if (parameters['crest_c2'] === undefined) parameters['crest_c2'] = 0.50;
            if (parameters['crest_c3'] === undefined) parameters['crest_c3'] = 0.67;
            if (parameters['crest_m2'] === undefined) parameters['crest_m2'] = 1.5;
            if (parameters['crest_s0'] === undefined) parameters['crest_s0'] = 100.0;
            if (parameters['crest_s_threshold'] === undefined) parameters['crest_s_threshold'] = 45.0;
            if (parameters['crest_awe_K0s'] === undefined) parameters['crest_awe_K0s'] = 14.24525e9;
            if (parameters['crest_awe_A1'] === undefined) parameters['crest_awe_A1'] = 2.417494;
            if (parameters['crest_awe_A2'] === undefined) parameters['crest_awe_A2'] = 2.208027;
            if (parameters['crest_awe_A3'] === undefined) parameters['crest_awe_A3'] = 0.0;
            if (parameters['crest_awe_B1'] === undefined) parameters['crest_awe_B1'] = 0.0;
            if (parameters['crest_awe_B2'] === undefined) parameters['crest_awe_B2'] = 0.0;
            if (parameters['crest_awe_B3'] === undefined) parameters['crest_awe_B3'] = 0.0;
            if (parameters['crest_awe_fc'] === undefined) parameters['crest_awe_fc'] = 0.0;
            if (parameters['crest_awe_delta'] === undefined) parameters['crest_awe_delta'] = 0.0;
            if (parameters['crest_awe_Gamma1'] === undefined) parameters['crest_awe_Gamma1'] = 32.33557;
            if (parameters['crest_awe_Gamma2'] === undefined) parameters['crest_awe_Gamma2'] = 3.596933;
            if (parameters['crest_awe_gamma00'] === undefined) parameters['crest_awe_gamma00'] = 0.4;
            if (parameters['crest_awe_m'] === undefined) parameters['crest_awe_m'] = 2.0;
            if (parameters['crest_awe_c0'] === undefined) parameters['crest_awe_c0'] = 0.0;
            if (parameters['crest_awe_c1'] === undefined) parameters['crest_awe_c1'] = 2.0;
            if (parameters['crest_awe_c2'] === undefined) parameters['crest_awe_c2'] = 2.2e8;
            if (parameters['crest_awe_c3'] === undefined) parameters['crest_awe_c3'] = 2.5;
            if (parameters['crest_awe_c6'] === undefined) parameters['crest_awe_c6'] = 0.0;
            if (parameters['crest_awe_c8'] === undefined) parameters['crest_awe_c8'] = 1.6e-4;
            if (parameters['crest_awe_c9'] === undefined) parameters['crest_awe_c9'] = 1.0;
            if (parameters['crest_awe_c10'] === undefined) parameters['crest_awe_c10'] = 4.0e5;
            if (parameters['crest_awe_c11'] === undefined) parameters['crest_awe_c11'] = 1.8;
            if (parameters['crest_awe_c12'] === undefined) parameters['crest_awe_c12'] = 0.0;
            if (parameters['crest_awe_c13'] === undefined) parameters['crest_awe_c13'] = 0.0;
        } else {
            if (parameters['det_vel'] === undefined) parameters['det_vel'] = 6930.0;
            if (parameters['detonation_energy'] === undefined) parameters['detonation_energy'] = 4.29e6;
            if (parameters['burn_zone_cells'] === undefined) parameters['burn_zone_cells'] = 4;
            if (parameters['tau_burn_min'] === undefined) parameters['tau_burn_min'] = 1.0e-7;
        }

        const prod = parameters['product_model'] || (modelName.includes('CREST') || modelName.includes('Davis') ? 'Davis Detonation Product' : 'JWL Product Gas');
        if (prod.includes('Davis')) {
            if (parameters['davis_a'] === undefined) parameters['davis_a'] = 2.85;
            if (parameters['davis_b'] === undefined) parameters['davis_b'] = 1.10;
            if (parameters['davis_k'] === undefined) parameters['davis_k'] = 1.35;
            if (parameters['davis_vc'] === undefined) parameters['davis_vc'] = 0.65;
            if (parameters['davis_pc'] === undefined) parameters['davis_pc'] = 12.5e9;
            if (parameters['davis_q_det'] === undefined) parameters['davis_q_det'] = parameters['detonation_energy'] || 3.90e6;
        } else {
            if (parameters['jwl_A'] === undefined) parameters['jwl_A'] = 373.77e9;
            if (parameters['jwl_B'] === undefined) parameters['jwl_B'] = 3.747e9;
            if (parameters['jwl_R1'] === undefined) parameters['jwl_R1'] = 4.15;
            if (parameters['jwl_R2'] === undefined) parameters['jwl_R2'] = 0.90;
            if (parameters['jwl_omega'] === undefined) parameters['jwl_omega'] = 0.35;
            if (parameters['detonation_energy'] === undefined) parameters['detonation_energy'] = 4.29e6;
            if (parameters['afterburn_enabled'] === undefined) {
                if (presetName && MPM_MATERIAL_PRESETS[presetName]?.afterburn_enabled !== undefined) {
                    parameters['afterburn_enabled'] = MPM_MATERIAL_PRESETS[presetName].afterburn_enabled;
                    parameters['afterburn_energy'] = MPM_MATERIAL_PRESETS[presetName].afterburn_energy ?? 0.0;
                    parameters['afterburn_fuel_fraction'] = MPM_MATERIAL_PRESETS[presetName].afterburn_fuel_fraction ?? 0.0;
                    parameters['afterburn_stoich_ratio'] = MPM_MATERIAL_PRESETS[presetName].afterburn_stoich_ratio ?? 0.0;
                    parameters['afterburn_ignition_temp'] = MPM_MATERIAL_PRESETS[presetName].afterburn_ignition_temp ?? 600.0;
                    parameters['afterburn_tau_chem'] = MPM_MATERIAL_PRESETS[presetName].afterburn_tau_chem ?? 1.0e-5;
                    parameters['afterburn_c_edc'] = MPM_MATERIAL_PRESETS[presetName].afterburn_c_edc ?? 0.15;
                    parameters['afterburn_tau_expansion'] = MPM_MATERIAL_PRESETS[presetName].afterburn_tau_expansion ?? 0.0;
                    parameters['afterburn_ambient_o2_fraction'] = MPM_MATERIAL_PRESETS[presetName].afterburn_ambient_o2_fraction ?? 0.233;
                } else {
                    parameters['afterburn_enabled'] = false;
                    parameters['afterburn_energy'] = 0.0;
                    parameters['afterburn_fuel_fraction'] = 0.0;
                    parameters['afterburn_stoich_ratio'] = 0.0;
                    parameters['afterburn_ignition_temp'] = 600.0;
                    parameters['afterburn_tau_chem'] = 1.0e-5;
                    parameters['afterburn_c_edc'] = 0.15;
                    parameters['afterburn_tau_expansion'] = 0.0;
                    parameters['afterburn_ambient_o2_fraction'] = 0.233;
                }
            }
        }
    }

    if (parameters['transfer_scheme'] === undefined) parameters['transfer_scheme'] = (node.type === 'Material') ? 'Default' : 'BSpline';
    if (node.type === 'Material' && parameters['smooth_plastic_strain'] === undefined) parameters['smooth_plastic_strain'] = 'Default';
    if (node.type === 'Material' && parameters['enable_crack_splitting'] === undefined) parameters['enable_crack_splitting'] = 'Default';
    if (node.type === 'Material' && parameters['enable_gas_splitting'] === undefined) parameters['enable_gas_splitting'] = 'Default';
    if (node.type === 'Material' && parameters['mpm_formulation'] === undefined) parameters['mpm_formulation'] = 'Default';
    if (parameters['enable_heterogeneity'] === undefined) parameters['enable_heterogeneity'] = false;
    if (parameters['weibull_modulus'] === undefined) parameters['weibull_modulus'] = 0.0;
    if (parameters['weibull_scale'] === undefined) parameters['weibull_scale'] = 1.0;
    if (parameters['weibull_ref_volume'] === undefined) parameters['weibull_ref_volume'] = 0.0;
    if (parameters['weibull_corr_length'] === undefined) parameters['weibull_corr_length'] = 0.002;
    if (parameters['weibull_seed'] === undefined) parameters['weibull_seed'] = 42;
    if (parameters['jc_d1'] === undefined) parameters['jc_d1'] = 0.0;
    if (parameters['jc_d2'] === undefined) parameters['jc_d2'] = 0.0;
    if (parameters['jc_d3'] === undefined) parameters['jc_d3'] = 0.0;
    if (parameters['jc_d4'] === undefined) parameters['jc_d4'] = 0.0;
    if (parameters['jc_d5'] === undefined) parameters['jc_d5'] = 0.0;
    if (parameters['enable_density_erosion'] === undefined) parameters['enable_density_erosion'] = false;
    if (parameters['erosion_min_density'] === undefined) parameters['erosion_min_density'] = 0.0;
    if (parameters['erosion_min_density_ratio'] === undefined) parameters['erosion_min_density_ratio'] = 0.05;
    if (parameters['erode_to_fv_grid'] === undefined) parameters['erode_to_fv_grid'] = true;
}

export function syncFEMObjectParameters(
    node: Node,
    parameters: Record<string, any>,
    updatedKey?: string,
    model?: { nodes: Node[], connections: Connection[] } | null
): void {
    const findMatchingNodeForPart = (part: any, listLen: number) => {
        if (!model || !model.nodes) return null;
        return (part.node_id ? model.nodes.find(n => n.id === part.node_id) : null)
            || model.nodes.find(n => n.id === part.id || n.parameters?.name === part.name)
            || (listLen === 1 ? model.nodes.find(n => n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D') : null);
    };

    if (node.type === 'FEMDomain3D' || node.type === 'FEMFSICoupler3D') {
        const setup = parameters['fem_setup'];
        if (setup && typeof setup === 'object' && Array.isArray(setup.parts)) {
            for (const part of setup.parts) {
                const targetNode = findMatchingNodeForPart(part, setup.parts.length);
                if (targetNode && targetNode.type === 'FEMObject3D') {
                    syncFEMPartAndNodeParams(part, targetNode.parameters, updatedKey === 'fem_setup', targetNode.type);
                }
            }
        }
        if (Array.isArray(parameters['fem_parts'])) {
            for (const part of parameters['fem_parts']) {
                const targetNode = findMatchingNodeForPart(part, parameters['fem_parts'].length);
                if (targetNode && targetNode.type === 'FEMObject3D') {
                    syncFEMPartAndNodeParams(part, targetNode.parameters, updatedKey === 'fem_parts', targetNode.type);
                }
            }
        }
        return;
    }

    if (node.type !== 'FEMObject3D') {
        return;
    }

    // If an STLGeometry node is wired to port 'stl', sync STL parameters into FEMObject3D
    if (model && model.connections) {
        const stlConn = model.connections.find(c => c.toNode === node.id && c.toPort === 'stl');
        if (stlConn) {
            const stlNode = model.nodes.find(n => n.id === stlConn.fromNode);
            if (stlNode && stlNode.type === 'STLGeometry' && stlNode.parameters) {
                if (stlNode.parameters['stl_file']) {
                    parameters['stl_file'] = stlNode.parameters['stl_file'];
                    parameters['shape_type'] = 'STL';
                    parameters['mesh_source'] = 'STL File';
                    if (!parameters['element_topology'] || parameters['element_topology'] === 'Hex8') {
                        parameters['element_topology'] = 'Tet4_ANP';
                    }
                }
            }
        }
    }

    if (updatedKey === 'shape_type' || (!parameters['mesh_source'] && parameters['shape_type'])) {
        const shape = parameters['shape_type'];
        if (shape === 'Cylinder') {
            parameters['mesh_source'] = 'Cylinder Generator';
        } else if (shape === 'STL' || shape === 'STL File' || parameters['stl_file']) {
            parameters['mesh_source'] = 'STL File';
            parameters['shape_type'] = 'STL';
        } else if (shape === 'LS-DYNA File' || shape === 'LS-DYNA Keyword File' || parameters['k_file']) {
            parameters['mesh_source'] = 'LS-DYNA Keyword File';
            parameters['shape_type'] = 'LS-DYNA File';
        } else if (shape === 'Plate' || shape === 'Shell') {
            parameters['mesh_source'] = 'Plate Generator';
        } else {
            parameters['mesh_source'] = 'Box Generator';
        }
    } else {
        const src = parameters['mesh_source'];
        if (src === 'Cylinder Generator') {
            parameters['shape_type'] = 'Cylinder';
        } else if (src === 'STL File' || parameters['stl_file'] || parameters['shape_type'] === 'STL') {
            parameters['shape_type'] = 'STL';
            parameters['mesh_source'] = 'STL File';
        } else if (src === 'LS-DYNA Keyword File' || parameters['k_file'] || parameters['shape_type'] === 'LS-DYNA File') {
            parameters['shape_type'] = 'LS-DYNA File';
            parameters['mesh_source'] = 'LS-DYNA Keyword File';
        } else if (src === 'Plate Generator') {
            parameters['shape_type'] = 'Plate';
        } else if (parameters['shape_type'] === 'Cylinder') {
            parameters['mesh_source'] = 'Cylinder Generator';
        } else if (parameters['shape_type'] === 'Plate' || parameters['shape_type'] === 'Shell') {
            parameters['mesh_source'] = 'Plate Generator';
        } else if (parameters['shape_type'] === 'LS-DYNA File' || parameters['k_file']) {
            parameters['mesh_source'] = 'LS-DYNA Keyword File';
            parameters['shape_type'] = 'LS-DYNA File';
        } else {
            parameters['mesh_source'] = 'Box Generator';
            parameters['shape_type'] = 'Box';
        }
    }

    if (parameters['nx'] !== undefined) parameters['nx'] = Math.max(1, parseInt(parameters['nx'], 10) || 1);
    if (parameters['ny'] !== undefined) parameters['ny'] = Math.max(1, parseInt(parameters['ny'], 10) || 1);
    if (parameters['nz'] !== undefined) parameters['nz'] = Math.max(1, parseInt(parameters['nz'], 10) || 1);

    // Bidirectional sync with embedded fem_setup & fem_parts configuration via canonical SSOT helper
    const findMatchingPart = (list: any[]) =>
        list.find((pt: any) => pt.node_id === node.id || pt.id === node.id || pt.name === node.parameters?.name || pt.name === node.id)
        || (list.length === 1 ? list[0] : null);

    if (parameters['fem_setup'] && typeof parameters['fem_setup'] === 'object' && Array.isArray(parameters['fem_setup'].parts)) {
        const matchingPart = findMatchingPart(parameters['fem_setup'].parts);
        if (matchingPart) {
            syncFEMPartAndNodeParams(matchingPart, parameters, updatedKey === 'fem_setup', node.type);
        }
    }

    if (Array.isArray(parameters['fem_parts'])) {
        const matchingPart = findMatchingPart(parameters['fem_parts']);
        if (matchingPart) {
            syncFEMPartAndNodeParams(matchingPart, parameters, updatedKey === 'fem_parts', node.type);
        }
    }

    if (model && model.nodes) {
        for (const otherNode of model.nodes) {
            if (otherNode.id !== node.id && (otherNode.type === 'FEMDomain3D' || otherNode.type === 'FEMFSICoupler3D')) {
                const setup = otherNode.parameters?.['fem_setup'];
                if (setup && typeof setup === 'object' && Array.isArray(setup.parts)) {
                    const matchingPart = findMatchingPart(setup.parts);
                    if (matchingPart) {
                        syncFEMPartAndNodeParams(matchingPart, parameters, false, node.type);
                    }
                }
                if (Array.isArray(otherNode.parameters?.['fem_parts'])) {
                    const matchingPart = findMatchingPart(otherNode.parameters['fem_parts']);
                    if (matchingPart) {
                        syncFEMPartAndNodeParams(matchingPart, parameters, false, node.type);
                    }
                }
            }
        }
    }
}

export function isExplosiveMaterialNode(node: Node | undefined): boolean {
    if (!node || node.type !== 'Material') return false;
    const type = node.parameters?.material_type;
    const model = node.parameters?.material_model;
    if (isIdealGasAirMaterial(model) || type === 'Air') return false;
    if (type === 'JWL Charge' || type === 'Ideal Gas Charge' || isAnyExplosiveMaterial(model)) return true;
    const comp = String(node.parameters?.composition || '').toLowerCase();
    const preset = String(node.parameters?.preset || '').toLowerCase();
    const name = String((node as any).name || node.parameters?.name || node.id || '').toLowerCase();
    const explosiveNames = ['tnt', 'c-4', 'c4', 'comp b', 'composition b', 'petn', 'hmx', 'rdx', 'pbx', 'anfo', 'ammonal', 'tritonal', 'pentolite', 'semtex', 'tetryl', 'emulsion', 'nitromethane', 'nm', 'explosive', 'davis', 'crest', 'charge', 'jwl', 'detonation'];
    return explosiveNames.some(e => comp.includes(e) || preset.includes(e) || name.includes(e));
}

export function isWaterMaterialNode(node: Node | undefined): boolean {
    if (!node || node.type !== 'Material') return false;
    const model = String(node.parameters?.material_model || '');
    const type = String(node.parameters?.material_type || '');
    const preset = String(node.parameters?.preset || '').toLowerCase();
    const name = String((node as any).name || node.parameters?.name || node.id || '').toLowerCase();
    return isWaterMaterialModel(model) || type === 'Fluid' || preset.includes('water') || preset.includes('seawater') || name.includes('water') || name.includes('seawater');
}

export function isSeabedMaterialNode(node: Node | undefined): boolean {
    if (!node || node.type !== 'Material') return false;
    if (isAirMaterialNode(node) || isWaterMaterialNode(node) || isExplosiveMaterialNode(node)) return false;
    const rawModel = String(node.parameters?.material_model || '');
    if (isGeomaterialModel(rawModel)) return true;
    const model = rawModel.toLowerCase();
    const preset = String(node.parameters?.preset || '').toLowerCase();
    const name = String((node as any).name || node.parameters?.name || node.id || '').toLowerCase();
    const geoTerms = ['seabed', 'soil', 'sand', 'clay', 'silt', 'rock', 'basalt', 'granite', 'limestone', 'sandstone', 'shale', 'gravel', 'permafrost', 'sediment', 'geotechnical', 'foundation', 'drucker', 'coulomb', 'hoek', 'cap'];
    return geoTerms.some(t => model.includes(t) || preset.includes(t) || name.includes(t));
}

export function isSolidMaterialNode(node: Node | undefined): boolean {
    if (!node || node.type !== 'Material') return false;
    const type = node.parameters?.material_type;
    const model = node.parameters?.material_model;
    if (type === 'Air' || type === 'JWL Charge' || type === 'Ideal Gas Charge' || type === 'Fluid') return false;
    if (isFluidOrGasModel(model)) return false;
    return true;
}

export function getCompatibleMaterialsForNode(targetNode: Node, candidateNodes: Node[]): Node[] {
    const isCharge = ['Charge1D', 'Charge2D', 'Charge3D'].includes(targetNode.type);
    const isMPM = ['MPMObject2D', 'MPMObject3D', 'SPHObject3D'].includes(targetNode.type);
    const isFEM = ['FEMObject3D'].includes(targetNode.type);
    const currentMatId = targetNode.parameters?.material;

    return candidateNodes.filter(n => {
        if (n.type !== 'Material') return false;
        if (currentMatId && n.id === currentMatId) return true;
        if (isCharge) return isExplosiveMaterialNode(n);
        if (isFEM) return isSolidMaterialNode(n) || isExplosiveMaterialNode(n);
        if (isMPM) return isSolidMaterialNode(n) || isExplosiveMaterialNode(n) || (targetNode.type === 'SPHObject3D' && isWaterMaterialNode(n));
        return true;
    });
}

export const getCompatibleMaterialNodes = getCompatibleMaterialsForNode;

const HARDWARE_TARGET_NODE_TYPES = new Set([
    'CFDSolver3D',
    'FEMDomain3D',
    'MPMDomain3D',
    'SPHDomain3D',
    'HardwareConfig',
    'CFDSolver2D',
    'MPMDomain2D'
]);

/**
 * Resolves the dedicated FEM Voxel Grid (DomainMesh3D / SparseDomainMesh3D) linked to a FEMDomain3D or FEMObject3D.
 * In coupled FSI models (containing CFDSolver3D / MarineHarbourDomain), a DomainMesh3D wired exclusively to the CFD
 * solver is NOT treated as a FEM Voxel Grid.
 */
export function resolveLinkedFEMVoxelMesh(
    state: { nodes: Node[]; connections: Connection[] } | null | undefined,
    targetNode: Node | null | undefined
): Node | null {
    if (!state || !targetNode) return null;
    const isCFDMesh = (meshId: string): boolean =>
        state.connections.some(c => {
            const otherId = c.fromNode === meshId ? c.toNode : (c.toNode === meshId ? c.fromNode : null);
            if (!otherId) return false;
            const other = state.nodes.find(n => n.id === otherId);
            return Boolean(other && (other.type === 'CFDSolver3D' || other.type === 'MarineHarbourDomain'));
        });

    const isExplicitlyLinkedToFEM = (meshId: string): boolean =>
        state.connections.some(c => {
            const otherId = c.fromNode === meshId ? c.toNode : (c.toNode === meshId ? c.fromNode : null);
            if (!otherId) return false;
            const other = state.nodes.find(n => n.id === otherId);
            return Boolean(other && (other.type === 'FEMDomain3D' || other.type === 'FEMObject3D'));
        }) || state.nodes.some(n => (n.type === 'FEMDomain3D' || n.type === 'FEMObject3D') && n.parameters?.voxel_grid === meshId);

    const findDirectMesh = (node: Node): Node | null => {
        const vgId = node.parameters?.voxel_grid;
        if (vgId) {
            const m = state.nodes.find(n => n.id === vgId && isDomainMesh3DNode(n.type));
            if (m) return m;
        }
        const conn = state.connections.find(c =>
            (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'voxel_grid')) ||
            (c.fromNode === node.id && (c.fromPort === 'mesh' || c.fromPort === 'grid' || c.fromPort === 'voxel_grid'))
        );
        if (conn) {
            const otherId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            const m = state.nodes.find(n => n.id === otherId && isDomainMesh3DNode(n.type));
            if (m) return m;
        }
        return null;
    };

    const direct = findDirectMesh(targetNode);
    if (direct && (!isCFDMesh(direct.id) || isExplicitlyLinkedToFEM(direct.id))) {
        return direct;
    }

    if (targetNode.type !== 'FEMDomain3D') {
        const femDom = state.nodes.find(n => n.type === 'FEMDomain3D');
        if (femDom) {
            const domMesh = findDirectMesh(femDom);
            if (domMesh && (!isCFDMesh(domMesh.id) || isExplicitlyLinkedToFEM(domMesh.id))) {
                return domMesh;
            }
        }
    }

    // Pure FEM fallback: single DomainMesh3D not wired to CFD
    const hasCFD = state.nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain');
    const femMeshes = state.nodes.filter(n => isDomainMesh3DNode(n.type) && (!hasCFD || !isCFDMesh(n.id)));
    if (femMeshes.length === 1) {
        return femMeshes[0];
    }
    return null;
}

function updateMeshGridDimensions(meshParams: Record<string, any>, cellSize: number): Record<string, any> {
    if (!(isFinite(cellSize) && cellSize > 0)) return meshParams;
    const next: Record<string, any> = { ...meshParams, cell_size: cellSize };
    if (next.xmin !== undefined && next.xmax !== undefined) {
        const dx = Number(next.xmax) - Number(next.xmin);
        if (dx > 0) next.nx = Math.max(1, Math.round(dx / cellSize));
    }
    if (next.ymin !== undefined && next.ymax !== undefined) {
        const dy = Number(next.ymax) - Number(next.ymin);
        if (dy > 0) next.ny = Math.max(1, Math.round(dy / cellSize));
    }
    if (next.zmin !== undefined && next.zmax !== undefined) {
        const dz = Number(next.zmax) - Number(next.zmin);
        if (dz > 0) next.nz = Math.max(1, Math.round(dz / cellSize));
    }
    return next;
}

export function syncFEMVoxelGridSize(model: Model, updatedNode: Node, parameters: Record<string, any>): string[] {
    if (!model || !updatedNode || !parameters) return [];
    const syncedPeerIds: string[] = [];

    // 1. Editing cell_size on a DomainMesh3D / SparseDomainMesh3D -> keep linked FEMDomain3D.voxel_size & nx/ny/nz in sync
    if (isDomainMesh3DNode(updatedNode.type) && parameters['cell_size'] !== undefined) {
        const newCellSize = Number(parameters['cell_size']);
        if (isFinite(newCellSize) && newCellSize > 0) {
            updatedNode.parameters = updateMeshGridDimensions(updatedNode.parameters, newCellSize);
            const femDomains = model.nodes.filter(n => n.type === 'FEMDomain3D');
            for (const femDom of femDomains) {
                const linkedMesh = resolveLinkedFEMVoxelMesh(model, femDom);
                if (linkedMesh && linkedMesh.id === updatedNode.id && Number(femDom.parameters?.voxel_size ?? 0) !== newCellSize) {
                    femDom.parameters = { ...femDom.parameters, voxel_size: newCellSize };
                    syncedPeerIds.push(femDom.id);
                }
            }
        }
    }

    // 2. Editing voxel_size (> 0) on FEMDomain3D -> keep linked standalone FEM Voxel Grid cell_size & nx/ny/nz in sync
    if (updatedNode.type === 'FEMDomain3D' && parameters['voxel_size'] !== undefined) {
        const newVoxelSize = Number(parameters['voxel_size']);
        if (isFinite(newVoxelSize) && newVoxelSize > 0) {
            const linkedMesh = resolveLinkedFEMVoxelMesh(model, updatedNode);
            if (linkedMesh && Number(linkedMesh.parameters?.cell_size ?? 0) !== newVoxelSize) {
                linkedMesh.parameters = updateMeshGridDimensions(linkedMesh.parameters, newVoxelSize);
                syncedPeerIds.push(linkedMesh.id);
            }
        }
    }

    return syncedPeerIds;
}

export function syncCoupledHardwareParameters(model: Model, updatedNode: Node, updatedKey?: string): boolean {
    if (!HARDWARE_TARGET_NODE_TYPES.has(updatedNode.type)) {
        return false;
    }
    if (updatedKey !== 'device' && updatedKey !== 'precision' && updatedKey !== undefined) {
        return false;
    }

    const deviceVal = updatedNode.parameters['device'];
    const precVal = updatedNode.parameters['precision'];
    let changed = false;

    const mapDeviceForNode = (rawDev: any, targetType: string): string => {
        const d = String(rawDev).toLowerCase();
        const isGpu = d === 'gpu' || d === 'cuda';
        if (targetType === 'MPMDomain3D' || targetType === 'SPHDomain3D') {
            return isGpu ? 'gpu' : 'cpu';
        }
        return isGpu ? 'cuda' : 'cpu';
    };

    const mapPrecisionForNode = (rawPrec: any, targetType: string): string => {
        const p = String(rawPrec).toUpperCase();
        const isDouble = p === 'FP64' || p === 'DOUBLE';
        if (targetType === 'SPHDomain3D') {
            return isDouble ? 'FP64' : 'FP32';
        }
        return isDouble ? 'double' : 'single';
    };

    for (const node of model.nodes) {
        if (node.id === updatedNode.id) continue;
        if (HARDWARE_TARGET_NODE_TYPES.has(node.type)) {
            if (deviceVal !== undefined && node.parameters['device'] !== undefined) {
                const mappedDev = mapDeviceForNode(deviceVal, node.type);
                if (node.parameters['device'] !== mappedDev) {
                    node.parameters['device'] = mappedDev;
                    changed = true;
                }
            }
            if (precVal !== undefined && node.parameters['precision'] !== undefined) {
                const mappedPrec = mapPrecisionForNode(precVal, node.type);
                if (node.parameters['precision'] !== mappedPrec) {
                    node.parameters['precision'] = mappedPrec;
                    changed = true;
                }
            }
        }
    }
    return changed;
}


export const NON_PHYSICAL_NODE_TYPES = new Set<string>([
    'TelemetryText',
    'TelemetryGraph',
    'TelemetryContour',
    'Telemetry3DViewport',
    'VirtualGauges',
    'VirtualGauges3D',
    'VirtualGauge'
]);

export const DYNAMIC_RUNTIME_KEYS = new Set<string>([
    'endtime',
    'cfl'
]);

export const DISPLAY_ONLY_KEYS = new Set([
    // Meta / Identification / UI state
    'name', 'label', 'description', 'title', 'active', 'enabled', 'visible', 'visibility',
    'show', 'disabled', 'selected', 'collapsed', 'displayMode', 'highlighted',
    'is_selected', 'is_active', 'is_visible', 'hidden', 'representation_mode',

    // Colormaps & Fields
    'colormap', 'quantity_colormaps', 'quantity_ranges', 'quantity_log_scales', 'quantity_auto_scales', 'lock_quantity_ranges', 'locked_quantities', 'focusedQuantity', 'quantity',
    'active_quantity', 'colorbar_source', 'show_color_bar', 'showColorbar', 'colorbar_layer_visible',
    'color_bar_position', 'color', 'colormap_preset',

    // Ranges & Scaling
    'min_val', 'max_val', 'minVal', 'maxVal', 'min_y', 'max_y',
    'auto_scale', 'autoScale', 'auto_range', 'log_scale', 'logScale', 'interpolate',

    // Slices
    'slices', 'focusedSliceIndex', 'selectedSliceIndex', 'selected_slice',
    'selected_slice_index', 'active_slice_index', 'slice_plane', 'slice_offset', 'slice_axis',
    'sliceContourLevels', 'sliceSmoothContours',

    // Grid & Meshes
    'show_grid', 'show_grid_box', 'grid_meshlines', 'grid_opacity', 'cell_edges',
    'show_grid_user_enabled', 'show_grid_box_user_enabled', 'show_gridlines', 'showMeshLines',
    'show_mesh', 'gridlines', 'gridBox', 'grid_box',

    // Shading & Lighting
    'lightingEnabled', 'aoEnabled', 'ambientLevel', 'specularIntensity', 'aoRadius', 'aoIntensity', 'aoBias', 'aoSphereImpostor',
    'shading_mode', 'wireframe_mode', 'lighting_mode',

    // Obstacles Display
    'show_obstacles', 'obstacles_colormap', 'obstacles_gridlines', 'obstacles_solid',
    'obstacles_lighting', 'obstacles_opacity', 'obstacles_quantity', 'obstacles_auto_scale',
    'obstacles_log_scale', 'obstacles_show_colorbar', 'obstacles_interpolate',
    'obstacles_min_val', 'obstacles_max_val', 'obstacles_contour_levels', 'obstacles_smooth_contours',

    // STL / CAD Display
    'show_stl', 'stl_colormap', 'stl_wireframe', 'stl_solids', 'stl_opacity',
    'stl_show_results', 'stl_quantity', 'stl_sampling_mode', 'stl_auto_scale',
    'stl_log_scale', 'stl_show_colorbar', 'stl_min_val', 'stl_max_val',
    'stl_contour_levels', 'stl_smooth_contours',

    // MPM Display
    'showMPMParticles', 'mpmParticleRenderMode', 'mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleQuantity', 'mpmParticleColormap',
    'mpmParticleAutoScale', 'mpmParticleLogScale', 'mpmParticleShowColorbar',
    'mpmParticleOpacity', 'mpmParticleMinVal', 'mpmParticleMaxVal', 'mpmParticleWireframe',
    'mpmContourLevels', 'mpmSmoothContours',

    // Marine Harbour Domain Visibility Toggles (display-only — NEVER physical)
    'show_water_sleeve', 'show_soil_mpm',

    // FEM Display
    'showFEMMesh', 'femSolid', 'femWireframe', 'femResults', 'femQuantity',
    'femColormap', 'femOpacity', 'femLighting', 'femAutoScale', 'femLogScale',
    'femShowColorbar', 'femMinVal', 'femMaxVal', 'femContourLevels', 'femSmoothContours', 'femInterpolate',

    // Beams & Rebar Display
    'showBeams', 'showRebar', 'beamSolid', 'beamWireframe', 'rebarSolid', 'rebarWireframe',
    'beamOpacity', 'rebarOpacity', 'beamRadius', 'rebarRadius', 'beamQuantity', 'beamColormap',
    'beamAutoScale', 'beamLogScale', 'beamMinVal', 'beamMaxVal', 'beamContourLevels', 'beamSmoothContours',

    // Charge Display
    'show_charge', 'charge_solid', 'charge_wireframe', 'charge_lighting', 'charge_opacity', 'chargeColor', 'charge_color',

    // Detonator Display
    'show_detonators', 'show_detonator', 'detonator_solid', 'detonators_solid', 'detonator_wireframe', 'detonators_wireframe',
    'detonator_lighting', 'detonators_lighting', 'detonator_size', 'detonators_size', 'detonator_opacity', 'detonators_opacity',
    'detonatorSolid', 'detonatorWireframe', 'detonatorLighting', 'detonatorSize', 'detonatorOpacity',

    // Virtual Gauges & Probes
    'show_gauges', 'gauge_size', 'gauge_opacity', 'gauge_quantity', 'gauge_solid',
    'gauges', 'selected_probe_id', 'active_probe_id',

    // Camera & Navigation
    'camera_pos', 'camera_target', 'camera_mode', 'persp_fov', 'ortho_scale',
    'camera_fov', 'camera_pitch', 'camera_yaw', 'camera_distance',
    'target_x', 'target_y', 'target_z',

    // Telemetry & Refresh
    'refresh_rate', 'viewport_refresh_rate', 'fps', 'fps_limit', 'plot_stride', 'downsample_stride', 'x_axis_mode',
    'telemetry_channel', 'telemetry_source', 'active_tab', 'view_mode', 'view_type', 'viewType',
    'output_frequency', 'binary_mode', 'compress', 'ascii_delimiter', 'ascii_precision',
    'custom_filename', 'output_dir', 'vtk_dir',

    // ROI & Particle Filters
    'roi', 'roi_box', 'roi_enabled', 'roi_x_min', 'roi_x_max', 'roi_y_min', 'roi_y_max',
    'roi_z_min', 'roi_z_max', 'roi_stride', 'particle_filter', 'particle_stride', 'particle_max_count',

    // Visual Styling & Opacity
    'opacity'
]);

export interface ExternalResourceRef {
    nodeId: string;
    key: string;
    originalValue: string;
    resolvedSourcePath: string;
    filename: string;
    localRef: string;
}

export interface ResourceCopyTask {
    sourcePath: string;
    targetPath: string;
}

export interface PreparedModelSave {
    modelJson: string;
    clonedModel: Model;
    resources: ResourceCopyTask[];
    localParamUpdates: { nodeId: string; key: string; localRef: string }[];
}

/**
 * Resolves a potentially relative resource path (e.g. ./cube.stl or cube.stl)
 * against the model's directory on disk or the project root.
 */
export function resolveResourcePath(rawPath: string, modelFilename?: string | null): string {
    if (!rawPath || typeof rawPath !== 'string') return '';
    const trimmed = rawPath.trim();
    if (trimmed === '' || trimmed === 'None specified') return '';

    // If already absolute or windows drive
    if (trimmed.startsWith('/') || /^[a-zA-Z]:[/\\]/.test(trimmed)) {
        return trimmed.length > 1 ? trimmed.replace(/\/+$/, '') : trimmed;
    }

    let effectiveModelFilename = modelFilename;
    if (!effectiveModelFilename && activeStateManagerInstance) {
        effectiveModelFilename = activeStateManagerInstance.getActiveModel()?.filename || null;
    }

    let baseDir = '/home/chris/antigrav/blastdemon';
    if (effectiveModelFilename && typeof effectiveModelFilename === 'string') {
        const normModel = effectiveModelFilename.replace(/\\/g, '/');
        const lastSlash = normModel.lastIndexOf('/');
        if (lastSlash > 0) {
            baseDir = normModel.substring(0, lastSlash);
        } else if (lastSlash === 0) {
            baseDir = '/';
        }
    }

    const normRel = trimmed.replace(/\\/g, '/');
    if (normRel === '.' || normRel === './') {
        return baseDir;
    }

    const baseParts = baseDir.split('/').filter(Boolean);
    const relParts = normRel.split('/').filter(Boolean);
    for (const seg of relParts) {
        if (seg === '.') continue;
        if (seg === '..') {
            if (baseParts.length > 0) baseParts.pop();
        } else {
            baseParts.push(seg);
        }
    }
    return '/' + baseParts.join('/');
}

/**
 * Extracts all external resource file references (STL files, LS-DYNA decks)
 * from a model's nodes.
 */
export function extractModelResources(model: Model, currentModelPath?: string | null): ExternalResourceRef[] {
    const resources: ExternalResourceRef[] = [];
    if (!model || !model.nodes || !Array.isArray(model.nodes)) return resources;

    const resourceKeys = ['stl_file', 'k_file', 'external_file_path', 'file_path'];

    for (const node of model.nodes) {
        if (!node || !node.parameters) continue;

        for (const key of resourceKeys) {
            const val = node.parameters[key];
            if (val !== undefined && val !== null) {
                const strVal = String(val).trim();
                if (strVal !== '' && strVal !== 'None specified') {
                    const resolved = resolveResourcePath(strVal, currentModelPath || model.filename);
                    
                    // Extract clean basename
                    const lastSlash = strVal.lastIndexOf('/');
                    let filename = lastSlash !== -1 ? strVal.substring(lastSlash + 1) : strVal;
                    if (filename.startsWith('./')) filename = filename.substring(2);
                    if (!filename) continue;

                    resources.push({
                        nodeId: node.id,
                        key,
                        originalValue: strVal,
                        resolvedSourcePath: resolved,
                        filename,
                        localRef: `./${filename}`
                    });
                }
            }
        }
    }

    return resources;
}

/**
 * Prepares a model for saving to targetFilePath:
 * 1. Clones the model graph.
 * 2. Updates node parameters with local relative references (e.g. ./bracket.stl).
 * 3. Builds a deduplicated list of resource copy operations for the Broker.
 * 4. Serializes the updated model to JSON.
 */
function rebaseOutputDirForSave(
    currentVal: unknown,
    oldDir: string,
    targetDir: string,
    defaultSubdir: 'vtk_output' | 'gauge_output'
): string | null {
    if (!targetDir || targetDir === '.') return null;
    const strip = (p: string) => (p.length > 1 ? p.replace(/\/+$/, '') : p);
    const cur = strip(String(currentVal ?? '').trim().replace(/\\/g, '/'));
    if (!cur || cur === `./${defaultSubdir}`) {
        return targetDir;
    }
    if (oldDir && oldDir !== targetDir) {
        if (cur === oldDir || (!cur.startsWith(`${targetDir}/`) && cur !== targetDir)) {
            return cur.endsWith(`/${defaultSubdir}`) ? `${targetDir}/${defaultSubdir}` : targetDir;
        }
    }
    return null;
}

export function prepareModelSavePayload(model: Model, targetFilePath: string): PreparedModelSave {
    const lastSlash = targetFilePath.lastIndexOf('/');
    const targetDir = lastSlash !== -1 ? targetFilePath.substring(0, lastSlash) : '.';
    const oldFilename = (model.filename || '').replace(/\\/g, '/');
    const oldSlash = oldFilename.lastIndexOf('/');
    const oldDir = oldSlash > 0 ? oldFilename.substring(0, oldSlash) : (oldSlash === 0 ? '/' : '');

    const resources = extractModelResources(model, model.filename);
    const clonedNodes: Node[] = JSON.parse(JSON.stringify(model.nodes || []));
    const clonedConnections: Connection[] = JSON.parse(JSON.stringify(model.connections || []));

    for (const node of clonedNodes) {
        node.parameters = node.parameters || {};
        if (node.type === 'VTKOutput') {
            const rebased = rebaseOutputDirForSave(node.parameters.vtk_dir, oldDir, targetDir, 'vtk_output');
            if (rebased) node.parameters.vtk_dir = rebased;
        } else if (node.type === 'VirtualGauges' || (node.type as string) === 'VirtualGauges3D') {
            const rebased = rebaseOutputDirForSave(node.parameters.output_dir, oldDir, targetDir, 'gauge_output');
            if (rebased) node.parameters.output_dir = rebased;
        }
    }

    const copyTasks: ResourceCopyTask[] = [];
    const seenTargets = new Set<string>();
    const localParamUpdates: { nodeId: string; key: string; localRef: string }[] = [];

    for (const res of resources) {
        const targetPath = `${targetDir}/${res.filename}`;

        // Queue copy task if source is valid and different from target
        if (res.resolvedSourcePath && res.resolvedSourcePath !== targetPath) {
            if (!seenTargets.has(targetPath)) {
                seenTargets.add(targetPath);
                copyTasks.push({
                    sourcePath: res.resolvedSourcePath,
                    targetPath
                });
            }
        }

        // Update cloned node parameter
        const targetNode = clonedNodes.find(n => n.id === res.nodeId);
        if (targetNode) {
            targetNode.parameters = targetNode.parameters || {};
            targetNode.parameters[res.key] = res.localRef;
        }

        localParamUpdates.push({
            nodeId: res.nodeId,
            key: res.key,
            localRef: res.localRef
        });
    }

    const clonedModel: Model = {
        id: model.id,
        name: model.name,
        filename: targetFilePath,
        refresh_rate: model.refresh_rate ?? 0.5,
        fps: model.fps ?? StateManager.rateToFps(model.refresh_rate ?? 0.5),
        nodes: clonedNodes,
        connections: clonedConnections,
        views: model.views ? JSON.parse(JSON.stringify(model.views)) : undefined,
        activeViewId: model.activeViewId || undefined
    };

    const modelJson = JSON.stringify({
        name: clonedModel.name,
        refresh_rate: clonedModel.refresh_rate,
        fps: clonedModel.fps,
        nodes: clonedModel.nodes,
        connections: clonedModel.connections,
        views: clonedModel.views,
        activeViewId: clonedModel.activeViewId
    }, null, 2);

    return {
        modelJson,
        clonedModel,
        resources: copyTasks,
        localParamUpdates
    };
}

export const DOMAIN_MESH_2D_DEFAULTS: Record<string, any> = {
    cell_size: 0.005,
    min_r: 0.0,
    max_r: 1.0,
    min_z: 0.0,
    max_z: 1.0,
    bc_r_min: 'Reflecting',
    bc_r_max: 'Terminate',
    bc_z_min: 'Reflecting',
    bc_z_max: 'Terminate',
    coordinate_system: 'Axisymmetric'
};

export const DOMAIN_MESH_3D_DEFAULTS: Record<string, any> = {
    xmin: 0.0, xmax: 1.0,
    ymin: 0.0, ymax: 1.0,
    zmin: 0.0, zmax: 1.0,
    cell_size: 0.01,
    bc_x_min: 'Reflecting', bc_x_max: 'Transmitting',
    bc_y_min: 'Reflecting', bc_y_max: 'Transmitting',
    bc_z_min: 'Reflecting', bc_z_max: 'Transmitting',
    slices: []
};

export const NODE_DEFAULT_PARAMETERS: Record<string, Record<string, any>> = {
    'DomainMesh': {
        domain_radius: 1.0,
        cell_size: 0.001,
        left_bc: 'Reflecting',
        right_bc: 'Transmitting'
    },
    'Material': {
        material_model: 'Hypoelastic',
        preset: 'Structural Steel (A36)',
        transfer_scheme: 'Default',
        smooth_plastic_strain: 'Default',
        enable_crack_splitting: 'Default',
        enable_gas_splitting: 'Default',
        mpm_formulation: 'Default',
        solid_model: 'Mie-Grüneisen Shock Reactant',
        burn_model: 'Programmed Wavefront Burn',
        product_model: 'JWL Product Gas',
        density: 7850.0,
        youngs_modulus: 200.0e9,
        poissons_ratio: 0.26,
        yield_stress: 250.0e6,
        hardening_modulus: 1.0e9,
        cs_C: 0.0,
        cs_P: 5.0,
        yeoh_c10: 0.5e6,
        yeoh_c20: 0.0,
        yeoh_c30: 0.0,
        mr_c10: 0.3e6,
        mr_c01: 0.1e6,
        k_bulk: 1.0e9,
        cdp_f_t0: 3.2e6,
        cdp_f_c0: 35.0e6,
        cdp_g_f: 150.0,
        cdp_l_ch: 0.05,
        hill_F: 0.5,
        hill_G: 0.5,
        hill_H: 0.5,
        hill_L: 1.5,
        hill_M: 1.5,
        hill_N: 1.5,
        hill_sigma_y0: 250.0e6,
        foam_plateau_stress: 1.9e6,
        foam_densification_strain: 0.65,
        foam_alpha: 2.121,
        foam_hardening: 0.8e6,
        jh2_sigma_hel: 9.08e9,
        jh2_p_hel: 5.65e9,
        jh2_t_max: 0.37e9,
        jh2_A: 0.96,
        jh2_N: 0.65,
        jh2_B: 0.35,
        jh2_M: 1.00,
        jh2_C: 0.009,
        jh2_D1: 0.48,
        jh2_D2: 0.48,
        jh2_K1: 220.0e9,
        jh2_K2: 361.0e9,
        jh2_K3: 0.0,
        jh2_beta: 1.0,
        dp_cohesion: 1.0e4,
        dp_friction_angle: 30.0,
        dp_dilatancy_angle: 0.0,
        dp_tensile_cutoff: 0.0,
        dp_hardening_modulus: 0.0,
        k0_earth_pressure: 0.5,
        cap_X0: 1.0e5,
        cap_W: 0.20,
        cap_D1: 5.0e-7,
        cap_D2: 1.0e-13,
        cap_R: 2.5,
        hb_sigma_ci: 200.0e6,
        hb_mi: 32.0,
        hb_gsi: 90.0,
        hb_D: 0.0,
        sg_Y0: 0.12e9,
        sg_Ymax: 0.64e9,
        sg_beta: 36.0,
        sg_n: 0.45,
        sg_bp: 2.8e-11,
        sg_bT: 3.8e-4,
        failure_strain: 0.20,
        tensile_failure_stress: 400.0e6,
        enable_strain_erosion: false,
        erosion_strain: 0.20,
        enable_stress_erosion: false,
        erosion_stress: 400.0e6,
        enable_damage_erosion: false,
        max_damage: 1.0,
        enable_timestep_erosion: false,
        timestep_erosion_factor: 0.10,
        min_volume_ratio: 0.02,
        max_volume_ratio: 5.0,
        enable_cohesive_splitting: false,
        cohesive_fracture_energy: 18000.0,
        enable_density_erosion: false,
        erosion_min_density: 0.0,
        erosion_min_density_ratio: 0.05,
        erode_to_fv_grid: true,
        enable_heterogeneity: false,
        material_heterogeneity: 0.0,
        weibull_modulus: 0.0,
        weibull_scale: 1.0,
        weibull_ref_volume: 0.0,
        weibull_corr_length: 0.002,
        weibull_seed: 42,
        enable_anisotropy: false,
        anisotropy_ratio: 1.0,
        anisotropy_axis: 'X',
        anisotropy_dir_x: 1.0,
        anisotropy_dir_y: 0.0,
        anisotropy_dir_z: 0.0,
        jc_A: 792.0e6,
        jc_B: 510.0e6,
        jc_n: 0.26,
        jc_C: 0.014,
        jc_m: 1.03,
        jc_eps0_dot: 1.0,
        enable_failed_cohesion: false,
        failed_bulking_limit: 1.5,
        jc_d1: 0.0,
        jc_d2: 0.0,
        jc_d3: 0.0,
        jc_d4: 0.0,
        jc_d5: 0.0,
        T_melt: 1793.0,
        T_room: 293.0,
        initial_temperature: 293.0,
        Cp: 477.0,
        mg_gamma0: 1.81,
        mg_c0: 4570.0,
        mg_s: 1.49,
        // Davis Solid Reactant
        davis_c0: 2050.0,
        davis_s1: 2.12,
        davis_gamma0: 0.65,
        davis_cv: 1000.0,
        davis_t0: 293.0,
        davis_rho0: 1895.0,
        // Davis Product Gas
        davis_a: 2.85,
        davis_b: 1.10,
        davis_k: 1.35,
        davis_vc: 0.65,
        davis_pc: 12.5e9,
        davis_q_det: 3.90e6,
        // CREST Kinetics
        crest_b1: 1.2e7,
        crest_c1: 0.67,
        crest_m1: 2.5,
        crest_b2: 3.5e6,
        crest_c2: 0.50,
        crest_c3: 0.67,
        crest_m2: 1.5,
        crest_s0: 15.0,
        crest_s_threshold: 2.0,
        crest_awe_K0s: 14.24525e9,
        crest_awe_A1: 2.417494,
        crest_awe_A2: 2.208027,
        crest_awe_A3: 0.0,
        crest_awe_B1: 0.0,
        crest_awe_B2: 0.0,
        crest_awe_B3: 0.0,
        crest_awe_fc: 0.0,
        crest_awe_delta: 0.0,
        crest_awe_Gamma1: 32.33557,
        crest_awe_Gamma2: 3.596933,
        crest_awe_gamma00: 0.4,
        crest_awe_m: 2.0,
        crest_awe_c0: 0.0,
        crest_awe_c1: 2.0,
        crest_awe_c2: 2.2e8,
        crest_awe_c3: 2.5,
        crest_awe_c6: 0.0,
        crest_awe_c8: 1.6e-4,
        crest_awe_c9: 1.0,
        crest_awe_c10: 4.0e5,
        crest_awe_c11: 1.8,
        crest_awe_c12: 0.0,
        crest_awe_c13: 0.0,
        // Concrete Base
        fc: 35.0e6,
        ft: 3.2e6,
        G_f: 150.0,
        moisture_content: 0.0,
        dif_cap_compression: 2.5,
        dif_cap_tension: 8.0,
        // RHT
        rht_A: 1.60,
        rht_N: 0.61,
        rht_B: 0.70,
        rht_M: 0.80,
        rht_Q0: 0.680,
        rht_BQ: 0.0105,
        rht_D1: 0.04,
        rht_D2: 1.0,
        rht_p_crush: 17.0e6,
        rht_p_lock: 600.0e6,
        rht_alpha0: 1.22,
        rht_n_comp: 3.0,
        rht_betac: 0.032,
        rht_deltat: 0.036,
        rht_f_el_c: 0.53,
        // K&C
        kc_auto_generate: true,
        kc_a0: 11.6e6,
        kc_a1: 0.45,
        kc_a2: 4.28e-9,
        kc_a0y: 5.2e6,
        kc_a1y: 0.45,
        kc_a2y: 4.28e-9,
        kc_a1r: 0.75,
        kc_a2r: 5.71e-9,
        kc_b1: 1.60,
        kc_omega: 0.50,
        // CSCM
        cscm_alpha: 14.0e6,
        cscm_theta: 0.15,
        cscm_lambda: 10.5e6,
        cscm_beta: 2.85e-9,
        cscm_R: 5.0,
        cscm_X0: 87.5e6,
        cscm_W: 0.05,
        cscm_D1: 2.5e-9,
        cscm_D2: 3.0e-17,
        directional_crack_band: false,
        nonlocal_radius: 0.0,
        // Tait Water & Shock Fluid EOS
        tait_gamma: 7.15,
        tait_B: 3.039e8,
        tait_rho0: 1000.0,
        tait_c0: 1482.0,
        tait_p_cav: 0.0,
        tait_p0: 101325.0,
        tait_viscosity: 1.002e-3,
        tait_gruneisen: 0.28,
        tait_variant: 0,
        tait_variant_str: 'Isentropic',
        // Ideal Gas CFD
        atm_pressure: 101325.0,
        atm_temperature: 288.15,
        gamma: 1.4,
        ideal_R: 287.058,
        ambient_p: 101325.0,
        ambient_rho: 1.225,
        ambient_o2_fraction: 0.233,
        // JWL CFD
        composition: 'TNT',
        rho: 1630,
        detonation_energy: 4290000,
        det_vel: 6930,
        jwl_A: 373.77e9,
        jwl_B: 3.747e9,
        jwl_R1: 4.15,
        jwl_R2: 0.90,
        jwl_omega: 0.35,
        burn_zone_cells: 4,
        tau_burn_min: 1.0e-7,
        // Lee-Tarver I&G
        lt_I: 1.4e17,
        lt_a: 0.0,
        lt_b: 0.667,
        lt_x: 20.0,
        lt_G1: 1.3e-14,
        lt_c: 0.667,
        lt_d: 0.277,
        lt_y: 2.0,
        lt_G2: 4.0e-14,
        lt_e: 0.333,
        lt_g: 1.0,
        lt_z: 2.0,
        lt_F_ig_max: 0.3,
        lt_F_G1_max: 0.5,
        lt_F_G2_min: 0.5,
        jwlr_A: 7.32e14,
        jwlr_B: -5.2654e9,
        jwlr_R1: 14.1,
        jwlr_R2: 1.41,
        jwlr_omega: 0.8867,
        jwlr_Cv: 2.7806e6,
        jwlr_T0: 298.0,
        ideal_gamma: 1.4,
        ideal_rho_0: 1630,
        ideal_e_0: 4290000,
        // Afterburn & Aerobic Combustion
        afterburn_enabled: false,
        afterburn_energy: 0.0,
        afterburn_fuel_fraction: 0.0,
        afterburn_stoich_ratio: 0.0,
        afterburn_ignition_temp: 600.0,
        afterburn_tau_chem: 1.0e-5,
        afterburn_c_edc: 0.15,
        afterburn_tau_expansion: 0.0,
        afterburn_ambient_o2_fraction: 0.233
    },
    'Charge1D': {
        material: '',
        target_domain: '',
        charge_mass: 0.853479,
        charge_radius: 0.05
    },
    'Charge2D': {
        material: '',
        target_domain: '',
        charge_shape: 'Sphere',
        charge_mass: 0.853479,
        charge_radius: 0.05,
        charge_height: 0.1,
        charge_aspect_ratio: 1.0,
        charge_r: 0.0,
        charge_z: 0.1
    },
    'VirtualGauges': {
        gauges: [],
        source_mode: 'manual',
        external_file_path: '',
        external_file_format: 'Auto',
        external_probe_count: 0,
        external_bounds_min_x: 0,
        external_bounds_max_x: 0,
        external_bounds_min_y: 0,
        external_bounds_max_y: 0,
        external_bounds_min_z: 0,
        external_bounds_max_z: 0,
        pinned_probe_ids: [],
        sampling_stride_steps: 1,
        telemetry_channel: 0,
        enable_gauges: 'Enabled',
        export_ascii: false,
        export_binary: false,
        export_hdf5: false,
        ascii_delimiter: 'Comma',
        ascii_precision: 6,
        include_header: true,
        output_dir: '',
        custom_filename: 'gauges',
        qty_pressure: true,
        qty_density: true,
        qty_velocity: true,
        qty_energy: true,
        qty_reacted: true,
        qty_unreacted: true,
        qty_air: true,
        qty_overpressure: true,
        qty_impulse: true
    },
    'CFDSolver': {
        domain_mesh: '',
        ambient_air_material: '',
        explosive_charge: '',
        init_mode: 'Multi-Material JWL',
        cfl: 0.4,
        endtime: 0.0005,
        flux_scheme: 'AUSM+',
        space_time_scheme: 'ADER-2 (2nd-Order Space/Time)',
        spatial_order: 2,
        temporal_order: 2,
        precision: 'double'
    },
    'TelemetryGraph': {
        telemetry_channel: 0,
        x_axis_mode: 'radius',
        plot_stride: 1,
        min_y: 0,
        max_y: 1,
        show_grid: true,
        colormap: 'rainbow'
    },
    'DomainMesh2D': { ...DOMAIN_MESH_2D_DEFAULTS },
    'SparseDomainMesh2D': { ...DOMAIN_MESH_2D_DEFAULTS },
    'Obstacle': {
        r1: 0.2,
        r2: 0.4,
        z1: 0.2,
        z2: 0.4,
        is_destructible: false,
        yield_stress: 10000000.0,
        rho: 2500.0
    },
    'DetonatorLocation': {
        detonator_r: 0.0,
        detonator_z: 0.1,
        detonator_radius: 0.001,
        time_delay: 0.0,
        track_mpm_velocity: false
    },
    'DetonatorLocation3D': {
        detonator_x: 0.5,
        detonator_y: 0.5,
        detonator_z: 0.5,
        detonator_radius: 0.01,
        time_delay: 0.0,
        track_mpm_velocity: false,
        visible: true,
        hidden: false
    },
    'STLGeometry': {
        stl_file: '',
        geometry_hash: '',
        voxelization_method: 'watertight_floodfill',
        origin_mode: 'CAD Origin',
        scale_x: 1.0,
        scale_y: 1.0,
        scale_z: 1.0,
        pos_x: 0.0,
        pos_y: 0.0,
        pos_z: 0.0,
        rot_x: 0.0,
        rot_y: 0.0,
        rot_z: 0.0,
        visible: true,
        hidden: false
    },
    'PrimitiveGeometry3D': {
        primitives: [],
        voxelization_method: 'watertight_floodfill'
    },
    'RemapNode': {
        source_model_id: '',
        target_solver: '',
        explosive_r: 0.0,
        explosive_z: 0.5,
        remap_radius: 0.0
    },
    'Remap1DTo2DNode': {
        source_model_id: '',
        target_solver: '',
        explosive_r: 0.0,
        explosive_z: 0.5,
        remap_radius: 0.0
    },
    'Remap1DTo3DNode': {
        source_model_id: '',
        target_solver: '',
        explosive_x: 0.5,
        explosive_y: 0.5,
        explosive_z: 0.5,
        remap_radius: 0.0
    },
    'Remap2DTo3DNode': {
        source_model_id: '',
        target_solver: '',
        explosive_x: 0.5,
        explosive_y: 0.5,
        explosive_z: 0.5,
        remap_radius: 0.0
    },
    'Remap3DTo3DNode': {
        source_model_id: '',
        target_solver: '',
        explosive_x: 0.5,
        explosive_y: 0.5,
        explosive_z: 0.5,
        remap_radius: 0.0
    },
    'HardwareConfig': {
        device: 'cpu',
        precision: 'single'
    },
    'CFDSolver2D': {
        ambient_air_material: '',
        explosive_charge: '',
        init_mode: 'Multi-Material JWL',
        cfl: 0.4,
        endtime: 0.005,
        flux_scheme: 'AUSM+',
        space_time_scheme: 'ADER-2 (2nd-Order Space/Time)',
        spatial_order: 2,
        temporal_order: 2,
        mesh_type: 'regular',
        amr_max_levels: 3,
        amr_threshold: 0.05,
        amr_coarsen_ratio: 0.2,
        device: 'cpu',
        precision: 'single'
    },
    'TelemetryContour': {
        telemetry_channel: 0,
        auto_scale: true,
        log_scale: false,
        colormap: 'rainbow',
        min_y: 0,
        max_y: 1,
        downsample_stride: 1,
        refresh_rate: 0.5,
        fps: 2,
        interpolate: true
    },
    'VTKOutput': {
        trigger_type: 'Step Interval',
        vtk_dir: './vtk_output',
        export_cfd_2d: true,
        export_slices: true,
        export_volumes: false,
        export_obstacles: true,
        export_stl_faces: true,
        stl_outside_domain: 'nan',
        tessellate_stl_faces: false,
        tessellation_max_edge: 0.0,
        export_fem: true,
        export_mpm: true,
        export_mpm_density_grid: false,
        export_pvd: true,
        custom_filename: 'vtk_output',
        step_interval: 10,
        time_interval: 0.0001,
        vtk_format: 'Binary',
        compression_level: 6,
        float_precision: '12-bit Mantissa (~4 sig. digits)',
        mpm_topology: 'Individual Vertices',
        qty_pressure: true,
        qty_density: true,
        qty_velocity: true,
        qty_energy: true,
        qty_reacted: true,
        qty_unreacted: true,
        qty_air: true,
        qty_overpressure: true,
        qty_impulse: true,
        qty_fem_stress: true,
        qty_fem_strain: true,
        qty_fem_pressure: true,
        qty_fem_temp: true,
        qty_fem_damage: true,
        qty_fem_vel: true,
        qty_fem_disp: true,
        qty_mpm_stress: true,
        qty_mpm_strain: true,
        qty_mpm_damage: true,
        qty_mpm_pressure: true,
        qty_mpm_material_id: true,
        qty_mpm_object_id: true,
        qty_mpm_particle_density: true,
        qty_mpm_failed: false,
        qty_mpm_melted: false,
        qty_mpm_jacobian: false,
        qty_mpm_temp: true,
        qty_mpm_vel: true,
        roi_enabled: false,
        roi_xmin: 0.0,
        roi_xmax: 1.0,
        roi_ymin: 0.0,
        roi_ymax: 1.0,
        roi_zmin: 0.0,
        roi_zmax: 1.0,
        volume_stride: 1,
        slice_stride: 1
    },
    'DomainMesh3D': { ...DOMAIN_MESH_3D_DEFAULTS },
    'SparseDomainMesh3D': { ...DOMAIN_MESH_3D_DEFAULTS },
    'Charge3D': {
        material: '',
        target_domain: '',
        charge_shape: 'Sphere',
        charge_mass: 6.8277,
        charge_x: 0.5, charge_y: 0.5, charge_z: 0.5,
        charge_radius: 0.1,
        charge_height: 0.2,
        charge_aspect_ratio: 1.0,
        charge_lx: 0.2, charge_ly: 0.2, charge_lz: 0.2,
        charge_rot_x: 0.0,
        charge_rot_y: 0.0,
        charge_rot_z: 0.0,
        ppc: 64,
        visible: true,
        hidden: false
    },
    'CFDSolver3D': {
        name: 'CFD Solver 3D',
        ambient_air_material: '',
        explosive_charge: '',
        cfl: 0.6,
        endtime: 1.0,
        device: 'cpu',
        init_mode: 'From1D',
        flux_scheme: 'AUSM+',
        space_time_scheme: 'MUSCL-Hancock (2nd-Order Space/Time)',
        spatial_order: 2,
        temporal_order: 2,
        precision: 'single',
        telemetry_mode: 'Enabled',
        telemetry_interval_ms: 100,
        enable_gauges: 'Enabled',
        enable_vtk: 'Disabled'
    },
    'Telemetry3DViewport': {
        colormap: 'rainbow',
        quantity_styles: {},
        quantity_colormaps: {
            pressure: 'rainbow',
            density: 'rainbow',
            velocity: 'rainbow',
            energy: 'rainbow',
            species1: 'rainbow',
            species2: 'rainbow',
            species3: 'rainbow',
            solid: 'rainbow',
            overpressure: 'rainbow',
            impulse: 'rainbow',
            peak_overpressure: 'rainbow',
            peak_impulse: 'rainbow',
            vonMises: 'rainbow',
            von_mises: 'rainbow',
            plasticStrain: 'rainbow',
            plastic_strain: 'rainbow',
            damage: 'rainbow',
            has_failed: 'rainbow',
            cluster_id: 'rainbow',
            object_id: 'rainbow',
            temperature: 'rainbow',
            displacement: 'rainbow',
            momentOrForce: 'rainbow',
            materials: 'materials'
        },
        quantity_ranges: {
            pressure: [101325.0, 1013250.0],
            density: [1.2, 100.0],
            velocity: [0.0, 1000.0],
            energy: [200000.0, 10000000.0],
            species1: [0.0, 1.0],
            species2: [0.0, 1.0],
            species3: [0.0, 1.0],
            solid: [0.0, 1.0],
            materials: [0.0, 5.0],
            overpressure: [0.0, 101325.0 * 99.0],
            impulse: [0.0, 10000.0],
            peak_overpressure: [0.0, 101325.0 * 99.0],
            peak_impulse: [0.0, 10000.0],
            vonMises: [0.0, 500000000.0],
            von_mises: [0.0, 500000000.0],
            plasticStrain: [0.0, 1.0],
            plastic_strain: [0.0, 1.0],
            damage: [0.0, 1.0],
            has_failed: [0.0, 1.0],
            cluster_id: [0.0, 50.0],
            object_id: [0.0, 10.0],
            temperature: [300.0, 3000.0],
            displacement: [0.0, 0.1],
            momentOrForce: [0.0, 1000.0]
        },
        quantity_log_scales: {},
        quantity_auto_scales: {},
        lock_quantity_ranges: true,
        refresh_rate: 0.5,
        fps: 2,
        slices: [],
        sliceContourLevels: 0,
        sliceSmoothContours: true,
        log_scale: false,
        auto_scale: true,
        min_val: 101325.0,
        max_val: 101325.0 * 100.0,
        show_color_bar: false,
        color_bar_position: 'left-top',
        colorbar_source: 'slice',
        show_grid: true,
        grid_meshlines: true,
        show_grid_box: true,
        grid_opacity: 1.0,
        cell_edges: false,
        interpolate: true,
        // Lighting — explicit defaults so overlay sliders initialise correctly
        lightingEnabled: true,
        aoEnabled: true,
        ambientLevel: 0.3,
        specularIntensity: 0.4,
        aoRadius: 0.15,
        aoIntensity: 1.2,
        aoBias: 0.005,
        aoSphereImpostor: true,
        // MPM Particles Defaults
        showMPMParticles: true,
        mpmParticleRenderMode: 'auto',
        mpmParticleDiameter: 0,
        mpmParticleSize: 4.0,
        mpmParticleQuantity: 'vonMises',
        mpmParticleColormap: 'rainbow',
        mpmParticleAutoScale: true,
        mpmParticleLogScale: false,
        mpmParticleShowColorbar: false,
        mpmParticleOpacity: 1.0,
        mpmParticleMinVal: 0.0,
        mpmParticleMaxVal: 500000000.0,
        mpmContourLevels: 0,
        mpmSmoothContours: true,
        // FEM Mesh Defaults
        showFEMMesh: true,
        femSolid: true,
        femWireframe: true,
        femResults: true,
        femQuantity: 'vonMises',
        femColormap: 'rainbow',
        femAutoScale: true,
        femLogScale: false,
        femShowColorbar: true,
        femContourLevels: 0,
        femSmoothContours: true,
        femInterpolate: true,
        femOpacity: 1.0,
        femMinVal: 0.0,
        // Beams & 1D Elements Defaults
        showBeams: true,
        beamSolid: true,
        beamWireframe: true,
        beamRadius: 0.008,
        beamQuantity: 'plasticStrain',
        beamColormap: 'rainbow',
        beamAutoScale: true,
        beamLogScale: false,
        beamShowColorbar: false,
        beamContourLevels: 0,
        beamSmoothContours: true,
        beamMinVal: 0.0,
        beamMaxVal: 0.05,
        show_stl: true,
        stl_colormap: 'rainbow',
        stl_wireframe: false,
        stl_solids: true,
        stl_opacity: 0.5,
        stl_show_results: false,
        stl_quantity: 'pressure',
        stl_sampling_mode: 'linear',
        stl_auto_scale: true,
        stl_log_scale: false,
        stl_show_colorbar: false,
        stl_min_val: 101325.0,
        stl_max_val: 1013250.0,
        stl_contour_levels: 0,
        stl_smooth_contours: true,
        show_gauges: true,
        gauge_size: 1.0,
        gauge_opacity: 1.0,
        gauge_quantity: 'pressure',
        gauge_solid: true,
        show_obstacles: true,
        obstacles_colormap: 'rainbow',
        obstacles_gridlines: true,
        obstacles_solid: true,
        obstacles_lighting: true,
        obstacles_opacity: 1.0,
        obstacles_quantity: 'pressure',
        obstacles_auto_scale: true,
        obstacles_log_scale: false,
        obstacles_show_colorbar: false,
        obstacles_interpolate: true,
        obstacles_min_val: 101325.0,
        obstacles_max_val: 101325.0 * 10.0,
        obstacles_contour_levels: 0,
        obstacles_smooth_contours: true,
        // Charge & Detonator Display Defaults
        show_charge: true,
        charge_solid: true,
        charge_wireframe: true,
        charge_lighting: true,
        charge_opacity: 0.65,
        show_detonators: true,
        show_detonator: true,
        detonator_solid: true,
        detonators_solid: true,
        detonator_wireframe: true,
        detonators_wireframe: true,
        detonator_lighting: true,
        detonators_lighting: true,
        detonator_size: 1.0,
        detonators_size: 1.0,
        detonator_opacity: 1.0,
        detonators_opacity: 1.0
    },
    'MPMDomain2D': {
        precision: 'single',
        transfer_scheme: 'BSpline',
        particle_distribution: 'Cartesian',
        boundary_filling: 'Stairstepped',
        velocity_scheme: 'APIC',
        space_time_scheme: 'Leapfrog',
        flip_blend: 0.95,
        smooth_plastic_strain: true,
        nonlocal_radius: 0.0,
        ppc: 4,
        cfl: 0.6,
        endtime: 1.0
    },
    'MPMDomain3D': {
        device: 'gpu',
        transfer_scheme: 'BSpline',
        particle_distribution: 'Cartesian',
        boundary_filling: 'Stairstepped',
        velocity_scheme: 'APIC',
        space_time_scheme: 'Leapfrog',
        flip_blend: 0.95,
        smooth_plastic_strain: true,
        nonlocal_radius: 0.0,
        enable_crack_splitting: false,
        mpm_formulation: 'Updated Lagrangian (ULMPM)',
        contact_method: 'Single-Velocity',
        bardenhagen_grouping_policy: 'Per-Object Independent',
        bardenhagen_initial_tie: true,
        enable_impact_welding: false,
        enable_frictional_heating: false,
        enable_thermal_conduction: false,
        enable_dem_contact: false,
        dem_contact_mode: 'Gas-Solid Only',
        dem_velocity_threshold: 1.0,
        dem_friction: 0.20,
        dem_restitution: 0.0,
        dem_contact_scale: 1.0,
        ppc: 8,
        cfl: 0.6,
        endtime: 1.0
    },
    'MPMObject2D': {
        material: '',
        shape_type: 'Rectangle',
        particle_distribution: 'Default',
        boundary_filling: 'Default',
        ppc: 0,
        pos_x: 0.5,
        pos_y: 0.5,
        size_x: 0.2,
        size_y: 0.2,
        radius: 0.1,
        vel_x: 0.0,
        vel_y: 0.0,
        angular_vel: 0.0,
        visible: true,
        hidden: false
    },
    'MPMObject3D': {
        material: '',
        velocity_group: 'Independent (Auto)',
        shape_type: 'Box',
        particle_distribution: 'Default',
        boundary_filling: 'Default',
        ppc: 0,
        pos_x: 0.0, pos_y: 0.0, pos_z: 0.0,
        size_x: 0.2, size_y: 0.2, size_z: 0.2,
        radius: 0.1, inner_radius: 0.0, height: 0.2,
        stl_file: '', scale_x: 1.0, scale_y: 1.0, scale_z: 1.0,
        rot_x: 0.0, rot_y: 0.0, rot_z: 0.0,
        clip_z_min: -1.0e30, clip_z_max: 1.0e30,
        origin_mode: 'CAD Origin',
        voxelization_method: 'watertight_raycast',
        vel_x: 0.0, vel_y: 0.0, vel_z: 0.0,
        angular_vel_x: 0.0, angular_vel_y: 0.0, angular_vel_z: 0.0,
        visible: true,
        hidden: false
    },
    'SPHDomain3D': {
        device: 'gpu',
        precision: 'FP32',
        kernel_type: 'Wendland C2',
        flux_scheme: 'Gamma-Riemann HLLC',
        gradient_correction: 'Randles-Libersky',
        time_integrator: 'Symplectic Leapfrog',
        ale_mode: 'ALE Shift',
        particle_distribution: 'Hexagonal',
        boundary_filling: 'Stairstepped',
        ppc: 8,
        particle_spacing: 0.0,
        h_factor: 1.30,
        h_min_ratio: 0.25,
        h_max_ratio: 16.0,
        ale_shift_coeff: 0.05,
        gamma_stab: 1.0,
        av_alpha: 1.0,
        av_beta: 2.0,
        contact_friction: 0.20,
        contact_stiffness: 1.0,
        enable_frictional_heating: false,
        enable_thermal_conduction: false,
        thermal_diffusivity: 1.0e-5,
        enable_timestep_erosion: false,
        timestep_erosion_factor: 0.05,
        enable_gas_splitting: false,
        split_ratio: 2.5,
        split_capacity_factor: 1.5,
        max_split_level: 2,
        enable_hydrostatic_init: false,
        ambient_pressure: 0.0,
        hydrostatic_surface_z: 0.0,
        gravity_x: 0.0,
        gravity_y: 0.0,
        gravity_z: 0.0,
        bc_x_min: 'Transmitting',
        bc_x_max: 'Transmitting',
        bc_y_min: 'Transmitting',
        bc_y_max: 'Transmitting',
        bc_z_min: 'Transmitting',
        bc_z_max: 'Transmitting',
        morton_sort_interval: 10,
        cfl: 0.40,
        endtime: 1.0
    },
    'SPHObject3D': {
        material: '',
        velocity_group: 'Independent (Auto)',
        shape_type: 'Box',
        particle_distribution: 'Default',
        boundary_filling: 'Default',
        ppc: 0,
        pos_x: 0.0, pos_y: 0.0, pos_z: 0.0,
        size_x: 0.2, size_y: 0.2, size_z: 0.2,
        radius: 0.1, inner_radius: 0.0, height: 0.2,
        stl_file: '', scale_x: 1.0, scale_y: 1.0, scale_z: 1.0,
        rot_x: 0.0, rot_y: 0.0, rot_z: 0.0,
        clip_z_min: -1.0e30, clip_z_max: 1.0e30,
        origin_mode: 'CAD Origin',
        voxelization_method: 'watertight_raycast',
        vel_x: 0.0, vel_y: 0.0, vel_z: 0.0,
        angular_vel_x: 0.0, angular_vel_y: 0.0, angular_vel_z: 0.0,
        ale_mode_override: 'Inherit',
        is_rigid: false,
        is_fixed: false,
        visible: true,
        hidden: false
    },
    'MPMContactCoupler3D': {
        name: 'Bardenhagen Coupler',
        target_domain: '',
        coupler_mode: 'Bonded (Single-Velocity)',
        coupler_group_tag: 'Bonded Group A'
    },
    'FSICoupler2D': {
        cfl: 0.6,
        endtime: 1.0,
        enable_density_erosion: false,
        erosion_min_density: 0.0,
        erosion_min_density_ratio: 0.05,
        erode_to_fv_grid: true
    },
    'FSICoupler3D': {
        cfl: 0.6,
        endtime: 1.0,
        enable_density_erosion: false,
        erosion_min_density: 0.0,
        erosion_min_density_ratio: 0.05,
        erode_to_fv_grid: true
    },
    'FEMDomain3D': {
        device: 'cpu',
        precision: 'single',
        connected_detonators: '',
        rebar_formulation: 'TimoshenkoBeam3D',
        merge_coincident_nodes: false,
        node_merge_tolerance: 1.0e-4,
        element_topology: 'Hex8',
        integration_scheme: 'OnePointFB',
        hourglass_model: 'FlanaganBelytschkoViscous',
        hourglass_coeff: 0.10,
        bulk_viscosity_b1: 0.06,
        bulk_viscosity_b2: 1.20,
        contact_search_method: 'Hierarchical Octave Hash Grid',
        pinball_radius_scale: 1.0,
        erode_to_pinballs: false,
        crack_open_erosion_ratio: 1.30,
        contact_penalty_scale: 1.0,
        contact_damping: 0.2,
        friction_static: 0.3,
        friction_kinetic: 0.2,
        bc_x_min: 'Infinite',
        bc_x_max: 'Infinite',
        bc_y_min: 'Infinite',
        bc_y_max: 'Infinite',
        bc_z_min: 'Infinite',
        bc_z_max: 'Infinite',
        voxel_size: 0.0,
        convert_failed_elements_to_mpm: false,
        mpm_particles_per_failed_element: 8,
        debris_velocity_smoothing: 0.50,
        debris_clumping: 0.60,
        debris_max_clump_size: 8,
        material_heterogeneity: 0.0,
        random_seed: 42,
        enable_directional_crack_band: true,
        enable_nonlocal_damage: true,
        enable_timestep_erosion: true,
        timestep_erosion_factor: 0.25,
        min_volume_ratio: 0.10,
        cfl: 0.6,
        endtime: 1.0
    },
    'FEMObject3D': {
        material: '',
        shape_type: 'Box',
        mesh_source: 'Box Generator',
        element_topology: 'Inherit Domain',
        origin_mode: 'Center',
        boundary_condition: 'Free',
        pos_x: 0.0, pos_y: 0.0, pos_z: 0.0,
        size_x: 1.0, size_y: 1.0, size_z: 1.0,
        radius: 0.1, inner_radius: 0.0, height: 0.2,
        nx: 10, ny: 10, nz: 10,
        voxel_size: 0.0,
        vel_x: 0.0, vel_y: 0.0, vel_z: 0.0,
        angular_vel_x: 0.0, angular_vel_y: 0.0, angular_vel_z: 0.0,
        scale_x: 1.0, scale_y: 1.0, scale_z: 1.0,
        rot_x: 0.0, rot_y: 0.0, rot_z: 0.0,
        stl_file: '',
        k_file: '',
        erosion_source: 'Inherit Material',
        enable_strain_erosion: false,
        erosion_strain: 0.20,
        enable_stress_erosion: false,
        erosion_stress: 400.0e6,
        enable_damage_erosion: false,
        max_damage: 1.0,
        enable_timestep_erosion: false,
        timestep_erosion_factor: 0.10,
        min_volume_ratio: 0.02,
        max_volume_ratio: 5.0,
        enable_cohesive_splitting: false,
        cohesive_fracture_energy: 1000.0,
        visible: true,
        hidden: false
    },
    'LSDynaImporter3D': {
        k_file: '',
        scale_factor: 1.0,
        pos_x: 0.0, pos_y: 0.0, pos_z: 0.0,
        rot_x: 0.0, rot_y: 0.0, rot_z: 0.0,
        visible: true,
        hidden: false
    },
    'FEMBeam3D': {
        visible: true,
        hidden: false,
        target_domain: '',
        material: '',
        node1_x: 0, node1_y: 0, node1_z: 0,
        node2_x: 1, node2_y: 0, node2_z: 0,
        radius: 0.01,
        diameter: 0.02,
        cross_section_area: 3.14159265e-4,
        failure_strain: 0.20
    },
    'FEMRebar3D': {
        visible: true,
        hidden: false,
        target_domain: '',
        material: '',
        node1_x: 0, node1_y: 0, node1_z: 0,
        node2_x: 1, node2_y: 0, node2_z: 0,
        radius: 0.008,
        diameter: 0.016,
        cross_section_area: 2.0106193e-4,
        failure_strain: 0.20
    },
    'Obstacle3D': {
        visible: true,
        hidden: false,
        stl_file: '',
        origin_mode: 'CAD Origin',
        scale_x: 1.0, scale_y: 1.0, scale_z: 1.0,
        pos_x: 0.0, pos_y: 0.0, pos_z: 0.0
    },
    'VirtualGauges3D': {
        visible: true,
        hidden: false,
        gauges: []
    },
    'FEMFSICoupler3D': {
        cfl: 0.6,
        endtime: 1.0,
        coupling_scheme: 'Two-Way Staggered',
        pressure_integration: '2x2 Gauss Quadrature',
        uncovering_method: 'Conservative IDW + Vacuum Cavity',
        erosion_venting: true,
        vacuum_density: 1.0e-6,
        vacuum_pressure: 1.0e-2
    },
    'MarineHarbourDomain': {
        name: 'Marine Harbour Domain',
        mesh: '',
        ambient_air_material: '',
        seawater_material: '',
        seabed_foundation: '',
        explosive_charge: '',
        connected_detonators: '',
        undex_coupling_method: 'HighFidelityCFD',
        water_discretization_mode: 'Pure_FV',
        init_mode: 'Hydrostatic_Stratified_3D',
        flux_scheme: 'AUSM+',
        space_time_scheme: 'ADER-2 (2nd-Order Space/Time)',
        spatial_order: 2,
        temporal_order: 2,
        gravity_z: -9.81,
        water_surface_z: 10.0,
        seabed_surface_z: 2.0,
        k0_earth_pressure: 0.50,
        nearfield_sleeve_radius: 2.5,
        nearfield_ppc: 8,
        vertical_sleeve_breach: false,
        weber_breakup_threshold: 12.0,
        seabed_mesh_type: 'Hybrid_MPM_Crater_FEM_FarField',
        crater_bed_width: 5.0,
        crater_bed_depth: 3.0,
        show_water_sleeve: true,
        show_soil_mpm: true,
        device: 'gpu',
        precision: 'single',
        cfl: 0.6,
        endtime: 0.5
    },
    'ThePainter': {},
    'TelemetryText': {
        stream_layout: 'Columnar (Fixed-Width)',
        show_timing_breakdown: true,
        show_memory: true,
        show_wallclock: true,
        show_dt: true,
        timestamp_mode: 'None',
        font_size: 11,
        buffer_capacity: 100,
        filter_level: 'All'
    }
};

let activeStateManagerInstance: StateManager | null = null;

export class StateManager {
    private appState: AppState;
    private history: AppState[] = [];
    private currentIndex: number = -1;
    private listeners: ((state: SimulationState) => void)[] = [];
    private simulationStatus: SimulationStatus = 'UNINITIALIZED';
    private statusListeners: ((status: SimulationStatus) => void)[] = [];
    private pendingSteps: number = 0;
    public telemetryStore: Map<string, any> = new Map();
    public rawTelemetryStore: Map<string, Array<{ data: any; modelId?: string }>> = new Map();
    public latestMetricStore: Map<string, { data: any; modelId?: string }> = new Map();
    private telemetryListeners: ((nodeId: string, data: any) => void)[] = [];
    public selectedNodeId: string | null = null;
    private selectionListeners: ((nodeId: string | null) => void)[] = [];
    public selectedSliceIndex: number | null = null;
    private sliceSelectionListeners: ((sliceIdx: number | null) => void)[] = [];
    public selectedGaugeIndex: number | null = null;
    private gaugeSelectionListeners: ((gaugeIdx: number | null) => void)[] = [];
    public selectedFEMEntity: { type: 'part' | 'set' | 'bc' | 'contact'; id: number | string } | null = null;
    private femEntitySelectionListeners: ((entity: { type: 'part' | 'set' | 'bc' | 'contact'; id: number | string } | null) => void)[] = [];
    public hoveredNodeId: string | null = null;
    public hoveredSliceIndex: number | null = null;
    private hoverListeners: ((nodeId: string | null, sliceIdx: number | null) => void)[] = [];
    public focusedViewportNodeId: string | null = null;
    public focusedViewportPanelId: string | null = null;
    private focusedViewportListeners: ((viewportNodeId: string | null, panelId: string | null) => void)[] = [];

    private modelStatuses: Map<string, SimulationStatus> = new Map();
    private modelErrors: Map<string, ModelErrorEntry[]> = new Map();
    private modelProgresses: Map<string, number> = new Map();
    private modelSimTimes: Map<string, number> = new Map();
    private modelSteps: Map<string, number> = new Map();
    private modelDts: Map<string, number> = new Map();
    private modelTelemetryTiming: Map<string, {
        lastStep: number;
        lastTimeMs: number;
        stepDelta: number;
        smoothedThroughput: number;
        smoothedComputeMs?: number;
        smoothedIoMs?: number;
        smoothedCommsMs?: number;
        lastVtkMs?: number;
        lastVtkStep?: number;
        cumComputeS?: number;
        cumIoS?: number;
        cumCommsS?: number;
    }> = new Map();
    private modelStatusListeners: ((modelId: string, status: SimulationStatus) => void)[] = [];
    private modelTelemetryListeners: ((modelId: string, step: number, simTime: number) => void)[] = [];
    private inPlaceParameterListeners: ((nodeId: string, parameters: Record<string, any>) => void)[] = [];
    private derivedStatsListeners: ((modelId?: string) => void)[] = [];
    private modelLiveMPMStats: Map<string, LiveMPMStats> = new Map();
    private saveTimeout: any = null;
    private clipboardModel: Model | null = null;

    /** Reentrancy guard: true while notifyListeners is dispatching.
     *  Prevents any synchronous state mutation inside a listener from causing
     *  an infinite recursive notification storm (e.g. WorkspaceManager.saveStageOptions
     *  calling updatePanelOptions during initial render). When a re-entrant call is
     *  detected the notification is deferred until the current batch completes. */
    private _notifying: boolean = false;
    private _pendingNotify: boolean = false;

    constructor(initialState?: SimulationState) {
        const defaultModelId = 'model-default';
        const defaultModel: Model = {
            id: defaultModelId,
            name: 'Default Model',
            filename: null,
            refresh_rate: 0.5,
            fps: 2,
            nodes: initialState ? JSON.parse(JSON.stringify(initialState.nodes)) : [],
            connections: initialState ? JSON.parse(JSON.stringify(initialState.connections)) : []
        };
        const defaultWorkspaceId = 'ws-default';
        const defaultWorkspace: Workspace = {
            id: defaultWorkspaceId,
            name: 'Workspace 1',
            modelIds: [defaultModelId],
            activeModelId: defaultModelId,
            layout: initialState?.layout ? JSON.parse(JSON.stringify(initialState.layout)) : createDefaultWorkstationLayout(defaultWorkspaceId),
            connections: []
        };

        this.appState = {
            models: { [defaultModelId]: defaultModel },
            workspaces: [defaultWorkspace],
            activeWorkspaceId: defaultWorkspaceId,
            workspaceCounter: 1
        };

        this.healModelGraph(defaultModel);
        activeStateManagerInstance = this;
        this.pushAppState(this.appState, false);
    }

    // Shims for legacy/external code
    get workspaces(): SimulationState[] {
        return this.appState.workspaces.map(ws => this.synthesizeWorkspaceState(ws));
    }

    get activeWorkspaceIndex(): number {
        return this.appState.workspaces.findIndex(ws => ws.id === this.appState.activeWorkspaceId);
    }

    // Removed runTarget methods

    public isModelComplete(modelId: string): { complete: boolean; missingGrid: boolean; reason?: string } {
        const model = this.appState.models[modelId];
        if (!model || !model.nodes) return { complete: true, missingGrid: false };

        const cfdSolvers = model.nodes.filter(n => n.type === 'CFDSolver' || n.type === 'CFDSolver2D' || n.type === 'CFDSolver3D');
        const mpmDomains = model.nodes.filter(n => n.type === 'MPMDomain2D' || n.type === 'MPMDomain3D');
        const sphDomains = model.nodes.filter(n => n.type === 'SPHDomain3D');
        const femDomains = model.nodes.filter(n => n.type === 'FEMDomain3D');
        const couplers = model.nodes.filter(n => n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D');
        const harbourDomains = model.nodes.filter(n => n.type === 'MarineHarbourDomain');

        const totalSolvers = cfdSolvers.length + mpmDomains.length + sphDomains.length + femDomains.length + couplers.length + harbourDomains.length;
        if (totalSolvers === 0) {
            return {
                complete: false,
                missingGrid: false,
                reason: "No active physics solver domain found in this model graph. Please add and wire an appropriate solver domain node (e.g. FEMDomain3D for solid mechanics, SPHDomain3D for meshless SPH, FEMFSICoupler3D for blast-structure coupling, MarineHarbourDomain for UNDEX, or CFDSolver3D for gas dynamics)."
            };
        }

        // 0. SPH 3D: Background grid (DomainMesh3D) is OPTIONAL, but at least one SPHObject3D or MPMObject3D is required
        const sphDomain3D = model.nodes.find(n => n.type === 'SPHDomain3D');
        if (sphDomain3D) {
            const hasParticleObj = model.nodes.some(n => n.type === 'SPHObject3D' || n.type === 'MPMObject3D');
            if (!hasParticleObj) {
                return {
                    complete: false,
                    missingGrid: false,
                    reason: "No SPH Object 3D or MPM Object 3D found for SPH Domain 3D. Please add and wire at least one SPHObject3D or MPMObject3D node."
                };
            }
        }

        // Marine Harbour Domain: Background grid (DomainMesh3D) is strictly mandatory
        const harbourDomain = model.nodes.find(n => n.type === 'MarineHarbourDomain');
        if (harbourDomain) {
            const hasMeshConn = (model.connections || []).some(c =>
                (c.toNode === harbourDomain.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                (c.fromNode === harbourDomain.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
            );
            if (!hasMeshConn) {
                return {
                    complete: false,
                    missingGrid: true,
                    reason: "No background grid connected. A DomainMesh3D node must be defined and connected to Marine Harbour Domain."
                };
            }
        }

        // 1. MPM 3D: Background grid (DomainMesh3D) is strictly mandatory
        const mpmDomain3D = model.nodes.find(n => n.type === 'MPMDomain3D');
        if (mpmDomain3D) {
            const hasMeshConn = (model.connections || []).some(c =>
                (c.toNode === mpmDomain3D.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                (c.fromNode === mpmDomain3D.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
            );
            if (!hasMeshConn) {
                return {
                    complete: false,
                    missingGrid: true,
                    reason: "No background grid connected. A DomainMesh3D node must be defined and connected to MPM Domain 3D."
                };
            }
            const connectedMesh = model.nodes.find(n => isDomainMesh3DNode(n.type) && (model.connections || []).some(c =>
                ((c.toNode === mpmDomain3D.id && c.fromNode === n.id) || (c.fromNode === mpmDomain3D.id && c.toNode === n.id)) &&
                (c.toPort === 'mesh' || c.fromPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')
            ));
            if (!connectedMesh) {
                return {
                    complete: false,
                    missingGrid: true,
                    reason: "Connected background grid is not a valid DomainMesh3D or SparseDomainMesh3D node."
                };
            }
        }

        // 2. MPM 2D: Background grid (DomainMesh2D / SparseDomainMesh2D) and at least one MPMObject2D are mandatory
        const mpmDomain2D = model.nodes.find(n => n.type === 'MPMDomain2D');
        if (mpmDomain2D) {
            const hasMeshConn = (model.connections || []).some(c =>
                (c.toNode === mpmDomain2D.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                (c.fromNode === mpmDomain2D.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
            );
            if (!hasMeshConn) {
                return {
                    complete: false,
                    missingGrid: true,
                    reason: "No background grid connected. A DomainMesh2D node must be defined and connected to MPM Domain 2D."
                };
            }
            const connectedMesh = model.nodes.find(n => isDomainMesh2DNode(n.type) && (model.connections || []).some(c =>
                ((c.toNode === mpmDomain2D.id && c.fromNode === n.id) || (c.fromNode === mpmDomain2D.id && c.toNode === n.id)) &&
                (c.toPort === 'mesh' || c.fromPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')
            ));
            if (!connectedMesh) {
                return {
                    complete: false,
                    missingGrid: true,
                    reason: "Connected background grid is not a valid DomainMesh2D or SparseDomainMesh2D node."
                };
            }
            const hasObjConn = (model.connections || []).some(c =>
                (c.toNode === mpmDomain2D.id && (c.toPort === 'objects' || c.toPort === 'in')) ||
                (c.fromNode === mpmDomain2D.id && c.fromPort === 'objects')
            );
            if (!hasObjConn) {
                return {
                    complete: false,
                    missingGrid: false,
                    reason: "No MPM Object 2D connected to MPM Domain 2D. Please add and wire at least one MPMObject2D node."
                };
            }
        }

        // 3. CFD Solver 3D: DomainMesh3D is mandatory
        const cfdSolver3D = model.nodes.find(n => n.type === 'CFDSolver3D');
        if (cfdSolver3D) {
            const hasMeshConn = (model.connections || []).some(c =>
                (c.toNode === cfdSolver3D.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                (c.fromNode === cfdSolver3D.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
            );
            if (!hasMeshConn) {
                return {
                    complete: false,
                    missingGrid: true,
                    reason: "No background grid connected. A DomainMesh3D node must be defined and connected to CFD Solver 3D."
                };
            }
        }

        // 4. CFD Solver 2D: DomainMesh2D is mandatory
        const cfdSolver2D = model.nodes.find(n => n.type === 'CFDSolver2D');
        if (cfdSolver2D) {
            const hasMeshConn = (model.connections || []).some(c =>
                (c.toNode === cfdSolver2D.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                (c.fromNode === cfdSolver2D.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
            );
            if (!hasMeshConn) {
                return {
                    complete: false,
                    missingGrid: true,
                    reason: "No background grid connected. A DomainMesh2D node must be defined and connected to CFD Solver 2D."
                };
            }
        }

        // 4b. CFD Solver 1D: DomainMesh (direct or via ThePainter) is mandatory
        const cfdSolver1D = model.nodes.find(n => n.type === 'CFDSolver');
        if (cfdSolver1D) {
            const conns = model.connections || [];
            const painterConn = conns.find(c => c.toNode === cfdSolver1D.id && c.toPort === 'in');
            const painterNode = painterConn ? model.nodes.find(n => n.id === painterConn.fromNode && n.type === 'ThePainter') : null;
            const hasDirectMesh = conns.some(c =>
                ((c.toNode === cfdSolver1D.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                 (c.fromNode === cfdSolver1D.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))) &&
                model.nodes.some(n => (n.id === c.fromNode || n.id === c.toNode) && n.type === 'DomainMesh')
            );
            const hasPainterMesh = painterNode ? conns.some(c =>
                c.toNode === painterNode.id && (c.toPort === 'mesh' || c.toPort === 'grid') &&
                model.nodes.some(n => n.id === c.fromNode && n.type === 'DomainMesh')
            ) : false;
            if (!hasDirectMesh && !hasPainterMesh) {
                return {
                    complete: false,
                    missingGrid: true,
                    reason: "No background grid connected. A 1D DomainMesh node must be defined and connected to CFD Solver (1D)."
                };
            }
        }

        // 5. FEM Domain 3D: Structural mesh / parts connection is mandatory
        const femDomain3D = model.nodes.find(n => n.type === 'FEMDomain3D');
        if (femDomain3D) {
            const hasObjConn = (model.connections || []).some(c =>
                (c.toNode === femDomain3D.id && (c.toPort === 'objects' || c.toPort === 'mesh' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'in')) ||
                (c.fromNode === femDomain3D.id && (c.fromPort === 'objects' || c.fromPort === 'mesh' || c.fromPort === 'parts' || c.fromPort === 'elements'))
            );
            if (!hasObjConn) {
                return {
                    complete: false,
                    missingGrid: false,
                    reason: "No structural mesh connected to 3D Explicit FEM Solver Domain. Connect an LSDynaImporter3D, FEMObject3D, FEMBeam3D, or FEMRebar3D node to the 'Structural Mesh / Parts' port."
                };
            }
        }

        // 6. FEM FSI Coupler 3D: Must have CFD Solver connected to 'cfd' and FEM Domain connected to 'fem'
        const femFsiCoupler3D = model.nodes.find(n => n.type === 'FEMFSICoupler3D');
        if (femFsiCoupler3D) {
            const hasCfd = (model.connections || []).some(c =>
                c.toNode === femFsiCoupler3D.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver')
            );
            const hasFem = (model.connections || []).some(c =>
                c.toNode === femFsiCoupler3D.id && (c.toPort === 'fem' || c.toPort === 'fem_domain' || c.toPort === 'fem_solver')
            );
            if (!hasCfd || !hasFem) {
                return {
                    complete: false,
                    missingGrid: false,
                    reason: "FEM FSI Coupler 3D requires both a CFD Solver 3D connected to port 'cfd' and an FEM Domain 3D connected to port 'fem'."
                };
            }
        }

        // 7. FSI Coupler 3D: Must have CFD Solver connected to 'cfd' and MPM Domain connected to 'mpm'
        const fsiCoupler3D = model.nodes.find(n => n.type === 'FSICoupler3D');
        if (fsiCoupler3D) {
            const hasCfd = (model.connections || []).some(c =>
                c.toNode === fsiCoupler3D.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver')
            );
            const hasMpm = (model.connections || []).some(c =>
                c.toNode === fsiCoupler3D.id && (c.toPort === 'mpm' || c.toPort === 'mpm_domain')
            );
            if (!hasCfd || !hasMpm) {
                return {
                    complete: false,
                    missingGrid: false,
                    reason: "FSI Coupler 3D requires both a CFD Solver 3D connected to port 'cfd' and an MPM Domain 3D connected to port 'mpm'."
                };
            }
        }

        // 8. FSI Coupler 2D: Must have CFD Solver 2D connected to 'cfd' and MPM Domain 2D connected to 'mpm'
        const fsiCoupler2D = model.nodes.find(n => n.type === 'FSICoupler2D');
        if (fsiCoupler2D) {
            const hasCfd = (model.connections || []).some(c =>
                c.toNode === fsiCoupler2D.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver')
            );
            const hasMpm = (model.connections || []).some(c =>
                c.toNode === fsiCoupler2D.id && (c.toPort === 'mpm' || c.toPort === 'mpm_domain')
            );
            if (!hasCfd || !hasMpm) {
                return {
                    complete: false,
                    missingGrid: false,
                    reason: "FSI Coupler 2D requires both a CFD Solver 2D connected to port 'cfd' and an MPM Domain 2D connected to port 'mpm'."
                };
            }
        }

        // 9. Remap Nodes: Must have an upstream source specified (via source_model_id or incoming wire)
        const remapNodes = model.nodes.filter(n =>
            n.type === 'RemapNode' || n.type === 'Remap1DTo2DNode' ||
            n.type === 'Remap1DTo3DNode' || n.type === 'Remap2DTo3DNode' || n.type === 'Remap3DTo3DNode'
        );
        for (const remapNode of remapNodes) {
            let hasSource = false;
            if (remapNode.parameters?.source_model_id) {
                const srcModel = this.appState.models[remapNode.parameters.source_model_id];
                if (srcModel) {
                    hasSource = true;
                }
            }
            if (!hasSource) {
                const ws = this.getActiveWorkspace();
                if (ws && ws.connections) {
                    hasSource = ws.connections.some(c => c.toNode === remapNode.id);
                }
            }
            if (!hasSource && model.connections) {
                hasSource = model.connections.some(c => c.toNode === remapNode.id && c.toPort === 'in');
            }
            if (!hasSource) {
                const remapTypeLabel = remapNode.type === 'Remap3DTo3DNode' ? '3D ➔ 3D Remap'
                    : (remapNode.type === 'Remap2DTo3DNode' ? '2D ➔ 3D Remap'
                        : (remapNode.type === 'Remap1DTo3DNode' ? '1D ➔ 3D Remap' : '1D ➔ 2D Remap'));
                return {
                    complete: false,
                    missingGrid: false,
                    reason: `Remap node (${remapTypeLabel}) has no upstream source specified. Please select a Source Model in the Inspector or wire an upstream solver to it before running.`
                };
            }
        }

        return { complete: true, missingGrid: false };
    }

    getModelStatus(modelId: string): SimulationStatus {
        const status = this.modelStatuses.get(modelId);
        if (status === 'RUNNING' || status === 'PAUSED' || status === 'TERMINATED' || status === 'ERROR') {
            return status;
        }
        const completeness = this.isModelComplete(modelId);
        if (!completeness.complete) {
            return 'INCOMPLETE';
        }
        return status || 'UNINITIALIZED';
    }

    public recordModelError(
        modelId: string,
        entry: {
            message: string;
            errorCode?: string;
            summary?: string;
            details?: string;
            step?: number;
            simTime?: number;
            dt?: number;
            scope?: string;
            level?: string;
            timestamp?: number;
            device?: string;
            precision?: string;
            kernelPhase?: string;
            exitCode?: number;
            signal?: number;
        }
    ): void {
        if (!modelId) return;
        const rawMsg = String(entry.message || 'Unknown solver error');
        const diag = classifyError(rawMsg, entry.scope, {
            errorCode: entry.errorCode,
            summary: entry.summary,
            details: entry.details
        });
        const list = this.modelErrors.get(modelId) || [];
        list.push({
            message: rawMsg,
            errorCode: diag.errorCode,
            summary: diag.summary,
            details: diag.details,
            timestamp: entry.timestamp ?? Date.now(),
            step: entry.step,
            simTime: entry.simTime,
            dt: entry.dt,
            scope: entry.scope,
            level: entry.level || 'ERROR',
            device: entry.device,
            precision: entry.precision,
            kernelPhase: entry.kernelPhase,
            exitCode: entry.exitCode,
            signal: entry.signal
        });
        if (list.length > 25) {
            list.splice(0, list.length - 25);
        }
        this.modelErrors.set(modelId, list);
    }

    public getModelErrors(modelId: string): ModelErrorEntry[] {
        return this.modelErrors.get(modelId) || [];
    }

    public getLatestModelError(modelId: string): ModelErrorEntry | null {
        const list = this.modelErrors.get(modelId);
        if (!list || list.length === 0) return null;
        for (let i = list.length - 1; i >= 0; i--) {
            const e = list[i];
            if (e.errorCode !== 'ERR_WORKER_CRASH' && !e.message.includes('terminated or crashed unexpectedly')) {
                return e;
            }
        }
        return list[list.length - 1];
    }

    public clearModelErrors(modelId: string): void {
        this.modelErrors.delete(modelId);
    }

    public invalidateDownstreamRemapModels(sourceModelId: string, visited: Set<string> = new Set()): void {
        if (!sourceModelId || visited.has(sourceModelId)) return;
        visited.add(sourceModelId);
        const srcModel = this.appState.models[sourceModelId];
        const srcNodeIds = new Set((srcModel?.nodes || []).map(n => n.id));
        const wsConns = this.getActiveWorkspace()?.connections || [];

        for (const m of Object.values(this.appState.models)) {
            if (!m || m.id === sourceModelId || visited.has(m.id)) continue;
            const hasDownstreamRemap = (m.nodes || []).some(n => {
                if (!['RemapNode', 'Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(n.type)) return false;
                if (n.parameters?.source_model_id === sourceModelId) return true;
                return wsConns.some(c => c.toNode === n.id && srcNodeIds.has(c.fromNode));
            });
            if (hasDownstreamRemap) {
                this.setModelProgress(m.id, 0);
                this.setModelStatus(m.id, 'UNINITIALIZED');
                this.invalidateDownstreamRemapModels(m.id, visited);
            }
        }
    }

    setModelStatus(modelId: string, status: SimulationStatus): void {
        let effectiveStatus = status;
        if (status === 'UNINITIALIZED' || status === 'INITIALIZED') {
            const completeness = this.isModelComplete(modelId);
            if (!completeness.complete) {
                effectiveStatus = 'INCOMPLETE';
            }
        }
        const oldStatus = this.modelStatuses.get(modelId);
        if (oldStatus !== effectiveStatus) {
            this.modelStatuses.set(modelId, effectiveStatus);
            this.modelStatusListeners.forEach(l => l(modelId, effectiveStatus));
            
            if (effectiveStatus === 'UNINITIALIZED' || effectiveStatus === 'INITIALIZED' || effectiveStatus === 'INCOMPLETE') {
                this.modelSteps.set(modelId, 0);
                this.modelSimTimes.set(modelId, 0.0);
                this.modelDts.set(modelId, 0.0);
                this.modelTelemetryTiming.delete(modelId);
                this.modelErrors.delete(modelId);
            }

            if (effectiveStatus === 'TERMINATED' || effectiveStatus === 'ERROR') {
                // Solver process is gone: previous live stats are stale.
                if (this.modelLiveMPMStats.delete(modelId)) {
                    this.notifyDerivedStatsChanged(modelId);
                }
            }

            if (effectiveStatus === 'UNINITIALIZED' || effectiveStatus === 'INCOMPLETE') {
                this.modelLiveMPMStats.delete(modelId);
                this.telemetryStore.delete(modelId + "-fem-mesh");
                this.telemetryStore.delete("latest-fem-mesh");
                this.telemetryStore.delete(modelId + "-binary");
                this.telemetryStore.delete("latest-binary");
                this.telemetryStore.delete(modelId + "-gauges");
                this.notifyDerivedStatsChanged(modelId);
                const targetModel = this.appState.models[modelId];
                if (targetModel && Array.isArray(targetModel.nodes)) {
                    targetModel.nodes.forEach(vg => {
                        if (vg.type === 'VirtualGauges' || (vg.type as string) === 'VirtualGauges3D') {
                            this.telemetryStore.delete(vg.id);
                        }
                    });
                }
                const pb = (window as any).playbackBuffer;
                if (pb && typeof pb.clear === 'function') {
                    try { pb.clear(modelId); } catch (e) {}
                }
                this.invalidateDownstreamRemapModels(modelId);
            }

            if (effectiveStatus === 'PAUSED' && oldStatus === 'RUNNING') {
                this.pushTelemetry('Simulation Interrupted/Paused', undefined, modelId);
            } else if (effectiveStatus === 'TERMINATED') {
                this.pushTelemetry('Simulation Terminated', undefined, modelId);
            }
            
            const activeWs = this.getActiveWorkspace();
            if (activeWs && activeWs.activeModelId === modelId) {
                this.setStatus(effectiveStatus);
            }
        }
    }

    onModelStatusChange(listener: (modelId: string, status: SimulationStatus) => void): void {
        this.modelStatusListeners.push(listener);
    }

    offModelStatusChange(listener: (modelId: string, status: SimulationStatus) => void): void {
        this.modelStatusListeners = this.modelStatusListeners.filter(l => l !== listener);
    }

    getModelProgress(modelId: string): number {
        return this.modelProgresses.get(modelId) || 0;
    }

    setModelProgress(modelId: string, percent: number): void {
        this.modelProgresses.set(modelId, percent);
    }

    getModelSimTime(modelId: string): number {
        return this.modelSimTimes.get(modelId) || 0.0;
    }

    onModelTelemetry(listener: (modelId: string, step: number, simTime: number) => void): () => void {
        this.modelTelemetryListeners.push(listener);
        return () => {
            this.modelTelemetryListeners = this.modelTelemetryListeners.filter(l => l !== listener);
        };
    }

    private notifyModelTelemetry(modelId: string): void {
        const step = this.getModelStep(modelId);
        const simTime = this.getModelSimTime(modelId);
        this.modelTelemetryListeners.forEach(l => {
            try { l(modelId, step, simTime); } catch (e) { console.error(e); }
        });
    }

    onDerivedStatsChanged(listener: (modelId?: string) => void): () => void {
        this.derivedStatsListeners.push(listener);
        return () => {
            this.derivedStatsListeners = this.derivedStatsListeners.filter(l => l !== listener);
        };
    }

    notifyDerivedStatsChanged(modelId?: string): void {
        this.derivedStatsListeners.forEach(l => {
            try { l(modelId); } catch (e) { console.error(e); }
        });
    }

    getLiveMPMStats(modelId?: string): LiveMPMStats | undefined {
        const id = modelId || this.getActiveWorkspace()?.activeModelId || Object.keys(this.appState.models)[0];
        if (!id) return undefined;
        return this.modelLiveMPMStats.get(id);
    }

    setLiveMPMStats(modelId: string, stats: LiveMPMStats | null): void {
        if (!modelId) return;
        if (!stats) {
            if (this.modelLiveMPMStats.delete(modelId)) {
                this.notifyDerivedStatsChanged(modelId);
            }
            return;
        }
        const prev = this.modelLiveMPMStats.get(modelId);
        const changed = !prev ||
            prev.activeParticles !== stats.activeParticles ||
            Math.abs(prev.vramTotalMB - stats.vramTotalMB) >= 0.5 ||
            Math.abs(prev.vramDfgsMB - stats.vramDfgsMB) >= 0.5 ||
            prev.activeTiles !== stats.activeTiles ||
            prev.dfgsTiles !== stats.dfgsTiles;
        this.modelLiveMPMStats.set(modelId, stats);
        if (changed) {
            this.notifyDerivedStatsChanged(modelId);
        }
    }

    setModelSimTime(modelId: string, simTime: number): void {
        const old = this.modelSimTimes.get(modelId);
        if (old !== simTime) {
            this.modelSimTimes.set(modelId, simTime);
            this.notifyModelTelemetry(modelId);
        }
    }

    getModelStep(modelId?: string): number {
        if (!modelId) {
            const activeWs = this.getActiveWorkspace();
            modelId = activeWs?.activeModelId || Object.keys(this.appState.models)[0] || undefined;
        }
        if (modelId && this.modelSteps.has(modelId)) {
            return this.modelSteps.get(modelId)!;
        }
        return 0;
    }

    setModelStep(modelId: string, step: number): void {
        let changed = false;
        if (step > 0) {
            if (this.modelSteps.get(modelId) !== step) {
                this.modelSteps.set(modelId, step);
                changed = true;
            }
        } else if (step === 0) {
            const current = this.modelSteps.get(modelId) ?? 0;
            const status = this.getModelStatus(modelId);
            if (status === 'UNINITIALIZED' || status === 'INITIALIZED' || current === 0) {
                if (this.modelSteps.get(modelId) !== 0) {
                    this.modelSteps.set(modelId, 0);
                    changed = true;
                }
            }
        }
        if (changed) {
            this.notifyModelTelemetry(modelId);
        }
    }

    getModelDt(modelId?: string): number {
        if (!modelId) {
            const activeWs = this.getActiveWorkspace();
            modelId = activeWs?.activeModelId || Object.keys(this.appState.models)[0] || undefined;
        }
        if (modelId && this.modelDts.has(modelId)) {
            return this.modelDts.get(modelId)!;
        }
        return 0;
    }

    setModelDt(modelId: string, dt: number): void {
        if (Number.isFinite(dt) && dt >= 0) {
            this.modelDts.set(modelId, dt);
        }
    }

    getModelTelemetryTiming(modelId?: string): {
        stepDelta: number;
        smoothedThroughput: number;
        smoothedComputeMs?: number;
        smoothedIoMs?: number;
        smoothedCommsMs?: number;
        lastVtkMs?: number;
        lastVtkStep?: number;
        cumComputeS?: number;
        cumIoS?: number;
        cumCommsS?: number;
    } {
        if (!modelId) {
            const activeWs = this.getActiveWorkspace();
            modelId = activeWs?.activeModelId || Object.keys(this.appState.models)[0] || undefined;
        }
        if (modelId) {
            const t = this.modelTelemetryTiming.get(modelId);
            if (t) return { ...t };
        }
        return { stepDelta: 1, smoothedThroughput: 0 };
    }

    // Workspace management
    getActiveWorkspace(): Workspace {
        return this.appState.workspaces.find(ws => ws.id === this.appState.activeWorkspaceId) || this.appState.workspaces[0];
    }

    getActiveModelId(): string | null {
        const ws = this.getActiveWorkspace();
        if (ws && ws.activeModelId && this.appState.models[ws.activeModelId]) {
            return ws.activeModelId;
        }
        if (ws && ws.modelIds && ws.modelIds.length > 0 && this.appState.models[ws.modelIds[0]]) {
            return ws.modelIds[0];
        }
        const all = Object.keys(this.appState.models);
        return all.length > 0 ? all[0] : null;
    }

    getActiveModel(): Model | null {
        const id = this.getActiveModelId();
        return id ? (this.appState.models[id] || null) : null;
    }

    getModel(modelId: string): Model | null {
        return this.appState.models[modelId] || null;
    }

    getModelForNode(nodeId: string): Model | null {
        for (const mId in this.appState.models) {
            const m = this.appState.models[mId];
            if (m && m.nodes && m.nodes.some(n => n.id === nodeId)) {
                return m;
            }
        }
        return null;
    }

    getWorkspaceModels(wsId?: string): Model[] {
        const targetId = wsId || this.appState.activeWorkspaceId;
        const ws = this.appState.workspaces.find(w => w.id === targetId);
        if (!ws) return [];
        return ws.modelIds.map(id => this.appState.models[id]).filter(m => !!m);
    }

    getAllModels(): Model[] {
        return Object.values(this.appState.models);
    }

    getModelViews(modelId: string): ModelViewConfig[] {
        const model = this.appState.models[modelId];
        return model && model.views ? model.views : [];
    }

    getModelActiveView(modelId: string): ModelViewConfig | null {
        const model = this.appState.models[modelId];
        if (!model || !model.views || model.views.length === 0) return null;
        const activeId = model.activeViewId || model.views[0].id;
        return model.views.find(v => v.id === activeId) || model.views[0];
    }

    setModelActiveViewId(modelId: string, viewId: string): void {
        const model = this.appState.models[modelId];
        if (!model || !model.views) return;
        const found = model.views.find(v => v.id === viewId);
        if (found) {
            model.activeViewId = viewId;
            this.pushAppState(this.appState);
        }
    }

    updateModelActiveViewCamera(modelId: string, camera: ModelViewCamera): void {
        const model = this.appState.models[modelId];
        if (!model || !model.views || model.views.length === 0) return;
        const activeView = this.getModelActiveView(modelId);
        if (activeView) {
            activeView.camera = { ...(activeView.camera || {}), ...camera };
            this.saveWorkspaceDebounced();
        }
    }

    updateModelActiveViewSlices(modelId: string, slices: ModelViewSlice[]): void {
        const model = this.appState.models[modelId];
        if (!model || !model.views || model.views.length === 0) return;
        const activeView = this.getModelActiveView(modelId);
        if (activeView) {
            activeView.slices = slices;
            this.saveWorkspaceDebounced();
        }
    }

    updateModelActiveViewToggles(modelId: string, toggles: Partial<ModelViewToggles>): void {
        const model = this.appState.models[modelId];
        if (!model || !model.views || model.views.length === 0) return;
        const activeView = this.getModelActiveView(modelId);
        if (activeView) {
            activeView.toggles = { ...(activeView.toggles || {}), ...toggles };
            this.saveWorkspaceDebounced();
        }
    }

    addModelView(modelId: string, name: string, camera?: ModelViewCamera, slices?: ModelViewSlice[], toggles?: ModelViewToggles): ModelViewConfig | null {
        const model = this.appState.models[modelId];
        if (!model) return null;
        if (!model.views) model.views = [];
        const currentActive = this.getModelActiveView(modelId);
        const newView: ModelViewConfig = {
            id: 'view-' + Date.now().toString(36) + '-' + Math.random().toString(36).substr(2, 4),
            name: name || `View ${model.views.length + 1}`,
            camera: camera || (currentActive?.camera ? JSON.parse(JSON.stringify(currentActive.camera)) : { pitch: 0.42, yaw: 2.356, distance: 1.35, target: [0, 0, 0], usePerspective: true, fov: 45.0 }),
            slices: slices || (currentActive?.slices ? JSON.parse(JSON.stringify(currentActive.slices)) : [{ axis: 'xy', offset: 0.5, quantity: 'pressure', enabled: true, colormap: 'rainbow', opacity: 1.0, stride: 1, smooth_contours: true, contour_levels: 0 }]),
            toggles: toggles || (currentActive?.toggles ? JSON.parse(JSON.stringify(currentActive.toggles)) : { show_grid: true, show_grid_box: true, cell_edges: false, show_stl: true, stl_opacity: 0.5, show_obstacles: true, obstacles_opacity: 1.0 })
        };
        model.views.push(newView);
        model.activeViewId = newView.id;
        this.pushAppState(this.appState);
        return newView;
    }

    deleteModelView(modelId: string, viewId: string): boolean {
        const model = this.appState.models[modelId];
        if (!model || !model.views || model.views.length <= 1) return false;
        model.views = model.views.filter(v => v.id !== viewId);
        if (model.activeViewId === viewId) {
            model.activeViewId = model.views[0].id;
        }
        this.pushAppState(this.appState);
        return true;
    }

    getAllWorkspaces(): Workspace[] {
        return this.appState.workspaces;
    }

    switchWorkspace(idOrIndex: string | number) {
        let targetWorkspace: Workspace | undefined;
        if (typeof idOrIndex === 'number') {
            targetWorkspace = this.appState.workspaces[idOrIndex];
        } else {
            targetWorkspace = this.appState.workspaces.find(ws => ws.id === idOrIndex);
        }

        if (targetWorkspace) {
            this.appState.activeWorkspaceId = targetWorkspace.id;
            if (!targetWorkspace.activeModelId || !targetWorkspace.modelIds.includes(targetWorkspace.activeModelId)) {
                targetWorkspace.activeModelId = targetWorkspace.modelIds[0] || null;
            }
            if (targetWorkspace.activeModelId) {
                localStorage.setItem('blast_pipeline_active_model_id', targetWorkspace.activeModelId);
            }
            this.selectedNodeId = null;
            this.selectedSliceIndex = null;
            this.selectedGaugeIndex = null;
            this.pushAppState(this.appState);
        }
    }

    createWorkspace(name?: string): void {
        this.appState.workspaceCounter++;
        const newId = `ws-${Math.random().toString(36).substr(2, 9)}`;
        const newModel = this.createModel(`Model 1`);
        
        const newWorkspace: Workspace = {
            id: newId,
            name: name || `Workspace ${this.appState.workspaceCounter}`,
            modelIds: [newModel.id],
            activeModelId: newModel.id,
            layout: createDefaultWorkstationLayout(newId),
            connections: []
        };

        this.appState.workspaces.push(newWorkspace);
        this.appState.activeWorkspaceId = newId;
        this.pushAppState(this.appState);
    }

    deleteWorkspace(wsId: string): void {
        if (this.appState.workspaces.length <= 1) return;
        const index = this.appState.workspaces.findIndex(ws => ws.id === wsId);
        if (index !== -1) {
            this.appState.workspaces = this.appState.workspaces.filter(ws => ws.id !== wsId);
            if (this.appState.activeWorkspaceId === wsId) {
                const nextActiveIdx = Math.max(0, index - 1);
                this.appState.activeWorkspaceId = this.appState.workspaces[nextActiveIdx].id;
            }
            this.pushAppState(this.appState);
        }
    }


    renameWorkspace(id: string, name: string): void {
        const ws = this.appState.workspaces.find(w => w.id === id);
        if (ws) {
            ws.name = name;
            this.pushAppState(this.appState);
        }
    }

    getModelColors(modelId: string): { base: string, faint: string } {
        const allModels = this.getAllModels();
        const idx = allModels.findIndex(m => m.id === modelId);
        
        const palette = [
            { h: 217, s: 90, l: 60 }, // Blue
            { h: 0, s: 85, l: 60 },   // Red
            { h: 142, s: 70, l: 50 }, // Emerald
            { h: 38, s: 90, l: 50 },  // Amber
            { h: 262, s: 80, l: 60 }, // Purple
            { h: 327, s: 75, l: 55 }, // Pink
            { h: 187, s: 90, l: 45 }, // Cyan
            { h: 25, s: 95, l: 55 },  // Orange
            { h: 171, s: 75, l: 45 }, // Teal
            { h: 84, s: 80, l: 48 },  // Lime
            { h: 200, s: 85, l: 65 }, // Light Blue
            { h: 345, s: 80, l: 55 }, // Crimson
            { h: 105, s: 65, l: 45 }, // Forest Green
            { h: 45, s: 95, l: 55 },  // Yellow-Orange
            { h: 280, s: 70, l: 65 }, // Violet
            { h: 310, s: 70, l: 50 }, // Magenta
            { h: 160, s: 85, l: 40 }, // Mint
            { h: 15, s: 85, l: 50 },  // Rust
            { h: 230, s: 75, l: 65 }, // Indigo
            { h: 65, s: 80, l: 45 }   // Olive
        ];
        
        const color = idx !== -1 ? palette[idx % palette.length] : { h: 0, s: 0, l: 50 };
        return {
            base: `hsl(${color.h}, ${color.s}%, ${color.l}%)`,
            faint: `hsla(${color.h}, ${color.s}%, ${color.l}%, 0.04)`
        };
    }

    public static rateToFps(rate: number): number {
        if (rate <= 0.0165) return 60;
        if (rate <= 0.0335) return 30;
        if (rate <= 0.055) return 20;
        if (rate <= 0.105) return 10;
        if (rate <= 0.205) return 5;
        if (rate <= 0.505) return 2;
        if (rate <= 1.05) return 1;
        return Number((1.0 / rate).toFixed(3));
    }

    // Model management
    createModel(name?: string): Model {
        const modelId = `model-${Math.random().toString(36).substr(2, 9)}`;
        const newModel: Model = {
            id: modelId,
            name: name || `Model ${Object.keys(this.appState.models).length + 1}`,
            filename: null,
            refresh_rate: 0.5,
            fps: 2,
            nodes: [],
            connections: []
        };
        this.appState.models[modelId] = newModel;
        
        const activeWs = this.getActiveWorkspace();
        activeWs.modelIds.push(modelId);
        activeWs.activeModelId = modelId;

        this.pushAppState(this.appState);
        return this.appState.models[modelId];
    }

    /**
     * Creates a complete, ready-to-run 1D Spherical CFD Blast Source Stage model
     * (`DomainMesh`, Ambient Air `Material`, TNT JWL `Material`, `Charge1D`, `CFDSolver`, `TelemetryGraph`),
     * inserts it immediately upstream of `targetModelId` in the active workspace, and wires it to `remapNodeId`.
     */
    createAndWire1DSourceStageForRemap(targetModelId: string, remapNodeId: string): Model | null {
        const targetModel = this.appState.models[targetModelId];
        if (!targetModel) return null;
        const remapNode = targetModel.nodes.find(n => n.id === remapNodeId);
        if (!remapNode) return null;

        const rRemap = Number(remapNode.parameters?.remap_radius ?? 0);
        const domainRadius1D = rRemap > 0 ? Math.max(0.5, Number((rRemap * 1.25).toFixed(3))) : 1.0;
        const targetMesh = targetModel.nodes.find(n => isDomainMesh3DNode(n.type) || isDomainMesh2DNode(n.type));
        const targetDx = Number(targetMesh?.parameters?.cell_size ?? 0.02);
        const dx1D = Math.max(0.0005, Math.min(0.005, Number((targetDx / 10.0).toFixed(5))));

        const suffix = Math.random().toString(36).substr(2, 6);
        const stage1Id = `model-1d-${suffix}`;
        const meshId = `mesh1d_${suffix}`;
        const airId = `air1d_${suffix}`;
        const tntMatId = `tnt1d_${suffix}`;
        const chargeId = `chg1d_${suffix}`;
        const solverId = `cfd1d_${suffix}`;
        const graphId = `graph1d_${suffix}`;

        const defaultMass = 1.0;
        const defaultRho = 1630.0;
        const defaultChargeRadius = Number(Math.cbrt((3.0 * defaultMass) / (4.0 * Math.PI * defaultRho)).toFixed(5));

        const stage1Model: Model = {
            id: stage1Id,
            name: `Stage 1: 1D Spherical Source (${targetModel.name || 'Blast'})`,
            filename: null,
            refresh_rate: 0.2,
            fps: 5,
            nodes: [
                {
                    id: meshId,
                    type: 'DomainMesh',
                    x: 80,
                    y: 80,
                    inputs: this.getDefaultInputs('DomainMesh'),
                    outputs: this.getDefaultOutputs('DomainMesh'),
                    parameters: {
                        ...JSON.parse(JSON.stringify(NODE_DEFAULT_PARAMETERS['DomainMesh'] || {})),
                        name: '1D Spherical Mesh',
                        domain_radius: domainRadius1D,
                        cell_size: dx1D,
                        left_bc: 'Reflecting',
                        right_bc: 'Transmitting'
                    }
                },
                {
                    id: airId,
                    type: 'Material',
                    x: 80,
                    y: 220,
                    inputs: this.getDefaultInputs('Material'),
                    outputs: this.getDefaultOutputs('Material'),
                    parameters: {
                        name: 'Ambient Air (1D)',
                        material_model: 'Ideal Gas',
                        preset: 'Ambient Air (Sea Level)',
                        density: 1.225,
                        atm_pressure: 101325.0,
                        atm_temperature: 298.15,
                        initial_temperature: 298.15,
                        gamma: 1.4,
                        ambient_air_target: solverId
                    }
                },
                {
                    id: tntMatId,
                    type: 'Material',
                    x: 80,
                    y: 360,
                    inputs: this.getDefaultInputs('Material'),
                    outputs: this.getDefaultOutputs('Material'),
                    parameters: {
                        name: 'TNT (JWL Products)',
                        material_model: 'JWL Detonation Gas',
                        preset: 'TNT',
                        composition: 'TNT',
                        rho: defaultRho,
                        detonation_energy: 4.29e6,
                        det_vel: 6930.0,
                        initial_temperature: 298.15,
                        jwl_A: 3.712e11,
                        jwl_B: 3.231e9,
                        jwl_R1: 4.15,
                        jwl_R2: 0.95,
                        jwl_omega: 0.30,
                        afterburn_enabled: false
                    }
                },
                {
                    id: chargeId,
                    type: 'Charge1D',
                    x: 310,
                    y: 340,
                    inputs: this.getDefaultInputs('Charge1D'),
                    outputs: this.getDefaultOutputs('Charge1D'),
                    parameters: {
                        ...JSON.parse(JSON.stringify(NODE_DEFAULT_PARAMETERS['Charge1D'] || {})),
                        name: '1D Spherical Charge',
                        material: tntMatId,
                        target_domain: solverId,
                        charge_mass: defaultMass,
                        charge_shape: 'Sphere',
                        charge_radius: defaultChargeRadius
                    }
                },
                {
                    id: solverId,
                    type: 'CFDSolver',
                    x: 560,
                    y: 180,
                    inputs: this.getDefaultInputs('CFDSolver'),
                    outputs: this.getDefaultOutputs('CFDSolver'),
                    parameters: {
                        ...JSON.parse(JSON.stringify(NODE_DEFAULT_PARAMETERS['CFDSolver'] || {})),
                        name: '1D Spherical CFD Solver',
                        domain_mesh: meshId,
                        ambient_air_material: airId,
                        explosive_charge: chargeId,
                        init_mode: 'Multi-Material JWL',
                        device: 'cpu',
                        precision: 'double',
                        cfl: 0.4,
                        endtime: 0.0002,
                        flux_scheme: 'AUSM+',
                        space_time_scheme: 'MUSCL-Hancock (2nd-Order Space/Time)',
                        spatial_order: 2,
                        temporal_order: 2
                    }
                },
                {
                    id: graphId,
                    type: 'TelemetryGraph',
                    x: 830,
                    y: 180,
                    inputs: this.getDefaultInputs('TelemetryGraph'),
                    outputs: this.getDefaultOutputs('TelemetryGraph'),
                    parameters: {
                        ...JSON.parse(JSON.stringify(NODE_DEFAULT_PARAMETERS['TelemetryGraph'] || {})),
                        name: '1D Radial Profiles',
                        telemetry_channel: 0,
                        x_axis_mode: 'radius',
                        plot_stride: 1
                    }
                }
            ],
            connections: [
                { fromNode: meshId, fromPort: 'mesh', toNode: solverId, toPort: 'mesh' },
                { fromNode: airId, fromPort: 'air', toNode: solverId, toPort: 'air' },
                { fromNode: tntMatId, fromPort: 'material', toNode: chargeId, toPort: 'material' },
                { fromNode: chargeId, fromPort: 'charge', toNode: solverId, toPort: 'charge' },
                { fromNode: solverId, fromPort: 'telemetry', toNode: graphId, toPort: 'telemetry' }
            ]
        };

        this.appState.models[stage1Id] = stage1Model;
        const activeWs = this.getActiveWorkspace();
        const targetIdx = activeWs.modelIds.indexOf(targetModelId);
        if (targetIdx >= 0) {
            activeWs.modelIds.splice(targetIdx, 0, stage1Id);
        } else {
            activeWs.modelIds.push(stage1Id);
        }

        // Wire workspace remap link from Stage 1 CFDSolver -> Stage 2 Remap node
        if (!activeWs.connections) activeWs.connections = [];
        activeWs.connections = activeWs.connections.filter(c => c.toNode !== remapNode.id);
        activeWs.connections.push({
            fromNode: solverId,
            fromPort: 'telemetry',
            toNode: remapNode.id,
            toPort: 'in'
        });

        remapNode.parameters = remapNode.parameters || {};
        remapNode.parameters.source_model_id = stage1Id;

        // Auto-wire Remap node to downstream target solver if unique and set init_mode = 'From1D'
        const is3D = remapNode.type === 'Remap1DTo3DNode' || remapNode.type === 'Remap2DTo3DNode';
        const targetSolvers = targetModel.nodes.filter(n =>
            is3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : n.type === 'CFDSolver2D'
        );
        let targetSolver = targetModel.nodes.find(n => n.id === remapNode.parameters.target_solver);
        if (!targetSolver && targetSolvers.length === 1) {
            targetSolver = targetSolvers[0];
        }
        if (targetSolver) {
            remapNode.parameters.target_solver = targetSolver.id;
            targetSolver.parameters = targetSolver.parameters || {};
            targetSolver.parameters.remap = remapNode.id;
            if (targetSolver.type !== 'MarineHarbourDomain' || targetSolver.parameters.init_mode !== 'Hydrostatic_Stratified_3D') {
                targetSolver.parameters.init_mode = 'From1D';
            }
            if (!targetModel.connections.some(c => c.fromNode === remapNode.id && c.toNode === targetSolver!.id)) {
                targetModel.connections.push({
                    fromNode: remapNode.id,
                    fromPort: 'remap',
                    toNode: targetSolver.id,
                    toPort: 'remap'
                });
            }
        }

        // Sync current active state if targetModel is currently active
        if (activeWs.activeModelId === targetModelId) {
            const curState = this.getCurrentState();
            if (curState) {
                const curRemap = curState.nodes.find(n => n.id === remapNode.id);
                if (curRemap) {
                    curRemap.parameters.source_model_id = stage1Id;
                    if (targetSolver) curRemap.parameters.target_solver = targetSolver.id;
                }
                if (targetSolver) {
                    const curSolver = curState.nodes.find(n => n.id === targetSolver!.id);
                    if (curSolver) {
                        curSolver.parameters.remap = remapNode.id;
                        if (curSolver.type !== 'MarineHarbourDomain' || curSolver.parameters.init_mode !== 'Hydrostatic_Stratified_3D') {
                            curSolver.parameters.init_mode = 'From1D';
                        }
                    }
                    if (!curState.connections.some(c => c.fromNode === remapNode.id && c.toNode === targetSolver!.id)) {
                        curState.connections.push({
                            fromNode: remapNode.id,
                            fromPort: 'remap',
                            toNode: targetSolver.id,
                            toPort: 'remap'
                        });
                    }
                }
            }
        }

        this.setModelStatus(stage1Id, 'UNINITIALIZED');
        this.setModelStatus(targetModelId, 'UNINITIALIZED');
        this.pushAppState(this.appState);
        this.notifyChange();
        return stage1Model;
    }

    /**
     * Gets the authoritative telemetry streaming refresh rate (in seconds) for a model.
     * Checks model.refresh_rate, then viewport/contour node parameters, then view toggles, defaulting to 0.5s (2 FPS).
     */
    getModelRefreshRate(modelId: string): number {
        const model = this.appState.models[modelId];
        if (!model) return 0.5;
        if (model.refresh_rate !== undefined && !isNaN(Number(model.refresh_rate)) && Number(model.refresh_rate) > 0) {
            return Number(model.refresh_rate);
        }
        const vp = model.nodes.find(n => n.type === 'Telemetry3DViewport');
        if (vp?.parameters?.refresh_rate !== undefined && !isNaN(Number(vp.parameters.refresh_rate)) && Number(vp.parameters.refresh_rate) > 0) {
            return Number(vp.parameters.refresh_rate);
        }
        const contour = model.nodes.find(n => n.type === 'TelemetryContour');
        if (contour?.parameters?.refresh_rate !== undefined && !isNaN(Number(contour.parameters.refresh_rate)) && Number(contour.parameters.refresh_rate) > 0) {
            return Number(contour.parameters.refresh_rate);
        }
        const graph = model.nodes.find(n => n.type === 'TelemetryGraph');
        if (graph?.parameters?.refresh_rate !== undefined && !isNaN(Number(graph.parameters.refresh_rate)) && Number(graph.parameters.refresh_rate) > 0) {
            return Number(graph.parameters.refresh_rate);
        }
        if (model.views && model.views.length > 0) {
            const activeView = model.views.find(v => v.id === model.activeViewId) || model.views[0];
            if (activeView?.toggles?.refresh_rate !== undefined && !isNaN(Number(activeView.toggles.refresh_rate)) && Number(activeView.toggles.refresh_rate) > 0) {
                return Number(activeView.toggles.refresh_rate);
            }
        }
        return 0.5;
    }

    /**
     * Gets the target streaming FPS for a model.
     */
    getModelFps(modelId: string): number {
        const rate = this.getModelRefreshRate(modelId);
        return StateManager.rateToFps(rate);
    }

    /**
     * Returns the authoritative solver simulation end time (in seconds) for a model.
     */
    getModelEndTime(modelId: string): number {
        const model = this.appState.models[modelId];
        if (!model || !model.nodes) return 1.0;

        const coupler = model.nodes.find(n => n.type === 'FEMFSICoupler3D' || n.type === 'FSICoupler3D' || n.type === 'FSICoupler2D');
        if (coupler?.parameters?.endtime !== undefined && !isNaN(Number(coupler.parameters.endtime)) && Number(coupler.parameters.endtime) > 0) {
            return Number(coupler.parameters.endtime);
        }
        const fem = model.nodes.find(n => n.type === 'FEMDomain3D');
        if (fem?.parameters?.endtime !== undefined && !isNaN(Number(fem.parameters.endtime)) && Number(fem.parameters.endtime) > 0) {
            return Number(fem.parameters.endtime);
        }
        const mpm = model.nodes.find(n => n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'MPMDomain2D');
        if (mpm?.parameters?.endtime !== undefined && !isNaN(Number(mpm.parameters.endtime)) && Number(mpm.parameters.endtime) > 0) {
            return Number(mpm.parameters.endtime);
        }
        const solver = model.nodes.find(n => n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain' || n.type === 'CFDSolver2D' || n.type === 'CFDSolver');
        if (solver?.parameters?.endtime !== undefined && !isNaN(Number(solver.parameters.endtime)) && Number(solver.parameters.endtime) > 0) {
            return Number(solver.parameters.endtime);
        }
        return 1.0;
    }

    /**
     * Returns true when a model is PAUSED because it reached its configured end time.
     */
    isModelAtEndTime(modelId: string): boolean {
        if (this.getModelStatus(modelId) !== 'PAUSED') return false;
        const endTime = this.getModelEndTime(modelId);
        const simTime = this.getModelSimTime(modelId) || 0;
        if (endTime <= 0 || simTime <= 0) return false;
        return simTime >= endTime - Math.max(1e-12, endTime * 1e-9);
    }

    /**
     * Sets and persists the telemetry streaming refresh rate (in seconds) and FPS for a specific model.
     * Updates model.refresh_rate, model.fps, attached Telemetry3DViewport / TelemetryContour / TelemetryGraph node parameters,
     * and any active view toggles.
     */
    setModelRefreshRate(modelId: string, rate: number): void {
        const model = this.appState.models[modelId];
        if (!model) return;
        const validRate = (typeof rate === 'number' && !isNaN(rate) && rate > 0) ? rate : 0.5;
        const fps = StateManager.rateToFps(validRate);
        model.refresh_rate = validRate;
        model.fps = fps;

        // Update Telemetry3DViewport node in this model
        const vpNode = model.nodes.find(n => n.type === 'Telemetry3DViewport');
        if (vpNode) {
            vpNode.parameters = vpNode.parameters || {};
            vpNode.parameters.refresh_rate = validRate;
            vpNode.parameters.fps = fps;
            this.notifyInPlaceParameterListeners(vpNode.id, { refresh_rate: validRate, fps });
        }

        // Update TelemetryContour node in this model
        const contourNode = model.nodes.find(n => n.type === 'TelemetryContour');
        if (contourNode) {
            contourNode.parameters = contourNode.parameters || {};
            contourNode.parameters.refresh_rate = validRate;
            contourNode.parameters.fps = fps;
            this.notifyInPlaceParameterListeners(contourNode.id, { refresh_rate: validRate, fps });
        }

        // Update TelemetryGraph node in this model (1D)
        const graphNode = model.nodes.find(n => n.type === 'TelemetryGraph');
        if (graphNode) {
            graphNode.parameters = graphNode.parameters || {};
            graphNode.parameters.refresh_rate = validRate;
            graphNode.parameters.fps = fps;
            this.notifyInPlaceParameterListeners(graphNode.id, { refresh_rate: validRate, fps });
        }

        // Keep CFDSolver3D node's telemetry_interval_ms aligned with model FPS without resetting model state
        const cfd3dNode = model.nodes.find(n => n.type === 'CFDSolver3D');
        if (cfd3dNode) {
            const intervalMs = Math.max(16, Math.round(validRate * 1000));
            cfd3dNode.parameters = cfd3dNode.parameters || {};
            cfd3dNode.parameters.telemetry_interval_ms = intervalMs;
            this.notifyInPlaceParameterListeners(cfd3dNode.id, { telemetry_interval_ms: intervalMs });
        }

        // Update active view toggles if present
        if (model.views && model.views.length > 0) {
            const activeView = model.views.find(v => v.id === model.activeViewId) || model.views[0];
            if (activeView) {
                activeView.toggles = activeView.toggles || {};
                activeView.toggles.refresh_rate = validRate;
                activeView.toggles.fps = fps;
            }
        }

        this.saveWorkspaceDebounced();
    }

    setModelFilename(modelId: string, filename: string): void {
        const model = this.appState.models[modelId];
        if (model) {
            model.filename = filename;
            this.pushAppState(this.appState);
        }
    }

    addModelToWorkspace(model: Model, wsId?: string): void {
        const targetWsId = wsId || this.appState.activeWorkspaceId;
        const ws = this.appState.workspaces.find(w => w.id === targetWsId);
        if (ws) {
            this.healModelGraph(model);
            this.healNodes(model.nodes, model);
            this.appState.models[model.id] = model;
            if (!ws.modelIds.includes(model.id)) {
                ws.modelIds.push(model.id);
            }
            if (!ws.activeModelId) {
                ws.activeModelId = model.id;
            }
            this.healDuplicateNodeIds(this.appState);
            this.pushAppState(this.appState);
            this.setModelStatus(model.id, 'UNINITIALIZED');
        }
    }

    removeModelFromWorkspace(modelId: string, wsId?: string): void {
        const targetWsId = wsId || this.appState.activeWorkspaceId;
        const ws = this.appState.workspaces.find(w => w.id === targetWsId);
        if (ws) {
            ws.modelIds = ws.modelIds.filter(id => id !== modelId);
            if (ws.activeModelId === modelId) {
                ws.activeModelId = ws.modelIds.length > 0 ? ws.modelIds[0] : null;
            }
            // Clean up workspace level connections that referenced this model's nodes
            const model = this.appState.models[modelId];
            if (model) {
                const nodeIds = new Set(model.nodes.map(n => n.id));
                ws.connections = ws.connections.filter(c => !nodeIds.has(c.fromNode) && !nodeIds.has(c.toNode));
            }
            // Clean up model from appState if not referenced by any workspace
            const isUsed = this.appState.workspaces.some(w => w.modelIds.includes(modelId));
            if (!isUsed) {
                delete this.appState.models[modelId];
            }
            if (typeof window !== 'undefined') {
                (window as any).playbackBuffer?.clear(modelId);
            }
            this.pushAppState(this.appState);
        }
    }

    setActiveModel(modelId: string): void {
        const ws = this.getActiveWorkspace();
        if (ws) {
            let changed = false;
            if (!ws.modelIds.includes(modelId) && this.appState.models[modelId]) {
                ws.modelIds.push(modelId);
                changed = true;
            }
            if (this.appState.models[modelId]) {
                if (ws.activeModelId !== modelId) {
                    ws.activeModelId = modelId;
                    changed = true;
                }
                const activeNodes = this.appState.models[modelId].nodes || [];
                if (this.selectedNodeId && !activeNodes.some(n => n.id === this.selectedNodeId)) {
                    this.selectedNodeId = null;
                }
                try {
                    localStorage.setItem('blast_pipeline_active_model_id', modelId);
                } catch (e) {}
                if (changed) {
                    this.pushAppState(this.appState);
                }
            }
        }
    }

    renameModel(modelId: string, name: string): void {
        const model = this.appState.models[modelId];
        if (model) {
            model.name = name;
            this.pushAppState(this.appState);
        }
    }

    moveModelInWorkspace(modelId: string, direction: 'top' | 'up' | 'down' | 'bottom'): void {
        const ws = this.getActiveWorkspace();
        if (!ws) return;

        const idx = ws.modelIds.indexOf(modelId);
        if (idx === -1) return;

        const newModelIds = [...ws.modelIds];
        if (direction === 'top') {
            if (idx === 0) return;
            const [item] = newModelIds.splice(idx, 1);
            newModelIds.unshift(item);
        } else if (direction === 'up') {
            if (idx === 0) return;
            const [item] = newModelIds.splice(idx, 1);
            newModelIds.splice(idx - 1, 0, item);
        } else if (direction === 'down') {
            if (idx === newModelIds.length - 1) return;
            const [item] = newModelIds.splice(idx, 1);
            newModelIds.splice(idx + 1, 0, item);
        } else if (direction === 'bottom') {
            if (idx === newModelIds.length - 1) return;
            const [item] = newModelIds.splice(idx, 1);
            newModelIds.push(item);
        }

        ws.modelIds = newModelIds;
        this.pushAppState(this.appState);
    }

    reorderModelsInWorkspace(reorderedIds: string[]): void {
        const ws = this.getActiveWorkspace();
        if (!ws) return;

        const currentSet = new Set(ws.modelIds);
        const filtered = reorderedIds.filter(id => currentSet.has(id));
        ws.modelIds.forEach(id => {
            if (!filtered.includes(id)) filtered.push(id);
        });

        ws.modelIds = filtered;
        this.pushAppState(this.appState);
    }

    copyModelToClipboard(modelId: string): void {
        const model = this.appState.models[modelId];
        if (model) {
            this.clipboardModel = JSON.parse(JSON.stringify(model));
        }
    }

    private getUniqueNodeIdFromBase(baseId: string, tempExistingIds: Set<string>): string {
        const prefix = baseId.replace(/-\d+$/, '');
        let newId = baseId;
        if (tempExistingIds.has(newId)) {
            let index = 1;
            newId = `${prefix}-${index}`;
            while (tempExistingIds.has(newId)) {
                index++;
                newId = `${prefix}-${index}`;
            }
        }
        tempExistingIds.add(newId);
        return newId;
    }

    getClipboardModel(): Model | null {
        return this.clipboardModel;
    }

    private getUniqueNodeId(type: NodeType, tempExistingIds: Set<string>): string {
        const prefixMap: Record<NodeType, string> = {
            'DomainMesh': 'node-mesh',
            'Material': 'node-material',
            'Charge1D': 'node-charge1d',
            'Charge2D': 'node-charge2d',
            'ThePainter': 'node-painter',
            'CFDSolver': 'node-solver',
            'TelemetryText': 'node-log',
            'TelemetryGraph': 'node-chart',
            'DomainMesh2D': 'node-mesh2d',
            'SparseDomainMesh2D': 'node-sparse-mesh2d',
            'DetonatorLocation': 'node-detonator',
            'TriggerLocation': 'node-detonator',
            'DetonatorLocation3D': 'node-detonator',
            'TriggerLocation3D': 'node-detonator',
            'RemapNode': 'node-remap',
            'Remap1DTo2DNode': 'node-remap',
            'Remap1DTo3DNode': 'node-remap',
            'Remap2DTo3DNode': 'node-remap',
            'Remap3DTo3DNode': 'node-remap',
            'HardwareConfig': 'node-hardware',
            'CFDSolver2D': 'node-solver2d',
            'TelemetryContour': 'node-contour',
            'VTKOutput': 'node-vtk',
            'VirtualGauges': 'node-gauges',
            'VirtualGauges3D': 'node-gauges',
            'DomainMesh3D': 'node-mesh3d',
            'SparseDomainMesh3D': 'node-sparse-mesh3d',
            'Charge3D': 'node-charge3d',
            'CFDSolver3D': 'node-solver3d',
            'Telemetry3DViewport': 'node-viewport3d',
            'STLGeometry': 'node-stl',
            'PrimitiveGeometry3D': 'node-stl',
            'MPMDomain2D': 'node-mpm-domain',
            'MPMDomain3D': 'node-mpm-domain3d',
            'MPMObject2D': 'node-mpm-obj',
            'MPMObject3D': 'node-mpm-obj3d',
            'FSICoupler2D': 'node-fsi-coupler',
            'FSICoupler3D': 'node-fsi-coupler3d',
            'FEMDomain3D': 'node-fem-domain3d',
            'FEMObject3D': 'node-fem-obj3d',
            'FEMBeam3D': 'node-fem-beam3d',
            'FEMRebar3D': 'node-fem-rebar3d',
            'Obstacle': 'node-obstacle',
            'Obstacle3D': 'node-obstacle3d',
            'LSDynaImporter3D': 'node-lsdyna-importer3d',
            'FEMFSICoupler3D': 'node-fem-fsi-coupler3d',
            'MPMContactCoupler3D': 'node-mpm-contact3d',
            'MarineHarbourDomain': 'node-marine-harbour',
            'SPHDomain3D': 'node-sph-domain3d',
            'SPHObject3D': 'node-sph-obj3d'
        };
        const prefix = prefixMap[type] || `node-${type.toLowerCase()}`;

        let index = 1;
        if (tempExistingIds.has(prefix)) {
            index = 2;
        }
        while (tempExistingIds.has(`${prefix}-${index}`)) {
            index++;
        }
        const newId = index === 1 && !tempExistingIds.has(prefix) ? prefix : `${prefix}-${index}`;
        tempExistingIds.add(newId);
        return newId;
    }

    cloneModelFromClipboard(offsetX: number = 100, offsetY: number = 100): Model | null {
        if (!this.clipboardModel) return null;

        const newModelId = `model-${Math.random().toString(36).substr(2, 9)}`;

        // Unique name
        let newModelName = `${this.clipboardModel.name} (Copy)`;
        let nameConflict = Object.values(this.appState.models).some(m => m.name === newModelName);
        let counter = 1;
        while (nameConflict) {
            newModelName = `${this.clipboardModel.name} (Copy) ${counter}`;
            nameConflict = Object.values(this.appState.models).some(m => m.name === newModelName);
            counter++;
        }

        const modelCount = Object.keys(this.appState.models).length;
        const calcOffsetX = offsetX === 100 ? Math.max(100, modelCount * 550) : offsetX;

        const tempExistingIds = new Set<string>();
        Object.values(this.appState.models).forEach(model => {
            model.nodes.forEach(n => tempExistingIds.add(n.id));
        });

        const idMapping: Record<string, string> = {};
        const duplicatedNodes: Node[] = this.clipboardModel.nodes.map(node => {
            const newNodeId = this.getUniqueNodeIdFromBase(node.id, tempExistingIds);
            idMapping[node.id] = newNodeId;
            return {
                ...JSON.parse(JSON.stringify(node)),
                id: newNodeId,
                x: node.x + calcOffsetX,
                y: node.y + (offsetY !== 0 ? offsetY : 0)
            };
        });

        const duplicatedConnections: Connection[] = this.clipboardModel.connections.map(conn => {
            return {
                fromNode: idMapping[conn.fromNode] || conn.fromNode,
                fromPort: conn.fromPort,
                toNode: idMapping[conn.toNode] || conn.toNode,
                toPort: conn.toPort
            };
        });

        const newModel: Model = {
            id: newModelId,
            name: newModelName,
            filename: this.clipboardModel.filename ? `${this.clipboardModel.filename.replace(/\.[^/.]+$/, "")}_copy.json` : null,
            refresh_rate: this.clipboardModel.refresh_rate ?? 0.5,
            fps: this.clipboardModel.fps ?? StateManager.rateToFps(this.clipboardModel.refresh_rate ?? 0.5),
            nodes: duplicatedNodes,
            connections: duplicatedConnections,
            views: this.clipboardModel.views ? JSON.parse(JSON.stringify(this.clipboardModel.views)) : undefined,
            activeViewId: this.clipboardModel.activeViewId || undefined
        };

        this.appState.models[newModelId] = newModel;

        // Initialize statuses
        this.modelStatuses.set(newModelId, 'UNINITIALIZED');
        this.modelProgresses.set(newModelId, 0);
        this.modelSimTimes.set(newModelId, 0.0);
        this.modelDts.set(newModelId, 0.0);

        return newModel;
    }

    pasteModelFromClipboard(offsetX: number = 100, offsetY: number = 100): Model | null {
        const newModel = this.cloneModelFromClipboard(offsetX, offsetY);
        if (!newModel) return null;

        const activeWs = this.getActiveWorkspace();
        if (activeWs) {
            activeWs.modelIds.push(newModel.id);
            activeWs.activeModelId = newModel.id;
        }

        this.pushAppState(this.appState);

        return this.appState.models[newModel.id] || newModel;
    }

    // Core state sync and history
    getCurrentState(): SimulationState | null {
        const ws = this.getActiveWorkspace();
        if (!ws) return null;
        return this.synthesizeWorkspaceState(ws);
    }

    getSimulationState(targetModelId: string | 'all'): SimulationState | null {
        if (targetModelId === 'all') {
            const ws = this.getActiveWorkspace();
            return ws ? this.synthesizeWorkspaceState(ws) : null;
        }
        const model = this.appState.models[targetModelId];
        const ws = this.getActiveWorkspace();
        if (!ws) return null;
        return {
            nodes: model ? JSON.parse(JSON.stringify(model.nodes)) : [],
            connections: model ? JSON.parse(JSON.stringify(model.connections)) : [],
            layout: JSON.parse(JSON.stringify(ws.layout)),
            refresh_rate: model ? this.getModelRefreshRate(targetModelId) : undefined
        };
    }

    private synthesizeWorkspaceState(ws: Workspace): SimulationState {
        const nodes: Node[] = [];
        const connections: Connection[] = [];

        ws.modelIds.forEach(mId => {
            const model = this.appState.models[mId];
            if (model) {
                nodes.push(...JSON.parse(JSON.stringify(model.nodes)));
                connections.push(...JSON.parse(JSON.stringify(model.connections)));
            }
        });

        connections.push(...JSON.parse(JSON.stringify(ws.connections)));

        return {
            nodes,
            connections,
            layout: JSON.parse(JSON.stringify(ws.layout))
        };
    }

    pushAppState(newAppState: AppState, autoSave: boolean = true): void {
        const stateCopy = JSON.parse(JSON.stringify(newAppState)) as AppState;
        
        // Heal duplicate node IDs & un-smerge cross-contaminated models
        this.healDuplicateNodeIds(stateCopy);

        // Ensure menu bar exists on all layouts
        stateCopy.workspaces.forEach(ws => {
            ws.layout = ensureMenuBar(ws.layout);
            ws.modelIds = Array.from(new Set(ws.modelIds));
        });

        // Constrain all slices to their domain boundaries
        Object.values(stateCopy.models).forEach(model => {
            constrainAllSlices(model);
        });

        if (this.currentIndex < this.history.length - 1) {
            this.history = this.history.slice(0, this.currentIndex + 1);
        }

        this.history.push(stateCopy);
        if (this.history.length > 50) {
            this.history.shift();
        } else {
            this.currentIndex++;
        }
        this.appState = stateCopy;

        this.notifyListeners();
        if (autoSave) this.saveWorkspace();
    }

    pushState(newState: SimulationState, autoSave: boolean = true): void {
        this.healNodes(newState.nodes, newState);
        const appStateCopy = JSON.parse(JSON.stringify(this.appState)) as AppState;
        const ws = appStateCopy.workspaces.find(w => w.id === appStateCopy.activeWorkspaceId);
        if (!ws) return;

        ws.layout = JSON.parse(JSON.stringify(newState.layout));

        const activeModelId = ws.activeModelId || (ws.modelIds.length > 0 ? ws.modelIds[0] : null);
        if (!activeModelId) {
            this.pushAppState(appStateCopy, autoSave);
            return;
        }

        // Heal duplicate node IDs first so that node IDs are strictly unique across all models
        this.healDuplicateNodeIds(appStateCopy);

        // Build a mapping of which model owns which existing node ID
        const nodeOwnerMap = new Map<string, string>();
        Object.entries(appStateCopy.models).forEach(([mId, model]) => {
            model.nodes.forEach(n => nodeOwnerMap.set(n.id, mId));
        });

        // Group incoming nodes by their owner model (or default to activeModel if newly created)
        const modelNodesMap = new Map<string, Node[]>();
        ws.modelIds.forEach(mId => {
            modelNodesMap.set(mId, []);
        });

        newState.nodes.forEach(node => {
            const ownerModelId = nodeOwnerMap.get(node.id) || activeModelId;
            if (modelNodesMap.has(ownerModelId)) {
                modelNodesMap.get(ownerModelId)!.push(node);
            } else if (appStateCopy.models[ownerModelId]) {
                if (!modelNodesMap.has(ownerModelId)) {
                    modelNodesMap.set(ownerModelId, []);
                }
                modelNodesMap.get(ownerModelId)!.push(node);
            } else {
                if (modelNodesMap.has(activeModelId)) {
                    modelNodesMap.get(activeModelId)!.push(node);
                }
            }
        });

        // Update each workspace model's nodes and internal connections
        const allWorkspaceNodeIds = new Set<string>();

        ws.modelIds.forEach(mId => {
            const model = appStateCopy.models[mId];
            if (!model) return;

            const updatedNodes = modelNodesMap.get(mId) || [];
            if (updatedNodes.length > 0) {
                model.nodes = updatedNodes;
                const modelNodeIds = new Set(updatedNodes.map(n => n.id));
                updatedNodes.forEach(n => allWorkspaceNodeIds.add(n.id));

                // Internal connections
                model.connections = newState.connections.filter(c => modelNodeIds.has(c.fromNode) && modelNodeIds.has(c.toNode));
            } else {
                model.nodes.forEach(n => allWorkspaceNodeIds.add(n.id));
            }
        });

        // Cross-model connections within the workspace
        // Preserve existing cross-model connections from ws.connections
        const wsConnections: Connection[] = (ws.connections || []).filter(conn =>
            allWorkspaceNodeIds.has(conn.fromNode) && allWorkspaceNodeIds.has(conn.toNode)
        );
        newState.connections.forEach(conn => {
            if (allWorkspaceNodeIds.has(conn.fromNode) && allWorkspaceNodeIds.has(conn.toNode)) {
                // Check if it's already an internal connection of any model
                const isInternal = ws.modelIds.some(mId => {
                    const model = appStateCopy.models[mId];
                    if (!model) return false;
                    const nodeIds = new Set(model.nodes.map(n => n.id));
                    return nodeIds.has(conn.fromNode) && nodeIds.has(conn.toNode);
                });
                if (!isInternal) {
                    const exists = wsConnections.some(c =>
                        c.fromNode === conn.fromNode && c.fromPort === conn.fromPort &&
                        c.toNode === conn.toNode && c.toPort === conn.toPort
                    );
                    if (!exists) {
                        wsConnections.push(conn);
                    }
                }
            }
        });

        // Ensure all remap nodes with explicit source_model_id have their cross-model connection in ws.connections
        ws.modelIds.forEach(mId => {
            const m = appStateCopy.models[mId];
            if (!m) return;
            m.nodes.forEach(n => {
                if (['RemapNode', 'Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(n.type) && n.parameters?.source_model_id) {
                    const srcModel = appStateCopy.models[n.parameters.source_model_id];
                    if (srcModel) {
                        const is2D = n.type === 'Remap2DTo3DNode';
                        const srcSolver = srcModel.nodes.find(sn => is2D ? sn.type === 'CFDSolver2D' : sn.type === 'CFDSolver');
                        if (srcSolver) {
                            const exists = wsConnections.some(c => c.fromNode === srcSolver.id && c.toNode === n.id);
                            if (!exists) {
                                wsConnections.push({
                                    fromNode: srcSolver.id,
                                    fromPort: 'telemetry',
                                    toNode: n.id,
                                    toPort: 'in'
                                });
                            }
                        }
                    }
                }
            });
        });

        ws.connections = wsConnections;

        this.pushAppState(appStateCopy, autoSave);
    }

    updateState(state: SimulationState, pushToHistory: boolean = true): void {
        if (pushToHistory) {
            this.pushState(state);
        } else {
            this.pushState(state, false);
        }
    }

    public notifyChange(): void {
        const state = this.getCurrentState();
        if (state) {
            this.pushState(state);
        } else {
            this.notifyListeners();
        }
    }

    undo(): SimulationState | null {
        if (this.currentIndex > 0) {
            this.currentIndex--;
            this.appState = JSON.parse(JSON.stringify(this.history[this.currentIndex]));
            this.notifyListeners();
            this.saveWorkspace();
            return this.getCurrentState();
        }
        return null;
    }

    redo(): SimulationState | null {
        if (this.currentIndex < this.history.length - 1) {
            this.currentIndex++;
            this.appState = JSON.parse(JSON.stringify(this.history[this.currentIndex]));
            this.notifyListeners();
            this.saveWorkspace();
            return this.getCurrentState();
        }
        return null;
    }

    updateNodeParameters(nodeId: string, parameters: Record<string, any>): void {
        console.log("[DEBUG] updateNodeParameters called for node:", nodeId, "params:", parameters);
        const appStateCopy = JSON.parse(JSON.stringify(this.appState)) as AppState;
        let found = false;
        let targetModelId: string | null = null;
        let isPhysicalChange = false;
        
        for (const model of Object.values(appStateCopy.models)) {
            const node = model.nodes.find(n => n.id === nodeId);
            if (node) {
                targetModelId = model.id;
                const merged = { ...node.parameters, ...parameters };
                const updatedKey = Object.keys(parameters).find(k => k === 'solid_model' || k === 'burn_model' || k === 'product_model' || k === 'material_model' || k === 'preset' || k === 'composition' || k === 'charge_mass' || k === 'device' || k === 'precision') || Object.keys(parameters)[0];
                syncExplosiveParameters(node, merged, model, updatedKey);
                syncMPMMaterialParameters(node, merged, updatedKey);
                syncFEMObjectParameters(node, merged, updatedKey, model);
                syncQuantityRanges(node, parameters, merged);
                node.parameters = merged;
                syncCoupledHardwareParameters(model, node, updatedKey);
                syncFEMVoxelGridSize(model, node, parameters);
                console.log("[DEBUG] Node parameters updated in memory. New parameters:", node.parameters);
                
                if (parameters['refresh_rate'] !== undefined) {
                    const r = Number(parameters['refresh_rate']);
                    if (!isNaN(r) && r > 0) {
                        model.refresh_rate = r;
                        model.fps = StateManager.rateToFps(r);
                    }
                } else if (parameters['viewport_refresh_rate'] !== undefined) {
                    const r = Number(parameters['viewport_refresh_rate']);
                    if (!isNaN(r) && r > 0) {
                        model.refresh_rate = r;
                        model.fps = StateManager.rateToFps(r);
                    }
                } else if (parameters['fps'] !== undefined) {
                    const f = Number(parameters['fps']);
                    if (!isNaN(f) && f > 0) {
                        model.fps = f;
                        model.refresh_rate = Number((1.0 / f).toFixed(4));
                    }
                }
                
                if (node.type === 'Material') {
                    const dependentConns = model.connections.filter(c => c.fromNode === node.id && c.toPort === 'material');
                    dependentConns.forEach(c => {
                        const depNode = model.nodes.find(n => n.id === c.toNode);
                        if (depNode && (depNode.type === 'Charge1D' || depNode.type === 'Charge2D' || depNode.type === 'Charge3D')) {
                            syncExplosiveParameters(depNode, depNode.parameters, model, 'rho');
                        }
                    });
                }
                
                if (!NON_PHYSICAL_NODE_TYPES.has(node.type)) {
                    for (const key of Object.keys(parameters)) {
                        if (!DISPLAY_ONLY_KEYS.has(key) && !DYNAMIC_RUNTIME_KEYS.has(key)) {
                            isPhysicalChange = true;
                            break;
                        }
                    }
                }

                if (targetModelId && parameters['endtime'] !== undefined) {
                    const newEndTime = Number(parameters['endtime']);
                    if (!isNaN(newEndTime)) {
                        const currentSimTime = this.getModelSimTime(targetModelId) || 0;
                        const currentStatus = this.getModelStatus(targetModelId);

                        if (newEndTime > currentSimTime) {
                            if (newEndTime > 0) {
                                const newProgress = Math.min(99, Math.max(0, Math.floor((currentSimTime / newEndTime) * 100)));
                                this.setModelProgress(targetModelId, newProgress);
                            }
                            if (currentStatus === 'PAUSED') {
                                this.setModelStatus(targetModelId, 'PAUSED');
                            }
                        } else if (newEndTime <= currentSimTime && currentSimTime > 0) {
                            this.setModelProgress(targetModelId, 100);
                            if (currentStatus === 'RUNNING') {
                                this.setModelStatus(targetModelId, 'PAUSED');
                            }
                        }
                    }
                }
                
                found = true;
                break;
            }
        }

        if (found) {
            if (targetModelId && isPhysicalChange) {
                this.setModelStatus(targetModelId, 'UNINITIALIZED');
                this.setModelProgress(targetModelId, 0);
                this.invalidateDownstreamRemapModels(targetModelId);
            } else if (targetModelId && (parameters['endtime'] !== undefined || parameters['cfl'] !== undefined)) {
                this.invalidateDownstreamRemapModels(targetModelId);
            }
            const activeNode = this.getCurrentState()?.nodes.find(n => n.id === nodeId);
            if (activeNode?.type === 'TelemetryText') {
                this.reformatTelemetryTextNode(nodeId);
            }
            this.pushAppState(appStateCopy);
            this.notifyDerivedStatsChanged(targetModelId || undefined);
        } else {
            console.error("[DEBUG] Node NOT found for parameter update:", nodeId);
        }
    }

    updateNodeParametersInPlace(nodeId: string, parameters: Record<string, any>): void {
        if (nodeId.startsWith('virtual-viewport-')) {
            const mId = nodeId.substring('virtual-viewport-'.length);
            const targetM = this.appState.models[mId];
            if (targetM) {
                let vp = targetM.nodes.find(n => n.type === 'Telemetry3DViewport');
                if (!vp) {
                    this.healModelGraph(targetM);
                    vp = targetM.nodes.find(n => n.type === 'Telemetry3DViewport');
                }
                if (vp) {
                    nodeId = vp.id;
                }
            }
        }

        let found = false;
        let foundNode: any = null;
        let changed = false;
        let targetModelId: string | null = null;
        let isPhysicalChange = false;
        
        for (const model of Object.values(this.appState.models)) {
            const node = model.nodes.find(n => n.id === nodeId);
            if (node) {
                foundNode = node;
                targetModelId = model.id;
                const merged = { ...node.parameters, ...parameters };
                const updatedKey = Object.keys(parameters).find(k => k === 'solid_model' || k === 'burn_model' || k === 'product_model' || k === 'material_model' || k === 'preset' || k === 'composition' || k === 'charge_mass' || k === 'device' || k === 'precision') || Object.keys(parameters)[0];
                syncExplosiveParameters(node, merged, model, updatedKey);
                syncMPMMaterialParameters(node, merged, updatedKey);
                syncFEMObjectParameters(node, merged, updatedKey, model);
                syncQuantityRanges(node, parameters, merged);
                
                for (const [key, value] of Object.entries(merged)) {
                    if (node.parameters[key] !== value) {
                        node.parameters[key] = value;
                        changed = true;
                    }
                }
                for (const removedKey of ['base_preset', 'reference', 'test_method']) {
                    if (!(removedKey in merged) && removedKey in node.parameters) {
                        delete node.parameters[removedKey];
                        changed = true;
                    }
                }
                if (node.type === 'Material') {
                    // The material sync resets preset-settable physics keys that do not apply to the newly
                    // selected preset (deterministic preset application) - mirror those removals on the live node.
                    for (const existingKey of Object.keys(node.parameters)) {
                        if (!(existingKey in merged)) {
                            delete node.parameters[existingKey];
                            changed = true;
                        }
                    }
                }

                if (parameters['refresh_rate'] !== undefined) {
                    const r = Number(parameters['refresh_rate']);
                    if (!isNaN(r) && r > 0 && model.refresh_rate !== r) {
                        model.refresh_rate = r;
                        model.fps = StateManager.rateToFps(r);
                        changed = true;
                    }
                } else if (parameters['viewport_refresh_rate'] !== undefined) {
                    const r = Number(parameters['viewport_refresh_rate']);
                    if (!isNaN(r) && r > 0 && model.refresh_rate !== r) {
                        model.refresh_rate = r;
                        model.fps = StateManager.rateToFps(r);
                        changed = true;
                    }
                } else if (parameters['fps'] !== undefined) {
                    const f = Number(parameters['fps']);
                    if (!isNaN(f) && f > 0 && model.fps !== f) {
                        model.fps = f;
                        model.refresh_rate = Number((1.0 / f).toFixed(4));
                        changed = true;
                    }
                }

                if (!NON_PHYSICAL_NODE_TYPES.has(node.type)) {
                    for (const key of Object.keys(parameters)) {
                        if (!DISPLAY_ONLY_KEYS.has(key) && !DYNAMIC_RUNTIME_KEYS.has(key)) {
                            isPhysicalChange = true;
                            break;
                        }
                    }
                }

                if (targetModelId && parameters['endtime'] !== undefined) {
                    const newEndTime = Number(parameters['endtime']);
                    if (!isNaN(newEndTime)) {
                        const currentSimTime = this.getModelSimTime(targetModelId) || 0;
                        const currentStatus = this.getModelStatus(targetModelId);

                        if (newEndTime > currentSimTime) {
                            if (newEndTime > 0) {
                                const newProgress = Math.min(99, Math.max(0, Math.floor((currentSimTime / newEndTime) * 100)));
                                this.setModelProgress(targetModelId, newProgress);
                            }
                            if (currentStatus === 'PAUSED') {
                                this.setModelStatus(targetModelId, 'PAUSED');
                            }
                        } else if (newEndTime <= currentSimTime && currentSimTime > 0) {
                            this.setModelProgress(targetModelId, 100);
                            if (currentStatus === 'RUNNING') {
                                this.setModelStatus(targetModelId, 'PAUSED');
                            }
                        }
                    }
                }

                if (syncCoupledHardwareParameters(model, node, updatedKey)) {
                    changed = true;
                    if (updatedKey === 'device' || updatedKey === 'precision') {
                        isPhysicalChange = true;
                    }
                }
                const syncedFemPeers = syncFEMVoxelGridSize(model, node, parameters);
                if (syncedFemPeers.length > 0) {
                    changed = true;
                    isPhysicalChange = true;
                    for (const peerId of syncedFemPeers) {
                        const peerNode = model.nodes.find(n => n.id === peerId);
                        if (peerNode) {
                            this.notifyInPlaceParameterListeners(peerId, peerNode.parameters);
                        }
                    }
                }

                if (constrainAllSlices(model)) {
                    changed = true;
                }
                
                if (node.type === 'Material') {
                    const dependentConns = model.connections.filter(c => c.fromNode === node.id && c.toPort === 'material');
                    dependentConns.forEach(c => {
                        const depNode = model.nodes.find(n => n.id === c.toNode);
                        if (depNode && (depNode.type === 'Charge1D' || depNode.type === 'Charge2D' || depNode.type === 'Charge3D')) {
                            const oldRadius = depNode.parameters['charge_radius'];
                            syncExplosiveParameters(depNode, depNode.parameters, model, 'rho');
                            if (depNode.parameters['charge_radius'] !== oldRadius) {
                                changed = true;
                                isPhysicalChange = true;
                            }
                        }
                    });
                }
                
                found = true;
                break;
            }
        }

        if (found && changed) {
            if (targetModelId && isPhysicalChange) {
                this.setModelStatus(targetModelId, 'UNINITIALIZED');
                this.setModelProgress(targetModelId, 0);
                this.invalidateDownstreamRemapModels(targetModelId);
            } else if (targetModelId && (parameters['endtime'] !== undefined || parameters['cfl'] !== undefined)) {
                this.invalidateDownstreamRemapModels(targetModelId);
            }
            if (foundNode?.type === 'TelemetryText') {
                this.reformatTelemetryTextNode(nodeId);
            }
            this.saveWorkspaceDebounced();
            this.notifyInPlaceParameterListeners(nodeId, parameters);
            this.notifyDerivedStatsChanged(targetModelId || undefined);
        }
    }

    public reformatTelemetryTextNode(nodeId: string): void {
        const rawList = this.rawTelemetryStore.get(nodeId) || [];
        const state = this.getCurrentState();
        const node = state?.nodes.find(n => n.id === nodeId);
        if (!node) return;
        const newLogs: string[] = [];
        for (const item of rawList) {
            const line = this.formatTelemetry(item.data, item.modelId, node);
            if (line) newLogs.push(line);
        }
        const cap = Number(node.parameters?.buffer_capacity || 100);
        while (newLogs.length > cap) newLogs.shift();
        this.telemetryStore.set(nodeId, newLogs);
        this.notifyTelemetryUpdate(nodeId, newLogs);
    }

    toggleNodeDisplayMode(nodeId: string): void {
        const state = this.getCurrentState();
        if (!state) return;

        const node = state.nodes.find(n => n.id === nodeId);
        if (node) {
            const modes: ('compact' | 'normal' | 'expanded')[] = ['normal', 'expanded', 'compact'];
            const currentMode = (node.displayMode === 'full-panel' ? 'expanded' : node.displayMode) || 'expanded';
            const nextIndex = (modes.indexOf(currentMode) + 1) % modes.length;
            const nextMode = modes[nextIndex];
            node.displayMode = nextMode;

            if (node.type === 'TelemetryText' || node.type === 'TelemetryGraph' || node.type === 'TelemetryContour') {
                if (nextMode === 'compact') {
                    node.width = 180;
                    node.height = 40;
                } else if (nextMode === 'normal') {
                    node.width = node.type === 'TelemetryContour' ? 420 : 250;
                    if (node.type === 'TelemetryContour') {
                        node.height = 300;
                    } else {
                        node.height = node.type === 'TelemetryGraph' ? 150 : 130;
                    }
                } else if (nextMode === 'expanded') {
                    node.width = node.type === 'TelemetryContour' ? 420 : 350;
                    if (node.type === 'TelemetryContour') {
                        node.height = 300;
                    } else {
                        node.height = 220;
                    }
                }
            } else {
                delete node.width;
                delete node.height;
            }

            this.pushState(state);
        }
    }

    onStateChange(listener: (state: SimulationState) => void): void {
        this.listeners.push(listener);
    }

    offStateChange(listener: (state: SimulationState) => void): void {
        this.listeners = this.listeners.filter(l => l !== listener);
    }

    getStatus(): SimulationStatus {
        const activeWs = this.getActiveWorkspace();
        if (activeWs && activeWs.activeModelId) {
            return this.getModelStatus(activeWs.activeModelId);
        }
        return this.simulationStatus;
    }

    setStatus(status: SimulationStatus): void {
        if (this.simulationStatus !== status) {
            this.simulationStatus = status;
            this.notifyStatusListeners();
        }
    }

    onStatusChange(listener: (status: SimulationStatus) => void): void {
        this.statusListeners.push(listener);
    }

    offStatusChange(listener: (status: SimulationStatus) => void): void {
        this.statusListeners = this.statusListeners.filter(l => l !== listener);
    }

    onTelemetryUpdate(listener: (nodeId: string, data: any) => void): void {
        this.telemetryListeners.push(listener);
    }

    offTelemetryUpdate(listener: (nodeId: string, data: any) => void): void {
        this.telemetryListeners = this.telemetryListeners.filter(l => l !== listener);
    }

    onSelectionChange(listener: (nodeId: string | null) => void): void {
        this.selectionListeners.push(listener);
    }

    offSelectionChange(listener: (nodeId: string | null) => void): void {
        this.selectionListeners = this.selectionListeners.filter(l => l !== listener);
    }

    onInPlaceParameterChange(listener: (nodeId: string, parameters: Record<string, any>) => void): void {
        this.inPlaceParameterListeners.push(listener);
    }

    offInPlaceParameterChange(listener: (nodeId: string, parameters: Record<string, any>) => void): void {
        this.inPlaceParameterListeners = this.inPlaceParameterListeners.filter(l => l !== listener);
    }

    private notifyInPlaceParameterListeners(nodeId: string, parameters: Record<string, any>): void {
        this.inPlaceParameterListeners.forEach(l => {
            try { l(nodeId, parameters); } catch (e) { console.error(e); }
        });
    }

    onSliceSelectionChange(listener: (sliceIdx: number | null) => void): void {
        this.sliceSelectionListeners.push(listener);
    }

    offSliceSelectionChange(listener: (sliceIdx: number | null) => void): void {
        this.sliceSelectionListeners = this.sliceSelectionListeners.filter(l => l !== listener);
    }

    setSelectedNode(nodeId: string | null): void {
        if (this.selectedNodeId !== nodeId) {
            this.selectedNodeId = nodeId;
            this.setSelectedSliceIndex(null);
            this.setSelectedGaugeIndex(null);
            this.setSelectedFEMEntity(null);
            if (nodeId) {
                const allModels = this.getWorkspaceModels();
                const owningModel = allModels.find(m => m.nodes.some(n => n.id === nodeId));
                const ws = this.getActiveWorkspace();
                if (owningModel && ws && ws.activeModelId !== owningModel.id) {
                    this.setActiveModel(owningModel.id);
                }
            }
            this.selectionListeners.forEach(l => l(nodeId));
        }
    }

    setSelectedSliceIndex(sliceIdx: number | null): void {
        if (this.selectedSliceIndex !== sliceIdx) {
            this.selectedSliceIndex = sliceIdx;
            this.sliceSelectionListeners.forEach(l => l(sliceIdx));
        }
    }

    setSelectedGaugeIndex(gaugeIdx: number | null): void {
        if (this.selectedGaugeIndex !== gaugeIdx) {
            this.selectedGaugeIndex = gaugeIdx;
            this.gaugeSelectionListeners.forEach(l => l(gaugeIdx));
        }
    }

    onGaugeSelectionChange(listener: (gaugeIdx: number | null) => void): void {
        this.gaugeSelectionListeners.push(listener);
    }

    offGaugeSelectionChange(listener: (gaugeIdx: number | null) => void): void {
        this.gaugeSelectionListeners = this.gaugeSelectionListeners.filter(l => l !== listener);
    }

    setSelectedFEMEntity(entity: { type: 'part' | 'set' | 'bc' | 'contact'; id: number | string } | null): void {
        const same = (this.selectedFEMEntity === null && entity === null) ||
            (this.selectedFEMEntity !== null && entity !== null &&
             this.selectedFEMEntity.type === entity.type && this.selectedFEMEntity.id === entity.id);
        if (!same) {
            this.selectedFEMEntity = entity ? { ...entity } : null;
            this.femEntitySelectionListeners.forEach(l => l(this.selectedFEMEntity));
        }
    }

    getSelectedFEMEntity(): { type: 'part' | 'set' | 'bc' | 'contact'; id: number | string } | null {
        return this.selectedFEMEntity;
    }

    onFEMEntitySelectionChange(listener: (entity: { type: 'part' | 'set' | 'bc' | 'contact'; id: number | string } | null) => void): void {
        this.femEntitySelectionListeners.push(listener);
    }

    offFEMEntitySelectionChange(listener: (entity: { type: 'part' | 'set' | 'bc' | 'contact'; id: number | string } | null) => void): void {
        this.femEntitySelectionListeners = this.femEntitySelectionListeners.filter(l => l !== listener);
    }

    getSelectedNodeId(): string | null {
        return this.selectedNodeId;
    }

    getSelectedSliceIndex(): number | null {
        return this.selectedSliceIndex;
    }

    getSelectedGaugeIndex(): number | null {
        return this.selectedGaugeIndex;
    }

    onHoverChange(listener: (nodeId: string | null, sliceIdx: number | null) => void): void {
        this.hoverListeners.push(listener);
    }

    offHoverChange(listener: (nodeId: string | null, sliceIdx: number | null) => void): void {
        this.hoverListeners = this.hoverListeners.filter(l => l !== listener);
    }

    setHoveredNode(nodeId: string | null, sliceIdx: number | null = null): void {
        if (this.hoveredNodeId !== nodeId || this.hoveredSliceIndex !== sliceIdx) {
            this.hoveredNodeId = nodeId;
            this.hoveredSliceIndex = sliceIdx;
            this.hoverListeners.forEach(l => l(nodeId, sliceIdx));
        }
    }

    getHoveredNodeId(): string | null {
        return this.hoveredNodeId;
    }

    getHoveredSliceIndex(): number | null {
        return this.hoveredSliceIndex;
    }

    onFocusedViewportChange(listener: (viewportNodeId: string | null, panelId: string | null) => void): void {
        this.focusedViewportListeners.push(listener);
    }

    offFocusedViewportChange(listener: (viewportNodeId: string | null, panelId: string | null) => void): void {
        this.focusedViewportListeners = this.focusedViewportListeners.filter(l => l !== listener);
    }

    setFocusedViewport(viewportNodeId: string | null, panelId: string | null = null): void {
        if (this.focusedViewportNodeId !== viewportNodeId || this.focusedViewportPanelId !== panelId) {
            this.focusedViewportNodeId = viewportNodeId;
            this.focusedViewportPanelId = panelId;
            this.focusedViewportListeners.forEach(l => l(viewportNodeId, panelId));
        }
    }

    getFocusedViewportId(): string | null {
        return this.focusedViewportNodeId;
    }

    getFocusedViewportPanelId(): string | null {
        return this.focusedViewportPanelId;
    }

    public normalizeGaugesTelemetry(rawGh: any): any {
        if (!rawGh || typeof rawGh !== 'object') return null;

        let times: number[] = [];
        let values: Record<string, number[][]> = {};
        let list: any[] = [];

        if (Array.isArray(rawGh)) {
            list = rawGh;
            rawGh.forEach((item: any, idx: number) => {
                const gId = String(item?.id || item?.name || `G${idx + 1}`);
                if (item?.times && Array.isArray(item.times) && item.times.length > times.length) {
                    times = item.times;
                }
                if (item?.channel_values && Array.isArray(item.channel_values)) {
                    values[gId] = item.channel_values;
                    values[gId.toUpperCase()] = item.channel_values;
                    values[gId.toLowerCase()] = item.channel_values;
                    values[String(idx)] = item.channel_values;
                    values[`G${idx + 1}`] = item.channel_values;
                }
            });
        } else if (rawGh.values && typeof rawGh.values === 'object') {
            times = Array.isArray(rawGh.times)
                ? rawGh.times
                : (Array.isArray(rawGh.gauge_times) ? rawGh.gauge_times : []);
            values = { ...rawGh.values };
            Object.entries(rawGh.values).forEach(([id, chVals], idx) => {
                if (!Array.isArray(chVals)) return;
                list.push({
                    id: id,
                    channel_values: chVals,
                    times: times
                });
                values[id] = chVals as number[][];
                values[id.toUpperCase()] = chVals as number[][];
                values[id.toLowerCase()] = chVals as number[][];
                values[String(idx)] = chVals as number[][];
                if (!values['G' + (idx + 1)]) {
                    values['G' + (idx + 1)] = chVals as number[][];
                }
            });
        } else if (rawGh.gauges_history) {
            return this.normalizeGaugesTelemetry(rawGh.gauges_history);
        }

        // Fallback: if channel samples exist but `times` was omitted, synthesize sample indices so curves still render
        if (times.length === 0 && list.length > 0) {
            const firstCh = Array.isArray(list[0]?.channel_values?.[0]) ? list[0].channel_values[0] : [];
            if (firstCh.length > 0) {
                times = firstCh.map((_: any, i: number) => i);
            }
        }

        const normalized: any = {
            solverTracked: true,
            times: times,
            gauge_times: times,
            values: values,
            gauges_history: list
        };

        // Populate array indexing directly on the object for array-based consumers
        list.forEach((item, idx) => {
            normalized[idx] = item;
            if (item.id) {
                normalized[item.id] = item;
            }
        });
        normalized.length = list.length;

        return normalized;
    }

    getTelemetry(nodeId: string): any {
        let val = this.telemetryStore.get(nodeId);
        if (!val && nodeId.endsWith("-binary")) {
            const baseId = nodeId.slice(0, -7);
            const raw = this.telemetryStore.get(baseId);
            if (raw instanceof ArrayBuffer) {
                val = raw;
            }
        }
        if (!val) {
            for (const m of this.getAllModels()) {
                const node = m.nodes.find(n => n.id === nodeId);
                if (node && (node.type === 'VirtualGauges' || node.type === 'VirtualGauges3D')) {
                    val = this.telemetryStore.get(m.id + "-gauges");
                    if (val) break;
                }
            }
        }
        return val;
    }

    public setBinaryTelemetry(nodeId: string, buffer: ArrayBuffer, modelId?: string): void {
        if (buffer.byteLength >= 4) {
            const magic = new DataView(buffer).getUint32(0, true);
            if (magic === 0x4d504d33 || magic === 0x50545033 || magic === 0x43494c53) {
                return;
            }
        }
        this.telemetryStore.set(nodeId + "-binary", buffer);
        this.telemetryStore.set(nodeId, buffer);
        if (modelId) {
            this.telemetryStore.set(modelId + "-binary", buffer);
        }
    }

    public getLatestFEMBuffer(modelId?: string): ArrayBuffer | null {
        if (modelId) {
            const b = this.telemetryStore.get(modelId + "-fem-mesh");
            if (b instanceof ArrayBuffer && b.byteLength >= 24) return b;
        }
        const bLatest = this.telemetryStore.get("latest-fem-mesh");
        if (bLatest instanceof ArrayBuffer && bLatest.byteLength >= 24) return bLatest;

        const pb = (window as any).playbackBuffer;
        if (pb && typeof pb.getLatestFEMBuffer === 'function') {
            const pbBuf = pb.getLatestFEMBuffer(modelId);
            if (pbBuf instanceof ArrayBuffer && pbBuf.byteLength >= 24) return pbBuf;
        }
        return null;
    }

    addPendingSteps(steps: number): void {
        this.pendingSteps += steps;
    }

    getPendingSteps(): number {
        return this.pendingSteps;
    }

    clearPendingSteps(): void {
        this.pendingSteps = 0;
    }

    private notifyStatusListeners(): void {
        this.statusListeners.forEach(listener => listener(this.simulationStatus));
    }

    private notifyTelemetryUpdate(nodeId: string, data: any): void {
        this.telemetryListeners.forEach(listener => listener(nodeId, data));
    }

    public getLatestMetric(nodeId: string): { data: any; modelId?: string } | null {
        return this.latestMetricStore.get(nodeId) || null;
    }

    public formatTelemetryCard(data: any, modelId?: string, textNode?: Node | null): string {
        const step = data.step ?? (data.fem_step ?? this.getModelStep(modelId));
        const timeVal = Number(data.time ?? 0);
        const timeStr = timeVal.toExponential(4);
        const dtVal = data.dt !== undefined ? Number(data.dt) : (this.getModelDt(modelId) || 0);
        const dtStr = dtVal > 0 ? dtVal.toExponential(3) : '---';
        const timestamp = new Date().toLocaleTimeString();

        const timing = this.getModelTelemetryTiming(modelId);
        const stepDelta = Math.max(1, timing.stepDelta);

        const physMs = timing.smoothedComputeMs !== undefined && timing.smoothedComputeMs > 0
            ? timing.smoothedComputeMs
            : Number(data.compute_ms || 0);
        const ioMs = timing.smoothedIoMs !== undefined
            ? timing.smoothedIoMs
            : Number(data.io_ms || 0);
        const commsMs = timing.smoothedCommsMs !== undefined
            ? timing.smoothedCommsMs
            : Number(data.comms_ms || 0);
        const commsPerStep = commsMs / stepDelta;
        const totalMs = physMs + ioMs + commsPerStep;

        const physStr = physMs >= 100 ? physMs.toFixed(0) : physMs.toFixed(1);
        const ioStr = ioMs >= 100 ? ioMs.toFixed(0) : ioMs.toFixed(1);
        const commsStr = commsPerStep >= 100 ? commsPerStep.toFixed(0) : commsPerStep.toFixed(1);

        const throughputVal = timing.smoothedThroughput > 0
            ? Math.round(timing.smoothedThroughput)
            : (totalMs > 0 ? Math.round(1000 / totalMs) : 0);
        const throughputStr = throughputVal > 0 ? `${throughputVal} step/s` : '--';

        const ramStr = Number(data?.ram_mb) > 0 ? (data.ram_mb >= 1024 ? (data.ram_mb / 1024).toFixed(1) + 'G' : Math.round(data.ram_mb) + 'M') : '--';
        const vramStr = Number(data?.vram_mb) > 0 ? (data.vram_mb >= 1024 ? (data.vram_mb / 1024).toFixed(1) + 'G' : Math.round(data.vram_mb) + 'M') : '--';
        const wallStr = data.wallclock !== undefined ? `${Number(data.wallclock).toFixed(2)}s` : '--';

        const line1 = `┌── STEP ${String(step).padEnd(6)} ── Time: ${timeStr} s ── (dt: ${dtStr} s) ─── ${timestamp} ──┐`;
        const innerLen = line1.length - 2;
        const line2 = `│  TIMING:   Phys: ${(physStr + 'ms').padEnd(8)} │ IO: ${(ioStr + 'ms').padEnd(8)} │ Read: ${(commsStr + 'ms').padEnd(8)} │ Total: ${totalMs.toFixed(1)}ms (${throughputStr})`.padEnd(innerLen + 1) + '│';
        const line3 = `│  HARDWARE: Host RAM: ${ramStr.padEnd(8)} │ GPU VRAM: ${vramStr.padEnd(8)} │ Wallclock: ${wallStr}`.padEnd(innerLen + 1) + '│';
        const line4 = `└` + '─'.repeat(innerLen) + `┘`;

        return `${line1}\n${line2}\n${line3}\n${line4}`;
    }

    public formatTelemetryPage(data: any, modelId?: string, textNode?: Node | null): string {
        const model = modelId ? this.getModel(modelId) : this.getActiveModel();
        const modelName = model?.name || 'Model';
        const step = data?.step ?? (data?.fem_step ?? this.getModelStep(modelId));
        const timeVal = Number(data?.time ?? 0);
        const timeStr = timeVal.toExponential(4);
        const dtVal = data?.dt !== undefined ? Number(data.dt) : (this.getModelDt(modelId) || 0);
        const dtStr = dtVal > 0 ? dtVal.toExponential(3) + ' s' : '--';
        const status = (model ? this.getModelStatus(model.id) : 'READY') || 'READY';

        const timing = this.getModelTelemetryTiming(modelId);
        const stepDelta = Math.max(1, timing.stepDelta);

        const physMs = timing.smoothedComputeMs !== undefined && timing.smoothedComputeMs > 0
            ? timing.smoothedComputeMs
            : Number(data?.compute_ms ?? 0);
        const ioMs = timing.smoothedIoMs !== undefined
            ? timing.smoothedIoMs
            : Number(data?.io_ms ?? 0);
        const commsMs = timing.smoothedCommsMs !== undefined
            ? timing.smoothedCommsMs
            : Number(data?.comms_ms ?? 0);
        const commsPerStep = commsMs / stepDelta;
        const totalMs = physMs + ioMs + commsPerStep;

        const throughputVal = timing.smoothedThroughput > 0
            ? Math.round(timing.smoothedThroughput)
            : (totalMs > 0 ? Math.round(1000 / totalMs) : 0);
        const throughput = throughputVal > 0 ? `${throughputVal} step/s` : '--';

        const makeBar = (val: number, total: number, width: number = 16): string => {
            if (total <= 0 || val <= 0) return '░'.repeat(width);
            const ratio = Math.min(1, Math.max(0, val / total));
            const filled = Math.round(ratio * width);
            return '█'.repeat(filled) + '░'.repeat(Math.max(0, width - filled));
        };

        const physPct = totalMs > 0 ? ((physMs / totalMs) * 100).toFixed(1) : '0.0';
        const ioPct = totalMs > 0 ? ((ioMs / totalMs) * 100).toFixed(1) : '0.0';
        const commsPct = totalMs > 0 ? ((commsPerStep / totalMs) * 100).toFixed(1) : '0.0';

        const lastVtkMs = timing.lastVtkMs ?? Number(data?.last_vtk_ms ?? 0);
        const lastVtkStep = timing.lastVtkStep ?? Number(data?.last_vtk_step ?? 0);
        const vtkBurstStr = lastVtkMs > 0
            ? `(Last VTK: ${lastVtkMs >= 100 ? lastVtkMs.toFixed(0) : lastVtkMs.toFixed(1)} ms @ st${lastVtkStep})`
            : '';

        const cumComputeS = timing.cumComputeS ?? Number(data?.cum_compute_s ?? 0);
        const cumIoS = timing.cumIoS ?? Number(data?.cum_io_s ?? 0);
        const cumCommsS = timing.cumCommsS ?? Number(data?.cum_comms_s ?? 0);
        const cumTotalS = cumComputeS + cumIoS + cumCommsS;
        const cumPhysPct = cumTotalS > 0 ? ((cumComputeS / cumTotalS) * 100).toFixed(1) : '0.0';
        const cumIoPct = cumTotalS > 0 ? ((cumIoS / cumTotalS) * 100).toFixed(1) : '0.0';
        const cumCommsPct = cumTotalS > 0 ? ((cumCommsS / cumTotalS) * 100).toFixed(1) : '0.0';

        const ramMb = Number(data?.ram_mb ?? 0);
        const vramMb = Number(data?.vram_mb ?? 0);

        const solverNode = model?.nodes.find(n => n.type === 'CFDSolver' || n.type === 'CFDSolver2D' || n.type === 'CFDSolver3D' || n.type === 'MPMDomain2D' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FEMDomain3D' || n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D');
        const devParam = solverNode?.parameters?.device;
        const isCuda = devParam === 'cuda' || devParam === 'GPU' || devParam === 'gpu' || (devParam === undefined && solverNode !== undefined);

        const ramStr = ramMb >= 1024 ? (ramMb / 1024).toFixed(2) + ' GB' : (ramMb > 0 ? Math.round(ramMb) + ' MB' : '--');
        const vramStr = vramMb >= 1024 ? (vramMb / 1024).toFixed(2) + ' GB' : (vramMb > 0 ? Math.round(vramMb) + ' MB' : (isCuda ? '--' : 'N/A (CPU)'));

        const wallVal = data?.wallclock !== undefined ? Number(data.wallclock) : 0;
        const mins = Math.floor(wallVal / 60);
        const secs = (wallVal % 60).toFixed(2);
        const wallStr = `${String(mins).padStart(2, '0')}:${Number(secs) < 10 ? '0' : ''}${secs}`;

        const deviceStr = (devParam === 'cuda' ? 'CUDA (GPU)' : (devParam === 'cpu' ? 'CPU' : (isCuda ? 'CUDA (GPU)' : 'Auto'))) + ` [${solverNode?.parameters?.precision || 'single'}]`;

        const W = 68;
        const padLine = (content: string) => `│ ${content.padEnd(W - 4)} │`;

        const lines = [
            `┌─ SIMULATION STATE ` + '─'.repeat(W - 21) + `┐`,
            padLine(`Model: ${modelName.padEnd(20)} Status: ${status} (${deviceStr})`),
            padLine(`Step: ${String(step).padEnd(10)} Sim Time: ${timeStr} s       dt: ${dtStr}`),
            padLine(`Throughput: ${throughput.padEnd(14)} Wallclock: ${wallStr}`),
            `├─ PHASE TIMING (Amortized per step) ` + '─'.repeat(W - 38) + `┤`,
            padLine(`Physics Kernel:     ${physMs.toFixed(1).padStart(5)} ms (${physPct.padStart(5)}%) [${makeBar(physMs, totalMs, 14)}]`),
            padLine(`File / Disk I/O:    ${ioMs.toFixed(1).padStart(5)} ms (${ioPct.padStart(5)}%) [${makeBar(ioMs, totalMs, 14)}]`),
            padLine(stepDelta > 1
                ? `Telemetry Readback: ${commsPerStep.toFixed(1).padStart(5)} ms (${commsPct.padStart(5)}%) [${makeBar(commsPerStep, totalMs, 14)}] /${stepDelta}st`
                : `Telemetry Readback: ${commsPerStep.toFixed(1).padStart(5)} ms (${commsPct.padStart(5)}%) [${makeBar(commsPerStep, totalMs, 14)}]`),
            padLine(vtkBurstStr.length > 0
                ? `Total Step Latency: ${totalMs.toFixed(1).padStart(5)} ms   ${vtkBurstStr}`
                : `Total Step Latency: ${totalMs.toFixed(1).padStart(5)} ms`),
            `├─ CUMULATIVE RUNTIME PROFILE ` + '─'.repeat(W - 31) + `┤`,
            padLine(`Phys: ${cumPhysPct}% │ IO: ${cumIoPct}% │ Read: ${cumCommsPct}% (${cumTotalS.toFixed(2)}s total)`),
            `├─ HARDWARE & MEMORY ` + '─'.repeat(W - 22) + `┤`,
            padLine(`Host System RAM:   ${ramStr.padEnd(12)} (RSS Process Memory)`),
            padLine(`Device GPU VRAM:   ${vramStr.padEnd(12)} (Allocated Context Memory)`),
            `└` + '─'.repeat(W - 2) + `┘`
        ];

        return lines.join('\n');
    }

    public formatTelemetry(data: any, modelId?: string, textNode?: Node | null): string | null {
        const timestamp = new Date().toLocaleTimeString();

        if (data instanceof ArrayBuffer) {
            return `[${timestamp}] [BINARY] ArrayBuffer(${data.byteLength})`;
        }

        const currentStep = this.getModelStep(modelId);
        const filterLevel = textNode?.parameters?.filter_level || 'All';

        if (typeof data === 'string') {
            if (data.startsWith('{')) {
                try {
                    const parsed = JSON.parse(data);
                    return this.formatTelemetry(parsed, modelId, textNode);
                } catch (e) {
                    // Fallthrough to string formatting
                }
            }
            if (filterLevel === 'Metrics Only') return null;
            if (data.includes('Step ') || data.includes('step ') || data.includes('STEP ')) {
                return `[${timestamp}] [TEXT] ${data}`;
            }
            return `[${timestamp}] [TEXT] [Step ${currentStep}] ${data}`;
        }

        if (typeof data === 'object' && data !== null) {
            let step = data.step !== undefined ? data.step : (data.fem_step !== undefined ? data.fem_step : currentStep);
            if (step <= 0 && currentStep > 0) {
                step = currentStep;
            }
            if (step > 0 && modelId) {
                this.setModelStep(modelId, step);

                const now = performance.now();
                let timing = this.modelTelemetryTiming.get(modelId);
                if (timing) {
                    if (step > timing.lastStep && now > timing.lastTimeMs) {
                        const stepDelta = step - timing.lastStep;
                        const elapsedSec = (now - timing.lastTimeMs) / 1000.0;
                        if (elapsedSec > 0) {
                            const instantThroughput = stepDelta / elapsedSec;
                            timing.smoothedThroughput = timing.smoothedThroughput > 0
                                ? (0.7 * timing.smoothedThroughput + 0.3 * instantThroughput)
                                : instantThroughput;
                        }
                        timing.stepDelta = Math.max(1, stepDelta);
                        timing.lastStep = step;
                        timing.lastTimeMs = now;
                    }
                } else {
                    timing = { lastStep: step, lastTimeMs: now, stepDelta: 1, smoothedThroughput: 0 };
                    this.modelTelemetryTiming.set(modelId, timing);
                }

                if (data.compute_ms !== undefined) {
                    const cMs = Number(data.compute_ms);
                    timing.smoothedComputeMs = (timing.smoothedComputeMs !== undefined && timing.smoothedComputeMs > 0)
                        ? (0.85 * timing.smoothedComputeMs + 0.15 * cMs)
                        : cMs;
                }
                if (data.io_ms !== undefined) {
                    const iMs = Number(data.io_ms);
                    timing.smoothedIoMs = (timing.smoothedIoMs !== undefined)
                        ? (0.85 * timing.smoothedIoMs + 0.15 * iMs)
                        : iMs;
                }
                if (data.comms_ms !== undefined) {
                    const cmMs = Number(data.comms_ms);
                    timing.smoothedCommsMs = (timing.smoothedCommsMs !== undefined)
                        ? (0.85 * timing.smoothedCommsMs + 0.15 * cmMs)
                        : cmMs;
                }
                if (data.last_vtk_ms !== undefined) {
                    timing.lastVtkMs = Number(data.last_vtk_ms);
                }
                if (data.last_vtk_step !== undefined) {
                    timing.lastVtkStep = Number(data.last_vtk_step);
                }
                if (data.cum_compute_s !== undefined) {
                    timing.cumComputeS = Number(data.cum_compute_s);
                }
                if (data.cum_io_s !== undefined) {
                    timing.cumIoS = Number(data.cum_io_s);
                }
                if (data.cum_comms_s !== undefined) {
                    timing.cumCommsS = Number(data.cum_comms_s);
                }
            }
            if (data.time !== undefined && modelId) {
                this.setModelSimTime(modelId, Number(data.time));
            }
            if (data.dt !== undefined && modelId) {
                this.setModelDt(modelId, Number(data.dt));
            }

            const isMetric = (data.type === 'TELEMETRY' || data.type === 'TELEMETRY_2D' || data.type === 'TELEMETRY_3D' || data.type === 'TELEMETRY_MPM_2D' || data.type === 'TELEMETRY_FEM_3D');

            if (isMetric) {
                if (filterLevel === 'Logs Only') return null;

                const params = textNode?.parameters || {};
                const streamLayout = params.stream_layout || 'Columnar (Fixed-Width)';

                if (streamLayout === 'Multi-Line Cards') {
                    return this.formatTelemetryCard(data, modelId, textNode);
                }

                if (streamLayout === 'Live Page (In-Place)') {
                    return this.formatTelemetryPage(data, modelId, textNode);
                }

                const timing = this.getModelTelemetryTiming(modelId);
                const stepDelta = Math.max(1, timing.stepDelta);

                if (streamLayout === 'Dual-Deck (Page + Log)') {
                    const physVal = timing.smoothedComputeMs !== undefined && timing.smoothedComputeMs > 0
                        ? timing.smoothedComputeMs
                        : Number(data.compute_ms ?? 0);
                    const physStr = data.compute_ms !== undefined ? `${physVal.toFixed(1)}ms` : '--';
                    const vramStr = Number(data.vram_mb) > 0 ? (data.vram_mb >= 1024 ? (data.vram_mb / 1024).toFixed(1) + 'G' : Math.round(data.vram_mb) + 'M') : '--';
                    return `[${timestamp}] [STEP ${step}] Time: ${Number(data.time ?? 0).toExponential(4)}s, dt: ${data.dt !== undefined ? Number(data.dt).toExponential(3) + 's' : '--'}, Phys: ${physStr}, VRAM: ${vramStr}`;
                }

                if (streamLayout === 'Standard Log') {
                    const tag = data.type === 'TELEMETRY_2D' ? 'CFD' : (data.type === 'TELEMETRY_3D' ? '3D' : (data.type === 'TELEMETRY_MPM_2D' ? 'MPM' : (data.type === 'TELEMETRY_FEM_3D' ? 'FEM' : 'SOLVER')));
                    const wcStr = data.wallclock !== undefined ? `, Wallclock: ${Number(data.wallclock).toFixed(4)}s` : '';
                    const dtStr = data.dt !== undefined ? `, dt: ${Number(data.dt).toExponential(6)}s` : '';
                    return `[${timestamp}] [${tag}] Time: ${Number(data.time ?? 0).toExponential(6)}, Step: ${step}${dtStr}${wcStr}`;
                }

                // Columnar formatting
                const showDt = params.show_dt ?? true;
                const showBreakdown = params.show_timing_breakdown ?? true;
                const showMemory = params.show_memory ?? true;
                const showWall = params.show_wallclock ?? true;
                const tsMode = params.timestamp_mode || 'None';

                let cols: string[] = [];
                if (tsMode === 'Clock') {
                    cols.push(timestamp);
                } else if (tsMode === 'Relative') {
                    cols.push(`+${(performance.now() / 1000).toFixed(2)}s`);
                }

                const physVal = timing.smoothedComputeMs !== undefined && timing.smoothedComputeMs > 0
                    ? timing.smoothedComputeMs
                    : Number(data.compute_ms ?? 0);
                const ioVal = timing.smoothedIoMs !== undefined
                    ? timing.smoothedIoMs
                    : Number(data.io_ms ?? 0);
                const commsMs = timing.smoothedCommsMs !== undefined
                    ? timing.smoothedCommsMs
                    : Number(data.comms_ms ?? 0);
                const commsVal = commsMs / stepDelta;

                if (streamLayout === 'Ultra-Compact') {
                    cols.push(String(step).padStart(6));
                    cols.push(Number(data.time ?? 0).toExponential(2).padStart(8));
                    if (showDt) cols.push((data.dt !== undefined ? Number(data.dt).toExponential(2) : '   ---  ').padStart(8));
                    if (showBreakdown) {
                        const physStr = data.compute_ms !== undefined ? (physVal >= 100 ? physVal.toFixed(0) : physVal.toFixed(1)) + 'm' : '  --  ';
                        const ioStr = data.io_ms !== undefined ? (ioVal >= 100 ? ioVal.toFixed(0) : ioVal.toFixed(1)) + 'm' : '  --  ';
                        cols.push(physStr.padStart(6), ioStr.padStart(6));
                    }
                    if (showMemory) {
                        const vramStr = Number(data.vram_mb) > 0 ? (data.vram_mb >= 1024 ? (data.vram_mb / 1024).toFixed(1) + 'G' : Math.round(data.vram_mb) + 'M') : '  --  ';
                        cols.push(vramStr.padStart(6));
                    }
                    return cols.join(' │ ');
                }

                // Standard Columnar (Fixed-Width)
                cols.push(String(step).padStart(6));
                cols.push(Number(data.time ?? 0).toExponential(3).padStart(10));
                if (showDt) cols.push((data.dt !== undefined ? Number(data.dt).toExponential(2) : '   ---  ').padStart(9));
                if (showBreakdown) {
                    const physStr = data.compute_ms !== undefined ? (physVal >= 100 ? physVal.toFixed(0) : physVal.toFixed(1)) + 'm' : '  --  ';
                    const ioStr = data.io_ms !== undefined ? (ioVal >= 100 ? ioVal.toFixed(0) : ioVal.toFixed(1)) + 'm' : '  --  ';
                    const commsStr = data.comms_ms !== undefined ? (commsVal >= 100 ? commsVal.toFixed(0) : commsVal.toFixed(1)) + 'm' : '  --  ';
                    cols.push(physStr.padStart(6), ioStr.padStart(6), commsStr.padStart(6));
                }
                if (showMemory) {
                    const ramStr = Number(data.ram_mb) > 0 ? (data.ram_mb >= 1024 ? (data.ram_mb / 1024).toFixed(1) + 'G' : Math.round(data.ram_mb) + 'M') : '  --  ';
                    const vramStr = Number(data.vram_mb) > 0 ? (data.vram_mb >= 1024 ? (data.vram_mb / 1024).toFixed(1) + 'G' : Math.round(data.vram_mb) + 'M') : '  --  ';
                    cols.push(ramStr.padStart(6), vramStr.padStart(6));
                }
                if (showWall) {
                    const wallStr = data.wallclock !== undefined ? (Number(data.wallclock).toFixed(2) + 's') : '   --  ';
                    cols.push(wallStr.padStart(7));
                }
                return cols.join(' │ ');
            }

            if (data.type === 'log') {
                if (filterLevel === 'Metrics Only') return null;
                const level = data.level || 'INFO';
                const scope = data.scope ? `[${data.scope}] ` : '';
                const msg = data.message || '';
                const hasStepInMsg = msg.includes('Step ') || msg.includes('step ') || msg.includes('STEP ');
                const stepStr = (!hasStepInMsg && step > 0) ? `[Step ${step}] ` : '';
                const timeStr = data.time !== undefined ? `[t=${Number(data.time).toExponential(4)}s] ` : '';
                const tsMode = textNode?.parameters?.timestamp_mode || 'None';
                const tsStr = (tsMode !== 'None') ? `[${timestamp}] ` : '';
                return `${tsStr}[${level}] ${scope}${stepStr}${timeStr}${msg}`;
            }

            if (data.type === 'progress' || data.type === 'progress_2d' || data.command === 'PROGRESS') {
                const percent = data.percent !== undefined ? data.percent : (data.value || 0);
                const wcStr = data.wallclock !== undefined ? `, Wallclock: ${Number(data.wallclock).toFixed(4)}s` : '';
                return `[${timestamp}] [PROGRESS] ${percent}% complete, Step: ${step}${wcStr}`;
            }

            if (data.type === 'resource_pulse') {
                const cpuVal = data.cpu ?? data.metrics?.cpu ?? 0;
                const ramVal = data.ram_alloc ? (data.ram_alloc / (1024 * 1024)).toFixed(0) + 'MB' : (data.metrics?.ram !== undefined ? data.metrics.ram.toFixed(1) + '%' : '0MB');
                const vramVal = data.vram_blastdaemon ? (data.vram_blastdaemon / (1024 * 1024)).toFixed(0) + 'MB' : (data.vram_alloc ? (data.vram_alloc / (1024 * 1024)).toFixed(0) + 'MB' : '0MB');
                return `[${timestamp}] [RESOURCES] CPU: ${Number(cpuVal).toFixed(1)}%, RAM: ${ramVal}, VRAM: ${vramVal}`;
            }

            return `[${timestamp}] [JSON] ${JSON.stringify(data, null, 2)}`;
        }

        return `[${timestamp}] [DATA] [Step ${currentStep}] ${String(data)}`;
    }

    pushTelemetry(nodeIdOrData: any, optionalData?: any, modelId?: string): void {
        let nodeId: string | null = null;
        let data: any = null;

        const state = this.getCurrentState();
        if (!state) return;

        const model = modelId ? this.appState.models[modelId] : null;
        const nodes = model ? model.nodes : state.nodes;
        const connections = model ? model.connections : state.connections;

        if (typeof nodeIdOrData === 'string' && optionalData !== undefined) {
            nodeId = nodeIdOrData;
            data = optionalData;
        } else if (typeof nodeIdOrData === 'string') {
            const solverNode = nodes.find(n => n.type === 'CFDSolver' || n.type === 'CFDSolver2D' || n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain' || n.type === 'MPMDomain2D' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' || n.type === 'FEMDomain3D' || n.type === 'FEMFSICoupler3D');
            if (!solverNode) return;
            nodeId = solverNode.id;
            data = nodeIdOrData;
        } else {
            const solverNode = nodes.find(n => n.id === 'node-solver') || nodes.find(n => n.type === 'CFDSolver' || n.type === 'CFDSolver2D' || n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain' || n.type === 'MPMDomain2D' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' || n.type === 'FEMDomain3D' || n.type === 'FEMFSICoupler3D');
            if (!solverNode) return;
            nodeId = solverNode.id;
            data = nodeIdOrData;
        }

        if (!nodeId) return;

        if (data && !(data instanceof ArrayBuffer) && typeof data === 'object') {
            const ms = data.mpm_stats || data;
            const livePts = Number(ms.active_particles ?? ms.mpm_active_particles ?? ms.num_particles ?? 0);
            const compSoA = Number(ms.vram_soa_mb ?? 0);
            const compGrid = Number(ms.vram_grid_mb ?? 0);
            const compDfgs = Number(ms.vram_dfgs_mb ?? 0);
            const compMat = Number(ms.vram_mat_grid_mb ?? 0);
            const reportedTotal = Number(ms.vram_total_mb ?? 0);
            const liveVramTotal = reportedTotal > 0 ? reportedTotal : (compSoA + compGrid + compDfgs + compMat);
            if (livePts > 0 || compSoA > 0) {
                const targetModelId = modelId || (typeof data.modelId === 'string' ? data.modelId : undefined) || this.getActiveWorkspace()?.activeModelId || Object.keys(this.appState.models)[0];
                if (targetModelId) {
                    this.setLiveMPMStats(targetModelId, {
                        activeParticles: livePts > 0 ? Math.round(livePts) : (this.modelLiveMPMStats.get(targetModelId)?.activeParticles ?? 0),
                        vramTotalMB: liveVramTotal,
                        vramSoAMB: compSoA,
                        vramGridMB: compGrid,
                        vramDfgsMB: compDfgs,
                        vramMatGridMB: compMat,
                        activeTiles: Number(ms.active_tiles ?? 0),
                        dfgsTiles: Number(ms.dfgs_tiles ?? 0),
                        updatedAt: Date.now()
                    });
                }
            }
        }

        if (data && !(data instanceof ArrayBuffer) && data.gauges_history) {
            const normalizedGauges = this.normalizeGaugesTelemetry(data.gauges_history);
            data.gauges_history = normalizedGauges;
            if (normalizedGauges) {
                if (modelId) {
                    this.telemetryStore.set(modelId + "-gauges", normalizedGauges);
                    this.notifyTelemetryUpdate(modelId + "-gauges", normalizedGauges);
                }
                nodes.forEach(vg => {
                    if (vg.type === 'VirtualGauges' || vg.type === 'VirtualGauges3D') {
                        this.telemetryStore.set(vg.id, normalizedGauges);
                        this.notifyTelemetryUpdate(vg.id, normalizedGauges);
                    }
                });
            }
        }

        const targetNode = nodes.find(n => n.id === nodeId);
        let telemetryToStore = data;
        if ((targetNode?.type === 'TelemetryText' || targetNode?.type === 'CFDSolver' || targetNode?.type === 'CFDSolver2D' || targetNode?.type === 'CFDSolver3D' || targetNode?.type === 'MarineHarbourDomain' || targetNode?.type === 'MPMDomain2D' || targetNode?.type === 'MPMDomain3D' || targetNode?.type === 'SPHDomain3D' || targetNode?.type === 'FSICoupler2D' || targetNode?.type === 'FSICoupler3D' || targetNode?.type === 'FEMDomain3D' || targetNode?.type === 'FEMFSICoupler3D') && !(data instanceof ArrayBuffer)) {
            if (data && typeof data === 'object' && (data.type === 'progress' || data.type === 'progress_2d' || data.type === 'resource_pulse')) {
                 // Skip
            } else {
                let log = this.telemetryStore.get(nodeId);
                if (!Array.isArray(log)) log = [];
                log.push(this.formatTelemetry(data, modelId));
                if (log.length > 100) log.shift();
                telemetryToStore = log;
            }
        }

        if (data instanceof ArrayBuffer && data.byteLength >= 4) {
            const magic = new DataView(data).getUint32(0, true);
            if (magic === 0x4d504d33 || magic === 0x50545033 || magic === 0x43494c53) {
                return;
            }
        }

        this.telemetryStore.set(nodeId, telemetryToStore);
        if (data instanceof ArrayBuffer) {
            this.telemetryStore.set(nodeId + "-binary", data);
            if (modelId) {
                this.telemetryStore.set(modelId + "-binary", data);
            }
        }
        this.notifyTelemetryUpdate(nodeId, telemetryToStore);

        const telemetryConnections = connections.filter(e => e.fromNode === nodeId);
        const updatedNodeIds = new Set<string>();

        telemetryConnections.forEach(connection => {
            const connectedNode = nodes.find(n => n.id === connection.toNode);
            if (connectedNode) {
                updatedNodeIds.add(connectedNode.id);
                if (connectedNode.type === 'TelemetryGraph') {
                    const is3DBuf = data instanceof ArrayBuffer && data.byteLength >= 4 && (() => {
                        const m = new DataView(data).getUint32(0, true);
                        return m === 0x46454d33 || m === 0x4d504d33 || m === 0x50545033 || m === 0x43494c53 || m === 0x4253544c || m === 0x424f4253;
                    })();
                    if ((data instanceof ArrayBuffer && !is3DBuf) || (data && (data.type === 'TELEMETRY' || data.type === 'TELEMETRY_2D' || data.type === 'TELEMETRY_3D' || data.type === 'TELEMETRY_MPM_2D' || data.type === 'TELEMETRY_FEM_3D'))) {
                         this.telemetryStore.set(connectedNode.id, data);
                         this.notifyTelemetryUpdate(connectedNode.id, data);
                    }
                } else if (connectedNode.type === 'VirtualGauges' || connectedNode.type === 'VirtualGauges3D') {
                    // Already stored and notified for all VirtualGauges/VirtualGauges3D nodes in the model above
                } else if (connectedNode.type === 'TelemetryContour' || connectedNode.type === 'Telemetry3DViewport') {
                    if (data instanceof ArrayBuffer || (data && (data.type === 'TELEMETRY_3D' || data.type === 'TELEMETRY_2D' || data.type === 'TELEMETRY_MPM_2D' || data.type === 'TELEMETRY_FEM_3D'))) {
                         this.telemetryStore.set(connectedNode.id, data);
                         if (data && (data.type === 'TELEMETRY_3D' || data.type === 'TELEMETRY_FEM_3D')) {
                             this.telemetryStore.set(connectedNode.id + "-config-3d", data);
                             if (modelId) {
                                 this.telemetryStore.set(modelId + "-config-3d", data);
                             }
                         }
                         this.notifyTelemetryUpdate(connectedNode.id, data);
                    }
                } else if (connectedNode.type === 'TelemetryText') {
                    if (data instanceof ArrayBuffer) return;
                    if (data && typeof data === 'object' && data.type === 'resource_pulse') {
                        return;
                    }

                    if (data && typeof data === 'object' && (data.type === 'TELEMETRY' || data.type === 'TELEMETRY_2D' || data.type === 'TELEMETRY_3D' || data.type === 'TELEMETRY_MPM_2D' || data.type === 'TELEMETRY_FEM_3D')) {
                        this.latestMetricStore.set(connectedNode.id, { data, modelId });
                    }

                    let rawList = this.rawTelemetryStore.get(connectedNode.id);
                    if (!Array.isArray(rawList)) rawList = [];
                    rawList.push({ data, modelId });
                    const bufferCap = Number(connectedNode.parameters?.buffer_capacity || 100);
                    if (rawList.length > bufferCap) rawList.shift();
                    this.rawTelemetryStore.set(connectedNode.id, rawList);

                    let log = this.telemetryStore.get(connectedNode.id);
                    if (!Array.isArray(log)) log = [];

                    const formattedMsg = this.formatTelemetry(data, modelId, connectedNode);
                    if (formattedMsg !== null) {
                        if (log.length > 0 && log[log.length - 1] === formattedMsg) return;
                        log.push(formattedMsg);
                        if (log.length > bufferCap) log.shift();
                        this.telemetryStore.set(connectedNode.id, log);
                        this.notifyTelemetryUpdate(connectedNode.id, log);
                    }
                }
            }
        });

        // Cache binary particle/mesh/contour frames in telemetry store for Telemetry3DViewport and TelemetryContour nodes
        if (data instanceof ArrayBuffer) {
            if (data.byteLength >= 4) {
                const magic = new DataView(data).getUint32(0, true);
                if (magic === 0x46454d33) {
                    if (modelId) {
                        this.telemetryStore.set(modelId + "-fem-mesh", data);
                    }
                    this.telemetryStore.set("latest-fem-mesh", data);
                }
            }
            const visualNodes = nodes.filter(n => n.type === 'Telemetry3DViewport' || n.type === 'TelemetryContour' || n.type === 'TelemetryGraph');
            visualNodes.forEach(vNode => {
                if (vNode.id === nodeId || updatedNodeIds.has(vNode.id)) return;
                this.telemetryStore.set(vNode.id, data);
                this.notifyTelemetryUpdate(vNode.id, data);
            });
        }

        // Ensure text logs and telemetry events are broadcast to all TelemetryText nodes in the model
        if (!(data instanceof ArrayBuffer) && !(data && typeof data === 'object' && (data.type === 'resource_pulse' || data.type === 'progress' || data.type === 'progress_2d'))) {
            const textNodes = nodes.filter(n => n.type === 'TelemetryText');
            textNodes.forEach(textNode => {
                if (textNode.id === nodeId || updatedNodeIds.has(textNode.id)) return;
                if (data && typeof data === 'object' && (data.type === 'TELEMETRY' || data.type === 'TELEMETRY_2D' || data.type === 'TELEMETRY_3D' || data.type === 'TELEMETRY_MPM_2D' || data.type === 'TELEMETRY_FEM_3D')) {
                    this.latestMetricStore.set(textNode.id, { data, modelId });
                }
                let rawList = this.rawTelemetryStore.get(textNode.id);
                if (!Array.isArray(rawList)) rawList = [];
                rawList.push({ data, modelId });
                const bufferCap = Number(textNode.parameters?.buffer_capacity || 100);
                if (rawList.length > bufferCap) rawList.shift();
                this.rawTelemetryStore.set(textNode.id, rawList);

                let log = this.telemetryStore.get(textNode.id);
                if (!Array.isArray(log)) log = [];
                const formattedMsg = this.formatTelemetry(data, modelId, textNode);
                if (formattedMsg !== null) {
                    if (log.length > 0 && log[log.length - 1] === formattedMsg) return;
                    log.push(formattedMsg);
                    if (log.length > bufferCap) log.shift();
                    this.telemetryStore.set(textNode.id, log);
                    this.notifyTelemetryUpdate(textNode.id, log);
                }
            });
        }

        // Ensure virtual gauge telemetry is broadcast to all VirtualGauges nodes in the active model
        if (data && !(data instanceof ArrayBuffer) && data.gauges_history) {
            const gaugeNodes = nodes.filter(n => n.type === 'VirtualGauges' || n.type === 'VirtualGauges3D');
            gaugeNodes.forEach(gaugeNode => {
                this.telemetryStore.set(gaugeNode.id, data.gauges_history);
                this.notifyTelemetryUpdate(gaugeNode.id, data.gauges_history);
            });
        }
    }

    private notifyListeners(): void {
        if (this._notifying) {
            // Re-entrant call: a listener is synchronously mutating state.
            // Schedule a deferred re-notification after the current batch
            // completes so the final state is still broadcast, but without
            // creating an infinite synchronous recursion / CPU spin.
            this._pendingNotify = true;
            return;
        }
        const currentState = this.getCurrentState();
        if (!currentState) return;
        this._notifying = true;
        try {
            this.listeners.forEach(listener => {
                try { listener(currentState); } catch (e) { console.error('[StateManager] listener error:', e); }
            });
        } finally {
            this._notifying = false;
            if (this._pendingNotify) {
                this._pendingNotify = false;
                // Use setTimeout(0) to break the synchronous call stack before
                // re-notifying, guaranteeing the deferred mutation is visible.
                setTimeout(() => this.notifyListeners(), 0);
            }
        }
    }

    // --- Layout Mutators ---
    splitPanel(panelId: string, direction: LayoutDirection): void {
        const state = this.getCurrentState();
        if (!state) return;

        const findAndSplit = (node: LayoutNode): LayoutNode => {
            if (node.type === 'panel' && node.id === panelId) {
                const newPanelId = `panel-${Math.random().toString(36).substr(2, 9)}`;
                return {
                    type: 'split',
                    id: `split-${Math.random().toString(36).substr(2, 9)}`,
                    direction,
                    ratio: 0.5,
                    firstChild: JSON.parse(JSON.stringify(node)),
                    secondChild: {
                        type: 'panel',
                        id: newPanelId,
                        panelType: node.panelType,
                        targetNodeId: node.targetNodeId
                    }
                };
            }
            if (node.type === 'split') {
                node.firstChild = findAndSplit(node.firstChild);
                node.secondChild = findAndSplit(node.secondChild);
            }
            return node;
        };

        state.layout = findAndSplit(state.layout);
        this.pushState(state);
    }

    closePanel(panelId: string): void {
        const state = this.getCurrentState();
        if (!state) return;

        if (panelId === 'panel-menu-bar') return;
        if (state.layout.type === 'panel') return;

        const findAndClose = (node: LayoutNode): LayoutNode => {
            if (node.type === 'split') {
                if (node.firstChild.type === 'panel' && node.firstChild.id === panelId) {
                    return node.secondChild;
                }
                if (node.secondChild.type === 'panel' && node.secondChild.id === panelId) {
                    return node.firstChild;
                }
                node.firstChild = findAndClose(node.firstChild);
                node.secondChild = findAndClose(node.secondChild);
            }
            return node;
        };

        state.layout = findAndClose(state.layout);
        this.pushState(state);
    }

    setPanelRatioSilent(splitId: string, newRatio: number): void {
        const ws = this.appState.workspaces.find(w => w.id === this.appState.activeWorkspaceId);
        if (!ws) return;

        const clamped = Math.max(0.01, Math.min(0.99, newRatio));
        const updateRatio = (node: LayoutNode): LayoutNode => {
            if (node.type === 'split') {
                if (node.id === splitId) {
                    node.ratio = clamped;
                } else {
                    node.firstChild = updateRatio(node.firstChild);
                    node.secondChild = updateRatio(node.secondChild);
                }
            }
            return node;
        };

        ws.layout = updateRatio(ws.layout);
    }

    setPanelRatio(splitId: string, newRatio: number): void {
        this.setPanelRatioSilent(splitId, newRatio);
        const state = this.getCurrentState();
        if (state) {
            this.updateState(state, false);
        }
    }

    commitPanelRatio(splitId?: string, finalRatio?: number): void {
        if (splitId !== undefined && finalRatio !== undefined) {
            this.setPanelRatioSilent(splitId, finalRatio);
        }
        const state = this.getCurrentState();
        if (state) {
            this.pushState(state, true);
        }
    }

    setPanelType(panelId: string, newType: PanelType, targetId: string | null = null): void {
        const state = this.getCurrentState();
        if (!state) return;

        const updateType = (node: LayoutNode): LayoutNode => {
            if (node.type === 'panel' && node.id === panelId) {
                node.panelType = newType;
                node.targetNodeId = targetId;
            } else if (node.type === 'split') {
                node.firstChild = updateType(node.firstChild);
                node.secondChild = updateType(node.secondChild);
            }
            return node;
        };

        state.layout = updateType(state.layout);
        this.pushState(state);
    }

    updatePanelOptions(panelId: string, options: Record<string, any>): void {
        const state = this.getCurrentState();
        if (!state) return;

        const updateOpts = (node: LayoutNode): LayoutNode => {
            if (node.type === 'panel' && node.id === panelId) {
                node.options = { ...node.options, ...options };
            } else if (node.type === 'split') {
                node.firstChild = updateOpts(node.firstChild);
                node.secondChild = updateOpts(node.secondChild);
            }
            return node;
        };

        state.layout = updateOpts(state.layout);
        this.pushState(state);
    }

    // --- Persistence ---
    saveWorkspace(): void {
        if (this.saveTimeout) {
            clearTimeout(this.saveTimeout);
            this.saveTimeout = null;
        }
        localStorage.setItem('blast_app_state', JSON.stringify(this.appState));
    }

    saveWorkspaceDebounced(): void {
        if (this.saveTimeout) clearTimeout(this.saveTimeout);
        this.saveTimeout = setTimeout(() => {
            this.saveTimeout = null;
            this.saveWorkspace();
        }, 500);
    }

    loadWorkspace(initialFallback?: SimulationState): SimulationState | null {
        try {
            const saved = localStorage.getItem('blast_app_state');
            if (saved) {
                this.appState = JSON.parse(saved);
                this.healDuplicateNodeIds();
                let anyChanged = false;
                Object.values(this.appState.models).forEach(model => {
                    if (this.healModelGraph(model)) {
                        anyChanged = true;
                    }
                    this.healNodes(model.nodes, model);
                    if (constrainAllSlices(model)) {
                        anyChanged = true;
                    }
                });
                const savedActiveModel = localStorage.getItem('blast_pipeline_active_model_id');
                this.appState.workspaces.forEach(ws => {
                    if (savedActiveModel && this.appState.models[savedActiveModel] && ws.modelIds.includes(savedActiveModel)) {
                        ws.activeModelId = savedActiveModel;
                    } else if (!ws.activeModelId || !this.appState.models[ws.activeModelId]) {
                        ws.activeModelId = (ws.modelIds && ws.modelIds.length > 0 && this.appState.models[ws.modelIds[0]])
                            ? ws.modelIds[0]
                            : (Object.keys(this.appState.models)[0] || null);
                        anyChanged = true;
                    }
                    const layoutStr = JSON.stringify(ws.layout);
                    const isOldSplit = layoutStr.includes('split-main');
                    if (!hasPanelType(ws.layout, 'TRANSPORT_BAR')) {
                        const res = attachTransportBarToLayout(ws.layout, ws.id);
                        if (res.attached) {
                            ws.layout = res.root;
                            anyChanged = true;
                        }
                    }
                    const hasViewportPanel = hasPanelType(ws.layout, 'VIEWPORT') || hasPanelType(ws.layout, 'MULTI_VIEW_STAGE');
                    if (isOldSplit || !hasPanelType(ws.layout, 'PIPELINE_BROWSER') || !hasViewportPanel || !hasPanelType(ws.layout, 'MENU_BAR')) {
                        ws.layout = createDefaultWorkstationLayout(ws.id);
                        anyChanged = true;
                    } else if (normalizeLayoutPanels(ws.layout)) {
                        anyChanged = true;
                    }
                });
                if (anyChanged) {
                    this.saveWorkspace();
                }
                this.history = [JSON.parse(JSON.stringify(this.appState))];
                this.currentIndex = 0;
                this.notifyListeners();
                console.log('[System] AppState hydrated successfully.');
                return this.getCurrentState();
            }
            
            // Legacy fallback
            const legacy = localStorage.getItem('blast_workspace');
            if (legacy) {
                const parsed = JSON.parse(legacy);
                if (parsed.workspaces && parsed.workspaces.length > 0) {
                    const ws1 = parsed.workspaces[0];
                    const defaultModelId = 'model-default';
                    this.appState = {
                        models: {
                            [defaultModelId]: {
                                id: defaultModelId,
                                name: 'Default Model',
                                filename: null,
                                nodes: ws1.nodes || [],
                                connections: ws1.connections || []
                            }
                        },
                        workspaces: parsed.workspaces.map((ws: any, idx: number) => ({
                            id: `ws-${idx}`,
                            name: ws.name || `Workspace ${idx + 1}`,
                            modelIds: [defaultModelId],
                            activeModelId: defaultModelId,
                            layout: ws.layout,
                            connections: []
                        })),
                        activeWorkspaceId: `ws-${parsed.activeIndex || 0}`,
                        workspaceCounter: parsed.workspaces.length
                    };
                    // Self-healing for legacy loaded nodes
                    Object.values(this.appState.models).forEach(model => {
                        this.healModelGraph(model);
                        this.healNodes(model.nodes, model);
                    });
                    this.history = [JSON.parse(JSON.stringify(this.appState))];
                    this.currentIndex = 0;

                    this.notifyListeners();
                    console.log('[System] Legacy workspace converted.');
                    return this.getCurrentState();
                }
            }
        } catch (e) {
            console.error('[System] AppState hydration failed:', e);
        }

        if (initialFallback) {
            const defaultModelId = 'model-default';
            const defaultModel: Model = {
                id: defaultModelId,
                name: 'Default Model',
                filename: null,
                nodes: JSON.parse(JSON.stringify(initialFallback.nodes)),
                connections: JSON.parse(JSON.stringify(initialFallback.connections))
            };
            const defaultWorkspaceId = 'ws-default';
            const defaultWorkspace: Workspace = {
                id: defaultWorkspaceId,
                name: 'Workspace 1',
                modelIds: [defaultModelId],
                activeModelId: defaultModelId,
                layout: JSON.parse(JSON.stringify(initialFallback.layout)),
                connections: []
            };

            this.healModelGraph(defaultModel);
            this.appState = {
                models: { [defaultModelId]: defaultModel },
                workspaces: [defaultWorkspace],
                activeWorkspaceId: defaultWorkspaceId,
                workspaceCounter: 1
            };
            this.history = [JSON.parse(JSON.stringify(this.appState))];
            this.currentIndex = 0;
            this.notifyListeners();
            return this.getCurrentState();
        }
        return null;
    }

    duplicateWorkspaceLayout(): void {
        const activeWs = this.getActiveWorkspace();
        this.appState.workspaceCounter++;
        const newWsId = `ws-${Math.random().toString(36).substr(2, 9)}`;

        const newModelIds: string[] = [];
        let newActiveModelId: string | null = null;

        activeWs.modelIds.forEach(mId => {
            const originalModel = this.appState.models[mId];
            if (originalModel) {
                this.copyModelToClipboard(mId);
                const clonedModel = this.cloneModelFromClipboard(0, 0);
                if (clonedModel) {
                    newModelIds.push(clonedModel.id);
                    if (activeWs.activeModelId === mId) {
                        newActiveModelId = clonedModel.id;
                    }
                }
            }
        });

        const duplicatedWs: Workspace = {
            id: newWsId,
            name: `${activeWs.name} (Copy)`,
            modelIds: newModelIds.length > 0 ? newModelIds : [...activeWs.modelIds],
            activeModelId: newActiveModelId || (newModelIds[0] ?? activeWs.activeModelId),
            layout: JSON.parse(JSON.stringify(activeWs.layout)),
            connections: JSON.parse(JSON.stringify(activeWs.connections))
        };

        this.appState.workspaces.push(duplicatedWs);
        this.appState.activeWorkspaceId = newWsId;
        this.pushAppState(this.appState);
    }

    duplicateModel(modelId?: string): Model | null {
        const activeWs = this.getActiveWorkspace();
        const targetModelId = modelId || activeWs.activeModelId;
        if (!targetModelId) return null;
        this.copyModelToClipboard(targetModelId);
        return this.pasteModelFromClipboard(150, 150);
    }

    getAppState(): AppState {
        return this.appState;
    }

    loadAppState(newAppState: AppState): void {
        if (!newAppState || !newAppState.models || !Array.isArray(newAppState.workspaces) || newAppState.workspaces.length === 0) {
            throw new Error('Invalid workspace state: missing models or workspaces.');
        }
        const fallbackLayout = this.getActiveWorkspace()?.layout;
        newAppState.workspaces.forEach(ws => {
            ws.modelIds = Array.isArray(ws.modelIds) ? ws.modelIds.filter(id => !!newAppState.models[id]) : [];
            if (!ws.activeModelId || !ws.modelIds.includes(ws.activeModelId)) {
                ws.activeModelId = ws.modelIds[0] || null;
            }
            ws.connections = Array.isArray(ws.connections) ? ws.connections : [];
            if (!ws.layout && fallbackLayout) {
                ws.layout = JSON.parse(JSON.stringify(fallbackLayout));
            }
        });
        if (!newAppState.activeWorkspaceId || !newAppState.workspaces.some(w => w.id === newAppState.activeWorkspaceId)) {
            newAppState.activeWorkspaceId = newAppState.workspaces[0].id;
        }
        if (typeof newAppState.workspaceCounter !== 'number') {
            newAppState.workspaceCounter = newAppState.workspaces.length;
        }

        this.appState = newAppState;
        this.selectedNodeId = null;
        this.healDuplicateNodeIds();
        Object.values(this.appState.models).forEach(model => {
            this.healModelGraph(model);
            this.healNodes(model.nodes, model);
            if (typeof window !== 'undefined') {
                (window as any).playbackBuffer?.clear(model.id);
            }
        });
        this.pushAppState(this.appState);
        Object.keys(this.appState.models).forEach(mId => {
            this.setModelStatus(mId, 'UNINITIALIZED');
        });
    }

    /**
     * Loads a single Model payload (from JSON or Binary) cleanly without cross-model node ID clobbering.
     * Preserves name, filename, refresh_rate, fps, views, activeViewId, and custom output directories.
     */
    loadModelData(
        loaded: any,
        filePath?: string | null,
        options?: { mode?: 'replace_active' | 'add_to_workspace'; targetModelId?: string }
    ): Model {
        const appStateCopy = JSON.parse(JSON.stringify(this.appState)) as AppState;
        const ws = appStateCopy.workspaces.find(w => w.id === appStateCopy.activeWorkspaceId) || appStateCopy.workspaces[0];
        if (!ws) {
            throw new Error('No active workspace available to load model into.');
        }

        const normPath = filePath ? filePath.trim() : null;
        let derivedName = '';
        if (normPath) {
            const slash = Math.max(normPath.lastIndexOf('/'), normPath.lastIndexOf('\\'));
            const base = slash >= 0 ? normPath.substring(slash + 1) : normPath;
            derivedName = base.replace(/\.(json|blst|bin|model)$/i, '');
        }

        const requestedMode = options?.mode || 'replace_active';
        let targetId = options?.targetModelId || ws.activeModelId || null;
        const currentTarget = targetId ? appStateCopy.models[targetId] : null;
        const isCurrentEmpty = !currentTarget || !Array.isArray(currentTarget.nodes) || currentTarget.nodes.length === 0;

        const createNew = (requestedMode === 'add_to_workspace' && !isCurrentEmpty && !options?.targetModelId) || !targetId || !appStateCopy.models[targetId];
        if (createNew) {
            targetId = `model-${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
        }

        const prevModel = appStateCopy.models[targetId!];
        const prevNodeIds = new Set<string>(prevModel?.nodes?.map(n => n.id) || []);

        const loadedNodes: any[] = Array.isArray(loaded.nodes) ? loaded.nodes : [];
        const loadedVp = loadedNodes.find((n: any) => n.type === 'Telemetry3DViewport');
        const loadedContour = loadedNodes.find((n: any) => n.type === 'TelemetryContour');
        const loadedGraph = loadedNodes.find((n: any) => n.type === 'TelemetryGraph');
        const loadedViews: any[] = Array.isArray(loaded.views) ? loaded.views : [];
        const loadedActiveView = loadedViews.find((v: any) => v.id === loaded.activeViewId) || loadedViews[0];
        const candidateLoadedRate = loaded.refresh_rate
            ?? (loaded.fps && Number(loaded.fps) > 0 ? Number((1.0 / Number(loaded.fps)).toFixed(4)) : undefined)
            ?? loadedVp?.parameters?.refresh_rate
            ?? loadedContour?.parameters?.refresh_rate
            ?? loadedGraph?.parameters?.refresh_rate
            ?? loadedActiveView?.toggles?.refresh_rate
            ?? 0.5;
        const rate = (!isNaN(Number(candidateLoadedRate)) && Number(candidateLoadedRate) > 0)
            ? Number(candidateLoadedRate)
            : 0.5;
        const fps = (loaded.fps !== undefined && !isNaN(Number(loaded.fps)) && Number(loaded.fps) > 0)
            ? Number(loaded.fps)
            : StateManager.rateToFps(rate);

        const newModel: Model = {
            id: targetId!,
            name: (typeof loaded.name === 'string' && loaded.name.trim()) ? loaded.name.trim() : (derivedName || prevModel?.name || 'Loaded Model'),
            filename: normPath || (typeof loaded.filename === 'string' ? loaded.filename : null),
            refresh_rate: rate,
            fps,
            nodes: Array.isArray(loaded.nodes) ? JSON.parse(JSON.stringify(loaded.nodes)) : [],
            connections: Array.isArray(loaded.connections) ? JSON.parse(JSON.stringify(loaded.connections)) : [],
            views: Array.isArray(loaded.views) ? JSON.parse(JSON.stringify(loaded.views)) : undefined,
            activeViewId: typeof loaded.activeViewId === 'string' ? loaded.activeViewId : undefined
        };

        // Default empty output_dir / vtk_dir to the loaded model's folder without overwriting user-configured paths
        if (normPath && (normPath.includes('/') || normPath.includes('\\'))) {
            const normSlashes = normPath.replace(/\\/g, '/');
            const lastSlash = normSlashes.lastIndexOf('/');
            const dirPath = lastSlash > 0 ? normSlashes.substring(0, lastSlash) : (lastSlash === 0 ? '/' : '');
            if (dirPath) {
                newModel.nodes.forEach(n => {
                    n.parameters = n.parameters || {};
                    if (n.type === 'VirtualGauges' || (n.type as string) === 'VirtualGauges3D') {
                        if (!n.parameters.output_dir || String(n.parameters.output_dir).trim() === '') {
                            n.parameters.output_dir = dirPath;
                        }
                    } else if (n.type === 'VTKOutput' || n.type === 'Telemetry3DViewport') {
                        if (!n.parameters.vtk_dir || String(n.parameters.vtk_dir).trim() === '') {
                            n.parameters.vtk_dir = dirPath;
                        }
                    }
                });
            }
        }

        // Remove stale workspace-level cross-model connections referencing replaced model's old nodes
        if (!createNew && prevNodeIds.size > 0 && Array.isArray(ws.connections)) {
            ws.connections = ws.connections.filter(c => !prevNodeIds.has(c.fromNode) && !prevNodeIds.has(c.toNode));
        }

        // Restore layout only if single-model workspace and loaded payload carries a valid layout tree
        if (loaded.layout && (loaded.layout.type === 'split' || loaded.layout.type === 'panel') && ws.modelIds.length <= 1 && !createNew) {
            ws.layout = JSON.parse(JSON.stringify(loaded.layout));
        }

        appStateCopy.models[newModel.id] = newModel;
        if (!ws.modelIds.includes(newModel.id)) {
            ws.modelIds.push(newModel.id);
        }
        ws.activeModelId = newModel.id;

        // Deduplicate node IDs across all models BEFORE healing
        this.healDuplicateNodeIds(appStateCopy);
        const savedModelRef = appStateCopy.models[newModel.id];
        this.healModelGraph(savedModelRef);
        this.healNodes(savedModelRef.nodes, savedModelRef);

        this.selectedNodeId = null;
        if (typeof window !== 'undefined') {
            (window as any).playbackBuffer?.clear(newModel.id);
        }
        try {
            localStorage.setItem('blast_pipeline_active_model_id', newModel.id);
        } catch {}

        this.pushAppState(appStateCopy);
        this.setModelStatus(newModel.id, 'UNINITIALIZED');
        return this.appState.models[newModel.id];
    }

    /**
     * Updates model filename and bundled local `./basename` resource references after a host save
     * WITHOUT invalidating an already-initialized or paused simulation status.
     */
    commitSavedModelMetadata(modelId: string, filePath: string, updateBundledResourceRefs: boolean = true): void {
        const model = this.appState.models[modelId];
        if (!model) return;

        const extractDir = (p: string): string => {
            const norm = p.replace(/\\/g, '/');
            const idx = norm.lastIndexOf('/');
            return idx > 0 ? norm.substring(0, idx) : (idx === 0 ? '/' : '');
        };
        const stripTrailingSlash = (p: string): string => (p.length > 1 ? p.replace(/\/+$/, '') : p);

        const oldDir = model.filename ? extractDir(model.filename) : '';
        model.filename = filePath;
        const dirPath = extractDir(filePath);

        model.nodes.forEach(n => {
            n.parameters = n.parameters || {};
            if (dirPath) {
                if (n.type === 'VirtualGauges' || (n.type as string) === 'VirtualGauges3D') {
                    const rebased = rebaseOutputDirForSave(n.parameters.output_dir, oldDir, dirPath, 'gauge_output');
                    if (rebased) n.parameters.output_dir = rebased;
                } else if (n.type === 'VTKOutput') {
                    const rebased = rebaseOutputDirForSave(n.parameters.vtk_dir, oldDir, dirPath, 'vtk_output');
                    if (rebased) n.parameters.vtk_dir = rebased;
                }
            }
            if (updateBundledResourceRefs) {
                ['stl_file', 'k_file', 'external_file_path', 'file_path'].forEach(key => {
                    const val = n.parameters[key];
                    if (val && typeof val === 'string' && val.trim() !== '' && val !== 'None specified') {
                        const normVal = val.replace(/\\/g, '/');
                        const slash = normVal.lastIndexOf('/');
                        const baseName = slash !== -1 ? normVal.substring(slash + 1) : (normVal.startsWith('./') ? normVal.substring(2) : normVal);
                        if (baseName) {
                            n.parameters[key] = `./${baseName}`;
                        }
                    }
                });
            }
        });

        if (this.currentIndex >= 0 && this.currentIndex < this.history.length) {
            this.history[this.currentIndex] = JSON.parse(JSON.stringify(this.appState));
        }
        this.saveWorkspace();
        this.notifyListeners();
    }

    clearWorkspace(): void {
        localStorage.removeItem('blast_app_state');
        localStorage.removeItem('blast_workspace');
        console.log('[System] Local workspace and AppState cleared.');
    }

    generateUniqueNodeId(type: NodeType): string {
        const existingIds = new Set<string>();
        Object.values(this.appState.models).forEach(model => {
            model.nodes.forEach(n => existingIds.add(n.id));
        });
        return this.getUniqueNodeId(type, existingIds);
    }

    public healModelGraph(model: Model): boolean {
        let changed = false;
        if (!model || !model.nodes) return false;

        const tempExistingIds = new Set<string>();
        Object.values(this.appState.models).forEach(m => {
            m.nodes.forEach(n => tempExistingIds.add(n.id));
        });

        // Schema v2 migration (runs once per model): a legacy material-level 'BSpline' used to be silently treated by
        // the backend as "inherit the domain scheme". Preserve each existing model's effective behaviour exactly.
        if ((model.schema_version ?? 1) < MODEL_SCHEMA_VERSION) {
            for (const node of model.nodes) {
                if (node.type === 'Material' && node.parameters) {
                    if (migrateLegacyMaterialTransferScheme(node.parameters)) {
                        console.warn(`[Migration v2] Material '${node.parameters['name'] ?? node.id}': legacy transfer_scheme 'BSpline' -> 'Default' (inherit from domain).`);
                    }
                }
            }
            model.schema_version = MODEL_SCHEMA_VERSION;
            changed = true;
        }

        // Auto-heal Material and MPMDomain parameters
        for (const node of model.nodes) {
            if (node.type === 'Material') {
                syncMPMMaterialParameters(node, node.parameters);
            } else if ((node.type === 'MPMDomain3D' || node.type === 'MPMDomain2D') && node.parameters) {
                const p = node.parameters;
                if (p['space_time_scheme'] === 'USL' || p['space_time_scheme'] === 'USF') {
                    console.warn(`[Migration] ${node.type} '${p['name'] ?? node.id}': unsupported 1st-order space_time_scheme '${p['space_time_scheme']}' -> 'Leapfrog'.`);
                    p['space_time_scheme'] = 'Leapfrog';
                    changed = true;
                }
                if (node.type === 'MPMDomain3D') {
                    for (const deadKey of ['precision', 'enable_sdf_barrier', 'sdf_barrier_restitution', 'sdf_barrier_friction', 'sdf_barrier_skin']) {
                        if (deadKey in p) {
                            console.warn(`[Migration] MPMDomain3D '${p['name'] ?? node.id}': removed unused parameter '${deadKey}'.`);
                            delete p[deadKey];
                            changed = true;
                        }
                    }
                    const defs = NODE_DEFAULT_PARAMETERS['MPMDomain3D'] || {};
                    const missing: string[] = [];
                    for (const [dk, dv] of Object.entries(defs)) {
                        if (p[dk] === undefined) {
                            p[dk] = dv;
                            missing.push(dk);
                            changed = true;
                        }
                    }
                    if (missing.length > 0) {
                        console.warn(`[Migration] MPMDomain3D '${p['name'] ?? node.id}': filled missing defaults (${missing.join(', ')}).`);
                    }
                }
            } else if ((node.type === 'SPHDomain3D' || node.type === 'SPHObject3D') && node.parameters) {
                const p = node.parameters;
                const defs = NODE_DEFAULT_PARAMETERS[node.type] || {};
                for (const [dk, dv] of Object.entries(defs)) {
                    if (p[dk] === undefined) {
                        p[dk] = dv;
                        changed = true;
                    }
                }
            }
        }

        // Auto-heal FEM Voxel Grid synchronization: if a FEMDomain3D is linked to a dedicated FEM DomainMesh3D
        // whose cell_size > 0, reconcile stale FEMDomain3D.voxel_size so the domain & voxel grid never diverge.
        for (const femDom of model.nodes) {
            if (femDom.type === 'FEMDomain3D') {
                const linkedMesh = resolveLinkedFEMVoxelMesh(model, femDom);
                const gridCellSize = Number(linkedMesh?.parameters?.cell_size ?? 0);
                if (linkedMesh && isFinite(gridCellSize) && gridCellSize > 0) {
                    if (Number(femDom.parameters?.voxel_size ?? 0) !== gridCellSize) {
                        femDom.parameters = { ...femDom.parameters, voxel_size: gridCellSize };
                        changed = true;
                    }
                }
            }
        }



        // 5. Ensure 3D simulation models have a Telemetry3DViewport node
        const has3DEntities = model.nodes.some(n => 
            isDomainMesh3DNode(n.type) || 
            n.type === 'CFDSolver3D' || 
            n.type === 'MarineHarbourDomain' ||
            n.type === 'MPMDomain3D' || 
            n.type === 'MPMObject3D' || 
            n.type === 'SPHDomain3D' ||
            n.type === 'SPHObject3D' ||
            n.type === 'FEMDomain3D' || 
            n.type === 'FEMObject3D' || 
            n.type === 'STLGeometry'
        );
        if (has3DEntities) {
            let vpNode = model.nodes.find(n => n.type === 'Telemetry3DViewport');
            if (!vpNode) {
                const vpId = this.getUniqueNodeId('Telemetry3DViewport', tempExistingIds);
                vpNode = {
                    id: vpId,
                    type: 'Telemetry3DViewport',
                    x: 600,
                    y: 120,
                    parameters: this.getDefaultParameters('Telemetry3DViewport'),
                    inputs: this.getDefaultInputs('Telemetry3DViewport'),
                    outputs: this.getDefaultOutputs('Telemetry3DViewport')
                };
                model.nodes.push(vpNode);
                changed = true;
            }

            const hasVpConn = model.connections.some(c => c.toNode === vpNode!.id);
            if (!hasVpConn) {
                const sourceNode = model.nodes.find(n => n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FEMDomain3D' || isDomainMesh3DNode(n.type));
                if (sourceNode) {
                    model.connections.push({
                        fromNode: sourceNode.id,
                        fromPort: isDomainMesh3DNode(sourceNode.type) ? 'mesh' : 'telemetry',
                        toNode: vpNode.id,
                        toPort: 'in'
                    });
                    changed = true;
                }
            }
        }

        // 6. Auto-heal Trigger / Detonator connections
        const detNodes = model.nodes.filter(n => ['DetonatorLocation3D', 'DetonatorLocation', 'TriggerLocation3D', 'TriggerLocation'].includes(n.type));
        const solverNodes = model.nodes.filter(n => ['MPMDomain3D', 'SPHDomain3D', 'CFDSolver3D', 'MPMDomain2D', 'CFDSolver2D', 'MarineHarbourDomain'].includes(n.type));
        for (const det of detNodes) {
            const isDet3D = det.type === 'DetonatorLocation3D' || det.type === 'TriggerLocation3D';
            const compatibleSolvers = solverNodes.filter(s => isDet3D ? (s.type === 'MPMDomain3D' || s.type === 'SPHDomain3D' || s.type === 'CFDSolver3D' || s.type === 'MarineHarbourDomain') : (s.type === 'MPMDomain2D' || s.type === 'CFDSolver2D'));
            if (compatibleSolvers.length > 0) {
                const isConnected = model.connections.some(c => c.fromNode === det.id && (c.toPort === 'detonator' || c.toPort === 'trigger'));
                if (!isConnected) {
                    const targetSolver = compatibleSolvers.find(s => s.type === 'MPMDomain3D' || s.type === 'SPHDomain3D' || s.type === 'MPMDomain2D' || s.type === 'MarineHarbourDomain') || compatibleSolvers[0];
                    model.connections.push({
                        fromNode: det.id,
                        fromPort: 'detonator',
                        toNode: targetSolver.id,
                        toPort: 'detonator'
                    });
                    changed = true;
                }
            }
        }

        // 7. Auto-heal Background Grid connections (NOTE: DomainMesh3D is optional for SPHDomain3D, so never auto-create for pure SPH)
        let meshNodes = model.nodes.filter(n => isDomainMesh3DNode(n.type) || isDomainMesh2DNode(n.type) || n.type === 'DomainMesh');
        const has3DSolver = model.nodes.some(n => ['CFDSolver3D', 'MPMDomain3D', 'MarineHarbourDomain'].includes(n.type));
        const has3DMesh = meshNodes.some(n => isDomainMesh3DNode(n.type));
        if (has3DSolver && !has3DMesh) {
            const solver = model.nodes.find(n => ['MarineHarbourDomain', 'CFDSolver3D', 'MPMDomain3D'].includes(n.type))!;
            const newMeshId = this.getUniqueNodeId('DomainMesh3D', tempExistingIds);
            tempExistingIds.add(newMeshId);
            const newMesh: Node = {
                id: newMeshId,
                type: 'DomainMesh3D',
                x: solver.x ? solver.x - 320 : 100,
                y: solver.y ? solver.y : 100,
                displayMode: 'expanded',
                inputs: this.getDefaultInputs('DomainMesh3D'),
                outputs: this.getDefaultOutputs('DomainMesh3D'),
                parameters: { ...this.getDefaultParameters('DomainMesh3D'), name: 'Domain Mesh 3D' }
            };
            model.nodes.push(newMesh);
            meshNodes.push(newMesh);
            changed = true;
        }

        for (const mesh of meshNodes) {
            const isMesh3D = isDomainMesh3DNode(mesh.type);
            const isMesh2D = isDomainMesh2DNode(mesh.type);
            const targetSolvers = model.nodes.filter(s => isMesh3D 
                ? ['MPMDomain3D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(s.type)
                : (isMesh2D ? ['MPMDomain2D', 'CFDSolver2D'].includes(s.type) : s.type === 'CFDSolver'));
            for (const solver of targetSolvers) {
                const isConnected = model.connections.some(c => c.fromNode === mesh.id && c.toNode === solver.id && c.toPort === 'mesh');
                if (!isConnected) {
                    model.connections.push({
                        fromNode: mesh.id,
                        fromPort: 'mesh',
                        toNode: solver.id,
                        toPort: 'mesh'
                    });
                    changed = true;
                }
            }
        }

        // 8. Auto-heal MPM, SPH, and FEM Objects connections
        const mpmObjects = model.nodes.filter(n => n.type === 'MPMObject3D' || n.type === 'SPHObject3D' || n.type === 'MPMObject2D');
        for (const obj of mpmObjects) {
            const isObj3D = obj.type === 'MPMObject3D' || obj.type === 'SPHObject3D';
            const domain = obj.type === 'SPHObject3D'
                ? model.nodes.find(n => n.type === 'SPHDomain3D')
                : (isObj3D
                    ? (model.nodes.find(n => n.type === 'MPMDomain3D') || model.nodes.find(n => n.type === 'SPHDomain3D'))
                    : model.nodes.find(n => n.type === 'MPMDomain2D'));
            if (domain) {
                const isConnected = model.connections.some(c => c.fromNode === obj.id && c.toNode === domain.id && (c.toPort === 'objects' || c.toPort === 'mpm_objects'));
                if (!isConnected) {
                    model.connections.push({
                        fromNode: obj.id,
                        fromPort: 'out',
                        toNode: domain.id,
                        toPort: 'objects'
                    });
                    changed = true;
                }
            }
            const matConn = model.connections.find(c => (c.toNode === obj.id || c.fromNode === obj.id) && (c.toPort === 'material' || c.fromPort === 'material'));
            if (matConn) {
                const connectedMatId = matConn.toNode === obj.id ? matConn.fromNode : matConn.toNode;
                if (!obj.parameters) obj.parameters = {};
                if (obj.parameters['material'] !== connectedMatId) {
                    obj.parameters['material'] = connectedMatId;
                    changed = true;
                }
            } else {
                const matNodes = model.nodes.filter(n => n.type === 'Material');
                let targetMat = null;

                // 1. Check if object already specifies a valid material parameter.
                //    If the object is explosive, validate that the stored material is also explosive
                //    before trusting it — a stale pointer to a non-explosive material (e.g. Copper)
                //    left by the old buggy auto-heal must NOT take precedence.
                const _objNameStr1 = ((obj as any).name || obj.parameters?.name || obj.parameters?.stl_file || obj.id).toLowerCase();
                const _isObjExplosive1 = _objNameStr1.includes('explosive') || _objNameStr1.includes('charge') ||
                    _objNameStr1.includes('c4') || _objNameStr1.includes('c-4') ||
                    _objNameStr1.includes('lx14') || _objNameStr1.includes('lx-14') ||
                    _objNameStr1.includes('comp b') || _objNameStr1.includes('tnt') ||
                    _objNameStr1.includes('rdx') || _objNameStr1.includes('petn');

                if (obj.parameters?.material) {
                    const candidateMat = matNodes.find(m => m.id === obj.parameters.material) || null;
                    if (candidateMat) {
                        if (_isObjExplosive1) {
                            // Only trust it if it's actually an explosive material
                            const matNameStr1 = ((candidateMat as any).name || candidateMat.parameters?.name || candidateMat.parameters?.preset || candidateMat.id).toLowerCase();
                            const isCandidateExplosive = matNameStr1.includes('explosive') || matNameStr1.includes('lx-14') ||
                                matNameStr1.includes('c-4') || candidateMat.parameters?.material_model === 'CREST Reactive Burn' ||
                                isExplosiveMaterialNode(candidateMat);
                            if (isCandidateExplosive) {
                                targetMat = candidateMat;
                            }
                            // else: stale/wrong material — fall through to explosive heuristic cascade below
                        } else {
                            targetMat = candidateMat;
                        }
                    }
                }

                if (!targetMat) {
                    targetMat = matNodes.find(m => m.parameters?.body_target === obj.id) || null;
                }

                // 2. If not found, inspect object name, id, and stl_file for explosive indicators
                if (!targetMat) {
                    const objNameStr = ((obj as any).name || obj.parameters?.name || obj.parameters?.stl_file || obj.id).toLowerCase();
                    const isObjExplosive = objNameStr.includes('explosive') ||
                                           objNameStr.includes('charge') ||
                                           objNameStr.includes('c4') ||
                                           objNameStr.includes('c-4') ||
                                           objNameStr.includes('lx14') ||
                                           objNameStr.includes('lx-14') ||
                                           objNameStr.includes('comp b') ||
                                           objNameStr.includes('tnt') ||
                                           objNameStr.includes('rdx') ||
                                           objNameStr.includes('petn');
                    if (isObjExplosive) {
                        targetMat = matNodes.find(m => {
                            const matNameStr = ((m as any).name || m.parameters?.name || m.parameters?.preset || m.id).toLowerCase();
                            return matNameStr.includes('explosive') || matNameStr.includes('lx-14') || matNameStr.includes('c-4') ||
                                   m.parameters?.material_model === 'CREST Reactive Burn' || m.parameters?.material_model === 'JWL Detonation Gas';
                        }) || null;
                    }
                }

                // 3. Match by name if possible (e.g. Casing -> Casing Material, Projectile -> Projectile Material)
                if (!targetMat) {
                    const objBaseName = ((obj as any).name || obj.parameters?.name || '').toLowerCase().trim();
                    if (objBaseName) {
                        targetMat = matNodes.find(m => {
                            const matBaseName = ((m as any).name || m.parameters?.name || m.parameters?.preset || '').toLowerCase().trim();
                            if (!matBaseName) return false;
                            return matBaseName.includes(objBaseName) || objBaseName.includes(matBaseName);
                        }) || null;
                    }
                }

                // 4. Fallback ONLY if there is exactly 1 non-gas, non-air material in the model
                if (!targetMat) {
                    const objNameStr = ((obj as any).name || obj.parameters?.name || obj.parameters?.stl_file || obj.id).toLowerCase();
                    const isObjExplosive = objNameStr.includes('explosive') || objNameStr.includes('charge');
                    if (!isObjExplosive) {
                        const candidateMaterials = matNodes.filter(m => m.parameters?.material_model !== 'Ideal Gas' && !isAirMaterialNode(m));
                        if (candidateMaterials.length === 1) {
                            targetMat = candidateMaterials[0];
                        }
                    }
                }

                if (targetMat) {
                    model.connections.push({
                        fromNode: targetMat.id,
                        fromPort: 'out',
                        toNode: obj.id,
                        toPort: 'material'
                    });
                    if (!obj.parameters) obj.parameters = {};
                    obj.parameters['material'] = targetMat.id;
                    changed = true;
                }
            }
        }

        const femObjects = model.nodes.filter(n => n.type === 'FEMObject3D');
        for (const obj of femObjects) {
            const femDomain = model.nodes.find(n => n.type === 'FEMDomain3D');
            if (femDomain) {
                const isConnected = model.connections.some(c => c.fromNode === obj.id && c.toNode === femDomain.id && (c.toPort === 'objects' || c.toPort === 'fem_objects'));
                if (!isConnected) {
                    model.connections.push({
                        fromNode: obj.id,
                        fromPort: 'out',
                        toNode: femDomain.id,
                        toPort: 'objects'
                    });
                    changed = true;
                }
            }

            const matConn = model.connections.find(c => (c.toNode === obj.id || c.fromNode === obj.id) && (c.toPort === 'material' || c.fromPort === 'material'));
            if (matConn) {
                const connectedMatId = matConn.toNode === obj.id ? matConn.fromNode : matConn.toNode;
                if (!obj.parameters) obj.parameters = {};
                if (obj.parameters['material'] !== connectedMatId) {
                    obj.parameters['material'] = connectedMatId;
                    changed = true;
                }
            } else {
                const matNodes = model.nodes.filter(n => n.type === 'Material');
                let targetMat = null;

                // 1. Check if object already specifies a valid material parameter
                if (obj.parameters?.material) {
                    targetMat = matNodes.find(m => m.id === obj.parameters.material) || null;
                }

                // 2. Match by name if possible (e.g. Seabed -> Material_Seabed)
                if (!targetMat) {
                    const objBaseName = ((obj as any).name || obj.parameters?.name || obj.id || '').toLowerCase().trim();
                    if (objBaseName) {
                        targetMat = matNodes.find(m => {
                            const matBaseName = ((m as any).name || m.parameters?.name || m.parameters?.preset || m.id).toLowerCase().trim();
                            return matBaseName.includes(objBaseName) || objBaseName.includes(matBaseName);
                        }) || null;
                    }
                }

                // 3. Fallback ONLY if there is exactly 1 non-gas, non-air, non-explosive solid material
                if (!targetMat) {
                    const candidateMaterials = matNodes.filter(m => !isAirMaterialNode(m) && !isExplosiveMaterialNode(m) && m.parameters?.material_model !== 'Ideal Gas' && m.parameters?.material_model !== 'JWL Detonation Gas');
                    if (candidateMaterials.length === 1) {
                        targetMat = candidateMaterials[0];
                    }
                }

                if (targetMat) {
                    model.connections.push({
                        fromNode: targetMat.id,
                        fromPort: 'out',
                        toNode: obj.id,
                        toPort: 'material'
                    });
                    if (!obj.parameters) obj.parameters = {};
                    obj.parameters['material'] = targetMat.id;
                    changed = true;
                }
            }
        }

        // 9. Auto-heal Charge connections for CFD (1D, 2D, 3D unified)
        const chargeNodes = model.nodes.filter(n => ['Charge3D', 'Charge2D', 'Charge1D'].includes(n.type));
        for (const charge of chargeNodes) {
            const is3D = charge.type === 'Charge3D';
            const is2D = charge.type === 'Charge2D';
            const targetSolver = model.nodes.find(s => is3D 
                ? (s.type === 'CFDSolver3D' || s.type === 'MarineHarbourDomain')
                : (is2D ? s.type === 'CFDSolver2D' : s.type === 'CFDSolver'));
            if (targetSolver) {
                const isConnected = model.connections.some(c => (c.fromNode === charge.id && c.toNode === targetSolver.id && (c.toPort === 'charge' || c.toPort === 'explosive')) ||
                    (c.toNode === charge.id && c.fromNode === targetSolver.id && (c.fromPort === 'charge' || c.fromPort === 'explosive')));
                if (!isConnected) {
                    model.connections.push({
                        fromNode: charge.id,
                        fromPort: 'out',
                        toNode: targetSolver.id,
                        toPort: 'charge'
                    });
                    changed = true;
                }
            }

            // Auto-heal explosive Material connection for the charge
            const matConn = model.connections.find(c => (c.toNode === charge.id || c.fromNode === charge.id) && (c.toPort === 'material' || c.fromPort === 'material'));
            let validMatConn = false;
            if (matConn) {
                const otherId = matConn.toNode === charge.id ? matConn.fromNode : matConn.toNode;
                const connectedMat = model.nodes.find(n => n.id === otherId);
                if (connectedMat && isExplosiveMaterialNode(connectedMat)) {
                    validMatConn = true;
                    charge.parameters['material'] = connectedMat.id;
                } else {
                    // Stale or invalid material connection (e.g. connected to water or air) - disconnect it!
                    model.connections = model.connections.filter(c => c !== matConn);
                    changed = true;
                }
            }
            if (!validMatConn) {
                const matNodes = model.nodes.filter(n => n.type === 'Material');
                let expMat = charge.parameters?.material ? matNodes.find(m => m.id === charge.parameters.material && isExplosiveMaterialNode(m)) : null;
                if (!expMat) {
                    expMat = matNodes.find(m => isExplosiveMaterialNode(m) || m.parameters?.material_model === 'JWL Detonation Gas' || m.parameters?.material_type === 'JWL Charge' || m.parameters?.material_type === 'Ideal Gas Charge') || null;
                }
                if (expMat) {
                    model.connections.push({
                        fromNode: expMat.id,
                        fromPort: 'material',
                        toNode: charge.id,
                        toPort: 'material'
                    });
                    charge.parameters['material'] = expMat.id;
                    changed = true;
                }
            }
        }

        // 9b. Auto-heal Ambient Air connections for CFD (1D, 2D, 3D unified)
        const airNodes = model.nodes.filter(n => n.type === 'Material' && (isAirMaterialNode(n) || n.parameters?.material_type === 'Air' || (n.parameters?.material_model === 'Ideal Gas' && n.parameters?.material_type !== 'Ideal Gas Charge')));
        const cfdSolvers = model.nodes.filter(s => ['CFDSolver3D', 'CFDSolver2D', 'CFDSolver', 'MarineHarbourDomain'].includes(s.type));
        for (const solver of cfdSolvers) {
            const hasAirConn = model.connections.some(c => (c.toNode === solver.id && (c.toPort === 'air' || c.toPort === 'ambient_air')) || (c.fromNode === solver.id && (c.fromPort === 'air' || c.fromPort === 'ambient_air')));
            if (!hasAirConn && airNodes.length > 0) {
                const airMat = airNodes[0];
                model.connections.push({
                    fromNode: airMat.id,
                    fromPort: 'out',
                    toNode: solver.id,
                    toPort: 'air'
                });
                changed = true;
            }
        }

        // 9b-2. Auto-heal Seawater, Seabed, and Charge connections for Marine Harbour Domain
        const harbourDomains = model.nodes.filter(s => s.type === 'MarineHarbourDomain');
        for (const harbour of harbourDomains) {
            // Seawater
            const waterConn = model.connections.find(c => (c.toNode === harbour.id && (c.toPort === 'water' || c.toPort === 'seawater')) || (c.fromNode === harbour.id && (c.fromPort === 'water' || c.fromPort === 'seawater')));
            let validWaterConn = false;
            if (waterConn) {
                const otherId = waterConn.toNode === harbour.id ? waterConn.fromNode : waterConn.toNode;
                const connectedWater = model.nodes.find(n => n.id === otherId);
                if (connectedWater && isWaterMaterialNode(connectedWater)) {
                    validWaterConn = true;
                    if (!harbour.parameters) harbour.parameters = {};
                    if (harbour.parameters['seawater_material'] !== connectedWater.id) {
                        harbour.parameters['seawater_material'] = connectedWater.id;
                        changed = true;
                    }
                } else {
                    model.connections = model.connections.filter(c => c !== waterConn);
                    changed = true;
                }
            }
            if (!validWaterConn) {
                const waterMat = model.nodes.find(n => n.type === 'Material' && isWaterMaterialNode(n));
                if (waterMat) {
                    model.connections.push({
                        fromNode: waterMat.id,
                        fromPort: 'out',
                        toNode: harbour.id,
                        toPort: 'water'
                    });
                    if (!harbour.parameters) harbour.parameters = {};
                    harbour.parameters['seawater_material'] = waterMat.id;
                    changed = true;
                }
            }

            // Seabed
            const seabedConn = model.connections.find(c => (c.toNode === harbour.id && c.toPort === 'seabed') || (c.fromNode === harbour.id && c.fromPort === 'seabed'));
            let validSeabedConn = false;
            if (seabedConn) {
                const otherId = seabedConn.toNode === harbour.id ? seabedConn.fromNode : seabedConn.toNode;
                const connectedSeabed = model.nodes.find(n => n.id === otherId);
                if (connectedSeabed && (isSeabedMaterialNode(connectedSeabed) || (isSolidMaterialNode(connectedSeabed) && !isAirMaterialNode(connectedSeabed) && !isWaterMaterialNode(connectedSeabed) && !isExplosiveMaterialNode(connectedSeabed)))) {
                    validSeabedConn = true;
                    if (!harbour.parameters) harbour.parameters = {};
                    if (harbour.parameters['seabed_foundation'] !== connectedSeabed.id) {
                        harbour.parameters['seabed_foundation'] = connectedSeabed.id;
                        changed = true;
                    }
                } else {
                    model.connections = model.connections.filter(c => c !== seabedConn);
                    changed = true;
                }
            }
            if (!validSeabedConn) {
                const seabedMat = model.nodes.find(n => n.type === 'Material' && isSeabedMaterialNode(n)) ||
                                  model.nodes.find(n => n.type === 'Material' && !isAirMaterialNode(n) && !isWaterMaterialNode(n) && !isExplosiveMaterialNode(n));
                if (seabedMat) {
                    model.connections.push({
                        fromNode: seabedMat.id,
                        fromPort: 'out',
                        toNode: harbour.id,
                        toPort: 'seabed'
                    });
                    if (!harbour.parameters) harbour.parameters = {};
                    harbour.parameters['seabed_foundation'] = seabedMat.id;
                    changed = true;
                }
            }

            // Charge
            const chargeConn = model.connections.find(c => (c.toNode === harbour.id && (c.toPort === 'charge' || c.toPort === 'explosive')) || (c.fromNode === harbour.id && (c.fromPort === 'charge' || c.fromPort === 'explosive')));
            if (chargeConn) {
                const otherId = chargeConn.toNode === harbour.id ? chargeConn.fromNode : chargeConn.toNode;
                const connectedCharge = model.nodes.find(n => n.id === otherId);
                if (connectedCharge && connectedCharge.type === 'Charge3D') {
                    if (!harbour.parameters) harbour.parameters = {};
                    if (harbour.parameters['explosive_charge'] !== connectedCharge.id) {
                        harbour.parameters['explosive_charge'] = connectedCharge.id;
                        changed = true;
                    }
                }
            } else {
                const chargeNode = model.nodes.find(n => n.type === 'Charge3D');
                if (chargeNode) {
                    model.connections.push({
                        fromNode: chargeNode.id,
                        fromPort: 'out',
                        toNode: harbour.id,
                        toPort: 'charge'
                    });
                    if (!harbour.parameters) harbour.parameters = {};
                    harbour.parameters['explosive_charge'] = chargeNode.id;
                    changed = true;
                }
            }

            // Detonator
            const detConn = model.connections.find(c => (c.toNode === harbour.id && (c.toPort === 'detonator' || c.toPort === 'trigger')) || (c.fromNode === harbour.id && (c.fromPort === 'detonator' || c.fromPort === 'trigger')));
            if (detConn) {
                const otherId = detConn.toNode === harbour.id ? detConn.fromNode : detConn.toNode;
                const connectedDet = model.nodes.find(n => n.id === otherId);
                if (connectedDet && (connectedDet.type === 'DetonatorLocation3D' || connectedDet.type === 'TriggerLocation3D')) {
                    if (!harbour.parameters) harbour.parameters = {};
                    if (harbour.parameters['connected_detonators'] !== connectedDet.id) {
                        harbour.parameters['connected_detonators'] = connectedDet.id;
                        changed = true;
                    }
                }
            } else {
                const detNode = model.nodes.find(n => n.type === 'DetonatorLocation3D' || n.type === 'TriggerLocation3D');
                if (detNode) {
                    model.connections.push({
                        fromNode: detNode.id,
                        fromPort: 'detonator',
                        toNode: harbour.id,
                        toPort: 'detonator'
                    });
                    if (!harbour.parameters) harbour.parameters = {};
                    harbour.parameters['connected_detonators'] = detNode.id;
                    changed = true;
                }
            }
        }

        // 9c. Sync pipeline connection parameters for Solvers, Charges, and Materials
        for (const solver of cfdSolvers) {
            if (solver.type === 'CFDSolver') {
                if (solver.parameters['domain_mesh'] === undefined) {
                    solver.parameters['domain_mesh'] = '';
                }
                const meshConn = model.connections.find(c =>
                    (c.toNode === solver.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                    (c.fromNode === solver.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
                );
                if (meshConn) {
                    const connectedMeshId = meshConn.toNode === solver.id ? meshConn.fromNode : meshConn.toNode;
                    const meshNode = model.nodes.find(n => n.id === connectedMeshId && n.type === 'DomainMesh');
                    if (meshNode && solver.parameters['domain_mesh'] !== meshNode.id) {
                        solver.parameters['domain_mesh'] = meshNode.id;
                        changed = true;
                    }
                }
            }
            if (solver.parameters['ambient_air_material'] === undefined) {
                solver.parameters['ambient_air_material'] = '';
            }
            if (solver.parameters['explosive_charge'] === undefined) {
                solver.parameters['explosive_charge'] = '';
            }
            const airConn = model.connections.find(c => (c.toNode === solver.id && (c.toPort === 'air' || c.toPort === 'ambient_air')) || (c.fromNode === solver.id && (c.fromPort === 'air' || c.fromPort === 'ambient_air')));
            if (airConn) {
                const connectedAirId = airConn.toNode === solver.id ? airConn.fromNode : airConn.toNode;
                if (solver.parameters['ambient_air_material'] !== connectedAirId) {
                    solver.parameters['ambient_air_material'] = connectedAirId;
                    changed = true;
                }
            }
            const chgConn = model.connections.find(c => (c.toNode === solver.id && (c.toPort === 'charge' || c.toPort === 'explosive')) || (c.fromNode === solver.id && (c.fromPort === 'charge' || c.fromPort === 'explosive')));
            if (chgConn) {
                const connectedChargeId = chgConn.toNode === solver.id ? chgConn.fromNode : chgConn.toNode;
                if (solver.parameters['explosive_charge'] !== connectedChargeId) {
                    solver.parameters['explosive_charge'] = connectedChargeId;
                    changed = true;
                }
            }
        }
        for (const charge of chargeNodes) {
            if (charge.parameters['target_domain'] === undefined) {
                charge.parameters['target_domain'] = '';
            }
            const targetConn = model.connections.find(c => (c.fromNode === charge.id && (c.toPort === 'charge' || c.toPort === 'explosive')) || (c.toNode === charge.id && (c.fromPort === 'charge' || c.fromPort === 'explosive')));
            if (targetConn) {
                const connectedTargetId = targetConn.fromNode === charge.id ? targetConn.toNode : targetConn.fromNode;
                if (charge.parameters['target_domain'] !== connectedTargetId) {
                    charge.parameters['target_domain'] = connectedTargetId;
                    changed = true;
                }
            }
        }
        for (const mat of model.nodes.filter(n => n.type === 'Material')) {
            if (isAirMaterialNode(mat)) {
                if (mat.parameters['ambient_air_target'] === undefined) {
                    mat.parameters['ambient_air_target'] = '';
                }
                const airConn = model.connections.find(c => (c.fromNode === mat.id && (c.toPort === 'air' || c.toPort === 'ambient_air')) || (c.toNode === mat.id && (c.fromPort === 'air' || c.fromPort === 'ambient_air')));
                if (airConn && !mat.parameters['ambient_air_target']) {
                    mat.parameters['ambient_air_target'] = airConn.toNode === mat.id ? airConn.fromNode : airConn.toNode;
                    changed = true;
                }
            } else {
                if ('ambient_air_target' in mat.parameters) {
                    delete mat.parameters['ambient_air_target'];
                    changed = true;
                }
            }
        }

        // 9d. Auto-heal Remap nodes <-> CFD Solver wiring and init_mode synchronization
        const remapNodes = model.nodes.filter(n => ['RemapNode', 'Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(n.type));
        for (const remapNode of remapNodes) {
            if (!remapNode.parameters) remapNode.parameters = {};
            const is3DRemap = remapNode.type === 'Remap1DTo3DNode' || remapNode.type === 'Remap2DTo3DNode' || remapNode.type === 'Remap3DTo3DNode';
            const compatibleSolvers = model.nodes.filter(s => is3DRemap
                ? (s.type === 'CFDSolver3D' || s.type === 'MarineHarbourDomain')
                : s.type === 'CFDSolver2D');
            const existingRemapConn = model.connections.find(c => c.fromNode === remapNode.id && (c.toPort === 'remap' || c.toPort === 'in'));
            let targetSolver = existingRemapConn
                ? compatibleSolvers.find(s => s.id === existingRemapConn.toNode)
                : undefined;
            if (!targetSolver && remapNode.parameters['target_solver']) {
                targetSolver = compatibleSolvers.find(s => s.id === remapNode.parameters['target_solver']);
            }
            if (!targetSolver && compatibleSolvers.length === 1) {
                targetSolver = compatibleSolvers[0];
            }
            if (targetSolver) {
                if (!existingRemapConn) {
                    model.connections.push({
                        fromNode: remapNode.id,
                        fromPort: 'out',
                        toNode: targetSolver.id,
                        toPort: 'remap'
                    });
                    changed = true;
                }
                if (remapNode.parameters['target_solver'] !== targetSolver.id) {
                    remapNode.parameters['target_solver'] = targetSolver.id;
                    changed = true;
                }
                const expectedInitMode = remapNode.type === 'Remap3DTo3DNode' ? 'From3D' : (remapNode.type === 'Remap2DTo3DNode' ? 'From2D' : 'From1D');
                if (!targetSolver.parameters) targetSolver.parameters = {};
                if (targetSolver.parameters['init_mode'] !== expectedInitMode) {
                    targetSolver.parameters['init_mode'] = expectedInitMode;
                    changed = true;
                }
            }
        }

        // 10. Auto-heal FSI Coupler connections
        const femFsiCouplers = model.nodes.filter(n => n.type === 'FEMFSICoupler3D');
        for (const coupler of femFsiCouplers) {
            const cfdSolver = model.nodes.find(s => s.type === 'CFDSolver3D');
            if (cfdSolver) {
                const hasCfd = model.connections.some(c => c.toNode === coupler.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver'));
                if (!hasCfd) {
                    model.connections.push({
                        fromNode: cfdSolver.id,
                        fromPort: 'telemetry',
                        toNode: coupler.id,
                        toPort: 'cfd'
                    });
                    changed = true;
                }
            }
            const femDomain = model.nodes.find(s => s.type === 'FEMDomain3D');
            if (femDomain) {
                const hasFem = model.connections.some(c => c.toNode === coupler.id && (c.toPort === 'fem' || c.toPort === 'fem_domain' || c.toPort === 'fem_solver'));
                if (!hasFem) {
                    model.connections.push({
                        fromNode: femDomain.id,
                        fromPort: 'fem_out',
                        toNode: coupler.id,
                        toPort: 'fem'
                    });
                    changed = true;
                }
            }
        }

        const mpmFsiCouplers3D = model.nodes.filter(n => n.type === 'FSICoupler3D');
        for (const coupler of mpmFsiCouplers3D) {
            const cfdSolver = model.nodes.find(s => s.type === 'CFDSolver3D');
            if (cfdSolver) {
                const hasCfd = model.connections.some(c => c.toNode === coupler.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver'));
                if (!hasCfd) {
                    model.connections.push({
                        fromNode: cfdSolver.id,
                        fromPort: 'telemetry',
                        toNode: coupler.id,
                        toPort: 'cfd'
                    });
                    changed = true;
                }
            }
            const mpmDomain = model.nodes.find(s => s.type === 'MPMDomain3D');
            if (mpmDomain) {
                const hasMpm = model.connections.some(c => c.toNode === coupler.id && (c.toPort === 'mpm' || c.toPort === 'mpm_domain'));
                if (!hasMpm) {
                    model.connections.push({
                        fromNode: mpmDomain.id,
                        fromPort: 'mpm_out',
                        toNode: coupler.id,
                        toPort: 'mpm'
                    });
                    changed = true;
                }
            }
        }

        const mpmFsiCouplers2D = model.nodes.filter(n => n.type === 'FSICoupler2D');
        for (const coupler of mpmFsiCouplers2D) {
            const cfdSolver = model.nodes.find(s => s.type === 'CFDSolver2D');
            if (cfdSolver) {
                const hasCfd = model.connections.some(c => c.toNode === coupler.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver'));
                if (!hasCfd) {
                    model.connections.push({
                        fromNode: cfdSolver.id,
                        fromPort: 'telemetry',
                        toNode: coupler.id,
                        toPort: 'cfd'
                    });
                    changed = true;
                }
            }
            const mpmDomain = model.nodes.find(s => s.type === 'MPMDomain2D');
            if (mpmDomain) {
                const hasMpm = model.connections.some(c => c.toNode === coupler.id && (c.toPort === 'mpm' || c.toPort === 'mpm_domain'));
                if (!hasMpm) {
                    model.connections.push({
                        fromNode: mpmDomain.id,
                        fromPort: 'mpm_out',
                        toNode: coupler.id,
                        toPort: 'mpm'
                    });
                    changed = true;
                }
            }
        }

        // 11. Auto-heal CAD Geometry & Obstacle connections
        const geomNodes = model.nodes.filter(n => ['STLGeometry', 'PrimitiveGeometry3D', 'Obstacle3D', 'Obstacle'].includes(n.type));
        for (const geom of geomNodes) {
            const isGeom3D = geom.type === 'STLGeometry' || geom.type === 'PrimitiveGeometry3D' || geom.type === 'Obstacle3D';
            if (isGeom3D) {
                // If there is an MPMObject3D or SPHObject3D with shape_type STL without an stl connection, connect it
                const mpmStlObj = model.nodes.find(n => (n.type === 'MPMObject3D' || n.type === 'SPHObject3D') && n.parameters?.shape_type === 'STL' && !model.connections.some(c => c.toNode === n.id && c.toPort === 'stl'));
                if (mpmStlObj && geom.type === 'STLGeometry') {
                    model.connections.push({
                        fromNode: geom.id,
                        fromPort: 'stl',
                        toNode: mpmStlObj.id,
                        toPort: 'stl'
                    });
                    changed = true;
                    continue;
                }
                // Otherwise connect to CFDSolver3D if present
                const cfdSolver = model.nodes.find(s => s.type === 'CFDSolver3D');
                if (cfdSolver) {
                    const isConnected = model.connections.some(c => c.fromNode === geom.id && c.toNode === cfdSolver.id && c.toPort === 'stl');
                    if (!isConnected) {
                        model.connections.push({
                            fromNode: geom.id,
                            fromPort: 'stl',
                            toNode: cfdSolver.id,
                            toPort: 'stl'
                        });
                        changed = true;
                    }
                }
            } else if (geom.type === 'Obstacle') {
                const cfdSolver2D = model.nodes.find(s => s.type === 'CFDSolver2D');
                if (cfdSolver2D) {
                    const isConnected = model.connections.some(c => c.fromNode === geom.id && c.toNode === cfdSolver2D.id && (c.toPort === 'obstacle' || c.toPort === 'in'));
                    if (!isConnected) {
                        model.connections.push({
                            fromNode: geom.id,
                            fromPort: 'obstacle',
                            toNode: cfdSolver2D.id,
                            toPort: 'obstacle'
                        });
                        changed = true;
                    }
                }
            }
        }

        // Clean up connections pointing to non-existent nodes
        const nodeIds = new Set(model.nodes.map(n => n.id));
        const validConns = model.connections.filter(c => nodeIds.has(c.fromNode) && nodeIds.has(c.toNode));
        if (validConns.length !== model.connections.length) {
            model.connections = validConns;
            changed = true;
        }

        // Ensure model has valid views and activeViewId
        if (!model.views || !Array.isArray(model.views) || model.views.length === 0) {
            const vpNode = model.nodes.find(n => n.type === 'Telemetry3DViewport');
            const meshNode = model.nodes.find(n => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh');
            const solverNode = model.nodes.find(n => n.type === 'CFDSolver3D');

            const carrierSlices = (vpNode?.parameters?.slices && Array.isArray(vpNode.parameters.slices))
                ? vpNode.parameters.slices
                : ((meshNode?.parameters?.slices && Array.isArray(meshNode.parameters.slices))
                    ? meshNode.parameters.slices
                    : ((solverNode?.parameters?.slices && Array.isArray(solverNode.parameters.slices))
                        ? solverNode.parameters.slices
                        : null));

            const defaultSlices: ModelViewSlice[] = carrierSlices && carrierSlices.length > 0
                ? carrierSlices.map((s: any) => ({
                    axis: s.axis || 'xy',
                    offset: s.offset !== undefined ? Number(s.offset) : 0.5,
                    quantity: s.quantity || (s.quantities?.[0]) || 'pressure',
                    colormap: s.colormap || 'rainbow',
                    opacity: s.opacity !== undefined ? Number(s.opacity) : 1.0,
                    enabled: s.enabled !== false,
                    stride: s.stride !== undefined ? Number(s.stride) : 1,
                    smooth_contours: s.smooth_contours !== undefined ? Boolean(s.smooth_contours) : true,
                    contour_levels: s.contour_levels !== undefined ? Number(s.contour_levels) : 0
                }))
                : [
                    { axis: 'xy', offset: 0.5, quantity: 'pressure', colormap: 'rainbow', opacity: 1.0, enabled: true, stride: 1, smooth_contours: true, contour_levels: 0 }
                ];

            const pitch = vpNode?.parameters?.camera_pitch !== undefined ? Number(vpNode.parameters.camera_pitch) : 0.42;
            const yaw = vpNode?.parameters?.camera_yaw !== undefined ? Number(vpNode.parameters.camera_yaw) : 2.356;
            const distance = vpNode?.parameters?.camera_distance !== undefined ? Number(vpNode.parameters.camera_distance) : 1.35;
            const targetX = vpNode?.parameters?.target_x !== undefined ? Number(vpNode.parameters.target_x) : 0.0;
            const targetY = vpNode?.parameters?.target_y !== undefined ? Number(vpNode.parameters.target_y) : 0.0;
            const targetZ = vpNode?.parameters?.target_z !== undefined ? Number(vpNode.parameters.target_z) : 0.0;
            const fov = vpNode?.parameters?.camera_fov !== undefined ? Number(vpNode.parameters.camera_fov) : 45.0;

            const toggles: ModelViewToggles = {
                show_grid: vpNode?.parameters?.show_grid !== false,
                show_grid_box: vpNode?.parameters?.show_grid_box !== false,
                cell_edges: Boolean(vpNode?.parameters?.cell_edges),
                show_stl: vpNode?.parameters?.show_stl !== false,
                stl_opacity: vpNode?.parameters?.stl_opacity !== undefined ? Number(vpNode.parameters.stl_opacity) : 0.5,
                show_obstacles: vpNode?.parameters?.show_obstacles !== false,
                obstacles_opacity: vpNode?.parameters?.obstacles_opacity !== undefined ? Number(vpNode.parameters.obstacles_opacity) : 1.0,
                refresh_rate: vpNode?.parameters?.refresh_rate !== undefined ? Number(vpNode.parameters.refresh_rate) : 0.5
            };

            model.views = [
                {
                    id: 'view-default',
                    name: 'Default View',
                    camera: {
                        pitch,
                        yaw,
                        distance,
                        target: [targetX, targetY, targetZ],
                        usePerspective: true,
                        fov
                    },
                    slices: defaultSlices,
                    toggles
                }
            ];
            model.activeViewId = 'view-default';
            changed = true;
        } else if (!model.activeViewId || !model.views.some(v => v.id === model.activeViewId)) {
            model.activeViewId = model.views[0].id;
            changed = true;
        }

        if (model.refresh_rate === undefined || model.refresh_rate === null || isNaN(Number(model.refresh_rate)) || Number(model.refresh_rate) <= 0) {
            const vpNode = model.nodes.find(n => n.type === 'Telemetry3DViewport');
            const contourNode = model.nodes.find(n => n.type === 'TelemetryContour');
            const graphNode = model.nodes.find(n => n.type === 'TelemetryGraph');
            const activeView = model.views?.find(v => v.id === model.activeViewId) || model.views?.[0];
            const candidateRate = vpNode?.parameters?.refresh_rate ?? contourNode?.parameters?.refresh_rate ?? graphNode?.parameters?.refresh_rate ?? activeView?.toggles?.refresh_rate ?? 0.5;
            model.refresh_rate = Number(candidateRate) || 0.5;
            model.fps = StateManager.rateToFps(model.refresh_rate);
            changed = true;
        }
        if (model.fps === undefined || model.fps === null || isNaN(Number(model.fps)) || Number(model.fps) <= 0) {
            model.fps = StateManager.rateToFps(model.refresh_rate ?? 0.5);
            changed = true;
        }
        if (model.views && model.views.length > 0) {
            const activeView = model.views.find(v => v.id === model.activeViewId) || model.views[0];
            if (activeView) {
                activeView.toggles = activeView.toggles || {};
                if (activeView.toggles.refresh_rate !== model.refresh_rate || activeView.toggles.fps !== model.fps) {
                    activeView.toggles.refresh_rate = model.refresh_rate;
                    activeView.toggles.fps = model.fps;
                    changed = true;
                }
            }
        }

        return changed;
    }

    public healDuplicateNodeIds(targetAppState: AppState = this.appState): void {
        const seenIds = new Set<string>();
        const allRenames = new Map<string, string>();

        Object.values(targetAppState.models).forEach(model => {
            const modelIdMap = new Map<string, string>();

            model.nodes.forEach(node => {
                if (seenIds.has(node.id)) {
                    const prefix = node.id.replace(/-\d+$/, '');
                    let index = 1;
                    let newId = `${prefix}-${index}`;
                    while (seenIds.has(newId)) {
                        index++;
                        newId = `${prefix}-${index}`;
                    }
                    console.warn(`[HEAL] Renaming duplicate node ID ${node.id} to ${newId} in model "${model.name}"`);
                    modelIdMap.set(node.id, newId);
                    allRenames.set(node.id, newId);
                    
                    if (this.selectedNodeId === node.id) {
                        this.selectedNodeId = newId;
                    }
                    
                    node.id = newId;
                }
                seenIds.add(node.id);
            });

            if (modelIdMap.size > 0) {
                model.connections.forEach(conn => {
                    if (modelIdMap.has(conn.fromNode)) {
                        conn.fromNode = modelIdMap.get(conn.fromNode)!;
                    }
                    if (modelIdMap.has(conn.toNode)) {
                        conn.toNode = modelIdMap.get(conn.toNode)!;
                    }
                });
            }
        });

        if (allRenames.size > 0) {
            targetAppState.workspaces.forEach(ws => {
                ws.connections.forEach(conn => {
                    if (allRenames.has(conn.fromNode)) {
                        conn.fromNode = allRenames.get(conn.fromNode)!;
                    }
                    if (allRenames.has(conn.toNode)) {
                        conn.toNode = allRenames.get(conn.toNode)!;
                    }
                });

                const updatePanelTargetId = (layoutNode: LayoutNode) => {
                    if (!layoutNode) return;
                    if (layoutNode.type === 'panel') {
                        if (layoutNode.targetNodeId && allRenames.has(layoutNode.targetNodeId)) {
                            layoutNode.targetNodeId = allRenames.get(layoutNode.targetNodeId)!;
                        }
                    } else if (layoutNode.type === 'split') {
                        updatePanelTargetId(layoutNode.firstChild);
                        updatePanelTargetId(layoutNode.secondChild);
                    }
                };
                updatePanelTargetId(ws.layout);
            });
        }

        this.unSmergeWorkspaceModels(targetAppState);
    }

    public unSmergeWorkspaceModels(targetAppState: AppState = this.appState): void {
        const solverTypes = ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MPMDomain2D', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'FSICoupler2D', 'FSICoupler3D', 'FEMFSICoupler3D', 'DomainMesh', 'DomainMesh2D', 'SparseDomainMesh2D', 'DomainMesh3D', 'SparseDomainMesh3D'];

        Object.values(targetAppState.models).forEach(model => {
            const firstByType = new Map<string, Node>();
            const duplicateIds = new Set<string>();
            const replacementMap = new Map<string, string>();
            const hasCFD3D = model.nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain');
            const hasMPM3D = model.nodes.some(n => n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D');
            const hasCFD2D = model.nodes.some(n => n.type === 'CFDSolver2D');
            const hasMPM2D = model.nodes.some(n => n.type === 'MPMDomain2D');
            const allowDualMesh3D = hasCFD3D && hasMPM3D;
            const allowDualMesh2D = hasCFD2D && hasMPM2D;

            model.nodes.forEach(n => {
                if (solverTypes.includes(n.type)) {
                    const isMeshCanonical = isDomainMesh3DNode(n.type) || isDomainMesh2DNode(n.type) || n.type === 'DomainMesh';
                    const canonicalType = (isDomainMesh3DNode(n.type) && !allowDualMesh3D)
                        ? 'DomainMesh3D'
                        : ((isDomainMesh2DNode(n.type) && !allowDualMesh2D) ? 'DomainMesh2D' : n.type);
                    const prev = firstByType.get(canonicalType);
                    if (prev) {
                        if (isMeshCanonical) {
                            // Keep the newly added mesh node (later in array) and replace the older mesh node
                            duplicateIds.add(prev.id);
                            replacementMap.set(prev.id, n.id);
                            firstByType.set(canonicalType, n);
                        } else {
                            duplicateIds.add(n.id);
                            replacementMap.set(n.id, prev.id);
                        }
                    } else {
                        firstByType.set(canonicalType, n);
                    }
                }
            });

            if (duplicateIds.size > 0) {
                console.warn(`[UNSMERGE] Purging ${duplicateIds.size} duplicate solver/mesh nodes from model "${model.name}"`);
                model.connections.forEach(c => {
                    if (replacementMap.has(c.fromNode)) c.fromNode = replacementMap.get(c.fromNode)!;
                    if (replacementMap.has(c.toNode)) c.toNode = replacementMap.get(c.toNode)!;
                });
                if (this.selectedNodeId && replacementMap.has(this.selectedNodeId)) {
                    this.selectedNodeId = replacementMap.get(this.selectedNodeId)!;
                }
                model.nodes = model.nodes.filter(n => !duplicateIds.has(n.id));
                model.connections = model.connections.filter(c => !duplicateIds.has(c.fromNode) && !duplicateIds.has(c.toNode));
            }

            const nodeIdsInModel = new Set(model.nodes.map(n => n.id));
            model.connections = model.connections.filter(c => nodeIdsInModel.has(c.fromNode) && nodeIdsInModel.has(c.toNode));
        });
    }

    private healNodes(nodes: Node[], stateObj?: { nodes: Node[], connections: Connection[] }): void {
        nodes.forEach(node => {
            if ((node.type as any) === 'VirtualGauges3D') {
                node.type = 'VirtualGauges';
            }
            if ((node.type as any) === 'MPMMaterialSteel' || (node.type as any) === 'MPMMaterial' || (node.type as any) === 'MaterialSteel') {
                node.type = 'Material';
            }
            if (node.type === 'RemapNode') {
                node.type = 'Remap1DTo2DNode';
            }
            if (node.type === 'TriggerLocation') {
                node.type = 'DetonatorLocation';
            }
            if (node.type === 'TriggerLocation3D') {
                node.type = 'DetonatorLocation3D';
            }
            if (node.type === 'DetonatorLocation') {
                if (node.parameters) {
                    if (node.parameters.trigger_r !== undefined && node.parameters.detonator_r === undefined) {
                        node.parameters.detonator_r = node.parameters.trigger_r;
                    }
                    if (node.parameters.trigger_z !== undefined && node.parameters.detonator_z === undefined) {
                        node.parameters.detonator_z = node.parameters.trigger_z;
                    }
                    if (node.parameters.trigger_radius !== undefined && node.parameters.detonator_radius === undefined) {
                        node.parameters.detonator_radius = node.parameters.trigger_radius;
                    }
                    if (node.parameters.time_delay === undefined && node.parameters.detonator_time !== undefined) {
                        node.parameters.time_delay = Number(node.parameters.detonator_time);
                    }
                    if (node.parameters.time_delay === undefined) node.parameters.time_delay = 0.0;
                    if (node.parameters.track_mpm_velocity === undefined) node.parameters.track_mpm_velocity = false;
                    delete node.parameters.trigger_r;
                    delete node.parameters.trigger_z;
                    delete node.parameters.trigger_radius;
                    delete node.parameters.trigger_time;
                }
            }
            if (node.type === 'DetonatorLocation3D') {
                if (node.parameters) {
                    if (node.parameters.trigger_x !== undefined && node.parameters.detonator_x === undefined) {
                        node.parameters.detonator_x = node.parameters.trigger_x;
                    }
                    if (node.parameters.trigger_y !== undefined && node.parameters.detonator_y === undefined) {
                        node.parameters.detonator_y = node.parameters.trigger_y;
                    }
                    if (node.parameters.trigger_z !== undefined && node.parameters.detonator_z === undefined) {
                        node.parameters.detonator_z = node.parameters.trigger_z;
                    }
                    if (node.parameters.trigger_radius !== undefined && node.parameters.detonator_radius === undefined) {
                        node.parameters.detonator_radius = node.parameters.trigger_radius;
                    }
                    if (node.parameters.time_delay === undefined && node.parameters.detonator_time !== undefined) {
                        node.parameters.time_delay = Number(node.parameters.detonator_time);
                    }
                    if (node.parameters.time_delay === undefined) node.parameters.time_delay = 0.0;
                    if (node.parameters.track_mpm_velocity === undefined) node.parameters.track_mpm_velocity = false;
                    delete node.parameters.trigger_x;
                    delete node.parameters.trigger_y;
                    delete node.parameters.trigger_z;
                    delete node.parameters.trigger_radius;
                    delete node.parameters.trigger_time;
                }
            }
            node.inputs = this.getDefaultInputs(node.type);
            node.outputs = this.getDefaultOutputs(node.type);
        });

        if (stateObj && stateObj.connections) {
            stateObj.connections.forEach(c => {
                if (c.toPort === 'trigger') c.toPort = 'detonator';
                if (c.fromPort === 'trigger') c.fromPort = 'detonator';
            });
        }

        // Auto-heal: re-route CFDSolver3D.mesh connections that point to a RefinementMesh3D
        // (old scene format). Trace back to the DomainMesh3D and re-wire directly.
        const model = stateObj || Object.values(this.appState.models).find(m => m.nodes === nodes);
        if (model) {
            const solverNodes = model.nodes.filter(n => n.type === 'CFDSolver3D');
            for (const solver of solverNodes) {
                const meshConnIdx = model.connections.findIndex(
                    c => c.toNode === solver.id && c.toPort === 'mesh'
                );
                if (meshConnIdx === -1) continue;
                const meshConn = model.connections[meshConnIdx];
                const srcNode = model.nodes.find(n => n.id === meshConn.fromNode);
                if (!srcNode || (srcNode.type as string) !== 'RefinementMesh3D') continue;

                // Trace the parent_mesh chain to find the DomainMesh3D root
                let curr: Node | undefined = srcNode;
                let depth = 0;
                while (curr && (curr.type as string) === 'RefinementMesh3D' && depth < 20) {
                    const parentConn = model.connections.find(c => c.toNode === curr!.id && c.toPort === 'parent_mesh');
                    if (!parentConn) break;
                    curr = model.nodes.find(n => n.id === parentConn.fromNode);
                    depth++;
                }
                if (curr && isDomainMesh3DNode(curr.type)) {
                    console.warn(`[HEAL] Re-routing CFDSolver3D.mesh from RefinementMesh3D "${meshConn.fromNode}" to DomainMesh3D "${curr.id}"`);
                    model.connections[meshConnIdx] = {
                        fromNode: curr.id,
                        fromPort: 'mesh',
                        toNode: solver.id,
                        toPort: 'mesh'
                    };
                }
            }
        }

        const defaults = NODE_DEFAULT_PARAMETERS;

        // Auto-heal RemapNode -> Remap1DTo2DNode
        nodes.forEach(node => {
            if (node.type === 'RemapNode') {
                node.type = 'Remap1DTo2DNode';
            }
        });

        nodes.forEach(node => {
            if (!node.parameters) {
                node.parameters = {};
            }
            if (node.type === 'PrimitiveGeometry3D') {
                const prims = node.parameters.primitives || [];
                prims.forEach((prim: any, idx: number) => {
                    if (prim.name === undefined) {
                        prim.name = `${prim.type.charAt(0).toUpperCase() + prim.type.slice(1)} ${idx + 1}`;
                    }
                    if (prim.subtractive === undefined) {
                        prim.subtractive = false;
                    }
                    if (prim.voxelization_method === undefined) {
                        prim.voxelization_method = 'use_node_default';
                    }
                });
            }
            if (node.type === 'STLGeometry') {
                if (node.parameters['origin_mode'] === undefined) {
                    node.parameters['origin_mode'] = 'CAD Origin';
                }
                if (node.parameters['scale_x'] === undefined) node.parameters['scale_x'] = 1.0;
                if (node.parameters['scale_y'] === undefined) node.parameters['scale_y'] = 1.0;
                if (node.parameters['scale_z'] === undefined) node.parameters['scale_z'] = 1.0;
                if (node.parameters['pos_x'] === undefined) node.parameters['pos_x'] = 0.0;
                if (node.parameters['pos_y'] === undefined) node.parameters['pos_y'] = 0.0;
                if (node.parameters['pos_z'] === undefined) node.parameters['pos_z'] = 0.0;
                if (node.parameters['rot_x'] === undefined) node.parameters['rot_x'] = 0.0;
                if (node.parameters['rot_y'] === undefined) node.parameters['rot_y'] = 0.0;
                if (node.parameters['rot_z'] === undefined) node.parameters['rot_z'] = 0.0;
            }
            if (node.type === 'MPMObject3D' || node.type === 'SPHObject3D') {
                if (node.parameters['origin_mode'] === undefined) {
                    node.parameters['origin_mode'] = 'CAD Origin';
                }
                if (node.parameters['rot_x'] === undefined) node.parameters['rot_x'] = 0.0;
                if (node.parameters['rot_y'] === undefined) node.parameters['rot_y'] = 0.0;
                if (node.parameters['rot_z'] === undefined) node.parameters['rot_z'] = 0.0;
            }
            if (node.type === 'Material') {
                if (!isAirMaterialNode(node)) {
                    delete node.parameters['ambient_air_target'];
                }
            }
            if (node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D') {
                delete node.parameters['time_step'];
            }
            if (node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D') {
                delete node.parameters['output_mode'];
                delete node.parameters['output_interval'];
            }
            if (node.type === 'CFDSolver') {
                delete node.parameters['connected_detonators'];
                delete node.parameters['device'];
                delete node.parameters['enable_vtk'];
                delete node.parameters['plot_stride'];
                delete node.parameters['refresh_rate'];
                delete node.parameters['mesh_type'];
                delete node.parameters['amr_max_levels'];
                delete node.parameters['amr_threshold'];
                delete node.parameters['amr_coarsen_ratio'];
                if (node.parameters['init_mode'] === 'From1D' || node.parameters['init_mode'] === 'From2D') {
                    node.parameters['init_mode'] = 'Multi-Material JWL';
                }
            }
            if (node.type === 'VirtualGauges') {
                delete node.parameters['channel'];
                delete node.parameters['sample_rate'];
                delete node.parameters['plot_stride'];
                delete node.parameters['storage_backend'];
            }
            if (node.type === 'Remap1DTo2DNode') {
                delete node.parameters['trigger_type'];
                delete node.parameters['trigger_val'];
                delete node.parameters['remap_time'];
                delete node.parameters['target_cell_size'];
                delete node.parameters['interpolation_method'];
            }
            if (node.type === 'Remap1DTo3DNode') {
                if (node.parameters['explosive_x'] === undefined && node.parameters['center_x'] !== undefined) {
                    node.parameters['explosive_x'] = node.parameters['center_x'];
                }
                if (node.parameters['explosive_y'] === undefined && node.parameters['center_y'] !== undefined) {
                    node.parameters['explosive_y'] = node.parameters['center_y'];
                }
                if (node.parameters['explosive_z'] === undefined && node.parameters['center_z'] !== undefined) {
                    node.parameters['explosive_z'] = node.parameters['center_z'];
                }
                delete node.parameters['center_x'];
                delete node.parameters['center_y'];
                delete node.parameters['center_z'];
                delete node.parameters['trigger_type'];
                delete node.parameters['trigger_val'];
                delete node.parameters['remap_time'];
                delete node.parameters['target_cell_size'];
                delete node.parameters['interpolation_method'];
            }
            if (node.type === 'Remap2DTo3DNode') {
                if (node.parameters['explosive_x'] === undefined && node.parameters['center_x'] !== undefined) {
                    node.parameters['explosive_x'] = node.parameters['center_x'];
                }
                if (node.parameters['explosive_y'] === undefined && node.parameters['center_y'] !== undefined) {
                    node.parameters['explosive_y'] = node.parameters['center_y'];
                }
                if (node.parameters['explosive_z'] === undefined && node.parameters['z_offset'] !== undefined) {
                    node.parameters['explosive_z'] = node.parameters['z_offset'];
                }
                delete node.parameters['center_x'];
                delete node.parameters['center_y'];
                delete node.parameters['z_offset'];
                delete node.parameters['trigger_type'];
                delete node.parameters['trigger_val'];
                delete node.parameters['remap_time'];
                delete node.parameters['target_cell_size'];
                delete node.parameters['interpolation_method'];
            }
            if (node.type === 'Charge1D') {
                delete node.parameters['charge_shape'];
                delete node.parameters['charge_opacity'];
            }
            if (node.type === 'CFDSolver3D') {
                delete node.parameters['stl_file'];
                delete node.parameters['geometry_hash'];
                delete node.parameters['mesh_type'];
                delete node.parameters['amr_max_levels'];
                delete node.parameters['amr_threshold'];
                delete node.parameters['amr_coarsen_ratio'];
                delete node.parameters['amr_tile_size'];
            }
            if (node.type === 'FEMDomain3D') {
                delete node.parameters['contact_stiffness'];
                delete node.parameters['contact_penalty'];
                delete node.parameters['friction_coefficient'];
                delete node.parameters['subcycles'];
                delete node.parameters['domain_size_x'];
                delete node.parameters['domain_size_y'];
                delete node.parameters['domain_size_z'];
                delete node.parameters['cfl_factor'];
            }
            if (node.type === 'FEMFSICoupler3D') {
                delete node.parameters['steps'];
            }
            if (node.type === 'FEMObject3D') {
                delete node.parameters['failure_strain'];
                delete node.parameters['tensile_failure_stress'];
                delete node.parameters['bulk_viscosity_b1'];
                delete node.parameters['bulk_viscosity_b2'];
                delete node.parameters['timestep_erosion_factor'];
                delete node.parameters['length'];

                // Sync mesh_source <-> shape_type and ensure origin_mode
                if (node.parameters['mesh_source'] && !node.parameters['shape_type']) {
                    const src = node.parameters['mesh_source'];
                    if (src === 'LS-DYNA Keyword File') node.parameters['shape_type'] = 'LS-DYNA File';
                    else if (src === 'STL File') node.parameters['shape_type'] = 'STL';
                    else if (src === 'Cylinder Generator') node.parameters['shape_type'] = 'Cylinder';
                    else if (src === 'Plate Generator') node.parameters['shape_type'] = 'Plate';
                    else if (src === 'Box Generator') node.parameters['shape_type'] = 'Box';
                }
                if (!node.parameters['shape_type']) node.parameters['shape_type'] = 'Box';
                const st = node.parameters['shape_type'];
                node.parameters['mesh_source'] = st === 'Cylinder' ? 'Cylinder Generator' : (st === 'STL' ? 'STL File' : (st === 'Plate' || st === 'Shell' ? 'Plate Generator' : (st === 'LS-DYNA File' ? 'LS-DYNA Keyword File' : 'Box Generator')));
                if (!node.parameters['origin_mode']) node.parameters['origin_mode'] = 'Center';
                if (!node.parameters['element_topology']) node.parameters['element_topology'] = 'Inherit Domain';
            }
            if (node.type === 'DomainMesh') {
                delete node.parameters['dimension'];
                delete node.parameters['y_min_bc'];
                delete node.parameters['y_max_bc'];
                delete node.parameters['z_min_bc'];
                delete node.parameters['z_max_bc'];
                if (node.parameters['x_min_bc'] !== undefined) {
                    node.parameters['left_bc'] = node.parameters['x_min_bc'];
                    delete node.parameters['x_min_bc'];
                }
                if (node.parameters['x_max_bc'] !== undefined) {
                    node.parameters['right_bc'] = node.parameters['x_max_bc'];
                    delete node.parameters['x_max_bc'];
                }
                // 1D spherical origin r = 0 is strictly a Reflecting symmetry axis
                node.parameters['left_bc'] = 'Reflecting';
                if (!['Transmitting', 'Reflecting', 'Terminate'].includes(node.parameters['right_bc'])) {
                    node.parameters['right_bc'] = 'Transmitting';
                }
            }
            if (isDomainMesh3DNode(node.type)) {
                if (node.parameters['xmin'] === undefined && node.parameters['origin_x'] !== undefined) {
                    const ox = Number(node.parameters['origin_x'] ?? 0.0);
                    const dx = Number(node.parameters['dim_x'] ?? 1.0);
                    node.parameters['xmin'] = ox;
                    node.parameters['xmax'] = ox + dx;
                }
                if (node.parameters['ymin'] === undefined && node.parameters['origin_y'] !== undefined) {
                    const oy = Number(node.parameters['origin_y'] ?? 0.0);
                    const dy = Number(node.parameters['dim_y'] ?? 1.0);
                    node.parameters['ymin'] = oy;
                    node.parameters['ymax'] = oy + dy;
                }
                if (node.parameters['zmin'] === undefined && node.parameters['origin_z'] !== undefined) {
                    const oz = Number(node.parameters['origin_z'] ?? 0.0);
                    const dz = Number(node.parameters['dim_z'] ?? 1.0);
                    node.parameters['zmin'] = oz;
                    node.parameters['zmax'] = oz + dz;
                }
                delete node.parameters['dim_x'];
                delete node.parameters['dim_y'];
                delete node.parameters['dim_z'];
                delete node.parameters['origin_x'];
                delete node.parameters['origin_y'];
                delete node.parameters['origin_z'];
            }
            if (node.type === 'Telemetry3DViewport') {
                if (node.parameters['rebarRadius'] !== undefined && node.parameters['beamRadius'] === undefined) {
                    node.parameters['beamRadius'] = node.parameters['rebarRadius'];
                }
                if (node.parameters['rebarSolid'] !== undefined && node.parameters['beamSolid'] === undefined) {
                    node.parameters['beamSolid'] = node.parameters['rebarSolid'];
                }
                if (node.parameters['rebarWireframe'] !== undefined && node.parameters['beamWireframe'] === undefined) {
                    node.parameters['beamWireframe'] = node.parameters['rebarWireframe'];
                }
                delete node.parameters['rebarRadius'];
                delete node.parameters['rebarSolid'];
                delete node.parameters['rebarWireframe'];
                delete node.parameters['vtk_dir'];
                delete node.parameters['export_slices'];
                delete node.parameters['export_volumes'];
                delete node.parameters['custom_filename'];
                delete node.parameters['step_interval'];
                delete node.parameters['time_interval'];
                delete node.parameters['vtk_format'];
            }

            // Clean residual submesh keys
            delete node.parameters['submesh_x'];
            delete node.parameters['submesh_y'];
            delete node.parameters['submesh_z'];
            delete node.parameters['submesh_size_x'];
            delete node.parameters['submesh_size_y'];
            delete node.parameters['submesh_size_z'];
            delete node.parameters['refinement_level'];
            delete node.parameters['refinement_opacity'];

            if (!node.displayMode) {
                node.displayMode = 'expanded';
            }
            // Self-healing: Mass always dominates charge definition.
            // If charge_mass is missing or <= 0, compute charge_mass from geometry and density.
            if (node.type === 'Charge1D' || node.type === 'Charge2D' || node.type === 'Charge3D') {
                let rho = 1630.0;
                let model: { nodes: Node[], connections: Connection[] } | null = stateObj || null;
                if (!model) {
                    model = Object.values(this.appState.models).find(m => m.nodes.some(n => n.id === node.id)) || null;
                }
                if (model) {
                    const conn = model.connections.find(c => c.toNode === node.id && c.toPort === 'material');
                    const matNode = conn ? model.nodes.find(n => n.id === conn.fromNode) : null;
                    if (matNode && matNode.type === 'Material') {
                        const matType = matNode.parameters?.material_type || 'Air';
                        if (isIdealGasChargeModel(matNode.parameters?.material_model) || matType === 'Ideal Gas Charge') {
                            rho = Number(matNode.parameters?.ideal_rho_0 ?? 1630.0);
                        } else {
                            rho = Number(matNode.parameters?.rho ?? 1630.0);
                        }
                    }
                }
                const shape = node.parameters['charge_shape'] || 'Sphere';
                const currentMass = Number(node.parameters['charge_mass']);
                if (isNaN(currentMass) || currentMass <= 0) {
                    if (shape === 'Sphere') {
                        const radius = Number(node.parameters['charge_radius'] !== undefined ? node.parameters['charge_radius'] : 0.1);
                        node.parameters['charge_mass'] = (4.0 / 3.0) * Math.PI * Math.pow(radius, 3.0) * rho;
                    } else if (shape === 'Cylinder') {
                        const radius = Number(node.parameters['charge_radius'] !== undefined ? node.parameters['charge_radius'] : 0.1);
                        const height = Number(node.parameters['charge_height'] !== undefined ? node.parameters['charge_height'] : 0.2);
                        node.parameters['charge_mass'] = Math.PI * radius * radius * height * rho;
                        if (node.parameters['charge_aspect_ratio'] === undefined && radius > 0) {
                            node.parameters['charge_aspect_ratio'] = height / (2.0 * radius);
                        }
                    } else if (shape === 'Block') {
                        const lx = Number(node.parameters['charge_lx'] !== undefined ? node.parameters['charge_lx'] : 0.2);
                        const ly = Number(node.parameters['charge_ly'] !== undefined ? node.parameters['charge_ly'] : 0.2);
                        const lz = Number(node.parameters['charge_lz'] !== undefined ? node.parameters['charge_lz'] : 0.2);
                        node.parameters['charge_mass'] = lx * ly * lz * rho;
                    }
                }
            }
            if ((node.type === 'Charge2D' || node.type === 'Charge3D') && node.parameters['charge_aspect_ratio'] === undefined) {
                const radius = Number(node.parameters['charge_radius'] !== undefined ? node.parameters['charge_radius'] : 0.1);
                const height = Number(node.parameters['charge_height'] !== undefined ? node.parameters['charge_height'] : 0.2);
                node.parameters['charge_aspect_ratio'] = (radius > 0 && height > 0) ? (height / (2.0 * radius)) : 1.0;
            }
            const nodeDefaults = defaults[node.type];
            if (nodeDefaults) {
                for (const [key, val] of Object.entries(nodeDefaults)) {
                    if (node.parameters[key] === undefined) {
                        node.parameters[key] = val;
                    }
                }
            }
            // Sync logic
            let model: { nodes: Node[], connections: Connection[] } | null = stateObj || null;
            if (!model) {
                model = Object.values(this.appState.models).find(m => m.nodes.some(n => n.id === node.id)) || null;
            }
            syncExplosiveParameters(node, node.parameters, model);
            syncMPMMaterialParameters(node, node.parameters);
            syncFEMObjectParameters(node, node.parameters, undefined, model);
        });
    }

    importWorkspace(workspace: Workspace, models: Model[]): void {
        const appStateCopy = JSON.parse(JSON.stringify(this.appState)) as AppState;
        
        models.forEach(model => {
            appStateCopy.models[model.id] = model;
        });

        const existingWsIdx = appStateCopy.workspaces.findIndex(w => w.id === workspace.id);
        if (existingWsIdx !== -1) {
            appStateCopy.workspaces[existingWsIdx] = workspace;
        } else {
            appStateCopy.workspaces.push(workspace);
        }

        appStateCopy.activeWorkspaceId = workspace.id;

        this.loadAppState(appStateCopy);
    }

    getDefaultInputs(type: NodeType): Port[] {
        switch (type) {
            case 'ThePainter': return [{ id: 'mesh', label: 'Mesh' }, { id: 'air', label: 'Air' }, { id: 'explosive', label: 'Charge' }];
            case 'CFDSolver': return [
                { id: 'mesh', label: 'Mesh' },
                { id: 'air', label: 'Air' },
                { id: 'charge', label: 'Charge' },
                { id: 'in', label: 'Initial State (Legacy)' }
            ];
            case 'TelemetryText': return [
                { id: 'in', label: 'Stream 1' },
                { id: 'in_2', label: 'Stream 2' }
            ];
            case 'TelemetryGraph': return [{ id: 'in', label: 'Data Stream' }];
            case 'CFDSolver2D': return [
                { id: 'mesh', label: 'Mesh' },
                { id: 'air', label: 'Air' },
                { id: 'charge', label: 'Charge' },
                { id: 'explosive', label: 'Charge (Legacy)' },
                { id: 'detonator', label: 'Detonator' },
                { id: 'obstacle', label: 'Obstacle' },
                { id: 'hardware', label: 'Hardware' },
                { id: 'remap', label: 'Remap' }
            ];
            case 'Charge1D':
            case 'Charge2D': return [{ id: 'material', label: 'Material' }];
            case 'RemapNode':
            case 'Remap1DTo2DNode':
            case 'Remap1DTo3DNode': return [{ id: 'in', label: '1D Solver' }];
            case 'Remap2DTo3DNode': return [{ id: 'in', label: '2D Solver' }];
            case 'Remap3DTo3DNode': return [{ id: 'in', label: '3D Solver' }];
            case 'TelemetryContour': return [
                { id: 'in', label: 'CFD Stream' },
                { id: 'mpm_in', label: 'MPM Stream' }
            ];
            case 'VTKOutput': return [{ id: 'in', label: 'Solver' }];
            case 'VirtualGauges': return [{ id: 'in', label: 'Solver Output' }];
            case 'CFDSolver3D': return [
                { id: 'mesh', label: 'Mesh' },
                { id: 'air', label: 'Air' },
                { id: 'charge', label: 'Charge' },
                { id: 'detonator', label: 'Detonator' },
                { id: 'stl', label: 'STL Geometry' },
                { id: 'gauges', label: 'Gauges' },
                { id: 'remap', label: 'Remap' }
            ];
            case 'Charge3D': return [{ id: 'material', label: 'Material' }];
            case 'Telemetry3DViewport': return [{ id: 'in', label: 'Data Stream' }];
            case 'MPMDomain2D': return [{ id: 'mesh', label: 'Grid' }, { id: 'detonator', label: 'Detonator' }, { id: 'objects', label: 'MPM Objects' }];
            case 'MPMDomain3D': return [{ id: 'mesh', label: 'Grid' }, { id: 'detonator', label: 'Detonator' }, { id: 'objects', label: 'MPM Objects' }, { id: 'couplers', label: 'Contact Couplers' }];
            case 'SPHDomain3D': return [{ id: 'mesh', label: 'Domain Bounds (Opt)' }, { id: 'detonator', label: 'Detonator' }, { id: 'objects', label: 'SPH / Particle Objects' }, { id: 'couplers', label: 'Contact Couplers' }];
            case 'MPMObject2D': return [{ id: 'material', label: 'Material' }];
            case 'MPMObject3D':
            case 'SPHObject3D': return [{ id: 'material', label: 'Material' }, { id: 'stl', label: 'STL Geometry' }];
            case 'MPMContactCoupler3D': return [{ id: 'objects', label: 'MPM Objects (Bonded)' }];
            case 'FSICoupler2D': return [{ id: 'cfd', label: 'CFD Solver' }, { id: 'mpm', label: 'MPM Solver' }];
            case 'FSICoupler3D': return [{ id: 'cfd', label: 'CFD Solver 3D' }, { id: 'mpm', label: 'MPM Solver 3D' }];
            case 'FEMDomain3D': return [{ id: 'mesh', label: 'Structural Mesh / Parts' }, { id: 'material', label: 'Material' }, { id: 'detonator', label: 'Detonator' }];
            case 'FEMObject3D': return [{ id: 'material', label: 'Material' }, { id: 'stl', label: 'STL Geometry' }, { id: 'importer', label: 'LS-DYNA File' }];
            case 'FEMBeam3D':
            case 'FEMRebar3D': return [{ id: 'material', label: 'Material' }];
            case 'LSDynaImporter3D': return [{ id: 'material', label: 'Material' }];
            case 'FEMFSICoupler3D': return [{ id: 'cfd', label: 'CFD Solver 3D' }, { id: 'fem', label: 'FEM Solver 3D' }];
            case 'MarineHarbourDomain': return [
                { id: 'mesh', label: 'Domain Mesh' },
                { id: 'air', label: 'Atmospheric Air' },
                { id: 'water', label: 'Seawater Column' },
                { id: 'charge', label: 'Explosive Charge' },
                { id: 'seabed', label: 'Seabed Foundation' },
                { id: 'detonator', label: 'Detonator Spec' }
            ];
            default: return [];
        }
    }

    getDefaultOutputs(type: NodeType): Port[] {
        switch (type) {
            case 'DomainMesh': return [{ id: 'out', label: 'Mesh' }];
            case 'Material': return [{ id: 'out', label: 'Material' }];
            case 'Charge1D':
            case 'Charge2D': return [{ id: 'out', label: 'Charge' }];
            case 'ThePainter': return [{ id: 'out', label: 'State' }];
            case 'CFDSolver': return [{ id: 'telemetry', label: 'Telemetry' }];
            case 'DomainMesh2D':
            case 'SparseDomainMesh2D': return [{ id: 'mesh', label: 'Mesh Spec' }];
            case 'DetonatorLocation':
            case 'DetonatorLocation3D':
            case 'TriggerLocation':
            case 'TriggerLocation3D': return [{ id: 'detonator', label: 'Detonator Spec' }];
            case 'RemapNode':
            case 'Remap1DTo2DNode':
            case 'Remap1DTo3DNode':
            case 'Remap2DTo3DNode':
            case 'Remap3DTo3DNode': return [{ id: 'remap', label: 'Remap Spec' }];
            case 'HardwareConfig': return [{ id: 'hardware', label: 'Hardware Spec' }];
            case 'CFDSolver2D': return [{ id: 'telemetry', label: 'Telemetry' }];
            case 'DomainMesh3D':
            case 'SparseDomainMesh3D': return [{ id: 'mesh', label: 'Mesh Spec' }];
            case 'Charge3D': return [{ id: 'out', label: 'Charge Spec' }];
            case 'CFDSolver3D': return [{ id: 'telemetry', label: 'Telemetry' }];
            case 'VirtualGauges': return [{ id: 'out', label: 'Gauges Spec' }];
            case 'MPMDomain2D':
            case 'MPMDomain3D': return [{ id: 'telemetry', label: 'Telemetry' }, { id: 'mpm_out', label: 'MPM State' }];
            case 'SPHDomain3D': return [{ id: 'telemetry', label: 'Telemetry' }, { id: 'sph_out', label: 'SPH State' }];
            case 'MPMObject2D':
            case 'MPMObject3D':
            case 'SPHObject3D': return [{ id: 'out', label: 'Object Spec' }];
            case 'MPMContactCoupler3D': return [{ id: 'out', label: 'Coupled Group Spec' }];
            case 'FSICoupler2D':
            case 'FSICoupler3D': return [{ id: 'telemetry', label: 'Telemetry' }];
            case 'FEMDomain3D': return [{ id: 'telemetry', label: 'Telemetry' }, { id: 'fem_out', label: 'FEM State' }];
            case 'FEMObject3D': return [{ id: 'out', label: 'Object Spec' }];
            case 'FEMBeam3D':
            case 'FEMRebar3D': return [{ id: 'out', label: 'Beam Spec' }];
            case 'LSDynaImporter3D': return [{ id: 'out', label: 'Structural Mesh' }];
            case 'FEMFSICoupler3D': return [{ id: 'telemetry', label: 'Telemetry' }];
            case 'MarineHarbourDomain': return [{ id: 'telemetry', label: 'Telemetry' }, { id: 'undex_out', label: 'UNDEX State' }];
            case 'STLGeometry':
            case 'PrimitiveGeometry3D':
            case 'Obstacle3D': return [{ id: 'stl', label: 'Obstacle Mesh' }];
            case 'Obstacle': return [{ id: 'obstacle', label: 'Obstacle Spec' }];
            default: return [];
        }
    }

    isMeshSparseSupported(nodeId: string, modelId?: string): boolean {
        const targetModelId = modelId || this.getActiveModelId();
        if (!targetModelId || !this.appState.models[targetModelId]) return false;
        const model = this.appState.models[targetModelId];
        const node = model.nodes.find(n => n.id === nodeId);
        if (!node || (!isDomainMesh3DNode(node.type) && !isDomainMesh2DNode(node.type))) return false;

        const fvSolverTypes = new Set(['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain']);
        const mpmSolverTypes = new Set(['MPMDomain2D', 'MPMDomain3D', 'SPHDomain3D']);
        const conns = model.connections || [];

        const connectedSolvers = conns
            .filter(c => c.fromNode === nodeId || c.toNode === nodeId)
            .map(c => model.nodes.find(n => n.id === (c.fromNode === nodeId ? c.toNode : c.fromNode)))
            .filter((n): n is Node => !!n);

        if (connectedSolvers.some(s => fvSolverTypes.has(s.type))) {
            return false;
        }
        if (connectedSolvers.length === 0) {
            const hasFV = model.nodes.some(n => fvSolverTypes.has(n.type));
            const hasMPM = model.nodes.some(n => mpmSolverTypes.has(n.type));
            if (hasFV && !hasMPM) {
                return false;
            }
        }
        return true;
    }

    toggleMeshSparsity(nodeId: string, modelId?: string): NodeType | null {
        const targetModelId = modelId || this.getActiveModelId();
        if (!targetModelId || !this.appState.models[targetModelId]) return null;
        const model = this.appState.models[targetModelId];
        const node = model.nodes.find(n => n.id === nodeId);
        if (!node) return null;

        let newType: NodeType | null = null;
        if (node.type === 'DomainMesh3D') newType = 'SparseDomainMesh3D';
        else if (node.type === 'SparseDomainMesh3D') newType = 'DomainMesh3D';
        else if (node.type === 'DomainMesh2D') newType = 'SparseDomainMesh2D';
        else if (node.type === 'SparseDomainMesh2D') newType = 'DomainMesh2D';
        if (!newType) return null;

        if ((newType === 'SparseDomainMesh3D' || newType === 'SparseDomainMesh2D') && !this.isMeshSparseSupported(nodeId, targetModelId)) {
            return null;
        }

        node.type = newType;
        if (node.parameters) {
            const curName = String(node.parameters['name'] || '');
            if (!curName || curName === 'Domain Mesh 3D' || curName === 'Sparse Domain Mesh 3D' || curName === 'DomainMesh3D' || curName === 'SparseDomainMesh3D') {
                if (newType === 'SparseDomainMesh3D') node.parameters['name'] = 'Sparse Domain Mesh 3D';
                else if (newType === 'DomainMesh3D') node.parameters['name'] = 'Domain Mesh 3D';
            } else if (curName === 'Domain Mesh 2D' || curName === 'Sparse Domain Mesh 2D' || curName === 'DomainMesh2D' || curName === 'SparseDomainMesh2D') {
                if (newType === 'SparseDomainMesh2D') node.parameters['name'] = 'Sparse Domain Mesh 2D';
                else if (newType === 'DomainMesh2D') node.parameters['name'] = 'Domain Mesh 2D';
            }
        }
        node.inputs = this.getDefaultInputs(newType);
        node.outputs = this.getDefaultOutputs(newType);
        this.setModelStatus(targetModelId, 'UNINITIALIZED');
        this.notifyListeners();
        return newType;
    }

    registerSTLVertices(filePath: string, vertices: Float32Array): STLGeometryMeta {
        const meta = registerSTLVertices(filePath, vertices);
        this.notifyDerivedStatsChanged();
        return meta;
    }

    selectNode(modelId: string, nodeId: string | null): void {
        if (modelId) {
            this.setActiveModel(modelId);
        }
        this.setSelectedNode(nodeId);
    }

    getDefaultParameters(type: NodeType): Record<string, any> {
        if (NODE_DEFAULT_PARAMETERS[type]) {
            return JSON.parse(JSON.stringify(NODE_DEFAULT_PARAMETERS[type]));
        }
        return {};
    }
}


export function createDefaultWorkstationLayout(suffix: string = ''): LayoutNode {
    const s = suffix ? `-${suffix}` : '';
    return {
        type: 'split',
        id: `split-menu-root${s}`,
        direction: 'vertical',
        ratio: 0.035,
        firstChild: {
            type: 'panel',
            id: `panel-menu-bar${s}`,
            panelType: 'MENU_BAR',
            targetNodeId: null
        },
        secondChild: {
            type: 'split',
            id: `split-root${s}`,
            direction: 'horizontal',
            ratio: 0.24,
            firstChild: {
                type: 'split',
                id: `split-left${s}`,
                direction: 'vertical',
                ratio: 0.45,
                firstChild: {
                    type: 'panel',
                    id: `panel-pipeline${s}`,
                    panelType: 'PIPELINE_BROWSER',
                    targetNodeId: null
                },
                secondChild: {
                    type: 'panel',
                    id: `panel-property-grid${s}`,
                    panelType: 'PROPERTY_GRID',
                    targetNodeId: null
                }
            },
            secondChild: {
                type: 'split',
                id: `split-right${s}`,
                direction: 'vertical',
                ratio: 0.82,
                firstChild: {
                    type: 'panel',
                    id: `panel-stage${s}`,
                    panelType: 'VIEWPORT',
                    targetNodeId: null
                },
                secondChild: {
                    type: 'panel',
                    id: `panel-transport${s}`,
                    panelType: 'TRANSPORT_BAR',
                    targetNodeId: null
                }
            }
        }
    };
}

export function attachTransportBarToLayout(node: LayoutNode, wsId: string): { root: LayoutNode; attached: boolean } {
    if (!node) return { root: node, attached: false };
    if (hasPanelType(node, 'TRANSPORT_BAR')) {
        return { root: node, attached: false };
    }

    function wrapViewport(current: LayoutNode): { node: LayoutNode; wrapped: boolean } {
        if (!current) return { node: current, wrapped: false };
        if (current.type === 'panel' && (current.panelType === 'VIEWPORT' || (current.panelType as any) === 'MULTI_VIEW_STAGE')) {
            const s = wsId ? `-${wsId}` : '';
            const splitNode: SplitNode = {
                type: 'split',
                id: `split-right${s}`,
                direction: 'vertical',
                ratio: 0.82,
                firstChild: current,
                secondChild: {
                    type: 'panel',
                    id: `panel-transport${s}`,
                    panelType: 'TRANSPORT_BAR',
                    targetNodeId: null
                }
            };
            return { node: splitNode, wrapped: true };
        }
        if (current.type === 'split') {
            const left = wrapViewport(current.firstChild);
            if (left.wrapped) {
                current.firstChild = left.node;
                return { node: current, wrapped: true };
            }
            const right = wrapViewport(current.secondChild);
            if (right.wrapped) {
                current.secondChild = right.node;
                return { node: current, wrapped: true };
            }
        }
        return { node: current, wrapped: false };
    }

    const res = wrapViewport(node);
    return { root: res.node, attached: res.wrapped };
}

function normalizeLayoutPanels(node: LayoutNode): boolean {
    if (!node) return false;
    let changed = false;
    if (node.type === 'panel') {
        if ((node.panelType as any) === 'MULTI_VIEW_STAGE') {
            node.panelType = 'VIEWPORT';
            changed = true;
        }
    } else if (node.type === 'split') {
        changed = normalizeLayoutPanels(node.firstChild) || changed;
        changed = normalizeLayoutPanels(node.secondChild) || changed;
    }
    return changed;
}

export function hasPanelType(node: LayoutNode, type: PanelType): boolean {
    if (!node) return false;
    if (node.type === 'panel') {
        return node.panelType === type;
    }
    return hasPanelType(node.firstChild, type) || hasPanelType(node.secondChild, type);
}

function ensureMenuBar(node: LayoutNode): LayoutNode {
    if (hasPanelType(node, 'MENU_BAR')) {
        return node;
    }
    return {
        type: 'split',
        id: 'split-menu-root',
        direction: 'vertical',
        ratio: 0.035,
        firstChild: {
            type: 'panel',
            id: 'panel-menu-bar',
            panelType: 'MENU_BAR',
            targetNodeId: null
        },
        secondChild: node
    };
}

function syncQuantityRanges(node: Node, parameters: Record<string, any>, merged: Record<string, any>) {
    if (node.type !== 'Telemetry3DViewport') return;

    if (!merged.quantity_ranges) {
        merged.quantity_ranges = { ...DEFAULT_QUANTITY_RANGES };
    }

    syncLegacyParamsToQuantityStyles(merged, parameters, node.parameters);

    const slices = merged.slices || [];
    const focusedIdx = merged.focusedSliceIndex !== undefined ? merged.focusedSliceIndex : 0;
    const slice = slices[focusedIdx] || slices[0] || { quantities: ['pressure'] };
    const rawQty = slice.quantities?.[0] || 'pressure';
    const cQty = canonicalizeQuantity(rawQty);

    const style = getQuantityStyle(merged, cQty);
    merged.min_val = style.minVal;
    merged.max_val = style.maxVal;
}


function constrainAllSlices(model: any): boolean {
    const meshNode = model.nodes.find((n: any) => isDomainMesh3DNode(n.type));
    if (!meshNode) return false;

    const xmin = Number(meshNode.parameters?.xmin ?? 0.0);
    const xmax = Number(meshNode.parameters?.xmax ?? 1.0);
    const ymin = Number(meshNode.parameters?.ymin ?? 0.0);
    const ymax = Number(meshNode.parameters?.ymax ?? 1.0);
    const zmin = Number(meshNode.parameters?.zmin ?? 0.0);
    const zmax = Number(meshNode.parameters?.zmax ?? 1.0);

    let totalChanged = false;
    model.nodes.forEach((node: any) => {
        if (node.type === 'Telemetry3DViewport') {
            if (!node.parameters.quantity_ranges) {
                node.parameters.quantity_ranges = {
                    pressure: [101325.0, 101325.0 * 100.0],
                    density: [1.2, 100.0],
                    velocity: [0.0, 1000.0],
                    energy: [200000.0, 10000000.0],
                    species1: [0.0, 1.0],
                    species2: [0.0, 1.0],
                    species3: [0.0, 1.0],
                    solid: [0.0, 1.0]
                };
                totalChanged = true;
            }
        }

        if (node.parameters?.slices && Array.isArray(node.parameters.slices)) {
            let changed = false;
            const slices = node.parameters.slices.map((slice: any) => {
                let minVal = 0.0;
                let maxVal = 1.0;
                if (slice.axis === 'xy') {
                    minVal = zmin;
                    maxVal = zmax;
                } else if (slice.axis === 'xz') {
                    minVal = ymin;
                    maxVal = ymax;
                } else if (slice.axis === 'yz') {
                    minVal = xmin;
                    maxVal = xmax;
                }

                const offset = slice.offset !== undefined ? Number(slice.offset) : (minVal + maxVal) / 2;
                const clamped = Math.max(minVal, Math.min(maxVal, offset));
                if (Math.abs(clamped - offset) > 1e-6) {
                    changed = true;
                    return { ...slice, offset: clamped };
                }
                return slice;
            });

            if (changed) {
                node.parameters.slices = slices;
                totalChanged = true;
            }
        }
    });
    return totalChanged;
}

function syncExplosiveParameters(node: Node, parameters: Record<string, any>, state: { nodes: Node[], connections: Connection[] } | null, updatedKey?: string): void {
    if (node.type !== 'Charge1D' && node.type !== 'Charge2D' && node.type !== 'Charge3D') {
        return;
    }

    const shape = parameters['charge_shape'] || 'Sphere';
    
    let rho = 1630.0;
    if (state) {
        let matNode: any = null;
        const conn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'material' || c.toPort === 'explosive')) || (c.fromNode === node.id && (c.fromPort === 'material' || c.fromPort === 'explosive')));
        if (conn) {
            const otherId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
            matNode = state.nodes.find(n => n.id === otherId);
        } else if (parameters['material']) {
            matNode = state.nodes.find(n => n.id === parameters['material']);
        }
        if (!matNode) {
            matNode = state.nodes.find(n => n.type === 'Material' && n.parameters?.material_type !== 'Air');
        }
        if (matNode && matNode.type === 'Material') {
            const matType = matNode.parameters?.material_type || 'Air';
            if (isIdealGasChargeModel(matNode.parameters?.material_model) || matType === 'Ideal Gas Charge') {
                rho = Number(matNode.parameters?.density ?? matNode.parameters?.ideal_rho_0 ?? 1630.0);
            } else {
                rho = Number(matNode.parameters?.rho ?? matNode.parameters?.density ?? 1630.0);
            }
        }
    }

    let height = Number(parameters['charge_height'] !== undefined ? parameters['charge_height'] : 0.2);
    let radius = Number(parameters['charge_radius'] !== undefined ? parameters['charge_radius'] : 0.1);
    let mass = Number(parameters['charge_mass'] !== undefined ? parameters['charge_mass'] : 0.0);
    let ar = Number(parameters['charge_aspect_ratio'] !== undefined ? parameters['charge_aspect_ratio'] : (height > 0 && radius > 0 ? height / (2.0 * radius) : 1.0));
    if (isNaN(ar) || ar <= 0) ar = 1.0;

    const lx = Number(parameters['charge_lx'] !== undefined ? parameters['charge_lx'] : 0.2);
    const ly = Number(parameters['charge_ly'] !== undefined ? parameters['charge_ly'] : 0.2);
    const lz = Number(parameters['charge_lz'] !== undefined ? parameters['charge_lz'] : 0.2);

    if (shape === 'Cylinder') {
        // Mass is dominant for Cylinder:
        // Changing radius or aspect ratio does NOT change mass, but changes the complementary parameter.
        if (updatedKey === 'charge_aspect_ratio') {
            ar = Number(parameters['charge_aspect_ratio']);
            if (ar > 0 && mass > 0 && rho > 0) {
                // R = (M / (2 * pi * rho * AR))^(1/3)
                radius = Math.cbrt(mass / (2.0 * Math.PI * rho * ar));
                height = 2.0 * radius * ar;
                parameters['charge_radius'] = radius;
                parameters['charge_height'] = height;
                parameters['charge_aspect_ratio'] = ar;
            }
        } else if (updatedKey === 'charge_radius') {
            radius = Number(parameters['charge_radius']);
            if (radius > 0 && mass > 0 && rho > 0) {
                // H = M / (pi * rho * R^2)
                height = mass / (Math.PI * rho * radius * radius);
                ar = height / (2.0 * radius);
                parameters['charge_height'] = height;
                parameters['charge_aspect_ratio'] = ar;
                parameters['charge_radius'] = radius;
            }
        } else if (updatedKey === 'charge_height') {
            height = Number(parameters['charge_height']);
            if (height > 0 && mass > 0 && rho > 0) {
                // R = sqrt(M / (pi * rho * H))
                radius = Math.sqrt(mass / (Math.PI * rho * height));
                ar = height / (2.0 * radius);
                parameters['charge_radius'] = radius;
                parameters['charge_aspect_ratio'] = ar;
                parameters['charge_height'] = height;
            }
        } else if (updatedKey === 'charge_mass') {
            mass = Number(parameters['charge_mass']);
            if (mass > 0 && rho > 0 && ar > 0) {
                radius = Math.cbrt(mass / (2.0 * Math.PI * rho * ar));
                height = 2.0 * radius * ar;
                parameters['charge_radius'] = radius;
                parameters['charge_height'] = height;
                parameters['charge_aspect_ratio'] = ar;
            }
        } else {
            // General sync (initial load, shape change, rho change, etc.)
            if (mass > 0 && rho > 0) {
                if (ar <= 0) ar = (height > 0 && radius > 0) ? height / (2.0 * radius) : 1.0;
                radius = Math.cbrt(mass / (2.0 * Math.PI * rho * ar));
                height = 2.0 * radius * ar;
                parameters['charge_radius'] = radius;
                parameters['charge_height'] = height;
                parameters['charge_aspect_ratio'] = ar;
            } else if (radius > 0 && height > 0) {
                mass = Math.PI * radius * radius * height * rho;
                ar = height / (2.0 * radius);
                parameters['charge_mass'] = mass;
                parameters['charge_aspect_ratio'] = ar;
            }
        }
    } else if (shape === 'Block') {
        if (updatedKey === 'charge_lx' || updatedKey === 'charge_ly' || updatedKey === 'charge_lz') {
            parameters['charge_mass'] = lx * ly * lz * rho;
        } else {
            if (mass > 0 && rho > 0) {
                const currentVolume = lx * ly * lz;
                if (currentVolume > 0) {
                    const targetVolume = mass / rho;
                    const scaleFactor = Math.cbrt(targetVolume / currentVolume);
                    parameters['charge_lx'] = lx * scaleFactor;
                    parameters['charge_ly'] = ly * scaleFactor;
                    parameters['charge_lz'] = lz * scaleFactor;
                } else {
                    const size = Math.cbrt(mass / rho);
                    parameters['charge_lx'] = size;
                    parameters['charge_ly'] = size;
                    parameters['charge_lz'] = size;
                }
            }
        }
    } else { // Sphere
        if (updatedKey === 'charge_radius') {
            parameters['charge_mass'] = (4.0 / 3.0) * Math.PI * Math.pow(radius, 3.0) * rho;
        } else {
            if (mass > 0 && rho > 0) {
                parameters['charge_radius'] = Math.cbrt((3.0 * mass) / (4.0 * Math.PI * rho));
            }
        }
    }
}

export interface MeshCounts {
    dimension: string;
    n_cells: number;
    nr: number;
    nz: number;
    nx: number;
    ny: number;
    totalCells: number;
    cellSize: number;
    radius?: number;
    max_r?: number;
    max_z?: number;
    xmin?: number;
    xmax?: number;
    ymin?: number;
    ymax?: number;
    zmin?: number;
    zmax?: number;
    dim_x: number;
    dim_y: number;
    dim_z: number;
    volume: number;
}

export function resolveMeshCounts(node: Node, state?: SimulationState): MeshCounts {
    const cellSize = Number(node.parameters['cell_size'] ?? 0.001);
    if (node.type === 'DomainMesh') {
        const radius = Number(node.parameters['domain_radius'] ?? 1.0);
        const n_cells = Math.max(1, Math.round(radius / cellSize));
        return { dimension: '1D', n_cells, nr: 0, nz: 0, nx: 0, ny: 0, totalCells: n_cells, cellSize, radius, dim_x: radius, dim_y: 0, dim_z: 0, volume: 0 };
    } else if (isDomainMesh2DNode(node.type)) {
        const max_r = Number(node.parameters['max_r'] ?? 1.0);
        const max_z = Number(node.parameters['max_z'] ?? 1.0);
        const nr = Math.max(1, Math.round(max_r / cellSize));
        const nz = Math.max(1, Math.round(max_z / cellSize));
        return { dimension: '2D', n_cells: nr * nz, nr, nz, nx: 0, ny: 0, totalCells: nr * nz, cellSize, max_r, max_z, dim_x: max_r, dim_y: 0, dim_z: max_z, volume: 0 };
    } else if (isDomainMesh3DNode(node.type)) {
        const xmin = Number(node.parameters['xmin'] ?? 0.0);
        const xmax = Number(node.parameters['xmax'] ?? 1.0);
        const ymin = Number(node.parameters['ymin'] ?? 0.0);
        const ymax = Number(node.parameters['ymax'] ?? 1.0);
        const zmin = Number(node.parameters['zmin'] ?? 0.0);
        const zmax = Number(node.parameters['zmax'] ?? 1.0);

        const dim_x = Math.max(0.0001, xmax - xmin);
        const dim_y = Math.max(0.0001, ymax - ymin);
        const dim_z = Math.max(0.0001, zmax - zmin);
        const nx = Math.max(1, Math.round(dim_x / cellSize));
        const ny = Math.max(1, Math.round(dim_y / cellSize));
        const nz = Math.max(1, Math.round(dim_z / cellSize));
        const totalCells = nx * ny * nz;
        const volume = dim_x * dim_y * dim_z;

        return { dimension: '3D', n_cells: totalCells, nr: 0, nz, nx, ny, totalCells, cellSize, xmin, xmax, ymin, ymax, zmin, zmax, dim_x, dim_y, dim_z, volume };
    } else if (node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D' || node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D' || node.type === 'MPMDomain2D' || node.type === 'MarineHarbourDomain') {
        let meshNode: Node | undefined;
        if (state) {
            const meshConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in')) ||
                (c.fromNode === node.id && c.fromPort === 'mesh')
            );
            if (meshConn) {
                meshNode = state.nodes.find(n => n.id === (meshConn.toNode === node.id ? meshConn.fromNode : meshConn.toNode));
            }
            if (!meshNode && node.parameters?.mesh) {
                meshNode = state.nodes.find(n => n.id === node.parameters.mesh);
            }
            if (!meshNode) {
                if (node.type === 'CFDSolver3D' || node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D' || node.type === 'MarineHarbourDomain') {
                    meshNode = state.nodes.find(n => isDomainMesh3DNode(n.type));
                } else if (node.type === 'CFDSolver2D' || node.type === 'MPMDomain2D') {
                    meshNode = state.nodes.find(n => isDomainMesh2DNode(n.type));
                } else {
                    meshNode = state.nodes.find(n => n.type === 'DomainMesh');
                }
            }
        }
        if (meshNode) {
            return resolveMeshCounts(meshNode, state);
        }
        return { dimension: (node.type === 'CFDSolver3D' || node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D' || node.type === 'MarineHarbourDomain') ? '3D' : ((node.type === 'CFDSolver2D' || node.type === 'MPMDomain2D') ? '2D' : '1D'), n_cells: 0, nr: 0, nz: 0, nx: 0, ny: 0, totalCells: 0, cellSize: 0.001, dim_x: 0, dim_y: 0, dim_z: 0, volume: 0 };
    }
    return { dimension: '3D', n_cells: 0, nr: 0, nz: 0, nx: 0, ny: 0, totalCells: 0, cellSize: 0.001, dim_x: 0, dim_y: 0, dim_z: 0, volume: 0 };
}

export interface CFDMemoryBreakdown {
    bytesPerCell: number;
    totalBytes: number;
    memoryMB: number;
    memoryGB: number;
    formattedMemory: string;
    isCpu: boolean;
    isDouble: boolean;
    isMultiMat: boolean;
    schemeName: string;
    fluxScheme: string;
    precisionLabel: string;
    deviceLabel: string;
    schemeShort: string;
    matShort: string;
    fluxShort: string;
    precShort: string;
}

export function calculateCFDMemory(node: Node, state?: SimulationState, totalCells?: number): CFDMemoryBreakdown {
    // 1. Resolve fresh target CFD solver node & mesh node
    let solverNode: Node | undefined;
    if (['CFDSolver3D', 'CFDSolver2D', 'CFDSolver', 'FSICoupler3D', 'FEMFSICoupler3D', 'FSICoupler2D'].includes(node.type)) {
        solverNode = node;
    } else if (state) {
        const conn = state.connections.find(c => (c.fromNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in')) || (c.toNode === node.id && (c.fromPort === 'mesh' || c.fromPort === 'in')));
        if (conn) {
            const otherId = conn.fromNode === node.id ? conn.toNode : conn.fromNode;
            solverNode = state.nodes.find(n => n.id === otherId && ['CFDSolver3D', 'CFDSolver2D', 'CFDSolver', 'FSICoupler3D', 'FEMFSICoupler3D', 'FSICoupler2D'].includes(n.type));
        }
        if (!solverNode) {
            const targetType = isDomainMesh3DNode(node.type) ? 'CFDSolver3D' : (isDomainMesh2DNode(node.type) ? 'CFDSolver2D' : 'CFDSolver');
            solverNode = state.nodes.find(n => n.type === targetType || (targetType === 'CFDSolver3D' && (n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D')));
        }
    }

    const is3D = isDomainMesh3DNode(node.type) || node.type === 'CFDSolver3D' || node.type === 'FSICoupler3D' || node.type === 'FEMFSICoupler3D';
    const is2D = isDomainMesh2DNode(node.type) || node.type === 'CFDSolver2D' || node.type === 'FSICoupler2D';
    const is1D = !is3D && !is2D;

    // Resolve freshest parameters from state or node
    const freshNode = state?.nodes.find(n => n.id === node.id) || node;
    const freshSolver = solverNode ? (state?.nodes.find(n => n.id === solverNode.id) || solverNode) : freshNode;
    const params = { ...(freshNode.parameters || {}), ...(freshSolver.parameters || {}) };
    
    // Precision
    const precision = String(params['precision'] ?? (is1D ? 'double' : 'single')).toLowerCase();
    const isDouble = precision === 'double' || precision === 'float64';
    const realBytes = isDouble ? 8 : 4;
    const precShort = isDouble ? 'Float64' : 'Float32';
    const precisionLabel = isDouble ? 'Double Precision (FP64)' : 'Single Precision (FP32)';

    // Device
    const device = String(params['device'] ?? (is1D ? 'cpu' : 'cuda')).toLowerCase();
    const isCpu = is1D || device === 'cpu';
    const deviceLabel = isCpu ? 'CPU RAM' : 'CUDA VRAM';

    // Multi-Material vs Single-Material (Ideal Gas)
    // Matches backend BlastSolver: Single-Material Ideal Gas is instantiated if init_mode is Ideal Gas,
    // explosive_type is MaterialIdealGas, material_type is Ideal Gas Charge, or multi_material is Disabled.
    const initMode = String(params['init_mode'] ?? '');
    const explosiveType = String(params['explosive_type'] ?? '');
    const materialType = String(params['material_type'] ?? '');
    const isIdealGasExplicit = params['is_ideal_gas'] === true || 
                               params['is_ideal_gas'] === 'true' || 
                               initMode === 'Ideal Gas' || 
                               initMode === 'Single-Material Ideal Gas' || 
                               explosiveType === 'MaterialIdealGas' || 
                               materialType === 'Ideal Gas Charge' ||
                               params['multi_material'] === false ||
                               params['multi_material'] === 'Disabled';

    let isMultiMat = false;
    if (isIdealGasExplicit) {
        isMultiMat = false;
    } else if (params['multi_material'] === true || params['multi_material'] === 'Enabled' || initMode === 'Multi-Material JWL' || initMode.toLowerCase().includes('multi')) {
        isMultiMat = true;
    } else {
        // Check graph topology if init_mode is not explicitly forced
        const hasCharge = state ? state.nodes.some(n => n.type === 'Charge3D' || n.type === 'Charge2D' || n.type === 'Charge1D') : false;
        const hasJwlMaterial = state ? state.nodes.some(n => n.type === 'Material' && ['JWL Detonation Gas', 'JWL Charge'].includes(n.parameters?.material_model || n.parameters?.material_type)) : false;
        const nonAirMaterialCount = state ? state.nodes.filter(n => n.type === 'Material' && n.parameters?.material_model !== 'Ideal Gas' && n.parameters?.material_type !== 'Air').length : 0;
        
        isMultiMat = hasCharge || hasJwlMaterial || nonAirMaterialCount > 0;
    }

    const matShort = isMultiMat ? 'Multi-Mat' : 'Ideal Gas (Single-Mat)';

    // Space-Time Scheme
    let schemeName = String(params['space_time_scheme'] ?? '');
    if (!schemeName) {
        const so = Number(params['spatial_order'] ?? 2);
        const to = Number(params['temporal_order'] ?? 2);
        if (so === 3 || to === 6 || to === 3) schemeName = 'ADER-3 (3rd-Order Space/Time)';
        else if (to === 5) schemeName = 'ADER-2 (2nd-Order Space/Time)';
        else schemeName = 'MUSCL-Hancock (2nd-Order Space/Time)';
    }

    let schemeShort = 'ADER-2';
    let schemeMultiplier = 2; // Default ADER-2: d_states_pred + d_dW_dt (2 tiles)
    if (schemeName.includes('ADER-3')) {
        schemeShort = 'ADER-3';
        schemeMultiplier = 3; // ADER-3: d_states_pred + d_dW_dt + d2W_dt2 tensor scratch (3 tiles)
    } else if (schemeName.includes('ADER-2')) {
        schemeShort = 'ADER-2';
        schemeMultiplier = 2; // ADER-2: d_states_pred + d_dW_dt (2 tiles)
    } else if (schemeName.includes('MUSCL')) {
        schemeShort = 'MUSCL';
        schemeMultiplier = 1; // MUSCL-Hancock: d_states_pred half-step state (1 tile)
    } else if (schemeName.includes('RK') || schemeName.includes('TVD')) {
        schemeShort = 'RK2';
        schemeMultiplier = 1; // RK2 / TVD: U_stage intermediate buffer (1 tile)
    }

    // Flux Scheme
    const rawFlux = String(params['flux_scheme'] ?? 'AUSM+');
    const fluxShort = rawFlux.toLowerCase().includes('rusanov') ? 'Rusanov' :
                      (rawFlux.toLowerCase().includes('ausm') ? 'AUSM+' :
                      (rawFlux.toLowerCase().includes('roe') ? 'Roe' :
                      (rawFlux.toLowerCase().includes('exact') ? 'Exact' :
                      (rawFlux.toLowerCase().includes('hllc') ? 'HLLC' : 'AUSM+'))));

    // Exact Memory Calculation (Bytes per Cell)
    let bytesPerCell = 0;
    if (is3D) {
        // Conservative State
        const numConsVars = isMultiMat ? 9 : 5;
        const consBytes = numConsVars * realBytes;

        // Primitive State + floor status
        const numPrimVars = isMultiMat ? 12 : 8;
        const primBytes = numPrimVars * realBytes + 1;

        // Scheme space-time prediction / staging buffer:
        // ADER-3 = 3 tiles (states_pred, dW_dt, d2W_dt2 tensor scratch)
        // ADER-2 = 2 tiles (states_pred, dW_dt)
        // MUSCL = 1 tile (states_pred)
        // RK2 = 1 tile (U_stage)
        const schemeVars = schemeMultiplier * (isMultiMat ? 9 : 5);
        const schemeBytes = schemeVars * realBytes;

        // Geometry Tile (nx, ny, nz, solid_fraction)
        const geomBytes = 4;

        // Flux workspace scratch:
        // AUSM+ = 0 B (pure interface splitting evaluated in registers)
        // Rusanov = 0.5 B (spectral radius dissipation buffer)
        // Roe / Exact = 4.0 B (matrix eigenvalues / Roe averaged scratch)
        // HLLC = 2.0 B (star region wave speeds)
        let fluxBytes = 0;
        if (fluxShort === 'Rusanov') fluxBytes = 0.5;
        else if (fluxShort === 'Roe' || fluxShort === 'Exact') fluxBytes = 4.0;
        else if (fluxShort === 'HLLC') fluxBytes = 2.0;

        // Tile flags, active indices, UncoveringMaskTile3D, boundary buffers
        const overheadBytes = 0.5;

        bytesPerCell = consBytes + primBytes + schemeBytes + geomBytes + fluxBytes + overheadBytes;
    } else if (is2D) {
        // 2D Axisymmetric / Planar
        const numConsVars = isMultiMat ? 8 : 4;
        const consBytes = numConsVars * realBytes;
        const numPrimVars = isMultiMat ? 9 : 5;
        const primBytes = numPrimVars * realBytes + 1;
        const schemeVars = schemeMultiplier * (isMultiMat ? 8 : 4);
        const schemeBytes = schemeVars * realBytes;
        const geomBytes = 2;
        let fluxBytes = 0;
        if (fluxShort === 'Rusanov') fluxBytes = 0.5;
        else if (fluxShort === 'Roe' || fluxShort === 'Exact') fluxBytes = 2.0;
        else if (fluxShort === 'HLLC') fluxBytes = 1.0;
        const overheadBytes = 0.5;
        bytesPerCell = consBytes + primBytes + schemeBytes + geomBytes + fluxBytes + overheadBytes;
    } else {
        // 1D Spherical Radial (FP64 or FP32)
        const numVars = isMultiMat ? 7 : 4;
        bytesPerCell = (numVars * 2 + 5) * realBytes; // Cons + Prim + Predictor/Limiter
    }

    const cells = totalCells ?? (resolveMeshCounts(node, state).totalCells);
    const totalBytes = cells * bytesPerCell;
    const memoryMB = totalBytes / (1024 * 1024);
    const memoryGB = totalBytes / (1024 * 1024 * 1024);

    let formattedMemory: string;
    if (memoryMB >= 1024) {
        formattedMemory = `${memoryGB.toFixed(2)} GB (${memoryMB.toFixed(1)} MB)`;
    } else {
        formattedMemory = `${memoryMB.toFixed(2)} MB`;
    }

    return {
        bytesPerCell,
        totalBytes,
        memoryMB,
        memoryGB,
        formattedMemory,
        isCpu,
        isDouble,
        isMultiMat,
        schemeName,
        fluxScheme: rawFlux,
        precisionLabel,
        deviceLabel,
        schemeShort,
        matShort,
        fluxShort,
        precShort
    };
}

export function getMeshDisplayHTML(node: Node, state?: SimulationState): string {
    const counts = resolveMeshCounts(node, state);
    const mem = calculateCFDMemory(node, state, counts.totalCells);
    const isSparse = node.type === 'SparseDomainMesh3D' || node.type === 'SparseDomainMesh2D';

    if (counts.dimension === '1D') {
        const n_cells = counts.n_cells;
        return `<div style="background: rgba(56, 189, 248, 0.08); border: 1px solid #38bdf8; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #38bdf8; font-weight: bold; margin-bottom: 2px;">📐 1D Spherical Radial Mesh Specification</div>` +
               `<div>Calculated Grid: <b style="color: #fff;">${n_cells.toLocaleString()} cells</b> (dr = ${(counts.cellSize * 1000).toFixed(2)} mm)</div>` +
               `<div>Domain Radius: <b>${(counts.radius ?? 1.0).toFixed(3)} m</b></div>` +
               `<div>Est. CFD State RAM (CPU): <b style="color: #4ec9b0;">${mem.formattedMemory}</b> <span style="font-size: 10px; color: #94a3b8;">(${mem.schemeShort} · ${mem.matShort} · ${mem.precShort} · ${mem.fluxShort})</span></div>` +
               `</div>`;
    } else if (counts.dimension === '2D') {
        const nr = counts.nr;
        const nz = counts.nz;
        const total = counts.totalCells;
        const ntx = Math.floor((nr + 1 + 7) / 8);
        const nty = Math.floor((nz + 1 + 7) / 8);
        const dirKB = (ntx * nty * 4) / 1024;
        const sparseLine = isSparse
            ? `<div>Sparse 8×8 Tile Directory: <b style="color: #c084fc;">${ntx} × ${nty} tiles</b> (${dirKB.toFixed(1)} KB index · On-Demand MPM Pool)</div>`
            : `<div>Est. CFD State ${mem.isCpu ? 'RAM (CPU)' : 'VRAM'}: <b style="color: #4ec9b0;">${mem.formattedMemory}</b> <span style="font-size: 10px; color: #94a3b8;">(${mem.schemeShort} · ${mem.matShort} · ${mem.precShort} · ${mem.fluxShort})</span></div>`;
        return `<div style="background: rgba(56, 189, 248, 0.08); border: 1px solid ${isSparse ? '#c084fc' : '#38bdf8'}; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: ${isSparse ? '#c084fc' : '#38bdf8'}; font-weight: bold; margin-bottom: 2px;">📐 2D ${isSparse ? 'Sparse Tile (8×8)' : 'Axisymmetric'} Grid Specification</div>` +
               `<div>Virtual Index Grid: <b style="color: #fff;">${nr} x ${nz} cells</b> (Total: <b style="color: #38bdf8;">${total.toLocaleString()}</b>)</div>` +
               `<div>Cell Resolution: <b>dr = dz = ${(counts.cellSize * 1000).toFixed(2)} mm</b></div>` +
               `<div>Domain Bounds: <b>R = ${(counts.max_r ?? 1.0).toFixed(2)} m</b> × <b>Z = ${(counts.max_z ?? 1.0).toFixed(2)} m</b></div>` +
               sparseLine +
               `</div>`;
    } else if (counts.dimension === '3D') {
        const nx = counts.nx;
        const ny = counts.ny;
        const nz = counts.nz;
        const total = counts.totalCells;
        const vol = counts.volume;

        const isMPM = node.type === 'MPMDomain3D' || Boolean(state?.nodes.some(n => n.type === 'MPMDomain3D') && !state?.nodes.some(n => n.type === 'FEMDomain3D'));
        const femDomain = state?.nodes.find(n => n.type === 'FEMDomain3D');
        const mpmDomain = state?.nodes.find(n => n.type === 'MPMDomain3D');
        const isFEMVoxel = Boolean(femDomain && !state?.nodes.some(n => n.type === 'CFDSolver3D') && !mpmDomain);
        const title = isFEMVoxel
            ? '🧱 3D FEM Voxel Lattice Specification'
            : (isSparse ? '🟣 3D Sparse Tile (4×4×4) MPM Grid Specification' : (isMPM ? '📐 MPM Background Grid Specification' : '📐 3D Cartesian Grid Specification'));
        const accentColor = isFEMVoxel ? '#4ade80' : (isSparse ? '#c084fc' : '#38bdf8');
        const ntx = Math.floor((nx + 3) / 4);
        const nty = Math.floor((ny + 3) / 4);
        const ntz = Math.floor((nz + 3) / 4);
        const totalTiles = ntx * nty * ntz;
        let dirMB = (totalTiles * 4) / (1024 * 1024);
        if (totalTiles > 4194304) {
            const estP = mpmDomain ? (resolveMPMCounts(mpmDomain, state).connectedParticles ?? 0) : 0;
            const estActiveTiles = Math.min(totalTiles, Math.max(512, Math.ceil((estP + 63) / 64) * 2 + 256));
            let hashCap = 1024;
            while (hashCap < estActiveTiles * 4) hashCap *= 2;
            dirMB = (hashCap * 12) / (1024 * 1024);
        }
        let memLine = '';
        if (isFEMVoxel && femDomain) {
            const fCounts = resolveFEMCounts(femDomain, state);
            const topoLbl = (fCounts.elementTopology === 'Tet4_ANP' || fCounts.elementTopology === 'Tet4') ? 'Tet4' : 'Hex8';
            memLine = `<div>Discretized Solid Mesh: <b style="color: #4ade80;">${fCounts.totalElements.toLocaleString()} ${topoLbl} elements</b> · ~${fCounts.totalNodes.toLocaleString()} nodes (${fCounts.objCount} bodies)</div>`;
        } else if (isSparse) {
            let pLine = '';
            if (mpmDomain) {
                const mc = resolveMPMCounts(mpmDomain, state);
                const live = mc.liveStats;
                const displayPts = (live && live.activeParticles > 0) ? live.activeParticles : (mc.connectedParticles ?? 0);
                const liveBadge = (live && live.activeParticles > 0)
                    ? ` <span style="background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; border-radius: 3px; padding: 0 3px; font-size: 9px; font-weight: bold;">LIVE</span>`
                    : '';
                pLine = ` · <b style="color: #fff;">${displayPts.toLocaleString()} particles</b>${liveBadge}`;
            }
            const dirLabel = totalTiles > 4194304 ? 'Hash Dir' : 'Dir';
            memLine = `<div>Sparse 4×4×4 Tile Directory: <b style="color: #c084fc;">${ntx}×${nty}×${ntz} tiles</b> (${dirLabel}: <b>${dirMB.toFixed(2)} MB</b> vs Dense MPM: <b>${((total * 104) / (1024 * 1024)).toFixed(1)} MB</b>)${pLine}</div>`;
        } else if (!isMPM) {
            memLine = `<div>Est. CFD State ${mem.isCpu ? 'RAM (CPU)' : 'VRAM'}: <b style="color: #4ec9b0;">${mem.formattedMemory}</b> <span style="font-size: 10px; color: #94a3b8;">(${mem.schemeShort} · ${mem.matShort} · ${mem.precShort} · ${mem.fluxShort})</span></div>`;
        }

        return `<div style="background: rgba(56, 189, 248, 0.08); border: 1px solid ${accentColor}; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: ${accentColor}; font-weight: bold; margin-bottom: 2px;">${title}</div>` +
               `<div>${isFEMVoxel ? 'Background Voxel Lattice' : 'Grid Discretization'}: <b style="color: #fff;">${nx} x ${ny} x ${nz} cells</b> (Total: <b style="color: #38bdf8;">${total.toLocaleString()}</b>)</div>` +
               `<div>${isFEMVoxel ? 'Voxel Element Size' : 'Cell Size'}: <b>dx = dy = dz = ${(counts.cellSize * 1000).toFixed(2)} mm</b></div>` +
               `<div>Domain Box: <b>${(counts.dim_x ?? 1).toFixed(2)}m × ${(counts.dim_y ?? 1).toFixed(2)}m × ${(counts.dim_z ?? 1).toFixed(2)}m</b> (Vol: ${vol.toFixed(4)} m³)</div>` +
               memLine +
               `</div>`;
    }
    return '';
}

export interface DomainBounds3D {
    xmin: number;
    xmax: number;
    ymin: number;
    ymax: number;
    zmin: number;
    zmax: number;
    dim_x: number;
    dim_y: number;
    dim_z: number;
    cellSize: number;
}

export function resolveDomain3DBounds(node?: Node | null, state?: SimulationState | null, model?: Model | null): DomainBounds3D {
    let xmin = 0.0, xmax = 1.0;
    let ymin = 0.0, ymax = 1.0;
    let zmin = 0.0, zmax = 1.0;
    let cellSize = 0.01;

    // 1. If node is directly a DomainMesh3D or SparseDomainMesh3D
    if (node && isDomainMesh3DNode(node.type)) {
        xmin = Number(node.parameters?.xmin ?? node.parameters?.x_min ?? node.parameters?.origin_x ?? 0.0);
        xmax = Number(node.parameters?.xmax ?? node.parameters?.x_max ?? (xmin + Number(node.parameters?.length_x ?? 1.0)));
        ymin = Number(node.parameters?.ymin ?? node.parameters?.y_min ?? node.parameters?.origin_y ?? 0.0);
        ymax = Number(node.parameters?.ymax ?? node.parameters?.y_max ?? (ymin + Number(node.parameters?.length_y ?? 1.0)));
        zmin = Number(node.parameters?.zmin ?? node.parameters?.z_min ?? node.parameters?.origin_z ?? 0.0);
        zmax = Number(node.parameters?.zmax ?? node.parameters?.z_max ?? (zmin + Number(node.parameters?.length_z ?? 1.0)));
        cellSize = Number(node.parameters?.cell_size ?? node.parameters?.dx ?? 0.01);
        return { xmin, xmax, ymin, ymax, zmin, zmax, dim_x: Math.max(1e-5, xmax - xmin), dim_y: Math.max(1e-5, ymax - ymin), dim_z: Math.max(1e-5, zmax - zmin), cellSize };
    }

    // 2. Find target nodes collection
    const nodes = model?.nodes || state?.nodes || [];
    const connections = model?.connections || state?.connections || [];

    if (node && node.type === 'MarineHarbourDomain') {
        const meshConn = connections.find(c => c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in'));
        if (meshConn) {
            const meshNode = nodes.find(n => n.id === meshConn.fromNode);
            if (meshNode && isDomainMesh3DNode(meshNode.type)) {
                return resolveDomain3DBounds(meshNode, state, model);
            }
        }
        xmin = Number(node.parameters?.xmin ?? -10.0);
        xmax = Number(node.parameters?.xmax ?? 10.0);
        ymin = Number(node.parameters?.ymin ?? -10.0);
        ymax = Number(node.parameters?.ymax ?? 10.0);
        zmin = Number(node.parameters?.zmin ?? 0.0);
        zmax = Number(node.parameters?.zmax ?? 15.0);
        cellSize = Number(node.parameters?.cell_size ?? node.parameters?.dx ?? 0.125);
        return { xmin, xmax, ymin, ymax, zmin, zmax, dim_x: Math.max(1e-5, xmax - xmin), dim_y: Math.max(1e-5, ymax - ymin), dim_z: Math.max(1e-5, zmax - zmin), cellSize };
    }

    // Check upstream connection from node if provided
    if (node) {
        const incoming = connections.filter(c => c.toNode === node.id);
        for (const conn of incoming) {
            const upNode = nodes.find(n => n.id === conn.fromNode);
            if (upNode && isDomainMesh3DNode(upNode.type)) {
                return resolveDomain3DBounds(upNode, state, model);
            }
            if (upNode && (upNode.type === 'CFDSolver3D' || upNode.type === 'MPMDomain3D' || upNode.type === 'SPHDomain3D' || upNode.type === 'FEMDomain3D' || upNode.type === 'MarineHarbourDomain')) {
                const solverMeshConn = connections.find(c => c.toNode === upNode.id && (c.toPort === 'mesh' || c.toPort === 'in'));
                if (solverMeshConn) {
                    const meshNode = nodes.find(n => n.id === solverMeshConn.fromNode);
                    if (meshNode && isDomainMesh3DNode(meshNode.type)) {
                        return resolveDomain3DBounds(meshNode, state, model);
                    }
                }
                if (upNode.type === 'MarineHarbourDomain' && upNode.parameters?.xmin !== undefined && upNode.parameters?.xmax !== undefined) {
                    return resolveDomain3DBounds(upNode, state, model);
                }
            }
        }
    }

    // Search model/state for DomainMesh3D / SparseDomainMesh3D
    const meshNode3D = nodes.find(n => isDomainMesh3DNode(n.type));
    if (meshNode3D) {
        return resolveDomain3DBounds(meshNode3D, state, model);
    }

    // Search model/state for MarineHarbourDomain
    const harbourDomain = nodes.find(n => n.type === 'MarineHarbourDomain');
    if (harbourDomain) {
        const meshConn = connections.find(c => c.toNode === harbourDomain.id && (c.toPort === 'mesh' || c.toPort === 'in'));
        if (meshConn) {
            const meshNode = nodes.find(n => n.id === meshConn.fromNode);
            if (meshNode && isDomainMesh3DNode(meshNode.type)) {
                return resolveDomain3DBounds(meshNode, state, model);
            }
        }
        xmin = Number(harbourDomain.parameters?.xmin ?? -10.0);
        xmax = Number(harbourDomain.parameters?.xmax ?? 10.0);
        ymin = Number(harbourDomain.parameters?.ymin ?? -10.0);
        ymax = Number(harbourDomain.parameters?.ymax ?? 10.0);
        zmin = Number(harbourDomain.parameters?.zmin ?? 0.0);
        zmax = Number(harbourDomain.parameters?.zmax ?? 15.0);
        cellSize = Number(harbourDomain.parameters?.cell_size ?? harbourDomain.parameters?.dx ?? 0.125);
        return { xmin, xmax, ymin, ymax, zmin, zmax, dim_x: Math.max(1e-5, xmax - xmin), dim_y: Math.max(1e-5, ymax - ymin), dim_z: Math.max(1e-5, zmax - zmin), cellSize };
    }

    // Search model/state for MPMDomain3D / SPHDomain3D
    const mpmDomain = nodes.find(n => n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D');
    if (mpmDomain && mpmDomain.parameters?.xmin !== undefined && mpmDomain.parameters?.xmax !== undefined) {
        xmin = Number(mpmDomain.parameters.xmin ?? 0.0);
        xmax = Number(mpmDomain.parameters.xmax ?? 1.0);
        ymin = Number(mpmDomain.parameters.ymin ?? 0.0);
        ymax = Number(mpmDomain.parameters.ymax ?? 1.0);
        zmin = Number(mpmDomain.parameters.zmin ?? 0.0);
        zmax = Number(mpmDomain.parameters.zmax ?? 1.0);
        cellSize = Number(mpmDomain.parameters.cell_size ?? 0.01);
        return { xmin, xmax, ymin, ymax, zmin, zmax, dim_x: Math.max(1e-5, xmax - xmin), dim_y: Math.max(1e-5, ymax - ymin), dim_z: Math.max(1e-5, zmax - zmin), cellSize };
    }

    // Search model/state for DomainMesh2D / SparseDomainMesh2D
    const meshNode2D = nodes.find(n => isDomainMesh2DNode(n.type));
    if (meshNode2D) {
        const max_r = Number(meshNode2D.parameters?.max_r ?? 1.0);
        const max_z = Number(meshNode2D.parameters?.max_z ?? 1.0);
        cellSize = Number(meshNode2D.parameters?.cell_size ?? 0.01);
        return { xmin: 0.0, xmax: max_r, ymin: 0.0, ymax: max_r, zmin: 0.0, zmax: max_z, dim_x: max_r, dim_y: max_r, dim_z: max_z, cellSize };
    }

    // Search model/state for DomainMesh 1D
    const meshNode1D = nodes.find(n => n.type === 'DomainMesh');
    if (meshNode1D) {
        const radius = Number(meshNode1D.parameters?.domain_radius ?? 1.0);
        cellSize = Number(meshNode1D.parameters?.cell_size ?? 0.001);
        return { xmin: -radius, xmax: radius, ymin: -radius, ymax: radius, zmin: -radius, zmax: radius, dim_x: 2 * radius, dim_y: 2 * radius, dim_z: 2 * radius, cellSize };
    }

    // Fallback: Check geometric objects in model
    const sphDomain = nodes.find(n => n.type === 'SPHDomain3D');
    const geoNodes = nodes.filter(n => ['FEMObject3D', 'MPMObject3D', 'SPHObject3D', 'PrimitiveGeometry3D', 'Charge3D'].includes(n.type));
    if (geoNodes.length > 0) {
        let minX = Infinity, maxX = -Infinity;
        let minY = Infinity, maxY = -Infinity;
        let minZ = Infinity, maxZ = -Infinity;
        for (const obj of geoNodes) {
            const px = Number(obj.parameters?.pos_x ?? obj.parameters?.charge_x ?? 0.0);
            const py = Number(obj.parameters?.pos_y ?? obj.parameters?.charge_y ?? 0.0);
            const pz = Number(obj.parameters?.pos_z ?? obj.parameters?.charge_z ?? 0.0);
            const sx = Number(obj.parameters?.size_x ?? obj.parameters?.charge_lx ?? obj.parameters?.radius ?? 0.1);
            const sy = Number(obj.parameters?.size_y ?? obj.parameters?.charge_ly ?? obj.parameters?.radius ?? 0.1);
            const sz = Number(obj.parameters?.size_z ?? obj.parameters?.charge_lz ?? obj.parameters?.height ?? 0.1);
            minX = Math.min(minX, px - sx, px);
            maxX = Math.max(maxX, px + sx);
            minY = Math.min(minY, py - sy, py);
            maxY = Math.max(maxY, py + sy);
            minZ = Math.min(minZ, pz - sz, pz);
            maxZ = Math.max(maxZ, pz + sz);
        }
        if (isFinite(minX) && isFinite(maxX) && maxX > minX) {
            const pad = sphDomain ? 0.5 : 0.0;
            const pSpacing = sphDomain ? Number(sphDomain.parameters?.particle_spacing ?? 0) : 0;
            const ppc = sphDomain ? Math.max(1, Number(sphDomain.parameters?.ppc ?? 8)) : 8;
            const effCell = sphDomain ? (pSpacing > 0 ? pSpacing * Math.cbrt(ppc) : 0.02) : cellSize;
            return {
                xmin: minX - pad, xmax: maxX + pad,
                ymin: minY - pad, ymax: maxY + pad,
                zmin: minZ - pad, zmax: maxZ + pad,
                dim_x: (maxX - minX) + 2 * pad,
                dim_y: (maxY - minY) + 2 * pad,
                dim_z: (maxZ - minZ) + 2 * pad,
                cellSize: effCell
            };
        }
    }

    if (sphDomain) {
        const pSpacing = Number(sphDomain.parameters?.particle_spacing ?? 0);
        const ppc = Math.max(1, Number(sphDomain.parameters?.ppc ?? 8));
        const effCell = pSpacing > 0 ? pSpacing * Math.cbrt(ppc) : 0.02;
        return { xmin: -0.5, xmax: 0.5, ymin: -0.5, ymax: 0.5, zmin: -0.5, zmax: 0.5, dim_x: 1.0, dim_y: 1.0, dim_z: 1.0, cellSize: effCell };
    }

    return { xmin: 0.0, xmax: 1.0, ymin: 0.0, ymax: 1.0, zmin: 0.0, zmax: 1.0, dim_x: 1.0, dim_y: 1.0, dim_z: 1.0, cellSize: 0.01 };
}

/**
 * Standardized single convention for slice normal directions across the entire application:
 * - "X-Normal" (YZ cross-section cutting at an X coordinate)
 * - "Y-Normal" (XZ cross-section cutting at a Y coordinate)
 * - "Z-Normal" (XY cross-section cutting at a Z coordinate)
 */
export function getSliceAxisLabel(axis: string | number | undefined | null): 'X-Normal' | 'Y-Normal' | 'Z-Normal' {
    const ax = String(axis ?? 'xy').toLowerCase().trim();
    if (ax === 'yz' || ax === '2' || ax === 'x' || ax.startsWith('x-norm') || ax === 'normal x' || ax === 'x normal') {
        return 'X-Normal';
    } else if (ax === 'xz' || ax === '1' || ax === 'y' || ax.startsWith('y-norm') || ax === 'normal y' || ax === 'y normal') {
        return 'Y-Normal';
    } else {
        return 'Z-Normal';
    }
}

export function resolveSliceDomainBounds(axis: string, node?: Node | null, state?: SimulationState | null, model?: Model | null): { min: number, max: number, step: number } {
    const domain = resolveDomain3DBounds(node, state, model);
    const ax = String(axis || 'xy').toLowerCase().trim();
    let min = domain.zmin;
    let max = domain.zmax;

    if (ax === 'yz' || ax === '2' || ax === 'x' || ax.startsWith('x-norm') || ax === 'normal x' || ax === 'x normal') {
        min = domain.xmin;
        max = domain.xmax;
    } else if (ax === 'xz' || ax === '1' || ax === 'y' || ax.startsWith('y-norm') || ax === 'normal y' || ax === 'y normal') {
        min = domain.ymin;
        max = domain.ymax;
    } else {
        min = domain.zmin;
        max = domain.zmax;
    }

    if (max <= min) {
        max = min + 1.0;
    }

    const span = max - min;
    const step = Math.max(0.00001, Math.min(0.01, span / 200.0));
    return { min, max, step };
}

export interface LiveMPMStats {
    activeParticles: number;
    vramTotalMB: number;
    vramSoAMB: number;
    vramGridMB: number;
    vramDfgsMB: number;
    vramMatGridMB: number;
    activeTiles: number;
    dfgsTiles: number;
    updatedAt: number;
}

export interface STLGeometryMeta {
    volume: number; // Volume in m^3 (unscaled)
    bounds: [number, number, number, number, number, number]; // [minX, maxX, minY, maxY, minZ, maxZ]
    triangleCount: number;
    vertices?: Float32Array; // Raw (untransformed) triangle soup, 9 floats per triangle
}

const stlGeometryCache = new Map<string, STLGeometryMeta>();

export function registerSTLVertices(filePath: string, vertices: Float32Array): STLGeometryMeta {
    if (!filePath || vertices.length < 9) {
        const meta: STLGeometryMeta = { volume: 0.001, bounds: [-0.05, 0.05, -0.05, 0.05, -0.05, 0.05], triangleCount: 0 };
        return meta;
    }

    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;
    let signedVolumeSum = 0.0;

    const numTriangles = Math.floor(vertices.length / 9);
    for (let i = 0; i < numTriangles; i++) {
        const x0 = vertices[i * 9 + 0], y0 = vertices[i * 9 + 1], z0 = vertices[i * 9 + 2];
        const x1 = vertices[i * 9 + 3], y1 = vertices[i * 9 + 4], z1 = vertices[i * 9 + 5];
        const x2 = vertices[i * 9 + 6], y2 = vertices[i * 9 + 7], z2 = vertices[i * 9 + 8];

        minX = Math.min(minX, x0, x1, x2); maxX = Math.max(maxX, x0, x1, x2);
        minY = Math.min(minY, y0, y1, y2); maxY = Math.max(maxY, y0, y1, y2);
        minZ = Math.min(minZ, z0, z1, z2); maxZ = Math.max(maxZ, z0, z1, z2);

        // Signed volume of tetrahedron formed with origin: (1/6) * (v0 . (v1 x v2))
        const v3 = x0 * (y1 * z2 - z1 * y2) - y0 * (x1 * z2 - z1 * x2) + z0 * (x1 * y2 - y1 * x2);
        signedVolumeSum += v3;
    }

    let volume = Math.abs(signedVolumeSum) / 6.0;
    const bboxVolume = (maxX - minX) * (maxY - minY) * (maxZ - minZ);

    // Fallback if mesh is non-watertight or degenerate signed volume
    if (volume <= 1e-12 && bboxVolume > 0) {
        volume = bboxVolume * 0.5;
    }

    const meta: STLGeometryMeta = {
        volume,
        bounds: [minX, maxX, minY, maxY, minZ, maxZ],
        triangleCount: numTriangles,
        vertices
    };

    stlGeometryCache.set(filePath, meta);
    
    // Also cache under normalized variants (basename and ./basename) so relative/local queries resolve seamlessly
    const lastSlash = filePath.lastIndexOf('/');
    const baseName = lastSlash !== -1 ? filePath.substring(lastSlash + 1) : (filePath.startsWith('./') ? filePath.substring(2) : filePath);
    if (baseName && baseName !== filePath) {
        stlGeometryCache.set(baseName, meta);
        stlGeometryCache.set(`./${baseName}`, meta);
    }
    return meta;
}

export function getSTLGeometryMeta(filePath: string, modelFilename?: string | null): STLGeometryMeta | undefined {
    if (!filePath) return undefined;
    const direct = stlGeometryCache.get(filePath);
    if (direct) return direct;

    const trimmed = filePath.trim();
    const cleanRel = trimmed.startsWith('./') ? trimmed.substring(2) : trimmed;
    const relDot = `./${cleanRel}`;

    const cand1 = stlGeometryCache.get(cleanRel);
    if (cand1) return cand1;

    const cand2 = stlGeometryCache.get(relDot);
    if (cand2) return cand2;

    // Try resolving against modelFilename or active model
    let resolvedFilename = modelFilename;
    if (!resolvedFilename && activeStateManagerInstance) {
        resolvedFilename = activeStateManagerInstance.getActiveModel()?.filename;
    }
    if (resolvedFilename) {
        const fullResolved = resolveResourcePath(filePath, resolvedFilename);
        const candResolved = stlGeometryCache.get(fullResolved);
        if (candResolved) return candResolved;
    }

    // Try finding by basename in cache keys
    const lastSlash = cleanRel.lastIndexOf('/');
    const baseName = lastSlash !== -1 ? cleanRel.substring(lastSlash + 1) : cleanRel;
    if (baseName) {
        const candBase = stlGeometryCache.get(baseName);
        if (candBase) return candBase;
        const candBaseDot = stlGeometryCache.get(`./${baseName}`);
        if (candBaseDot) return candBaseDot;

        for (const [key, value] of stlGeometryCache.entries()) {
            if (key.endsWith('/' + baseName) || key === baseName || key === './' + baseName) {
                return value;
            }
        }
    }

    return undefined;
}

export interface MPMDomainBox {
    xmin: number; xmax: number;
    ymin: number; ymax: number;
    zmin: number; zmax: number;
}

/** Mirrors backend rotate_point_euler(): X, then Y, then Z (degrees). */
function mpmRotateEuler(u: number, v: number, w: number, axDeg: number, ayDeg: number, azDeg: number): [number, number, number] {
    if (axDeg === 0 && ayDeg === 0 && azDeg === 0) return [u, v, w];
    const d = Math.PI / 180;
    const cx = Math.cos(axDeg * d), sx = Math.sin(axDeg * d);
    const cy = Math.cos(ayDeg * d), sy = Math.sin(ayDeg * d);
    const cz = Math.cos(azDeg * d), sz = Math.sin(azDeg * d);
    const v1 = cx * v - sx * w, w1 = sx * v + cx * w;
    const u2 = cy * u + sy * w1, w2 = -sy * u + cy * w1;
    return [cz * u2 - sz * v1, sz * u2 + cz * v1, w2];
}

/** Mirrors backend inv_rotate_point_euler(). */
function mpmInvRotateEuler(u: number, v: number, w: number, axDeg: number, ayDeg: number, azDeg: number): [number, number, number] {
    if (axDeg === 0 && ayDeg === 0 && azDeg === 0) return [u, v, w];
    const d = Math.PI / 180;
    const cx = Math.cos(axDeg * d), sx = Math.sin(axDeg * d);
    const cy = Math.cos(ayDeg * d), sy = Math.sin(ayDeg * d);
    const cz = Math.cos(azDeg * d), sz = Math.sin(azDeg * d);
    const u1 = cz * u + sz * v, v1 = -sz * u + cz * v;
    const u2 = cy * u1 - sy * w, w1 = sy * u1 + cy * w;
    return [u2, cx * v1 + sx * w1, -sx * v1 + cx * w1];
}

const mpmInDomainVolumeCache = new Map<string, number>();

function overlap1D(a0: number, a1: number, b0: number, b1: number): number {
    return Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
}

/**
 * Volume of a closed triangle mesh (after the solver's scale/rotate/translate) that lies inside the
 * domain box and z-clip band. Column ray-casting along +x with parity pairing, clipped to the domain x-range.
 */
function stlVolumeInsideBox(
    verts: Float32Array,
    t: { sx: number; sy: number; sz: number; px: number; py: number; pz: number; rx: number; ry: number; rz: number; center: boolean },
    box: MPMDomainBox, zlo: number, zhi: number
): number {
    const n = Math.floor(verts.length / 9);
    if (n === 0) return 0;
    let ax = 0, ay = 0, az = 0;
    if (t.center) {
        let mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity, mnz = Infinity, mxz = -Infinity;
        for (let i = 0; i < verts.length; i += 3) {
            const x = verts[i], y = verts[i + 1], z = verts[i + 2];
            if (x < mnx) mnx = x; if (x > mxx) mxx = x;
            if (y < mny) mny = y; if (y > mxy) mxy = y;
            if (z < mnz) mnz = z; if (z > mxz) mxz = z;
        }
        ax = 0.5 * (mnx + mxx); ay = 0.5 * (mny + mxy); az = 0.5 * (mnz + mxz);
    }
    const w = new Float64Array(verts.length);
    let wminY = Infinity, wmaxY = -Infinity, wminZ = Infinity, wmaxZ = -Infinity, wminX = Infinity, wmaxX = -Infinity;
    for (let i = 0; i < verts.length; i += 3) {
        const r = mpmRotateEuler((verts[i] - ax) * t.sx, (verts[i + 1] - ay) * t.sy, (verts[i + 2] - az) * t.sz, t.rx, t.ry, t.rz);
        const x = r[0] + t.px, y = r[1] + t.py, z = r[2] + t.pz;
        w[i] = x; w[i + 1] = y; w[i + 2] = z;
        if (x < wminX) wminX = x; if (x > wmaxX) wmaxX = x;
        if (y < wminY) wminY = y; if (y > wmaxY) wmaxY = y;
        if (z < wminZ) wminZ = z; if (z > wmaxZ) wmaxZ = z;
    }
    const y0 = Math.max(box.ymin, wminY), y1 = Math.min(box.ymax, wmaxY);
    const z0 = Math.max(box.zmin, wminZ, zlo), z1 = Math.min(box.zmax, wmaxZ, zhi);
    if (!(y1 > y0) || !(z1 > z0) || overlap1D(wminX, wmaxX, box.xmin, box.xmax) <= 0) return 0;

    const spanY = y1 - y0, spanZ = z1 - z0;
    const target = Math.max(spanY, spanZ) / 320;
    const ny = Math.max(1, Math.ceil(spanY / target));
    const nz = Math.max(1, Math.ceil(spanZ / target));
    const cy = spanY / ny, cz = spanZ / nz;
    // Tiny irrational offset keeps column centres off exact vertex/edge coordinates.
    const oy = y0 + cy * 0.5 + cy * 1.37e-4, oz = z0 + cz * 0.5 + cz * 2.11e-4;
    const nCols = ny * nz;

    const forEachHit = (cb: (col: number, x: number) => void) => {
        for (let i = 0; i < n; i++) {
            const b = i * 9;
            const ta = w[b + 1], tb = w[b + 2], tc = w[b + 4], td = w[b + 5], te = w[b + 7], tf = w[b + 8];
            const tminY = Math.min(ta, tc, te), tmaxY = Math.max(ta, tc, te);
            const tminZ = Math.min(tb, td, tf), tmaxZ = Math.max(tb, td, tf);
            if (tmaxY < y0 || tminY > y1 || tmaxZ < z0 || tminZ > z1) continue;
            const area = (tc - ta) * (tf - tb) - (te - ta) * (td - tb);
            if (Math.abs(area) < 1e-30) continue;
            const jlo = Math.max(0, Math.floor((tminY - oy) / cy)), jhi = Math.min(ny - 1, Math.ceil((tmaxY - oy) / cy));
            const klo = Math.max(0, Math.floor((tminZ - oz) / cz)), khi = Math.min(nz - 1, Math.ceil((tmaxZ - oz) / cz));
            for (let j = jlo; j <= jhi; j++) {
                const yc = oy + j * cy;
                for (let k = klo; k <= khi; k++) {
                    const zc = oz + k * cz;
                    const u = ((yc - ta) * (tf - tb) - (te - ta) * (zc - tb)) / area;
                    const v = ((tc - ta) * (zc - tb) - (yc - ta) * (td - tb)) / area;
                    if (u < 0 || v < 0 || u + v >= 1) continue;
                    cb(j * nz + k, w[b] + u * (w[b + 3] - w[b]) + v * (w[b + 6] - w[b]));
                }
            }
        }
    };

    const offsets = new Int32Array(nCols + 1);
    forEachHit((col) => { offsets[col + 1]++; });
    for (let c = 0; c < nCols; c++) offsets[c + 1] += offsets[c];
    const xs = new Float64Array(offsets[nCols]);
    const fill = new Int32Array(nCols);
    forEachHit((col, x) => { xs[offsets[col] + fill[col]++] = x; });

    let total = 0;
    for (let c = 0; c < nCols; c++) {
        const cnt = offsets[c + 1] - offsets[c];
        if (cnt < 2 || (cnt & 1)) continue; // non-watertight column: cannot pair entry/exit
        const seg = xs.subarray(offsets[c], offsets[c + 1]);
        seg.sort();
        for (let s = 0; s + 1 < cnt; s += 2) total += overlap1D(seg[s], seg[s + 1], box.xmin, box.xmax);
    }
    return total * cy * cz;
}

/** Volume of a Box/Sphere/Cylinder body (centred on pos, solver rotation order) inside the domain box and z-clip band. */
function primitiveVolumeInsideBox(
    shape: 'Box' | 'Sphere' | 'Cylinder',
    p: { px: number; py: number; pz: number; rx: number; ry: number; rz: number; sx: number; sy: number; sz: number; r: number; ri: number; h: number },
    box: MPMDomainBox, zlo: number, zhi: number
): number {
    let hx: number, hy: number, hz: number;
    if (shape === 'Box') { hx = 0.5 * p.sx; hy = 0.5 * p.sy; hz = 0.5 * p.sz; }
    else if (shape === 'Sphere') { hx = hy = hz = p.r; }
    else { hx = hy = p.r; hz = 0.5 * p.h; }
    const rotated = p.rx !== 0 || p.ry !== 0 || p.rz !== 0;
    if (rotated) { const R = Math.sqrt(hx * hx + hy * hy + hz * hz); hx = hy = hz = R; }

    const x0 = Math.max(box.xmin, p.px - hx), x1 = Math.min(box.xmax, p.px + hx);
    const y0 = Math.max(box.ymin, p.py - hy), y1 = Math.min(box.ymax, p.py + hy);
    const z0 = Math.max(box.zmin, zlo, p.pz - hz), z1 = Math.min(box.zmax, zhi, p.pz + hz);
    if (!(x1 > x0) || !(y1 > y0) || !(z1 > z0)) return 0;
    if (shape === 'Box' && !rotated) return (x1 - x0) * (y1 - y0) * (z1 - z0);

    const regionVol = (x1 - x0) * (y1 - y0) * (z1 - z0);
    const h = Math.cbrt(regionVol / 1.5e6);
    const nx = Math.max(1, Math.ceil((x1 - x0) / h)), ny = Math.max(1, Math.ceil((y1 - y0) / h)), nz = Math.max(1, Math.ceil((z1 - z0) / h));
    const dx = (x1 - x0) / nx, dy = (y1 - y0) / ny, dz = (z1 - z0) / nz;
    const r2 = p.r * p.r, ri2 = Math.max(0, p.ri) * Math.max(0, p.ri);
    let inside = 0;
    for (let i = 0; i < nx; i++) {
        const x = x0 + (i + 0.5) * dx - p.px;
        for (let j = 0; j < ny; j++) {
            const y = y0 + (j + 0.5) * dy - p.py;
            for (let k = 0; k < nz; k++) {
                const z = z0 + (k + 0.5) * dz - p.pz;
                const l = rotated ? mpmInvRotateEuler(x, y, z, p.rx, p.ry, p.rz) : [x, y, z];
                let ok: boolean;
                if (shape === 'Box') ok = Math.abs(l[0]) <= 0.5 * p.sx && Math.abs(l[1]) <= 0.5 * p.sy && Math.abs(l[2]) <= 0.5 * p.sz;
                else if (shape === 'Sphere') { const q = l[0] * l[0] + l[1] * l[1] + l[2] * l[2]; ok = q <= r2 && q >= ri2; }
                else { const q = l[0] * l[0] + l[1] * l[1]; ok = q <= r2 && q >= ri2 && Math.abs(l[2]) <= 0.5 * p.h; }
                if (ok) inside++;
            }
        }
    }
    return inside * dx * dy * dz;
}

/**
 * Particle count for an STL body using the SAME lattice rules as MPMSolver3D::addSTLObject()
 * (Cartesian/Hexagonal ray-cast path): lattice anchored at the domain-clipped bbox min, spacing p = dx / ppd,
 * Hexagonal half-spacing stagger per layer/row, Stairstepped = lattice point inside, Partial = cell overlap >= 10%.
 * Returns null if the lattice is too large to count in the UI thread.
 */
function stlLatticeParticleCount(
    verts: Float32Array,
    t: { sx: number; sy: number; sz: number; px: number; py: number; pz: number; rx: number; ry: number; rz: number; center: boolean },
    box: MPMDomainBox, pdx: number, pdy: number, pdz: number, hex: boolean, partial: boolean
): number | null {
    const n = Math.floor(verts.length / 9);
    if (n === 0) return 0;
    let ax = 0, ay = 0, az = 0;
    if (t.center) {
        let mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity, mnz = Infinity, mxz = -Infinity;
        for (let i = 0; i < verts.length; i += 3) {
            const x = verts[i], y = verts[i + 1], z = verts[i + 2];
            if (x < mnx) mnx = x; if (x > mxx) mxx = x;
            if (y < mny) mny = y; if (y > mxy) mxy = y;
            if (z < mnz) mnz = z; if (z > mxz) mxz = z;
        }
        ax = 0.5 * (mnx + mxx); ay = 0.5 * (mny + mxy); az = 0.5 * (mnz + mxz);
    }
    const w = new Float64Array(verts.length);
    let wminX = Infinity, wmaxX = -Infinity, wminY = Infinity, wmaxY = -Infinity, wminZ = Infinity, wmaxZ = -Infinity;
    for (let i = 0; i < verts.length; i += 3) {
        const r = mpmRotateEuler((verts[i] - ax) * t.sx, (verts[i + 1] - ay) * t.sy, (verts[i + 2] - az) * t.sz, t.rx, t.ry, t.rz);
        const x = r[0] + t.px, y = r[1] + t.py, z = r[2] + t.pz;
        w[i] = x; w[i + 1] = y; w[i + 2] = z;
        if (x < wminX) wminX = x; if (x > wmaxX) wmaxX = x;
        if (y < wminY) wminY = y; if (y > wmaxY) wmaxY = y;
        if (z < wminZ) wminZ = z; if (z > wmaxZ) wmaxZ = z;
    }
    const minX = Math.max(wminX, box.xmin), maxX = Math.min(wmaxX, box.xmax);
    const minY = Math.max(wminY, box.ymin), maxY = Math.min(wmaxY, box.ymax);
    const minZ = Math.max(wminZ, box.zmin), maxZ = Math.min(wmaxZ, box.zmax);
    if (minX >= maxX || minY >= maxY || minZ >= maxZ) return 0;

    const nzs = Math.max(1, Math.ceil((maxZ - minZ) / pdz));
    const nys = Math.max(1, Math.ceil((maxY - minY) / pdy));
    const nCols = nys * nzs;
    if (nCols > 4_000_000) return null;

    const epsY = 1.234e-4 * pdy, epsZ = 5.678e-4 * pdz;
    const yOff = (k: number) => (hex && (k & 1)) ? 0.5 * pdy : 0;

    const forEachHit = (cb: (col: number, x: number) => void) => {
        for (let i = 0; i < n; i++) {
            const b = i * 9;
            const ya = w[b + 1], za = w[b + 2], yb = w[b + 4], zb = w[b + 5], yc = w[b + 7], zc = w[b + 8];
            const tminY = Math.min(ya, yb, yc), tmaxY = Math.max(ya, yb, yc);
            const tminZ = Math.min(za, zb, zc), tmaxZ = Math.max(za, zb, zc);
            if (tmaxY < minY || tminY > maxY + pdy || tmaxZ < minZ || tminZ > maxZ) continue;
            const area = (yb - ya) * (zc - za) - (yc - ya) * (zb - za);
            if (Math.abs(area) < 1e-30) continue;
            const klo = Math.max(0, Math.floor((tminZ - minZ - epsZ) / pdz - 0.5)), khi = Math.min(nzs - 1, Math.ceil((tmaxZ - minZ - epsZ) / pdz - 0.5));
            for (let k = klo; k <= khi; k++) {
                const z = minZ + (k + 0.5) * pdz + epsZ;
                const off = yOff(k);
                const jlo = Math.max(0, Math.floor((tminY - minY - off - epsY) / pdy - 0.5)), jhi = Math.min(nys - 1, Math.ceil((tmaxY - minY - off - epsY) / pdy - 0.5));
                for (let j = jlo; j <= jhi; j++) {
                    const y = minY + (j + 0.5) * pdy + off + epsY;
                    const u = ((y - ya) * (zc - za) - (yc - ya) * (z - za)) / area;
                    const v = ((yb - ya) * (z - za) - (y - ya) * (zb - za)) / area;
                    if (u < 0 || v < 0 || u + v >= 1) continue;
                    cb(k * nys + j, w[b] + u * (w[b + 3] - w[b]) + v * (w[b + 6] - w[b]));
                }
            }
        }
    };

    const offsets = new Int32Array(nCols + 1);
    let totalHits = 0;
    forEachHit((col) => { offsets[col + 1]++; totalHits++; });
    if (totalHits > 40_000_000) return null;
    for (let c = 0; c < nCols; c++) offsets[c + 1] += offsets[c];
    const xs = new Float32Array(offsets[nCols]);
    const fill = new Int32Array(nCols);
    forEachHit((col, x) => { xs[offsets[col] + fill[col]++] = x; });

    const h = 0.5 * pdx;
    const epsMerge = Math.max(1e-3 * pdx, 1e-5);
    let total = 0;
    for (let k = 0; k < nzs; k++) {
        const zRow = minZ + (k + 0.5) * pdz;
        if (zRow >= maxZ) continue;
        const layerB = hex && (k & 1) === 1;
        for (let j = 0; j < nys; j++) {
            const yRow = minY + (j + 0.5) * pdy + yOff(k);
            if (yRow >= maxY) continue;
            const col = k * nys + j;
            const s0 = offsets[col], s1 = offsets[col + 1];
            if (s1 - s0 < 2) continue;
            const seg = xs.subarray(s0, s1);
            seg.sort();
            // merge coincident hits (shared triangle edges), exactly like the solver's clustering
            const mm: number[] = [];
            for (let q = 0; q < seg.length; q++) {
                if (mm.length === 0 || seg[q] - mm[mm.length - 1] > epsMerge) mm.push(seg[q]);
            }
            if (mm.length & 1) continue;
            const xoff = hex ? ((((j + (layerB ? 1 : 0)) % 2) === 1) ? 0.5 * pdx : 0) : 0;
            const x0 = minX + 0.5 * pdx + xoff;
            const imax = Math.ceil((maxX - x0) / pdx) - 1;
            if (imax < 0) continue;
            for (let q = 0; q + 1 < mm.length; q += 2) {
                const a = mm[q], bnd = mm[q + 1];
                if (!partial) {
                    const iLo = Math.max(0, Math.ceil((a - x0) / pdx)), iHi = Math.min(imax, Math.floor((bnd - x0) / pdx));
                    if (iHi >= iLo) total += iHi - iLo + 1;
                } else {
                    const cLo = Math.floor((a - x0) / pdx + 0.5), cHi = Math.floor((bnd - x0) / pdx + 0.5);
                    const ok = (i: number) => {
                        if (i < 0 || i > imax) return false;
                        const xc = x0 + i * pdx;
                        return Math.min(xc + h, bnd) - Math.max(xc - h, a) >= 0.10 * pdx;
                    };
                    if (cLo === cHi) { if (ok(cLo)) total++; }
                    else {
                        if (ok(cLo)) total++;
                        if (ok(cHi)) total++;
                        const iLo = Math.max(0, cLo + 1), iHi = Math.min(imax, cHi - 1);
                        if (iHi >= iLo) total += iHi - iLo + 1;
                    }
                }
            }
        }
    }
    return total;
}

/** Resolves STL source + transform exactly like serialization.ts (STLGeometry node values win over object values). */
function resolveMPMSTLSource(node: Node, state?: SimulationState) {
    const op = node.parameters || {};
    let stlNode: Node | undefined;
    if (state) {
        const conn = state.connections.find(c => c.toNode === node.id && c.toPort === 'stl');
        stlNode = conn ? state.nodes.find(n => n.id === conn.fromNode) : undefined;
        if (!stlNode && String(op['shape_type'] || '') === 'STL') {
            stlNode = state.nodes.find(n => n.type === 'STLGeometry');
        }
        if (stlNode && stlNode.type !== 'STLGeometry') stlNode = undefined;
    }
    const sp = stlNode?.parameters || {};
    const pick = (k: string, def: number): number => {
        const v = sp[k] !== undefined ? sp[k] : op[k];
        const n = Number(v);
        return v !== undefined && Number.isFinite(n) ? n : def;
    };
    const file = String((stlNode ? sp['stl_file'] : undefined) || op['stl_file'] || '');
    const originMode = String(sp['origin_mode'] || op['origin_mode'] || 'CAD Origin');
    const voxelization = String(sp['voxelization_method'] || op['voxelization_method'] || 'watertight_raycast');
    return {
        file,
        originMode,
        voxelization,
        sx: pick('scale_x', 1), sy: pick('scale_y', 1), sz: pick('scale_z', 1),
        px: pick('pos_x', 0), py: pick('pos_y', 0), pz: pick('pos_z', 0),
        rx: pick('rot_x', 0), ry: pick('rot_y', 0), rz: pick('rot_z', 0),
    };
}

/**
 * Domain-clipped body volume. The solver never seeds particles outside the computational domain
 * (nor outside clip_z_min/max), so particle estimates must use this, not the raw body volume.
 */
export function getMPMObjectVolumeInDomain(node: Node, state: SimulationState | undefined, box: MPMDomainBox | undefined):
    { volume: number; fullVolume: number; isStlEstimated: boolean; clippedFraction: number } {
    const full = getMPMObjectVolume(node, state);
    const base = { volume: full.volume, fullVolume: full.volume, isStlEstimated: full.isStlEstimated, clippedFraction: 0 };
    if (!box || (node.type !== 'MPMObject3D' && node.type !== 'SPHObject3D')) return base;

    const op = node.parameters || {};
    const num = (k: string, def: number) => { const v = Number(op[k]); return op[k] !== undefined && Number.isFinite(v) ? v : def; };
    const zlo = num('clip_z_min', -1.0e30), zhi = num('clip_z_max', 1.0e30);
    const shape = String(op['shape_type'] || 'Box');
    const boxKey = `${box.xmin},${box.xmax},${box.ymin},${box.ymax},${box.zmin},${box.zmax},${zlo},${zhi}`;
    let inside: number | undefined;

    if (shape === 'Box' || shape === 'Sphere' || shape === 'Cylinder') {
        const p = {
            px: num('pos_x', 0), py: num('pos_y', 0), pz: num('pos_z', 0),
            rx: num('rot_x', 0), ry: num('rot_y', 0), rz: num('rot_z', 0),
            sx: num('size_x', 0.2), sy: num('size_y', 0.2), sz: num('size_z', 0.2),
            r: num('radius', 0.1), ri: num('inner_radius', 0), h: num('height', 0.2),
        };
        const key = `P|${shape}|${JSON.stringify(p)}|${boxKey}`;
        inside = mpmInDomainVolumeCache.get(key);
        if (inside === undefined) {
            inside = primitiveVolumeInsideBox(shape, p, box, zlo, zhi);
            if (mpmInDomainVolumeCache.size > 256) mpmInDomainVolumeCache.clear();
            mpmInDomainVolumeCache.set(key, inside);
        }
    } else if (shape === 'STL') {
        const s = resolveMPMSTLSource(node, state);
        const meta = s.file ? getSTLGeometryMeta(s.file) : undefined;
        if (!meta || !meta.vertices || meta.vertices.length < 9) return base; // unloaded: cannot clip
        const key = `S|${s.file}|${meta.triangleCount}|${s.originMode}|${s.sx},${s.sy},${s.sz},${s.px},${s.py},${s.pz},${s.rx},${s.ry},${s.rz}|${boxKey}`;
        inside = mpmInDomainVolumeCache.get(key);
        if (inside === undefined) {
            inside = stlVolumeInsideBox(meta.vertices, {
                sx: s.sx, sy: s.sy, sz: s.sz, px: s.px, py: s.py, pz: s.pz, rx: s.rx, ry: s.ry, rz: s.rz,
                center: s.originMode === 'Center'
            }, box, -1.0e30, 1.0e30); // addSTLObject() does not apply clip_z_min/max
            if (mpmInDomainVolumeCache.size > 256) mpmInDomainVolumeCache.clear();
            mpmInDomainVolumeCache.set(key, inside);
        }
    } else {
        return base;
    }

    const clipped = Math.min(Math.max(inside, 0), full.volume);
    return {
        volume: Math.max(1e-12, clipped),
        fullVolume: full.volume,
        isStlEstimated: full.isStlEstimated,
        clippedFraction: full.volume > 0 ? 1 - clipped / full.volume : 0
    };
}

export function getMPMObjectVolume(node: Node, state?: SimulationState): { volume: number, isStlEstimated: boolean } {
    const is3D = node.type === 'MPMObject3D' || node.type === 'SPHObject3D';
    const shapeType = String(node.parameters['shape_type'] || (is3D ? 'Box' : 'Rectangle'));
    let isStlEstimated = false;
    let volume = 0.0;

    if (shapeType === 'Box') {
        const sx = Number(node.parameters['size_x'] ?? 0.2);
        const sy = Number(node.parameters['size_y'] ?? 0.2);
        const sz = Number(node.parameters['size_z'] ?? 0.2);
        volume = sx * sy * sz;
    } else if (shapeType === 'Sphere') {
        const r = Number(node.parameters['radius'] ?? 0.1);
        const ir = Math.max(0.0, Number(node.parameters['inner_radius'] ?? 0.0));
        volume = Math.max(0.0, (4.0 / 3.0) * Math.PI * (Math.pow(r, 3) - Math.pow(Math.min(ir, r), 3)));
    } else if (shapeType === 'Cylinder') {
        const r = Number(node.parameters['radius'] ?? 0.1);
        const ir = Number(node.parameters['inner_radius'] ?? 0.0);
        const h = Number(node.parameters['height'] ?? 0.2);
        volume = Math.max(0.0, Math.PI * (r * r - ir * ir) * h);
    } else if (shapeType === 'STL') {
        const stlSrc = resolveMPMSTLSource(node, state);
        const scx = stlSrc.sx;
        const scy = stlSrc.sy;
        const scz = stlSrc.sz;
        const stlFile = stlSrc.file;
        const meta = getSTLGeometryMeta(stlFile);

        if (meta && meta.volume > 0) {
            volume = meta.volume * scx * scy * scz;
        } else if (node.parameters['stl_volume'] !== undefined && Number(node.parameters['stl_volume']) > 0) {
            volume = Number(node.parameters['stl_volume']) * scx * scy * scz;
        } else {
            // Representative default volume (10cm cube) when STL file geometry is not yet fetched
            volume = 0.001 * scx * scy * scz;
            isStlEstimated = true;
        }
    } else if (shapeType === 'Rectangle') {
        const sx = Number(node.parameters['size_x'] ?? 0.2);
        const sy = Number(node.parameters['size_y'] ?? 0.2);
        volume = sx * sy;
    } else if (shapeType === 'Circle' || shapeType === 'Disk') {
        const r = Number(node.parameters['radius'] ?? 0.1);
        volume = Math.PI * r * r;
    } else if (shapeType === 'Ring') {
        const r = Number(node.parameters['radius'] ?? 0.1);
        const ir = Number(node.parameters['inner_radius'] ?? 0.0);
        volume = Math.max(0.0, Math.PI * (r * r - ir * ir));
    } else {
        const sx = Number(node.parameters['size_x'] ?? 0.2);
        const sy = Number(node.parameters['size_y'] ?? 0.2);
        const sz = Number(node.parameters['size_z'] ?? 0.2);
        volume = sx * sy * sz;
    }

    return { volume: Math.max(1e-9, volume), isStlEstimated };
}
export interface LSDynaDeckMeta {
    fileName: string;
    numSolidElements: number;
    numBeamElements: number;
    totalElements: number;
    numNodes: number;
    bounds: [number, number, number, number, number, number]; // [minX, maxX, minY, maxY, minZ, maxZ]
    nominalDx: number;
    nominalDy: number;
    nominalDz: number;
    volume: number;
    vramMB: number;
    rebarDiameter?: number;
}

export const KNOWN_KEYWORD_DECKS: Record<string, LSDynaDeckMeta> = {
    'concrete_cubicle_30mm.k': {
        fileName: 'concrete_cubicle_30mm.k',
        numSolidElements: 199792,
        numBeamElements: 45164,
        totalElements: 244956,
        numNodes: 248814,
        bounds: [0.0, 3.00, 0.0, 2.66, 0.0, 3.60],
        nominalDx: 0.03,
        nominalDy: 0.03,
        nominalDz: 0.03,
        volume: 7.5412,
        vramMB: 258.92,
        rebarDiameter: 0.00953
    },
    'concrete_cubicle_20mm.k': {
        fileName: 'concrete_cubicle_20mm.k',
        numSolidElements: 867292,
        numBeamElements: 67768,
        totalElements: 935060,
        numNodes: 975336,
        bounds: [0.0, 3.00, 0.0, 2.66, 0.0, 3.60],
        nominalDx: 0.02,
        nominalDy: 0.02,
        nominalDz: 0.02,
        volume: 7.5412,
        vramMB: 846.50,
        rebarDiameter: 0.00953
    }
};

export function getLSDynaDeckMeta(filePath: string): LSDynaDeckMeta | undefined {
    if (!filePath) return undefined;
    const base = filePath.split('/').pop() || filePath;
    if (KNOWN_KEYWORD_DECKS[base]) return KNOWN_KEYWORD_DECKS[base];
    if (KNOWN_KEYWORD_DECKS[filePath]) return KNOWN_KEYWORD_DECKS[filePath];
    for (const [k, v] of Object.entries(KNOWN_KEYWORD_DECKS)) {
        if (filePath.endsWith(k) || base === k) return v;
    }
    return undefined;
}

export interface FEMCounts {
    shapeType: string;
    meshSource: string;
    numElements: number;
    numNodes: number;
    numSolids?: number;
    numBeams?: number;
    elementTopology?: string;
    isVoxelized?: boolean;
    dx: number;
    dy: number;
    dz: number;
    volume: number;
    vramMB: number;
    objCount: number;
    totalElements: number;
    totalNodes: number;
    convertToMpm: boolean;
    mpmParticlesPerElem: number;
    maxDebrisParticles: number;
    totalVramMB: number;
    kFile: string;
    scaleFactor: number;
    bounds?: [number, number, number, number, number, number];
    rebarDiameter?: number;
}

export function resolveFEMObjectVoxelAndTopology(node: Node, state?: SimulationState): { voxelH: number; effTopo: string; isTet: boolean } {
    const domNode = state?.nodes.find(n => n.type === 'FEMDomain3D');
    const rawTopo = String(node.parameters['element_topology'] || 'Inherit Domain');
    const effTopo = (!rawTopo || rawTopo === 'Inherit Domain' || rawTopo === 'Inherit')
        ? String(domNode?.parameters?.['element_topology'] || 'Hex8')
        : rawTopo;
    const isTet = effTopo === 'Tet4_ANP' || effTopo === 'Tet4';

    // Strict unified precedence matching serialization.ts:
    // per-object voxel_size (>0) > linked FEM DomainMesh3D/SparseDomainMesh3D cell_size (>0) > FEMDomain3D voxel_size (>0)
    let voxelH = Number(node.parameters['voxel_size'] ?? 0);
    if (!(voxelH > 1e-9) && state) {
        const gridNode = resolveLinkedFEMVoxelMesh(state, node);
        const gridH = Number(gridNode?.parameters?.['cell_size'] ?? 0);
        if (gridH > 1e-9) {
            voxelH = gridH;
        } else {
            const domH = Number(domNode?.parameters?.['voxel_size'] ?? 0);
            if (domH > 1e-9) {
                voxelH = domH;
            }
        }
    }
    return { voxelH: voxelH > 1e-9 ? voxelH : 0, effTopo, isTet };
}

export function resolveFEMCounts(node: Node, state?: SimulationState): FEMCounts {
    let numElements = 0;
    let numNodes = 0;
    let numSolids = 0;
    let numBeams = 0;
    let totalElements = 0;
    let totalNodes = 0;
    let objCount = 0;
    let shapeType = 'Box';
    let meshSource = 'Box Generator';
    let elementTopology = 'Hex8';
    let isVoxelized = false;
    let dx = 0.01, dy = 0.01, dz = 0.01;
    let volume = 0.0;
    let vramMB = 0.0;
    let totalVramMB = 0.0;
    let convertToMpm = false;
    let mpmParticlesPerElem = 8;
    let maxDebrisParticles = 0;
    let kFile = '';
    let scaleFactor = 1.0;
    let bounds: [number, number, number, number, number, number] | undefined = undefined;
    let rebarDiameter: number | undefined = undefined;

    if (node.type === 'FEMObject3D') {
        meshSource = String(node.parameters['mesh_source'] || 'Box Generator');
        shapeType = String(node.parameters['shape_type'] || 'Box');
        const { voxelH, effTopo, isTet } = resolveFEMObjectVoxelAndTopology(node, state);
        elementTopology = effTopo;
        const tetMult = isTet ? 6 : 1;

        if (shapeType === 'Cylinder' || meshSource === 'Cylinder Generator') {
            const r = Math.max(1e-6, Number(node.parameters['radius'] ?? 0.1));
            const rInner = Math.max(0.0, Number(node.parameters['inner_radius'] ?? 0.0));
            const h = Math.max(1e-6, Number(node.parameters['height'] ?? 0.2));
            volume = Math.PI * Math.max(0, r * r - rInner * rInner) * h;

            if (voxelH > 1e-9) {
                isVoxelized = true;
                const voxelVol = voxelH * voxelH * voxelH;
                const numHexes = Math.max(1, Math.round(volume / Math.max(1e-18, voxelVol)));
                numElements = numHexes * tetMult;
                const surfaceArea = 2 * Math.PI * (r + rInner) * h + 2 * Math.PI * Math.max(0, r * r - rInner * rInner);
                numNodes = Math.max(8, Math.round(numHexes + 0.5 * (surfaceArea / (voxelH * voxelH))));
                dx = voxelH; dy = voxelH; dz = voxelH;
            } else {
                const nr = Math.max(1, Number(node.parameters['nr'] ?? node.parameters['nx'] ?? 6));
                const ntheta = Math.max(4, Number(node.parameters['ntheta'] ?? node.parameters['ny'] ?? 16));
                const nz = Math.max(1, Number(node.parameters['nz'] ?? 10));
                numElements = nr * ntheta * nz * tetMult;
                numNodes = (nr + 1) * ntheta * (nz + 1);
                dx = (r - rInner) / nr;
                dy = r / nr;
                dz = h / nz;
            }
            numSolids = numElements;

            const px = Number(node.parameters['pos_x'] ?? 0.0);
            const py = Number(node.parameters['pos_y'] ?? 0.0);
            const pz = Number(node.parameters['pos_z'] ?? 0.0);
            const originMode = String(node.parameters['origin_mode'] || 'Center');
            const isCADOrigin = originMode === 'CAD Origin' || originMode === 'Min Corner';
            const startZ = isCADOrigin ? pz : (pz - 0.5 * h);
            bounds = [px - r, px + r, py - r, py + r, startZ, startZ + h];
        } else if (shapeType === 'STL' || meshSource === 'STL File') {
            let stlFile = String(node.parameters['stl_file'] || '');
            let stlNode: Node | undefined;
            if (state) {
                const stlConn = state.connections.find(c => c.toNode === node.id && c.toPort === 'stl');
                if (stlConn) {
                    stlNode = state.nodes.find(n => n.id === stlConn.fromNode);
                    if (!stlFile && stlNode) stlFile = String(stlNode.parameters['stl_file'] || '');
                }
            }
            const scaleX = Math.abs(Number(node.parameters['scale_x'] ?? stlNode?.parameters['scale_x'] ?? 1.0)) || 1.0;
            const scaleY = Math.abs(Number(node.parameters['scale_y'] ?? stlNode?.parameters['scale_y'] ?? 1.0)) || 1.0;
            const scaleZ = Math.abs(Number(node.parameters['scale_z'] ?? stlNode?.parameters['scale_z'] ?? 1.0)) || 1.0;
            const stlMeta = stlFile ? getSTLGeometryMeta(stlFile) : undefined;

            if (stlMeta && stlMeta.bounds) {
                const sx = Math.max(1e-9, (stlMeta.bounds[1] - stlMeta.bounds[0]) * scaleX);
                const sy = Math.max(1e-9, (stlMeta.bounds[3] - stlMeta.bounds[2]) * scaleY);
                const sz = Math.max(1e-9, (stlMeta.bounds[5] - stlMeta.bounds[4]) * scaleZ);
                volume = Math.max(1e-12, stlMeta.volume * scaleX * scaleY * scaleZ);
                const fillFrac = Math.min(1.0, Math.max(0.10, volume / Math.max(1e-12, sx * sy * sz)));

                if (voxelH > 1e-9) {
                    isVoxelized = true;
                    const voxelVol = voxelH * voxelH * voxelH;
                    const numHexes = Math.max(1, Math.round(volume / Math.max(1e-18, voxelVol)));
                    numElements = numHexes * tetMult;
                    const surfEst = 2 * (sx * sy + sy * sz + sz * sx) * Math.pow(fillFrac, 2 / 3);
                    numNodes = Math.max(8, Math.round(numHexes + 0.5 * (surfEst / (voxelH * voxelH))));
                    dx = voxelH; dy = voxelH; dz = voxelH;
                } else {
                    const nx = Math.max(2, Number(node.parameters['nx'] ?? 12));
                    const ny = Math.max(2, Number(node.parameters['ny'] ?? 12));
                    const nz = Math.max(2, Number(node.parameters['nz'] ?? 12));
                    dx = sx / nx;
                    dy = sy / ny;
                    dz = sz / nz;
                    numElements = Math.max(1, Math.round(nx * ny * nz * tetMult * fillFrac));
                    numNodes = Math.max(8, Math.round((nx + 1) * (ny + 1) * (nz + 1) * fillFrac));
                }
            } else {
                const nx = Math.max(2, Number(node.parameters['nx'] ?? 12));
                const ny = Math.max(2, Number(node.parameters['ny'] ?? 12));
                const nz = Math.max(2, Number(node.parameters['nz'] ?? 12));
                isVoxelized = voxelH > 1e-9;
                numElements = Math.max(1, Math.round(nx * ny * nz * tetMult * 0.45));
                numNodes = Math.max(8, Math.round((nx + 1) * (ny + 1) * (nz + 1) * 0.55));
                volume = 0.001;
                dx = isVoxelized ? voxelH : 0.01;
                dy = isVoxelized ? voxelH : 0.01;
                dz = isVoxelized ? voxelH : 0.01;
            }
            numSolids = numElements;
        } else if (shapeType === 'LS-DYNA File' || meshSource === 'LS-DYNA Keyword File') {
            if (node.parameters['k_file']) {
                kFile = String(node.parameters['k_file']);
            } else if (state) {
                const impConn = state.connections.find(c => c.toNode === node.id && c.toPort === 'importer');
                if (impConn) {
                    const impNode = state.nodes.find(n => n.id === impConn.fromNode);
                    if (impNode) kFile = String(impNode.parameters['k_file'] || '');
                }
            }
            scaleFactor = Number(node.parameters['scale_factor'] ?? 1.0);
            const deck = getLSDynaDeckMeta(kFile);
            if (deck) {
                numSolids = deck.numSolidElements;
                numBeams = deck.numBeamElements;
                numElements = deck.totalElements;
                numNodes = deck.numNodes;
                dx = deck.nominalDx * scaleFactor;
                dy = deck.nominalDy * scaleFactor;
                dz = deck.nominalDz * scaleFactor;
                volume = deck.volume * Math.pow(scaleFactor, 3);
                vramMB = deck.vramMB;
                if (deck.rebarDiameter) {
                    rebarDiameter = deck.rebarDiameter * scaleFactor;
                }
                bounds = [
                    deck.bounds[0] * scaleFactor, deck.bounds[1] * scaleFactor,
                    deck.bounds[2] * scaleFactor, deck.bounds[3] * scaleFactor,
                    deck.bounds[4] * scaleFactor, deck.bounds[5] * scaleFactor
                ];
            } else {
                numElements = 8000;
                numNodes = 9261;
                numSolids = 8000;
                volume = 0.008 * Math.pow(scaleFactor, 3);
                dx = 0.02 * scaleFactor; dy = 0.02 * scaleFactor; dz = 0.02 * scaleFactor;
                vramMB = (numElements * 1024 + numNodes * 128) / (1024 * 1024);
            }
        } else {
            // Box / Plate
            const sx = Math.max(1e-6, Number(node.parameters['size_x'] ?? 1.0));
            const sy = Math.max(1e-6, Number(node.parameters['size_y'] ?? 1.0));
            const sz = Math.max(1e-6, Number(node.parameters['size_z'] ?? 1.0));
            volume = sx * sy * sz;

            let nx: number, ny: number, nz: number;
            if (voxelH > 1e-9) {
                isVoxelized = true;
                nx = Math.max(1, Math.min(512, Math.round(sx / voxelH)));
                ny = Math.max(1, Math.min(512, Math.round(sy / voxelH)));
                nz = Math.max(1, Math.min(512, Math.round(sz / voxelH)));
                dx = voxelH; dy = voxelH; dz = voxelH;
            } else {
                nx = Math.max(1, Number(node.parameters['nx'] ?? 10));
                ny = Math.max(1, Number(node.parameters['ny'] ?? 10));
                nz = Math.max(1, Number(node.parameters['nz'] ?? 10));
                dx = sx / nx;
                dy = sy / ny;
                dz = sz / nz;
            }
            numElements = nx * ny * nz * tetMult;
            numNodes = (nx + 1) * (ny + 1) * (nz + 1);
            numSolids = numElements;

            const px = Number(node.parameters['pos_x'] ?? 0.0);
            const py = Number(node.parameters['pos_y'] ?? 0.0);
            const pz = Number(node.parameters['pos_z'] ?? 0.0);
            const originMode = String(node.parameters['origin_mode'] || 'Center');
            const isCADOrigin = originMode === 'CAD Origin' || originMode === 'Min Corner';
            const startX = isCADOrigin ? px : (px - 0.5 * sx);
            const startY = isCADOrigin ? py : (py - 0.5 * sy);
            const startZ = isCADOrigin ? pz : (pz - 0.5 * sz);
            bounds = [startX, startX + sx, startY, startY + sy, startZ, startZ + sz];
        }

        const bytesPerElement = 1024;
        vramMB = (numElements * bytesPerElement + numNodes * 128) / (1024 * 1024);
        totalElements = numElements;
        totalNodes = numNodes;
        totalVramMB = vramMB;
    } else if (node.type === 'FEMDomain3D') {
        elementTopology = String(node.parameters['element_topology'] || 'Hex8');
        if (state) {
            const objConns = state.connections.filter(c => c.toNode === node.id && (c.toPort === 'objects' || c.toPort === 'mesh' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'in'));
            const seenObjIds = new Set<string>();
            for (const conn of objConns) {
                const objNode = state.nodes.find(n => n.id === conn.fromNode);
                if (objNode && !seenObjIds.has(objNode.id) && (objNode.type === 'FEMObject3D' || objNode.type === 'LSDynaImporter3D' || objNode.type === 'FEMBeam3D' || objNode.type === 'FEMRebar3D')) {
                    seenObjIds.add(objNode.id);
                    const objCounts = resolveFEMCounts(objNode, state);
                    totalElements += (objCounts.totalElements || objCounts.numElements);
                    totalNodes += (objCounts.totalNodes || objCounts.numNodes);
                    numSolids += (objCounts.numSolids || 0);
                    numBeams += (objCounts.numBeams || 0);
                    if (objCounts.isVoxelized) isVoxelized = true;
                    if (objCounts.rebarDiameter && !rebarDiameter) {
                        rebarDiameter = objCounts.rebarDiameter;
                    }
                }
            }
            objCount = seenObjIds.size;
            if (objCount === 0) {
                const modelStructuralNodes = state.nodes.filter(n => n.id !== node.id && (n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D'));
                objCount = modelStructuralNodes.length;
                for (const objNode of modelStructuralNodes) {
                    const objCounts = resolveFEMCounts(objNode, state);
                    totalElements += (objCounts.totalElements || objCounts.numElements);
                    totalNodes += (objCounts.totalNodes || objCounts.numNodes);
                    numSolids += (objCounts.numSolids || 0);
                    numBeams += (objCounts.numBeams || 0);
                    if (objCounts.isVoxelized) isVoxelized = true;
                    if (objCounts.rebarDiameter && !rebarDiameter) {
                        rebarDiameter = objCounts.rebarDiameter;
                    }
                }
            }
        }

        convertToMpm = node.parameters['convert_failed_elements_to_mpm'] === true;
        mpmParticlesPerElem = Number(node.parameters['mpm_particles_per_failed_element'] ?? 8);
        maxDebrisParticles = totalElements * mpmParticlesPerElem;
        totalVramMB = (totalElements * 1024 + totalNodes * 128) / (1024 * 1024);
        numElements = totalElements;
        numNodes = totalNodes;
        vramMB = totalVramMB;
    } else if (node.type === 'LSDynaImporter3D') {
        kFile = String(node.parameters['k_file'] || '');
        scaleFactor = Number(node.parameters['scale_factor'] ?? 1.0);
        shapeType = 'LS-DYNA File';
        meshSource = 'LS-DYNA Keyword File';
        const deck = getLSDynaDeckMeta(kFile);
        if (deck) {
            numSolids = deck.numSolidElements;
            numBeams = deck.numBeamElements;
            totalElements = deck.totalElements;
            totalNodes = deck.numNodes;
            numElements = deck.totalElements;
            numNodes = deck.numNodes;
            dx = deck.nominalDx * scaleFactor;
            dy = deck.nominalDy * scaleFactor;
            dz = deck.nominalDz * scaleFactor;
            volume = deck.volume * Math.pow(scaleFactor, 3);
            vramMB = deck.vramMB;
            totalVramMB = deck.vramMB;
            if (deck.rebarDiameter) {
                rebarDiameter = deck.rebarDiameter * scaleFactor;
            }
            bounds = [
                deck.bounds[0] * scaleFactor, deck.bounds[1] * scaleFactor,
                deck.bounds[2] * scaleFactor, deck.bounds[3] * scaleFactor,
                deck.bounds[4] * scaleFactor, deck.bounds[5] * scaleFactor
            ];
        } else {
            totalElements = 8000;
            totalNodes = 9261;
            numElements = 8000;
            numNodes = 9261;
            numSolids = 8000;
            vramMB = (8000 * 1024 + 9261 * 128) / (1024 * 1024);
            totalVramMB = vramMB;
        }
        if (node.parameters['rebar_diameter'] !== undefined && Number(node.parameters['rebar_diameter']) > 0) {
            rebarDiameter = Number(node.parameters['rebar_diameter']);
        }
        const setup = node.parameters['fem_setup'];
        if (setup && Array.isArray(setup.parts)) {
            const bp = setup.parts.find((p: any) => p.section_type === 'Beam3D' || p.section_type === 'Truss1D');
            if (bp?.section_properties?.diameter) {
                rebarDiameter = Number(bp.section_properties.diameter);
            }
        }
    } else if (node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D') {
        numElements = 1;
        totalElements = 1;
        numBeams = 1;
        numNodes = 2;
        totalNodes = 2;
        vramMB = 0.001;
        totalVramMB = 0.001;
        rebarDiameter = Number(node.parameters['radius'] ?? (node.type === 'FEMRebar3D' ? 0.004765 : 0.01)) * 2;
    }

    return {
        shapeType,
        meshSource,
        numElements,
        numNodes,
        numSolids,
        numBeams,
        elementTopology,
        isVoxelized,
        dx,
        dy,
        dz,
        volume,
        vramMB,
        objCount,
        totalElements,
        totalNodes,
        convertToMpm,
        mpmParticlesPerElem,
        maxDebrisParticles,
        totalVramMB,
        kFile,
        scaleFactor,
        bounds,
        rebarDiameter
    };
}

export function resolveEffectiveMPMPpc(rawObjPpc: any, domainPpc: number, is3D: boolean): number {
    const parsed = Number(rawObjPpc);
    if (Number.isFinite(parsed) && parsed > 0) return Math.round(parsed);
    if (Number.isFinite(domainPpc) && domainPpc > 0) return Math.round(domainPpc);
    return is3D ? 8 : 4;
}

export function estimateMPM3DSoABytesPerParticle(domainNode?: Node, state?: SimulationState): number {
    // Matches backend MPMSolver3DCUDA::computeSoAChannelMask() exact Phase 2 layout:
    // 19 core floats (76 B) + 4 uint8_t metadata (4 B) = 80 B base
    let bytes = 80;
    const dp = domainNode?.parameters || {};
    const velScheme = String(dp['velocity_scheme'] || 'APIC');
    const timeScheme = String(dp['time_scheme'] || 'Leapfrog');
    if (velScheme === 'APIC' || timeScheme === 'USF' || timeScheme === 'USL') {
        bytes += 36; // B[3][3]
    }
    const domTransfer = String(dp['transfer_scheme'] || 'BSpline');
    let needLp = (domTransfer === 'GIMP');
    let needEpNl = Boolean(dp['smooth_plastic_strain']);
    let needWeibull = false;
    let needDem = Boolean(dp['enable_dem_contact']);
    let needEnergetic = false;
    let needHyper = false;
    let needHill = false;

    if (state) {
        for (const n of state.nodes) {
            if (n.type !== 'Material') continue;
            const mp = n.parameters || {};
            if (String(mp['transfer_scheme'] || '') === 'GIMP') needLp = true;
            if (mp['smooth_plastic_strain'] === true || mp['smooth_plastic_strain'] === 'Enabled') needEpNl = true;
            if (mp['enable_heterogeneity'] === true || Number(mp['material_heterogeneity'] ?? 0) > 0) needWeibull = true;
            const mModel = String(mp['material_model'] || '');
            if (/JWL|CREST|Lee.?Tarver|Concrete|RHT|K&C|CSCM|CDP|Drucker|Foam/i.test(mModel)) needEnergetic = true;
            if (/Neo.?Hookean|Mooney|Yeoh|Ogden|Hyperelastic/i.test(mModel)) needHyper = true;
            if (/Hill48/i.test(mModel)) needHill = true;
        }
    }
    if (needLp) bytes += 12;
    if (needEpNl) bytes += 4;
    if (needWeibull) bytes += 4;
    if (needDem) bytes += 4;
    if (needEnergetic) bytes += 12;
    if (needHyper) bytes += 36;
    if (needHill) bytes += 24;
    return bytes;
}

export function estimateSPH3DSoABytesPerParticle(domainNode?: Node): number {
    const dp = domainNode?.parameters || {};
    const prec = String(dp['precision'] ?? 'FP32').toUpperCase();
    const isFP64 = prec === 'FP64' || prec === 'DOUBLE' || prec === 'FLOAT64';
    const baseBytes = isFP64 ? 670 : 346;
    const enableSplit = dp['enable_gas_splitting'] === true || dp['enable_gas_splitting'] === 'true' || dp['enable_gas_splitting'] === 'Enabled';
    const rawCap = Number(dp['split_capacity_factor'] ?? 1.5);
    const cap = (enableSplit && Number.isFinite(rawCap) && rawCap >= 1.0) ? rawCap : 1.0;
    return Math.round(baseBytes * cap);
}

export function resolveMPMCounts(node: Node, state?: SimulationState) {
    const is3D = node.type === 'MPMObject3D' || node.type === 'SPHObject3D' || node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D';
    const { cellSize, domainPpc, domainNode, meshNode } = resolveMPMGridAndDomain(node, state);
    const isSPH = node.type === 'SPHDomain3D' || domainNode?.type === 'SPHDomain3D' || (node.type === 'SPHObject3D' && domainNode?.type !== 'MPMDomain3D');
    const bytesPerParticle = isSPH
        ? estimateSPH3DSoABytesPerParticle(node.type === 'SPHDomain3D' ? node : domainNode)
        : (is3D ? estimateMPM3DSoABytesPerParticle(domainNode, state) : 128);
    const hostBytesPerParticle = is3D ? 220 : 128;

    if (node.type === 'MPMObject3D' || node.type === 'SPHObject3D' || node.type === 'MPMObject2D') {
        const shapeType = String(node.parameters['shape_type'] || (is3D ? 'Box' : 'Rectangle'));
        const ppc = resolveEffectiveMPMPpc(node.parameters['ppc'], domainPpc, is3D);
        const particlesPerDim = is3D ? Math.max(1, Math.round(Math.cbrt(ppc))) : Math.max(1, Math.round(Math.sqrt(ppc)));
        const rawSphSpacing = Number(domainNode?.parameters?.['particle_spacing'] ?? 0);
        const p_dx = (isSPH && Number.isFinite(rawSphSpacing) && rawSphSpacing > 0)
            ? rawSphSpacing
            : (cellSize / particlesPerDim);
        const p_vol = is3D ? Math.pow(p_dx, 3) : Math.pow(p_dx, 2);

        // The solver only seeds particles inside the computational domain (when a mesh bounds box is connected).
        let domainBox: MPMDomainBox | undefined;
        if (is3D && meshNode) {
            const mp = meshNode.parameters || {};
            const csz = Math.max(1e-9, cellSize);
            const nxc = Math.max(1, Math.round((Number(mp.xmax ?? 0.5) - Number(mp.xmin ?? -0.5)) / csz));
            const nyc = Math.max(1, Math.round((Number(mp.ymax ?? 0.5) - Number(mp.ymin ?? -0.5)) / csz));
            const nzc = Math.max(1, Math.round((Number(mp.zmax ?? 0.5) - Number(mp.zmin ?? -0.5)) / csz));
            const bx = Number(mp.xmin ?? -0.5), by = Number(mp.ymin ?? -0.5), bz = Number(mp.zmin ?? -0.5);
            domainBox = { xmin: bx, xmax: bx + nxc * csz, ymin: by, ymax: by + nyc * csz, zmin: bz, zmax: bz + nzc * csz };
        }
        const { volume, isStlEstimated, fullVolume, clippedFraction } = getMPMObjectVolumeInDomain(node, state, domainBox);

        // Resolve seeding exactly like the serializer (object overrides domain; 'Default' inherits).
        let seedDist: string = 'Cartesian';
        let seedFill: string = 'Stairstepped';
        try {
            const nm = { object: String(node.parameters?.['name'] ?? node.id), domain: String(domainNode?.parameters?.['name'] ?? domainNode?.id ?? '') };
            seedDist = resolveParticleDistribution(node.parameters?.['particle_distribution'], domainNode?.parameters?.['particle_distribution'], nm).distribution;
            seedFill = resolveBoundaryFilling(node.parameters?.['boundary_filling'], domainNode?.parameters?.['boundary_filling'], nm).filling;
        } catch { /* invalid value: fall back to solver defaults for display */ }

        // 'lattice' = solver lattice rules (Cartesian/Hexagonal); 'statistical' = Jittered/BlueNoise expected count;
        // 'volume' = body-volume / particle-volume model.
        let countModel: 'lattice' | 'statistical' | 'volume' = 'volume';
        let latticeCount: number | null = null;
        const isRandomSeeding = (seedDist === 'Jittered' || seedDist === 'BlueNoise');
        if (shapeType === 'STL' && domainBox && isRandomSeeding) {
            countModel = 'statistical';
        } else if (shapeType === 'STL' && domainBox) {
            const s = resolveMPMSTLSource(node, state);
            const meta = s.file ? getSTLGeometryMeta(s.file) : undefined;
            if (meta?.vertices && meta.vertices.length >= 9) {
                const winding = s.voxelization === 'winding_number';
                const hex = seedDist === 'Hexagonal';
                const partial = seedFill === 'Partial' && !winding;
                const key = `L|${s.file}|${meta.triangleCount}|${s.originMode}|${s.sx},${s.sy},${s.sz},${s.px},${s.py},${s.pz},${s.rx},${s.ry},${s.rz}|${domainBox.xmin},${domainBox.xmax},${domainBox.ymin},${domainBox.ymax},${domainBox.zmin},${domainBox.zmax}|${p_dx}|${hex}|${partial}`;
                let cached = mpmInDomainVolumeCache.get(key);
                if (cached === undefined) {
                    const c = stlLatticeParticleCount(meta.vertices, {
                        sx: s.sx, sy: s.sy, sz: s.sz, px: s.px, py: s.py, pz: s.pz, rx: s.rx, ry: s.ry, rz: s.rz,
                        center: s.originMode === 'Center'
                    }, domainBox, p_dx, p_dx, p_dx, hex, partial);
                    cached = c === null ? -1 : c;
                    if (mpmInDomainVolumeCache.size > 256) mpmInDomainVolumeCache.clear();
                    mpmInDomainVolumeCache.set(key, cached);
                }
                if (cached >= 0) {
                    latticeCount = cached;
                    countModel = 'lattice';
                }
            }
        }
        const estParticles = latticeCount !== null
            ? latticeCount
            : (domainBox
                ? Math.max(0, Math.round(volume / (p_vol > 0 ? p_vol : 1e-9)))
                : Math.max(1, Math.round(volume / (p_vol > 0 ? p_vol : 1e-9))));
        const ramMB = (estParticles * hostBytesPerParticle) / (1024 * 1024);
        const vramMB = (estParticles * bytesPerParticle) / (1024 * 1024);

        let stlFile = String(node.parameters['stl_file'] || '');
        if (!stlFile && state) {
            const stlConn = state.connections.find(c => c.toNode === node.id && c.toPort === 'stl');
            if (stlConn) {
                const stlNode = state.nodes.find(n => n.id === stlConn.fromNode);
                if (stlNode && stlNode.type === 'STLGeometry') {
                    stlFile = String(stlNode.parameters['stl_file'] || '');
                }
            }
        }
        const stlMeta = shapeType === 'STL' && stlFile ? getSTLGeometryMeta(stlFile) : undefined;

        return { is3D, isSPH, shapeType, ppc, p_dx, p_vol, volume, fullVolume, clippedFraction, seedDist, seedFill, countModel, estParticles, ramMB, vramMB, bytesPerParticle, stlFile, stlMeta, isStlEstimated };
    } else {
        // MPMDomain3D, SPHDomain3D, or MPMDomain2D — single source of truth: sum per-object resolveMPMCounts()
        const ppc = resolveEffectiveMPMPpc(node.parameters['ppc'], domainPpc, is3D);
        const particlesPerDim = is3D ? Math.max(1, Math.round(Math.cbrt(ppc))) : Math.max(1, Math.round(Math.sqrt(ppc)));
        const rawSphSpacing = Number(node.parameters['particle_spacing'] ?? 0);
        const p_dx = (node.type === 'SPHDomain3D' && Number.isFinite(rawSphSpacing) && rawSphSpacing > 0)
            ? rawSphSpacing
            : (cellSize / particlesPerDim);
        const p_vol = is3D ? Math.pow(p_dx, 3) : Math.pow(p_dx, 2);

        let connectedParticles = 0;
        let dfgsParticles = 0;
        let objCount = 0;
        let hasAnyDfgs = parseParamBool(node.parameters['enable_crack_splitting'], false);
        const hasAnyNonlocal = parseParamBool(node.parameters['smooth_plastic_strain'], false) ||
            Boolean(state?.nodes.some(n => n.type === 'Material' && parseParamBool(n.parameters?.smooth_plastic_strain, false)));

        if (state) {
            const objConns = state.connections.filter(c => c.toNode === node.id && (c.toPort === 'objects' || c.toPort === 'mpm' || c.toPort === 'couplers'));
            const countedObjIds = new Set<string>();
            const candidateObjs: Node[] = [];
            for (const conn of objConns) {
                const fromNode = state.nodes.find(n => n.id === conn.fromNode);
                if (!fromNode) continue;
                if (fromNode.type === 'MPMObject3D' || fromNode.type === 'SPHObject3D' || fromNode.type === 'MPMObject2D') {
                    candidateObjs.push(fromNode);
                } else if (fromNode.type === 'MPMContactCoupler3D') {
                    const couplerConns = state.connections.filter(cc => cc.toNode === fromNode.id && (cc.toPort === 'objects' || !cc.toPort));
                    for (const cc of couplerConns) {
                        const co = state.nodes.find(n => n.id === cc.fromNode);
                        if (co && (co.type === 'MPMObject3D' || co.type === 'SPHObject3D')) candidateObjs.push(co);
                    }
                }
            }
            if (candidateObjs.length === 0 && node.type === 'SPHDomain3D' && !state.nodes.some(n => n.type === 'MPMDomain3D')) {
                for (const n of state.nodes) {
                    if (n.type === 'SPHObject3D' || n.type === 'MPMObject3D') candidateObjs.push(n);
                }
            }
            for (const objNode of candidateObjs) {
                if (countedObjIds.has(objNode.id)) continue;
                countedObjIds.add(objNode.id);
                objCount++;
                const objCounts = resolveMPMCounts(objNode, state);
                const nObjPts = objCounts.estParticles ?? 0;
                connectedParticles += nObjPts;

                if (node.type !== 'SPHDomain3D') {
                    // Check if this object's material enables DFGS crack splitting
                    let objDfgs = parseParamBool(node.parameters['enable_crack_splitting'], false);
                    const matConn = state.connections.find(c => c.toNode === objNode.id && state.nodes.find(n => n.id === c.fromNode)?.type === 'Material');
                    const matNode = matConn ? state.nodes.find(n => n.id === matConn.fromNode) : undefined;
                    if (matNode && matNode.parameters?.enable_crack_splitting !== undefined && matNode.parameters?.enable_crack_splitting !== 'Default') {
                        objDfgs = parseParamBool(matNode.parameters.enable_crack_splitting, false);
                    }
                    if (objDfgs) {
                        hasAnyDfgs = true;
                        dfgsParticles += nObjPts;
                    }
                }
            }
        }

        const totalVramMB = (connectedParticles * bytesPerParticle) / (1024 * 1024);

        // Estimate Grid + DFGS VRAM (0 for meshless SPHDomain3D; sparse/dense tile pool for MPMDomain3D)
        let estGridVramMB = 0;
        let estDfgsVramMB = 0;
        if (is3D && node.type !== 'SPHDomain3D') {
            const mp = meshNode?.parameters || node.parameters || {};
            const xmin = Number(mp.xmin ?? -0.5);
            const xmax = Number(mp.xmax ?? (xmin + 1.0));
            const ymin = Number(mp.ymin ?? -0.5);
            const ymax = Number(mp.ymax ?? (ymin + 1.0));
            const zmin = Number(mp.zmin ?? -0.5);
            const zmax = Number(mp.zmax ?? (zmin + 1.0));
            const nx = Math.max(1, Math.round((xmax - xmin) / Math.max(1e-6, cellSize))) + 1;
            const ny = Math.max(1, Math.round((ymax - ymin) / Math.max(1e-6, cellSize))) + 1;
            const nz = Math.max(1, Math.round((zmax - zmin) / Math.max(1e-6, cellSize))) + 1;
            const totalGridNodes = nx * ny * nz;
            const isSparse = (meshNode?.type === 'SparseDomainMesh3D') ||
                parseParamBool(node.parameters['mpm_sparse_grid'], false) ||
                parseParamBool(node.parameters['sparse_grid'], false) ||
                (totalGridNodes >= 262144);
            const bytesPerNode = 96 + 8 + (hasAnyNonlocal ? 4 : 0); // MPMGridNode3D(96) + uint64 active(8) + ep_tmp(4)
            if (isSparse) {
                const totalTiles = Math.max(1, Math.ceil(nx / 4) * Math.ceil(ny / 4) * Math.ceil(nz / 4));
                const estActiveTiles = Math.min(totalTiles, Math.max(64, Math.ceil((connectedParticles / (64 * Math.max(1, ppc))) * 1.8) + 64));
                const tileDirBytes = totalTiles <= 4194304 ? (totalTiles * 4) : (estActiveTiles * 4 * 12);
                estGridVramMB = (tileDirBytes + estActiveTiles * 64 * bytesPerNode) / (1024 * 1024);
                if (hasAnyDfgs) {
                    const estDfgsTiles = Math.min(estActiveTiles, Math.max(32, Math.ceil((dfgsParticles / (64 * Math.max(1, ppc))) * 0.5) + 32));
                    estDfgsVramMB = (estDfgsTiles * 64 * 160) / (1024 * 1024);
                }
            } else {
                estGridVramMB = (totalGridNodes * bytesPerNode) / (1024 * 1024);
                if (hasAnyDfgs) {
                    estDfgsVramMB = (totalGridNodes * 160) / (1024 * 1024);
                }
            }
        }
        const estTotalVramMB = totalVramMB + estGridVramMB + estDfgsVramMB;

        // Attach live runtime stats if this model is currently initialized/running
        let liveStats: LiveMPMStats | undefined;
        if (activeStateManagerInstance) {
            const ownerModelId = (state as any)?.id || activeStateManagerInstance.getActiveModel()?.id;
            const status = ownerModelId ? activeStateManagerInstance.getModelStatus(ownerModelId) : undefined;
            if (ownerModelId && status && status !== 'UNINITIALIZED' && status !== 'INCOMPLETE') {
                liveStats = activeStateManagerInstance.getLiveMPMStats(ownerModelId);
            }
        }

        return {
            is3D, isSPH, ppc, p_dx, p_vol, objCount, connectedParticles, cellSize,
            bytesPerParticle, totalVramMB, estGridVramMB, estDfgsVramMB, estTotalVramMB,
            hasAnyDfgs, liveStats
        };
    }
}

function resolveMPMGridAndDomain(node: Node, state?: SimulationState) {
    const isSPHNode = node.type === 'SPHDomain3D' || node.type === 'SPHObject3D';
    let cellSize = isSPHNode ? 0.02 : 0.01;
    let domainPpc = 8;
    if (!state) return { cellSize, domainPpc, domainNode: (node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D' || node.type === 'MPMDomain2D') ? node : (undefined as Node | undefined), meshNode: undefined as Node | undefined };

    const is3D = node.type === 'MPMObject3D' || node.type === 'SPHObject3D' || node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D';

    let domainNode: Node | undefined;
    if (node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D' || node.type === 'MPMDomain2D') {
        domainNode = node;
    } else {
        const conn = state.connections.find(c => c.fromNode === node.id && (c.toPort === 'objects' || c.toPort === 'mpm'));
        if (conn) {
            const target = state.nodes.find(n => n.id === conn.toNode);
            if (target?.type === 'MPMContactCoupler3D') {
                const couplerOut = state.connections.find(cc => cc.fromNode === target.id && (cc.toPort === 'couplers' || cc.toPort === 'objects'));
                if (couplerOut) domainNode = state.nodes.find(n => n.id === couplerOut.toNode);
            } else {
                domainNode = target;
            }
        }
        if (!domainNode) {
            if (!is3D) {
                domainNode = state.nodes.find(n => n.type === 'MPMDomain2D');
            } else if (node.type === 'SPHObject3D') {
                domainNode = state.nodes.find(n => n.type === 'SPHDomain3D') || state.nodes.find(n => n.type === 'MPMDomain3D');
            } else {
                domainNode = state.nodes.find(n => n.type === 'MPMDomain3D') || state.nodes.find(n => n.type === 'SPHDomain3D');
            }
        }
    }

    if (domainNode?.type === 'SPHDomain3D') {
        cellSize = 0.02;
    }

    if (domainNode && domainNode.parameters['ppc'] !== undefined) {
        const dp = Number(domainNode.parameters['ppc']);
        if (Number.isFinite(dp) && dp > 0) domainPpc = Math.round(dp);
    }

    let meshNode: Node | undefined;
    if (domainNode) {
        const meshConn = state.connections.find(c => c.toNode === domainNode!.id && c.toPort === 'mesh');
        if (meshConn) {
            meshNode = state.nodes.find(n => n.id === meshConn.fromNode);
        }
    }

    if (!meshNode && domainNode?.type !== 'SPHDomain3D') {
        meshNode = state.nodes.find(n => is3D ? isDomainMesh3DNode(n.type) : isDomainMesh2DNode(n.type));
    } else if (!meshNode && domainNode?.type === 'SPHDomain3D' && !state.nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'MPMDomain3D' || n.type === 'MarineHarbourDomain')) {
        meshNode = state.nodes.find(n => isDomainMesh3DNode(n.type));
    }
    if (meshNode && meshNode.parameters['cell_size'] !== undefined) {
        const cs = Number(meshNode.parameters['cell_size']);
        if (Number.isFinite(cs) && cs > 0) cellSize = cs;
    }

    return { cellSize, domainPpc, domainNode, meshNode };
}

export function resolveNodeEffectiveTransferScheme(node: Node, state?: SimulationState): ResolvedTransferScheme | null {
    const nodes = state?.nodes || [];
    const conns = state?.connections || [];
    const domainNode = (node.type === 'MPMDomain3D' || node.type === 'MPMDomain2D')
        ? node
        : nodes.find(n => n.type === 'MPMDomain3D' || n.type === 'MPMDomain2D');
    const domainScheme = domainNode?.parameters?.['transfer_scheme'];
    const domainName = domainNode?.parameters?.['name'] || domainNode?.type;

    try {
        if (node.type === 'MPMDomain3D' || node.type === 'MPMDomain2D') {
            return resolveTransferScheme(undefined, undefined, domainScheme, { domain: domainName });
        }
        if (node.type === 'Material') {
            const matScheme = node.parameters?.['transfer_scheme'];
            if (!domainNode && isInheritScheme(matScheme)) return null;
            return resolveTransferScheme(undefined, matScheme, domainScheme, {
                material: node.parameters?.['name'] || node.id,
                domain: domainName,
            });
        }
        if (node.type === 'MPMObject3D' || node.type === 'MPMObject2D') {
            const matConn = conns.find(c => c.toNode === node.id && nodes.find(n => n.id === c.fromNode)?.type === 'Material');
            const matNode = matConn ? nodes.find(n => n.id === matConn.fromNode) : undefined;
            return resolveTransferScheme(
                node.parameters?.['transfer_scheme'],
                matNode?.parameters?.['transfer_scheme'],
                domainScheme,
                {
                    object: node.parameters?.['name'] || node.id,
                    material: matNode?.parameters?.['name'] || matNode?.id,
                    domain: domainName,
                }
            );
        }
    } catch {
        return null;
    }
    return null;
}

export function getMPMDisplayHTML(node: Node, state?: SimulationState): string {
    const info = resolveMPMCounts(node, state);
    const resolvedScheme = resolveNodeEffectiveTransferScheme(node, state);

    if (node.type === 'SPHObject3D') {
        let stlInfo = '';
        if (info.shapeType === 'STL' && info.stlFile) {
            const fileName = info.stlFile.split('/').pop();
            const estTag = info.isStlEstimated ? ` <span style="color: #e5c07b;">(Unloaded STL)</span>` : ` <span style="color: #98c379;">(${info.stlMeta ? info.stlMeta.triangleCount.toLocaleString() : 0} tris)</span>`;
            stlInfo = `<div style="color: #aaa; margin-bottom: 3px; font-style: italic; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">STL: ${fileName}${estTag}</div>`;
        }
        const aleOverride = String(node.parameters?.['ale_mode_override'] || 'Inherit');
        const sphDomain = state?.nodes.find(n => n.type === 'SPHDomain3D');
        const effAle = (aleOverride === 'Inherit' || !aleOverride)
            ? String(sphDomain?.parameters?.['ale_mode'] || 'ALE Shift')
            : aleOverride;
        return `<div style="background: rgba(6, 182, 212, 0.08); border: 1px solid #06b6d4; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #22d3ee; font-weight: bold; margin-bottom: 3px;">💧 SPH Particle Discretization (${(info.shapeType || 'BOX').toUpperCase()})</div>` +
               stlInfo +
               `<div>Discretized Particles: <b style="color: #fff;">${info.estParticles?.toLocaleString()}</b> (PPC = ${info.ppc})</div>` +
               `<div>Particle Spacing Δx: <b style="color: #22d3ee;">${((info.p_dx ?? 0.01) * 1000).toFixed(2)} mm</b></div>` +
               `<div>Kinematics Mode: <b style="color: #4ec9b0;">${effAle}</b>${aleOverride !== 'Inherit' ? ` <span style="color:#f59e0b;">(override)</span>` : ''}</div>` +
               `<div>Est. SoA Footprint: <b>Seed RAM ${(info.ramMB ?? 0).toFixed(1)} MB</b> | <b>GPU SoA ${(info.vramMB ?? 0).toFixed(1)} MB</b> (${info.bytesPerParticle ?? 188} B/p · 0 Grid)</div>` +
               `</div>`;
    } else if (node.type === 'SPHDomain3D') {
        const live = info.liveStats;
        const displayPts = (live && live.activeParticles > 0) ? live.activeParticles : (info.connectedParticles ?? 0);
        const liveBadge = (live && live.activeParticles > 0)
            ? ` <span style="background:#10b981;color:#052e16;font-size:9px;font-weight:700;padding:0 4px;border-radius:3px;">LIVE</span>`
            : ` <span style="color:#94a3b8;font-size:10px;">(est.)</span>`;
        const fmtMB = (mb: number) => mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(1)} MB`;
        const hFactor = Number(node.parameters?.['h_factor'] ?? 1.3);
        const hMm = ((info.p_dx ?? 0.01) * hFactor * 1000).toFixed(2);
        const kernel = String(node.parameters?.['kernel_type'] || 'Wendland C2');
        const flux = String(node.parameters?.['flux_scheme'] || 'Gamma-Riemann HLLC');
        const aleMode = String(node.parameters?.['ale_mode'] || 'ALE Shift');
        const vramLine = (live && live.vramTotalMB > 0)
            ? `<div>Live Solver VRAM: <b style="color: #22d3ee;">${fmtMB(live.vramTotalMB)}</b> <span style="color:#94a3b8;">(Meshless SoA · 0 Grid)</span></div>`
            : `<div>Est. VRAM: <b style="color: #22d3ee;">${fmtMB(info.totalVramMB ?? 0)}</b> <span style="color:#94a3b8;">(${info.bytesPerParticle ?? 188} B/p · 0 Grid VRAM)</span></div>`;
        return `<div style="background: rgba(6, 182, 212, 0.08); border: 1px solid #06b6d4; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #22d3ee; font-weight: bold; margin-bottom: 3px;">💧 3D Meshless SPH Domain Status</div>` +
               `<div>Connected Bodies: <b style="color: #fff;">${info.objCount}</b> (${displayPts.toLocaleString()} particles${liveBadge})</div>` +
               `<div>Particle Spacing Δx: <b>${((info.p_dx ?? 0.01) * 1000).toFixed(2)} mm</b> · Smoothing h: <b>${hMm} mm</b></div>` +
               `<div>Kernel & Flux: <b style="color: #4ec9b0;">${kernel}</b> · <b style="color: #38bdf8;">${flux}</b> (${aleMode})</div>` +
               vramLine +
               `</div>`;
    } else if (node.type === 'MPMObject3D' || node.type === 'MPMObject2D') {
        let stlInfo = '';
        if (info.shapeType === 'STL' && info.stlFile) {
            const fileName = info.stlFile.split('/').pop();
            const estTag = info.isStlEstimated ? ` <span style="color: #e5c07b;">(Unloaded STL)</span>` : ` <span style="color: #98c379;">(${info.stlMeta ? info.stlMeta.triangleCount.toLocaleString() : 0} tris)</span>`;
            stlInfo = `<div style="color: #aaa; margin-bottom: 3px; font-style: italic; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">STL: ${fileName}${estTag}</div>`;
        }
        const schemeLine = resolvedScheme
            ? `<div>Transfer Scheme: <b style="color: ${resolvedScheme.source === 'domain' ? '#4ec9b0' : '#f59e0b'};">${describeResolvedTransferScheme(resolvedScheme)}</b></div>`
            : '';

        return `<div style="background: rgba(168, 85, 247, 0.08); border: 1px solid #a855f7; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #c084fc; font-weight: bold; margin-bottom: 3px;">🔮 MPM Particle Discretization (${(info.shapeType || 'BOX').toUpperCase()})</div>` +
               stlInfo +
               `<div>Discretized Particles: <b style="color: #fff;">${info.estParticles?.toLocaleString()}</b> (PPC = ${info.ppc})${(info.clippedFraction ?? 0) > 0.005 ? ` <span style="color:#f59e0b;" title="The solver only seeds particles inside the computational domain; the part of the body outside it is not allocated.">· ${(((info.clippedFraction ?? 0)) * 100).toFixed(1)}% of body outside domain (excluded)</span>` : ''}</div>` +
               `<div>Particle Spacing: <b style="color: #4ec9b0;">${((info.p_dx ?? 0.01) * 1000).toFixed(2)} mm</b></div>` +
               (info.is3D && info.seedDist
                   ? `<div>Seeding: <b style="color: #4ec9b0;">${info.seedDist}</b> · <b style="color: #4ec9b0;">${info.seedFill}</b> <span style="color:#94a3b8;font-size:10px;" title="${info.countModel === 'lattice' ? 'Counted with the solver\'s own seeding lattice rules.' : info.countModel === 'statistical' ? 'Jittered/BlueNoise seeding is randomized by the solver, so this is the expected count (domain-clipped volume ÷ particle volume). The exact count appears as LIVE after Init.' : 'Volume ÷ particle volume. Does not model Hexagonal stagger or Partial boundary cells; the exact count appears as LIVE once the solver reports it.'}">(${info.countModel === 'lattice' ? 'lattice count' : info.countModel === 'statistical' ? 'expected, exact after Init' : 'volume model'})</span></div>`
                   : '') +
               schemeLine +
               `<div>Est. SoA Footprint: <b>Seed RAM ${(info.ramMB ?? 0).toFixed(1)} MB</b> | <b>GPU SoA ${(info.vramMB ?? 0).toFixed(1)} MB</b> (${info.bytesPerParticle ?? 116} B/p)</div>` +
               `</div>`;
    } else if (node.type === 'MPMDomain3D' || node.type === 'MPMDomain2D') {
        const overrides: string[] = [];
        if (state && resolvedScheme) {
            const objConns = state.connections.filter(c => c.toNode === node.id && (c.toPort === 'objects' || c.toPort === 'mpm'));
            const candidateObjs = objConns.length > 0
                ? objConns.map(c => state.nodes.find(n => n.id === c.fromNode)).filter((n): n is Node => !!n && (n.type === 'MPMObject3D' || n.type === 'MPMObject2D'))
                : state.nodes.filter(n => n.type === 'MPMObject3D' || n.type === 'MPMObject2D');
            const seen = new Set<string>();
            for (const objNode of candidateObjs) {
                if (seen.has(objNode.id)) continue;
                seen.add(objNode.id);
                const eff = resolveNodeEffectiveTransferScheme(objNode, state);
                if (eff && eff.scheme !== resolvedScheme.scheme) {
                    overrides.push(`${objNode.parameters?.['name'] || objNode.id}→${eff.scheme}`);
                }
            }
        }
        const schemeLine = resolvedScheme
            ? `<div>Transfer Scheme: <b style="color: #4ec9b0;">${resolvedScheme.scheme}</b> <span style="color:#94a3b8;">(domain default)</span>${overrides.length > 0 ? ` <span style="color:#f59e0b;" title="Materials overriding domain scheme: ${overrides.join(', ')}">· ${overrides.length} override${overrides.length === 1 ? '' : 's'}</span>` : ''}</div>`
            : '';
        const live = info.liveStats;
        const displayPts = (live && live.activeParticles > 0) ? live.activeParticles : (info.connectedParticles ?? 0);
        const liveBadge = (live && live.activeParticles > 0)
            ? ` <span style="background:#10b981;color:#052e16;font-size:9px;font-weight:700;padding:0 4px;border-radius:3px;">LIVE</span>`
            : ` <span style="color:#94a3b8;font-size:10px;">(est.)</span>`;
        const fmtMB = (mb: number) => mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(1)} MB`;
        let vramLine = '';
        if (live && live.vramTotalMB > 0) {
            const parts: string[] = [];
            if (live.vramSoAMB > 0) parts.push(`SoA ${fmtMB(live.vramSoAMB)}`);
            if (live.vramGridMB > 0) parts.push(`Grid ${fmtMB(live.vramGridMB)}`);
            if (live.vramDfgsMB > 0) parts.push(`DFGS ${fmtMB(live.vramDfgsMB)}`);
            if (live.vramMatGridMB > 0) parts.push(`Mat Grid ${fmtMB(live.vramMatGridMB)}`);
            const detail = parts.length > 0 ? ` <span style="color:#94a3b8;">(${parts.join(' · ')})</span>` : '';
            vramLine = `<div>Live Solver VRAM: <b style="color: #38bdf8;">${fmtMB(live.vramTotalMB)}</b>${detail}</div>`;
        } else {
            const dfgsPart = (info.estDfgsVramMB ?? 0) > 0 ? ` + DFGS ${fmtMB(info.estDfgsVramMB ?? 0)}` : '';
            vramLine = `<div>Est. VRAM: <b style="color: #38bdf8;">${fmtMB(info.estTotalVramMB ?? info.totalVramMB ?? 0)}</b> <span style="color:#94a3b8;">(SoA ${fmtMB(info.totalVramMB ?? 0)} + Grid ${fmtMB(info.estGridVramMB ?? 0)}${dfgsPart})</span></div>`;
        }
        return `<div style="background: rgba(78, 201, 176, 0.08); border: 1px solid #4ec9b0; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #4ec9b0; font-weight: bold; margin-bottom: 3px;">⚡ MPM Domain & Particle Status</div>` +
               `<div>Connected Bodies: <b style="color: #fff;">${info.objCount}</b> (${displayPts.toLocaleString()} particles${liveBadge})</div>` +
               `<div>Background Grid Spacing: <b>${((info.cellSize ?? 0.01) * 1000).toFixed(2)} mm</b></div>` +
               schemeLine +
               vramLine +
               `</div>`;
    }
    return '';
}



export function getFEMDisplayHTML(node: Node, state?: SimulationState): string {
    if (node.type === 'FEMObject3D') {
        const counts = resolveFEMCounts(node, state);
        const topoLbl = (counts.elementTopology === 'Tet4_ANP' || counts.elementTopology === 'Tet4') ? 'Tet4' : 'Hex8';
        const voxBadge = counts.isVoxelized ? ` · Voxelized` : '';
        return `<div style="background: rgba(34, 197, 94, 0.08); border: 1px solid #22c55e; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #4ade80; font-weight: bold; margin-bottom: 3px;">🧱 3D FEM Structural Mesh Spec (${topoLbl}${voxBadge})</div>` +
               `<div>Discretized Elements: <b style="color: #fff;">${counts.numElements.toLocaleString()} ${topoLbl} elements</b></div>` +
               `<div>Nodal Vertices: <b style="color: #4ade80;">${counts.numNodes.toLocaleString()} nodes</b></div>` +
               `<div>Element Dimensions: <b>${((counts.dx ?? 0.01) * 1000).toFixed(2)} × ${((counts.dy ?? 0.01) * 1000).toFixed(2)} × ${((counts.dz ?? 0.01) * 1000).toFixed(2)} mm</b></div>` +
               `<div>Discretized Volume: <b>${(counts.volume ?? 0.001).toFixed(6)} m³</b> | VRAM: <b>${(counts.vramMB ?? 0).toFixed(2)} MB</b></div>` +
               `</div>`;
    } else if (node.type === 'FEMDomain3D') {
        const counts = resolveFEMCounts(node, state);
        const topoLbl = (counts.elementTopology === 'Tet4_ANP' || counts.elementTopology === 'Tet4') ? 'Tet4' : 'Hex8';
        let debrisInfo = '';
        if (counts.convertToMpm) {
            debrisInfo = `<div>Debris Particle Conversion: <b style="color: #eab308;">${counts.mpmParticlesPerElem} pts/elem</b> (Max: ${counts.maxDebrisParticles.toLocaleString()} particles)</div>`;
        }
        const breakdown = (counts.numSolids || counts.numBeams)
            ? ` (<span style="color: #fff;">${(counts.numSolids ?? 0).toLocaleString()} ${topoLbl} solids</span>${counts.numBeams ? `, <span style="color: #38bdf8;">${counts.numBeams.toLocaleString()} beams</span>` : ''})`
            : '';
        const rebarLine = (counts.numBeams && counts.numBeams > 0)
            ? `<div>Rebar Reinforcement: <b style="color: #f59e0b;">Ø${((counts.rebarDiameter ?? 0.00953) * 1000).toFixed(2)} mm</b> (${counts.numBeams.toLocaleString()} beams)</div>`
            : '';
        return `<div style="background: rgba(34, 197, 94, 0.08); border: 1px solid #22c55e; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #4ade80; font-weight: bold; margin-bottom: 3px;">🏛️ 3D Explicit FEM Solver Domain</div>` +
               `<div>Connected Bodies: <b style="color: #fff;">${counts.objCount}</b> (${counts.totalElements.toLocaleString()} elements${breakdown})</div>` +
               rebarLine +
               `<div>Structural Nodes: <b style="color: #4ade80;">~${counts.totalNodes.toLocaleString()} nodes</b></div>` +
               debrisInfo +
               `<div>Est. FEM VRAM: <b style="color: #38bdf8;">${counts.totalVramMB.toFixed(2)} MB</b></div>` +
               `</div>`;
    } else if (node.type === 'LSDynaImporter3D') {
        const counts = resolveFEMCounts(node, state);
        const kFile = String(node.parameters['k_file'] || 'None specified');
        const fileName = kFile.split('/').pop();
        const dimStr = counts.bounds 
            ? `${(counts.bounds[1] - counts.bounds[0]).toFixed(2)} × ${(counts.bounds[3] - counts.bounds[2]).toFixed(2)} × ${(counts.bounds[5] - counts.bounds[4]).toFixed(2)} m`
            : `${((counts.dx ?? 0.03) * 100).toFixed(1)} cm grid`;
        const rebarLine = (counts.numBeams && counts.numBeams > 0)
            ? `<div>Rebar Reinforcement: <b style="color: #f59e0b;">Ø${((counts.rebarDiameter ?? 0.00953) * 1000).toFixed(2)} mm (${(counts.rebarDiameter ?? 0.00953).toFixed(5)} m)</b> · <span style="color:#38bdf8;">${counts.numBeams.toLocaleString()} beams</span></div>`
            : '';
        return `<div style="background: rgba(34, 197, 94, 0.08); border: 1px solid #22c55e; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #4ade80; font-weight: bold; margin-bottom: 3px;">📑 LS-DYNA Keyword Mesh Deck</div>` +
               `<div style="color: #aaa; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">Deck: <b>${fileName}</b></div>` +
               `<div>Discretized Elements: <b style="color: #fff;">${counts.totalElements.toLocaleString()}</b> (<span style="color:#4ade80;">${(counts.numSolids ?? 0).toLocaleString()} solids</span> | <span style="color:#38bdf8;">${(counts.numBeams ?? 0).toLocaleString()} beams</span>)</div>` +
               rebarLine +
               `<div>Keyword Nodal Points: <b style="color: #4ade80;">${counts.totalNodes.toLocaleString()} nodes</b></div>` +
               `<div>Bounding Enclosure: <b>${dimStr}</b> (dx: ${((counts.dx ?? 0.03) * 1000).toFixed(1)} mm)</div>` +
               `<div>Scale Factor: <b>${Number(node.parameters['scale_factor'] ?? 1.0)}x</b> | VRAM: <b>${counts.totalVramMB.toFixed(2)} MB</b></div>` +
               `</div>`;
    }
    return '';
}

export function resolveGeometryCounts(node: Node, _state?: SimulationState) {
    if (node.type === 'STLGeometry' || node.type === 'Obstacle3D') {
        const stlFile = String(node.parameters['stl_file'] || '');
        const meta = getSTLGeometryMeta(stlFile);
        const sx = Math.abs(Number(node.parameters['scale_x'] ?? 1.0)) || 1.0;
        const sy = Math.abs(Number(node.parameters['scale_y'] ?? 1.0)) || 1.0;
        const sz = Math.abs(Number(node.parameters['scale_z'] ?? 1.0)) || 1.0;
        const triangleCount = meta ? meta.triangleCount : 0;
        const rawVolume = meta ? meta.volume : 0.001;
        const volume = rawVolume * sx * sy * sz;
        const rawBounds = meta ? meta.bounds : [-0.05, 0.05, -0.05, 0.05, -0.05, 0.05];
        const bounds: [number, number, number, number, number, number] = [
            rawBounds[0] * sx, rawBounds[1] * sx,
            rawBounds[2] * sy, rawBounds[3] * sy,
            rawBounds[4] * sz, rawBounds[5] * sz
        ];
        return { stlFile, triangleCount, volume, bounds, scaleStr: `${sx} × ${sy} × ${sz}` };
    } else if (node.type === 'PrimitiveGeometry3D') {
        const primitives = Array.isArray(node.parameters['primitives']) ? node.parameters['primitives'] : [];
        const count = primitives.length;
        const spheres = primitives.filter((p: any) => p.type === 'sphere').length;
        const boxes = primitives.filter((p: any) => p.type === 'box' || p.type === 'cuboid' || p.type === 'cube').length;
        const cylinders = primitives.filter((p: any) => p.type === 'cylinder').length;
        const wedges = primitives.filter((p: any) => p.type === 'wedge').length;
        return { count, spheres, boxes, cylinders, wedges, primitives };
    }
    return { count: 0 };
}

export function getGeometryDisplayHTML(node: Node, state?: SimulationState): string {
    if (node.type === 'STLGeometry') {
        const counts = resolveGeometryCounts(node, state);
        const fileName = (counts.stlFile || 'No file selected').split('/').pop();
        const b = counts.bounds ?? [-0.05, 0.05, -0.05, 0.05, -0.05, 0.05];
        const dx = Math.abs(b[1] - b[0]);
        const dy = Math.abs(b[3] - b[2]);
        const dz = Math.abs(b[5] - b[4]);

        return `<div style="background: rgba(234, 179, 8, 0.08); border: 1px solid #eab308; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #facc15; font-weight: bold; margin-bottom: 3px;">📐 STL CAD Surface Geometry</div>` +
               `<div style="color: #aaa; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">File: <b>${fileName}</b></div>` +
               `<div>Surface Triangles: <b style="color: #fff;">${(counts.triangleCount ?? 0).toLocaleString()} tris</b></div>` +
               `<div>Bounding Box: <b>${(dx * 1000).toFixed(1)} × ${(dy * 1000).toFixed(1)} × ${(dz * 1000).toFixed(1)} mm</b></div>` +
               `<div>Watertight Volume: <b>${((counts.volume ?? 0.001) * 1e6).toFixed(2)} cm³</b></div>` +
               `</div>`;
    } else if (node.type === 'Obstacle3D') {
        const counts = resolveGeometryCounts(node, state);
        const fileName = (counts.stlFile || 'No file selected').split('/').pop();
        return `<div style="background: rgba(234, 179, 8, 0.08); border: 1px solid #eab308; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #facc15; font-weight: bold; margin-bottom: 3px;">🚧 3D Rigid Obstacle (STL)</div>` +
               `<div style="color: #aaa; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">Mesh: <b>${fileName}</b></div>` +
               `<div>Surface Triangles: <b style="color: #fff;">${(counts.triangleCount ?? 0).toLocaleString()} tris</b></div>` +
               `<div>Scale: <b>${counts.scaleStr || '1.0 × 1.0 × 1.0'}</b></div>` +
               `</div>`;
    } else if (node.type === 'PrimitiveGeometry3D') {
        const counts = resolveGeometryCounts(node, state);
        const wedgesPart = (counts.wedges ?? 0) > 0 ? ` · <b>${counts.wedges} Wedges</b>` : '';
        return `<div style="background: rgba(234, 179, 8, 0.08); border: 1px solid #eab308; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #facc15; font-weight: bold; margin-bottom: 3px;">🔷 CSG Primitives Composite Spec</div>` +
               `<div>Total Primitives: <b style="color: #fff;">${counts.count} shapes</b></div>` +
               `<div>Breakdown: <b>${counts.boxes ?? 0} Boxes</b> · <b>${counts.spheres ?? 0} Spheres</b> · <b>${counts.cylinders ?? 0} Cylinders</b>${wedgesPart}</div>` +
               `</div>`;
    }
    return '';
}

export function resolveCouplerCounts(node: Node, state?: SimulationState) {
    let fluidCells = 0;
    let solidElements = 0;
    let solidParticles = 0;

    if (state) {
        const meshNode = state.nodes.find(n => isDomainMesh3DNode(n.type) || isDomainMesh2DNode(n.type) || n.type === 'DomainMesh');
        if (meshNode) {
            const meshCounts = resolveMeshCounts(meshNode, state);
            fluidCells = meshCounts.totalCells;
        }

        // Sum FEMDomain3D nodes (which already aggregate their connected bodies) OR standalone FEM bodies — never both!
        const femDomainNodes = state.nodes.filter(n => n.type === 'FEMDomain3D');
        const femSources = femDomainNodes.length > 0
            ? femDomainNodes
            : state.nodes.filter(n => n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D');
        femSources.forEach(n => {
            const femCounts = resolveFEMCounts(n, state);
            solidElements += (femCounts.totalElements || femCounts.numElements);
        });

        const mpmDomain = state.nodes.find(n => n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'MPMDomain2D');
        if (mpmDomain) {
            const mpmCounts = resolveMPMCounts(mpmDomain, state);
            const live = mpmCounts.liveStats;
            solidParticles = (live && live.activeParticles > 0) ? live.activeParticles : (mpmCounts.connectedParticles ?? 0);
        } else {
            const mpmNodes = state.nodes.filter(n => n.type === 'MPMObject3D' || n.type === 'SPHObject3D' || n.type === 'MPMObject2D');
            mpmNodes.forEach(n => {
                const mpmCounts = resolveMPMCounts(n, state);
                solidParticles += mpmCounts.estParticles ?? 0;
            });
        }
    }

    return { fluidCells, solidElements, solidParticles };
}

export function getCouplerDisplayHTML(node: Node, state?: SimulationState): string {
    const counts = resolveCouplerCounts(node, state);
    if (node.type === 'FEMFSICoupler3D') {
        const cfdConn = state?.connections.find(c => c.toNode === node.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver'));
        const cfdNode = cfdConn ? state?.nodes.find(n => n.id === cfdConn.fromNode) : null;
        const femConn = state?.connections.find(c => c.toNode === node.id && (c.toPort === 'fem' || c.toPort === 'fem_domain' || c.toPort === 'fem_solver'));
        const femNode = femConn ? state?.nodes.find(n => n.id === femConn.fromNode) : null;

        const cfdLabel = cfdNode
            ? `<b style="color: #38bdf8;">${(cfdNode as any).name || cfdNode.parameters?.name || cfdNode.type} [${cfdNode.id.substring(0, 8)}]</b>`
            : `<span style="color: #f87171;">⚠️ Unwired (Select in Properties)</span>`;
        const femLabel = femNode
            ? `<b style="color: #4ade80;">${(femNode as any).name || femNode.parameters?.name || femNode.type} [${femNode.id.substring(0, 8)}]</b>`
            : `<span style="color: #f87171;">⚠️ Unwired (Select in Properties)</span>`;

        return `<div style="background: rgba(14, 165, 233, 0.08); border: 1px solid #0ea5e9; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #38bdf8; font-weight: bold; margin-bottom: 3px;">🌊 FSI Coupling Infrastructure (Eulerian CFD ⇄ Lagrangian FEM)</div>` +
               `<div>Eulerian CFD Solver: ${cfdLabel} (${counts.fluidCells.toLocaleString()} fluid cells)</div>` +
               `<div>Lagrangian FEM Solver: ${femLabel} (${counts.solidElements.toLocaleString()} solid Hex8 elements)</div>` +
               `<div>Coupling Mode: <b>Conservative SAT Cut-Cell Aperture · 2x2 Gauss Quadrature</b></div>` +
               `</div>`;
    } else if (node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D') {
        const cfdConn = state?.connections.find(c => c.toNode === node.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver'));
        const cfdNode = cfdConn ? state?.nodes.find(n => n.id === cfdConn.fromNode) : null;
        const mpmConn = state?.connections.find(c => c.toNode === node.id && (c.toPort === 'mpm' || c.toPort === 'mpm_domain'));
        const mpmNode = mpmConn ? state?.nodes.find(n => n.id === mpmConn.fromNode) : null;

        const cfdLabel = cfdNode
            ? `<b style="color: #38bdf8;">${(cfdNode as any).name || cfdNode.parameters?.name || cfdNode.type} [${cfdNode.id.substring(0, 8)}]</b>`
            : `<span style="color: #f87171;">⚠️ Unwired (Select in Properties)</span>`;
        const mpmLabel = mpmNode
            ? `<b style="color: #c084fc;">${(mpmNode as any).name || mpmNode.parameters?.name || mpmNode.type} [${mpmNode.id.substring(0, 8)}]</b>`
            : `<span style="color: #f87171;">⚠️ Unwired (Select in Properties)</span>`;

        return `<div style="background: rgba(14, 165, 233, 0.08); border: 1px solid #0ea5e9; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #38bdf8; font-weight: bold; margin-bottom: 3px;">🌊 FSI Coupling Infrastructure (Eulerian CFD ⇄ Lagrangian MPM)</div>` +
               `<div>Eulerian CFD Solver: ${cfdLabel} (${counts.fluidCells.toLocaleString()} cells)</div>` +
               `<div>Lagrangian MPM Domain: ${mpmLabel} (${counts.solidParticles.toLocaleString()} MPM particles)</div>` +
               `</div>`;
    } else if (node.type === 'MPMContactCoupler3D') {
        const mode = node.parameters?.['coupler_mode'] || 'Bonded (Single-Velocity)';
        const groupTag = node.parameters?.['coupler_group_tag'] || 'Bonded Group A';
        const isBonded = !mode.includes('Independent');
        const domConn = state?.connections.find(c => c.fromNode === node.id && (c.toPort === 'couplers' || c.toPort === 'objects'));
        const domId = domConn?.toNode || node.parameters?.['target_domain'] || '';
        const domNode = domId ? state?.nodes.find(n => n.id === domId) : state?.nodes.find(n => n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D');
        const domLabel = domNode
            ? `<b style="color: #c084fc;">${(domNode as any).name || domNode.parameters?.name || domNode.type} [${domNode.id.substring(0, 8)}]</b>`
            : `<span style="color: #f87171;">⚠️ Unwired</span>`;

        const wiredObjConns = (state?.connections || []).filter(c => c.toNode === node.id && (c.toPort === 'objects' || !c.toPort));
        const wiredObjs = wiredObjConns.map(c => state?.nodes.find(n => n.id === c.fromNode)).filter(Boolean) as Node[];
        const tagMatchedObjs = isBonded
            ? (state?.nodes || []).filter(n => (n.type === 'MPMObject3D' || n.type === 'SPHObject3D') && n.parameters?.['velocity_group'] === groupTag && !wiredObjs.some(w => w.id === n.id))
            : [];
        const allObjs = [...wiredObjs, ...tagMatchedObjs];
        const objListStr = allObjs.length > 0
            ? allObjs.map(o => `<b style="color:#e9d5ff;">${(o as any).name || o.parameters?.name || o.id.substring(0, 6)}</b>`).join(', ')
            : `<span style="color:#fbbf24;">No parts assigned yet (Connect MPMObject3D/SPHObject3D or set Velocity Group)</span>`;

        return `<div style="background: rgba(192, 132, 252, 0.08); border: 1px solid #c084fc; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #c084fc; font-weight: bold; margin-bottom: 3px;">🔗 Bardenhagen Velocity Field Coupler</div>` +
               `<div>Target Particle Domain: ${domLabel}</div>` +
               `<div>Kinematics Mode: <b style="color: ${isBonded ? '#4ade80' : '#38bdf8'};">${mode}</b>${isBonded ? ` · Tag: <b>${groupTag}</b>` : ''}</div>` +
               `<div>Coupled Parts (${allObjs.length}): ${objListStr}</div>` +
               `</div>`;
    }
    return '';
}

export function resolveTelemetryCounts(node: Node, _state?: SimulationState) {
    if (node.type === 'VirtualGauges') {
        const gauges = Array.isArray(node.parameters['gauges']) ? node.parameters['gauges'] : [];
        const activeFields = ['qty_pressure', 'qty_density', 'qty_velocity', 'qty_energy', 'qty_overpressure', 'qty_impulse'].filter(k => node.parameters[k] !== false);
        return { gaugeCount: gauges.length, activeFieldsCount: activeFields.length };
    } else if (node.type === 'VTKOutput') {
        const domains: string[] = [];
        const is3D = _state ? _state.nodes.some(n => n.type === 'CFDSolver3D' || isDomainMesh3DNode(n.type) || n.type === 'Telemetry3DViewport' || n.type === 'MPMDomain3D' || n.type === 'SPHDomain3D' || n.type === 'FEMDomain3D') : true;
        if (!is3D) {
            if (node.parameters['export_cfd_2d'] !== false) domains.push('2D CFD Grid');
            if (node.parameters['export_fem'] && _state?.nodes.some(n => n.type === 'FEMDomain3D' || n.type === 'FEMObject3D')) domains.push('FEM Elements');
            if (node.parameters['export_mpm'] && _state?.nodes.some(n => n.type === 'MPMDomain2D' || n.type === 'MPMObject2D')) domains.push('MPM Particles');
        } else {
            if (node.parameters['export_slices'] !== false) domains.push('Slices');
            if (node.parameters['export_volumes'] !== false) domains.push('3D Volume');
            if (node.parameters['export_obstacles'] !== false) domains.push('Voxel Shell');
            if (node.parameters['export_stl_faces'] !== false) domains.push(node.parameters['tessellate_stl_faces'] !== false ? 'STL (Tessellated)' : 'STL Faces');
            if (node.parameters['export_fem'] !== false && (!_state || _state.nodes.some(n => n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D'))) domains.push('FEM Elements');
            if (node.parameters['export_mpm'] !== false && (!_state || _state.nodes.some(n => n.type === 'MPMDomain3D' || n.type === 'MPMObject3D' || n.type === 'SPHDomain3D' || n.type === 'SPHObject3D'))) {
                domains.push(_state?.nodes.some(n => n.type === 'SPHDomain3D' || n.type === 'SPHObject3D') ? 'SPH Particles' : 'MPM Particles');
            }
            if (node.parameters['export_mpm_density_grid'] === true && (!_state || _state.nodes.some(n => n.type === 'MPMDomain3D' || n.type === 'MPMObject3D'))) domains.push('MPM Density Grid (.vts)');
        }
        return { exportDomains: domains };
    } else if (node.type === 'Telemetry3DViewport') {
        const slices = Array.isArray(node.parameters['slices']) ? node.parameters['slices'] : [];
        const activeSlices = slices.filter((s: any) => s.enabled !== false).length;
        return { sliceCount: slices.length, activeSlices };
    }
    return {};
}

export function getTelemetryDisplayHTML(node: Node, state?: SimulationState): string {
    if (node.type === 'VirtualGauges') {
        const counts = resolveTelemetryCounts(node, state);
        return `<div style="background: rgba(249, 115, 22, 0.08); border: 1px solid #f97316; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #fb923c; font-weight: bold; margin-bottom: 3px;">📊 Virtual Gauges Telemetry Probes</div>` +
               `<div>Active Sensor Probes: <b style="color: #fff;">${counts.gaugeCount ?? 0} probe points</b></div>` +
               `<div>Monitored Quantities: <b>${counts.activeFieldsCount ?? 0} physical channels</b></div>` +
               `</div>`;
    } else if (node.type === 'VTKOutput') {
        const counts = resolveTelemetryCounts(node, state);
        return `<div style="background: rgba(249, 115, 22, 0.08); border: 1px solid #f97316; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #fb923c; font-weight: bold; margin-bottom: 3px;">💾 VTK ParaView Exporter Pipeline</div>` +
               `<div>Export Domains: <b style="color: #fff;">${(counts.exportDomains ?? []).join(', ') || 'None'}</b></div>` +
               `<div>Format: <b>${node.parameters['vtk_format'] || 'Appended Binary XML'}</b></div>` +
               `</div>`;
    } else if (node.type === 'Telemetry3DViewport') {
        const counts = resolveTelemetryCounts(node, state);
        return `<div style="background: rgba(249, 115, 22, 0.08); border: 1px solid #f97316; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #fb923c; font-weight: bold; margin-bottom: 3px;">🖥️ 3D Viewport Telemetry Pipeline</div>` +
               `<div>Active Slices: <b style="color: #fff;">${counts.activeSlices ?? 0} / ${counts.sliceCount ?? 0} cut-planes</b></div>` +
               `<div>Refresh Rate: <b>${node.parameters['viewport_refresh_rate'] ?? 30} FPS</b></div>` +
               `</div>`;
    } else if (node.type === 'TelemetryText') {
        const layout = node.parameters['stream_layout'] || 'Columnar (Fixed-Width)';
        const filter = node.parameters['filter_level'] || 'All';
        const fontSize = node.parameters['font_size'] ?? 11;
        const cap = node.parameters['buffer_capacity'] ?? 100;
        return `<div style="background: rgba(14, 165, 233, 0.08); border: 1px solid #0ea5e9; border-radius: 4px; padding: 6px 8px; font-size: 11px;">` +
               `<div style="color: #38bdf8; font-weight: bold; margin-bottom: 3px;">📟 Live Terminal Text Telemetry</div>` +
               `<div>Layout: <b style="color: #fff;">${layout}</b> · Filter: <b style="color: #fff;">${filter}</b></div>` +
               `<div>Font Size: <b style="color: #4ade80;">${fontSize}px</b> · Buffer: <b>${cap} lines</b></div>` +
               `<div style="color: #94a3b8; font-size: 10px; margin-top: 3px;">💡 Tip: Hold <kbd style="background:#1e293b;padding:1px 4px;border-radius:3px;">Ctrl</kbd> + mouse wheel to zoom font directly.</div>` +
               `</div>`;
    }
    return '';
}

export function getMaterialDisplayHTML(node: Node, state?: SimulationState): string {
    if (node.type !== 'Material') return '';
    const p = node.parameters || {};
    const matModel = p['material_model'] || 'Hypoelastic';
    const isEnergetic = isExplosiveMaterialNode(node);

    const presetName = p['preset'] || 'Custom';
    const diff = getMaterialPresetDiff(p);
    const provenance = p['provenance'] || (presetName === 'Custom' ? 'user' : 'default');
    const testMethod = p['test_method'] || '';
    const reference = p['reference'] || '';

    const fmtVal = (v: any): string => {
        if (typeof v === 'boolean') return v ? 'Enabled' : 'Disabled';
        const n = Number(v);
        if (v !== '' && v !== null && !isNaN(n)) {
            if (n === 0) return '0';
            const abs = Math.abs(n);
            if (abs >= 1e5 || abs < 1e-3) return n.toExponential(3);
            return Number(n.toPrecision(5)).toString();
        }
        return String(v ?? '');
    };

    let provBadge = '';
    let provColor = '#ef4444';
    let provBg = 'rgba(239, 68, 68, 0.12)';
    let provBorder = 'rgba(239, 68, 68, 0.4)';
    let provTitle = 'Uncalibrated Default Values: Parameters are heuristic or placeholder defaults.';

    if (diff.basePreset && diff.isModified) {
        const modCount = diff.modifiedParams.length;
        provColor = '#f59e0b';
        provBg = 'rgba(245, 158, 11, 0.14)';
        provBorder = 'rgba(245, 158, 11, 0.45)';
        provBadge = modCount > 0 ? `🟠 Modified (${modCount})` : '🟠 Modified';
        provTitle = `Modified from preset "${diff.basePreset}" (${modCount} non-standard parameter${modCount === 1 ? '' : 's'}).`;
    } else if (provenance === 'experimental') {
        provColor = '#22c55e';
        provBg = 'rgba(34, 197, 94, 0.12)';
        provBorder = 'rgba(34, 197, 94, 0.4)';
        provBadge = '🟢 Calibrated';
        provTitle = 'Calibrated Experimental: Sourced directly from peer-reviewed hydrocode experiments.';
    } else if (provenance === 'hybrid') {
        provColor = '#eab308';
        provBg = 'rgba(234, 179, 8, 0.12)';
        provBorder = 'rgba(234, 179, 8, 0.4)';
        provBadge = '🟡 Hybrid';
        provTitle = 'Hybrid Calibration: Mixed experimental data and theoretical approximations.';
    } else if (provenance === 'user') {
        provColor = '#38bdf8';
        provBg = 'rgba(56, 189, 248, 0.12)';
        provBorder = 'rgba(56, 189, 248, 0.4)';
        provBadge = '🔵 Custom';
        provTitle = 'Standalone Custom Material: Detached from any preset origin.';
    } else {
        provBadge = '🔴 Uncalibrated';
    }

    let modifiedBannerHTML = '';
    if (diff.basePreset && diff.isModified) {
        const chips = diff.modifiedParams.map(m =>
            `<span style="display:inline-flex;align-items:center;gap:3px;background:rgba(245,158,11,0.12);border:1px solid rgba(245,158,11,0.35);border-radius:3px;padding:1px 5px;font-size:9.5px;color:#fde68a;" title="Standard (${diff.basePreset}): ${fmtVal(m.standardVal)}"><b>${m.key}</b>: ${fmtVal(m.currentVal)} <span style="color:#94a3b8;">(std: ${fmtVal(m.standardVal)})</span></span>`
        ).join('');
        modifiedBannerHTML = `
        <div style="margin-top: 5px; padding: 4px 6px; background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.3); border-radius: 3px; font-size: 10px; line-height: 1.3;">
            <div style="color: #fbbf24; font-weight: 600; margin-bottom: ${diff.modifiedParams.length > 0 ? '3px' : '0'};">Based on: <span style="color: #f8fafc;">${diff.basePreset}</span></div>
            ${diff.modifiedParams.length > 0 ? `<div style="display:flex;flex-wrap:wrap;gap:3px;">${chips}</div>` : ''}
        </div>`;
    }

    let detonatorWarning = '';
    if (isEnergetic && state) {
        const hasDetonator = state.nodes.some(n => 
            n.type === 'DetonatorLocation3D' || 
            n.type === 'TriggerLocation3D' || 
            n.type === 'DetonatorLocation' || 
            n.type === 'TriggerLocation'
        );
        if (!hasDetonator) {
            detonatorWarning = `
            <div style="margin-top: 5px; background: rgba(239, 68, 68, 0.15); border: 1px solid #ef4444; border-radius: 3px; padding: 4px 6px; color: #fca5a5; font-size: 10px; display: flex; align-items: center; gap: 5px; line-height: 1.25;">
                <span style="font-size: 12px; flex-shrink: 0;">⚠️</span>
                <div><b>Detonator Required:</b> Connect a DetonatorLocation node to initiate detonation wavefront.</div>
            </div>`;
        }
    }

    let pillarsHTML = '';
    if (isEnergetic) {
        const solid = p['solid_model'] || (matModel === 'CREST Reactive Burn' ? 'Davis Solid Reactant' : 'Mie-Grüneisen Shock Reactant');
        const burn = p['burn_model'] || (matModel === 'Lee-Tarver Ignition & Growth' ? 'Lee-Tarver 3-Stage ODE' : (matModel === 'CREST Reactive Burn' ? 'CREST Shock Entropy Kinetics' : 'Programmed Wavefront Burn'));
        const prod = p['product_model'] || (matModel === 'CREST Reactive Burn' ? 'Davis Detonation Product' : 'JWL Product Gas');

        let solidShort = 'Mie-Grüneisen';
        if (solid.includes('Davis')) solidShort = 'Davis Solid';
        else if (solid.includes('Elastic')) solidShort = 'Elastic Solid';

        let burnShort = 'Wavefront Burn';
        if (burn.includes('Lee-Tarver') || burn.includes('ODE')) burnShort = 'Lee-Tarver ODE';
        else if (burn.includes('CREST')) burnShort = 'CREST Kinetics';

        let prodShort = 'JWL Gas';
        if (prod.includes('Davis')) prodShort = 'Davis Gas';
        else if (prod.includes('Ideal')) prodShort = 'Ideal Gas';

        pillarsHTML = `
        <div style="margin-top: 5px; padding: 4px 6px; background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 4px; box-sizing: border-box; width: 100%;">
            <div style="font-size: 8.5px; font-weight: 700; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 3px;">Three-Pillar Energetic Architecture</div>
            <div style="display: flex; align-items: center; justify-content: space-between; gap: 3px; width: 100%; box-sizing: border-box;">
                <div style="flex: 1 1 0; min-width: 0; box-sizing: border-box; background: rgba(59, 130, 246, 0.15); border: 1px solid rgba(59, 130, 246, 0.35); border-radius: 3px; padding: 3px 4px; text-align: center; overflow: hidden;" title="Pillar 1 (Solid Reactant): ${solid}">
                    <div style="color: #93c5fd; font-size: 8px; font-weight: 700; letter-spacing: 0.3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">1. REACTANT</div>
                    <div style="color: #f8fafc; font-size: 9.5px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 1px;">${solidShort}</div>
                </div>
                <div style="color: #64748b; font-size: 9px; flex-shrink: 0; line-height: 1;">➔</div>
                <div style="flex: 1.1 1 0; min-width: 0; box-sizing: border-box; background: rgba(249, 115, 22, 0.15); border: 1px solid rgba(249, 115, 22, 0.35); border-radius: 3px; padding: 3px 4px; text-align: center; overflow: hidden;" title="Pillar 2 (Reaction Kinetics): ${burn}">
                    <div style="color: #fdba74; font-size: 8px; font-weight: 700; letter-spacing: 0.3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">2. KINETICS</div>
                    <div style="color: #f8fafc; font-size: 9.5px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 1px;">${burnShort}</div>
                </div>
                <div style="color: #64748b; font-size: 9px; flex-shrink: 0; line-height: 1;">➔</div>
                <div style="flex: 1 1 0; min-width: 0; box-sizing: border-box; background: rgba(239, 68, 68, 0.15); border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 3px; padding: 3px 4px; text-align: center; overflow: hidden;" title="Pillar 3 (Detonation Products): ${prod}">
                    <div style="color: #fca5a5; font-size: 8px; font-weight: 700; letter-spacing: 0.3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">3. EXPANSION</div>
                    <div style="color: #f8fafc; font-size: 9.5px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 1px;">${prodShort}</div>
                </div>
            </div>
        </div>`;
    }

    const isTrulyCustom = presetName === 'Custom' && !diff.basePreset;
    const specLineHTML = `<div style="margin-top: 3px; font-size: 10px; color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="Active constitutive formulation: ${matModel}"><b>Spec:</b> <span style="color: #f8fafc;">${matModel}</span>${(!diff.isModified && presetName !== 'Custom') ? ` <span style="color:#94a3b8;">· ${presetName}</span>` : ''}</div>`;

    const resolvedScheme = resolveNodeEffectiveTransferScheme(node, state);
    const schemeLineHTML = resolvedScheme
        ? `<div style="margin-top: 2px; font-size: 10px; color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="Effective MPM particle-to-grid transfer scheme: ${describeResolvedTransferScheme(resolvedScheme)}"><b>Transfer:</b> <span style="color: ${resolvedScheme.source === 'material' ? '#f59e0b' : '#4ec9b0'}; font-weight: 600;">${isInheritScheme(p['transfer_scheme']) ? `Default → ${describeResolvedTransferScheme(resolvedScheme)}` : describeResolvedTransferScheme(resolvedScheme)}</span></div>`
        : '';

    let metaHTML = '';
    if (!isTrulyCustom && (reference || testMethod)) {
        metaHTML = `
        <div style="margin-top: 4px; font-size: 9.5px; color: #94a3b8; display: flex; flex-direction: column; gap: 1px; line-height: 1.25;">
            ${testMethod ? `<div style="white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="${testMethod}"><b>Test:</b> ${testMethod}</div>` : ''}
            ${reference ? `<div style="white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #64748b;" title="${reference}"><b>Ref:</b> <i>${reference}</i></div>` : ''}
        </div>`;
    }

    return `
    <div style="background: rgba(30, 41, 59, 0.5); border: 1px solid #334155; border-radius: 4px; padding: 6px 8px; font-size: 11px; margin-bottom: 6px; box-sizing: border-box; overflow: hidden;">
        <div style="display: flex; justify-content: space-between; align-items: center; gap: 6px;">
            <span style="font-weight: 700; color: #f1f5f9; font-size: 11.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">${isEnergetic ? '💥 Energetic Material Spec' : '🧱 Material Specification'}</span>
            <span style="background: ${provBg}; border: 1px solid ${provBorder}; color: ${provColor}; border-radius: 3px; padding: 1px 5px; font-size: 9.5px; font-weight: 600; white-space: nowrap; flex-shrink: 0;" title="${provTitle}">${provBadge}</span>
        </div>
        ${specLineHTML}
        ${schemeLineHTML}
        ${modifiedBannerHTML}
        ${metaHTML}
        ${pillarsHTML}
        ${detonatorWarning}
    </div>`;
}

export function getEntityStatsHTML(node: Node, state?: SimulationState): string {
    if (node.type === 'DomainMesh' || isDomainMesh2DNode(node.type) || isDomainMesh3DNode(node.type) || node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D') {
        return getMeshDisplayHTML(node, state);
    }
    if (node.type === 'MPMObject3D' || node.type === 'SPHObject3D' || node.type === 'MPMObject2D' || node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D' || node.type === 'MPMDomain2D') {
        return getMPMDisplayHTML(node, state);
    }
    if (node.type === 'FEMObject3D' || node.type === 'FEMDomain3D' || node.type === 'LSDynaImporter3D') {
        return getFEMDisplayHTML(node, state);
    }
    if (node.type === 'STLGeometry' || node.type === 'PrimitiveGeometry3D') {
        return getGeometryDisplayHTML(node, state);
    }
    if (node.type === 'FEMFSICoupler3D' || node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D' || node.type === 'MPMContactCoupler3D') {
        return getCouplerDisplayHTML(node, state);
    }
    if (node.type === 'VirtualGauges' || node.type === 'VTKOutput' || node.type === 'Telemetry3DViewport' || node.type === 'TelemetryText') {
        return getTelemetryDisplayHTML(node, state);
    }
    if (node.type === 'Material') {
        return getMaterialDisplayHTML(node, state);
    }
    return '';
}

export function getTelemetryHeader(node?: Node | null): string {
    const params = node?.parameters || {};
    const layout = params.stream_layout || 'Columnar (Fixed-Width)';
    if (layout === 'Live Page (In-Place)' || layout === 'Multi-Line Cards') {
        return '';
    }
    if (layout === 'Standard Log' || layout === 'Dual-Deck (Page + Log)') {
        return 'TIMESTAMP    LEVEL    SCOPE    STEP    LOG MESSAGE';
    }
    const showDt = params.show_dt ?? true;
    const showBreakdown = params.show_timing_breakdown ?? true;
    const showMemory = params.show_memory ?? true;
    const showWall = params.show_wallclock ?? true;
    const tsMode = params.timestamp_mode || 'None';

    let parts: string[] = [];
    if (tsMode === 'Clock') parts.push('TIME    ');
    else if (tsMode === 'Relative') parts.push('REL_T   ');

    if (layout === 'Ultra-Compact') {
        parts.push('  STEP', '  SIM TIME');
        if (showDt) parts.push('      DT');
        if (showBreakdown) parts.push('  PHYS', '    IO');
        if (showMemory) parts.push('  VRAM');
        return parts.join(' │ ');
    }

    parts.push('  STEP');
    parts.push('  SIM TIME');
    if (showDt) parts.push('    DT(s)');
    if (showBreakdown) {
        parts.push('  PHYS');
        parts.push('    IO');
        parts.push('   COM');
    }
    if (showMemory) {
        parts.push('   RAM');
        parts.push('  VRAM');
    }
    if (showWall) {
        parts.push('   WALL');
    }
    return parts.join(' │ ');
}




