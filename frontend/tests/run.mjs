// Regression suite: material preset application + transfer scheme resolution.
// Run with `npm test` (compiles to .test-build via tsc, then runs this with plain node).
import { pathToFileURL } from 'node:url';
import { readdirSync, readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const build = join(here, '..', '.test-build');
const imp = (f) => import(pathToFileURL(join(build, f)).href);
const P = await imp('mpm-presets.js');
const S = await imp('state-manager.js');
const T = await imp('transfer-scheme.js');
const A = await imp('material-preset-apply.js');
const PS = await imp('particle-seeding.js');

let pass = 0, fail = 0;
function check(name, cond, detail = '') {
    if (cond) pass++; else { fail++; console.error(`FAIL: ${name} ${detail}`); }
}
function throws(fn) { try { fn(); return false; } catch { return true; } }

const D = S.NODE_DEFAULT_PARAMETERS.Material;
const names = Object.keys(P.MPM_MATERIAL_PRESETS);
const fresh = () => ({ id: 'm', type: 'Material', inputs: [], outputs: [], parameters: structuredClone(D) });
function apply(node, name) {
    const p = { ...node.parameters, preset: name };
    S.syncMPMMaterialParameters(node, p, 'preset');
    node.parameters = p;
    return node;
}
function edit(node, key, value) {
    const p = { ...node.parameters, [key]: value };
    S.syncMPMMaterialParameters(node, p, key);
    node.parameters = p;
    return node;
}
const physics = (n) => {
    const o = {};
    for (const k of Object.keys(n.parameters)) if (!A.PRESET_NON_PHYSICS_KEYS.has(k)) o[k] = n.parameters[k];
    return JSON.stringify(Object.entries(o).sort());
};

// 1. Preset hygiene
for (const n of names) {
    check(`preset '${n}' has no transfer_scheme`, !('transfer_scheme' in P.MPM_MATERIAL_PRESETS[n]));
}

// 2. History independence (poison with several different presets) + idempotence
const poisons = ['Weldox 700E', 'Lead (Chemical Pure)', 'Structural Steel (A36)', names[names.length - 1], names[Math.floor(names.length / 2)]]
    .filter((n) => P.MPM_MATERIAL_PRESETS[n]);
let checked = 0;
for (const n of names) {
    const a = apply(fresh(), n);
    const ref = physics(a);
    for (const poison of poisons) {
        const b = apply(apply(fresh(), poison), n);
        check(`history-independence '${n}' after '${poison}'`, physics(b) === ref);
    }
    check(`idempotence '${n}'`, physics(apply(a, n)) === ref);
    checked++;
    if (P.MPM_MATERIAL_PRESETS[n].material_model === 'Johnson-Cook') {
        const p = a.parameters;
        check(`JC '${n}' has explicit jc_d1..d5`, ['jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5'].every((k) => typeof p[k] === 'number'));
    }
}
check('checked every preset', checked === names.length && names.length > 100);

// 3. Transfer-scheme resolution table
const R = T.resolveTransferScheme;
const eq = (r, scheme, source) => r.scheme === scheme && r.source === source;
check('object wins', eq(R('GIMP', 'Radial MLS', 'Standard'), 'GIMP', 'object'));
check('material beats domain', eq(R('Default', 'Radial MLS', 'Standard'), 'Radial MLS', 'material'));
check('domain when inherit', eq(R('Default', 'Default', 'GIMP'), 'GIMP', 'domain'));
check('undefined inherits', eq(R(undefined, undefined, 'GIMP'), 'GIMP', 'domain'));
check('solver default', eq(R('Default', 'Default', 'Default'), 'BSpline', 'solver-default'));
check('unknown throws (object)', throws(() => R('Bogus', 'Default', 'Default')));
check('unknown throws (domain)', throws(() => R('Default', 'Default', 'Bogus')));
check('describe mentions source', T.describeResolvedTransferScheme(R('Default', 'Default', 'GIMP')).includes('domain'));

// 4. Migration
{
    const m = { transfer_scheme: 'BSpline' };
    check('migration BSpline->Default', T.migrateLegacyMaterialTransferScheme(m) && m.transfer_scheme === 'Default');
    const g = { transfer_scheme: 'GIMP' };
    check('migration leaves GIMP', !T.migrateLegacyMaterialTransferScheme(g) && g.transfer_scheme === 'GIMP');
    check('schema version >= 2', T.MODEL_SCHEMA_VERSION >= 2);
}

// 5. base_preset / modified behaviour
{
    const n = apply(fresh(), 'Weldox 700E');
    check('base_preset set', n.parameters.base_preset === 'Weldox 700E' && n.parameters.preset === 'Weldox 700E');
    const orig = n.parameters.yield_stress;
    edit(n, 'yield_stress', orig * 1.1);
    check('edit -> Custom', n.parameters.preset === 'Custom');
    check('edit keeps base_preset', n.parameters.base_preset === 'Weldox 700E');
    const diff = S.getMaterialPresetDiff(n.parameters);
    check('diff lists changed key', diff.modifiedParams.some((m) => (m.key ?? m) === 'yield_stress' || String(JSON.stringify(m)).includes('yield_stress')));
    edit(n, 'yield_stress', orig);
    check('revert restores preset', n.parameters.preset === 'Weldox 700E');
    edit(n, 'yield_stress', orig * 2);
    const p = { ...n.parameters, preset: 'Custom' };
    S.syncMPMMaterialParameters(n, p, 'preset');
    check('select Custom detaches', p.base_preset === undefined);

    // Editing a neutral JC damage key on a preset without D-values must flag Modified & keep base_preset
    const lead = fresh();
    lead.parameters.material_model = 'Johnson-Cook + Mie-Grüneisen';
    apply(lead, 'Lead (Chemical Pure)');
    check('Lead unmodified initially', !S.getMaterialPresetDiff(lead.parameters).isModified);
    edit(lead, 'jc_d1', 0.42);
    const leadDiff = S.getMaterialPresetDiff(lead.parameters);
    check('Lead jc_d1 edit -> Custom', lead.parameters.preset === 'Custom');
    check('Lead jc_d1 edit keeps base_preset', lead.parameters.base_preset === 'Lead (Chemical Pure)');
    check('Lead jc_d1 edit appears in diff', leadDiff.modifiedParams.some((m) => m.key === 'jc_d1'));

    // Changing transfer_scheme must NOT dirty the material preset
    const steel = apply(fresh(), 'Weldox 700E');
    edit(steel, 'transfer_scheme', 'GIMP');
    check('changing transfer_scheme keeps preset intact', steel.parameters.preset === 'Weldox 700E' && !S.getMaterialPresetDiff(steel.parameters).isModified);
}

// 5b. Unmodified preset diff check across EVERY preset + cross-model switching (Solid -> Air / JWL / Ideal Gas Charge)
for (const n of names) {
    const m = P.MPM_MATERIAL_PRESETS[n];
    const node = fresh();
    node.parameters.material_model = m.material_model;
    apply(node, n);
    const d = S.getMaterialPresetDiff(node.parameters);
    check(`unmodified preset '${n}' has empty diff`, !d.isModified && d.modifiedParams.length === 0,
        d.modifiedParams.length ? JSON.stringify(d.modifiedParams.map(x => `${x.key}:${x.currentVal}!=${x.standardVal}`)) : '');
}
{
    // Solid (Steel density 7850) -> Ideal Gas (Air) must compute air density ~1.225, NOT keep 7850
    const airFromFresh = fresh();
    airFromFresh.parameters.material_model = 'Ideal Gas';
    S.syncMPMMaterialParameters(airFromFresh, airFromFresh.parameters, 'material_model');
    const airFromSteel = apply(fresh(), 'Weldox 700E');
    airFromSteel.parameters.material_model = 'Ideal Gas';
    S.syncMPMMaterialParameters(airFromSteel, airFromSteel.parameters, 'material_model');
    check('Air after Steel has air density (<2 kg/m^3)', airFromSteel.parameters.density < 2.0, `got ${airFromSteel.parameters.density}`);
    check('Air after Steel matches fresh Air', physics(airFromSteel) === physics(airFromFresh));

    // Solid -> JWL Detonation Gas: history-independent across JWL presets
    const jwlNames = names.filter((k) => P.MPM_MATERIAL_PRESETS[k].material_model === 'JWL Detonation Gas');
    for (const jn of jwlNames) {
        const a = fresh(); a.parameters.material_model = 'JWL Detonation Gas'; apply(a, jn);
        const b = apply(fresh(), 'Weldox 700E'); b.parameters.material_model = 'JWL Detonation Gas'; apply(b, jn);
        check(`JWL '${jn}' after Solid matches fresh`, physics(a) === physics(b));
    }
}

// 5c. UI effective transfer-scheme display (Material, MPMObject, MPMDomain)
{
    const dom = { id: 'dom1', type: 'MPMDomain3D', inputs: [], outputs: [], parameters: { name: 'Domain', transfer_scheme: 'GIMP' } };
    const matDef = { id: 'mat1', type: 'Material', inputs: [], outputs: [], parameters: { ...structuredClone(D), name: 'CoreMat', transfer_scheme: 'Default' } };
    const matOvr = { id: 'mat2', type: 'Material', inputs: [], outputs: [], parameters: { ...structuredClone(D), name: 'TipMat', transfer_scheme: 'Radial MLS' } };
    const obj1 = { id: 'obj1', type: 'MPMObject3D', inputs: [], outputs: [], parameters: { name: 'Core' } };
    const obj2 = { id: 'obj2', type: 'MPMObject3D', inputs: [], outputs: [], parameters: { name: 'Tip' } };
    const state = { nodes: [dom, matDef, matOvr, obj1, obj2], connections: [{ id: 'c1', fromNode: 'mat1', fromPort: 'material', toNode: 'obj1', toPort: 'material' }, { id: 'c2', fromNode: 'mat2', fromPort: 'material', toNode: 'obj2', toPort: 'material' }] };
    const matHtml = S.getMaterialDisplayHTML(matDef, state);
    const matOvrHtml = S.getMaterialDisplayHTML(matOvr, state);
    const obj1Html = S.getMPMDisplayHTML(obj1, state);
    const obj2Html = S.getMPMDisplayHTML(obj2, state);
    const domHtml = S.getMPMDisplayHTML(dom, state);
    check('Material UI shows Default -> GIMP (inherited from domain)', matHtml.includes('Default → GIMP (inherited from domain)'));
    check('Material UI shows Radial MLS (set on material)', matOvrHtml.includes('Radial MLS (set on material)'));
    check('MPMObject UI shows GIMP (inherited from domain)', obj1Html.includes('GIMP (inherited from domain)'));
    check('MPMObject UI shows Radial MLS (set on material)', obj2Html.includes('Radial MLS (set on material)'));
    check('MPMDomain UI shows GIMP and 1 override', domHtml.includes('GIMP') && domHtml.includes('1 override'));
}

// 6. Static guard: no new ad-hoc preset merges in UI files (legacy sites allowlisted by count).
const LEGACY_MAX = { 'property-editor.ts': 7, 'property-grid.ts': 10, 'node-viewer.ts': 7, 'graph-renderer.ts': 7 };
for (const [file, max] of Object.entries(LEGACY_MAX)) {
    const src = readFileSync(join(here, '..', 'src', file), 'utf8');
    const count = (src.match(/Object\.assign\(\s*\w+\s*,\s*presetData\s*\)/g) || []).length;
    check(`${file}: preset merge sites (${count}) <= ${max}`, count <= max);
    check(`${file}: no hard-coded transfer_scheme option list`, !/\[\s*'Default'\s*,\s*'BSpline'/.test(src));
}
{
    const src = readFileSync(join(here, '..', 'src', 'mpm-presets.ts'), 'utf8');
    check('mpm-presets.ts has no transfer_scheme values', !/transfer_scheme\s*:\s*'/.test(src));
}

// 7. Particle lattice seeding resolution & defaults (Object > Domain > Solver Default)
{
    const Rdist = PS.resolveParticleDistribution;
    const Rfill = PS.resolveBoundaryFilling;
    const Rppc = PS.resolveParticlePpc;

    // Default parameters alignment
    check('MPMDomain3D defaults to Cartesian/Stairstepped/8',
        S.NODE_DEFAULT_PARAMETERS.MPMDomain3D.particle_distribution === 'Cartesian' &&
        S.NODE_DEFAULT_PARAMETERS.MPMDomain3D.boundary_filling === 'Stairstepped' &&
        S.NODE_DEFAULT_PARAMETERS.MPMDomain3D.ppc === 8);
    check('MPMObject3D defaults to Default/Default/0',
        S.NODE_DEFAULT_PARAMETERS.MPMObject3D.particle_distribution === 'Default' &&
        S.NODE_DEFAULT_PARAMETERS.MPMObject3D.boundary_filling === 'Default' &&
        S.NODE_DEFAULT_PARAMETERS.MPMObject3D.ppc === 0);
    check('MPMObject2D defaults to Default/Default/0',
        S.NODE_DEFAULT_PARAMETERS.MPMObject2D.particle_distribution === 'Default' &&
        S.NODE_DEFAULT_PARAMETERS.MPMObject2D.boundary_filling === 'Default' &&
        S.NODE_DEFAULT_PARAMETERS.MPMObject2D.ppc === 0);

    // particle_distribution resolution
    check('dist: object Default inherits domain BlueNoise', (() => {
        const r = Rdist('Default', 'BlueNoise');
        return r.distribution === 'BlueNoise' && r.source === 'domain';
    })());
    check('dist: object Cartesian explicitly overrides domain BlueNoise', (() => {
        const r = Rdist('Cartesian', 'BlueNoise');
        return r.distribution === 'Cartesian' && r.source === 'object';
    })());
    check('dist: undefined inherits domain Hexagonal', (() => {
        const r = Rdist(undefined, 'Hexagonal');
        return r.distribution === 'Hexagonal' && r.source === 'domain';
    })());
    check('dist: both Default falls back to solver default Cartesian', (() => {
        const r = Rdist('Default', 'Default');
        return r.distribution === 'Cartesian' && r.source === 'solver-default';
    })());
    check('dist: unknown throws', throws(() => Rdist('Bogus', 'Cartesian')));

    // boundary_filling resolution
    check('fill: object Default inherits domain Partial', (() => {
        const r = Rfill('Default', 'Partial');
        return r.filling === 'Partial' && r.source === 'domain';
    })());
    check('fill: object Stairstepped explicitly overrides domain Partial', (() => {
        const r = Rfill('Stairstepped', 'Partial');
        return r.filling === 'Stairstepped' && r.source === 'object';
    })());
    check('fill: both Default falls back to solver default Stairstepped', (() => {
        const r = Rfill('Default', 'Default');
        return r.filling === 'Stairstepped' && r.source === 'solver-default';
    })());
    check('fill: unknown throws', throws(() => Rfill('Bogus', 'Partial')));

    // ppc resolution
    check('ppc: object 0 inherits domain 27', (() => {
        const r = Rppc(0, 27, false);
        return r.ppc === 27 && r.source === 'domain';
    })());
    check('ppc: object Default/undefined inherits domain 64', (() => {
        const r = Rppc('Default', 64, false);
        return r.ppc === 64 && r.source === 'domain';
    })());
    check('ppc: object 8 explicitly overrides domain 27', (() => {
        const r = Rppc(8, 27, false);
        return r.ppc === 8 && r.source === 'object';
    })());
    check('ppc: both 0 falls back to solver default (8 for 3D, 4 for 2D)', (() => {
        const r3 = Rppc(0, 0, false);
        const r2 = Rppc(0, 0, true);
        return r3.ppc === 8 && r3.source === 'solver-default' && r2.ppc === 4 && r2.source === 'solver-default';
    })());

    // Static guard: property-grid.ts must never treat all keys starting with 'n' (e.g. nonlocal_radius, nu) as integers
    const pgSrc = readFileSync(join(here, '..', 'src', 'property-grid.ts'), 'utf8');
    check('property-grid.ts does not use key.startsWith(\'n\') for isInt', !/isInt\s*=.*key\.startsWith\('n'\)/.test(pgSrc));
    check('property-grid.ts includes smooth_plastic_strain in structuralKeys', /'smooth_plastic_strain'/.test(pgSrc));
}

// 8. Statistical Weibull heterogeneity defaults across entire preset database
{
    const PSCHEMA = await imp('param-schema.js');
    check('NUMERIC_KEYS includes weibull_corr_length and weibull_seed',
        PSCHEMA.NUMERIC_KEYS.includes('weibull_corr_length') && PSCHEMA.NUMERIC_KEYS.includes('weibull_seed'));
    check('Material defaults include weibull_corr_length=0.002 and weibull_seed=42',
        D.weibull_corr_length === 0.002 && D.weibull_seed === 42);

    const fluidGasCategories = new Set([
        'Ideal Gas Presets',
        'JWL Detonation Gas Presets',
        'Ideal Gas Blast Presets',
        'Tait Water & Hydrodynamic Fluids'
    ]);
    for (const n of names) {
        const p = P.MPM_MATERIAL_PRESETS[n];
        const nl = n.toLowerCase();
        const isFluidOrGas = fluidGasCategories.has(p.category) ||
            nl.includes('water (hydrodynamic') ||
            nl.includes('liquid water') ||
            nl.includes('seawater') ||
            nl.startsWith('nitromethane');
        if (isFluidOrGas) {
            check(`fluid/gas preset '${n}' omits solid weibull keys`,
                p.weibull_modulus === undefined && p.weibull_corr_length === undefined);
        } else {
            check(`solid preset '${n}' has calibrated weibull heterogeneity defaults`,
                typeof p.weibull_modulus === 'number' && p.weibull_modulus >= 3.0 && p.weibull_modulus <= 80.0 &&
                p.weibull_scale === 1.0 &&
                typeof p.weibull_ref_volume === 'number' && p.weibull_ref_volume >= 0.0 &&
                typeof p.weibull_corr_length === 'number' && p.weibull_corr_length >= 1.0e-5 && p.weibull_corr_length <= 0.25,
                `got m=${p.weibull_modulus}, scale=${p.weibull_scale}, Vref=${p.weibull_ref_volume}, lc=${p.weibull_corr_length}`);
        }
    }

    const ar550Key = names.find(k => k.includes('AR550'));
    check('AR550 preset uses metallurgical wrought armor Weibull defaults (m >= 20, Vref = 0, lc = 2.0 mm)', (() => {
        if (!ar550Key) return false;
        const p = P.MPM_MATERIAL_PRESETS[ar550Key];
        return p.weibull_modulus >= 20.0 && p.weibull_ref_volume === 0.0 && Math.abs(p.weibull_corr_length - 0.002) < 1e-9;
    })());

    const b4cKey = names.find(k => k.includes('B4C') || k.includes('Boron Carbide'));
    check('Ceramic preset uses Griffith reference volume (Vref > 0)', (() => {
        if (!b4cKey) return false;
        return P.MPM_MATERIAL_PRESETS[b4cKey].weibull_ref_volume > 0.0;
    })());
}

// 11. MPM Particle Count Parity (PPC=0 inherit bug fix + STL metadata + VRAM breakdown)
{
    const meshNode = { id: 'mesh-1', type: 'SparseDomainMesh3D', parameters: { cell_size: 0.0015, xmin: -0.5, xmax: 0.75, ymin: -0.75, ymax: 0.75, zmin: -0.75, zmax: 0.75 } };
    const domNode = { id: 'dom-1', type: 'MPMDomain3D', parameters: { ppc: 8, transfer_scheme: 'GIMP', velocity_scheme: 'APIC', enable_crack_splitting: false } };
    const matDfgs = { id: 'mat-1', type: 'Material', parameters: { material_model: 'Johnson-Cook + Mie-Grüneisen', enable_crack_splitting: true, smooth_plastic_strain: true } };
    const obj1 = { id: 'obj-1', type: 'MPMObject3D', parameters: { shape_type: 'Box', size_x: 0.03, size_y: 0.03, size_z: 0.03, ppc: 0 } }; // 0 = inherit domain PPC=8
    const obj2 = { id: 'obj-2', type: 'MPMObject3D', parameters: { shape_type: 'Box', size_x: 0.015, size_y: 0.015, size_z: 0.015, ppc: '' } }; // '' = inherit domain PPC=8
    const obj3 = { id: 'obj-3', type: 'MPMObject3D', parameters: { shape_type: 'Box', size_x: 0.015, size_y: 0.015, size_z: 0.015, ppc: 27 } }; // explicit override
    const mockState = {
        nodes: [meshNode, domNode, matDfgs, obj1, obj2, obj3],
        connections: [
            { fromNode: 'mesh-1', fromPort: 'out', toNode: 'dom-1', toPort: 'mesh' },
            { fromNode: 'obj-1', fromPort: 'out', toNode: 'dom-1', toPort: 'objects' },
            { fromNode: 'obj-2', fromPort: 'out', toNode: 'dom-1', toPort: 'objects' },
            { fromNode: 'obj-3', fromPort: 'out', toNode: 'dom-1', toPort: 'objects' },
            { fromNode: 'mat-1', fromPort: 'out', toNode: 'obj-2', toPort: 'material' },
        ]
    };
    const c1 = S.resolveMPMCounts(obj1, mockState);
    const c2 = S.resolveMPMCounts(obj2, mockState);
    const c3 = S.resolveMPMCounts(obj3, mockState);
    const cd = S.resolveMPMCounts(domNode, mockState);
    check('MPMObject3D ppc=0 inherits domain ppc=8', c1.ppc === 8, `got ${c1.ppc}`);
    check('MPMObject3D ppc="" inherits domain ppc=8', c2.ppc === 8, `got ${c2.ppc}`);
    check('MPMObject3D explicit ppc=27 preserved', c3.ppc === 27, `got ${c3.ppc}`);
    check('MPMDomain3D connectedParticles === exact sum of connected objects (no 8x undercount)',
        cd.connectedParticles === (c1.estParticles + c2.estParticles + c3.estParticles),
        `domain=${cd.connectedParticles}, sum=${c1.estParticles + c2.estParticles + c3.estParticles}`);
    check('MPMDomain3D estimates Phase 2 SoA + Grid + DFGS VRAM accurately',
        cd.bytesPerParticle > 80 && cd.bytesPerParticle <= 200 && cd.estDfgsVramMB > 0 && cd.estTotalVramMB > cd.totalVramMB,
        `B/p=${cd.bytesPerParticle}, soa=${cd.totalVramMB}, dfgs=${cd.estDfgsVramMB}, total=${cd.estTotalVramMB}`);

    // STL metadata registration immediately updates resolveMPMCounts from fallback
    const stlObj = { id: 'obj-stl', type: 'MPMObject3D', parameters: { shape_type: 'STL', stl_file: '/test/unit_cube_audit.stl', scale_x: 0.1, scale_y: 0.1, scale_z: 0.1, ppc: 0 } };
    const stlState = {
        nodes: [meshNode, domNode, stlObj],
        connections: [
            { fromNode: 'mesh-1', fromPort: 'out', toNode: 'dom-1', toPort: 'mesh' },
            { fromNode: 'obj-stl', fromPort: 'out', toNode: 'dom-1', toPort: 'objects' },
        ]
    };
    const beforeStl = S.resolveMPMCounts(stlObj, stlState);
    check('Unloaded STL flagged as estimated', beforeStl.isStlEstimated === true);
    // Register a 1x1x1 unit cube STL (12 triangles, volume = 1.0 m^3 -> scaled 0.1^3 = 0.001 m^3)
    const cubeTris = new Float32Array([
        0,0,0, 0,1,0, 1,1,0,  0,0,0, 1,1,0, 1,0,0,
        0,0,1, 1,0,1, 1,1,1,  0,0,1, 1,1,1, 0,1,1,
        0,0,0, 1,0,0, 1,0,1,  0,0,0, 1,0,1, 0,0,1,
        0,1,0, 0,1,1, 1,1,1,  0,1,0, 1,1,1, 1,1,0,
        0,0,0, 0,0,1, 0,1,1,  0,0,0, 0,1,1, 0,1,0,
        1,0,0, 1,1,0, 1,1,1,  1,0,0, 1,1,1, 1,0,1
    ]);
    S.registerSTLVertices('/test/unit_cube_audit.stl', cubeTris);
    const afterStl = S.resolveMPMCounts(stlObj, stlState);
    const afterDom = S.resolveMPMCounts(domNode, stlState);
    check('Loaded STL clears isStlEstimated and matches domain count',
        afterStl.isStlEstimated === false && afterDom.connectedParticles === afterStl.estParticles && afterStl.estParticles > 2000000,
        `obj=${afterStl.estParticles}, dom=${afterDom.connectedParticles}`);

    // Memory gate must equal display widgets exactly (no stale estimator, no 40%-of-domain cap)
    const MV = await import(pathToFileURL(join(build, 'memory-validator.js')).href);
    const gateDom = { ...domNode, parameters: { ...domNode.parameters, device: 'gpu' } };
    const gateState = { ...stlState, nodes: [meshNode, gateDom, stlObj] };
    const dc = S.resolveMPMCounts(gateDom, gateState);
    const est = MV.estimateNodeMemory(gateDom, gateState);
    const expVram = (dc.totalVramMB + dc.estGridVramMB + dc.estDfgsVramMB + 64) * 1024 * 1024;
    check('Memory gate VRAM === display-widget VRAM (+64 MiB CUDA ctx)', Math.abs(est.vramBytes - expVram) < 1024, `gate=${est.vramBytes}, widget=${expVram}`);
    check('Memory gate host RAM === 220 B/particle on exact particle count', Math.abs(est.ramBytes - (dc.connectedParticles * 220 + 64 * 1024 * 1024)) < 1024, `ram=${est.ramBytes}`);
    MV.setHardwareCapacity(16 * 1024 ** 3, 64 * 1024 ** 3);
    check('Risk scales with real hardware: 9 GiB VRAM on 16 GiB GPU is not CRITICAL', MV.categorizeRisk(1e9, 9 * 1024 ** 3) !== 'CRITICAL');
    check('Risk: 15.5 GiB VRAM on 16 GiB GPU is CRITICAL', MV.categorizeRisk(1e9, 15.5 * 1024 ** 3) === 'CRITICAL');
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
