// Permanent UI -> Solver Parameter Audit Gate.
// Run with `npm run audit:params` (compiles to .test-build first if needed).
import { pathToFileURL, fileURLToPath } from 'node:url';
import { readdirSync, readFileSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { execFileSync, spawnSync } from 'node:child_process';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const feRoot = join(here, '..');
const repoRoot = join(feRoot, '..');
const srcDir = join(feRoot, 'src');
const buildDir = join(feRoot, '.test-build');

// Ensure fresh TS build for runtime checks
execFileSync('npx', ['tsc', '--outDir', '.test-build', '--incremental', 'false'], { cwd: feRoot, stdio: 'pipe' });

const imp = (f) => import(pathToFileURL(join(buildDir, f)).href);
const S = await imp('state-manager.js');
const SER = await imp('serialization.js');
const PD = await imp('parameter-definitions.js');
const PS = await imp('param-schema.js');

let checks = 0;
let failures = 0;
function check(name, cond, detail = '') {
    checks++;
    if (!cond) {
        failures++;
        console.error(`FAIL: ${name}${detail ? ' — ' + detail : ''}`);
    }
}

// 1. Static Gate: no raw Boolean(node.parameters...) in core UI/serialization files
const coreFiles = ['pipeline-browser.ts', 'property-grid.ts', 'property-editor.ts', 'serialization.ts', 'graph-renderer.ts', 'node-viewer.ts', 'state-manager.ts'];
for (const fn of coreFiles) {
    const txt = readFileSync(join(srcDir, fn), 'utf8');
    const lines = txt.split('\n');
    lines.forEach((line, idx) => {
        if (/Boolean\([^)]*node\.parameters/.test(line)) {
            check(`No raw Boolean(node.parameters) in ${fn}:${idx + 1}`, false, line.trim());
        }
    });
}
check('Static raw-Boolean scan completed', true);

// 2. Static Gate: no duplicate hardcoded numericKeys arrays in the 4 core files
for (const fn of ['serialization.ts', 'property-editor.ts', 'node-viewer.ts', 'graph-renderer.ts']) {
    const txt = readFileSync(join(srcDir, fn), 'utf8');
    const hasHardcoded = /const numericKeys\s*=\s*\[(?![\s\S]{0,30}\.\.\.NUMERIC_KEYS)/.test(txt);
    check(`${fn} uses NUMERIC_KEYS SSOT`, !hasHardcoded);
}

// 3. Schema & Docs Gate: every MPMDomain3D / MPMObject3D / MPMContactCoupler3D / SPHDomain3D / SPHObject3D default has docs (unless display-only)
for (const nt of ['MPMDomain3D', 'MPMObject3D', 'MPMContactCoupler3D', 'SPHDomain3D', 'SPHObject3D']) {
    const defs = S.NODE_DEFAULT_PARAMETERS[nt] || {};
    for (const k of Object.keys(defs)) {
        if (S.DISPLAY_ONLY_KEYS.has(k)) continue;
        check(`${nt}.${k} documented in parameter-definitions.ts`, Boolean(PD.PARAMETER_DEFINITIONS[k] || PD.getParameterInfo?.(k)));
    }
}

// 4. Serialization Matrix Gate: every MPMDomain3D discrete option serializes with exact expected types/values
function makeState(domOverrides) {
    return {
        nodes: [
            { id: 'mesh1', type: 'DomainMesh3D', x: 0, y: 0, parameters: { xmin: 0, xmax: 0.1, ymin: 0, ymax: 0.1, zmin: 0, zmax: 0.1, cell_size: 0.02 } },
            { id: 'dom1', type: 'MPMDomain3D', x: 0, y: 0, parameters: { ...S.NODE_DEFAULT_PARAMETERS.MPMDomain3D, device: 'cpu', ...domOverrides } },
            { id: 'obj1', type: 'MPMObject3D', x: 0, y: 0, parameters: { ...S.NODE_DEFAULT_PARAMETERS.MPMObject3D, shape_type: 'Box', pos_x: 0.05, pos_y: 0.05, pos_z: 0.05, size_x: 0.04, size_y: 0.04, size_z: 0.04 } }
        ],
        connections: [
            { id: 'c1', fromNode: 'mesh1', fromPort: 'out', toNode: 'dom1', toPort: 'mesh' },
            { id: 'c2', fromNode: 'obj1', fromPort: 'out', toNode: 'dom1', toPort: 'objects' }
        ]
    };
}

for (const opt of PS.MPM_DISCRETE_OPTIONS.enable_crack_splitting_domain) {
    const out = JSON.parse(SER.serializeForSolver(makeState({ enable_crack_splitting: opt }), 'INIT_MPM_3D'));
    check(`DFGS '${opt}' -> boolean`, out.enable_crack_splitting === (opt === 'Enabled'));
}
for (const opt of PS.MPM_DISCRETE_OPTIONS.bardenhagen_initial_tie) {
    const out = JSON.parse(SER.serializeForSolver(makeState({ bardenhagen_initial_tie: opt }), 'INIT_MPM_3D'));
    check(`bardenhagen_initial_tie '${opt}' -> boolean`, out.bardenhagen_initial_tie === (opt === 'Enabled'));
}
for (const opt of PS.MPM_DISCRETE_OPTIONS.smooth_plastic_strain_domain) {
    const out = JSON.parse(SER.serializeForSolver(makeState({ smooth_plastic_strain: opt }), 'INIT_MPM_3D'));
    check(`smooth_plastic_strain '${opt}' -> boolean`, out.smooth_plastic_strain === (opt === 'Enabled'));
}
for (const opt of PS.MPM_DISCRETE_OPTIONS.enable_impact_welding) {
    const out = JSON.parse(SER.serializeForSolver(makeState({ enable_impact_welding: opt }), 'INIT_MPM_3D'));
    check(`enable_impact_welding '${opt}' -> boolean`, out.enable_impact_welding === (opt === 'Enabled'));
}
for (const opt of PS.MPM_DISCRETE_OPTIONS.enable_frictional_heating) {
    const out = JSON.parse(SER.serializeForSolver(makeState({ enable_frictional_heating: opt }), 'INIT_MPM_3D'));
    check(`enable_frictional_heating '${opt}' -> boolean`, out.enable_frictional_heating === (opt === 'Enabled'));
}
for (const opt of PS.MPM_DISCRETE_OPTIONS.enable_thermal_conduction) {
    const out = JSON.parse(SER.serializeForSolver(makeState({ enable_thermal_conduction: opt }), 'INIT_MPM_3D'));
    check(`enable_thermal_conduction '${opt}' -> boolean`, out.enable_thermal_conduction === (opt === 'Enabled'));
}
for (const opt of PS.MPM_DISCRETE_OPTIONS.enable_dem_contact) {
    const out = JSON.parse(SER.serializeForSolver(makeState({ enable_dem_contact: opt }), 'INIT_MPM_3D'));
    check(`enable_dem_contact '${opt}' -> boolean`, out.enable_dem_contact === (opt === 'Enabled'));
}

// 4b. Gamma-SPH 3D ALE Serialization Gate (meshless auto-bounds + drop-in MPMObject3D + SPHObject3D)
function makeSphState(domOverrides = {}, withMesh = false) {
    const nodes = [
        { id: 'sph1', type: 'SPHDomain3D', x: 0, y: 0, parameters: { ...S.NODE_DEFAULT_PARAMETERS.SPHDomain3D, device: 'cpu', particle_spacing: 0.005, ...domOverrides } },
        { id: 'sobj1', type: 'SPHObject3D', x: 0, y: 0, parameters: { ...S.NODE_DEFAULT_PARAMETERS.SPHObject3D, shape_type: 'Box', pos_x: 0.0, pos_y: 0.0, pos_z: 0.0, size_x: 0.04, size_y: 0.04, size_z: 0.04, ale_mode_override: 'Eulerian' } },
        { id: 'mobj1', type: 'MPMObject3D', x: 0, y: 0, parameters: { ...S.NODE_DEFAULT_PARAMETERS.MPMObject3D, shape_type: 'Sphere', pos_x: 0.1, pos_y: 0.0, pos_z: 0.0, radius: 0.02 } }
    ];
    const connections = [
        { id: 'sc1', fromNode: 'sobj1', fromPort: 'out', toNode: 'sph1', toPort: 'objects' },
        { id: 'sc2', fromNode: 'mobj1', fromPort: 'out', toNode: 'sph1', toPort: 'objects' }
    ];
    if (withMesh) {
        nodes.unshift({ id: 'smesh1', type: 'DomainMesh3D', x: 0, y: 0, parameters: { xmin: -0.2, xmax: 0.3, ymin: -0.2, ymax: 0.2, zmin: -0.2, zmax: 0.2, cell_size: 0.01 } });
        connections.unshift({ id: 'sc0', fromNode: 'smesh1', fromPort: 'out', toNode: 'sph1', toPort: 'mesh' });
    }
    return { nodes, connections };
}

for (const aleOpt of PS.SPH_DISCRETE_OPTIONS.ale_mode) {
    const out = JSON.parse(SER.serializeForSolver(makeSphState({ ale_mode: aleOpt }, false), 'INIT_SPH_3D'));
    check(`INIT_SPH_3D ale_mode '${aleOpt}' preserved`, out.ale_mode === aleOpt);
    check(`INIT_SPH_3D meshless collects SPHObject3D + MPMObject3D`, Array.isArray(out.sph_objects) && out.sph_objects.length === 2);
    check(`INIT_SPH_3D meshless auto-fits bounds`, typeof out.xmin === 'number' && out.xmax > out.xmin && out.cell_size > 0);
}
for (const precOpt of PS.SPH_DISCRETE_OPTIONS.precision) {
    const out = JSON.parse(SER.serializeForSolver(makeSphState({ precision: precOpt, device: 'gpu', enable_gas_splitting: true }, true), 'INIT_SPH_3D'));
    check(`INIT_SPH_3D precision '${precOpt}' precedence`, out.precision === precOpt && out.device === 'gpu');
    check(`INIT_SPH_3D enable_gas_splitting boolean`, out.enable_gas_splitting === true);
}

// 5. End-to-End FE -> C++ BlastSolver Effective-Config Echo Gate (if BlastSolver binary exists)
const solverBin = existsSync(join(repoRoot, 'build', 'BlastSolver'))
    ? join(repoRoot, 'build', 'BlastSolver')
    : join(repoRoot, 'backend', 'build', 'BlastSolver');
if (existsSync(solverBin)) {
    const cases = [
        {
            label: 'all-ON + TLMPM + RK2 + Bardenhagen',
            overrides: {
                enable_crack_splitting: 'Enabled', bardenhagen_initial_tie: 'Disabled',
                smooth_plastic_strain: 'Disabled', mpm_formulation: 'Total Lagrangian (TLMPM)',
                space_time_scheme: 'RK2', contact_method: 'Multi-Velocity (Bardenhagen)',
                enable_impact_welding: 'Enabled', enable_frictional_heating: 'Enabled',
                enable_thermal_conduction: 'Enabled', enable_dem_contact: 'Enabled',
                velocity_scheme: 'FLIP', flip_blend: 0.85, nonlocal_radius: 0.01
            },
            expect: ['dfgs_domain=ON', 'dfgs_any=ON', 'initial_tie=OFF', 'smooth_ps=OFF', 'formulation=TLMPM', 'time=RK2', 'contact=MultiVelocityBardenhagen', 'vel=FLIP', 'flip_blend=0.85', 'nonlocal_r=0.01', 'impact_weld=ON', 'fric_heat=ON', 'thermal_cond=ON', 'dem=ON']
        },
        {
            label: 'all-OFF + ULMPM + Leapfrog + Single-Velocity',
            overrides: {
                enable_crack_splitting: 'Disabled', bardenhagen_initial_tie: 'Enabled',
                smooth_plastic_strain: 'Enabled', mpm_formulation: 'Updated Lagrangian (ULMPM)',
                space_time_scheme: 'Leapfrog', contact_method: 'Single-Velocity',
                enable_impact_welding: 'Disabled', enable_frictional_heating: 'Disabled',
                enable_thermal_conduction: 'Disabled', enable_dem_contact: 'Disabled',
                velocity_scheme: 'APIC'
            },
            expect: ['dfgs_domain=OFF', 'dfgs_any=OFF', 'initial_tie=ON', 'smooth_ps=ON', 'formulation=ULMPM', 'time=Leapfrog', 'contact=SingleVelocity', 'vel=APIC', 'impact_weld=OFF', 'fric_heat=OFF', 'thermal_cond=OFF', 'dem=OFF']
        }
    ];
    for (const c of cases) {
        const payload = JSON.parse(SER.serializeForSolver(makeState(c.overrides), 'INIT_MPM_3D'));
        payload.command = 'INIT_MPM_3D';
        const input = JSON.stringify(payload) + '\n{"command":"EXIT"}\n';
        const res = spawnSync(solverBin, [], { input, encoding: 'utf8', timeout: 15000 });
        const echoLine = (res.stdout || '').split('\n').find(l => l.includes('[SOLVER_EFFECTIVE_CONFIG]')) || '';
        check(`C++ BlastSolver echo (${c.label})`, echoLine.length > 0, 'missing [SOLVER_EFFECTIVE_CONFIG]');
        for (const tok of c.expect) {
            check(`C++ echo (${c.label}) has ${tok}`, echoLine.includes(tok), `got: ${echoLine}`);
        }
    }
} else {
    console.log('NOTE: build/BlastSolver not found; skipped live C++ echo check.');
}

console.log(`audit:params -> ${checks - failures}/${checks} passed, ${failures} failed.`);
if (failures > 0) process.exit(1);
