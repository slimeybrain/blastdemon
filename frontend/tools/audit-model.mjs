// Saved-model audit (read-only). Usage: node tools/audit-model.mjs <model.json> [...]
// Run `npx tsc --outDir .test-build --incremental false` first (npm test does this).
import { pathToFileURL, fileURLToPath } from 'node:url';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';

const build = join(dirname(fileURLToPath(import.meta.url)), '..', '.test-build');
const imp = (f) => import(pathToFileURL(join(build, f)).href);
const P = await imp('mpm-presets.js');
const T = await imp('transfer-scheme.js');
const A = await imp('material-preset-apply.js');
const S = await imp('state-manager.js');

const files = process.argv.slice(2);
if (!files.length) { console.error('usage: audit-model.mjs <model.json>...'); process.exit(2); }
const JCD = ['jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5'];
let problems = 0;

for (const f of files) {
    const raw = JSON.parse(readFileSync(f, 'utf8'));
    const model = raw.nodes ? raw : (raw.model || raw);
    const nodes = model.nodes || [];
    const byId = new Map(nodes.map((n) => [n.id, n]));
    console.log(`\n=== ${f}  (schema_version=${model.schema_version ?? 'none'})`);
    const domains = nodes.filter((n) => /MPMDomain/.test(n.type));
    const domScheme = domains[0]?.parameters?.transfer_scheme;
    console.log(`domain scheme: ${domScheme ?? '(none)'}`);

    for (const n of nodes.filter((x) => x.type === 'Material')) {
        const p = n.parameters || {};
        const name = p.name || n.name || n.id;
        const base = P.MPM_MATERIAL_PRESETS[p.base_preset] ? p.base_preset : (P.MPM_MATERIAL_PRESETS[p.preset] ? p.preset : null);
        const msgs = [];
        if (p.transfer_scheme === 'BSpline') msgs.push(`legacy material transfer_scheme=BSpline (migrates to Default on load; would force BSpline if not migrated)`);
        if (p.material_model === 'Johnson-Cook' && !JCD.every((k) => typeof p[k] === 'number')) msgs.push('JC material lacks jc_d1..d5');
        if (base) {
            const ref = P.MPM_MATERIAL_PRESETS[base];
            if (p.material_model === 'Johnson-Cook' && !JCD.some((k) => k in ref) && JCD.some((k) => p[k] !== A.JC_DAMAGE_NEUTRAL[k] && k !== 'jc_d1' ? p[k] !== 0 : p[k] !== 1)) {
                msgs.push(`base preset '${base}' defines no jc_d* but node has non-neutral jc_d (${JCD.map((k) => p[k]).join(', ')}) - inherited/stale`);
            }
            const stale = [];
            for (const k of A.getPresetPhysicsKeys()) {
                if (k in ref && JSON.stringify(ref[k]) !== JSON.stringify(p[k])) stale.push(`${k}: node=${p[k]} preset=${ref[k]}`);
            }
            if (p.preset !== 'Custom' && stale.length) msgs.push(`claims preset '${p.preset}' but differs: ${stale.join('; ')}`);
            if (p.preset === 'Custom' && stale.length) msgs.push(`Custom (base '${base}') modified keys: ${stale.map((s) => s.split(':')[0]).join(', ')}`);
        } else if (p.preset !== 'Custom') {
            msgs.push(`preset '${p.preset}' is unknown`);
        } else {
            // Look for a preset it nearly matches (explains a detached copy)
            let best = null;
            for (const [pn, ref] of Object.entries(P.MPM_MATERIAL_PRESETS)) {
                if (ref.material_model !== p.material_model) continue;
                const ks = Object.keys(ref).filter((k) => !A.PRESET_NON_PHYSICS_KEYS.has(k) && typeof ref[k] === 'number');
                const same = ks.filter((k) => ref[k] === p[k]).length;
                if (ks.length >= 4 && same / ks.length >= 0.6 && (!best || same / ks.length > best[1])) best = [pn, same / ks.length];
            }
            if (best) msgs.push(`detached Custom, ${(best[1] * 100).toFixed(0)}% of values match preset '${best[0]}'`);
        }
        console.log(`- Material '${name}' [${p.material_model}] preset=${p.preset} base=${p.base_preset ?? '-'} scheme=${p.transfer_scheme ?? '-'}`);
        for (const m of msgs) { console.log(`    ! ${m}`); problems++; }
    }

    // effective scheme per object (as the post-migration frontend will resolve it)
    const conns = model.connections || [];
    for (const o of nodes.filter((x) => /MPMObject|ParticleObject|Object/.test(x.type) && x.type !== 'Material')) {
        const matConn = conns.find((c) => (c.to === o.id || c.toNode === o.id) && byId.get(c.from || c.fromNode)?.type === 'Material');
        const mat = matConn ? byId.get(matConn.from || matConn.fromNode) : null;
        const ms = mat?.parameters?.transfer_scheme;
        try {
            const r = T.resolveTransferScheme(o.parameters?.transfer_scheme, ms === 'BSpline' ? 'Default' : ms, domScheme,
                { object: o.parameters?.name || o.id, material: mat?.parameters?.name, domain: 'domain' });
            console.log(`- Object '${o.parameters?.name || o.id}': effective ${T.describeResolvedTransferScheme(r)}`);
        } catch (e) { console.log(`    ! ${e.message}`); problems++; }
    }
}
console.log(`\n${problems} finding(s).`);
process.exit(problems ? 1 : 0);
