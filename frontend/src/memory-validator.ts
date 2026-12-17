import { Node, SimulationState, isDomainMesh3DNode, isDomainMesh2DNode } from './types.js';
import { calculateCFDMemory, resolveFEMCounts, getMPMObjectVolume, resolveEffectiveMPMPpc, resolveMPMCounts } from './state-manager.js';

export interface MemoryEstimateResult {
    ramBytes: number;
    vramBytes: number;
    riskLevel: 'OK' | 'WARNING' | 'CRITICAL';
    summaryText: string;
    ramText: string;
    vramText: string;
}

export function formatBytes(bytes: number): string {
    if (bytes <= 0 || isNaN(bytes)) return '0 MB';
    const mb = bytes / (1024 * 1024);
    if (mb >= 1024) {
        return `${(mb / 1024).toFixed(2)} GB`;
    }
    return `${mb.toFixed(1)} MB`;
}

// Real hardware capacity (bytes), fed from the live resource_pulse telemetry.
// 0 = unknown -> conservative fixed fallbacks below.
let hwVramTotalBytes = 0;
let hwRamTotalBytes = 0;
export function setHardwareCapacity(vramTotal: number, ramTotal: number): void {
    if (vramTotal > 0) hwVramTotalBytes = vramTotal;
    if (ramTotal > 0) hwRamTotalBytes = ramTotal;
}

export function categorizeRisk(ramBytes: number, vramBytes: number): 'OK' | 'WARNING' | 'CRITICAL' {
    const GIGABYTE = 1024 * 1024 * 1024;
    const vramCrit = hwVramTotalBytes > 0 ? hwVramTotalBytes * 0.95 : 14 * GIGABYTE;
    const vramWarn = hwVramTotalBytes > 0 ? hwVramTotalBytes * 0.75 : 6 * GIGABYTE;
    const ramCrit = hwRamTotalBytes > 0 ? hwRamTotalBytes * 0.9 : 24 * GIGABYTE;
    const ramWarn = hwRamTotalBytes > 0 ? hwRamTotalBytes * 0.6 : 12 * GIGABYTE;
    if (ramBytes > ramCrit || vramBytes > vramCrit) {
        return 'CRITICAL';
    }
    if (ramBytes > ramWarn || vramBytes > vramWarn) {
        return 'WARNING';
    }
    return 'OK';
}

export function estimateNodeMemory(node: Node, state?: SimulationState): MemoryEstimateResult {
    if (!node || !node.parameters) {
        return { ramBytes: 0, vramBytes: 0, riskLevel: 'OK', summaryText: 'No data', ramText: '0 MB', vramText: '0 MB' };
    }

    let ramBytes = 0;
    let vramBytes = 0;
    const type = node.type;
    const params = node.parameters;
    const device = String(params.device || 'cpu').toLowerCase();
    const isCuda = device === 'cuda' || device === 'gpu' || device.includes('cuda');

    if (type === 'CFDSolver3D' || type === 'CFDSolver2D' || type === 'CFDSolver') {
        const cfdMem = calculateCFDMemory(node, state);
        if (cfdMem.isCpu) {
            ramBytes = cfdMem.totalBytes;
            vramBytes = 0;
        } else {
            vramBytes = cfdMem.totalBytes;
            ramBytes = cfdMem.totalBytes * 0.2; // host staging buffer
        }
    } else if (isDomainMesh3DNode(type) || isDomainMesh2DNode(type) || type === 'DomainMesh') {
        const hasCfdSolver = state ? state.nodes.some(n => ['CFDSolver3D', 'CFDSolver2D', 'CFDSolver', 'FSICoupler3D', 'FEMFSICoupler3D', 'FSICoupler2D'].includes(n.type)) : true;
        if (hasCfdSolver) {
            const cfdMem = calculateCFDMemory(node, state);
            if (cfdMem.isCpu) {
                ramBytes = cfdMem.totalBytes;
                vramBytes = 0;
            } else {
                vramBytes = cfdMem.totalBytes;
                ramBytes = cfdMem.totalBytes * 0.2; // host staging buffer
            }
        } else {
            // For pure MPM models, DomainMesh is the background grid whose memory is tracked by MPMDomain
            ramBytes = 0;
            vramBytes = 0;
        }
    } else if (type === 'MPMDomain3D') {
        // Single source of truth: identical to every display widget (resolveMPMCounts).
        const MiB = 1024 * 1024;
        const counts = resolveMPMCounts(node, state);
        const particles = counts.connectedParticles ?? 0;
        const gridMB = counts.estGridVramMB ?? 0;
        const dfgsMB = counts.estDfgsVramMB ?? 0;
        const soaMB = counts.totalVramMB ?? 0;
        if (isCuda) {
            vramBytes = (soaMB + gridMB + dfgsMB) * MiB + 64 * MiB; // + CUDA context/scratch
            // Host RAM: zero-copy seeding peak (~220 B/particle), released after GPU upload
            ramBytes = particles * 220 + 64 * MiB;
        } else {
            ramBytes = particles * 220 + (gridMB + dfgsMB) * MiB * (128 / 104);
            vramBytes = 0;
        }
    } else if (type === 'SPHDomain3D') {
        // 3D Gamma-SPH ALE: strictly O(N_particles) SoA + unified open-addressed 3-level spatial hash (0 bytes volumetric grid!)
        const MiB = 1024 * 1024;
        const counts = resolveMPMCounts(node, state);
        const baseParticles = Math.max(1000, counts.connectedParticles ?? 0);
        const enableSplit = params.enable_gas_splitting === true || params.enable_gas_splitting === 'true' || params.enable_gas_splitting === 'Enabled';
        const capMult = enableSplit ? Math.max(1.0, Number(params.split_capacity_factor ?? 1.5)) : 1.0;
        const capParticles = Math.ceil(baseParticles * capMult);
        const isFp64 = String(params.precision ?? 'FP32').toUpperCase().includes('64') || String(params.precision ?? '').toLowerCase() === 'double';
        const minHash = Math.max(1024, Math.floor(capParticles * 1.5));
        const hashPow2 = Math.max(1024, Math.pow(2, Math.ceil(Math.log2(minHash))));
        if (isCuda) {
            const gpuPerParticle = isFp64 ? 670 : 346; // Lean SoA + aliased 128-bit neighbor/MUSCL/radix bundles
            const gpuHashBytes = hashPow2 * 16;        // Unified open-addressed cell_head + cell_end + 64-bit cell_key
            vramBytes = capParticles * gpuPerParticle + gpuHashBytes + 24 * MiB;
            // Slim host staging SoA (~144 B/p FP32, ~276 B/p FP64; no CPU sort/hash/derivative scratch)
            ramBytes = capParticles * (isFp64 ? 276 : 144) + 24 * MiB;
        } else {
            const cpuPerParticle = isFp64 ? 660 : 340;
            const cpuHashBytes = hashPow2 * 3 * 4 + capParticles * 24;
            ramBytes = capParticles * cpuPerParticle + cpuHashBytes + 16 * MiB;
            vramBytes = 0;
        }
    } else if (type === 'MPMDomain2D') {
        const meshNode = state ? (
            state.nodes.find(n => isDomainMesh2DNode(n.type) && state.connections.some(c =>
                (c.fromNode === n.id && c.toNode === node.id) || (c.toNode === n.id && c.fromNode === node.id)
            )) || state.nodes.find(n => isDomainMesh2DNode(n.type))
        ) : undefined;
        const mp = meshNode?.parameters || params;
        const isSparse = meshNode?.type === 'SparseDomainMesh2D' || Boolean(params.mpm_sparse_grid) || Boolean(params.sparse_grid);
        const cellSize = Number(mp.cell_size ?? params.cell_size) || 0.005;
        const maxR = Number(mp.max_r ?? params.max_r) || 1.0;
        const maxZ = Number(mp.max_z ?? params.max_z) || 1.0;
        const nr = Math.max(1, Math.round(maxR / cellSize)) + 1;
        const nz = Math.max(1, Math.round(maxZ / cellSize)) + 1;
        const gridNodes = nr * nz;
        const ppc = resolveEffectiveMPMPpc(params.ppc, 4, false);
        let estParticles = 0;
        if (state) {
            const mpmObjects2D = state.nodes.filter(n => n.type === 'MPMObject2D');
            if (mpmObjects2D.length > 0) {
                const cellArea = cellSize * cellSize;
                const domainArea = Math.max(0.0001, maxR * maxZ);
                let totalEst = 0;
                for (const obj of mpmObjects2D) {
                    const op = obj.parameters || {};
                    const objPpc = resolveEffectiveMPMPpc(op.ppc, ppc, false);
                    const pPerDim = Math.max(1, Math.round(Math.sqrt(objPpc)));
                    const pArea = Math.pow(cellSize / pPerDim, 2);
                    const { volume: rawArea } = getMPMObjectVolume(obj, state);
                    const objArea = Math.min(rawArea, domainArea * 0.4);
                    totalEst += Math.max(1, Math.round(objArea / (pArea > 0 ? pArea : cellArea)));
                }
                estParticles = Math.max(100, totalEst);
            }
        }
        if (estParticles === 0) {
            estParticles = Math.min(gridNodes * ppc, 2000000);
        }

        let allocatedGridNodes = gridNodes;
        let tileDirBytes = 0;
        if (isSparse) {
            const ntx = Math.ceil(nr / 8);
            const nty = Math.ceil(nz / 8);
            const totalTiles = Math.max(1, ntx * nty);
            tileDirBytes = totalTiles * 4;
            const minTiles = Math.ceil((estParticles / (64 * Math.max(1, ppc))) * 4.0) + 32;
            const activeTiles = Math.min(totalTiles, Math.max(32, minTiles));
            allocatedGridNodes = activeTiles * 64;
        }
        ramBytes = tileDirBytes + (allocatedGridNodes * 96) + (estParticles * 192);
        vramBytes = 0;
    } else if (type === 'FEMDomain3D') {
        const counts = resolveFEMCounts(node, state);
        const numElements = counts.totalElements || counts.numElements;
        const numNodes = counts.totalNodes || counts.numNodes;

        if (numElements > 0 || numNodes > 0) {
            if (isCuda) {
                vramBytes = (numNodes * 128) + (numElements * 1024) + (64 * 1024 * 1024);
                ramBytes = (numNodes * 128) + (numElements * 512) + (64 * 1024 * 1024);
            } else {
                ramBytes = (numNodes * 128) + (numElements * 1024);
                vramBytes = 0;
            }
        }
    }

    const riskLevel = categorizeRisk(ramBytes, vramBytes);
    const ramText = formatBytes(ramBytes);
    const vramText = formatBytes(vramBytes);
    const summaryText = isCuda ? `Est. RAM: ${ramText} | Est. VRAM: ${vramText}` : `Est. RAM: ${ramText}`;

    return { ramBytes, vramBytes, riskLevel, summaryText, ramText, vramText };
}

export function estimateGraphMemory(state: SimulationState): MemoryEstimateResult {
    let totalRam = 0;
    let totalVram = 0;

    for (const node of state.nodes) {
        const est = estimateNodeMemory(node, state);
        totalRam += est.ramBytes;
        totalVram += est.vramBytes;
    }

    const riskLevel = categorizeRisk(totalRam, totalVram);
    const ramText = formatBytes(totalRam);
    const vramText = formatBytes(totalVram);
    const summaryText = totalVram > 0 ? `Est. RAM: ${ramText} | Est. VRAM: ${vramText}` : `Est. RAM: ${ramText}`;

    return { ramBytes: totalRam, vramBytes: totalVram, riskLevel, summaryText, ramText, vramText };
}

export function getMemoryDisplayHTML(node: Node, state?: SimulationState): string {
    const est = estimateNodeMemory(node, state);
    if (est.ramBytes === 0 && est.vramBytes === 0) return '';

    let badgeColor = '#10b981'; // Green (OK)
    let badgeText = 'OPTIMAL';
    if (est.riskLevel === 'WARNING') {
        badgeColor = '#f59e0b'; // Yellow (WARNING)
        badgeText = 'HEAVY';
    } else if (est.riskLevel === 'CRITICAL') {
        badgeColor = '#ef4444'; // Red (CRITICAL)
        badgeText = 'CRITICAL / DANGER';
    }

    return `
        <div style="margin-top: 8px; padding: 8px; background: rgba(0,0,0,0.25); border-radius: 6px; border: 1px solid ${badgeColor}; font-size: 12px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-weight: 600; color: #eee;">💾 Memory Footprint</span>
                <span style="background: ${badgeColor}; color: #000; font-weight: bold; font-size: 10px; padding: 2px 6px; border-radius: 4px;">${badgeText}</span>
            </div>
            <div style="color: #ccc;">${est.summaryText}</div>
            ${est.riskLevel === 'CRITICAL' ? '<div style="color: #f87171; font-weight: 600; margin-top: 4px;">⚠️ Exceeds safe allocation limits! May freeze system without pre-checks.</div>' : ''}
        </div>
    `;
}

