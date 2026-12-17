import { SimulationState, Node, Connection, isDomainMesh3DNode, isDomainMesh2DNode } from './types.js';
import { estimateNodeMemory } from './memory-validator.js';
import {
    isIdealGasAirMaterial,
    isIdealGasChargeMaterial as isIdealGasChargeModel,
    isJWLGasMaterial,
    isAnyExplosiveMaterial,
    isWaterMaterialModel,
    isHyperelasticModel,
    isGeomaterialModel,
} from './mpm-presets.js';
import { getParamKeysForNode } from './parameter-definitions.js';

export interface NodeStatus {
    state: 'error' | 'warning' | 'valid';
    messages: string[];
}

export interface ValidationResult {
    nodeStatus: Record<string, NodeStatus>;
    flawedConnections: Map<string, string>; // Connection Key (fromNode:fromPort->toNode:toPort) -> Error Message
    globalWarnings: string[];
}

export function isAirMaterial(node: Node | undefined): boolean {
    if (!node || node.type !== 'Material') return false;
    const model = node.parameters?.material_model;
    const type = node.parameters?.material_type;
    return isIdealGasAirMaterial(model) || type === 'Air';
}

export function isJWLMaterial(node: Node | undefined): boolean {
    if (!node || node.type !== 'Material') return false;
    const model = node.parameters?.material_model;
    const type = node.parameters?.material_type;
    return isJWLGasMaterial(model) || type === 'JWL Charge';
}

export function isIdealGasChargeMaterial(node: Node | undefined): boolean {
    if (!node || node.type !== 'Material') return false;
    const model = node.parameters?.material_model;
    const type = node.parameters?.material_type;
    return isIdealGasChargeModel(model) || type === 'Ideal Gas Charge';
}

export function isExplosiveMaterialNode(node: Node | undefined): boolean {
    if (!node || node.type !== 'Material') return false;
    const model = node.parameters?.material_model;
    const type = node.parameters?.material_type;
    return isAnyExplosiveMaterial(model) || type === 'JWL Charge' || type === 'Ideal Gas Charge';
}

export function isParameterRelevant(node: Node, key: string): boolean {
    if (!node || !node.parameters) return true;

    // Parameters that are system paths/hashes/collections/internal properties which can be empty or managed separately
    if (['output_dir', 'vtk_dir', 'gauges', 'slices', 'stl_file', 'geometry_hash', 'primitives', 'k_file', 'domain_mesh', 'ambient_air_material', 'explosive_charge', 'target_domain', 'ambient_air_target', 'source_model_id', 'target_solver', 'remap', 'material', 'external_file_path', 'connected_detonators'].includes(key)) {
        return false;
    }

    if (node.type === 'VirtualGauges') {
        if (key === 'external_file_path' && node.parameters?.source_mode !== 'external_file') return false;
    } else if (node.type === 'FEMDomain3D') {
        const scheme = node.parameters['integration_scheme'] || 'OnePointFB';
        if ((scheme === 'FullGauss8' || scheme === 'SelectiveReduced') && ['hourglass_model', 'hourglass_coeff'].includes(key)) return false;
    } else if (node.type === 'FEMObject3D') {
        if (key === 'shape_type') return false;
        const meshSource = node.parameters['mesh_source'] || 'Box Generator';
        if (meshSource === 'Cylinder Generator') {
            if (['size_x', 'size_y', 'size_z', 'length', 'ny', 'k_file', 'stl_file', 'scale_x', 'scale_y', 'scale_z'].includes(key)) return false;
        } else if (meshSource === 'Box Generator') {
            if (['radius', 'inner_radius', 'height', 'length', 'k_file', 'stl_file', 'scale_x', 'scale_y', 'scale_z'].includes(key)) return false;
        } else if (meshSource === 'LS-DYNA Keyword File') {
            if (['size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height', 'length', 'nx', 'ny', 'nz', 'stl_file', 'scale_x', 'scale_y', 'scale_z'].includes(key)) return false;
        }
    } else if (node.type === 'MPMObject3D' || node.type === 'SPHObject3D') {
        const shape = node.parameters['shape_type'] || 'Box';
        if (shape === 'Box') {
            if (['radius', 'inner_radius', 'height', 'stl_file', 'scale_x', 'scale_y', 'scale_z', 'geometry_hash', 'voxelization_method'].includes(key)) return false;
        } else if (shape === 'Sphere') {
            if (['size_x', 'size_y', 'size_z', 'inner_radius', 'height', 'stl_file', 'scale_x', 'scale_y', 'scale_z', 'geometry_hash', 'voxelization_method'].includes(key)) return false;
        } else if (shape === 'Cylinder') {
            if (['size_x', 'size_y', 'size_z', 'stl_file', 'scale_x', 'scale_y', 'scale_z', 'geometry_hash', 'voxelization_method'].includes(key)) return false;
        } else if (shape === 'STL') {
            if (['size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height'].includes(key)) return false;
        }
    } else if (node.type === 'MPMObject2D') {
        const shape = node.parameters['shape_type'] || 'Rectangle';
        if (shape === 'Rectangle') {
            if (key === 'radius') return false;
        } else if (shape === 'Circle') {
            if (['size_x', 'size_y'].includes(key)) return false;
        }
    } else if (node.type === 'Charge2D') {
        const shape = node.parameters['charge_shape'] || 'Sphere';
        if (shape === 'Sphere' && (key === 'charge_height' || key === 'charge_aspect_ratio')) return false;
    } else if (node.type === 'Charge3D') {
        const shape = node.parameters['charge_shape'] || 'Sphere';
        if (shape === 'Sphere') {
            if (['charge_height', 'charge_aspect_ratio', 'charge_lx', 'charge_ly', 'charge_lz', 'charge_rot_x', 'charge_rot_y', 'charge_rot_z'].includes(key)) return false;
        } else if (shape === 'Cylinder') {
            if (['charge_lx', 'charge_ly', 'charge_lz'].includes(key)) return false;
        } else if (shape === 'Block') {
            if (['charge_radius', 'charge_height', 'charge_aspect_ratio'].includes(key)) return false;
        }
    } else if (node.type === 'Material') {
        if (key === 'ambient_air_target') return false;
        const activeKeys = getParamKeysForNode('Material', node.parameters);
        const metaKeys = ['preset', 'name', 'visible', 'hidden', 'charge_target', 'seabed_target', 'provenance', 'reference', 'test_method'];
        if (!activeKeys.includes(key) && !metaKeys.includes(key)) {
            return false;
        }
    } else if (node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain') {
        if (['stl_file', 'geometry_hash', 'mesh_type', 'amr_max_levels', 'amr_threshold', 'amr_coarsen_ratio', 'amr_tile_size', 'ambient_air_material', 'explosive_charge', 'remap'].includes(key)) return false;
    }

    return true;
}

export function validateSimulationState(state: SimulationState): ValidationResult {
    const nodeStatus: Record<string, NodeStatus> = {};
    const flawedConnections = new Map<string, string>();
    const globalWarnings: string[] = [];

    // Initialize node status
    state.nodes.forEach(node => {
        nodeStatus[node.id] = { state: 'valid', messages: [] };
    });

    const msgSeverityMap = new Map<string, 'error' | 'warning'>();

    const addMessage = (nodeId: string, stateType: 'error' | 'warning', msg: string) => {
        const current = nodeStatus[nodeId];
        if (!current) return;
        if (stateType === 'error') {
            current.state = 'error';
        } else if (stateType === 'warning' && current.state !== 'error') {
            current.state = 'warning';
        }
        current.messages.push(msg);
        msgSeverityMap.set(`${nodeId}:::${msg}`, stateType);
    };

    // --- 1. CFD Solver 1D Validation ---
    const solvers1D = state.nodes.filter(n => n.type === 'CFDSolver');
    solvers1D.forEach(solver1D => {
        // CFL & End Time validation
        const cfl = Number(solver1D.parameters?.cfl ?? 0.4);
        if (isNaN(cfl) || cfl <= 0 || cfl > 1.0) {
            addMessage(solver1D.id, 'error', "CFL parameter must be in the range (0.0, 1.0].");
        }
        const endtime = Number(solver1D.parameters?.endtime ?? 0.001);
        if (isNaN(endtime) || endtime <= 0) {
            addMessage(solver1D.id, 'error', "Simulation End Time (endtime) must be greater than 0 s.");
        }

        const painterConn = state.connections.find(c => c.toNode === solver1D.id && c.toPort === 'in');
        if (painterConn) {
            const painterNode = state.nodes.find(n => n.id === painterConn.fromNode);
            if (!painterNode || painterNode.type !== 'ThePainter') {
                const connKey = `${painterConn.fromNode}:${painterConn.fromPort}->${painterConn.toNode}:${painterConn.toPort}`;
                flawedConnections.set(connKey, "CFD Solver 'Initial State' port must be connected to the Initializer (ThePainter).");
                addMessage(solver1D.id, 'error', "CFD Solver 'Initial State' port must be connected to the Initializer (ThePainter).");
            }
        } else {
            // Direct 1D CFD Solver connections (following 2D/3D architecture)
            const meshConn = state.connections.find(c => c.toNode === solver1D.id && c.toPort === 'mesh');
            if (!meshConn) {
                addMessage(solver1D.id, 'error', "1D CFD Solver has no Grid Mesh wired. Connect a DomainMesh to port 'mesh'.");
            } else {
                const mNode = state.nodes.find(n => n.id === meshConn.fromNode);
                if (!mNode || mNode.type !== 'DomainMesh') {
                    addMessage(solver1D.id, 'error', "Only a DomainMesh node can be connected to the 1D CFD Solver 'mesh' port.");
                }
            }

            const airConn = state.connections.find(c => c.toNode === solver1D.id && c.toPort === 'air');
            if (!airConn) {
                addMessage(solver1D.id, 'error', "1D CFD Solver has no Ambient Air Material wired. Connect an Air Material to port 'air'.");
            } else {
                const aNode = state.nodes.find(n => n.id === airConn.fromNode);
                if (!aNode || !isAirMaterial(aNode)) {
                    addMessage(solver1D.id, 'error', "Only an Air (Ideal Gas) Material can be connected to the 'air' port.");
                }
            }

            const chargeConn = state.connections.find(c => c.toNode === solver1D.id && (c.toPort === 'charge' || c.toPort === 'explosive'));
            if (!chargeConn) {
                addMessage(solver1D.id, 'warning', "No Explosive Charge connected to 1D CFD Solver. Simulation will run with ambient air only.");
            } else {
                const cNode = state.nodes.find(n => n.id === chargeConn.fromNode);
                if (!cNode || cNode.type !== 'Charge1D') {
                    addMessage(solver1D.id, 'error', "Only a Charge1D node can be connected to the 1D CFD Solver 'charge' port.");
                } else {
                    const matConn = state.connections.find(c => (c.toNode === cNode.id && c.toPort === 'material') || (c.fromNode === cNode.id && c.fromPort === 'material'));
                    const matNodeId = matConn ? (matConn.toNode === cNode.id ? matConn.fromNode : matConn.toNode) : cNode.parameters?.material;
                    const matNode = matNodeId ? state.nodes.find(n => n.id === matNodeId) : undefined;
                    if (!matNode) {
                        addMessage(cNode.id, 'error', "Charge1D has no explosive Material assigned. Connect a JWL or Ideal Gas Material.");
                    } else {
                        const initMode1D = solver1D.parameters?.init_mode || 'Multi-Material JWL';
                        if (initMode1D === 'Ideal Gas' && isJWLMaterial(matNode)) {
                            addMessage(solver1D.id, 'warning', "1D Solver Init Mode is 'Ideal Gas', while Charge1D uses a JWL Material. Switch Init Mode to 'Multi-Material JWL' or assign an Ideal Gas charge material.");
                        } else if (initMode1D === 'Multi-Material JWL' && !isJWLMaterial(matNode) && isIdealGasChargeMaterial(matNode)) {
                            addMessage(solver1D.id, 'warning', "1D Solver Init Mode is 'Multi-Material JWL', while Charge1D uses an Ideal Gas Material. Serialization will run Ideal Gas EOS.");
                        }
                    }
                }
            }
        }
    });

    // --- 2. ThePainter Validation (1D Mesh / Materials Initializer) ---
    const painterNodes = state.nodes.filter(n => n.type === 'ThePainter');
    painterNodes.forEach(painterNode => {
        // Find the solver connected to this specific Initializer (if any)
        const solverConn = state.connections.find(c => c.fromNode === painterNode.id && c.toPort === 'in');
        const solverNode = solverConn 
            ? state.nodes.find(n => n.id === solverConn.toNode && n.type === 'CFDSolver')
            : undefined;
            
        // Fallback to the first CFDSolver in the list if no connection is set yet
        const activeSolver = solverNode || state.nodes.find(n => n.type === 'CFDSolver');
        const initMode = activeSolver?.parameters['init_mode'] || 'Multi-Material JWL';

        // Mesh connection check
        const meshConn = state.connections.find(c => c.toNode === painterNode.id && c.toPort === 'mesh');
        if (!meshConn) {
            addMessage(painterNode.id, 'error', "No Mesh node connected to Initializer. A DomainMesh node is required.");
        } else {
            const fromNode = state.nodes.find(n => n.id === meshConn.fromNode);
            if (!fromNode || fromNode.type !== 'DomainMesh') {
                const connKey = `${meshConn.fromNode}:${meshConn.fromPort}->${meshConn.toNode}:${meshConn.toPort}`;
                flawedConnections.set(connKey, "Only DomainMesh node can be connected to the Mesh input.");
                addMessage(painterNode.id, 'error', "Only DomainMesh node can be connected to the Mesh input.");
            }
        }

        // Air connection check
        const airConn = state.connections.find(c => c.toNode === painterNode.id && c.toPort === 'air');
        if (!airConn) {
            addMessage(painterNode.id, 'error', "No Air node connected to Initializer. A Material node (configured as Air / Ideal Gas) is required.");
        } else {
            const fromNode = state.nodes.find(n => n.id === airConn.fromNode);
            if (!fromNode || !isAirMaterial(fromNode)) {
                const connKey = `${airConn.fromNode}:${airConn.fromPort}->${airConn.toNode}:${airConn.toPort}`;
                flawedConnections.set(connKey, "Only a Material node configured as Air (Ideal Gas) can be connected to the Air input.");
                addMessage(painterNode.id, 'error', "Only a Material node configured as Air (Ideal Gas) can be connected to the Air input.");
            }
        }

        // Explosive connection check
        const expConn = state.connections.find(c => c.toNode === painterNode.id && c.toPort === 'explosive');
        if (!expConn) {
            addMessage(painterNode.id, 'warning', "No Explosive node connected to Initializer. Simulation will run with NO explosive charge.");
        } else {
            const expNode = state.nodes.find(n => n.id === expConn.fromNode);
            if (expNode) {
                if (expNode.type !== 'Charge1D') {
                    const connKey = `${expConn.fromNode}:${expConn.fromPort}->${expConn.toNode}:${expConn.toPort}`;
                    flawedConnections.set(connKey, "Only Charge1D node can be connected to the Explosive input of Initializer.");
                    addMessage(painterNode.id, 'error', "Only Charge1D node can be connected to the Explosive input of Initializer.");
                } else {
                    // Check if Charge1D has a Material node connected
                    const matConn = state.connections.find(c => c.toNode === expNode.id && c.toPort === 'material');
                    if (!matConn) {
                        addMessage(expNode.id, 'error', "No Material connected to Charge 1D.");
                    } else {
                        const matNode = state.nodes.find(n => n.id === matConn.fromNode);
                        if (!matNode || matNode.type !== 'Material') {
                            const connKey = `${matConn.fromNode}:${matConn.fromPort}->${matConn.toNode}:${matConn.toPort}`;
                            flawedConnections.set(connKey, "Only Material node can be connected to the Material input of Charge 1D.");
                            addMessage(expNode.id, 'error', "Only Material node can be connected to the Material input of Charge 1D.");
                        } else {
                            if (initMode === 'Ideal Gas' && isJWLMaterial(matNode)) {
                                addMessage(expNode.id, 'warning', "Solver physics is set to 'Ideal Gas' (1-material air), but explosive input is a 'JWL Detonation Gas'. Connect an 'Ideal Gas' material instead.");
                            } else if (initMode === 'Multi-Material JWL' && isIdealGasChargeMaterial(matNode)) {
                                addMessage(expNode.id, 'warning', "Solver physics is set to 'Multi-Material JWL', but explosive input is an 'Ideal Gas'. Connect a 'JWL Detonation Gas' material instead.");
                            }
                        }
                    }
                }
            }
        }
    });

    // --- 3. CFD Solver 2D Validation ---
    const solvers2D = state.nodes.filter(n => n.type === 'CFDSolver2D');
    solvers2D.forEach(solver2D => {
        // CFL validation
        const cfl = Number(solver2D.parameters?.cfl ?? 0.35);
        if (isNaN(cfl) || cfl <= 0 || cfl >= 1.0) {
            addMessage(solver2D.id, 'error', "CFL parameter must be between 0.0 and 1.0 (exclusive).");
        }

        const initMode2D = solver2D.parameters?.init_mode || 'From1D';

        // Mesh connection check (Always required)
        const meshConn2D = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'mesh');
        let meshNode2D: Node | undefined;
        if (!meshConn2D) {
            addMessage(solver2D.id, 'error', "No Mesh node connected to CFD Solver 2D. A DomainMesh2D node is required.");
        } else {
            meshNode2D = state.nodes.find(n => n.id === meshConn2D.fromNode);
            if (!meshNode2D || !isDomainMesh2DNode(meshNode2D.type)) {
                const connKey = `${meshConn2D.fromNode}:${meshConn2D.fromPort}->${meshConn2D.toNode}:${meshConn2D.toPort}`;
                flawedConnections.set(connKey, "Only DomainMesh2D or SparseDomainMesh2D node can be connected to the Mesh input of CFD Solver 2D.");
                addMessage(solver2D.id, 'error', "Only DomainMesh2D or SparseDomainMesh2D node can be connected to the Mesh input of CFD Solver 2D.");
            }
        }

        // Hardware connection check (Optional, but if connected must be HardwareConfig)
        const hwConn2D = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'hardware');
        if (hwConn2D) {
            const hwNode = state.nodes.find(n => n.id === hwConn2D.fromNode);
            if (!hwNode || hwNode.type !== 'HardwareConfig') {
                const connKey = `${hwConn2D.fromNode}:${hwConn2D.fromPort}->${hwConn2D.toNode}:${hwConn2D.toPort}`;
                flawedConnections.set(connKey, "Only HardwareConfig node can be connected to the Hardware input of CFD Solver 2D.");
                addMessage(solver2D.id, 'error', "Only HardwareConfig node can be connected to the Hardware input of CFD Solver 2D.");
            }
        }

        if (initMode2D === 'From1D') {
            // Remap check
            const remapConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'remap');
            if (!remapConn) {
                addMessage(solver2D.id, 'error', "CFD Solver 2D requires a Remap node connected to the 'remap' input when Init Mode is 'From1D'.");
            } else {
                const remapNode = state.nodes.find(n => n.id === remapConn.fromNode);
                if (!remapNode || (remapNode.type !== 'RemapNode' && remapNode.type !== 'Remap1DTo2DNode')) {
                    const connKey = `${remapConn.fromNode}:${remapConn.fromPort}->${remapConn.toNode}:${remapConn.toPort}`;
                    flawedConnections.set(connKey, "Only RemapNode or Remap1DTo2DNode can be connected to the Remap input of CFD Solver 2D.");
                    addMessage(solver2D.id, 'error', "Only RemapNode or Remap1DTo2DNode can be connected to the Remap input of CFD Solver 2D.");
                }
            }

            // Ignored inputs warning (ambient 'air' is respected outside R_remap)
            const ignoredPorts = ['charge', 'explosive', 'ideal_gas'];
            ignoredPorts.forEach(port => {
                const conn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === port);
                if (conn) {
                    addMessage(solver2D.id, 'warning', `Input connected to '${port}' port is ignored when Init Mode is 'From1D'.`);
                    const connectedNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (connectedNode) {
                        addMessage(connectedNode.id, 'warning', `This node is ignored because the connected CFD Solver 2D Init Mode is 'From1D'.`);
                    }
                }
            });

            // Detonator check (optional in From1D remap mode, but if connected must be a DetonatorLocation node)
            const detConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'detonator');
            if (detConn) {
                const detNode = state.nodes.find(n => n.id === detConn.fromNode);
                if (!detNode || detNode.type !== 'DetonatorLocation') {
                    const connKey = `${detConn.fromNode}:${detConn.fromPort}->${detConn.toNode}:${detConn.toPort}`;
                    flawedConnections.set(connKey, "Only DetonatorLocation node can be connected to the Detonator input of CFD Solver 2D.");
                    addMessage(solver2D.id, 'error', "Only DetonatorLocation node can be connected to the Detonator input of CFD Solver 2D.");
                }
            }

        } else if (initMode2D === 'Multi-Material JWL') {
            // Air check
            const airConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'air');
            if (!airConn) {
                addMessage(solver2D.id, 'error', "No Air node connected to CFD Solver 2D. A Material node configured as Air is required.");
            } else {
                const airNode = state.nodes.find(n => n.id === airConn.fromNode);
                if (!airNode || !isAirMaterial(airNode)) {
                    const connKey = `${airConn.fromNode}:${airConn.fromPort}->${airConn.toNode}:${airConn.toPort}`;
                    flawedConnections.set(connKey, "Only a Material node configured as Air can be connected to the Air input of CFD Solver 2D.");
                    addMessage(solver2D.id, 'error', "Only a Material node configured as Air can be connected to the Air input of CFD Solver 2D.");
                }
            }

            // Explosive check
            let expConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'charge');
            if (!expConn) {
                expConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'explosive');
            }
            if (!expConn) {
                addMessage(solver2D.id, 'error', "No Explosive node connected to CFD Solver 2D. A Charge node (Charge2D or Charge1D) is required.");
            } else {
                const expNode = state.nodes.find(n => n.id === expConn.fromNode);
                if (!expNode || (expNode.type !== 'Charge2D' && expNode.type !== 'Charge1D')) {
                    const connKey = `${expConn.fromNode}:${expConn.fromPort}->${expConn.toNode}:${expConn.toPort}`;
                    flawedConnections.set(connKey, "Only Charge2D or Charge1D node can be connected to the Explosive input of CFD Solver 2D.");
                    addMessage(solver2D.id, 'error', "Only Charge2D or Charge1D node can be connected to the Explosive input of CFD Solver 2D.");
                } else {
                    // Check if Charge has a Material node connected
                    const matConn = state.connections.find(c => c.toNode === expNode.id && c.toPort === 'material');
                    if (!matConn) {
                        addMessage(expNode.id, 'error', "No Material connected to Charge.");
                    } else {
                        const matNode = state.nodes.find(n => n.id === matConn.fromNode);
                        if (!matNode || matNode.type !== 'Material') {
                            const connKey = `${matConn.fromNode}:${matConn.fromPort}->${matConn.toNode}:${matConn.toPort}`;
                            flawedConnections.set(connKey, "Only Material node can be connected to the Material input of Charge.");
                            addMessage(expNode.id, 'error', "Only Material node can be connected to the Material input of Charge.");
                        } else {
                            if (!isJWLMaterial(matNode)) {
                                addMessage(expNode.id, 'error', "CFD Solver 2D in JWL mode requires a 'JWL Detonation Gas' material connected to the Charge node.");
                            }
                        }
                    }
                }
            }

            // Detonator check
            const detConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'detonator');
            if (!detConn) {
                addMessage(solver2D.id, 'error', "No Detonator node connected to CFD Solver 2D. A DetonatorLocation node is required for Multi-Material JWL mode.");
            } else {
                const detNode = state.nodes.find(n => n.id === detConn.fromNode);
                if (!detNode || detNode.type !== 'DetonatorLocation') {
                    const connKey = `${detConn.fromNode}:${detConn.fromPort}->${detConn.toNode}:${detConn.toPort}`;
                    flawedConnections.set(connKey, "Only DetonatorLocation node can be connected to the Detonator input of CFD Solver 2D.");
                    addMessage(solver2D.id, 'error', "Only DetonatorLocation node can be connected to the Detonator input of CFD Solver 2D.");
                }
            }

            // Ignored inputs warning
            const ignoredPorts = ['remap', 'ideal_gas'];
            ignoredPorts.forEach(port => {
                const conn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === port);
                if (conn) {
                    addMessage(solver2D.id, 'warning', `Input connected to '${port}' port is ignored when Init Mode is 'Multi-Material JWL'.`);
                    const connectedNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (connectedNode) {
                        addMessage(connectedNode.id, 'warning', `This node is ignored because the connected CFD Solver 2D Init Mode is 'Multi-Material JWL'.`);
                    }
                }
            });

        } else if (initMode2D === 'Ideal Gas') {
            // Air check
            const airConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'air');
            if (!airConn) {
                addMessage(solver2D.id, 'error', "No Air node connected to CFD Solver 2D. A Material node configured as Air is required.");
            } else {
                const airNode = state.nodes.find(n => n.id === airConn.fromNode);
                if (!airNode || !isAirMaterial(airNode)) {
                    const connKey = `${airConn.fromNode}:${airConn.fromPort}->${airConn.toNode}:${airConn.toPort}`;
                    flawedConnections.set(connKey, "Only a Material node configured as Air can be connected to the Air input of CFD Solver 2D.");
                    addMessage(solver2D.id, 'error', "Only a Material node configured as Air can be connected to the Air input of CFD Solver 2D.");
                }
            }

            // Ideal Gas check
            let igConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'charge');
            if (!igConn) {
                igConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'explosive');
            }
            if (!igConn) {
                addMessage(solver2D.id, 'error', "No Charge node connected to CFD Solver 2D. A Charge node (Charge2D or Charge1D) is required.");
            } else {
                const igNode = state.nodes.find(n => n.id === igConn.fromNode);
                if (!igNode || (igNode.type !== 'Charge2D' && igNode.type !== 'Charge1D')) {
                    const connKey = `${igConn.fromNode}:${igConn.fromPort}->${igConn.toNode}:${igConn.toPort}`;
                    flawedConnections.set(connKey, "Only Charge2D or Charge1D node can be connected to the Charge input of CFD Solver 2D.");
                    addMessage(solver2D.id, 'error', "Only Charge2D or Charge1D node can be connected to the Charge input of CFD Solver 2D.");
                } else {
                    // Check if Charge has a Material node connected
                    const matConn = state.connections.find(c => c.toNode === igNode.id && c.toPort === 'material');
                    if (!matConn) {
                        addMessage(igNode.id, 'error', "No Material connected to Charge.");
                    } else {
                        const matNode = state.nodes.find(n => n.id === matConn.fromNode);
                        if (!matNode || matNode.type !== 'Material') {
                            const connKey = `${matConn.fromNode}:${matConn.fromPort}->${matConn.toNode}:${matConn.toPort}`;
                            flawedConnections.set(connKey, "Only Material node can be connected to the Material input of Charge.");
                            addMessage(igNode.id, 'error', "Only Material node can be connected to the Material input of Charge.");
                        } else {
                            if (!isIdealGasChargeMaterial(matNode)) {
                                addMessage(igNode.id, 'error', "CFD Solver 2D in Ideal Gas mode requires an 'Ideal Gas Charge' material connected to the Charge node.");
                            }
                        }
                    }
                }
            }

            // Detonator check
            const detConn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === 'detonator');
            if (!detConn) {
                addMessage(solver2D.id, 'error', "No Detonator node connected to CFD Solver 2D. A DetonatorLocation node is required for Ideal Gas mode.");
            } else {
                const detNode = state.nodes.find(n => n.id === detConn.fromNode);
                if (!detNode || detNode.type !== 'DetonatorLocation') {
                    const connKey = `${detConn.fromNode}:${detConn.fromPort}->${detConn.toNode}:${detConn.toPort}`;
                    flawedConnections.set(connKey, "Only DetonatorLocation node can be connected to the Detonator input of CFD Solver 2D.");
                    addMessage(solver2D.id, 'error', "Only DetonatorLocation node can be connected to the Detonator input of CFD Solver 2D.");
                }
            }

            // Ignored inputs warning
            const ignoredPorts = ['remap'];
            ignoredPorts.forEach(port => {
                const conn = state.connections.find(c => c.toNode === solver2D.id && c.toPort === port);
                if (conn) {
                    addMessage(solver2D.id, 'warning', `Input connected to '${port}' port is ignored when Init Mode is 'Ideal Gas'.`);
                    const connectedNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (connectedNode) {
                        addMessage(connectedNode.id, 'warning', `This node is ignored because the connected CFD Solver 2D Init Mode is 'Ideal Gas'.`);
                    }
                }
            });
        }
    });

    // --- 4. CFD Solver 3D Validation ---
    const solvers3D = state.nodes.filter(n => n.type === 'CFDSolver3D');
    solvers3D.forEach(solver3D => {
        // CFL validation
        const cfl = Number(solver3D.parameters?.cfl ?? 0.4);
        if (isNaN(cfl) || cfl <= 0 || cfl >= 1.0) {
            addMessage(solver3D.id, 'error', "CFL parameter must be between 0.0 and 1.0 (exclusive).");
        }

        // Mesh 3D connection check
        const meshConn3D = state.connections.find(c => 
            (c.toNode === solver3D.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
            (c.fromNode === solver3D.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
        );
        if (!meshConn3D) {
            addMessage(solver3D.id, 'error', "Incomplete Model: No background grid connected to CFD Solver 3D. A DomainMesh3D node must be defined and connected to the 'mesh' input port.");
        } else {
            const otherId = meshConn3D.toNode === solver3D.id ? meshConn3D.fromNode : meshConn3D.toNode;
            const fromNode = state.nodes.find(n => n.id === otherId);
            if (!fromNode || !isDomainMesh3DNode(fromNode.type)) {
                const connKey = `${meshConn3D.fromNode}:${meshConn3D.fromPort}->${meshConn3D.toNode}:${meshConn3D.toPort}`;
                flawedConnections.set(connKey, "Only DomainMesh3D or SparseDomainMesh3D node can be connected to the Mesh input of CFD Solver 3D.");
                addMessage(solver3D.id, 'error', "Only DomainMesh3D or SparseDomainMesh3D node can be connected to the Mesh input of CFD Solver 3D.");
            }
        }

        // Air connection check
        const airConn3D = state.connections.find(c => 
            (c.toNode === solver3D.id && (c.toPort === 'air' || c.toPort === 'ambient_air' || c.toPort === 'gas')) ||
            (c.fromNode === solver3D.id && (c.fromPort === 'air' || c.fromPort === 'ambient_air' || c.fromPort === 'gas'))
        );
        let airNode: Node | undefined = undefined;
        if (airConn3D) {
            const airId = airConn3D.toNode === solver3D.id ? airConn3D.fromNode : airConn3D.toNode;
            airNode = state.nodes.find(n => n.id === airId);
        } else if (solver3D.parameters?.ambient_air_material) {
            airNode = state.nodes.find(n => n.id === solver3D.parameters.ambient_air_material);
        }

        if (!airNode) {
            addMessage(solver3D.id, 'error', "No Air node connected to CFD Solver 3D. A Material node (configured as Air) is required.");
        } else if (!isAirMaterial(airNode)) {
            if (airConn3D) {
                const connKey = `${airConn3D.fromNode}:${airConn3D.fromPort}->${airConn3D.toNode}:${airConn3D.toPort}`;
                flawedConnections.set(connKey, "Only a Material node configured as Air can be connected to the Air input of CFD Solver 3D.");
            }
            addMessage(solver3D.id, 'error', "Only a Material node configured as Air can be connected to the Air input of CFD Solver 3D.");
        }

        const initMode3D = solver3D.parameters?.init_mode || 'From1D';

        if (initMode3D === 'From1D') {
            // Remap connection check
            const remapConn3D = state.connections.find(c => c.toNode === solver3D.id && c.toPort === 'remap');
            if (!remapConn3D) {
                addMessage(solver3D.id, 'error', "No Remap node connected to CFD Solver 3D. A Remap1DTo3DNode (or RemapNode) is required for From1D mode.");
            } else {
                const remapNode3D = state.nodes.find(n => n.id === remapConn3D.fromNode);
                if (!remapNode3D || (remapNode3D.type !== 'RemapNode' && remapNode3D.type !== 'Remap1DTo3DNode')) {
                    const connKey = `${remapConn3D.fromNode}:${remapConn3D.fromPort}->${remapConn3D.toNode}:${remapConn3D.toPort}`;
                    flawedConnections.set(connKey, "Only Remap1DTo3DNode (or RemapNode) can be connected to the Remap input of CFD Solver 3D in From1D mode.");
                    addMessage(solver3D.id, 'error', "Only Remap1DTo3DNode (or RemapNode) can be connected to the Remap input of CFD Solver 3D in From1D mode.");
                }
            }

            // Ignored inputs warning
            const ignoredPorts = ['charge', 'detonator'];
            ignoredPorts.forEach(port => {
                const conn = state.connections.find(c => c.toNode === solver3D.id && c.toPort === port);
                if (conn) {
                    addMessage(solver3D.id, 'warning', `Input connected to '${port}' port is ignored when Init Mode is 'From1D'.`);
                    const connectedNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (connectedNode) {
                        addMessage(connectedNode.id, 'warning', `This node is ignored because the connected CFD Solver 3D Init Mode is 'From1D'.`);
                    }
                }
            });

        } else if (initMode3D === 'From2D') {
            // Remap 2D->3D connection check
            const remapConn3D = state.connections.find(c => c.toNode === solver3D.id && c.toPort === 'remap');
            if (!remapConn3D) {
                addMessage(solver3D.id, 'error', "No Remap node connected to CFD Solver 3D. A Remap2DTo3DNode is required for From2D mode.");
            } else {
                const remapNode3D = state.nodes.find(n => n.id === remapConn3D.fromNode);
                if (!remapNode3D || remapNode3D.type !== 'Remap2DTo3DNode') {
                    const connKey = `${remapConn3D.fromNode}:${remapConn3D.fromPort}->${remapConn3D.toNode}:${remapConn3D.toPort}`;
                    flawedConnections.set(connKey, "Only Remap2DTo3DNode can be connected to the Remap input of CFD Solver 3D in From2D mode.");
                    addMessage(solver3D.id, 'error', "Only Remap2DTo3DNode can be connected to the Remap input of CFD Solver 3D in From2D mode.");
                }
            }

            // Ignored inputs warning
            const ignoredPorts = ['charge', 'explosive', 'detonator'];
            ignoredPorts.forEach(port => {
                const conn = state.connections.find(c => c.toNode === solver3D.id && c.toPort === port);
                if (conn) {
                    addMessage(solver3D.id, 'warning', `Local '${port}' input is ignored when Init Mode is 'From2D' (Charge & EOS are inherited from upstream).`);
                    const connectedNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (connectedNode) {
                        addMessage(connectedNode.id, 'warning', `This node is ignored because CFD Solver 3D Init Mode is 'From2D' (inherited from upstream).`);
                    }
                }
            });

        } else if (initMode3D === 'From3D') {
            // Remap 3D->3D connection check
            const remapConn3D = state.connections.find(c => c.toNode === solver3D.id && c.toPort === 'remap');
            if (!remapConn3D) {
                addMessage(solver3D.id, 'error', "No Remap node connected to CFD Solver 3D. A Remap3DTo3DNode is required for From3D mode.");
            } else {
                const remapNode3D = state.nodes.find(n => n.id === remapConn3D.fromNode);
                if (!remapNode3D || remapNode3D.type !== 'Remap3DTo3DNode') {
                    const connKey = `${remapConn3D.fromNode}:${remapConn3D.fromPort}->${remapConn3D.toNode}:${remapConn3D.toPort}`;
                    flawedConnections.set(connKey, "Only Remap3DTo3DNode can be connected to the Remap input of CFD Solver 3D in From3D mode.");
                    addMessage(solver3D.id, 'error', "Only Remap3DTo3DNode can be connected to the Remap input of CFD Solver 3D in From3D mode.");
                }
            }

            // Ignored inputs warning
            const ignoredPorts = ['charge', 'explosive', 'detonator'];
            ignoredPorts.forEach(port => {
                const conn = state.connections.find(c => c.toNode === solver3D.id && c.toPort === port);
                if (conn) {
                    addMessage(solver3D.id, 'warning', `Local '${port}' input is ignored when Init Mode is 'From3D' (Charge & EOS are inherited from upstream).`);
                    const connectedNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (connectedNode) {
                        addMessage(connectedNode.id, 'warning', `This node is ignored because CFD Solver 3D Init Mode is 'From3D' (inherited from upstream).`);
                    }
                }
            });

        } else if (initMode3D === 'Multi-Material JWL') {
            // Charge 3D connection check
            const chargeConn3D = state.connections.find(c => 
                (c.toNode === solver3D.id && (c.toPort === 'charge' || c.toPort === 'explosive')) ||
                (c.fromNode === solver3D.id && (c.fromPort === 'charge' || c.fromPort === 'explosive'))
            );
            let chargeNode3D: Node | undefined = undefined;
            if (chargeConn3D) {
                const chgId = chargeConn3D.toNode === solver3D.id ? chargeConn3D.fromNode : chargeConn3D.toNode;
                chargeNode3D = state.nodes.find(n => n.id === chgId);
            } else if (solver3D.parameters?.explosive_charge) {
                chargeNode3D = state.nodes.find(n => n.id === solver3D.parameters.explosive_charge);
            }

            if (!chargeNode3D) {
                addMessage(solver3D.id, 'error', "No Charge node connected to CFD Solver 3D. A Charge3D node is required for Multi-Material JWL mode.");
            } else if (chargeNode3D.type !== 'Charge3D') {
                if (chargeConn3D) {
                    const connKey = `${chargeConn3D.fromNode}:${chargeConn3D.fromPort}->${chargeConn3D.toNode}:${chargeConn3D.toPort}`;
                    flawedConnections.set(connKey, "Only Charge3D node can be connected to the Charge input of CFD Solver 3D.");
                }
                addMessage(solver3D.id, 'error', "Only Charge3D node can be connected to the Charge input of CFD Solver 3D.");
            } else {
                const matConn = state.connections.find(c => 
                    (c.toNode === chargeNode3D!.id && (c.toPort === 'material' || c.toPort === 'mat' || c.toPort === 'in')) ||
                    (c.fromNode === chargeNode3D!.id && (c.fromPort === 'material' || c.fromPort === 'mat' || c.fromPort === 'out'))
                );
                let matNode: Node | undefined = undefined;
                if (matConn) {
                    const mId = matConn.toNode === chargeNode3D!.id ? matConn.fromNode : matConn.toNode;
                    matNode = state.nodes.find(n => n.id === mId);
                } else if (chargeNode3D!.parameters?.material) {
                    matNode = state.nodes.find(n => n.id === chargeNode3D!.parameters.material);
                }

                if (!matNode) {
                    addMessage(chargeNode3D.id, 'error', "No Material connected to Charge 3D.");
                } else if (matNode.type !== 'Material') {
                    if (matConn) {
                        const connKey = `${matConn.fromNode}:${matConn.fromPort}->${matConn.toNode}:${matConn.toPort}`;
                        flawedConnections.set(connKey, "Only Material node can be connected to the Material input of Charge 3D.");
                    }
                    addMessage(chargeNode3D.id, 'error', "Only Material node can be connected to the Material input of Charge 3D.");
                } else {
                    if (!isJWLMaterial(matNode)) {
                        addMessage(chargeNode3D.id, 'error', "CFD Solver 3D in JWL mode requires a 'JWL Detonation Gas' material connected to the Charge node.");
                    }
                }
            }

            // Detonator connection check
            const detConn3D = state.connections.find(c => 
                (c.toNode === solver3D.id && (c.toPort === 'detonator' || c.toPort === 'trigger')) ||
                (c.fromNode === solver3D.id && (c.fromPort === 'detonator' || c.fromPort === 'trigger'))
            );
            let detNode3D: Node | undefined = undefined;
            if (detConn3D) {
                const dId = detConn3D.toNode === solver3D.id ? detConn3D.fromNode : detConn3D.toNode;
                detNode3D = state.nodes.find(n => n.id === dId);
            } else if (solver3D.parameters?.connected_detonators) {
                detNode3D = state.nodes.find(n => n.id === solver3D.parameters.connected_detonators);
            } else {
                detNode3D = state.nodes.find(n => n.type === 'DetonatorLocation3D');
            }

            if (!detNode3D) {
                addMessage(solver3D.id, 'error', "No Detonator node connected to CFD Solver 3D. A DetonatorLocation3D node is required for Multi-Material JWL mode.");
            } else if (detNode3D.type !== 'DetonatorLocation3D') {
                if (detConn3D) {
                    const connKey = `${detConn3D.fromNode}:${detConn3D.fromPort}->${detConn3D.toNode}:${detConn3D.toPort}`;
                    flawedConnections.set(connKey, "Only DetonatorLocation3D node can be connected to the Detonator input of CFD Solver 3D.");
                }
                addMessage(solver3D.id, 'error', "Only DetonatorLocation3D node can be connected to the Detonator input of CFD Solver 3D.");
            }

            // Ignored inputs warning
            const ignoredPorts = ['remap'];
            ignoredPorts.forEach(port => {
                const conn = state.connections.find(c => c.toNode === solver3D.id && c.toPort === port);
                if (conn) {
                    addMessage(solver3D.id, 'warning', `Input connected to '${port}' port is ignored when Init Mode is 'Multi-Material JWL'.`);
                    const connectedNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (connectedNode) {
                        addMessage(connectedNode.id, 'warning', `This node is ignored because the connected CFD Solver 3D Init Mode is 'Multi-Material JWL'.`);
                    }
                }
            });

        } else if (initMode3D === 'Ideal Gas') {
            // Charge 3D connection check
            const chargeConn3D = state.connections.find(c => 
                (c.toNode === solver3D.id && (c.toPort === 'charge' || c.toPort === 'explosive')) ||
                (c.fromNode === solver3D.id && (c.fromPort === 'charge' || c.fromPort === 'explosive'))
            );
            let chargeNode3D: Node | undefined = undefined;
            if (chargeConn3D) {
                const chgId = chargeConn3D.toNode === solver3D.id ? chargeConn3D.fromNode : chargeConn3D.toNode;
                chargeNode3D = state.nodes.find(n => n.id === chgId);
            } else if (solver3D.parameters?.explosive_charge) {
                chargeNode3D = state.nodes.find(n => n.id === solver3D.parameters.explosive_charge);
            }

            if (!chargeNode3D) {
                addMessage(solver3D.id, 'error', "No Charge node connected to CFD Solver 3D. A Charge3D node is required for Ideal Gas mode.");
            } else if (chargeNode3D.type !== 'Charge3D') {
                if (chargeConn3D) {
                    const connKey = `${chargeConn3D.fromNode}:${chargeConn3D.fromPort}->${chargeConn3D.toNode}:${chargeConn3D.toPort}`;
                    flawedConnections.set(connKey, "Only Charge3D node can be connected to the Charge input of CFD Solver 3D.");
                }
                addMessage(solver3D.id, 'error', "Only Charge3D node can be connected to the Charge input of CFD Solver 3D.");
            } else {
                const matConn = state.connections.find(c => 
                    (c.toNode === chargeNode3D!.id && (c.toPort === 'material' || c.toPort === 'mat' || c.toPort === 'in')) ||
                    (c.fromNode === chargeNode3D!.id && (c.fromPort === 'material' || c.fromPort === 'mat' || c.fromPort === 'out'))
                );
                let matNode: Node | undefined = undefined;
                if (matConn) {
                    const mId = matConn.toNode === chargeNode3D!.id ? matConn.fromNode : matConn.toNode;
                    matNode = state.nodes.find(n => n.id === mId);
                } else if (chargeNode3D!.parameters?.material) {
                    matNode = state.nodes.find(n => n.id === chargeNode3D!.parameters.material);
                }

                if (!matNode) {
                    addMessage(chargeNode3D.id, 'error', "No Material connected to Charge 3D.");
                } else if (matNode.type !== 'Material') {
                    if (matConn) {
                        const connKey = `${matConn.fromNode}:${matConn.fromPort}->${matConn.toNode}:${matConn.toPort}`;
                        flawedConnections.set(connKey, "Only Material node can be connected to the Material input of Charge 3D.");
                    }
                    addMessage(chargeNode3D.id, 'error', "Only Material node can be connected to the Material input of Charge 3D.");
                } else {
                    if (!isIdealGasChargeMaterial(matNode)) {
                        addMessage(chargeNode3D.id, 'error', "CFD Solver 3D in Ideal Gas mode requires an 'Ideal Gas Charge' material connected to the Charge node.");
                    }
                }
            }

            // Ignored inputs warning
            const ignoredPorts = ['remap', 'detonator'];
            ignoredPorts.forEach(port => {
                const conn = state.connections.find(c => c.toNode === solver3D.id && c.toPort === port);
                if (conn) {
                    addMessage(solver3D.id, 'warning', `Input connected to '${port}' port is ignored when Init Mode is 'Ideal Gas'.`);
                    const connectedNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (connectedNode) {
                        addMessage(connectedNode.id, 'warning', `This node is ignored because the connected CFD Solver 3D Init Mode is 'Ideal Gas'.`);
                    }
                }
            });
        } else if (initMode3D === 'Hydrostatic_Stratified_3D') {
            // Remap input is ignored in Hydrostatic_Stratified_3D mode (closed-form 3-zone equilibrium)
            const ignoredPorts = ['remap'];
            ignoredPorts.forEach(port => {
                const conn = state.connections.find(c => c.toNode === solver3D.id && c.toPort === port);
                if (conn) {
                    addMessage(solver3D.id, 'warning', `Input connected to '${port}' port is ignored when Init Mode is 'Hydrostatic_Stratified_3D'.`);
                    const connectedNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (connectedNode) {
                        addMessage(connectedNode.id, 'warning', `This node is ignored because the connected CFD Solver 3D Init Mode is 'Hydrostatic_Stratified_3D'.`);
                    }
                }
            });
        }

        // STL Geometry connection check
        const stlConn3D = state.connections.find(c => c.toNode === solver3D.id && c.toPort === 'stl');
        if (stlConn3D) {
            const stlNode3D = state.nodes.find(n => n.id === stlConn3D.fromNode);
            if (!stlNode3D || (stlNode3D.type !== 'STLGeometry' && stlNode3D.type !== 'PrimitiveGeometry3D')) {
                const connKey = `${stlConn3D.fromNode}:${stlConn3D.fromPort}->${stlConn3D.toNode}:${stlConn3D.toPort}`;
                flawedConnections.set(connKey, "Only STLGeometry or PrimitiveGeometry3D node can be connected to the STL input of CFD Solver 3D.");
                addMessage(solver3D.id, 'error', "Only STLGeometry or PrimitiveGeometry3D node can be connected to the STL input of CFD Solver 3D.");
            }
        }
    });

    // --- 5. Validation of Individual Nodes & Parameters ---
    state.nodes.forEach(node => {
        if (node.type === 'DomainMesh') {
            const cell_size = Number(node.parameters?.cell_size ?? 0.001);
            const domain_radius = Number(node.parameters?.domain_radius ?? 1.0);
            const left_bc = node.parameters?.left_bc || 'Reflecting';

            if (isNaN(cell_size) || cell_size <= 0) {
                addMessage(node.id, 'error', "Mesh Cell Size must be greater than 0.");
            }
            if (isNaN(domain_radius) || domain_radius <= 0) {
                addMessage(node.id, 'error', "Mesh Domain Radius must be greater than 0.");
            }
            if (cell_size >= domain_radius) {
                addMessage(node.id, 'error', "Mesh Cell Size must be smaller than Domain Radius.");
            } else if (cell_size > 0 && domain_radius / cell_size < 10) {
                addMessage(node.id, 'warning', `1D DomainMesh has fewer than 10 cells (${Math.round(domain_radius / cell_size)} cells). Refine cell_size for meaningful radial resolution.`);
            }
            if (left_bc !== 'Reflecting') {
                addMessage(node.id, 'error', "1D Spherical origin (r = 0, left_bc) must be 'Reflecting'.");
            }
        }

        if (isDomainMesh2DNode(node.type)) {
            const cell_size = Number(node.parameters?.cell_size ?? 0.005);
            const max_r = Number(node.parameters?.max_r ?? 1.0);
            const max_z = Number(node.parameters?.max_z ?? 1.0);

            if (isNaN(cell_size) || cell_size <= 0) {
                addMessage(node.id, 'error', "Mesh Cell Size must be greater than 0.");
            }
            if (isNaN(max_r) || max_r <= 0) {
                addMessage(node.id, 'error', "Mesh dimension R (max_r) must be greater than 0.");
            }
            if (isNaN(max_z) || max_z <= 0) {
                addMessage(node.id, 'error', "Mesh dimension Z (max_z) must be greater than 0.");
            }

            const coordSys = node.parameters?.coordinate_system || 'Axisymmetric';
            const bcRmin = node.parameters?.bc_r_min || 'Reflecting';
            if (coordSys === 'Axisymmetric' && bcRmin !== 'Reflecting') {
                addMessage(node.id, 'error', "In Axisymmetric coordinate system, the R-Min boundary (centerline r=0) must be Reflecting.");
            }
        }

        if (node.type === 'MPMDomain2D') {
            const meshConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                (c.fromNode === node.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
            );
            if (!meshConn) {
                addMessage(node.id, 'error', "Incomplete Model: No background grid connected to MPM Domain 2D. A DomainMesh2D or SparseDomainMesh2D background grid must be defined and connected to the 'mesh' input port.");
            } else {
                const otherId = meshConn.toNode === node.id ? meshConn.fromNode : meshConn.toNode;
                const meshNode = state.nodes.find(n => n.id === otherId);
                if (!meshNode || !isDomainMesh2DNode(meshNode.type)) {
                    addMessage(node.id, 'error', "Connected background grid is not a valid DomainMesh2D or SparseDomainMesh2D node.");
                }
            }
            const objConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'objects' || c.toPort === 'mpm_objects' || c.toPort === 'in')) ||
                (c.fromNode === node.id && (c.fromPort === 'objects' || c.fromPort === 'out'))
            );
            if (!objConn) {
                addMessage(node.id, 'error', "Incomplete Model: No MPM Object 2D connected to MPM Domain 2D. At least one MPM Object node is required.");
            }
            const detConns = state.connections.filter(c => c.toNode === node.id && c.toPort === 'detonator');
            for (const detConn of detConns) {
                const detNode = state.nodes.find(n => n.id === detConn.fromNode);
                if (!detNode || detNode.type !== 'DetonatorLocation') {
                    const connKey = `${detConn.fromNode}:${detConn.fromPort}->${detConn.toNode}:${detConn.toPort}`;
                    flawedConnections.set(connKey, "Only DetonatorLocation node can be connected to the Detonator input of MPM Domain 2D.");
                    addMessage(node.id, 'error', "Only DetonatorLocation node can be connected to the Detonator input of MPM Domain 2D.");
                }
            }
        }

        if (node.type === 'MPMDomain3D') {
            const meshConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                (c.fromNode === node.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
            );
            if (!meshConn) {
                addMessage(node.id, 'error', "Incomplete Model: No background grid connected to MPM Domain 3D. A DomainMesh3D or SparseDomainMesh3D background grid must be defined and connected to the 'mesh' input port.");
            } else {
                const otherId = meshConn.toNode === node.id ? meshConn.fromNode : meshConn.toNode;
                const meshNode = state.nodes.find(n => n.id === otherId);
                if (!meshNode || !isDomainMesh3DNode(meshNode.type)) {
                    addMessage(node.id, 'error', "Connected background grid is not a valid DomainMesh3D or SparseDomainMesh3D node.");
                }
            }
            const objConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'objects' || c.toPort === 'mpm_objects' || c.toPort === 'couplers' || c.toPort === 'in')) ||
                (c.fromNode === node.id && (c.fromPort === 'objects' || c.fromPort === 'out'))
            );
            if (!objConn) {
                addMessage(node.id, 'error', "Incomplete Model: No MPM Object 3D connected to MPM Domain 3D. At least one MPM Object node is required.");
            }
            const detConns = state.connections.filter(c => c.toNode === node.id && c.toPort === 'detonator');
            for (const detConn of detConns) {
                const detNode = state.nodes.find(n => n.id === detConn.fromNode);
                if (!detNode || detNode.type !== 'DetonatorLocation3D') {
                    const connKey = `${detConn.fromNode}:${detConn.fromPort}->${detConn.toNode}:${detConn.toPort}`;
                    flawedConnections.set(connKey, "Only DetonatorLocation3D node can be connected to the Detonator input of MPM Domain 3D.");
                    addMessage(node.id, 'error', "Only DetonatorLocation3D node can be connected to the Detonator input of MPM Domain 3D.");
                }
            }

            // Check if any MPM object is an explosive body requiring a detonator
            const mpmObjects = state.nodes.filter(n => n.type === 'MPMObject3D');
            const hasExplosiveObject = mpmObjects.some(obj => {
                const matConn = state.connections.find(c => (c.toNode === obj.id || c.fromNode === obj.id) && (c.toPort === 'material' || c.fromPort === 'material'));
                const matNode = matConn ? state.nodes.find(n => n.id === (matConn.toNode === obj.id ? matConn.fromNode : matConn.toNode)) :
                    (obj.parameters?.material ? state.nodes.find(n => n.id === obj.parameters.material) : null);
                const isObjNamedExplosive = (obj.id + ' ' + (obj.parameters?.name || '')).toLowerCase().includes('explosive');
                const isMatExplosive = matNode ? (isExplosiveMaterialNode(matNode) || matNode.parameters?.material_model === 'CREST Reactive Burn') : isObjNamedExplosive;
                return isMatExplosive || isObjNamedExplosive;
            });

            if (hasExplosiveObject && detConns.length === 0) {
                const hasDetNode = state.nodes.some(n => n.type === 'DetonatorLocation3D');
                if (hasDetNode) {
                    addMessage(node.id, 'warning', "MPM Domain 3D has an explosive body, but DetonatorLocation3D is not wired to its 'detonator' port.");
                } else {
                    addMessage(node.id, 'warning', "MPM Domain 3D has an explosive body, but no DetonatorLocation3D node exists in the model.");
                }
            }
        }

        if (node.type === 'SPHDomain3D') {
            // Optional DomainMesh3D / SparseDomainMesh3D seeding reference (zero volumetric grid allocation)
            const meshConn = state.connections.find(c =>
                (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'grid' || c.toPort === 'in')) ||
                (c.fromNode === node.id && (c.fromPort === 'mesh' || c.fromPort === 'grid'))
            );
            if (meshConn) {
                const otherId = meshConn.toNode === node.id ? meshConn.fromNode : meshConn.toNode;
                const meshNode = state.nodes.find(n => n.id === otherId);
                if (!meshNode || !isDomainMesh3DNode(meshNode.type)) {
                    addMessage(node.id, 'error', "Connected optional seeding grid is not a valid DomainMesh3D or SparseDomainMesh3D node.");
                }
            }
            const objConn = state.connections.find(c =>
                (c.toNode === node.id && (c.toPort === 'objects' || c.toPort === 'sph_objects' || c.toPort === 'mpm_objects' || c.toPort === 'couplers' || c.toPort === 'in')) ||
                (c.fromNode === node.id && (c.fromPort === 'objects' || c.fromPort === 'out'))
            );
            const hasAnyPart = state.nodes.some(n => n.type === 'SPHObject3D' || n.type === 'MPMObject3D');
            if (!objConn && !hasAnyPart) {
                addMessage(node.id, 'error', "Incomplete Model: No SPH Object 3D or MPM Object 3D connected to Gamma-SPH Domain 3D. At least one 3D particle object is required.");
            }
            const detConns = state.connections.filter(c => c.toNode === node.id && c.toPort === 'detonator');
            for (const detConn of detConns) {
                const detNode = state.nodes.find(n => n.id === detConn.fromNode);
                if (!detNode || detNode.type !== 'DetonatorLocation3D') {
                    const connKey = `${detConn.fromNode}:${detConn.fromPort}->${detConn.toNode}:${detConn.toPort}`;
                    flawedConnections.set(connKey, "Only DetonatorLocation3D node can be connected to the Detonator input of Gamma-SPH Domain 3D.");
                    addMessage(node.id, 'error', "Only DetonatorLocation3D node can be connected to the Detonator input of Gamma-SPH Domain 3D.");
                }
            }
            const sphObjects = state.nodes.filter(n => n.type === 'SPHObject3D' || n.type === 'MPMObject3D');
            const hasExplosiveObject = sphObjects.some(obj => {
                const matConn = state.connections.find(c => (c.toNode === obj.id || c.fromNode === obj.id) && (c.toPort === 'material' || c.fromPort === 'material'));
                const matNode = matConn ? state.nodes.find(n => n.id === (matConn.toNode === obj.id ? matConn.fromNode : matConn.toNode)) :
                    (obj.parameters?.material ? state.nodes.find(n => n.id === obj.parameters.material) : null);
                const isObjNamedExplosive = (obj.id + ' ' + (obj.parameters?.name || '')).toLowerCase().includes('explosive');
                const isMatExplosive = matNode ? (isExplosiveMaterialNode(matNode) || matNode.parameters?.material_model === 'CREST Reactive Burn') : isObjNamedExplosive;
                return isMatExplosive || isObjNamedExplosive;
            });
            if (hasExplosiveObject && detConns.length === 0 && !state.nodes.some(n => n.type === 'DetonatorLocation3D')) {
                addMessage(node.id, 'warning', "Gamma-SPH Domain 3D has an explosive body, but no DetonatorLocation3D node exists in the model.");
            }
        }

        if (node.type === 'FEMDomain3D') {
            const hasStructuralConn = state.connections.some(c =>
                c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'in')
            );
            if (!hasStructuralConn) {
                addMessage(node.id, 'error', "No structural mesh connected to 3D FEM Domain. Connect an LSDynaImporter3D, FEMObject3D, FEMBeam3D, or FEMRebar3D node to the 'Structural Mesh / Parts' input.");
            }
        }

        if (node.type === 'LSDynaImporter3D') {
            const kFile = String(node.parameters['k_file'] || '').trim();
            if (!kFile) {
                addMessage(node.id, 'warning', "No LS-DYNA keyword file specified (*.k / *.key).");
            }
            const outConn = state.connections.find(c => c.fromNode === node.id);
            if (!outConn) {
                addMessage(node.id, 'warning', "LS-DYNA Importer is not connected to a 3D FEM Domain node.");
            }
        }

        if (node.type === 'FEMObject3D') {
            const matConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'material' || c.toPort === 'mat' || c.toPort === 'in')) ||
                (c.fromNode === node.id && (c.fromPort === 'material' || c.fromPort === 'mat' || c.fromPort === 'out'))
            );
            const domainConns = state.connections.filter(c => 
                ((c.fromNode === node.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'in')) ||
                 (c.toNode === node.id && (c.fromPort === 'mesh' || c.fromPort === 'objects' || c.fromPort === 'parts' || c.fromPort === 'elements' || c.fromPort === 'out')))
            );
            const domainHasMat = domainConns.some(dc => {
                const targetDomainId = dc.fromNode === node.id ? dc.toNode : dc.fromNode;
                return state.connections.some(c2 => (c2.toNode === targetDomainId || c2.fromNode === targetDomainId) && (c2.toPort === 'material' || c2.fromPort === 'material' || c2.toPort === 'mat' || c2.fromPort === 'mat'));
            });
            if (!matConn && !domainHasMat && !node.parameters?.['material']) {
                addMessage(node.id, 'warning', "No Material connected to FEM Object 3D or target FEM Domain.");
            }
            const outConn = state.connections.find(c => c.fromNode === node.id || c.toNode === node.id);
            if (!outConn) {
                addMessage(node.id, 'warning', "FEM Object 3D is not connected to a 3D FEM Domain node.");
            }
            const meshSource = node.parameters['mesh_source'] || 'Box Generator';
            const shape = node.parameters['shape_type'] || 'Box';
            if (meshSource === 'Cylinder Generator' || shape === 'Cylinder') {
                const radius = Number(node.parameters['radius'] ?? 0.1);
                const innerRadius = Number(node.parameters['inner_radius'] ?? 0.0);
                const height = Number(node.parameters['height'] ?? 0.2);
                const nx = Number(node.parameters['nx'] ?? 10);
                const nz = Number(node.parameters['nz'] ?? 10);
                if (isNaN(radius) || radius <= 0) addMessage(node.id, 'error', "Cylinder radius must be greater than 0.");
                if (isNaN(innerRadius) || innerRadius < 0) addMessage(node.id, 'error', "Cylinder inner radius cannot be negative.");
                if (innerRadius >= radius) addMessage(node.id, 'error', "Cylinder inner radius must be smaller than outer radius.");
                if (isNaN(height) || height <= 0) addMessage(node.id, 'error', "Cylinder height must be greater than 0.");
                if (isNaN(nx) || nx < 1) addMessage(node.id, 'error', "Nodal resolution NX (NR) must be at least 1.");
                if (isNaN(nz) || nz < 1) addMessage(node.id, 'error', "Nodal resolution NZ must be at least 1.");
            } else if (meshSource === 'Box Generator' || shape === 'Box') {
                const sx = Number(node.parameters['size_x'] ?? 1.0);
                const sy = Number(node.parameters['size_y'] ?? 1.0);
                const sz = Number(node.parameters['size_z'] ?? 1.0);
                const nx = Number(node.parameters['nx'] ?? 10);
                const ny = Number(node.parameters['ny'] ?? 10);
                const nz = Number(node.parameters['nz'] ?? 10);
                if (isNaN(sx) || sx <= 0) addMessage(node.id, 'error', "Box size_x must be greater than 0.");
                if (isNaN(sy) || sy <= 0) addMessage(node.id, 'error', "Box size_y must be greater than 0.");
                if (isNaN(sz) || sz <= 0) addMessage(node.id, 'error', "Box size_z must be greater than 0.");
                if (isNaN(nx) || nx < 1) addMessage(node.id, 'error', "Grid division NX must be at least 1.");
                if (isNaN(ny) || ny < 1) addMessage(node.id, 'error', "Grid division NY must be at least 1.");
                if (isNaN(nz) || nz < 1) addMessage(node.id, 'error', "Grid division NZ must be at least 1.");
            } else if (meshSource === 'LS-DYNA Keyword File' || shape === 'LS-DYNA File') {
                const kFile = node.parameters['k_file'] || '';
                const impConn = state.connections.find(c => c.toNode === node.id && c.toPort === 'importer');
                if (!kFile && !impConn) {
                    addMessage(node.id, 'error', "LS-DYNA mesh source requires specifying a .k file path or connecting an LS-DYNA Importer node.");
                }
            }
        }

        if (node.type === 'FEMFSICoupler3D') {
            const cfdConn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver'));
            if (!cfdConn) {
                addMessage(node.id, 'error', "No CFD Solver 3D connected to FEM-CFD FSI Coupler 3D.");
            }
            const femConn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'fem' || c.toPort === 'fem_domain' || c.toPort === 'fem_solver'));
            if (!femConn) {
                addMessage(node.id, 'error', "No FEM Domain 3D connected to FEM-CFD FSI Coupler 3D.");
            }
        }

        if (node.type === 'MPMContactCoupler3D') {
            const domConn = state.connections.find(c => c.fromNode === node.id && (c.toPort === 'couplers' || c.toPort === 'objects' || c.toPort === 'in'));
            const hasTargetDom = Boolean(domConn || node.parameters?.target_domain);
            if (!hasTargetDom) {
                addMessage(node.id, 'warning', "MPM Bardenhagen Coupler 3D is not connected to an MPM Domain 3D.");
            }
            const tag = String(node.parameters?.coupler_group_tag || 'Bonded Group A');
            const coupledParts = state.nodes.filter(n =>
                (n.type === 'MPMObject3D' || n.type === 'SPHObject3D') && (
                    state.connections.some(c => c.fromNode === n.id && c.toNode === node.id) ||
                    n.parameters?.velocity_group === tag
                )
            );
            if (coupledParts.length === 0) {
                addMessage(node.id, 'warning', "No MPM Object 3D parts assigned to this Bardenhagen Coupler.");
            }
        }

        if (node.type === 'MarineHarbourDomain') {
            const waterZ = Number(node.parameters?.water_surface_z ?? 10.0);
            const seabedZ = Number(node.parameters?.seabed_surface_z ?? 2.0);
            const sleeveR = Number(node.parameters?.nearfield_sleeve_radius ?? 2.5);

            if (isNaN(waterZ)) addMessage(node.id, 'error', "Water surface elevation must be a valid number.");
            if (isNaN(seabedZ)) addMessage(node.id, 'error', "Seabed mudline elevation must be a valid number.");
            if (seabedZ >= waterZ) {
                addMessage(node.id, 'error', `Seabed mudline elevation (z = ${seabedZ} m) must be strictly below water surface elevation (z = ${waterZ} m).`);
            }
            if (isNaN(sleeveR) || sleeveR <= 0) {
                addMessage(node.id, 'error', "Near-field MPM water sleeve radius must be greater than 0.");
            }

            const meshConn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in')) || (c.fromNode === node.id && c.fromPort === 'mesh'));
            if (!meshConn) {
                addMessage(node.id, 'error', "No background grid connected to Marine Harbour Domain. A DomainMesh3D or SparseDomainMesh3D node is required.");
            } else {
                const otherId = meshConn.toNode === node.id ? meshConn.fromNode : meshConn.toNode;
                const meshNode = state.nodes.find(n => n.id === otherId);
                if (!meshNode || !isDomainMesh3DNode(meshNode.type)) {
                    addMessage(node.id, 'error', "Only DomainMesh3D or SparseDomainMesh3D node can be connected to the Mesh input of Marine Harbour Domain.");
                } else {
                    const seabedMeshType = node.parameters?.seabed_mesh_type || 'Hybrid_MPM_Crater_FEM_FarField';
                    const zmin = Number(meshNode.parameters?.zmin ?? 0.0);
                    const zmax = Number(meshNode.parameters?.zmax ?? (zmin + 1.0));
                    if (seabedMeshType === 'Pure_FV' && zmin >= seabedZ) {
                        addMessage(node.id, 'warning', `Seabed Foundation is set to Pure Eulerian FV, but the background grid (DomainMesh3D) does not extend below the mudline (zmin = ${zmin} m >= seabed mudline = ${seabedZ} m). No seabed grid cells exist in the computational domain; the bottom boundary will act as a rigid reflecting wall. Extend DomainMesh3D zmin below ${seabedZ} m to simulate shock penetration into the seabed.`);
                    }
                    if (zmax <= waterZ) {
                        addMessage(node.id, 'warning', `Water surface elevation (z = ${waterZ} m) is at or above the top boundary of DomainMesh3D (zmax = ${zmax} m). No atmospheric air cells exist above the water column.`);
                    }
                }
            }

            const airConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'air' || c.toPort === 'ambient_air')) || 
                (c.fromNode === node.id && (c.fromPort === 'air' || c.fromPort === 'ambient_air'))
            );
            if (!airConn && !node.parameters?.['ambient_air_material']) {
                addMessage(node.id, 'warning', "No atmospheric air material connected to Marine Harbour Domain (air port). Ideal Gas air will default to standard sea-level thermodynamics.");
            }

            const waterConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'water' || c.toPort === 'seawater')) || 
                (c.fromNode === node.id && (c.fromPort === 'water' || c.fromPort === 'seawater'))
            );
            if (!waterConn && !node.parameters?.['seawater_material']) {
                addMessage(node.id, 'warning', "No seawater material connected to Marine Harbour Domain (water port). Tait seawater will default to standard ocean salinity.");
            }
        }

        if (node.type === 'MPMObject2D') {
            const matConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'material' || c.toPort === 'mat' || c.toPort === 'in')) ||
                (c.fromNode === node.id && (c.fromPort === 'material' || c.fromPort === 'mat' || c.fromPort === 'out'))
            );
            if (!matConn && !node.parameters?.['material']) {
                addMessage(node.id, 'error', "No Material connected to MPM Object 2D. A Material or Solid Material node is required.");
            }
            const outConn = state.connections.find(c => c.fromNode === node.id || c.toNode === node.id);
            if (!outConn) {
                addMessage(node.id, 'warning', "MPM Object 2D is not connected to an MPM Domain 2D node.");
            }
        }

        if (node.type === 'MPMObject3D' || node.type === 'SPHObject3D') {
            const label = node.type === 'SPHObject3D' ? 'SPH Object 3D' : 'MPM Object 3D';
            const matConn = state.connections.find(c => 
                (c.toNode === node.id && (c.toPort === 'material' || c.toPort === 'mat' || c.toPort === 'in')) ||
                (c.fromNode === node.id && (c.fromPort === 'material' || c.fromPort === 'mat' || c.fromPort === 'out'))
            );
            if (!matConn && !node.parameters?.['material']) {
                addMessage(node.id, 'error', `No Material connected to ${label}. A Material or Solid Material node is required.`);
            }
            const outConn = state.connections.find(c => c.fromNode === node.id || c.toNode === node.id);
            if (!outConn) {
                addMessage(node.id, 'warning', `${label} is not connected to a 3D MPM or Gamma-SPH Domain node.`);
            }
            const shape = node.parameters?.shape_type || 'Box';
            if (shape === 'STL') {
                const stlConn = state.connections.find(c => c.toNode === node.id && c.toPort === 'stl');
                const stlFile = node.parameters?.stl_file;
                if (!stlConn && (!stlFile || String(stlFile).trim() === '')) {
                    addMessage(node.id, 'error', `${label} with STL shape requires an STL file specified or an STLGeometry node connected.`);
                }
            } else if (shape === 'Cylinder') {
                const radius = Number(node.parameters?.radius ?? 0.1);
                const innerRadius = Number(node.parameters?.inner_radius ?? 0.0);
                const height = Number(node.parameters?.height ?? 0.2);
                if (isNaN(radius) || radius <= 0) {
                    addMessage(node.id, 'error', "Cylinder radius must be greater than 0.");
                }
                if (isNaN(innerRadius) || innerRadius < 0 || innerRadius >= radius) {
                    addMessage(node.id, 'error', "Cylinder inner radius must be non-negative and less than outer radius.");
                }
                if (isNaN(height) || height <= 0) {
                    addMessage(node.id, 'error', "Cylinder height must be greater than 0.");
                }
            }
        }

        if (node.type === 'Material') {
            const matModel = node.parameters?.material_model;
            const matType = node.parameters?.material_type;
            if (isAirMaterial(node)) {
                const gamma = Number(node.parameters?.gamma ?? 1.4);
                const ideal_R = Number(node.parameters?.ideal_R ?? 287.058);
                const atm_pressure = Number(node.parameters?.atm_pressure ?? 101325);
                const atm_temperature = Number(node.parameters?.atm_temperature ?? 288.0);

                if (isNaN(gamma) || gamma <= 1.0) {
                    addMessage(node.id, 'error', "Gas adiabatic index (gamma) must be greater than 1.0.");
                }
                if (isNaN(ideal_R) || ideal_R <= 0) {
                    addMessage(node.id, 'error', "Specific gas constant (ideal_R) must be greater than 0.");
                }
                if (isNaN(atm_pressure) || atm_pressure <= 0) {
                    addMessage(node.id, 'error', "Atmospheric / Static Pressure must be greater than 0.");
                }
                if (isNaN(atm_temperature) || atm_temperature <= 0) {
                    addMessage(node.id, 'error', "Atmospheric / Static Temperature (Kelvin) must be greater than 0.");
                }
            } else if (matModel === 'JWL Detonation Gas' || matType === 'JWL Charge') {
                const rho = Number(node.parameters?.rho ?? node.parameters?.density ?? 1630);
                const detonation_energy = Number(node.parameters?.detonation_energy ?? 4290000);
                if (isNaN(rho) || rho <= 0) {
                    addMessage(node.id, 'error', "Explosive density (rho) must be greater than 0.");
                }
                if (isNaN(detonation_energy) || detonation_energy <= 0) {
                    addMessage(node.id, 'error', "Detonation energy must be greater than 0.");
                }
            } else if (matModel === 'JWL Programmed Burn') {
                const rho = Number(node.parameters?.density ?? node.parameters?.rho ?? 1630);
                const det_vel = Number(node.parameters?.det_vel ?? 6930);
                const detonation_energy = Number(node.parameters?.detonation_energy ?? 4290000);
                if (isNaN(rho) || rho <= 0) {
                    addMessage(node.id, 'error', "Programmed Burn explosive density (density) must be greater than 0.");
                }
                if (isNaN(det_vel) || det_vel <= 0) {
                    addMessage(node.id, 'error', "Detonation velocity (det_vel) must be greater than 0.");
                }
                if (isNaN(detonation_energy) || detonation_energy <= 0) {
                    addMessage(node.id, 'error', "Detonation energy must be greater than 0.");
                }
                const hasDetonator = state.nodes.some(n => 
                    n.type === 'DetonatorLocation3D' || 
                    n.type === 'TriggerLocation3D' || 
                    n.type === 'DetonatorLocation' || 
                    n.type === 'TriggerLocation'
                );
                if (!hasDetonator) {
                    addMessage(node.id, 'warning', "JWL Programmed Burn requires at least one Detonator node in the model to initiate detonation wavefront.");
                }
            } else if (matModel === 'Lee-Tarver Ignition & Growth') {
                const rho = Number(node.parameters?.density ?? node.parameters?.rho ?? 1850);
                const det_vel = Number(node.parameters?.det_vel ?? 7600);
                const detonation_energy = Number(node.parameters?.detonation_energy ?? 4000000);
                if (isNaN(rho) || rho <= 0) {
                    addMessage(node.id, 'error', "Lee-Tarver reactant density (density) must be greater than 0.");
                }
                if (isNaN(det_vel) || det_vel <= 0) {
                    addMessage(node.id, 'error', "Detonation velocity (det_vel) must be greater than 0.");
                }
                if (isNaN(detonation_energy) || detonation_energy <= 0) {
                    addMessage(node.id, 'error', "Detonation energy must be greater than 0.");
                }
                const hasDetonator = state.nodes.some(n => 
                    n.type === 'DetonatorLocation3D' || 
                    n.type === 'TriggerLocation3D' || 
                    n.type === 'DetonatorLocation' || 
                    n.type === 'TriggerLocation'
                );
                if (!hasDetonator) {
                    addMessage(node.id, 'warning', "Lee-Tarver Ignition & Growth requires at least one Detonator node in the model to initiate detonation wavefront.");
                }
            } else if (matModel === 'Ideal Gas Charge' || matType === 'Ideal Gas Charge') {
                const ideal_gamma = Number(node.parameters?.ideal_gamma ?? 1.4);
                const ideal_R = Number(node.parameters?.ideal_R ?? 287.058);
                const ideal_rho_0 = Number(node.parameters?.ideal_rho_0 ?? 1630.0);
                const ideal_e_0 = Number(node.parameters?.ideal_e_0 ?? 4290000);
                if (isNaN(ideal_gamma) || ideal_gamma <= 1.0) {
                    addMessage(node.id, 'error', "Ideal Gas Charge adiabatic index (gamma) must be greater than 1.0.");
                }
                if (isNaN(ideal_R) || ideal_R <= 0) {
                    addMessage(node.id, 'error', "Ideal Gas Charge specific gas constant (ideal_R) must be greater than 0.");
                }
                if (isNaN(ideal_rho_0) || ideal_rho_0 <= 0) {
                    addMessage(node.id, 'error', "Ideal Gas Charge density (rho) must be greater than 0.");
                }
                if (isNaN(ideal_e_0) || ideal_e_0 <= 0) {
                    addMessage(node.id, 'error', "Ideal Gas Charge specific energy must be greater than 0.");
                }
            } else if (isWaterMaterialModel(matModel)) {
                const tait_rho0 = Number(node.parameters?.tait_rho0 ?? node.parameters?.density ?? 1000.0);
                const tait_c0 = Number(node.parameters?.tait_c0 ?? 1482.0);
                const tait_gamma = Number(node.parameters?.tait_gamma ?? 7.15);
                if (isNaN(tait_rho0) || tait_rho0 <= 0) {
                    addMessage(node.id, 'error', "Tait Water reference density (tait_rho0) must be greater than 0.");
                }
                if (isNaN(tait_c0) || tait_c0 <= 0) {
                    addMessage(node.id, 'error', "Tait Water sound speed (tait_c0) must be greater than 0.");
                }
                if (isNaN(tait_gamma) || tait_gamma <= 0) {
                    addMessage(node.id, 'error', "Tait Water exponent (tait_gamma) must be greater than 0.");
                }
            } else {
                // Solid & Geomaterial continuum mechanics models
                const density = Number(node.parameters?.density ?? 7850);
                if (isNaN(density) || density <= 0) {
                    addMessage(node.id, 'error', "Material density must be greater than 0.");
                }
                if (matModel === 'CREST Reactive Burn') {
                    const hasDetonator = state.nodes.some(n => 
                        n.type === 'DetonatorLocation3D' || 
                        n.type === 'TriggerLocation3D' || 
                        n.type === 'DetonatorLocation' || 
                        n.type === 'TriggerLocation'
                    );
                    if (!hasDetonator) {
                        addMessage(node.id, 'warning', "CREST Reactive Burn requires at least one Detonator node in the model to initiate detonation wavefront.");
                    }
                } else if (isHyperelasticModel(matModel)) {
                    const kBulk = Number(node.parameters?.k_bulk ?? 1.0e9);
                    if (isNaN(kBulk) || kBulk <= 0) {
                        addMessage(node.id, 'error', "Hyperelastic bulk modulus (k_bulk) must be greater than 0.");
                    }
                    if (matModel === 'Hyperelastic (Yeoh)') {
                        const c10 = Number(node.parameters?.yeoh_c10 ?? 0.5e6);
                        if (isNaN(c10) || c10 <= 0) {
                            addMessage(node.id, 'error', "Yeoh C10 parameter must be greater than 0.");
                        }
                    } else {
                        const c10 = Number(node.parameters?.mr_c10 ?? 0.3e6);
                        const c01 = Number(node.parameters?.mr_c01 ?? 0.1e6);
                        if (isNaN(c10) || isNaN(c01) || (c10 + c01) <= 0) {
                            addMessage(node.id, 'error', "Mooney-Rivlin initial shear stiffness (C10 + C01) must be greater than 0.");
                        }
                    }
                } else if (matModel !== 'RHT Concrete' && matModel !== 'Karagozian & Case (K&C)' && matModel !== 'CSCM Concrete') {
                    const E = Number(node.parameters?.youngs_modulus ?? 200e9);
                    const nu = Number(node.parameters?.poissons_ratio ?? 0.3);
                    if (isNaN(E) || E <= 0) {
                        addMessage(node.id, 'error', "Young's modulus must be greater than 0.");
                    }
                    if (isNaN(nu) || nu < 0 || nu >= 0.5) {
                        addMessage(node.id, 'error', "Poisson's ratio must be in the range [0.0, 0.5).");
                    }
                    if (matModel === 'Johnson-Cook + Mie-Grüneisen') {
                        const jcA = Number(node.parameters?.jc_A ?? 792e6);
                        const jcEps0 = Number(node.parameters?.jc_eps0_dot ?? 1.0);
                        const tMelt = Number(node.parameters?.T_melt ?? 1793.0);
                        const tRoom = Number(node.parameters?.T_room ?? 293.0);
                        const cp = Number(node.parameters?.Cp ?? 477.0);
                        const mgC0 = Number(node.parameters?.mg_c0 ?? 4570.0);
                        const mgS = Number(node.parameters?.mg_s ?? 1.49);
                        if (isNaN(jcA) || jcA < 0) addMessage(node.id, 'error', "Johnson-Cook initial yield (jc_A) must be >= 0.");
                        if (isNaN(jcEps0) || jcEps0 <= 0) addMessage(node.id, 'error', "Johnson-Cook reference strain rate (jc_eps0_dot) must be > 0.");
                        if (isNaN(tMelt) || isNaN(tRoom) || tMelt <= tRoom) addMessage(node.id, 'error', "Melting temperature (T_melt) must be strictly greater than reference temperature (T_room).");
                        if (isNaN(cp) || cp <= 0) addMessage(node.id, 'error', "Specific heat (Cp) must be > 0.");
                        if (isNaN(mgC0) || mgC0 < 0) addMessage(node.id, 'error', "Mie-Grüneisen bulk sound speed (mg_c0) must be >= 0.");
                        if (isNaN(mgS) || mgS < 0) addMessage(node.id, 'error', "Mie-Grüneisen Hugoniot slope (mg_s) must be >= 0.");
                    }
                    if (node.parameters?.enable_heterogeneity) {
                        const wMod = Number(node.parameters?.weibull_modulus ?? 0);
                        if (isNaN(wMod) || wMod <= 0) {
                            addMessage(node.id, 'warning', "Weibull heterogeneity is enabled but weibull_modulus <= 0 (backend will use material-class fallback: 24.0 for metals, 15.0 for foams, 8.0 for concrete/ceramics/geomaterials).");
                        }
                        const wLc = Number(node.parameters?.weibull_corr_length ?? 0);
                        if (isNaN(wLc) || wLc < 0) {
                            addMessage(node.id, 'error', "Weibull correlation length (weibull_corr_length) must be >= 0 m.");
                        }
                    }
                    if (matModel === 'Crushable Foam') {
                        const sigP = Number(node.parameters?.foam_plateau_stress ?? 1.9e6);
                        const epsD = Number(node.parameters?.foam_densification_strain ?? 0.65);
                        if (isNaN(sigP) || sigP <= 0) {
                            addMessage(node.id, 'error', "Foam plateau stress must be greater than 0.");
                        }
                        if (isNaN(epsD) || epsD <= 0 || epsD >= 1.0) {
                            addMessage(node.id, 'error', "Foam densification strain must be in (0.0, 1.0).");
                        }
                    } else if (matModel === 'Johnson-Holmquist JH-2') {
                        const k1 = Number(node.parameters?.jh2_K1 ?? 220.0e9);
                        const sigHel = Number(node.parameters?.jh2_sigma_hel ?? 9.08e9);
                        if (isNaN(k1) || k1 <= 0 || isNaN(sigHel) || sigHel <= 0) {
                            addMessage(node.id, 'error', "JH-2 bulk modulus (K1) and Hugoniot elastic limit (sigma_hel) must be greater than 0.");
                        }
                    } else if (matModel === 'Geological Cap (MAT_025)' || matModel === 'Geological Cap') {
                        const x0 = Number(node.parameters?.cap_X0 ?? 1.0e5);
                        const capR = Number(node.parameters?.cap_R ?? 2.5);
                        const capW = Number(node.parameters?.cap_W ?? 0.20);
                        if (isNaN(x0) || x0 <= 0 || isNaN(capR) || capR <= 0 || isNaN(capW) || capW <= 0) {
                            addMessage(node.id, 'error', "Geological Cap parameters (cap_X0, cap_R, cap_W) must be greater than 0.");
                        }
                    } else if (matModel === 'Hoek-Brown Rock') {
                        const sigCi = Number(node.parameters?.hb_sigma_ci ?? 200.0e6);
                        const gsi = Number(node.parameters?.hb_gsi ?? 90.0);
                        const hbD = Number(node.parameters?.hb_D ?? 0.0);
                        if (isNaN(sigCi) || sigCi <= 0) {
                            addMessage(node.id, 'error', "Hoek-Brown intact rock UCS (hb_sigma_ci) must be greater than 0.");
                        }
                        if (isNaN(gsi) || gsi < 0 || gsi > 100) {
                            addMessage(node.id, 'error', "Hoek-Brown GSI must be between 0 and 100.");
                        }
                        if (isNaN(hbD) || hbD < 0 || hbD > 1) {
                            addMessage(node.id, 'error', "Hoek-Brown disturbance factor (hb_D) must be between 0 and 1.");
                        }
                    } else if (matModel === 'Steinberg-Guinan') {
                        const y0 = Number(node.parameters?.sg_Y0 ?? 0.12e9);
                        const ymax = Number(node.parameters?.sg_Ymax ?? 0.64e9);
                        if (isNaN(y0) || y0 <= 0 || isNaN(ymax) || ymax < y0) {
                            addMessage(node.id, 'error', "Steinberg-Guinan Y0 must be > 0 and Ymax >= Y0.");
                        }
                    }
                }
            }
        }

        if (node.type === 'Charge2D') {
            const shape = node.parameters?.charge_shape || 'Sphere';
            const charge_r = Number(node.parameters?.charge_r ?? 0.0);
            const charge_z = Number(node.parameters?.charge_z ?? 0.1);
            const charge_radius = Number(node.parameters?.charge_radius ?? 0.05);
            const charge_height = Number(node.parameters?.charge_height ?? 0.1);
            const charge_mass = Number(node.parameters?.charge_mass ?? 0.0);

            if (isNaN(charge_r) || charge_r < 0) {
                addMessage(node.id, 'error', "Charge radial coordinate (R) must be non-negative.");
            }
            if (isNaN(charge_z) || charge_z < 0) {
                addMessage(node.id, 'error', "Charge axial coordinate (Z) must be non-negative.");
            }
            if (isNaN(charge_radius) || charge_radius <= 0) {
                addMessage(node.id, 'error', "Charge radius must be greater than 0.");
            }
            if (shape === 'Cylinder') {
                const charge_aspect_ratio = Number(node.parameters?.charge_aspect_ratio ?? 1.0);
                if (isNaN(charge_height) || charge_height <= 0) {
                    addMessage(node.id, 'error', "Charge height must be greater than 0 for cylindrical charges.");
                }
                if (isNaN(charge_aspect_ratio) || charge_aspect_ratio <= 0) {
                    addMessage(node.id, 'error', "Charge aspect ratio must be greater than 0 for cylindrical charges.");
                }
            }
            if (isNaN(charge_mass) || charge_mass <= 0) {
                addMessage(node.id, 'error', "Charge mass must be greater than 0.");
            }
        }

        if (node.type === 'Charge1D') {
            const charge_radius = Number(node.parameters?.charge_radius ?? 0.05);
            const charge_mass = Number(node.parameters?.charge_mass ?? 0.0);
            if (isNaN(charge_radius) || charge_radius <= 0) {
                addMessage(node.id, 'error', "Charge radius must be greater than 0.");
            }
            if (isNaN(charge_mass) || charge_mass <= 0) {
                addMessage(node.id, 'error', "Charge mass must be greater than 0.");
            }
            const mesh1D = state.nodes.find(n => n.type === 'DomainMesh');
            if (mesh1D && charge_radius > 0) {
                const domainRadius = Number(mesh1D.parameters?.domain_radius ?? 1.0);
                const cellSize = Number(mesh1D.parameters?.cell_size ?? 0.001);
                if (domainRadius > 0 && charge_radius >= domainRadius) {
                    addMessage(node.id, 'error', `Charge radius (${charge_radius} m) must be smaller than the 1D Domain Radius (${domainRadius} m).`);
                } else if (cellSize > 0 && (charge_radius / cellSize) < 3) {
                    addMessage(node.id, 'warning', `Charge radius (${charge_radius} m) spans fewer than 3 cells (${(charge_radius / cellSize).toFixed(1)} cells at dx = ${cellSize} m). Refine cell_size for accurate detonation energy release.`);
                }
            }
        }

        if (node.type === 'DetonatorLocation') {
            const detConn = state.connections.find(c => 
                (c.fromNode === node.id && (c.toPort === 'detonator' || c.toPort === 'trigger')) ||
                (c.toNode === node.id && (c.fromPort === 'detonator' || c.fromPort === 'trigger'))
            );
            const det_radius = Number(node.parameters?.detonator_radius !== undefined ? node.parameters.detonator_radius : (node.parameters.explosive_radius ?? 0.001));
            const det_z = Number(node.parameters?.detonator_z !== undefined ? node.parameters.detonator_z : (node.parameters.explosive_z ?? 0.0));
            const det_r = Number(node.parameters?.detonator_r !== undefined ? node.parameters.detonator_r : (node.parameters.explosive_r ?? 0.0));

            if (isNaN(det_radius) || det_radius <= 0) {
                addMessage(node.id, 'error', "Detonator radius must be greater than 0.");
            }

            const targetSolverId = detConn 
                ? (detConn.fromNode === node.id ? detConn.toNode : detConn.fromNode)
                : (node.parameters?.target_domain || '');
            const connectedSolver = targetSolverId ? state.nodes.find(n => n.id === targetSolverId) : null;

            if (!connectedSolver) {
                addMessage(node.id, 'warning', "DetonatorLocation is not connected to a solver domain or explosive charge.");
            } else if (connectedSolver.type === 'CFDSolver2D' || connectedSolver.type === 'MPMDomain2D') {
                const meshConn2D = state.connections.find(c => 
                    (c.toNode === connectedSolver.id && (c.toPort === 'mesh' || c.toPort === 'in')) ||
                    (c.fromNode === connectedSolver.id && (c.fromPort === 'mesh' || c.fromPort === 'in'))
                );
                const meshId = meshConn2D ? (meshConn2D.toNode === connectedSolver.id ? meshConn2D.fromNode : meshConn2D.toNode) : (connectedSolver.parameters?.mesh || '');
                const meshNode = meshId ? state.nodes.find(n => n.id === meshId) : null;
                if (meshNode && isDomainMesh2DNode(meshNode.type)) {
                    const max_r = Number(meshNode.parameters?.max_r ?? 1.0);
                    const max_z = Number(meshNode.parameters?.max_z ?? 1.0);

                    if (det_z < 0 || det_z > max_z) {
                        addMessage(node.id, 'warning', `Detonator position (z = ${det_z}) is outside the mesh domain [0, ${max_z}].`);
                    }
                    if (det_r < 0 || det_r > max_r) {
                        addMessage(node.id, 'warning', `Detonator position (r = ${det_r}) is outside the mesh domain [0, ${max_r}].`);
                    }
                    if (det_radius > max_r) {
                        addMessage(node.id, 'warning', `Detonator radius (${det_radius}) exceeds mesh max R (${max_r}).`);
                    }
                }
            }
        }

        if (node.type === 'DetonatorLocation3D') {
            const detConn = state.connections.find(c => 
                (c.fromNode === node.id && (c.toPort === 'detonator' || c.toPort === 'trigger')) ||
                (c.toNode === node.id && (c.fromPort === 'detonator' || c.fromPort === 'trigger'))
            );
            const detX = Number(node.parameters?.detonator_x ?? 0.5);
            const detY = Number(node.parameters?.detonator_y ?? 0.5);
            const detZ = Number(node.parameters?.detonator_z ?? 0.5);

            // Cross-validation with connected or targeted solver
            const targetSolverId = detConn 
                ? (detConn.fromNode === node.id ? detConn.toNode : detConn.fromNode) 
                : (node.parameters?.target_domain || '');
            const connectedSolver = targetSolverId ? state.nodes.find(n => n.id === targetSolverId) : null;

            if (!connectedSolver) {
                addMessage(node.id, 'warning', "DetonatorLocation3D is not connected to a solver domain or explosive charge. Click to assign target domain.");
            } else if (connectedSolver.type === 'CFDSolver3D' || connectedSolver.type === 'MPMDomain3D' || connectedSolver.type === 'SPHDomain3D' || connectedSolver.type === 'MarineHarbourDomain') {
                const meshConn3D = state.connections.find(c => 
                    (c.toNode === connectedSolver.id && (c.toPort === 'mesh' || c.toPort === 'in')) ||
                    (c.fromNode === connectedSolver.id && (c.fromPort === 'mesh' || c.fromPort === 'in'))
                );
                const meshId = meshConn3D ? (meshConn3D.toNode === connectedSolver.id ? meshConn3D.fromNode : meshConn3D.toNode) : (connectedSolver.parameters?.mesh || '');
                const meshNode = meshId ? state.nodes.find(n => n.id === meshId) : null;
                if (meshNode && isDomainMesh3DNode(meshNode.type)) {
                    const xmin = Number(meshNode.parameters?.xmin ?? 0.0);
                    const xmax = Number(meshNode.parameters?.xmax ?? 1.0);
                    const ymin = Number(meshNode.parameters?.ymin ?? 0.0);
                    const ymax = Number(meshNode.parameters?.ymax ?? 1.0);
                    const zmin = Number(meshNode.parameters?.zmin ?? 0.0);
                    const zmax = Number(meshNode.parameters?.zmax ?? 1.0);

                    if (detX < xmin || detX > xmax) {
                        addMessage(node.id, 'warning', `Detonator position (x = ${detX}) is outside the mesh domain [${xmin}, ${xmax}].`);
                    }
                    if (detY < ymin || detY > ymax) {
                        addMessage(node.id, 'warning', `Detonator position (y = ${detY}) is outside the mesh domain [${ymin}, ${ymax}].`);
                    }
                    if (detZ < zmin || detZ > zmax) {
                        addMessage(node.id, 'warning', `Detonator position (z = ${detZ}) is outside the mesh domain [${zmin}, ${zmax}].`);
                    }
                }
            }
        }

        if (node.type === 'RemapNode' || node.type === 'Remap1DTo2DNode' || node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode') {
            const is2DSource = node.type === 'Remap2DTo3DNode';
            const is3DSource = node.type === 'Remap3DTo3DNode';
            const is3DTarget = node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode';
            const remap_radius = Number(node.parameters?.remap_radius ?? 0.0);
            if (isNaN(remap_radius) || remap_radius < 0) {
                addMessage(node.id, 'error', "Remap radius must be >= 0 (0 = full upstream domain).");
            }

            const globalSM = (typeof window !== 'undefined' && (window as any).stateManager) ? (window as any).stateManager : null;
            const allModels: any[] = globalSM?.getAllModels?.() || [];
            const owningModel = allModels.find((m: any) => Array.isArray(m.nodes) && m.nodes.some((n: any) => n.id === node.id));
            const matchesUpstream = (n: any) => is3DSource ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2DSource ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver');

            // Self-reference / cycle check
            if (node.parameters?.source_model_id && owningModel && node.parameters.source_model_id === owningModel.id) {
                addMessage(node.id, 'error', "Remap node cannot reference its own model as the upstream source.");
            }

            let upstreamModel: any = null;
            let hasValidUpstream = false;

            if (node.parameters?.source_model_id && globalSM) {
                const src = allModels.find((m: any) => m.id === node.parameters.source_model_id);
                if (src && (!owningModel || src.id !== owningModel.id) && src.nodes.some(matchesUpstream)) {
                    upstreamModel = src;
                    hasValidUpstream = true;
                }
            }

            if (!hasValidUpstream && globalSM) {
                const ws = globalSM.getActiveWorkspace?.();
                if (ws && ws.connections) {
                    const wsConn = ws.connections.find((c: any) => c.toNode === node.id);
                    if (wsConn) {
                        const fromModel = allModels.find((m: any) => m.nodes.some((n: any) => n.id === wsConn.fromNode));
                        if (fromModel && (!owningModel || fromModel.id !== owningModel.id) && fromModel.nodes.some(matchesUpstream)) {
                            upstreamModel = fromModel;
                            hasValidUpstream = true;
                        }
                    }
                }
            }

            if (!hasValidUpstream) {
                const inConn = state.connections.find(c => c.toNode === node.id && c.toPort === 'in');
                if (inConn) {
                    const fromNode = state.nodes.find(n => n.id === inConn.fromNode);
                    if (fromNode && matchesUpstream(fromNode)) {
                        hasValidUpstream = true;
                    }
                }
            }

            if (!hasValidUpstream) {
                addMessage(node.id, 'error', is3DSource
                    ? "Remap 3D->3D node has no upstream source specified. Select a 3D Source Model in the Inspector or Pipeline Browser."
                    : (is2DSource
                        ? "Remap 2D->3D node has no upstream source specified. Select a 2D Source Model in the Inspector or Pipeline Browser."
                        : "Remap node has no upstream 1D source specified. Select a 1D Source Model in the Inspector or Pipeline Browser."));
            } else if (!is2DSource && !is3DSource && upstreamModel) {
                const upMesh = upstreamModel.nodes.find((n: any) => n.type === 'DomainMesh');
                const upCharge = upstreamModel.nodes.find((n: any) => n.type === 'Charge1D');
                const upRadius = Number(upMesh?.parameters?.domain_radius ?? 0);
                const upChargeR = Number(upCharge?.parameters?.charge_radius ?? 0);
                if (remap_radius > 0 && upRadius > 0 && remap_radius > upRadius) {
                    addMessage(node.id, 'warning', `Remap radius (${remap_radius} m) exceeds upstream 1D Domain Radius (${upRadius} m); mapping will clamp to ${upRadius} m.`);
                }
                if (remap_radius > 0 && upChargeR > 0 && remap_radius <= upChargeR) {
                    addMessage(node.id, 'warning', `Remap radius (${remap_radius} m) is <= upstream Charge1D radius (${upChargeR} m), clipping part of the explosive core.`);
                }
            }

            // Target solver & burst coordinate validation
            const remapConn = state.connections.find(c =>
                (c.fromNode === node.id && (c.toPort === 'remap' || c.fromPort === 'remap' || c.fromPort === 'remap_out' || c.fromPort === 'out')) ||
                (c.toNode === node.id && c.fromPort === 'remap')
            );
            const targetSolverId = remapConn
                ? (remapConn.fromNode === node.id ? remapConn.toNode : remapConn.fromNode)
                : (node.parameters?.target_solver || '');
            const connectedSolver = targetSolverId
                ? state.nodes.find(n => n.id === targetSolverId)
                : state.nodes.find(n => is3DTarget ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : n.type === 'CFDSolver2D');

            if (!remapConn && !node.parameters?.target_solver) {
                addMessage(node.id, 'warning', "Remap node is not explicitly wired to a target solver's 'remap' port.");
            }

            if (connectedSolver) {
                const expectedMode = is3DSource ? 'From3D' : (is2DSource ? 'From2D' : 'From1D');
                if ((connectedSolver.type === 'CFDSolver2D' || connectedSolver.type === 'CFDSolver3D') &&
                    connectedSolver.parameters?.init_mode &&
                    connectedSolver.parameters.init_mode !== expectedMode) {
                    addMessage(node.id, 'warning', `Connected solver init_mode is '${connectedSolver.parameters.init_mode}'; serialization will override to '${expectedMode}'.`);
                }

                if (is3DTarget) {
                    const bx = Number(node.parameters?.explosive_x ?? 0.5);
                    const by = Number(node.parameters?.explosive_y ?? 0.5);
                    const bz = Number(node.parameters?.explosive_z ?? 0.5);
                    if (isNaN(bx) || isNaN(by) || isNaN(bz)) {
                        addMessage(node.id, 'error', "Remap 3D burst coordinates (explosive_x, explosive_y, explosive_z) must be numeric.");
                    }
                    const meshConn3D = state.connections.find(c => c.toNode === connectedSolver.id && c.toPort === 'mesh');
                    const meshNode = meshConn3D
                        ? state.nodes.find(n => n.id === meshConn3D.fromNode)
                        : state.nodes.find(n => isDomainMesh3DNode(n.type));
                    if (meshNode && isDomainMesh3DNode(meshNode.type)) {
                        const xmin = Number(meshNode.parameters?.xmin ?? 0.0);
                        const xmax = Number(meshNode.parameters?.xmax ?? 1.0);
                        const ymin = Number(meshNode.parameters?.ymin ?? 0.0);
                        const ymax = Number(meshNode.parameters?.ymax ?? 1.0);
                        const zmin = Number(meshNode.parameters?.zmin ?? 0.0);
                        const zmax = Number(meshNode.parameters?.zmax ?? 1.0);
                        if (bx < xmin || bx > xmax || by < ymin || by > ymax || bz < zmin || bz > zmax) {
                            addMessage(node.id, 'warning', `Burst origin (${bx}, ${by}, ${bz}) lies outside 3D mesh bounds [${xmin}..${xmax}] × [${ymin}..${ymax}] × [${zmin}..${zmax}].`);
                        }
                        if (remap_radius > 0) {
                            const maxSpan = Math.max(Math.abs(xmax - xmin), Math.abs(ymax - ymin), Math.abs(zmax - zmin));
                            if (remap_radius > maxSpan * Math.sqrt(3.0)) {
                                addMessage(node.id, 'warning', `Remap radius (${remap_radius} m) exceeds full 3D domain diagonal.`);
                            }
                        }
                    }
                } else {
                    const br = Number(node.parameters?.explosive_r ?? 0.0);
                    const bz = Number(node.parameters?.explosive_z ?? 0.1);
                    if (isNaN(br) || isNaN(bz)) {
                        addMessage(node.id, 'error', "Remap 2D burst coordinates (explosive_r, explosive_z) must be numeric.");
                    } else if (br !== 0) {
                        addMessage(node.id, 'warning', `explosive_r = ${br} m (> 0) places the burst off the r = 0 symmetry axis (toroidal ring source). Set explosive_r = 0 for a spherical point burst on-axis.`);
                    }
                    const meshConn2D = state.connections.find(c => c.toNode === connectedSolver.id && c.toPort === 'mesh');
                    const meshNode = meshConn2D
                        ? state.nodes.find(n => n.id === meshConn2D.fromNode)
                        : state.nodes.find(n => isDomainMesh2DNode(n.type));
                    if (meshNode && isDomainMesh2DNode(meshNode.type)) {
                        const minR = Number(meshNode.parameters?.min_r ?? 0.0);
                        const maxR = Number(meshNode.parameters?.max_r ?? 1.0);
                        const minZ = Number(meshNode.parameters?.min_z ?? 0.0);
                        const maxZ = Number(meshNode.parameters?.max_z ?? 1.0);
                        if (br < minR || br > maxR || bz < minZ || bz > maxZ) {
                            addMessage(node.id, 'warning', `Burst origin (r = ${br}, z = ${bz}) lies outside 2D mesh bounds [${minR}..${maxR}] × [${minZ}..${maxZ}].`);
                        }
                    }
                }
            }
        }

        if (node.type === 'Charge3D') {
            const shape = node.parameters?.charge_shape || 'Sphere';
            const cx = Number(node.parameters?.charge_x ?? 0.5);
            const cy = Number(node.parameters?.charge_y ?? 0.5);
            const cz = Number(node.parameters?.charge_z ?? 0.5);
            const charge_radius = Number(node.parameters?.charge_radius ?? 0.1);
            const charge_lx = Number(node.parameters?.charge_lx ?? 0.2);
            const charge_ly = Number(node.parameters?.charge_ly ?? 0.2);
            const charge_lz = Number(node.parameters?.charge_lz ?? 0.2);
            const charge_mass = Number(node.parameters?.charge_mass ?? 0.0);

            const rot_x = Number(node.parameters?.charge_rot_x ?? 0.0);
            const rot_y = Number(node.parameters?.charge_rot_y ?? 0.0);
            const rot_z = Number(node.parameters?.charge_rot_z ?? 0.0);

            if (isNaN(cx) || isNaN(cy) || isNaN(cz)) {
                addMessage(node.id, 'error', "Charge coordinates must be numeric.");
            }
            if (isNaN(rot_x) || isNaN(rot_y) || isNaN(rot_z)) {
                addMessage(node.id, 'error', "Charge rotation angles must be numeric.");
            }
            const ppc = Number(node.parameters?.ppc ?? 64);
            if (isNaN(ppc) || ppc < 1) {
                addMessage(node.id, 'error', "Charge PPC must be an integer >= 1.");
            }
            if (shape === 'Sphere' && (isNaN(charge_radius) || charge_radius <= 0)) {
                addMessage(node.id, 'error', "Charge radius must be greater than 0 for spherical charges.");
            }
            if (shape === 'Block' && (isNaN(charge_lx) || charge_lx <= 0 || isNaN(charge_ly) || charge_ly <= 0 || isNaN(charge_lz) || charge_lz <= 0)) {
                addMessage(node.id, 'error', "Block dimensions LX, LY, LZ must be greater than 0.");
            }
            if (shape === 'Cylinder') {
                const ch = Number(node.parameters?.charge_height);
                const ar = Number(node.parameters?.charge_aspect_ratio ?? 1.0);
                if (isNaN(charge_radius) || charge_radius <= 0 || isNaN(ch) || ch <= 0 || isNaN(ar) || ar <= 0) {
                    addMessage(node.id, 'error', "Cylinder radius, height, and aspect ratio must be greater than 0.");
                }
            }
            if (isNaN(charge_mass) || charge_mass <= 0) {
                addMessage(node.id, 'error', "Charge mass must be greater than 0.");
            }

            // Cross-validation with connected mesh
            const chargeConn = state.connections.find(c => 
                (c.fromNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive' || c.toPort === 'out' || c.toPort === 'in')) ||
                (c.toNode === node.id && (c.fromPort === 'charge' || c.fromPort === 'explosive' || c.fromPort === 'out' || c.fromPort === 'in'))
            );
            const targetSolverId = chargeConn 
                ? (chargeConn.fromNode === node.id ? chargeConn.toNode : chargeConn.fromNode)
                : (node.parameters?.target_domain || '');
            if (targetSolverId) {
                const connectedSolver = state.nodes.find(n => n.id === targetSolverId);
                if (connectedSolver && (connectedSolver.type === 'CFDSolver3D' || connectedSolver.type === 'MarineHarbourDomain' || connectedSolver.type === 'MPMDomain3D' || connectedSolver.type === 'SPHDomain3D')) {
                    const meshConn3D = state.connections.find(c => 
                        (c.toNode === connectedSolver.id && (c.toPort === 'mesh' || c.toPort === 'in')) ||
                        (c.fromNode === connectedSolver.id && (c.fromPort === 'mesh' || c.fromPort === 'in'))
                    );
                    const meshId = meshConn3D ? (meshConn3D.toNode === connectedSolver.id ? meshConn3D.fromNode : meshConn3D.toNode) : (connectedSolver.parameters?.mesh || '');
                    const meshNode = meshId ? state.nodes.find(n => n.id === meshId) : null;
                    if (meshNode && isDomainMesh3DNode(meshNode.type)) {
                        const xmin = Number(meshNode.parameters?.xmin ?? 0.0);
                        const xmax = Number(meshNode.parameters?.xmax ?? 1.0);
                        const ymin = Number(meshNode.parameters?.ymin ?? 0.0);
                        const ymax = Number(meshNode.parameters?.ymax ?? 1.0);
                        const zmin = Number(meshNode.parameters?.zmin ?? 0.0);
                        const zmax = Number(meshNode.parameters?.zmax ?? 1.0);

                        if (cx < xmin || cx > xmax || cy < ymin || cy > ymax || cz < zmin || cz > zmax) {
                            addMessage(node.id, 'warning', `Charge center (${cx}, ${cy}, ${cz}) is outside the mesh domain.`);
                        }
                    }
                }
            }
        }

        if (node.type === 'VirtualGauges') {
            const gauges = node.parameters?.gauges || [];

            // Resolve connected solver in either wire direction or via model fallback
            const conn = state.connections.find(c => c.toNode === node.id || c.fromNode === node.id);
            const otherId = conn ? (conn.toNode === node.id ? conn.fromNode : conn.toNode) : '';
            const fromNode = otherId
                ? state.nodes.find(n => n.id === otherId)
                : state.nodes.find(n =>
                    n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain' ||
                    n.type === 'CFDSolver2D' || n.type === 'CFDSolver'
                );

            if (fromNode) {
                if (fromNode.type === 'CFDSolver3D' || fromNode.type === 'MarineHarbourDomain' || fromNode.type === 'FSICoupler3D' || fromNode.type === 'FEMFSICoupler3D' || fromNode.type === 'MPMDomain3D' || fromNode.type === 'SPHDomain3D') {
                    const meshConn3D = state.connections.find(c => c.toNode === fromNode.id && c.toPort === 'mesh');
                    const meshNode = meshConn3D
                        ? state.nodes.find(n => n.id === meshConn3D.fromNode)
                        : state.nodes.find(n => isDomainMesh3DNode(n.type));
                    if (meshNode && isDomainMesh3DNode(meshNode.type)) {
                        const xmin = Number(meshNode.parameters?.xmin ?? 0.0);
                        const xmax = Number(meshNode.parameters?.xmax ?? 1.0);
                        const ymin = Number(meshNode.parameters?.ymin ?? 0.0);
                        const ymax = Number(meshNode.parameters?.ymax ?? 1.0);
                        const zmin = Number(meshNode.parameters?.zmin ?? 0.0);
                        const zmax = Number(meshNode.parameters?.zmax ?? 1.0);

                        gauges.forEach((g: any) => {
                            const gx = Number(g.x ?? 0.5);
                            const gy = Number(g.y ?? 0.5);
                            const gz = Number(g.z ?? 0.5);
                            const name = g.name || g.id || "Unnamed";

                            if (gx < xmin || gx > xmax) {
                                addMessage(node.id, 'warning', `Gauge "${name}" position (x = ${gx}) is outside the mesh domain [${xmin}, ${xmax}].`);
                            }
                            if (gy < ymin || gy > ymax) {
                                addMessage(node.id, 'warning', `Gauge "${name}" position (y = ${gy}) is outside the mesh domain [${ymin}, ${ymax}].`);
                            }
                            if (gz < zmin || gz > zmax) {
                                addMessage(node.id, 'warning', `Gauge "${name}" position (z = ${gz}) is outside the mesh domain [${zmin}, ${zmax}].`);
                            }
                        });
                    }
                } else if (fromNode.type === 'CFDSolver2D' || fromNode.type === 'FSICoupler2D' || fromNode.type === 'MPMDomain2D') {
                    const meshConn2D = state.connections.find(c => c.toNode === fromNode.id && c.toPort === 'mesh');
                    const meshNode = meshConn2D
                        ? state.nodes.find(n => n.id === meshConn2D.fromNode)
                        : state.nodes.find(n => isDomainMesh2DNode(n.type));
                    if (meshNode && isDomainMesh2DNode(meshNode.type)) {
                        const minR = Number(meshNode.parameters?.min_r ?? 0.0);
                        const maxR = Number(meshNode.parameters?.max_r ?? 1.0);
                        const minZ = Number(meshNode.parameters?.min_z ?? 0.0);
                        const maxZ = Number(meshNode.parameters?.max_z ?? 1.0);

                        gauges.forEach((g: any) => {
                            const gr = Number(g.r ?? g.x ?? 0.1);
                            const gz = Number(g.z ?? g.y ?? 0.0);
                            const name = g.name || g.id || "Unnamed";

                            if (gr < minR || gr > maxR) {
                                addMessage(node.id, 'warning', `Gauge "${name}" position (r = ${gr}) is outside the mesh domain [${minR}, ${maxR}].`);
                            }
                            if (gz < minZ || gz > maxZ) {
                                addMessage(node.id, 'warning', `Gauge "${name}" position (z = ${gz}) is outside the mesh domain [${minZ}, ${maxZ}].`);
                            }
                        });
                    }
                } else if (fromNode.type === 'CFDSolver') {
                    const meshNode = state.nodes.find(n => n.type === 'DomainMesh');
                    if (meshNode) {
                        const radius = Number(meshNode.parameters?.domain_radius ?? 1.0);
                        gauges.forEach((g: any) => {
                            const gr = Number(g.r ?? g.x ?? 0.1);
                            const name = g.name || g.id || "Unnamed";

                            if (gr < 0 || gr > radius) {
                                addMessage(node.id, 'warning', `Gauge "${name}" position (r = ${gr}) is outside the 1D mesh domain [0, ${radius}].`);
                            }
                        });
                    }
                }
            }
        }

        if (node.type === 'TelemetryContour') {
            const connList = state.connections.filter(c => c.toNode === node.id);
            if (connList.length === 0) {
                addMessage(node.id, 'warning', "Not connected to any 2D CFD Solver, MPM Domain, or FSI Coupler. No data will be received.");
            } else {
                connList.forEach(conn => {
                    const fromNode = state.nodes.find(n => n.id === conn.fromNode);
                    if (!fromNode || (fromNode.type !== 'CFDSolver2D' && fromNode.type !== 'MPMDomain2D' && fromNode.type !== 'FSICoupler2D')) {
                        const connKey = `${conn.fromNode}:${conn.fromPort}->${conn.toNode}:${conn.toPort}`;
                        flawedConnections.set(connKey, "TelemetryContour requires a 2D CFD Solver, 2D MPM Domain, or FSI Coupler 2D source.");
                        addMessage(node.id, 'error', "TelemetryContour requires a 2D CFD Solver, 2D MPM Domain, or FSI Coupler 2D source.");
                    }
                });
            }
        } else if (node.type === 'TelemetryText') {
            const connList = state.connections.filter(c => c.toNode === node.id);
            if (connList.length === 0) {
                addMessage(node.id, 'warning', "Not connected to any solver. No data will be received.");
            } else {
                connList.forEach(conn => {
                    const fromNode = state.nodes.find(n => n.id === conn.fromNode);
                    const solverTypes = ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MPMDomain2D', 'MPMDomain3D', 'SPHDomain3D', 'FSICoupler2D', 'FSICoupler3D', 'FEMDomain3D', 'FEMFSICoupler3D', 'MarineHarbourDomain'];
                    if (!fromNode || !solverTypes.includes(fromNode.type)) {
                        const connKey = `${conn.fromNode}:${conn.fromPort}->${conn.toNode}:${conn.toPort}`;
                        flawedConnections.set(connKey, "TelemetryText must be connected to a solver or coupler source.");
                        addMessage(node.id, 'error', "TelemetryText must be connected to a solver or coupler source.");
                    }
                });
            }
        } else if (node.type === 'TelemetryGraph' || node.type === 'VTKOutput' || node.type === 'VirtualGauges' || node.type === 'Telemetry3DViewport') {
            const conn = state.connections.find(c => c.toNode === node.id && c.toPort === 'in');
            if (!conn) {
                addMessage(node.id, 'warning', `Not connected to any solver. No data will be received.`);
            } else {
                const fromNode = state.nodes.find(n => n.id === conn.fromNode);
                if (node.type === 'Telemetry3DViewport') {
                    if (!fromNode || (fromNode.type !== 'CFDSolver3D' && fromNode.type !== 'MPMDomain3D' && fromNode.type !== 'SPHDomain3D' && fromNode.type !== 'FSICoupler3D' && fromNode.type !== 'FEMDomain3D' && fromNode.type !== 'FEMFSICoupler3D' && fromNode.type !== 'MarineHarbourDomain')) {
                        const connKey = `${conn.fromNode}:${conn.fromPort}->${conn.toNode}:${conn.toPort}`;
                        flawedConnections.set(connKey, `${node.type} requires a 3D Solver or Coupler source.`);
                        addMessage(node.id, 'error', `${node.type} requires a 3D Solver or Coupler source.`);
                    }
                } else if (node.type === 'TelemetryGraph' || node.type === 'VirtualGauges') {
                    if (!fromNode || (fromNode.type !== 'CFDSolver' && fromNode.type !== 'CFDSolver2D' && fromNode.type !== 'CFDSolver3D' && fromNode.type !== 'MPMDomain2D' && fromNode.type !== 'MPMDomain3D' && fromNode.type !== 'SPHDomain3D' && fromNode.type !== 'FSICoupler2D' && fromNode.type !== 'FSICoupler3D' && fromNode.type !== 'FEMDomain3D' && fromNode.type !== 'FEMFSICoupler3D' && fromNode.type !== 'MarineHarbourDomain')) {
                        const connKey = `${conn.fromNode}:${conn.fromPort}->${conn.toNode}:${conn.toPort}`;
                        flawedConnections.set(connKey, `${node.type} must be connected to a solver.`);
                        addMessage(node.id, 'error', `${node.type} must be connected to a solver.`);
                    }
                } else {
                    if (!fromNode || (fromNode.type !== 'CFDSolver' && fromNode.type !== 'CFDSolver2D' && fromNode.type !== 'CFDSolver3D' && fromNode.type !== 'MPMDomain2D' && fromNode.type !== 'MPMDomain3D' && fromNode.type !== 'SPHDomain3D' && fromNode.type !== 'FSICoupler2D' && fromNode.type !== 'FSICoupler3D' && fromNode.type !== 'FEMDomain3D' && fromNode.type !== 'FEMFSICoupler3D' && fromNode.type !== 'MarineHarbourDomain')) {
                        const connKey = `${conn.fromNode}:${conn.fromPort}->${conn.toNode}:${conn.toPort}`;
                        flawedConnections.set(connKey, "Telemetry/Output must be connected to a solver.");
                        addMessage(node.id, 'error', "Telemetry/Output must be connected to a solver.");
                    }
                }
            }
        }
    });

    // DomainMesh3D / SparseDomainMesh3D validation
    state.nodes.filter(n => isDomainMesh3DNode(n.type)).forEach(mesh3D => {
        const cellSize = Number(mesh3D.parameters?.cell_size || 0.01);
        const xmin = Number(mesh3D.parameters?.xmin ?? 0.0);
        const xmax = Number(mesh3D.parameters?.xmax ?? 1.0);
        const ymin = Number(mesh3D.parameters?.ymin ?? 0.0);
        const ymax = Number(mesh3D.parameters?.ymax ?? 1.0);
        const zmin = Number(mesh3D.parameters?.zmin ?? 0.0);
        const zmax = Number(mesh3D.parameters?.zmax ?? 1.0);
        const dimX = xmax - xmin;
        const dimY = ymax - ymin;
        const dimZ = zmax - zmin;

        if (isNaN(cellSize) || cellSize <= 0) {
            addMessage(mesh3D.id, 'error', "Mesh Cell Size must be greater than 0.");
        }
        if (isNaN(dimX) || dimX <= 0) {
            addMessage(mesh3D.id, 'error', "Mesh dimension X (xmax - xmin) must be greater than 0.");
        }
        if (isNaN(dimY) || dimY <= 0) {
            addMessage(mesh3D.id, 'error', "Mesh dimension Y (ymax - ymin) must be greater than 0.");
        }
        if (cellSize >= dimX || cellSize >= dimY || cellSize >= dimZ) {
            addMessage(mesh3D.id, 'error', "Mesh Cell Size must be smaller than domain dimensions.");
        }
    });





    // Generic validation check for missing/not-provided parameters
    const connectionAndSystemKeys = new Set([
        'output_dir', 'vtk_dir', 'gauges', 'slices', 'stl_file', 'geometry_hash', 'primitives', 'k_file',
        'ambient_air_material', 'explosive_charge', 'target_domain', 'ambient_air_target', 'source_model_id',
        'target_solver', 'remap', 'material', 'external_file_path', 'connected_detonators', 'seawater_material'
    ]);
    state.nodes.forEach(node => {
        if (node.parameters) {
            for (const [key, value] of Object.entries(node.parameters)) {
                if (connectionAndSystemKeys.has(key)) {
                    continue;
                }
                if (!isParameterRelevant(node, key)) {
                    continue;
                }
                if (value === undefined || value === null || value === "" || (typeof value === 'number' && isNaN(value))) {
                    addMessage(node.id, 'warning', `Parameter '${key.replace(/_/g, ' ').toUpperCase()}' is not provided.`);
                }
            }
        }
        const memEst = estimateNodeMemory(node, state);
        if (memEst.riskLevel === 'CRITICAL') {
            addMessage(node.id, 'warning', `Critical memory footprint (${memEst.summaryText}). Pre-flight validation will enforce safe allocation check.`);
        }
    });

    // Extract any messages from errored/warned nodes to global list
    state.nodes.forEach(node => {
        const status = nodeStatus[node.id];
        if (status && status.state !== 'valid') {
            status.messages.forEach(msg => {
                const itemSeverity = msgSeverityMap.get(`${node.id}:::${msg}`) || status.state;
                const prefix = itemSeverity === 'error' ? 'Error' : 'Warning';
                globalWarnings.push(`[${node.type} "${node.id}"] ${prefix}: ${msg}`);
            });
        }
    });

    return { nodeStatus, flawedConnections, globalWarnings };
}
