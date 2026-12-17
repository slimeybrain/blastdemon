export type NodeType = 'DomainMesh' | 'Material' | 'Charge1D' | 'Charge2D' | 'ThePainter' | 'CFDSolver' | 'TelemetryText' | 'TelemetryGraph' | 'DomainMesh2D' | 'SparseDomainMesh2D' | 'DetonatorLocation' | 'TriggerLocation' | 'RemapNode' | 'Remap1DTo2DNode' | 'Remap1DTo3DNode' | 'Remap2DTo3DNode' | 'Remap3DTo3DNode' | 'CFDSolver2D' | 'TelemetryContour' | 'VTKOutput' | 'HardwareConfig' | 'VirtualGauges' | 'VirtualGauges3D' | 'DomainMesh3D' | 'SparseDomainMesh3D' | 'Charge3D' | 'CFDSolver3D' | 'Telemetry3DViewport' | 'DetonatorLocation3D' | 'TriggerLocation3D' | 'STLGeometry' | 'PrimitiveGeometry3D' | 'Obstacle3D' | 'Obstacle' | 'MPMDomain2D' | 'MPMObject2D' | 'FSICoupler2D' | 'MPMDomain3D' | 'MPMObject3D' | 'MPMContactCoupler3D' | 'FSICoupler3D' | 'FEMDomain3D' | 'FEMObject3D' | 'FEMBeam3D' | 'FEMRebar3D' | 'LSDynaImporter3D' | 'FEMFSICoupler3D' | 'MarineHarbourDomain' | 'SPHDomain3D' | 'SPHObject3D';

export function isDomainMesh3DNode(type?: string | null): boolean {
    return type === 'DomainMesh3D' || type === 'SparseDomainMesh3D';
}

export function isDomainMesh2DNode(type?: string | null): boolean {
    return type === 'DomainMesh2D' || type === 'SparseDomainMesh2D';
}

export function isRemapNodeType(type?: string | null): boolean {
    return type === 'RemapNode' || type === 'Remap1DTo2DNode' || type === 'Remap1DTo3DNode' || type === 'Remap2DTo3DNode' || type === 'Remap3DTo3DNode';
}

export function isParticleDomain3DNode(type?: string | null): boolean {
    return type === 'MPMDomain3D' || type === 'SPHDomain3D';
}

export function isParticleObject3DNode(type?: string | null): boolean {
    return type === 'MPMObject3D' || type === 'SPHObject3D';
}

export type ParticleSolverMode = 'mpm' | 'sph';

/**
 * Returns true when the given model node list is operating in 3D γ-SPH mode
 * (an `SPHDomain3D` is present, or an `SPHObject3D` is present without an `MPMDomain3D`).
 */
export function isModelSphContext(
    nodes?: ReadonlyArray<{ type?: string | null }> | null
): boolean {
    if (!nodes || nodes.length === 0) return false;
    if (nodes.some(n => n.type === 'SPHDomain3D')) return true;
    return nodes.some(n => n.type === 'SPHObject3D') && !nodes.some(n => n.type === 'MPMDomain3D');
}

/**
 * Resolves the active particle solver mode (`'sph'` vs `'mpm'`) for a specific node
 * or model-wide UI widget, taking explicit node types, direct domain connections,
 * and model-level domain presence into account.
 */
export function resolveParticleSolverMode(
    nodes?: ReadonlyArray<{ id?: string; type?: string | null }> | null,
    node?: { id?: string; type?: string | null } | null,
    connections?: ReadonlyArray<{ fromNode: string; toNode: string }> | null
): ParticleSolverMode {
    if (node) {
        if (node.type === 'SPHDomain3D' || node.type === 'SPHObject3D') return 'sph';
        if (node.type === 'MPMDomain3D' || node.type === 'MPMDomain2D' || node.type === 'MPMObject2D') return 'mpm';
        if (node.type === 'MPMObject3D' && node.id && nodes && connections) {
            for (const c of connections) {
                if (c.fromNode === node.id) {
                    const target = nodes.find(n => n.id === c.toNode);
                    if (target?.type === 'SPHDomain3D') return 'sph';
                    if (target?.type === 'MPMDomain3D' || target?.type === 'MPMContactCoupler3D') return 'mpm';
                }
            }
        }
    }
    return isModelSphContext(nodes) ? 'sph' : 'mpm';
}

export function getParticleSolverLabel(mode: ParticleSolverMode): 'γ-SPH' | 'MPM' {
    return mode === 'sph' ? 'γ-SPH' : 'MPM';
}


export interface Port {
    id: string;
    label: string;
}

export interface Node {
    id: string;
    type: NodeType;
    x: number;
    y: number;
    width?: number;
    height?: number;
    displayMode?: 'compact' | 'normal' | 'expanded' | 'full-panel';
    parameters: Record<string, any>;
    inputs: Port[];
    outputs: Port[];
    orientation?: 'HORIZ' | 'VERT';
}

export interface Connection {
    fromNode: string;
    fromPort: string;
    toNode: string;
    toPort: string;
}

export type SimulationStatus = 'UNINITIALIZED' | 'INITIALIZED' | 'RUNNING' | 'PAUSED' | 'TERMINATED' | 'ERROR' | 'INCOMPLETE';

export type LayoutDirection = 'horizontal' | 'vertical';
export type PanelType = 'MENU_BAR' | 'OUTLINER' | 'NODE_GRAPH' | 'PROPERTIES' | 'TELEMETRY_GRAPH' | 'TELEMETRY_TEXT' | 'NODE_VIEWER' | 'EXECUTION_MANAGER' | 'RESOURCE_MANAGER' | 'TELEMETRY_CONTOUR' | 'TELEMETRY_3D' | 'COMPARE_MODELS' | 'PIPELINE_BROWSER' | 'PROPERTY_GRID' | 'VIEWPORT' | 'TRANSPORT_BAR' | 'CLUSTER_MANAGER' | 'MULTI_VIEW_STAGE' | 'VV_MANUAL';

export interface SplitNode {
    type: 'split';
    id: string;
    direction: LayoutDirection;
    ratio: number; // e.g., 0.5 means 50/50 split
    firstChild: LayoutNode;
    secondChild: LayoutNode;
}

export interface PanelNode {
    type: 'panel';
    id: string;
    panelType: PanelType;
    targetNodeId?: string | null; // Used if displaying a specific Node's data
    options?: Record<string, any>;
}

export type LayoutNode = SplitNode | PanelNode;

export interface SimulationState {
    nodes: Node[];
    connections: Connection[];
    layout: LayoutNode;
    refresh_rate?: number;
}

export interface ModelViewCamera {
    pitch: number;
    yaw: number;
    distance: number;
    target: [number, number, number];
    usePerspective?: boolean;
    fov?: number;
}

export interface ModelViewSlice {
    axis: 'xy' | 'yz' | 'xz';
    offset: number;
    quantity: string;
    colormap?: string;
    opacity?: number;
    enabled: boolean;
    stride?: number;
}

export interface ModelViewToggles {
    show_grid?: boolean;
    show_grid_box?: boolean;
    cell_edges?: boolean;
    show_stl?: boolean;
    stl_opacity?: number;
    show_obstacles?: boolean;
    obstacles_opacity?: number;
    refresh_rate?: number;
    fps?: number;
}

export interface ModelViewConfig {
    id: string;
    name: string;
    camera?: ModelViewCamera;
    slices?: ModelViewSlice[];
    toggles?: ModelViewToggles;
    quantityColormaps?: Record<string, string>;
}

export interface ViewportPaneOption {
    index: number;
    viewType: '3D_VIEWPORT' | '2D_CONTOUR' | '1D_CHART' | 'GAUGE_CHART' | 'RESOURCE_MONITOR';
    modelId?: string | null;
    viewId?: string | null;
    overrides?: Record<string, any>;
}
export type MultiViewStagePaneOption = ViewportPaneOption;

export type StageThemeId =
    | 'lab-white'
    | 'engineering-silver'
    | 'cad-bone'
    | 'ice-fog'
    | 'neutral-gray'
    | 'studio-slate'
    | 'midnight-navy'
    | 'technical-blueprint'
    | 'graphite-studio'
    | 'obsidian-dark';

export interface StageThemeConfig {
    id: StageThemeId;
    label: string;
    icon: string;
    group: 'light' | 'dark';
    clearColor: { r: number; g: number; b: number };
}

export const STAGE_THEMES: StageThemeConfig[] = [
    // --- Lighter Background Themes (High contrast for particles, stress fields & meshes) ---
    { id: 'lab-white', label: 'Lab Pure White', icon: '🔬', group: 'light', clearColor: { r: 0.985, g: 0.985, b: 0.99 } },
    { id: 'engineering-silver', label: 'Engineering Silver', icon: '⚙️', group: 'light', clearColor: { r: 0.885, g: 0.90, b: 0.93 } },
    { id: 'cad-bone', label: 'CAD Drafting Bone', icon: '📜', group: 'light', clearColor: { r: 0.93, g: 0.915, b: 0.875 } },
    { id: 'ice-fog', label: 'Polar Ice Fog', icon: '❄️', group: 'light', clearColor: { r: 0.88, g: 0.925, b: 0.965 } },
    { id: 'neutral-gray', label: 'Neutral Gray (Mid)', icon: '🌫️', group: 'light', clearColor: { r: 0.48, g: 0.52, b: 0.57 } },

    // --- Dark Studio Themes ---
    { id: 'studio-slate', label: 'Studio Slate', icon: '🎨', group: 'dark', clearColor: { r: 0.082, g: 0.098, b: 0.133 } },
    { id: 'midnight-navy', label: 'Midnight Navy', icon: '🌌', group: 'dark', clearColor: { r: 0.055, g: 0.082, b: 0.137 } },
    { id: 'technical-blueprint', label: 'Technical Blueprint', icon: '📐', group: 'dark', clearColor: { r: 0.043, g: 0.094, b: 0.141 } },
    { id: 'graphite-studio', label: 'Graphite Studio', icon: '🌑', group: 'dark', clearColor: { r: 0.094, g: 0.102, b: 0.114 } },
    { id: 'obsidian-dark', label: 'Obsidian Minimal', icon: '⬛', group: 'dark', clearColor: { r: 0.045, g: 0.048, b: 0.055 } },
];

export interface ViewportOptions {
    preset?: '1x1' | '1x2' | '2x1' | '2x2';
    panes?: ViewportPaneOption[];
    backgroundTheme?: StageThemeId;
    showStudioGrid?: boolean;
    splitRatioX?: number;
    splitRatioY?: number;
}
export type MultiViewStageOptions = ViewportOptions;

export interface Model {
    id: string;
    name: string;
    filename: string | null;
    nodes: Node[];
    connections: Connection[];
    views?: ModelViewConfig[];
    activeViewId?: string | null;
    refresh_rate?: number;
    fps?: number;
    /** Data-model version gating one-time load migrations (see transfer-scheme.ts MODEL_SCHEMA_VERSION). */
    schema_version?: number;
}

export interface Workspace {
    id: string;
    name: string;
    modelIds: string[];
    activeModelId: string | null;
    layout: LayoutNode;
    connections: Connection[];
    selectedModelIds?: string[];
}

export interface AppState {
    models: Record<string, Model>;
    workspaces: Workspace[];
    activeWorkspaceId: string;
    workspaceCounter: number;
}

