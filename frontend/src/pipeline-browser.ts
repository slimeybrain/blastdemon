/**
 * BlastDaemon PipelineBrowser
 * ParaView-style hierarchical pipeline tree managing multi-physics models,
 * parent-child entity nesting, visibility toggles, filter pipelines, and execution.
 */

import { StateManager, prepareModelSavePayload, resolveResourcePath, getSliceAxisLabel, isExplosiveMaterialNode, isSeabedMaterialNode, isWaterMaterialNode, isSolidMaterialNode, resolveFEMCounts, resolveMPMCounts, resolveMeshCounts, getLSDynaDeckMeta, getMaterialPresetDiff, resolveNodeEffectiveTransferScheme, parseParamBool } from './state-manager.js';
import { describeResolvedTransferScheme } from './transfer-scheme.js';
import { Model, Node, NodeType, SimulationStatus, SimulationState, isDomainMesh3DNode, isDomainMesh2DNode, isParticleDomain3DNode, isParticleObject3DNode, isModelSphContext, resolveParticleSolverMode } from './types.js';
import { SPH_DISCRETE_OPTIONS } from './param-schema.js';
import { PlatformBridge } from './PlatformBridge.js';
import { CustomDialog } from './custom-dialog.js';
import { HostFileBrowserModal, showRecentFoldersQuickMenu, recordRecentFolder } from './host-file-browser.js';
import { GaugeManagerModal } from './gauge-manager-modal.js';
import { PipelineConnectionModal } from './pipeline-connection-modal.js';
import { FEMSetupModal } from './fem-setup-modal.js';
import { syncModelFEMSetup, FEMSetupConfig, FEMPartConfig, FEMEntitySet, FEMBoundaryCondition, FEMContactConfig, FEMSectionType, getPartColor, syncFEMPartAndNodeParams, sectionTypeToTopology } from './fem-setup-types.js';
import { isAirMaterialNode, isJWLMaterialNode, resolveRemapInheritance } from './serialization.js';
import { isIdealGasAirMaterial, isIdealGasChargeMaterial, isGeomaterialModel, isWaterMaterialModel } from './mpm-presets.js';
import { showModelErrorModal, getErrorBadgeTooltip } from './model-error-modal.js';

interface EntityCategory {
    id: string;
    label: string;
    icon: string;
    color: string;
    types: NodeType[];
}

export function isNodeTypeInCategory(catId: string, types: NodeType[], type: string): boolean {
    if (types.includes(type as NodeType)) return true;
    if (catId === 'charges' && (type === 'TriggerLocation' || type === 'TriggerLocation3D')) return true;
    if (catId === 'remap' && type === 'RemapNode') return true;
    if (catId === 'geometry' && type === 'Obstacle') return true;
    if (catId === 'materials' && (type === 'MPMMaterialSteel' || type === 'MPMMaterial' || type === 'MaterialSteel')) return true;
    return false;
}

const CATEGORIES: EntityCategory[] = [
    {
        id: 'domain_mesh',
        label: 'Domain & Grid Meshes',
        icon: '📐',
        color: '#4fc3f7',
        types: ['DomainMesh', 'DomainMesh2D', 'SparseDomainMesh2D', 'DomainMesh3D', 'SparseDomainMesh3D']
    },
    {
        id: 'materials',
        label: 'Materials & Equations of State',
        icon: '🧪',
        color: '#81c784',
        types: ['Material']
    },
    {
        id: 'charges',
        label: 'Charges & Detonators',
        icon: '💥',
        color: '#ff8a65',
        types: ['Charge1D', 'Charge2D', 'Charge3D', 'DetonatorLocation', 'DetonatorLocation3D']
    },
    {
        id: 'solvers',
        label: 'Physics Solvers & Kernels',
        icon: '⚡',
        color: '#ba68c8',
        types: ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MPMDomain2D', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'MarineHarbourDomain']
    },
    {
        id: 'geometry',
        label: 'Geometry & Obstacles',
        icon: '🧊',
        color: '#80deea',
        types: ['STLGeometry', 'PrimitiveGeometry3D', 'Obstacle3D', 'Obstacle']
    },
    {
        id: 'structures',
        label: 'Structural Bodies & Parts',
        icon: '🏗️',
        color: '#ffd54f',
        types: ['MPMObject2D', 'MPMObject3D', 'SPHObject3D', 'FEMObject3D', 'LSDynaImporter3D', 'FEMBeam3D', 'FEMRebar3D']
    },
    {
        id: 'couplers',
        label: 'Multiphysics Couplers',
        icon: '🔗',
        color: '#ce93d8',
        types: ['FSICoupler2D', 'FSICoupler3D', 'FEMFSICoupler3D', 'MPMContactCoupler3D']
    },
    {
        id: 'remap',
        label: 'Remap & Initial State',
        icon: '🔄',
        color: '#a1887f',
        types: ['Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode', 'ThePainter']
    },
    {
        id: 'sinks',
        label: 'Telemetry, Viewports & Sinks',
        icon: '📊',
        color: '#4db6ac',
        types: ['Telemetry3DViewport', 'TelemetryContour', 'TelemetryGraph', 'TelemetryText', 'VirtualGauges', 'VirtualGauges3D', 'VTKOutput', 'HardwareConfig']
    }
];

export const ALL_CATEGORIZED_TYPES = new Set<string>([
    ...CATEGORIES.flatMap(c => c.types),
    'TriggerLocation', 'TriggerLocation3D', 'RemapNode', 'Obstacle', 'MPMMaterialSteel', 'MPMMaterial', 'MaterialSteel'
]);

const EYE_OPEN_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>`;
const EYE_CLOSED_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24"/><line x1="1" y1="1" x2="23" y2="23"/></svg>`;

const PIPELINE_VIEW_MODE_KEY = 'blast_pipeline_view_mode';
const PIPELINE_WIRING_MODE_KEY = 'blast_pipeline_wiring_mode';
const PIPELINE_COLLAPSED_CATS_KEY = 'blast_pipeline_collapsed_categories';
const PIPELINE_COLLAPSED_MODELS_KEY = 'blast_pipeline_collapsed_models';
const PIPELINE_COLLAPSED_GROUPS_KEY = 'blast_pipeline_collapsed_groups';
const PIPELINE_ACTIVE_MODEL_KEY = 'blast_pipeline_active_model_id';

export interface PipelineHierarchyGroup {
    id: string;
    name: string;
    isMultiModel: boolean;
    models: Model[];
    remapLinks: Map<string, { sourceModel: Model; remapType: string }>;
}

export class PipelineBrowser {
    private container: HTMLElement;
    private stateManager: StateManager;
    private rootElement!: HTMLElement;
    private collapsedCategories: Set<string> = new Set();
    private collapsedModels: Set<string> = new Set();
    private collapsedPipelineGroups: Set<string> = new Set();
    private viewMode: 'ALL_MODELS' | 'FOCUSED_ONLY' = 'ALL_MODELS';
    private wiringViewMode: 'ALL' | 'FOCUS' = 'ALL';
    private activeModelId: string | null = null;
    public selectedGaugeIndex: number | null = null;
    public selectedChildId: string | null = null;
    private stateListener: () => void;
    private selectionListener: (nodeId: string | null) => void;
    private sliceSelectionListener: (sliceIdx: number | null) => void;
    private gaugeSelectionListener: (gaugeIdx: number | null) => void;
    private modelStatusListener: (modelId: string, status: SimulationStatus) => void;
    private inPlaceListener: (nodeId: string, params: Record<string, any>) => void;

    // Optional callbacks
    private onSimCommand?: (cmd: string, modelId: string) => void;
    private renderRafId: number | null = null;

    constructor(
        container: HTMLElement | string,
        stateManager: StateManager,
        options: { onSimCommand?: (cmd: string, modelId: string) => void } = {}
    ) {
        if (typeof container === 'string') {
            const el = document.getElementById(container);
            if (!el) throw new Error(`[PipelineBrowser] Container #${container} not found`);
            this.container = el;
        } else {
            this.container = container;
        }

        this.stateManager = stateManager;
        this.onSimCommand = options.onSimCommand;

        this.loadSettings();

        this.stateListener = () => {
            if (this.renderRafId !== null) return;
            this.renderRafId = requestAnimationFrame(() => {
                this.renderRafId = null;
                this.render();
            });
        };
        this.selectionListener = (nodeId: string | null) => {
            if (this.stateManager.selectedNodeId === null) {
                this.selectedGaugeIndex = null;
                this.selectedChildId = null;
            }
            this.handleSelectionChange(nodeId, null, null);
        };
        this.sliceSelectionListener = (sliceIdx: number | null) => {
            if (sliceIdx !== null) {
                this.selectedGaugeIndex = null;
                this.selectedChildId = null;
            }
            const nodeId = this.stateManager.selectedNodeId;
            this.handleSelectionChange(nodeId, sliceIdx, null);
        };
        this.gaugeSelectionListener = (gaugeIdx: number | null) => {
            if (gaugeIdx !== null) {
                this.stateManager.setSelectedSliceIndex(null);
                this.selectedChildId = null;
            }
            this.selectedGaugeIndex = gaugeIdx;
            const nodeId = this.stateManager.selectedNodeId;
            this.handleSelectionChange(nodeId, null, gaugeIdx);
        };
        this.modelStatusListener = () => {
            this.renderHeader();
            this.refreshStatusUI();
        };
        this.inPlaceListener = (nodeId: string, params: Record<string, any>) => {
            const visKeys = [
                'visible', 'hidden', 'showMPMParticles', 'showFEMMesh', 'showBeams', 'showRebar',
                'show_stl', 'show_obstacles', 'show_charge', 'show_detonators', 'show_detonator',
                'show_gauges', 'show_grid', 'show_grid_box', 'show_slices', 'slices', 'gauges',
                'fem_part_visibility', 'fem_parts', 'fem_setup', 'show_water_sleeve', 'show_soil_mpm'
            ];
            const refreshKeys = [...visKeys, 'cell_size', 'ppc', 'scale_x', 'scale_y', 'scale_z', 'size_x', 'size_y', 'size_z', 'radius', 'inner_radius', 'height', 'stl_file', 'transfer_scheme', 'velocity_scheme', 'enable_crack_splitting'];
            if (refreshKeys.some(k => params[k] !== undefined)) {
                this.render({ scrollSelectedIntoView: false });
            }
        };

        this.stateManager.onStateChange(this.stateListener);
        this.stateManager.onInPlaceParameterChange(this.inPlaceListener);
        this.stateManager.onSelectionChange(this.selectionListener);
        this.stateManager.onSliceSelectionChange(this.sliceSelectionListener);
        this.stateManager.onGaugeSelectionChange(this.gaugeSelectionListener);
        this.stateManager.onFEMEntitySelectionChange(() => this.render({ scrollSelectedIntoView: false }));
        this.stateManager.onDerivedStatsChanged(() => this.render({ scrollSelectedIntoView: false }));
        this.stateManager.onModelStatusChange(this.modelStatusListener);
        this.stateManager.onModelTelemetry((modelId, step, simTime) => {
            const models = this.stateManager.getWorkspaceModels();
            const activeModel = models.find(m => m.id === this.activeModelId) || models[0];
            if (activeModel && activeModel.id === modelId) {
                const readout = this.rootElement?.querySelector('.pipeline-time-readout');
                if (readout) {
                    const timeMs = (simTime * 1000).toFixed(3);
                    readout.textContent = `Step ${step} | ${timeMs} ms`;
                }
            }
        });

        this.buildBaseUI();
        this.render();
    }
    public setSelectedChildId(childId: string | null): void {
        this.selectedChildId = childId;
        this.updateSelectionHighlight();
    }

    private loadSettings(): void {
        try {
            const savedViewMode = localStorage.getItem(PIPELINE_VIEW_MODE_KEY);
            if (savedViewMode === 'ALL_MODELS' || savedViewMode === 'FOCUSED_ONLY') {
                this.viewMode = savedViewMode;
            }

            const savedWiringMode = localStorage.getItem(PIPELINE_WIRING_MODE_KEY);
            if (savedWiringMode === 'ALL' || savedWiringMode === 'FOCUS') {
                this.wiringViewMode = savedWiringMode;
            }

            const savedCats = localStorage.getItem(PIPELINE_COLLAPSED_CATS_KEY);
            if (savedCats) {
                const parsed = JSON.parse(savedCats);
                if (Array.isArray(parsed)) {
                    this.collapsedCategories = new Set(parsed);
                }
            }

            const savedModels = localStorage.getItem(PIPELINE_COLLAPSED_MODELS_KEY);
            if (savedModels) {
                const parsed = JSON.parse(savedModels);
                if (Array.isArray(parsed)) {
                    this.collapsedModels = new Set(parsed);
                }
            }

            const savedGroups = localStorage.getItem(PIPELINE_COLLAPSED_GROUPS_KEY);
            if (savedGroups) {
                const parsed = JSON.parse(savedGroups);
                if (Array.isArray(parsed)) {
                    this.collapsedPipelineGroups = new Set(parsed);
                }
            }

            const savedActiveModel = localStorage.getItem(PIPELINE_ACTIVE_MODEL_KEY);
            if (savedActiveModel) {
                this.activeModelId = savedActiveModel;
            }
        } catch (e) {
            console.warn('[PipelineBrowser] Failed to load settings from localStorage:', e);
        }
    }

    private saveSettings(): void {
        try {
            localStorage.setItem(PIPELINE_VIEW_MODE_KEY, this.viewMode);
            localStorage.setItem(PIPELINE_WIRING_MODE_KEY, this.wiringViewMode);
            localStorage.setItem(PIPELINE_COLLAPSED_CATS_KEY, JSON.stringify(Array.from(this.collapsedCategories)));
            localStorage.setItem(PIPELINE_COLLAPSED_MODELS_KEY, JSON.stringify(Array.from(this.collapsedModels)));
            localStorage.setItem(PIPELINE_COLLAPSED_GROUPS_KEY, JSON.stringify(Array.from(this.collapsedPipelineGroups)));
            if (this.activeModelId) {
                localStorage.setItem(PIPELINE_ACTIVE_MODEL_KEY, this.activeModelId);
            }
        } catch (e) {
            console.warn('[PipelineBrowser] Failed to save settings to localStorage:', e);
        }
    }

    private buildBaseUI(): void {
        this.container.innerHTML = '';
        this.rootElement = document.createElement('div');
        this.rootElement.className = 'pipeline-browser';
        this.rootElement.tabIndex = 0; // Enable keyboard focus
        this.container.appendChild(this.rootElement);

        this.rootElement.addEventListener('keydown', (e: KeyboardEvent) => {
            if (e.key === 'Escape') {
                this.selectedGaugeIndex = null;
                this.stateManager.setSelectedSliceIndex(null);
                this.stateManager.setSelectedNode(null);
                this.updateSelectionHighlight();
                return;
            }
            if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                if ((e.target as HTMLElement).tagName === 'INPUT' || (e.target as HTMLElement).tagName === 'SELECT') return;
                e.preventDefault();
                const visibleItems = Array.from(this.rootElement.querySelectorAll('.pipeline-node-item')) as HTMLElement[];
                if (visibleItems.length === 0) return;
                const currentIdx = visibleItems.findIndex(el => el.classList.contains('selected'));
                let nextIdx = 0;
                if (e.key === 'ArrowDown') {
                    nextIdx = currentIdx === -1 ? 0 : Math.min(visibleItems.length - 1, currentIdx + 1);
                } else {
                    nextIdx = currentIdx === -1 ? visibleItems.length - 1 : Math.max(0, currentIdx - 1);
                }
                const target = visibleItems[nextIdx];
                if (target) {
                    target.click();
                    this.ensureElementInView(target, true);
                }
                return;
            }
            if (e.key === 'F2') {
                const selectedId = this.stateManager.selectedNodeId;
                const selectedSliceIdx = this.stateManager.getSelectedSliceIndex();
                const selectedGaugeIdx = this.selectedGaugeIndex;
                const models = this.stateManager.getWorkspaceModels();
                const activeModel = models.find(m => m.id === this.activeModelId) || models[0];

                if (selectedId && activeModel) {
                    const node = activeModel.nodes.find((n: Node) => n.id === selectedId);
                    if (node) {
                        // 1. Check if a slice plane is selected
                        if (selectedSliceIdx !== null && node.parameters?.slices?.[selectedSliceIdx]) {
                            const sliceEl = this.rootElement.querySelector(`[data-node-id="${selectedId}"][data-slice-index="${selectedSliceIdx}"] .pipeline-node-label`) as HTMLElement;
                            if (sliceEl) {
                                e.preventDefault();
                                this.startInPlaceSliceRename(node, selectedSliceIdx, node.parameters.slices[selectedSliceIdx], sliceEl);
                                return;
                            }
                        }

                        // 2. Check if a virtual gauge probe is selected
                        if (selectedGaugeIdx !== null && node.parameters?.gauges?.[selectedGaugeIdx]) {
                            const gaugeEl = this.rootElement.querySelector(`[data-node-id="${selectedId}"][data-gauge-index="${selectedGaugeIdx}"] .pipeline-node-label`) as HTMLElement;
                            if (gaugeEl) {
                                e.preventDefault();
                                this.startInPlaceGaugeRename(node, selectedGaugeIdx, node.parameters.gauges[selectedGaugeIdx], gaugeEl);
                                return;
                            }
                        }

                        // 3. Regular node entity
                        const labelEl = this.rootElement.querySelector(`[data-node-id="${selectedId}"]:not([data-slice-index]):not([data-gauge-index]) .pipeline-node-label`) as HTMLElement;
                        if (labelEl) {
                            e.preventDefault();
                            this.startInPlaceRename(node, labelEl);
                            return;
                        }
                    }
                }

                // 4. Model rename fallback
                const modelNameEl = this.rootElement.querySelector(`[data-model-id="${activeModel?.id}"] .pipeline-model-name`) as HTMLElement;
                if (modelNameEl && activeModel) {
                    e.preventDefault();
                    this.startModelRename(activeModel, modelNameEl);
                    return;
                }

                const modelSelectEl = this.rootElement.querySelector('.pipeline-model-select') as HTMLElement;
                if (activeModel && modelSelectEl) {
                    e.preventDefault();
                    this.startModelRename(activeModel, modelSelectEl);
                }
            }
        });
    }

    public attachTo(container: HTMLElement): void {
        this.container = container;
        if (!this.container.contains(this.rootElement)) {
            this.container.innerHTML = '';
            this.container.appendChild(this.rootElement);
        }
        this.render();
    }

    public render(options: { scrollSelectedIntoView?: boolean; targetScrollTop?: number } = {}): void {
        const existingTree = this.rootElement.querySelector('.pipeline-tree-container') as HTMLElement;
        const savedScrollTop = options.targetScrollTop !== undefined
            ? options.targetScrollTop
            : (existingTree ? existingTree.scrollTop : 0);

        const activeWs = this.stateManager.getActiveWorkspace();
        const models = this.stateManager.getWorkspaceModels();

        if (models.length === 0) {
            this.rootElement.innerHTML = '';
            const header = this.createEmptyHeader();
            this.rootElement.appendChild(header);
            const emptyMsg = document.createElement('div');
            emptyMsg.className = 'pipeline-empty';
            emptyMsg.innerHTML = `<div style="padding: 24px 16px; text-align: center; color: #888; font-size: 11px;">
                <div style="margin-bottom: 10px;">No models in this workspace.</div>
                <button class="header-button primary" id="btn-empty-add-model" style="padding: 5px 12px; font-size: 11px; cursor: pointer; background: #007acc; color: #fff; border: 1px solid #0098ff; border-radius: 4px;">➕ Create New Model</button>
            </div>`;
            this.rootElement.appendChild(emptyMsg);
            emptyMsg.querySelector('#btn-empty-add-model')?.addEventListener('click', () => {
                this.createNewModel();
            });
            return;
        }

        // Determine active model from stateManager or saved settings
        let currentModelId = this.activeModelId;
        if (activeWs?.activeModelId && models.some(m => m.id === activeWs.activeModelId)) {
            currentModelId = activeWs.activeModelId;
        } else if (!currentModelId || !models.some(m => m.id === currentModelId)) {
            currentModelId = models[0].id;
        }

        this.activeModelId = currentModelId;
        if (activeWs && activeWs.activeModelId !== this.activeModelId) {
            this.stateManager.setActiveModel(this.activeModelId);
        }
        this.saveSettings();

        const model = models.find(m => m.id === this.activeModelId) || models[0];

        this.rootElement.innerHTML = '';

        // 1. Pipeline Header & Model Selector
        const header = this.createHeader(model, models);
        this.rootElement.appendChild(header);

        // 2. Action Toolbar (+ Add Entity, Delete, Run Pipeline, View Mode)
        const toolbar = this.createToolbar(model, models);
        this.rootElement.appendChild(toolbar);

        // 3. Tree View Container
        const treeContainer = document.createElement('div');
        treeContainer.className = 'pipeline-tree-container';

        const groups = this.buildPipelineGroups(models);
        const activeGroup = groups.find(g => g.models.some(m => m.id === this.activeModelId));

        if (this.viewMode === 'ALL_MODELS') {
            // Render all pipeline groups (multi-model remap pipelines and standalone models)
            groups.forEach(group => {
                if (group.isMultiModel) {
                    const groupCard = this.createPipelineGroupCard(group, models);
                    treeContainer.appendChild(groupCard);
                } else {
                    const card = this.createModelCard(group.models[0], models);
                    treeContainer.appendChild(card);
                }
            });
        } else if (activeGroup && activeGroup.isMultiModel) {
            // Focused mode on a remap pipeline: show only the single active remap pipeline
            const groupCard = this.createPipelineGroupCard(activeGroup, models);
            treeContainer.appendChild(groupCard);
        } else {
            // Render focused model categories (standalone active model)
            for (const cat of CATEGORIES) {
                const catNodes = model.nodes.filter(n => isNodeTypeInCategory(cat.id, cat.types, n.type));
                if (catNodes.length > 0) {
                    const catGroup = this.createCategoryGroup(cat, catNodes, model);
                    treeContainer.appendChild(catGroup);
                }
            }

            // Uncategorized fallback
            const uncategorizedNodes = model.nodes.filter(n => !ALL_CATEGORIZED_TYPES.has(n.type));
            if (uncategorizedNodes.length > 0) {
                const fallbackCat: EntityCategory = {
                    id: 'other',
                    label: 'Other Components',
                    icon: '📦',
                    color: '#90a4ae',
                    types: []
                };
                const catGroup = this.createCategoryGroup(fallbackCat, uncategorizedNodes, model);
                treeContainer.appendChild(catGroup);
            }
        }

        treeContainer.addEventListener('click', (e) => {
            const target = e.target as HTMLElement;
            if (
                target === treeContainer ||
                target.classList.contains('pipeline-tree-container') ||
                target.classList.contains('pipeline-model-body') ||
                target.classList.contains('pipeline-node-list') ||
                target.classList.contains('pipeline-child-list')
            ) {
                this.selectedGaugeIndex = null;
                this.stateManager.setSelectedSliceIndex(null);
                this.stateManager.setSelectedNode(null);
                this.updateSelectionHighlight();
            }
        });

        treeContainer.addEventListener('contextmenu', (e) => {
            const target = e.target as HTMLElement;
            if (
                target === treeContainer ||
                target.classList.contains('pipeline-tree-container') ||
                target.classList.contains('pipeline-model-body') ||
                target.classList.contains('pipeline-node-list') ||
                target.classList.contains('pipeline-child-list')
            ) {
                e.preventDefault();
                this.showBackgroundContextMenu(e, model);
            }
        });

        this.rootElement.appendChild(treeContainer);

        // Restore scroll position
        if (savedScrollTop > 0) {
            treeContainer.scrollTop = savedScrollTop;
            requestAnimationFrame(() => {
                if (treeContainer) {
                    treeContainer.scrollTop = savedScrollTop;
                }
            });
        }

        this.updateSelectionHighlight(options.scrollSelectedIntoView ?? false);
    }

    private renderHeader(): void {
        const headerEl = this.rootElement.querySelector('.pipeline-header');
        if (headerEl) {
            const models = this.stateManager.getWorkspaceModels();
            if (models.length === 0) {
                const newHeader = this.createEmptyHeader();
                headerEl.replaceWith(newHeader);
            } else {
                const model = models.find(m => m.id === this.activeModelId) || models[0];
                if (model) {
                    const newHeader = this.createHeader(model, models);
                    headerEl.replaceWith(newHeader);
                }
            }
        }
    }

    private createEmptyHeader(): HTMLElement {
        const header = document.createElement('div');
        header.className = 'pipeline-header';

        const titleRow = document.createElement('div');
        titleRow.className = 'pipeline-title-row';

        const title = document.createElement('span');
        title.className = 'pipeline-title';
        title.innerHTML = `<strong>Pipeline Browser</strong>`;

        titleRow.appendChild(title);
        header.appendChild(titleRow);

        // Workspace Controls Row
        const wsRow = document.createElement('div');
        wsRow.className = 'pipeline-ws-row';

        const wsLabel = document.createElement('span');
        wsLabel.className = 'pipeline-ws-label';
        wsLabel.textContent = 'Workspace:';

        const wsControlContainer = document.createElement('div');
        wsControlContainer.className = 'pipeline-ws-controls';

        const wsSelect = document.createElement('select');
        wsSelect.className = 'pipeline-ws-select';
        const allWorkspaces = this.stateManager.getAllWorkspaces();
        const activeWs = this.stateManager.getActiveWorkspace();
        allWorkspaces.forEach(ws => {
            const opt = document.createElement('option');
            opt.value = ws.id;
            const count = ws.modelIds?.length || 0;
            opt.textContent = `${ws.name} (${count} model${count === 1 ? '' : 's'})`;
            if (ws.id === activeWs?.id) opt.selected = true;
            wsSelect.appendChild(opt);
        });
        wsSelect.addEventListener('change', () => {
            this.stateManager.switchWorkspace(wsSelect.value);
        });

        const newWsBtn = document.createElement('button');
        newWsBtn.className = 'pipeline-model-rename-btn';
        newWsBtn.innerHTML = '➕';
        newWsBtn.title = 'Create New Workspace';
        newWsBtn.setAttribute('aria-label', 'Create New Workspace');
        newWsBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.stateManager.createWorkspace();
        });

        wsControlContainer.appendChild(wsSelect);
        wsControlContainer.appendChild(newWsBtn);
        wsRow.appendChild(wsLabel);
        wsRow.appendChild(wsControlContainer);
        header.appendChild(wsRow);

        return header;
    }

    private createHeader(model: Model, models: Model[]): HTMLElement {
        const header = document.createElement('div');
        header.className = 'pipeline-header';

        const titleRow = document.createElement('div');
        titleRow.className = 'pipeline-title-row';

        const title = document.createElement('span');
        title.className = 'pipeline-title';
        title.innerHTML = `<strong>Pipeline Browser</strong>`;

        titleRow.appendChild(title);
        header.appendChild(titleRow);

        // Workspace Controls Row
        const wsRow = document.createElement('div');
        wsRow.className = 'pipeline-ws-row';

        const wsLabel = document.createElement('span');
        wsLabel.className = 'pipeline-ws-label';
        wsLabel.textContent = 'Workspace:';

        const wsControlContainer = document.createElement('div');
        wsControlContainer.className = 'pipeline-ws-controls';

        const wsSelect = document.createElement('select');
        wsSelect.className = 'pipeline-ws-select';
        const allWorkspaces = this.stateManager.getAllWorkspaces();
        const activeWs = this.stateManager.getActiveWorkspace();
        allWorkspaces.forEach(ws => {
            const opt = document.createElement('option');
            opt.value = ws.id;
            const count = ws.modelIds?.length || 0;
            opt.textContent = `${ws.name} (${count} model${count === 1 ? '' : 's'})`;
            if (ws.id === activeWs?.id) opt.selected = true;
            wsSelect.appendChild(opt);
        });
        wsSelect.addEventListener('change', () => {
            this.stateManager.switchWorkspace(wsSelect.value);
        });

        const newWsBtn = document.createElement('button');
        newWsBtn.className = 'pipeline-model-rename-btn';
        newWsBtn.innerHTML = '➕';
        newWsBtn.title = 'Create New Workspace';
        newWsBtn.setAttribute('aria-label', 'Create New Workspace');
        newWsBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.stateManager.createWorkspace();
        });

        wsControlContainer.appendChild(wsSelect);
        wsControlContainer.appendChild(newWsBtn);
        wsRow.appendChild(wsLabel);
        wsRow.appendChild(wsControlContainer);
        header.appendChild(wsRow);

        // Model Controls Row
        const modelRow = document.createElement('div');
        modelRow.className = 'pipeline-model-row';

        const modelLabel = document.createElement('span');
        modelLabel.className = 'pipeline-model-label';
        modelLabel.textContent = 'Model:';

        const modelControlContainer = document.createElement('div');
        modelControlContainer.className = 'pipeline-model-controls';

        const modelSelect = document.createElement('select');
        modelSelect.className = 'pipeline-model-select';
        models.forEach(m => {
            const opt = document.createElement('option');
            opt.value = m.id;
            opt.textContent = m.name || m.id;
            if (m.id === model.id) opt.selected = true;
            modelSelect.appendChild(opt);
        });
        modelSelect.addEventListener('change', () => {
            this.activeModelId = modelSelect.value;
            this.stateManager.setActiveModel(this.activeModelId);
            this.saveSettings();
            this.render();
        });
        modelSelect.addEventListener('dblclick', (e) => {
            e.preventDefault();
            e.stopPropagation();
            this.startModelRename(model, modelSelect);
        });

        const renameBtn = document.createElement('button');
        renameBtn.className = 'pipeline-model-rename-btn';
        renameBtn.innerHTML = '✏️';
        renameBtn.title = 'Rename Active Model (or Double-Click)';
        renameBtn.setAttribute('aria-label', 'Rename Model');
        renameBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.startModelRename(model, modelSelect);
        });

        const newModelBtn = document.createElement('button');
        newModelBtn.className = 'pipeline-model-rename-btn';
        newModelBtn.innerHTML = '➕';
        newModelBtn.title = 'Create New Model in Workspace';
        newModelBtn.setAttribute('aria-label', 'Create New Model');
        newModelBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.createNewModel();
        });

        const saveModelBtn = document.createElement('button');
        saveModelBtn.className = 'pipeline-model-rename-btn';
        saveModelBtn.innerHTML = '💾';
        saveModelBtn.title = model.filename
            ? `Save Model (${model.filename})\nShift+Click or Right-Click to Save As...`
            : 'Save Model As... (Ctrl+S)';
        saveModelBtn.setAttribute('aria-label', 'Save Model JSON');
        saveModelBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.exportModel(model, e.shiftKey);
        });
        saveModelBtn.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            e.stopPropagation();
            this.exportModel(model, true);
        });

        const loadModelBtn = document.createElement('button');
        loadModelBtn.className = 'pipeline-model-rename-btn';
        loadModelBtn.innerHTML = '📂';
        loadModelBtn.title = 'Open Model File (Click: Replace Active | Shift+Click: Import as New Model in Workspace)';
        loadModelBtn.setAttribute('aria-label', 'Open or Import Model JSON');
        loadModelBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.importModel(e.shiftKey ? 'add_to_workspace' : 'replace_active');
        });

        const recentFolderBtn = document.createElement('button');
        recentFolderBtn.className = 'pipeline-model-rename-btn';
        recentFolderBtn.innerHTML = '🕒';
        recentFolderBtn.title = 'Quick Open from Recent Folder...';
        recentFolderBtn.setAttribute('aria-label', 'Recent Folders');
        recentFolderBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            showRecentFoldersQuickMenu(
                recentFolderBtn,
                (folderPath) => {
                    this.importModel('replace_active', folderPath);
                },
                {
                    title: 'Open Model from Recent Folder',
                    onBrowse: () => this.importModel('replace_active')
                }
            );
        });

        const deleteModelBtn = document.createElement('button');
        deleteModelBtn.className = 'pipeline-model-rename-btn';
        deleteModelBtn.innerHTML = '✖';
        deleteModelBtn.title = 'Delete / Close Active Model';
        deleteModelBtn.setAttribute('aria-label', 'Delete Active Model');
        deleteModelBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.closeModel(model);
        });

        modelControlContainer.appendChild(modelSelect);
        modelControlContainer.appendChild(renameBtn);
        modelControlContainer.appendChild(newModelBtn);
        modelControlContainer.appendChild(saveModelBtn);
        modelControlContainer.appendChild(loadModelBtn);
        modelControlContainer.appendChild(recentFolderBtn);
        modelControlContainer.appendChild(deleteModelBtn);

        modelRow.appendChild(modelLabel);
        modelRow.appendChild(modelControlContainer);
        header.appendChild(modelRow);

        // Status & Progress Row
        const statusRow = document.createElement('div');
        statusRow.className = 'pipeline-status-row';

        const status = this.stateManager.getModelStatus(model.id);
        const isUpstreamRunning = Boolean((window as any).isUpstreamAutoRunningFor?.(model.id));
        const statusBadge = document.createElement('span');
        if (isUpstreamRunning && (status === 'UNINITIALIZED' || status === 'TERMINATED')) {
            statusBadge.className = 'pipeline-status-badge status-running';
            statusBadge.textContent = 'UPSTREAM RUNNING…';
        } else {
            statusBadge.className = `pipeline-status-badge status-${status.toLowerCase()}`;
            statusBadge.textContent = status;
            if (status === 'INCOMPLETE') {
                const completeness = this.stateManager.isModelComplete(model.id);
                if (!completeness.complete && completeness.reason) {
                    statusBadge.title = completeness.reason;
                }
            } else if (status === 'ERROR') {
                this.bindErrorBadgeInteraction(statusBadge, [model.id]);
            }
        }

        const step = this.stateManager.getModelStep(model.id);
        const simTime = this.stateManager.getModelSimTime(model.id);
        const timeReadout = document.createElement('span');
        timeReadout.className = 'pipeline-time-readout';
        const timeMs = (simTime * 1000).toFixed(3);
        timeReadout.textContent = `Step ${step} | ${timeMs} ms`;

        statusRow.appendChild(statusBadge);
        statusRow.appendChild(timeReadout);

        header.appendChild(titleRow);
        header.appendChild(statusRow);
        return header;
    }

    private createNewModel(): void {
        const models = this.stateManager.getAllModels();
        const newId = 'model-' + Date.now().toString(36);
        const newName = `Model ${models.length + 1}`;
        const newModel: Model = {
            id: newId,
            name: newName,
            filename: null,
            nodes: [],
            connections: []
        };
        this.stateManager.addModelToWorkspace(newModel);
        this.activeModelId = newId;
        this.stateManager.setActiveModel(newId);
        this.saveSettings();
        this.render();
    }

    private async exportModel(model: Model, forceSaveAs: boolean = false): Promise<void> {
        const actions = (window as any).blastFileActions;
        if (actions && typeof actions.saveModel === 'function') {
            await actions.saveModel(model.id, forceSaveAs);
            return;
        }

        const net = (window as any).networkManager;
        if (net && net.isConnected()) {
            if (!forceSaveAs && model.filename && model.filename.includes('/')) {
                const prepared = prepareModelSavePayload(model, model.filename);
                net.send({
                    command: "SAVE_MODEL_FILE",
                    modelId: model.id,
                    filePath: model.filename,
                    fileContent: prepared.modelJson,
                    resources: prepared.resources
                });
                return;
            }

            const rawName = (model.filename || '').split('/').pop() || `${(model.name || model.id).toLowerCase().replace(/\s+/g, '_')}.json`;
            const browser = new HostFileBrowserModal(net, {
                title: `Save Model As — ${model.name}`,
                mode: 'save',
                defaultFilename: rawName,
                initialPath: model.filename || '',
                filters: [
                    { label: 'JSON Model Files (*.json)', extensions: ['.json'] },
                    { label: 'All Files (*.*)', extensions: ['*'] }
                ],
                onSelect: (path) => {
                    const prepared = prepareModelSavePayload(model, path);
                    net.send({
                        command: "SAVE_MODEL_FILE",
                        modelId: model.id,
                        filePath: path,
                        fileContent: prepared.modelJson,
                        resources: prepared.resources
                    });
                }
            });
            browser.open(model.filename || "");
            return;
        }

        const bridge = PlatformBridge.getInstance();
        const jsonStr = JSON.stringify(model, null, 2);
        const filename = `${(model.name || model.id).toLowerCase().replace(/\s+/g, '_')}.json`;
        await bridge.saveFileDialog(filename, jsonStr, 'application/json');
    }

    private async importModel(mode: 'replace_active' | 'add_to_workspace' = 'replace_active', initialFolder?: string): Promise<void> {
        const actions = (window as any).blastFileActions;
        if (actions && typeof actions.openModel === 'function') {
            actions.openModel({
                mode,
                initialFolder,
                targetModelId: this.activeModelId || undefined
            });
            return;
        }

        const bridge = PlatformBridge.getInstance();
        const res = await bridge.openFileDialog([{ name: 'BlastDaemon Model JSON', extensions: ['json'] }]);
        if (res && res.data) {
            try {
                const text = typeof res.data === 'string' ? res.data : new TextDecoder().decode(res.data);
                const parsed = JSON.parse(text);
                if (parsed && Array.isArray(parsed.nodes)) {
                    const loaded = this.stateManager.loadModelData(parsed, res.filename, { mode });
                    this.activeModelId = loaded.id;
                    this.saveSettings();
                    this.render();
                } else if (parsed && parsed.models && Array.isArray(parsed.workspaces)) {
                    this.stateManager.loadAppState(parsed);
                    this.saveSettings();
                    this.render();
                }
            } catch (err) {
                console.error('[PipelineBrowser] Failed to import model:', err);
                CustomDialog.alert('Failed to parse model JSON file: ' + String(err), 'Import Error');
            }
        }
    }

    private getNodePrimaryFileTarget(node: Node): {
        key: string;
        isFolder: boolean;
        label: string;
        extensions: string[];
        filterLabel: string;
    } | null {
        const p = node.parameters || {};
        if (node.type === 'STLGeometry') {
            return { key: 'stl_file', isFolder: false, label: 'STL Mesh', extensions: ['.stl'], filterLabel: 'STL Mesh Files (*.stl)' };
        }
        if (node.type === 'LSDynaImporter3D') {
            return { key: 'k_file', isFolder: false, label: 'LS-DYNA Deck', extensions: ['.k', '.key', '.dyn'], filterLabel: 'LS-DYNA Keyword Files (*.k, *.key, *.dyn)' };
        }
        if (node.type === 'FEMObject3D') {
            if (p.shape_type === 'STL' || p.mesh_source === 'STL Tetrahedral Mesher') {
                return { key: 'stl_file', isFolder: false, label: 'STL Mesh', extensions: ['.stl'], filterLabel: 'STL Mesh Files (*.stl)' };
            }
            if (p.shape_type === 'LS-DYNA File' || p.mesh_source === 'LS-DYNA Keyword File') {
                return { key: 'k_file', isFolder: false, label: 'LS-DYNA Deck', extensions: ['.k', '.key', '.dyn'], filterLabel: 'LS-DYNA Keyword Files (*.k, *.key, *.dyn)' };
            }
        }
        if (isParticleObject3DNode(node.type) && p.shape_type === 'STL') {
            return { key: 'stl_file', isFolder: false, label: 'STL Mesh', extensions: ['.stl'], filterLabel: 'STL Mesh Files (*.stl)' };
        }
        if (node.type === 'VTKOutput') {
            return { key: 'vtk_dir', isFolder: true, label: 'VTK Output Dir', extensions: ['*'], filterLabel: 'Folders Only' };
        }
        if (node.type === 'VirtualGauges' || node.type === 'VirtualGauges3D') {
            if (p.source_mode === 'external_file') {
                return { key: 'external_file_path', isFolder: false, label: 'Sensor Coords File', extensions: ['.csv', '.txt', '.json'], filterLabel: 'Coordinate Files (*.csv, *.txt, *.json)' };
            }
            return { key: 'output_dir', isFolder: true, label: 'Gauge Output Dir', extensions: ['*'], filterLabel: 'Folders Only' };
        }
        return null;
    }

    private applyNodeFileOrFolderValue(node: Node, model: Model, key: string, selectedPath: string): void {
        recordRecentFolder(selectedPath, key === 'output_dir' || key === 'vtk_dir');
        const updates: Record<string, any> = { [key]: selectedPath };
        if (key === 'stl_file') {
            updates['geometry_hash'] = 'stl_' + Math.floor(Math.random() * 1000000).toString(36);
            (this.stateManager as any).invalidateSTLGeometry?.(node.id);
        } else if (key === 'k_file') {
            updates['geometry_hash'] = 'k_' + Math.floor(Math.random() * 1000000).toString(36);
        }
        this.stateManager.updateNodeParameters(node.id, updates);
        if (key === 'stl_file') {
            const net = (window as any).networkManager;
            if (net && net.isConnected()) {
                const resolvedPath = resolveResourcePath(selectedPath, model.filename);
                net.send({ command: 'LOAD_STL_GEOMETRY', filePath: resolvedPath, modelId: model.id });
            }
        }
        this.render();
    }

    private browseNodeFileOrFolder(node: Node, model: Model, initialFolderOverride?: string): void {
        const spec = this.getNodePrimaryFileTarget(node);
        if (!spec) return;
        const net = (window as any).networkManager;
        if (!net || !net.isConnected()) {
            CustomDialog.alert('Broker is offline. Connect to the BlastDaemon Broker to browse host files and directories.');
            return;
        }
        const currentRaw = String(node.parameters?.[spec.key] ?? '').trim();
        const startPath = initialFolderOverride
            || (currentRaw && currentRaw !== 'None specified' ? resolveResourcePath(currentRaw, model.filename) : (model.filename || ''));

        const browser = new HostFileBrowserModal(net, {
            title: spec.isFolder ? `Select ${spec.label} (${node.parameters?.name || node.id})` : `Select ${spec.label} (${node.parameters?.name || node.id})`,
            mode: 'open',
            selectFolderOnly: spec.isFolder,
            initialPath: startPath,
            filters: spec.isFolder
                ? [{ label: 'Folders Only', extensions: [] }]
                : [
                    { label: spec.filterLabel, extensions: spec.extensions },
                    { label: 'All Files (*.*)', extensions: ['*'] }
                ],
            onSelect: (selectedPath) => {
                this.applyNodeFileOrFolderValue(node, model, spec.key, selectedPath);
            }
        });
        browser.open(startPath);
    }

    private async closeModel(model: Model): Promise<void> {
        const models = this.stateManager.getWorkspaceModels();
        if (models.length <= 1) {
            CustomDialog.alert('Cannot delete the last remaining model in the workspace.', 'Cannot Delete');
            return;
        }
        const confirmed = await CustomDialog.confirm(`Are you sure you want to delete model "${model.name || model.id}" from the workspace?`, 'Delete Model');
        if (confirmed) {
            this.stateManager.removeModelFromWorkspace(model.id);
            const remaining = this.stateManager.getWorkspaceModels();
            this.activeModelId = remaining[0]?.id || null;
            if (this.activeModelId) {
                this.stateManager.setActiveModel(this.activeModelId);
            }
            this.saveSettings();
            this.render();
        }
    }

    private getModelSolverSummary(model: Model): { label: string; color: string } {
        if (model.nodes.some(n => n.type === 'MarineHarbourDomain' || n.parameters?.init_mode === 'Hydrostatic_Stratified_3D' || n.parameters?.undex_coupling_method)) return { label: 'UNDEX 3D', color: '#0ea5e9' };
        if (model.nodes.some(n => n.type === 'FEMFSICoupler3D')) return { label: 'FEM-FSI 3D', color: '#f59e0b' };
        if (model.nodes.some(n => n.type === 'FEMDomain3D')) return { label: 'FEM 3D', color: '#ec4899' };
        if (model.nodes.some(n => n.type === 'FSICoupler3D')) return { label: 'FSI 3D', color: '#f59e0b' };
        if (model.nodes.some(n => n.type === 'SPHDomain3D')) return { label: 'γ-SPH 3D', color: '#06b6d4' };
        if (model.nodes.some(n => n.type === 'MPMDomain3D')) return { label: 'MPM 3D', color: '#10b981' };
        if (model.nodes.some(n => n.type === 'CFDSolver3D')) return { label: 'CFD 3D', color: '#8b5cf6' };
        if (model.nodes.some(n => n.type === 'FSICoupler2D')) return { label: 'FSI 2D', color: '#f59e0b' };
        if (model.nodes.some(n => n.type === 'MPMDomain2D')) return { label: 'MPM 2D', color: '#10b981' };
        if (model.nodes.some(n => n.type === 'CFDSolver2D')) return { label: 'CFD 2D', color: '#06b6d4' };
        if (model.nodes.some(n => n.type === 'CFDSolver')) return { label: 'CFD 1D', color: '#3b82f6' };
        return { label: 'Generic Model', color: '#64748b' };
    }

    private getRemapSourceInfo(model: Model, allModels: Model[]): { sourceModel: Model; remapType: string } | null {
        const remapNode = model.nodes.find(n => n.type === 'RemapNode' || n.type === 'Remap1DTo2DNode' || n.type === 'Remap1DTo3DNode' || n.type === 'Remap2DTo3DNode' || n.type === 'Remap3DTo3DNode');
        if (!remapNode) return null;

        const formatRemapType = (t: string) => t === 'Remap3DTo3DNode' ? '3D ➔ 3D' : (t === 'Remap2DTo3DNode' ? '2D ➔ 3D' : (t === 'Remap1DTo3DNode' ? '1D ➔ 3D' : '1D ➔ 2D'));

        // 1. Explicit user selection via source_model_id takes top priority
        if (remapNode.parameters?.source_model_id) {
            const sourceModel = allModels.find(m => m.id === remapNode.parameters.source_model_id);
            if (sourceModel && sourceModel.id !== model.id) {
                return { sourceModel, remapType: formatRemapType(remapNode.type) };
            }
        }

        const ws = this.stateManager.getActiveWorkspace();
        if (ws && ws.connections) {
            for (const conn of ws.connections) {
                if (conn.toNode === remapNode.id) {
                    const sourceModel = allModels.find(m => m.nodes.some(n => n.id === conn.fromNode));
                    if (sourceModel && sourceModel.id !== model.id) {
                        return { sourceModel, remapType: formatRemapType(remapNode.type) };
                    }
                }
            }
        }

        return null;
    }

    public buildPipelineGroups(allModels: Model[]): PipelineHierarchyGroup[] {
        if (allModels.length === 0) return [];

        const remapMap = new Map<string, { sourceModel: Model; remapType: string }>();
        const incomingEdges = new Map<string, string[]>(); // targetId -> [sourceIds]
        const outgoingEdges = new Map<string, string[]>(); // sourceId -> [targetIds]

        for (const m of allModels) {
            incomingEdges.set(m.id, []);
            outgoingEdges.set(m.id, []);
        }

        for (const m of allModels) {
            const info = this.getRemapSourceInfo(m, allModels);
            if (info) {
                remapMap.set(m.id, info);
                incomingEdges.get(m.id)?.push(info.sourceModel.id);
                outgoingEdges.get(info.sourceModel.id)?.push(m.id);
            }
        }

        // Find connected components (undirected)
        const visited = new Set<string>();
        const groups: PipelineHierarchyGroup[] = [];

        for (const model of allModels) {
            if (visited.has(model.id)) continue;

            const componentModelIds: string[] = [];
            const queue: string[] = [model.id];
            visited.add(model.id);

            while (queue.length > 0) {
                const currentId = queue.shift()!;
                componentModelIds.push(currentId);

                const inNeigh = incomingEdges.get(currentId) || [];
                const outNeigh = outgoingEdges.get(currentId) || [];
                for (const nId of [...inNeigh, ...outNeigh]) {
                    if (!visited.has(nId)) {
                        visited.add(nId);
                        queue.push(nId);
                    }
                }
            }

            const componentModels = componentModelIds
                .map(id => allModels.find(m => m.id === id)!)
                .filter(Boolean);

            // Topological sort within component
            const inDegrees = new Map<string, number>();
            componentModels.forEach(m => inDegrees.set(m.id, 0));
            componentModels.forEach(m => {
                const srcInfo = remapMap.get(m.id);
                if (srcInfo && inDegrees.has(srcInfo.sourceModel.id)) {
                    inDegrees.set(m.id, (inDegrees.get(m.id) || 0) + 1);
                }
            });

            const sorted: Model[] = [];
            const readyQueue = componentModels.filter(m => (inDegrees.get(m.id) || 0) === 0);

            while (readyQueue.length > 0) {
                const curr = readyQueue.shift()!;
                sorted.push(curr);
                const outN = outgoingEdges.get(curr.id) || [];
                for (const outId of outN) {
                    if (inDegrees.has(outId)) {
                        inDegrees.set(outId, (inDegrees.get(outId) || 0) - 1);
                        if (inDegrees.get(outId) === 0) {
                            const targetM = componentModels.find(m => m.id === outId);
                            if (targetM) readyQueue.push(targetM);
                        }
                    }
                }
            }

            // Append any remaining models if cycles existed
            componentModels.forEach(m => {
                if (!sorted.includes(m)) sorted.push(m);
            });

            const isMulti = sorted.length > 1;
            const groupName = isMulti
                ? `Remap Pipeline: ${sorted.map(m => m.name || m.id).join(' ➔ ')}`
                : (sorted[0].name || sorted[0].id);

            const groupId = isMulti
                ? `pipe-${sorted.map(m => m.id).join('-')}`
                : `pipe-${sorted[0].id}`;

            groups.push({
                id: groupId,
                name: groupName,
                isMultiModel: isMulti,
                models: sorted,
                remapLinks: remapMap
            });
        }

        return groups;
    }

    private bindErrorBadgeInteraction(badge: HTMLElement, modelIds: string[]): void {
        badge.style.cursor = 'pointer';
        badge.title = getErrorBadgeTooltip(this.stateManager, modelIds);
        badge.addEventListener('click', (e) => {
            e.stopPropagation();
            showModelErrorModal(this.stateManager, modelIds);
        });
    }

    private dispatchModelSimCommand(
        model: Model,
        command: string,
        extra: Record<string, any> = {},
        focusModel: boolean = true
    ): void {
        if (focusModel) {
            this.activeModelId = model.id;
            this.stateManager.setActiveModel(model.id);
            this.saveSettings();
        }
        if ((window as any).executeModelCommand) {
            const allowAutoRun = extra.allowAutoRun !== undefined ? Boolean(extra.allowAutoRun) : true;
            (window as any).executeModelCommand(model.id, command, extra, false, allowAutoRun);
        } else if (this.onSimCommand) {
            this.onSimCommand(command, model.id);
        }
    }

    private computeGroupCompositeStatus(group: PipelineHierarchyGroup): SimulationStatus {
        const statuses = group.models.map(m => this.stateManager.getModelStatus(m.id));
        if (statuses.some(s => s === 'RUNNING')) return 'RUNNING';
        if (statuses.some(s => s === 'ERROR')) return 'ERROR';
        if (statuses.some(s => s === 'INCOMPLETE')) return 'INCOMPLETE';
        if (statuses.some(s => s === 'PAUSED')) return 'PAUSED';
        if (statuses.some(s => s === 'INITIALIZED')) return 'INITIALIZED';
        if (statuses.some(s => s === 'TERMINATED')) return 'TERMINATED';
        return 'UNINITIALIZED';
    }

    private populatePipelineGroupActions(actionsEl: HTMLElement, group: PipelineHierarchyGroup): void {
        actionsEl.innerHTML = '';
        const statuses = group.models.map(m => this.stateManager.getModelStatus(m.id));
        const anyRunning = statuses.some(s => s === 'RUNNING');
        const anyActive = statuses.some(s => s === 'RUNNING' || s === 'PAUSED' || s === 'INITIALIZED');
        const anyIncomplete = statuses.some(s => s === 'INCOMPLETE');

        if (anyRunning) {
            const pauseBtn = document.createElement('button');
            pauseBtn.className = 'pipeline-model-rename-btn pipeline-action-pause';
            pauseBtn.innerHTML = '⏸';
            pauseBtn.title = 'Pause running stage in this pipeline';
            pauseBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                group.models
                    .filter(m => this.stateManager.getModelStatus(m.id) === 'RUNNING')
                    .forEach(rm => this.dispatchModelSimCommand(rm, 'PAUSE', {}, false));
            });
            actionsEl.appendChild(pauseBtn);
        } else {
            const runBtn = document.createElement('button');
            runBtn.className = 'pipeline-model-rename-btn';
            runBtn.innerHTML = '⚡';
            runBtn.disabled = anyIncomplete;
            runBtn.title = 'Execute full multi-stage remap pipeline sequentially';
            runBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                if ((window as any).executeWorkspacePipeline) {
                    (window as any).executeWorkspacePipeline(group.models.map(m => m.id));
                } else if ((window as any).executeModelCommand) {
                    (window as any).executeModelCommand(group.models[group.models.length - 1].id, 'EXEC_ALL', { forceFullPipeline: true });
                }
            });
            actionsEl.appendChild(runBtn);
        }

        if (anyActive) {
            const termBtn = document.createElement('button');
            termBtn.className = 'pipeline-model-rename-btn';
            termBtn.innerHTML = '⏹';
            termBtn.title = 'Terminate active stages in this pipeline';
            termBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                [...group.models]
                    .reverse()
                    .filter(m => {
                        const st = this.stateManager.getModelStatus(m.id);
                        return st === 'RUNNING' || st === 'PAUSED' || st === 'INITIALIZED';
                    })
                    .forEach(am => this.dispatchModelSimCommand(am, 'TERMINATE', {}, false));
            });
            actionsEl.appendChild(termBtn);
        }
    }

    private populateModelActionDeck(actionDeck: HTMLElement, model: Model, allModels: Model[]): void {
        actionDeck.innerHTML = '';
        const status = this.stateManager.getModelStatus(model.id);
        const cardRemapInfo = this.getRemapSourceInfo(model, allModels);
        const isUpstreamRunning = Boolean((window as any).isUpstreamAutoRunningFor?.(model.id));
        const stageExtra: Record<string, any> = cardRemapInfo ? { skipUpstreamAutoRun: true, allowAutoRun: false } : {};
        const isActiveState = status === 'INITIALIZED' || status === 'PAUSED' || status === 'RUNNING';
        const isBusy = status === 'RUNNING' || isUpstreamRunning;
        const isAtEnd = this.stateManager.isModelAtEndTime(model.id);
        const canContinue = status === 'PAUSED' && !isAtEnd;

        // Init / Re-Init Button (also serves as clean reset/restart to t₀)
        const initBtn = document.createElement('button');
        initBtn.className = 'pipeline-model-rename-btn';
        initBtn.innerHTML = isActiveState ? '🔄' : '⚡';
        initBtn.disabled = status === 'INCOMPLETE' || isUpstreamRunning;
        initBtn.title = isActiveState
            ? (cardRemapInfo
                ? `Re-initialize ${model.name || model.id} from t₀ (remaps from existing upstream results without re-running upstream)`
                : `Re-initialize / Restart ${model.name || model.id} at t₀`)
            : (cardRemapInfo
                ? `Initialize ${model.name || model.id} (remaps from existing upstream results without re-running upstream)`
                : `Initialize solver process for ${model.name || model.id}`);
        initBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.dispatchModelSimCommand(model, 'INIT', { ...stageExtra, forceRestart: true });
        });
        actionDeck.appendChild(initBtn);

        // Adaptive Play / Pause / Continue / Re-Run Button
        const playPauseBtn = document.createElement('button');
        if (isBusy) {
            playPauseBtn.className = 'pipeline-model-rename-btn pipeline-action-pause';
            playPauseBtn.innerHTML = '⏸';
            playPauseBtn.title = isUpstreamRunning
                ? `Pause active upstream pipeline stage for ${model.name || model.id}`
                : `Pause ${model.name || model.id} (preserves state to Continue later)`;
            playPauseBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.dispatchModelSimCommand(model, 'PAUSE', {}, false);
            });
        } else {
            playPauseBtn.className = canContinue
                ? 'pipeline-model-rename-btn pipeline-action-continue'
                : 'pipeline-model-rename-btn';
            playPauseBtn.innerHTML = isAtEnd ? '↻' : '▶';
            playPauseBtn.disabled = status === 'INCOMPLETE';
            playPauseBtn.title = isAtEnd
                ? `Reached end time — click to re-initialize & run ${model.name || model.id} from t₀ (or increase End Time to continue)`
                : (canContinue
                    ? `Continue ${model.name || model.id} from current time/step`
                    : (cardRemapInfo
                        ? `Run ${model.name || model.id} only (uses existing upstream results; remaps only if uninitialized)`
                        : `Run ${model.name || model.id}`));
            playPauseBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                const atEndNow = this.stateManager.isModelAtEndTime(model.id);
                this.dispatchModelSimCommand(model, 'EXEC_ALL', { ...stageExtra, forceRestart: atEndNow });
            });
        }
        actionDeck.appendChild(playPauseBtn);

        // 1-Click Clone MPM 3D -> Voxelised GPU FEM (Element Pinball) & Swap MPM 3D <-> γ-SPH 3D buttons on Model Header
        const mpmDom = model.nodes.find(n => n.type === 'MPMDomain3D');
        if (mpmDom) {
            const toSphBtn = document.createElement('button');
            toSphBtn.className = 'pipeline-model-rename-btn';
            toSphBtn.style.padding = '1px 6px';
            toSphBtn.style.fontSize = '10px';
            toSphBtn.style.fontWeight = '600';
            toSphBtn.style.color = '#38bdf8';
            toSphBtn.style.border = '1px solid rgba(56, 189, 248, 0.45)';
            toSphBtn.style.background = 'rgba(56, 189, 248, 0.14)';
            toSphBtn.style.borderRadius = '4px';
            toSphBtn.textContent = '💧 → γ-SPH';
            toSphBtn.title = 'Switch to γ-SPH 3D in-place (preserves all bodies, materials, meshes, detonators, gauges, and BCs)';
            toSphBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.convertParticleSolverDomain3D(model, mpmDom, 'SPHDomain3D');
            });
            actionDeck.appendChild(toSphBtn);

            const toFemBtn = document.createElement('button');
            toFemBtn.className = 'pipeline-model-rename-btn';
            toFemBtn.style.padding = '1px 6px';
            toFemBtn.style.fontSize = '10px';
            toFemBtn.style.fontWeight = '600';
            toFemBtn.style.color = '#00e5ff';
            toFemBtn.style.border = '1px solid rgba(0, 229, 255, 0.45)';
            toFemBtn.style.background = 'rgba(0, 229, 255, 0.12)';
            toFemBtn.style.borderRadius = '4px';
            toFemBtn.textContent = '🧊 → FEM';
            toFemBtn.title = 'Clone this MPM 3D model into a sibling Voxelised GPU FEM (Element Pinball) model';
            toFemBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.cloneMPMModelAsVoxelFEM(model, mpmDom);
            });
            actionDeck.appendChild(toFemBtn);
        }

        const sphDom = model.nodes.find(n => n.type === 'SPHDomain3D');
        if (sphDom) {
            const toMpmBtn = document.createElement('button');
            toMpmBtn.className = 'pipeline-model-rename-btn';
            toMpmBtn.style.padding = '1px 6px';
            toMpmBtn.style.fontSize = '10px';
            toMpmBtn.style.fontWeight = '600';
            toMpmBtn.style.color = '#34d399';
            toMpmBtn.style.border = '1px solid rgba(52, 211, 153, 0.45)';
            toMpmBtn.style.background = 'rgba(16, 185, 129, 0.14)';
            toMpmBtn.style.borderRadius = '4px';
            toMpmBtn.textContent = '✨ → MPM';
            toMpmBtn.title = 'Switch to MPM 3D in-place (preserves all bodies, materials, meshes, detonators, gauges, and BCs)';
            toMpmBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.convertParticleSolverDomain3D(model, sphDom, 'MPMDomain3D');
            });
            actionDeck.appendChild(toMpmBtn);
        }

        const femDom = model.nodes.find(n => n.type === 'FEMDomain3D');
        if (femDom) {
            const cStr = String(femDom.parameters?.contact_search_method || 'Hierarchical Octave Hash Grid');
            const isPb = cStr.includes('Pinball');
            const isBvh = cStr.includes('BVH');
            const hdrContactBadge = document.createElement('button');
            hdrContactBadge.className = 'pipeline-model-rename-btn';
            hdrContactBadge.style.padding = '1px 6px';
            hdrContactBadge.style.fontSize = '10px';
            hdrContactBadge.style.fontWeight = '700';
            hdrContactBadge.style.borderRadius = '4px';
            hdrContactBadge.style.cursor = 'pointer';
            if (isPb) {
                hdrContactBadge.style.color = '#00e5ff';
                hdrContactBadge.style.border = '1px solid rgba(0, 229, 255, 0.6)';
                hdrContactBadge.style.background = 'rgba(0, 229, 255, 0.16)';
                hdrContactBadge.textContent = '● PINBALL';
            } else {
                hdrContactBadge.style.color = '#cbd5e1';
                hdrContactBadge.style.border = '1px solid rgba(148, 163, 184, 0.45)';
                hdrContactBadge.style.background = 'rgba(148, 163, 184, 0.14)';
                hdrContactBadge.textContent = isBvh ? 'LBVH' : 'OCTAVE';
            }
            hdrContactBadge.title = `Active FEM 3D Contact Solver: ${cStr}. Click to switch.`;
            hdrContactBadge.addEventListener('click', (e) => {
                e.stopPropagation();
                this.showQuickAssignPopup({
                    anchorEl: hdrContactBadge,
                    title: 'FEM 3D Contact Solver',
                    currentId: cStr,
                    hideNoneOption: true,
                    model,
                    candidateNodes: [
                        { id: 'Element Pinball (Eroding Self-Contact)', label: '● Element Pinball (Eroding Self-Contact)', sublabel: '4-octave surface hash + free debris pinballs' },
                        { id: 'Hierarchical Octave Hash Grid', label: 'Hierarchical Octave Hash Grid', sublabel: 'Node-to-segment multi-scale contact' },
                        { id: 'Linear BVH (Morton Code)', label: 'Linear BVH (Morton Code)', sublabel: 'GPU LBVH broad-phase contact' }
                    ],
                    onSelect: (sel) => {
                        const updates: Record<string, any> = { contact_search_method: sel };
                        if (sel.includes('Pinball')) updates.erode_to_pinballs = true;
                        this.stateManager.updateNodeParameters(femDom.id, updates);
                        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                        this.render();
                    }
                });
            });
            actionDeck.appendChild(hdrContactBadge);
        }

        // Terminate Button
        if (isActiveState || isUpstreamRunning) {
            const termBtn = document.createElement('button');
            termBtn.className = 'pipeline-model-rename-btn';
            termBtn.innerHTML = '⏹';
            termBtn.title = isUpstreamRunning
                ? `Terminate active upstream pipeline run`
                : `Terminate solver process for ${model.name || model.id} (preserves recorded telemetry)`;
            termBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.dispatchModelSimCommand(model, 'TERMINATE', {}, false);
            });
            actionDeck.appendChild(termBtn);
        }
    }

    private refreshStatusUI(): void {
        if (!this.rootElement) return;
        const allModels = this.stateManager.getWorkspaceModels();
        const groups = this.buildPipelineGroups(allModels);
        const groupMap = new Map(groups.map(g => [g.id, g]));

        this.rootElement.querySelectorAll('.pipeline-hierarchy-group').forEach((cardEl) => {
            const el = cardEl as HTMLElement;
            const gid = el.dataset.groupId;
            if (!gid) return;
            const group = groupMap.get(gid);
            if (!group) return;

            const compositeStatus = this.computeGroupCompositeStatus(group);
            const badgeEl = el.querySelector('.pipeline-hierarchy-header-right > .pipeline-status-badge') as HTMLElement | null;
            if (badgeEl) {
                const freshBadge = document.createElement('span');
                freshBadge.className = `pipeline-status-badge status-${compositeStatus.toLowerCase()}`;
                freshBadge.textContent = compositeStatus;
                if (compositeStatus === 'ERROR') {
                    this.bindErrorBadgeInteraction(freshBadge, group.models.map(m => m.id));
                }
                badgeEl.replaceWith(freshBadge);
            }
            const grpActionsEl = el.querySelector('.pipeline-group-actions') as HTMLElement | null;
            if (grpActionsEl) {
                this.populatePipelineGroupActions(grpActionsEl, group);
            }
        });

        this.rootElement.querySelectorAll('.pipeline-model-card').forEach((cardEl) => {
            const el = cardEl as HTMLElement;
            const mId = el.dataset.modelId;
            if (!mId) return;
            const model = allModels.find(m => m.id === mId);
            if (!model) return;

            const badgeEl = el.querySelector('.pipeline-model-header-right > .pipeline-status-badge') as HTMLElement | null;
            if (badgeEl) {
                const status = this.stateManager.getModelStatus(model.id);
                const isUpstreamRunning = Boolean((window as any).isUpstreamAutoRunningFor?.(model.id));
                const freshBadge = document.createElement('span');
                if (isUpstreamRunning && (status === 'UNINITIALIZED' || status === 'TERMINATED')) {
                    freshBadge.className = 'pipeline-status-badge status-running';
                    freshBadge.textContent = 'UPSTREAM RUNNING…';
                } else {
                    freshBadge.className = `pipeline-status-badge status-${status.toLowerCase()}`;
                    freshBadge.textContent = status;
                    if (status === 'INCOMPLETE') {
                        const completeness = this.stateManager.isModelComplete(model.id);
                        if (!completeness.complete && completeness.reason) {
                            freshBadge.title = completeness.reason;
                        }
                    } else if (status === 'ERROR') {
                        this.bindErrorBadgeInteraction(freshBadge, [model.id]);
                    }
                }
                badgeEl.replaceWith(freshBadge);
            }

            const actionDeck = el.querySelector('.pipeline-model-header-right > .pipeline-model-actions') as HTMLElement | null;
            if (actionDeck) {
                this.populateModelActionDeck(actionDeck, model, allModels);
            }
        });
    }

    private createPipelineGroupCard(group: PipelineHierarchyGroup, allModels: Model[]): HTMLElement {
        const card = document.createElement('div');
        const hasActive = group.models.some(m => m.id === this.activeModelId);
        card.className = `pipeline-hierarchy-group ${hasActive ? 'has-active-stage' : ''}`;
        card.dataset.groupId = group.id;

        const isCollapsed = this.collapsedPipelineGroups.has(group.id);

        const header = document.createElement('div');
        header.className = 'pipeline-hierarchy-header';
        header.addEventListener('click', () => {
            if (this.collapsedPipelineGroups.has(group.id)) {
                this.collapsedPipelineGroups.delete(group.id);
            } else {
                this.collapsedPipelineGroups.add(group.id);
            }
            this.saveSettings();
            this.render();
        });

        const leftGroup = document.createElement('div');
        leftGroup.className = 'pipeline-hierarchy-header-left';

        const caret = document.createElement('span');
        caret.className = 'pipeline-caret';
        caret.textContent = isCollapsed ? '▶' : '▼';
        caret.title = isCollapsed ? `Expand pipeline group (${group.name})` : `Collapse pipeline group (${group.name})`;
        caret.setAttribute('aria-label', isCollapsed ? `Expand pipeline group` : `Collapse pipeline group`);
        caret.addEventListener('click', (e) => {
            e.stopPropagation();
            if (this.collapsedPipelineGroups.has(group.id)) {
                this.collapsedPipelineGroups.delete(group.id);
            } else {
                this.collapsedPipelineGroups.add(group.id);
            }
            this.saveSettings();
            this.render();
        });

        const icon = document.createElement('span');
        icon.className = 'pipeline-hierarchy-icon';
        icon.textContent = '🔄';

        const title = document.createElement('span');
        title.className = 'pipeline-hierarchy-title';
        title.textContent = group.name;
        title.title = `${group.name} (${group.models.length} chained simulation stages)`;

        const stagePill = document.createElement('span');
        stagePill.className = 'pipeline-hierarchy-tag';
        const flowStr = group.models.map(m => this.getModelSolverSummary(m).label).join(' ➔ ');
        stagePill.textContent = flowStr;
        stagePill.title = `Chained Multi-Stage Execution: ${flowStr}`;

        leftGroup.appendChild(caret);
        leftGroup.appendChild(icon);
        leftGroup.appendChild(title);
        leftGroup.appendChild(stagePill);

        const rightGroup = document.createElement('div');
        rightGroup.className = 'pipeline-hierarchy-header-right';

        const compositeStatus = this.computeGroupCompositeStatus(group);

        const statusBadge = document.createElement('span');
        statusBadge.className = `pipeline-status-badge status-${compositeStatus.toLowerCase()}`;
        statusBadge.textContent = compositeStatus;
        if (compositeStatus === 'ERROR') {
            this.bindErrorBadgeInteraction(statusBadge, group.models.map(m => m.id));
        }
        rightGroup.appendChild(statusBadge);

        if (group.isMultiModel && group.models.length >= 2) {
            const splitBtn = document.createElement('button');
            splitBtn.className = 'pipeline-model-rename-btn';
            splitBtn.innerHTML = '📐';
            splitBtn.title = 'Open Side-by-Side Split View (Stage 1 Source + Downstream Target)';
            splitBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                (window as any).openRemapSplitView?.(group.models[0].id, group.models[group.models.length - 1].id);
            });
            rightGroup.appendChild(splitBtn);
        }

        const groupActionsEl = document.createElement('span');
        groupActionsEl.className = 'pipeline-group-actions';
        groupActionsEl.style.display = 'inline-flex';
        groupActionsEl.style.alignItems = 'center';
        groupActionsEl.style.gap = '2px';
        this.populatePipelineGroupActions(groupActionsEl, group);
        rightGroup.appendChild(groupActionsEl);

        header.appendChild(leftGroup);
        header.appendChild(rightGroup);

        header.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            this.showPipelineGroupContextMenu(e, group);
        });

        card.appendChild(header);

        if (!isCollapsed) {
            const body = document.createElement('div');
            body.className = 'pipeline-hierarchy-body';

            group.models.forEach((m, idx) => {
                const remapInfo = group.remapLinks.get(m.id);
                if (idx > 0 && remapInfo) {
                    const divider = document.createElement('div');
                    divider.className = 'pipeline-stage-divider';
                    divider.innerHTML = `<span>⬇ REMAP & FIELD TRANSFER (${remapInfo.remapType})</span>`;
                    body.appendChild(divider);
                }

                const stageCard = this.createModelCard(m, allModels, {
                    stageIndex: idx + 1,
                    totalStages: group.models.length,
                    isChildStage: true,
                    remapType: remapInfo?.remapType
                });
                body.appendChild(stageCard);
            });

            card.appendChild(body);
        }

        return card;
    }

    private createModelCard(
        model: Model,
        allModels: Model[],
        stageInfo?: { stageIndex: number; totalStages: number; isChildStage?: boolean; remapType?: string }
    ): HTMLElement {
        const card = document.createElement('div');
        const isActive = model.id === this.activeModelId;
        const isChildStage = stageInfo?.isChildStage ?? false;
        card.className = `pipeline-model-card ${isActive ? 'active-model' : ''} ${isChildStage ? 'pipeline-stage-card' : ''}`;
        card.dataset.modelId = model.id;

        const isCollapsed = this.collapsedModels.has(model.id);

        const header = document.createElement('div');
        header.className = 'pipeline-model-card-header';
        header.addEventListener('click', () => {
            this.activeModelId = model.id;
            this.stateManager.setActiveModel(model.id);
            this.saveSettings();
            this.render();
        });

        const leftGroup = document.createElement('div');
        leftGroup.className = 'pipeline-model-header-left';

        const caret = document.createElement('span');
        caret.className = 'pipeline-caret';
        caret.textContent = isCollapsed ? '▶' : '▼';
        caret.title = isCollapsed ? `Expand model (${model.name || model.id})` : `Collapse model (${model.name || model.id})`;
        caret.setAttribute('aria-label', isCollapsed ? `Expand model` : `Collapse model`);
        caret.addEventListener('click', (e) => {
            e.stopPropagation();
            if (this.collapsedModels.has(model.id)) {
                this.collapsedModels.delete(model.id);
            } else {
                this.collapsedModels.add(model.id);
            }
            this.saveSettings();
            this.render();
        });

        leftGroup.appendChild(caret);

        if (stageInfo?.isChildStage) {
            const stageBadge = document.createElement('span');
            stageBadge.className = 'pipeline-stage-badge';
            stageBadge.textContent = `Stage ${stageInfo.stageIndex}/${stageInfo.totalStages}`;
            stageBadge.title = stageInfo.stageIndex === 1
                ? 'Stage 1: Upstream Source Model'
                : `Stage ${stageInfo.stageIndex}: Remapped Target Model`;
            leftGroup.appendChild(stageBadge);
        }

        const nameEl = document.createElement('span');
        nameEl.className = 'pipeline-model-name';
        nameEl.textContent = model.name || model.id;
        nameEl.title = `Double-click or press F2 to rename ${model.name || model.id}`;
        nameEl.addEventListener('dblclick', (e) => {
            e.stopPropagation();
            this.startModelRename(model, nameEl);
        });
        leftGroup.appendChild(nameEl);

        const solverSummary = this.getModelSolverSummary(model);
        const solverPill = document.createElement('span');
        solverPill.className = 'pipeline-solver-pill';
        solverPill.textContent = solverSummary.label;
        solverPill.style.color = solverSummary.color;
        solverPill.style.borderColor = solverSummary.color;
        leftGroup.appendChild(solverPill);

        if (isActive) {
            const activeBadge = document.createElement('span');
            activeBadge.className = 'pipeline-active-badge';
            activeBadge.textContent = '● ACTIVE';
            activeBadge.title = 'Currently focused / editing model';
            leftGroup.appendChild(activeBadge);
        }

        const rightGroup = document.createElement('div');
        rightGroup.className = 'pipeline-model-header-right';

        const status = this.stateManager.getModelStatus(model.id);
        const isUpstreamRunning = Boolean((window as any).isUpstreamAutoRunningFor?.(model.id));
        const statusBadge = document.createElement('span');
        if (isUpstreamRunning && (status === 'UNINITIALIZED' || status === 'TERMINATED')) {
            statusBadge.className = 'pipeline-status-badge status-running';
            statusBadge.textContent = 'UPSTREAM RUNNING…';
        } else {
            statusBadge.className = `pipeline-status-badge status-${status.toLowerCase()}`;
            statusBadge.textContent = status;
            if (status === 'INCOMPLETE') {
                const completeness = this.stateManager.isModelComplete(model.id);
                if (!completeness.complete && completeness.reason) {
                    statusBadge.title = completeness.reason;
                }
            } else if (status === 'ERROR') {
                this.bindErrorBadgeInteraction(statusBadge, [model.id]);
            }
        }
        rightGroup.appendChild(statusBadge);

        // Execution Action Deck
        const actionDeck = document.createElement('div');
        actionDeck.className = 'pipeline-model-actions';
        actionDeck.style.display = 'inline-flex';
        actionDeck.style.alignItems = 'center';
        actionDeck.style.gap = '3px';
        this.populateModelActionDeck(actionDeck, model, allModels);

        rightGroup.appendChild(actionDeck);

        header.appendChild(leftGroup);
        header.appendChild(rightGroup);

        header.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            this.showModelContextMenu(e, model);
        });

        card.appendChild(header);

        // Remap Connection Info
        const remapInfo = this.getRemapSourceInfo(model, allModels);
        if (remapInfo) {
            const remapEl = document.createElement('div');
            remapEl.className = 'pipeline-remap-link';
            remapEl.title = `Click to focus upstream remap source (${remapInfo.sourceModel.name || remapInfo.sourceModel.id})`;
            remapEl.innerHTML = `<span class="pipeline-remap-link-icon">🔄</span> <span>Remapped from: <strong>${remapInfo.sourceModel.name || remapInfo.sourceModel.id}</strong> (${remapInfo.remapType})</span>`;
            remapEl.addEventListener('click', (e) => {
                e.stopPropagation();
                this.activeModelId = remapInfo.sourceModel.id;
                this.stateManager.setActiveModel(remapInfo.sourceModel.id);
                this.saveSettings();
                this.render();
            });
            card.appendChild(remapEl);
        }

        // Expanded Body with Categorized Node Groups
        if (!isCollapsed) {
            const body = document.createElement('div');
            body.className = 'pipeline-model-body';

            for (const cat of CATEGORIES) {
                const catNodes = model.nodes.filter(n => isNodeTypeInCategory(cat.id, cat.types, n.type));
                if (catNodes.length > 0) {
                    const catGroup = this.createCategoryGroup(cat, catNodes, model);
                    body.appendChild(catGroup);
                }
            }

            const uncategorizedNodes = model.nodes.filter(n => !ALL_CATEGORIZED_TYPES.has(n.type));
            if (uncategorizedNodes.length > 0) {
                const fallbackCat: EntityCategory = {
                    id: 'other',
                    label: 'Other Components',
                    icon: '📦',
                    color: '#90a4ae',
                    types: []
                };
                const catGroup = this.createCategoryGroup(fallbackCat, uncategorizedNodes, model);
                body.appendChild(catGroup);
            }

            if (model.nodes.length === 0) {
                const emptyRow = document.createElement('div');
                emptyRow.className = 'pipeline-empty-state';
                emptyRow.style.padding = '14px 16px';
                emptyRow.style.color = '#64748b';
                emptyRow.style.fontSize = '11px';
                emptyRow.style.textAlign = 'center';
                emptyRow.innerHTML = `<div style="margin-bottom: 8px;">No items in this model</div>`;
                const addEmptyBtn = document.createElement('button');
                addEmptyBtn.className = 'pipeline-tool-btn add-btn';
                addEmptyBtn.textContent = '+ Add Item';
                addEmptyBtn.addEventListener('click', (e) => this.showAddEntityMenu(e, model));
                emptyRow.appendChild(addEmptyBtn);
                body.appendChild(emptyRow);
            }

            card.appendChild(body);
        }

        return card;
    }

    private createToolbar(model: Model, models?: Model[]): HTMLElement {
        const toolbar = document.createElement('div');
        toolbar.className = 'pipeline-toolbar';

        // Add Item Dropdown
        const addBtn = document.createElement('button');
        addBtn.className = 'pipeline-tool-btn add-btn';
        addBtn.textContent = '+ Add Item';
        addBtn.title = 'Add physical solver, mesh, material, charge, geometry, body, or sink item';
        addBtn.addEventListener('click', (e) => this.showAddEntityMenu(e, model));

        // Delete Selected Node
        const deleteBtn = document.createElement('button');
        deleteBtn.className = 'pipeline-tool-btn del-btn';
        deleteBtn.textContent = '🗑 Delete';
        deleteBtn.title = 'Delete selected entity';
        deleteBtn.addEventListener('click', () => {
            if (this.stateManager.selectedNodeId) {
                this.deleteNode(model, this.stateManager.selectedNodeId);
            }
        });

        // Run Entire Workspace Pipeline button
        const runAllBtn = document.createElement('button');
        runAllBtn.className = 'pipeline-tool-btn pipeline-run-all-btn';
        runAllBtn.textContent = '⚡ Run Pipeline';
        runAllBtn.title = 'Execute entire workspace multi-stage simulation pipeline sequentially';
        runAllBtn.addEventListener('click', () => {
            if ((window as any).executeWorkspacePipeline) {
                (window as any).executeWorkspacePipeline();
            } else if ((window as any).executeModelCommand) {
                (window as any).executeModelCommand(model.id, 'EXEC_ALL');
            }
        });

        // Manage Connections Modal
        const connBtn = document.createElement('button');
        connBtn.className = 'pipeline-tool-btn conn-btn';
        connBtn.textContent = '🔗 Connections';
        connBtn.title = 'Manage and wire entity connections in this model (Meshes, Solvers, Detonators, Materials, Objects)';
        connBtn.addEventListener('click', () => {
            new PipelineConnectionModal(this.stateManager, model, () => {
                this.render();
            });
        });

        toolbar.appendChild(addBtn);
        toolbar.appendChild(deleteBtn);
        toolbar.appendChild(connBtn);
        toolbar.appendChild(runAllBtn);

        // Wiring View Mode Toggle (All Wiring vs Focus Wiring)
        const wiringToggleBtn = document.createElement('button');
        wiringToggleBtn.className = `pipeline-tool-btn wiring-toggle-btn ${this.wiringViewMode === 'FOCUS' ? 'is-collapsed' : ''}`;
        wiringToggleBtn.title = this.wiringViewMode === 'ALL'
            ? 'Wiring view: All. Showing all connection badges. Click to switch to Focus mode (collapses wiring for unselected items).'
            : 'Wiring view: Focus. Showing connection badges for selected items only. Click to switch to All mode.';
        wiringToggleBtn.innerHTML = this.wiringViewMode === 'ALL'
            ? '<span class="pipeline-btn-icon">🔗</span> <span>All Wiring</span>'
            : '<span class="pipeline-btn-icon">🎯</span> <span>Focus Wiring</span>';
        wiringToggleBtn.addEventListener('click', () => {
            this.wiringViewMode = this.wiringViewMode === 'ALL' ? 'FOCUS' : 'ALL';
            this.saveSettings();
            this.render();
        });
        toolbar.appendChild(wiringToggleBtn);

        // Collapse All / Expand All Toggle
        const allExpanded = this.areAllExpanded();
        const toggleCollapseBtn = document.createElement('button');
        toggleCollapseBtn.className = `pipeline-tool-btn collapse-toggle-btn ${!allExpanded ? 'is-collapsed' : ''}`;
        toggleCollapseBtn.title = allExpanded ? 'Collapse all categories, models and pipelines' : 'Expand all categories, models and pipelines';
        toggleCollapseBtn.innerHTML = allExpanded
            ? '<span class="pipeline-btn-icon">▶</span> <span>Collapse All</span>'
            : '<span class="pipeline-btn-icon">▼</span> <span>Expand All</span>';
        toggleCollapseBtn.addEventListener('click', () => {
            this.toggleCollapseAll();
        });
        toolbar.appendChild(toggleCollapseBtn);

        // View Mode Toggle (if multiple models)
        const allModels = models || this.stateManager.getWorkspaceModels();
        if (allModels.length > 1) {
            const toggleBtn = document.createElement('button');
            toggleBtn.className = `pipeline-mode-toggle-btn ${this.viewMode === 'ALL_MODELS' ? 'active' : ''}`;
            toggleBtn.textContent = this.viewMode === 'ALL_MODELS' ? '🌐 All Models' : '🎯 Focused';
            toggleBtn.title = 'Toggle between full workspace pipeline tree and focused model only';
            toggleBtn.addEventListener('click', () => {
                this.viewMode = this.viewMode === 'ALL_MODELS' ? 'FOCUSED_ONLY' : 'ALL_MODELS';
                this.saveSettings();
                this.render();
            });
            toolbar.appendChild(toggleBtn);
        }

        return toolbar;
    }

    public areAllExpanded(): boolean {
        const allModels = this.stateManager.getWorkspaceModels();
        if (this.collapsedPipelineGroups.size > 0) return false;
        if (this.viewMode === 'ALL_MODELS' && allModels.length > 1) {
            if (this.collapsedModels.size > 0) return false;
        }
        return this.collapsedCategories.size === 0;
    }

    public collapseAll(): void {
        const allModels = this.stateManager.getWorkspaceModels();
        const groups = this.buildPipelineGroups(allModels);
        groups.forEach(g => this.collapsedPipelineGroups.add(g.id));
        allModels.forEach(m => this.collapsedModels.add(m.id));
        CATEGORIES.forEach(c => this.collapsedCategories.add(c.id));
        this.collapsedCategories.add('other');
        this.saveSettings();
        this.render();
    }

    public expandAll(): void {
        this.collapsedPipelineGroups.clear();
        this.collapsedModels.clear();
        this.collapsedCategories.clear();
        this.saveSettings();
        this.render();
    }

    public toggleCollapseAll(): void {
        if (this.areAllExpanded()) {
            this.collapseAll();
        } else {
            this.expandAll();
        }
    }

    private createCategoryGroup(cat: EntityCategory, nodes: Node[], model: Model): HTMLElement {
        const group = document.createElement('div');
        group.className = 'pipeline-group';
        group.dataset.categoryId = cat.id;
        group.style.setProperty('--cat-color', cat.color);

        const isCollapsed = this.collapsedCategories.has(cat.id);
        if (isCollapsed) {
            group.classList.add('collapsed');
        }

        const header = document.createElement('div');
        header.className = 'pipeline-group-header';
        header.addEventListener('click', () => {
            if (this.collapsedCategories.has(cat.id)) {
                this.collapsedCategories.delete(cat.id);
            } else {
                this.collapsedCategories.add(cat.id);
            }
            this.saveSettings();
            this.render();
        });
        header.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            this.showCategoryContextMenu(e, cat, model);
        });

        const caret = document.createElement('span');
        caret.className = 'pipeline-caret';
        caret.textContent = isCollapsed ? '▶' : '▼';
        caret.title = isCollapsed ? `Expand ${cat.label}` : `Collapse ${cat.label}`;
        caret.setAttribute('aria-label', isCollapsed ? `Expand ${cat.label}` : `Collapse ${cat.label}`);
        caret.addEventListener('click', (e) => {
            e.stopPropagation();
            if (this.collapsedCategories.has(cat.id)) {
                this.collapsedCategories.delete(cat.id);
            } else {
                this.collapsedCategories.add(cat.id);
            }
            this.saveSettings();
            this.render();
        });

        const catIcon = document.createElement('span');
        catIcon.className = 'pipeline-cat-icon';
        catIcon.textContent = cat.icon;

        const catLabel = document.createElement('span');
        catLabel.className = 'pipeline-cat-label';
        catLabel.textContent = cat.label;

        const catCount = document.createElement('span');
        catCount.className = 'pipeline-cat-count';
        catCount.textContent = `${nodes.length}`;

        const catQuickAdd = document.createElement('button');
        catQuickAdd.className = 'pipeline-cat-quick-add';
        catQuickAdd.textContent = '+';
        catQuickAdd.title = `Add ${cat.label} item`;
        catQuickAdd.addEventListener('click', (e) => {
            e.stopPropagation();
            this.showAddCategoryItemMenu(e, cat, model);
        });

        header.appendChild(caret);
        header.appendChild(catIcon);
        header.appendChild(catLabel);
        header.appendChild(catCount);
        header.appendChild(catQuickAdd);
        group.appendChild(header);

        if (!isCollapsed) {
            const list = document.createElement('div');
            list.className = 'pipeline-node-list';

            nodes.forEach(node => {
                const nodeItem = this.createNodeItem(node, cat, model);
                list.appendChild(nodeItem);
            });

            group.appendChild(list);
        }

        return group;
    }

    private createNodeItem(node: Node, cat: EntityCategory, model: Model): HTMLElement {
        const nodeContainer = document.createElement('div');
        nodeContainer.className = 'pipeline-node-entry';

        const item = document.createElement('div');
        item.className = 'pipeline-node-item';
        item.dataset.nodeId = node.id;

        const isNodeSelected = this.stateManager.selectedNodeId === node.id && this.stateManager.getSelectedSliceIndex() === null;
        if (isNodeSelected) {
            item.classList.add('selected');
            nodeContainer.classList.add('selected');
        }

        // Visibility Toggle (Eye)
        let isVisible = node.parameters.visible !== false && !node.parameters.hidden;
        if (isParticleObject3DNode(node.type) || node.type === 'MPMObject2D') {
            const hasSTL = !!node.parameters?.stl_file || node.parameters?.shape_type === 'STL';
            const mpmVis = node.parameters.showMPMParticles !== false;
            const stlVis = hasSTL ? (node.parameters.show_stl !== false) : false;
            if (!mpmVis && !stlVis) {
                isVisible = false;
            }
        }
        const eyeBtn = document.createElement('button');
        eyeBtn.className = `pipeline-eye-btn ${isVisible ? 'visible' : 'hidden'}`;
        eyeBtn.innerHTML = isVisible ? EYE_OPEN_SVG : EYE_CLOSED_SVG;
        eyeBtn.title = isVisible ? 'Hide in viewports' : 'Show in viewports';
        eyeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            isVisible = !isVisible;
            this.toggle3DObjectVisibility(node, isVisible, model);
        });

        // Type color badge
        const badge = document.createElement('span');
        badge.className = 'pipeline-type-badge';
        badge.style.backgroundColor = cat.color;

        // Label
        const label = document.createElement('span');
        label.className = 'pipeline-node-label';
        label.textContent = this.getNodeDisplayName(node);
        label.title = `${node.type} (ID: ${node.id}) — Double-click or press F2 to rename`;

        // Double click anywhere on node item or label to rename in-place
        const triggerRename = (e: MouseEvent) => {
            e.stopPropagation();
            this.startInPlaceRename(node, label);
        };
        item.addEventListener('dblclick', triggerRename);
        label.addEventListener('dblclick', triggerRename);

        // Type descriptor chip (Compact Spec Pill, right-aligned)
        const typeChip = document.createElement('span');
        typeChip.className = 'pipeline-type-chip';
        typeChip.textContent = this.getNodeTypeSummary(node, model);
        typeChip.title = `${node.type}: ${this.getNodeTypeTooltip(node)}`;

        // Connection status chip & quick actions
        const connChip = this.createNodeConnectionChip(node, model);

        // FEM Model Setup & Preprocessor Quick Action Chip
        const isFemNode = node.type === 'FEMObject3D' || node.type === 'FEMDomain3D' || node.type === 'LSDynaImporter3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D' || node.type === 'FEMFSICoupler3D' || !!node.parameters?.fem_setup;
        let femSetupBtn: HTMLElement | null = null;
        if (isFemNode) {
            femSetupBtn = document.createElement('button');
            femSetupBtn.className = 'pipeline-conn-chip pipeline-fem-setup-btn';
            femSetupBtn.style.background = 'rgba(0, 229, 255, 0.15)';
            femSetupBtn.style.borderColor = 'rgba(0, 229, 255, 0.5)';
            femSetupBtn.style.color = '#00e5ff';
            femSetupBtn.style.cursor = 'pointer';
            femSetupBtn.style.fontWeight = '600';
            femSetupBtn.textContent = '⚡ Setup';
            femSetupBtn.title = 'Open FEM Model Setup & Preprocessor (Edit Parts, Elements, Formulations, Materials, BCs)';
            femSetupBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                new FEMSetupModal(this.stateManager, node, model, () => this.render());
            });
        }

        // File / Folder Quick Action Chip (STL, LS-DYNA .k, VTK Dir, Gauge Dir / Sensor File)
        const fileSpec = this.getNodePrimaryFileTarget(node);
        let fileQuickGroup: HTMLElement | null = null;
        if (fileSpec) {
            const rawVal = String(node.parameters?.[fileSpec.key] ?? '').trim();
            const hasInlineDeck = fileSpec.key === 'k_file' && typeof node.parameters?.deck_content === 'string' && node.parameters.deck_content.trim() !== '';
            const hasVal = (rawVal !== '' && rawVal !== 'None specified') || hasInlineDeck;
            const shortVal = rawVal && rawVal !== 'None specified'
                ? (rawVal.replace(/\\/g, '/').replace(/\/+$/, '').split('/').pop() || rawVal)
                : (hasInlineDeck ? 'Inline .k Deck' : `Select ${fileSpec.label}...`);

            fileQuickGroup = document.createElement('span');
            fileQuickGroup.style.display = 'inline-flex';
            fileQuickGroup.style.alignItems = 'center';
            fileQuickGroup.style.gap = '2px';

            const browseChip = document.createElement('button');
            browseChip.className = `pipeline-conn-chip ${!hasVal && !fileSpec.isFolder ? 'unconnected' : ''}`;
            browseChip.style.cursor = 'pointer';
            browseChip.style.maxWidth = '150px';
            browseChip.style.overflow = 'hidden';
            browseChip.style.textOverflow = 'ellipsis';
            browseChip.style.whiteSpace = 'nowrap';
            browseChip.textContent = `${fileSpec.isFolder ? '📁' : '📂'} ${shortVal}`;
            browseChip.title = `${fileSpec.label}: ${rawVal || (hasInlineDeck ? '(Inline deck_content)' : 'Not set')}\nClick to browse host ${fileSpec.isFolder ? 'directory' : 'file'}...`;
            browseChip.addEventListener('click', (e) => {
                e.stopPropagation();
                this.browseNodeFileOrFolder(node, model);
            });

            const recentChip = document.createElement('button');
            recentChip.className = 'pipeline-conn-chip';
            recentChip.style.cursor = 'pointer';
            recentChip.style.padding = '1px 5px';
            recentChip.textContent = '🕒';
            recentChip.title = fileSpec.isFolder
                ? `Set ${fileSpec.label} from Recent Folders`
                : `Browse ${fileSpec.label} starting in a Recent Folder`;
            recentChip.addEventListener('click', (e) => {
                e.stopPropagation();
                showRecentFoldersQuickMenu(
                    recentChip,
                    (folderPath) => {
                        if (fileSpec.isFolder) {
                            this.applyNodeFileOrFolderValue(node, model, fileSpec.key, folderPath);
                        } else {
                            this.browseNodeFileOrFolder(node, model, folderPath);
                        }
                    },
                    {
                        title: fileSpec.isFolder ? `Set ${fileSpec.label}` : `Open ${fileSpec.label} from Folder`,
                        onBrowse: () => this.browseNodeFileOrFolder(node, model)
                    }
                );
            });

            fileQuickGroup.appendChild(browseChip);
            fileQuickGroup.appendChild(recentChip);
        }

        const hasWiring = !!connChip || !!femSetupBtn || !!fileQuickGroup;

        item.appendChild(eyeBtn);
        item.appendChild(badge);
        item.appendChild(label);

        // In Focus mode: if not selected, add compact wiring indicator pill to line 1
        if (hasWiring && this.wiringViewMode === 'FOCUS') {
            const hasUnconnected = (connChip ? (connChip.classList.contains('unconnected') || !!connChip.querySelector('.unconnected')) : false)
                || (fileQuickGroup ? !!fileQuickGroup.querySelector('.unconnected') : false);
            const focusPill = document.createElement('span');
            focusPill.className = `pipeline-conn-focus-pill ${hasUnconnected ? 'warn' : ''}`;
            focusPill.textContent = hasUnconnected ? '⚠️ Unwired' : '🔗 Wired';
            focusPill.title = hasUnconnected ? 'Unassigned connections or file paths! Click node to inspect.' : 'Connections active. Click node to inspect wiring.';
            item.appendChild(focusPill);
        }

        item.appendChild(typeChip);

        if (node.type === 'MPMDomain3D') {
            const switchSphBtn = document.createElement('button');
            switchSphBtn.className = 'pipeline-conn-chip';
            switchSphBtn.style.background = 'rgba(56, 189, 248, 0.16)';
            switchSphBtn.style.borderColor = 'rgba(56, 189, 248, 0.55)';
            switchSphBtn.style.color = '#38bdf8';
            switchSphBtn.style.cursor = 'pointer';
            switchSphBtn.style.fontWeight = '600';
            switchSphBtn.style.marginLeft = '4px';
            switchSphBtn.textContent = '💧 Switch to γ-SPH 3D';
            switchSphBtn.title = 'Convert this MPM 3D domain in-place to Gamma-SPH 3D, preserving all shared parameters and all connected parts, meshes, detonators, gauges, and sinks';
            switchSphBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.convertParticleSolverDomain3D(model, node, 'SPHDomain3D');
            });
            item.appendChild(switchSphBtn);

            const switchFemBtn = document.createElement('button');
            switchFemBtn.className = 'pipeline-conn-chip';
            switchFemBtn.style.background = 'rgba(0, 229, 255, 0.15)';
            switchFemBtn.style.borderColor = 'rgba(0, 229, 255, 0.5)';
            switchFemBtn.style.color = '#00e5ff';
            switchFemBtn.style.cursor = 'pointer';
            switchFemBtn.style.fontWeight = '600';
            switchFemBtn.style.marginLeft = '4px';
            switchFemBtn.textContent = '🧊 → Voxel FEM';
            switchFemBtn.title = 'Clone this MPM 3D model into a non-destructive sibling Voxelised GPU FEM (Element Pinball) model';
            switchFemBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.cloneMPMModelAsVoxelFEM(model, node);
            });
            item.appendChild(switchFemBtn);
        } else if (node.type === 'SPHDomain3D') {
            const switchMpmBtn = document.createElement('button');
            switchMpmBtn.className = 'pipeline-conn-chip';
            switchMpmBtn.style.background = 'rgba(16, 185, 129, 0.16)';
            switchMpmBtn.style.borderColor = 'rgba(52, 211, 153, 0.55)';
            switchMpmBtn.style.color = '#34d399';
            switchMpmBtn.style.cursor = 'pointer';
            switchMpmBtn.style.fontWeight = '600';
            switchMpmBtn.style.marginLeft = '4px';
            switchMpmBtn.textContent = '✨ Switch to MPM 3D';
            switchMpmBtn.title = 'Convert this Gamma-SPH 3D domain in-place to MPM 3D, preserving all shared parameters and all connected parts, meshes, detonators, gauges, and sinks';
            switchMpmBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.convertParticleSolverDomain3D(model, node, 'MPMDomain3D');
            });
            item.appendChild(switchMpmBtn);
        }

        if (node.type === 'FEMDomain3D') {
            const contactStr = String(node.parameters?.contact_search_method || 'Hierarchical Octave Hash Grid (Multi-Scale)');
            const isPinball = contactStr.includes('Pinball');
            const isLBVH = contactStr.includes('LBVH') || contactStr.includes('Linear BVH');
            const erodeDebris = node.parameters?.erode_to_pinballs !== false;
            const contactPill = document.createElement('button');
            contactPill.className = 'pipeline-conn-chip';
            contactPill.style.cursor = 'pointer';
            contactPill.style.marginLeft = '4px';
            if (isPinball) {
                contactPill.style.background = 'rgba(0, 229, 255, 0.16)';
                contactPill.style.borderColor = 'rgba(0, 229, 255, 0.55)';
                contactPill.style.color = '#00e5ff';
                contactPill.style.fontWeight = '600';
                contactPill.textContent = erodeDebris ? '● Pinball Contact' : '● Pinball (No Debris)';
            } else {
                contactPill.style.background = 'rgba(148, 163, 184, 0.14)';
                contactPill.style.borderColor = 'rgba(148, 163, 184, 0.35)';
                contactPill.style.color = '#94a3b8';
                contactPill.textContent = isLBVH ? 'LBVH Contact' : 'Octave Grid';
            }
            contactPill.title = `Active FEM Contact: ${contactStr}. Click to switch contact method.`;
            contactPill.addEventListener('click', (e) => {
                e.stopPropagation();
                this.showQuickAssignPopup({
                    anchorEl: contactPill,
                    title: 'FEM 3D Contact Method',
                    currentId: contactStr,
                    hideNoneOption: true,
                    model,
                    candidateNodes: [
                        {
                            id: 'Element Pinball (Eroding Self-Contact)',
                            label: '● Element Pinball (Eroding Self-Contact)',
                            sublabel: 'Surface-only 4-octave hash + free debris pinballs (recommended for Voxel FEM)'
                        },
                        {
                            id: 'Hierarchical Octave Hash Grid',
                            label: 'Hierarchical Octave Hash Grid',
                            sublabel: 'Node-to-segment multi-scale contact'
                        },
                        {
                            id: 'Linear BVH (Morton Code)',
                            label: 'Linear BVH (Morton Code)',
                            sublabel: 'GPU LBVH triangle/face broad-phase'
                        }
                    ],
                    onSelect: (sel) => {
                        const updates: Record<string, any> = { contact_search_method: sel };
                        if (sel.includes('Pinball')) {
                            updates.erode_to_pinballs = true;
                        }
                        this.stateManager.updateNodeParameters(node.id, updates);
                        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                        this.render();
                    }
                });
            });
            item.appendChild(contactPill);
        }

        // Click to select node
        item.addEventListener('click', (e) => {
            e.stopPropagation();
            this.stateManager.setSelectedSliceIndex(null);
            this.selectedGaugeIndex = null;
            this.activeModelId = model.id;
            this.stateManager.selectNode(model.id, node.id);
            this.saveSettings();
            this.updateSelectionHighlight();
        });

        // Mouse enter / leave for 3D viewport hover highlighting
        item.addEventListener('mouseenter', () => {
            this.stateManager.setHoveredNode(node.id);
        });
        item.addEventListener('mouseleave', () => {
            this.stateManager.setHoveredNode(null);
        });

        // Context menu
        item.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            this.showNodeContextMenu(e, node, model);
        });

        nodeContainer.appendChild(item);

        // Dedicated Wiring Row (Line 2)
        if (hasWiring) {
            const wiringRow = document.createElement('div');
            wiringRow.className = 'pipeline-wiring-row';
            wiringRow.dataset.nodeId = node.id;
            if (isNodeSelected) wiringRow.classList.add('selected');
            if (this.wiringViewMode === 'FOCUS' && !isNodeSelected) {
                wiringRow.classList.add('wiring-collapsed');
            }

            const branch = document.createElement('span');
            branch.className = 'pipeline-wiring-branch';
            branch.textContent = '↳';

            const chipsGroup = document.createElement('div');
            chipsGroup.className = 'pipeline-wiring-chips';

            if (connChip) {
                chipsGroup.appendChild(connChip);
            }
            if (fileQuickGroup) {
                chipsGroup.appendChild(fileQuickGroup);
            }
            if (femSetupBtn) {
                chipsGroup.appendChild(femSetupBtn);
            }

            wiringRow.appendChild(branch);
            wiringRow.appendChild(chipsGroup);

            // Clicking whitespace on wiring row selects node
            wiringRow.addEventListener('click', (e) => {
                if (e.target === wiringRow || e.target === branch || e.target === chipsGroup) {
                    item.click();
                }
            });

            // Hover highlighting
            wiringRow.addEventListener('mouseenter', () => {
                this.stateManager.setHoveredNode(node.id);
            });
            wiringRow.addEventListener('mouseleave', () => {
                this.stateManager.setHoveredNode(null);
            });

            // Context menu on wiring row whitespace
            wiringRow.addEventListener('contextmenu', (e) => {
                if (e.target === wiringRow || e.target === branch || e.target === chipsGroup) {
                    e.preventDefault();
                    this.showNodeContextMenu(e, node, model);
                }
            });

            nodeContainer.appendChild(wiringRow);
        }

        // Slices Sub-items under the sliced Domain
        if (this.isSliceDomainNode(node, model)) {
            const slices: any[] = node.parameters.slices || [];
            const childList = document.createElement('div');
            childList.className = 'pipeline-child-list';

            slices.forEach((sl: any, idx: number) => {
                const childItem = this.createSliceItem(node, sl, idx, model);
                childList.appendChild(childItem);
            });

            // Quick Add Slice Button row
            const addSliceRow = document.createElement('div');
            addSliceRow.className = 'pipeline-add-child-row';
            const addSliceBtn = document.createElement('button');
            addSliceBtn.className = 'pipeline-add-child-btn';
            addSliceBtn.innerHTML = '<span>➕</span> <span>Add Slice Plane</span>';
            addSliceBtn.title = `Add a new orthogonal slice plane to ${node.parameters.name || node.id}`;
            addSliceBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.addNewSliceToDomain(node, model);
            });
            addSliceRow.appendChild(addSliceBtn);
            childList.appendChild(addSliceRow);

            nodeContainer.appendChild(childList);
        }

        // Virtual Gauges Sub-items under VirtualGauges node (1D, 2D, and 3D)
        if (node.type === 'VirtualGauges' || (node.type as string) === 'VirtualGauges3D') {
            const isExternal = node.parameters?.source_mode === 'external_file';
            const gauges: any[] = Array.isArray(node.parameters?.gauges) ? node.parameters.gauges : [];
            const childList = document.createElement('div');
            childList.className = 'pipeline-child-list';

            gauges.forEach((g: any, idx: number) => {
                const gaugeItem = this.createGaugeItem(node, g, idx, model, isExternal);
                childList.appendChild(gaugeItem);
                if (this.stateManager.selectedNodeId === node.id && this.selectedGaugeIndex === idx) {
                    const inspectorCard = this.createActiveGaugeInspectionCard(node, idx, model);
                    childList.appendChild(inspectorCard);
                }
            });

            if (!isExternal) {
                const addGaugeRow = document.createElement('div');
                addGaugeRow.className = 'pipeline-add-child-row';
                addGaugeRow.style.display = 'flex';
                addGaugeRow.style.gap = '4px';

                const addGaugeBtn = document.createElement('button');
                addGaugeBtn.className = 'pipeline-add-child-btn';
                addGaugeBtn.style.flex = '1';
                addGaugeBtn.innerHTML = '<span>➕</span> <span>Add Gauge Probe</span>';
                addGaugeBtn.title = `Add a new virtual gauge probe to ${node.parameters?.name || node.id}`;
                addGaugeBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this.addNewGaugeToNode(node, model);
                });
                addGaugeRow.appendChild(addGaugeBtn);

                const plotWaveBtn = document.createElement('button');
                plotWaveBtn.className = 'pipeline-add-child-btn';
                plotWaveBtn.style.flex = '1';
                plotWaveBtn.style.color = '#38bdf8';
                plotWaveBtn.innerHTML = '<span>📈</span> <span>Plot Waveforms</span>';
                plotWaveBtn.title = 'Open Virtual Gauge Time-History Waveforms f(t) in active Workspace Viewport';
                plotWaveBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    window.dispatchEvent(new CustomEvent('blastdemon-open-gauge-waveforms', { detail: { modelId: model.id } }));
                });
                addGaugeRow.appendChild(plotWaveBtn);

                childList.appendChild(addGaugeRow);
            }

            nodeContainer.appendChild(childList);
        }

        // Particle Object Hierarchical Representations (MPM / γ-SPH Particles & CAD / STL Geometry - Directive 18)
        const curConns: any[] = model.connections || (this.stateManager.getCurrentState()?.connections) || [];
        const nType = node.type as string;

        if (isParticleObject3DNode(nType) || nType === 'MPMObject2D') {
            const stlConn = curConns.find((c: any) => (c.toNode === node.id && (c.toPort === 'stl' || c.toPort === 'geometry' || c.toPort === 'cad')) || (c.fromNode === node.id && (c.fromPort === 'stl' || c.fromPort === 'geometry')));
            const stlNode = stlConn ? model.nodes.find(n => n.id === (stlConn.toNode === node.id ? stlConn.fromNode : stlConn.toNode)) : null;
            const hasSTL = !!stlNode || !!node.parameters?.stl_file || node.parameters?.shape_type === 'STL';

            let childList = nodeContainer.querySelector('.pipeline-child-list') as HTMLElement;
            if (!childList) {
                childList = document.createElement('div');
                childList.className = 'pipeline-child-list';
                nodeContainer.appendChild(childList);
            }

            // Sub-item 1: MPM / γ-SPH Particles & Preview Cloud
            const isSPHBody = resolveParticleSolverMode(model.nodes, node, curConns) === 'sph';
            const effObjPpc = resolveMPMCounts(node, model as any).ppc;
            const isParticlesVis = (node.parameters.showMPMParticles !== false) && (node.parameters.visible !== false && !node.parameters.hidden);
            const particlesItem = this.createMarineLayerItem({
                branch: hasSTL ? '├──' : '└──',
                icon: isSPHBody ? '💧' : '✨',
                title: isSPHBody ? 'γ-SPH Particles & Cloud' : 'MPM Particles & Cloud',
                subtitle: `${isSPHBody ? 'γ-SPH' : 'MPM'} Particle Cloud representation (PPC: ${effObjPpc})`,
                methodTag: isSPHBody ? 'γ-SPH' : 'Particles',
                tagText: `PPC ${effObjPpc}`,
                tagColor: '#38bdf8',
                visible: isParticlesVis,
                onToggleVisible: (vis) => {
                    const stlStillVis = hasSTL && (stlNode ? (stlNode.parameters.visible !== false && !stlNode.parameters.hidden && stlNode.parameters.show_stl !== false) : (node.parameters.show_stl !== false));
                    const nodeVis = vis ? true : stlStillVis;
                    const updates: Record<string, any> = {
                        showMPMParticles: vis,
                        visible: nodeVis,
                        hidden: !nodeVis
                    };
                    this.stateManager.updateNodeParametersInPlace(node.id, updates);
                    if (vis) {
                        for (const vp of model.nodes.filter(n => n.type === 'Telemetry3DViewport')) {
                            this.stateManager.updateNodeParametersInPlace(vp.id, { showMPMParticles: true });
                        }
                    } else {
                        const mpmObjs = model.nodes.filter(n => isParticleObject3DNode(n.type) || n.type === 'MPMObject2D');
                        const anyParticlesVis = mpmObjs.some(n => (n.id === node.id ? vis : (n.parameters.showMPMParticles !== false && n.parameters.visible !== false && !n.parameters.hidden)));
                        if (!anyParticlesVis) {
                            for (const vp of model.nodes.filter(n => n.type === 'Telemetry3DViewport')) {
                                this.stateManager.updateNodeParametersInPlace(vp.id, { showMPMParticles: false });
                            }
                        }
                    }
                    this.render({ scrollSelectedIntoView: false });
                },
                onSelect: () => this.stateManager.selectNode(model.id, node.id)
            });
            childList.appendChild(particlesItem);

            // Sub-item 2: Associated CAD / STL Surface Mesh
            if (hasSTL) {
                const stlName = stlNode ? (stlNode.parameters?.name || stlNode.id) : (String(node.parameters?.stl_file || '').split('/').pop() || 'STL Surface');
                const isStlVis = stlNode
                    ? (stlNode.parameters.visible !== false && !stlNode.parameters.hidden && stlNode.parameters.show_stl !== false)
                    : ((node.parameters.show_stl !== false) && (node.parameters.visible !== false && !node.parameters.hidden));
                const stlItem = this.createMarineLayerItem({
                    branch: '└──',
                    icon: '📐',
                    title: `CAD / STL Surface: ${stlName}`,
                    subtitle: `CAD Surface boundary mesh${stlNode ? ` (${stlNode.id})` : ''}`,
                    methodTag: 'CAD Surface',
                    tagText: 'STL CAD',
                    tagColor: '#f59e0b',
                    visible: isStlVis,
                    onToggleVisible: (vis) => {
                        const particlesStillVis = node.parameters.showMPMParticles !== false;
                        const nodeVis = vis ? true : particlesStillVis;
                        this.stateManager.updateNodeParametersInPlace(node.id, {
                            show_stl: vis,
                            visible: nodeVis,
                            hidden: !nodeVis
                        });
                        if (stlNode) {
                            this.stateManager.updateNodeParametersInPlace(stlNode.id, { visible: vis, hidden: !vis, show_stl: vis });
                        }
                        if (vis) {
                            for (const vp of model.nodes.filter(n => n.type === 'Telemetry3DViewport')) {
                                this.stateManager.updateNodeParametersInPlace(vp.id, { show_stl: true });
                            }
                        }
                        this.render({ scrollSelectedIntoView: false });
                    },
                    onSelect: () => {
                        if (stlNode) this.stateManager.selectNode(model.id, stlNode.id);
                        else this.stateManager.selectNode(model.id, node.id);
                    }
                });
                childList.appendChild(stlItem);
            }
        }

        // FEM Assembly & Part Hierarchy (Parts, Sets, Boundary Conditions, Contacts, and STL - Proposal A / Directive 18)
        if (nType === 'FEMObject3D' || nType === 'LSDynaImporter3D' || nType === 'FEMDomain3D' || nType === 'FEMBeam3D' || nType === 'FEMRebar3D') {
            this.renderFEMAssemblySubtree(nodeContainer, node, model, curConns);
        }

        // CAD / STL Geometry Hierarchical Partner Representations (Directive 18)
        if (nType === 'STLGeometry' || nType === 'STLGeometry3D' || nType === 'CADImporter3D' || nType === 'PrimitiveGeometry3D') {
            const partnerConns = curConns.filter((c: any) => (c.toNode === node.id || c.fromNode === node.id));
            const partnerIds = new Set<string>();
            for (const c of partnerConns) {
                const pId = c.toNode === node.id ? c.fromNode : c.toNode;
                const pNode = model.nodes.find(n => n.id === pId);
                if (pNode && ['MPMObject3D', 'SPHObject3D', 'MPMObject2D', 'FEMObject3D', 'LSDynaImporter3D', 'FEMDomain3D', 'SPHDomain3D', 'MPMDomain3D', 'Obstacle3D', 'CFDSolver3D'].includes(pNode.type as string)) {
                    partnerIds.add(pId);
                }
            }

            if (partnerIds.size > 0) {
                let childList = nodeContainer.querySelector('.pipeline-child-list') as HTMLElement;
                if (!childList) {
                    childList = document.createElement('div');
                    childList.className = 'pipeline-child-list';
                    nodeContainer.appendChild(childList);
                }

                // Sub-item 1: CAD Surface Triangles
                const isCadVis = (node.parameters.visible !== false && !node.parameters.hidden && node.parameters.show_stl !== false);
                const cadItem = this.createMarineLayerItem({
                    branch: partnerIds.size > 0 ? '├──' : '└──',
                    icon: '📐',
                    title: 'CAD Surface Triangles',
                    subtitle: 'Boundary surface triangles representation',
                    methodTag: 'CAD Surface',
                    tagText: 'STL Geometry',
                    tagColor: '#f59e0b',
                    visible: isCadVis,
                    onToggleVisible: (vis) => {
                        this.stateManager.updateNodeParametersInPlace(node.id, { show_stl: vis, visible: vis, hidden: !vis });
                        if (vis) {
                            for (const vp of model.nodes.filter(n => n.type === 'Telemetry3DViewport')) {
                                this.stateManager.updateNodeParametersInPlace(vp.id, { show_stl: true });
                            }
                        }
                        this.render({ scrollSelectedIntoView: false });
                    },
                    onSelect: () => this.stateManager.selectNode(model.id, node.id)
                });
                childList.appendChild(cadItem);

                // Sub-items for associated simulation partners
                const pIdArr = Array.from(partnerIds);
                pIdArr.forEach((pId, idx) => {
                    const pNode = model.nodes.find(n => n.id === pId);
                    if (!pNode) return;
                    const isLast = idx === pIdArr.length - 1;
                    const pVis = pNode.parameters.visible !== false && !pNode.parameters.hidden;
                    const isPParticle = isParticleObject3DNode(pNode.type) || isParticleDomain3DNode(pNode.type) || pNode.type === 'MPMObject2D';
                    const isPSPH = isPParticle && resolveParticleSolverMode(model.nodes, pNode, this.stateManager.getCurrentState()?.connections) === 'sph';
                    const isPMPM = isPParticle && !isPSPH;
                    const isPFEM = pNode.type === 'FEMObject3D' || pNode.type === 'LSDynaImporter3D' || pNode.type === 'FEMDomain3D';
                    const icon = isPSPH ? '💧' : (isPMPM ? '✨' : (isPFEM ? '🧱' : '🛡️'));
                    const partnerItem = this.createMarineLayerItem({
                        branch: isLast ? '└──' : '├──',
                        icon: icon,
                        title: `Associated ${pNode.parameters?.name || pNode.id}`,
                        subtitle: `Connected ${pNode.type} multi-physics representation`,
                        methodTag: isPSPH ? 'γ-SPH Particles' : (isPMPM ? 'MPM Particles' : (isPFEM ? 'FEM Mesh' : pNode.type)),
                        tagText: pNode.type,
                        tagColor: isPParticle ? '#38bdf8' : (isPFEM ? '#60a5fa' : '#34d399'),
                        visible: pVis,
                        onToggleVisible: (vis) => {
                            const pUpdates: Record<string, any> = { visible: vis, hidden: !vis };
                            if (isPParticle) pUpdates.showMPMParticles = vis;
                            if (isPFEM) pUpdates.showFEMMesh = vis;
                            this.stateManager.updateNodeParametersInPlace(pNode.id, pUpdates);
                            this.render({ scrollSelectedIntoView: false });
                        },
                        onSelect: () => this.stateManager.selectNode(model.id, pNode.id)
                    });
                    childList.appendChild(partnerItem);
                });
            }
        }

        // Marine Blast Multi-Scale Zonal Hierarchy (Directive 18)
        if (node.type === 'MarineHarbourDomain' || (node.type === 'CFDSolver3D' && node.parameters?.init_mode === 'Hydrostatic_Stratified_3D')) {
            let childList = nodeContainer.querySelector('.pipeline-child-list') as HTMLElement;
            if (!childList) {
                childList = document.createElement('div');
                childList.className = 'pipeline-child-list';
                nodeContainer.appendChild(childList);
            }

            const waterZ = node.parameters?.water_surface_z ?? 10.0;
            const seabedZ = node.parameters?.seabed_surface_z ?? 2.0;
            const sleeveR = node.parameters?.nearfield_sleeve_radius ?? 2.5;
            const breach = node.parameters?.vertical_sleeve_breach === true;
            const k0 = node.parameters?.k0_earth_pressure ?? 0.50;
            const bedType = node.parameters?.seabed_mesh_type || 'Hybrid_MPM_Crater_FEM_FarField';

            // 1. Atmospheric Air
            const airConn = model.connections?.find(c => (c.toNode === node.id && (c.toPort === 'air' || c.toPort === 'ambient_air')) || (c.fromNode === node.id && (c.fromPort === 'air' || c.fromPort === 'ambient_air')));
            const airMatNode = airConn ? model.nodes.find(n => n.id === (airConn.toNode === node.id ? airConn.fromNode : airConn.toNode)) : model.nodes.find(n => n.type === 'Material' && isIdealGasAirMaterial(n.parameters));

            const airItem = this.createMarineLayerItem({
                branch: '├──',
                icon: '🌫️',
                title: 'Atmospheric Air',
                methodTag: 'Eulerian CFD',
                subtitle: airMatNode ? `Eulerian CFD, Ideal Gas (${airMatNode.parameters?.name || airMatNode.id})` : 'Eulerian CFD, Ideal Gas, Transmitting Sky',
                tagText: `z > ${waterZ}m`,
                tagColor: '#38bdf8',
                onClick: (anchorEl) => {
                    const candidates: { id: string; label: string; sublabel?: string }[] = [];
                    if (airMatNode) {
                        candidates.push({
                            id: 'open_air_mat',
                            label: `🧪 Inspect Air Material (${airMatNode.parameters?.name || airMatNode.id})`,
                            sublabel: 'View and tune air density, pressure, temperature, gamma in Property Editor'
                        });
                    }
                    [5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 50.0].forEach(z => {
                        candidates.push({
                            id: String(z),
                            label: `Set Water Surface Elevation: z = ${z} m`,
                            sublabel: z === waterZ ? 'Current Setting' : undefined
                        });
                    });
                    this.showQuickAssignPopup({
                        anchorEl,
                        title: 'Atmospheric Air Layer',
                        currentId: airMatNode ? '' : String(waterZ),
                        candidateNodes: candidates,
                        hideNoneOption: true,
                        model,
                        onSelect: (sel) => {
                            if (sel === 'open_air_mat' && airMatNode) {
                                this.stateManager.selectNode(model.id, airMatNode.id);
                            } else {
                                const val = parseFloat(sel);
                                if (!isNaN(val)) {
                                    this.stateManager.updateNodeParameters(node.id, { water_surface_z: val });
                                    this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                    this.render();
                                }
                            }
                        }
                    });
                }
            });
            childList.appendChild(airItem);

            // 2. Water Column
            const waterConn = model.connections?.find(c => (c.toNode === node.id && (c.toPort === 'water' || c.toPort === 'seawater')) || (c.fromNode === node.id && (c.fromPort === 'water' || c.fromPort === 'seawater')));
            const waterMatNode = waterConn ? model.nodes.find(n => n.id === (waterConn.toNode === node.id ? waterConn.fromNode : waterConn.toNode)) : model.nodes.find(n => n.type === 'Material' && isWaterMaterialModel(n.parameters));

            const waterItem = this.createMarineLayerItem({
                branch: '├──',
                icon: '💧',
                title: 'Water Column',
                methodTag: 'Tait Seawater',
                subtitle: waterMatNode ? `Eulerian CFD Far-Field, Tait Seawater (${waterMatNode.parameters?.name || waterMatNode.id})` : 'Eulerian CFD Far-Field, Tait Seawater',
                tagText: `${seabedZ}m < z ≤ ${waterZ}m`,
                tagColor: '#0ea5e9',
                onClick: (anchorEl) => {
                    const candidates: { id: string; label: string; sublabel?: string }[] = [];
                    if (waterMatNode) {
                        candidates.push({
                            id: 'open_water_mat',
                            label: `🧪 Inspect Seawater Material (${waterMatNode.parameters?.name || waterMatNode.id})`,
                            sublabel: 'View and tune Tait B, gamma, sound speed, cavitation cutoff in Property Editor'
                        });
                    }
                    [0.0, 1.0, 2.0, 3.0, 5.0, 8.0].forEach(z => {
                        candidates.push({
                            id: String(z),
                            label: `Set Seabed Mudline Elevation: z = ${z} m`,
                            sublabel: z === seabedZ ? 'Current Setting' : undefined
                        });
                    });
                    this.showQuickAssignPopup({
                        anchorEl,
                        title: 'Seawater Column',
                        currentId: waterMatNode ? '' : String(seabedZ),
                        candidateNodes: candidates,
                        hideNoneOption: true,
                        model,
                        onSelect: (sel) => {
                            if (sel === 'open_water_mat' && waterMatNode) {
                                this.stateManager.selectNode(model.id, waterMatNode.id);
                            } else {
                                const val = parseFloat(sel);
                                if (!isNaN(val)) {
                                    this.stateManager.updateNodeParameters(node.id, { seabed_surface_z: val });
                                    this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                    this.render();
                                }
                            }
                        }
                    });
                }
            });
            childList.appendChild(waterItem);

            // 3. Near-Field Water Sleeve / Water Discretization
            const waterMode = String(node.parameters?.water_discretization_mode || 'LPTP_Phase_Tracking_Sleeve');
            const isPureFVWater = waterMode === 'Pure_FV' || waterMode === 'Pure FV';
            const isLPTPWater = waterMode === 'LPTP_Phase_Tracking_Sleeve' || waterMode === 'LPTP Phase Tracking Sleeve';
            const isFullColLPTP = waterMode === 'Full_Column_LPTP_Cylinder' || waterMode === 'Full Column LPTP Cylinder';
            const isFullColWater = waterMode === 'Full_Column_MPM_Cylinder' || waterMode === 'Full Column MPM Cylinder';
            const ppc = node.parameters?.nearfield_ppc ?? 8;
            let sleeveMethodTag = `LPTP ${ppc} PPC`;
            let sleeveSubtitle = `Lagrangian Phase Tracking (${ppc} PPC), R = ${sleeveR}m, Partition-of-Unity Remap`;
            let sleeveTagText = `LPTP R=${sleeveR}m${breach ? ' (Sky)' : ''}`;
            let sleeveTagColor = '#10b981';

            if (isPureFVWater) {
                sleeveMethodTag = 'Pure Eulerian FV';
                sleeveSubtitle = 'Pure Finite Volume (Unobstructed shockwave propagation, no particles)';
                sleeveTagText = 'Pure FV';
                sleeveTagColor = '#38bdf8';
            } else if (isFullColLPTP) {
                sleeveMethodTag = `LPTP Column ${ppc} PPC`;
                sleeveSubtitle = `Vertical Column Phase Tracking (${ppc} PPC), R = ${sleeveR}m (Mudline to Surface)`;
                sleeveTagText = `LPTP Cyl R=${sleeveR}m`;
                sleeveTagColor = '#06b6d4';
            } else if (waterMode === 'Spherical_MPM_Sleeve' || waterMode === 'Spherical MPM Sleeve') {
                sleeveMethodTag = `MPM ${ppc} PPC`;
                sleeveSubtitle = `Lagrangian Continuum MPM (${ppc} PPC), R = ${sleeveR}m, Tait Water`;
                sleeveTagText = `MPM R=${sleeveR}m${breach ? ' (Sky)' : ''}`;
                sleeveTagColor = '#a855f7';
            } else if (isFullColWater) {
                sleeveMethodTag = `MPM Column ${ppc} PPC`;
                sleeveSubtitle = `Vertical Column MPM Cylinder (${ppc} PPC), R = ${sleeveR}m (Mudline to Surface)`;
                sleeveTagText = `MPM Cyl R=${sleeveR}m`;
                sleeveTagColor = '#c084fc';
            }

            const isWaterSleeveVisible = node.parameters?.show_water_sleeve !== false;
            const sleeveItem = this.createMarineLayerItem({
                branch: '├──',
                icon: isPureFVWater ? '🌊' : (isLPTPWater || isFullColLPTP ? '✨' : '🌀'),
                title: 'Water Discretization',
                methodTag: sleeveMethodTag,
                subtitle: sleeveSubtitle,
                tagText: sleeveTagText,
                tagColor: sleeveTagColor,
                nodeId: node.id,
                childId: 'water_sleeve',
                visible: isPureFVWater ? undefined : isWaterSleeveVisible,
                onToggleVisible: (vis) => {
                    this.stateManager.updateNodeParametersInPlace(node.id, { show_water_sleeve: vis });
                    (window as any).transportController?.onShadingChange?.('show_water_sleeve', vis);
                },
                onSelect: () => {
                    (window as any).transportController?.setSelectedObject?.({
                        objectType: 'MarineHarbourDomain',
                        childId: 'water_sleeve',
                        label: `Water Sleeve (${sleeveTagText})`,
                        nodeId: node.id
                    });
                },
                onClick: (anchorEl) => {
                    const candidates = [
                        { id: 'mode_LPTP_Phase_Tracking_Sleeve', label: '✨ LPTP Phase Tracking Sleeve (Recommended — Robust Interface + Sparsity Safeguard)' },
                        { id: 'mode_Full_Column_LPTP_Cylinder', label: '🌟 Full-Column LPTP Cylinder (Seabed-to-Surface Lagrangian Tracking)' },
                        { id: 'mode_Pure_FV', label: '🌊 Pure Eulerian FV (No Particles — Shockwave Penetrates Fluid)' },
                        { id: 'mode_Spherical_MPM_Sleeve', label: '🌀 Spherical MPM Sleeve (Continuum MPM Cavitation Sleeve)' },
                        { id: 'mode_Full_Column_MPM_Cylinder', label: '🏛️ Full-Column MPM Cylinder (Spanning Seabed to Water Surface)' },
                        { id: 'divider_1', label: '────────── Sizing & Resolution ──────────' },
                        { id: 'toggle_breach', label: breach ? '🔓 Breach: Venting to Sky (Click to Submerge)' : '🔒 Breach: Submerged Only (Click to Vent to Sky)' },
                        { id: 'r_1.5', label: 'Radius R = 1.5 m' },
                        { id: 'r_2.0', label: 'Radius R = 2.0 m' },
                        { id: 'r_2.5', label: 'Radius R = 2.5 m (Default)' },
                        { id: 'r_3.5', label: 'Radius R = 3.5 m' },
                        { id: 'r_5.0', label: 'Radius R = 5.0 m' },
                        { id: 'ppc_8', label: 'Particle Resolution: 8 PPC (Standard 2x2x2)' },
                        { id: 'ppc_27', label: 'Particle Resolution: 27 PPC (High 3x3x3)' },
                        { id: 'ppc_64', label: 'Particle Resolution: 64 PPC (Ultra 4x4x4)' }
                    ];
                    this.showQuickAssignPopup({
                        anchorEl,
                        title: 'Water Discretization Architecture & Sleeve Tuning',
                        currentId: `mode_${waterMode}`,
                        candidateNodes: candidates,
                        hideNoneOption: true,
                        model,
                        onSelect: (sel) => {
                            if (sel.startsWith('divider_')) return;
                            if (sel.startsWith('mode_')) {
                                let mode = sel.replace('mode_', '');
                                if (mode === 'Pure FV') mode = 'Pure_FV';
                                else if (mode === 'LPTP Phase Tracking Sleeve') mode = 'LPTP_Phase_Tracking_Sleeve';
                                else if (mode === 'Full Column LPTP Cylinder') mode = 'Full_Column_LPTP_Cylinder';
                                else if (mode === 'Spherical MPM Sleeve') mode = 'Spherical_MPM_Sleeve';
                                else if (mode === 'Full Column MPM Cylinder') mode = 'Full_Column_MPM_Cylinder';
                                this.stateManager.updateNodeParameters(node.id, { water_discretization_mode: mode });
                            } else if (sel === 'toggle_breach') {
                                this.stateManager.updateNodeParameters(node.id, { vertical_sleeve_breach: !breach });
                            } else if (sel.startsWith('r_')) {
                                const val = parseFloat(sel.replace('r_', ''));
                                if (!isNaN(val)) {
                                    this.stateManager.updateNodeParameters(node.id, { nearfield_sleeve_radius: val });
                                }
                            } else if (sel.startsWith('ppc_')) {
                                const val = parseInt(sel.replace('ppc_', ''), 10);
                                if (!isNaN(val)) {
                                    this.stateManager.updateNodeParameters(node.id, { nearfield_ppc: val });
                                }
                            }
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.render();
                        }
                    });
                }
            });
            childList.appendChild(sleeveItem);

            // Sub-item: Pressurized Casing & Cavity
            const chgConn = model.connections?.find(c => (c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive')) || (c.fromNode === node.id && (c.fromPort === 'charge' || c.fromPort === 'explosive')));
            const chgNode = chgConn ? model.nodes.find(n => n.id === (chgConn.toNode === node.id ? chgConn.fromNode : chgConn.toNode)) : model.nodes.find(n => n.type === 'Charge3D');

            const casingItem = this.createMarineLayerItem({
                branch: '│   └──',
                icon: '⚙️',
                title: 'Pressurized Casing',
                methodTag: 'MPM Metal',
                subtitle: chgNode ? `Eulerian Gas (${chgNode.parameters?.ppc ?? 64} PPC) + MPM Metal Casing (${chgNode.parameters?.name || chgNode.id}: ${chgNode.parameters?.charge_mass ?? '0.85'} kg)` : 'Eulerian Gas + MPM Metal Casing',
                tagText: 'Metal/JWL',
                tagColor: '#eab308',
                onClick: () => {
                    if (chgNode) {
                        this.stateManager.selectNode(model.id, chgNode.id);
                    } else {
                        new PipelineConnectionModal(this.stateManager, model, () => this.render());
                    }
                }
            });
            childList.appendChild(casingItem);

            // 4. Seabed Foundation
            const seabedConn = model.connections?.find(c => (c.toNode === node.id && (c.toPort === 'seabed' || c.toPort === 'elements')) || (c.fromNode === node.id && (c.fromPort === 'seabed' || c.fromPort === 'elements')));
            const seabedNode = seabedConn ? model.nodes.find(n => n.id === (seabedConn.toNode === node.id ? seabedConn.fromNode : seabedConn.toNode)) : model.nodes.find(n => n.type === 'FEMObject3D' || isParticleObject3DNode(n.type));

            const isPureFVBed = bedType === 'Pure_FV';
            const isFullMPMBed = bedType === 'Full_Domain_MPM' || bedType === 'Pure_MPM';
            const isLocalCraterBed = bedType === 'Local_Crater_MPM';
            let bedTagText = bedType === 'Hybrid_MPM_Crater_FEM_FarField' ? 'Hex8 Far-Field' : bedType;
            let bedMethodTag = 'Geotech Soil';
            let bedSubtitle = `Geotechnical Saturated Soil (K₀ = ${k0.toFixed(2)})`;
            let bedTagColor = '#f97316';

            if (isPureFVBed) {
                bedTagText = 'Pure FV Mud';
                bedMethodTag = 'Pure Eulerian FV';
                bedSubtitle = 'Eulerian Multiphase Sediment (Allows shockwave penetration into mudline)';
                bedTagColor = '#06b6d4';
            } else if (isFullMPMBed) {
                bedTagText = 'Full MPM Bed';
                bedMethodTag = 'MPM Soil (Full)';
                bedSubtitle = `Full-Domain Lagrangian MPM Soil Bed (${seabedNode?.parameters?.material_model || 'Drucker-Prager'})`;
                bedTagColor = '#e11d48';
            } else if (isLocalCraterBed) {
                bedTagText = 'Local MPM Crater';
                bedMethodTag = 'MPM Soil (Crater)';
                bedSubtitle = 'Local Crater MPM Box (No Far-Field FEM Mesh)';
                bedTagColor = '#ea580c';
            }

            const seabedItem = this.createMarineLayerItem({
                branch: '└──',
                icon: '🏖️',
                title: 'Seabed Foundation',
                methodTag: bedMethodTag,
                subtitle: bedSubtitle,
                tagText: bedTagText,
                tagColor: bedTagColor,
                onClick: (anchorEl) => {
                    const candidates: { id: string; label: string; sublabel?: string }[] = [];
                    if (seabedNode) {
                        candidates.push({
                            id: 'open_seabed_node',
                            label: `🏗️ Inspect Seabed Solid Body (${seabedNode.parameters?.name || seabedNode.id})`,
                            sublabel: 'View dimensions, element subdivisions, and constitutive model in Property Editor'
                        });
                    }
                    candidates.push(
                        { id: 'Pure_FV', label: '🌊 Pure Eulerian FV Sediment (Allows Shockwave Penetration into Mud)' },
                        { id: 'Hybrid_MPM_Crater_FEM_FarField', label: 'Hybrid MPM Crater + Hex8 FEM Far-Field (Recommended)' },
                        { id: 'Full_Domain_MPM', label: 'Full Domain Lagrangian MPM Bed (Full Width/Depth)' },
                        { id: 'Local_Crater_MPM', label: 'Local Crater Lagrangian MPM Bed' },
                        { id: 'Pure_Hex8_FEM', label: 'Pure Hex8 FEM Mesh' }
                    );
                    this.showQuickAssignPopup({
                        anchorEl,
                        title: 'Seabed Discretization Architecture',
                        currentId: bedType,
                        candidateNodes: candidates,
                        hideNoneOption: true,
                        model,
                        onSelect: (sel) => {
                            if (sel === 'open_seabed_node' && seabedNode) {
                                this.stateManager.selectNode(model.id, seabedNode.id);
                            } else {
                                this.stateManager.updateNodeParameters(node.id, { seabed_mesh_type: sel });
                                this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                this.render();
                            }
                        }
                    });
                }
            });
            childList.appendChild(seabedItem);

            // Sub-item: Soil Scour / Crater Zone
            const isSoilMpm = !isPureFVBed;
            const isSoilMpmVisible = node.parameters?.show_soil_mpm !== false;
            const craterItem = this.createMarineLayerItem({
                branch: '    ├──',
                icon: isPureFVBed ? '🌊' : '💥',
                title: 'Soil Scour Zone',
                methodTag: isPureFVBed ? 'Pure Eulerian FV' : 'MPM Soil',
                subtitle: isPureFVBed ? 'Eulerian Multiphase Sediment (Flux across z = seabed_surface_z)' : `Lagrangian MPM Soil, ${seabedNode?.parameters?.material_model || 'Drucker-Prager'}`,
                tagText: isPureFVBed ? 'Eulerian Mud' : 'MPM Crater',
                tagColor: isPureFVBed ? '#06b6d4' : '#ef4444',
                nodeId: node.id,
                childId: 'seabed_soil',
                visible: isSoilMpm ? isSoilMpmVisible : undefined,
                onToggleVisible: (vis) => {
                    this.stateManager.updateNodeParametersInPlace(node.id, { show_soil_mpm: vis });
                    (window as any).transportController?.onShadingChange?.('show_soil_mpm', vis);
                },
                onSelect: () => {
                    (window as any).transportController?.setSelectedObject?.({
                        objectType: 'MarineHarbourDomain',
                        childId: 'seabed_soil',
                        label: `Soil Scour (${isPureFVBed ? 'Eulerian Mud' : 'MPM Crater'})`,
                        nodeId: node.id
                    });
                },
                onClick: (anchorEl) => {
                    const widthParam = Number(node.parameters?.crater_bed_width ?? 5.0);
                    const depthParam = Number(node.parameters?.crater_bed_depth ?? 3.0);
                    const candidates = [
                        { id: 'w_3.0', label: `Crater Bed Width: 3.0 m ${widthParam === 3.0 ? '✓' : ''}` },
                        { id: 'w_5.0', label: `Crater Bed Width: 5.0 m (Default) ${widthParam === 5.0 ? '✓' : ''}` },
                        { id: 'w_8.0', label: `Crater Bed Width: 8.0 m ${widthParam === 8.0 ? '✓' : ''}` },
                        { id: 'w_12.0', label: `Crater Bed Width: 12.0 m ${widthParam === 12.0 ? '✓' : ''}` },
                        { id: 'divider_c1', label: '────────── Crater Depth ──────────' },
                        { id: 'd_1.5', label: `Crater Bed Depth: 1.5 m ${depthParam === 1.5 ? '✓' : ''}` },
                        { id: 'd_3.0', label: `Crater Bed Depth: 3.0 m (Default) ${depthParam === 3.0 ? '✓' : ''}` },
                        { id: 'd_5.0', label: `Crater Bed Depth: 5.0 m ${depthParam === 5.0 ? '✓' : ''}` }
                    ];
                    this.showQuickAssignPopup({
                        anchorEl,
                        title: 'Soil Scour & Crater MPM Dimensions',
                        currentId: `w_${widthParam}`,
                        candidateNodes: candidates,
                        hideNoneOption: true,
                        model,
                        onSelect: (sel) => {
                            if (sel.startsWith('divider_')) return;
                            if (sel.startsWith('w_')) {
                                const val = parseFloat(sel.replace('w_', ''));
                                if (!isNaN(val)) this.stateManager.updateNodeParameters(node.id, { crater_bed_width: val });
                            } else if (sel.startsWith('d_')) {
                                const val = parseFloat(sel.replace('d_', ''));
                                if (!isNaN(val)) this.stateManager.updateNodeParameters(node.id, { crater_bed_depth: val });
                            }
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.render();
                        }
                    });
                }
            });
            childList.appendChild(craterItem);

            // Sub-item: Far-Field Foundation
            const farfieldItem = this.createMarineLayerItem({
                branch: '    └──',
                icon: isPureFVBed ? '🌊' : '🧱',
                title: 'Far-Field Foundation',
                methodTag: isPureFVBed ? 'Pure Eulerian FV' : 'Hex8 FEM',
                subtitle: isPureFVBed ? 'Eulerian Multiphase Sediment (Eulerian Hydrostatic Soil Column)' : 'Hex8 FEM Mesh, 1-Point Reduced Integration',
                tagText: isPureFVBed ? 'Eulerian Mud' : 'Hex8 FB-Hg',
                tagColor: isPureFVBed ? '#06b6d4' : '#10b981',
                onClick: () => {
                    if (seabedNode) {
                        this.stateManager.selectNode(model.id, seabedNode.id);
                    } else {
                        this.stateManager.selectNode(model.id, node.id);
                    }
                }
            });
            childList.appendChild(farfieldItem);

            // 5. Zonal Absorbing Boundaries (Quiet Ports)
            const meshConn = model.connections?.find(c => (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in')) || (c.fromNode === node.id && c.fromPort === 'mesh'));
            const meshNode = meshConn ? model.nodes.find(n => n.id === (meshConn.toNode === node.id ? meshConn.fromNode : meshConn.toNode)) : model.nodes.find(n => isDomainMesh3DNode(n.type));

            const curSky = String(meshNode?.parameters?.bc_z_max ?? node.parameters?.bc_z_max ?? 'Transmitting');
            const curBed = String(meshNode?.parameters?.bc_z_min ?? node.parameters?.bc_z_min ?? 'Lysmer');
            const bc_x_min = String(meshNode?.parameters?.bc_x_min ?? node.parameters?.bc_x_min ?? 'Transmitting');
            const bc_x_max = String(meshNode?.parameters?.bc_x_max ?? node.parameters?.bc_x_max ?? 'Transmitting');
            const bc_y_min = String(meshNode?.parameters?.bc_y_min ?? node.parameters?.bc_y_min ?? 'Transmitting');
            const bc_y_max = String(meshNode?.parameters?.bc_y_max ?? node.parameters?.bc_y_max ?? 'Transmitting');

            const isQuarterSym = bc_x_min === 'Reflecting' && bc_y_min === 'Reflecting' && bc_x_max === 'Transmitting' && bc_y_max === 'Transmitting';
            const isAllLatRefl = bc_x_min === 'Reflecting' && bc_x_max === 'Reflecting' && bc_y_min === 'Reflecting' && bc_y_max === 'Reflecting';
            const isAllLatTrans = bc_x_min === 'Transmitting' && bc_x_max === 'Transmitting' && bc_y_min === 'Transmitting' && bc_y_max === 'Transmitting';

            const baseDesc = curBed === 'Lysmer' ? 'Lysmer Bedrock' : curBed;
            let boundaryMethodTag = 'Quiet Ports';
            let boundarySubtitle = `Sky: Riemann | Lateral: Zonal Riemann+Lysmer | Base: ${baseDesc}`;
            let boundaryTagText = 'All-Around Quiet';
            let boundaryTagColor = '#10b981';

            if (isQuarterSym) {
                boundaryMethodTag = 'Quarter-Symmetry';
                boundarySubtitle = `Sky: Riemann | Lateral: Corner Reflecting (Xmin/Ymin) + Transmitting (Xmax/Ymax) | Base: ${baseDesc}`;
                boundaryTagText = 'Quarter-Symmetry';
                boundaryTagColor = '#0ea5e9';
            } else if (isAllLatRefl) {
                boundaryMethodTag = 'Confined Basin';
                boundarySubtitle = `Sky: Riemann | Lateral: Reflecting (Quaysides) | Base: ${baseDesc}`;
                boundaryTagText = 'Quayside Walls';
                boundaryTagColor = '#f59e0b';
            } else if (isAllLatTrans) {
                boundaryMethodTag = 'Quiet Ports';
                boundarySubtitle = `Sky: Riemann | Lateral: Zonal Riemann+Lysmer | Base: ${baseDesc}`;
                boundaryTagText = 'All-Around Quiet';
                boundaryTagColor = '#10b981';
            } else if (curBed === 'Reflecting') {
                boundaryMethodTag = 'Rigid Base';
                boundarySubtitle = `Sky: ${curSky} (Riemann) | Lateral: Mixed | Base: Rigid Bedrock`;
                boundaryTagText = 'Rigid Floor';
                boundaryTagColor = '#38bdf8';
            } else {
                boundaryMethodTag = 'Custom Boundaries';
                boundarySubtitle = `Sky: ${curSky} (Riemann) | Lateral: Mixed | Base: ${baseDesc}`;
                boundaryTagText = 'Custom BC';
                boundaryTagColor = '#8b5cf6';
            }

            const boundaryItem = this.createMarineLayerItem({
                branch: '└──',
                icon: '🛡️',
                title: 'Zonal Absorbing Boundaries',
                methodTag: boundaryMethodTag,
                subtitle: boundarySubtitle,
                tagText: boundaryTagText,
                tagColor: boundaryTagColor,
                onClick: (anchorEl) => {
                    const candidates: { id: string; label: string; sublabel?: string }[] = [];
                    if (meshNode) {
                        candidates.push({
                            id: 'open_mesh_node',
                            label: `📐 Inspect ${meshNode.type} Boundaries (${meshNode.parameters?.name || meshNode.id})`,
                            sublabel: 'View and tune individual face boundary conditions and Lysmer dashpot parameters in Property Editor'
                        });
                    }
                    candidates.push(
                        {
                            id: 'preset_open_harbour',
                            label: '🌊 Open Marine Harbour (All-Around Transmitting Sky/Water + Lysmer Bedrock) [Recommended]',
                            sublabel: 'Sky: Riemann outflow | Lateral: Zonal fluid Riemann + soil Lysmer | Bedrock: Lysmer dashpots'
                        },
                        {
                            id: 'preset_confined_basin',
                            label: '🏛️ Confined Harbour Basin (Reflecting Lateral Quay Walls + Open Sky)',
                            sublabel: 'Sky: Riemann outflow | Lateral: Rigid reflective quay walls | Bedrock: Lysmer dashpots'
                        },
                        {
                            id: 'preset_rigid_bedrock',
                            label: '🏔️ Rigid Bedrock Basement (Reflecting Base + Transmitting Lateral & Sky)',
                            sublabel: 'Sky: Riemann outflow | Lateral: Zonal transmitting | Bedrock: Rigid impenetrable floor'
                        }
                    );

                    this.showQuickAssignPopup({
                        anchorEl,
                        title: 'Harbour Boundary Condition Architecture & Presets',
                        currentId: isAllLatRefl ? 'preset_confined_basin' : (curBed === 'Reflecting' ? 'preset_rigid_bedrock' : 'preset_open_harbour'),
                        candidateNodes: candidates,
                        hideNoneOption: true,
                        model,
                        onSelect: (sel) => {
                            if (sel === 'open_mesh_node' && meshNode) {
                                this.stateManager.selectNode(model.id, meshNode.id);
                                return;
                            }
                            let updates: Record<string, string> = {};
                            if (sel === 'preset_open_harbour') {
                                updates = {
                                    bc_z_max: 'Transmitting',
                                    bc_z_min: 'Lysmer',
                                    bc_x_min: 'Transmitting',
                                    bc_x_max: 'Transmitting',
                                    bc_y_min: 'Transmitting',
                                    bc_y_max: 'Transmitting'
                                };
                            } else if (sel === 'preset_confined_basin') {
                                updates = {
                                    bc_z_max: 'Transmitting',
                                    bc_z_min: 'Lysmer',
                                    bc_x_min: 'Reflecting',
                                    bc_x_max: 'Reflecting',
                                    bc_y_min: 'Reflecting',
                                    bc_y_max: 'Reflecting'
                                };
                            } else if (sel === 'preset_rigid_bedrock') {
                                updates = {
                                    bc_z_max: 'Transmitting',
                                    bc_z_min: 'Reflecting',
                                    bc_x_min: 'Transmitting',
                                    bc_x_max: 'Transmitting',
                                    bc_y_min: 'Transmitting',
                                    bc_y_max: 'Transmitting'
                                };
                            }
                            if (meshNode) {
                                this.stateManager.updateNodeParameters(meshNode.id, updates);
                            }
                            this.stateManager.updateNodeParameters(node.id, updates);
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.render();
                        }
                    });
                }
            });
            childList.appendChild(boundaryItem);
        }

        return nodeContainer;
    }

    private isSliceDomainNode(node: Node, model: Model): boolean {
        if (isDomainMesh3DNode(node.type)) {
            return true;
        }
        if (['CFDSolver3D', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'MarineHarbourDomain'].includes(node.type)) {
            const hasMesh = model.nodes.some(n => isDomainMesh3DNode(n.type));
            if (!hasMesh) return true;
        }
        if (node.type === 'Telemetry3DViewport') {
            const hasAnyDomain = model.nodes.some(n => isDomainMesh3DNode(n.type) || [
                'CFDSolver3D',
                'MPMDomain3D',
                'SPHDomain3D',
                'FEMDomain3D', 'MarineHarbourDomain'
            ].includes(n.type));
            if (!hasAnyDomain) return true;
        }
        return false;
    }

    private createSliceItem(domainNode: Node, slice: any, idx: number, model: Model): HTMLElement {
        const item = document.createElement('div');
        item.className = 'pipeline-node-item pipeline-child-item';
        item.dataset.nodeId = domainNode.id;
        item.dataset.sliceIndex = String(idx);

        const currentSelectedSlice = this.stateManager.getSelectedSliceIndex();
        if (this.stateManager.selectedNodeId === domainNode.id && currentSelectedSlice === idx) {
            item.classList.add('selected');
        }

        // Branch connector symbol
        const branch = document.createElement('span');
        branch.className = 'pipeline-branch-symbol';
        branch.textContent = '└─';

        // Visibility Toggle (Eye)
        let isVisible = slice.enabled !== false;
        const eyeBtn = document.createElement('button');
        eyeBtn.className = `pipeline-eye-btn ${isVisible ? 'visible' : 'hidden'}`;
        eyeBtn.innerHTML = isVisible ? EYE_OPEN_SVG : EYE_CLOSED_SVG;
        eyeBtn.title = isVisible ? 'Hide slice plane' : 'Show slice plane';
        eyeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            isVisible = !isVisible;
            slice.enabled = isVisible;
            const currentSlices = [...(domainNode.parameters.slices || [])];
            currentSlices[idx] = { ...slice, enabled: isVisible };
            this.stateManager.updateNodeParametersInPlace(domainNode.id, { slices: currentSlices });
            eyeBtn.innerHTML = isVisible ? EYE_OPEN_SVG : EYE_CLOSED_SVG;
            eyeBtn.className = `pipeline-eye-btn ${isVisible ? 'visible' : 'hidden'}`;
            eyeBtn.title = isVisible ? 'Hide slice plane' : 'Show slice plane';
            (window as any).transportController?.onSliceConfigChange?.(currentSlices);
        });

        // Slice Icon
        const icon = document.createElement('span');
        icon.className = 'pipeline-slice-icon';
        icon.textContent = '🥞';

        // Slice Label
        const axisLabel = getSliceAxisLabel(slice.axis);
        const defaultName = `Slice #${idx} (${axisLabel})`;
        const label = document.createElement('span');
        label.className = 'pipeline-node-label';
        const customName = slice.name || defaultName;
        label.textContent = customName;
        label.title = `${customName} · Domain: ${domainNode.parameters.name || domainNode.id} · Field: ${slice.quantity || 'pressure'} · Colormap: ${slice.colormap || 'rainbow'} (Double-click or F2 to rename)`;

        // Double click to rename slice in-place
        const triggerSliceRename = (e: MouseEvent) => {
            e.stopPropagation();
            this.startInPlaceSliceRename(domainNode, idx, slice, label);
        };
        item.addEventListener('dblclick', triggerSliceRename);
        label.addEventListener('dblclick', triggerSliceRename);

        // Field and Colormap Tag
        const tag = document.createElement('span');
        tag.className = 'pipeline-slice-tag';
        tag.textContent = `${slice.quantity || 'pressure'}`;

        const cmapBadge = document.createElement('span');
        cmapBadge.className = `pipeline-cmap-badge cmap-${slice.colormap || 'rainbow'}`;
        cmapBadge.title = `Colormap: ${slice.colormap || 'rainbow'}`;

        // Quick Delete Button
        const delBtn = document.createElement('button');
        delBtn.className = 'pipeline-child-del-btn';
        delBtn.textContent = '✖';
        delBtn.title = 'Delete slice plane';
        delBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.deleteSliceFromDomain(domainNode, idx, model);
        });

        item.appendChild(branch);
        item.appendChild(eyeBtn);
        item.appendChild(icon);
        item.appendChild(label);
        item.appendChild(tag);
        item.appendChild(cmapBadge);
        item.appendChild(delBtn);

        // Click to select slice
        item.addEventListener('click', (e) => {
            e.stopPropagation();
            this.activeModelId = model.id;
            this.stateManager.selectNode(model.id, domainNode.id);
            this.stateManager.setSelectedSliceIndex(idx);
            this.selectedGaugeIndex = null;
            this.saveSettings();
            (window as any).transportController?.setActiveSliceIndex?.(idx);
            (window as any).transportController?.setSelectedObject?.({
                objectType: 'Slice',
                sliceIndex: idx,
                label: `Slice #${idx} (${getSliceAxisLabel(slice.axis)})`,
                nodeId: domainNode.id
            });
            this.updateSelectionHighlight();
        });

        // Mouse enter / leave for 3D viewport hover highlighting
        item.addEventListener('mouseenter', () => {
            this.stateManager.setHoveredNode(domainNode.id, idx);
        });
        item.addEventListener('mouseleave', () => {
            this.stateManager.setHoveredNode(null);
        });

        // Context menu
        item.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            this.showSliceContextMenu(e, domainNode, slice, idx, model);
        });

        return item;
    }

    private createMarineLayerItem(options: {
        branch: string;
        icon: string;
        title: string;
        subtitle: string;
        methodTag?: string;
        tagText: string;
        tagColor: string;
        nodeId?: string;
        childId?: string;
        visible?: boolean;
        onToggleVisible?: (visible: boolean) => void;
        onSelect?: () => void;
        onClick?: (anchorEl: HTMLElement) => void;
    }): HTMLElement {
        const item = document.createElement('div');
        item.className = 'pipeline-node-item pipeline-child-item';
        item.style.cursor = 'pointer';

        if (options.nodeId) item.dataset.nodeId = options.nodeId;
        if (options.childId) item.dataset.childId = options.childId;

        const branch = document.createElement('span');
        branch.className = 'pipeline-branch-symbol';
        branch.textContent = options.branch;
        item.appendChild(branch);

        // Visibility Toggle (Eye)
        if (options.visible !== undefined) {
            let isVisible = options.visible;
            const eyeBtn = document.createElement('button');
            eyeBtn.className = `pipeline-eye-btn ${isVisible ? 'visible' : 'hidden'}`;
            eyeBtn.innerHTML = isVisible ? EYE_OPEN_SVG : EYE_CLOSED_SVG;
            eyeBtn.title = isVisible ? `Hide ${options.title}` : `Show ${options.title}`;
            eyeBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                isVisible = !isVisible;
                eyeBtn.innerHTML = isVisible ? EYE_OPEN_SVG : EYE_CLOSED_SVG;
                eyeBtn.className = `pipeline-eye-btn ${isVisible ? 'visible' : 'hidden'}`;
                eyeBtn.title = isVisible ? `Hide ${options.title}` : `Show ${options.title}`;
                options.onToggleVisible?.(isVisible);
            });
            item.appendChild(eyeBtn);
        }

        const icon = document.createElement('span');
        icon.className = 'pipeline-slice-icon';
        icon.textContent = options.icon;

        const label = document.createElement('span');
        label.className = 'pipeline-node-label';
        label.textContent = options.title;
        label.title = `${options.title} — ${options.subtitle}. Click to configure.`;

        // Method chip (Compact physics formulation)
        const methodChip = document.createElement('span');
        methodChip.className = 'pipeline-sub-chip';
        methodChip.textContent = options.methodTag || this.getCompactSubLabel(options.title, options.subtitle);
        methodChip.title = options.subtitle;

        // Elevation / Bounds tag
        const tag = document.createElement('span');
        tag.className = 'pipeline-slice-tag';
        tag.style.background = `${options.tagColor}22`;
        tag.style.color = options.tagColor;
        tag.style.borderColor = `${options.tagColor}66`;
        tag.textContent = options.tagText;
        if (options.onClick) {
            tag.style.cursor = 'pointer';
            tag.title = 'Click to configure discretization parameters';
            tag.addEventListener('click', (e) => {
                e.stopPropagation();
                options.onClick!(tag);
            });
        }

        item.appendChild(icon);
        item.appendChild(label);
        item.appendChild(methodChip);
        item.appendChild(tag);

        item.addEventListener('click', (e) => {
            e.stopPropagation();
            if (options.nodeId) {
                const activeModelId = this.stateManager.getAllModels().find(m => m.nodes.some(n => n.id === options.nodeId))?.id || this.activeModelId;
                if (activeModelId) {
                    this.stateManager.setActiveModel(activeModelId);
                    this.stateManager.selectNode(activeModelId, options.nodeId);
                }
                this.selectedChildId = options.childId || null;
                this.stateManager.setSelectedSliceIndex(null);
                this.selectedGaugeIndex = null;
                options.onSelect?.();
                this.updateSelectionHighlight();
            } else if (options.onClick) {
                options.onClick(item);
            }
        });

        return item;
    }

    private getCompactSubLabel(title: string, subtitle: string): string {
        if (title.includes('Air')) return 'Eulerian CFD';
        if (title.includes('Water Column')) return 'Tait Water';
        if (title.includes('Sleeve')) return 'MPM 8 PPC';
        if (title.includes('Casing')) return 'MPM Metal';
        if (title.includes('Seabed Foundation')) return 'Geotech Soil';
        if (title.includes('Crater') || title.includes('Scour')) return 'MPM Soil';
        if (title.includes('Far-Field')) return 'Hex8 FEM';
        if (subtitle.length > 14) return subtitle.slice(0, 13) + '…';
        return subtitle;
    }

    private collapsedFEMSections: Set<string> = new Set();

    private saveFEMSetupToModel(model: Model, femSetup: FEMSetupConfig, primaryNode?: Node, invalidateModel: boolean = true): void {
        const state = this.stateManager.getCurrentState();
        const setupCopy = JSON.parse(JSON.stringify(femSetup)) as FEMSetupConfig;

        // 1. Update FEMDomain3D / FEMFSICoupler3D / LSDynaImporter3D / primaryNode with fem_setup SSOT
        const targets = model.nodes.filter(n =>
            n.type === 'FEMDomain3D' || n.type === 'FEMFSICoupler3D' || n.type === 'LSDynaImporter3D' || (primaryNode && n.id === primaryNode.id)
        );
        for (const tNode of targets) {
            const tUpdates: Record<string, any> = { fem_setup: JSON.parse(JSON.stringify(setupCopy)) };
            if (tNode.type === 'FEMDomain3D') {
                if (setupCopy.merge_coincident_nodes !== undefined) tUpdates.merge_coincident_nodes = setupCopy.merge_coincident_nodes;
                if (setupCopy.node_merge_tolerance !== undefined) tUpdates.node_merge_tolerance = setupCopy.node_merge_tolerance;
            }
            this.stateManager.updateNodeParametersInPlace(tNode.id, tUpdates);
        }

        // 2. Bidirectionally sync part properties back to their linked canvas nodes (Directive 18)
        const vpNodes = model.nodes.filter(n => n.type === 'Telemetry3DViewport' || n.parameters?.fem_part_visibility);
        for (const part of setupCopy.parts) {
            const partVis = part.visible !== false && !part.suppressed;
            if (!part.node_id) continue;
            const cNode = model.nodes.find(n => n.id === part.node_id);
            if (!cNode) continue;
            const matDef = setupCopy.materials.find(m =>
                m.node_id === part.material_assignment ||
                `DECK_MAT_${m.mat_id}` === part.material_assignment ||
                String(m.mat_id) === String(part.material_assignment)
            );
            const updates: Record<string, any> = {};
            const isRebarPart = part.section_type === 'Beam3D' || part.section_type === 'Truss1D';

            if (cNode.type === 'LSDynaImporter3D') {
                if (isRebarPart) {
                    if (matDef?.node_id) updates.rebar_material = matDef.node_id;
                    if (part.section_properties?.diameter !== undefined) updates.rebar_diameter = part.section_properties.diameter;
                    updates.showBeams = partVis;
                    updates.showRebar = partVis;
                } else {
                    if (matDef?.node_id) updates.material = matDef.node_id;
                    updates.showFEMMesh = partVis;
                }
            } else {
                syncFEMPartAndNodeParams(part, updates, true, cNode.type);
                if (matDef?.node_id) updates.material = matDef.node_id;
                if (isRebarPart) {
                    updates.showBeams = partVis;
                    updates.showRebar = partVis;
                } else {
                    updates.showFEMMesh = partVis;
                }
            }
            this.stateManager.updateNodeParametersInPlace(cNode.id, updates);

            for (const vp of vpNodes) {
                const curVis = { ...(vp.parameters?.fem_part_visibility || {}) };
                if (cNode.type === 'LSDynaImporter3D') {
                    curVis[isRebarPart ? `${cNode.id}_beams` : `${cNode.id}_solids`] = partVis;
                } else {
                    curVis[cNode.id] = partVis;
                }
                const vpUpd: Record<string, any> = { fem_part_visibility: curVis };
                if (partVis) {
                    if (isRebarPart) {
                        vpUpd.showBeams = true;
                        vpUpd.showRebar = true;
                    } else {
                        vpUpd.showFEMMesh = true;
                    }
                }
                this.stateManager.updateNodeParametersInPlace(vp.id, vpUpd);
            }
        }

        if (invalidateModel) {
            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
            if (state) {
                this.stateManager.pushState(state);
            }
        }
        this.render({ scrollSelectedIntoView: false });
    }

    private renderFEMAssemblySubtree(nodeContainer: HTMLElement, node: Node, model: Model, curConns: any[]): void {
        const nType = node.type;
        const femSetup = syncModelFEMSetup(model, getLSDynaDeckMeta);
        const selectedFEMEntity = this.stateManager.getSelectedFEMEntity();

        let childList = nodeContainer.querySelector('.pipeline-child-list') as HTMLElement;
        if (!childList) {
            childList = document.createElement('div');
            childList.className = 'pipeline-child-list';
            nodeContainer.appendChild(childList);
        }

        const sectionChoices: { id: FEMSectionType; label: string; sublabel: string }[] = [
            { id: 'SolidHex8', label: '🧱 SolidHex8 (1-pt B-Bar + Hourglass)', sublabel: 'Standard explicit 8-node hexahedron with physical hourglass control' },
            { id: 'SolidHex8_SRI', label: '🛡️ SolidHex8_SRI (Selective Reduced 2x2x2)', sublabel: 'Locking-free 8-pt deviatoric + 1-pt volumetric (zero hourglass energy)' },
            { id: 'SolidHex8_Full', label: '📐 SolidHex8_Full (Full 2x2x2 Gauss)', sublabel: 'Full 8-point Gauss quadrature hexahedron' },
            { id: 'SolidTet4', label: '🔺 SolidTet4 (4-Node P1 Tetrahedron)', sublabel: '1-point constant strain P1 tetrahedron' },
            { id: 'SolidTet4_ANP', label: '💎 SolidTet4_ANP (Avg Nodal Pressure)', sublabel: 'Locking-free Joldes-Wittek-Miller average nodal pressure Tet4' },
            { id: 'Beam3D', label: '⛓️ Beam3D (Hughes-Liu 3D Beam / Rebar)', sublabel: '6-DOF 2-node structural frame or embedded reinforcing bar' },
            { id: 'Truss1D', label: '📏 Truss1D (Axial Cable / Tie Rod)', sublabel: '3-DOF axial tension/compression bar element' }
        ];

        const resolveMaterialDef = (part: FEMPartConfig) => {
            return femSetup.materials.find(m =>
                m.node_id === part.material_assignment ||
                `DECK_MAT_${m.mat_id}` === part.material_assignment ||
                String(m.mat_id) === String(part.material_assignment)
            );
        };

        const renderPartRow = (part: FEMPartConfig, isLast: boolean, ownerNode: Node) => {
            const matDef = resolveMaterialDef(part);
            const matName = matDef ? matDef.name : (part.material_assignment || 'Unassigned');
            const isSelected = this.stateManager.getSelectedNodeId() === ownerNode.id &&
                               selectedFEMEntity?.type === 'part' &&
                               Number(selectedFEMEntity.id) === Number(part.part_id);

            const row = document.createElement('div');
            row.className = `pipeline-node-item pipeline-child-item ${isSelected ? 'selected' : ''}`;
            row.style.cursor = 'pointer';
            row.style.display = 'flex';
            row.style.alignItems = 'center';
            row.style.gap = '4px';

            const branch = document.createElement('span');
            branch.className = 'pipeline-branch-symbol';
            branch.textContent = isLast ? '└──' : '├──';
            row.appendChild(branch);

            // Visibility / Suppression toggle
            const isVis = part.visible !== false && !part.suppressed;
            const eyeBtn = document.createElement('button');
            eyeBtn.className = `pipeline-eye-btn ${isVis ? 'visible' : 'hidden'}`;
            eyeBtn.innerHTML = isVis ? EYE_OPEN_SVG : EYE_CLOSED_SVG;
            eyeBtn.title = isVis ? `Hide / Suppress Part "${part.name}"` : `Show / Unsuppress Part "${part.name}"`;
            eyeBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                part.visible = !isVis;
                this.saveFEMSetupToModel(model, femSetup, ownerNode, false);
            });
            row.appendChild(eyeBtn);

            // Color dot + Part Icon
            const colorDot = document.createElement('span');
            colorDot.style.width = '8px';
            colorDot.style.height = '8px';
            colorDot.style.borderRadius = '50%';
            colorDot.style.background = part.color || getPartColor(part.part_id - 1);
            colorDot.style.flexShrink = '0';
            colorDot.style.boxShadow = `0 0 4px ${part.color || '#38bdf8'}88`;
            row.appendChild(colorDot);

            const label = document.createElement('span');
            label.className = 'pipeline-node-label';
            label.style.flex = '1';
            label.style.minWidth = '60px';
            label.style.overflow = 'hidden';
            label.style.textOverflow = 'ellipsis';
            label.style.whiteSpace = 'nowrap';
            label.textContent = `P${part.part_id}: ${part.name}`;
            label.title = `Part ${part.part_id}: ${part.name} (${(part.num_elements || 0).toLocaleString()} elements · ${part.section_type} · ${matName}). Click to inspect in Property Grid.`;
            row.appendChild(label);

            // 1-Click Section Type Chip
            const secChip = document.createElement('span');
            secChip.className = 'pipeline-sub-chip';
            secChip.style.cursor = 'pointer';
            secChip.textContent = part.section_type.replace('Solid', '');
            secChip.title = `Section Formulation: ${part.section_type} (Click to change element formulation)`;
            secChip.addEventListener('click', (e) => {
                e.stopPropagation();
                this.showQuickAssignPopup({
                    anchorEl: secChip,
                    title: `Section Formulation — ${part.name}`,
                    currentId: part.section_type,
                    hideNoneOption: true,
                    model,
                    candidateNodes: sectionChoices.map(sc => ({
                        id: sc.id,
                        label: sc.label,
                        sublabel: sc.sublabel
                    })),
                    onSelect: (newSec) => {
                        if (newSec) {
                            part.section_type = newSec as FEMSectionType;
                            part.element_topology = sectionTypeToTopology(newSec);
                            this.saveFEMSetupToModel(model, femSetup, ownerNode);
                        }
                    }
                });
            });
            row.appendChild(secChip);

            // 1-Click Material Assignment Chip
            const matChip = document.createElement('span');
            matChip.className = 'pipeline-slice-tag';
            const matColor = matDef ? '#81c784' : '#f87171';
            matChip.style.background = `${matColor}20`;
            matChip.style.color = matColor;
            matChip.style.borderColor = `${matColor}66`;
            matChip.style.cursor = 'pointer';
            matChip.style.maxWidth = '95px';
            matChip.style.overflow = 'hidden';
            matChip.style.textOverflow = 'ellipsis';
            matChip.style.whiteSpace = 'nowrap';
            matChip.textContent = `🧪 ${matName}`;
            matChip.title = `Assigned Material: ${matName} (Click to reassign or create material)`;
            matChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates: { id: string; label: string; sublabel?: string }[] = femSetup.materials.map(m => ({
                    id: m.node_id || `DECK_MAT_${m.mat_id}`,
                    label: `🧪 ${m.name}`,
                    sublabel: `${m.model_type} · ρ=${m.density} kg/m³ · E=${(m.youngs_modulus / 1e9).toFixed(1)} GPa`
                }));
                candidates.push({
                    id: 'create_rc_concrete',
                    label: '➕ Create RHT Concrete (48 MPa) Material',
                    sublabel: 'Add a new RHT Concrete Material node and assign to this part'
                });
                candidates.push({
                    id: 'create_rebar_steel',
                    label: '➕ Create Rebar Steel (HD10 / SD400) Material',
                    sublabel: 'Add a new Johnson-Cook / Elasto-Plastic Steel Material node and assign'
                });
                candidates.push({
                    id: 'create_rha_armor',
                    label: '➕ Create RHA Armor Steel Material',
                    sublabel: 'Add a new Rolled Homogeneous Armor Steel Material node and assign'
                });
                this.showQuickAssignPopup({
                    anchorEl: matChip,
                    title: `Assign Material — ${part.name}`,
                    currentId: part.material_assignment,
                    hideNoneOption: true,
                    model,
                    candidateNodes: candidates,
                    onSelect: (sel) => {
                        if (!sel) return;
                        if (!sel.startsWith('create_')) {
                            part.material_assignment = sel;
                            femSetup.material_assignments[part.part_id] = sel;
                            this.saveFEMSetupToModel(model, femSetup, ownerNode);
                        } else {
                            const presetMap: Record<string, { name: string; model: string; preset: string; rho: number; E: number; nu: number; sigY: number }> = {
                                'create_rc_concrete': { name: 'RHT Concrete (48 MPa)', model: 'RHT Concrete', preset: 'Concrete (48 MPa - Kim et al.)', rho: 2314, E: 32.0e9, nu: 0.20, sigY: 48.0e6 },
                                'create_rebar_steel': { name: 'Rebar Steel (HD10)', model: 'Johnson-Cook', preset: 'Reinforcing Steel (SD400 / HD10)', rho: 7850, E: 200.0e9, nu: 0.30, sigY: 400.0e6 },
                                'create_rha_armor': { name: 'RHA Armor Steel', model: 'Johnson-Cook', preset: 'RHA Armor Steel', rho: 7850, E: 205.0e9, nu: 0.29, sigY: 1150.0e6 }
                            };
                            const spec = presetMap[sel];
                            if (spec) {
                                const newNodeId = `mat_${Date.now().toString(36).slice(-4)}`;
                                const newMatNode: Node = {
                                    id: newNodeId,
                                    type: 'Material',
                                    x: ownerNode.x - 220,
                                    y: ownerNode.y + (femSetup.materials.length * 60),
                                    parameters: {
                                        name: spec.name,
                                        material_type: 'Solid',
                                        material_model: spec.model,
                                        preset: spec.preset,
                                        density: spec.rho,
                                        youngs_modulus: spec.E,
                                        poissons_ratio: spec.nu,
                                        yield_stress: spec.sigY
                                    },
                                    inputs: [],
                                    outputs: [{ id: 'material', label: 'Material' }]
                                };
                                model.nodes.push(newMatNode);
                                const state = this.stateManager.getCurrentState();
                                if (state) state.nodes.push(JSON.parse(JSON.stringify(newMatNode)));
                                const nextMatId = femSetup.materials.reduce((mx, m) => Math.max(mx, m.mat_id), 0) + 1;
                                femSetup.materials.push({
                                    mat_id: nextMatId,
                                    name: spec.name,
                                    source: 'canvas_node',
                                    node_id: newNodeId,
                                    model_type: spec.model,
                                    density: spec.rho,
                                    youngs_modulus: spec.E,
                                    poissons_ratio: spec.nu,
                                    yield_stress: spec.sigY,
                                    hardening_modulus: 1.5e9,
                                    failure_strain: 0.20,
                                    parameters: { preset: spec.preset, node_id: newNodeId }
                                });
                                part.material_assignment = newNodeId;
                                femSetup.material_assignments[part.part_id] = newNodeId;
                                this.saveFEMSetupToModel(model, femSetup, ownerNode);
                            }
                        }
                    }
                });
            });
            row.appendChild(matChip);

            row.addEventListener('click', (e) => {
                e.stopPropagation();
                this.stateManager.setActiveModel(model.id);
                this.stateManager.selectNode(model.id, ownerNode.id);
                this.stateManager.setSelectedFEMEntity({ type: 'part', id: part.part_id });
            });

            return row;
        };

        // For individual FEMObject3D / LSDynaImporter3D / FEMBeam3D / FEMRebar3D nodes:
        // Show their linked part(s) and any associated STL CAD surface
        if (nType !== 'FEMDomain3D') {
            const linkedParts = femSetup.parts.filter(p => p.node_id === node.id);
            const stlConn = curConns.find((c: any) => (c.toNode === node.id && (c.toPort === 'stl' || c.toPort === 'geometry' || c.toPort === 'cad')) || (c.fromNode === node.id && (c.fromPort === 'stl' || c.fromPort === 'geometry')));
            const stlNode = stlConn ? model.nodes.find(n => n.id === (stlConn.toNode === node.id ? stlConn.fromNode : stlConn.toNode)) : null;
            const hasSTL = !!stlNode || !!node.parameters?.stl_file || node.parameters?.shape_type === 'STL' || node.parameters?.mesh_source === 'STL Tetrahedral Mesher';

            linkedParts.forEach((p, idx) => {
                const isLast = (idx === linkedParts.length - 1) && !hasSTL;
                childList.appendChild(renderPartRow(p, isLast, node));
            });

            if (hasSTL) {
                const stlName = stlNode ? (stlNode.parameters?.name || stlNode.id) : (String(node.parameters?.stl_file || '').split('/').pop() || 'STL Surface');
                const isStlVis = stlNode
                    ? (stlNode.parameters.visible !== false && !stlNode.parameters.hidden && stlNode.parameters.show_stl !== false)
                    : ((node.parameters.show_stl !== false) && (node.parameters.visible !== false && !node.parameters.hidden));
                const stlItem = this.createMarineLayerItem({
                    branch: '└──',
                    icon: '📐',
                    title: `CAD / STL Surface: ${stlName}`,
                    subtitle: `CAD Surface boundary mesh${stlNode ? ` (${stlNode.id})` : ''}`,
                    methodTag: 'CAD Surface',
                    tagText: 'STL CAD',
                    tagColor: '#f59e0b',
                    visible: isStlVis,
                    onToggleVisible: (vis) => {
                        this.stateManager.updateNodeParametersInPlace(node.id, { show_stl: vis });
                        if (stlNode) {
                            this.stateManager.updateNodeParametersInPlace(stlNode.id, { visible: vis, hidden: !vis, show_stl: vis });
                        }
                        if (vis) {
                            for (const vp of model.nodes.filter(n => n.type === 'Telemetry3DViewport')) {
                                this.stateManager.updateNodeParametersInPlace(vp.id, { show_stl: true });
                            }
                        }
                        this.render({ scrollSelectedIntoView: false });
                    },
                    onSelect: () => {
                        if (stlNode) this.stateManager.selectNode(model.id, stlNode.id);
                        else this.stateManager.selectNode(model.id, node.id);
                    }
                });
                childList.appendChild(stlItem);
            }
            return;
        }

        // For FEMDomain3D: Render the full 4-section interactive FEM Assembly Hierarchy (Proposal A)
        const createSectionHeader = (secKey: string, icon: string, title: string, countText: string, badgeColor: string, onQuickAdd: (btnEl: HTMLElement) => void) => {
            const fullKey = `${node.id}:${secKey}`;
            const isCollapsed = this.collapsedFEMSections.has(fullKey);
            const hdr = document.createElement('div');
            hdr.className = 'pipeline-node-item pipeline-child-item';
            hdr.style.cursor = 'pointer';
            hdr.style.background = 'rgba(255,255,255,0.025)';
            hdr.style.borderTop = '1px solid rgba(255,255,255,0.05)';
            hdr.style.fontWeight = '600';

            const arrow = document.createElement('span');
            arrow.className = 'pipeline-branch-symbol';
            arrow.textContent = isCollapsed ? '▸' : '▾';
            hdr.appendChild(arrow);

            const ic = document.createElement('span');
            ic.className = 'pipeline-slice-icon';
            ic.textContent = icon;
            hdr.appendChild(ic);

            const lbl = document.createElement('span');
            lbl.className = 'pipeline-node-label';
            lbl.style.flex = '1';
            lbl.style.color = '#e2e8f0';
            lbl.textContent = title;
            hdr.appendChild(lbl);

            const cnt = document.createElement('span');
            cnt.className = 'pipeline-sub-chip';
            cnt.style.color = badgeColor;
            cnt.textContent = countText;
            hdr.appendChild(cnt);

            const addBtn = document.createElement('button');
            addBtn.type = 'button';
            addBtn.className = 'pipeline-slice-tag';
            addBtn.style.background = `${badgeColor}22`;
            addBtn.style.color = badgeColor;
            addBtn.style.borderColor = `${badgeColor}66`;
            addBtn.style.cursor = 'pointer';
            addBtn.style.padding = '1px 6px';
            addBtn.textContent = '+ Add';
            addBtn.title = `Add new item to ${title}`;
            addBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                onQuickAdd(addBtn);
            });
            hdr.appendChild(addBtn);

            hdr.addEventListener('click', (e) => {
                e.stopPropagation();
                if (this.collapsedFEMSections.has(fullKey)) {
                    this.collapsedFEMSections.delete(fullKey);
                } else {
                    this.collapsedFEMSections.add(fullKey);
                }
                this.render({ scrollSelectedIntoView: false });
            });

            return { hdr, isCollapsed };
        };

        // 1. PARTS & COMPONENTS SECTION
        const partsHdr = createSectionHeader(
            'parts',
            '🧱',
            'Parts & Components',
            `${femSetup.parts.length} parts`,
            '#38bdf8',
            (btnEl) => {
                this.showQuickAssignPopup({
                    anchorEl: btnEl,
                    title: 'Add Structural Part or Mesh to Assembly',
                    currentId: '',
                    hideNoneOption: true,
                    model,
                    candidateNodes: [
                        { id: 'box_hex8', label: '🧊 Add Primitive Hex8 Box Part', sublabel: 'Structured 8-node hexahedral block (SolidHex8 / SolidHex8_SRI)' },
                        { id: 'plate_hex8', label: '🛡️ Add Solid Plate Part (Hex8 / Tet4)', sublabel: 'Structured solid plate for blast wave / impact loading' },
                        { id: 'cyl_hex8', label: '🛢️ Add Cylindrical Column / Pipe Part', sublabel: 'Structured cylindrical solid component' },
                        { id: 'rebar_beam', label: '⛓️ Add 1D Embedded Rebar / Beam Part', sublabel: 'Hughes-Liu 3D beam reinforcement cage or frame member' },
                        { id: 'import_lsdyna', label: '📂 Import LS-DYNA Keyword Mesh (.k)', sublabel: 'Add an LSDynaImporter3D deck to this multi-part assembly' }
                    ],
                    onSelect: (choice) => {
                        const nextPartId = femSetup.parts.reduce((mx, p) => Math.max(mx, p.part_id), 0) + 1;
                        const defaultMatAssign = femSetup.materials[0]?.node_id || (femSetup.materials[0] ? `DECK_MAT_${femSetup.materials[0].mat_id}` : 'DECK_MAT_1');
                        if (choice === 'import_lsdyna') {
                            const newImpId = `lsdyna_${Date.now().toString(36).slice(-4)}`;
                            const newImpNode: Node = {
                                id: newImpId,
                                type: 'LSDynaImporter3D',
                                x: node.x - 240,
                                y: node.y + (femSetup.parts.length * 70),
                                parameters: {
                                    name: `LS-DYNA Mesh #${nextPartId}`,
                                    k_file: 'concrete_cubicle_30mm.k',
                                    keyword_file: 'concrete_cubicle_30mm.k',
                                    scale_factor: 1.0,
                                    pos_x: 0.0, pos_y: 0.0, pos_z: 0.0,
                                    rot_x: 0.0, rot_y: 0.0, rot_z: 0.0,
                                    target_domain: node.id
                                },
                                inputs: [
                                    { id: 'material', label: 'Material' },
                                    { id: 'rebar_material', label: 'Rebar Material' }
                                ],
                                outputs: [{ id: 'out', label: 'Output' }]
                            };
                            model.nodes.push(newImpNode);
                            model.connections.push({ fromNode: newImpId, fromPort: 'out', toNode: node.id, toPort: 'mesh' });
                            const state = this.stateManager.getCurrentState();
                            if (state) {
                                state.nodes.push(JSON.parse(JSON.stringify(newImpNode)));
                                state.connections.push({ fromNode: newImpId, fromPort: 'out', toNode: node.id, toPort: 'mesh' });
                            }
                            const updatedSetup = syncModelFEMSetup(model, getLSDynaDeckMeta);
                            this.saveFEMSetupToModel(model, updatedSetup, node);
                            return;
                        }

                        const isPlate = choice === 'plate_hex8';
                        const isCyl = choice === 'cyl_hex8';
                        const isBeam = choice === 'rebar_beam';
                        const newObjId = `fem_obj_${Date.now().toString(36).slice(-4)}`;
                        const newPartName = isPlate ? `Solid Plate #${nextPartId}` : (isCyl ? `Cylinder #${nextPartId}` : (isBeam ? `Rebar Frame #${nextPartId}` : `Solid Block #${nextPartId}`));
                        const secType: FEMSectionType = isBeam ? 'Beam3D' : 'SolidHex8';
                        const shapeType = isPlate ? 'Plate' : (isCyl ? 'Cylinder' : 'Box');

                        const newObjNode: Node = {
                            id: newObjId,
                            type: isBeam ? 'FEMBeam3D' : 'FEMObject3D',
                            x: node.x - 240,
                            y: node.y + (femSetup.parts.length * 70),
                            parameters: {
                                name: newPartName,
                                shape_type: shapeType,
                                element_topology: isBeam ? 'Beam3D' : 'Hex8',
                                pos_x: 0.0, pos_y: 0.0, pos_z: 0.5,
                                rot_x: 0.0, rot_y: 0.0, rot_z: 0.0,
                                size_x: 1.0, size_y: isPlate ? 0.05 : 0.3, size_z: 1.0,
                                nx: 10, ny: isPlate ? 2 : 4, nz: 10,
                                target_domain: node.id
                            },
                            inputs: [
                                { id: 'material', label: 'Material' },
                                { id: 'stl', label: 'STL' }
                            ],
                            outputs: [{ id: 'out', label: 'Output' }]
                        };
                        model.nodes.push(newObjNode);
                        model.connections.push({ fromNode: newObjId, fromPort: 'out', toNode: node.id, toPort: 'mesh' });
                        const state = this.stateManager.getCurrentState();
                        if (state) {
                            state.nodes.push(JSON.parse(JSON.stringify(newObjNode)));
                            state.connections.push({ fromNode: newObjId, fromPort: 'out', toNode: node.id, toPort: 'mesh' });
                        }
                        femSetup.parts.push({
                            part_id: nextPartId,
                            name: newPartName,
                            node_id: newObjId,
                            source: 'canvas_node',
                            section_type: secType,
                            section_properties: {
                                thickness: isPlate ? 0.05 : 0.04,
                                diameter: isBeam ? 0.012 : 0.01,
                                hourglass_coeff: 0.03
                            },
                            material_assignment: defaultMatAssign,
                            num_elements: isPlate ? 200 : 400,
                            num_nodes: isPlate ? 363 : 605,
                            bounds: [-0.5, 0.5, -0.15, 0.15, 0.0, 1.0],
                            initial_velocity: [0, 0, 0],
                            visible: true,
                            suppressed: false,
                            color: getPartColor(nextPartId - 1),
                            shape_type: shapeType,
                            pos_x: 0.0, pos_y: 0.0, pos_z: 0.5,
                            rot_x: 0.0, rot_y: 0.0, rot_z: 0.0,
                            size_x: 1.0, size_y: isPlate ? 0.05 : 0.3, size_z: 1.0,
                            nx: 10, ny: isPlate ? 2 : 4, nz: 10
                        });
                        this.saveFEMSetupToModel(model, femSetup, node);
                        this.stateManager.selectNode(model.id, node.id);
                        this.stateManager.setSelectedFEMEntity({ type: 'part', id: nextPartId });
                    }
                });
            }
        );
        childList.appendChild(partsHdr.hdr);
        if (!partsHdr.isCollapsed) {
            femSetup.parts.forEach((p, idx) => {
                childList.appendChild(renderPartRow(p, idx === femSetup.parts.length - 1, node));
            });
        }

        // 2. NODE & ELEMENT SETS SECTION
        const setsHdr = createSectionHeader(
            'sets',
            '📍',
            'Node & Element Sets',
            `${femSetup.sets.length} sets`,
            '#a78bfa',
            (btnEl) => {
                this.showQuickAssignPopup({
                    anchorEl: btnEl,
                    title: 'Create Parametric Node or Element Set',
                    currentId: '',
                    hideNoneOption: true,
                    model,
                    candidateNodes: [
                        { id: 'plane_z_min', label: '📍 Bottom Base Nodes (Plane z = 0.0 m)', sublabel: 'Selects all nodes on the bottom support plane within ±5 mm' },
                        { id: 'plane_z_max', label: '📍 Top Roof Nodes (Plane z = z_max)', sublabel: 'Selects all nodes on the top horizontal plane' },
                        { id: 'plane_x_min', label: '📍 Left / Front Face Nodes (Plane x = 0.0 m)', sublabel: 'Selects all nodes on the x = 0 plane' },
                        { id: 'box_region', label: '📦 Coordinate Bounding Box Node Set', sublabel: 'Selects all nodes inside [xmin, xmax, ymin, ymax, zmin, zmax]' },
                        { id: 'cyl_region', label: '🛢️ Cylindrical Radial Node Set', sublabel: 'Selects all nodes within radius R around an axis' },
                        ...femSetup.parts.map(p => ({
                            id: `part_set_${p.part_id}`,
                            label: `🧱 Part P${p.part_id} (${p.name}) Node Set`,
                            sublabel: `Selects all nodes belonging to Part ${p.part_id}`
                        }))
                    ],
                    onSelect: (choice) => {
                        const nextSetId = femSetup.sets.reduce((mx, s) => Math.max(mx, s.set_id), 0) + 1;
                        let newSet: FEMEntitySet;
                        if (choice === 'plane_z_min') {
                            newSet = { set_id: nextSetId, name: `Bottom Base Plane (z=0)`, set_type: 'NODE', source: 'user_plane', entity_ids: [], filter_params: { plane: 'z_min', plane_coord: 0.0, tolerance: 0.005 } };
                        } else if (choice === 'plane_z_max') {
                            newSet = { set_id: nextSetId, name: `Top Plane (z=1.0m)`, set_type: 'NODE', source: 'user_plane', entity_ids: [], filter_params: { plane: 'z_max', plane_coord: 1.0, tolerance: 0.005 } };
                        } else if (choice === 'plane_x_min') {
                            newSet = { set_id: nextSetId, name: `Front Face Plane (x=0)`, set_type: 'NODE', source: 'user_plane', entity_ids: [], filter_params: { plane: 'x_min', plane_coord: 0.0, tolerance: 0.005 } };
                        } else if (choice === 'box_region') {
                            newSet = { set_id: nextSetId, name: `Box Selection #${nextSetId}`, set_type: 'NODE', source: 'user_box', entity_ids: [], filter_params: { box: [-0.5, 0.5, -0.5, 0.5, -0.05, 0.05] } };
                        } else if (choice === 'cyl_region') {
                            newSet = { set_id: nextSetId, name: `Cylindrical Zone #${nextSetId}`, set_type: 'NODE', source: 'user_cylinder', entity_ids: [], filter_params: { cylinder: { cx: 0.0, cy: 0.0, zmin: -10.0, zmax: 10.0, r_min: 0.0, r_max: 0.25 } } };
                        } else if (choice.startsWith('part_set_')) {
                            const pid = parseInt(choice.replace('part_set_', ''), 10);
                            const pObj = femSetup.parts.find(p => p.part_id === pid);
                            newSet = { set_id: nextSetId, name: `${pObj?.name || `Part ${pid}`} Nodes`, set_type: 'NODE', source: 'user_part', filter_part_id: pid, entity_ids: [] };
                        } else {
                            return;
                        }
                        femSetup.sets.push(newSet);
                        this.saveFEMSetupToModel(model, femSetup, node);
                        this.stateManager.selectNode(model.id, node.id);
                        this.stateManager.setSelectedFEMEntity({ type: 'set', id: nextSetId });
                    }
                });
            }
        );
        childList.appendChild(setsHdr.hdr);
        if (!setsHdr.isCollapsed) {
            femSetup.sets.forEach((s, idx) => {
                const isSelected = this.stateManager.getSelectedNodeId() === node.id &&
                                   selectedFEMEntity?.type === 'set' &&
                                   Number(selectedFEMEntity.id) === Number(s.set_id);
                const row = document.createElement('div');
                row.className = `pipeline-node-item pipeline-child-item ${isSelected ? 'selected' : ''}`;
                row.style.cursor = 'pointer';

                const branch = document.createElement('span');
                branch.className = 'pipeline-branch-symbol';
                branch.textContent = idx === femSetup.sets.length - 1 ? '└──' : '├──';
                row.appendChild(branch);

                const icon = document.createElement('span');
                icon.className = 'pipeline-slice-icon';
                icon.textContent = s.set_type === 'NODE' ? '📍' : '🧱';
                row.appendChild(icon);

                const lbl = document.createElement('span');
                lbl.className = 'pipeline-node-label';
                lbl.style.flex = '1';
                lbl.textContent = `S${s.set_id}: ${s.name}`;
                row.appendChild(lbl);

                const srcChip = document.createElement('span');
                srcChip.className = 'pipeline-sub-chip';
                const srcMap: Record<string, string> = {
                    'deck': 'Deck ID',
                    'user_plane': `Plane ${s.filter_params?.plane || 'z_min'}=${s.filter_params?.plane_coord ?? 0}m`,
                    'user_box': 'Coord Box',
                    'user_cylinder': `Cyl R≤${s.filter_params?.cylinder?.r_max ?? 0.25}m`,
                    'user_part': `Part #${s.filter_part_id ?? 1}`
                };
                srcChip.textContent = srcMap[s.source] || s.source;
                row.appendChild(srcChip);

                const delBtn = document.createElement('button');
                delBtn.type = 'button';
                delBtn.className = 'pipeline-Delete-btn';
                delBtn.textContent = '×';
                delBtn.title = `Delete Set "${s.name}"`;
                delBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    femSetup.sets = femSetup.sets.filter(item => item.set_id !== s.set_id);
                    this.saveFEMSetupToModel(model, femSetup, node);
                });
                row.appendChild(delBtn);

                row.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this.stateManager.setActiveModel(model.id);
                    this.stateManager.selectNode(model.id, node.id);
                    this.stateManager.setSelectedFEMEntity({ type: 'set', id: s.set_id });
                });
                childList.appendChild(row);
            });
        }

        // 3. BOUNDARY CONDITIONS & LOADS SECTION
        const bcsHdr = createSectionHeader(
            'bcs',
            '🔒',
            'Boundary Conditions & Loads',
            `${femSetup.boundary_conditions.length} BCs`,
            '#f59e0b',
            (btnEl) => {
                this.showQuickAssignPopup({
                    anchorEl: btnEl,
                    title: 'Add Boundary Condition or Initial Load',
                    currentId: '',
                    hideNoneOption: true,
                    model,
                    candidateNodes: [
                        { id: 'spc_fixed', label: '🔒 Fixed Clamp SPC (All 6 DOFs Locked)', sublabel: 'Clamps translational (Tx,Ty,Tz) and rotational (Rx,Ry,Rz) DOFs' },
                        { id: 'spc_pinned', label: '📌 Pinned Support SPC (Tx,Ty,Tz Locked)', sublabel: 'Fixes translations while allowing free rotation' },
                        { id: 'spc_sym_z', label: '🪞 Roller / Symmetry Plane Z (Tz Locked)', sublabel: 'Vertical support allowing horizontal sliding' },
                        { id: 'init_vel', label: '🚀 Initial Velocity Vector [Vx, Vy, Vz]', sublabel: 'Applies initial impact velocity to a Part or Node Set' },
                        { id: 'prescribed_vel', label: '⚙️ Prescribed Constant Velocity [Vx, Vy, Vz]', sublabel: 'Drives target nodes at constant velocity throughout simulation' },
                        { id: 'non_reflecting', label: '🌊 Non-Reflecting Lysmer-Kuhlemeyer Boundary', sublabel: 'Absorbs outgoing elastic stress waves on infinite half-space boundaries' }
                    ],
                    onSelect: (choice) => {
                        const bcId = `bc_${Date.now().toString(36).slice(-4)}`;
                        const defaultSetId = femSetup.sets[0]?.set_id || 1;
                        const defaultPartId = femSetup.parts[0]?.part_id || 1;
                        let newBC: FEMBoundaryCondition;
                        if (choice === 'spc_fixed') {
                            newBC = { id: bcId, name: 'Fixed Clamp SPC', bc_type: 'SPC', target_type: 'NODE_SET', target_id: defaultSetId, dofs: [true, true, true, true, true, true], active: true };
                        } else if (choice === 'spc_pinned') {
                            newBC = { id: bcId, name: 'Pinned Support SPC', bc_type: 'SPC', target_type: 'NODE_SET', target_id: defaultSetId, dofs: [true, true, true, false, false, false], active: true };
                        } else if (choice === 'spc_sym_z') {
                            newBC = { id: bcId, name: 'Roller Support (Tz)', bc_type: 'SPC', target_type: 'NODE_SET', target_id: defaultSetId, dofs: [false, false, true, false, false, false], active: true };
                        } else if (choice === 'init_vel') {
                            newBC = { id: bcId, name: 'Initial Impact Velocity', bc_type: 'INITIAL_VELOCITY', target_type: 'PART', target_id: defaultPartId, dofs: [false, false, true, false, false, false], velocity: [0, 0, -50.0], active: true };
                        } else if (choice === 'prescribed_vel') {
                            newBC = { id: bcId, name: 'Prescribed Velocity', bc_type: 'PRESCRIBED_VELOCITY', target_type: 'NODE_SET', target_id: defaultSetId, dofs: [false, false, true, false, false, false], velocity: [0, 0, -10.0], active: true };
                        } else {
                            newBC = { id: bcId, name: 'Non-Reflecting Boundary', bc_type: 'NON_REFLECTING', target_type: 'NODE_SET', target_id: defaultSetId, dofs: [true, true, true, false, false, false], active: true };
                        }
                        femSetup.boundary_conditions.push(newBC);
                        this.saveFEMSetupToModel(model, femSetup, node);
                        this.stateManager.selectNode(model.id, node.id);
                        this.stateManager.setSelectedFEMEntity({ type: 'bc', id: bcId });
                    }
                });
            }
        );
        childList.appendChild(bcsHdr.hdr);
        if (!bcsHdr.isCollapsed) {
            femSetup.boundary_conditions.forEach((bc, idx) => {
                const isSelected = this.stateManager.getSelectedNodeId() === node.id &&
                                   selectedFEMEntity?.type === 'bc' &&
                                   String(selectedFEMEntity.id) === String(bc.id);
                const row = document.createElement('div');
                row.className = `pipeline-node-item pipeline-child-item ${isSelected ? 'selected' : ''}`;
                row.style.cursor = 'pointer';

                const branch = document.createElement('span');
                branch.className = 'pipeline-branch-symbol';
                branch.textContent = idx === femSetup.boundary_conditions.length - 1 ? '└──' : '├──';
                row.appendChild(branch);

                const eyeBtn = document.createElement('button');
                eyeBtn.className = `pipeline-eye-btn ${bc.active ? 'visible' : 'hidden'}`;
                eyeBtn.innerHTML = bc.active ? EYE_OPEN_SVG : EYE_CLOSED_SVG;
                eyeBtn.title = bc.active ? `Disable BC "${bc.name}"` : `Enable BC "${bc.name}"`;
                eyeBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    bc.active = !bc.active;
                    this.saveFEMSetupToModel(model, femSetup, node);
                });
                row.appendChild(eyeBtn);

                const lbl = document.createElement('span');
                lbl.className = 'pipeline-node-label';
                lbl.style.flex = '1';
                lbl.textContent = bc.name;
                row.appendChild(lbl);

                // DOF / Type Chip
                const dofChip = document.createElement('span');
                dofChip.className = 'pipeline-sub-chip';
                if (bc.bc_type === 'SPC') {
                    const d = Array.isArray(bc.dofs) ? bc.dofs : [true, true, true, false, false, false];
                    const tStr = `${d[0] ? 'X' : ''}${d[1] ? 'Y' : ''}${d[2] ? 'Z' : ''}`;
                    const rStr = `${d[3] ? 'Rx' : ''}${d[4] ? 'Ry' : ''}${d[5] ? 'Rz' : ''}`;
                    dofChip.textContent = `SPC [${tStr}${rStr ? '+' + rStr : ''}]`;
                } else if (bc.bc_type === 'INITIAL_VELOCITY' || bc.bc_type === 'PRESCRIBED_VELOCITY') {
                    const v = bc.velocity || [0, 0, 0];
                    dofChip.textContent = `V=[${v[0]},${v[1]},${v[2]}]`;
                } else {
                    dofChip.textContent = bc.bc_type;
                }
                row.appendChild(dofChip);

                // 1-Click Target Set / Part Chip
                const targetChip = document.createElement('span');
                targetChip.className = 'pipeline-slice-tag';
                targetChip.style.background = 'rgba(245, 158, 11, 0.16)';
                targetChip.style.color = '#fbbf24';
                targetChip.style.borderColor = 'rgba(245, 158, 11, 0.45)';
                targetChip.style.cursor = 'pointer';
                const targetSet = bc.target_type === 'NODE_SET' ? femSetup.sets.find(s => s.set_id === Number(bc.target_id)) : null;
                const targetPart = bc.target_type === 'PART' ? femSetup.parts.find(p => p.part_id === Number(bc.target_id)) : null;
                targetChip.textContent = targetSet ? `📍 S${targetSet.set_id}` : (targetPart ? `🧱 P${targetPart.part_id}` : `Target #${bc.target_id}`);
                targetChip.title = 'Click to change target Node Set or Part for this Boundary Condition';
                targetChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates: { id: string; label: string; sublabel?: string }[] = [
                        ...femSetup.sets.map(s => ({
                            id: `set_${s.set_id}`,
                            label: `📍 Node Set S${s.set_id}: ${s.name}`,
                            sublabel: `Apply boundary condition to ${s.name}`
                        })),
                        ...femSetup.parts.map(p => ({
                            id: `part_${p.part_id}`,
                            label: `🧱 Part P${p.part_id}: ${p.name}`,
                            sublabel: `Apply boundary condition to all nodes of ${p.name}`
                        }))
                    ];
                    this.showQuickAssignPopup({
                        anchorEl: targetChip,
                        title: `Target Set / Part — ${bc.name}`,
                        currentId: bc.target_type === 'PART' ? `part_${bc.target_id}` : `set_${bc.target_id}`,
                        hideNoneOption: true,
                        model,
                        candidateNodes: candidates,
                        onSelect: (sel) => {
                            if (sel.startsWith('set_')) {
                                bc.target_type = 'NODE_SET';
                                bc.target_id = parseInt(sel.replace('set_', ''), 10);
                            } else if (sel.startsWith('part_')) {
                                bc.target_type = 'PART';
                                bc.target_id = parseInt(sel.replace('part_', ''), 10);
                            }
                            this.saveFEMSetupToModel(model, femSetup, node);
                        }
                    });
                });
                row.appendChild(targetChip);

                const delBtn = document.createElement('button');
                delBtn.type = 'button';
                delBtn.className = 'pipeline-Delete-btn';
                delBtn.textContent = '×';
                delBtn.title = `Delete Boundary Condition "${bc.name}"`;
                delBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    femSetup.boundary_conditions = femSetup.boundary_conditions.filter(item => item.id !== bc.id);
                    this.saveFEMSetupToModel(model, femSetup, node);
                });
                row.appendChild(delBtn);

                row.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this.stateManager.setActiveModel(model.id);
                    this.stateManager.selectNode(model.id, node.id);
                    this.stateManager.setSelectedFEMEntity({ type: 'bc', id: bc.id });
                });
                childList.appendChild(row);
            });
        }

        // 4. CONTACTS & REBAR COUPLING SECTION
        const contactsHdr = createSectionHeader(
            'contacts',
            '🤝',
            'Contacts & Rebar Coupling',
            `${femSetup.contacts.length} pairs`,
            '#34d399',
            (btnEl) => {
                this.showQuickAssignPopup({
                    anchorEl: btnEl,
                    title: 'Add Contact or Rebar Coupling Interface',
                    currentId: '',
                    hideNoneOption: true,
                    model,
                    candidateNodes: [
                        { id: 'single_surface', label: '🤝 Automatic Single Surface Contact', sublabel: 'All-with-all self and multi-part penalty contact with Coulomb friction' },
                        { id: 'eroding_single', label: '💥 Eroding Single Surface Contact', sublabel: 'Rebuilds exterior contact facets dynamically as solid elements erode' },
                        { id: 'surface_to_surface', label: '🔗 Master-Slave Surface-to-Surface Contact', sublabel: 'Two-way penalty contact between specific Part IDs' },
                        { id: 'tied_interface', label: '🧲 Tied Interface Contact', sublabel: 'Kinematic tie constraint welding two non-matching part meshes' },
                        { id: 'embedded_rebar', label: '⛓️ Embedded Rebar-in-Solid Coupling', sublabel: 'Constrained Lagrangian-in-Solid coupling for 1D rebar inside Hex8/Tet4 concrete' }
                    ],
                    onSelect: (choice) => {
                        const ctId = `ct_${Date.now().toString(36).slice(-4)}`;
                        const typeMap: Record<string, { name: string; type: FEMContactConfig['contact_type'] }> = {
                            'single_surface': { name: 'Auto Single Surface', type: 'AUTOMATIC_SINGLE_SURFACE' },
                            'eroding_single': { name: 'Eroding Single Surface', type: 'ERODING_SINGLE_SURFACE' },
                            'surface_to_surface': { name: 'Part-to-Part Contact', type: 'SURFACE_TO_SURFACE' },
                            'tied_interface': { name: 'Tied Part Interface', type: 'TIED' },
                            'embedded_rebar': { name: 'Embedded Rebar Coupling', type: 'EMBEDDED_REBAR' }
                        };
                        const spec = typeMap[choice] || typeMap['single_surface'];
                        femSetup.contacts.push({
                            id: ctId,
                            name: spec.name,
                            contact_type: spec.type,
                            master_id: femSetup.parts[0]?.part_id || 0,
                            slave_id: femSetup.parts[1]?.part_id || femSetup.parts[0]?.part_id || 0,
                            friction_static: 0.30,
                            friction_kinetic: 0.20,
                            penalty_scale: 1.0,
                            active: true
                        });
                        this.saveFEMSetupToModel(model, femSetup, node);
                        this.stateManager.selectNode(model.id, node.id);
                        this.stateManager.setSelectedFEMEntity({ type: 'contact', id: ctId });
                    }
                });
            }
        );
        childList.appendChild(contactsHdr.hdr);
        if (!contactsHdr.isCollapsed) {
            femSetup.contacts.forEach((ct, idx) => {
                const isSelected = this.stateManager.getSelectedNodeId() === node.id &&
                                   selectedFEMEntity?.type === 'contact' &&
                                   String(selectedFEMEntity.id) === String(ct.id);
                const row = document.createElement('div');
                row.className = `pipeline-node-item pipeline-child-item ${isSelected ? 'selected' : ''}`;
                row.style.cursor = 'pointer';

                const branch = document.createElement('span');
                branch.className = 'pipeline-branch-symbol';
                branch.textContent = idx === femSetup.contacts.length - 1 ? '└──' : '├──';
                row.appendChild(branch);

                const icon = document.createElement('span');
                icon.className = 'pipeline-slice-icon';
                icon.textContent = ct.contact_type === 'EMBEDDED_REBAR' ? '⛓️' : '🤝';
                row.appendChild(icon);

                const lbl = document.createElement('span');
                lbl.className = 'pipeline-node-label';
                lbl.style.flex = '1';
                lbl.textContent = ct.name;
                row.appendChild(lbl);

                const typeChip = document.createElement('span');
                typeChip.className = 'pipeline-sub-chip';
                typeChip.textContent = ct.contact_type.replace('AUTOMATIC_', '');
                row.appendChild(typeChip);

                const fricTag = document.createElement('span');
                fricTag.className = 'pipeline-slice-tag';
                fricTag.style.background = 'rgba(52, 211, 153, 0.16)';
                fricTag.style.color = '#34d399';
                fricTag.style.borderColor = 'rgba(52, 211, 153, 0.45)';
                fricTag.textContent = ct.contact_type === 'EMBEDDED_REBAR' ? `P${ct.slave_id ?? 0}→P${ct.master_id ?? 0}` : `μ=${ct.friction_static}`;
                row.appendChild(fricTag);

                const delBtn = document.createElement('button');
                delBtn.type = 'button';
                delBtn.className = 'pipeline-Delete-btn';
                delBtn.textContent = '×';
                delBtn.title = `Delete Contact "${ct.name}"`;
                delBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    femSetup.contacts = femSetup.contacts.filter(item => item.id !== ct.id);
                    this.saveFEMSetupToModel(model, femSetup, node);
                });
                row.appendChild(delBtn);

                row.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this.stateManager.setActiveModel(model.id);
                    this.stateManager.selectNode(model.id, node.id);
                    this.stateManager.setSelectedFEMEntity({ type: 'contact', id: ct.id });
                });
                childList.appendChild(row);
            });
        }
    }

    private createGaugeItem(vgNode: Node, gauge: any, idx: number, model: Model, isExternal: boolean = false): HTMLElement {
        const item = document.createElement('div');
        item.className = 'pipeline-node-item pipeline-child-item';
        item.dataset.nodeId = vgNode.id;
        item.dataset.gaugeIndex = String(idx);

        const currentSelectedGauge = this.selectedGaugeIndex;
        if (this.stateManager.selectedNodeId === vgNode.id && currentSelectedGauge === idx) {
            item.classList.add('selected');
        }

        // Branch connector symbol
        const branch = document.createElement('span');
        branch.className = 'pipeline-branch-symbol';
        branch.textContent = '└─';

        // Visibility / Plotting Toggle (Eye)
        let isVisible = gauge.visible !== false && !gauge.hidden && gauge.plot !== false && gauge.active !== false && (vgNode.parameters.visible !== false && !vgNode.parameters.hidden);
        const eyeBtn = document.createElement('button');
        eyeBtn.className = `pipeline-eye-btn ${isVisible ? 'visible' : 'hidden'}`;
        eyeBtn.innerHTML = isVisible ? EYE_OPEN_SVG : EYE_CLOSED_SVG;
        eyeBtn.title = isVisible ? 'Hide gauge in viewport & disable plotting' : 'Show gauge in viewport & enable plotting';
        eyeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            isVisible = !isVisible;
            gauge.plot = isVisible;
            gauge.visible = isVisible;
            gauge.hidden = !isVisible;
            if (!isExternal) {
                const currentGauges = [...(vgNode.parameters.gauges || [])];
                currentGauges[idx] = { ...gauge, plot: isVisible, visible: isVisible, hidden: !isVisible };
                const vgUpdates: Record<string, any> = { gauges: currentGauges };
                if (isVisible) {
                    vgUpdates.visible = true;
                    vgUpdates.hidden = false;
                } else if (currentGauges.length > 0 && currentGauges.every((g: any) => g.visible === false || g.hidden === true || g.plot === false)) {
                    vgUpdates.visible = false;
                    vgUpdates.hidden = true;
                }
                this.stateManager.updateNodeParametersInPlace(vgNode.id, vgUpdates);
                const vpNodes = model.nodes.filter(n => n.type === 'Telemetry3DViewport');
                if (isVisible) {
                    for (const vp of vpNodes) {
                        this.stateManager.updateNodeParametersInPlace(vp.id, { show_gauges: true });
                    }
                } else if (vgUpdates.visible === false) {
                    for (const vp of vpNodes) {
                        this.stateManager.updateNodeParametersInPlace(vp.id, { show_gauges: false });
                    }
                }
            }
            eyeBtn.innerHTML = isVisible ? EYE_OPEN_SVG : EYE_CLOSED_SVG;
            eyeBtn.className = `pipeline-eye-btn ${isVisible ? 'visible' : 'hidden'}`;
            eyeBtn.title = isVisible ? 'Hide gauge in viewport & disable plotting' : 'Show gauge in viewport & enable plotting';
        });

        // Gauge Icon
        const icon = document.createElement('span');
        icon.className = 'pipeline-slice-icon';
        icon.textContent = isExternal ? '📌' : '⏱️';

        // Gauge Label
        const defaultName = `Gauge ${gauge.id || '#' + (idx + 1)}`;
        const customName = gauge.name || defaultName;
        const label = document.createElement('span');
        label.className = 'pipeline-node-label';
        label.textContent = customName;
        const is1DModel = !model.nodes.some(n => isDomainMesh3DNode(n.type) || isDomainMesh2DNode(n.type) || ['CFDSolver3D', 'MarineHarbourDomain', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'CFDSolver2D', 'MPMDomain2D'].includes(n.type)) && model.nodes.some(n => n.type === 'DomainMesh' || n.type === 'CFDSolver');
        const posStr = gauge.x !== undefined
            ? `(${gauge.x}, ${gauge.y}, ${gauge.z})`
            : (gauge.r !== undefined
                ? ((is1DModel || gauge.is_1d) ? `(R:${gauge.r}m)` : `(R:${gauge.r}, Z:${gauge.z ?? 0})`)
                : 'Pinned Probe');
        label.title = `${customName} · Position: ${posStr} — Click to inspect and plot`;

        // Double click to rename in-place if not external
        if (!isExternal) {
            const triggerGaugeRename = (e: MouseEvent) => {
                e.stopPropagation();
                this.startInPlaceGaugeRename(vgNode, idx, gauge, label);
            };
            item.addEventListener('dblclick', triggerGaugeRename);
            label.addEventListener('dblclick', triggerGaugeRename);
        }

        // Tag with coordinates
        const tag = document.createElement('span');
        tag.className = 'pipeline-slice-tag';
        tag.textContent = posStr;
        tag.title = isExternal ? posStr : `${posStr} — Double-click to edit coordinates`;
        if (!isExternal) {
            tag.style.cursor = 'pointer';
            tag.addEventListener('dblclick', (e) => {
                e.stopPropagation();
                this.promptEditGaugeCoordinates(vgNode, idx, gauge, model);
            });
        }

        // Quick Delete / Unpin Button
        const delBtn = document.createElement('button');
        delBtn.className = 'pipeline-child-del-btn';
        if (isExternal) {
            delBtn.textContent = '✕';
            delBtn.title = 'Unpin probe';
            delBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                const pinnedIds: string[] = vgNode.parameters.pinned_probe_ids || [];
                const updated = pinnedIds.filter(id => id !== String(gauge.id));
                this.stateManager.updateNodeParametersInPlace(vgNode.id, { pinned_probe_ids: updated });
                this.render();
            });
        } else {
            delBtn.textContent = '✖';
            delBtn.title = 'Delete gauge probe';
            delBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.deleteGaugeFromNode(vgNode, idx, model);
            });
        }

        item.appendChild(branch);
        item.appendChild(eyeBtn);
        item.appendChild(icon);
        item.appendChild(label);
        item.appendChild(tag);
        item.appendChild(delBtn);

        // Click to select gauge
        item.addEventListener('click', (e) => {
            e.stopPropagation();
            this.activeModelId = model.id;
            this.stateManager.selectNode(model.id, vgNode.id);
            this.selectedGaugeIndex = idx;
            this.stateManager.setSelectedGaugeIndex(idx);
            this.stateManager.setSelectedSliceIndex(null);
            this.saveSettings();
            this.render({ scrollSelectedIntoView: false });
        });

        // Context menu
        item.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            this.showGaugeContextMenu(e, vgNode, gauge, idx, model);
        });

        return item;
    }

    private addNewSliceToDomain(domainNode: Node, model: Model, plane: 'xy' | 'xz' | 'yz' = 'xy'): void {
        const currentSlices = [...(domainNode.parameters.slices || [])];
        const newSlice = {
            axis: plane,
            offset: 0.0,
            enabled: true,
            colormap: 'rainbow',
            opacity: 1.0,
            quantity: 'pressure'
        };
        const updated = [...currentSlices, newSlice];
        this.stateManager.updateNodeParametersInPlace(domainNode.id, { slices: updated });
        (window as any).transportController?.onSliceConfigChange?.(updated);
        this.activeModelId = model.id;
        this.stateManager.selectNode(model.id, domainNode.id);
        this.stateManager.setSelectedSliceIndex(updated.length - 1);
        this.selectedGaugeIndex = null;
        this.render({ scrollSelectedIntoView: true });
    }

    private deleteSliceFromDomain(domainNode: Node, idx: number, model: Model): void {
        const currentSlices = [...(domainNode.parameters.slices || [])];
        if (idx >= 0 && idx < currentSlices.length) {
            currentSlices.splice(idx, 1);
            this.stateManager.updateNodeParametersInPlace(domainNode.id, { slices: currentSlices });
            (window as any).transportController?.onSliceConfigChange?.(currentSlices);
            this.stateManager.setSelectedSliceIndex(null);
            this.render();
        }
    }

    private addNewGaugeToNode(vgNode: Node, model: Model): void {
        const currentGauges = [...(vgNode.parameters.gauges || [])];
        const is3D = model.nodes.some(n => isDomainMesh3DNode(n.type) || n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain' || isParticleDomain3DNode(n.type) || n.type === 'FEMDomain3D');
        const is1D = !is3D && !model.nodes.some(n => isDomainMesh2DNode(n.type) || n.type === 'CFDSolver2D' || n.type === 'MPMDomain2D') && model.nodes.some(n => n.type === 'DomainMesh' || n.type === 'CFDSolver');
        const nextIdx = currentGauges.length + 1;
        const newGauge = is3D
            ? { id: `G${nextIdx}`, name: `Gauge ${nextIdx}`, x: 0.5, y: 0.5, z: 0.5, active: true, plot: true }
            : (is1D
                ? { id: `G${nextIdx}`, name: `Gauge ${nextIdx}`, r: Number((0.1 * nextIdx).toFixed(3)), z: 0.0, is_1d: true, active: true, plot: true }
                : { id: `G${nextIdx}`, name: `Gauge ${nextIdx}`, r: 0.1, z: 0.0, active: true, plot: true });
        const updated = [...currentGauges, newGauge];
        this.stateManager.updateNodeParameters(vgNode.id, { gauges: updated });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.activeModelId = model.id;
        this.stateManager.selectNode(model.id, vgNode.id);
        this.selectedGaugeIndex = updated.length - 1;
        this.stateManager.setSelectedSliceIndex(null);
        this.render({ scrollSelectedIntoView: true });
    }

    private deleteGaugeFromNode(vgNode: Node, idx: number, model: Model): void {
        const currentGauges = [...(vgNode.parameters.gauges || [])];
        if (idx >= 0 && idx < currentGauges.length) {
            currentGauges.splice(idx, 1);
            this.stateManager.updateNodeParametersInPlace(vgNode.id, { gauges: currentGauges });
            this.selectedGaugeIndex = null;
            this.render();
        }
    }

    private showSliceContextMenu(e: MouseEvent, domainNode: Node, slice: any, idx: number, model: Model): void {
        const existingMenu = document.querySelector('.pipeline-context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'pipeline-context-menu';
        menu.style.left = `${e.clientX}px`;
        menu.style.top = `${e.clientY}px`;

        const title = document.createElement('div');
        title.className = 'context-menu-title';
        title.textContent = `Slice #${idx} (${getSliceAxisLabel(slice.axis)}) · ${domainNode.parameters.name || domainNode.id}`;
        menu.appendChild(title);

        // Rename Slice Plane
        const renameItem = document.createElement('div');
        renameItem.className = 'context-menu-item';
        renameItem.textContent = '✏ Rename Slice Plane (F2)';
        renameItem.addEventListener('click', () => {
            menu.remove();
            const labelEl = this.rootElement.querySelector(`[data-node-id="${domainNode.id}"][data-slice-index="${idx}"] .pipeline-node-label`) as HTMLElement;
            if (labelEl) {
                this.startInPlaceSliceRename(domainNode, idx, slice, labelEl);
            }
        });
        menu.appendChild(renameItem);

        // Toggle Visibility
        const visItem = document.createElement('div');
        visItem.className = 'context-menu-item';
        visItem.textContent = slice.enabled !== false ? '👁 Hide Slice Plane' : '👁 Show Slice Plane';
        visItem.addEventListener('click', () => {
            menu.remove();
            slice.enabled = !(slice.enabled !== false);
            const currentSlices = [...(domainNode.parameters.slices || [])];
            currentSlices[idx] = { ...slice, enabled: slice.enabled };
            this.stateManager.updateNodeParametersInPlace(domainNode.id, { slices: currentSlices });
            (window as any).transportController?.onSliceConfigChange?.(currentSlices);
            this.render();
        });
        menu.appendChild(visItem);

        // Duplicate
        const dupItem = document.createElement('div');
        dupItem.className = 'context-menu-item';
        dupItem.textContent = '📑 Duplicate Slice Plane';
        dupItem.addEventListener('click', () => {
            menu.remove();
            const currentSlices = [...(domainNode.parameters.slices || [])];
            const clone = JSON.parse(JSON.stringify(slice));
            if (clone.name) clone.name += ' (Copy)';
            currentSlices.push(clone);
            this.stateManager.updateNodeParametersInPlace(domainNode.id, { slices: currentSlices });
            (window as any).transportController?.onSliceConfigChange?.(currentSlices);
            this.stateManager.setSelectedSliceIndex(currentSlices.length - 1);
            this.render();
        });
        menu.appendChild(dupItem);

        // Focus in Slices Matrix Workstation Bar
        const focusItem = document.createElement('div');
        focusItem.className = 'context-menu-item';
        focusItem.textContent = '🥞 Open in Slices Matrix';
        focusItem.addEventListener('click', () => {
            menu.remove();
            (window as any).transportController?.switchTab?.('slices_matrix');
            (window as any).transportController?.setActiveSliceIndex?.(idx);
        });
        menu.appendChild(focusItem);

        // Delete
        const delItem = document.createElement('div');
        delItem.className = 'context-menu-item danger';
        delItem.textContent = '🗑 Delete Slice Plane';
        delItem.addEventListener('click', () => {
            menu.remove();
            this.deleteSliceFromDomain(domainNode, idx, model);
        });
        menu.appendChild(delItem);

        document.body.appendChild(menu);

        const closeHandler = (ev: MouseEvent) => {
            if (!menu.contains(ev.target as HTMLElement)) {
                menu.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private showGaugeContextMenu(e: MouseEvent, vgNode: Node, gauge: any, idx: number, model: Model): void {
        const existingMenu = document.querySelector('.pipeline-context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'pipeline-context-menu';
        menu.style.left = `${e.clientX}px`;
        menu.style.top = `${e.clientY}px`;

        const defaultName = `Gauge ${gauge.id || '#' + (idx + 1)}`;
        const customName = gauge.name || defaultName;

        const title = document.createElement('div');
        title.className = 'context-menu-title';
        title.textContent = `${customName} · ${vgNode.parameters.name || vgNode.id}`;
        menu.appendChild(title);

        // Rename
        const renameItem = document.createElement('div');
        renameItem.className = 'context-menu-item';
        renameItem.textContent = '✏ Rename Gauge Probe (F2)';
        renameItem.addEventListener('click', () => {
            menu.remove();
            const labelEl = this.rootElement.querySelector(`[data-node-id="${vgNode.id}"][data-gauge-index="${idx}"] .pipeline-node-label`) as HTMLElement;
            if (labelEl) {
                this.startInPlaceGaugeRename(vgNode, idx, gauge, labelEl);
            }
        });
        menu.appendChild(renameItem);

        // Toggle Plotting
        const visItem = document.createElement('div');
        visItem.className = 'context-menu-item';
        visItem.textContent = gauge.plot !== false ? '👁 Disable Plotting' : '👁 Enable Plotting';
        visItem.addEventListener('click', () => {
            menu.remove();
            const isPlot = !(gauge.plot !== false);
            gauge.plot = isPlot;
            const currentGauges = [...(vgNode.parameters.gauges || [])];
            currentGauges[idx] = { ...gauge, plot: isPlot };
            this.stateManager.updateNodeParametersInPlace(vgNode.id, { gauges: currentGauges });
            this.render();
        });
        menu.appendChild(visItem);

        // Duplicate
        const dupItem = document.createElement('div');
        dupItem.className = 'context-menu-item';
        dupItem.textContent = '📑 Duplicate Gauge Probe';
        dupItem.addEventListener('click', () => {
            menu.remove();
            const currentGauges = [...(vgNode.parameters.gauges || [])];
            const clone = JSON.parse(JSON.stringify(gauge));
            clone.id = (gauge.id || `G${idx + 1}`) + '_copy';
            clone.name = (gauge.name || gauge.id || `G${idx + 1}`) + ' (Copy)';
            currentGauges.push(clone);
            this.stateManager.updateNodeParametersInPlace(vgNode.id, { gauges: currentGauges });
            this.selectedGaugeIndex = currentGauges.length - 1;
            this.render();
        });
        menu.appendChild(dupItem);

        // Edit Coordinates / Location
        if (vgNode.parameters.source_mode !== 'external_file') {
            const editPosItem = document.createElement('div');
            editPosItem.className = 'context-menu-item';
            editPosItem.textContent = '📍 Edit Location / Coordinates...';
            editPosItem.addEventListener('click', () => {
                menu.remove();
                this.promptEditGaugeCoordinates(vgNode, idx, gauge, model);
            });
            menu.appendChild(editPosItem);
        }

        // Delete
        const delItem = document.createElement('div');
        delItem.className = 'context-menu-item danger';
        delItem.textContent = '🗑 Delete Gauge Probe';
        delItem.addEventListener('click', () => {
            menu.remove();
            this.deleteGaugeFromNode(vgNode, idx, model);
        });
        menu.appendChild(delItem);

        document.body.appendChild(menu);

        const closeHandler = (ev: MouseEvent) => {
            if (!menu.contains(ev.target as HTMLElement)) {
                menu.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private promptEditGaugeCoordinates(vgNode: Node, idx: number, gauge: any, model: Model): void {
        const is3D = gauge.is_3d ?? (gauge.x !== undefined || gauge.y !== undefined || vgNode.parameters.domain_type === '3D' || model.nodes.some(n => isDomainMesh3DNode(n.type) || ['CFDSolver3D', 'MarineHarbourDomain', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D'].includes(n.type)));
        const is1D = !is3D && (gauge.is_1d || (!model.nodes.some(n => isDomainMesh2DNode(n.type) || ['CFDSolver2D', 'MPMDomain2D'].includes(n.type)) && model.nodes.some(n => n.type === 'DomainMesh' || n.type === 'CFDSolver')));
        const defaultPrompt = is3D
            ? `${gauge.x ?? 0}, ${gauge.y ?? 0}, ${gauge.z ?? 0}`
            : (is1D ? `${gauge.r ?? 0.1}` : `${gauge.r ?? 0}, ${gauge.z ?? 0}`);
        const input = window.prompt(
            is3D
                ? 'Enter probe coordinates (x, y, z in meters):'
                : (is1D ? 'Enter 1D probe radial distance (r in meters):' : 'Enter probe coordinates (radius r, height z in meters):'),
            defaultPrompt
        );
        if (!input) return;

        const parts = input.split(',').map(s => parseFloat(s.trim()));
        if (is3D && parts.length >= 3 && !parts.slice(0, 3).some(isNaN)) {
            const currentGauges = [...(vgNode.parameters.gauges || [])];
            currentGauges[idx] = { ...gauge, x: parts[0], y: parts[1], z: parts[2] };
            this.stateManager.updateNodeParameters(vgNode.id, { gauges: currentGauges });
            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
            this.render();
        } else if (is1D && parts.length >= 1 && !isNaN(parts[0])) {
            const currentGauges = [...(vgNode.parameters.gauges || [])];
            currentGauges[idx] = { ...gauge, r: parts[0], z: 0.0, is_1d: true };
            this.stateManager.updateNodeParameters(vgNode.id, { gauges: currentGauges });
            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
            this.render();
        } else if (!is3D && parts.length >= 2 && !parts.slice(0, 2).some(isNaN)) {
            const currentGauges = [...(vgNode.parameters.gauges || [])];
            currentGauges[idx] = { ...gauge, r: parts[0], z: parts[1] };
            this.stateManager.updateNodeParameters(vgNode.id, { gauges: currentGauges });
            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
            this.render();
        } else {
            alert('Invalid coordinate format. Please provide numbers separated by commas.');
        }
    }

    private createActiveGaugeInspectionCard(vgNode: Node, idx: number, model: Model): HTMLElement {
        const card = document.createElement('div');
        card.className = 'pipeline-gauge-inspector-card';
        card.style.background = '#18181b';
        card.style.border = '1px solid #3f3f46';
        card.style.borderRadius = '6px';
        card.style.margin = '4px 8px 8px 24px';
        card.style.padding = '8px 10px';
        card.style.boxShadow = '0 4px 12px rgba(0,0,0,0.4)';
        card.style.display = 'flex';
        card.style.flexDirection = 'column';
        card.style.gap = '6px';

        const gauges: any[] = vgNode.parameters.gauges || [];
        const gauge = gauges[idx] || { id: `P${idx + 1}` };
        const name = gauge.name || gauge.id || `Probe #${idx + 1}`;
        const is1DModel = !model.nodes.some(n => isDomainMesh3DNode(n.type) || isDomainMesh2DNode(n.type) || ['CFDSolver3D', 'MarineHarbourDomain', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'CFDSolver2D', 'MPMDomain2D'].includes(n.type)) && model.nodes.some(n => n.type === 'DomainMesh' || n.type === 'CFDSolver');
        const posStr = gauge.x !== undefined
            ? `(${gauge.x}, ${gauge.y}, ${gauge.z})`
            : (gauge.r !== undefined
                ? ((is1DModel || gauge.is_1d) ? `(R:${gauge.r}m)` : `(R:${gauge.r}, Z:${gauge.z ?? 0})`)
                : 'External Coords');

        // Header with close button
        const header = document.createElement('div');
        header.style.display = 'flex';
        header.style.justifyContent = 'space-between';
        header.style.alignItems = 'center';

        const title = document.createElement('span');
        title.style.fontWeight = 'bold';
        title.style.fontSize = '11px';
        title.style.color = '#38bdf8';
        title.textContent = `🎯 ${name}`;

        const closeBtn = document.createElement('button');
        closeBtn.style.background = 'none';
        closeBtn.style.border = 'none';
        closeBtn.style.color = '#71717a';
        closeBtn.style.cursor = 'pointer';
        closeBtn.style.fontSize = '11px';
        closeBtn.textContent = '✕';
        closeBtn.title = 'Close Inspection Panel';
        closeBtn.onclick = (e) => {
            e.stopPropagation();
            this.selectedGaugeIndex = null;
            this.render();
        };

        header.appendChild(title);
        header.appendChild(closeBtn);
        card.appendChild(header);

        // Coordinates Subtitle
        const posSubtitle = document.createElement('div');
        posSubtitle.style.fontSize = '10px';
        posSubtitle.style.color = '#a1a1aa';
        posSubtitle.textContent = `Pos: ${posStr}`;
        card.appendChild(posSubtitle);

        // Telemetry metrics
        const history = this.stateManager.getTelemetry(vgNode.id);
        const histItem = history?.[idx] || history?.gauges_history?.[idx];
        let pPeak = 0;
        let impPeak = 0;
        let pVals: number[] = [];

        if (histItem && histItem.channel_values) {
            const pArray = histItem.channel_values[0] || [];
            const impArray = histItem.channel_values[8] || [];
            pVals = pArray;
            pPeak = pArray.length > 0 ? Math.max(...pArray) : 0;
            impPeak = impArray.length > 0 ? impArray[impArray.length - 1] : 0;
        }

        const statsRow = document.createElement('div');
        statsRow.style.display = 'flex';
        statsRow.style.gap = '8px';
        statsRow.style.fontSize = '10px';

        const peakBadge = document.createElement('span');
        peakBadge.style.background = '#27272a';
        peakBadge.style.padding = '2px 5px';
        peakBadge.style.borderRadius = '3px';
        peakBadge.style.color = '#f43f5e';
        peakBadge.textContent = `P_max: ${(pPeak / 1e3).toFixed(1)} kPa`;

        const impBadge = document.createElement('span');
        impBadge.style.background = '#27272a';
        impBadge.style.padding = '2px 5px';
        impBadge.style.borderRadius = '3px';
        impBadge.style.color = '#38bdf8';
        impBadge.textContent = `Impulse: ${impPeak.toFixed(1)} Pa·s`;

        statsRow.appendChild(peakBadge);
        statsRow.appendChild(impBadge);
        card.appendChild(statsRow);

        // Mini Canvas Sparkline
        const canvas = document.createElement('canvas');
        canvas.width = 220;
        canvas.height = 45;
        canvas.style.width = '100%';
        canvas.style.height = '45px';
        canvas.style.background = '#09090b';
        canvas.style.borderRadius = '3px';
        canvas.style.border = '1px solid #27272a';

        const ctx = canvas.getContext('2d');
        if (ctx) {
            ctx.fillStyle = '#09090b';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            if (pVals.length > 1) {
                const min = Math.min(...pVals);
                const max = Math.max(...pVals, min + 1);
                ctx.beginPath();
                ctx.strokeStyle = '#38bdf8';
                ctx.lineWidth = 1.5;
                for (let i = 0; i < pVals.length; i++) {
                    const x = (i / (pVals.length - 1)) * canvas.width;
                    const y = canvas.height - ((pVals[i] - min) / (max - min)) * (canvas.height - 6) - 3;
                    if (i === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                }
                ctx.stroke();
            } else {
                ctx.fillStyle = '#52525b';
                ctx.font = '9px monospace';
                ctx.textAlign = 'center';
                ctx.fillText('Awaiting Telemetry...', canvas.width / 2, canvas.height / 2 + 3);
            }
        }
        card.appendChild(canvas);

        // Action Toolbar
        const actionsRow = document.createElement('div');
        actionsRow.style.display = 'flex';
        actionsRow.style.gap = '6px';
        actionsRow.style.marginTop = '2px';

        // Pin/Unpin Button
        const pinnedIds: string[] = vgNode.parameters.pinned_probe_ids || [];
        const isPinned = pinnedIds.includes(String(gauge.id || idx));
        const pinBtn = document.createElement('button');
        pinBtn.style.flex = '1';
        pinBtn.style.padding = '3px 6px';
        pinBtn.style.fontSize = '9px';
        pinBtn.style.borderRadius = '3px';
        pinBtn.style.border = '1px solid #3f3f46';
        pinBtn.style.cursor = 'pointer';
        pinBtn.style.background = isPinned ? '#1e3a5f' : '#27272a';
        pinBtn.style.color = isPinned ? '#38bdf8' : '#e4e4e7';
        pinBtn.textContent = isPinned ? '📌 Pinned' : '📌 Pin';
        pinBtn.title = isPinned ? 'Unpin from live stream' : 'Pin to live WebSocket telemetry & 60 FPS charts';
        pinBtn.onclick = (e) => {
            e.stopPropagation();
            const idStr = String(gauge.id || idx);
            let updatedPinned = [...pinnedIds];
            if (isPinned) {
                updatedPinned = updatedPinned.filter(id => id !== idStr);
            } else {
                if (updatedPinned.length < 16) {
                    updatedPinned.push(idStr);
                }
            }
            this.stateManager.updateNodeParametersInPlace(vgNode.id, { pinned_probe_ids: updatedPinned });
            this.render();
        };

        // Export CSV Button
        const exportBtn = document.createElement('button');
        exportBtn.style.flex = '1';
        exportBtn.style.padding = '3px 6px';
        exportBtn.style.fontSize = '9px';
        exportBtn.style.borderRadius = '3px';
        exportBtn.style.border = '1px solid #3f3f46';
        exportBtn.style.background = '#27272a';
        exportBtn.style.color = '#e4e4e7';
        exportBtn.style.cursor = 'pointer';
        exportBtn.textContent = '💾 CSV';
        exportBtn.title = 'Export this probe history to CSV';
        exportBtn.onclick = (e) => {
            e.stopPropagation();
            this.exportSingleProbeCSV(vgNode, idx);
        };

        actionsRow.appendChild(pinBtn);
        actionsRow.appendChild(exportBtn);
        card.appendChild(actionsRow);

        return card;
    }

    private openMassiveGaugeExplorer(vgNode: Node, model: Model): void {
        const existing = document.querySelector('.pipeline-gauge-explorer-modal');
        if (existing) existing.remove();

        const modal = document.createElement('div');
        modal.className = 'pipeline-gauge-explorer-modal';
        modal.style.position = 'fixed';
        modal.style.top = '10%';
        modal.style.left = '50%';
        modal.style.transform = 'translateX(-50%)';
        modal.style.width = '600px';
        modal.style.maxHeight = '75vh';
        modal.style.background = '#18181b';
        modal.style.border = '1px solid #3f3f46';
        modal.style.borderRadius = '8px';
        modal.style.boxShadow = '0 12px 36px rgba(0,0,0,0.7)';
        modal.style.zIndex = '9999';
        modal.style.display = 'flex';
        modal.style.flexDirection = 'column';
        modal.style.overflow = 'hidden';

        // Header
        const header = document.createElement('div');
        header.style.padding = '12px 16px';
        header.style.background = '#27272a';
        header.style.display = 'flex';
        header.style.justifyContent = 'space-between';
        header.style.alignItems = 'center';
        header.style.borderBottom = '1px solid #3f3f46';

        const title = document.createElement('div');
        title.style.fontWeight = 'bold';
        title.style.fontSize = '13px';
        title.style.color = '#38bdf8';
        title.textContent = `🔍 Virtual Gauge Explorer — ${vgNode.parameters.name || vgNode.id}`;

        const closeBtn = document.createElement('button');
        closeBtn.style.background = 'none';
        closeBtn.style.border = 'none';
        closeBtn.style.color = '#a1a1aa';
        closeBtn.style.fontSize = '16px';
        closeBtn.style.cursor = 'pointer';
        closeBtn.textContent = '✕';
        closeBtn.onclick = () => modal.remove();

        header.appendChild(title);
        header.appendChild(closeBtn);
        modal.appendChild(header);

        // Filter Controls Bar
        const filterBar = document.createElement('div');
        filterBar.style.padding = '10px 16px';
        filterBar.style.background = '#1f1f23';
        filterBar.style.borderBottom = '1px solid #27272a';
        filterBar.style.display = 'flex';
        filterBar.style.gap = '8px';
        filterBar.style.alignItems = 'center';

        const searchInput = document.createElement('input');
        searchInput.type = 'text';
        searchInput.placeholder = 'Search by ID, name, or index (e.g. #1042)...';
        searchInput.style.flex = '1';
        searchInput.style.padding = '6px 10px';
        searchInput.style.background = '#09090b';
        searchInput.style.border = '1px solid #3f3f46';
        searchInput.style.borderRadius = '4px';
        searchInput.style.color = '#fff';
        searchInput.style.fontSize = '11px';
        filterBar.appendChild(searchInput);

        modal.appendChild(filterBar);

        // Table Container
        const tableContainer = document.createElement('div');
        tableContainer.style.flex = '1';
        tableContainer.style.overflowY = 'auto';
        tableContainer.style.padding = '0 16px';
        modal.appendChild(tableContainer);

        // Footer Pagination
        const footer = document.createElement('div');
        footer.style.padding = '8px 16px';
        footer.style.background = '#27272a';
        footer.style.borderTop = '1px solid #3f3f46';
        footer.style.display = 'flex';
        footer.style.justifyContent = 'space-between';
        footer.style.alignItems = 'center';
        footer.style.fontSize = '11px';
        footer.style.color = '#a1a1aa';

        const pageInfo = document.createElement('span');
        const paginationBtns = document.createElement('div');
        paginationBtns.style.display = 'flex';
        paginationBtns.style.gap = '6px';

        const prevBtn = document.createElement('button');
        prevBtn.textContent = '◀ Prev';
        prevBtn.style.padding = '4px 8px';
        prevBtn.style.background = '#3f3f46';
        prevBtn.style.border = 'none';
        prevBtn.style.borderRadius = '3px';
        prevBtn.style.color = '#fff';
        prevBtn.style.cursor = 'pointer';

        const nextBtn = document.createElement('button');
        nextBtn.textContent = 'Next ▶';
        nextBtn.style.padding = '4px 8px';
        nextBtn.style.background = '#3f3f46';
        nextBtn.style.border = 'none';
        nextBtn.style.borderRadius = '3px';
        nextBtn.style.color = '#fff';
        nextBtn.style.cursor = 'pointer';

        paginationBtns.appendChild(prevBtn);
        paginationBtns.appendChild(nextBtn);
        footer.appendChild(pageInfo);
        footer.appendChild(paginationBtns);
        modal.appendChild(footer);

        let currentPage = 1;
        const pageSize = 50;

        const isExternal = vgNode.parameters.source_mode === 'external_file';
        const rawGauges: any[] = vgNode.parameters.gauges || [];
        const externalCount = vgNode.parameters.external_probe_count || 0;

        const renderTable = () => {
            tableContainer.innerHTML = '';
            const query = searchInput.value.toLowerCase().trim();

            let displayGauges: any[] = [];
            if (!isExternal) {
                displayGauges = rawGauges.filter((g, idx) => {
                    const idStr = String(g.id || `P${idx + 1}`).toLowerCase();
                    const nameStr = String(g.name || '').toLowerCase();
                    const idxStr = `#${idx + 1}`;
                    return !query || idStr.includes(query) || nameStr.includes(query) || idxStr.includes(query);
                });
            } else {
                const count = externalCount > 0 ? externalCount : 1000;
                for (let i = 0; i < count; i++) {
                    const idStr = `P${i + 1}`;
                    const idxStr = `#${i + 1}`;
                    if (!query || idStr.toLowerCase().includes(query) || idxStr.includes(query)) {
                        displayGauges.push({ id: idStr, idx: i, isExt: true });
                    }
                    if (displayGauges.length >= 5000) break;
                }
            }

            const totalPages = Math.max(1, Math.ceil(displayGauges.length / pageSize));
            if (currentPage > totalPages) currentPage = totalPages;
            pageInfo.textContent = `Showing ${(currentPage - 1) * pageSize + 1}–${Math.min(currentPage * pageSize, displayGauges.length)} of ${displayGauges.length.toLocaleString()} matching probes`;

            prevBtn.disabled = currentPage <= 1;
            nextBtn.disabled = currentPage >= totalPages;
            prevBtn.style.opacity = currentPage <= 1 ? '0.5' : '1.0';
            nextBtn.style.opacity = currentPage >= totalPages ? '0.5' : '1.0';

            const table = document.createElement('table');
            table.style.width = '100%';
            table.style.borderCollapse = 'collapse';
            table.style.fontSize = '11px';

            const thead = document.createElement('thead');
            thead.innerHTML = `
                <tr style="border-bottom: 1px solid #3f3f46; color: #71717a; text-align: left;">
                    <th style="padding: 8px 4px;">ID / Index</th>
                    <th style="padding: 8px 4px;">Position</th>
                    <th style="padding: 8px 4px; text-align: right;">Actions</th>
                </tr>
            `;
            table.appendChild(thead);

            const tbody = document.createElement('tbody');
            const pageItems = displayGauges.slice((currentPage - 1) * pageSize, currentPage * pageSize);

            const pinnedIds: string[] = vgNode.parameters.pinned_probe_ids || [];

            pageItems.forEach((item: any) => {
                const originalIdx = item.isExt ? item.idx : rawGauges.indexOf(item);
                const posStr = item.x !== undefined ? `(${item.x}, ${item.y}, ${item.z})` : (item.r !== undefined ? `(R:${item.r}, Z:${item.z})` : 'External Buffer');
                const isPinned = pinnedIds.includes(String(item.id || originalIdx));

                const tr = document.createElement('tr');
                tr.style.borderBottom = '1px solid #27272a';
                tr.style.cursor = 'pointer';
                tr.onmouseenter = () => tr.style.background = 'rgba(56, 189, 248, 0.06)';
                tr.onmouseleave = () => tr.style.background = 'transparent';

                const tdName = document.createElement('td');
                tdName.style.padding = '6px 4px';
                tdName.textContent = item.name || item.id || `Probe #${originalIdx + 1}`;

                const tdPos = document.createElement('td');
                tdPos.style.padding = '6px 4px';
                tdPos.style.color = '#a1a1aa';
                tdPos.textContent = posStr;

                const tdActions = document.createElement('td');
                tdActions.style.padding = '6px 4px';
                tdActions.style.textAlign = 'right';

                const inspectBtn = document.createElement('button');
                inspectBtn.textContent = 'Inspect';
                inspectBtn.style.padding = '2px 6px';
                inspectBtn.style.fontSize = '9px';
                inspectBtn.style.borderRadius = '3px';
                inspectBtn.style.border = '1px solid #0284c7';
                inspectBtn.style.background = '#0369a1';
                inspectBtn.style.color = '#fff';
                inspectBtn.style.cursor = 'pointer';
                inspectBtn.style.marginRight = '4px';
                inspectBtn.onclick = (e) => {
                    e.stopPropagation();
                    modal.remove();
                    this.activeModelId = model.id;
                    this.stateManager.selectNode(model.id, vgNode.id);
                    this.selectedGaugeIndex = originalIdx;
                    this.stateManager.setSelectedGaugeIndex(originalIdx);
                    this.render({ scrollSelectedIntoView: true });
                };

                const pinBtn = document.createElement('button');
                pinBtn.textContent = isPinned ? 'Pinned' : 'Pin';
                pinBtn.style.padding = '2px 6px';
                pinBtn.style.fontSize = '9px';
                pinBtn.style.borderRadius = '3px';
                pinBtn.style.border = '1px solid #3f3f46';
                pinBtn.style.background = isPinned ? '#1e3a5f' : '#27272a';
                pinBtn.style.color = isPinned ? '#38bdf8' : '#ccc';
                pinBtn.style.cursor = 'pointer';
                pinBtn.onclick = (e) => {
                    e.stopPropagation();
                    const idStr = String(item.id || originalIdx);
                    let updatedPinned = [...pinnedIds];
                    if (isPinned) {
                        updatedPinned = updatedPinned.filter(id => id !== idStr);
                    } else {
                        if (updatedPinned.length < 16) updatedPinned.push(idStr);
                    }
                    this.stateManager.updateNodeParametersInPlace(vgNode.id, { pinned_probe_ids: updatedPinned });
                    renderTable();
                    this.render();
                };

                tdActions.appendChild(inspectBtn);
                tdActions.appendChild(pinBtn);

                tr.appendChild(tdName);
                tr.appendChild(tdPos);
                tr.appendChild(tdActions);

                tbody.appendChild(tr);
            });

            table.appendChild(tbody);
            tableContainer.appendChild(table);
        };

        searchInput.oninput = () => {
            currentPage = 1;
            renderTable();
        };

        prevBtn.onclick = () => {
            if (currentPage > 1) {
                currentPage--;
                renderTable();
            }
        };

        nextBtn.onclick = () => {
            currentPage++;
            renderTable();
        };

        renderTable();
        document.body.appendChild(modal);
    }

    private exportSingleProbeCSV(node: Node, gaugeIdx: number): void {
        const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
        const history = this.stateManager.getTelemetry(node.id)
            || (owningModel ? this.stateManager.getTelemetry(`${owningModel.id}-gauges`) : undefined);
        const gauges: any[] = node.parameters.gauges || [];
        const gauge = gauges[gaugeIdx] || { id: `P${gaugeIdx + 1}` };
        const times: number[] = history?.times || history?.gauge_times || [];
        const gId = gauge.id || gauge.name || `G${gaugeIdx + 1}`;
        const histItem = history?.[gaugeIdx]
            || history?.gauges_history?.find?.((h: any) => h.id === gId || h.id === String(gaugeIdx))
            || history?.gauges_history?.[gaugeIdx];
        
        let csvContent = `time_s,pressure_Pa,overpressure_Pa,impulse_Pas\n`;
        if (histItem && histItem.channel_values) {
            const pVals = histItem.channel_values[0] || [];
            const opVals = histItem.channel_values[7] || [];
            const impVals = histItem.channel_values[8] || [];
            const len = Math.max(times.length, pVals.length);
            for (let i = 0; i < len; ++i) {
                const t = times[i] !== undefined ? times[i] : i;
                const p = pVals[i] !== undefined ? pVals[i] : '';
                const op = opVals[i] !== undefined ? opVals[i] : '';
                const imp = impVals[i] !== undefined ? impVals[i] : '';
                csvContent += `${t},${p},${op},${imp}\n`;
            }
        }
        
        const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.setAttribute('href', url);
        link.setAttribute('download', `probe_${gauge.id || gaugeIdx + 1}_history.csv`);
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
    }

    public startInPlaceRename(node: Node, labelElement: HTMLElement): void {
        const currentName = node.parameters.name || node.id;
        const input = document.createElement('input');
        input.type = 'text';
        input.value = node.parameters.name || '';
        input.placeholder = node.id;
        input.className = 'pipeline-rename-input';
        
        let isCommitted = false;

        const commitRename = () => {
            if (isCommitted) return;
            isCommitted = true;
            const newName = input.value.trim();
            if (newName !== (node.parameters.name || '')) {
                this.stateManager.updateNodeParameters(node.id, { name: newName || undefined });
            } else {
                labelElement.textContent = node.parameters.name || node.id;
            }
        };

        const cancelRename = () => {
            if (isCommitted) return;
            isCommitted = true;
            labelElement.textContent = node.parameters.name || node.id;
        };

        input.addEventListener('blur', commitRename);
        input.addEventListener('keydown', (ev) => {
            ev.stopPropagation();
            if (ev.key === 'Enter') {
                ev.preventDefault();
                commitRename();
            } else if (ev.key === 'Escape') {
                ev.preventDefault();
                cancelRename();
            }
        });
        input.addEventListener('keyup', (ev) => ev.stopPropagation());
        input.addEventListener('click', (ev) => ev.stopPropagation());
        input.addEventListener('dblclick', (ev) => ev.stopPropagation());

        labelElement.innerHTML = '';
        labelElement.appendChild(input);
        input.focus();
        input.select();
    }

    public startInPlaceSliceRename(domainNode: Node, sliceIndex: number, slice: any, labelElement: HTMLElement): void {
        const axisLabel = getSliceAxisLabel(slice.axis);
        const defaultName = `Slice #${sliceIndex} (${axisLabel})`;
        const currentName = slice.name || defaultName;
        const input = document.createElement('input');
        input.type = 'text';
        input.value = slice.name || '';
        input.placeholder = defaultName;
        input.className = 'pipeline-rename-input';
        
        let isCommitted = false;

        const commitRename = () => {
            if (isCommitted) return;
            isCommitted = true;
            const newName = input.value.trim();
            const currentSlices = [...(domainNode.parameters.slices || [])];
            if (sliceIndex >= 0 && sliceIndex < currentSlices.length) {
                const targetSlice = { ...currentSlices[sliceIndex] };
                if (newName) {
                    targetSlice.name = newName;
                } else {
                    delete targetSlice.name;
                }
                currentSlices[sliceIndex] = targetSlice;
                this.stateManager.updateNodeParametersInPlace(domainNode.id, { slices: currentSlices });
                (window as any).transportController?.onSliceConfigChange?.(currentSlices);
                this.render();
            } else {
                labelElement.textContent = slice.name || defaultName;
            }
        };

        const cancelRename = () => {
            if (isCommitted) return;
            isCommitted = true;
            labelElement.textContent = slice.name || defaultName;
        };

        input.addEventListener('blur', commitRename);
        input.addEventListener('keydown', (ev) => {
            ev.stopPropagation();
            if (ev.key === 'Enter') {
                ev.preventDefault();
                commitRename();
            } else if (ev.key === 'Escape') {
                ev.preventDefault();
                cancelRename();
            }
        });
        input.addEventListener('keyup', (ev) => ev.stopPropagation());
        input.addEventListener('click', (ev) => ev.stopPropagation());
        input.addEventListener('dblclick', (ev) => ev.stopPropagation());

        labelElement.innerHTML = '';
        labelElement.appendChild(input);
        input.focus();
        input.select();
    }

    public startInPlaceGaugeRename(gaugeNode: Node, gaugeIndex: number, gauge: any, labelElement: HTMLElement): void {
        const defaultName = `Gauge ${gauge.id || '#' + (gaugeIndex + 1)}`;
        const currentName = gauge.name || defaultName;
        const input = document.createElement('input');
        input.type = 'text';
        input.value = gauge.name || gauge.id || '';
        input.placeholder = defaultName;
        input.className = 'pipeline-rename-input';
        
        let isCommitted = false;

        const commitRename = () => {
            if (isCommitted) return;
            isCommitted = true;
            const newName = input.value.trim();
            const currentGauges = [...(gaugeNode.parameters.gauges || [])];
            if (gaugeIndex >= 0 && gaugeIndex < currentGauges.length) {
                const targetGauge = { ...currentGauges[gaugeIndex] };
                if (newName) {
                    targetGauge.name = newName;
                    targetGauge.id = newName;
                } else {
                    delete targetGauge.name;
                }
                currentGauges[gaugeIndex] = targetGauge;
                this.stateManager.updateNodeParametersInPlace(gaugeNode.id, { gauges: currentGauges });
                this.render();
            } else {
                labelElement.textContent = gauge.name || gauge.id || defaultName;
            }
        };

        const cancelRename = () => {
            if (isCommitted) return;
            isCommitted = true;
            labelElement.textContent = gauge.name || gauge.id || defaultName;
        };

        input.addEventListener('blur', commitRename);
        input.addEventListener('keydown', (ev) => {
            ev.stopPropagation();
            if (ev.key === 'Enter') {
                ev.preventDefault();
                commitRename();
            } else if (ev.key === 'Escape') {
                ev.preventDefault();
                cancelRename();
            }
        });
        input.addEventListener('keyup', (ev) => ev.stopPropagation());
        input.addEventListener('click', (ev) => ev.stopPropagation());
        input.addEventListener('dblclick', (ev) => ev.stopPropagation());

        labelElement.innerHTML = '';
        labelElement.appendChild(input);
        input.focus();
        input.select();
    }

    public startModelRename(model: Model, targetElement: HTMLElement): void {
        const isSelect = targetElement instanceof HTMLSelectElement || targetElement.tagName === 'SELECT';
        if (isSelect && targetElement.style.display === 'none') {
            const existingInput = targetElement.parentElement?.querySelector('.pipeline-model-rename-input') as HTMLInputElement;
            if (existingInput) {
                existingInput.focus();
                existingInput.select();
                return;
            }
        }

        const currentName = model.name || model.id;
        const input = document.createElement('input');
        input.type = 'text';
        input.value = model.name || '';
        input.placeholder = model.id;
        input.className = 'pipeline-rename-input pipeline-model-rename-input';
        
        let isCommitted = false;

        const cleanup = () => {
            if (isSelect) {
                input.remove();
                targetElement.style.display = '';
            }
        };

        const commitRename = () => {
            if (isCommitted) return;
            isCommitted = true;
            cleanup();
            const newName = input.value.trim();
            if (newName && newName !== currentName) {
                this.stateManager.renameModel(model.id, newName);
            }
            this.render();
        };

        const cancelRename = () => {
            if (isCommitted) return;
            isCommitted = true;
            cleanup();
            this.render();
        };

        input.addEventListener('blur', commitRename);
        input.addEventListener('keydown', (ev) => {
            ev.stopPropagation();
            if (ev.key === 'Enter') {
                ev.preventDefault();
                commitRename();
            } else if (ev.key === 'Escape') {
                ev.preventDefault();
                cancelRename();
            }
        });
        input.addEventListener('keyup', (ev) => ev.stopPropagation());
        input.addEventListener('click', (ev) => ev.stopPropagation());
        input.addEventListener('dblclick', (ev) => ev.stopPropagation());
        input.addEventListener('mousedown', (ev) => ev.stopPropagation());

        if (isSelect) {
            targetElement.style.display = 'none';
            if (targetElement.parentElement) {
                targetElement.parentElement.insertBefore(input, targetElement);
            }
            input.style.width = '140px';
            input.style.maxWidth = '170px';
            input.style.boxSizing = 'border-box';
        } else {
            targetElement.innerHTML = '';
            targetElement.appendChild(input);
        }

        input.focus();
        input.select();
    }

    private getNodeDisplayName(node: Node): string {
        if (node.parameters?.name && String(node.parameters.name).trim().length > 0) {
            return String(node.parameters.name);
        }
        switch (node.type) {
            case 'CFDSolver3D': return 'CFD Solver 3D';
            case 'CFDSolver2D': return 'CFD Solver 2D';
            case 'CFDSolver': return 'CFD Solver 1D';
            case 'FEMDomain3D': return 'FEM Solver';
            case 'MPMDomain3D': return 'MPM Solver 3D';
            case 'SPHDomain3D': return 'Gamma-SPH Solver 3D';
            case 'MPMDomain2D': return 'MPM Solver 2D';
            case 'FEMFSICoupler3D': return 'FEM-FSI Coupler';
            case 'FSICoupler3D': return 'FSI Coupler 3D';
            case 'FSICoupler2D': return 'FSI Coupler 2D';
            case 'MPMContactCoupler3D': return 'Bardenhagen Coupler';
            case 'DomainMesh3D': return 'Domain Mesh 3D';
            case 'SparseDomainMesh3D': return 'Sparse Mesh 3D';
            case 'DomainMesh2D': return 'Domain Mesh 2D';
            case 'SparseDomainMesh2D': return 'Sparse Mesh 2D';
            case 'DomainMesh': return 'Domain Mesh 1D';
            case 'MarineHarbourDomain': return 'Marine Harbour Domain';
            case 'Remap1DTo3DNode': return '1D→3D Remap';
            case 'Remap2DTo3DNode': return '2D→3D Remap';
            case 'Remap3DTo3DNode': return '3D→3D Remap';
            case 'Remap1DTo2DNode': return '1D→2D Remap';
            case 'RemapNode': return '1D→2D Remap';
            case 'Obstacle': return '2D Rigid Obstacle';
            case 'Obstacle3D': return '3D CSG Obstacle';
            case 'MPMObject2D': return 'MPM Object 2D';
            case 'MPMObject3D': return 'MPM Object 3D';
            case 'SPHObject3D': return 'SPH Object 3D';
            case 'Charge1D': return 'Charge 1D';
            case 'Charge2D': return 'Charge 2D';
            case 'Charge3D': return 'Charge 3D';
            default: return node.type;
        }
    }

    private getNodeTypeSummary(node: Node, model?: Model): string {
        switch (node.type) {
            case 'MarineHarbourDomain':
                return 'Multi-Physics';
            case 'CFDSolver3D': {
                const dev = (node.parameters.device || 'CUDA').toUpperCase();
                const sts = String(node.parameters.space_time_scheme || '');
                let schemeLabel = 'MUSCL';
                if (sts.includes('ADER-3') || (!sts && (node.parameters.temporal_order === 6 || node.parameters.temporal_order === 3 || node.parameters.spatial_order === 3))) {
                    schemeLabel = 'ADER-3';
                } else if (sts.includes('ADER-2') || (!sts && node.parameters.temporal_order === 5)) {
                    schemeLabel = 'ADER-2';
                }
                return `${dev} ${schemeLabel}`;
            }
            case 'CFDSolver2D': {
                const dev = (node.parameters.device || 'CUDA').toUpperCase();
                return `${dev} 2D`;
            }
            case 'CFDSolver':
                return '1D CFD';
            case 'FEMDomain3D': {
                const dev = (node.parameters.device || 'CUDA').toUpperCase();
                const isPb = String(node.parameters.contact_search_method || '').includes('Pinball');
                return isPb ? `${dev} FEM · Pinball` : `${dev} FEM`;
            }
            case 'MPMDomain3D': {
                const dev = (node.parameters.device || 'CUDA').toUpperCase();
                const ts = node.parameters.transfer_scheme || 'BSpline';
                const cm = String(node.parameters.contact_method || 'Single-Velocity');
                const isBard = cm.includes('Bardenhagen') || cm.includes('Multi-Velocity');
                const weldTag = node.parameters.enable_impact_welding ? ' · Weld' : '';
                const splitVal = node.parameters.enable_crack_splitting;
                const splitTag = (splitVal === true || splitVal === 'true' || splitVal === 'Enabled') ? ' · DFGS' : '';
                const formStr = String(node.parameters.mpm_formulation || '');
                const tlTag = (formStr.includes('Total Lagrangian') || formStr.includes('TLMPM')) ? ' · TLMPM' : '';
                return isBard ? `${dev} MPM · ${ts} (Multi-Vel${tlTag}${weldTag}${splitTag})` : `${dev} MPM · ${ts}${tlTag}${weldTag}${splitTag}`;
            }
            case 'SPHDomain3D': {
                const dev = (node.parameters.device || 'GPU').toUpperCase();
                const fluxRaw = String(node.parameters.flux_scheme || 'Gamma-Riemann HLLC');
                const fluxShort = fluxRaw.includes('HLLC') ? 'HLLC' : (fluxRaw.includes('Acoustic') ? 'Acoustic' : 'AV');
                const aleRaw = String(node.parameters.ale_mode || 'ALE Shift');
                const aleShort = aleRaw.includes('Total Lagrangian') || aleRaw.includes('TL-SPH') ? 'TL-SPH' : (aleRaw === 'ALE Shift' ? 'ALE' : aleRaw);
                const splitTag = parseParamBool(node.parameters.enable_gas_splitting, false) ? ' · Split' : '';
                const weldTag = parseParamBool(node.parameters.enable_impact_welding, false) ? ' · Weld' : '';
                return `${dev} γ-SPH · ${fluxShort} (${aleShort}${weldTag}${splitTag})`;
            }
            case 'Material':
            case 'MPMMaterialSteel' as any:
            case 'MPMMaterial' as any:
            case 'MaterialSteel' as any:
                return this.getCompactMaterialSummary(node);
            case 'TriggerLocation3D':
            case 'DetonatorLocation3D': {
                const x = Number(node.parameters.detonator_x ?? node.parameters.trigger_x ?? 0.5);
                const y = Number(node.parameters.detonator_y ?? node.parameters.trigger_y ?? 0.5);
                const z = Number(node.parameters.detonator_z ?? node.parameters.trigger_z ?? 0.5);
                return `${x}, ${y}, ${z}`;
            }
            case 'TriggerLocation':
            case 'DetonatorLocation': {
                const r = Number(node.parameters.detonator_r ?? node.parameters.trigger_r ?? 0.0);
                const z = Number(node.parameters.detonator_z ?? node.parameters.trigger_z ?? 0.1);
                return `${r}, ${z}`;
            }
            case 'Charge3D': {
                const ppc = node.parameters?.ppc ?? 64;
                return `${node.parameters.charge_mass || '0.85'} kg (${ppc} PPC)`;
            }
            case 'Charge2D': {
                const shape = node.parameters?.shape || 'Sphere';
                return `${node.parameters.charge_mass ?? '0.85'} kg (${shape})`;
            }
            case 'Charge1D':
                return `${node.parameters.charge_mass ?? '0.85'} kg (1D)`;
            case 'DomainMesh3D':
            case 'SparseDomainMesh3D': {
                const mc = resolveMeshCounts(node, model as any);
                const nx = mc.nx || 1;
                const ny = mc.ny || 1;
                const nz = mc.nz || 1;
                const dims = (nx === ny && ny === nz) ? `${nx}³` : `${nx}×${ny}×${nz}`;
                const csTag = mc.cellSize < 0.01 ? `${Number((mc.cellSize * 1000).toFixed(2))}mm` : `${Number(mc.cellSize.toFixed(4))}m`;
                const isFEMVoxel = Boolean(model && model.nodes.some(n => n.type === 'FEMDomain3D') && !model.nodes.some(n => isParticleDomain3DNode(n.type)) && !model.nodes.some(n => n.type === 'CFDSolver3D'));
                if (isFEMVoxel) return `🧱 ${dims} (${csTag} Voxel)`;
                return node.type === 'SparseDomainMesh3D' ? `⚡ ${dims} (${csTag} Sparse 8³)` : `${dims} (${csTag})`;
            }
            case 'DomainMesh2D':
            case 'SparseDomainMesh2D': {
                const maxR = Number(node.parameters.max_r ?? 1.0);
                const minR = Number(node.parameters.min_r ?? 0.0);
                const maxZ = Number(node.parameters.max_z ?? 1.0);
                const minZ = Number(node.parameters.min_z ?? 0.0);
                const cs = Number(node.parameters.cell_size ?? 0.005);
                const nr = Math.max(1, Math.round((maxR - minR) / (cs || 0.005)));
                const nz = Math.max(1, Math.round((maxZ - minZ) / (cs || 0.005)));
                const dims = `${nr}×${nz} (${cs}m)`;
                return node.type === 'SparseDomainMesh2D' ? `⚡ ${dims} (Sparse 8²)` : dims;
            }
            case 'DomainMesh':
                return `${node.parameters.domain_radius ?? 1.0}m (${node.parameters.num_cells ?? 500} cells)`;
            case 'MPMDomain2D': {
                const ts = node.parameters.transfer_scheme || 'BSpline';
                return `${(node.parameters.device || 'CPU').toUpperCase()} 2D MPM · ${ts}`;
            }
            case 'Obstacle':
                return node.parameters.is_destructible ? 'Destructible 2D' : 'Rigid 2D Box';
            case 'Obstacle3D':
                return `${node.parameters.shape_type || 'Box'} 3D`;
            case 'RemapNode':
            case 'Remap1DTo2DNode':
                return '1D→2D';
            case 'Remap1DTo3DNode':
                return '1D→3D';
            case 'Remap2DTo3DNode':
                return '2D→3D';
            case 'Remap3DTo3DNode':
                return '3D→3D';
            case 'ThePainter':
                return '1D Init';
            case 'TelemetryContour':
                return '2D Contour';
            case 'TelemetryGraph':
                return '1D/Probe Plot';
            case 'TelemetryText':
                return 'Console Log';
            case 'VTKOutput':
                return 'VTK/HDF5';
            case 'STLGeometry': {
                const stlRef = node.parameters.stl_file || node.parameters.file_path;
                return stlRef && stlRef !== 'None specified' ? (String(stlRef).replace(/\\/g, '/').split('/').pop() || 'STL') : 'STL CAD';
            }
            case 'PrimitiveGeometry3D':
                return node.parameters.shape_type || 'CSG';
            case 'FSICoupler2D':
                return '2D CFD-MPM';
            case 'FSICoupler3D':
                return isModelSphContext(model?.nodes) ? '3D CFD-γ-SPH' : '3D CFD-MPM';
            case 'FEMFSICoupler3D':
                return '3D CFD-FEM';
            case 'MPMContactCoupler3D': {
                const mode = String(node.parameters?.coupler_mode || 'Bonded (Single-Velocity)');
                const tag = String(node.parameters?.coupler_group_tag || 'Bonded Group A');
                return mode.includes('Independent') ? 'Independent' : tag.replace('Bonded ', '');
            }
            case 'MPMObject2D':
            case 'MPMObject3D':
            case 'SPHObject3D': {
                const mc = resolveMPMCounts(node, model as any);
                const nPts = mc.estParticles ?? 0;
                const ptStr = nPts >= 1e6 ? `${(nPts / 1e6).toFixed(2)}M pts` : (nPts >= 1e3 ? `${(nPts / 1e3).toFixed(1)}k pts` : `${nPts} pts`);
                const fallbackShape = resolveParticleSolverMode(model?.nodes, node, this.stateManager.getCurrentState()?.connections) === 'sph'
                    ? 'γ-SPH 3D'
                    : (node.type === 'MPMObject3D' ? 'MPM 3D' : 'MPM 2D');
                return `${node.parameters.shape_type || fallbackShape} · ${ptStr}`;
            }
            case 'FEMObject3D': {
                const shape = node.parameters.shape_type || (node.parameters.mesh_source === 'Cylinder Generator' ? 'Cylinder' : (node.parameters.mesh_source === 'STL Tetrahedral Mesher' ? 'STL' : (node.parameters.mesh_source === 'LS-DYNA Keyword File' ? 'LS-DYNA File' : 'Box')));
                const fc = resolveFEMCounts(node, model as any);
                const nEl = fc.numElements || 0;
                const elStr = nEl >= 1e6 ? `${(nEl / 1e6).toFixed(2)}M elems` : (nEl >= 1e3 ? `${(nEl / 1e3).toFixed(1)}k elems` : `${nEl} elems`);
                const domNode = model ? model.nodes.find(n => n.type === 'FEMDomain3D') : null;
                const rawTopo = String(node.parameters.element_topology || 'Inherit Domain');
                const effTopo = (!rawTopo || rawTopo === 'Inherit Domain' || rawTopo === 'Inherit')
                    ? String(domNode?.parameters?.element_topology || 'Hex8')
                    : rawTopo;
                const topo = effTopo === 'Tet4_ANP' ? ' [Tet4]' : (effTopo === 'Tet4' ? ' [Tet4]' : (effTopo === 'Hex8_SRI' ? ' [SRI]' : (effTopo === 'Hex8_FullGauss8' ? ' [G8]' : '')));
                let voxelH = Number(node.parameters.voxel_size ?? 0);
                if (!(voxelH > 1e-9) && model) {
                    const linkedGridId = node.parameters.voxel_grid;
                    const linkedGrid = linkedGridId ? model.nodes.find(n => n.id === linkedGridId && isDomainMesh3DNode(n.type)) : null;
                    const hasCFD = model.nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain');
                    const domGrid = !hasCFD ? model.nodes.find(n => isDomainMesh3DNode(n.type)) : null;
                    const gridH = Number((linkedGrid || domGrid)?.parameters?.cell_size ?? 0);
                    const domH = Number(domNode?.parameters?.voxel_size ?? 0);
                    voxelH = gridH > 1e-9 ? gridH : domH;
                }
                const hTag = voxelH > 1e-9
                    ? (voxelH < 0.01 ? ` h=${Number((voxelH * 1000).toFixed(2))}mm` : ` h=${Number(voxelH.toFixed(4))}m`)
                    : '';
                const rx = Number(node.parameters.rot_x ?? 0);
                const ry = Number(node.parameters.rot_y ?? 0);
                const rz = Number(node.parameters.rot_z ?? 0);
                const rotTag = (Math.abs(rx) > 1e-4 || Math.abs(ry) > 1e-4 || Math.abs(rz) > 1e-4)
                    ? ` ↻(${Number(rx.toFixed(1))},${Number(ry.toFixed(1))},${Number(rz.toFixed(1))}°)`
                    : '';
                if (shape === 'Box' || shape === 'Plate') {
                    const lx = Number(node.parameters.size_x ?? 0);
                    const ly = Number(node.parameters.size_y ?? 0);
                    const lz = Number(node.parameters.size_z ?? 0);
                    const nx = (voxelH > 1e-9 && lx > 0) ? Math.max(1, Math.min(512, Math.round(lx / voxelH))) : (node.parameters.nx ?? 10);
                    const ny = (voxelH > 1e-9 && ly > 0) ? Math.max(1, Math.min(512, Math.round(ly / voxelH))) : (node.parameters.ny ?? 10);
                    const nz = (voxelH > 1e-9 && lz > 0) ? Math.max(1, Math.min(512, Math.round(lz / voxelH))) : (node.parameters.nz ?? 10);
                    const voxLabel = voxelH > 1e-9 ? 'Voxel ' : '';
                    return `${shape} ${voxLabel}${nx}×${ny}×${nz}${hTag}${topo} · ${elStr}${rotTag}`;
                } else if (shape === 'Cylinder') {
                    if (voxelH > 1e-9) {
                        return `Cyl Voxel${hTag}${topo} · ${elStr}${rotTag}`;
                    }
                    const nr = node.parameters.nx ?? 2;
                    const nz = node.parameters.nz ?? 4;
                    return `Cyl ${nr}r×${nz}z${topo} · ${elStr}${rotTag}`;
                } else if (shape === 'STL') {
                    const stlTopo = (effTopo === 'Tet4_ANP' || effTopo === 'Tet4') ? 'Tet4' : 'Hex8';
                    return `STL ${stlTopo}${hTag} · ${elStr}${rotTag}`;
                } else {
                    return `${shape}${hTag}${topo} · ${elStr}${rotTag}`;
                }
            }
            case 'LSDynaImporter3D': {
                const kRef = node.parameters.k_file || node.parameters.file_path;
                return kRef && kRef !== 'None specified' ? (String(kRef).replace(/\\/g, '/').split('/').pop() || 'LS-DYNA') : 'LS-DYNA';
            }
            case 'VirtualGauges':
            case 'VirtualGauges3D': {
                const isExternal = node.parameters.source_mode === 'external_file';
                const count = isExternal ? (node.parameters.external_probe_count || 0) : (node.parameters.gauges?.length || 0);
                return `${count} probe${count === 1 ? '' : 's'}`;
            }
            default:
                return node.type;
        }
    }

    private getCompactMaterialSummary(node: Node): string {
        const diff = getMaterialPresetDiff(node.parameters);
        const modSuffix = (diff.basePreset && diff.isModified) ? '*' : '';
        const matType = node.parameters.material_type;
        if (matType === 'Air') return `Air (STP)${modSuffix}`;
        if (matType === 'JWL Charge') return `JWL (${node.parameters.composition || 'TNT'})${modSuffix}`;
        if (matType === 'Ideal Gas Charge') return `Ideal Gas (${node.parameters.composition || 'TNT'})${modSuffix}`;

        const effectivePreset = (node.parameters.preset && node.parameters.preset !== 'Custom')
            ? node.parameters.preset
            : diff.basePreset;
        const dfgsParam = node.parameters.enable_crack_splitting;
        const dfgsSuffix = (dfgsParam === 'Enabled' || dfgsParam === true) ? ' · DFGS'
            : (dfgsParam === 'Disabled' || dfgsParam === false) ? ' · No-DFGS' : '';
        const formParam = String(node.parameters.mpm_formulation || 'Default');
        const formSuffix = (formParam.includes('Total Lagrangian') || formParam.includes('TLMPM')) ? ' · TLMPM'
            : (formParam.includes('Updated Lagrangian') || formParam.includes('ULMPM')) ? ' · ULMPM' : '';
        if (effectivePreset) {
            let shortName = effectivePreset;
            if (effectivePreset.includes('Water') || effectivePreset.includes('Tait')) shortName = 'Tait Water';
            else if (effectivePreset.includes('Air')) shortName = 'Air (STP)';
            else if (effectivePreset.includes('TNT') || effectivePreset.includes('JWL')) shortName = 'JWL TNT';
            else if (effectivePreset.includes('Steel') || effectivePreset.includes('4150') || effectivePreset.includes('4340') || effectivePreset.includes('Krupp') || effectivePreset.includes('E22') || effectivePreset.includes('RHA') || effectivePreset.includes('AXS-488')) shortName = 'Steel';
            else if (effectivePreset.includes('Concrete')) shortName = 'Concrete';
            else if (effectivePreset.includes('Soil') || effectivePreset.includes('Sand')) shortName = 'Soil';
            else if (effectivePreset.length > 14) shortName = effectivePreset.slice(0, 13) + '…';
            return `${shortName}${modSuffix}${formSuffix}${dfgsSuffix}`;
        }

        const matModel = node.parameters.material_model;
        if (matModel) {
            if (matModel.includes('Johnson-Cook') && matModel.includes('Mie-Grüneisen')) return 'JC + MG';
            if (matModel.includes('Johnson-Cook')) return 'Johnson-Cook';
            if (matModel.includes('Mie-Grüneisen')) return 'Mie-Grüneisen';
            if (matModel.includes('Steinberg')) return 'Steinberg-G';
            if (matModel.includes('Johnson-Holmquist')) return 'JH-2';
            if (matModel.includes('Geological Cap')) return 'Geo Cap';
            if (matModel.includes('Hoek-Brown')) return 'Hoek-Brown';
            if (matModel.includes('Crushable Foam') || matModel.includes('Deshpande-Fleck')) return 'Crush Foam';
            if (matModel.includes('Drucker-Prager')) return 'Drucker-Prager';
            if (matModel.includes('Mohr-Coulomb')) return 'Mohr-Coulomb';
            if (matModel.includes('Davis Reactive')) return 'Davis Burn';
            if (matModel.includes('Tait')) return 'Tait Water';
            if (matModel.includes('Ideal Gas')) return 'Ideal Gas';
            if (matModel.includes('Linear Elastic')) return 'Linear Elastic';
            if (matModel.length > 14) return matModel.slice(0, 13) + '…';
            return matModel;
        }
        return 'Material';
    }

    private getNodeTypeTooltip(node: Node): string {
        const ownerModel = this.stateManager.getWorkspaceModels().find(m => m.nodes.some(n => n.id === node.id));
        const resolvedScheme = resolveNodeEffectiveTransferScheme(node, ownerModel as unknown as SimulationState | undefined);
        const schemeSuffix = resolvedScheme ? ` · Transfer: ${describeResolvedTransferScheme(resolvedScheme)}` : '';
        if (node.type === 'Material' || (node.type as string).startsWith('MPM') || (node.type as string).startsWith('SPH') || (node.type as string).startsWith('FEM')) {
            const preset = node.parameters.preset;
            const model = node.parameters.material_model;
            const diff = getMaterialPresetDiff(node.parameters);
            if (diff.basePreset && diff.isModified) {
                const keys = diff.modifiedParams.map(m => m.key).join(', ');
                return `${diff.basePreset} (Modified — ${diff.modifiedParams.length} param${diff.modifiedParams.length === 1 ? '' : 's'}${keys ? ': ' + keys : ''})${schemeSuffix}`;
            }
            if (preset && preset !== 'Custom') return `${preset} (${model || 'EOS'})${schemeSuffix}`;
            if (model) return `${model} (Custom)${schemeSuffix}`;
        }
        return `${this.getNodeTypeSummary(node)}${schemeSuffix}`;
    }

    private getCleanEntityName(name: string): string {
        if (!name) return '';
        let clean = name.replace(/^(Material_|Material\s+|Mesh_|Mesh\s+)/i, '').trim();
        clean = clean.replace(/Sparse\s+Domain\s+Mesh\s+3D/i, 'Sparse 3D');
        clean = clean.replace(/Sparse\s+Domain\s+Mesh\s+2D/i, 'Sparse 2D');
        clean = clean.replace(/SparseDomainMesh3D/i, 'Sparse 3D');
        clean = clean.replace(/SparseDomainMesh2D/i, 'Sparse 2D');
        clean = clean.replace(/Domain\s+Mesh\s+3D/i, 'Mesh 3D');
        clean = clean.replace(/Domain\s+Mesh\s+2D/i, 'Mesh 2D');
        clean = clean.replace(/Domain\s+Mesh\s+1D/i, 'Mesh 1D');
        clean = clean.replace(/DomainMesh3D/i, 'Mesh 3D');
        clean = clean.replace(/DomainMesh2D/i, 'Mesh 2D');
        clean = clean.replace(/DomainMesh/i, 'Mesh 1D');
        clean = clean.replace(/CFD\s+Solver\s+3D/i, 'CFD 3D');
        clean = clean.replace(/CFD\s+Solver\s+2D/i, 'CFD 2D');
        clean = clean.replace(/CFDSolver3D/i, 'CFD 3D');
        clean = clean.replace(/CFDSolver2D/i, 'CFD 2D');
        clean = clean.replace(/CFDSolver/i, 'CFD 1D');
        clean = clean.replace(/Marine\s+Harbour\s+Domain/i, 'Harbour 3D');
        clean = clean.replace(/MarineHarbourDomain/i, 'Harbour 3D');
        clean = clean.replace(/Gamma-SPH\s+(Solver|Domain)\s+3D/i, 'γ-SPH 3D');
        clean = clean.replace(/γ-SPH\s+(Solver|Domain)\s+3D/i, 'γ-SPH 3D');
        clean = clean.replace(/SPH\s+(Solver|Domain)\s+3D/i, 'γ-SPH 3D');
        clean = clean.replace(/SPHDomain3D/i, 'γ-SPH 3D');
        clean = clean.replace(/MPM\s+(Solver|Domain)\s+3D/i, 'MPM 3D');
        clean = clean.replace(/MPMDomain3D/i, 'MPM 3D');
        clean = clean.replace(/MPM\s+Domain\s+2D/i, 'MPM 2D');
        clean = clean.replace(/MPMDomain2D/i, 'MPM 2D');
        clean = clean.replace(/FEM\s+Domain\s+3D/i, 'FEM 3D');
        clean = clean.replace(/FEMDomain3D/i, 'FEM 3D');
        clean = clean.replace(/Air\s*\(Atmospheric\s+SEA\)/i, 'Air');
        clean = clean.replace(/Water\s*\(Tait\s+EOS\)/i, 'Water');
        clean = clean.replace(/Seawater\s*\(Tait\s+EOS\)/i, 'Seawater');
        clean = clean.replace(/TNT\s*\(High\s+Explosive\s+JWL\)/i, 'TNT');
        return clean;
    }

    private createNodeConnectionChip(node: Node, model: Model): HTMLElement | null {
        const state = this.stateManager.getCurrentState();
        if (!state) return null;

        // 1. Detonator nodes
        if (node.type === 'TriggerLocation3D' || node.type === 'TriggerLocation' || node.type === 'DetonatorLocation3D' || node.type === 'DetonatorLocation') {
            const conn = state.connections.find(c => c.fromNode === node.id && (c.toPort === 'trigger' || c.toPort === 'detonator' || c.toPort === 'detonators'));
            const targetId = conn ? conn.toNode : (node.parameters?.target_domain || '');
            const target = model.nodes.find(n => n.id === targetId);
            const chip = document.createElement('span');
            chip.className = 'pipeline-conn-chip chip-charge';
            if (target) {
                chip.classList.add('connected');
                chip.textContent = `🎯 ${this.getCleanEntityName(target.parameters?.name || target.type)}`;
                chip.title = `Detonator is wired to ${target.parameters?.name || target.id}. Click to reassign or disconnect.`;
            } else {
                chip.classList.add('unconnected');
                chip.textContent = '⚠️ Assign Solver';
                chip.title = `Detonator is not connected to any solver domain! Click to assign.`;
            }
            chip.addEventListener('click', (e) => {
                e.stopPropagation();
                const is3D = node.type === 'TriggerLocation3D' || node.type === 'DetonatorLocation3D';
                const candidates = model.nodes
                    .filter(n => is3D ? ['CFDSolver3D', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'MarineHarbourDomain'].includes(n.type) : ['CFDSolver2D', 'MPMDomain2D'].includes(n.type))
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                this.showQuickAssignPopup({
                    anchorEl: chip,
                    title: 'Target Solver Domain',
                    currentId: targetId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => this.assignDetonatorTarget(node, selectedId, model)
                });
            });
            return chip;
        }

        // 2. Domain meshes (Dense & Sparse 8³ / 8² Block-Tile Grids)
        if (isDomainMesh3DNode(node.type) || isDomainMesh2DNode(node.type) || node.type === 'DomainMesh') {
            const is3D = isDomainMesh3DNode(node.type);
            const is2D = isDomainMesh2DNode(node.type);
            const isSparse = node.type === 'SparseDomainMesh3D' || node.type === 'SparseDomainMesh2D';

            const group = document.createElement('span');
            group.className = 'pipeline-conn-chip-group';

            if ((is3D || is2D) && (isSparse || this.stateManager.isMeshSparseSupported(node.id, model.id))) {
                const modeChip = document.createElement('span');
                modeChip.className = 'pipeline-conn-chip connected';
                modeChip.style.borderColor = isSparse ? '#a855f7' : '#38bdf8';
                modeChip.style.background = isSparse ? 'rgba(168, 85, 247, 0.2)' : 'rgba(56, 189, 248, 0.14)';
                modeChip.style.color = isSparse ? '#e9d5ff' : '#7dd3fc';
                modeChip.textContent = isSparse ? (is3D ? '⚡ Sparse 8³' : '⚡ Sparse 8²') : '▦ Dense';
                modeChip.title = isSparse
                    ? `Sparse Block-Tile Grid (${is3D ? '8×8×8' : '8×8'} tiles) — Only active particle tiles allocate RAM/VRAM. Click to switch in-place to Dense Grid.`
                    : `Dense Uniform Grid — Full domain allocated in RAM/VRAM. Click to switch in-place to Sparse ${is3D ? '8×8×8' : '8×8'} Block-Tile Grid (90–98% MPM memory reduction).`;
                modeChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this.stateManager.toggleMeshSparsity(node.id, model.id);
                    this.render();
                });
                group.appendChild(modeChip);
            }

            const conn = state.connections.find(c => (c.fromNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in')) || (c.toNode === node.id && c.fromPort === 'mesh'));
            const solverId = conn ? (conn.fromNode === node.id ? conn.toNode : conn.fromNode) : (node.parameters?.target_domain || '');
            const solver = model.nodes.find(n => n.id === solverId);
            const chip = document.createElement('span');
            chip.className = 'pipeline-conn-chip chip-mesh';
            if (solver) {
                chip.classList.add('connected');
                chip.textContent = `🔗 ${this.getCleanEntityName(solver.parameters?.name || solver.type)}`;
                chip.title = `Background mesh wired to ${solver.parameters?.name || solver.id}. Click to reassign or disconnect.`;
            } else {
                chip.classList.add('unconnected');
                chip.textContent = '⚠️ Assign Solver';
                chip.title = 'Mesh is not connected to any solver domain! Click to assign.';
            }
            chip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => is3D ? ['CFDSolver3D', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'MarineHarbourDomain'].includes(n.type) : (is2D ? ['CFDSolver2D', 'MPMDomain2D'].includes(n.type) : ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D'].includes(n.type)))
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                this.showQuickAssignPopup({
                    anchorEl: chip,
                    title: 'Target Solver Domain',
                    currentId: solverId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => this.assignSolverToMesh(node, selectedId, model)
                });
            });
            group.appendChild(chip);
            return group;
        }

        // 3. Structural / Particle Objects (MPM / γ-SPH / FEM)
        if (isParticleObject3DNode(node.type) || node.type === 'FEMObject3D' || node.type === 'MPMObject2D' || node.type === 'LSDynaImporter3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D') {
            const group = document.createElement('span');
            group.className = 'pipeline-conn-chip-group';

            const domainConn = state.connections.find(c => c.fromNode === node.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'mpm_objects' || c.toPort === 'fem_objects' || c.toPort === 'in'));
            let currentDomId = domainConn ? domainConn.toNode : (node.parameters?.target_domain || '');
            let domain = model.nodes.find(n => n.id === currentDomId);
            if (domain && domain.type === 'MPMContactCoupler3D') {
                const couplerDomConn = state.connections.find(c => c.fromNode === domain!.id && (c.toPort === 'couplers' || c.toPort === 'objects' || c.toPort === 'in'));
                const resolvedDomId = couplerDomConn ? couplerDomConn.toNode : (domain.parameters?.target_domain || '');
                const resolvedDom = model.nodes.find(n => n.id === resolvedDomId);
                if (resolvedDom) {
                    currentDomId = resolvedDom.id;
                    domain = resolvedDom;
                }
            }

            const domChip = document.createElement('span');
            domChip.className = 'pipeline-conn-chip';
            if (domain) {
                domChip.classList.add('connected');
                domChip.textContent = `🔗 ${this.getCleanEntityName(domain.parameters?.name || domain.type)}`;
                domChip.title = `Object wired to ${domain.parameters?.name || domain.id}. Click to reassign or disconnect.`;
            } else {
                domChip.classList.add('unconnected');
                domChip.textContent = '⚠️ Assign Domain';
                domChip.title = 'Object is not connected to a domain! Click to assign.';
            }
            domChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const is3D = isParticleObject3DNode(node.type) || node.type === 'FEMObject3D' || node.type === 'LSDynaImporter3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D';
                const candidates = model.nodes
                    .filter(n => is3D ? (isParticleObject3DNode(node.type) ? (isParticleDomain3DNode(n.type) || n.type === 'MarineHarbourDomain') : (n.type === 'FEMDomain3D' || n.type === 'MarineHarbourDomain')) : n.type === 'MPMDomain2D')
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                this.showQuickAssignPopup({
                    anchorEl: domChip,
                    title: 'Target Solver Domain',
                    currentId: currentDomId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => this.assignObjectDomain(node, selectedId, model)
                });
            });
            group.appendChild(domChip);

            if (node.type !== 'LSDynaImporter3D') {
                const matConn = state.connections.find(c => (c.toNode === node.id || c.fromNode === node.id) && (c.toPort === 'material' || c.fromPort === 'material'));
                const currentMatId = matConn ? (matConn.toNode === node.id ? matConn.fromNode : matConn.toNode) : (node.parameters?.material || '');
                const mat = model.nodes.find(n => n.id === currentMatId);

                const matChip = document.createElement('span');
                matChip.className = 'pipeline-conn-chip';
                if (mat) {
                    matChip.classList.add('connected');
                    const preset = mat.parameters?.preset || mat.parameters?.material_model || 'Mat';
                    matChip.textContent = `🧪 ${this.getCleanEntityName(mat.parameters?.name || preset)}`;
                    matChip.title = `Material [${mat.parameters?.name || mat.id}] assigned. Click to reassign or disconnect.`;
                } else {
                    matChip.classList.add('unconnected');
                    matChip.textContent = '⚠️ Assign Material';
                    matChip.title = 'Object has no constitutive material wired! Click to assign material.';
                }
                matChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates = model.nodes
                        .filter(n => n.type === 'Material' || (n.type as string).startsWith('MPMMaterial'))
                        .map(n => {
                            const preset = n.parameters?.preset || n.parameters?.material_model || 'Material';
                            return { id: n.id, label: n.parameters?.name || n.type, sublabel: preset };
                        });
                    this.showQuickAssignPopup({
                        anchorEl: matChip,
                        title: 'Constitutive Material',
                        currentId: currentMatId,
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => this.assignObjectMaterial(node, selectedId, model)
                    });
                });
                group.appendChild(matChip);
            }

            // ALE Mode Override chip for SPHObject3D (or MPMObject3D wired to SPHDomain3D)
            if (node.type === 'SPHObject3D' || domain?.type === 'SPHDomain3D') {
                const curAleOverride = String(node.parameters?.ale_mode_override || 'Inherit');
                const aleChip = document.createElement('span');
                aleChip.className = 'pipeline-conn-chip connected';
                const isCustomAle = curAleOverride !== 'Inherit';
                if (isCustomAle) {
                    aleChip.style.borderColor = '#38bdf8';
                    aleChip.style.background = 'rgba(56, 189, 248, 0.18)';
                    aleChip.style.color = '#7dd3fc';
                }
                const shortAle = curAleOverride.includes('Total Lagrangian') ? 'TL-SPH' : curAleOverride;
                aleChip.textContent = isCustomAle ? `💧 ${shortAle}` : '💧 ALE: Inherit';
                aleChip.title = `Per-Body γ-SPH Formulation / ALE Mode Override: ${curAleOverride}${domain?.type === 'SPHDomain3D' ? ` (Domain default: ${domain.parameters?.ale_mode || 'ALE Shift'})` : ''}. Click to switch.`;
                aleChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const sublabels: Record<string, string> = {
                        'Inherit': `Inherit domain formulation (${domain?.parameters?.ale_mode || 'ALE Shift'})`,
                        'ALE Shift': 'Fickian particle shifting + arbitrary Lagrangian-Eulerian Riemann fluxes',
                        'Lagrangian': 'Pure Lagrangian motion (w = v) without particle shifting',
                        'Eulerian': 'Fixed-point Eulerian SPH evaluation (w = 0)',
                        'Total Lagrangian (TL-SPH)': 'Reference-configuration kernel gradients (eliminates tensile instability in solids)'
                    };
                    const candidates = SPH_DISCRETE_OPTIONS.ale_mode_override.map(opt => ({
                        id: opt,
                        label: opt === curAleOverride ? `✓ ${opt}` : opt,
                        sublabel: sublabels[opt] || opt
                    }));
                    this.showQuickAssignPopup({
                        anchorEl: aleChip,
                        title: 'Per-Body γ-SPH Formulation Override',
                        currentId: curAleOverride,
                        candidateNodes: candidates,
                        hideNoneOption: true,
                        model,
                        onSelect: (selectedMode) => {
                            if (!selectedMode) return;
                            this.stateManager.updateNodeParameters(node.id, { ale_mode_override: selectedMode });
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.render();
                        }
                    });
                });
                group.appendChild(aleChip);
            }

            if (isParticleObject3DNode(node.type)) {
                const couplerConn = state.connections.find(c => c.fromNode === node.id && model.nodes.some(n => n.id === c.toNode && n.type === 'MPMContactCoupler3D'));
                const couplerNode = couplerConn ? model.nodes.find(n => n.id === couplerConn.toNode) : undefined;
                const vgParam = String(node.parameters?.velocity_group || 'Independent (Auto)');
                const isBonded = Boolean(couplerNode && !String(couplerNode.parameters?.coupler_mode || '').includes('Independent')) || (vgParam !== 'Independent (Auto)' && vgParam !== 'Independent');

                const vgChip = document.createElement('span');
                vgChip.className = 'pipeline-conn-chip connected';
                if (couplerNode) {
                    vgChip.style.borderColor = '#c084fc';
                    vgChip.style.background = 'rgba(192, 132, 252, 0.18)';
                    vgChip.style.color = '#e9d5ff';
                    vgChip.textContent = `🔗 ${this.getCleanEntityName(couplerNode.parameters?.name || couplerNode.parameters?.coupler_group_tag || 'Coupler')}`;
                    vgChip.title = `Wired to Bardenhagen Coupler [${couplerNode.parameters?.name || couplerNode.id}]. Click to change velocity group or uncouple.`;
                } else if (isBonded) {
                    vgChip.style.borderColor = '#c084fc';
                    vgChip.style.background = 'rgba(192, 132, 252, 0.18)';
                    vgChip.style.color = '#e9d5ff';
                    vgChip.textContent = `🔗 ${vgParam.replace('Bonded ', '')}`;
                    vgChip.title = `Assigned to single-velocity ${vgParam}. All parts with this group share a bonded velocity field while colliding with other objects. Click to change.`;
                } else {
                    vgChip.textContent = `⚡ Indep. Vel`;
                    vgChip.title = `Independent velocity / contact group (${vgParam}). Click to bond with other parts via a Velocity Group or Coupler.`;
                }

                vgChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const existingCouplers = model.nodes.filter(n => n.type === 'MPMContactCoupler3D');
                    const candidates: Array<{ id: string; label: string; sublabel?: string }> = [
                        { id: 'vg:Independent (Auto)', label: '⚡ Independent (Auto)', sublabel: 'Separate velocity / contact group per object' },
                        ...existingCouplers.map(c => ({
                            id: `coupler:${c.id}`,
                            label: `🔗 Coupler: ${c.parameters?.name || c.id}`,
                            sublabel: `${c.parameters?.coupler_mode || 'Bonded'} · ${c.parameters?.coupler_group_tag || 'Group A'}`
                        })),
                        { id: 'vg:Bonded Group A', label: '🔗 Bonded Group A', sublabel: 'Share single velocity group with Group A parts' },
                        { id: 'vg:Bonded Group B', label: '🔗 Bonded Group B', sublabel: 'Share single velocity group with Group B parts' },
                        { id: 'vg:Bonded Group C', label: '🔗 Bonded Group C', sublabel: 'Share single velocity group with Group C parts' },
                        { id: 'vg:Bonded Group D', label: '🔗 Bonded Group D', sublabel: 'Share single velocity group with Group D parts' },
                        { id: 'vg:Bonded Group E', label: '🔗 Bonded Group E', sublabel: 'Share single velocity group with Group E parts' },
                        { id: 'vg:Bonded Group F', label: '🔗 Bonded Group F', sublabel: 'Share single velocity group with Group F parts' },
                        { id: '__create_coupler__', label: '➕ Create & Wire New Bardenhagen Coupler', sublabel: 'Adds an MPMContactCoupler3D node to this model' }
                    ];
                    const activeSelection = couplerNode ? `coupler:${couplerNode.id}` : `vg:${vgParam}`;
                    this.showQuickAssignPopup({
                        anchorEl: vgChip,
                        title: 'Velocity Group / Contact Coupler',
                        currentId: activeSelection,
                        candidateNodes: candidates,
                        hideNoneOption: true,
                        model,
                        onSelect: (selectedId) => this.assignMPMObjectVelocityGroup(node, selectedId, model)
                    });
                });
                group.appendChild(vgChip);
            }

            if (node.type === 'FEMObject3D' || isParticleObject3DNode(node.type)) {
                const stlConn = state.connections.find(c => c.toNode === node.id && c.toPort === 'stl');
                const currentStlId = stlConn ? stlConn.fromNode : '';
                const stlNode = model.nodes.find(n => n.id === currentStlId);
                const isStlShape = node.parameters?.shape_type === 'STL' || node.parameters?.mesh_source === 'STL Tetrahedral Mesher';
                const hasModelCadNodes = isParticleObject3DNode(node.type) && model.nodes.some(n => n.type === 'STLGeometry' || n.type === 'PrimitiveGeometry3D');
                if (stlNode || isStlShape || hasModelCadNodes) {
                    const stlChip = document.createElement('span');
                    stlChip.className = 'pipeline-conn-chip';
                    if (stlNode) {
                        stlChip.classList.add('connected');
                        stlChip.textContent = `📐 ${this.getCleanEntityName(stlNode.parameters?.name || stlNode.type)}`;
                        stlChip.title = `STL / Primitive Geometry [${stlNode.parameters?.name || stlNode.id}] wired. Click to reassign or disconnect.`;
                    } else if (node.parameters?.stl_file || node.parameters?.file_path) {
                        stlChip.classList.add('connected');
                        const fName = String(node.parameters.stl_file || node.parameters.file_path).split('/').pop() || 'STL';
                        stlChip.textContent = `📐 ${fName}`;
                        stlChip.title = `STL file [${fName}] assigned. Click to wire an STLGeometry node.`;
                    } else if (isStlShape) {
                        stlChip.classList.add('unconnected');
                        stlChip.textContent = '📐 +STL';
                        stlChip.title = 'STL shape selected but no STLGeometry wired! Click to assign.';
                    } else {
                        stlChip.style.opacity = '0.82';
                        stlChip.textContent = '📐 +CAD';
                        stlChip.title = 'Click to wire an STLGeometry or PrimitiveGeometry3D node to this particle body.';
                    }
                    stlChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = model.nodes
                            .filter(n => n.type === 'STLGeometry' || n.type === 'PrimitiveGeometry3D')
                            .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.parameters?.file_path ? String(n.parameters.file_path).split('/').pop() : n.type }));
                        this.showQuickAssignPopup({
                            anchorEl: stlChip,
                            title: 'Source CAD / STL Geometry',
                            currentId: currentStlId,
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => this.assignSTLToObject(node, selectedId, model)
                        });
                    });
                    group.appendChild(stlChip);
                }
            }

            if (node.type === 'FEMObject3D') {
                const domainMeshes = model.nodes.filter(n => isDomainMesh3DNode(n.type));
                const vgConn = state.connections.find(c =>
                    (c.toNode === node.id && (c.toPort === 'voxel_grid' || c.toPort === 'grid')) ||
                    (c.fromNode === node.id && (c.fromPort === 'voxel_grid' || c.fromPort === 'grid'))
                );
                const currentVgId = vgConn ? (vgConn.toNode === node.id ? vgConn.fromNode : vgConn.toNode) : (node.parameters?.voxel_grid || '');
                const vgNode = model.nodes.find(n => n.id === currentVgId && isDomainMesh3DNode(n.type));
                if (vgNode || domainMeshes.length > 0) {
                    const vgChip = document.createElement('span');
                    vgChip.className = 'pipeline-conn-chip chip-mesh';
                    if (vgNode) {
                        vgChip.classList.add('connected');
                        const cs = vgNode.parameters?.cell_size ?? vgNode.parameters?.dx;
                        vgChip.textContent = `🧊 ${this.getCleanEntityName(vgNode.parameters?.name || vgNode.type)}${cs !== undefined ? ` (${cs}m)` : ''}`;
                        vgChip.title = `Shared Voxel Grid [${vgNode.parameters?.name || vgNode.id}] linked. Click to reassign or inherit domain default.`;
                    } else {
                        vgChip.classList.add('unconnected');
                        vgChip.textContent = '🧊 +Voxel Grid';
                        vgChip.title = 'Click to link a shared world-space DomainMesh3D voxel lattice to this FEM object.';
                    }
                    vgChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = domainMeshes.map(m => ({
                            id: m.id,
                            label: m.parameters?.name || m.type,
                            sublabel: `h=${m.parameters?.cell_size ?? '?'}m · ${m.type}`
                        }));
                        this.showQuickAssignPopup({
                            anchorEl: vgChip,
                            title: 'Shared World-Space Voxel Grid',
                            currentId: currentVgId,
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => {
                                const cur = this.stateManager.getCurrentState();
                                if (!cur) return;
                                cur.connections = cur.connections.filter(c =>
                                    !((c.toNode === node.id && (c.toPort === 'voxel_grid' || c.toPort === 'grid')) ||
                                      (c.fromNode === node.id && (c.fromPort === 'voxel_grid' || c.fromPort === 'grid')))
                                );
                                if (selectedId) {
                                    cur.connections.push({
                                        fromNode: selectedId,
                                        fromPort: 'out',
                                        toNode: node.id,
                                        toPort: 'voxel_grid'
                                    });
                                }
                                const target = cur.nodes.find(n => n.id === node.id);
                                if (target) {
                                    target.parameters = { ...target.parameters, voxel_grid: selectedId || '' };
                                }
                                this.stateManager.pushState(cur);
                                this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            }
                        });
                    });
                    group.appendChild(vgChip);
                }
            }

            return group;
        }

        // 4. Material nodes
        if (node.type === 'Material' || (node.type as string).startsWith('MPMMaterial')) {
            const group = document.createElement('span');
            group.className = 'pipeline-conn-chip-group';

            const airConns = state.connections.filter(c => (c.fromNode === node.id || c.toNode === node.id) && (c.toPort === 'air' || c.fromPort === 'air' || c.toPort === 'ambient_air' || c.fromPort === 'ambient_air'));
            const waterConns = state.connections.filter(c => (c.fromNode === node.id || c.toNode === node.id) && (c.toPort === 'water' || c.fromPort === 'water' || c.toPort === 'seawater' || c.fromPort === 'seawater'));
            const seabedConns = state.connections.filter(c => (c.fromNode === node.id || c.toNode === node.id) && (c.toPort === 'seabed' || c.fromPort === 'seabed'));
            const matConns = state.connections.filter(c => (c.fromNode === node.id || c.toNode === node.id) && (c.toPort === 'material' || c.fromPort === 'material' || c.toPort === 'mat' || c.fromPort === 'mat' || c.toPort === 'in' || c.fromPort === 'out'));
            const isAir = isAirMaterialNode(node) || isIdealGasAirMaterial(node.parameters?.material_model);
            const isWater = isWaterMaterialNode(node) || isWaterMaterialModel(node.parameters?.material_model);
            const isEnergetic = isExplosiveMaterialNode(node) || isJWLMaterialNode(node);
            const isSeabed = isSeabedMaterialNode(node) || isGeomaterialModel(node.parameters?.material_model);

            // Ambient Air Chip
            if (isAir || airConns.length > 0) {
                const currentSolverId = airConns.length > 0 ? (airConns[0].toNode === node.id ? airConns[0].fromNode : airConns[0].toNode) : (node.parameters?.ambient_air_target || '');
                const solverNode = model.nodes.find(n => n.id === currentSolverId);
                const airChip = document.createElement('span');
                airChip.className = 'pipeline-conn-chip chip-air';
                if (solverNode) {
                    airChip.classList.add('connected');
                    airChip.textContent = `💨 Air: ${this.getCleanEntityName(solverNode.parameters?.name || solverNode.type)}`;
                    airChip.title = `Material assigned as ambient air to ${solverNode.parameters?.name || solverNode.id}. Click to reassign or disconnect.`;
                } else {
                    airChip.classList.add('unconnected');
                    airChip.textContent = '💨 Assign Air to CFD';
                    airChip.title = 'Ambient Air Material is not assigned to any CFD domain! Click to assign.';
                }
                airChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates = model.nodes
                        .filter(n => ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(n.type))
                        .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                    this.showQuickAssignPopup({
                        anchorEl: airChip,
                        title: 'Ambient Air CFD Domain',
                        currentId: currentSolverId,
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => this.assignAirTargetDomain(node, selectedId, model)
                    });
                });
                group.appendChild(airChip);
            }

            // Seawater Chip for Tait Water Material
            if (isWater || waterConns.length > 0) {
                const currentSolverId = waterConns.length > 0 ? (waterConns[0].toNode === node.id ? waterConns[0].fromNode : waterConns[0].toNode) : (node.parameters?.water_target || '');
                const solverNode = model.nodes.find(n => n.id === currentSolverId);
                const waterChip = document.createElement('span');
                waterChip.className = 'pipeline-conn-chip';
                waterChip.style.borderColor = '#0ea5e9';
                if (solverNode) {
                    waterChip.classList.add('connected');
                    waterChip.style.background = 'rgba(14, 165, 233, 0.2)';
                    waterChip.style.color = '#38bdf8';
                    waterChip.textContent = `💧 Seawater: ${this.getCleanEntityName(solverNode.parameters?.name || solverNode.type)}`;
                    waterChip.title = `Material assigned as seawater to ${solverNode.parameters?.name || solverNode.id}. Click to reassign or disconnect.`;
                } else {
                    waterChip.classList.add('unconnected');
                    waterChip.textContent = '💧 Assign Seawater to Harbour';
                    waterChip.title = 'Seawater Material is not assigned to any Marine Harbour domain! Click to assign.';
                }
                waterChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates = model.nodes
                        .filter(n => ['MarineHarbourDomain', 'CFDSolver3D'].includes(n.type))
                        .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                    this.showQuickAssignPopup({
                        anchorEl: waterChip,
                        title: 'Target Harbour / UNDEX Domain',
                        currentId: currentSolverId,
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => this.assignWaterTargetDomain(node, selectedId, model)
                    });
                });
                group.appendChild(waterChip);
            }

            // Seabed Foundation Chip for Geotechnical / Seabed Material
            if (isSeabed || seabedConns.length > 0) {
                const currentSolverId = seabedConns.length > 0 ? (seabedConns[0].toNode === node.id ? seabedConns[0].fromNode : seabedConns[0].toNode) : (node.parameters?.seabed_target || '');
                const solverNode = model.nodes.find(n => n.id === currentSolverId);
                const seabedChip = document.createElement('span');
                seabedChip.className = 'pipeline-conn-chip';
                seabedChip.style.borderColor = '#f59e0b';
                if (solverNode) {
                    seabedChip.classList.add('connected');
                    seabedChip.style.background = 'rgba(245, 158, 11, 0.2)';
                    seabedChip.style.color = '#f59e0b';
                    seabedChip.textContent = `🪨 Seabed: ${this.getCleanEntityName(solverNode.parameters?.name || solverNode.type)}`;
                    seabedChip.title = `Material assigned as seabed foundation to ${solverNode.parameters?.name || solverNode.id}. Click to reassign or disconnect.`;
                } else {
                    seabedChip.classList.add('unconnected');
                    seabedChip.textContent = '🪨 Assign Seabed to Harbour';
                    seabedChip.title = 'Seabed Material is not assigned to any Marine Harbour domain! Click to assign.';
                }
                seabedChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates = model.nodes
                        .filter(n => n.type === 'MarineHarbourDomain')
                        .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                    this.showQuickAssignPopup({
                        anchorEl: seabedChip,
                        title: 'Target Harbour Domain (seabed foundation)',
                        currentId: currentSolverId,
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => this.assignSeabedTargetDomain(node, selectedId, model)
                    });
                });
                group.appendChild(seabedChip);
            }

            // High-Explosive Target Charge Chip
            if (isEnergetic) {
                const chargeNodes = model.nodes.filter(n => ['Charge1D', 'Charge2D', 'Charge3D'].includes(n.type));
                const chgConn = matConns.find(c => chargeNodes.some(ch => ch.id === c.toNode || ch.id === c.fromNode));
                const currentChgId = chgConn ? (chgConn.toNode === node.id ? chgConn.fromNode : chgConn.toNode) : '';
                const chgNode = model.nodes.find(n => n.id === currentChgId);
                const chgChip = document.createElement('span');
                chgChip.className = 'pipeline-conn-chip chip-charge';
                if (chgNode) {
                    chgChip.classList.add('connected');
                    chgChip.textContent = `💥 Charge: ${this.getCleanEntityName(chgNode.parameters?.name || chgNode.type)}`;
                    chgChip.title = `Material assigned to charge [${chgNode.parameters?.name || chgNode.id}]. Click to reassign or disconnect.`;
                } else {
                    chgChip.classList.add('unconnected');
                    chgChip.textContent = '➕ Assign Charge';
                    chgChip.title = 'Energetic material not assigned to any Charge node! Click to assign.';
                }
                chgChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates = chargeNodes.map(n => ({
                        id: n.id,
                        label: n.parameters?.name || n.type,
                        sublabel: `${n.parameters?.charge_mass ?? '0.85'} kg`
                    }));
                    this.showQuickAssignPopup({
                        anchorEl: chgChip,
                        title: 'Target Explosive Charge',
                        currentId: currentChgId,
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => {
                            if (selectedId) {
                                const targetCharge = model.nodes.find(n => n.id === selectedId);
                                if (targetCharge) this.assignChargeMaterial(targetCharge, node.id, model);
                            } else if (currentChgId) {
                                const prevCharge = model.nodes.find(n => n.id === currentChgId);
                                if (prevCharge) this.assignChargeMaterial(prevCharge, '', model);
                            }
                        }
                    });
                });
                group.appendChild(chgChip);
            }

            // Structural body connections (FEM/MPM/γ-SPH/Rigid)
            const targetBodyTypes = ['FEMObject3D', 'MPMObject3D', 'SPHObject3D', 'MPMObject2D', 'LSDynaImporter3D', 'FEMBeam3D', 'FEMRebar3D', 'RigidBody3D'];
            const assignedBodies = model.nodes.filter(n => {
                if (!targetBodyTypes.includes(n.type)) return false;
                const matConn = state.connections.find(c => 
                    (c.toNode === n.id || c.fromNode === n.id) && 
                    (c.toPort === 'material' || c.fromPort === 'material' || c.toPort === 'mat' || c.fromPort === 'mat')
                );
                if (matConn) {
                    const connMatId = matConn.toNode === n.id ? matConn.fromNode : matConn.toNode;
                    return connMatId === node.id;
                }
                return n.parameters?.material === node.id;
            });

            const candidateBodies = model.nodes
                .filter(n => targetBodyTypes.includes(n.type))
                .map(n => ({
                    id: n.id,
                    label: n.parameters?.name || n.type,
                    sublabel: n.type
                }));

            if (assignedBodies.length > 0) {
                const objChip = document.createElement('span');
                objChip.className = 'pipeline-conn-chip connected';
                objChip.textContent = assignedBodies.length === 1 
                    ? `🔗 ${this.getCleanEntityName(assignedBodies[0].parameters?.name || assignedBodies[0].type)}`
                    : `🔗 ${assignedBodies.length} bodies`;
                objChip.title = `Material assigned to ${assignedBodies.map(b => b.parameters?.name || b.type).join(', ')}. Click to reassign or disconnect.`;
                objChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this.showQuickAssignPopup({
                        anchorEl: objChip,
                        title: 'Assign Material to Body / Domain',
                        currentId: assignedBodies.length === 1 ? assignedBodies[0].id : '',
                        candidateNodes: candidateBodies,
                        model,
                        onSelect: (selectedId) => {
                            if (selectedId) {
                                const targetBody = model.nodes.find(n => n.id === selectedId);
                                if (targetBody) this.assignObjectMaterial(targetBody, node.id, model);
                            } else {
                                assignedBodies.forEach(b => this.assignObjectMaterial(b, '', model));
                            }
                        }
                    });
                });
                group.appendChild(objChip);
            } else if (!isAir && !isEnergetic && !isWater && !isSeabed && airConns.length === 0 && waterConns.length === 0 && seabedConns.length === 0) {
                const unassignedChip = document.createElement('span');
                unassignedChip.className = 'pipeline-conn-chip unconnected';
                unassignedChip.textContent = '⚠️ Unassigned';
                unassignedChip.title = 'Material is not assigned to any object or domain! Click to assign.';
                unassignedChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this.showQuickAssignPopup({
                        anchorEl: unassignedChip,
                        title: 'Assign Material to Body / Domain',
                        currentId: '',
                        candidateNodes: candidateBodies,
                        model,
                        onSelect: (selectedId) => {
                            if (selectedId) {
                                const targetBody = model.nodes.find(n => n.id === selectedId);
                                if (targetBody) this.assignObjectMaterial(targetBody, node.id, model);
                            }
                        }
                    });
                });
                group.appendChild(unassignedChip);
            }

            return group.children.length > 0 ? group : null;
        }

        // 5. Solvers (CFD / MPM / γ-SPH / FEM)
        if (['CFDSolver', 'CFDSolver3D', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'CFDSolver2D', 'MPMDomain2D'].includes(node.type)) {
            const isCFD = ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D'].includes(node.type);
            const is3D = node.type === 'CFDSolver3D' || node.type === 'MPMDomain3D' || node.type === 'SPHDomain3D' || node.type === 'FEMDomain3D';
            const is2D = node.type === 'CFDSolver2D' || node.type === 'MPMDomain2D';

            const group = document.createElement('span');
            group.className = 'pipeline-conn-chip-group';

            // Check if remap is active or connected for CFD
            const remapConn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'remap' || c.toPort === 'in')) || (c.fromNode === node.id && c.fromPort === 'remap'));
            const remapNodes = model.nodes.filter(n => is3D ? (n.type === 'Remap1DTo3DNode' || n.type === 'Remap2DTo3DNode' || n.type === 'Remap3DTo3DNode') : (n.type === 'RemapNode' || n.type === 'Remap1DTo2DNode'));
            let currentRemapId = remapConn ? (remapConn.toNode === node.id ? remapConn.fromNode : remapConn.toNode) : (node.parameters?.remap || '');
            if (!currentRemapId && remapNodes.length === 1) {
                currentRemapId = remapNodes[0].id;
            }
            const remapNode = model.nodes.find(n => n.id === currentRemapId);
            const isRemapActive = isCFD && (is2D || is3D) && (!!remapNode || node.parameters?.init_mode === 'From1D' || node.parameters?.init_mode === 'From2D' || node.parameters?.init_mode === 'From3D');
            const inheritedRemap = isRemapActive ? resolveRemapInheritance(model, model.id, this.stateManager.getAllModels()) : null;

            // 1. Mesh Chip (optional for FEMDomain3D unless convert_failed_elements_to_mpm is enabled)
            const meshConn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in')) || (c.fromNode === node.id && c.fromPort === 'mesh'));
            let currentMeshId = meshConn ? (meshConn.toNode === node.id ? meshConn.fromNode : meshConn.toNode) : (node.parameters?.mesh || '');
            const meshNode = model.nodes.find(n => n.id === currentMeshId && (isDomainMesh3DNode(n.type) || isDomainMesh2DNode(n.type) || n.type === 'DomainMesh'));
            const needsBgMesh = node.type !== 'FEMDomain3D' || parseParamBool(node.parameters?.convert_failed_elements_to_mpm, false) || String(node.parameters?.contact_search_method || '').includes('Pinball') || model.nodes.some(n => isDomainMesh3DNode(n.type));
            if (meshNode || needsBgMesh) {
                const meshChip = document.createElement('span');
                meshChip.className = 'pipeline-conn-chip chip-mesh';
                if (meshNode) {
                    meshChip.classList.add('connected');
                    const cs = meshNode.parameters?.cell_size ?? meshNode.parameters?.dx;
                    const csStr = cs !== undefined ? ` (${cs}m)` : '';
                    const isSparseMesh = meshNode.type === 'SparseDomainMesh3D' || meshNode.type === 'SparseDomainMesh2D';
                    meshChip.textContent = `${isSparseMesh ? '⚡' : '📐'} ${this.getCleanEntityName(meshNode.parameters?.name || meshNode.type)}${csStr}`;
                    meshChip.title = isCFD
                        ? `Background Mesh [${meshNode.parameters?.name || meshNode.id}] (${meshNode.type}) is wired. Click to reassign, create dense grid, or disconnect.`
                        : `Background Mesh [${meshNode.parameters?.name || meshNode.id}] (${meshNode.type}) is wired. Click to reassign, create sparse/dense grid, or disconnect.`;
                } else {
                    meshChip.classList.add('unconnected');
                    meshChip.textContent = '📐 +Mesh';
                    meshChip.title = isCFD
                        ? 'No background mesh connected! Click to assign or create a dense mesh.'
                        : 'No background mesh connected! Click to assign or create a dense/sparse mesh.';
                }
                meshChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates: { id: string; label: string; sublabel?: string }[] = model.nodes
                        .filter(n => {
                            if (isCFD) {
                                return is3D ? n.type === 'DomainMesh3D' : (is2D ? n.type === 'DomainMesh2D' : n.type === 'DomainMesh');
                            }
                            return is3D ? isDomainMesh3DNode(n.type) : (is2D ? isDomainMesh2DNode(n.type) : (n.type === 'DomainMesh' || isDomainMesh2DNode(n.type) || isDomainMesh3DNode(n.type)));
                        })
                        .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                    if (is3D) {
                        if (!isCFD) {
                            candidates.push({
                                id: '__create_sparse_3d__',
                                label: '⚡ Create New Sparse Grid (SparseDomainMesh3D)',
                                sublabel: '8×8×8 block-tile MPM sparse grid (90–98% RAM/VRAM reduction)'
                            });
                        }
                        candidates.push({
                            id: '__create_dense_3d__',
                            label: '➕ Create New Dense Grid (DomainMesh3D)',
                            sublabel: 'Uniform 3D Cartesian background grid'
                        });
                    } else if (is2D) {
                        if (!isCFD) {
                            candidates.push({
                                id: '__create_sparse_2d__',
                                label: '⚡ Create New Sparse Grid (SparseDomainMesh2D)',
                                sublabel: '8×8 block-tile MPM sparse grid (90–98% RAM reduction)'
                            });
                        }
                        candidates.push({
                            id: '__create_dense_2d__',
                            label: '➕ Create New Dense Grid (DomainMesh2D)',
                            sublabel: 'Uniform 2D axisymmetric/planar background grid'
                        });
                    }
                    this.showQuickAssignPopup({
                        anchorEl: meshChip,
                        title: 'Background Mesh',
                        currentId: meshNode ? meshNode.id : '',
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => {
                            if (selectedId === '__create_sparse_3d__' || selectedId === '__create_dense_3d__' || selectedId === '__create_sparse_2d__' || selectedId === '__create_dense_2d__') {
                                const newType: NodeType = selectedId === '__create_sparse_3d__'
                                    ? 'SparseDomainMesh3D'
                                    : (selectedId === '__create_dense_3d__'
                                        ? 'DomainMesh3D'
                                        : (selectedId === '__create_sparse_2d__' ? 'SparseDomainMesh2D' : 'DomainMesh2D'));
                                this.addNodeToModel(model, newType);
                                const createdMesh = model.nodes.find(n => n.type === newType);
                                if (createdMesh) {
                                    this.assignMeshToSolver(node, createdMesh.id, model);
                                }
                            } else {
                                this.assignMeshToSolver(node, selectedId, model);
                            }
                        }
                    });
                });
                group.appendChild(meshChip);
            }

            // 1b. Structural Parts Chip for FEMDomain3D / MPMDomain2D / MPMDomain3D / SPHDomain3D
            if (node.type === 'FEMDomain3D' || node.type === 'MPMDomain2D' || isParticleDomain3DNode(node.type)) {
                const isFemDom = node.type === 'FEMDomain3D';
                const isMpm2D = node.type === 'MPMDomain2D';
                const isSphDom = node.type === 'SPHDomain3D';
                const structParts = model.nodes.filter(n =>
                    isFemDom
                        ? ['FEMObject3D', 'LSDynaImporter3D', 'FEMBeam3D', 'FEMRebar3D'].includes(n.type)
                        : (isMpm2D ? n.type === 'MPMObject2D' : isParticleObject3DNode(n.type))
                );
                const connectedParts = structParts.filter(p =>
                    state.connections.some(c =>
                        c.fromNode === p.id && (
                            c.toNode === node.id ||
                            model.nodes.some(cn => cn.id === c.toNode && cn.type === 'MPMContactCoupler3D' && state.connections.some(cc => cc.fromNode === cn.id && cc.toNode === node.id))
                        )
                    )
                );
                const partChip = document.createElement('span');
                partChip.className = 'pipeline-conn-chip';
                if (connectedParts.length > 0) {
                    partChip.classList.add('connected');
                    partChip.textContent = connectedParts.length === 1
                        ? `🏗️ ${this.getCleanEntityName(connectedParts[0].parameters?.name || connectedParts[0].type)}`
                        : `🏗️ ${connectedParts.length} Parts`;
                    partChip.title = `${connectedParts.length} structural part(s) wired to ${node.type}. Click to manage.`;
                } else {
                    partChip.classList.add('unconnected');
                    partChip.textContent = '🏗️ +Part';
                    partChip.title = `No structural part wired to ${node.type}! Click to assign.`;
                }
                partChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates = structParts.map(p => ({
                        id: p.id,
                        label: p.parameters?.name || p.type,
                        sublabel: `${p.parameters?.shape_type || p.type}${p.parameters?.element_topology === 'Tet4_ANP' ? ' · Tet4' : ''}`
                    }));
                    this.showQuickAssignPopup({
                        anchorEl: partChip,
                        title: isFemDom ? 'FEM Structural Part' : (isSphDom ? 'γ-SPH Body / Part' : 'MPM Structural Part'),
                        currentId: connectedParts[0]?.id || '',
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => {
                            if (selectedId) {
                                const targetBody = model.nodes.find(n => n.id === selectedId);
                                if (targetBody) this.assignObjectDomain(targetBody, node.id, model);
                            } else if (connectedParts.length > 0) {
                                this.assignObjectDomain(connectedParts[0], '', model);
                            }
                        }
                    });
                });
                group.appendChild(partChip);
            }

            // 1c. Contact & Impact Welding Chip for MPMDomain3D
            if (node.type === 'MPMDomain3D') {
                const cm = String(node.parameters?.contact_method || 'Single-Velocity');
                const isBard = cm.includes('Bardenhagen') || cm.includes('Multi-Velocity');
                const isDem = cm.includes('DEM') || cm.includes('Discrete Element');
                const weld = parseParamBool(node.parameters?.enable_impact_welding, false);
                const fricHeat = parseParamBool(node.parameters?.enable_frictional_heating, false);
                const cond = parseParamBool(node.parameters?.enable_thermal_conduction, false);
                const crackSplit = parseParamBool(node.parameters?.enable_crack_splitting, false);
                const formStr = String(node.parameters?.mpm_formulation || 'Updated Lagrangian (ULMPM)');
                const isTLMPM = formStr.includes('Total Lagrangian') || formStr.includes('TLMPM');
                const groupingPolicy = String(node.parameters?.bardenhagen_grouping_policy || 'Per-Object Independent');
                const initialTie = parseParamBool(node.parameters?.bardenhagen_initial_tie, true);
                const contactChip = document.createElement('span');
                contactChip.className = 'pipeline-conn-chip connected';
                const flags: string[] = [];
                if (isTLMPM) flags.push('TLMPM');
                if (crackSplit) flags.push('DFGS');
                if (weld) flags.push('Weld');
                if (fricHeat) flags.push('FricHeat');
                if (cond) flags.push('Cond');
                if (isBard && initialTie) flags.push('Tie');
                const flagSuffix = flags.length > 0 ? ` [${flags.join('+')}]` : '';
                const cmShort = isBard ? 'Multi-Vel' : (isDem ? 'DEM' : 'Single-Vel');
                contactChip.textContent = `🔥 ${cmShort}${flagSuffix}`;
                contactChip.title = `MPM 3D Formulation, Contact, Crack Splitting & Fusion Physics: ${cm}${flagSuffix} (Formulation: ${formStr}, Grouping: ${groupingPolicy}). Click to configure TLMPM/ULMPM formulation, contact method, DFGS crack-field splitting, Bardenhagen velocity grouping, impact welding, frictional heating, and thermal conduction.`;
                contactChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates = [
                        { id: 'single_vel', label: 'Single-Velocity (Standard MPM)', sublabel: 'Continuous shared velocity field' },
                        { id: 'bardenhagen_std', label: 'Multi-Velocity (Bardenhagen)', sublabel: 'Separable Coulomb contact without welding' },
                        { id: 'bardenhagen_weld_full', label: 'Multi-Velocity + Full Impact Welding', sublabel: 'Enables Impact Welding + Frictional Heating + Thermal Conduction' },
                        { id: 'toggle_tlmpm', label: `${isTLMPM ? '✓ ' : ''}Toggle Total Lagrangian (TLMPM)`, sublabel: `Currently ${isTLMPM ? 'Total Lagrangian (TLMPM)' : 'Updated Lagrangian (ULMPM)'} (Reference-configuration P2G/G2P eliminates tensile instability; automatic TL→UL handoff on fracture)` },
                        { id: 'toggle_crack_split', label: `${crackSplit ? '✓ ' : ''}Toggle Crack Splitting (DFGS)`, sublabel: `Currently ${crackSplit ? 'Enabled' : 'Disabled'} (Homel & Herbold damage-field velocity splitting for sharp, discrete fragment edges)` },
                        { id: 'policy_per_obj', label: `${groupingPolicy === 'Per-Object Independent' ? '✓ ' : ''}Grouping: Per-Object Independent`, sublabel: 'Each uncoupled MPMObject3D gets its own velocity field' },
                        { id: 'policy_by_mat', label: `${groupingPolicy === 'By Material Node' ? '✓ ' : ''}Grouping: By Material Node`, sublabel: 'Uncoupled parts sharing a Material node share a velocity field' },
                        { id: 'toggle_initial_tie', label: `${initialTie ? '✓ ' : ''}Toggle Initial-Contact Tie`, sublabel: `Currently ${initialTie ? 'Enabled' : 'Disabled'} (tie touching co-moving bodies at t = 0; avoids spurious contact plasticity at conformal interfaces)` },
                        { id: 'add_coupler', label: '➕ Add Bardenhagen Contact Coupler', sublabel: 'Create an MPMContactCoupler3D node to bond selected parts' },
                        { id: 'toggle_weld', label: `${weld ? '✓ ' : ''}Toggle Impact Welding`, sublabel: `Currently ${weld ? 'Enabled' : 'Disabled'} (T* / plastic shear fusion + sintering)` },
                        { id: 'toggle_fric_heat', label: `${fricHeat ? '✓ ' : ''}Toggle Frictional Heating`, sublabel: `Currently ${fricHeat ? 'Enabled' : 'Disabled'} (contact ΔK -> thermal energy)` },
                        { id: 'toggle_cond', label: `${cond ? '✓ ' : ''}Toggle Grid Thermal Conduction`, sublabel: `Currently ${cond ? 'Enabled' : 'Disabled'} (Fourier heat diffusion & quenching)` }
                    ];
                    const currentPresetId = isBard ? (weld && fricHeat && cond ? 'bardenhagen_weld_full' : 'bardenhagen_std') : 'single_vel';
                    this.showQuickAssignPopup({
                        anchorEl: contactChip,
                        title: 'MPM Formulation, Contact & Fracture',
                        currentId: currentPresetId,
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => {
                            if (!selectedId) return;
                            if (selectedId === 'add_coupler') {
                                this.createBardenhagenCouplerForDomain(node, model);
                                return;
                            }
                            const nextParams: Record<string, any> = { ...node.parameters };
                            if (selectedId === 'single_vel') {
                                nextParams.contact_method = 'Single-Velocity';
                            } else if (selectedId === 'bardenhagen_std') {
                                nextParams.contact_method = 'Multi-Velocity (Bardenhagen)';
                                nextParams.enable_impact_welding = false;
                                nextParams.enable_frictional_heating = false;
                                nextParams.enable_thermal_conduction = false;
                            } else if (selectedId === 'bardenhagen_weld_full') {
                                nextParams.contact_method = 'Multi-Velocity (Bardenhagen)';
                                nextParams.enable_impact_welding = true;
                                nextParams.enable_frictional_heating = true;
                                nextParams.enable_thermal_conduction = true;
                            } else if (selectedId === 'toggle_tlmpm') {
                                nextParams.mpm_formulation = isTLMPM ? 'Updated Lagrangian (ULMPM)' : 'Total Lagrangian (TLMPM)';
                            } else if (selectedId === 'toggle_crack_split') {
                                nextParams.enable_crack_splitting = !crackSplit;
                            } else if (selectedId === 'policy_per_obj') {
                                nextParams.bardenhagen_grouping_policy = 'Per-Object Independent';
                            } else if (selectedId === 'policy_by_mat') {
                                nextParams.bardenhagen_grouping_policy = 'By Material Node';
                            } else if (selectedId === 'toggle_initial_tie') {
                                nextParams.bardenhagen_initial_tie = !initialTie;
                            } else if (selectedId === 'toggle_weld') {
                                nextParams.enable_impact_welding = !weld;
                            } else if (selectedId === 'toggle_fric_heat') {
                                nextParams.enable_frictional_heating = !fricHeat;
                            } else if (selectedId === 'toggle_cond') {
                                nextParams.enable_thermal_conduction = !cond;
                            }
                            this.stateManager.updateNodeParameters(node.id, nextParams);
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                        }
                    });
                });
                group.appendChild(contactChip);

                // 1d. 1-Click Non-Destructive Clone to Voxelised GPU FEM (Element Pinball)
                const cloneFemChip = document.createElement('span');
                cloneFemChip.className = 'pipeline-conn-chip';
                cloneFemChip.textContent = '🧊 → Voxel FEM';
                cloneFemChip.title = 'Clone this MPM 3D model into a non-destructive sibling Voxelised GPU FEM (Element Pinball) model, preserving all Materials/HE, STLs, Detonators, DomainMesh3D voxel grid, 6-face BCs, velocities, and spin.';
                cloneFemChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this.cloneMPMModelAsVoxelFEM(model, node);
                });
                group.appendChild(cloneFemChip);
            }

            // 2. Air Material Chip (for CFD solvers)
            if (isCFD) {
                const airConn = state.connections.find(c => (c.toNode === node.id && c.toPort === 'air') || (c.fromNode === node.id && c.fromPort === 'air'));
                let currentAirId = airConn ? (airConn.toNode === node.id ? airConn.fromNode : airConn.toNode) : (node.parameters?.ambient_air_material || '');
                const airNode = model.nodes.find(n => n.id === currentAirId);
                if (airNode) {
                    const airChip = document.createElement('span');
                    airChip.className = 'pipeline-conn-chip chip-air connected';
                    const airPreset = airNode.parameters?.preset || airNode.parameters?.material_model || 'Air';
                    const overrideSuffix = isRemapActive ? ' (Override)' : '';
                    airChip.textContent = `💨 ${this.getCleanEntityName(airNode.parameters?.name || airPreset)}${overrideSuffix}`;
                    airChip.title = isRemapActive
                        ? `Local Ambient Air [${airNode.parameters?.name || airNode.id}] overrides upstream remap air. Click to reassign or disconnect to inherit.`
                        : `Ambient Air Material [${airNode.parameters?.name || airNode.id}] is wired. Click to reassign or disconnect.`;
                    airChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = model.nodes
                            .filter(n => n.type === 'Material')
                            .map(n => {
                                const preset = n.parameters?.preset || n.parameters?.material_model || 'Material';
                                return { id: n.id, label: n.parameters?.name || n.type, sublabel: preset };
                            });
                        this.showQuickAssignPopup({
                            anchorEl: airChip,
                            title: 'Ambient Air Material',
                            currentId: currentAirId,
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => this.assignAirToSolver(node, selectedId, model)
                        });
                    });
                    group.appendChild(airChip);
                } else if (isRemapActive && inheritedRemap?.hasRemap) {
                    const airChip = document.createElement('span');
                    airChip.className = 'pipeline-conn-chip chip-air connected';
                    airChip.style.opacity = '0.88';
                    const pKpa = (inheritedRemap.airParams.atm_pressure / 1000.0).toFixed(1);
                    airChip.textContent = `💨 Inherited: ${pKpa} kPa`;
                    airChip.title = `Ambient Air inherited from ${inheritedRemap.airSourceModelName || 'upstream'} (γ=${inheritedRemap.airParams.gamma.toFixed(2)}, P=${pKpa} kPa). Click to assign a local Air override.`;
                    airChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = model.nodes
                            .filter(n => n.type === 'Material')
                            .map(n => {
                                const preset = n.parameters?.preset || n.parameters?.material_model || 'Material';
                                return { id: n.id, label: n.parameters?.name || n.type, sublabel: preset };
                            });
                        this.showQuickAssignPopup({
                            anchorEl: airChip,
                            title: 'Ambient Air Material (Local Override)',
                            currentId: currentAirId,
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => this.assignAirToSolver(node, selectedId, model)
                        });
                    });
                    group.appendChild(airChip);
                } else if (!isRemapActive) {
                    const airChip = document.createElement('span');
                    airChip.className = 'pipeline-conn-chip chip-air unconnected';
                    airChip.textContent = '💨 +Air';
                    airChip.title = 'No ambient air material connected! Click to assign material.';
                    airChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = model.nodes
                            .filter(n => n.type === 'Material')
                            .map(n => {
                                const preset = n.parameters?.preset || n.parameters?.material_model || 'Material';
                                return { id: n.id, label: n.parameters?.name || n.type, sublabel: preset };
                            });
                        this.showQuickAssignPopup({
                            anchorEl: airChip,
                            title: 'Ambient Air Material',
                            currentId: currentAirId,
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => this.assignAirToSolver(node, selectedId, model)
                        });
                    });
                    group.appendChild(airChip);
                }

                // 3. Charge Chip (for CFD solvers) - show Inherited badge or warning if local Charge is wired while remap is active
                const chgConn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive'));
                let currentChgId = chgConn ? chgConn.fromNode : (node.parameters?.explosive_charge || '');
                const chgNode = model.nodes.find(n => n.id === currentChgId);
                if (chgNode) {
                    const chgChip = document.createElement('span');
                    chgChip.className = isRemapActive ? 'pipeline-conn-chip chip-charge unconnected' : 'pipeline-conn-chip chip-charge connected';
                    const chgMass = chgNode.parameters?.charge_mass ?? '0.85';
                    chgChip.textContent = isRemapActive
                        ? `⚠️ ${this.getCleanEntityName(chgNode.parameters?.name || chgNode.type)} (Ignored: Remap)`
                        : `💥 ${this.getCleanEntityName(chgNode.parameters?.name || chgNode.type)} (${chgMass}kg)`;
                    chgChip.title = isRemapActive
                        ? `Local Charge [${chgNode.parameters?.name || chgNode.id}] is ignored because Charge & EOS are inherited from ${inheritedRemap?.chargeSourceModelName || 'upstream remap'}. Click to disconnect.`
                        : `Explosive Charge [${chgNode.parameters?.name || chgNode.id}] is wired. Click to reassign or disconnect.`;
                    chgChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = model.nodes
                            .filter(n => is3D ? n.type === 'Charge3D' : (is2D ? n.type === 'Charge2D' : n.type === 'Charge1D'))
                            .map(n => ({
                                id: n.id,
                                label: n.parameters?.name || n.type,
                                sublabel: `${n.parameters?.charge_mass ?? '0.85'} kg`
                            }));
                        this.showQuickAssignPopup({
                            anchorEl: chgChip,
                            title: 'High-Explosive Charge',
                            currentId: currentChgId,
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => this.assignChargeToSolver(node, selectedId, model)
                        });
                    });
                    group.appendChild(chgChip);
                } else if (isRemapActive && inheritedRemap?.hasRemap) {
                    const chgChip = document.createElement('span');
                    chgChip.className = 'pipeline-conn-chip chip-charge connected';
                    chgChip.style.opacity = '0.88';
                    const cp = inheritedRemap.chargeParams;
                    const massStr = cp.charge_mass > 0 ? ` ${cp.charge_mass.toFixed(2)}kg` : '';
                    chgChip.textContent = `💥 Inherited: ${cp.composition}${massStr}`;
                    chgChip.title = `Charge & EOS (${cp.material_type}: ${cp.composition}${massStr}, Afterburn: ${cp.afterburn_enabled ? 'ON' : 'OFF'}) inherited from ${inheritedRemap.chargeSourceModelName || 'upstream stage'}. Click to inspect upstream model.`;
                    chgChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const jumpId = inheritedRemap.chargeSourceModelId || inheritedRemap.sourceModelId;
                        if (jumpId) {
                            this.stateManager.setActiveModel(jumpId);
                            this.render();
                        }
                    });
                    group.appendChild(chgChip);
                } else if (!isRemapActive) {
                    const chgChip = document.createElement('span');
                    chgChip.className = 'pipeline-conn-chip chip-charge unconnected';
                    chgChip.textContent = '➕ +Charge';
                    chgChip.title = 'No explosive charge connected. Click to assign charge.';
                    chgChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = model.nodes
                            .filter(n => is3D ? n.type === 'Charge3D' : (is2D ? n.type === 'Charge2D' : n.type === 'Charge1D'))
                            .map(n => ({
                                id: n.id,
                                label: n.parameters?.name || n.type,
                                sublabel: `${n.parameters?.charge_mass ?? '0.85'} kg`
                            }));
                        this.showQuickAssignPopup({
                            anchorEl: chgChip,
                            title: 'High-Explosive Charge',
                            currentId: currentChgId,
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => this.assignChargeToSolver(node, selectedId, model)
                        });
                    });
                    group.appendChild(chgChip);
                }
            }

            // 4. Detonator Chip (only for 2D/3D domains; 1D CFDSolver always initiates at r=0)
            if (is2D || is3D) {
                const detConn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'detonator' || c.toPort === 'trigger' || c.toPort === 'detonators'));
                const detCandidates = model.nodes.filter(n => is3D ? (n.type === 'DetonatorLocation3D' || n.type === 'TriggerLocation3D') : (n.type === 'DetonatorLocation' || n.type === 'TriggerLocation'));
                if (detConn || detCandidates.length > 0) {
                    const detNode = detConn ? model.nodes.find(n => n.id === detConn.fromNode) : undefined;
                    const detChip = document.createElement('span');
                    detChip.className = 'pipeline-conn-chip';
                    if (detNode) {
                        detChip.classList.add('connected');
                        detChip.textContent = `🎯 ${this.getCleanEntityName(detNode.parameters?.name || detNode.type || 'Det')}`;
                        detChip.title = `Detonator [${detNode.parameters?.name || detNode.id}] is connected. Click to reassign or disconnect.`;
                    } else {
                        detChip.classList.add('unconnected');
                        detChip.textContent = '🎯 +Detonator';
                        detChip.title = 'Detonator node available in model. Click to wire to this solver domain.';
                    }
                    detChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = detCandidates.map(n => ({
                            id: n.id,
                            label: n.parameters?.name || n.type,
                            sublabel: is3D
                                ? `(${n.parameters?.detonator_x ?? 0.5}, ${n.parameters?.detonator_y ?? 0.5}, ${n.parameters?.detonator_z ?? 0.5})`
                                : `(${n.parameters?.detonator_r ?? 0.0}, ${n.parameters?.detonator_z ?? 0.1})`
                        }));
                        this.showQuickAssignPopup({
                            anchorEl: detChip,
                            title: 'Initiation Detonator',
                            currentId: detNode ? detNode.id : '',
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => {
                                if (selectedId) {
                                    const targetDet = model.nodes.find(n => n.id === selectedId);
                                    if (targetDet) this.assignDetonatorTarget(targetDet, node.id, model);
                                } else if (detNode) {
                                    this.assignDetonatorTarget(detNode, '', model);
                                }
                            }
                        });
                    });
                    group.appendChild(detChip);
                }
            }

            // 4b. 2D Obstacle Chip (for CFDSolver2D if any Obstacle nodes exist in model)
            if (node.type === 'CFDSolver2D') {
                const obsConn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'obstacle' || (c.toPort === 'in' && model.nodes.some(n => n.id === c.fromNode && n.type === 'Obstacle'))));
                const obsCandidates = model.nodes.filter(n => n.type === 'Obstacle');
                if (obsConn || obsCandidates.length > 0) {
                    const obsNode = obsConn ? model.nodes.find(n => n.id === obsConn.fromNode) : undefined;
                    const obsChip = document.createElement('span');
                    obsChip.className = 'pipeline-conn-chip';
                    if (obsNode) {
                        obsChip.classList.add('connected');
                        obsChip.textContent = `🧱 ${this.getCleanEntityName(obsNode.parameters?.name || 'Obstacle')}`;
                        obsChip.title = `2D Obstacle [${obsNode.parameters?.name || obsNode.id}] is connected. Click to reassign or disconnect.`;
                    } else {
                        obsChip.classList.add('unconnected');
                        obsChip.textContent = '🧱 +Obstacle';
                        obsChip.title = '2D Obstacle node available in model. Click to wire to this 2D CFD solver.';
                    }
                    obsChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = obsCandidates.map(n => ({
                            id: n.id,
                            label: n.parameters?.name || '2D Obstacle',
                            sublabel: `r:[${n.parameters?.r1 ?? 0.2}, ${n.parameters?.r2 ?? 0.4}], z:[${n.parameters?.z1 ?? 0.2}, ${n.parameters?.z2 ?? 0.4}]`
                        }));
                        this.showQuickAssignPopup({
                            anchorEl: obsChip,
                            title: '2D Obstacle',
                            currentId: obsNode ? obsNode.id : '',
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => {
                                state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === 'obstacle' || model.nodes.some(on => on.id === c.fromNode && on.type === 'Obstacle'))));
                                if (selectedId) {
                                    state.connections.push({
                                        fromNode: selectedId,
                                        fromPort: 'obstacle',
                                        toNode: node.id,
                                        toPort: 'obstacle'
                                    });
                                }
                                this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                this.stateManager.pushState(state);
                                this.render();
                            }
                        });
                    });
                    group.appendChild(obsChip);
                }
            }

            // 5. Remapper Chip (for CFD 2D/3D solvers)
            if (isCFD && (is2D || is3D)) {
                const remapChip = document.createElement('span');
                remapChip.className = 'pipeline-conn-chip chip-remap';
                if (remapNode) {
                    remapChip.classList.add('connected');
                    remapChip.textContent = `🔄 ${this.getCleanEntityName(remapNode.parameters?.name || (is3D ? '1D→3D' : '1D→2D'))}`;
                    remapChip.title = `Remap node [${remapNode.parameters?.name || remapNode.id}] is assigned. Click to reassign or disconnect.`;
                } else if (remapNodes.length > 0) {
                    remapChip.classList.add('unconnected');
                    remapChip.textContent = '🔄 +Remap';
                    remapChip.title = 'Model contains a remap node but it is not wired to this CFD domain. Click to assign.';
                }
                if (remapNode || remapNodes.length > 0) {
                    remapChip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const candidates = remapNodes.map(n => ({
                            id: n.id,
                            label: n.parameters?.name || n.type,
                            sublabel: n.type
                        }));
                        this.showQuickAssignPopup({
                            anchorEl: remapChip,
                            title: 'Remapper Node',
                            currentId: currentRemapId,
                            candidateNodes: candidates,
                            model,
                            onSelect: (selectedId) => this.assignRemapToSolver(node, selectedId, model)
                        });
                    });
                    group.appendChild(remapChip);
                }
            }

            return group;
        }

        // 6. Charges
        if (node.type === 'Charge3D' || node.type === 'Charge2D' || node.type === 'Charge1D') {
            const group = document.createElement('span');
            group.className = 'pipeline-conn-chip-group';

            // Target CFD Domain Chip
            const conn = state.connections.find(c => c.fromNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive'));
            const currentSolverId = conn ? conn.toNode : (node.parameters?.target_domain || '');
            const solver = model.nodes.find(n => n.id === currentSolverId);
            const solverChip = document.createElement('span');
            solverChip.className = 'pipeline-conn-chip chip-charge';
            if (solver) {
                solverChip.classList.add('connected');
                solverChip.textContent = `🎯 CFD: ${this.getCleanEntityName(solver.parameters?.name || solver.type)}`;
                solverChip.title = `Charge wired to ${solver.parameters?.name || solver.id}. Click to reassign or disconnect.`;
            } else {
                solverChip.classList.add('unconnected');
                solverChip.textContent = '⚠️ Assign CFD';
                solverChip.title = 'Charge is not connected to any CFD solver! Click to assign.';
            }
            solverChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => node.type === 'Charge3D' ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (node.type === 'Charge2D' ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver'))
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                this.showQuickAssignPopup({
                    anchorEl: solverChip,
                    title: 'Target CFD Domain',
                    currentId: currentSolverId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => this.assignChargeTargetDomain(node, selectedId, model)
                });
            });
            group.appendChild(solverChip);

            // Assigned Explosive Material Chip
            const matConn = state.connections.find(c => (c.toNode === node.id || c.fromNode === node.id) && (c.toPort === 'material' || c.fromPort === 'material'));
            const currentMatId = matConn ? (matConn.toNode === node.id ? matConn.fromNode : matConn.toNode) : (node.parameters?.material || '');
            const matNode = model.nodes.find(n => n.id === currentMatId);
            const matChip = document.createElement('span');
            matChip.className = 'pipeline-conn-chip chip-air';
            if (matNode) {
                matChip.classList.add('connected');
                const preset = matNode.parameters?.preset || matNode.parameters?.material_model || 'Material';
                matChip.textContent = `💥 Mat: ${this.getCleanEntityName(matNode.parameters?.name || preset)}`;
                matChip.title = `Explosive Material [${matNode.parameters?.name || matNode.id}] assigned. Click to reassign or disconnect.`;
            } else {
                matChip.classList.add('unconnected');
                matChip.textContent = '⚠️ Assign Mat';
                matChip.title = 'Charge has no explosive material assigned! Click to assign material.';
            }
            matChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => (n.type === 'Material' || (n.type as string).startsWith('MPMMaterial')) && isExplosiveMaterialNode(n))
                    .map(n => {
                        const preset = n.parameters?.preset || n.parameters?.material_model || 'Material';
                        return { id: n.id, label: n.parameters?.name || n.type, sublabel: preset };
                    });
                this.showQuickAssignPopup({
                    anchorEl: matChip,
                    title: 'Assigned Explosive Material',
                    currentId: currentMatId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => this.assignChargeMaterial(node, selectedId, model)
                });
            });
            group.appendChild(matChip);

            return group;
        }

        // 7a. MPM Bardenhagen Contact Couplers
        if (node.type === 'MPMContactCoupler3D') {
            const group = document.createElement('span');
            group.className = 'pipeline-conn-chip-group';

            // 1. Target MPM Domain Chip
            const domConn = state.connections.find(c => c.fromNode === node.id && (c.toPort === 'couplers' || c.toPort === 'objects' || c.toPort === 'in'));
            const currentDomId = domConn ? domConn.toNode : (node.parameters?.target_domain || '');
            const domNode = model.nodes.find(n => n.id === currentDomId);
            const domChip = document.createElement('span');
            domChip.className = 'pipeline-conn-chip';
            if (domNode) {
                domChip.classList.add('connected');
                domChip.textContent = `🔗 ${this.getCleanEntityName(domNode.parameters?.name || domNode.type)}`;
                domChip.title = `Coupler wired to MPM Domain [${domNode.parameters?.name || domNode.id}]. Click to reassign.`;
            } else {
                domChip.classList.add('unconnected');
                domChip.textContent = '⚠️ Assign MPM Domain';
                domChip.title = 'Coupler is not connected to an MPMDomain3D! Click to assign.';
            }
            domChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => n.type === 'MPMDomain3D' || n.type === 'MarineHarbourDomain')
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                this.showQuickAssignPopup({
                    anchorEl: domChip,
                    title: 'Target MPM 3D Domain',
                    currentId: currentDomId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => this.assignCouplerTargetDomain(node, selectedId, model)
                });
            });
            group.appendChild(domChip);

            // 2. Coupler Mode & Velocity Group Tag Chip
            const mode = String(node.parameters?.coupler_mode || 'Bonded (Single-Velocity)');
            const tag = String(node.parameters?.coupler_group_tag || 'Bonded Group A');
            const isIndep = mode.includes('Independent');
            const modeChip = document.createElement('span');
            modeChip.className = 'pipeline-conn-chip connected';
            modeChip.style.borderColor = '#c084fc';
            modeChip.style.background = 'rgba(192, 132, 252, 0.18)';
            modeChip.style.color = '#e9d5ff';
            modeChip.textContent = isIndep ? '⚡ Independent' : `🔗 ${tag}`;
            modeChip.title = `Coupler Mode: ${mode} (${tag}). Click to switch velocity group tag or coupling mode.`;
            modeChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = [
                    { id: 'Bonded Group A', label: '🔗 Bonded (Single-Velocity): Group A', sublabel: 'Merge connected parts into velocity field Group A' },
                    { id: 'Bonded Group B', label: '🔗 Bonded (Single-Velocity): Group B', sublabel: 'Merge connected parts into velocity field Group B' },
                    { id: 'Bonded Group C', label: '🔗 Bonded (Single-Velocity): Group C', sublabel: 'Merge connected parts into velocity field Group C' },
                    { id: 'Bonded Group D', label: '🔗 Bonded (Single-Velocity): Group D', sublabel: 'Merge connected parts into velocity field Group D' },
                    { id: 'Bonded Group E', label: '🔗 Bonded (Single-Velocity): Group E', sublabel: 'Merge connected parts into velocity field Group E' },
                    { id: 'Bonded Group F', label: '🔗 Bonded (Single-Velocity): Group F', sublabel: 'Merge connected parts into velocity field Group F' },
                    { id: 'Independent', label: '⚡ Independent (Bardenhagen)', sublabel: 'Force connected parts onto separate Bardenhagen velocity fields' }
                ];
                this.showQuickAssignPopup({
                    anchorEl: modeChip,
                    title: 'Bardenhagen Coupler Mode & Group',
                    currentId: isIndep ? 'Independent' : tag,
                    candidateNodes: candidates,
                    hideNoneOption: true,
                    model,
                    onSelect: (selectedId) => {
                        if (!selectedId) return;
                        const nextParams: Record<string, any> = { ...node.parameters };
                        if (selectedId === 'Independent') {
                            nextParams.coupler_mode = 'Independent (Bardenhagen)';
                        } else {
                            nextParams.coupler_mode = 'Bonded (Single-Velocity)';
                            nextParams.coupler_group_tag = selectedId;
                        }
                        this.stateManager.updateNodeParameters(node.id, nextParams);
                        // Sync velocity_group on connected MPMObject3D parts
                        const coupledIds = state.connections.filter(c => c.toNode === node.id).map(c => c.fromNode);
                        for (const objId of coupledIds) {
                            this.syncParamInStateAndModel(state, model, objId, {
                                velocity_group: selectedId === 'Independent' ? 'Independent (Auto)' : selectedId
                            });
                        }
                        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                        this.render();
                    }
                });
            });
            group.appendChild(modeChip);

            // 3. Coupled MPMObject3D Parts Chip
            const coupledObjs = model.nodes.filter(n =>
                n.type === 'MPMObject3D' && (
                    state.connections.some(c => c.fromNode === n.id && c.toNode === node.id) ||
                    (!isIndep && n.parameters?.velocity_group === tag)
                )
            );
            const partsChip = document.createElement('span');
            partsChip.className = `pipeline-conn-chip ${coupledObjs.length >= 2 ? 'connected' : 'unconnected'}`;
            if (coupledObjs.length > 0) {
                const names = coupledObjs.slice(0, 2).map(o => this.getCleanEntityName(o.parameters?.name || o.id)).join(' + ');
                const extra = coupledObjs.length > 2 ? ` +${coupledObjs.length - 2}` : '';
                partsChip.textContent = `🏗️ ${coupledObjs.length} Parts (${names}${extra})`;
                partsChip.title = `${coupledObjs.length} MPMObject3D part(s) coupled in this velocity group. Click to toggle parts in/out of this coupler.`;
            } else {
                partsChip.textContent = '➕ Assign MPM Parts';
                partsChip.title = 'Click to select MPMObject3D bodies to bond together in this coupler.';
            }
            partsChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const allMpmObjs = model.nodes.filter(n => n.type === 'MPMObject3D');
                const candidates = allMpmObjs.map(obj => {
                    const isCoupled = coupledObjs.some(co => co.id === obj.id);
                    return {
                        id: obj.id,
                        label: `${isCoupled ? '✓ ' : ''}${obj.parameters?.name || obj.id}`,
                        sublabel: isCoupled ? `Coupled in ${tag} (click to remove)` : `Currently ${obj.parameters?.velocity_group || 'Independent'} (click to add)`
                    };
                });
                this.showQuickAssignPopup({
                    anchorEl: partsChip,
                    title: 'Toggle Coupled MPM 3D Parts',
                    currentId: coupledObjs[0]?.id || '',
                    candidateNodes: candidates,
                    hideNoneOption: true,
                    model,
                    onSelect: (selectedObjId) => {
                        if (!selectedObjId) return;
                        const targetObj = model.nodes.find(n => n.id === selectedObjId);
                        if (!targetObj) return;
                        const alreadyCoupled = coupledObjs.some(co => co.id === selectedObjId);
                        if (alreadyCoupled) {
                            this.assignMPMObjectVelocityGroup(targetObj, 'vg:Independent (Auto)', model);
                        } else {
                            this.assignMPMObjectVelocityGroup(targetObj, `coupler:${node.id}`, model);
                        }
                    }
                });
            });
            group.appendChild(partsChip);

            return group;
        }

        // 7. FSI Couplers
        if (node.type === 'FEMFSICoupler3D' || node.type === 'FSICoupler3D' || node.type === 'FSICoupler2D') {
            const group = document.createElement('span');
            group.className = 'pipeline-conn-chip-group';
            const isFem = node.type === 'FEMFSICoupler3D';
            const is2DFsi = node.type === 'FSICoupler2D';

            const cfdConn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver'));
            const structConn = state.connections.find(c => c.toNode === node.id && (c.toPort === (isFem ? 'fem' : 'mpm') || c.toPort === (isFem ? 'fem_domain' : 'mpm_domain')));

            const cfdNode = cfdConn ? model.nodes.find(n => n.id === cfdConn.fromNode) : undefined;
            const cfdChip = document.createElement('span');
            cfdChip.className = 'pipeline-conn-chip';
            if (cfdNode) {
                cfdChip.classList.add('connected');
                cfdChip.textContent = `🔗 CFD: ${this.getCleanEntityName(cfdNode.parameters?.name || cfdNode.type)}`;
                cfdChip.title = `CFD solver [${cfdNode.parameters?.name || cfdNode.id}] wired to coupler. Click to reassign or disconnect.`;
            } else {
                cfdChip.classList.add('unconnected');
                cfdChip.textContent = '⚠️ +CFD Solver';
                cfdChip.title = 'No CFD solver connected to FSI coupler! Click to assign.';
            }
            cfdChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => is2DFsi ? n.type === 'CFDSolver2D' : (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain'))
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                this.showQuickAssignPopup({
                    anchorEl: cfdChip,
                    title: is2DFsi ? '2D CFD Fluid Solver' : '3D CFD Fluid Solver',
                    currentId: cfdNode ? cfdNode.id : '',
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => {
                        state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === 'cfd' || c.toPort === 'cfd_solver')));
                        if (selectedId) {
                            state.connections.push({
                                fromNode: selectedId,
                                fromPort: 'telemetry',
                                toNode: node.id,
                                toPort: 'cfd'
                            });
                        }
                        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                        this.stateManager.pushState(state);
                        this.render();
                    }
                });
            });
            group.appendChild(cfdChip);

            const structPort = isFem ? 'fem' : 'mpm';
            const structNode = structConn ? model.nodes.find(n => n.id === structConn.fromNode) : undefined;
            const structChip = document.createElement('span');
            structChip.className = 'pipeline-conn-chip';
            if (structNode) {
                structChip.classList.add('connected');
                structChip.textContent = `🔗 ${isFem ? 'FEM' : 'MPM'}: ${this.getCleanEntityName(structNode.parameters?.name || structNode.type)}`;
                structChip.title = `${isFem ? 'FEM' : 'MPM'} domain [${structNode.parameters?.name || structNode.id}] wired to coupler. Click to reassign or disconnect.`;
            } else {
                structChip.classList.add('unconnected');
                structChip.textContent = `⚠️ +${isFem ? 'FEM' : 'MPM'} Domain`;
                structChip.title = `No ${isFem ? 'FEM' : 'MPM'} domain connected to FSI coupler! Click to assign.`;
            }
            structChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => isFem ? n.type === 'FEMDomain3D' : (is2DFsi ? n.type === 'MPMDomain2D' : n.type === 'MPMDomain3D'))
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                this.showQuickAssignPopup({
                    anchorEl: structChip,
                    title: isFem ? '3D FEM Structural Domain' : (is2DFsi ? '2D MPM Structural Domain' : '3D MPM Structural Domain'),
                    currentId: structNode ? structNode.id : '',
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => {
                        state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === structPort || c.toPort === `${structPort}_domain`)));
                        if (selectedId) {
                            state.connections.push({
                                fromNode: selectedId,
                                fromPort: isFem ? 'fem_out' : 'mpm_out',
                                toNode: node.id,
                                toPort: structPort
                            });
                        }
                        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                        this.stateManager.pushState(state);
                        this.render();
                    }
                });
            });
            group.appendChild(structChip);

            return group;
        }

        // 8. Remap Nodes (1D->3D, 2D->3D, 3D->3D, 1D->2D)
        if (['Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode', 'RemapNode', 'Remap1DTo2DNode'].includes(node.type)) {
            const group = document.createElement('span');
            group.className = 'pipeline-conn-chip-group';

            const is3D = node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode';
            const is2Dto3D = node.type === 'Remap2DTo3DNode';
            const is3Dto3D = node.type === 'Remap3DTo3DNode';
            const allModels = this.stateManager.getAllModels();
            const ws = this.stateManager.getActiveWorkspace();

            // 1. Upstream Source Model Chip
            let currentSourceModelId = node.parameters?.source_model_id || '';
            if (!currentSourceModelId && ws && ws.connections) {
                const wsConn = ws.connections.find(c => c.toNode === node.id);
                if (wsConn) {
                    const srcM = allModels.find(m => m.nodes.some(n => n.id === wsConn.fromNode));
                    if (srcM) currentSourceModelId = srcM.id;
                }
            }
            if (!currentSourceModelId) {
                const localSrcConn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'in' || c.fromPort === 'telemetry'));
                if (localSrcConn && model.nodes.some(n => n.id === localSrcConn.fromNode && (is3Dto3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2Dto3D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver')))) {
                    currentSourceModelId = model.id;
                }
            }
            const sourceModel = allModels.find(m => m.id === currentSourceModelId);
            const srcChip = document.createElement('span');
            srcChip.className = 'pipeline-conn-chip chip-remap';
            const sourceDimLabel = is3Dto3D ? '3D' : (is2Dto3D ? '2D' : '1D');

            if (sourceModel) {
                srcChip.classList.add('connected');
                srcChip.textContent = `📥 ${sourceDimLabel}: ${sourceModel.name || sourceModel.id}`;
                srcChip.title = `Upstream shock source: [${sourceModel.name || sourceModel.id}]. Click to select or disconnect source model.`;
            } else {
                srcChip.classList.add('unconnected');
                srcChip.textContent = `⚠️ +Source ${sourceDimLabel} Model`;
                srcChip.title = `No upstream ${sourceDimLabel} CFD model connected! Click to select source model.`;
            }

            srcChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const compatibleModels = allModels.filter(m =>
                    m.id !== model.id && m.nodes.some(n => is3Dto3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2Dto3D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver'))
                );
                const candidates: Array<{ id: string; label: string; sublabel?: string }> = [
                    { id: '', label: '🚫 [None (Disconnect)]', sublabel: 'Disconnect upstream source shock model' },
                ];
                if (!is2Dto3D && !is3Dto3D) {
                    candidates.push({
                        id: '__create_new_1d_source__',
                        label: '✨ + Create & Wire 1D Spherical Source Stage',
                        sublabel: 'Instantly build & wire a pre-configured 1D Spherical CFD blast model upstream'
                    });
                }
                compatibleModels.forEach(m => {
                    const solver = m.nodes.find(n => is3Dto3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2Dto3D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver'));
                    const solverLabel = solver?.parameters?.name || (is3Dto3D ? 'CFDSolver3D' : (is2Dto3D ? 'CFDSolver2D' : 'CFDSolver'));
                    candidates.push({
                        id: m.id,
                        label: m.name || m.id,
                        sublabel: `${sourceDimLabel} CFD (${solverLabel})`
                    });
                });
                this.showQuickAssignPopup({
                    anchorEl: srcChip,
                    title: `Upstream Source ${sourceDimLabel} Model`,
                    currentId: currentSourceModelId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => this.assignRemapSourceModel(node, selectedId, model)
                });
            });
            group.appendChild(srcChip);

            // 2. Downstream Target Solver Chip
            const conn = state.connections.find(c => (c.fromNode === node.id && (c.toPort === 'remap' || c.toPort === 'in')) || (c.toNode === node.id && c.toPort === 'remap'));
            let currentSolverId = conn ? (conn.toNode === node.id ? conn.fromNode : conn.toNode) : (node.parameters?.target_solver || '');
            const targetSolvers = model.nodes.filter(n => is3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : n.type === 'CFDSolver2D');
            if (!currentSolverId && targetSolvers.length === 1) {
                currentSolverId = targetSolvers[0].id;
            }
            const targetSolver = model.nodes.find(n => n.id === currentSolverId);
            const solverChip = document.createElement('span');
            solverChip.className = 'pipeline-conn-chip chip-charge';

            if (targetSolver) {
                solverChip.classList.add('connected');
                solverChip.textContent = `🎯 CFD: ${this.getCleanEntityName(targetSolver.parameters?.name || targetSolver.type)}`;
                solverChip.title = `Remapper wired to recipient solver [${targetSolver.parameters?.name || targetSolver.id}]. Click to reassign or disconnect.`;
            } else {
                solverChip.classList.add('unconnected');
                solverChip.textContent = '🎯 +Wire CFD Solver';
                solverChip.title = 'Remapper is not wired to any downstream CFD solver in this model! Click to wire.';
            }

            solverChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = [
                    { id: '', label: '🚫 [None (Disconnect)]', sublabel: 'Disconnect target CFD solver' },
                    ...targetSolvers.map(s => ({
                        id: s.id,
                        label: s.parameters?.name || s.type,
                        sublabel: is3D ? '3D CFD Grid' : '2D CFD Grid'
                    }))
                ];
                this.showQuickAssignPopup({
                    anchorEl: solverChip,
                    title: 'Target Receiving CFD Solver',
                    currentId: currentSolverId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => {
                        const s = model.nodes.find(n => n.id === selectedId);
                        if (s) {
                            this.assignRemapToSolver(s, node.id, model);
                        } else if (targetSolver || targetSolvers[0]) {
                            this.assignRemapToSolver(targetSolver || targetSolvers[0], '', model);
                        }
                    }
                });
            });
            group.appendChild(solverChip);

            // 3. Side-by-Side Split View Chip when upstream source model is wired
            if (sourceModel && sourceModel.id !== model.id) {
                const splitChip = document.createElement('span');
                splitChip.className = 'pipeline-conn-chip chip-mesh connected';
                splitChip.textContent = '📐 Split View';
                splitChip.title = `Open Side-by-Side Split View (${sourceModel.name || sourceModel.id} + ${model.name || model.id})`;
                splitChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    (window as any).openRemapSplitView?.(sourceModel.id, model.id);
                });
                group.appendChild(splitChip);
            }

            return group;
        }

        // 9. Marine Harbour & UNDEX Domain Chips (Directive 18)
        if (node.type === 'MarineHarbourDomain' || (node.type === 'CFDSolver3D' && node.parameters?.init_mode === 'Hydrostatic_Stratified_3D')) {
            const group = document.createElement('span');
            group.className = 'pipeline-conn-chip-group';

            // 0. Background Mesh Chip
            const meshConn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'in')) || (c.fromNode === node.id && c.fromPort === 'mesh'));
            let currentMeshId = meshConn ? (meshConn.toNode === node.id ? meshConn.fromNode : meshConn.toNode) : (node.parameters?.mesh || '');
            const meshNode = model.nodes.find(n => n.id === currentMeshId);
            const meshChip = document.createElement('span');
            meshChip.className = 'pipeline-conn-chip chip-mesh';
            if (meshNode) {
                meshChip.classList.add('connected');
                const cs = meshNode.parameters?.cell_size ?? 0.01;
                const nx = meshNode.parameters?.nx ?? 100;
                const ny = meshNode.parameters?.ny ?? 100;
                const nz = meshNode.parameters?.nz ?? 100;
                const dimStr = (nx === ny && ny === nz) ? `${nx}³` : `${nx}×${ny}×${nz}`;
                const isSparse = meshNode.type === 'SparseDomainMesh3D';
                meshChip.textContent = `${isSparse ? '⚡ Sparse' : '📐 Mesh'} ${dimStr} (${cs}m)`;
                meshChip.title = `Background Mesh [${meshNode.parameters?.name || meshNode.id}] (${meshNode.type}) is wired (dx = ${cs}m, ${nx}x${ny}x${nz}). Click to reassign or disconnect.`;
            } else {
                meshChip.classList.add('unconnected');
                meshChip.textContent = '📐 +Mesh';
                meshChip.title = 'Marine Harbour Domain requires a dense 3D background mesh! Click to assign DomainMesh3D.';
            }
            meshChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates: { id: string; label: string; sublabel?: string }[] = model.nodes
                    .filter(n => n.type === 'DomainMesh3D')
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                candidates.push({
                    id: '__create_new_mesh__',
                    label: '➕ Create New Dense Background Grid (DomainMesh3D)',
                    sublabel: 'Adds a 3D Cartesian background grid and connects it to this domain'
                });
                this.showQuickAssignPopup({
                    anchorEl: meshChip,
                    title: 'Background Mesh',
                    currentId: currentMeshId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => {
                        if (selectedId === '__create_new_mesh__' || selectedId === '__create_new_sparse_mesh__') {
                            const newType: NodeType = selectedId === '__create_new_sparse_mesh__' ? 'SparseDomainMesh3D' : 'DomainMesh3D';
                            this.addNodeToModel(model, newType);
                            const createdMesh = model.nodes.find(n => n.type === newType);
                            if (createdMesh) {
                                this.assignMeshToSolver(node, createdMesh.id, model);
                            }
                        } else {
                            this.assignMeshToSolver(node, selectedId, model);
                        }
                    }
                });
            });
            group.appendChild(meshChip);

            // 0b. Explosive Charge Chip
            const chgConn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive')) || (c.fromNode === node.id && (c.fromPort === 'charge' || c.fromPort === 'explosive')));
            let currentChgId = chgConn ? (chgConn.toNode === node.id ? chgConn.fromNode : chgConn.toNode) : (node.parameters?.explosive_charge || '');
            const chgNode = model.nodes.find(n => n.id === currentChgId);
            if (chgNode) {
                const chgChip = document.createElement('span');
                chgChip.className = 'pipeline-conn-chip chip-charge connected';
                const chgMass = chgNode.parameters?.charge_mass ?? '0.85';
                chgChip.textContent = `💥 ${this.getCleanEntityName(chgNode.parameters?.name || chgNode.type)} (${chgMass}kg)`;
                chgChip.title = `Explosive Charge [${chgNode.parameters?.name || chgNode.id}] is wired. Click to reassign or disconnect.`;
                chgChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates = model.nodes
                        .filter(n => n.type === 'Charge3D')
                        .map(n => ({
                            id: n.id,
                            label: n.parameters?.name || n.type,
                            sublabel: `${n.parameters?.charge_mass ?? '0.85'} kg`
                        }));
                    this.showQuickAssignPopup({
                        anchorEl: chgChip,
                        title: 'High-Explosive Charge',
                        currentId: currentChgId,
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => this.assignChargeToSolver(node, selectedId, model)
                    });
                });
                group.appendChild(chgChip);
            } else {
                const chgChip = document.createElement('span');
                chgChip.className = 'pipeline-conn-chip chip-charge unconnected';
                chgChip.textContent = '➕ +Charge';
                chgChip.title = 'No explosive charge connected. Click to assign charge.';
                chgChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const candidates = model.nodes
                        .filter(n => n.type === 'Charge3D')
                        .map(n => ({
                            id: n.id,
                            label: n.parameters?.name || n.type,
                            sublabel: `${n.parameters?.charge_mass ?? '0.85'} kg`
                        }));
                    this.showQuickAssignPopup({
                        anchorEl: chgChip,
                        title: 'High-Explosive Charge',
                        currentId: currentChgId,
                        candidateNodes: candidates,
                        model,
                        onSelect: (selectedId) => this.assignChargeToSolver(node, selectedId, model)
                    });
                });
                group.appendChild(chgChip);
            }

            // 0c. Detonator Chip (if connected)
            const detConn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'detonator' || c.toPort === 'trigger')) || (c.fromNode === node.id && (c.fromPort === 'detonator' || c.fromPort === 'trigger')));
            if (detConn) {
                const detNode = model.nodes.find(n => n.id === (detConn.toNode === node.id ? detConn.fromNode : detConn.toNode));
                const detChip = document.createElement('span');
                detChip.className = 'pipeline-conn-chip connected';
                detChip.textContent = `🎯 ${this.getCleanEntityName(detNode?.parameters?.name || detNode?.type || 'Det')}`;
                detChip.title = `Detonator [${detNode?.parameters?.name || detNode?.id}] is connected. Click to open connections manager.`;
                detChip.addEventListener('click', (e) => {
                    e.stopPropagation();
                    new PipelineConnectionModal(this.stateManager, model, () => this.render());
                });
                group.appendChild(detChip);
            }

            // 0d. Seawater Material Chip
            const waterConn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'water' || c.toPort === 'seawater')) || (c.fromNode === node.id && (c.fromPort === 'water' || c.fromPort === 'seawater')));
            let currentWaterId = waterConn ? (waterConn.toNode === node.id ? waterConn.fromNode : waterConn.toNode) : (node.parameters?.seawater_material || '');
            const waterMatNode = model.nodes.find(n => n.id === currentWaterId);
            const waterMatChip = document.createElement('span');
            waterMatChip.className = 'pipeline-conn-chip';
            waterMatChip.style.borderColor = '#0ea5e9';
            if (waterMatNode) {
                waterMatChip.classList.add('connected');
                waterMatChip.style.background = 'rgba(14, 165, 233, 0.2)';
                waterMatChip.style.color = '#38bdf8';
                waterMatChip.textContent = `💧 ${this.getCleanEntityName(waterMatNode.parameters?.name || waterMatNode.type)}`;
                waterMatChip.title = `Seawater Material [${waterMatNode.parameters?.name || waterMatNode.id}] is wired (Tait EOS). Click to reassign or disconnect.`;
            } else {
                waterMatChip.classList.add('unconnected');
                waterMatChip.textContent = '💧 +Seawater';
                waterMatChip.title = 'Marine Harbour Domain requires a seawater material! Click to assign.';
            }
            waterMatChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => n.type === 'Material')
                    .map(n => ({
                        id: n.id,
                        label: n.parameters?.name || n.type,
                        sublabel: n.parameters?.preset || n.parameters?.material_model || 'Material'
                    }));
                this.showQuickAssignPopup({
                    anchorEl: waterMatChip,
                    title: 'Seawater Material (Tait Water)',
                    currentId: currentWaterId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => this.assignWaterToSolver(node, selectedId, model)
                });
            });
            group.appendChild(waterMatChip);

            // 0e. Seabed Geotechnical Material Chip
            const seabedConn = state.connections.find(c => (c.toNode === node.id && c.toPort === 'seabed') || (c.fromNode === node.id && c.fromPort === 'seabed'));
            let currentSeabedId = seabedConn ? (seabedConn.toNode === node.id ? seabedConn.fromNode : seabedConn.toNode) : (node.parameters?.seabed_foundation || '');
            const seabedMatNode = model.nodes.find(n => n.id === currentSeabedId);
            const seabedMatChip = document.createElement('span');
            seabedMatChip.className = 'pipeline-conn-chip';
            seabedMatChip.style.borderColor = '#f59e0b';
            if (seabedMatNode) {
                seabedMatChip.classList.add('connected');
                seabedMatChip.style.background = 'rgba(217, 119, 6, 0.2)';
                seabedMatChip.style.color = '#fbbf24';
                seabedMatChip.textContent = `🪨 ${this.getCleanEntityName(seabedMatNode.parameters?.name || seabedMatNode.type)}`;
                seabedMatChip.title = `Seabed Geotechnical Material [${seabedMatNode.parameters?.name || seabedMatNode.id}] is wired. Click to reassign or disconnect.`;
            } else {
                seabedMatChip.classList.add('unconnected');
                seabedMatChip.textContent = '🪨 +Seabed';
                seabedMatChip.title = 'Click to assign geotechnical sediment material to harbour seabed.';
            }
            seabedMatChip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => n.type === 'Material')
                    .map(n => ({
                        id: n.id,
                        label: n.parameters?.name || n.type,
                        sublabel: n.parameters?.preset || n.parameters?.material_model || 'Material'
                    }));
                this.showQuickAssignPopup({
                    anchorEl: seabedMatChip,
                    title: 'Seabed Geotechnical Material',
                    currentId: currentSeabedId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => this.assignSeabedToSolver(node, selectedId, model)
                });
            });
            group.appendChild(seabedMatChip);



            // Structures Chip: [🏛️ Struct: Quay Wall] or [🏛️ +Structure: Quay Wall]
            const femStructures = (model.nodes || []).filter(n => n.type === 'FEMObject3D' || n.type === 'FEMDomain3D' || n.type === 'FEMBeam3D' || n.type === 'LSDynaImporter3D');
            const hasStruct = femStructures.length > 0;
            const structChip = document.createElement('span');
            structChip.className = `pipeline-conn-chip ${hasStruct ? 'connected' : 'warning'}`;
            structChip.style.background = hasStruct ? 'rgba(20, 184, 166, 0.2)' : 'rgba(20, 184, 166, 0.08)';
            structChip.style.borderColor = '#14b8a6';
            structChip.style.color = '#5eead4';
            if (hasStruct) {
                const wallObj = femStructures.find(n => n.type === 'FEMObject3D');
                const rawName = wallObj?.parameters?.name;
                const label = rawName ? this.getCleanEntityName(rawName) : `Quay Wall (${femStructures.length} parts)`;
                structChip.textContent = `🏛️ ${label}`;
                structChip.title = `Solid Structural Mesh (${femStructures.length} entities connected). Click to manage or add components.`;
            } else {
                structChip.textContent = `🏛️ +Structure: Quay Wall`;
                structChip.title = `No solid structural components in model. Click to instantiate a Concrete Quay Wall or import from another model.`;
            }
            structChip.addEventListener('click', (e) => {
                e.stopPropagation();
                this.showHarbourStructurePopup(structChip, node, model);
            });
            group.appendChild(structChip);

            return group;
        }

        // 10. STL Geometry & CAD Surface Chips & Obstacles
        if (node.type === 'STLGeometry' || node.type === 'PrimitiveGeometry3D' || node.type === 'Obstacle3D' || node.type === 'Obstacle') {
            const is2DObs = node.type === 'Obstacle';
            const portName = is2DObs ? 'obstacle' : 'stl';
            const conn = state.connections.find(c => c.fromNode === node.id && (c.toPort === portName || c.toPort === 'in' || c.toPort === 'stl' || c.toPort === 'obstacle'));
            const targetId = conn ? conn.toNode : '';
            const target = model.nodes.find(n => n.id === targetId);
            const chip = document.createElement('span');
            chip.className = 'pipeline-conn-chip';
            if (target) {
                chip.classList.add('connected');
                chip.textContent = `🔗 ${this.getCleanEntityName(target.parameters?.name || target.type)}`;
                chip.title = `${is2DObs ? '2D Obstacle' : 'Geometry'} wired to ${target.parameters?.name || target.id}. Click to reassign or disconnect.`;
            } else {
                chip.classList.add('unconnected');
                chip.textContent = is2DObs ? '⚠️ Assign 2D CFD' : '⚠️ Assign Target';
                chip.title = is2DObs ? '2D Obstacle is not connected to any CFDSolver2D! Click to assign.' : 'Geometry is not connected to any solver or structural body! Click to assign.';
            }
            chip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => is2DObs ? n.type === 'CFDSolver2D' : ['FEMObject3D', 'MPMObject3D', 'SPHObject3D', 'CFDSolver3D', 'MPMDomain3D', 'SPHDomain3D', 'MarineHarbourDomain'].includes(n.type))
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                this.showQuickAssignPopup({
                    anchorEl: chip,
                    title: is2DObs ? 'Target 2D CFD Solver' : 'Target Body or Solver (stl)',
                    currentId: targetId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => {
                        if (is2DObs) {
                            state.connections = state.connections.filter(c => !(c.fromNode === node.id && (c.toPort === 'obstacle' || c.toPort === 'in' || c.toPort === 'stl')));
                            if (selectedId) {
                                state.connections.push({
                                    fromNode: node.id,
                                    fromPort: 'obstacle',
                                    toNode: selectedId,
                                    toPort: 'obstacle'
                                });
                            }
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        } else {
                            this.assignSTLToTarget(node, selectedId, model);
                        }
                    }
                });
            });
            return chip;
        }

        // 11. Virtual Gauges & Telemetry Sink Chips (1D, 2D, 3D)
        if (['VirtualGauges', 'TelemetryContour', 'TelemetryGraph', 'TelemetryText', 'VTKOutput'].includes(node.type)) {
            const conn = state.connections.find(c =>
                (c.toNode === node.id && (c.toPort === 'in' || c.toPort === 'mpm_in')) ||
                (c.fromNode === node.id && c.toPort === 'gauges')
            );
            const sourceId = conn ? (conn.toNode === node.id ? conn.fromNode : conn.toNode) : '';
            const sourceNode = model.nodes.find(n => n.id === sourceId);
            const chip = document.createElement('span');
            chip.className = 'pipeline-conn-chip';
            if (sourceNode) {
                chip.classList.add('connected');
                chip.textContent = `📡 ${this.getCleanEntityName(sourceNode.parameters?.name || sourceNode.type)}`;
                chip.title = `Wired to [${sourceNode.parameters?.name || sourceNode.id}]. Click to reassign or disconnect.`;
            } else {
                chip.classList.add('unconnected');
                chip.textContent = '📡 +Source Solver';
                chip.title = 'Not wired to any solver telemetry stream! Click to assign.';
            }
            chip.addEventListener('click', (e) => {
                e.stopPropagation();
                const candidates = model.nodes
                    .filter(n => {
                        if (node.type === 'TelemetryContour') return ['CFDSolver2D', 'MPMDomain2D', 'FSICoupler2D'].includes(n.type);
                        if (node.type === 'TelemetryGraph') return ['CFDSolver', 'VirtualGauges', 'CFDSolver2D', 'CFDSolver3D'].includes(n.type);
                        return ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MPMDomain2D', 'MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'FSICoupler2D', 'FSICoupler3D', 'FEMFSICoupler3D', 'MarineHarbourDomain'].includes(n.type);
                    })
                    .map(n => ({ id: n.id, label: n.parameters?.name || n.type, sublabel: n.type }));
                this.showQuickAssignPopup({
                    anchorEl: chip,
                    title: 'Telemetry Source Solver',
                    currentId: sourceId,
                    candidateNodes: candidates,
                    model,
                    onSelect: (selectedId) => {
                        state.connections = state.connections.filter(c =>
                            !((c.toNode === node.id && (c.toPort === 'in' || c.toPort === 'mpm_in')) || (c.fromNode === node.id && c.toPort === 'gauges'))
                        );
                        if (selectedId) {
                            const src = model.nodes.find(n => n.id === selectedId);
                            const fromPort = src?.type === 'VirtualGauges' ? 'out' : 'telemetry';
                            const toPort = (node.type === 'TelemetryContour' && src?.type === 'MPMDomain2D') ? 'mpm_in' : 'in';
                            state.connections.push({
                                fromNode: selectedId,
                                fromPort,
                                toNode: node.id,
                                toPort
                            });
                        }
                        if (node.type === 'VirtualGauges' || node.type === 'VTKOutput') {
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                        }
                        this.stateManager.pushState(state);
                        this.render();
                    }
                });
            });
            return chip;
        }

        return null;
    }

    private showQuickAssignPopup(options: {
        anchorEl: HTMLElement;
        title: string;
        currentId: string;
        candidateNodes: Array<{ id: string; label: string; sublabel?: string }>;
        model: Model;
        hideNoneOption?: boolean;
        onSelect: (selectedId: string) => void;
    }): void {
        const existing = document.querySelector('.pipeline-quick-popup');
        if (existing) existing.remove();

        const popup = document.createElement('div');
        popup.className = 'pipeline-quick-popup';

        const rect = options.anchorEl.getBoundingClientRect();
        let top = rect.bottom + 4;
        let left = rect.left;
        if (left + 280 > window.innerWidth) {
            left = window.innerWidth - 290;
        }
        popup.style.top = `${top}px`;
        popup.style.left = `${Math.max(10, left)}px`;

        const header = document.createElement('div');
        header.className = 'pipeline-quick-popup-header';
        header.innerHTML = `<span>${options.title}</span>`;
        popup.appendChild(header);

        const list = document.createElement('div');
        list.className = 'pipeline-quick-popup-list';

        if (!options.hideNoneOption) {
            const noneItem = document.createElement('div');
            noneItem.className = 'pipeline-quick-popup-item' + (!options.currentId ? ' selected' : '');
            noneItem.innerHTML = `<span>(None / Disconnect)</span> ${!options.currentId ? '<span style="color:#38bdf8;">✓</span>' : ''}`;
            noneItem.onclick = (e) => {
                e.stopPropagation();
                popup.remove();
                options.onSelect('');
            };
            list.appendChild(noneItem);
        }

        let found = false;
        for (const cand of options.candidateNodes) {
            const item = document.createElement('div');
            const isSelected = cand.id === options.currentId;
            if (isSelected) found = true;
            item.className = 'pipeline-quick-popup-item' + (isSelected ? ' selected' : '');
            const subHtml = cand.sublabel ? `<span class="pipeline-quick-popup-item-sub">${cand.sublabel}</span>` : '';
            item.innerHTML = `<span>${cand.label}${subHtml}</span> ${isSelected ? '<span style="color:#38bdf8;">✓</span>' : ''}`;
            item.onclick = (e) => {
                e.stopPropagation();
                popup.remove();
                options.onSelect(cand.id);
            };
            list.appendChild(item);
        }

        if (!found && options.currentId) {
            const item = document.createElement('div');
            item.className = 'pipeline-quick-popup-item selected';
            item.innerHTML = `<span>Connected Entity [${options.currentId.substring(0, 8)}]</span> <span style="color:#38bdf8;">✓</span>`;
            item.onclick = (e) => {
                e.stopPropagation();
                popup.remove();
                options.onSelect(options.currentId);
            };
            list.appendChild(item);
        }
        popup.appendChild(list);

        const footer = document.createElement('div');
        footer.className = 'pipeline-quick-popup-footer';
        const modalBtn = document.createElement('button');
        modalBtn.className = 'pipeline-quick-popup-action';
        modalBtn.textContent = '🔗 Open Full Pipeline Connections Manager...';
        modalBtn.onclick = (e) => {
            e.stopPropagation();
            popup.remove();
            new PipelineConnectionModal(this.stateManager, options.model, () => this.render());
        };
        footer.appendChild(modalBtn);
        popup.appendChild(footer);

        document.body.appendChild(popup);

        const closeHandler = (e: MouseEvent) => {
            if (!popup.contains(e.target as any) && e.target !== options.anchorEl) {
                popup.remove();
                window.removeEventListener('click', closeHandler, true);
                window.removeEventListener('keydown', keyHandler);
            }
        };
        const keyHandler = (e: KeyboardEvent) => {
            if (e.key === 'Escape') {
                popup.remove();
                window.removeEventListener('click', closeHandler, true);
                window.removeEventListener('keydown', keyHandler);
            }
        };
        setTimeout(() => {
            window.addEventListener('click', closeHandler, true);
            window.addEventListener('keydown', keyHandler);
        }, 10);
    }

    private syncParamInStateAndModel(state: SimulationState, model: Model, nodeId: string, params: Record<string, any>): void {
        const stateNode = state.nodes.find((n: any) => n.id === nodeId);
        if (stateNode) {
            if (!stateNode.parameters) stateNode.parameters = {};
            Object.assign(stateNode.parameters, params);
        }
        const modelNode = model.nodes.find((n: any) => n.id === nodeId);
        if (modelNode) {
            if (!modelNode.parameters) modelNode.parameters = {};
            Object.assign(modelNode.parameters, params);
        }
        this.stateManager.updateNodeParametersInPlace(nodeId, params);
    }

    private assignAirToSolver(solver: Node, newAirId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !(c.toNode === solver.id && c.toPort === 'air'));
        if (newAirId) {
            state.connections.push({
                fromNode: newAirId,
                fromPort: 'air',
                toNode: solver.id,
                toPort: 'air'
            });
        }
        this.syncParamInStateAndModel(state, model, solver.id, { ambient_air_material: newAirId });

        if (newAirId) {
            this.syncParamInStateAndModel(state, model, newAirId, { ambient_air_target: solver.id });
        }
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignChargeToSolver(solver: Node, newChargeId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !(c.toNode === solver.id && (c.toPort === 'charge' || c.toPort === 'explosive')));
        if (newChargeId) {
            state.connections.push({
                fromNode: newChargeId,
                fromPort: 'charge',
                toNode: solver.id,
                toPort: 'charge'
            });
        }
        this.syncParamInStateAndModel(state, model, solver.id, { explosive_charge: newChargeId });

        if (newChargeId) {
            this.syncParamInStateAndModel(state, model, newChargeId, { target_domain: solver.id });
        }
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignRemapToSolver(solver: Node, newRemapId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !(c.toNode === solver.id && (c.toPort === 'remap' || c.toPort === 'in')) && !(c.fromNode === newRemapId && (c.toPort === 'remap' || c.toPort === 'in')));
        if (newRemapId) {
            state.connections.push({
                fromNode: newRemapId,
                fromPort: 'remap',
                toNode: solver.id,
                toPort: 'remap'
            });
        }
        const solverUpdates: Record<string, any> = { remap: newRemapId };
        if (newRemapId) {
            const remapObj = model.nodes.find(n => n.id === newRemapId);
            const desiredInitMode = remapObj?.type === 'Remap3DTo3DNode' ? 'From3D' : (remapObj?.type === 'Remap2DTo3DNode' ? 'From2D' : 'From1D');
            if (solver.type !== 'MarineHarbourDomain' || solver.parameters?.init_mode !== 'Hydrostatic_Stratified_3D') {
                solverUpdates.init_mode = desiredInitMode;
            }
            this.syncParamInStateAndModel(state, model, newRemapId, { target_solver: solver.id });
        } else {
            // Clear target_solver on any remap nodes in this model pointing to solver.id
            model.nodes.forEach(n => {
                if (['RemapNode', 'Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(n.type) && n.parameters?.target_solver === solver.id) {
                    this.syncParamInStateAndModel(state, model, n.id, { target_solver: '' });
                }
            });
            if (solver.parameters?.init_mode === 'From1D' || solver.parameters?.init_mode === 'From2D' || solver.parameters?.init_mode === 'From3D') {
                solverUpdates.init_mode = 'Multi-Material JWL';
            }
        }
        this.syncParamInStateAndModel(state, model, solver.id, solverUpdates);

        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignRemapSourceModel(remapNode: Node, newSourceModelId: string, model: Model): void {
        if (newSourceModelId === '__create_new_1d_source__') {
            this.stateManager.createAndWire1DSourceStageForRemap(model.id, remapNode.id);
            this.render();
            return;
        }

        const ws = this.stateManager.getActiveWorkspace();
        const allModels = this.stateManager.getAllModels();
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        if (ws && ws.connections) {
            ws.connections = ws.connections.filter(c => c.toNode !== remapNode.id);
        }
        state.connections = state.connections.filter(c => !(c.toNode === remapNode.id && (c.toPort === 'in' || c.toPort === 'telemetry')));

        const isAuto = !newSourceModelId || newSourceModelId === '__auto__' || newSourceModelId === model.id;
        const finalModelId = isAuto ? '' : newSourceModelId;

        this.syncParamInStateAndModel(state, model, remapNode.id, { source_model_id: finalModelId });

        if (finalModelId) {
            const sourceModel = allModels.find(m => m.id === finalModelId);
            if (sourceModel) {
                const is2D = remapNode.type === 'Remap2DTo3DNode';
                const isFrom3D = remapNode.type === 'Remap3DTo3DNode';
                const sourceSolver = sourceModel.nodes.find(n => isFrom3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver'));
                if (sourceSolver && ws) {
                    if (!ws.connections) ws.connections = [];
                    ws.connections.push({
                        fromNode: sourceSolver.id,
                        fromPort: 'telemetry',
                        toNode: remapNode.id,
                        toPort: 'in'
                    });
                }
                // Auto-sync connected target solver init_mode
                const is3D = remapNode.type === 'Remap1DTo3DNode' || remapNode.type === 'Remap2DTo3DNode' || remapNode.type === 'Remap3DTo3DNode';
                const desiredInitMode = isFrom3D ? 'From3D' : (is2D ? 'From2D' : 'From1D');
                const linkedSolver = model.nodes.find(n =>
                    n.id === remapNode.parameters?.target_solver ||
                    (is3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : n.type === 'CFDSolver2D')
                );
                if (linkedSolver && (linkedSolver.type !== 'MarineHarbourDomain' || linkedSolver.parameters?.init_mode !== 'Hydrostatic_Stratified_3D')) {
                    this.syncParamInStateAndModel(state, model, linkedSolver.id, { init_mode: desiredInitMode, remap: remapNode.id });
                    this.syncParamInStateAndModel(state, model, remapNode.id, { target_solver: linkedSolver.id });
                    if (!state.connections.some(c => c.fromNode === remapNode.id && c.toNode === linkedSolver.id)) {
                        state.connections.push({
                            fromNode: remapNode.id,
                            fromPort: 'remap',
                            toNode: linkedSolver.id,
                            toPort: 'remap'
                        });
                    }
                }
            }
        }

        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignMeshToSolver(solver: Node, newMeshId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !(c.toNode === solver.id && c.toPort === 'mesh'));
        if (newMeshId) {
            state.connections.push({
                fromNode: newMeshId,
                fromPort: 'mesh',
                toNode: solver.id,
                toPort: 'mesh'
            });
        }
        this.syncParamInStateAndModel(state, model, solver.id, { mesh: newMeshId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignChargeMaterial(charge: Node, newMatId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !((c.toNode === charge.id || c.fromNode === charge.id) && (c.toPort === 'material' || c.fromPort === 'material')));
        if (newMatId) {
            state.connections.push({
                fromNode: newMatId,
                fromPort: 'material',
                toNode: charge.id,
                toPort: 'material'
            });
        }
        this.syncParamInStateAndModel(state, model, charge.id, { material: newMatId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignChargeTargetDomain(charge: Node, newSolverId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !(c.fromNode === charge.id && (c.toPort === 'charge' || c.toPort === 'explosive')));
        if (newSolverId) {
            state.connections.push({
                fromNode: charge.id,
                fromPort: 'charge',
                toNode: newSolverId,
                toPort: 'charge'
            });
        }
        this.syncParamInStateAndModel(state, model, charge.id, { target_domain: newSolverId });

        if (newSolverId) {
            this.syncParamInStateAndModel(state, model, newSolverId, { explosive_charge: charge.id });
        }
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignAirTargetDomain(mat: Node, newSolverId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !((c.fromNode === mat.id || c.toNode === mat.id) && (c.toPort === 'air' || c.fromPort === 'air')));
        if (newSolverId) {
            state.connections.push({
                fromNode: mat.id,
                fromPort: 'air',
                toNode: newSolverId,
                toPort: 'air'
            });
        }
        this.syncParamInStateAndModel(state, model, mat.id, { ambient_air_target: newSolverId });

        if (newSolverId) {
            this.syncParamInStateAndModel(state, model, newSolverId, { ambient_air_material: mat.id });
        }
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignSolverToMesh(mesh: Node, newSolverId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !((c.fromNode === mesh.id || c.toNode === mesh.id) && (c.toPort === 'mesh' || c.fromPort === 'mesh')));
        if (newSolverId) {
            state.connections.push({
                fromNode: mesh.id,
                fromPort: 'mesh',
                toNode: newSolverId,
                toPort: 'mesh'
            });
            this.syncParamInStateAndModel(state, model, newSolverId, { mesh: mesh.id });
        }
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignDetonatorTarget(det: Node, newSolverId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        const isDet = det.type.startsWith('Detonator') || det.type.startsWith('Trigger');
        const port = isDet ? 'detonator' : 'charge';
        state.connections = state.connections.filter(c => !(c.fromNode === det.id && (c.toPort === 'detonator' || c.toPort === 'trigger' || c.toPort === 'detonators' || c.toPort === 'charge')));
        if (newSolverId) {
            state.connections.push({
                fromNode: det.id,
                fromPort: port,
                toNode: newSolverId,
                toPort: port
            });
        }
        this.syncParamInStateAndModel(state, model, det.id, { target_domain: newSolverId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignObjectDomain(body: Node, newDomainId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !(c.fromNode === body.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'mpm_objects' || c.toPort === 'fem_objects' || c.toPort === 'in')));
        if (newDomainId) {
            const targetDom = model.nodes.find(n => n.id === newDomainId);
            const toPort = targetDom?.type === 'FEMDomain3D' ? 'mesh' : 'objects';
            state.connections.push({
                fromNode: body.id,
                fromPort: 'out',
                toNode: newDomainId,
                toPort: toPort
            });
        }
        this.syncParamInStateAndModel(state, model, body.id, { target_domain: newDomainId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignCouplerTargetDomain(coupler: Node, newDomainId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !(c.fromNode === coupler.id && (c.toPort === 'couplers' || c.toPort === 'objects' || c.toPort === 'in')));
        if (newDomainId) {
            state.connections.push({
                fromNode: coupler.id,
                fromPort: 'out',
                toNode: newDomainId,
                toPort: 'couplers'
            });
        }
        this.syncParamInStateAndModel(state, model, coupler.id, { target_domain: newDomainId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private createBardenhagenCouplerForDomain(mpmDomain: Node, model: Model): Node | null {
        const state = this.stateManager.getCurrentState();
        if (!state) return null;

        const existingCouplers = model.nodes.filter(n => n.type === 'MPMContactCoupler3D');
        const groupLetters = ['A', 'B', 'C', 'D', 'E', 'F'];
        const nextLetter = groupLetters[existingCouplers.length % groupLetters.length];
        const nextGroupTag = `Bonded Group ${nextLetter}`;
        const couplerName = `Bardenhagen Coupler ${nextLetter}`;

        const id = this.stateManager.generateUniqueNodeId('MPMContactCoupler3D');
        const inputs = this.stateManager.getDefaultInputs('MPMContactCoupler3D');
        const outputs = this.stateManager.getDefaultOutputs('MPMContactCoupler3D');
        const defaultParams = this.stateManager.getDefaultParameters('MPMContactCoupler3D') || {};

        const newCoupler: Node = {
            id,
            type: 'MPMContactCoupler3D',
            x: (mpmDomain.x || 300) - 180,
            y: (mpmDomain.y || 200) + 120 + existingCouplers.length * 90,
            inputs,
            outputs,
            parameters: {
                ...defaultParams,
                name: couplerName,
                coupler_mode: 'Bonded (Single-Velocity)',
                coupler_group_tag: nextGroupTag,
                target_domain: mpmDomain.id
            }
        };

        state.nodes.push(newCoupler);
        if (!model.nodes.some(n => n.id === newCoupler.id)) {
            model.nodes.push(newCoupler);
        }
        state.connections.push({
            fromNode: newCoupler.id,
            fromPort: 'out',
            toNode: mpmDomain.id,
            toPort: 'couplers'
        });
        // Ensure MPMDomain3D contact_method is set to Multi-Velocity (Bardenhagen) when adding a coupler
        const curCm = String(mpmDomain.parameters?.contact_method || 'Single-Velocity');
        if (!curCm.includes('Bardenhagen') && !curCm.includes('Multi-Velocity')) {
            this.syncParamInStateAndModel(state, model, mpmDomain.id, {
                contact_method: 'Multi-Velocity (Bardenhagen)'
            });
        }
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
        return newCoupler;
    }

    private assignMPMObjectVelocityGroup(body: Node, selection: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        // Find the target MPMDomain3D in this model
        const mpmDomain = model.nodes.find(n => n.type === 'MPMDomain3D' || n.type === 'MarineHarbourDomain');

        if (selection === '__create_coupler__') {
            if (mpmDomain) {
                const newCoupler = this.createBardenhagenCouplerForDomain(mpmDomain, model);
                if (newCoupler) {
                    this.assignMPMObjectVelocityGroup(body, `coupler:${newCoupler.id}`, model);
                }
            }
            return;
        }

        // Remove any existing connection from body to any MPMContactCoupler3D
        const couplerIds = new Set(model.nodes.filter(n => n.type === 'MPMContactCoupler3D').map(n => n.id));
        state.connections = state.connections.filter(c => !(c.fromNode === body.id && couplerIds.has(c.toNode)));

        if (selection.startsWith('coupler:')) {
            const couplerId = selection.substring('coupler:'.length);
            const couplerNode = model.nodes.find(n => n.id === couplerId);
            if (couplerNode) {
                state.connections.push({
                    fromNode: body.id,
                    fromPort: 'out',
                    toNode: couplerNode.id,
                    toPort: 'objects'
                });
                const isIndep = String(couplerNode.parameters?.coupler_mode || '').includes('Independent');
                const tag = isIndep ? 'Independent (Auto)' : String(couplerNode.parameters?.coupler_group_tag || 'Bonded Group A');
                this.syncParamInStateAndModel(state, model, body.id, { velocity_group: tag });
            }
        } else if (selection.startsWith('vg:')) {
            const vg = selection.substring('vg:'.length);
            this.syncParamInStateAndModel(state, model, body.id, { velocity_group: vg });
            // Ensure body remains directly connected to MPMDomain3D if not already
            if (mpmDomain && !state.connections.some(c => c.fromNode === body.id && c.toNode === mpmDomain.id)) {
                state.connections.push({
                    fromNode: body.id,
                    fromPort: 'out',
                    toNode: mpmDomain.id,
                    toPort: 'objects'
                });
                this.syncParamInStateAndModel(state, model, body.id, { target_domain: mpmDomain.id });
            }
        }

        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignWaterToSolver(solver: Node, waterMatId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !((c.toNode === solver.id || c.fromNode === solver.id) && (c.toPort === 'water' || c.fromPort === 'water' || c.toPort === 'seawater' || c.fromPort === 'seawater')));
        if (waterMatId) {
            state.connections.push({
                fromNode: waterMatId,
                fromPort: 'out',
                toNode: solver.id,
                toPort: 'water'
            });
        }
        this.syncParamInStateAndModel(state, model, solver.id, { seawater_material: waterMatId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignSeabedToSolver(solver: Node, seabedMatId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !((c.toNode === solver.id || c.fromNode === solver.id) && (c.toPort === 'seabed' || c.fromPort === 'seabed')));
        if (seabedMatId) {
            state.connections.push({
                fromNode: seabedMatId,
                fromPort: 'out',
                toNode: solver.id,
                toPort: 'seabed'
            });
        }
        this.syncParamInStateAndModel(state, model, solver.id, { seabed_foundation: seabedMatId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignWaterTargetDomain(waterMat: Node, targetSolverId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !((c.fromNode === waterMat.id || c.toNode === waterMat.id) && (c.toPort === 'water' || c.fromPort === 'water' || c.toPort === 'seawater' || c.fromPort === 'seawater')));
        if (targetSolverId) {
            state.connections.push({
                fromNode: waterMat.id,
                fromPort: 'out',
                toNode: targetSolverId,
                toPort: 'water'
            });
            this.syncParamInStateAndModel(state, model, targetSolverId, { seawater_material: waterMat.id });
        }
        this.syncParamInStateAndModel(state, model, waterMat.id, { water_target: targetSolverId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignSeabedTargetDomain(seabedMat: Node, targetSolverId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !((c.fromNode === seabedMat.id || c.toNode === seabedMat.id) && (c.toPort === 'seabed' || c.fromPort === 'seabed')));
        if (targetSolverId) {
            state.connections.push({
                fromNode: seabedMat.id,
                fromPort: 'out',
                toNode: targetSolverId,
                toPort: 'seabed'
            });
            this.syncParamInStateAndModel(state, model, targetSolverId, { seabed_foundation: seabedMat.id });
        }
        this.syncParamInStateAndModel(state, model, seabedMat.id, { seabed_target: targetSolverId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignObjectMaterial(body: Node, newMatId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        if (body.type === 'MarineHarbourDomain') {
            const matNode = model.nodes.find(n => n.id === newMatId);
            const isWater = matNode && (isWaterMaterialNode(matNode) || isWaterMaterialModel(matNode.parameters?.material_model));
            const isAir = matNode && (isAirMaterialNode(matNode) || isIdealGasAirMaterial(matNode.parameters?.material_model));
            if (isWater) {
                this.assignWaterToSolver(body, newMatId, model);
                return;
            } else if (isAir) {
                this.assignAirTargetDomain(matNode!, body.id, model);
                return;
            } else {
                this.assignSeabedToSolver(body, newMatId, model);
                return;
            }
        }

        state.connections = state.connections.filter(c => !((c.toNode === body.id || c.fromNode === body.id) && (c.toPort === 'material' || c.fromPort === 'material' || c.toPort === 'mat' || c.fromPort === 'mat')));
        if (newMatId) {
            state.connections.push({
                fromNode: newMatId,
                fromPort: 'out',
                toNode: body.id,
                toPort: 'material'
            });
        }
        this.syncParamInStateAndModel(state, model, body.id, { material: newMatId });
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private assignSTLToObject(body: Node, newStlId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !(c.toNode === body.id && c.toPort === 'stl'));
        if (newStlId) {
            state.connections.push({
                fromNode: newStlId,
                fromPort: 'stl',
                toNode: body.id,
                toPort: 'stl'
            });
            const stlNode = model.nodes.find(n => n.id === newStlId);
            const stlFile = stlNode?.parameters?.file_path || stlNode?.parameters?.stl_file || '';
            if (body.type === 'FEMObject3D') {
                const curTopo = body.parameters?.element_topology;
                const keepTopo = curTopo && curTopo !== 'Hex8' && curTopo !== 'Hex8_SRI' && curTopo !== 'Hex8_FullGauss8';
                this.syncParamInStateAndModel(state, model, body.id, {
                    shape_type: 'STL',
                    mesh_source: 'STL File',
                    ...(keepTopo ? {} : { element_topology: 'Tet4_ANP' }),
                    ...(stlFile ? { stl_file: stlFile } : {})
                });
            }
        }
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    public toggle3DObjectVisibility(node: Node, isVisible: boolean, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        // 1. Determine updates for the target node itself
        const nodeUpdates: Record<string, any> = {
            visible: isVisible,
            hidden: !isVisible
        };

        const myType = node.type as string;
        const isMPM = myType === 'MPMObject3D' || myType === 'MPMObject2D';
        const isMPMDomain = myType === 'MPMDomain3D' || myType === 'MPMDomain2D';
        const isFEMSolid = myType === 'FEMObject3D' || myType === 'LSDynaImporter3D';
        const isFEMBeam = myType === 'FEMBeam3D' || myType === 'FEMRebar3D' || myType === 'StructuralObject3D';
        const isFEMDomain = myType === 'FEMDomain3D' || myType === 'FEMDomain2D';
        const isFEM = isFEMSolid || isFEMBeam || isFEMDomain;
        const isSTL = myType === 'STLGeometry' || myType === 'STLGeometry3D' || myType === 'CADImporter3D' || myType === 'CADDomain3D' || myType === 'PrimitiveGeometry3D';
        const isObstacle = myType === 'Obstacle3D' || myType === 'ImmersedObstacle' || myType === 'Obstacle' || myType === 'ObstacleDomain3D' || myType === 'CSGObstacle3D' || myType === 'ObstacleBox3D' || myType === 'ObstacleCylinder3D' || myType === 'ObstacleSphere3D';
        const isCharge = myType === 'Charge3D' || myType === 'Charge2D' || myType === 'ExplosiveMaterial';
        const isDetonator = myType === 'DetonatorLocation3D' || myType === 'DetonatorLocation' || myType === 'TriggerLocation3D' || myType === 'TriggerLocation' || myType === 'DetonatorPoint3D' || myType === 'DetonatorLine3D' || myType === 'DetonatorPlane3D' || myType === 'Detonator';
        const isGauges = myType === 'VirtualGauges' || myType === 'VirtualGauges3D' || myType === 'VirtualGaugeProbe3D' || myType === 'VirtualGauge' || myType === 'VirtualGaugeArray';
        const isGrid = isDomainMesh3DNode(myType) || myType === 'DomainMesh' || isDomainMesh2DNode(myType);
        const isCFD = myType === 'CFDSolver3D' || myType === 'CFDSolver2D' || myType === 'CFDSolver1D';
        const isHarbour = myType === 'MarineHarbourDomain';

        if (isMPM || isMPMDomain) {
            nodeUpdates.showMPMParticles = isVisible;
            if (isMPM && (!!node.parameters?.stl_file || node.parameters?.shape_type === 'STL')) {
                nodeUpdates.show_stl = isVisible;
            }
        } else if (isFEMSolid || isFEMDomain) {
            nodeUpdates.showFEMMesh = isVisible;
            if (myType === 'LSDynaImporter3D' || isFEMDomain) {
                nodeUpdates.showBeams = isVisible;
                nodeUpdates.showRebar = isVisible;
            }
            if (Array.isArray(node.parameters?.fem_parts)) {
                nodeUpdates.fem_parts = node.parameters.fem_parts.map((p: any) => ({ ...p, visible: isVisible }));
            }
            if (node.parameters?.fem_setup && Array.isArray(node.parameters.fem_setup.parts)) {
                const updatedSetup = JSON.parse(JSON.stringify(node.parameters.fem_setup));
                for (const p of updatedSetup.parts) {
                    if (isFEMDomain || p.node_id === node.id || !p.node_id) {
                        p.visible = isVisible;
                    }
                }
                nodeUpdates.fem_setup = updatedSetup;
            }
        } else if (isFEMBeam) {
            nodeUpdates.showBeams = isVisible;
            nodeUpdates.showRebar = isVisible;
        } else if (isSTL) {
            nodeUpdates.show_stl = isVisible;
        } else if (isObstacle) {
            nodeUpdates.show_obstacles = isVisible;
        } else if (isCharge) {
            nodeUpdates.show_charge = isVisible;
        } else if (isDetonator) {
            nodeUpdates.show_detonators = isVisible;
            nodeUpdates.show_detonator = isVisible;
        } else if (isGauges) {
            nodeUpdates.show_gauges = isVisible;
            if (Array.isArray(node.parameters?.gauges)) {
                nodeUpdates.gauges = node.parameters.gauges.map((g: any) => ({
                    ...g,
                    visible: isVisible,
                    hidden: !isVisible,
                    plot: isVisible
                }));
            }
        } else if (isGrid) {
            nodeUpdates.show_grid = isVisible;
            nodeUpdates.show_grid_box = isVisible;
            if (Array.isArray(node.parameters?.slices)) {
                nodeUpdates.slices = node.parameters.slices.map((s: any) => ({ ...s, enabled: isVisible }));
            }
        } else if (isCFD) {
            nodeUpdates.show_slices = isVisible;
            if (Array.isArray(node.parameters?.slices)) {
                nodeUpdates.slices = node.parameters.slices.map((s: any) => ({ ...s, enabled: isVisible }));
            }
        } else if (isHarbour) {
            nodeUpdates.show_water_sleeve = isVisible;
            nodeUpdates.show_soil_mpm = isVisible;
        }

        this.stateManager.updateNodeParametersInPlace(node.id, nodeUpdates);

        // 2. If toggling a domain container node (MPMDomain3D, FEMDomain3D, CFDSolver3D), propagate to its child objects
        const affectedFEMNodeIds: string[] = [];
        if (isFEM) affectedFEMNodeIds.push(node.id);

        if (isMPMDomain) {
            for (const n of model.nodes) {
                if (n.type === 'MPMObject3D' || n.type === 'MPMObject2D') {
                    const hasStlChild = !!n.parameters?.stl_file || n.parameters?.shape_type === 'STL';
                    const stlChildVis = hasStlChild && n.parameters?.show_stl !== false;
                    const childNodeVis = isVisible ? true : stlChildVis;
                    this.stateManager.updateNodeParametersInPlace(n.id, {
                        visible: childNodeVis,
                        hidden: !childNodeVis,
                        showMPMParticles: isVisible
                    });
                }
            }
        } else if (isFEMDomain) {
            for (const n of model.nodes) {
                if (['FEMObject3D', 'LSDynaImporter3D', 'FEMBeam3D', 'FEMRebar3D', 'StructuralObject3D'].includes(n.type as string)) {
                    affectedFEMNodeIds.push(n.id);
                    const childUpd: Record<string, any> = {
                        visible: isVisible,
                        hidden: !isVisible
                    };
                    if ((n.type as string) === 'FEMBeam3D' || (n.type as string) === 'FEMRebar3D' || (n.type as string) === 'StructuralObject3D') {
                        childUpd.showBeams = isVisible;
                        childUpd.showRebar = isVisible;
                    } else {
                        childUpd.showFEMMesh = isVisible;
                        if (n.type === 'LSDynaImporter3D') {
                            childUpd.showBeams = isVisible;
                            childUpd.showRebar = isVisible;
                        }
                    }
                    if (Array.isArray(n.parameters?.fem_parts)) {
                        childUpd.fem_parts = n.parameters.fem_parts.map((p: any) => ({ ...p, visible: isVisible }));
                    }
                    this.stateManager.updateNodeParametersInPlace(n.id, childUpd);
                }
            }
        } else if (isFEMSolid || isFEMBeam) {
            // Also sync fem_setup.parts on any FEMDomain3D / LSDynaImporter3D node in the model
            for (const domNode of model.nodes) {
                if (domNode.parameters?.fem_setup && Array.isArray(domNode.parameters.fem_setup.parts)) {
                    const updatedSetup = JSON.parse(JSON.stringify(domNode.parameters.fem_setup));
                    let changed = false;
                    for (const p of updatedSetup.parts) {
                        if (p.node_id === node.id) {
                            p.visible = isVisible;
                            changed = true;
                        }
                    }
                    if (changed) {
                        this.stateManager.updateNodeParametersInPlace(domNode.id, { fem_setup: updatedSetup });
                    }
                }
            }
        }

        // 3. Synchronize Telemetry3DViewport layer flags and FEM part visibility overrides
        const vpNodes = model.nodes.filter(n => n.type === 'Telemetry3DViewport' || n.parameters?.fem_part_visibility);
        const isNodeVisHelper = (n: Node) => n.parameters?.visible !== false && !n.parameters?.hidden;

        for (const vp of vpNodes) {
            const vpUpdates: Record<string, any> = {};

            if (affectedFEMNodeIds.length > 0) {
                const curVis = { ...(vp.parameters?.fem_part_visibility || {}) };
                for (const tId of affectedFEMNodeIds) {
                    curVis[tId] = isVisible;
                    curVis[`${tId}_solids`] = isVisible;
                    curVis[`${tId}_beams`] = isVisible;
                    for (const k of Object.keys(curVis)) {
                        if (k.startsWith(`${tId}_`)) {
                            curVis[k] = isVisible;
                        }
                    }
                }
                vpUpdates.fem_part_visibility = curVis;
            }

            if (isMPM || isMPMDomain || isHarbour) {
                if (isVisible) {
                    vpUpdates.showMPMParticles = true;
                    if (isMPM && (!!node.parameters?.stl_file || node.parameters?.shape_type === 'STL')) {
                        vpUpdates.show_stl = true;
                    }
                } else {
                    const mpmObjs = model.nodes.filter(n => n.type === 'MPMObject3D' || n.type === 'MPMObject2D' || n.type === 'MarineHarbourDomain');
                    const anyMpmVis = mpmObjs.some(n => isNodeVisHelper(n) && n.parameters?.showMPMParticles !== false);
                    if (isMPMDomain || !anyMpmVis) {
                        vpUpdates.showMPMParticles = false;
                    }
                }
            }

            if (isFEMSolid || isFEMDomain) {
                if (isVisible) {
                    vpUpdates.showFEMMesh = true;
                    if (myType === 'LSDynaImporter3D' || isFEMDomain) {
                        vpUpdates.showBeams = true;
                        vpUpdates.showRebar = true;
                    }
                } else {
                    const femSolids = model.nodes.filter(n => n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D');
                    if (isFEMDomain || femSolids.every(n => !isNodeVisHelper(n))) {
                        vpUpdates.showFEMMesh = false;
                    }
                    if (isFEMDomain) {
                        vpUpdates.showBeams = false;
                        vpUpdates.showRebar = false;
                    }
                }
            }

            if (isFEMBeam) {
                if (isVisible) {
                    vpUpdates.showBeams = true;
                    vpUpdates.showRebar = true;
                } else {
                    const beamObjs = model.nodes.filter(n => ['FEMBeam3D', 'FEMRebar3D', 'StructuralObject3D'].includes(n.type as string));
                    if (beamObjs.every(n => !isNodeVisHelper(n))) {
                        vpUpdates.showBeams = false;
                        vpUpdates.showRebar = false;
                    }
                }
            }

            if (isSTL) {
                if (isVisible) {
                    vpUpdates.show_stl = true;
                } else {
                    const stlObjs = model.nodes.filter(n => ['STLGeometry', 'STLGeometry3D', 'CADImporter3D', 'CADDomain3D', 'PrimitiveGeometry3D'].includes(n.type as string));
                    if (stlObjs.every(n => !isNodeVisHelper(n))) {
                        vpUpdates.show_stl = false;
                    }
                }
            }

            if (isObstacle) {
                if (isVisible) {
                    vpUpdates.show_obstacles = true;
                } else {
                    const obsObjs = model.nodes.filter(n => ['Obstacle3D', 'ImmersedObstacle', 'Obstacle', 'ObstacleDomain3D', 'CSGObstacle3D', 'ObstacleBox3D', 'ObstacleCylinder3D', 'ObstacleSphere3D'].includes(n.type as string));
                    if (obsObjs.every(n => !isNodeVisHelper(n))) {
                        vpUpdates.show_obstacles = false;
                    }
                }
            }

            if (isCharge) {
                vpUpdates.show_charge = isVisible;
            }

            if (isDetonator) {
                if (isVisible) {
                    vpUpdates.show_detonators = true;
                    vpUpdates.show_detonator = true;
                } else {
                    const detObjs = model.nodes.filter(n => ['DetonatorLocation3D', 'DetonatorLocation', 'TriggerLocation3D', 'TriggerLocation', 'DetonatorPoint3D', 'DetonatorLine3D', 'DetonatorPlane3D', 'Detonator'].includes(n.type as string));
                    if (detObjs.every(n => !isNodeVisHelper(n))) {
                        vpUpdates.show_detonators = false;
                        vpUpdates.show_detonator = false;
                    }
                }
            }

            if (isGauges) {
                vpUpdates.show_gauges = isVisible;
            }

            if (isGrid) {
                vpUpdates.show_grid = isVisible;
                vpUpdates.show_grid_user_enabled = isVisible;
                vpUpdates.show_grid_box = isVisible;
                vpUpdates.show_grid_box_user_enabled = isVisible;
                if (Array.isArray(nodeUpdates.slices)) {
                    vpUpdates.slices = nodeUpdates.slices;
                    vpUpdates.show_slices = isVisible;
                    (window as any).transportController?.onSliceConfigChange?.(nodeUpdates.slices);
                }
            }

            if (isCFD) {
                vpUpdates.show_slices = isVisible;
                if (Array.isArray(vp.parameters?.slices)) {
                    const updatedSlices = vp.parameters.slices.map((s: any) => ({ ...s, enabled: isVisible }));
                    vpUpdates.slices = updatedSlices;
                    (window as any).transportController?.onSliceConfigChange?.(updatedSlices);
                }
                for (const meshNode of model.nodes.filter(n => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh')) {
                    if (Array.isArray(meshNode.parameters?.slices)) {
                        const updatedMeshSlices = meshNode.parameters.slices.map((s: any) => ({ ...s, enabled: isVisible }));
                        this.stateManager.updateNodeParametersInPlace(meshNode.id, { slices: updatedMeshSlices });
                        vpUpdates.slices = updatedMeshSlices;
                        (window as any).transportController?.onSliceConfigChange?.(updatedMeshSlices);
                    }
                }
            }

            if (Object.keys(vpUpdates).length > 0) {
                this.stateManager.updateNodeParametersInPlace(vp.id, vpUpdates);
            }
        }

        const tc = (window as any).transportController;
        if (tc) {
            tc.syncStateFromViewport?.();
            tc.requestTabRender?.();
        }

        // 4. Re-render pipeline browser to keep all eye toggles visually synchronized
        this.render({ scrollSelectedIntoView: false });
    }

    private assignSTLToTarget(stlNode: Node, newTargetId: string, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        state.connections = state.connections.filter(c => !(c.fromNode === stlNode.id && c.toPort === 'stl'));
        if (newTargetId) {
            state.connections.push({
                fromNode: stlNode.id,
                fromPort: 'stl',
                toNode: newTargetId,
                toPort: 'stl'
            });
            const targetNode = model.nodes.find(n => n.id === newTargetId);
            const stlFile = stlNode.parameters?.file_path || stlNode.parameters?.stl_file || '';
            if (targetNode && targetNode.type === 'FEMObject3D') {
                const curTopo = targetNode.parameters?.element_topology;
                const keepTopo = (curTopo && curTopo !== 'Hex8') ? curTopo : 'Tet4_ANP';
                this.syncParamInStateAndModel(state, model, targetNode.id, {
                    shape_type: 'STL',
                    mesh_source: 'STL File',
                    element_topology: keepTopo,
                    ...(stlFile ? { stl_file: stlFile } : {})
                });
            }
        }
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.stateManager.pushState(state);
        this.render();
    }

    private handleSelectionChange(nodeId: string | null, sliceIdx: number | null, gaugeIdx: number | null): void {
        if (!nodeId) {
            this.updateSelectionHighlight();
            return;
        }

        const models = this.stateManager.getWorkspaceModels();
        const owningModel = models.find(m => m.nodes.some(n => n.id === nodeId));
        const node = owningModel?.nodes.find(n => n.id === nodeId);

        let needsRerender = false;

        if (owningModel) {
            // Auto-expand pipeline group if collapsed
            const groups = this.buildPipelineGroups(models);
            const group = groups.find(g => g.models.some(m => m.id === owningModel.id));
            if (group && this.collapsedPipelineGroups.has(group.id)) {
                this.collapsedPipelineGroups.delete(group.id);
                needsRerender = true;
            }

            // Auto-expand model if collapsed
            if (this.collapsedModels.has(owningModel.id)) {
                this.collapsedModels.delete(owningModel.id);
                needsRerender = true;
            }

            // Auto-expand category if collapsed
            if (node) {
                const cat = CATEGORIES.find(c => isNodeTypeInCategory(c.id, c.types, node.type));
                if (cat && this.collapsedCategories.has(cat.id)) {
                    this.collapsedCategories.delete(cat.id);
                    needsRerender = true;
                } else if (!cat && this.collapsedCategories.has('other')) {
                    this.collapsedCategories.delete('other');
                    needsRerender = true;
                }
            }
        }

        if (needsRerender) {
            this.saveSettings();
            this.render({ scrollSelectedIntoView: true });
        } else {
            this.updateSelectionHighlight(true);
        }
    }

    private updateSelectionHighlight(scrollIntoViewIfOutOfSight: boolean = false): void {
        const selectedId = this.stateManager.selectedNodeId;
        const selectedSliceIdx = this.stateManager.getSelectedSliceIndex();
        const selectedGaugeIdx = this.selectedGaugeIndex;

        let activeSelectedEl: HTMLElement | null = null;

        const allItems = this.rootElement.querySelectorAll('.pipeline-node-item');
        allItems.forEach(el => {
            const hEl = el as HTMLElement;
            const nodeId = hEl.dataset.nodeId;
            const sliceIdx = hEl.dataset.sliceIndex;
            const gaugeIdx = hEl.dataset.gaugeIndex;
            const childId = hEl.dataset.childId;

            let isMatch = false;
            if (sliceIdx !== undefined) {
                if (nodeId === selectedId && selectedSliceIdx !== null && String(selectedSliceIdx) === sliceIdx) {
                    isMatch = true;
                }
            } else if (gaugeIdx !== undefined) {
                if (nodeId === selectedId && selectedGaugeIdx !== null && String(selectedGaugeIdx) === gaugeIdx) {
                    isMatch = true;
                }
            } else if (childId !== undefined) {
                if (nodeId === selectedId && this.selectedChildId !== null && this.selectedChildId === childId) {
                    isMatch = true;
                }
            } else {
                if (nodeId === selectedId && selectedSliceIdx === null && this.selectedChildId === null) {
                    isMatch = true;
                }
            }

            if (isMatch) {
                hEl.classList.add('selected');
                activeSelectedEl = hEl;
            } else {
                hEl.classList.remove('selected');
            }
        });

        // Synchronize entry containers and wiring rows
        const allEntries = this.rootElement.querySelectorAll('.pipeline-node-entry');
        allEntries.forEach(el => {
            const hEl = el as HTMLElement;
            const nodeId = hEl.dataset.nodeId;
            const isMatch = nodeId === selectedId && selectedSliceIdx === null;
            if (isMatch) {
                hEl.classList.add('selected');
            } else {
                hEl.classList.remove('selected');
            }
        });

        const allWiringRows = this.rootElement.querySelectorAll('.pipeline-wiring-row');
        allWiringRows.forEach(el => {
            const hEl = el as HTMLElement;
            const nodeId = hEl.dataset.nodeId;
            const isMatch = nodeId === selectedId && selectedSliceIdx === null;
            if (isMatch) {
                hEl.classList.add('selected');
                if (this.wiringViewMode === 'FOCUS') {
                    hEl.classList.remove('wiring-collapsed');
                }
            } else {
                hEl.classList.remove('selected');
                if (this.wiringViewMode === 'FOCUS') {
                    hEl.classList.add('wiring-collapsed');
                }
            }
        });

        if (scrollIntoViewIfOutOfSight && activeSelectedEl) {
            this.ensureElementInView(activeSelectedEl);
        }
    }

    private ensureElementInView(el: HTMLElement, smooth: boolean = true): void {
        const treeContainer = this.rootElement.querySelector('.pipeline-tree-container') as HTMLElement;
        if (!treeContainer || !el) return;

        const containerRect = treeContainer.getBoundingClientRect();
        const itemRect = el.getBoundingClientRect();

        const isAbove = itemRect.top < containerRect.top;
        const isBelow = itemRect.bottom > containerRect.bottom;

        if (isAbove || isBelow) {
            el.scrollIntoView({
                block: 'nearest',
                behavior: smooth ? 'smooth' : 'auto'
            });
        }
    }

    private deleteNode(model: Model, nodeId: string): void {
        const state = this.stateManager.getCurrentState();
        if (state) {
            state.nodes = state.nodes.filter(n => n.id !== nodeId);
            state.connections = state.connections.filter(c => c.fromNode !== nodeId && c.toNode !== nodeId);
            this.stateManager.selectNode(model.id, null);
            this.stateManager.pushState(state);
            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        }
    }

    private showAddEntityMenu(e: MouseEvent, model: Model): void {
        const existingMenu = document.querySelector('.pipeline-context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'pipeline-context-menu';
        menu.style.left = `${e.clientX}px`;
        menu.style.top = `${e.clientY}px`;

        const title = document.createElement('div');
        title.className = 'context-menu-title';
        title.textContent = 'Add Item to Active Model';
        menu.appendChild(title);

        // Dedicated Slices & Cross-Sections in Add Menu
        const sliceCat = document.createElement('div');
        sliceCat.className = 'context-menu-cat';
        sliceCat.textContent = '🥞 Slices & Cross-Sections';
        menu.appendChild(sliceCat);

        [
            { label: '+ Add X-Normal Slice Plane', plane: 'yz' as const },
            { label: '+ Add Y-Normal Slice Plane', plane: 'xz' as const },
            { label: '+ Add Z-Normal Slice Plane', plane: 'xy' as const }
        ].forEach(spec => {
            const item = document.createElement('div');
            item.className = 'context-menu-item';
            item.textContent = spec.label;
            item.addEventListener('click', () => {
                menu.remove();
                let targetDomain = model.nodes.find(n => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh' || isDomainMesh2DNode(n.type)) ||
                                   model.nodes.find(n => ['CFDSolver3D', 'MPMDomain3D', 'FEMDomain3D', 'Telemetry3DViewport'].includes(n.type));
                if (!targetDomain) {
                    this.addNodeToModel(model, 'DomainMesh3D');
                    const updatedState = this.stateManager.getCurrentState();
                    targetDomain = updatedState?.nodes.find(n => isDomainMesh3DNode(n.type));
                }
                if (targetDomain) {
                    this.addNewSliceToDomain(targetDomain, model, spec.plane);
                }
            });
            menu.appendChild(item);
        });

        // Dedicated Sensor / Gauge Probe in Add Menu
        const sensorCat = document.createElement('div');
        sensorCat.className = 'context-menu-cat';
        sensorCat.textContent = '⏱️ Sensors & Virtual Probes';
        menu.appendChild(sensorCat);

        const gaugeItem = document.createElement('div');
        gaugeItem.className = 'context-menu-item';
        gaugeItem.textContent = '+ Add Virtual Gauge Probe';
        gaugeItem.addEventListener('click', () => {
            menu.remove();
            let vgNode = model.nodes.find(n => n.type === 'VirtualGauges' || n.type === 'VirtualGauges3D');
            if (!vgNode) {
                this.addNodeToModel(model, 'VirtualGauges');
                const updatedState = this.stateManager.getCurrentState();
                vgNode = updatedState?.nodes.find(n => n.type === 'VirtualGauges' || n.type === 'VirtualGauges3D');
            }
            if (vgNode) {
                this.addNewGaugeToNode(vgNode, model);
            }
        });
        menu.appendChild(gaugeItem);

        CATEGORIES.forEach(cat => {
            const catHeader = document.createElement('div');
            catHeader.className = 'context-menu-cat';
            catHeader.textContent = `${cat.icon} ${cat.label}`;
            menu.appendChild(catHeader);

            cat.types.forEach(type => {
                const item = document.createElement('div');
                item.className = 'context-menu-item';
                item.textContent = this.getNodeTypeFriendlyName(type);
                item.addEventListener('click', () => {
                    this.addNodeToModel(model, type);
                    menu.remove();
                });
                menu.appendChild(item);
            });
        });

        document.body.appendChild(menu);

        const closeHandler = (ev: MouseEvent) => {
            if (!menu.contains(ev.target as HTMLElement)) {
                menu.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private showAddCategoryItemMenu(e: MouseEvent, cat: EntityCategory, model: Model): void {
        const existingMenu = document.querySelector('.pipeline-context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'pipeline-context-menu';
        menu.style.left = `${e.clientX}px`;
        menu.style.top = `${e.clientY}px`;

        const title = document.createElement('div');
        title.className = 'context-menu-title';
        title.textContent = `Add ${cat.label} Item`;
        menu.appendChild(title);

        if (cat.id === 'domain_mesh') {
            // Slices for Domain Meshes
            [
                { label: '🥞 + Add X-Normal Slice Plane', plane: 'yz' as const },
                { label: '🥞 + Add Y-Normal Slice Plane', plane: 'xz' as const },
                { label: '🥞 + Add Z-Normal Slice Plane', plane: 'xy' as const }
            ].forEach(spec => {
                const item = document.createElement('div');
                item.className = 'context-menu-item';
                item.textContent = spec.label;
                item.addEventListener('click', () => {
                    menu.remove();
                    let targetDomain = model.nodes.find(n => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh' || isDomainMesh2DNode(n.type)) ||
                                       model.nodes.find(n => ['CFDSolver3D', 'MPMDomain3D', 'FEMDomain3D', 'Telemetry3DViewport'].includes(n.type));
                    if (!targetDomain) {
                        this.addNodeToModel(model, 'DomainMesh3D');
                        const updatedState = this.stateManager.getCurrentState();
                        targetDomain = updatedState?.nodes.find(n => isDomainMesh3DNode(n.type));
                    }
                    if (targetDomain) {
                        this.addNewSliceToDomain(targetDomain, model, spec.plane);
                    }
                });
                menu.appendChild(item);
            });
        }

        if (cat.id === 'sinks') {
            // Quick Gauge Probe in Sinks
            const gaugeCatItem = document.createElement('div');
            gaugeCatItem.className = 'context-menu-item';
            gaugeCatItem.textContent = '⏱️ + Add Virtual Gauge Probe';
            gaugeCatItem.addEventListener('click', () => {
                menu.remove();
                let vgNode = model.nodes.find(n => n.type === 'VirtualGauges' || n.type === 'VirtualGauges3D');
                if (!vgNode) {
                    this.addNodeToModel(model, 'VirtualGauges');
                    const updatedState = this.stateManager.getCurrentState();
                    vgNode = updatedState?.nodes.find(n => n.type === 'VirtualGauges' || n.type === 'VirtualGauges3D');
                }
                if (vgNode) {
                    this.addNewGaugeToNode(vgNode, model);
                }
            });
            menu.appendChild(gaugeCatItem);
        }

        cat.types.forEach(type => {
            const item = document.createElement('div');
            item.className = 'context-menu-item';
            item.textContent = `➕ ${this.getNodeTypeFriendlyName(type)}`;
            item.addEventListener('click', () => {
                this.addNodeToModel(model, type);
                menu.remove();
            });
            menu.appendChild(item);
        });

        document.body.appendChild(menu);

        const closeHandler = (ev: MouseEvent) => {
            if (!menu.contains(ev.target as HTMLElement)) {
                menu.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private getNodeTypeFriendlyName(type: string): string {
        switch (type) {
            case 'DomainMesh': return 'Domain Mesh (1D)';
            case 'DomainMesh2D': return 'Domain Mesh 2D (Dense)';
            case 'SparseDomainMesh2D': return 'Sparse Domain Mesh 2D (8² Block-Tile)';
            case 'DomainMesh3D': return 'Domain Mesh 3D (Dense)';
            case 'SparseDomainMesh3D': return 'Sparse Domain Mesh 3D (8³ Block-Tile)';
            case 'Material': return 'Material & EOS';
            case 'Charge1D': return 'Charge 1D';
            case 'Charge2D': return 'Charge 2D';
            case 'Charge3D': return 'Charge 3D';
            case 'TriggerLocation':
            case 'DetonatorLocation': return 'Detonator Location (2D)';
            case 'TriggerLocation3D':
            case 'DetonatorLocation3D': return 'Detonator Location 3D';
            case 'CFDSolver': return 'CFD Solver (1D)';
            case 'CFDSolver2D': return 'CFD Solver 2D';
            case 'CFDSolver3D': return 'CFD Solver 3D';
            case 'MPMDomain2D': return 'MPM Domain 2D';
            case 'MPMDomain3D': return 'MPM Domain 3D';
            case 'SPHDomain3D': return 'γ-SPH Domain 3D (Meshless ALE)';
            case 'FEMDomain3D': return '3D Explicit FEM Solver Domain';
            case 'STLGeometry': return 'STL Geometry 3D (CAD Surface)';
            case 'PrimitiveGeometry3D': return 'Primitive Geometry 3D (CSG)';
            case 'Obstacle3D': return '3D CSG Obstacle (Immersed Boundary)';
            case 'Obstacle': return '2D Rigid Obstacle';
            case 'MPMObject2D': return 'MPM Object 2D (Primitive)';
            case 'MPMObject3D': return 'MPM Object 3D (Box/Sphere/STL)';
            case 'SPHObject3D': return 'γ-SPH Object 3D (Box/Sphere/STL)';
            case 'FEMObject3D': return '3D FEM Structural Body';
            case 'FEMBeam3D': return '3D FEM Beam Framework';
            case 'FEMRebar3D': return '3D FEM Rebar Reinforcement';
            case 'LSDynaImporter3D': return 'LS-DYNA Keyword Deck (*.k)';
            case 'FSICoupler2D': return 'FSI Coupler 2D (CFD-MPM)';
            case 'FSICoupler3D': return 'FSI Coupler 3D (CFD-MPM)';
            case 'FEMFSICoupler3D': return 'FEM-CFD FSI Coupler 3D';
            case 'RemapNode': return 'Remapper (1D Baseline)';
            case 'Remap1DTo2DNode': return 'Remapper (1D ➔ 2D)';
            case 'Remap1DTo3DNode': return 'Remapper (1D ➔ 3D)';
            case 'Remap2DTo3DNode': return 'Remapper (2D ➔ 3D)';
            case 'Remap3DTo3DNode': return 'Remapper (3D ➔ 3D)';
            case 'ThePainter': return 'Initializer (The Painter)';
            case 'Telemetry3DViewport': return 'Telemetry - 3D Viewport';
            case 'TelemetryContour': return 'Telemetry - Contour (2D)';
            case 'TelemetryGraph': return 'Telemetry - Graph';
            case 'TelemetryText': return 'Telemetry - Text';
            case 'VirtualGauges': return 'Virtual Gauges';
            case 'VTKOutput': return 'VTK Output Controls';
            case 'HardwareConfig': return 'Hardware Configuration';
            default: return type;
        }
    }

    private showPipelineGroupContextMenu(e: MouseEvent, group: PipelineHierarchyGroup): void {
        const existingMenu = document.querySelector('.pipeline-context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'pipeline-context-menu';
        menu.style.left = `${e.clientX}px`;
        menu.style.top = `${e.clientY}px`;

        const title = document.createElement('div');
        title.className = 'context-menu-title';
        title.textContent = `${group.name} (Pipeline)`;
        menu.appendChild(title);

        const statuses = group.models.map(m => this.stateManager.getModelStatus(m.id));
        const anyRunning = statuses.some(s => s === 'RUNNING');
        const anyActive = statuses.some(s => s === 'RUNNING' || s === 'PAUSED' || s === 'INITIALIZED');
        const anyIncomplete = statuses.some(s => s === 'INCOMPLETE');

        // Run Pipeline
        const runItem = document.createElement('div');
        runItem.className = `context-menu-item${anyRunning || anyIncomplete ? ' disabled' : ''}`;
        runItem.textContent = '⛓️ Run Full Pipeline';
        runItem.addEventListener('click', () => {
            if (anyRunning || anyIncomplete) return;
            menu.remove();
            if ((window as any).executeWorkspacePipeline) {
                (window as any).executeWorkspacePipeline(group.models.map(m => m.id));
            } else if ((window as any).executeModelCommand) {
                (window as any).executeModelCommand(group.models[group.models.length - 1].id, 'EXEC_ALL', { forceFullPipeline: true });
            }
        });
        menu.appendChild(runItem);

        if (anyRunning) {
            const pauseItem = document.createElement('div');
            pauseItem.className = 'context-menu-item';
            pauseItem.textContent = '⏸ Pause Running Stage';
            pauseItem.addEventListener('click', () => {
                menu.remove();
                group.models
                    .filter(m => this.stateManager.getModelStatus(m.id) === 'RUNNING')
                    .forEach(rm => this.dispatchModelSimCommand(rm, 'PAUSE', {}, false));
            });
            menu.appendChild(pauseItem);
        }

        if (anyActive) {
            const termItem = document.createElement('div');
            termItem.className = 'context-menu-item danger';
            termItem.textContent = '⏹ Terminate Active Stages';
            termItem.addEventListener('click', () => {
                menu.remove();
                [...group.models]
                    .reverse()
                    .filter(m => {
                        const st = this.stateManager.getModelStatus(m.id);
                        return st === 'RUNNING' || st === 'PAUSED' || st === 'INITIALIZED';
                    })
                    .forEach(am => this.dispatchModelSimCommand(am, 'TERMINATE', {}, false));
            });
            menu.appendChild(termItem);
        }

        // Expand All
        const expandItem = document.createElement('div');
        expandItem.className = 'context-menu-item';
        expandItem.textContent = '▼ Expand Pipeline & Models';
        expandItem.addEventListener('click', () => {
            menu.remove();
            this.collapsedPipelineGroups.delete(group.id);
            group.models.forEach(m => this.collapsedModels.delete(m.id));
            CATEGORIES.forEach(c => this.collapsedCategories.delete(c.id));
            this.saveSettings();
            this.render();
        });
        menu.appendChild(expandItem);

        // Collapse All
        const collapseItem = document.createElement('div');
        collapseItem.className = 'context-menu-item';
        collapseItem.textContent = '▶ Collapse Pipeline';
        collapseItem.addEventListener('click', () => {
            menu.remove();
            this.collapsedPipelineGroups.add(group.id);
            this.saveSettings();
            this.render();
        });
        menu.appendChild(collapseItem);

        document.body.appendChild(menu);

        const closeHandler = (ev: MouseEvent) => {
            if (!menu.contains(ev.target as HTMLElement)) {
                menu.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private showModelContextMenu(e: MouseEvent, model: Model): void {
        const existingMenu = document.querySelector('.pipeline-context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'pipeline-context-menu';
        menu.style.left = `${e.clientX}px`;
        menu.style.top = `${e.clientY}px`;

        const title = document.createElement('div');
        title.className = 'context-menu-title';
        title.textContent = `${model.name || model.id} (Model)`;
        menu.appendChild(title);

        // Simulation Controls Section (full lifecycle parity per Directive 18)
        const allWsModels = this.stateManager.getWorkspaceModels();
        const remapInfo = this.getRemapSourceInfo(model, allWsModels);
        const status = this.stateManager.getModelStatus(model.id);
        const isUpstreamRunning = Boolean((window as any).isUpstreamAutoRunningFor?.(model.id));
        const stageExtra: Record<string, any> = remapInfo ? { skipUpstreamAutoRun: true, allowAutoRun: false } : {};
        const isActiveState = status === 'INITIALIZED' || status === 'PAUSED' || status === 'RUNNING';
        const isBusy = status === 'RUNNING' || isUpstreamRunning;
        const canContinue = status === 'PAUSED';

        const addMenuAction = (label: string, disabled: boolean, danger: boolean, onClick: () => void) => {
            const item = document.createElement('div');
            item.className = `context-menu-item${danger ? ' danger' : ''}${disabled ? ' disabled' : ''}`;
            item.textContent = label;
            item.addEventListener('click', () => {
                if (disabled) return;
                menu.remove();
                onClick();
            });
            menu.appendChild(item);
        };

        addMenuAction(
            isActiveState ? '🔄 Re-Init / Restart Stage' : '⚡ Init Stage',
            status === 'INCOMPLETE' || isUpstreamRunning,
            false,
            () => this.dispatchModelSimCommand(model, 'INIT', { ...stageExtra, forceRestart: true })
        );

        const ctxMpmDom = model.nodes.find(n => n.type === 'MPMDomain3D');
        if (ctxMpmDom) {
            addMenuAction(
                '🧊 Clone as Voxelised FEM (Pinball)',
                false,
                false,
                () => this.cloneMPMModelAsVoxelFEM(model, ctxMpmDom)
            );
        }

        if (isBusy) {
            addMenuAction(
                isUpstreamRunning ? '⏸ Pause Upstream Stage' : '⏸ Pause Stage',
                false,
                false,
                () => this.dispatchModelSimCommand(model, 'PAUSE', {}, false)
            );
        } else {
            addMenuAction(
                canContinue ? '▶ Continue Running' : (status === 'INITIALIZED' ? '▶ Run Stage' : '▶ Init & Run Stage'),
                status === 'INCOMPLETE',
                false,
                () => this.dispatchModelSimCommand(model, 'EXEC_ALL', { ...stageExtra, forceRestart: false })
            );
        }

        const stepRow = document.createElement('div');
        stepRow.className = 'context-menu-step-row';
        const stepLabel = document.createElement('span');
        stepLabel.textContent = '⏭ Step:';
        const stepBtnsWrap = document.createElement('div');
        stepBtnsWrap.className = 'context-menu-step-btns';
        [1, 10, 100, 1000].forEach(count => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'context-menu-step-btn';
            btn.textContent = String(count);
            btn.disabled = isBusy || status === 'INCOMPLETE';
            btn.title = `Step ${count} cycle${count > 1 ? 's' : ''}`;
            btn.addEventListener('click', (ev) => {
                ev.stopPropagation();
                if (btn.disabled) return;
                menu.remove();
                this.dispatchModelSimCommand(model, 'STEP', { ...stageExtra, steps: count, forceRestart: false });
            });
            stepBtnsWrap.appendChild(btn);
        });
        stepRow.appendChild(stepLabel);
        stepRow.appendChild(stepBtnsWrap);
        menu.appendChild(stepRow);

        if (isActiveState || isUpstreamRunning) {
            addMenuAction(
                isUpstreamRunning ? '⏹ Terminate Upstream Stage' : '⏹ Terminate Stage',
                false,
                true,
                () => this.dispatchModelSimCommand(model, 'TERMINATE', {}, false)
            );
        }

        const sepSim = document.createElement('div');
        sepSim.className = 'context-menu-separator';
        menu.appendChild(sepSim);

        // Rename Model
        const renameItem = document.createElement('div');
        renameItem.className = 'context-menu-item';
        renameItem.textContent = '✏ Rename Model (F2)';
        renameItem.addEventListener('click', () => {
            menu.remove();
            const modelHeaderEl = this.rootElement.querySelector(`[data-model-id="${model.id}"] .pipeline-model-name`) as HTMLElement;
            if (modelHeaderEl) {
                this.startModelRename(model, modelHeaderEl);
            }
        });
        menu.appendChild(renameItem);

        // Set Active Model
        const activeItem = document.createElement('div');
        activeItem.className = 'context-menu-item';
        activeItem.textContent = '🎯 Focus / Set Active';
        activeItem.addEventListener('click', () => {
            menu.remove();
            this.activeModelId = model.id;
            this.stateManager.setActiveModel(model.id);
            this.saveSettings();
            this.render();
        });
        menu.appendChild(activeItem);

        // Save Model
        const saveItem = document.createElement('div');
        saveItem.className = 'context-menu-item';
        saveItem.textContent = '💾 Save Model (Ctrl+S)';
        saveItem.addEventListener('click', () => {
            menu.remove();
            this.exportModel(model, false);
        });
        menu.appendChild(saveItem);

        // Save Model As
        const saveAsItem = document.createElement('div');
        saveAsItem.className = 'context-menu-item';
        saveAsItem.textContent = '📥 Save Model As...';
        saveAsItem.addEventListener('click', () => {
            menu.remove();
            this.exportModel(model, true);
        });
        menu.appendChild(saveAsItem);

        // Replace Model from File
        const openReplaceItem = document.createElement('div');
        openReplaceItem.className = 'context-menu-item';
        openReplaceItem.textContent = '📂 Open / Replace Model from File...';
        openReplaceItem.addEventListener('click', () => {
            menu.remove();
            this.activeModelId = model.id;
            this.stateManager.setActiveModel(model.id);
            this.importModel('replace_active');
        });
        menu.appendChild(openReplaceItem);

        // Import Model into Workspace
        const importWsItem = document.createElement('div');
        importWsItem.className = 'context-menu-item';
        importWsItem.textContent = '➕ Import Another Model into Workspace...';
        importWsItem.addEventListener('click', () => {
            menu.remove();
            this.importModel('add_to_workspace');
        });
        menu.appendChild(importWsItem);

        // Open from Recent Folder
        const recentFolderItem = document.createElement('div');
        recentFolderItem.className = 'context-menu-item';
        recentFolderItem.textContent = '🕒 Open from Recent Folder...';
        recentFolderItem.addEventListener('click', () => {
            menu.remove();
            const anchor = (this.rootElement.querySelector('.pipeline-header') as HTMLElement) || this.rootElement;
            showRecentFoldersQuickMenu(
                anchor,
                (folderPath) => {
                    this.activeModelId = model.id;
                    this.stateManager.setActiveModel(model.id);
                    this.importModel('replace_active', folderPath);
                },
                {
                    title: 'Open Model from Recent Folder',
                    onBrowse: () => this.importModel('replace_active')
                }
            );
        });
        menu.appendChild(recentFolderItem);

        // Expand All
        const expandAllItem = document.createElement('div');
        expandAllItem.className = 'context-menu-item';
        expandAllItem.textContent = '▼ Expand All';
        expandAllItem.addEventListener('click', () => {
            menu.remove();
            this.expandAll();
        });
        menu.appendChild(expandAllItem);

        // Collapse All
        const collapseAllItem = document.createElement('div');
        collapseAllItem.className = 'context-menu-item';
        collapseAllItem.textContent = '▶ Collapse All';
        collapseAllItem.addEventListener('click', () => {
            menu.remove();
            this.collapseAll();
        });
        menu.appendChild(collapseAllItem);

        // Delete Model (if not last model in workspace)
        const allModels = this.stateManager.getWorkspaceModels();
        if (allModels.length > 1) {
            const delItem = document.createElement('div');
            delItem.className = 'context-menu-item danger';
            delItem.textContent = '🗑 Delete Model';
            delItem.addEventListener('click', async () => {
                menu.remove();
                if (await CustomDialog.confirm(`Are you sure you want to delete model "${model.name || model.id}"?`, 'Delete Model')) {
                    this.stateManager.removeModelFromWorkspace(model.id);
                }
            });
            menu.appendChild(delItem);
        }

        document.body.appendChild(menu);

        const closeHandler = (ev: MouseEvent) => {
            if (!menu.contains(ev.target as HTMLElement)) {
                menu.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private showCategoryContextMenu(e: MouseEvent, cat: EntityCategory, model: Model): void {
        const existingMenu = document.querySelector('.pipeline-context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'pipeline-context-menu';
        menu.style.left = `${e.clientX}px`;
        menu.style.top = `${e.clientY}px`;

        const title = document.createElement('div');
        title.className = 'context-menu-title';
        title.textContent = `${cat.icon} ${cat.label}`;
        menu.appendChild(title);

        const isCollapsed = this.collapsedCategories.has(cat.id);
        const toggleItem = document.createElement('div');
        toggleItem.className = 'context-menu-item';
        toggleItem.textContent = isCollapsed ? '▼ Expand Category' : '▶ Collapse Category';
        toggleItem.addEventListener('click', () => {
            menu.remove();
            if (isCollapsed) {
                this.collapsedCategories.delete(cat.id);
            } else {
                this.collapsedCategories.add(cat.id);
            }
            this.saveSettings();
            this.render();
        });
        menu.appendChild(toggleItem);

        const expandAllItem = document.createElement('div');
        expandAllItem.className = 'context-menu-item';
        expandAllItem.textContent = '▼ Expand All';
        expandAllItem.addEventListener('click', () => {
            menu.remove();
            this.expandAll();
        });
        menu.appendChild(expandAllItem);

        const collapseAllItem = document.createElement('div');
        collapseAllItem.className = 'context-menu-item';
        collapseAllItem.textContent = '▶ Collapse All';
        collapseAllItem.addEventListener('click', () => {
            menu.remove();
            this.collapseAll();
        });
        menu.appendChild(collapseAllItem);

        // Add Item to Category
        const addCatItem = document.createElement('div');
        addCatItem.className = 'context-menu-item';
        addCatItem.textContent = `➕ Add ${cat.label} Item...`;
        addCatItem.addEventListener('click', (ev) => {
            menu.remove();
            this.showAddCategoryItemMenu(ev, cat, model);
        });
        menu.appendChild(addCatItem);

        document.body.appendChild(menu);

        const closeHandler = (ev: MouseEvent) => {
            if (!menu.contains(ev.target as HTMLElement)) {
                menu.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private showBackgroundContextMenu(e: MouseEvent, model: Model): void {
        const existingMenu = document.querySelector('.pipeline-context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'pipeline-context-menu';
        menu.style.left = `${e.clientX}px`;
        menu.style.top = `${e.clientY}px`;

        const title = document.createElement('div');
        title.className = 'context-menu-title';
        title.textContent = 'Pipeline Actions';
        menu.appendChild(title);

        // Expand All
        const expandItem = document.createElement('div');
        expandItem.className = 'context-menu-item';
        expandItem.textContent = '▼ Expand All';
        expandItem.addEventListener('click', () => {
            menu.remove();
            this.expandAll();
        });
        menu.appendChild(expandItem);

        // Collapse All
        const collapseItem = document.createElement('div');
        collapseItem.className = 'context-menu-item';
        collapseItem.textContent = '▶ Collapse All';
        collapseItem.addEventListener('click', () => {
            menu.remove();
            this.collapseAll();
        });
        menu.appendChild(collapseItem);

        // Add Item
        const addItem = document.createElement('div');
        addItem.className = 'context-menu-item';
        addItem.textContent = '+ Add Item...';
        addItem.addEventListener('click', (ev) => {
            menu.remove();
            this.showAddEntityMenu(ev, model);
        });
        menu.appendChild(addItem);

        // Run Pipeline
        const runItem = document.createElement('div');
        runItem.className = 'context-menu-item';
        runItem.textContent = '⚡ Run Workspace Pipeline';
        runItem.addEventListener('click', () => {
            menu.remove();
            if ((window as any).executeWorkspacePipeline) {
                (window as any).executeWorkspacePipeline();
            } else if ((window as any).executeModelCommand) {
                (window as any).executeModelCommand(model.id, 'EXEC_ALL');
            }
        });
        menu.appendChild(runItem);

        document.body.appendChild(menu);

        const closeHandler = (ev: MouseEvent) => {
            if (!menu.contains(ev.target as HTMLElement)) {
                menu.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private showNodeContextMenu(e: MouseEvent, node: Node, model: Model): void {
        const existingMenu = document.querySelector('.pipeline-context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'pipeline-context-menu';
        menu.style.left = `${e.clientX}px`;
        menu.style.top = `${e.clientY}px`;

        const title = document.createElement('div');
        title.className = 'context-menu-title';
        title.textContent = `${node.type} (${node.id})`;
        menu.appendChild(title);

        // Rename
        const renameItem = document.createElement('div');
        renameItem.className = 'context-menu-item';
        renameItem.textContent = '✏ Rename Entity (F2)';
        renameItem.addEventListener('click', () => {
            menu.remove();
            const labelEl = this.rootElement.querySelector(`[data-node-id="${node.id}"] .pipeline-node-label`) as HTMLElement;
            if (labelEl) {
                this.startInPlaceRename(node, labelEl);
            }
        });
        menu.appendChild(renameItem);

        // Toggle Visibility (Object & Associated CAD)
        const isCurrentlyVisible = node.parameters?.visible !== false && !node.parameters?.hidden;
        const visItem = document.createElement('div');
        visItem.className = 'context-menu-item';
        visItem.innerHTML = isCurrentlyVisible ? '<span>👁️ Hide 3D Object & CAD Geometry</span>' : '<span>👁️ Show 3D Object & CAD Geometry</span>';
        visItem.addEventListener('click', () => {
            menu.remove();
            this.toggle3DObjectVisibility(node, !isCurrentlyVisible, model);
        });
        menu.appendChild(visItem);

        const fileSpec = this.getNodePrimaryFileTarget(node);
        if (fileSpec) {
            const browseFileItem = document.createElement('div');
            browseFileItem.className = 'context-menu-item';
            browseFileItem.style.color = '#38bdf8';
            browseFileItem.textContent = `${fileSpec.isFolder ? '📁' : '📂'} Browse ${fileSpec.label}...`;
            browseFileItem.addEventListener('click', () => {
                menu.remove();
                this.browseNodeFileOrFolder(node, model);
            });
            menu.appendChild(browseFileItem);

            const recentFileItem = document.createElement('div');
            recentFileItem.className = 'context-menu-item';
            recentFileItem.textContent = `🕒 ${fileSpec.isFolder ? `Set ${fileSpec.label} from Recent Folder...` : `Open ${fileSpec.label} from Recent Folder...`}`;
            recentFileItem.addEventListener('click', () => {
                menu.remove();
                const rowAnchor = (this.rootElement.querySelector(`[data-node-id="${node.id}"]`) as HTMLElement) || this.rootElement;
                showRecentFoldersQuickMenu(
                    rowAnchor,
                    (folderPath) => {
                        if (fileSpec.isFolder) {
                            this.applyNodeFileOrFolderValue(node, model, fileSpec.key, folderPath);
                        } else {
                            this.browseNodeFileOrFolder(node, model, folderPath);
                        }
                    },
                    {
                        title: fileSpec.isFolder ? `Set ${fileSpec.label}` : `Open ${fileSpec.label} from Folder`,
                        onBrowse: () => this.browseNodeFileOrFolder(node, model)
                    }
                );
            });
            menu.appendChild(recentFileItem);
        }

        if (node.type === 'VirtualGauges' || node.type === 'VirtualGauges3D') {
            const addGaugeItem = document.createElement('div');
            addGaugeItem.className = 'context-menu-item';
            addGaugeItem.textContent = '➕ Add Gauge Probe';
            addGaugeItem.addEventListener('click', () => {
                menu.remove();
                this.addNewGaugeToNode(node, model);
            });
            menu.appendChild(addGaugeItem);

            const plotWaveItem = document.createElement('div');
            plotWaveItem.className = 'context-menu-item';
            plotWaveItem.style.color = '#38bdf8';
            plotWaveItem.textContent = '📈 Plot Gauge Waveforms f(t)';
            plotWaveItem.addEventListener('click', () => {
                menu.remove();
                window.dispatchEvent(new CustomEvent('blastdemon-open-gauge-waveforms', { detail: { modelId: model.id } }));
            });
            menu.appendChild(plotWaveItem);

            const gaugeMgrItem = document.createElement('div');
            gaugeMgrItem.className = 'context-menu-item';
            gaugeMgrItem.textContent = '⏱️ Open Gauge Manager...';
            gaugeMgrItem.addEventListener('click', () => {
                menu.remove();
                new GaugeManagerModal(this.stateManager, node, model, null, () => {
                    this.render();
                });
            });
            menu.appendChild(gaugeMgrItem);
        }

        const isFemNode = node.type === 'FEMObject3D' || node.type === 'FEMDomain3D' || node.type === 'LSDynaImporter3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D' || node.type === 'FEMFSICoupler3D' || !!node.parameters?.fem_setup;
        if (isFemNode) {
            const femSetupItem = document.createElement('div');
            femSetupItem.className = 'context-menu-item';
            femSetupItem.innerHTML = '<span>⚡ Open FEM Model Setup & Preprocessor...</span>';
            femSetupItem.addEventListener('click', () => {
                menu.remove();
                new FEMSetupModal(this.stateManager, node, model, () => this.render());
            });
            menu.appendChild(femSetupItem);
        }

        // Context Connection Shortcuts
        const state = this.stateManager.getCurrentState();
        if (state) {
            // Detonator nodes
            if (node.type === 'TriggerLocation3D' || node.type === 'TriggerLocation' || node.type === 'DetonatorLocation3D' || node.type === 'DetonatorLocation') {
                const portName = 'detonator';
                const solverNodes = model.nodes.filter(n => ['MPMDomain3D', 'CFDSolver3D', 'FEMDomain3D', 'MPMDomain2D', 'CFDSolver2D', 'MarineHarbourDomain'].includes(n.type));
                for (const solver of solverNodes) {
                    const solverName = solver.parameters?.name || solver.type;
                    const isConnected = state.connections.some(c => c.fromNode === node.id && c.toNode === solver.id && (c.toPort === 'trigger' || c.toPort === 'detonator' || c.toPort === 'detonators'));
                    const connItem = document.createElement('div');
                    connItem.className = 'context-menu-item';
                    if (!isConnected) {
                        connItem.style.color = '#38bdf8';
                        connItem.textContent = `💥 Connect to ${solverName}`;
                        connItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections.push({
                                fromNode: node.id,
                                fromPort: portName,
                                toNode: solver.id,
                                toPort: portName
                            });
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    } else {
                        connItem.style.color = '#f87171';
                        connItem.textContent = `❌ Disconnect from ${solverName}`;
                        connItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections = state.connections.filter(c => !(c.fromNode === node.id && c.toNode === solver.id));
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    }
                    menu.appendChild(connItem);
                }
            } else if (['MPMDomain3D', 'CFDSolver3D', 'FEMDomain3D', 'MPMDomain2D', 'CFDSolver2D', 'CFDSolver', 'MarineHarbourDomain'].includes(node.type)) {
                // Background mesh options
                const meshNodes = model.nodes.filter(n => isDomainMesh3DNode(n.type) || isDomainMesh2DNode(n.type) || n.type === 'DomainMesh');
                for (const mesh of meshNodes) {
                    const meshName = mesh.parameters?.name || mesh.type;
                    const isConnected = state.connections.some(c => (c.fromNode === mesh.id && c.toNode === node.id && c.toPort === 'mesh') || (c.toNode === mesh.id && c.fromNode === node.id && c.fromPort === 'mesh'));
                    const meshItem = document.createElement('div');
                    meshItem.className = 'context-menu-item';
                    if (!isConnected) {
                        meshItem.style.color = '#38bdf8';
                        meshItem.textContent = `📐 Connect Mesh [${meshName}]`;
                        meshItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections = state.connections.filter(c => !(c.toNode === node.id && c.toPort === 'mesh'));
                            state.connections.push({
                                fromNode: mesh.id,
                                fromPort: 'mesh',
                                toNode: node.id,
                                toPort: 'mesh'
                            });
                            if (!node.parameters) node.parameters = {};
                            node.parameters['mesh'] = mesh.id;
                            this.stateManager.updateNodeParametersInPlace(node.id, { mesh: mesh.id });
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    } else {
                        meshItem.style.color = '#f87171';
                        meshItem.textContent = `❌ Disconnect Mesh [${meshName}]`;
                        meshItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections = state.connections.filter(c => !(c.toNode === node.id && c.toPort === 'mesh'));
                            if (!node.parameters) node.parameters = {};
                            node.parameters['mesh'] = '';
                            this.stateManager.updateNodeParametersInPlace(node.id, { mesh: '' });
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    }
                    menu.appendChild(meshItem);
                }

                // Ambient Air options (for CFD solvers)
                if (['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(node.type)) {
                    const matNodes = model.nodes.filter(n => n.type === 'Material');
                    for (const mat of matNodes) {
                        const matName = mat.parameters?.name || mat.parameters?.preset || mat.parameters?.material_model || mat.type;
                        const isAirConn = state.connections.some(c => (c.fromNode === mat.id && c.toNode === node.id && c.toPort === 'air') || (c.toNode === mat.id && c.fromNode === node.id && c.fromPort === 'air'));
                        const airItem = document.createElement('div');
                        airItem.className = 'context-menu-item';
                        if (!isAirConn) {
                            airItem.style.color = '#38bdf8';
                            airItem.textContent = `💨 Assign Ambient Air [${matName}]`;
                            airItem.addEventListener('click', () => {
                                menu.remove();
                                state.connections = state.connections.filter(c => !(c.toNode === node.id && c.toPort === 'air'));
                                state.connections.push({
                                    fromNode: mat.id,
                                    fromPort: 'air',
                                    toNode: node.id,
                                    toPort: 'air'
                                });
                                if (!node.parameters) node.parameters = {};
                                node.parameters['ambient_air_material'] = mat.id;
                                this.stateManager.updateNodeParametersInPlace(node.id, { ambient_air_material: mat.id });
                                if (!mat.parameters) mat.parameters = {};
                                mat.parameters['ambient_air_target'] = node.id;
                                this.stateManager.updateNodeParametersInPlace(mat.id, { ambient_air_target: node.id });
                                this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                this.stateManager.pushState(state);
                                this.render();
                            });
                        } else {
                            airItem.style.color = '#f87171';
                            airItem.textContent = `❌ Disconnect Ambient Air [${matName}]`;
                            airItem.addEventListener('click', () => {
                                menu.remove();
                                state.connections = state.connections.filter(c => !(c.toNode === node.id && c.toPort === 'air'));
                                if (!node.parameters) node.parameters = {};
                                node.parameters['ambient_air_material'] = '';
                                this.stateManager.updateNodeParametersInPlace(node.id, { ambient_air_material: '' });
                                if (!mat.parameters) mat.parameters = {};
                                mat.parameters['ambient_air_target'] = '';
                                this.stateManager.updateNodeParametersInPlace(mat.id, { ambient_air_target: '' });
                                this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                this.stateManager.pushState(state);
                                this.render();
                            });
                        }
                        menu.appendChild(airItem);
                    }

                    // Charge connection options
                    const chargeNodes = model.nodes.filter(n => {
                        if (node.type === 'CFDSolver') return n.type === 'Charge1D';
                        if (node.type === 'CFDSolver2D') return n.type === 'Charge2D';
                        if (node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain') return n.type === 'Charge3D';
                        return ['Charge1D', 'Charge2D', 'Charge3D'].includes(n.type);
                    });
                    for (const chg of chargeNodes) {
                        const chgName = chg.parameters?.name || chg.type;
                        const isChgConn = state.connections.some(c => c.fromNode === chg.id && c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive'));
                        const chgItem = document.createElement('div');
                        chgItem.className = 'context-menu-item';
                        if (!isChgConn) {
                            chgItem.style.color = '#fb923c';
                            chgItem.textContent = `💥 Connect Charge [${chgName}]`;
                            chgItem.addEventListener('click', () => {
                                menu.remove();
                                state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive')));
                                state.connections.push({
                                    fromNode: chg.id,
                                    fromPort: 'charge',
                                    toNode: node.id,
                                    toPort: 'charge'
                                });
                                if (!node.parameters) node.parameters = {};
                                node.parameters['explosive_charge'] = chg.id;
                                this.stateManager.updateNodeParametersInPlace(node.id, { explosive_charge: chg.id });
                                if (!chg.parameters) chg.parameters = {};
                                chg.parameters['target_domain'] = node.id;
                                this.stateManager.updateNodeParametersInPlace(chg.id, { target_domain: node.id });
                                this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                this.stateManager.pushState(state);
                                this.render();
                            });
                        } else {
                            chgItem.style.color = '#f87171';
                            chgItem.textContent = `❌ Disconnect Charge [${chgName}]`;
                            chgItem.addEventListener('click', () => {
                                menu.remove();
                                state.connections = state.connections.filter(c => !(c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive')));
                                if (!node.parameters) node.parameters = {};
                                node.parameters['explosive_charge'] = '';
                                this.stateManager.updateNodeParametersInPlace(node.id, { explosive_charge: '' });
                                if (!chg.parameters) chg.parameters = {};
                                chg.parameters['target_domain'] = '';
                                this.stateManager.updateNodeParametersInPlace(chg.id, { target_domain: '' });
                                this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                this.stateManager.pushState(state);
                                this.render();
                            });
                        }
                        menu.appendChild(chgItem);
                    }
                }

                // Detonator options for this solver (2D and 3D only; 1D spherical detonates at r=0)
                if (node.type !== 'CFDSolver') {
                    const detonators = model.nodes.filter(n => n.type === 'TriggerLocation3D' || n.type === 'TriggerLocation' || n.type === 'DetonatorLocation3D' || n.type === 'DetonatorLocation');
                    for (const det of detonators) {
                        const portName = 'detonator';
                        const detName = det.parameters?.name || det.type;
                        const isConnected = state.connections.some(c => c.fromNode === det.id && c.toNode === node.id && (c.toPort === 'trigger' || c.toPort === 'detonator' || c.toPort === 'detonators'));
                        const detItem = document.createElement('div');
                        detItem.className = 'context-menu-item';
                        if (!isConnected) {
                            detItem.style.color = '#fb923c';
                            detItem.textContent = `💥 Connect Detonator [${detName}]`;
                            detItem.addEventListener('click', () => {
                                menu.remove();
                                state.connections.push({
                                    fromNode: det.id,
                                    fromPort: portName,
                                    toNode: node.id,
                                    toPort: portName
                                });
                                if (!det.parameters) det.parameters = {};
                                det.parameters['target_domain'] = node.id;
                                this.stateManager.updateNodeParametersInPlace(det.id, { target_domain: node.id });
                                this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                this.stateManager.pushState(state);
                                this.render();
                            });
                        } else {
                            detItem.style.color = '#f87171';
                            detItem.textContent = `❌ Disconnect Detonator [${detName}]`;
                            detItem.addEventListener('click', () => {
                                menu.remove();
                                state.connections = state.connections.filter(c => !(c.fromNode === det.id && c.toNode === node.id));
                                if (!det.parameters) det.parameters = {};
                                det.parameters['target_domain'] = '';
                                this.stateManager.updateNodeParametersInPlace(det.id, { target_domain: '' });
                                this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                                this.stateManager.pushState(state);
                                this.render();
                            });
                        }
                        menu.appendChild(detItem);
                    }
                }
            } else if (isDomainMesh3DNode(node.type) || isDomainMesh2DNode(node.type) || node.type === 'DomainMesh') {
                if (isDomainMesh3DNode(node.type) || isDomainMesh2DNode(node.type)) {
                    const isSparseNow = node.type === 'SparseDomainMesh3D' || node.type === 'SparseDomainMesh2D' || !!node.parameters?.use_sparse_grid;
                    if (isSparseNow || this.stateManager.isMeshSparseSupported(node.id, model.id)) {
                        const toggleSparseItem = document.createElement('div');
                        toggleSparseItem.className = 'context-menu-item';
                        toggleSparseItem.style.color = isSparseNow ? '#38bdf8' : '#2dd4bf';
                        toggleSparseItem.style.fontWeight = '600';
                        toggleSparseItem.textContent = isSparseNow ? '▦ Switch to Dense Background Grid' : '⚡ Switch to Sparse Block-Tile Grid';
                        toggleSparseItem.addEventListener('click', () => {
                            menu.remove();
                            this.stateManager.toggleMeshSparsity(node.id, model.id);
                            this.render();
                        });
                        menu.appendChild(toggleSparseItem);
                    }
                }

                const solverNodes = model.nodes.filter(n => ['MPMDomain3D', 'CFDSolver3D', 'FEMDomain3D', 'MPMDomain2D', 'CFDSolver2D', 'CFDSolver', 'MarineHarbourDomain'].includes(n.type));
                for (const solver of solverNodes) {
                    const solverName = solver.parameters?.name || solver.type;
                    const isConnected = state.connections.some(c => (c.fromNode === node.id && c.toNode === solver.id && c.toPort === 'mesh') || (c.toNode === node.id && c.fromNode === solver.id && c.fromPort === 'mesh'));
                    const connItem = document.createElement('div');
                    connItem.className = 'context-menu-item';
                    if (!isConnected) {
                        connItem.style.color = '#38bdf8';
                        connItem.textContent = `🔗 Connect to ${solverName}`;
                        connItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections = state.connections.filter(c => !(c.toNode === solver.id && c.toPort === 'mesh'));
                            state.connections.push({
                                fromNode: node.id,
                                fromPort: 'mesh',
                                toNode: solver.id,
                                toPort: 'mesh'
                            });
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    } else {
                        connItem.style.color = '#f87171';
                        connItem.textContent = `❌ Disconnect from ${solverName}`;
                        connItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections = state.connections.filter(c => !(c.fromNode === node.id && c.toNode === solver.id && c.toPort === 'mesh'));
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    }
                    menu.appendChild(connItem);
                }
            } else if (node.type === 'Charge3D' || node.type === 'Charge2D' || node.type === 'Charge1D') {
                // Target CFD solver
                const compatibleSolvers = model.nodes.filter(n => {
                    if (node.type === 'Charge1D') return n.type === 'CFDSolver';
                    if (node.type === 'Charge2D') return n.type === 'CFDSolver2D';
                    if (node.type === 'Charge3D') return n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain';
                    return false;
                });
                for (const solver of compatibleSolvers) {
                    const solverName = solver.parameters?.name || solver.type;
                    const isConnected = state.connections.some(c => c.fromNode === node.id && c.toNode === solver.id && (c.toPort === 'charge' || c.toPort === 'explosive'));
                    const solverItem = document.createElement('div');
                    solverItem.className = 'context-menu-item';
                    if (!isConnected) {
                        solverItem.style.color = '#f59e0b';
                        solverItem.textContent = `💥 Connect to ${solverName}`;
                        solverItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections = state.connections.filter(c => !(c.fromNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive')));
                            state.connections.push({
                                fromNode: node.id,
                                fromPort: 'charge',
                                toNode: solver.id,
                                toPort: 'charge'
                            });
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    } else {
                        solverItem.style.color = '#f87171';
                        solverItem.textContent = `❌ Disconnect from ${solverName}`;
                        solverItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections = state.connections.filter(c => !(c.fromNode === node.id && c.toNode === solver.id && (c.toPort === 'charge' || c.toPort === 'explosive')));
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    }
                    menu.appendChild(solverItem);
                }

                // Explosive Material assignments
                const matNodes = model.nodes.filter(n => n.type === 'Material' || (n.type as string).startsWith('MPMMaterial'));
                for (const mat of matNodes) {
                    const matName = mat.parameters?.name || mat.parameters?.preset || mat.parameters?.material_model || mat.type;
                    const isConnected = state.connections.some(c => (c.fromNode === mat.id && c.toNode === node.id && c.toPort === 'material') || (c.toNode === mat.id && c.fromNode === node.id && c.fromPort === 'material'));
                    const matItem = document.createElement('div');
                    matItem.className = 'context-menu-item';
                    if (!isConnected) {
                        matItem.style.color = '#4ade80';
                        matItem.textContent = `🧪 Assign Material [${matName}]`;
                        matItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignChargeMaterial(node, mat.id, model);
                        });
                    } else {
                        matItem.style.color = '#f87171';
                        matItem.textContent = `❌ Disconnect Material [${matName}]`;
                        matItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignChargeMaterial(node, '', model);
                        });
                    }
                    menu.appendChild(matItem);
                }
            } else if (node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode' || node.type === 'RemapNode' || node.type === 'Remap1DTo2DNode') {
                const is3D = node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode';
                const compatibleSolvers = model.nodes.filter(n => is3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : n.type === 'CFDSolver2D');
                for (const solver of compatibleSolvers) {
                    const solverName = solver.parameters?.name || solver.type;
                    const isConnected = state.connections.some(c => c.fromNode === node.id && c.toNode === solver.id && (c.toPort === 'remap' || c.toPort === 'in'));
                    const solverItem = document.createElement('div');
                    solverItem.className = 'context-menu-item';
                    if (!isConnected) {
                        solverItem.style.color = '#38bdf8';
                        solverItem.textContent = `🔄 Wire to ${solverName}`;
                        solverItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignRemapToSolver(solver, node.id, model);
                        });
                    } else {
                        solverItem.style.color = '#f87171';
                        solverItem.textContent = `❌ Disconnect from ${solverName}`;
                        solverItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignRemapToSolver(solver, '', model);
                        });
                    }
                    menu.appendChild(solverItem);
                }

                // Upstream source simulation model context actions
                const allModels = this.stateManager.getAllModels();
                const is2Dto3D = node.type === 'Remap2DTo3DNode';
                const is3Dto3D = node.type === 'Remap3DTo3DNode';
                const upstreamModels = allModels.filter(m => m.nodes.some(n => is3Dto3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2Dto3D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver')));
                for (const uModel of upstreamModels) {
                    const uName = uModel.name || uModel.id;
                    const isCurrent = node.parameters?.source_model_id === uModel.id;
                    const uItem = document.createElement('div');
                    uItem.className = 'context-menu-item';
                    if (!isCurrent) {
                        uItem.style.color = '#38bdf8';
                        uItem.textContent = `📥 Set Source: ${uName}`;
                        uItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignRemapSourceModel(node, uModel.id, model);
                        });
                    } else {
                        uItem.style.color = '#f87171';
                        uItem.textContent = `❌ Disconnect Source: ${uName}`;
                        uItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignRemapSourceModel(node, '', model);
                        });
                    }
                    menu.appendChild(uItem);
                }
            } else if (isParticleObject3DNode(node.type) || node.type === 'FEMObject3D' || node.type === 'MPMObject2D' || node.type === 'LSDynaImporter3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D') {
                const domainNodes = model.nodes.filter(n => ['MPMDomain3D', 'SPHDomain3D', 'FEMDomain3D', 'MPMDomain2D', 'MarineHarbourDomain'].includes(n.type));
                for (const domain of domainNodes) {
                    const domainName = domain.parameters?.name || domain.type;
                    const isConnected = state.connections.some(c => c.fromNode === node.id && c.toNode === domain.id && (c.toPort === 'mesh' || c.toPort === 'objects' || c.toPort === 'parts' || c.toPort === 'elements' || c.toPort === 'mpm_objects' || c.toPort === 'fem_objects'));
                    if (!isConnected) {
                        const connItem = document.createElement('div');
                        connItem.className = 'context-menu-item';
                        connItem.style.color = '#c084fc';
                        connItem.textContent = `🔗 Connect to ${domainName}`;
                        connItem.addEventListener('click', () => {
                            menu.remove();
                            const targetPort = domain.type === 'FEMDomain3D' ? 'mesh' : (domain.type === 'MarineHarbourDomain' ? 'elements' : 'objects');
                            state.connections.push({
                                fromNode: node.id,
                                fromPort: 'out',
                                toNode: domain.id,
                                toPort: targetPort
                            });
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                        menu.appendChild(connItem);
                    }
                }

                // Material assignments
                const matNodes = model.nodes.filter(n => n.type === 'Material' || (n.type as string).startsWith('MPMMaterial'));
                for (const mat of matNodes) {
                    const matName = mat.parameters?.name || mat.parameters?.preset || mat.parameters?.material_model || mat.type;
                    const isConnected = state.connections.some(c => c.fromNode === mat.id && c.toNode === node.id && c.toPort === 'material');
                    if (!isConnected) {
                        const matItem = document.createElement('div');
                        matItem.className = 'context-menu-item';
                        matItem.style.color = '#4ade80';
                        matItem.textContent = `🧪 Assign Material [${matName}]`;
                        matItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignObjectMaterial(node, mat.id, model);
                        });
                        menu.appendChild(matItem);
                    } else {
                        const matItem = document.createElement('div');
                        matItem.className = 'context-menu-item';
                        matItem.style.color = '#f87171';
                        matItem.textContent = `❌ Disconnect Material [${matName}]`;
                        matItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignObjectMaterial(node, '', model);
                        });
                        menu.appendChild(matItem);
                    }
                }
            } else if (node.type === 'Material' || (node.type as string).startsWith('MPMMaterial')) {
                // 1. Ambient Air assignment options (for CFD solvers)
                const cfdSolvers = model.nodes.filter(n => ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(n.type));
                for (const solver of cfdSolvers) {
                    const solverName = solver.parameters?.name || solver.type;
                    const isAirConn = state.connections.some(c => (c.fromNode === node.id && c.toNode === solver.id && c.toPort === 'air') || (c.toNode === node.id && c.fromNode === solver.id && c.fromPort === 'air'));
                    const airItem = document.createElement('div');
                    airItem.className = 'context-menu-item';
                    if (!isAirConn) {
                        airItem.style.color = '#38bdf8';
                        airItem.textContent = `💨 Assign as Ambient Air to ${solverName}`;
                        airItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignAirTargetDomain(node, solver.id, model);
                        });
                    } else {
                        airItem.style.color = '#f87171';
                        airItem.textContent = `❌ Disconnect Ambient Air from ${solverName}`;
                        airItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignAirTargetDomain(node, '', model);
                        });
                    }
                    menu.appendChild(airItem);
                }

                // 2. High-Explosive Charge assignment options
                const chargeNodes = model.nodes.filter(n => ['Charge1D', 'Charge2D', 'Charge3D'].includes(n.type));
                for (const chg of chargeNodes) {
                    const chgName = chg.parameters?.name || chg.type;
                    const isMatConn = state.connections.some(c => (c.fromNode === node.id && c.toNode === chg.id && c.toPort === 'material') || (c.toNode === node.id && c.fromNode === chg.id && c.fromPort === 'material'));
                    const chgItem = document.createElement('div');
                    chgItem.className = 'context-menu-item';
                    if (!isMatConn) {
                        chgItem.style.color = '#fb923c';
                        chgItem.textContent = `💥 Assign to Charge [${chgName}]`;
                        chgItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignChargeMaterial(chg, node.id, model);
                        });
                    } else {
                        chgItem.style.color = '#f87171';
                        chgItem.textContent = `❌ Disconnect from Charge [${chgName}]`;
                        chgItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignChargeMaterial(chg, '', model);
                        });
                    }
                    menu.appendChild(chgItem);
                }

                // 3. Object assignments
                const objectNodes = model.nodes.filter(n => ['MPMObject3D', 'FEMObject3D', 'MPMObject2D', 'LSDynaImporter3D', 'FEMBeam3D', 'FEMRebar3D'].includes(n.type));
                for (const obj of objectNodes) {
                    const objName = obj.parameters?.name || obj.type;
                    const isConnected = state.connections.some(c => c.fromNode === node.id && c.toNode === obj.id && c.toPort === 'material');
                    const matItem = document.createElement('div');
                    matItem.className = 'context-menu-item';
                    if (!isConnected) {
                        matItem.style.color = '#4ade80';
                        matItem.textContent = `🧪 Assign to [${objName}]`;
                        matItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignObjectMaterial(obj, node.id, model);
                        });
                    } else {
                        matItem.style.color = '#f87171';
                        matItem.textContent = `❌ Disconnect from [${objName}]`;
                        matItem.addEventListener('click', () => {
                            menu.remove();
                            this.assignObjectMaterial(obj, '', model);
                        });
                    }
                    menu.appendChild(matItem);
                }
            } else if (node.type === 'Obstacle') {
                const cfdSolver2D = model.nodes.find(n => n.type === 'CFDSolver2D');
                if (cfdSolver2D) {
                    const isConn = state.connections.some(c => c.fromNode === node.id && c.toNode === cfdSolver2D.id && (c.toPort === 'obstacle' || c.toPort === 'obstacles'));
                    const geomItem = document.createElement('div');
                    geomItem.className = 'context-menu-item';
                    if (!isConn) {
                        geomItem.style.color = '#38bdf8';
                        geomItem.textContent = `🔗 Connect to ${cfdSolver2D.parameters?.name || 'CFD Solver 2D'} (obstacle)`;
                        geomItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections.push({
                                fromNode: node.id,
                                fromPort: 'obstacle',
                                toNode: cfdSolver2D.id,
                                toPort: 'obstacle'
                            });
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    } else {
                        geomItem.style.color = '#f87171';
                        geomItem.textContent = `❌ Disconnect from ${cfdSolver2D.parameters?.name || 'CFD Solver 2D'}`;
                        geomItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections = state.connections.filter(c => !(c.fromNode === node.id && c.toNode === cfdSolver2D.id && (c.toPort === 'obstacle' || c.toPort === 'obstacles')));
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    }
                    menu.appendChild(geomItem);
                }
            } else if (node.type === 'STLGeometry' || node.type === 'PrimitiveGeometry3D' || node.type === 'Obstacle3D') {
                const cfdSolver = model.nodes.find(n => n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain');
                if (cfdSolver) {
                    const isConn = state.connections.some(c => c.fromNode === node.id && c.toNode === cfdSolver.id && c.toPort === 'stl');
                    const geomItem = document.createElement('div');
                    geomItem.className = 'context-menu-item';
                    if (!isConn) {
                        geomItem.style.color = '#38bdf8';
                        geomItem.textContent = `🔗 Connect to ${cfdSolver.parameters?.name || 'CFD Solver 3D'} (stl)`;
                        geomItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections.push({
                                fromNode: node.id,
                                fromPort: 'stl',
                                toNode: cfdSolver.id,
                                toPort: 'stl'
                            });
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    } else {
                        geomItem.style.color = '#f87171';
                        geomItem.textContent = `❌ Disconnect from ${cfdSolver.parameters?.name || 'CFD Solver 3D'}`;
                        geomItem.addEventListener('click', () => {
                            menu.remove();
                            state.connections = state.connections.filter(c => !(c.fromNode === node.id && c.toNode === cfdSolver.id && c.toPort === 'stl'));
                            this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
                            this.stateManager.pushState(state);
                            this.render();
                        });
                    }
                    menu.appendChild(geomItem);
                }
                if (node.type === 'STLGeometry') {
                    const objTargets = model.nodes.filter(n => n.type === 'MPMObject3D' || n.type === 'FEMObject3D');
                    for (const obj of objTargets) {
                        const objName = obj.parameters?.name || obj.id;
                        const isConn = state.connections.some(c => c.fromNode === node.id && c.toNode === obj.id && c.toPort === 'stl');
                        const objItem = document.createElement('div');
                        objItem.className = 'context-menu-item';
                        if (!isConn) {
                            objItem.style.color = '#38bdf8';
                            objItem.textContent = `🔗 Assign STL to [${objName}]`;
                            objItem.addEventListener('click', () => {
                                menu.remove();
                                this.assignSTLToObject(obj, node.id, model);
                            });
                        } else {
                            objItem.style.color = '#f87171';
                            objItem.textContent = `❌ Unassign STL from [${objName}]`;
                            objItem.addEventListener('click', () => {
                                menu.remove();
                                this.assignSTLToObject(obj, '', model);
                            });
                        }
                        menu.appendChild(objItem);
                    }
                }
            }

            if (isDomainMesh3DNode(node.type)) {
                const sliceItem = document.createElement('div');
                sliceItem.className = 'context-menu-item';
                sliceItem.textContent = '🥞 + Add Slice Plane (Z-Normal)';
                sliceItem.addEventListener('click', () => {
                    menu.remove();
                    this.addNewSliceToDomain(node, model, 'xy');
                });
                menu.appendChild(sliceItem);
            }

            // Always provide "Manage Model Connections..."
            const manageItem = document.createElement('div');
            manageItem.className = 'context-menu-item';
            manageItem.style.color = '#38bdf8';
            manageItem.style.fontWeight = '500';
            manageItem.textContent = '🔗 Manage Model Connections...';
            manageItem.addEventListener('click', () => {
                menu.remove();
                new PipelineConnectionModal(this.stateManager, model, () => {
                    this.render();
                });
            });
            menu.appendChild(manageItem);
        }

        // Duplicate
        const dupItem = document.createElement('div');
        dupItem.className = 'context-menu-item';
        dupItem.textContent = '📑 Duplicate Entity';
        dupItem.addEventListener('click', () => {
            menu.remove();
            this.duplicateNode(model, node);
        });
        menu.appendChild(dupItem);

        // Copy to another Model
        const otherModels = this.stateManager.getAllModels().filter(m => m.id !== model.id);
        if (otherModels.length > 0) {
            const copyItem = document.createElement('div');
            copyItem.className = 'context-menu-item';
            copyItem.textContent = '📋 Copy to Model...';
            copyItem.addEventListener('click', (ev) => {
                menu.remove();
                this.showCopyToModelPopup(ev.clientX, ev.clientY, node, model, otherModels);
            });
            menu.appendChild(copyItem);
        }

        // Delete
        const delItem = document.createElement('div');
        delItem.className = 'context-menu-item danger';
        delItem.textContent = '🗑 Delete Entity';
        delItem.addEventListener('click', () => {
            menu.remove();
            this.deleteNode(model, node.id);
        });
        menu.appendChild(delItem);

        document.body.appendChild(menu);

        const closeHandler = (ev: MouseEvent) => {
            if (!menu.contains(ev.target as HTMLElement)) {
                menu.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private addNodeToModel(model: Model, type: NodeType): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        const id = this.stateManager.generateUniqueNodeId(type);
        const inputs = this.stateManager.getDefaultInputs(type);
        const outputs = this.stateManager.getDefaultOutputs(type);
        const defaultParams = this.stateManager.getDefaultParameters(type) || {};

        // Calculate layout position to prevent stacking on (100, 100)
        const modelNodes = model.nodes || [];
        let newX = 100;
        let newY = 100;
        if (modelNodes.length > 0) {
            const maxX = Math.max(...modelNodes.map(n => n.x || 100));
            const lastNode = modelNodes.find(n => (n.x || 100) === maxX) || modelNodes[modelNodes.length - 1];
            newX = (lastNode.x || 100) + 320;
            newY = lastNode.y || 100;
        }

        const newNode: Node = {
            id,
            type,
            x: newX,
            y: newY,
            displayMode: 'expanded',
            inputs,
            outputs,
            parameters: { ...defaultParams }
        };

        // If adding a DomainMesh / SparseDomainMesh and the model already has a mesh of the same dimension:
        // - In coupled CFD+MPM models, allow one dense DomainMesh (for CFD) AND one SparseDomainMesh (for MPM) to coexist.
        // - Otherwise, inherit domain bounds/cell_size/slices and replace the existing mesh cleanly.
        if (isDomainMesh3DNode(type) || isDomainMesh2DNode(type) || type === 'DomainMesh') {
            const hasCFD3D = model.nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain');
            const hasMPM3D = model.nodes.some(n => n.type === 'MPMDomain3D');
            const hasCFD2D = model.nodes.some(n => n.type === 'CFDSolver2D');
            const hasMPM2D = model.nodes.some(n => n.type === 'MPMDomain2D');
            const allowDualMesh = isDomainMesh3DNode(type) ? (hasCFD3D && hasMPM3D) : (isDomainMesh2DNode(type) ? (hasCFD2D && hasMPM2D) : false);

            const sameDimMeshes = model.nodes.filter(n =>
                isDomainMesh3DNode(type)
                    ? isDomainMesh3DNode(n.type)
                    : (isDomainMesh2DNode(type) ? isDomainMesh2DNode(n.type) : n.type === 'DomainMesh')
            );
            const exactSameTypeMeshes = sameDimMeshes.filter(n => n.type === type);
            const meshesToReplace = allowDualMesh ? exactSameTypeMeshes : sameDimMeshes;

            if (meshesToReplace.length > 0) {
                const primaryOld = meshesToReplace[0];
                newNode.x = primaryOld.x ?? newX;
                newNode.y = primaryOld.y ?? newY;
                newNode.parameters = {
                    ...defaultParams,
                    ...(primaryOld.parameters || {}),
                    name: type === 'SparseDomainMesh3D'
                        ? 'Sparse Domain Mesh 3D'
                        : (type === 'DomainMesh3D'
                            ? 'Domain Mesh 3D'
                            : (type === 'SparseDomainMesh2D'
                                ? 'Sparse Domain Mesh 2D'
                                : (type === 'DomainMesh2D' ? 'Domain Mesh 2D' : 'Domain Mesh'))),
                    use_sparse_grid: type === 'SparseDomainMesh3D' || type === 'SparseDomainMesh2D',
                    hidden: false,
                    visible: true
                };
                const oldIds = new Set(meshesToReplace.map(m => m.id));
                state.connections.forEach(c => {
                    if (oldIds.has(c.fromNode)) c.fromNode = id;
                    if (oldIds.has(c.toNode)) c.toNode = id;
                });
                model.connections.forEach(c => {
                    if (oldIds.has(c.fromNode)) c.fromNode = id;
                    if (oldIds.has(c.toNode)) c.toNode = id;
                });
                state.nodes = state.nodes.filter(n => !oldIds.has(n.id));
                model.nodes = model.nodes.filter(n => !oldIds.has(n.id));
            } else {
                const donorMesh = sameDimMeshes[0];
                if (donorMesh && donorMesh.parameters) {
                    for (const k of ['xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax']) {
                        if (donorMesh.parameters[k] !== undefined) {
                            newNode.parameters[k] = donorMesh.parameters[k];
                        }
                    }
                    if (donorMesh.parameters['cell_size'] !== undefined) {
                        const baseCell = Number(donorMesh.parameters['cell_size']);
                        if (Number.isFinite(baseCell) && baseCell > 0) {
                            newNode.parameters['cell_size'] = (type === 'SparseDomainMesh3D' || type === 'SparseDomainMesh2D')
                                ? Number((baseCell * 0.5).toPrecision(4))
                                : baseCell;
                        }
                    }
                }
                newNode.parameters['name'] = type === 'SparseDomainMesh3D'
                    ? 'Sparse Domain Mesh 3D'
                    : (type === 'DomainMesh3D'
                        ? 'Domain Mesh 3D'
                        : (type === 'SparseDomainMesh2D'
                            ? 'Sparse Domain Mesh 2D'
                            : (type === 'DomainMesh2D' ? 'Domain Mesh 2D' : 'Domain Mesh')));
                newNode.parameters['use_sparse_grid'] = type === 'SparseDomainMesh3D' || type === 'SparseDomainMesh2D';
            }
        }

        state.nodes.push(newNode);
        model.nodes.push(newNode);

        const addConn = (fromNode: string, fromPort: string, toNode: string, toPort: string) => {
            if (!state.connections.some(c => c.fromNode === fromNode && c.toNode === toNode && c.toPort === toPort)) {
                state.connections.push({ fromNode, fromPort, toNode, toPort });
                model.connections.push({ fromNode, fromPort, toNode, toPort });
            }
        };

        // Auto-connect complementary nodes within the same model (1D, 2D, and 3D)
        if (type === 'MPMDomain3D' || type === 'FEMDomain3D' || type === 'MarineHarbourDomain' || type === 'MPMDomain2D') {
            const sparseType = type === 'MPMDomain2D' ? 'SparseDomainMesh2D' : 'SparseDomainMesh3D';
            const meshNode = ((type === 'MPMDomain3D' || type === 'MPMDomain2D') ? model.nodes.find(n => n.id !== id && n.type === sparseType) : undefined)
                || model.nodes.find(n => n.id !== id && (type === 'MPMDomain2D' ? isDomainMesh2DNode(n.type) : isDomainMesh3DNode(n.type)));
            const hasMeshConn = state.connections.some(c => c.toNode === id && c.toPort === 'mesh');
            if (meshNode && !hasMeshConn) {
                addConn(meshNode.id, 'mesh', id, 'mesh');
            }
            if (type === 'MPMDomain3D') {
                const objNode = model.nodes.find(n => n.id !== id && n.type === 'MPMObject3D');
                const hasObjConn = state.connections.some(c => c.toNode === id && (c.toPort === 'objects' || c.toPort === 'mpm_objects'));
                if (objNode && !hasObjConn) {
                    addConn(objNode.id, 'out', id, 'objects');
                }
            } else if (type === 'MPMDomain2D') {
                const objNodes = model.nodes.filter(n => n.id !== id && n.type === 'MPMObject2D');
                for (const objNode of objNodes) {
                    addConn(objNode.id, 'out', id, 'objects');
                }
            } else if (type === 'FEMDomain3D') {
                const objNode = model.nodes.find(n => n.id !== id && n.type === 'FEMObject3D');
                const hasObjConn = state.connections.some(c => c.toNode === id && c.toPort === 'objects');
                if (objNode && !hasObjConn) {
                    addConn(objNode.id, 'out', id, 'objects');
                }
            }
        } else if (type === 'CFDSolver' || type === 'CFDSolver2D' || type === 'CFDSolver3D') {
            const denseType = type === 'CFDSolver' ? 'DomainMesh' : (type === 'CFDSolver2D' ? 'DomainMesh2D' : 'DomainMesh3D');
            const meshNode = model.nodes.find(n => n.id !== id && n.type === denseType)
                || model.nodes.find(n => n.id !== id && (type === 'CFDSolver' ? n.type === 'DomainMesh' : (type === 'CFDSolver2D' ? isDomainMesh2DNode(n.type) : isDomainMesh3DNode(n.type))));
            if (meshNode) addConn(meshNode.id, 'mesh', id, 'mesh');
            const expectedChargeType = type === 'CFDSolver' ? 'Charge1D' : (type === 'CFDSolver2D' ? 'Charge2D' : 'Charge3D');
            const chgNode = model.nodes.find(n => n.id !== id && n.type === expectedChargeType);
            if (chgNode) {
                addConn(chgNode.id, 'charge', id, 'charge');
                chgNode.parameters['target_domain'] = id;
            }
        } else if (isDomainMesh3DNode(type) || isDomainMesh2DNode(type) || type === 'DomainMesh') {
            const isSparseMesh = type === 'SparseDomainMesh3D' || type === 'SparseDomainMesh2D';
            const compatibleSolverTypes = type === 'DomainMesh'
                ? ['CFDSolver', 'ThePainter']
                : (isDomainMesh2DNode(type)
                    ? ['CFDSolver2D', 'MPMDomain2D']
                    : ['MPMDomain3D', 'CFDSolver3D', 'FEMDomain3D', 'MarineHarbourDomain']);
            const solverNodes = model.nodes.filter(n => n.id !== id && compatibleSolverTypes.includes(n.type));
            for (const solverNode of solverNodes) {
                const isMPMSolver = solverNode.type === 'MPMDomain3D' || solverNode.type === 'MPMDomain2D';
                const isCFDSolver = solverNode.type === 'CFDSolver3D' || solverNode.type === 'MarineHarbourDomain' || solverNode.type === 'CFDSolver2D';
                const hasMeshConn = state.connections.some(c => c.toNode === solverNode.id && c.toPort === 'mesh');
                if (!hasMeshConn) {
                    addConn(id, 'mesh', solverNode.id, 'mesh');
                } else if ((isSparseMesh && isMPMSolver) || (!isSparseMesh && isCFDSolver)) {
                    // Rewire MPM to SparseDomainMesh (or CFD to dense DomainMesh) when adding a dedicated dual mesh
                    state.connections = state.connections.filter(c => !(c.toNode === solverNode.id && c.toPort === 'mesh'));
                    model.connections = model.connections.filter(c => !(c.toNode === solverNode.id && c.toPort === 'mesh'));
                    addConn(id, 'mesh', solverNode.id, 'mesh');
                }
            }
        } else if (type === 'Charge3D' || type === 'Charge2D' || type === 'Charge1D') {
            const compatibleSolverTypes = type === 'Charge1D'
                ? ['CFDSolver', 'ThePainter']
                : (type === 'Charge2D' ? ['CFDSolver2D'] : ['CFDSolver3D', 'MarineHarbourDomain']);
            const solverNode = model.nodes.find(n => n.id !== id && compatibleSolverTypes.includes(n.type));
            const hasChgConn = solverNode && state.connections.some(c => c.toNode === solverNode.id && (c.toPort === 'charge' || c.toPort === 'explosive'));
            if (solverNode && !hasChgConn) {
                addConn(id, 'charge', solverNode.id, 'charge');
                newNode.parameters['target_domain'] = solverNode.id;
            }
        } else if (type === 'DetonatorLocation' || type === 'TriggerLocation' || type === 'DetonatorLocation3D' || type === 'TriggerLocation3D') {
            const is3D = type.endsWith('3D');
            const solverNode = model.nodes.find(n => n.id !== id && (is3D ? ['CFDSolver3D', 'MarineHarbourDomain'].includes(n.type) : n.type === 'CFDSolver2D'));
            if (solverNode) {
                addConn(id, 'detonator', solverNode.id, 'detonator');
                newNode.parameters['target_domain'] = solverNode.id;
            }
        } else if (type === 'Obstacle') {
            const solver2D = model.nodes.find(n => n.id !== id && n.type === 'CFDSolver2D');
            if (solver2D) {
                addConn(id, 'obstacle', solver2D.id, 'obstacle');
            }
        } else if (type === 'MPMObject3D' || type === 'FEMObject3D' || type === 'MPMObject2D') {
            const targetDomainType = type === 'FEMObject3D' ? 'FEMDomain3D' : (type === 'MPMObject2D' ? 'MPMDomain2D' : 'MPMDomain3D');
            const targetDomain = model.nodes.find(n => n.id !== id && n.type === targetDomainType);
            if (targetDomain) {
                addConn(id, 'out', targetDomain.id, 'objects');
                newNode.parameters['target_domain'] = targetDomain.id;
            }
            const matNodes = model.nodes.filter(n => n.id !== id && (n.type === 'Material' || (n.type as string).startsWith('MPMMaterial')));
            if (matNodes.length === 1) {
                const matNode = matNodes[0];
                addConn(matNode.id, 'out', id, 'material');
                newNode.parameters['material'] = matNode.id;
            }
        } else if (type === 'FSICoupler2D' || type === 'FSICoupler3D' || type === 'FEMFSICoupler3D') {
            const is2D = type === 'FSICoupler2D';
            const isFEM = type === 'FEMFSICoupler3D';
            const cfdSolver = model.nodes.find(n => n.id !== id && (is2D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver3D'));
            const structSolver = model.nodes.find(n => n.id !== id && (is2D ? n.type === 'MPMDomain2D' : (isFEM ? n.type === 'FEMDomain3D' : n.type === 'MPMDomain3D')));
            if (cfdSolver) addConn(cfdSolver.id, 'telemetry', id, 'cfd_in');
            if (structSolver) addConn(structSolver.id, 'telemetry', id, isFEM ? 'fem_in' : 'mpm_in');
        } else if (type === 'VirtualGauges' || type === 'TelemetryContour' || type === 'TelemetryGraph' || type === 'TelemetryText' || type === 'VTKOutput') {
            const solverNode = model.nodes.find(n => n.id !== id && ['CFDSolver3D', 'CFDSolver2D', 'CFDSolver', 'MPMDomain3D', 'MPMDomain2D', 'FEMDomain3D', 'FSICoupler3D', 'FSICoupler2D', 'FEMFSICoupler3D', 'MarineHarbourDomain'].includes(n.type));
            if (solverNode) {
                addConn(solverNode.id, 'telemetry', id, 'telemetry');
            }
        } else if (type === 'Remap1DTo2DNode' || type === 'RemapNode' || type === 'Remap1DTo3DNode' || type === 'Remap2DTo3DNode' || type === 'Remap3DTo3DNode') {
            const is3D = type === 'Remap1DTo3DNode' || type === 'Remap2DTo3DNode' || type === 'Remap3DTo3DNode';
            const targetSolver = model.nodes.find(n => n.id !== id && (is3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : n.type === 'CFDSolver2D'));
            if (targetSolver) {
                addConn(id, 'remap', targetSolver.id, 'remap');
                newNode.parameters['target_solver'] = targetSolver.id;
            }
            const isFrom2D = type === 'Remap2DTo3DNode';
            const isFrom3D = type === 'Remap3DTo3DNode';
            const localSourceSolver = model.nodes.find(n => n.id !== id && (!targetSolver || n.id !== targetSolver.id) && (isFrom3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (isFrom2D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver')));
            if (localSourceSolver) {
                addConn(localSourceSolver.id, 'telemetry', id, 'in');
                newNode.parameters['source_model_id'] = model.id;
            }
        }

        // Ensure the category and model containing the newly added node are expanded in the Pipeline Browser
        const matchCat = CATEGORIES.find(c => isNodeTypeInCategory(c.id, c.types, type));
        if (matchCat) {
            this.collapsedCategories.delete(matchCat.id);
        }
        this.collapsedModels.delete(model.id);
        this.saveSettings();

        this.stateManager.healModelGraph(model);
        this.stateManager.pushState(state);
        this.stateManager.selectNode(model.id, id);
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
    }

    private duplicateNode(model: Model, node: Node): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        const newId = this.stateManager.generateUniqueNodeId(node.type);
        const clonedParams = JSON.parse(JSON.stringify(node.parameters));
        if (clonedParams.name) clonedParams.name += ' (Copy)';

        const newNode: Node = {
            id: newId,
            type: node.type,
            x: (node.x || 100) + 40,
            y: (node.y || 100) + 40,
            displayMode: node.displayMode || 'expanded',
            inputs: JSON.parse(JSON.stringify(node.inputs || [])),
            outputs: JSON.parse(JSON.stringify(node.outputs || [])),
            parameters: clonedParams
        };

        state.nodes.push(newNode);
        model.nodes.push(newNode);
        this.stateManager.pushState(state);
        this.stateManager.selectNode(model.id, newId);
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
    }

    private showCopyToModelPopup(
        clientX: number,
        clientY: number,
        node: Node,
        sourceModel: Model,
        otherModels: Model[]
    ): void {
        const existing = document.querySelector('.pipeline-quick-popup');
        if (existing) existing.remove();

        const popup = document.createElement('div');
        popup.className = 'pipeline-quick-popup';
        popup.style.top = `${clientY + 4}px`;
        popup.style.left = `${Math.min(window.innerWidth - 300, Math.max(10, clientX))}px`;

        const header = document.createElement('div');
        header.className = 'pipeline-quick-popup-header';
        header.innerHTML = `<span>📋 Copy Entity to Model</span>`;
        popup.appendChild(header);

        const list = document.createElement('div');
        list.className = 'pipeline-quick-popup-list';

        otherModels.forEach(m => {
            const item = document.createElement('div');
            item.className = 'pipeline-quick-popup-item';
            const nodeCount = (m.nodes || []).length;
            item.innerHTML = `
                <div class="pipeline-quick-popup-item-label">${m.name || m.id}</div>
                <div class="pipeline-quick-popup-item-sublabel">${nodeCount} entities</div>
            `;
            item.addEventListener('click', () => {
                popup.remove();
                this.copyNodeToModel(node, sourceModel, m);
            });
            list.appendChild(item);
        });

        popup.appendChild(list);
        document.body.appendChild(popup);

        const closeHandler = (ev: MouseEvent) => {
            if (!popup.contains(ev.target as HTMLElement)) {
                popup.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private copyNodeToModel(node: Node, sourceModel: Model, targetModel: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        const newId = this.stateManager.generateUniqueNodeId(node.type);
        const clonedParams = JSON.parse(JSON.stringify(node.parameters || {}));
        if (clonedParams.name) {
            clonedParams.name += ` (from ${sourceModel.name || sourceModel.id})`;
        }

        // Calculate layout position in target model
        const targetNodes = targetModel.nodes || [];
        let newX = 100;
        let newY = 100;
        if (targetNodes.length > 0) {
            const maxX = Math.max(...targetNodes.map(n => n.x || 100));
            const lastNode = targetNodes.find(n => (n.x || 100) === maxX) || targetNodes[targetNodes.length - 1];
            newX = (lastNode.x || 100) + 320;
            newY = lastNode.y || 100;
        }

        // If the copied node references a material in sourceModel, also copy or link the material
        if (node.parameters?.material) {
            const srcMat = sourceModel.nodes.find(n => n.id === node.parameters.material);
            if (srcMat) {
                const tgtMat = targetModel.nodes.find(n => n.type === 'Material' && (n.parameters?.name === srcMat.parameters?.name || n.id === srcMat.id));
                if (!tgtMat) {
                    const newMatId = this.stateManager.generateUniqueNodeId('Material');
                    const clonedMat: Node = {
                        id: newMatId,
                        type: 'Material',
                        x: newX,
                        y: newY + 200,
                        displayMode: 'expanded',
                        inputs: JSON.parse(JSON.stringify(srcMat.inputs || [])),
                        outputs: JSON.parse(JSON.stringify(srcMat.outputs || [])),
                        parameters: JSON.parse(JSON.stringify(srcMat.parameters || {}))
                    };
                    state.nodes.push(clonedMat);
                    targetModel.nodes.push(clonedMat);
                    clonedParams.material = newMatId;
                } else {
                    clonedParams.material = tgtMat.id;
                }
            }
        }

        const newNode: Node = {
            id: newId,
            type: node.type,
            x: newX,
            y: newY,
            displayMode: node.displayMode || 'expanded',
            inputs: JSON.parse(JSON.stringify(node.inputs || [])),
            outputs: JSON.parse(JSON.stringify(node.outputs || [])),
            parameters: clonedParams
        };

        state.nodes.push(newNode);
        targetModel.nodes.push(newNode);

        // If copying an FEMObject3D into targetModel and targetModel has no FEMDomain3D, instantiate one
        if (node.type === 'FEMObject3D') {
            let femDomain = targetModel.nodes.find(n => n.type === 'FEMDomain3D');
            if (!femDomain) {
                const domId = this.stateManager.generateUniqueNodeId('FEMDomain3D');
                femDomain = {
                    id: domId,
                    type: 'FEMDomain3D',
                    x: newX - 320,
                    y: newY,
                    displayMode: 'expanded',
                    inputs: this.stateManager.getDefaultInputs('FEMDomain3D'),
                    outputs: this.stateManager.getDefaultOutputs('FEMDomain3D'),
                    parameters: {
                        ...this.stateManager.getDefaultParameters('FEMDomain3D'),
                        name: 'Structural FEM Domain',
                        device: 'gpu'
                    }
                };
                state.nodes.push(femDomain);
                targetModel.nodes.push(femDomain);
            }
            // Wire FEMObject3D to FEMDomain3D
            state.connections.push({ fromNode: newId, fromPort: 'out', toNode: femDomain.id, toPort: 'mesh' });
            targetModel.connections.push({ fromNode: newId, fromPort: 'out', toNode: femDomain.id, toPort: 'mesh' });
            // Wire material to FEMObject3D if available
            if (clonedParams.material) {
                state.connections.push({ fromNode: clonedParams.material, fromPort: 'out', toNode: newId, toPort: 'material' });
                targetModel.connections.push({ fromNode: clonedParams.material, fromPort: 'out', toNode: newId, toPort: 'material' });
            }
        } else if (node.type === 'FEMDomain3D') {
            // Also copy any connected FEMObject3D nodes from sourceModel
            const objConns = sourceModel.connections.filter(c => c.toNode === node.id && (c.toPort === 'mesh' || c.toPort === 'parts'));
            objConns.forEach(c => {
                const srcObj = sourceModel.nodes.find(n => n.id === c.fromNode);
                if (srcObj && (srcObj.type === 'FEMObject3D' || srcObj.type === 'LSDynaImporter3D')) {
                    this.copyNodeToModel(srcObj, sourceModel, targetModel);
                }
            });
        }

        this.stateManager.healModelGraph(targetModel);
        this.stateManager.pushState(state);
        this.stateManager.selectNode(targetModel.id, newId);
        this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
        this.render();
    }

    private showHarbourStructurePopup(anchorEl: HTMLElement, node: Node, model: Model): void {
        const existing = document.querySelector('.pipeline-quick-popup');
        if (existing) existing.remove();

        const popup = document.createElement('div');
        popup.className = 'pipeline-quick-popup';

        const rect = anchorEl.getBoundingClientRect();
        let top = rect.bottom + 4;
        let left = rect.left;
        if (left + 330 > window.innerWidth) {
            left = window.innerWidth - 340;
        }
        popup.style.top = `${top}px`;
        popup.style.left = `${Math.max(10, left)}px`;

        const header = document.createElement('div');
        header.className = 'pipeline-quick-popup-header';
        header.innerHTML = `<span>🏛️ Harbour Structural Components</span>`;
        popup.appendChild(header);

        const list = document.createElement('div');
        list.className = 'pipeline-quick-popup-list';

        // 1. Existing structural objects in this model
        const existingFEM = (model.nodes || []).filter(n => n.type === 'FEMObject3D' || n.type === 'FEMDomain3D' || n.type === 'FEMBeam3D' || n.type === 'LSDynaImporter3D');
        if (existingFEM.length > 0) {
            const secHdr = document.createElement('div');
            secHdr.className = 'pipeline-quick-popup-section';
            secHdr.textContent = 'Connected Solid Components:';
            secHdr.style.cssText = 'padding: 4px 8px; font-size: 11px; font-weight: 600; color: #94a3b8; text-transform: uppercase;';
            list.appendChild(secHdr);

            existingFEM.forEach(fn => {
                const item = document.createElement('div');
                item.className = 'pipeline-quick-popup-item';
                const label = fn.parameters?.name || fn.id;
                const sublabel = `${fn.type} · ${fn.parameters?.shape_type || 'Solid'}`;
                item.innerHTML = `
                    <div class="pipeline-quick-popup-item-label">🏛️ ${label}</div>
                    <div class="pipeline-quick-popup-item-sublabel">${sublabel}</div>
                `;
                item.addEventListener('click', () => {
                    popup.remove();
                    this.stateManager.selectNode(model.id, fn.id);
                    this.render();
                });
                list.appendChild(item);
            });
        }

        // 2. Action: 1-Click Instantiate Concrete Quay Wall
        const addWallItem = document.createElement('div');
        addWallItem.className = 'pipeline-quick-popup-item';
        addWallItem.style.borderTop = existingFEM.length > 0 ? '1px solid rgba(255,255,255,0.08)' : 'none';
        addWallItem.innerHTML = `
            <div class="pipeline-quick-popup-item-label" style="color: #5eead4; font-weight: 600;">+ Instantiate Concrete Quay Wall (Hex8)</div>
            <div class="pipeline-quick-popup-item-sublabel">Autocreates 30m×6m×14m B35 reinforced concrete block with clamped base</div>
        `;
        addWallItem.addEventListener('click', () => {
            popup.remove();
            this.instantiateConcreteQuayWall(node, model);
        });
        list.appendChild(addWallItem);

        // 3. Action: Copy Structure from another open model
        const otherModels = this.stateManager.getAllModels().filter(m => m.id !== model.id);
        const modelsWithFEM = otherModels.filter(m => (m.nodes || []).some(n => n.type === 'FEMObject3D' || n.type === 'FEMDomain3D'));
        if (modelsWithFEM.length > 0) {
            const copyHdr = document.createElement('div');
            copyHdr.className = 'pipeline-quick-popup-section';
            copyHdr.textContent = 'Copy from Open Models:';
            copyHdr.style.cssText = 'padding: 4px 8px; font-size: 11px; font-weight: 600; color: #94a3b8; text-transform: uppercase; margin-top: 4px;';
            list.appendChild(copyHdr);

            modelsWithFEM.forEach(m => {
                const femNodes = (m.nodes || []).filter(n => n.type === 'FEMObject3D' || n.type === 'FEMDomain3D');
                femNodes.forEach(fn => {
                    const item = document.createElement('div');
                    item.className = 'pipeline-quick-popup-item';
                    const nodeName = fn.parameters?.name || fn.id;
                    item.innerHTML = `
                        <div class="pipeline-quick-popup-item-label">📋 Copy "${nodeName}" from ${m.name || m.id}</div>
                        <div class="pipeline-quick-popup-item-sublabel">${fn.type} · Ready to import</div>
                    `;
                    item.addEventListener('click', () => {
                        popup.remove();
                        this.copyNodeToModel(fn, m, model);
                    });
                    list.appendChild(item);
                });
            });
        }

        popup.appendChild(list);
        document.body.appendChild(popup);

        const closeHandler = (ev: MouseEvent) => {
            if (!popup.contains(ev.target as HTMLElement)) {
                popup.remove();
                window.removeEventListener('click', closeHandler);
            }
        };
        setTimeout(() => window.addEventListener('click', closeHandler), 10);
    }

    private instantiateConcreteQuayWall(harbourNode: Node, model: Model): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        // 1. Ensure FEMDomain3D exists
        let femDomain = model.nodes.find(n => n.type === 'FEMDomain3D');
        if (!femDomain) {
            const femDomainId = this.stateManager.generateUniqueNodeId('FEMDomain3D');
            femDomain = {
                id: femDomainId,
                type: 'FEMDomain3D',
                x: (harbourNode.x || 100) + 320,
                y: (harbourNode.y || 100) - 150,
                displayMode: 'expanded',
                inputs: this.stateManager.getDefaultInputs('FEMDomain3D'),
                outputs: this.stateManager.getDefaultOutputs('FEMDomain3D'),
                parameters: {
                    ...this.stateManager.getDefaultParameters('FEMDomain3D'),
                    name: 'Structural FEM Domain',
                    device: 'gpu',
                    integration_scheme: 'OnePointFB',
                    convert_failed_elements_to_mpm: false
                }
            };
            state.nodes.push(femDomain);
            model.nodes.push(femDomain);
        }

        // 2. Ensure Reinforced Concrete Material exists
        let concreteMat = model.nodes.find(n => n.type === 'Material' && (n.parameters?.name?.includes('Concrete') || n.parameters?.preset?.includes('Concrete')));
        if (!concreteMat) {
            const concreteMatId = this.stateManager.generateUniqueNodeId('Material');
            concreteMat = {
                id: concreteMatId,
                type: 'Material',
                x: (harbourNode.x || 100) + 320,
                y: (harbourNode.y || 100) + 180,
                displayMode: 'expanded',
                inputs: this.stateManager.getDefaultInputs('Material'),
                outputs: this.stateManager.getDefaultOutputs('Material'),
                parameters: {
                    ...this.stateManager.getDefaultParameters('Material'),
                    name: 'Reinforced Concrete (B35)',
                    material_model: 'Hypoelastic',
                    density: 2400.0,
                    youngs_modulus: 30.0e9,
                    poissons_ratio: 0.20,
                    yield_stress: 35.0e6,
                    fc: 35.0e6,
                    ft: 3.2e6
                }
            };
            state.nodes.push(concreteMat);
            model.nodes.push(concreteMat);
        }

        // 3. Create Concrete Quay Wall FEMObject3D
        const quayWallId = this.stateManager.generateUniqueNodeId('FEMObject3D');
        const quayWallNode: Node = {
            id: quayWallId,
            type: 'FEMObject3D',
            x: (harbourNode.x || 100) + 640,
            y: (harbourNode.y || 100),
            displayMode: 'expanded',
            inputs: this.stateManager.getDefaultInputs('FEMObject3D'),
            outputs: this.stateManager.getDefaultOutputs('FEMObject3D'),
            parameters: {
                ...this.stateManager.getDefaultParameters('FEMObject3D'),
                name: 'Concrete Quay Wall',
                shape_type: 'Box',
                origin_mode: 'Center',
                boundary_condition: 'Clamped',
                pos_x: 20.0,
                pos_y: 0.0,
                pos_z: 7.0,
                size_x: 6.0,
                size_y: 30.0,
                size_z: 14.0,
                nx: 12,
                ny: 30,
                nz: 28,
                material: concreteMat.id
            }
        };
        state.nodes.push(quayWallNode);
        model.nodes.push(quayWallNode);

        // 4. Wire connections
        state.connections.push({ fromNode: concreteMat.id, fromPort: 'out', toNode: quayWallId, toPort: 'material' });
        model.connections.push({ fromNode: concreteMat.id, fromPort: 'out', toNode: quayWallId, toPort: 'material' });

        state.connections.push({ fromNode: quayWallId, fromPort: 'out', toNode: femDomain.id, toPort: 'mesh' });
        model.connections.push({ fromNode: quayWallId, fromPort: 'out', toNode: femDomain.id, toPort: 'mesh' });

        // 5. Update graph and trigger re-render
        this.stateManager.healModelGraph(model);
        this.stateManager.pushState(state);
        this.stateManager.selectNode(model.id, quayWallId);
        this.stateManager.setModelStatus(model.id, 'UNINITIALIZED');
        this.render();
    }

    private cloneMPMModelAsVoxelFEM(sourceModel: Model, sourceMpmDomain: Node): void {
        const clonedModel = this.stateManager.duplicateModel(sourceModel.id);
        if (!clonedModel) return;

        const appState = this.stateManager.getAppState();
        const targetModel = appState.models[clonedModel.id] || clonedModel;

        // 1. Rename cloned sibling model clearly as FEM 3D (Voxel Pinball)
        const baseName = (sourceModel.name || 'Model').replace(/\s*\(MPM.*?\)/i, '').trim();
        targetModel.name = baseName.includes('Voxel FEM') ? `${baseName} Copy` : `${baseName} (Voxel FEM Pinball)`;

        const mapDomainBC = (val: any): string => {
            const s = String(val || 'Infinite');
            if (s === 'FreeSlip' || s === 'Reflecting' || s === 'Symmetry') return 'Reflecting';
            if (s === 'Sticky' || s === 'NoSlip' || s === 'RigidWall' || s === 'Rigid Wall') return 'RigidWall';
            if (s === 'Transmitting' || s === 'Terminate' || s === 'Outflow' || s === 'Absorbing') return 'Transmitting';
            return 'Infinite';
        };

        const clonedMesh = targetModel.nodes.find(n => isDomainMesh3DNode(n.type));
        const defaultVoxelSize = Number(clonedMesh?.parameters?.cell_size ?? sourceMpmDomain.parameters?.cell_size ?? 0.0);

        // 2. Convert MPMDomain3D -> FEMDomain3D, MPMObject3D -> FEMObject3D, SparseDomainMesh3D -> DomainMesh3D (FEM Voxel Grid)
        const femDomainDefaults = this.stateManager.getDefaultParameters('FEMDomain3D');
        const femObjDefaults = this.stateManager.getDefaultParameters('FEMObject3D');
        const removedNodeIds = new Set<string>();
        let newFemDomainId = '';

        for (const n of targetModel.nodes) {
            if (n.type === 'MPMDomain3D') {
                n.type = 'FEMDomain3D';
                newFemDomainId = n.id;
                const oldP = n.parameters || {};
                const oldName = String(oldP.name || '');
                const femDomName = /mpm/i.test(oldName)
                    ? oldName.replace(/mpm/ig, 'FEM Pinball')
                    : 'FEM Domain 3D (Pinball)';
                n.parameters = {
                    ...femDomainDefaults,
                    name: femDomName,
                    device: oldP.device || 'cuda',
                    precision: oldP.precision || 'single',
                    cfl: Math.min(Number(oldP.cfl ?? 0.5), 0.6),
                    endtime: Number(oldP.endtime ?? 1.0),
                    contact_search_method: 'Element Pinball (Eroding Self-Contact)',
                    pinball_radius_scale: 1.0,
                    erode_to_pinballs: true,
                    crack_open_erosion_ratio: 1.30,
                    element_topology: 'Hex8',
                    integration_scheme: 'OnePointFB',
                    hourglass_model: 'FlanaganBelytschkoViscous',
                    hourglass_coeff: 0.10,
                    enable_directional_crack_band: true,
                    enable_nonlocal_damage: true,
                    merge_coincident_nodes: false,
                    enable_cohesive_splitting: false,
                    enable_timestep_erosion: true,
                    timestep_erosion_factor: 0.25,
                    min_volume_ratio: 0.10,
                    voxel_size: clonedMesh ? 0.0 : defaultVoxelSize,
                    voxel_grid: clonedMesh ? clonedMesh.id : '',
                    bc_x_min: mapDomainBC(oldP.bc_x_min ?? clonedMesh?.parameters?.bc_x_min),
                    bc_x_max: mapDomainBC(oldP.bc_x_max ?? clonedMesh?.parameters?.bc_x_max),
                    bc_y_min: mapDomainBC(oldP.bc_y_min ?? clonedMesh?.parameters?.bc_y_min),
                    bc_y_max: mapDomainBC(oldP.bc_y_max ?? clonedMesh?.parameters?.bc_y_max),
                    bc_z_min: mapDomainBC(oldP.bc_z_min ?? clonedMesh?.parameters?.bc_z_min),
                    bc_z_max: mapDomainBC(oldP.bc_z_max ?? clonedMesh?.parameters?.bc_z_max)
                };
            } else if (isDomainMesh3DNode(n.type)) {
                // Convert MPM Background Grid / SparseDomainMesh3D into a clearly labeled FEM Voxel Grid
                n.type = 'DomainMesh3D';
                const oldGridName = String(n.parameters?.name || '');
                n.parameters = {
                    ...n.parameters,
                    name: /mpm/i.test(oldGridName)
                        ? oldGridName.replace(/mpm/ig, 'FEM Voxel')
                        : (oldGridName ? `${oldGridName} (FEM Voxel Grid)` : 'FEM Voxel Grid')
                };
            } else if (n.type === 'MPMObject3D') {
                n.type = 'FEMObject3D';
                const oldP = n.parameters || {};
                const rawShape = String(oldP.shape_type || oldP.shape || (oldP.stl_file ? 'STL' : 'Box'));
                const meshSource = rawShape === 'STL' ? 'STL File'
                    : (rawShape === 'Cylinder' ? 'Cylinder Generator'
                    : (rawShape === 'Sphere' ? 'Sphere Generator' : 'Box Generator'));
                // MPM primitives (Box/Plate/Cylinder/Sphere) are always centered on (pos_x, pos_y, pos_z),
                // whereas FEM treats 'CAD Origin' as Min Corner on Boxes. Preserve 'CAD Origin' only for STL.
                const resolvedOriginMode = rawShape === 'STL' ? (oldP.origin_mode || 'CAD Origin') : 'Center';
                let nx = Number(oldP.nx ?? femObjDefaults.nx ?? 10);
                let ny = Number(oldP.ny ?? femObjDefaults.ny ?? 10);
                let nz = Number(oldP.nz ?? femObjDefaults.nz ?? 10);
                if (defaultVoxelSize > 1e-9) {
                    if (rawShape === 'Box' || rawShape === 'Plate') {
                        const lx = Number(oldP.size_x ?? femObjDefaults.size_x ?? 0.2);
                        const ly = Number(oldP.size_y ?? femObjDefaults.size_y ?? 0.2);
                        const lz = Number(oldP.size_z ?? femObjDefaults.size_z ?? 0.2);
                        nx = Math.max(1, Math.min(512, Math.round(lx / defaultVoxelSize)));
                        ny = Math.max(1, Math.min(512, Math.round(ly / defaultVoxelSize)));
                        nz = Math.max(1, Math.min(512, Math.round(lz / defaultVoxelSize)));
                    } else if (rawShape === 'Cylinder') {
                        const rad = Number(oldP.radius ?? (Number(oldP.size_x ?? 0.2) * 0.5));
                        const ht = Number(oldP.height ?? oldP.size_z ?? 0.2);
                        nx = Math.max(2, Math.min(128, Math.round(rad / defaultVoxelSize)));
                        nz = Math.max(1, Math.min(512, Math.round(ht / defaultVoxelSize)));
                    }
                }
                const cleanOldP: Record<string, any> = { ...oldP };
                for (const mpmOnlyKey of ['velocity_group', 'particle_distribution', 'boundary_filling', 'ppc', 'clip_z_min', 'clip_z_max', 'voxelization_method']) {
                    delete cleanOldP[mpmOnlyKey];
                }
                n.parameters = {
                    ...femObjDefaults,
                    ...cleanOldP,
                    name: String(oldP.name || 'FEM Object 3D').replace(/mpm/ig, 'FEM'),
                    shape_type: rawShape,
                    mesh_source: meshSource,
                    origin_mode: resolvedOriginMode,
                    element_topology: 'Inherit Domain',
                    enable_cohesive_splitting: false,
                    nx,
                    ny,
                    nz,
                    // 0 = inherit Global FEM Voxel Size from FEM Voxel Grid / Domain (or override per object)
                    voxel_size: 0.0,
                    voxel_grid: clonedMesh ? clonedMesh.id : ''
                };
            } else if (n.type === 'MPMContactCoupler3D') {
                removedNodeIds.add(n.id);
            } else if (n.type === 'Material') {
                // Skip energetic and fluid (Air / Water) materials; preserve user strain/stress erosion settings on structural solids
                const matModel = String(n.parameters?.material_model || '');
                const matType = String(n.parameters?.material_type || '');
                const isEnergeticOrFluid = isExplosiveMaterialNode(n) || isJWLMaterialNode(n) ||
                    matModel === 'Ideal Gas' || matModel === 'Tait Water' || matType === 'Air' || matType === 'Fluid';
                if (!isEnergeticOrFluid) {
                    n.parameters = {
                        ...n.parameters,
                        enable_cohesive_splitting: false,
                        enable_timestep_erosion: n.parameters?.enable_timestep_erosion ?? true,
                        timestep_erosion_factor: Math.max(0.20, Number(n.parameters?.timestep_erosion_factor ?? 0.25)),
                        min_volume_ratio: Math.max(0.05, Number(n.parameters?.min_volume_ratio ?? 0.10)),
                        enable_damage_erosion: n.parameters?.enable_damage_erosion ?? true
                    };
                }
            }
        }

        if (removedNodeIds.size > 0) {
            targetModel.nodes = targetModel.nodes.filter(n => !removedNodeIds.has(n.id));
            targetModel.connections = targetModel.connections.filter(c => !removedNodeIds.has(c.fromNode) && !removedNodeIds.has(c.toNode));
        }

        this.stateManager.healModelGraph(targetModel);

        // Collapse original MPM model and focus/expand the new Voxel FEM model so the switch is unmistakable
        this.collapsedModels.add(sourceModel.id);
        this.collapsedModels.delete(targetModel.id);
        this.activeModelId = targetModel.id;
        this.saveSettings();

        this.stateManager.setActiveModel(targetModel.id);
        this.stateManager.pushAppState(appState);
        if (newFemDomainId) {
            this.stateManager.selectNode(targetModel.id, newFemDomainId);
        }
        this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
        this.render();

        // Scroll the newly created FEM 3D model card into view
        requestAnimationFrame(() => {
            const cardEl = this.rootElement?.querySelector(`.pipeline-model-card[data-model-id="${targetModel.id}"]`) as HTMLElement | null;
            cardEl?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
    }

    private convertParticleSolverDomain3D(sourceModel: Model, domainNode: Node, targetType: 'SPHDomain3D' | 'MPMDomain3D'): void {
        if (domainNode.type === targetType) return;

        const appState = this.stateManager.getAppState();
        const targetModel = appState.models[sourceModel.id] || sourceModel;
        const targetNode = targetModel.nodes.find(n => n.id === domainNode.id);
        if (!targetNode) return;

        const oldP = { ...(targetNode.parameters || {}) };
        const defaults = this.stateManager.getDefaultParameters(targetType);
        const meshNode = targetModel.nodes.find(n =>
            isDomainMesh3DNode(n.type) &&
            targetModel.connections.some(c =>
                (c.fromNode === n.id && c.toNode === targetNode.id) ||
                (c.toNode === n.id && c.fromNode === targetNode.id)
            )
        ) || targetModel.nodes.find(n => isDomainMesh3DNode(n.type));

        const oldName = String(oldP.name || '');
        if (targetType === 'SPHDomain3D') {
            const mapSphBC = (v: any): string => {
                const s = String(v || 'Transmitting');
                if (s === 'Reflecting' || s === 'Symmetry') return 'Reflecting';
                if (s === 'FreeSlip') return 'FreeSlip';
                if (s === 'Sticky' || s === 'NoSlip' || s === 'RigidWall' || s === 'Rigid Wall') return 'Sticky';
                return 'Transmitting';
            };
            const rawDev = String(oldP.device || 'gpu').toLowerCase();
            const rawPrec = String(oldP.precision || 'FP32').toLowerCase();
            const newName = /mpm/i.test(oldName)
                ? oldName.replace(/mpm/ig, 'γ-SPH')
                : (oldName || 'Gamma-SPH Solver 3D');

            targetNode.type = 'SPHDomain3D';
            targetNode.parameters = {
                ...defaults,
                name: newName,
                device: (rawDev === 'cpu') ? 'cpu' : 'gpu',
                precision: (rawPrec === 'double' || rawPrec === 'fp64') ? 'FP64' : 'FP32',
                ppc: Number(oldP.ppc ?? defaults.ppc ?? 8),
                particle_distribution: oldP.particle_distribution || defaults.particle_distribution || 'Hexagonal',
                boundary_filling: oldP.boundary_filling || defaults.boundary_filling || 'Stairstepped',
                cfl: Math.min(0.8, Math.max(0.05, Number(oldP.cfl ?? defaults.cfl ?? 0.40))),
                endtime: Number(oldP.endtime ?? defaults.endtime ?? 1.0),
                smooth_plastic_strain: parseParamBool(oldP.smooth_plastic_strain, false),
                nonlocal_radius: Number(oldP.nonlocal_radius ?? 0.0),
                enable_frictional_heating: parseParamBool(oldP.enable_frictional_heating, false),
                enable_thermal_conduction: parseParamBool(oldP.enable_thermal_conduction, false),
                enable_impact_welding: parseParamBool(oldP.enable_impact_welding, false),
                contact_friction: Number(oldP.dem_friction ?? oldP.contact_friction ?? defaults.contact_friction ?? 0.20),
                connected_detonators: oldP.connected_detonators || '',
                slices: oldP.slices,
                bc_x_min: mapSphBC(oldP.bc_x_min ?? meshNode?.parameters?.bc_x_min),
                bc_x_max: mapSphBC(oldP.bc_x_max ?? meshNode?.parameters?.bc_x_max),
                bc_y_min: mapSphBC(oldP.bc_y_min ?? meshNode?.parameters?.bc_y_min),
                bc_y_max: mapSphBC(oldP.bc_y_max ?? meshNode?.parameters?.bc_y_max),
                bc_z_min: mapSphBC(oldP.bc_z_min ?? meshNode?.parameters?.bc_z_min),
                bc_z_max: mapSphBC(oldP.bc_z_max ?? meshNode?.parameters?.bc_z_max)
            };
            for (const obj of targetModel.nodes) {
                if (isParticleObject3DNode(obj.type) && obj.parameters?.name && /mpm/i.test(String(obj.parameters.name))) {
                    obj.parameters = {
                        ...obj.parameters,
                        name: String(obj.parameters.name).replace(/mpm/ig, 'γ-SPH')
                    };
                }
            }
        } else {
            const toEnabledStr = (v: any): string => parseParamBool(v, false) ? 'Enabled' : 'Disabled';
            const rawDev = String(oldP.device || 'gpu').toLowerCase();
            const rawPrec = String(oldP.precision || 'single').toLowerCase();
            const newName = /(?:gamma-sph|γ-sph|sph)/i.test(oldName)
                ? oldName.replace(/(?:gamma-sph|γ-sph|sph)/ig, 'MPM')
                : (oldName || 'MPM Domain 3D');

            targetNode.type = 'MPMDomain3D';
            targetNode.parameters = {
                ...defaults,
                name: newName,
                device: (rawDev === 'cpu') ? 'cpu' : 'gpu',
                precision: (rawPrec === 'double' || rawPrec === 'fp64') ? 'double' : 'single',
                ppc: Number(oldP.ppc ?? defaults.ppc ?? 8),
                particle_distribution: oldP.particle_distribution || defaults.particle_distribution || 'Hexagonal',
                boundary_filling: oldP.boundary_filling || defaults.boundary_filling || 'Stairstepped',
                cfl: Number(oldP.cfl ?? defaults.cfl ?? 0.40),
                endtime: Number(oldP.endtime ?? defaults.endtime ?? 1.0),
                smooth_plastic_strain: toEnabledStr(oldP.smooth_plastic_strain),
                nonlocal_radius: Number(oldP.nonlocal_radius ?? 0.0),
                enable_frictional_heating: toEnabledStr(oldP.enable_frictional_heating),
                enable_thermal_conduction: toEnabledStr(oldP.enable_thermal_conduction),
                enable_impact_welding: toEnabledStr(oldP.enable_impact_welding),
                dem_friction: Number(oldP.contact_friction ?? defaults.dem_friction ?? 0.25),
                mpm_formulation: String(oldP.ale_mode || '').includes('Total Lagrangian')
                    ? 'Total Lagrangian (TLMPM)'
                    : 'Updated Lagrangian (ULMPM)',
                connected_detonators: oldP.connected_detonators || '',
                slices: oldP.slices
            };

            // If switching back to MPMDomain3D and no DomainMesh3D exists yet, auto-create a fitted background grid!
            if (!meshNode) {
                let xmin = -0.5, xmax = 0.5, ymin = -0.5, ymax = 0.5, zmin = -0.5, zmax = 0.5;
                const objs = targetModel.nodes.filter(n => n.type === 'MPMObject3D' || n.type === 'SPHObject3D');
                if (objs.length > 0) {
                    xmin = Infinity; ymin = Infinity; zmin = Infinity;
                    xmax = -Infinity; ymax = -Infinity; zmax = -Infinity;
                    for (const obj of objs) {
                        const p = obj.parameters || {};
                        const px = Number(p.pos_x ?? 0), py = Number(p.pos_y ?? 0), pz = Number(p.pos_z ?? 0);
                        const rx = Math.max(Number(p.radius ?? 0), Number(p.size_x ?? 0.2) * 0.5, 0.05);
                        const ry = Math.max(Number(p.radius ?? 0), Number(p.size_y ?? 0.2) * 0.5, 0.05);
                        const rz = Math.max(Number(p.radius ?? 0), Number(p.height ?? p.size_z ?? 0.2) * 0.5, 0.05);
                        xmin = Math.min(xmin, px - rx); xmax = Math.max(xmax, px + rx);
                        ymin = Math.min(ymin, py - ry); ymax = Math.max(ymax, py + ry);
                        zmin = Math.min(zmin, pz - rz); zmax = Math.max(zmax, pz + rz);
                    }
                    xmin -= 0.2; xmax += 0.2;
                    ymin -= 0.2; ymax += 0.2;
                    zmin -= 0.2; zmax += 0.2;
                }
                const ppc = Math.max(1, Number(targetNode.parameters.ppc ?? 8));
                const rawDp = Number(oldP.particle_spacing ?? 0);
                const cellSize = rawDp > 0 ? Number((rawDp * Math.cbrt(ppc)).toPrecision(4)) : 0.02;
                const meshDefaults = this.stateManager.getDefaultParameters('DomainMesh3D');
                const newMeshId = `DomainMesh3D_${Date.now().toString(36)}`;
                targetModel.nodes.push({
                    id: newMeshId,
                    type: 'DomainMesh3D',
                    x: (targetNode.x ?? 200) - 260,
                    y: targetNode.y ?? 160,
                    inputs: this.stateManager.getDefaultInputs('DomainMesh3D'),
                    outputs: this.stateManager.getDefaultOutputs('DomainMesh3D'),
                    parameters: {
                        ...meshDefaults,
                        name: 'Auto-Fitted MPM Background Grid',
                        xmin, xmax, ymin, ymax, zmin, zmax,
                        cell_size: cellSize,
                        bc_x_min: oldP.bc_x_min || 'Transmitting',
                        bc_x_max: oldP.bc_x_max || 'Transmitting',
                        bc_y_min: oldP.bc_y_min || 'Transmitting',
                        bc_y_max: oldP.bc_y_max || 'Transmitting',
                        bc_z_min: oldP.bc_z_min || 'Transmitting',
                        bc_z_max: oldP.bc_z_max || 'Transmitting'
                    }
                });
                targetModel.connections.push({
                    fromNode: newMeshId,
                    fromPort: 'mesh',
                    toNode: targetNode.id,
                    toPort: 'mesh'
                });
            }

            // Convert any SPHObject3D nodes in this model to MPMObject3D so MPMDomain3D validates & runs seamlessly
            const mpmObjDefaults = this.stateManager.getDefaultParameters('MPMObject3D');
            for (const obj of targetModel.nodes) {
                if (obj.type === 'SPHObject3D') {
                    const op = { ...(obj.parameters || {}) };
                    delete op.ale_mode_override;
                    delete op.is_rigid;
                    delete op.is_fixed;
                    obj.type = 'MPMObject3D';
                    obj.inputs = this.stateManager.getDefaultInputs('MPMObject3D');
                    obj.outputs = this.stateManager.getDefaultOutputs('MPMObject3D');
                    obj.parameters = {
                        ...mpmObjDefaults,
                        ...op,
                        name: String(op.name || 'MPM Object 3D').replace(/sph/ig, 'MPM')
                    };
                }
            }
        }

        targetNode.inputs = this.stateManager.getDefaultInputs(targetType);
        targetNode.outputs = this.stateManager.getDefaultOutputs(targetType);
        this.stateManager.healModelGraph(targetModel);
        this.activeModelId = targetModel.id;
        this.stateManager.setActiveModel(targetModel.id);
        this.stateManager.pushAppState(appState);
        this.stateManager.selectNode(targetModel.id, targetNode.id);
        this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
        this.render();
    }

    public destroy(): void {
        if (this.renderRafId !== null) {
            cancelAnimationFrame(this.renderRafId);
            this.renderRafId = null;
        }
        this.stateManager.offStateChange(this.stateListener);
        this.stateManager.offSelectionChange(this.selectionListener);
        this.stateManager.offSliceSelectionChange(this.sliceSelectionListener);
        this.stateManager.offGaugeSelectionChange(this.gaugeSelectionListener);
        this.stateManager.offModelStatusChange(this.modelStatusListener);
        this.container.innerHTML = '';
    }
}
