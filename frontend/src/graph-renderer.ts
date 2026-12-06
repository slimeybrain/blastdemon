import { SimulationState, Node, Connection, Port, NodeType, isDomainMesh3DNode, isDomainMesh2DNode } from './types.js';
import { StateManager, NODE_DEFAULT_PARAMETERS, getMeshDisplayHTML, getMPMDisplayHTML, getFEMDisplayHTML, getGeometryDisplayHTML, getCouplerDisplayHTML, getTelemetryDisplayHTML, getTelemetryHeader, getMaterialDisplayHTML, isExplosiveMaterialNode, syncMPMMaterialParameters, formatMaterialSummary, getCompatibleMaterialsForNode, resolveResourcePath } from './state-manager.js';
import { Telemetry3DViewport } from './telemetry-3d-viewport.js';
import { validateSimulationState } from './validation.js';
import { HostFileBrowserModal, FileFilterPreset, showRecentFoldersQuickMenu, recordRecentFolder } from './host-file-browser.js';
import { CustomDialog } from './custom-dialog.js';
import { MPM_MATERIAL_PRESET_NAMES, MPM_MATERIAL_PRESETS, MPM_MATERIAL_CATEGORIES, MPM_MATERIAL_PARAM_INFO, getConstitutiveModels, getPresetsForConstitutiveModel, getCategorizedPresetsForModel, getDefaultPresetForModel } from './mpm-presets.js';
import { EXPLOSIVE_PRESETS } from './property-grid.js';
import { getParameterInfo, getNodeDefinition, getNodeDescription as getMasterNodeDescription, showParameterPopover, getSolverScope, getSolverBadgeHTML, getParamKeysForNode, shouldSkipNodeParameter, getNodeSectionInfo, PARAMETER_DEFINITIONS, resolveModelContext } from './parameter-definitions.js';
import { FEMSetupModal } from './fem-setup-modal.js';
import { TRANSFER_SCHEME_OPTIONS_INHERITING, TRANSFER_SCHEME_OPTIONS_EXPLICIT } from './transfer-scheme.js';

const DEFAULT_QUANTITY_RANGES: Record<string, [number, number]> = {
    pressure: [101325.0, 101325.0 * 100.0],
    density: [1.2, 100.0],
    velocity: [0.0, 1000.0],
    energy: [200000.0, 10000000.0],
    species1: [0.0, 1.0],
    species2: [0.0, 1.0],
    species3: [0.0, 1.0],
    solid: [0.0, 1.0],
    overpressure: [0.0, 101325.0 * 99.0],
    impulse: [0.0, 10000.0],
    peak_overpressure: [0.0, 101325.0 * 99.0],
    peak_impulse: [0.0, 10000.0],
    vonMises: [0.0, 500000000.0],
    plasticStrain: [0.0, 1.0],
    plastic_strain: [0.0, 1.0],
    damage: [0.0, 1.0],
    has_failed: [0.0, 1.0],
    object_id: [0.0, 10.0]
};


const SVG_ICONS = {
    horiz: `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" style="display:block;"><rect x="1" y="4" width="5" height="8" rx="1"/><rect x="10" y="4" width="5" height="8" rx="1"/><path d="M6 8h4"/></svg>`,
    vert: `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" style="display:block;"><rect x="4" y="1" width="8" height="5" rx="1"/><rect x="4" y="10" width="8" height="5" rx="1"/><path d="M8 6v4"/></svg>`,
    info: `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" style="display:block;"><rect x="2" y="2" width="12" height="12" rx="1.5"/><path d="M8 7v4" stroke-width="1.5"/><circle cx="8" cy="4.5" r="0.75" fill="currentColor"/></svg>`,
    compact: `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" style="display:block;"><rect x="2" y="6" width="12" height="4" rx="1"/></svg>`,
    normal: `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" style="display:block;"><rect x="2" y="4" width="12" height="8" rx="1"/><path d="M2 7h12"/></svg>`,
    expanded: `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" style="display:block;"><rect x="2" y="2" width="12" height="12" rx="1.5"/><path d="M2 5h12M2 9h12"/></svg>`
};

export class GraphRenderer {
    public viewport: HTMLElement;
    private container: HTMLElement;
    private svg: SVGSVGElement;
    private stateManager: StateManager;
    private panelId: string;

    private zoom: number = 1.25;
    private panX: number = 0;
    private panY: number = 0;
    private hasInitializedViewport: boolean = false;
    private hasSavedZoomPan: boolean = false;
    private viewportSaveTimeout: any = null;

    private isPanning: boolean = false;
    private isDraggingNode: boolean = false;
    private draggedNodeId: string | null = null;
    private dragOffsetX: number = 0;
    private dragOffsetY: number = 0;

    private selectedNodeIds: Set<string> = new Set();
    private selectedModelId: string | null = null;
    private lastMouseWorldPosition: { x: number, y: number } | null = null;
    private isDraggingModel: boolean = false;
    private draggedModelId: string | null = null;
    private dragStartWorldX: number = 0;
    private dragStartWorldY: number = 0;
    private draggedNodesStartPositions: Map<string, { x: number, y: number }> = new Map();

    private isDraggingWire: boolean = false;
    private dragSourceNodeId: string | null = null;
    private dragSourcePortId: string | null = null;
    private dragSourceIsInput: boolean = false;
    private mouseWorldPosition: { x: number, y: number } = { x: 0, y: 0 };
    private hoveredPort: { nodeId: string, portId: string, isInput: boolean } | null = null;

    private nodeElements: Map<string, HTMLElement> = new Map();
    private nodeWorkers: Map<string, Worker> = new Map();
    private viewport3Ds: Map<string, Telemetry3DViewport> = new Map();
    private currentSTLPaths: Map<string, string | null> = new Map();
    private openListener: (() => void) | null = null;
    private viewportRanges: Map<string, { min: number, max: number }> = new Map();
    private viewportDomains: Map<string, { xmin: number, xmax: number, ymin: number, ymax: number, zmin: number, zmax: number }> = new Map();
    private graphFrameCounters: Map<string, number> = new Map();
    /** Set of node IDs whose resize handle is currently being dragged by the user. */
    private nodeUserResizing: Set<string> = new Set();
    private lastMouseX: number = 0;
    private lastMouseY: number = 0;
    /** Cached port offsets { dx, dy } relative to node origin to prevent forced layout thrashing. */
    private portOffsets: Map<string, { dx: number, dy: number }> = new Map();
    /** Pending requestAnimationFrame handle for deferred wire redraws. */
    private connectionRafId: number | null = null;

    private expandedSliceIndices = new Set<string>(); // "nodeId-sliceIdx"
    private collapsedMaterialSections: Set<string> = new Set(); // "nodeId:sectionTitle"
    private initializedVTKSections: Set<string> = new Set();
    private initializedNodeSections: Set<string> = new Set();
    private gaugesPanelOpen: Map<string, boolean> = new Map();
    private focusedPrimitiveIndexMap: Map<string, number> = new Map();
    private gaugesActiveTab: Map<string, 'list' | 'settings'> = new Map();
    private tabbedFromId: string | null = null;
    private isTabbingForward: boolean = false;
    private isTabbingBackward: boolean = false;
    private pressedEnterOnId: string | null = null;
    private focusedChartNodeId: string | null = null;
    private gaugesZoomedOrPanned: Map<string, boolean> = new Map();
    private gaugesZoomMinX: Map<string, number> = new Map();
    private gaugesZoomMaxX: Map<string, number> = new Map();
    private gaugesIsDragging: Map<string, boolean> = new Map();
    private gaugesDragStartX: Map<string, number> = new Map();
    private gaugesDragStartMinX: Map<string, number> = new Map();
    private gaugesDragStartMaxX: Map<string, number> = new Map();
    private gaugesPanelWidth: Map<string, number> = new Map();


    private selectedNodeId: string | null = null;
    private selectedConnection: Connection | null = null;
    private detachedConnection: Connection | null = null;
    private spacePressed: boolean = false;
    private snapToGrid: boolean = true;
    private showGrid: boolean = true;
    private gridSpacing: number = 20;

    public setSnapToGrid(enabled: boolean): void {
        this.snapToGrid = enabled;
        this.stateManager.updatePanelOptions(this.panelId, { snapToGrid: enabled });
    }

    public setShowGrid(enabled: boolean): void {
        this.showGrid = enabled;
        this.updateGridBackground();
        this.stateManager.updatePanelOptions(this.panelId, { showGrid: enabled });
    }

    public setGridSpacing(spacing: number): void {
        this.gridSpacing = spacing;
        this.updateGridBackground();
        this.stateManager.updatePanelOptions(this.panelId, { gridSpacing: spacing });
    }

    private updateGridBackground(): void {
        if (this.showGrid) {
            this.viewport.style.backgroundImage = `
                linear-gradient(to right, rgba(255, 255, 255, 0.05) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(255, 255, 255, 0.05) 1px, transparent 1px)
            `;
            this.viewport.style.backgroundSize = `${this.gridSpacing * this.zoom}px ${this.gridSpacing * this.zoom}px`;
            this.viewport.style.backgroundPosition = `${this.panX}px ${this.panY}px`;
        } else {
            this.viewport.style.backgroundImage = '';
            this.viewport.style.backgroundSize = '';
            this.viewport.style.backgroundPosition = '';
        }
    }

    private layoutOrientation: 'HORIZ' | 'VERT' = 'HORIZ';

    public onNodeSelected: ((nodeId: string | null) => void) | null = null;

    private eventListeners: { target: EventTarget, type: string, listener: EventListener }[] = [];
    private resizeObserver: ResizeObserver | null = null;
    private nodeResizeObserver: ResizeObserver | null = null;

    private stateListener = () => this.render();
    private resizeTimeout: any = null;
    private telemetryListener = (nodeId: string, data: any) => this.handleTelemetryUpdate(nodeId, data);
    private selectionListener = (nodeId: string | null) => this.handleSelectionChange(nodeId);

    constructor(parent: HTMLElement, stateManager: StateManager, panelId: string) {
        this.stateManager = stateManager;
        this.panelId = panelId;

        this.viewport = document.createElement('div');
        this.viewport.id = 'graph-viewport';
        this.viewport.className = 'panel-content';
        this.viewport.style.overflow = 'hidden';
        this.viewport.style.cursor = 'crosshair';
        this.viewport.style.flex = '1';
        this.viewport.style.position = 'relative';

        this.container = document.createElement('div');
        this.container.id = 'canvas-container';
        this.container.style.position = 'relative';
        this.container.style.transformOrigin = '0 0';
        this.container.style.width = '100%';
        this.container.style.height = '100%';
        this.container.style.zIndex = '0';

        this.svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg') as unknown as SVGSVGElement;
        this.svg.id = 'edge-svg';
        this.svg.style.zIndex = '1';
        this.svg.style.overflow = 'visible';
        this.svg.style.position = 'absolute';
        this.svg.style.top = '0';
        this.svg.style.left = '0';
        this.svg.style.width = '100%';
        this.svg.style.height = '100%';
        this.svg.style.pointerEvents = 'none';

        this.container.appendChild(this.svg);
        this.viewport.appendChild(this.container);
        parent.appendChild(this.viewport);

        this.initEventListeners();
        
        const net = (window as any).networkManager;
        if (net) {
            this.openListener = () => {
                this.currentSTLPaths.clear();
                this.render();
            };
            net.onOpen(this.openListener);
        }
        
        // Load settings from panel options state
        const state = this.stateManager.getCurrentState();
        if (state) {
            const findPanelNode = (layout: any, id: string): any => {
                if (layout.type === 'panel') return layout.id === id ? layout : null;
                return findPanelNode(layout.firstChild, id) || findPanelNode(layout.secondChild, id);
            };
            const panel = findPanelNode(state.layout, this.panelId);
            if (panel && panel.options) {
                if (panel.options.layoutOrientation !== undefined) this.layoutOrientation = panel.options.layoutOrientation;
                if (panel.options.showGrid !== undefined) this.showGrid = panel.options.showGrid;
                if (panel.options.snapToGrid !== undefined) this.snapToGrid = panel.options.snapToGrid;
                if (panel.options.gridSpacing !== undefined) this.gridSpacing = panel.options.gridSpacing;
                if (panel.options.zoom !== undefined) {
                    this.zoom = panel.options.zoom;
                    this.hasSavedZoomPan = true;
                }
                if (panel.options.panX !== undefined) this.panX = panel.options.panX;
                if (panel.options.panY !== undefined) this.panY = panel.options.panY;
            }
        }
        
        this.updateGridBackground();
        this.updateTransform();
        this.stateManager.onStateChange(this.stateListener);
        this.stateManager.onTelemetryUpdate(this.telemetryListener);
        this.stateManager.onSelectionChange(this.selectionListener);

        this.resizeObserver = new ResizeObserver(() => {
            const rect = this.viewport.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0 && !this.hasInitializedViewport) {
                this.hasInitializedViewport = true;
                if (!this.hasSavedZoomPan) {
                    this.fitToView();
                }
            }
            this.render();
        });
        this.resizeObserver.observe(this.viewport);

        this.nodeResizeObserver = new ResizeObserver((entries) => {
            const state = this.stateManager.getCurrentState();
            if (!state) return;
            let changed = false;

            for (const entry of entries) {
                const target = entry.target as HTMLElement;
                const nodeId = target.dataset.id;
                if (!nodeId) continue;
                const node = state.nodes.find(n => n.id === nodeId);
                if (!node) continue;

                // Use bounding client rect divided by zoom to get unscaled dimensions,
                // preventing subpixel rounding feedback loops inside the zoomed container.
                const rect = target.getBoundingClientRect();
                const newWidth = Math.round(rect.width / this.zoom);
                const newHeight = Math.round(rect.height / this.zoom);

                // Guard against zero-size updates and unnecessary state noise
                // Use a threshold (> 4) to completely ignore subpixel rounding fluctuations
                const widthDiff = Math.abs((node.width || 0) - newWidth);
                const heightDiff = Math.abs((node.height || 0) - newHeight);
                if (newWidth > 0 && newHeight > 0 && (widthDiff > 4 || heightDiff > 4)) {
                    const userIsResizing = this.nodeUserResizing.has(nodeId);
                    const isTelemetry = node.type === 'TelemetryGraph' || node.type === 'TelemetryText' || node.type === 'TelemetryContour' || node.type === 'VirtualGauges' || node.type === 'Telemetry3DViewport';
                    if (isTelemetry && node.displayMode !== 'compact') {
                        const isTelemetryText = node.type === 'TelemetryText';
                        if (!isTelemetryText || userIsResizing) {
                            node.width = newWidth;
                            node.height = newHeight;
                            changed = true;
                        }
                    }

                    // Automatic mode switching for telemetry nodes (only when user is resizing)
                    if (userIsResizing && (node.type === 'TelemetryText' || node.type === 'TelemetryGraph' || node.type === 'TelemetryContour' || node.type === 'VirtualGauges' || node.type === 'Telemetry3DViewport')) {
                        let targetMode: 'compact' | 'normal' | 'expanded' = 'normal';
                        if (newHeight < 60) targetMode = 'compact';
                        else if (newHeight >= 180) targetMode = 'expanded';

                        if (node.displayMode !== targetMode) {
                            node.displayMode = targetMode;
                            changed = true;
                        }
                    }

                    // Notify worker of resize
                    if (node.type === 'TelemetryGraph' || node.type === 'TelemetryContour' || node.type === 'Telemetry3DViewport') {
                        const worker = this.nodeWorkers.get(nodeId);
                        if (worker) {
                            const canvas = target.querySelector('canvas');
                            if (canvas) {
                                if (node.type === 'Telemetry3DViewport') {
                                    worker.postMessage({
                                        type: 'resize',
                                        data: {
                                            width: canvas.clientWidth || newWidth,
                                            height: canvas.clientHeight || newHeight
                                        }
                                    });
                                } else {
                                    worker.postMessage({
                                        type: 'resize',
                                        width: canvas.clientWidth || newWidth,
                                        height: canvas.clientHeight || newHeight
                                    });
                                }
                            }
                        }
                    }
                }
            }

            if (changed) {
                // Update connections immediately to align with the visual resize
                this.updateConnections(state);
                this.renderHoverHighlights();

                // Debounce saving the layout to state manager/localStorage to avoid layout loop thrashing
                if (this.resizeTimeout) clearTimeout(this.resizeTimeout);
                this.resizeTimeout = setTimeout(() => {
                    this.stateManager.pushState(state, true);
                }, 400);
            }
        });

        this.render();
    }

    public setLayoutOrientation(o: 'HORIZ' | 'VERT') {
        this.layoutOrientation = o;
        this.stateManager.updatePanelOptions(this.panelId, { layoutOrientation: o });
        const state = this.stateManager.getCurrentState();
        if (state) {
            state.nodes.forEach(n => {
                n.orientation = o;
            });
            this.stateManager.pushState(state);
        } else {
            this.render();
        }
    }

    public destroy(): void {
        if (this.connectionRafId !== null) {
            cancelAnimationFrame(this.connectionRafId);
            this.connectionRafId = null;
        }
        this.eventListeners.forEach(({ target, type, listener }) => {
            target.removeEventListener(type, listener);
        });
        this.stateManager.offStateChange(this.stateListener);
        this.stateManager.offTelemetryUpdate(this.telemetryListener);
        this.stateManager.offSelectionChange(this.selectionListener);
        const net = (window as any).networkManager;
        if (net && this.openListener) {
            net.offOpen(this.openListener);
        }
        this.nodeWorkers.forEach(worker => worker.terminate());
        this.viewport3Ds.forEach(vp => vp.destroy());
        this.viewport3Ds.clear();
        if (this.resizeObserver) this.resizeObserver.disconnect();
        if (this.nodeResizeObserver) this.nodeResizeObserver.disconnect();
        this.viewport.remove();
    }

    private addManagedEventListener(target: EventTarget, type: string, listener: any, options?: AddEventListenerOptions): void {
        target.addEventListener(type, listener, options);
        this.eventListeners.push({ target, type, listener });
    }

    private syncTerminal(terminal: HTMLElement, lines: string[], className?: string): void {
        if (lines.length === 0) {
            terminal.innerHTML = '';
            return;
        }

        const childCount = terminal.children.length;
        
        if (childCount === 0 || childCount > lines.length) {
            terminal.innerHTML = '';
            lines.forEach(line => {
                const div = document.createElement('div');
                if (className) div.className = className;
                div.textContent = line;
                terminal.appendChild(div);
            });
            terminal.scrollTop = terminal.scrollHeight;
            return;
        }

        const lastChild = terminal.lastElementChild as HTMLElement;
        const lastText = lastChild ? lastChild.textContent : null;
        
        let matchIndex = -1;
        if (lastText) {
            for (let i = lines.length - 1; i >= 0; i--) {
                if (lines[i] === lastText) {
                    matchIndex = i;
                    break;
                }
            }
        }

        if (matchIndex !== -1) {
            for (let i = matchIndex + 1; i < lines.length; i++) {
                const div = document.createElement('div');
                if (className) div.className = className;
                div.textContent = lines[i];
                terminal.appendChild(div);
            }
            
            while (terminal.children.length > lines.length) {
                terminal.firstElementChild?.remove();
            }
            terminal.scrollTop = terminal.scrollHeight;
        } else {
            terminal.innerHTML = '';
            lines.forEach(line => {
                const div = document.createElement('div');
                if (className) div.className = className;
                div.textContent = line;
                terminal.appendChild(div);
            });
            terminal.scrollTop = terminal.scrollHeight;
        }
    }

    private handleTelemetryUpdate(nodeId: string, data: any): void {
        const nodeEl = this.nodeElements.get(nodeId);
        if (!nodeEl) return;

        const state = this.stateManager.getCurrentState();
        const node = state?.nodes.find(n => n.id === nodeId);
        if (!node) return;

        if (node.displayMode === 'compact' && node.type !== 'Telemetry3DViewport') return;

        if (node.type === 'TelemetryText' && Array.isArray(data)) {
            const body = nodeEl.querySelector('.node-body-text') as HTMLElement;
            if (body) {
                this.syncTerminal(body, data, 'log-line');
                
                // Force connection update to handle any layout shifts or height modifications
                if (this.connectionRafId === null) {
                    this.connectionRafId = requestAnimationFrame(() => {
                        this.connectionRafId = null;
                        const s = this.stateManager.getCurrentState();
                        if (s) {
                            this.updateConnections(s);
                            this.renderHoverHighlights();
                        }
                    });
                }
            }
        } else if (node.type === 'TelemetryGraph' && data) {
            const worker = this.nodeWorkers.get(node.id);
            if (worker) {
                const plotStride = Number(node.parameters?.plot_stride ?? 1);
                let currentCount = this.graphFrameCounters.get(node.id) ?? 0;
                currentCount++;
                this.graphFrameCounters.set(node.id, currentCount);

                const status = this.stateManager.getStatus();
                const isTerminated = status === 'TERMINATED';
                const isInitialized = status === 'INITIALIZED';
                const isTimeZero = (data && typeof data === 'object' && data.time === 0);

                if (isInitialized || isTimeZero) {
                    this.graphFrameCounters.set(node.id, 1);
                    currentCount = 1;
                }

                const isInitialOrControl = currentCount === 1 || isInitialized || isTerminated || isTimeZero;

                if (plotStride > 1 && !isInitialOrControl && currentCount % plotStride !== 0) {
                    return; // Skip this frame
                }

                if (data instanceof ArrayBuffer) {
                    const bufferCopy = data.slice(0);
                    worker.postMessage(bufferCopy, [bufferCopy]);
                } else {
                    const pressureData = data.data || data.telemetry;
                    if (pressureData && (Array.isArray(pressureData) || pressureData instanceof Float32Array)) {
                        worker.postMessage({
                            type: 'data',
                            telemetry: pressureData
                        });
                    }
                }
            }
        } else if (node.type === 'TelemetryContour' && data) {
            const worker = this.nodeWorkers.get(node.id);
            if (worker && data instanceof ArrayBuffer) {
                const bufferCopy = data.slice(0);
                worker.postMessage(bufferCopy, [bufferCopy]);
            }
        } else if (node.type === 'Telemetry3DViewport' && data) {
            const vp = this.viewport3Ds.get(node.id);
            if (vp) {
                if (!(data instanceof ArrayBuffer)) {
                    vp.updateTelemetry(data);
                }
            }
        } else if ((node.type === 'VirtualGauges' || node.type === 'VirtualGauges3D') && data) {
            const canvas = nodeEl.querySelector('canvas') as HTMLCanvasElement;
            if (canvas) {
                const gauges = node.parameters?.gauges || [];
                const currentChannel = Number(node.parameters?.telemetry_channel ?? 0);
                const has2D = state?.nodes.some(n => isDomainMesh2DNode(n.type)) || false;
                this.drawGaugesChart(canvas, data, gauges, currentChannel, has2D, node.id);
            }
        }
    }

    public pushFrame(data: ArrayBuffer, modelId?: string): void {
        this.viewport3Ds.forEach((vp) => {
            vp.pushFrame(data, modelId);
        });
    }

    private initEventListeners(): void {
        this.addManagedEventListener(this.viewport, 'wheel', this.onWheel.bind(this), { passive: false });
        this.addManagedEventListener(this.viewport, 'mousedown', this.onMouseDown.bind(this));
        this.addManagedEventListener(window, 'mousemove', this.onMouseMove.bind(this));
        this.addManagedEventListener(window, 'mouseup', this.onMouseUp.bind(this));

        this.addManagedEventListener(window, 'mousedown', (e: MouseEvent) => {
            const target = e.target as HTMLElement;
            if (!target.closest('.node-info-btn') && !target.closest('.node-info-overlay')) {
                document.querySelectorAll('.node-info-overlay').forEach(el => el.remove());
            }
            if (!target.closest('.custom-select-container')) {
                document.querySelectorAll('.custom-select-options').forEach(el => {
                    (el as HTMLElement).style.display = 'none';
                });
            }
        });

        this.addManagedEventListener(this.viewport, 'click', (e: MouseEvent) => {
            if (e.target === this.viewport || e.target === this.container || e.target === this.svg) {
                this.selectedNodeIds.clear();
                this.selectedModelId = null;
                this.selectNode(null);
                this.selectedConnection = null;
                if (this.focusedChartNodeId) {
                    const prevFocusedId = this.focusedChartNodeId;
                    this.focusedChartNodeId = null;
                    const prevNodeEl = this.nodeElements.get(prevFocusedId);
                    if (prevNodeEl) {
                        const container = prevNodeEl.querySelector('.gauges-canvas-container');
                        if (container) {
                            (container as HTMLElement).style.outline = '';
                            (container as HTMLElement).style.boxShadow = '';
                        }
                    }
                }
                this.render();
            }
        });

        this.addManagedEventListener(window, 'keydown', this.onKeyDown.bind(this));
        this.addManagedEventListener(window, 'keyup', this.onKeyUp.bind(this));
        this.addManagedEventListener(this.viewport, 'contextmenu', this.onContextMenu.bind(this));
    }

    private onWheel(e: WheelEvent): void {
        e.preventDefault();
        const delta = -e.deltaY;
        const factor = delta > 0 ? 1.1 : 0.9;
        const newZoom = Math.min(Math.max(this.zoom * factor, 0.2), 2.0);

        if (newZoom !== this.zoom) {
            const rect = this.viewport.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            const mouseY = e.clientY - rect.top;

            const worldX = (mouseX - this.panX) / this.zoom;
            const worldY = (mouseY - this.panY) / this.zoom;

            this.zoom = newZoom;
            this.panX = mouseX - worldX * this.zoom;
            this.panY = mouseY - worldY * this.zoom;

            this.updateTransform();
            this.saveViewportState();
        }
    }

    private onMouseDown(e: MouseEvent): void {
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;

        const isMiddleMouse = e.button === 1;
        const isSpaceLeft = e.button === 0 && this.spacePressed;

        if (isMiddleMouse || isSpaceLeft) {
            this.isPanning = true;
            this.viewport.style.cursor = 'grabbing';
            return;
        }
    }

    private onMouseMove(e: MouseEvent): void {
        const rect = this.viewport.getBoundingClientRect();
        const worldX = (e.clientX - rect.left - this.panX) / this.zoom;
        const worldY = (e.clientY - rect.top - this.panY) / this.zoom;
        this.lastMouseWorldPosition = { x: worldX, y: worldY };

        const dx = e.clientX - this.lastMouseX;
        const dy = e.clientY - this.lastMouseY;
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;

        if (this.isPanning) {
            this.panX += dx;
            this.panY += dy;
            this.updateTransform();
            this.saveViewportState();
        } else if (this.isDraggingWire) {
            this.mouseWorldPosition = { x: worldX, y: worldY };

            // Spatial snapping: only check input ports on nearby nodes
            this.hoveredPort = null;
            const state = this.stateManager.getCurrentState();
            if (state) {
                const nearbyNodes = state.nodes.filter(n =>
                    n.id !== this.dragSourceNodeId &&
                    Math.abs(n.x - worldX) < 400 &&
                    Math.abs(n.y - worldY) < 400
                );

                for (const node of nearbyNodes) {
                    if (this.dragSourceIsInput) {
                        const useRepresentative = node.displayMode === 'compact' || node.displayMode === 'full-panel'
                            || (node.type === 'TelemetryText' && (node.orientation || 'HORIZ') === 'HORIZ');
                        const outputsToCheck = useRepresentative ? (node.outputs.length > 0 ? [node.outputs[0]] : []) : node.outputs;
                        for (const output of outputsToCheck) {
                            if (this.dragSourceNodeId && this.dragSourcePortId) {
                                const targetInputNode = state.nodes.find(n => n.id === this.dragSourceNodeId);
                                if (targetInputNode && !this.isConnectionCompatible(node, output.id, targetInputNode, this.dragSourcePortId)) {
                                    continue;
                                }
                            }
                            const pos = this.getPortPosition(node, output.id, false);
                            if (pos) {
                                const localDist = Math.sqrt(Math.pow(pos.x - worldX, 2) + Math.pow(pos.y - worldY, 2));
                                const screenDist = localDist * this.zoom;
                                if (screenDist < 25) {
                                    this.mouseWorldPosition = { x: pos.x, y: pos.y };
                                    this.hoveredPort = { nodeId: node.id, portId: output.id, isInput: false };
                                    break;
                                }
                            }
                        }
                    } else {
                        const useRepresentative = node.displayMode === 'compact' || node.displayMode === 'full-panel'
                            || (node.type === 'TelemetryText' && (node.orientation || 'HORIZ') === 'HORIZ');
                        const inputsToCheck = useRepresentative ? (node.inputs.length > 0 ? [node.inputs[0]] : []) : node.inputs;
                        for (const input of inputsToCheck) {
                            // Check compatibility
                            if (this.dragSourceNodeId && this.dragSourcePortId) {
                                const fromNode = state.nodes.find(n => n.id === this.dragSourceNodeId);
                                if (fromNode && !this.isConnectionCompatible(fromNode, this.dragSourcePortId, node, input.id)) {
                                    continue;
                                }
                            }

                            const pos = this.getPortPosition(node, input.id, true);
                            if (pos) {
                                const localDist = Math.sqrt(Math.pow(pos.x - worldX, 2) + Math.pow(pos.y - worldY, 2));
                                const screenDist = localDist * this.zoom;
                                if (screenDist < 25) { // Snapping threshold of 25 screen pixels
                                    this.mouseWorldPosition = { x: pos.x, y: pos.y };
                                    this.hoveredPort = { nodeId: node.id, portId: input.id, isInput: true };
                                    break;
                                }
                            }
                        }
                    }
                    if (this.hoveredPort) break;
                }
            }

            this.updateDraggingWirePreview(state);
            this.renderHoverHighlights();
        } else if (this.isDraggingNode) {
            const state = this.stateManager.getCurrentState();
            if (state) {
                const moveDx = worldX - this.dragStartWorldX;
                const moveDy = worldY - this.dragStartWorldY;

                this.selectedNodeIds.forEach(id => {
                    const startPos = this.draggedNodesStartPositions.get(id);
                    const node = state.nodes.find(n => n.id === id);
                    if (node && startPos) {
                        let targetX = startPos.x + moveDx;
                        let targetY = startPos.y + moveDy;
                        if (this.snapToGrid) {
                            targetX = Math.round(targetX / this.gridSpacing) * this.gridSpacing;
                            targetY = Math.round(targetY / this.gridSpacing) * this.gridSpacing;
                        }
                        node.x = targetX;
                        node.y = targetY;

                        const el = this.nodeElements.get(id);
                        if (el) {
                            el.style.left = `${node.x}px`;
                            el.style.top = `${node.y}px`;
                        }
                    }
                });

                if (this.connectionRafId === null) {
                    this.connectionRafId = requestAnimationFrame(() => {
                        this.connectionRafId = null;
                        this.updateConnections(state);
                    });
                }
            }
        } else if (this.isDraggingModel && this.draggedModelId) {
            const state = this.stateManager.getCurrentState();
            if (state) {
                const moveDx = worldX - this.dragStartWorldX;
                const moveDy = worldY - this.dragStartWorldY;

                this.draggedNodesStartPositions.forEach((startPos, id) => {
                    const node = state.nodes.find(n => n.id === id);
                    if (node) {
                        let targetX = startPos.x + moveDx;
                        let targetY = startPos.y + moveDy;
                        if (this.snapToGrid) {
                            targetX = Math.round(targetX / this.gridSpacing) * this.gridSpacing;
                            targetY = Math.round(targetY / this.gridSpacing) * this.gridSpacing;
                        }
                        node.x = targetX;
                        node.y = targetY;

                        const el = this.nodeElements.get(id);
                        if (el) {
                            el.style.left = `${node.x}px`;
                            el.style.top = `${node.y}px`;
                        }
                    }
                });

                if (this.connectionRafId === null) {
                    this.connectionRafId = requestAnimationFrame(() => {
                        this.connectionRafId = null;
                        this.updateConnections(state);
                    });
                }
            }
        } else {
            // Hover check with bounding box pre-filtering
            const state = this.stateManager.getCurrentState();
            let found: { nodeId: string, portId: string, isInput: boolean } | null = null;
            if (state) {
                const candidateNode = state.nodes.find(n => {
                    const el = this.nodeElements.get(n.id);
                    const w = el ? el.offsetWidth : (n.width || 200);
                    const h = el ? el.offsetHeight : (n.height || 100);
                    return (
                        worldX >= n.x - 30 &&
                        worldX <= n.x + w + 30 &&
                        worldY >= n.y - 30 &&
                        worldY <= n.y + h + 30
                    );
                });

                if (candidateNode) {
                    const useRepresentative = candidateNode.displayMode === 'compact' || candidateNode.displayMode === 'full-panel'
                        || (candidateNode.type === 'TelemetryText' && (candidateNode.orientation || 'HORIZ') === 'HORIZ');
                    const inputs = useRepresentative ? (candidateNode.inputs.length > 0 ? [candidateNode.inputs[0]] : []) : candidateNode.inputs;
                    const outputs = useRepresentative ? (candidateNode.outputs.length > 0 ? [candidateNode.outputs[0]] : []) : candidateNode.outputs;
                    for (const port of [...inputs.map(p => ({...p, isInput: true})), ...outputs.map(p => ({...p, isInput: false}))]) {
                        const pos = this.getPortPosition(candidateNode, port.id, port.isInput);
                        if (pos) {
                            const localDist = Math.sqrt(Math.pow(pos.x - worldX, 2) + Math.pow(pos.y - worldY, 2));
                            const screenDist = localDist * this.zoom;
                            if (screenDist < 20) {
                                found = { nodeId: candidateNode.id, portId: port.id, isInput: port.isInput };
                                break;
                            }
                        }
                    }
                }
            }
            if (JSON.stringify(found) !== JSON.stringify(this.hoveredPort)) {
                this.hoveredPort = found;
                this.renderHoverHighlights();
            }
        }
    }

    private updateDraggingWirePreview(state: SimulationState | null): void {
        let wirePath = this.svg.querySelector('.dragging-wire-preview') as SVGPathElement;
        if (!this.isDraggingWire || !this.dragSourceNodeId || !state) {
            if (wirePath) wirePath.remove();
            return;
        }

        const sourceNode = state.nodes.find(n => n.id === this.dragSourceNodeId);
        if (!sourceNode) return;
        const isInput = !!this.dragSourceIsInput;
        const fromPos = this.getPortPosition(sourceNode, this.dragSourcePortId!, isInput);
        if (!fromPos) return;

        const toPos = this.mouseWorldPosition;
        const dist = Math.sqrt(Math.pow(toPos.x - fromPos.x, 2) + Math.pow(toPos.y - fromPos.y, 2));
        const strength = Math.max(dist * 0.5, 50);

        const fromOrient = sourceNode.orientation || 'HORIZ';
        const cp1X = fromOrient === 'VERT' 
            ? fromPos.x 
            : (isInput ? fromPos.x - strength : fromPos.x + strength);
        const cp1Y = fromOrient === 'VERT' 
            ? (isInput ? fromPos.y - strength : fromPos.y + strength) 
            : fromPos.y;

        const cp2X = this.layoutOrientation === 'VERT' 
            ? toPos.x 
            : (isInput ? toPos.x + strength : toPos.x - strength);
        const cp2Y = this.layoutOrientation === 'VERT' 
            ? (isInput ? toPos.y + strength : toPos.y - strength) 
            : toPos.y;

        const d = `M ${fromPos.x} ${fromPos.y} C ${cp1X} ${cp1Y}, ${cp2X} ${cp2Y}, ${toPos.x} ${toPos.y}`;

        if (!wirePath) {
            wirePath = document.createElementNS('http://www.w3.org/2000/svg', 'path');
            wirePath.setAttribute('class', 'dragging-wire-preview');
            wirePath.setAttribute('stroke', '#00f0ff');
            wirePath.setAttribute('stroke-dasharray', '5,5');
            wirePath.setAttribute('stroke-width', '2');
            wirePath.setAttribute('fill', 'none');
            wirePath.setAttribute('pointer-events', 'none');
            this.svg.appendChild(wirePath);
        }
        wirePath.setAttribute('d', d);
    }

    private isConnectionCompatible(fromNode: Node, fromPortId: string, toNode: Node, toPortId: string): boolean {
        const fromType = fromNode.type;
        const toType = toNode.type;

        switch (toType) {
            case 'MarineHarbourDomain':
                if (toPortId === 'mesh') return isDomainMesh3DNode(fromType);
                if (toPortId === 'air') return fromType === 'Material';
                if (toPortId === 'water') return fromType === 'Material';
                if (toPortId === 'charge' || toPortId === 'explosive') return fromType === 'Charge3D';
                if (toPortId === 'seabed') return fromType === 'Material';
                if (toPortId === 'detonator' || toPortId === 'trigger') return fromType === 'DetonatorLocation3D' || fromType === 'TriggerLocation3D';
                if (toPortId === 'stl') return fromType === 'STLGeometry' || fromType === 'PrimitiveGeometry3D' || fromType === 'Obstacle3D';
                if (toPortId === 'gauges') return fromType === 'VirtualGauges';
                if (toPortId === 'remap') return fromType === 'RemapNode' || fromType === 'Remap1DTo3DNode' || fromType === 'Remap2DTo3DNode' || fromType === 'Remap3DTo3DNode';
                if (toPortId === 'elements' || toPortId === 'objects' || toPortId === 'parts') return fromType === 'FEMObject3D' || fromType === 'FEMBeam3D' || fromType === 'FEMRebar3D';
                return false;
            case 'CFDSolver3D':
                // mesh port accepts DomainMesh3D or SparseDomainMesh3D
                if (toPortId === 'mesh') return isDomainMesh3DNode(fromType);
                if (toPortId === 'air') return fromType === 'Material';
                if (toPortId === 'charge' || toPortId === 'explosive') return fromType === 'Charge3D';
                if (toPortId === 'detonator' || toPortId === 'trigger') return fromType === 'DetonatorLocation3D' || fromType === 'TriggerLocation3D';
                if (toPortId === 'stl') return fromType === 'STLGeometry' || fromType === 'PrimitiveGeometry3D' || fromType === 'Obstacle3D';
                if (toPortId === 'gauges') return fromType === 'VirtualGauges';
                if (toPortId === 'remap') return fromType === 'RemapNode' || fromType === 'Remap1DTo3DNode' || fromType === 'Remap2DTo3DNode' || fromType === 'Remap3DTo3DNode';
                return false;
            case 'FEMBeam3D':
            case 'FEMRebar3D':
                if (toPortId === 'material') return fromType === 'Material';
                return false;
            case 'Charge3D':
                if (toPortId === 'material') return fromType === 'Material';
                return false;
            case 'Telemetry3DViewport':
                if (toPortId === 'in') return fromType === 'CFDSolver3D' || fromType === 'MarineHarbourDomain' || fromType === 'MPMDomain3D' || fromType === 'FSICoupler3D' || fromType === 'FEMDomain3D' || fromType === 'FEMFSICoupler3D';
                return false;
            case 'ThePainter':
                if (toPortId === 'mesh') return fromType === 'DomainMesh';
                if (toPortId === 'air') return fromType === 'Material';
                if (toPortId === 'explosive' || toPortId === 'charge') return fromType === 'Charge1D';
                return false;
            case 'CFDSolver':
                if (toPortId === 'mesh') return fromType === 'DomainMesh';
                if (toPortId === 'air') return fromType === 'Material';
                if (toPortId === 'charge' || toPortId === 'explosive') return fromType === 'Charge1D';
                if (toPortId === 'in') return fromType === 'ThePainter';
                return false;
            case 'CFDSolver2D':
                if (toPortId === 'mesh') return isDomainMesh2DNode(fromType);
                if (toPortId === 'detonator' || toPortId === 'trigger') return fromType === 'DetonatorLocation' || fromType === 'TriggerLocation';
                if (toPortId === 'remap') return fromType === 'RemapNode' || fromType === 'Remap1DTo2DNode';
                if (toPortId === 'hardware') return fromType === 'HardwareConfig';
                if (toPortId === 'air') return fromType === 'Material';
                if (toPortId === 'charge' || toPortId === 'explosive') return fromType === 'Charge2D' || fromType === 'Charge1D';
                if (toPortId === 'ideal_gas') return fromType === 'Charge2D' || fromType === 'Charge1D';
                return false;
            case 'Charge1D':
            case 'Charge2D':
                if (toPortId === 'material') return fromType === 'Material';
                return false;
            case 'RemapNode':
            case 'Remap1DTo2DNode':
            case 'Remap1DTo3DNode':
                if (toPortId === 'in') return fromType === 'CFDSolver';
                return false;
            case 'Remap2DTo3DNode':
                if (toPortId === 'in') return fromType === 'CFDSolver2D';
                return false;
            case 'Remap3DTo3DNode':
                if (toPortId === 'in') return fromType === 'CFDSolver3D' || fromType === 'MarineHarbourDomain';
                return false;
            case 'VirtualGauges':
                if (toPortId === 'in') return fromType === 'CFDSolver' || fromType === 'CFDSolver2D' || fromType === 'CFDSolver3D' || fromType === 'MarineHarbourDomain';
                return false;
            case 'TelemetryText':
            case 'TelemetryGraph':
                return fromType === 'CFDSolver' || fromType === 'CFDSolver2D' || fromType === 'CFDSolver3D' || fromType === 'MarineHarbourDomain' || fromType === 'MPMDomain2D' || fromType === 'MPMDomain3D' || fromType === 'FSICoupler2D' || fromType === 'FSICoupler3D' || fromType === 'FEMDomain3D' || fromType === 'FEMFSICoupler3D';
            case 'MPMDomain2D':
                if (toPortId === 'mesh') return isDomainMesh2DNode(fromType);
                if (toPortId === 'objects') return fromType === 'MPMObject2D';
                if (toPortId === 'detonator' || toPortId === 'trigger') return fromType === 'DetonatorLocation' || fromType === 'TriggerLocation';
                return false;
            case 'MPMDomain3D':
                if (toPortId === 'mesh') return isDomainMesh3DNode(fromType);
                if (toPortId === 'objects') return fromType === 'MPMObject3D';
                if (toPortId === 'detonator' || toPortId === 'trigger') return fromType === 'DetonatorLocation3D' || fromType === 'TriggerLocation3D';
                return false;
            case 'MPMObject2D':
                if (toPortId === 'material') return fromType === 'Material';
                return false;
            case 'MPMObject3D':
                if (toPortId === 'material') return fromType === 'Material';
                if (toPortId === 'stl') return fromType === 'STLGeometry' || fromType === 'PrimitiveGeometry3D' || fromType === 'Obstacle3D';
                return false;
            case 'FSICoupler2D':
                if (toPortId === 'cfd_solver' || toPortId === 'cfd') return fromType === 'CFDSolver2D';
                if (toPortId === 'mpm_domain' || toPortId === 'mpm') return fromType === 'MPMDomain2D';
                return false;
            case 'FSICoupler3D':
                if (toPortId === 'cfd_solver' || toPortId === 'cfd') return fromType === 'CFDSolver3D' || fromType === 'MarineHarbourDomain';
                if (toPortId === 'mpm_domain' || toPortId === 'mpm') return fromType === 'MPMDomain3D';
                return false;
            case 'FEMDomain3D':
                if (toPortId === 'mesh' || toPortId === 'objects' || toPortId === 'parts' || toPortId === 'in') {
                    return fromType === 'FEMObject3D' || fromType === 'LSDynaImporter3D' || fromType === 'FEMBeam3D' || fromType === 'FEMRebar3D';
                }
                if (toPortId === 'material') return fromType === 'Material';
                if (toPortId === 'detonator' || toPortId === 'trigger') return fromType === 'DetonatorLocation3D' || fromType === 'TriggerLocation3D' || fromType === 'DetonatorLocation';
                return false;
            case 'FEMObject3D':
                if (toPortId === 'material') return fromType === 'Material';
                if (toPortId === 'stl') return fromType === 'STLGeometry';
                if (toPortId === 'importer') return fromType === 'LSDynaImporter3D';
                return false;
            case 'LSDynaImporter3D':
                if (toPortId === 'material') return fromType === 'Material';
                return false;
            case 'FEMFSICoupler3D':
                if (toPortId === 'cfd_solver' || toPortId === 'cfd') return fromType === 'CFDSolver3D' || fromType === 'MarineHarbourDomain';
                if (toPortId === 'fem_domain' || toPortId === 'fem' || toPortId === 'fem_solver') return fromType === 'FEMDomain3D';
                return false;
            case 'TelemetryContour':
                return fromType === 'CFDSolver2D' || fromType === 'MPMDomain2D' || fromType === 'FSICoupler2D';
            case 'VTKOutput':
                if (toPortId === 'in') return fromType === 'CFDSolver' || fromType === 'CFDSolver2D' || fromType === 'CFDSolver3D' || fromType === 'MarineHarbourDomain' || fromType === 'MPMDomain3D' || fromType === 'FEMDomain3D' || fromType === 'FSICoupler3D' || fromType === 'FEMFSICoupler3D';
                return false;
            default:
                return false;
        }
    }

    private onMouseUp(): void {
        if (this.isDraggingNode && this.draggedNodeId) {
            const state = this.stateManager.getCurrentState();
            if (state) {
                this.selectedNodeIds.forEach(id => {
                    const node = state.nodes.find(n => n.id === id);
                    const el = this.nodeElements.get(id);
                    if (node && el) {
                        node.x = parseInt(el.style.left, 10) || node.x;
                        node.y = parseInt(el.style.top, 10) || node.y;
                    }
                });
                this.portOffsets.clear();
                this.stateManager.pushState(state);
            }
        }

        if (this.isDraggingModel && this.draggedModelId) {
            const state = this.stateManager.getCurrentState();
            if (state) {
                this.draggedNodesStartPositions.forEach((_, id) => {
                    const node = state.nodes.find(n => n.id === id);
                    const el = this.nodeElements.get(id);
                    if (node && el) {
                        node.x = parseInt(el.style.left, 10) || node.x;
                        node.y = parseInt(el.style.top, 10) || node.y;
                    }
                });
                this.portOffsets.clear();
                this.stateManager.pushState(state);
            }
        }

        if (this.isDraggingWire) {
            const state = this.stateManager.getCurrentState();
            if (state) {
                let fromNodeId: string | null = null;
                let fromPortId: string | null = null;
                let toNodeId: string | null = null;
                let toPortId: string | null = null;

                if (this.dragSourceIsInput) {
                    // Reverse drag: drag source was an input port, hoveredPort is an output port
                    if (this.hoveredPort && !this.hoveredPort.isInput) {
                        fromNodeId = this.hoveredPort.nodeId;
                        fromPortId = this.hoveredPort.portId;
                        toNodeId = this.dragSourceNodeId;
                        toPortId = this.dragSourcePortId;
                    }
                } else {
                    // Forward drag: drag source was an output port, hoveredPort is an input port
                    if (this.hoveredPort && this.hoveredPort.isInput) {
                        fromNodeId = this.dragSourceNodeId;
                        fromPortId = this.dragSourcePortId;
                        toNodeId = this.hoveredPort.nodeId;
                        toPortId = this.hoveredPort.portId;
                    }
                }

                if (fromNodeId && fromPortId && toNodeId && toPortId) {
                    const fromNode = state.nodes.find(n => n.id === fromNodeId);
                    const targetNode = state.nodes.find(n => n.id === toNodeId);
                    if (fromNode && targetNode && this.isConnectionCompatible(fromNode, fromPortId, targetNode, toPortId)) {
                        const isMultiInput = ((targetNode.type === 'MPMDomain2D' || targetNode.type === 'MPMDomain3D' || targetNode.type === 'FEMDomain3D') && (toPortId === 'objects' || toPortId === 'mesh' || toPortId === 'parts' || toPortId === 'detonator'))
                            || targetNode.type === 'TelemetryText'
                            || targetNode.type === 'TelemetryContour';

                        if (!isMultiInput) {
                            const existingIdx = state.connections.findIndex(conn =>
                                conn.toNode === toNodeId &&
                                conn.toPort === toPortId
                            );
                            if (existingIdx !== -1) {
                                state.connections.splice(existingIdx, 1);
                            }
                        }

                        const exists = state.connections.some(conn =>
                            conn.fromNode === fromNodeId &&
                            conn.fromPort === fromPortId &&
                            conn.toNode === toNodeId &&
                            conn.toPort === toPortId
                        );
                        if (!exists) {
                            state.connections.push({
                                fromNode: fromNodeId,
                                fromPort: fromPortId,
                                toNode: toNodeId,
                                toPort: toPortId
                            });
                            if (toPortId === 'material' && targetNode) {
                                targetNode.parameters['material'] = fromNodeId;
                                this.stateManager.updateNodeParametersInPlace(targetNode.id, { material: fromNodeId });
                            } else if (toPortId === 'air' && targetNode) {
                                targetNode.parameters['ambient_air_material'] = fromNodeId;
                                this.stateManager.updateNodeParametersInPlace(targetNode.id, { ambient_air_material: fromNodeId });
                                if (fromNode && fromNode.type === 'Material') {
                                    fromNode.parameters['ambient_air_target'] = toNodeId;
                                    this.stateManager.updateNodeParametersInPlace(fromNode.id, { ambient_air_target: toNodeId });
                                }
                            } else if ((toPortId === 'charge' || toPortId === 'explosive') && targetNode) {
                                targetNode.parameters['explosive_charge'] = fromNodeId;
                                this.stateManager.updateNodeParametersInPlace(targetNode.id, { explosive_charge: fromNodeId });
                                if (fromNode && (fromNode.type === 'Charge1D' || fromNode.type === 'Charge2D' || fromNode.type === 'Charge3D')) {
                                    fromNode.parameters['target_domain'] = toNodeId;
                                    this.stateManager.updateNodeParametersInPlace(fromNode.id, { target_domain: toNodeId });
                                }
                            } else if (toPortId === 'mesh' && targetNode && targetNode.type === 'CFDSolver' && fromNode?.type === 'DomainMesh') {
                                targetNode.parameters['domain_mesh'] = fromNodeId;
                                this.stateManager.updateNodeParametersInPlace(targetNode.id, { domain_mesh: fromNodeId });
                            } else if (toPortId === 'remap' && targetNode && fromNode && ['RemapNode', 'Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(fromNode.type)) {
                                const desiredInitMode = fromNode.type === 'Remap3DTo3DNode' ? 'From3D' : (fromNode.type === 'Remap2DTo3DNode' ? 'From2D' : 'From1D');
                                fromNode.parameters['target_solver'] = toNodeId;
                                this.stateManager.updateNodeParametersInPlace(fromNode.id, { target_solver: toNodeId });
                                targetNode.parameters['init_mode'] = desiredInitMode;
                                this.stateManager.updateNodeParametersInPlace(targetNode.id, { init_mode: desiredInitMode });
                            }
                            const owningModel = this.stateManager.getModelForNode(toNodeId) || this.stateManager.getActiveModel();
                            if (owningModel) {
                                this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                            }
                            this.stateManager.pushState(state);
                        }
                    }
                }
            }
            this.isDraggingWire = false;
            this.dragSourceIsInput = false;
            this.hoveredPort = null;
            this.detachedConnection = null;
            const wirePreview = this.svg.querySelector('.dragging-wire-preview');
            if (wirePreview) wirePreview.remove();
            this.render();
        }

        if (this.isPanning) {
            if (this.viewportSaveTimeout) clearTimeout(this.viewportSaveTimeout);
            this.stateManager.updatePanelOptions(this.panelId, {
                zoom: this.zoom,
                panX: this.panX,
                panY: this.panY
            });
        }

        this.isPanning = false;
        this.isDraggingNode = false;
        this.draggedNodeId = null;
        this.isDraggingModel = false;
        this.draggedModelId = null;
        this.viewport.style.cursor = 'crosshair';
    }

    private onKeyDown(e: KeyboardEvent): void {
        if (e.key === 'Escape') {
            if (this.focusedChartNodeId) {
                const prevFocusedId = this.focusedChartNodeId;
                this.focusedChartNodeId = null;
                const prevNodeEl = this.nodeElements.get(prevFocusedId);
                if (prevNodeEl) {
                    const container = prevNodeEl.querySelector('.gauges-canvas-container');
                    if (container) {
                        (container as HTMLElement).style.outline = '';
                        (container as HTMLElement).style.boxShadow = '';
                    }
                }
            }
        }

        if (['INPUT', 'TEXTAREA'].includes((e.target as HTMLElement).tagName)) return;

        // Ctrl+C (Copy Model)
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'c') {
            let targetModelId = this.selectedModelId;
            if (!targetModelId && this.selectedNodeId) {
                const model = this.stateManager.getAllModels().find(m => m.nodes.some(n => n.id === this.selectedNodeId));
                if (model) {
                    targetModelId = model.id;
                }
            }
            if (targetModelId) {
                e.preventDefault();
                this.stateManager.copyModelToClipboard(targetModelId);
                console.log(`Copied model ${targetModelId} to clipboard`);
            }
        }

        // Ctrl+V (Paste Model)
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'v') {
            const clipboardModel = this.stateManager.getClipboardModel();
            if (clipboardModel) {
                e.preventDefault();
                let offsetX = 100;
                let offsetY = 100;
                if (this.lastMouseWorldPosition) {
                    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
                    clipboardModel.nodes.forEach(n => {
                        if (n.x < minX) minX = n.x;
                        if (n.y < minY) minY = n.y;
                        const w = n.width || 120;
                        const h = n.height || 80;
                        if (n.x + w > maxX) maxX = n.x + w;
                        if (n.y + h > maxY) maxY = n.y + h;
                    });
                    if (minX !== Infinity) {
                        const centerX = (minX + maxX) / 2;
                        const centerY = (minY + maxY) / 2;
                        offsetX = this.lastMouseWorldPosition.x - centerX;
                        offsetY = this.lastMouseWorldPosition.y - centerY;
                    }
                }
                const pasted = this.stateManager.pasteModelFromClipboard(offsetX, offsetY);
                if (pasted) {
                    this.selectedModelId = pasted.id;
                    this.selectedNodeIds.clear();
                    this.selectNode(null);
                    this.selectedConnection = null;
                    this.render();
                }
            }
        }

        if (e.code === 'Space') {
            this.spacePressed = true;
            if (!this.isDraggingNode) this.viewport.style.cursor = 'grab';
        }

        if (e.key === 'Delete' || e.key === 'Backspace') {
            if (this.selectedNodeId) {
                const state = this.stateManager.getCurrentState();
                if (state) {
                    state.nodes = state.nodes.filter(n => n.id !== this.selectedNodeId);
                    state.connections = state.connections.filter(edge => edge.fromNode !== this.selectedNodeId && edge.toNode !== this.selectedNodeId);
                    this.selectNode(null);
                    this.stateManager.pushState(state);
                }
            } else if (this.selectedConnection) {
                const state = this.stateManager.getCurrentState();
                if (state) {
                    state.connections = state.connections.filter(conn =>
                        !(conn.fromNode === this.selectedConnection!.fromNode &&
                          conn.fromPort === this.selectedConnection!.fromPort &&
                          conn.toNode === this.selectedConnection!.toNode &&
                          conn.toPort === this.selectedConnection!.toPort)
                    );
                    this.selectedConnection = null;
                    this.render();
                    this.stateManager.pushState(state);
                }
            }
        }

        if (e.key === 'Escape') {
            const existingMenu = document.querySelector('.context-menu');
            if (existingMenu) existingMenu.remove();

            if (this.isDraggingWire) {
                this.isDraggingWire = false;
                this.hoveredPort = null;
                if (this.detachedConnection) {
                    const state = this.stateManager.getCurrentState();
                    if (state) {
                        state.connections.push(this.detachedConnection);
                        this.stateManager.pushState(state);
                    }
                    this.detachedConnection = null;
                }
                this.render();
            }
        }
    }

    private onKeyUp(e: KeyboardEvent): void {
        if (e.code === 'Space') {
            this.spacePressed = false;
            if (!this.isPanning) this.viewport.style.cursor = 'crosshair';
        }
    }

    private onContextMenu(e: MouseEvent): void {
        e.preventDefault();
        const rect = this.viewport.getBoundingClientRect();
        const mouseX = e.clientX - rect.left;
        const mouseY = e.clientY - rect.top;

        const worldX = (mouseX - this.panX) / this.zoom;
        const worldY = (mouseY - this.panY) / this.zoom;

        this.showContextMenu(e.clientX, e.clientY, worldX, worldY, e.target as HTMLElement);
    }

    private showContextMenu(x: number, y: number, wx: number, wy: number, target: HTMLElement): void {
        const existingMenu = document.querySelector('.context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'context-menu';
        menu.style.left = `${x}px`;
        menu.style.top = `${y}px`;
        menu.onmousedown = (e) => e.stopPropagation();

        // 1. Model Copy/Paste Actions
        const modelRectOrLabel = target.closest('[data-model-id]');
        const rightClickedModelId = modelRectOrLabel ? modelRectOrLabel.getAttribute('data-model-id') : null;
        
        if (rightClickedModelId) {
            this.stateManager.setActiveModel(rightClickedModelId);
            this.selectedModelId = rightClickedModelId;
        }
        
        let hasModelActions = false;
        
        if (rightClickedModelId) {
            const model = this.stateManager.getAllModels().find(m => m.id === rightClickedModelId);
            if (model) {
                const renameItem = document.createElement('div');
                renameItem.className = 'context-menu-item';
                renameItem.innerHTML = `✏️ Rename Model <b>${model.name}</b>...`;
                renameItem.onclick = async () => {
                    menu.remove();
                    const newName = await CustomDialog.prompt("Enter new model name:", model.name, "Rename Model");
                    if (newName && newName.trim() && newName.trim() !== model.name) {
                        this.stateManager.renameModel(model.id, newName.trim());
                    }
                };
                menu.appendChild(renameItem);

                const copyItem = document.createElement('div');
                copyItem.className = 'context-menu-item';
                copyItem.innerHTML = `📋 Copy Model <b>${model.name}</b>`;
                copyItem.onclick = () => {
                    this.stateManager.copyModelToClipboard(model.id);
                    menu.remove();
                };
                menu.appendChild(copyItem);

                const tidyItem = document.createElement('div');
                tidyItem.className = 'context-menu-item';
                tidyItem.innerHTML = `✨ Tidy Up Model Nodes (<b>${model.name}</b>)`;
                tidyItem.onclick = () => {
                    menu.remove();
                    this.tidyUpModel(model.id);
                };
                menu.appendChild(tidyItem);
                hasModelActions = true;
            }
        } else if (this.selectedModelId) {
            const model = this.stateManager.getAllModels().find(m => m.id === this.selectedModelId);
            if (model) {
                const renameItem = document.createElement('div');
                renameItem.className = 'context-menu-item';
                renameItem.innerHTML = `✏️ Rename Selected Model <b>${model.name}</b>...`;
                renameItem.onclick = async () => {
                    menu.remove();
                    const newName = await CustomDialog.prompt("Enter new model name:", model.name, "Rename Model");
                    if (newName && newName.trim() && newName.trim() !== model.name) {
                        this.stateManager.renameModel(model.id, newName.trim());
                    }
                };
                menu.appendChild(renameItem);

                const copyItem = document.createElement('div');
                copyItem.className = 'context-menu-item';
                copyItem.innerHTML = `📋 Copy Selected Model <b>${model.name}</b>`;
                copyItem.onclick = () => {
                    this.stateManager.copyModelToClipboard(model.id);
                    menu.remove();
                };
                menu.appendChild(copyItem);

                const tidyItem = document.createElement('div');
                tidyItem.className = 'context-menu-item';
                tidyItem.innerHTML = `✨ Tidy Up Selected Model (<b>${model.name}</b>)`;
                tidyItem.onclick = () => {
                    menu.remove();
                    this.tidyUpModel(model.id);
                };
                menu.appendChild(tidyItem);
                hasModelActions = true;
            }
        }

        const clipboardModel = this.stateManager.getClipboardModel();
        if (clipboardModel) {
            const pasteItem = document.createElement('div');
            pasteItem.className = 'context-menu-item';
            pasteItem.innerHTML = `📋 Paste Model <b>${clipboardModel.name}</b>`;
            pasteItem.onclick = () => {
                let offsetX = 100;
                let offsetY = 100;
                let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
                clipboardModel.nodes.forEach(n => {
                    if (n.x < minX) minX = n.x;
                    if (n.y < minY) minY = n.y;
                    const w = n.width || 120;
                    const h = n.height || 80;
                    if (n.x + w > maxX) maxX = n.x + w;
                    if (n.y + h > maxY) maxY = n.y + h;
                });
                if (minX !== Infinity) {
                    const centerX = (minX + maxX) / 2;
                    const centerY = (minY + maxY) / 2;
                    offsetX = wx - centerX;
                    offsetY = wy - centerY;
                }
                const pasted = this.stateManager.pasteModelFromClipboard(offsetX, offsetY);
                if (pasted) {
                    this.selectedModelId = pasted.id;
                    this.selectedNodeIds.clear();
                    this.selectNode(null);
                    this.selectedConnection = null;
                    this.render();
                }
                menu.remove();
            };
            menu.appendChild(pasteItem);
            hasModelActions = true;
        }

        const wsModels = this.stateManager.getWorkspaceModels();
        if (wsModels.length > 0) {
            const arrangeAllItem = document.createElement('div');
            arrangeAllItem.className = 'context-menu-item';
            arrangeAllItem.innerHTML = `🌐 Auto-Arrange Entire Workspace (${wsModels.length} models)`;
            arrangeAllItem.onclick = () => {
                menu.remove();
                this.autoArrange();
            };
            menu.appendChild(arrangeAllItem);
            hasModelActions = true;
        }

        if (hasModelActions) {
            const separator = document.createElement('div');
            separator.className = 'menu-separator';
            menu.appendChild(separator);
        }

        const categories = [
            {
                name: 'Material',
                items: [
                    { label: 'Material', type: 'Material' }
                ]
            },
            {
                name: '1D Simulation',
                items: [
                    { label: 'Domain Mesh', type: 'DomainMesh' },
                    { label: 'Initializer', type: 'ThePainter' },
                    { label: '1D Charge', type: 'Charge1D' },
                    { label: 'CFD Solver', type: 'CFDSolver' }
                ]
            },
            {
                name: '2D Simulation',
                items: [
                    { label: 'Domain Mesh 2D (Dense)', type: 'DomainMesh2D' },
                    { label: 'Sparse Domain Mesh 2D (8×8 Tile)', type: 'SparseDomainMesh2D' },
                    { label: 'Detonator Location', type: 'DetonatorLocation' },
                    { label: 'Remapper (1D -> 2D)', type: 'Remap1DTo2DNode' },
                    { label: '2D Charge', type: 'Charge2D' },
                    { label: 'CFD Solver 2D', type: 'CFDSolver2D' }
                ]
            },
            {
                name: '3D Simulation',
                items: [
                    { label: 'Domain Mesh 3D (Dense)', type: 'DomainMesh3D' },
                    { label: 'Sparse Domain Mesh 3D (8×8×8 Tile)', type: 'SparseDomainMesh3D' },
                    { label: 'Detonator Location 3D', type: 'DetonatorLocation3D' },
                    { label: 'Remapper (1D -> 3D)', type: 'Remap1DTo3DNode' },
                    { label: 'Remapper (2D -> 3D)', type: 'Remap2DTo3DNode' },
                    { label: 'Remapper (3D -> 3D)', type: 'Remap3DTo3DNode' },
                    { label: '3D Charge', type: 'Charge3D' },
                    { label: 'CFD Solver 3D', type: 'CFDSolver3D' },
                    { label: 'Marine Harbour Domain', type: 'MarineHarbourDomain' }
                ]
            },
            {
                name: 'Geometry & Obstacles',
                items: [
                    { label: 'STL Geometry 3D', type: 'STLGeometry' },
                    { label: 'Primitive Geometry 3D', type: 'PrimitiveGeometry3D' },
                    { label: '3D CSG Obstacle', type: 'Obstacle3D' }
                ]
            },
            {
                name: 'MPM Simulation (2D)',
                items: [
                    { label: 'Sparse Domain Mesh 2D (8×8 Tile)', type: 'SparseDomainMesh2D' },
                    { label: 'MPM Domain 2D', type: 'MPMDomain2D' },
                    { label: 'Detonator Location', type: 'DetonatorLocation' },
                    { label: 'MPM Object 2D (Primitive)', type: 'MPMObject2D' }
                ]
            },
            {
                name: 'MPM Simulation (3D)',
                items: [
                    { label: 'Sparse Domain Mesh 3D (8×8×8 Tile)', type: 'SparseDomainMesh3D' },
                    { label: 'MPM Domain 3D', type: 'MPMDomain3D' },
                    { label: 'MPM Bardenhagen Coupler 3D', type: 'MPMContactCoupler3D' },
                    { label: 'Detonator Location 3D', type: 'DetonatorLocation3D' },
                    { label: 'MPM Object 3D (Box)', type: 'MPMObject3D', defaultParams: { shape_type: 'Box' } },
                    { label: 'MPM Object 3D (Sphere)', type: 'MPMObject3D', defaultParams: { shape_type: 'Sphere' } },
                    { label: 'MPM Object 3D (Cylinder)', type: 'MPMObject3D', defaultParams: { shape_type: 'Cylinder' } },
                    { label: 'MPM Object 3D (STL Geometry)', type: 'MPMObject3D', defaultParams: { shape_type: 'STL' } }
                ]
            },
            {
                name: 'FEM Structural (3D)',
                items: [
                    { label: '3D Explicit FEM Solver Domain', type: 'FEMDomain3D' },
                    { label: '3D FEM Structural Body', type: 'FEMObject3D', defaultParams: { shape_type: 'Box' } },
                    { label: '3D FEM Beam Framework', type: 'FEMBeam3D' },
                    { label: '3D FEM Rebar Reinforcement', type: 'FEMRebar3D' },
                    { label: 'LS-DYNA Keyword Deck (*.k)', type: 'LSDynaImporter3D' }
                ]
            },
            {
                name: 'Multiphysics Couplers',
                items: [
                    { label: 'FSI Coupler 2D (CFD-MPM)', type: 'FSICoupler2D' },
                    { label: 'FSI Coupler 3D (CFD-MPM)', type: 'FSICoupler3D' },
                    { label: 'FEM-CFD FSI Coupler 3D', type: 'FEMFSICoupler3D' },
                    { label: 'MPM Bardenhagen Coupler 3D', type: 'MPMContactCoupler3D' }
                ]
            },
            {
                name: 'Telemetry & Output',
                items: [
                    { label: 'Telemetry - Text', type: 'TelemetryText' },
                    { label: 'Telemetry - Graph', type: 'TelemetryGraph' },
                    { label: 'Telemetry - Contour (2D)', type: 'TelemetryContour' },
                    { label: 'Telemetry - 3D Viewport', type: 'Telemetry3DViewport' },
                    { label: 'Virtual Gauges', type: 'VirtualGauges' },
                    { label: 'VTK Output Controls', type: 'VTKOutput' }
                ]
            },
            {
                name: 'Configuration',
                items: [
                    { label: 'Hardware Configuration', type: 'HardwareConfig' }
                ]
            }
        ];

        categories.forEach(cat => {
            const catItem = document.createElement('div');
            
            if ('action' in cat && typeof cat.action === 'function') {
                catItem.className = 'context-menu-item';
                catItem.textContent = cat.name;
                catItem.onclick = (e) => {
                    e.stopPropagation();
                    (cat.action as () => void)();
                    menu.remove();
                };
            } else {
                catItem.className = 'context-menu-item has-submenu';
                
                const labelSpan = document.createElement('span');
                labelSpan.textContent = cat.name;
                catItem.appendChild(labelSpan);
                
                const arrowSpan = document.createElement('span');
                arrowSpan.className = 'submenu-arrow';
                arrowSpan.textContent = '▶';
                catItem.appendChild(arrowSpan);
                
                const submenu = document.createElement('div');
                submenu.className = 'submenu';
                
                cat.items.forEach(nt => {
                    const item = document.createElement('div');
                    item.className = 'context-menu-item';
                    item.textContent = nt.label;
                    item.onclick = (e) => {
                        e.stopPropagation();
                        this.addNode(nt.type as NodeType, wx, wy, (nt as any).defaultParams);
                        menu.remove();
                    };
                    submenu.appendChild(item);
                });

                
                catItem.appendChild(submenu);
            }
            menu.appendChild(catItem);
        });

        document.body.appendChild(menu);

        const rect = menu.getBoundingClientRect();
        let adjustedX = x;
        let adjustedY = y;
        if (x + rect.width > window.innerWidth) {
            adjustedX = window.innerWidth - rect.width - 10;
        }
        if (y + rect.height > window.innerHeight) {
            adjustedY = window.innerHeight - rect.height - 10;
        }
        menu.style.left = `${adjustedX}px`;
        menu.style.top = `${adjustedY}px`;

        if (adjustedX + rect.width + 200 > window.innerWidth) {
            menu.classList.add('submenu-left');
            menu.querySelectorAll('.submenu-arrow').forEach(el => {
                el.textContent = '◀';
            });
        }

        const closeMenu = () => {
            menu.remove();
            window.removeEventListener('mousedown', closeMenu);
        };
        setTimeout(() => window.addEventListener('mousedown', closeMenu), 0);
    }

    private showConnectionContextMenu(x: number, y: number, edge: Connection): void {
        const existingMenu = document.querySelector('.context-menu');
        if (existingMenu) existingMenu.remove();

        const menu = document.createElement('div');
        menu.className = 'context-menu';
        menu.style.left = `${x}px`;
        menu.style.top = `${y}px`;
        menu.onmousedown = (e) => e.stopPropagation();

        const item = document.createElement('div');
        item.className = 'context-menu-item danger';
        item.textContent = 'Delete Connection';
        item.onclick = () => {
            const state = this.stateManager.getCurrentState();
            if (state) {
                state.connections = state.connections.filter(conn =>
                    !(conn.fromNode === edge.fromNode &&
                      conn.fromPort === edge.fromPort &&
                      conn.toNode === edge.toNode &&
                      conn.toPort === edge.toPort)
                );
                if (this.selectedConnection &&
                    this.selectedConnection.fromNode === edge.fromNode &&
                    this.selectedConnection.fromPort === edge.fromPort &&
                    this.selectedConnection.toNode === edge.toNode &&
                    this.selectedConnection.toPort === edge.toPort) {
                    this.selectedConnection = null;
                }
                this.render();
                this.stateManager.pushState(state);
            }
            menu.remove();
        };
        menu.appendChild(item);

        document.body.appendChild(menu);
        const closeMenu = () => {
            menu.remove();
            window.removeEventListener('mousedown', closeMenu);
        };
        setTimeout(() => window.addEventListener('mousedown', closeMenu), 0);
    }

    private addNode(type: NodeType, x: number, y: number, initialParams?: Record<string, any>): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        const isMesh = (t: string) => ['DomainMesh', 'DomainMesh2D', 'SparseDomainMesh2D', 'DomainMesh3D', 'SparseDomainMesh3D'].includes(t);

        const ws = this.stateManager.getActiveWorkspace();
        const activeModelId = ws ? ws.activeModelId : null;
        const activeModelState = activeModelId ? this.stateManager.getSimulationState(activeModelId) : null;
        const targetNodes = activeModelState ? activeModelState.nodes : state.nodes;

        const existingCFDSolver = targetNodes.find(n => ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(n.type));
        const existingMPMDomain = targetNodes.find(n => n.type === 'MPMDomain2D');

        if (['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(type) && existingCFDSolver) {
            alert(`You can only have one CFD Solver per model canvas. Please create a 'New Model' from the top menu for a separate simulation.`);
            return;
        }

        if (type === 'MPMDomain2D' && existingMPMDomain) {
            alert(`You can only have one MPM Domain per model canvas. Please create a 'New Model' from the top menu for a separate simulation.`);
            return;
        }

        if (isMesh(type)) {
            const existingMesh = targetNodes.find(n => isMesh(n.type));
            if (existingMesh) {
                if ((existingMesh.type === 'DomainMesh3D' && type === 'SparseDomainMesh3D') ||
                    (existingMesh.type === 'SparseDomainMesh3D' && type === 'DomainMesh3D') ||
                    (existingMesh.type === 'DomainMesh2D' && type === 'SparseDomainMesh2D') ||
                    (existingMesh.type === 'SparseDomainMesh2D' && type === 'DomainMesh2D')) {
                    const targetModel = this.stateManager.getActiveModel();
                    const switchingToSparse = type === 'SparseDomainMesh3D' || type === 'SparseDomainMesh2D';
                    if (switchingToSparse && !this.stateManager.isMeshSparseSupported(existingMesh.id, targetModel?.id)) {
                        alert(`Finite Volume (CFD) domains require a Dense Uniform Grid and do not support Sparse Block-Tile Grids.`);
                        return;
                    }
                    this.stateManager.toggleMeshSparsity(existingMesh.id, targetModel?.id);
                    this.stateManager.selectNode(targetModel?.id || '', existingMesh.id);
                    return;
                }
                alert(`You can only have one Domain Mesh per model canvas. Please create a 'New Model' from the top menu for a separate simulation.`);
                return;
            }
        }

        const id = this.stateManager.generateUniqueNodeId(type);

        const newNode: Node = {
            id, type, x, y,
            displayMode: 'expanded',
            inputs: this.stateManager.getDefaultInputs(type),
            outputs: this.stateManager.getDefaultOutputs(type),
            parameters: { ...this.getDefaultParameters(type), ...(initialParams || {}) }
        };


        if (type === 'TelemetryText' || type === 'TelemetryGraph') {
            newNode.width = 350;
            newNode.height = 220;
        } else if (type === 'TelemetryContour') {
            newNode.width = 350;
            newNode.height = 300;
        } else if (type === 'Telemetry3DViewport') {
            newNode.width = 450;
            newNode.height = 450;
        } else if (type === 'VTKOutput') {
            newNode.width = 250;
            newNode.height = 120;
        }

        state.nodes.push(newNode);
        const targetModel = this.stateManager.getActiveModel();
        if (targetModel) {
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
    }

    private getDefaultParameters(type: NodeType): any {
        return this.stateManager.getDefaultParameters(type);
    }

    private updateTransform(): void {
        this.container.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.zoom})`;
        this.updateGridBackground();
    }

    private selectNode(nodeId: string | null): void {
        if (nodeId !== null) {
            this.selectedConnection = null;
            const modelId = this.stateManager.getAllModels().find(m => m.nodes.some(n => n.id === nodeId))?.id;
            if (modelId) {
                this.stateManager.setActiveModel(modelId);
            }
        }
        this.stateManager.setSelectedNode(nodeId);
        this.handleSelectionChange(nodeId);
    }

    private handleSelectionChange(nodeId: string | null): void {
        this.selectedNodeId = nodeId;
        if (nodeId !== null) {
            if (!this.selectedNodeIds.has(nodeId)) {
                this.selectedNodeIds.clear();
                this.selectedNodeIds.add(nodeId);
            }
            this.selectedModelId = null;
        } else {
            this.selectedNodeIds.clear();
        }
        if (this.onNodeSelected) this.onNodeSelected(nodeId);
        this.render();
    }

    public render(): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        this.syncNodes(state);

        // During an active wire-drag we need the wire preview to update every
        // frame without a delay, so redraw connections immediately.
        if (this.isDraggingWire) {
            this.updateConnections(state);
            return;
        }

        // For all other state updates (node moves, display-mode changes, layout
        // reflows etc.) we defer the SVG wire pass to the next animation frame.
        // This guarantees that any DOM mutations made during this synchronous
        // render call (new port elements, viewport re-parents, flexbox ratio
        // changes) have been fully committed and laid out before we call
        // getBoundingClientRect() / getScreenCTM() on the port bullets.
        if (this.connectionRafId !== null) {
            cancelAnimationFrame(this.connectionRafId);
        }
        this.connectionRafId = requestAnimationFrame(() => {
            this.connectionRafId = null;
            const s = this.stateManager.getCurrentState();
            if (s) {
                this.updateConnections(s);
                this.renderHoverHighlights();
            }
        });
    }

    private renderHoverHighlights(): void {
        const existing = this.svg.querySelectorAll('.port-highlight');
        existing.forEach(e => e.remove());

        if (this.hoveredPort) {
            const state = this.stateManager.getCurrentState();
            const node = state?.nodes.find(n => n.id === this.hoveredPort!.nodeId);
            if (node) {
                const pos = this.getPortPosition(node, this.hoveredPort!.portId, this.hoveredPort!.isInput);
                if (pos) {
                    const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
                    circle.setAttribute('cx', pos.x.toString());
                    circle.setAttribute('cy', pos.y.toString());
                    circle.setAttribute('r', '8');
                    circle.setAttribute('fill', 'none');
                    circle.setAttribute('stroke', '#00f0ff');
                    circle.setAttribute('stroke-width', '2');
                    circle.setAttribute('class', 'port-highlight');
                    circle.setAttribute('pointer-events', 'none');
                    this.svg.appendChild(circle);
                }
            }
        }
    }

    private getCompactName(nodeOrType: NodeType | Node): string {
        const type = typeof nodeOrType === 'string' ? nodeOrType : nodeOrType.type;
        switch (type) {

            case 'DomainMesh':      return 'MESH';
            case 'Material':        return 'MATERIAL';
            case 'Charge1D':        return 'CHARGE1D';
            case 'Charge2D':        return 'CHARGE2D';
            case 'VirtualGauges':   return 'GAUGES';
            case 'ThePainter':      return 'INIT';
            case 'CFDSolver':       return 'SOLVER';
            case 'TelemetryText':   return 'LOG';
            case 'TelemetryGraph':  return 'CHART';
            case 'DomainMesh2D':    return 'MESH2D';
            case 'SparseDomainMesh2D': return 'SMESH2D';
            case 'DetonatorLocation':
            case 'DetonatorLocation3D':
            case 'TriggerLocation':
            case 'TriggerLocation3D': return 'DETONATOR';
            case 'RemapNode':
            case 'Remap1DTo2DNode': return 'REMAP 1D->2D';
            case 'Remap1DTo3DNode': return 'REMAP 1D->3D';
            case 'Remap2DTo3DNode': return 'REMAP 2D->3D';
            case 'Remap3DTo3DNode': return 'REMAP 3D->3D';
            case 'HardwareConfig':   return 'HARDWARE';
            case 'CFDSolver2D':     return 'SOLVER2D';
            case 'TelemetryContour': return 'CONTOUR';
            case 'VTKOutput':       return 'VTK';
            case 'DomainMesh3D':    return 'MESH3D';
            case 'SparseDomainMesh3D': return 'SMESH3D';
            case 'Charge3D':        return 'CHARGE3D';
            case 'CFDSolver3D':     return 'SOLVER3D';
            case 'Telemetry3DViewport': return 'VIEW3D';
            case 'STLGeometry':
            case 'PrimitiveGeometry3D':
            case 'Obstacle3D':
            case 'Obstacle': return 'STL';
            case 'MPMDomain2D':      return 'MPM2D';
            case 'MPMDomain3D':      return 'MPM3D';
            case 'MPMObject2D':      return 'MPM OBJ';
            case 'MPMObject3D':      return 'MPM OBJ3D';
            case 'FSICoupler2D':     return 'FSI 2D';
            case 'FSICoupler3D':     return 'FSI 3D';
            case 'FEMDomain3D':      return 'FEM3D';
            case 'MarineHarbourDomain': return 'UNDEX3D';
            case 'FEMObject3D':      return 'FEM OBJ';
            case 'LSDynaImporter3D': return 'DYNA.K';
            case 'FEMFSICoupler3D':  return 'FEM-FSI';
            default: return ((typeof nodeOrType === 'string' ? nodeOrType : nodeOrType.type) as string).toUpperCase();
        }
    }

    private getFullNodeName(nodeOrType: NodeType | Node): string {
        const type = typeof nodeOrType === 'string' ? nodeOrType : nodeOrType.type;
        switch (type) {
            case 'DomainMesh':        return 'Domain Mesh';
            case 'Material':          return 'Material';
            case 'Charge1D':          return 'Charge (1D)';
            case 'Charge2D':          return 'Charge (2D)';
            case 'VirtualGauges':     return 'Virtual Gauges';
            case 'ThePainter':        return 'Initializer';
            case 'CFDSolver':         return 'CFD Solver';
            case 'TelemetryText':     return 'Telemetry - Text';
            case 'TelemetryGraph':    return 'Telemetry - Graph';
            case 'DomainMesh2D':      return 'Domain Mesh 2D';
            case 'SparseDomainMesh2D': return 'Sparse Domain Mesh 2D';
            case 'DetonatorLocation': return 'Detonator Location';
            case 'DetonatorLocation3D': return 'Detonator Location 3D';
            case 'TriggerLocation':   return 'Detonator Location';
            case 'TriggerLocation3D': return 'Detonator Location 3D';
            case 'RemapNode':
            case 'Remap1DTo2DNode':   return 'Remapper (1D -> 2D)';
            case 'Remap1DTo3DNode':   return 'Remapper (1D -> 3D)';
            case 'Remap2DTo3DNode':   return 'Remapper (2D -> 3D)';
            case 'Remap3DTo3DNode':   return 'Remapper (3D -> 3D)';
            case 'HardwareConfig':    return 'Hardware Configuration';
            case 'CFDSolver2D':       return 'CFD Solver 2D';
            case 'TelemetryContour':  return 'Telemetry - Contour (2D)';
            case 'VTKOutput':         return 'VTK Output Controls';
            case 'DomainMesh3D':      return 'Domain Mesh 3D';
            case 'SparseDomainMesh3D': return 'Sparse Domain Mesh 3D';
            case 'Charge3D':          return 'Charge (3D)';
            case 'CFDSolver3D':       return 'CFD Solver 3D';
            case 'MarineHarbourDomain': return 'Marine Harbour Domain';
            case 'Telemetry3DViewport': return 'Telemetry - 3D Viewport';
            case 'STLGeometry':       return 'STL Geometry 3D';
            case 'PrimitiveGeometry3D': return 'Primitive Geometry 3D';
            case 'Obstacle3D':        return '3D CSG Obstacle';
            case 'Obstacle':          return '3D CSG Obstacle';
            case 'MPMDomain2D':      return 'MPM Domain 2D';
            case 'MPMDomain3D':      return 'MPM Domain 3D';
            case 'MPMObject2D':      return 'MPM Object 2D';
            case 'MPMObject3D':      return 'MPM Object 3D';
            case 'FSICoupler2D':     return 'FSI Coupler 2D';
            case 'FSICoupler3D':     return 'FSI Coupler 3D';
            case 'FEMDomain3D':      return '3D Explicit FEM Solver Domain';
            case 'FEMObject3D':      return '3D FEM Structural Body';
            case 'LSDynaImporter3D': return 'LS-DYNA Keyword Deck (*.k)';
            case 'FEMFSICoupler3D':  return 'FEM-CFD FSI Coupler 3D';
            default: return type;
        }
    }


    private syncNodes(state: SimulationState): void {
        this.portOffsets.clear();
        const valResults = this.validateGraph(state);
        const nodeIdsInState = new Set(state.nodes.map(n => n.id));
        for (const [id, el] of this.nodeElements.entries()) {
            if (!nodeIdsInState.has(id)) {
                el.remove();
                this.nodeElements.delete(id);
                this.nodeResizeObserver?.unobserve(el);

                const worker = this.nodeWorkers.get(id);
                if (worker) {
                    worker.terminate();
                    this.nodeWorkers.delete(id);
                }
                const vp = this.viewport3Ds.get(id);
                if (vp) {
                    vp.destroy();
                    this.viewport3Ds.delete(id);
                }
                this.graphFrameCounters.delete(id);
            }
        }

        state.nodes.forEach(node => {
            try {
                let nodeEl = this.nodeElements.get(node.id);
                if (!nodeEl) {
                    nodeEl = document.createElement('div');
                    nodeEl.className = 'node';
                    if (node.type === 'TelemetryGraph' || node.type === 'TelemetryText' || node.type === 'TelemetryContour' || node.type === 'VirtualGauges' || node.type === 'Telemetry3DViewport' || node.type === 'PrimitiveGeometry3D') {
                        nodeEl.classList.add('resizable');
                        if (node.width === undefined) node.width = (node.type === 'Telemetry3DViewport' || node.type === 'VirtualGauges') ? 450 : ((node.type === 'TelemetryContour') ? 350 : ((node.type === 'PrimitiveGeometry3D') ? 460 : 250));
                        if (node.height === undefined) {
                            if (node.type === 'TelemetryText') node.height = 230;
                            else if (node.type === 'TelemetryGraph') node.height = 270;
                            else if (node.type === 'TelemetryContour') node.height = 300;
                            else if (node.type === 'Telemetry3DViewport') node.height = 350;
                            else if (node.type === 'VirtualGauges') node.height = 280;
                            else if (node.type === 'PrimitiveGeometry3D') node.height = 280;
                            else node.height = 130;
                        }

                        // Custom resize handle
                        const resizeHandle = document.createElement('div');
                        resizeHandle.className = 'custom-resize-handle';
                        nodeEl.appendChild(resizeHandle);
                        
                        const nodeId = node.id;
                        resizeHandle.addEventListener('mousedown', (e) => {
                            e.stopPropagation();
                            this.nodeUserResizing.add(nodeId);
                            const startX = e.clientX;
                            const startY = e.clientY;
                            const startW = node.width || nodeEl!.offsetWidth;
                            const startH = node.height || nodeEl!.offsetHeight;
                            const onMove = (me: MouseEvent) => {
                                const dx = (me.clientX - startX) / this.zoom;
                                const dy = (me.clientY - startY) / this.zoom;
                                nodeEl!.style.width = `${Math.max(150, startW + dx)}px`;
                                nodeEl!.style.height = `${Math.max(60, startH + dy)}px`;
                            };
                            const onUp = () => {
                                this.nodeUserResizing.delete(nodeId);
                                window.removeEventListener('mousemove', onMove);
                                window.removeEventListener('mouseup', onUp);
                                
                                // Manually trigger resize observer update just in case
                                const rect = nodeEl!.getBoundingClientRect();
                                const newW = Math.round(rect.width / this.zoom);
                                const newH = Math.round(rect.height / this.zoom);
                                const state = this.stateManager.getCurrentState();
                                if (state) {
                                    const n = state.nodes.find(n => n.id === nodeId);
                                    if (n) {
                                        n.width = newW;
                                        n.height = newH;
                                        this.stateManager.pushState(state, true);
                                    }
                                }
                            };
                            window.addEventListener('mousemove', onMove);
                            window.addEventListener('mouseup', onUp);
                        });
                    }
                    nodeEl.dataset.id = node.id;

                    const portsTop = document.createElement('div');
                    portsTop.className = 'node-ports-top';
                    nodeEl.appendChild(portsTop);

                    const header = document.createElement('div');
                    header.className = 'node-header';

                    const buttonGroup = document.createElement('div');
                    buttonGroup.style.display = 'flex';
                    buttonGroup.style.gap = '4px';

                    const orientBtn = document.createElement('button');
                    orientBtn.className = 'node-orient-btn';
                    buttonGroup.appendChild(orientBtn);

                    const infoBtn = document.createElement('button');
                    infoBtn.className = 'node-info-btn';
                    infoBtn.textContent = 'Info';

                    const collapseBtn = document.createElement('button');
                    collapseBtn.className = 'node-collapse-btn';
                    buttonGroup.appendChild(collapseBtn);

                    const isFEMNode = node.type === 'FEMObject3D' || node.type === 'FEMDomain3D' || node.type === 'LSDynaImporter3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D' || node.type === 'FEMFSICoupler3D' || !!node.parameters?.['fem_setup'];
                    if (isFEMNode) {
                        const femHeaderBtn = document.createElement('button');
                        femHeaderBtn.className = 'node-fem-header-btn';
                        femHeaderBtn.innerHTML = '⚡ Setup';
                        femHeaderBtn.title = 'Open FEM Model Setup & Preprocessor (Parts, Sets, Formulations, Materials, BCs, Contacts)';
                        femHeaderBtn.style.background = 'linear-gradient(135deg, #1d4ed8, #2563eb)';
                        femHeaderBtn.style.color = '#fff';
                        femHeaderBtn.style.border = '1px solid #60a5fa';
                        femHeaderBtn.style.borderRadius = '3px';
                        femHeaderBtn.style.fontSize = '9px';
                        femHeaderBtn.style.fontWeight = 'bold';
                        femHeaderBtn.style.padding = '1px 6px';
                        femHeaderBtn.style.cursor = 'pointer';
                        femHeaderBtn.style.boxShadow = '0 0 6px rgba(59,130,246,0.5)';
                        femHeaderBtn.onclick = (e) => {
                            e.stopPropagation();
                            const targetModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                            if (targetModel) {
                                new FEMSetupModal(this.stateManager, node, targetModel, () => {
                                    this.render();
                                });
                            }
                        };
                        buttonGroup.appendChild(femHeaderBtn);
                    }

                    header.appendChild(buttonGroup);

                    const titleSpan = document.createElement('span');
                    titleSpan.className = 'node-title-span';
                    titleSpan.textContent = (node.parameters && node.parameters.name) ? String(node.parameters.name) : this.getFullNodeName(node);
                    titleSpan.title = `${this.getFullNodeName(node)} (ID: ${node.id}) — Double-click to rename`;

                    titleSpan.addEventListener('dblclick', (e) => {
                        e.stopPropagation();
                        const input = document.createElement('input');
                        input.type = 'text';
                        input.value = node.parameters.name || '';
                        input.placeholder = this.getFullNodeName(node);
                        input.className = 'pipeline-rename-input';
                        input.style.width = '130px';
                        input.style.display = 'inline-block';
                        
                        let isCommitted = false;
                        const commit = () => {
                            if (isCommitted) return;
                            isCommitted = true;
                            const newName = input.value.trim();
                            this.stateManager.updateNodeParameters(node.id, { name: newName || undefined });
                        };
                        input.addEventListener('blur', commit);
                        input.addEventListener('keydown', (ev) => {
                            ev.stopPropagation();
                            if (ev.key === 'Enter') {
                                ev.preventDefault();
                                commit();
                            } else if (ev.key === 'Escape') {
                                ev.preventDefault();
                                isCommitted = true;
                                titleSpan.textContent = (node.parameters && node.parameters.name) ? String(node.parameters.name) : this.getFullNodeName(node);
                            }
                        });
                        input.addEventListener('keyup', (ev) => ev.stopPropagation());
                        input.addEventListener('click', (ev) => ev.stopPropagation());
                        input.addEventListener('dblclick', (ev) => ev.stopPropagation());
                        titleSpan.innerHTML = '';
                        titleSpan.appendChild(input);
                        input.focus();
                        input.select();
                    });

                    header.appendChild(titleSpan);

                    orientBtn.addEventListener('mousedown', (e) => e.stopPropagation());
                    orientBtn.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const stateCopy = this.stateManager.getCurrentState();
                        if (stateCopy) {
                            const n = stateCopy.nodes.find(x => x.id === node.id);
                            if (n) {
                                n.orientation = (n.orientation === 'VERT' ? 'HORIZ' : 'VERT');
                                this.stateManager.pushState(stateCopy);
                            }
                        }
                    });

                    infoBtn.addEventListener('mousedown', (e) => e.stopPropagation());
                    infoBtn.addEventListener('click', (e) => {
                        e.stopPropagation();
                        // Remove any existing overlay
                        const existing = document.querySelector('.node-info-overlay') as HTMLElement;
                        if (existing) {
                            existing.remove();
                            // If it belonged to this same button click, just toggle off
                            if (existing.dataset.nodeId === node.id) return;
                        }
                        const infoOverlay = document.createElement('div');
                        infoOverlay.className = 'node-info-overlay';
                        infoOverlay.dataset.nodeId = node.id;
                        
                        const def = getNodeDefinition(node.type);
                        infoOverlay.innerHTML = `
                            <div class="node-info-overlay-title">
                                <span>${def.title}</span>
                                <button class="node-modal-close" style="padding:0 4px; font-size:14px; cursor:pointer;" title="Close">✕</button>
                            </div>
                            <div style="font-size:10px; color:#00e5ff; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:8px;">${def.category}</div>
                            <div class="node-info-overlay-body">${def.fullDescHtml}</div>
                        `;
                        const closeBtn = infoOverlay.querySelector('.node-modal-close');
                        if (closeBtn) {
                            closeBtn.addEventListener('click', (ev) => {
                                ev.stopPropagation();
                                infoOverlay.remove();
                            });
                        }

                        // Convert client coords → world coords so overlay scales with canvas
                        const rect = this.viewport.getBoundingClientRect();
                        const OFFSET = 12;
                        const worldX = (e.clientX - rect.left - this.panX) / this.zoom + OFFSET;
                        const worldY = (e.clientY - rect.top  - this.panY) / this.zoom + OFFSET;
                        infoOverlay.style.left = `${worldX}px`;
                        infoOverlay.style.top  = `${worldY}px`;
                        infoOverlay.addEventListener('mousedown', (ev) => ev.stopPropagation());
                        // Append to world-space container so it zooms/pans with the graph
                        this.container.appendChild(infoOverlay);
                    });

                    collapseBtn.addEventListener('mousedown', (e) => e.stopPropagation());
                    collapseBtn.addEventListener('click', (e) => {
                        e.stopPropagation();
                        this.stateManager.toggleNodeDisplayMode(node.id);
                    });

                    header.addEventListener('mousedown', (e) => {
                        if (this.spacePressed || e.button !== 0) return;
                        e.stopPropagation();

                        const isModifier = e.shiftKey || e.ctrlKey || e.metaKey;
                        if (isModifier) {
                            if (this.selectedNodeIds.has(node.id)) {
                                this.selectedNodeIds.delete(node.id);
                                if (this.selectedNodeId === node.id) {
                                    const next = Array.from(this.selectedNodeIds)[0] || null;
                                    this.selectNode(next);
                                } else {
                                    this.render();
                                }
                            } else {
                                this.selectedNodeIds.add(node.id);
                                this.selectNode(node.id);
                            }
                        } else {
                            if (!this.selectedNodeIds.has(node.id)) {
                                this.selectedNodeIds.clear();
                                this.selectedNodeIds.add(node.id);
                            }
                            this.selectNode(node.id);
                        }

                        this.isDraggingNode = true;
                        this.draggedNodeId = node.id;

                        const rect = this.viewport.getBoundingClientRect();
                        const worldX = (e.clientX - rect.left - this.panX) / this.zoom;
                        const worldY = (e.clientY - rect.top - this.panY) / this.zoom;
                        this.dragStartWorldX = worldX;
                        this.dragStartWorldY = worldY;

                        this.draggedNodesStartPositions.clear();
                        const currentState = this.stateManager.getCurrentState();
                        if (currentState) {
                            this.selectedNodeIds.forEach(id => {
                                const n = currentState.nodes.find(nodeItem => nodeItem.id === id);
                                if (n) {
                                    this.draggedNodesStartPositions.set(id, { x: n.x, y: n.y });
                                }
                            });
                        }
                    });
                    nodeEl.appendChild(header);

                    const content = document.createElement('div');
                    content.className = 'node-content';
                    nodeEl.appendChild(content);

                    const ports = document.createElement('div');
                    ports.className = 'node-ports';
                    nodeEl.appendChild(ports);

                    const portsBottom = document.createElement('div');
                    portsBottom.className = 'node-ports-bottom';
                    nodeEl.appendChild(portsBottom);

                    const footer = document.createElement('div');
                    footer.className = 'node-footer';
                    footer.appendChild(infoBtn);
                    nodeEl.appendChild(footer);

                    nodeEl.addEventListener('mouseenter', () => {
                        this.stateManager.setHoveredNode(node.id);
                    });
                    nodeEl.addEventListener('mouseleave', () => {
                        this.stateManager.setHoveredNode(null);
                    });

                    this.container.appendChild(nodeEl);
                    this.nodeElements.set(node.id, nodeEl);
                    this.nodeResizeObserver?.observe(nodeEl);
                }

                const newLeft = `${node.x}px`;
                const newTop = `${node.y}px`;
                if (nodeEl.style.left !== newLeft) nodeEl.style.left = newLeft;
                if (nodeEl.style.top !== newTop) nodeEl.style.top = newTop;

                // Color code the node left border
                const modelId = this.stateManager.getAllModels().find(m => m.nodes.some(n => n.id === node.id))?.id || '';
                if (modelId) {
                    const colors = this.getModelColors(modelId);
                    nodeEl.style.borderLeft = `4px solid ${colors.base}`;
                }

                // Update validation status classes and tooltips
                const valStatus = valResults.nodeStatus[node.id] || { state: 'valid', messages: [] };
                const modelStatus = modelId ? this.stateManager.getModelStatus(modelId) : 'UNINITIALIZED';
                const isSolverNode = node.type === 'CFDSolver' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver3D' || 
                                     node.type === 'MarineHarbourDomain' ||
                                     node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D' || 
                                     node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D' ||
                                     node.type === 'FEMDomain3D' || node.type === 'FEMFSICoupler3D';
                const hasRuntimeError = isSolverNode && modelStatus === 'ERROR';

                nodeEl.classList.toggle('has-error', valStatus.state === 'error' || hasRuntimeError);
                nodeEl.classList.toggle('has-warning', valStatus.state === 'warning');

                const header = nodeEl.querySelector('.node-header') as HTMLElement;
                if (header) {
                    let errorBadge = header.querySelector('.node-validation-icon.error') as HTMLElement;
                    if (!errorBadge) {
                        errorBadge = document.createElement('span');
                        errorBadge.className = 'node-validation-icon error';
                        errorBadge.textContent = '❌';
                        header.appendChild(errorBadge);
                    }
                    let warningBadge = header.querySelector('.node-validation-icon.warning') as HTMLElement;
                    if (!warningBadge) {
                        warningBadge = document.createElement('span');
                        warningBadge.className = 'node-validation-icon warning';
                        warningBadge.textContent = '⚠️';
                        header.appendChild(warningBadge);
                    }
                    
                    let tooltipText = valStatus.messages.join('\n');
                    if (hasRuntimeError) {
                        tooltipText = (tooltipText ? tooltipText + '\n' : '') + 'Runtime Error: Solver process terminated or returned error log. See Telemetry log for details.';
                    }
                    errorBadge.setAttribute('title', tooltipText);
                    warningBadge.setAttribute('title', tooltipText);
                    
                    if (hasRuntimeError && valStatus.state !== 'error') {
                        errorBadge.style.display = 'inline-block';
                    } else if (valStatus.state !== 'error') {
                        errorBadge.style.display = 'none';
                    }

                    if (node.type === 'Material') {
                        let provChip = header.querySelector('.node-provenance-chip') as HTMLElement;
                        if (!provChip) {
                            provChip = document.createElement('span');
                            provChip.className = 'node-provenance-chip';
                            provChip.style.fontSize = '9px';
                            provChip.style.padding = '1px 4px';
                            provChip.style.borderRadius = '3px';
                            provChip.style.fontWeight = 'bold';
                            provChip.style.marginLeft = '4px';
                            provChip.style.cursor = 'default';
                            header.appendChild(provChip);
                        }
                        const prov = node.parameters?.provenance || 'default';
                        if (prov === 'experimental') {
                            provChip.textContent = '🟢 EXP';
                            provChip.style.background = 'rgba(34, 197, 94, 0.2)';
                            provChip.style.color = '#4ade80';
                            provChip.style.border = '1px solid rgba(34, 197, 94, 0.4)';
                            provChip.title = 'Calibrated Experimental Literature Preset: Sourced directly from peer-reviewed experiments.';
                        } else if (prov === 'hybrid') {
                            provChip.textContent = '🟡 HYB';
                            provChip.style.background = 'rgba(234, 179, 8, 0.2)';
                            provChip.style.color = '#facc15';
                            provChip.style.border = '1px solid rgba(234, 179, 8, 0.4)';
                            provChip.title = 'Hybrid Calibration: Mixed experimental data and theoretical approximations.';
                        } else if (prov === 'user') {
                            provChip.textContent = '🔵 USER';
                            provChip.style.background = 'rgba(56, 189, 248, 0.2)';
                            provChip.style.color = '#38bdf8';
                            provChip.style.border = '1px solid rgba(56, 189, 248, 0.4)';
                            provChip.title = 'User Modified: Custom parameters altered by user.';
                        } else {
                            provChip.textContent = '🔴 DEF';
                            provChip.style.background = 'rgba(239, 68, 68, 0.2)';
                            provChip.style.color = '#f87171';
                            provChip.style.border = '1px solid rgba(239, 68, 68, 0.4)';
                            provChip.title = 'Uncalibrated Default Values: Heuristic or baseline defaults.';
                        }

                        let detWarningChip = header.querySelector('.node-detonator-warning-chip') as HTMLElement;
                        const isEnergetic = isExplosiveMaterialNode(node);
                        const stateCopy = this.stateManager.getCurrentState();
                        const hasDetonator = stateCopy ? stateCopy.nodes.some(n => 
                            n.type === 'DetonatorLocation3D' || 
                            n.type === 'TriggerLocation3D' || 
                            n.type === 'DetonatorLocation' || 
                            n.type === 'TriggerLocation'
                        ) : true;

                        if (isEnergetic && !hasDetonator) {
                            if (!detWarningChip) {
                                detWarningChip = document.createElement('span');
                                detWarningChip.className = 'node-detonator-warning-chip';
                                detWarningChip.style.fontSize = '9px';
                                detWarningChip.style.padding = '1px 4px';
                                detWarningChip.style.borderRadius = '3px';
                                detWarningChip.style.fontWeight = 'bold';
                                detWarningChip.style.marginLeft = '4px';
                                detWarningChip.style.background = 'rgba(239, 68, 68, 0.25)';
                                detWarningChip.style.color = '#fca5a5';
                                detWarningChip.style.border = '1px solid #ef4444';
                                detWarningChip.textContent = '⚠️ NO DET';
                                detWarningChip.title = 'Missing Detonator: Energetic material requires a DetonatorLocation node in the model!';
                                header.appendChild(detWarningChip);
                            } else {
                                detWarningChip.style.display = 'inline-block';
                            }
                        } else if (detWarningChip) {
                            detWarningChip.style.display = 'none';
                        }
                    }
                }



                const displayMode = node.displayMode || 'expanded';
                const nodeOrientation = node.orientation || 'HORIZ';

                const isTelemetry = node.type === 'TelemetryGraph' || node.type === 'TelemetryText' || node.type === 'TelemetryContour' || node.type === 'VirtualGauges' || node.type === 'Telemetry3DViewport' || node.type === 'PrimitiveGeometry3D';

                // Only override the element's inline width/height from state when the
                // user is NOT actively dragging the native resize handle. Mid-drag, the
                // browser owns those inline styles; writing from state here would jump
                // the node back to the previously-stored (stale) size.
                const isBeingResized = this.nodeUserResizing.has(node.id);
                if (!isBeingResized) {
                    if (node.width !== undefined && displayMode !== 'compact' && isTelemetry) {
                        const newWidth = `${node.width}px`;
                        if (nodeEl.style.width !== newWidth) nodeEl.style.width = newWidth;
                    } else if (node.type === 'PrimitiveGeometry3D' && displayMode === 'expanded') {
                        const newWidth = '320px';
                        if (nodeEl.style.width !== newWidth) nodeEl.style.width = newWidth;
                    } else if (node.type === 'STLGeometry' && displayMode === 'expanded') {
                        const stlFile = node.parameters['stl_file'] || '';
                        const calculatedWidth = Math.max(180, Math.ceil(stlFile.length * 6) + 65);
                        const newWidth = `${calculatedWidth}px`;
                        if (nodeEl.style.width !== newWidth) nodeEl.style.width = newWidth;
                    } else {
                        nodeEl.style.width = '';
                    }

                    if (node.height !== undefined && displayMode !== 'compact' && isTelemetry) {
                        const newHeight = `${node.height}px`;
                        if (nodeEl.style.height !== newHeight) nodeEl.style.height = newHeight;
                    } else {
                        nodeEl.style.height = '';
                    }
                }

                const isSelected = this.selectedNodeIds.has(node.id);
                if (nodeEl.classList.contains('selected') !== isSelected) {
                    nodeEl.classList.toggle('selected', isSelected);
                }

                nodeEl.classList.toggle('orientation-horiz', nodeOrientation === 'HORIZ');
                nodeEl.classList.toggle('orientation-vert', nodeOrientation === 'VERT');

                const orientBtn = nodeEl.querySelector('.node-orient-btn') as HTMLButtonElement;
                if (orientBtn) {
                    orientBtn.innerHTML = nodeOrientation === 'VERT' ? SVG_ICONS.vert : SVG_ICONS.horiz;
                }

                const footer = nodeEl.querySelector('.node-footer') as HTMLElement;
                if (footer) {
                    footer.style.display = displayMode === 'compact' ? 'none' : 'flex';
                }

                const lastMode = nodeEl.dataset.lastMode;
                const lastType = nodeEl.dataset.lastType;
                const lastOrient = nodeEl.dataset.lastOrient;

                const contentEl = nodeEl.querySelector('.node-content') as HTMLElement;
                const portsEl = nodeEl.querySelector('.node-ports') as HTMLElement;
                const portsTopEl = nodeEl.querySelector('.node-ports-top') as HTMLElement;
                const portsBottomEl = nodeEl.querySelector('.node-ports-bottom') as HTMLElement;

                if (lastMode !== displayMode || lastType !== node.type || lastOrient !== nodeOrientation) {
                    nodeEl.dataset.lastMode = displayMode;
                    nodeEl.dataset.lastType = node.type;
                    nodeEl.dataset.lastOrient = nodeOrientation;

                    // Update mode classes
                    nodeEl.classList.remove('mode-normal', 'mode-expanded', 'mode-full-panel', 'mode-compact');
                    nodeEl.classList.add(`mode-${displayMode}`);

                    const collapseBtn = nodeEl.querySelector('.node-collapse-btn') as HTMLButtonElement;
                    if (collapseBtn) {
                        collapseBtn.innerHTML = (SVG_ICONS as any)[displayMode] || '';
                    }

                    // Configure Ports
                    portsEl.innerHTML = '';
                    portsTopEl.innerHTML = '';
                    portsBottomEl.innerHTML = '';

                    if (displayMode === 'compact') {
                        if (nodeOrientation === 'VERT') {
                            if (node.inputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port input vertical representative';
                                const colorClass = this.getPortColorClass(node.type, node.inputs[0].id);
                                p.innerHTML = `<div class="port-bullet vertical ${colorClass}" id="${this.panelId}-port-in-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    this.handleInputPortMouseDown(e, node.id, node.inputs[0].id);
                                });
                                portsTopEl.appendChild(p);
                            }
                            if (node.outputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port output vertical representative';
                                const colorClass = this.getPortColorClass(node.type, node.outputs[0].id);
                                p.innerHTML = `<div class="port-bullet vertical ${colorClass}" id="${this.panelId}-port-out-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    e.stopPropagation();
                                    this.isDraggingWire = true;
                                    this.dragSourceIsInput = false;
                                    this.dragSourceNodeId = node.id;
                                    this.dragSourcePortId = node.outputs[0].id;
                                });
                                portsBottomEl.appendChild(p);
                            }
                        } else {
                            if (node.inputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port input representative';
                                const colorClass = this.getPortColorClass(node.type, node.inputs[0].id);
                                p.innerHTML = `<div class="port-bullet ${colorClass}" id="${this.panelId}-port-in-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    this.handleInputPortMouseDown(e, node.id, node.inputs[0].id);
                                });
                                portsEl.appendChild(p);
                            }
                            if (node.outputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port output representative';
                                const colorClass = this.getPortColorClass(node.type, node.outputs[0].id);
                                p.innerHTML = `<div class="port-bullet ${colorClass}" id="${this.panelId}-port-out-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    e.stopPropagation();
                                    this.isDraggingWire = true;
                                    this.dragSourceIsInput = false;
                                    this.dragSourceNodeId = node.id;
                                    this.dragSourcePortId = node.outputs[0].id;
                                });
                                portsEl.appendChild(p);
                            }
                        }
                    } else if (displayMode === 'full-panel') {
                        // Render representative port bullets so wires can anchor correctly
                        if (nodeOrientation === 'VERT') {
                            if (node.inputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port input vertical representative';
                                const colorClass = this.getPortColorClass(node.type, node.inputs[0].id);
                                p.innerHTML = `<div class="port-bullet vertical ${colorClass}" id="${this.panelId}-port-in-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    this.handleInputPortMouseDown(e, node.id, node.inputs[0].id);
                                });
                                portsTopEl.appendChild(p);
                            }
                            if (node.outputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port output vertical representative';
                                const colorClass = this.getPortColorClass(node.type, node.outputs[0].id);
                                p.innerHTML = `<div class="port-bullet vertical ${colorClass}" id="${this.panelId}-port-out-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    e.stopPropagation();
                                    this.isDraggingWire = true;
                                    this.dragSourceIsInput = false;
                                    this.dragSourceNodeId = node.id;
                                    this.dragSourcePortId = node.outputs[0].id;
                                });
                                portsBottomEl.appendChild(p);
                            }
                        } else {
                            if (node.inputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port input representative';
                                const colorClass = this.getPortColorClass(node.type, node.inputs[0].id);
                                p.innerHTML = `<div class="port-bullet ${colorClass}" id="${this.panelId}-port-in-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    this.handleInputPortMouseDown(e, node.id, node.inputs[0].id);
                                });
                                portsEl.appendChild(p);
                            }
                            if (node.outputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port output representative';
                                const colorClass = this.getPortColorClass(node.type, node.outputs[0].id);
                                p.innerHTML = `<div class="port-bullet ${colorClass}" id="${this.panelId}-port-out-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    e.stopPropagation();
                                    this.isDraggingWire = true;
                                    this.dragSourceIsInput = false;
                                    this.dragSourceNodeId = node.id;
                                    this.dragSourcePortId = node.outputs[0].id;
                                });
                                portsEl.appendChild(p);
                            }
                        }
                    } else {
                        if (nodeOrientation === 'VERT') {
                            node.inputs.forEach(input => {
                                const p = document.createElement('div');
                                p.className = 'port input vertical';
                                const colorClass = this.getPortColorClass(node.type, input.id);
                                p.innerHTML = `<div class="port-bullet vertical ${colorClass}" id="${this.panelId}-port-in-${node.id}-${input.id}"></div><span class="port-label vertical">${input.label}</span>`;
                                p.addEventListener('mousedown', (e) => {
                                    this.handleInputPortMouseDown(e, node.id, input.id);
                                });
                                portsTopEl.appendChild(p);
                            });
                            node.outputs.forEach(output => {
                                const p = document.createElement('div');
                                p.className = 'port output vertical';
                                const colorClass = this.getPortColorClass(node.type, output.id);
                                p.innerHTML = `<span class="port-label vertical">${output.label}</span><div class="port-bullet vertical ${colorClass}" id="${this.panelId}-port-out-${node.id}-${output.id}"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    e.stopPropagation();
                                    this.isDraggingWire = true;
                                    this.dragSourceIsInput = false;
                                    this.dragSourceNodeId = node.id;
                                    this.dragSourcePortId = output.id;
                                });
                                portsBottomEl.appendChild(p);
                            });
                        } else if (node.type === 'TelemetryText') {
                            if (node.inputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port input representative';
                                const colorClass = this.getPortColorClass(node.type, node.inputs[0].id);
                                p.innerHTML = `<div class="port-bullet ${colorClass}" id="${this.panelId}-port-in-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    this.handleInputPortMouseDown(e, node.id, node.inputs[0].id);
                                });
                                portsEl.appendChild(p);
                            }
                            if (node.outputs.length > 0) {
                                const p = document.createElement('div');
                                p.className = 'port output representative';
                                const colorClass = this.getPortColorClass(node.type, node.outputs[0].id);
                                p.innerHTML = `<div class="port-bullet ${colorClass}" id="${this.panelId}-port-out-${node.id}-representative"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    e.stopPropagation();
                                    this.isDraggingWire = true;
                                    this.dragSourceIsInput = false;
                                    this.dragSourceNodeId = node.id;
                                    this.dragSourcePortId = node.outputs[0].id;
                                });
                                portsEl.appendChild(p);
                            }
                        } else {
                            node.inputs.forEach(input => {
                                const p = document.createElement('div');
                                p.className = 'port input';
                                const colorClass = this.getPortColorClass(node.type, input.id);
                                p.innerHTML = `<div class="port-bullet ${colorClass}" id="${this.panelId}-port-in-${node.id}-${input.id}"></div><span class="port-label">${input.label}</span>`;
                                p.addEventListener('mousedown', (e) => {
                                    this.handleInputPortMouseDown(e, node.id, input.id);
                                });
                                portsEl.appendChild(p);
                            });
                            node.outputs.forEach(output => {
                                const p = document.createElement('div');
                                p.className = 'port output';
                                const colorClass = this.getPortColorClass(node.type, output.id);
                                p.innerHTML = `<span class="port-label">${output.label}</span><div class="port-bullet ${colorClass}" id="${this.panelId}-port-out-${node.id}-${output.id}"></div>`;
                                p.addEventListener('mousedown', (e) => {
                                    e.stopPropagation();
                                    this.isDraggingWire = true;
                                    this.dragSourceIsInput = false;
                                    this.dragSourceNodeId = node.id;
                                    this.dragSourcePortId = output.id;
                                });
                                portsEl.appendChild(p);
                            });
                        }
                    }

                    // Clear content if mode/type changed
                    contentEl.innerHTML = '';
                }

                // Update Content
                if (displayMode === 'compact') {
                    contentEl.style.display = 'none';
                } else if (displayMode === 'normal') {
                    if (node.type === 'TelemetryText' || node.type === 'TelemetryGraph' || node.type === 'TelemetryContour' || node.type === 'VirtualGauges' || node.type === 'Telemetry3DViewport') {
                        contentEl.style.display = 'flex';
                        if (node.type === 'VirtualGauges') {
                            this.renderVirtualGaugesContent(node, contentEl);
                        } else {
                            this.renderTelemetryContent(node, contentEl);
                        }
                    } else {
                        contentEl.style.display = 'none';
                    }
                } else {
                    contentEl.style.display = 'flex';
                    if (node.type !== 'VirtualGauges') {
                        this.renderNodeParameters(node, contentEl);
                    }
                    if (node.type === 'TelemetryText' || node.type === 'TelemetryGraph' || node.type === 'TelemetryContour' || node.type === 'Telemetry3DViewport') {
                        this.renderTelemetryContent(node, contentEl);
                    } else if (node.type === 'VirtualGauges') {
                        this.renderVirtualGaugesContent(node, contentEl);
                    }
                }

            } catch (e) {
                console.error(`Failed to render node ${node.id}:`, e);
            }
        });
    }

    private getModelColors(modelId: string): { base: string, faint: string } {
        return this.stateManager.getModelColors(modelId);
    }

    private updateModelRegions(): void {
        const activeWs = this.stateManager.getActiveWorkspace();
        if (!activeWs) return;

        const models = this.stateManager.getWorkspaceModels();
        if (models.length === 0) return;

        const regionsGroup = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        regionsGroup.setAttribute('class', 'model-region-group');
        this.svg.appendChild(regionsGroup);

        models.forEach(model => {
            const nodes = model.nodes;
            if (nodes.length === 0) return;

            let minX = Infinity;
            let minY = Infinity;
            let maxX = -Infinity;
            let maxY = -Infinity;

            nodes.forEach(node => {
                const el = this.nodeElements.get(node.id);
                const w = el ? el.offsetWidth : (node.width || 180);
                const h = el ? el.offsetHeight : (node.height || 150);
                if (node.x < minX) minX = node.x;
                if (node.y < minY) minY = node.y;
                if (node.x + w > maxX) maxX = node.x + w;
                if (node.y + h > maxY) maxY = node.y + h;
            });

            const padding = 30;
            minX -= padding;
            minY -= padding;
            maxX += padding;
            maxY += padding;

            const width = maxX - minX;
            const height = maxY - minY;

            const colors = this.getModelColors(model.id);
            const isModelSelected = this.selectedModelId === model.id;

            const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
            rect.setAttribute('x', minX.toString());
            rect.setAttribute('y', minY.toString());
            rect.setAttribute('width', width.toString());
            rect.setAttribute('height', height.toString());
            rect.setAttribute('fill', isModelSelected ? colors.faint.replace('0.04', '0.1') : colors.faint);
            rect.setAttribute('stroke', colors.base);
            rect.setAttribute('stroke-width', isModelSelected ? '3' : '1.5');
            rect.setAttribute('stroke-dasharray', isModelSelected ? 'none' : '4, 4');
            rect.setAttribute('class', `model-region-rect${isModelSelected ? ' selected' : ''}`);
            rect.setAttribute('data-model-id', model.id);
            rect.style.pointerEvents = 'auto';
            rect.style.cursor = 'grab';
            if (isModelSelected) {
                rect.style.filter = `drop-shadow(0 0 6px ${colors.base})`;
            }
            regionsGroup.appendChild(rect);

            const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
            label.setAttribute('x', (minX + 10).toString());
            label.setAttribute('y', (minY + 20).toString());
            label.setAttribute('fill', colors.base);
            label.setAttribute('class', 'model-region-label');
            label.setAttribute('data-model-id', model.id);
            label.style.pointerEvents = 'auto';
            label.style.cursor = 'grab';
            
            let labelText = model.name;
            if (model.filename) {
                labelText += ` (${model.filename})`;
            }
            if (activeWs.activeModelId === model.id) {
                labelText += ' ✏';
            }
            label.textContent = labelText;
            regionsGroup.appendChild(label);

            const tidyBtn = document.createElementNS('http://www.w3.org/2000/svg', 'text');
            tidyBtn.setAttribute('x', (maxX - 55).toString());
            tidyBtn.setAttribute('y', (minY + 20).toString());
            tidyBtn.setAttribute('fill', colors.base);
            tidyBtn.setAttribute('class', 'model-region-tidy-btn');
            tidyBtn.style.pointerEvents = 'auto';
            tidyBtn.style.cursor = 'pointer';
            tidyBtn.style.fontSize = '11px';
            tidyBtn.style.fontWeight = 'bold';
            tidyBtn.textContent = '✨ Tidy';
            tidyBtn.addEventListener('mousedown', (e) => e.stopPropagation());
            tidyBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.tidyUpModel(model.id);
            });
            regionsGroup.appendChild(tidyBtn);

            const handleModelMouseDown = (e: MouseEvent) => {
                if (this.spacePressed || e.button !== 0) return;
                e.stopPropagation();
                e.preventDefault();

                this.stateManager.setActiveModel(model.id);
                this.selectedModelId = model.id;
                this.selectedNodeIds.clear();
                this.selectNode(null);
                this.selectedConnection = null;

                this.isDraggingModel = true;
                this.draggedModelId = model.id;

                const rectBound = this.viewport.getBoundingClientRect();
                const worldX = (e.clientX - rectBound.left - this.panX) / this.zoom;
                const worldY = (e.clientY - rectBound.top - this.panY) / this.zoom;
                this.dragStartWorldX = worldX;
                this.dragStartWorldY = worldY;

                this.draggedNodesStartPositions.clear();
                model.nodes.forEach(n => {
                    this.draggedNodesStartPositions.set(n.id, { x: n.x, y: n.y });
                });

                this.render();
            };

            const handleModelDblClick = async (e: MouseEvent) => {
                e.stopPropagation();
                e.preventDefault();
                const newName = await CustomDialog.prompt("Enter new model name:", model.name, "Rename Model");
                if (newName && newName.trim() && newName.trim() !== model.name) {
                    this.stateManager.renameModel(model.id, newName.trim());
                }
            };

            rect.addEventListener('mousedown', handleModelMouseDown);
            label.addEventListener('mousedown', handleModelMouseDown);
            rect.addEventListener('dblclick', handleModelDblClick);
            label.addEventListener('dblclick', handleModelDblClick);
        });
    }

    private handleInputPortMouseDown(e: MouseEvent, nodeId: string, portId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        const existingIndex = state.connections.findIndex(conn =>
            conn.toNode === nodeId && conn.toPort === portId
        );

        if (existingIndex !== -1) {
            e.stopPropagation();
            e.preventDefault();

            const conn = state.connections[existingIndex];

            // Remove connection from state immediately
            state.connections.splice(existingIndex, 1);
            if (portId === 'material') {
                const node = state.nodes.find(n => n.id === nodeId);
                if (node) {
                    node.parameters['material'] = '';
                }
            } else if (portId === 'air') {
                const node = state.nodes.find(n => n.id === nodeId);
                if (node) {
                    node.parameters['ambient_air_material'] = '';
                    node.parameters['ambient_air_target'] = '';
                }
            } else if (portId === 'charge' || portId === 'explosive') {
                const node = state.nodes.find(n => n.id === nodeId);
                if (node) {
                    node.parameters['explosive_charge'] = '';
                    node.parameters['target_domain'] = '';
                }
            }
            const owningModel = this.stateManager.getModelForNode(nodeId) || this.stateManager.getActiveModel();
            if (owningModel) {
                this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
            }
            this.stateManager.pushState(state);

            // Start dragging wire from the original output port
            this.isDraggingWire = true;
            this.dragSourceNodeId = conn.fromNode;
            this.dragSourcePortId = conn.fromPort;
            this.dragSourceIsInput = false;
            this.detachedConnection = conn;

            // Set mouse position
            const ctm = this.svg.getScreenCTM();
            if (ctm) {
                const pt = new DOMPoint(e.clientX, e.clientY);
                const worldPoint = pt.matrixTransform(ctm.inverse());
                this.mouseWorldPosition = { x: worldPoint.x, y: worldPoint.y };
            }
            this.render();
        } else {
            // Dragging directly from an unconnected input port (reverse wire drag)
            e.stopPropagation();
            e.preventDefault();
            this.isDraggingWire = true;
            this.dragSourceNodeId = nodeId;
            this.dragSourcePortId = portId;
            this.dragSourceIsInput = true;
            this.detachedConnection = null;

            const ctm = this.svg.getScreenCTM();
            if (ctm) {
                const pt = new DOMPoint(e.clientX, e.clientY);
                const worldPoint = pt.matrixTransform(ctm.inverse());
                this.mouseWorldPosition = { x: worldPoint.x, y: worldPoint.y };
            }
            this.render();
        }
    }

    private updateConnections(state: SimulationState): void {
        this.svg.innerHTML = '';
        this.updateModelRegions();
        const valResults = this.validateGraph(state);

        state.connections.forEach(edge => {
            const fromNode = state.nodes.find(n => n.id === edge.fromNode);
            const toNode = state.nodes.find(n => n.id === edge.toNode);
            if (!fromNode || !toNode) return;
            const fromPos = this.getPortPosition(fromNode, edge.fromPort, false);
            const toPos = this.getPortPosition(toNode, edge.toPort, true);
            if (!fromPos || !toPos) return;

            const dist = Math.sqrt(Math.pow(toPos.x - fromPos.x, 2) + Math.pow(toPos.y - fromPos.y, 2));
            const strength = Math.max(dist * 0.5, 50);

            const fromOrient = fromNode.orientation || 'HORIZ';
            const toOrient = toNode.orientation || 'HORIZ';

            const cp1X = fromOrient === 'VERT' ? fromPos.x : fromPos.x + strength;
            const cp1Y = fromOrient === 'VERT' ? fromPos.y + strength : fromPos.y;

            const cp2X = toOrient === 'VERT' ? toPos.x : toPos.x - strength;
            const cp2Y = toOrient === 'VERT' ? toPos.y - strength : toPos.y;

            const isSelected = this.selectedConnection &&
                               this.selectedConnection.fromNode === edge.fromNode &&
                               this.selectedConnection.fromPort === edge.fromPort &&
                               this.selectedConnection.toNode === edge.toNode &&
                               this.selectedConnection.toPort === edge.toPort;

            const group = document.createElementNS('http://www.w3.org/2000/svg', 'g');
            group.setAttribute('class', 'edge-group');
            if (isSelected) {
                group.classList.add('selected');
            }

            const connKey = `${edge.fromNode}:${edge.fromPort}->${edge.toNode}:${edge.toPort}`;
            const flawMsg = valResults.flawedConnections.get(connKey);
            const isFlawed = flawMsg !== undefined;

            if (isFlawed) {
                group.classList.add('flawed');
            }

            const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
            const d = `M ${fromPos.x} ${fromPos.y} C ${cp1X} ${cp1Y}, ${cp2X} ${cp2Y}, ${toPos.x} ${toPos.y}`;
            path.setAttribute('d', d);
            
            if (isFlawed) {
                path.setAttribute('class', 'edge-path flawed');
                const titleEl = document.createElementNS('http://www.w3.org/2000/svg', 'title');
                titleEl.textContent = `Warning: ${flawMsg}`;
                group.appendChild(titleEl);
            } else {
                path.setAttribute('class', 'edge-path');
            }

            const fromModelId = this.stateManager.getAllModels().find(m => m.nodes.some(n => n.id === edge.fromNode))?.id;
            const toModelId = this.stateManager.getAllModels().find(m => m.nodes.some(n => n.id === edge.toNode))?.id;

            if (isFlawed) {
                path.style.stroke = '#ef4444';
                path.style.strokeWidth = '3px';
            } else if (fromModelId && toModelId && fromModelId === toModelId) {
                const colors = this.getModelColors(fromModelId);
                path.style.stroke = colors.base;
                path.style.strokeWidth = '2px';
            } else {
                path.style.stroke = '#a855f7';
                path.setAttribute('stroke-dasharray', '2, 2');
                path.style.strokeWidth = '2px';
            }
            path.setAttribute('fill', 'none');


            const interactivePath = document.createElementNS('http://www.w3.org/2000/svg', 'path');
            interactivePath.setAttribute('d', d);
            interactivePath.setAttribute('class', 'edge-path-interactive');

            interactivePath.addEventListener('mousedown', (e) => {
                e.stopPropagation();
                this.selectNode(null);
                this.selectedConnection = edge;
                this.render();
            });

            interactivePath.addEventListener('contextmenu', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.selectNode(null);
                this.selectedConnection = edge;
                this.render();
                this.showConnectionContextMenu(e.clientX, e.clientY, edge);
            });

            group.appendChild(path);
            group.appendChild(interactivePath);
            this.svg.appendChild(group);
        });


        if (this.isDraggingWire && this.dragSourceNodeId) {
            const sourceNode = state.nodes.find(n => n.id === this.dragSourceNodeId);
            const isInput = !!this.dragSourceIsInput;
            const fromPos = this.getPortPosition(sourceNode!, this.dragSourcePortId!, isInput);
            if (fromPos) {
                const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
                const toPos = this.mouseWorldPosition;
                const dist = Math.sqrt(Math.pow(toPos.x - fromPos.x, 2) + Math.pow(toPos.y - fromPos.y, 2));
                const strength = Math.max(dist * 0.5, 50);

                const fromOrient = sourceNode!.orientation || 'HORIZ';
                const cp1X = fromOrient === 'VERT' 
                    ? fromPos.x 
                    : (isInput ? fromPos.x - strength : fromPos.x + strength);
                const cp1Y = fromOrient === 'VERT' 
                    ? (isInput ? fromPos.y - strength : fromPos.y + strength) 
                    : fromPos.y;

                const cp2X = this.layoutOrientation === 'VERT' 
                    ? toPos.x 
                    : (isInput ? toPos.x + strength : toPos.x - strength);
                const cp2Y = this.layoutOrientation === 'VERT' 
                    ? (isInput ? toPos.y + strength : toPos.y - strength) 
                    : toPos.y;

                const d = `M ${fromPos.x} ${fromPos.y} C ${cp1X} ${cp1Y}, ${cp2X} ${cp2Y}, ${toPos.x} ${toPos.y}`;
                path.setAttribute('d', d);
                path.setAttribute('stroke', '#00f0ff');
                path.setAttribute('stroke-dasharray', '5,5');
                path.setAttribute('fill', 'none');
                this.svg.appendChild(path);
            }
        }
    }

    private getPortColorClass(nodeType: string, portId: string): string {
        if (nodeType === 'DomainMesh' || isDomainMesh2DNode(nodeType) || isDomainMesh3DNode(nodeType) || portId === 'mesh') return 'domain';
        if (nodeType === 'STLGeometry' || nodeType === 'PrimitiveGeometry3D' || nodeType === 'Obstacle3D' || portId === 'stl') return 'domain';
        if (nodeType === 'Charge1D' || nodeType === 'Charge2D' || portId === 'explosive') return 'explosive';
        if (portId === 'ideal_gas') return 'material';
        if (nodeType === 'DetonatorLocation' || nodeType === 'DetonatorLocation3D' || nodeType === 'TriggerLocation' || nodeType === 'TriggerLocation3D' || portId === 'detonator' || portId === 'trigger') return 'detonator';
        if (nodeType === 'RemapNode' || nodeType === 'Remap1DTo2DNode' || nodeType === 'Remap1DTo3DNode' || nodeType === 'Remap2DTo3DNode' || nodeType === 'Remap3DTo3DNode' || portId === 'remap') return 'remap';
        if (nodeType === 'HardwareConfig' || portId === 'hardware') return 'hardware';
        if (portId === 'telemetry' || portId === 'mpm_in' || portId === 'in_2' || (portId === 'in' && (nodeType === 'TelemetryText' || nodeType === 'TelemetryGraph' || nodeType === 'TelemetryContour' || nodeType === 'Telemetry3DViewport'))) return 'telemetry';
        return 'material';
    }

    private getPortPosition(node: Node, portId: string, isInput: boolean): { x: number, y: number } | null {
        const offsetKey = `${node.id}:${portId}:${isInput}`;
        const cached = this.portOffsets.get(offsetKey);
        if (cached) {
            return { x: node.x + cached.dx, y: node.y + cached.dy };
        }

        // compact, full-panel, and TelemetryText (all HORIZ modes) use representative bullets
        const useRepresentative = node.displayMode === 'compact' || node.displayMode === 'full-panel' || (node.type === 'TelemetryText' && (node.orientation || 'HORIZ') === 'HORIZ');
        const bulletId = useRepresentative
            ? (isInput ? `${this.panelId}-port-in-${node.id}-representative` : `${this.panelId}-port-out-${node.id}-representative`)
            : (isInput ? `${this.panelId}-port-in-${node.id}-${portId}` : `${this.panelId}-port-out-${node.id}-${portId}`);

        const bullet = document.getElementById(bulletId);
        if (bullet) {
            const rect = bullet.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
                const nodeEl = this.nodeElements.get(node.id);
                if (nodeEl) {
                    const nodeRect = nodeEl.getBoundingClientRect();
                    if (nodeRect.width > 0 && nodeRect.height > 0) {
                        const dx = (rect.left + rect.width / 2 - nodeRect.left) / this.zoom;
                        const dy = (rect.top + rect.height / 2 - nodeRect.top) / this.zoom;
                        this.portOffsets.set(offsetKey, { dx, dy });
                        return { x: node.x + dx, y: node.y + dy };
                    }
                }

                const centerX = rect.left + rect.width / 2;
                const centerY = rect.top + rect.height / 2;

                const ctm = this.svg.getScreenCTM();
                if (!ctm) return null;
                const pt = new DOMPoint(centerX, centerY);
                const worldPoint = pt.matrixTransform(ctm.inverse());
                const dx = worldPoint.x - node.x;
                const dy = worldPoint.y - node.y;
                this.portOffsets.set(offsetKey, { dx, dy });
                return { x: worldPoint.x, y: worldPoint.y };
            }
        }

        // Fallback for hidden ports (e.g., full-panel mode)
        const el = this.nodeElements.get(node.id);
        const w = el ? el.offsetWidth : (node.width || 200);
        const h = el ? el.offsetHeight : (node.height || 100);

        const nodeOrient = node.orientation || 'HORIZ';
        let fallbackX: number;
        let fallbackY: number;
        if (nodeOrient === 'HORIZ') {
            fallbackX = node.x + (isInput ? 0 : w);
            fallbackY = node.y + h / 2;
        } else {
            fallbackX = node.x + w / 2;
            fallbackY = node.y + (isInput ? 0 : h);
        }
        return { x: fallbackX, y: fallbackY };
    }

    private renderTelemetryContent(node: Node, container: HTMLElement): void {
        if (node.type === 'TelemetryText') {
            const curFont = Number(node.parameters?.font_size ?? 11);

            const FONT_STACK = "'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, Courier, monospace";

            let header = container.querySelector('.node-telemetry-header') as HTMLElement;
            if (!header) {
                header = document.createElement('div');
                header.className = 'node-telemetry-header';
                header.style.background = '#0b0f19';
                header.style.color = '#38bdf8';
                header.style.fontFamily = FONT_STACK;
                header.style.fontSize = `${curFont}px`;
                header.style.padding = '4px 8px';
                header.style.borderBottom = '1px solid #1e293b';
                header.style.whiteSpace = 'pre';
                header.style.overflowX = 'hidden';
                header.style.fontWeight = '500';
                header.style.letterSpacing = '0px';
                header.style.fontVariantNumeric = 'tabular-nums';
                header.style.boxSizing = 'border-box';
                header.style.userSelect = 'none';
                container.appendChild(header);
            }
            const headerText = getTelemetryHeader(node);
            header.textContent = headerText;
            header.style.fontSize = `${curFont}px`;
            header.style.display = headerText ? 'block' : 'none';

            let body = container.querySelector('.node-body-text') as HTMLElement;
            if (!body) {
                body = document.createElement('div');
                body.className = 'node-body-text';
                body.style.flex = '1';
                body.style.minHeight = '0';
                body.style.background = '#030712';
                body.style.color = '#e2e8f0';
                body.style.fontFamily = FONT_STACK;
                body.style.fontSize = `${curFont}px`;
                body.style.padding = '6px 8px';
                body.style.overflowY = 'auto';
                body.style.overflowX = 'auto';
                body.style.whiteSpace = 'pre';
                body.style.wordBreak = 'normal';
                body.style.lineHeight = '1.4';
                body.style.fontWeight = '500';
                body.style.letterSpacing = '0px';
                body.style.fontVariantNumeric = 'tabular-nums';
                body.style.boxSizing = 'border-box';

                // Sync header scroll with body scroll
                body.addEventListener('scroll', () => {
                    if (header) header.scrollLeft = body.scrollLeft;
                });

                // Ctrl + Mouse Wheel Zoom
                body.addEventListener('wheel', (e: WheelEvent) => {
                    if (e.ctrlKey || e.metaKey) {
                        e.preventDefault();
                        e.stopPropagation();
                        const current = Number(node.parameters.font_size ?? 11);
                        const FONT_SIZES = [8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22];
                        const curIdx = FONT_SIZES.indexOf(current);
                        let nextIdx: number;
                        if (e.deltaY < 0) {
                            nextIdx = curIdx >= 0 && curIdx < FONT_SIZES.length - 1 ? curIdx + 1 : (curIdx < 0 ? 4 : curIdx);
                        } else {
                            nextIdx = curIdx > 0 ? curIdx - 1 : 0;
                        }
                        const newSz = FONT_SIZES[nextIdx];
                        if (newSz !== current) {
                            node.parameters.font_size = newSz;
                            this.stateManager.updateNodeParametersInPlace(node.id, { font_size: newSz });
                            body.style.fontSize = `${newSz}px`;
                            header.style.fontSize = `${newSz}px`;
                        }
                    }
                }, { passive: false });

                container.appendChild(body);
            }
            body.style.fontSize = `${curFont}px`;

            const logs = this.stateManager.getTelemetry(node.id) || [];
            if (body.children.length !== logs.length) {
                body.innerHTML = '';
                logs.forEach((line: string) => {
                    const lineEl = document.createElement('div');
                    lineEl.className = 'log-line';
                    lineEl.textContent = line;
                    lineEl.style.whiteSpace = 'pre';
                    if (line.includes('[ERROR]') || line.includes('[FATAL]')) {
                        lineEl.style.color = '#f87171';
                    } else if (line.includes('[WARN]')) {
                        lineEl.style.color = '#fbbf24';
                    } else if (line.includes('│')) {
                        lineEl.style.color = '#e2e8f0';
                    } else {
                        lineEl.style.color = '#94a3b8';
                    }
                    body.appendChild(lineEl);
                });
                body.scrollTop = body.scrollHeight;
            }
        } else if (node.type === 'TelemetryGraph') {
            // Channel metadata matching ChartWorker 1D spatial channels
            const CHANNELS: { id: number; label: string; color: string }[] = [
                { id: 0, label: 'Pressure P',       color: '#00f0ff' },
                { id: 8, label: 'Overpressure ΔP',  color: '#38bdf8' },
                { id: 1, label: 'Density ρ',        color: '#f0a000' },
                { id: 2, label: 'Velocity u_r',     color: '#a0f000' },
                { id: 3, label: 'Int. Energy e',    color: '#f000a0' },
                { id: 4, label: 'All Species',      color: '#a000f0' },
                { id: 5, label: 'Reacted α₁',       color: '#f97316' },
                { id: 6, label: 'Unreacted α₂',     color: '#ef4444' },
                { id: 7, label: 'Ambient Air',      color: '#94a3b8' },
            ];
            const currentChannel = Number(node.parameters?.telemetry_channel ?? 0);
            const currentChannelDef = CHANNELS.find(c => c.id === currentChannel) ?? CHANNELS[0];
            const currentStride = Number(node.parameters?.plot_stride ?? 1);
            const STRIDES = [
                { label: '1x', value: 1 },
                { label: '2x', value: 2 },
                { label: '5x', value: 5 },
                { label: '10x', value: 10 },
                { label: '20x', value: 20 },
                { label: '50x', value: 50 },
                { label: '100x', value: 100 }
            ];

            const ownerModel = this.stateManager.getAllModels().find(m => m.nodes.some(n => n.id === node.id));
            const modelNodes = ownerModel ? ownerModel.nodes : (this.stateManager.getCurrentState()?.nodes || []);
            const meshNode = modelNodes.find(n => n.type === 'DomainMesh');
            const is1D = (meshNode?.parameters?.dimension ?? '1D') === '1D';
            const domainRadius = Number(meshNode?.parameters?.domain_radius ?? 1.0);
            const xAxisMode = is1D ? (node.parameters?.x_axis_mode ?? 'radius') : 'cell_id';

            const worker = this.nodeWorkers.get(node.id);
            if (worker) {
                // Sync channel, colour, bounds, grid, and x-axis mode on every render pass
                worker.postMessage({
                    type: 'setConfig',
                    showAxes: node.displayMode === 'expanded',
                    channel: currentChannel,
                    color: node.parameters?.color ?? currentChannelDef.color,
                    autoScale: node.parameters?.auto_scale !== false,
                    autoScaleY: node.parameters?.auto_scale !== false,
                    logScale: node.parameters?.log_scale === true,
                    min: node.parameters?.min_y !== undefined ? Number(node.parameters.min_y) : 0,
                    max: node.parameters?.max_y !== undefined ? Number(node.parameters.max_y) : 1000000,
                    showGrid: node.parameters?.show_grid !== false,
                    xAxisMode: xAxisMode,
                    domainRadius: domainRadius
                });
            }

            if (!container.querySelector('canvas')) {
                // --- Channel/Rate selector bar ---
                const selectorBar = document.createElement('div');
                selectorBar.className = 'telemetry-channel-bar';
                
                const channelLabelSpan = document.createElement('span');
                channelLabelSpan.className = 'telemetry-channel-label';
                channelLabelSpan.textContent = 'Ch:';
                selectorBar.appendChild(channelLabelSpan);

                const select = this.createCustomDropdown(
                    CHANNELS.map(ch => ({ value: String(ch.id), label: ch.label })),
                    String(currentChannel),
                    (val) => {
                        const ch = parseInt(val, 10);
                        const newColor = CHANNELS.find(c => c.id === ch)?.color ?? '#00f0ff';
                        this.stateManager.updateNodeParametersInPlace(node.id, {
                            telemetry_channel: ch,
                            color: newColor
                        });
                    },
                    'telemetry-channel-select'
                );
                selectorBar.appendChild(select);

                const strideLabelSpan = document.createElement('span');
                strideLabelSpan.className = 'telemetry-channel-label';
                strideLabelSpan.style.marginLeft = '8px';
                strideLabelSpan.textContent = 'Rate:';
                selectorBar.appendChild(strideLabelSpan);

                const strideSelect = this.createCustomDropdown(
                    STRIDES.map(st => ({ value: String(st.value), label: st.label })),
                    String(currentStride),
                    (val) => {
                        const newStride = parseInt(val, 10);
                        this.stateManager.updateNodeParametersInPlace(node.id, {
                            plot_stride: newStride
                        });
                    },
                    'telemetry-stride-select'
                );
                selectorBar.appendChild(strideSelect);

                container.appendChild(selectorBar);

                // --- Graph canvas ---
                const graphBody = document.createElement('div');
                graphBody.className = 'node-body-graph';
                graphBody.style.flex = '1';
                container.appendChild(graphBody);

                const canvas = document.createElement('canvas');
                canvas.style.width = '100%';
                canvas.style.height = '100%';
                graphBody.appendChild(canvas);

                const newWorker = new Worker(new URL('./ChartWorker.ts', import.meta.url), { type: 'module' });
                this.nodeWorkers.set(node.id, newWorker);
                newWorker.onmessage = (e) => {
                    if (e.data.type === 'bounds') {
                        if (node.parameters) {
                            node.parameters.min_y = e.data.minY;
                            node.parameters.max_y = e.data.maxY;
                        }
                    }
                };
                const offscreen = (canvas as any).transferControlToOffscreen();
                newWorker.postMessage({ type: 'init', canvas: offscreen }, [offscreen] as any);
                newWorker.postMessage({
                    type: 'setConfig',
                    channel: currentChannel,
                    color: node.parameters?.color ?? currentChannelDef.color,
                    autoScale: node.parameters?.auto_scale !== false,
                    autoScaleY: node.parameters?.auto_scale !== false,
                    logScale: node.parameters?.log_scale === true,
                    min: node.parameters?.min_y !== undefined ? Number(node.parameters.min_y) : 0,
                    max: node.parameters?.max_y !== undefined ? Number(node.parameters.max_y) : 1000000,
                    showGrid: node.parameters?.show_grid !== false,
                    showAxes: node.displayMode === 'expanded',
                    xAxisMode: xAxisMode,
                    domainRadius: domainRadius
                });

                requestAnimationFrame(() => {
                    newWorker.postMessage({
                        type: 'resize',
                        width: canvas.clientWidth || 300,
                        height: canvas.clientHeight || 150
                    });
                });

                const initialData = this.stateManager.getTelemetry(node.id);
                if (initialData) {
                    if (initialData instanceof ArrayBuffer) {
                        const bufferCopy = initialData.slice(0);
                        newWorker.postMessage(bufferCopy, [bufferCopy]);
                    } else {
                        const pressureData = initialData.data || initialData.telemetry;
                        if (pressureData && (Array.isArray(pressureData) || pressureData instanceof Float32Array)) {
                            newWorker.postMessage({ type: 'data', telemetry: pressureData });
                        }
                    }
                }
            } else {
                // Sync selector value if it was changed programmatically
                const select = container.querySelector('.telemetry-channel-select') as HTMLElement;
                if (select) {
                    const trigger = select.querySelector('.custom-select-trigger');
                    if (trigger) {
                        if (currentChannelDef && trigger.textContent !== currentChannelDef.label) {
                            trigger.textContent = currentChannelDef.label;
                            select.querySelectorAll('.custom-select-option').forEach(opt => {
                                const optEl = opt as HTMLElement;
                                if (optEl.dataset.value === String(currentChannel)) {
                                    optEl.classList.add('selected');
                                } else {
                                    optEl.classList.remove('selected');
                                }
                            });
                        }
                    }
                }

                const strideSelect = container.querySelector('.telemetry-stride-select') as HTMLElement;
                if (strideSelect) {
                    const trigger = strideSelect.querySelector('.custom-select-trigger');
                    if (trigger) {
                        const currentOpt = STRIDES.find(st => st.value === currentStride);
                        if (currentOpt && trigger.textContent !== currentOpt.label) {
                            trigger.textContent = currentOpt.label;
                            strideSelect.querySelectorAll('.custom-select-option').forEach(opt => {
                                const optEl = opt as HTMLElement;
                                if (optEl.dataset.value === String(currentStride)) {
                                    optEl.classList.add('selected');
                                } else {
                                    optEl.classList.remove('selected');
                                }
                            });
                        }
                    }
                }
            }
        } else if (node.type === 'Telemetry3DViewport') {
            const existing = this.viewport3Ds.get(node.id);
            if (existing) {
                existing.destroy();
                this.viewport3Ds.delete(node.id);
            }
            container.innerHTML = '';
            container.style.padding = '8px';
            container.style.display = 'flex';
            container.style.flexDirection = 'column';
            container.style.gap = '6px';
            container.style.fontFamily = 'var(--font-mono, monospace)';
            container.style.fontSize = '11px';
            container.style.color = '#ccc';

            const slices = node.parameters?.slices || [];
            const focusedSliceIdx = node.parameters?.focusedSliceIndex ?? 0;
            const focusedSlice = slices[focusedSliceIdx] || slices[0];
            const qty = focusedSlice?.quantities?.[0] || 'pressure';
            const colormap = focusedSlice?.colormap || 'rainbow';

            const infoBox = document.createElement('div');
            infoBox.style.background = 'rgba(0, 0, 0, 0.4)';
            infoBox.style.border = '1px solid rgba(255, 255, 255, 0.08)';
            infoBox.style.borderRadius = '4px';
            infoBox.style.padding = '6px 8px';
            infoBox.style.display = 'flex';
            infoBox.style.flexDirection = 'column';
            infoBox.style.gap = '4px';

            infoBox.innerHTML = `
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="color:#00f0ff; font-weight:600;">📊 3D Viewport</span>
                    <span style="color:#888; font-size:10px;">${slices.length} Slice${slices.length === 1 ? '' : 's'}</span>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:10px;">
                    <span style="color:#aaa;">Quantity:</span>
                    <span style="color:#fff; text-transform:capitalize;">${qty}</span>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:10px;">
                    <span style="color:#aaa;">Colormap:</span>
                    <span style="color:#fff; text-transform:capitalize;">${colormap}</span>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:10px;">
                    <span style="color:#aaa;">Render:</span>
                    <span style="color:#00ff66;">Hardware Accelerated</span>
                </div>
            `;
            container.appendChild(infoBox);

            const btnRow = document.createElement('div');
            btnRow.style.display = 'flex';
            btnRow.style.gap = '6px';
            btnRow.style.marginTop = 'auto';

            const inspectBtn = document.createElement('button');
            inspectBtn.className = 'header-button primary';
            inspectBtn.style.flex = '1';
            inspectBtn.style.padding = '4px 6px';
            inspectBtn.style.fontSize = '10px';
            inspectBtn.style.cursor = 'pointer';
            inspectBtn.textContent = '🔍 Inspect in 3D';
            inspectBtn.title = 'Open and focus this 3D Viewport in the dedicated Viewport panel / Node Viewer';
            inspectBtn.onclick = (e) => {
                e.stopPropagation();
                this.stateManager.setSelectedNode(node.id);
                this.stateManager.setFocusedViewport(node.id, `vp-${node.id}`);
            };
            btnRow.appendChild(inspectBtn);

            container.appendChild(btnRow);
        } else if (node.type === 'TelemetryContour') {
            const state = this.stateManager.getCurrentState();
            const conns = state?.connections.filter(c => c.toNode === node.id) || [];
            const connectedSolvers = conns.map(c => state?.nodes.find(n => n.id === c.fromNode)).filter(Boolean);
            const hasMPM = connectedSolvers.some(n => n?.type === 'MPMDomain2D' || n?.type === 'FSICoupler2D');
            const hasCFD = connectedSolvers.some(n => n?.type === 'CFDSolver2D' || n?.type === 'FSICoupler2D') || connectedSolvers.length === 0;

            const CHANNELS: { id: number; label: string }[] = [];
            if (hasCFD) {
                CHANNELS.push(
                    { id: 0, label: 'Pressure P' },
                    { id: 10, label: 'Overpressure ΔP' },
                    { id: 1, label: 'Density ρ' },
                    { id: 9, label: 'Velocity |u|' },
                    { id: 2, label: 'Radial Vel u_r' },
                    { id: 3, label: 'Axial Vel u_z' },
                    { id: 4, label: 'Spec Energy e' },
                    { id: 5, label: 'Reacted α₁' },
                    { id: 6, label: 'Unreacted α₂' }
                );
            }
            if (hasMPM) {
                CHANNELS.push(
                    { id: 7, label: 'Von Mises Stress' },
                    { id: 8, label: 'Plastic Strain' }
                );
            }
            if (CHANNELS.length === 0) {
                CHANNELS.push({ id: 0, label: 'Pressure P' }, { id: 1, label: 'Density ρ' }, { id: 9, label: 'Velocity |u|' });
            }
            const defaultCh = CHANNELS[0].id;
            const rawCh = Number(node.parameters?.telemetry_channel ?? defaultCh);
            const currentChannel = CHANNELS.some(c => c.id === rawCh) ? rawCh : defaultCh;
            const currentStride = Number(node.parameters?.downsample_stride ?? 1);
            const currentRate = Number(node.parameters?.refresh_rate ?? 0.0);

            const STRIDES = [
                { value: '1', label: '1x (Full)' },
                { value: '2', label: '2x' },
                { value: '3', label: '3x' },
                { value: '4', label: '4x' },
                { value: '5', label: '5x' },
                { value: '8', label: '8x' }
            ];

            const RATES = [
                { value: '0', label: 'Max FPS' },
                { value: '0.016', label: '60 FPS (0.016s)' },
                { value: '0.033', label: '30 FPS (0.033s)' },
                { value: '0.05', label: '20 FPS (0.05s)' },
                { value: '0.1', label: '10 FPS (0.1s)' },
                { value: '0.2', label: '5 FPS (0.2s)' },
                { value: '0.5', label: '2 FPS (0.5s)' },
                { value: '1.0', label: '1 FPS (1.0s)' },
                { value: '2.0', label: '0.5 FPS (2.0s)' },
                { value: '5.0', label: '0.2 FPS (5.0s)' },
                { value: '10.0', label: '0.1 FPS (10.0s)' }
            ];

            let isAxisymmetric = true;
            let chargeInfo = null;
            let detonatorInfo = null;
            let max_r = 1.0;
            let max_z = 1.0;
            let solverNode: any = null;
            let meshNode: any = null;
            if (state) {
                const conns = state.connections.filter(c => c.toNode === node.id);
                for (const c of conns) {
                    const candidate = state.nodes.find(n => n.id === c.fromNode);
                    if (candidate && (candidate.type === 'CFDSolver2D' || candidate.type === 'MPMDomain2D')) {
                        solverNode = candidate;
                        break;
                    }
                }
                if (!solverNode) {
                    solverNode = state.nodes.find(n => n.type === 'CFDSolver2D' || n.type === 'MPMDomain2D') || null;
                }

                if (solverNode) {
                    const ownerModel = this.stateManager.getAllModels().find(m => m.nodes.some(n => n.id === solverNode.id));
                    const modelNodes = ownerModel ? ownerModel.nodes : state.nodes;

                    const meshConn = state.connections.find(c => c.toNode === solverNode.id && c.toPort === 'mesh');
                    meshNode = meshConn ? modelNodes.find(n => n.id === meshConn.fromNode && isDomainMesh2DNode(n.type)) : null;
                    if (!meshNode) {
                        meshNode = modelNodes.find(n => isDomainMesh2DNode(n.type)) || null;
                    }
                    if (meshNode) {
                        isAxisymmetric = (meshNode.parameters?.coordinate_system ?? 'Axisymmetric') === 'Axisymmetric';
                    }

                    max_r = Number(meshNode?.parameters?.max_r ?? 1.0);
                    max_z = Number(meshNode?.parameters?.max_z ?? 1.0);

                    let chargeNode = null;
                    // 1. Direct connection to solver's 'charge' port
                    const solverChargeConn = state.connections.find(c => c.toNode === solverNode.id && c.toPort === 'charge');
                    chargeNode = solverChargeConn ? modelNodes.find(n => n.id === solverChargeConn.fromNode && n.type === 'Charge2D') : null;

                    // 2. Connection fallback for 2D
                    if (!chargeNode) {
                        chargeNode = modelNodes.find(n => n.type === 'Charge2D') || null;
                    }

                    if (chargeNode) {
                        chargeInfo = {
                            shape: chargeNode.parameters?.charge_shape ?? 'Sphere',
                            r: Number(chargeNode.parameters?.charge_r ?? 0.0),
                            z: Number(chargeNode.parameters?.charge_z ?? 0.0),
                            radius: Number(chargeNode.parameters?.charge_radius ?? 0.05),
                            height: Number(chargeNode.parameters?.charge_height ?? 0.1),
                            max_r: max_r,
                            max_z: max_z
                        };
                    } else {
                        // 3. Try to get charge geometry from Remapper
                        const remapConn = state.connections.find(c => c.toNode === solverNode.id && c.toPort === 'remap');
                        if (remapConn) {
                            const remapNode = state.nodes.find(n => n.id === remapConn.fromNode && (n.type === 'RemapNode' || n.type === 'Remap1DTo2DNode'));
                            if (remapNode) {
                                const ws = this.stateManager.getActiveWorkspace();
                                const wsConns = ws ? (ws.connections || []) : [];
                                const solver1DConn = wsConns.find(c => c.toNode === remapNode.id && c.toPort === 'in');

                                if (solver1DConn) {
                                    const allModels = this.stateManager.getAllModels();
                                    let solver1DNode = null;
                                    let model1D = null;
                                    for (const m of allModels) {
                                        const found = m.nodes.find(n => n.id === solver1DConn.fromNode && n.type === 'CFDSolver');
                                        if (found) {
                                            solver1DNode = found;
                                            model1D = m;
                                            break;
                                        }
                                    }

                                    if (solver1DNode && model1D) {
                                        const painterConn = model1D.connections.find(c => c.toNode === solver1DNode.id && c.toPort === 'in');
                                        const painterNode = painterConn ? model1D.nodes.find(n => n.id === painterConn.fromNode && n.type === 'ThePainter') : null;
                                        if (painterNode) {
                                            const charge1DConn = model1D.connections.find(c => c.toNode === painterNode.id && c.toPort === 'explosive');
                                            const charge1DNode = charge1DConn ? model1D.nodes.find(n => n.id === charge1DConn.fromNode && n.type === 'Charge1D') : null;
                                            if (charge1DNode) {
                                                chargeInfo = {
                                                    shape: 'Sphere', // 1D remapped into 2D is always a spherical boundary
                                                    r: Number(remapNode.parameters?.explosive_r ?? 0.0),
                                                    z: Number(remapNode.parameters?.explosive_z ?? 0.0),
                                                    radius: Number(charge1DNode.parameters?.charge_radius ?? 0.05),
                                                    height: 0.1, // N/A for Sphere
                                                    max_r: max_r,
                                                    max_z: max_z
                                                };
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    const detConn = state.connections.find(c => c.toNode === solverNode.id && (c.toPort === 'detonator' || c.toPort === 'trigger'));
                    const detNode = detConn ? state.nodes.find(n => n.id === detConn.fromNode && (n.type === 'DetonatorLocation' || n.type === 'TriggerLocation')) : null;
                    if (detNode) {
                        detonatorInfo = {
                            r: Number(detNode.parameters?.detonator_r ?? detNode.parameters?.trigger_r ?? 0.0),
                            z: Number(detNode.parameters?.detonator_z ?? detNode.parameters?.trigger_z ?? 0.0),
                            radius: Number(detNode.parameters?.detonator_radius ?? detNode.parameters?.trigger_radius ?? 0.001),
                            max_r: max_r,
                            max_z: max_z
                        };
                    }
                }
            }

            const COLORMAPS = [
                { value: 'rainbow', label: 'Rainbow' },
                { value: 'turbo', label: 'Turbo' },
                { value: 'plasma', label: 'Plasma' },
                { value: 'viridis', label: 'Viridis' },
                { value: 'inferno', label: 'Inferno' },
                { value: 'magma', label: 'Magma' },
                { value: 'jet', label: 'Jet' },
                { value: 'coolwarm', label: 'CoolWarm' },
                { value: 'cividis', label: 'Cividis' },
                { value: 'grayscale', label: 'Grayscale' }
            ];
            const currentColorMap = node.parameters?.colormap ?? 'rainbow';
            const currentLogScale = node.parameters?.log_scale === true;
            const autoScale = node.parameters?.auto_scale !== false;
            const minY = node.parameters?.min_y !== undefined ? Number(node.parameters.min_y) : 0;
            const maxY = node.parameters?.max_y !== undefined ? Number(node.parameters.max_y) : 1;

            const worker = this.nodeWorkers.get(node.id);
            if (worker) {
                worker.postMessage({
                    type: 'setConfig',
                    channel: currentChannel,
                    stride: currentStride,
                    refreshRate: currentRate,
                    autoScale: autoScale,
                    fillMode: 'aspect',
                    logScale: currentLogScale,
                    colormap: currentColorMap,
                    min: minY,
                    max: maxY,
                    isAxisymmetric: isAxisymmetric,
                    chargeInfo: (node.parameters?.show_charge !== false) ? chargeInfo : null,
                    detonatorInfo: (node.parameters?.show_detonator !== false) ? detonatorInfo : null,
                    showGridlines: node.parameters?.show_gridlines === true,
                    interpolate: node.parameters?.interpolate !== false,
                    max_r: max_r,
                    max_z: max_z,
                    meshType: solverNode?.parameters?.mesh_type || 'regular',
                    amrMaxLevels: Math.max(1, Number(solverNode?.parameters?.amr_max_levels ?? 3)),
                    baseNr: meshNode ? (solverNode?.parameters?.mesh_type === 'amr' ? Math.ceil((Math.round(max_r / (Number(meshNode.parameters?.cell_size) || 0.05)) || 128) / 16) * 16 : (Math.round(max_r / (Number(meshNode.parameters?.cell_size) || 0.05)) || 128)) : 128,
                    baseNz: meshNode ? (solverNode?.parameters?.mesh_type === 'amr' ? Math.ceil((Math.round(max_z / (Number(meshNode.parameters?.cell_size) || 0.05)) || 128) / 16) * 16 : (Math.round(max_z / (Number(meshNode.parameters?.cell_size) || 0.05)) || 128)) : 128
                });
            }

            if (!container.querySelector('canvas')) {
                const selectorBar = document.createElement('div');
                selectorBar.className = 'telemetry-channel-bar';
                selectorBar.style.display = 'flex';
                selectorBar.style.flexWrap = 'nowrap';
                selectorBar.style.gap = '6px';
                selectorBar.style.alignItems = 'center';
                selectorBar.style.padding = '2px 8px';
                selectorBar.style.background = '#151520';
                selectorBar.style.borderBottom = '1px solid #222';
                selectorBar.style.flexShrink = '0';
                selectorBar.style.height = '24px';
                selectorBar.style.overflow = 'visible';

                // 1. Channel Select
                const chGroup = document.createElement('div');
                chGroup.style.display = 'flex';
                chGroup.style.alignItems = 'center';
                chGroup.style.gap = '3px';
                chGroup.style.flex = '1';
                chGroup.style.minWidth = '0';

                const labelSpan = document.createElement('span');
                labelSpan.className = 'telemetry-channel-label';
                labelSpan.textContent = 'Ch:';
                chGroup.appendChild(labelSpan);

                const select = this.createCustomDropdown(
                    CHANNELS.map(ch => ({ value: String(ch.id), label: ch.label })),
                    String(currentChannel),
                    (val) => {
                        const ch = parseInt(val, 10);
                        this.stateManager.updateNodeParametersInPlace(node.id, {
                            telemetry_channel: ch
                        });
                    },
                    'telemetry-channel-select'
                );
                chGroup.appendChild(select);
                selectorBar.appendChild(chGroup);

                // 2. Downsample (Stride) Select
                const strideGroup = document.createElement('div');
                strideGroup.style.display = 'flex';
                strideGroup.style.alignItems = 'center';
                strideGroup.style.gap = '3px';

                const strideLabel = document.createElement('span');
                strideLabel.className = 'telemetry-channel-label';
                strideLabel.textContent = 'Stride:';
                strideGroup.appendChild(strideLabel);

                const strideSelect = this.createCustomDropdown(
                    STRIDES,
                    String(currentStride),
                    (val) => {
                        const strideVal = parseInt(val, 10);
                        this.stateManager.updateNodeParametersInPlace(node.id, {
                            downsample_stride: strideVal
                        });
                        const net = (window as any).networkManager;
                        if (net && net.isConnected()) {
                            let targetModelId = node.id;
                            const models = this.stateManager.getAppState().models;
                            for (const [mid, m] of Object.entries(models)) {
                                if (m.nodes.some(n => n.id === node.id)) {
                                    targetModelId = mid;
                                    break;
                                }
                            }
                            net.send({
                                command: "CONTOUR_CONFIG",
                                modelId: targetModelId,
                                stride: strideVal,
                                refresh_rate: currentRate
                            });
                        }
                    },
                    'telemetry-stride-select'
                );
                strideGroup.appendChild(strideSelect);
                selectorBar.appendChild(strideGroup);

                // 3. Refresh Rate Select
                const rateGroup = document.createElement('div');
                rateGroup.style.display = 'flex';
                rateGroup.style.alignItems = 'center';
                rateGroup.style.gap = '3px';

                const rateLabel = document.createElement('span');
                rateLabel.className = 'telemetry-channel-label';
                rateLabel.textContent = 'Rate:';
                rateGroup.appendChild(rateLabel);

                const rateSelect = this.createCustomDropdown(
                    RATES,
                    String(currentRate),
                    (val) => {
                        const rateVal = parseFloat(val);
                        this.stateManager.updateNodeParametersInPlace(node.id, {
                            refresh_rate: rateVal
                        });
                        const net = (window as any).networkManager;
                        if (net && net.isConnected()) {
                            let targetModelId = node.id;
                            const models = this.stateManager.getAppState().models;
                            for (const [mid, m] of Object.entries(models)) {
                                if (m.nodes.some(n => n.id === node.id)) {
                                    targetModelId = mid;
                                    break;
                                }
                            }
                            net.send({
                                command: "CONTOUR_CONFIG",
                                modelId: targetModelId,
                                stride: currentStride,
                                refresh_rate: rateVal
                            });
                        }
                    },
                    'telemetry-rate-select'
                );
                rateGroup.appendChild(rateSelect);
                selectorBar.appendChild(rateGroup);

                // 4. Refresh Button
                const refreshBtn = document.createElement('button');
                refreshBtn.className = 'telemetry-refresh-btn';
                refreshBtn.innerHTML = '🔄';
                refreshBtn.title = 'Force Immediate Refresh';
                refreshBtn.style.padding = '2px 4px';
                refreshBtn.style.background = 'rgba(59, 130, 246, 0.2)';
                refreshBtn.style.border = '1px solid rgba(59, 130, 246, 0.5)';
                refreshBtn.style.borderRadius = '3px';
                refreshBtn.style.color = '#fff';
                refreshBtn.style.cursor = 'pointer';
                refreshBtn.style.fontSize = '10px';
                refreshBtn.style.height = '18px';
                refreshBtn.style.display = 'inline-flex';
                refreshBtn.style.alignItems = 'center';
                refreshBtn.style.justifyContent = 'center';

                refreshBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const w = this.nodeWorkers.get(node.id);
                    if (w) {
                        w.postMessage({ type: 'forceRender' });
                    }
                    const net = (window as any).networkManager;
                    if (net && net.isConnected()) {
                        let targetModelId = node.id;
                        const models = this.stateManager.getAppState().models;
                        for (const [mid, m] of Object.entries(models)) {
                            if (m.nodes.some(n => n.id === node.id)) {
                                targetModelId = mid;
                                break;
                            }
                        }
                        net.send({
                            command: "CONTOUR_REFRESH",
                            modelId: targetModelId
                        });
                    }
                });
                selectorBar.appendChild(refreshBtn);

                container.appendChild(selectorBar);

                // --- Bar 2: Visual Color & Scale controls [NEW] ---
                const scaleBar = document.createElement('div');
                scaleBar.className = 'telemetry-scale-bar';

                // Colormap Dropdown
                const mapGroup = document.createElement('div');
                mapGroup.style.display = 'flex';
                mapGroup.style.alignItems = 'center';
                mapGroup.style.gap = '3px';
                mapGroup.style.flex = '1';
                mapGroup.style.minWidth = '0';

                const mapLabel = document.createElement('span');
                mapLabel.className = 'telemetry-channel-label';
                mapLabel.textContent = 'Map:';
                mapGroup.appendChild(mapLabel);

                const mapSelect = this.createCustomDropdown(
                    COLORMAPS,
                    currentColorMap,
                    (val) => {
                        this.stateManager.updateNodeParametersInPlace(node.id, {
                            colormap: val
                        });
                    },
                    'telemetry-colormap-select'
                );
                mapGroup.appendChild(mapSelect);
                scaleBar.appendChild(mapGroup);

                // Log Checkbox
                const logGroup = document.createElement('label');
                logGroup.className = 'telemetry-log-checkbox-container';
                logGroup.textContent = 'Log:';

                const logCheckbox = document.createElement('input');
                logCheckbox.type = 'checkbox';
                logCheckbox.className = 'telemetry-log-checkbox';
                logCheckbox.checked = currentLogScale;
                logCheckbox.addEventListener('change', () => {
                    this.stateManager.updateNodeParametersInPlace(node.id, {
                        log_scale: logCheckbox.checked
                    });
                });
                logGroup.appendChild(logCheckbox);
                scaleBar.appendChild(logGroup);

                // Lock Scales Checkbox
                const lockGroup = document.createElement('label');
                lockGroup.className = 'telemetry-log-checkbox-container';
                lockGroup.textContent = 'Lock:';

                const lockCheckbox = document.createElement('input');
                lockCheckbox.type = 'checkbox';
                lockCheckbox.className = 'telemetry-lock-checkbox';
                lockCheckbox.checked = !autoScale;
                lockCheckbox.addEventListener('change', () => {
                    this.stateManager.updateNodeParametersInPlace(node.id, {
                        auto_scale: !lockCheckbox.checked
                    });
                });
                lockGroup.appendChild(lockCheckbox);
                scaleBar.appendChild(lockGroup);

                // Show Charge Checkbox [NEW]
                const showCharge = node.parameters?.show_charge !== false;
                const chargeToggleGroup = document.createElement('label');
                chargeToggleGroup.className = 'telemetry-log-checkbox-container';
                chargeToggleGroup.textContent = 'Charge:';

                const chargeCheckbox = document.createElement('input');
                chargeCheckbox.type = 'checkbox';
                chargeCheckbox.className = 'telemetry-charge-checkbox';
                chargeCheckbox.checked = showCharge;
                chargeCheckbox.addEventListener('change', () => {
                    this.stateManager.updateNodeParametersInPlace(node.id, {
                        show_charge: chargeCheckbox.checked
                    });
                });
                chargeToggleGroup.appendChild(chargeCheckbox);
                scaleBar.appendChild(chargeToggleGroup);

                // Show Detonator Checkbox [NEW]
                const showDetonator = node.parameters?.show_detonator !== false;
                const detToggleGroup = document.createElement('label');
                detToggleGroup.className = 'telemetry-log-checkbox-container';
                detToggleGroup.textContent = 'Det:';

                const detCheckbox = document.createElement('input');
                detCheckbox.type = 'checkbox';
                detCheckbox.className = 'telemetry-det-checkbox';
                detCheckbox.checked = showDetonator;
                detCheckbox.addEventListener('change', () => {
                    this.stateManager.updateNodeParametersInPlace(node.id, {
                        show_detonator: detCheckbox.checked
                    });
                });
                detToggleGroup.appendChild(detCheckbox);
                scaleBar.appendChild(detToggleGroup);

                // Show Grid Checkbox [NEW]
                const showGridlines = node.parameters?.show_gridlines === true;
                const gridToggleGroup = document.createElement('label');
                gridToggleGroup.className = 'telemetry-log-checkbox-container';
                gridToggleGroup.textContent = 'Grid:';

                const gridCheckbox = document.createElement('input');
                gridCheckbox.type = 'checkbox';
                gridCheckbox.className = 'telemetry-grid-checkbox';
                gridCheckbox.checked = showGridlines;
                gridCheckbox.addEventListener('change', () => {
                    this.stateManager.updateNodeParametersInPlace(node.id, {
                        show_gridlines: gridCheckbox.checked
                    });
                });
                gridToggleGroup.appendChild(gridCheckbox);
                scaleBar.appendChild(gridToggleGroup);

                // Smooth Checkbox [NEW]
                if (node.parameters && node.parameters.interpolate === undefined) {
                    node.parameters.interpolate = true;
                }
                const showSmooth = node.parameters?.interpolate !== false;
                const smoothToggleGroup = document.createElement('label');
                smoothToggleGroup.className = 'telemetry-log-checkbox-container';
                smoothToggleGroup.textContent = 'Smooth:';

                const smoothCheckbox = document.createElement('input');
                smoothCheckbox.type = 'checkbox';
                smoothCheckbox.className = 'telemetry-smooth-checkbox';
                smoothCheckbox.checked = showSmooth;
                smoothCheckbox.addEventListener('change', () => {
                    this.stateManager.updateNodeParametersInPlace(node.id, {
                        interpolate: smoothCheckbox.checked
                    });
                    const w = this.nodeWorkers.get(node.id);
                    if (w) {
                        w.postMessage({ type: 'setConfig', interpolate: smoothCheckbox.checked });
                    }
                });
                smoothToggleGroup.appendChild(smoothCheckbox);
                scaleBar.appendChild(smoothToggleGroup);

                // Min Text Entry
                const minLabel = document.createElement('span');
                minLabel.className = 'telemetry-channel-label';
                minLabel.textContent = 'Min:';
                scaleBar.appendChild(minLabel);

                const minInput = document.createElement('input');
                minInput.type = 'text';
                minInput.className = 'telemetry-range-input telemetry-min-input';
                minInput.value = minY.toExponential(2);
                minInput.disabled = autoScale;
                scaleBar.appendChild(minInput);

                // Max Text Entry
                const maxLabel = document.createElement('span');
                maxLabel.className = 'telemetry-channel-label';
                maxLabel.textContent = 'Max:';
                scaleBar.appendChild(maxLabel);

                const maxInput = document.createElement('input');
                maxInput.type = 'text';
                maxInput.className = 'telemetry-range-input telemetry-max-input';
                maxInput.value = maxY.toExponential(2);
                maxInput.disabled = autoScale;
                scaleBar.appendChild(maxInput);

                // Set Button
                const setBtn = document.createElement('button');
                setBtn.className = 'telemetry-set-btn';
                setBtn.textContent = 'Set';
                setBtn.title = 'Apply Manual Range & Lock Scales';

                const applyManualRange = () => {
                    const parsedMin = parseFloat(minInput.value);
                    const parsedMax = parseFloat(maxInput.value);
                    if (!isNaN(parsedMin) && !isNaN(parsedMax)) {
                        this.stateManager.updateNodeParametersInPlace(node.id, {
                            min_y: parsedMin,
                            max_y: parsedMax,
                            auto_scale: false
                        });
                    }
                };

                setBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    applyManualRange();
                });

                const handleKeydown = (e: KeyboardEvent) => {
                    if (e.key === 'Enter') {
                        e.stopPropagation();
                        applyManualRange();
                    }
                };
                minInput.addEventListener('keydown', handleKeydown);
                maxInput.addEventListener('keydown', handleKeydown);

                // Prevent propagation of mousedown/mouseup/click to avoid node dragging
                [
                    logCheckbox, logGroup, lockCheckbox, lockGroup,
                    chargeCheckbox, chargeToggleGroup, detCheckbox, detToggleGroup,
                    gridCheckbox, gridToggleGroup, smoothCheckbox, smoothToggleGroup,
                    minInput, maxInput, setBtn
                ].forEach(el => {
                    ['mousedown', 'mouseup', 'click'].forEach(evtType => {
                        el.addEventListener(evtType, (e) => e.stopPropagation());
                    });
                });

                scaleBar.appendChild(setBtn);
                container.appendChild(scaleBar);

                const graphBody = document.createElement('div');
                graphBody.className = 'node-body-graph';
                graphBody.style.flex = '1';
                container.appendChild(graphBody);

                const canvas = document.createElement('canvas');
                canvas.style.width = '100%';
                canvas.style.height = '100%';
                graphBody.appendChild(canvas);

                // Interactive Pan, Zoom, Click-to-Focus event handlers on the Canvas
                let lastX = 0;
                let lastY = 0;
                let startX = 0;
                let startY = 0;

                canvas.addEventListener('contextmenu', (e) => {
                    e.preventDefault();
                });

                canvas.addEventListener('mousedown', (e) => {
                    e.stopPropagation();
                    e.preventDefault();
                    lastX = e.clientX;
                    lastY = e.clientY;
                    startX = e.clientX;
                    startY = e.clientY;

                    const onMouseMove = (me: MouseEvent) => {
                        const dx = (me.clientX - lastX) / this.zoom;
                        const dy = (me.clientY - lastY) / this.zoom;
                        lastX = me.clientX;
                        lastY = me.clientY;
                        const worker = this.nodeWorkers.get(node.id);
                        if (worker) {
                            worker.postMessage({ type: 'pan', dx, dy });
                        }
                    };

                    const onMouseUp = () => {
                        window.removeEventListener('mousemove', onMouseMove);
                        window.removeEventListener('mouseup', onMouseUp);
                    };

                    window.addEventListener('mousemove', onMouseMove);
                    window.addEventListener('mouseup', onMouseUp);
                });

                canvas.addEventListener('wheel', (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    const rect = canvas.getBoundingClientRect();
                    const mx = e.clientX - rect.left;
                    const my = e.clientY - rect.top;
                    const worker = this.nodeWorkers.get(node.id);
                    if (worker) {
                        worker.postMessage({ type: 'zoom', deltaY: e.deltaY, mx, my });
                    }
                }, { passive: false });

                canvas.addEventListener('click', (e) => {
                    e.stopPropagation();
                    const dist = Math.hypot(e.clientX - startX, e.clientY - startY);
                    if (dist > 5) {
                        return; // Ignore click events fired at the end of a drag pan
                    }
                    const rect = canvas.getBoundingClientRect();
                    const mx = e.clientX - rect.left;
                    const my = e.clientY - rect.top;
                    const worker = this.nodeWorkers.get(node.id);
                    if (worker) {
                        worker.postMessage({ type: 'clickFocus', mx, my });
                    }
                });

                canvas.addEventListener('dblclick', (e) => {
                    e.stopPropagation();
                    const worker = this.nodeWorkers.get(node.id);
                    if (worker) {
                        worker.postMessage({ type: 'resetView' });
                    }
                });

                const newWorker = new Worker(new URL('./ContourWorker.ts', import.meta.url), { type: 'module' });
                this.nodeWorkers.set(node.id, newWorker);
                
                newWorker.onmessage = (e) => {
                    if (e.data.type === 'bounds') {
                        if (node.parameters) {
                            node.parameters.min_y = e.data.minY;
                            node.parameters.max_y = e.data.maxY;
                        }
                    }
                };

                const offscreen = (canvas as any).transferControlToOffscreen();
                newWorker.postMessage({ type: 'init', canvas: offscreen }, [offscreen] as any);
                newWorker.postMessage({
                    type: 'setConfig',
                    channel: currentChannel,
                    stride: 1,
                    refreshRate: currentRate,
                    logScale: currentLogScale,
                    colormap: currentColorMap,
                    min: minY,
                    max: maxY,
                    isAxisymmetric: isAxisymmetric,
                    chargeInfo: (node.parameters?.show_charge !== false) ? chargeInfo : null,
                    detonatorInfo: (node.parameters?.show_detonator !== false) ? detonatorInfo : null,
                    showGridlines: node.parameters?.show_gridlines === true,
                    interpolate: node.parameters?.interpolate !== false,
                    max_r: max_r,
                    max_z: max_z,
                    meshType: solverNode?.parameters?.mesh_type || 'regular',
                    amrMaxLevels: Math.max(1, Number(solverNode?.parameters?.amr_max_levels ?? 3)),
                    baseNr: meshNode ? (solverNode?.parameters?.mesh_type === 'amr' ? Math.ceil((Math.round(max_r / (Number(meshNode.parameters?.cell_size) || 0.05)) || 128) / 16) * 16 : (Math.round(max_r / (Number(meshNode.parameters?.cell_size) || 0.05)) || 128)) : 128,
                    baseNz: meshNode ? (solverNode?.parameters?.mesh_type === 'amr' ? Math.ceil((Math.round(max_z / (Number(meshNode.parameters?.cell_size) || 0.05)) || 128) / 16) * 16 : (Math.round(max_z / (Number(meshNode.parameters?.cell_size) || 0.05)) || 128)) : 128
                });

                requestAnimationFrame(() => {
                    newWorker.postMessage({
                        type: 'resize',
                        width: canvas.clientWidth || 300,
                        height: canvas.clientHeight || 200
                    });
                });

                const initialData = this.stateManager.getTelemetry(node.id);
                if (initialData && initialData instanceof ArrayBuffer) {
                    const bufferCopy = initialData.slice(0);
                    newWorker.postMessage(bufferCopy, [bufferCopy]);
                }
            } else {
                const select = container.querySelector('.telemetry-channel-select') as HTMLElement;
                if (select) {
                    const trigger = select.querySelector('.custom-select-trigger');
                    if (trigger) {
                        const currentOpt = CHANNELS.find(c => c.id === currentChannel);
                        if (currentOpt && trigger.textContent !== currentOpt.label) {
                            trigger.textContent = currentOpt.label;
                            select.querySelectorAll('.custom-select-option').forEach(opt => {
                                const optEl = opt as HTMLElement;
                                if (optEl.dataset.value === String(currentChannel)) {
                                    optEl.classList.add('selected');
                                } else {
                                    optEl.classList.remove('selected');
                                }
                            });
                        }
                    }
                }

                const strideSel = container.querySelector('.telemetry-stride-select') as HTMLElement;
                if (strideSel) {
                    const trigger = strideSel.querySelector('.custom-select-trigger');
                    if (trigger) {
                        const currentOpt = STRIDES.find(opt => opt.value === String(currentStride));
                        if (currentOpt && trigger.textContent !== currentOpt.label) {
                            trigger.textContent = currentOpt.label;
                            strideSel.querySelectorAll('.custom-select-option').forEach(opt => {
                                const optEl = opt as HTMLElement;
                                if (optEl.dataset.value === String(currentStride)) {
                                    optEl.classList.add('selected');
                                } else {
                                    optEl.classList.remove('selected');
                                }
                            });
                        }
                    }
                }

                const rateSel = container.querySelector('.telemetry-rate-select') as HTMLElement;
                if (rateSel) {
                    const trigger = rateSel.querySelector('.custom-select-trigger');
                    if (trigger) {
                        const currentOpt = RATES.find(opt => opt.value === String(currentRate));
                        if (currentOpt && trigger.textContent !== currentOpt.label) {
                            trigger.textContent = currentOpt.label;
                            rateSel.querySelectorAll('.custom-select-option').forEach(opt => {
                                const optEl = opt as HTMLElement;
                                if (optEl.dataset.value === String(currentRate)) {
                                    optEl.classList.add('selected');
                                } else {
                                    optEl.classList.remove('selected');
                                }
                            });
                        }
                    }
                }

                const colormapSel = container.querySelector('.telemetry-colormap-select') as HTMLElement;
                if (colormapSel) {
                    const trigger = colormapSel.querySelector('.custom-select-trigger');
                    if (trigger) {
                        const currentOpt = COLORMAPS.find(opt => opt.value === currentColorMap);
                        if (currentOpt && trigger.textContent !== currentOpt.label) {
                            trigger.textContent = currentOpt.label;
                            colormapSel.querySelectorAll('.custom-select-option').forEach(opt => {
                                const optEl = opt as HTMLElement;
                                if (optEl.dataset.value === currentColorMap) {
                                    optEl.classList.add('selected');
                                } else {
                                    optEl.classList.remove('selected');
                                }
                            });
                        }
                    }
                }

                const logCheckbox = container.querySelector('.telemetry-log-checkbox') as HTMLInputElement;
                if (logCheckbox) {
                    if (logCheckbox.checked !== currentLogScale) {
                        logCheckbox.checked = currentLogScale;
                    }
                }

                const lockCheckbox = container.querySelector('.telemetry-lock-checkbox') as HTMLInputElement;
                if (lockCheckbox) {
                    if (lockCheckbox.checked !== !autoScale) {
                        lockCheckbox.checked = !autoScale;
                    }
                }

                const minInput = container.querySelector('.telemetry-min-input') as HTMLInputElement;
                if (minInput) {
                    minInput.disabled = autoScale;
                    if (document.activeElement !== minInput) {
                        const expectedVal = minY.toExponential(2);
                        if (minInput.value !== expectedVal) {
                            minInput.value = expectedVal;
                        }
                    }
                }

                const maxInput = container.querySelector('.telemetry-max-input') as HTMLInputElement;
                if (maxInput) {
                    maxInput.disabled = autoScale;
                    if (document.activeElement !== maxInput) {
                        const expectedVal = maxY.toExponential(2);
                        if (maxInput.value !== expectedVal) {
                            maxInput.value = expectedVal;
                        }
                    }
                }

                const chargeCheckbox = container.querySelector('.telemetry-charge-checkbox') as HTMLInputElement;
                if (chargeCheckbox) {
                    const expected = node.parameters?.show_charge !== false;
                    if (chargeCheckbox.checked !== expected) {
                        chargeCheckbox.checked = expected;
                    }
                }

                const detCheckbox = container.querySelector('.telemetry-det-checkbox') as HTMLInputElement;
                if (detCheckbox) {
                    const expected = node.parameters?.show_detonator !== false;
                    if (detCheckbox.checked !== expected) {
                        detCheckbox.checked = expected;
                    }
                }

                const gridCheckbox = container.querySelector('.telemetry-grid-checkbox') as HTMLInputElement;
                if (gridCheckbox) {
                    const expected = node.parameters?.show_gridlines === true || node.parameters?.show_grid === true;
                    if (gridCheckbox.checked !== expected) {
                        gridCheckbox.checked = expected;
                    }
                }

                const smoothCheckbox = container.querySelector('.telemetry-smooth-checkbox') as HTMLInputElement;
                if (smoothCheckbox) {
                    const expected = Boolean(node.parameters?.interpolate);
                    if (smoothCheckbox.checked !== expected) {
                        smoothCheckbox.checked = expected;
                    }
                }
            }
        }
    }

    private renderNodeParameters(node: Node, container: HTMLElement): void {
        if (node.type === 'TelemetryGraph' || node.type === 'TelemetryContour' || node.type === 'Telemetry3DViewport') {
            const form = container.querySelector('.node-params-form');
            if (form) form.remove();
            return;
        }
        if (node.type === 'PrimitiveGeometry3D') {
            this.renderPrimitiveGeometryNodeCanvasEditor(node, container);
            return;
        }
        container.style.overflow = 'visible';
        const state = this.stateManager.getCurrentState();
        const conn = state?.connections.find(c => c.toNode === node.id);
        const sourceNode = conn ? state?.nodes.find(n => n.id === conn.fromNode) : null;
        const is3D = sourceNode 
            ? (sourceNode.type === 'CFDSolver3D' || sourceNode.type === 'MarineHarbourDomain' || sourceNode.type === 'FEMDomain3D' || sourceNode.type === 'MPMDomain3D' || sourceNode.type === 'FSICoupler3D' || sourceNode.type === 'FEMFSICoupler3D') 
            : (state?.nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain' || isDomainMesh3DNode(n.type) || n.type === 'FEMDomain3D' || n.type === 'MPMDomain3D') ?? false);
        let isCoupledModel = false;
        const allModels = this.stateManager.getAllModels();
        for (const m of allModels) {
            if (m.nodes && m.nodes.some(n => n.id === node.id)) {
                isCoupledModel = m.nodes.some(n => n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D');
                break;
            }
        }
        if (!isCoupledModel) {
            const activeModel = this.stateManager.getActiveModel();
            if (activeModel && activeModel.nodes && activeModel.nodes.some(n => n.id === node.id)) {
                isCoupledModel = activeModel.nodes.some(n => n.type === 'FSICoupler2D' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D');
            }
        }

        const ctx = resolveModelContext(state, is3D, isCoupledModel);
        const paramKeys = getParamKeysForNode(node.type, node.parameters, is3D, isCoupledModel);
        const visibleKeys = paramKeys.filter(key => {
            let value = node.parameters[key];
            if (key === 'ambient_air_material' || key === 'explosive_charge' || key === 'target_domain' || key === 'ambient_air_target' || key === 'source_model_id' || key === 'target_solver' || key === 'seawater_material' || key === 'water_material' || key === 'seabed_foundation' || key === 'connected_detonators' || key === 'water_target') {
                value = value ?? '';
            }
            if (value === undefined || value === null) return false;
            return !shouldSkipNodeParameter(key, node.type, node.parameters, is3D, ctx);
        });
        const visibleKeysFingerprint = JSON.stringify(visibleKeys);

        let form = container.querySelector('.node-params-form') as HTMLFormElement;
        if (form) {
            let needsRebuild = false;
            if (form.dataset.renderedVisibleKeys !== visibleKeysFingerprint) needsRebuild = true;
            if (form.dataset.renderedNodeType && form.dataset.renderedNodeType !== node.type) needsRebuild = true;
            if (node.type === 'DomainMesh') {
                const dim = node.parameters['dimension'] || '1D';
                if (form.dataset.renderedDimension !== dim.toString()) needsRebuild = true;
            } else if (isDomainMesh2DNode(node.type)) {
                const cs = node.parameters['coordinate_system'] || 'Axisymmetric';
                if (form.dataset.renderedCoordinateSystem !== cs.toString()) needsRebuild = true;
            } else if (node.type === 'Material') {
                const comp = node.parameters['composition'] || 'TNT';
                const matType = node.parameters['material_type'] || 'Air';
                const matModel = node.parameters['material_model'] || 'Hypoelastic';
                const preset = node.parameters['preset'] || 'Structural Steel (A36)';
                const eStrain = !!node.parameters['enable_strain_erosion'];
                const eStress = !!node.parameters['enable_stress_erosion'];
                const eTime = !!node.parameters['enable_timestep_erosion'];
                const eHet = !!node.parameters['enable_heterogeneity'];
                const eAniso = !!node.parameters['enable_anisotropy'];
                const anisoAxis = node.parameters['anisotropy_axis'] || 'X';
                const kcAuto = node.parameters['kc_auto_generate'] !== false;
                const dCrack = !!node.parameters['directional_crack_band'];
                const prov = node.parameters['provenance'] || 'default';
                const isEnergetic = isExplosiveMaterialNode(node);
                const hasDetonator = state ? state.nodes.some(n => 
                    n.type === 'DetonatorLocation3D' || 
                    n.type === 'TriggerLocation3D' || 
                    n.type === 'DetonatorLocation' || 
                    n.type === 'TriggerLocation'
                ) : true;
                if (form.dataset.renderedComposition !== comp.toString() ||
                    form.dataset.renderedMaterialType !== matType.toString() ||
                    form.dataset.renderedMaterialModel !== matModel.toString() ||
                    form.dataset.renderedPreset !== preset.toString() ||
                    form.dataset.renderedProvenance !== prov.toString() ||
                    form.dataset.renderedDetonatorWarning !== hasDetonator.toString() ||
                    form.dataset.renderedEnableStrainErosion !== eStrain.toString() ||
                    form.dataset.renderedEnableStressErosion !== eStress.toString() ||
                    form.dataset.renderedEnableTimestepErosion !== eTime.toString() ||
                    form.dataset.renderedEnableHeterogeneity !== eHet.toString() ||
                    form.dataset.renderedEnableAnisotropy !== eAniso.toString() ||
                    form.dataset.renderedAnisotropyAxis !== anisoAxis.toString() ||
                    form.dataset.renderedKcAutoGenerate !== kcAuto.toString() ||
                    form.dataset.renderedDirectionalCrackBand !== dCrack.toString()) {
                    needsRebuild = true;
                }
            } else if (node.type === 'Charge1D' || node.type === 'Charge2D' || node.type === 'Charge3D') {
                const shape = node.parameters['charge_shape'] || 'Sphere';
                if (form.dataset.renderedChargeShape !== shape.toString()) needsRebuild = true;
            } else if (node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D') {
                const velScheme = node.parameters['velocity_scheme'] || 'APIC';
                if (form.dataset.renderedVelocityScheme !== velScheme.toString()) needsRebuild = true;
            } else if (node.type === 'MPMObject3D' || node.type === 'MPMObject2D') {
                const shapeType = node.parameters['shape_type'] || (node.type === 'MPMObject3D' ? 'Box' : 'Rectangle');
                if (form.dataset.renderedShapeType !== shapeType.toString()) needsRebuild = true;
            } else if (node.type === 'FEMObject3D') {
                const meshSrc = node.parameters['mesh_source'] || 'Box Generator';
                const shapeType = node.parameters['shape_type'] || 'Box';
                const elemTopo = node.parameters['element_topology'] || 'Hex8';
                if (form.dataset.renderedMeshSource !== meshSrc.toString() || form.dataset.renderedShapeType !== shapeType.toString() || form.dataset.renderedElementTopology !== elemTopo.toString()) needsRebuild = true;
            } else if (node.type === 'FEMDomain3D') {
                const scheme = node.parameters['integration_scheme'] || 'OnePointFB';
                const eHet = !!node.parameters['enable_heterogeneity'];
                const eAniso = !!node.parameters['enable_anisotropy'];
                const anisoAxis = node.parameters['anisotropy_axis'] || 'X';
                const convMpm = !!node.parameters['convert_failed_elements_to_mpm'];
                const eCrack = !!node.parameters['enable_directional_crack_band'];
                const eCoh = !!node.parameters['enable_cohesive_splitting'];
                if (form.dataset.renderedIntegrationScheme !== scheme.toString() ||
                    form.dataset.renderedEnableHeterogeneity !== eHet.toString() ||
                    form.dataset.renderedEnableAnisotropy !== eAniso.toString() ||
                    form.dataset.renderedAnisotropyAxis !== anisoAxis.toString() ||
                    form.dataset.renderedConvertMpm !== convMpm.toString() ||
                    form.dataset.renderedEnableCrackBand !== eCrack.toString() ||
                    form.dataset.renderedEnableCohesive !== eCoh.toString()) {
                    needsRebuild = true;
                }
            } else if (node.type === 'FEMFSICoupler3D' || node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D') {
                const eVenting = !!node.parameters['erosion_venting'];
                if (form.dataset.renderedErosionVenting !== eVenting.toString()) needsRebuild = true;
            } else if (node.type === 'VTKOutput') {
                const triggerType = node.parameters['trigger_type'] || 'Step Interval';
                const roiEnabled = !!node.parameters['roi_enabled'];
                if (form.dataset.renderedTriggerType !== triggerType.toString() ||
                    form.dataset.renderedRoiEnabled !== roiEnabled.toString() ||
                    form.dataset.renderedIs3D !== is3D.toString()) {
                    needsRebuild = true;
                }
            } else if (node.type === 'CFDSolver3D' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver' || node.type === 'MarineHarbourDomain') {
                const initMode = node.parameters['init_mode'] || 'Multi-Material JWL';
                if (form.dataset.renderedInitMode !== initMode.toString()) needsRebuild = true;
            }
            if (!needsRebuild) {
                for (const [key, value] of Object.entries(node.parameters)) {
                    const el = form.querySelector(`[data-key="${key}"]`) as HTMLElement;
                    if (el) {
                        if (el.classList.contains('custom-select-container')) {
                            const trigger = el.querySelector('.custom-select-trigger');
                            let strVal = String(value ?? '');
                            const optionEls = Array.from(el.querySelectorAll('.custom-select-option')) as HTMLElement[];
                            const hasEnabledDisabled = optionEls.some(o => o.dataset.value === 'Enabled' || o.dataset.value === 'Disabled');
                            const hasTrueFalse = optionEls.some(o => o.dataset.value === 'true' || o.dataset.value === 'false');
                            if (hasEnabledDisabled) {
                                if (value === true || strVal === 'true' || strVal === 'Enabled') strVal = 'Enabled';
                                else if (value === false || strVal === 'false' || strVal === 'Disabled') strVal = 'Disabled';
                            } else if (hasTrueFalse) {
                                if (value === true || strVal === 'true' || strVal === 'Enabled') strVal = 'true';
                                else if (value === false || strVal === 'false' || strVal === 'Disabled') strVal = 'false';
                            }
                            let matchedOpt: HTMLElement | undefined;
                            optionEls.forEach(optEl => {
                                const optVal = optEl.dataset.value ?? '';
                                if (optVal === strVal || (strVal !== '' && optVal.toLowerCase() === strVal.toLowerCase())) {
                                    optEl.classList.add('selected');
                                    matchedOpt = optEl;
                                } else {
                                    optEl.classList.remove('selected');
                                }
                            });
                            if (trigger) {
                                trigger.textContent = matchedOpt ? (matchedOpt.textContent || strVal) : strVal;
                            }
                        } else {
                            const input = el as HTMLInputElement;
                            if (input.type === 'checkbox') {
                                input.checked = Boolean(value);
                            } else if (document.activeElement !== input && value !== undefined && value !== null) {
                                input.value = typeof value === 'number' ? parseFloat(value.toPrecision(7)).toString() : String(value);
                            }
                        }
                    }
                }

                const stsEl = form.querySelector('[data-key="space_time_scheme"]') as HTMLElement;
                if (stsEl) {
                    let currentVal = node.parameters['space_time_scheme'];
                    if (!currentVal) {
                        if (node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D') {
                            currentVal = 'Leapfrog';
                        } else {
                            const so = Number(node.parameters['spatial_order'] ?? 2);
                            const to = Number(node.parameters['temporal_order'] ?? 2);
                            if (so === 3 || to === 6 || to === 3) currentVal = 'ADER-3 (3rd-Order Space/Time)';
                            else if (to === 5) currentVal = 'ADER-2 (2nd-Order Space/Time)';
                            else currentVal = 'MUSCL-Hancock (2nd-Order Space/Time)';
                        }
                    }
                    
                    const trigger = stsEl.querySelector('.custom-select-trigger');
                    if (trigger) {
                        trigger.textContent = currentVal;
                    }
                    stsEl.querySelectorAll('.custom-select-option').forEach(opt => {
                        const optEl = opt as HTMLElement;
                        if (optEl.dataset.value === currentVal) {
                            optEl.classList.add('selected');
                        } else {
                            optEl.classList.remove('selected');
                        }
                    });
                }

                const gridInfo = form.querySelector('.grid-info-display') as HTMLDivElement;
                if (gridInfo) {
                    const state = this.stateManager.getCurrentState();
                    gridInfo.innerHTML = getMeshDisplayHTML(node, state ?? undefined);
                }
                const mpmInfo = form.querySelector('.mpm-info-display') as HTMLDivElement;
                if (mpmInfo) {
                    const state = this.stateManager.getCurrentState();
                    mpmInfo.innerHTML = getMPMDisplayHTML(node, state ?? undefined);
                }
                const femInfo = form.querySelector('.fem-info-display') as HTMLDivElement;
                if (femInfo) {
                    const state = this.stateManager.getCurrentState();
                    femInfo.innerHTML = getFEMDisplayHTML(node, state ?? undefined);
                }
                const geomInfo = form.querySelector('.geom-info-display') as HTMLDivElement;
                if (geomInfo) {
                    const state = this.stateManager.getCurrentState();
                    geomInfo.innerHTML = getGeometryDisplayHTML(node, state ?? undefined);
                }
                const couplerInfo = form.querySelector('.coupler-info-display') as HTMLDivElement;
                if (couplerInfo) {
                    const state = this.stateManager.getCurrentState();
                    couplerInfo.innerHTML = getCouplerDisplayHTML(node, state ?? undefined);
                }
                const telemetryInfo = form.querySelector('.telemetry-info-display') as HTMLDivElement;
                if (telemetryInfo) {
                    const state = this.stateManager.getCurrentState();
                    telemetryInfo.innerHTML = getTelemetryDisplayHTML(node, state ?? undefined);
                }
                return;
            }
        }

        container.innerHTML = '';
        form = document.createElement('form');
        form.className = 'node-params-form';
        form.style.padding = '4px 8px';
        form.onsubmit = (e) => e.preventDefault();
        form.dataset.renderedVisibleKeys = visibleKeysFingerprint;
        form.dataset.renderedNodeType = node.type;

        if (isDomainMesh3DNode(node.type) || isDomainMesh2DNode(node.type)) {
            const isSparse = node.type === 'SparseDomainMesh3D' || node.type === 'SparseDomainMesh2D';
            if (isSparse || this.stateManager.isMeshSparseSupported(node.id)) {
                const btnWrap = document.createElement('div');
                btnWrap.style.margin = '4px 0 8px 0';
                btnWrap.style.width = '100%';

                const toggleBtn = document.createElement('button');
                toggleBtn.type = 'button';
                toggleBtn.style.width = '100%';
                toggleBtn.style.padding = '6px 10px';
                toggleBtn.style.background = isSparse
                    ? 'linear-gradient(135deg, #6b21a8, #9333ea)'
                    : 'linear-gradient(135deg, #0f172a, #1e293b)';
                toggleBtn.style.border = isSparse ? '1px solid #c084fc' : '1px solid #38bdf8';
                toggleBtn.style.borderRadius = '5px';
                toggleBtn.style.color = '#ffffff';
                toggleBtn.style.fontWeight = '700';
                toggleBtn.style.fontSize = '10.5px';
                toggleBtn.style.letterSpacing = '0.3px';
                toggleBtn.style.cursor = 'pointer';
                toggleBtn.style.display = 'flex';
                toggleBtn.style.alignItems = 'center';
                toggleBtn.style.justifyContent = 'center';
                toggleBtn.style.gap = '6px';
                toggleBtn.innerHTML = isSparse
                    ? '<span>🟣 Sparse Tile Grid Active · Click to Switch to Dense</span>'
                    : '<span>📐 Dense Grid Active · Click to Switch to Sparse (8×8×8)</span>';
                toggleBtn.title = 'Switch in-place between Dense Background Grid and Sparse 8×8×8 Tile Grid while preserving all bounds, resolution, and connections';
                toggleBtn.onclick = (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    this.stateManager.toggleMeshSparsity(node.id);
                    this.render();
                };
                btnWrap.appendChild(toggleBtn);
                form.appendChild(btnWrap);
            }
        }

        const isFEMNode = node.type === 'FEMObject3D' || node.type === 'FEMDomain3D' || node.type === 'LSDynaImporter3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D' || node.type === 'FEMFSICoupler3D' || !!node.parameters?.['fem_setup'];
        if (isFEMNode) {
            const btnWrap = document.createElement('div');
            btnWrap.className = 'node-fem-btn-wrapper';
            btnWrap.style.margin = '4px 0 8px 0';
            btnWrap.style.width = '100%';

            const setupBtn = document.createElement('button');
            setupBtn.type = 'button';
            setupBtn.className = 'node-fem-setup-btn';
            setupBtn.style.width = '100%';
            setupBtn.style.padding = '8px 10px';
            setupBtn.style.background = 'linear-gradient(135deg, #1e40af, #2563eb)';
            setupBtn.style.border = '1px solid #60a5fa';
            setupBtn.style.borderRadius = '5px';
            setupBtn.style.color = '#ffffff';
            setupBtn.style.fontWeight = '700';
            setupBtn.style.fontSize = '10.5px';
            setupBtn.style.letterSpacing = '0.5px';
            setupBtn.style.cursor = 'pointer';
            setupBtn.style.display = 'flex';
            setupBtn.style.alignItems = 'center';
            setupBtn.style.justifyContent = 'center';
            setupBtn.style.gap = '6px';
            setupBtn.style.boxShadow = '0 2px 8px rgba(37,99,235,0.45)';
            setupBtn.innerHTML = '<span style="font-size:12px;">⚡</span> <span>Open FEM Model Setup...</span>';
            setupBtn.title = 'Open interactive 3D assembly window to edit components, sets, formulations, materials, boundary conditions, and contacts';
            setupBtn.onclick = (e) => {
                e.preventDefault();
                e.stopPropagation();
                const targetModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                if (targetModel) {
                    new FEMSetupModal(this.stateManager, node, targetModel, () => {
                        this.renderNodeParameters(node, container);
                        const state = this.stateManager.getCurrentState();
                        if (state) this.stateManager.pushState(state);
                    });
                }
            };
            btnWrap.appendChild(setupBtn);
            form.appendChild(btnWrap);
        }

        if (node.type === 'DomainMesh') {
            const dim = node.parameters['dimension'] || '1D';
            form.dataset.renderedDimension = dim.toString();
        } else if (isDomainMesh2DNode(node.type)) {
            const cs = node.parameters['coordinate_system'] || 'Axisymmetric';
            form.dataset.renderedCoordinateSystem = cs.toString();
        } else if (node.type === 'Material') {
            const comp = node.parameters['composition'] || 'TNT';
            const matType = node.parameters['material_type'] || 'Air';
            const matModel = node.parameters['material_model'] || 'Hypoelastic';
            const preset = node.parameters['preset'] || 'Structural Steel (A36)';
            const eStrain = !!node.parameters['enable_strain_erosion'];
            const eStress = !!node.parameters['enable_stress_erosion'];
            const eTime = !!node.parameters['enable_timestep_erosion'];
            const eHet = !!node.parameters['enable_heterogeneity'];
            const eAniso = !!node.parameters['enable_anisotropy'];
            const anisoAxis = node.parameters['anisotropy_axis'] || 'X';
            const kcAuto = node.parameters['kc_auto_generate'] !== false;
            const dCrack = !!node.parameters['directional_crack_band'];
            const prov = node.parameters['provenance'] || 'default';
            const isEnergetic = isExplosiveMaterialNode(node);
            const hasDetonator = state ? state.nodes.some(n => 
                n.type === 'DetonatorLocation3D' || 
                n.type === 'TriggerLocation3D' || 
                n.type === 'DetonatorLocation' || 
                n.type === 'TriggerLocation'
            ) : true;
            form.dataset.renderedComposition = comp.toString();
            form.dataset.renderedMaterialType = matType.toString();
            form.dataset.renderedMaterialModel = matModel.toString();
            form.dataset.renderedPreset = preset.toString();
            form.dataset.renderedProvenance = prov.toString();
            form.dataset.renderedDetonatorWarning = hasDetonator.toString();
            form.dataset.renderedEnableStrainErosion = eStrain.toString();
            form.dataset.renderedEnableStressErosion = eStress.toString();
            form.dataset.renderedEnableTimestepErosion = eTime.toString();
            form.dataset.renderedEnableHeterogeneity = eHet.toString();
            form.dataset.renderedEnableAnisotropy = eAniso.toString();
            form.dataset.renderedAnisotropyAxis = anisoAxis.toString();
            form.dataset.renderedKcAutoGenerate = kcAuto.toString();
            form.dataset.renderedDirectionalCrackBand = dCrack.toString();
        } else if (node.type === 'Charge1D' || node.type === 'Charge2D' || node.type === 'Charge3D') {
            const shape = node.parameters['charge_shape'] || 'Sphere';
            form.dataset.renderedChargeShape = shape.toString();
        } else if (node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D') {
            const velScheme = node.parameters['velocity_scheme'] || 'APIC';
            form.dataset.renderedVelocityScheme = velScheme.toString();
        } else if (node.type === 'MPMObject3D' || node.type === 'MPMObject2D') {
            const shapeType = node.parameters['shape_type'] || (node.type === 'MPMObject3D' ? 'Box' : 'Rectangle');
            form.dataset.renderedShapeType = shapeType.toString();
        } else if (node.type === 'FEMObject3D') {
            const meshSrc = node.parameters['mesh_source'] || 'Box Generator';
            const shapeType = node.parameters['shape_type'] || 'Box';
            const elemTopo = node.parameters['element_topology'] || 'Hex8';
            form.dataset.renderedMeshSource = meshSrc.toString();
            form.dataset.renderedShapeType = shapeType.toString();
            form.dataset.renderedElementTopology = elemTopo.toString();
        } else if (node.type === 'FEMDomain3D') {
            const scheme = node.parameters['integration_scheme'] || 'OnePointFB';
            const eHet = !!node.parameters['enable_heterogeneity'];
            const eAniso = !!node.parameters['enable_anisotropy'];
            const anisoAxis = node.parameters['anisotropy_axis'] || 'X';
            const convMpm = !!node.parameters['convert_failed_elements_to_mpm'];
            const eCrack = !!node.parameters['enable_directional_crack_band'];
            const eCoh = !!node.parameters['enable_cohesive_splitting'];
            form.dataset.renderedIntegrationScheme = scheme.toString();
            form.dataset.renderedEnableHeterogeneity = eHet.toString();
            form.dataset.renderedEnableAnisotropy = eAniso.toString();
            form.dataset.renderedAnisotropyAxis = anisoAxis.toString();
            form.dataset.renderedConvertMpm = convMpm.toString();
            form.dataset.renderedEnableCrackBand = eCrack.toString();
            form.dataset.renderedEnableCohesive = eCoh.toString();
        } else if (node.type === 'FEMFSICoupler3D' || node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D') {
            const eVenting = !!node.parameters['erosion_venting'];
            form.dataset.renderedErosionVenting = eVenting.toString();
        } else if (node.type === 'VTKOutput') {
            const triggerType = node.parameters['trigger_type'] || 'Step Interval';
            const roiEnabled = !!node.parameters['roi_enabled'];
            form.dataset.renderedTriggerType = triggerType.toString();
            form.dataset.renderedRoiEnabled = roiEnabled.toString();
            form.dataset.renderedIs3D = is3D.toString();
        } else if (node.type === 'CFDSolver3D' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver' || node.type === 'MarineHarbourDomain') {
            const initMode = node.parameters['init_mode'] || 'Multi-Material JWL';
            form.dataset.renderedInitMode = initMode.toString();
        }

        if (node.type === 'Material') {
            syncMPMMaterialParameters(node, node.parameters);
        }


        
        const nType: string = node.type;
        let gridInfoDiv: HTMLDivElement | null = null;
        if (nType === 'DomainMesh' || isDomainMesh2DNode(nType) || isDomainMesh3DNode(nType) || nType === 'CFDSolver' || nType === 'CFDSolver2D' || nType === 'CFDSolver3D' || nType === 'MarineHarbourDomain') {
            const state = this.stateManager.getCurrentState();
            const info = document.createElement('div');
            info.className = 'grid-info-display';
            info.style.fontSize = 'var(--font-xs)';
            info.style.color = '#569cd6';
            info.style.marginTop = '6px';
            info.style.lineHeight = '1.3';
            info.innerHTML = getMeshDisplayHTML(node, state ?? undefined);
            gridInfoDiv = info;
        }

        let mpmInfoDiv: HTMLDivElement | null = null;
        if (nType === 'MPMObject3D' || nType === 'MPMObject2D' || nType === 'MPMDomain3D' || nType === 'MPMDomain2D') {
            const info = document.createElement('div');
            info.className = 'mpm-info-display';
            info.innerHTML = getMPMDisplayHTML(node, state ?? undefined);
            mpmInfoDiv = info;
        }

        let femInfoDiv: HTMLDivElement | null = null;
        if (nType === 'FEMObject3D' || nType === 'FEMDomain3D' || nType === 'LSDynaImporter3D') {
            const info = document.createElement('div');
            info.className = 'fem-info-display';
            info.innerHTML = getFEMDisplayHTML(node, state ?? undefined);
            femInfoDiv = info;
        }

        let geomInfoDiv: HTMLDivElement | null = null;
        if (nType === 'STLGeometry' || nType === 'PrimitiveGeometry3D' || nType === 'Obstacle3D') {
            const info = document.createElement('div');
            info.className = 'geom-info-display';
            info.innerHTML = getGeometryDisplayHTML(node, state ?? undefined);
            geomInfoDiv = info;
        }

        let couplerInfoDiv: HTMLDivElement | null = null;
        if (nType === 'FSICoupler2D' || nType === 'FSICoupler3D' || nType === 'FEMFSICoupler3D') {
            const info = document.createElement('div');
            info.className = 'coupler-info-display';
            info.innerHTML = getCouplerDisplayHTML(node, state ?? undefined);
            couplerInfoDiv = info;
        }

        let telemetryInfoDiv: HTMLDivElement | null = null;
        if (nType === 'VirtualGauges' || nType === 'VTKOutput' || nType === 'Telemetry3DViewport') {
            const info = document.createElement('div');
            info.className = 'telemetry-info-display';
            info.innerHTML = getTelemetryDisplayHTML(node, state ?? undefined);
            telemetryInfoDiv = info;
        }

        let matInfoDiv: HTMLDivElement | null = null;
        if (nType === 'Material') {
            const info = document.createElement('div');
            info.className = 'material-info-display';
            info.innerHTML = getMaterialDisplayHTML(node, state ?? undefined);
            matInfoDiv = info;
            form.appendChild(matInfoDiv);
        }

        let currentGridDiv: HTMLDivElement | null = null;

        for (const key of paramKeys) {
            let value = node.parameters[key];
            if (value === undefined || value === null) {
                if (node.type === 'Material') {
                    if (key === 'afterburn_enabled') {
                        const preset = node.parameters['preset'];
                        const presetVal = preset && MPM_MATERIAL_PRESETS[preset]?.afterburn_enabled;
                        value = node.parameters['afterburn_enabled'] = (presetVal !== undefined ? presetVal : false);
                    } else if (key.startsWith('afterburn_')) {
                        const preset = node.parameters['preset'];
                        const presetVal = preset && (MPM_MATERIAL_PRESETS[preset] as any)?.[key];
                        if (presetVal !== undefined) {
                            value = node.parameters[key] = presetVal;
                        } else {
                            const def = (NODE_DEFAULT_PARAMETERS['Material'] as any)?.[key];
                            if (def !== undefined) value = node.parameters[key] = def;
                        }
                    } else {
                        const def = (NODE_DEFAULT_PARAMETERS['Material'] as any)?.[key];
                        if (def !== undefined) value = node.parameters[key] = def;
                    }
                } else {
                    const defVal = (NODE_DEFAULT_PARAMETERS[node.type] as any)?.[key];
                    if (defVal !== undefined) {
                        value = node.parameters[key] = defVal;
                    }
                }
            }
            if (key === 'space_time_scheme') {
                if (node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D') {
                    value = node.parameters['space_time_scheme'] ?? 'Leapfrog';
                } else {
                    value = node.parameters['space_time_scheme'];
                    if (!value) {
                        const so = Number(node.parameters['spatial_order'] ?? 2);
                        const to = Number(node.parameters['temporal_order'] ?? 2);
                        if (so === 3 || to === 6 || to === 3) value = 'ADER-3 (3rd-Order Space/Time)';
                        else if (to === 5) value = 'ADER-2 (2nd-Order Space/Time)';
                        else value = 'MUSCL-Hancock (2nd-Order Space/Time)';
                    }
                }
            }
            if (key === 'ambient_air_material' || key === 'explosive_charge' || key === 'target_domain' || key === 'ambient_air_target' || key === 'source_model_id' || key === 'target_solver' || key === 'seawater_material' || key === 'water_material' || key === 'seabed_foundation' || key === 'connected_detonators' || key === 'water_target') {
                value = value ?? '';
            }
            if (value === undefined || value === null) continue;
            if (shouldSkipNodeParameter(key, node.type, node.parameters, is3D, ctx)) continue;

            const sectionInfo = getNodeSectionInfo(key, node.type, node.parameters, is3D);
            if (sectionInfo) {
                const sectionKey = `${node.id}:${sectionInfo.title}`;
                if (!this.initializedNodeSections.has(sectionKey)) {
                    this.initializedNodeSections.add(sectionKey);
                    if (sectionInfo.defaultCollapsed) {
                        this.collapsedMaterialSections.add(sectionKey);
                    }
                }
                const isCollapsed = this.collapsedMaterialSections.has(sectionKey);

                const secHeader = document.createElement('div');
                secHeader.style.display = 'flex';
                secHeader.style.alignItems = 'center';
                secHeader.style.justifyContent = 'space-between';
                secHeader.style.fontWeight = 'bold';
                secHeader.style.fontSize = '9px';
                secHeader.style.color = sectionInfo.color;
                secHeader.style.letterSpacing = '0.5px';
                secHeader.style.marginTop = '6px';
                secHeader.style.marginBottom = '2px';
                secHeader.style.padding = '2px 4px';
                secHeader.style.background = `${sectionInfo.color}15`;
                secHeader.style.borderRadius = '3px';
                secHeader.style.border = `1px solid ${sectionInfo.color}35`;
                secHeader.style.cursor = 'pointer';
                secHeader.style.userSelect = 'none';

                const titleSpan = document.createElement('span');
                titleSpan.textContent = sectionInfo.title;

                const arrowSpan = document.createElement('span');
                arrowSpan.textContent = isCollapsed ? '▶' : '▼';
                arrowSpan.style.fontSize = '8px';
                arrowSpan.style.opacity = '0.8';

                secHeader.appendChild(titleSpan);
                secHeader.appendChild(arrowSpan);
                form.appendChild(secHeader);

                const gridDiv = document.createElement('div');
                gridDiv.style.display = isCollapsed ? 'none' : 'grid';
                gridDiv.style.gridTemplateColumns = '1fr 1fr';
                gridDiv.style.gap = '3px 5px';
                gridDiv.style.marginBottom = '4px';
                form.appendChild(gridDiv);

                secHeader.onclick = (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    if (this.collapsedMaterialSections.has(sectionKey)) {
                        this.collapsedMaterialSections.delete(sectionKey);
                        gridDiv.style.display = 'grid';
                        arrowSpan.textContent = '▼';
                    } else {
                        this.collapsedMaterialSections.add(sectionKey);
                        gridDiv.style.display = 'none';
                        arrowSpan.textContent = '▶';
                    }
                };
                currentGridDiv = gridDiv;
            }

            const row = document.createElement('div');
            row.style.marginBottom = currentGridDiv ? '0px' : '4px';
            row.style.display = 'flex';
            row.style.flexDirection = 'column';

            const paramInfo = getParameterInfo(key, node.type);
            const label = document.createElement('label');
            label.style.fontSize = 'var(--font-xs)';
            label.style.color = '#888';
            label.style.cursor = 'help';
            label.style.marginBottom = '1px';
            label.title = `${paramInfo.label} (${paramInfo.unit}): ${paramInfo.shortDesc} — ${paramInfo.detailedDesc}`;

            let labelText = paramInfo.label.toUpperCase();
            if (node.type === 'VTKOutput') {
                const vtkLabels: Record<string, string> = {
                    'trigger_type': 'TRIGGER TYPE',
                    'vtk_format': 'FORMAT',
                    'compression_level': 'ZLIB LEVEL',
                    'float_precision': 'FLOAT PRECISION',
                    'mpm_topology': 'MPM TOPOLOGY',
                    'step_interval': 'STEP INTV',
                    'time_interval': 'TIME INTV (S)',
                    'custom_filename': 'FILENAME',
                    'vtk_dir': 'OUTPUT DIR',
                    'export_cfd_2d': '2D CFD GRID',
                    'export_slices': '2D SLICES',
                    'export_volumes': '3D VOLUMES',
                    'export_obstacles': 'VOXEL BOUNDARY',
                    'export_stl_faces': 'CAD STL FACES',
                    'stl_outside_domain': 'OUTSIDE DOMAIN',
                    'tessellate_stl_faces': 'TESSELLATE',
                    'tessellation_max_edge': 'MAX EDGE (M)',
                    'export_fem': 'FEM MESH',
                    'export_mpm': 'MPM PARTICLES',
                    'export_mpm_density_grid': 'MPM DENSITY GRID',
                    'export_pvd': 'PVD INDEX',
                    'qty_pressure': 'PRESSURE',
                    'qty_density': 'DENSITY',
                    'qty_velocity': 'VELOCITY',
                    'qty_energy': 'ENERGY',
                    'qty_reacted': 'REACTED FRAC',
                    'qty_unreacted': 'UNREACTED',
                    'qty_air': 'AIR FRAC',
                    'qty_overpressure': 'PEAK OVERP',
                    'qty_impulse': 'PEAK IMPULSE',
                    'qty_fem_stress': 'STRESS TENSOR',
                    'qty_fem_strain': 'PLASTIC STRAIN',
                    'qty_fem_pressure': 'PRESSURE',
                    'qty_fem_temp': 'TEMPERATURE',
                    'qty_fem_damage': 'DAMAGE',
                    'qty_fem_vel': 'VELOCITY',
                    'qty_fem_disp': 'DISPLACEMENT',
                    'qty_mpm_stress': 'VON MISES STRESS',
                    'qty_mpm_strain': 'PLASTIC STRAIN',
                    'qty_mpm_damage': 'DAMAGE',
                    'qty_mpm_pressure': 'PRESSURE',
                    'qty_mpm_material_id': 'MATERIAL ID',
                    'qty_mpm_object_id': 'OBJECT ID',
                    'qty_mpm_particle_density': 'PARTICLE DENSITY',
                    'qty_mpm_temp': 'TEMPERATURE',
                    'qty_mpm_vel': 'VELOCITY',
                    'roi_enabled': 'CROP ROI',
                    'roi_xmin': 'X MIN (M)',
                    'roi_xmax': 'X MAX (M)',
                    'roi_ymin': 'Y MIN (M)',
                    'roi_ymax': 'Y MAX (M)',
                    'roi_zmin': 'Z MIN (M)',
                    'roi_zmax': 'Z MAX (M)',
                    'volume_stride': 'VOL STRIDE',
                    'slice_stride': 'SLICE STRIDE'
                };
                if (vtkLabels[key]) labelText = vtkLabels[key];
            }

            const unitBadge = (paramInfo.unit && paramInfo.unit !== 'dim') 
                ? `<span style="font-size:8px; color:#00e5ff; font-family:monospace; background:rgba(0,229,255,0.12); padding:0px 3px; border-radius:2px; margin-left:2px; flex-shrink:0;">${paramInfo.unit}</span>` 
                : '';

            const solverBadge = (node.type === 'Material')
                ? getSolverBadgeHTML(paramInfo.solverScope || getSolverScope(key, node.type), true)
                : '';

            label.innerHTML = `<div style="display:flex; justify-content:space-between; align-items:baseline; overflow:hidden; gap:3px;">` +
                `<span style="font-weight:600; color:#ccc; font-size:9px; white-space:nowrap; text-overflow:ellipsis; overflow:hidden; display:inline-flex; align-items:center;">` +
                `${labelText}` +
                `<span class="param-info-btn" data-param-key="${key}" title="Click or hover for physics details" style="width:11px; height:11px; font-size:7.5px; margin-left:3px;">?</span>` +
                `</span>` +
                `<div style="display:flex; align-items:center; gap:2px; flex-shrink:0;">` +
                solverBadge +
                unitBadge +
                `</div>` +
                `</div>`;

            const infoBtn = label.querySelector('.param-info-btn') as HTMLElement;
            if (infoBtn) {
                infoBtn.addEventListener('mouseenter', (e) => {
                    showParameterPopover(infoBtn, key, node.type, e);
                });
                infoBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    showParameterPopover(infoBtn, key, node.type, e);
                });
            }
            row.appendChild(label);

            const dropdowns: Record<string, string[]> = {
                'mpmParticleRenderMode': ['auto', 'points', 'spheres'],
                'font_size': ['8', '9', '10', '11', '12', '13', '14', '15', '16', '18', '20', '22'],
                'stream_layout': ['Live Page (In-Place)', 'Multi-Line Cards', 'Dual-Deck (Page + Log)', 'Columnar (Fixed-Width)', 'Ultra-Compact', 'Standard Log'],
                'filter_level': ['All', 'Metrics Only', 'Logs Only'],
                'timestamp_mode': ['None', 'Relative', 'Clock'],
                'material_model': getConstitutiveModels(),
                'tait_variant_str': ['Isentropic', 'CaloricGruneisen', 'ShockHugoniot'],
                'tait_variant': ['0: Isentropic (Cole 1948)', '1: Caloric Grüneisen (Near-Field)', '2: Shock Hugoniot Reference'],
                'solid_model': ['Mie-Grüneisen Shock Reactant', 'Davis Solid Reactant', 'Unreacted JWL (Lee-Tarver)'],
            'mixture_rule': ['Pressure Equilibrium (Volume Additive)', 'Linear Blend'],
                'burn_model': ['Programmed Wavefront Burn', 'Lee-Tarver 3-Stage ODE', 'CREST Shock Entropy Kinetics'],
                'product_model': ['JWL Product Gas', 'Davis Detonation Product'],
                'rebar_formulation': ['TimoshenkoBeam3D', 'AxialTruss1D'],
                'coupling_scheme': ['Two-Way Staggered', 'Sub-Cycling'],
                'pressure_integration': ['2x2 Gauss Quadrature', '1-Point Centroid'],
                'uncovering_method': ['Conservative IDW + Vacuum Cavity', 'Ghost-Fluid Standard'],
                'mesh_type': ['regular', 'amr'],

                'dimension': ['1D', '2D', '3D'],
                'x_min_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'x_max_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'y_min_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'y_max_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'z_min_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'z_max_bc': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'left_bc': ['Reflecting'],
                'right_bc': ['Transmitting', 'Reflecting', 'Terminate'],
                'bc_x_min': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'bc_x_max': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'bc_y_min': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'bc_y_max': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'bc_r_min': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'bc_r_max': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'bc_z_min': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'bc_z_max': ['Reflecting', 'Transmitting', 'Terminate', 'Sticky', 'FreeSlip', 'Lysmer'],
                'coordinate_system': ['Axisymmetric', 'Cartesian'],
                'telemetry_mode': ['Enabled', 'Throttled (1 Hz)', 'Throttled (0.2 Hz)', 'Disabled'],
                'enable_gauges': ['Enabled', 'Disabled'],
                'enable_vtk': ['Disabled', 'Enabled'],
                'device': ['cpu', 'cuda'],
                'precision': ['double', 'single'],
                'integration_scheme': ['OnePointFB', 'OnePointKF', 'FullGauss8', 'SelectiveReduced'],
                'hourglass_model': ['FlanaganBelytschkoStiffness', 'FlanaganBelytschkoViscous', 'KosloffFrazier'],
                'contact_search_method': ['Hierarchical Octave Hash Grid', 'Linear BVH (Morton Code)'],
                'mesh_source': ['Box Generator', 'Cylinder Generator', 'Plate Generator', 'STL File', 'LS-DYNA Keyword File'],
                'element_topology': ['Hex8', 'Hex8_SRI', 'Hex8_FullGauss8', 'Tet4', 'Tet4_ANP'],
                'erosion_source': ['Inherit Material', 'Override Object'],
                'fsi_algorithm': ['CutCellPenalty', 'ImmersedBoundary', 'DirectMassCoupled'],
                'trigger_type': ['Step Interval', 'Time Interval'],
                'ascii_delimiter': ['Comma', 'Tab', 'Space'],
                'vtk_format': ['Binary', 'XDMF + HDF5', 'ASCII'],
                'compression_level': ['1', '3', '6', '9'],
                'float_precision': ['12-bit Mantissa (~4 sig. digits)', '16-bit Mantissa (~5 sig. digits)', 'Full 23-bit Float32 (Lossless)'],
                'mpm_topology': ['Individual Vertices', 'Single PolyVertex', 'Zero-Cell Point Cloud'],
                'stl_outside_domain': ['nan', 'zero', 'omit'],
                // Explosive composition — JWL parameter sets (Ideal Gas uses its own node)
                'undex_coupling_method': ['LocalCurvedDAA', 'HighFidelityCFD', 'ZonalHybrid_MPM_FV_FEM'],
                'seabed_mesh_type': ['Pure_FV', 'Hybrid_MPM_Crater_FEM_FarField', 'Full_Domain_MPM', 'Local_Crater_MPM', 'Pure_Hex8_FEM', 'Pure_MPM'],
                'water_discretization_mode': ['Pure_FV', 'Spherical_MPM_Sleeve', 'Full_Column_MPM_Cylinder', 'LPTP_Phase_Tracking_Sleeve', 'Full_Column_LPTP_Cylinder'],
                'init_mode': (node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain') ? ['From1D', 'From2D', 'From3D', 'Multi-Material JWL', 'Ideal Gas', 'Hydrostatic_Stratified_3D'] : (node.type === 'CFDSolver' ? ['Multi-Material JWL', 'Ideal Gas'] : ['From1D', 'Multi-Material JWL', 'Ideal Gas']),
                'flux_scheme': ['AUSM+', 'Rusanov'],
                'spatial_order': ['1', '2', '3'],
                'temporal_order': ['1', '2', '3'],
                'plot_stride': ['1', '2', '5', '10', '20', '50', '100'],
                'refresh_rate': ['0.016', '0.033', '0.05', '0.1', '0.2', '0.5', '1.0', '2.0', '5.0', '10.0', '20.0', '50.0', '100.0', '1000.0'],
                charge_shape: node.type === 'Charge3D' ? ['Sphere', 'Cylinder', 'Block'] : ['Sphere', 'Cylinder'],
                material_type: ['Air', 'JWL Charge', 'Ideal Gas Charge'],
                colormap: ['rainbow', 'rainbow-blended-white', 'plasma', 'viridis', 'turbo', 'inferno', 'coolwarm', 'cividis', 'grayscale'],
                auto_scale: ['true', 'false'],
                log_scale: ['true', 'false'],
                show_grid: ['true', 'false'],
                'voxelization_method': node.type === 'MPMObject3D' ? ['watertight_raycast', 'winding_number'] : ['watertight_floodfill', 'watertight_raycast', 'thin_shell', 'winding_number'],
                'obstacles_quantity': ['pressure', 'density', 'velocity', 'energy', 'species1', 'species2', 'species3', 'peak_overpressure', 'peak_impulse'],
                'transfer_scheme': (node.type === 'Material') ? [...TRANSFER_SCHEME_OPTIONS_INHERITING] : [...TRANSFER_SCHEME_OPTIONS_EXPLICIT],
                'particle_distribution': ['Cartesian', 'Hexagonal', 'Jittered', 'BlueNoise'],
                'boundary_filling': ['Stairstepped', 'Partial'],
                'velocity_scheme': ['APIC', 'PIC', 'FLIP'],
                'smooth_plastic_strain': (node.type === 'Material') ? ['Default', 'Enabled', 'Disabled'] : ['Enabled', 'Disabled'],
                'enable_sdf_barrier': ['Enabled', 'Disabled'],
                'contact_method': ['Single-Velocity', 'Discrete Element (DEM)', 'Multi-Velocity (Bardenhagen)'],
                'bardenhagen_grouping_policy': ['Per-Object Independent', 'By Material Node'],
                'velocity_group': ['Independent (Auto)', 'Bonded Group A', 'Bonded Group B', 'Bonded Group C', 'Bonded Group D', 'Bonded Group E', 'Bonded Group F'],
                'coupler_mode': ['Bonded (Single-Velocity)', 'Independent (Bardenhagen)'],
                'coupler_group_tag': ['Bonded Group A', 'Bonded Group B', 'Bonded Group C', 'Bonded Group D', 'Bonded Group E', 'Bonded Group F'],
                'enable_impact_welding': ['Disabled', 'Enabled'],
                'enable_crack_splitting': (node.type === 'Material') ? ['Default', 'Disabled', 'Enabled'] : ['Disabled', 'Enabled'],
                'enable_frictional_heating': ['Disabled', 'Enabled'],
                'enable_thermal_conduction': ['Disabled', 'Enabled'],
                'bardenhagen_initial_tie': ['Disabled', 'Enabled'],
                'enable_dem_contact': ['Disabled', 'Enabled'],
                'dem_contact_mode': ['Gas-Solid Only', 'Ballistic Impacts & Gas', 'All Dynamic Contacts'],
                'boundary_condition': ['Free', 'Fixed Base', 'Fixed Entire'],
                'shape_type': node.type === 'FEMObject3D' ? ['Box', 'Cylinder', 'Plate', 'STL', 'LS-DYNA File'] : (node.type === 'MPMObject3D' ? ['Box', 'Sphere', 'Cylinder', 'STL'] : ['Rectangle', 'Circle']),
                'origin_mode': node.type === 'FEMObject3D' ? ['Center', 'CAD Origin'] : ['CAD Origin', 'Center'],
                'anisotropy_axis': ['X', 'Y', 'Z', 'Custom'],
                'colorbar_source': ['slice', 'mpm', 'obstacles', 'stl'],
                'space_time_scheme': (node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D') ? 
                    ['Leapfrog', 'RK2', 'USL', 'USF'] : 
                    [
                        'MUSCL-Hancock (2nd-Order Space/Time)',
                        'ADER-2 (2nd-Order Space/Time)',
                        'ADER-3 (3rd-Order Space/Time)'
                    ]
            };

            let inputEl: HTMLElement;
            if (key === 'material') {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const matNodes = getCompatibleMaterialsForNode(node, candidateNodes);
                let currentMatId = node.parameters['material'] || '';
                if (!currentMatId && state) {
                    const conn = state.connections.find(c => (c.toNode === node.id && c.toPort === 'material') || (c.fromNode === node.id && c.fromPort === 'material'));
                    if (conn) {
                        currentMatId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                    }
                }
                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...matNodes.map(mat => {
                        const matSummary = mat.parameters.preset || mat.parameters.composition || mat.parameters.material_type || mat.parameters.material_model || 'Material';
                        return {
                            value: mat.id,
                            label: `${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 6)}] (${matSummary})`
                        };
                    })
                ];
                if (currentMatId && !options.some(o => o.value === currentMatId)) {
                    options.push({
                        value: currentMatId,
                        label: `Material [${currentMatId.substring(0, 6)}]`
                    });
                }
                inputEl = this.createCustomDropdown(
                    options,
                    currentMatId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { material: newVal });
                        this.syncMaterialConnection(node.id, newVal);
                    },
                    key
                );
            } else if ((key === 'seawater_material' || key === 'water_material') && (node.type === 'MarineHarbourDomain' || node.type === 'CFDSolver3D')) {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const matNodes = candidateNodes.filter(n => n.type === 'Material');

                let currentMatId = node.parameters[key] || '';
                if (!currentMatId && state) {
                    const conn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'water' || c.toPort === 'fluid')) || (c.fromNode === node.id && (c.fromPort === 'water' || c.fromPort === 'fluid')));
                    if (conn) currentMatId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...matNodes.map(mat => {
                        const matSummary = formatMaterialSummary(mat);
                        return {
                            value: mat.id,
                            label: `${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 6)}] (${matSummary})`
                        };
                    })
                ];
                if (currentMatId && !options.some(o => o.value === currentMatId)) {
                    options.push({
                        value: currentMatId,
                        label: `Water Material [${currentMatId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentMatId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { [key]: newVal, seawater_material: newVal, water_material: newVal });
                        this.syncWaterConnection(node.id, newVal);
                    },
                    key
                );
            } else if (key === 'seabed_foundation' && (node.type === 'MarineHarbourDomain' || node.type === 'CFDSolver3D')) {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const matNodes = candidateNodes.filter(n => n.type === 'Material');

                let currentMatId = node.parameters['seabed_foundation'] || '';
                if (!currentMatId && state) {
                    const conn = state.connections.find(c => (c.toNode === node.id && (c.toPort === 'seabed' || c.toPort === 'soil')) || (c.fromNode === node.id && (c.fromPort === 'seabed' || c.fromPort === 'soil')));
                    if (conn) currentMatId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...matNodes.map(mat => {
                        const matSummary = formatMaterialSummary(mat);
                        return {
                            value: mat.id,
                            label: `${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 6)}] (${matSummary})`
                        };
                    })
                ];
                if (currentMatId && !options.some(o => o.value === currentMatId)) {
                    options.push({
                        value: currentMatId,
                        label: `Seabed Material [${currentMatId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentMatId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { seabed_foundation: newVal });
                        this.syncSeabedConnection(node.id, newVal);
                    },
                    key
                );
            } else if (key === 'connected_detonators' && ['Charge1D', 'Charge2D', 'Charge3D'].includes(node.type)) {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const detNodes = candidateNodes.filter(n => node.type === 'Charge3D'
                    ? (n.type === 'DetonatorLocation3D' || n.type === 'TriggerLocation3D')
                    : (n.type === 'DetonatorLocation' || n.type === 'TriggerLocation'));

                let currentDetId = node.parameters['connected_detonators'] || '';
                if (!currentDetId && state) {
                    const conn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'detonator' || c.toPort === 'trigger'));
                    if (conn) currentDetId = conn.fromNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...detNodes.map(det => ({
                        value: det.id,
                        label: `${det.parameters?.name || det.type} [${det.id.substring(0, 6)}]`
                    }))
                ];
                if (currentDetId && !options.some(o => o.value === currentDetId)) {
                    options.push({
                        value: currentDetId,
                        label: `Detonator [${currentDetId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentDetId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { connected_detonators: newVal });
                        this.syncDetonatorConnection(node.id, newVal);
                    },
                    key
                );
            } else if (key === 'target_domain' && (node.type === 'MPMObject2D' || node.type === 'MPMObject3D' || node.type === 'MPMContactCoupler3D' || node.type === 'FEMObject3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D' || node.type === 'LSDynaImporter3D')) {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const is3D = node.type.endsWith('3D');
                const isFEMChild = node.type === 'FEMObject3D' || node.type === 'FEMBeam3D' || node.type === 'FEMRebar3D' || node.type === 'LSDynaImporter3D';
                const targetDomains = candidateNodes.filter(n => node.type === 'MPMContactCoupler3D'
                    ? (n.type === 'MPMDomain3D' || n.type === 'MarineHarbourDomain')
                    : (isFEMChild
                        ? ['FEMDomain3D', 'MarineHarbourDomain'].includes(n.type)
                        : (is3D
                            ? ['MPMDomain3D', 'MPMContactCoupler3D', 'MarineHarbourDomain', 'CFDSolver3D'].includes(n.type)
                            : ['MPMDomain2D', 'CFDSolver2D'].includes(n.type))));

                let currentDomainId = node.parameters['target_domain'] || '';
                if (!currentDomainId && state) {
                    const conn = state.connections.find(c => (c.fromNode === node.id && (c.toPort === 'in' || c.toPort === 'objects' || c.toPort === 'mesh' || c.toPort === 'couplers' || c.toPort === 'elements' || c.toPort === 'parts')) || (c.toNode === node.id && c.fromPort === 'in'));
                    if (conn) currentDomainId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...targetDomains.map(d => ({
                        value: d.id,
                        label: `${(d as any).name || d.parameters?.name || d.type} [${d.id.substring(0, 6)}]`
                    }))
                ];
                if (currentDomainId && !options.some(o => o.value === currentDomainId)) {
                    options.push({
                        value: currentDomainId,
                        label: `Target Domain [${currentDomainId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentDomainId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { target_domain: newVal });
                        if (state) {
                            state.connections = state.connections.filter(c => !(c.fromNode === node.id && (c.toPort === 'in' || c.toPort === 'objects' || c.toPort === 'mesh' || c.toPort === 'couplers' || c.toPort === 'elements' || c.toPort === 'parts')));
                            if (newVal) {
                                const targetDom = candidateNodes.find(n => n.id === newVal);
                                const toPort = targetDom?.type === 'FEMDomain3D'
                                    ? 'mesh'
                                    : (node.type === 'MPMContactCoupler3D' ? 'couplers' : (targetDom?.type === 'MarineHarbourDomain' && isFEMChild ? 'elements' : 'objects'));
                                state.connections.push({
                                    fromNode: node.id,
                                    fromPort: 'out',
                                    toNode: newVal,
                                    toPort
                                });
                            }
                            if (owningModel) {
                                this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                            }
                            this.stateManager.pushState(state);
                            this.render();
                        }
                    },
                    key
                );
            } else if (key === 'target_domain' && (node.type === 'Charge3D' || node.type === 'Charge2D' || node.type === 'Charge1D' || node.type === 'DetonatorLocation' || node.type === 'DetonatorLocation3D' || node.type === 'TriggerLocation' || node.type === 'TriggerLocation3D')) {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const isCharge = node.type.startsWith('Charge');
                const targetSolvers = candidateNodes.filter(n => {
                    if (node.type === 'Charge1D') return n.type === 'CFDSolver';
                    if (node.type === 'Charge2D') return n.type === 'CFDSolver2D';
                    if (node.type === 'Charge3D') return ['CFDSolver3D', 'MarineHarbourDomain', 'FEMDomain3D', 'MPMDomain3D'].includes(n.type);
                    const is3D = node.type === 'DetonatorLocation3D' || node.type === 'TriggerLocation3D';
                    return is3D ? ['MPMDomain3D', 'CFDSolver3D', 'MarineHarbourDomain', 'FEMDomain3D', 'FEMObject3D', 'MPMObject3D', 'Charge3D'].includes(n.type) : ['MPMDomain2D', 'CFDSolver2D', 'CFDSolver', 'Charge2D', 'Charge1D'].includes(n.type);
                });

                const targetPort = isCharge ? 'charge' : 'detonator';
                let currentSolverId = node.parameters['target_domain'] || '';
                if (!currentSolverId && state) {
                    const conn = state.connections.find(c => c.fromNode === node.id && (c.toPort === targetPort || c.toPort === 'explosive' || c.toPort === 'trigger' || c.toPort === 'detonator'));
                    if (conn) currentSolverId = conn.toNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...targetSolvers.map(solver => ({
                        value: solver.id,
                        label: `${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 6)}]`
                    }))
                ];
                if (currentSolverId && !options.some(o => o.value === currentSolverId)) {
                    options.push({
                        value: currentSolverId,
                        label: `Target Domain [${currentSolverId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentSolverId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { target_domain: newVal });
                        this.syncTargetDomainConnection(node.id, node.type, newVal);
                    },
                    key
                );
            } else if (key === 'ambient_air_material' && ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(node.type)) {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const matNodes = candidateNodes.filter(n => n.type === 'Material');

                let currentMatId = node.parameters['ambient_air_material'] || '';
                if (!currentMatId && state) {
                    const conn = state.connections.find(c => (c.toNode === node.id && c.toPort === 'air') || (c.fromNode === node.id && c.fromPort === 'air'));
                    if (conn) currentMatId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...matNodes.map(mat => {
                        const matSummary = formatMaterialSummary(mat);
                        return {
                            value: mat.id,
                            label: `${(mat as any).name || mat.parameters?.name || mat.type} [${mat.id.substring(0, 6)}] (${matSummary})`
                        };
                    })
                ];
                if (currentMatId && !options.some(o => o.value === currentMatId)) {
                    options.push({
                        value: currentMatId,
                        label: `Air Material [${currentMatId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentMatId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { ambient_air_material: newVal });
                        this.syncAirConnection(node.id, newVal);
                    },
                    key
                );
            } else if (key === 'explosive_charge' && ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(node.type)) {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const chargeNodes = candidateNodes.filter(n => {
                    if (node.type === 'CFDSolver') return n.type === 'Charge1D';
                    if (node.type === 'CFDSolver2D') return n.type === 'Charge2D';
                    if (node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain') return n.type === 'Charge3D';
                    return ['Charge1D', 'Charge2D', 'Charge3D'].includes(n.type);
                });

                let currentChgId = node.parameters['explosive_charge'] || '';
                if (!currentChgId && state) {
                    const conn = state.connections.find(c => c.toNode === node.id && (c.toPort === 'charge' || c.toPort === 'explosive'));
                    if (conn) currentChgId = conn.fromNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...chargeNodes.map(chg => ({
                        value: chg.id,
                        label: `${(chg as any).name || chg.parameters?.name || chg.type} [${chg.id.substring(0, 6)}] (${chg.parameters?.charge_mass ?? '0.85'} kg)`
                    }))
                ];
                if (currentChgId && !options.some(o => o.value === currentChgId)) {
                    options.push({
                        value: currentChgId,
                        label: `Explosive Charge [${currentChgId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentChgId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { explosive_charge: newVal });
                        this.syncExplosiveChargeConnection(node.id, newVal);
                    },
                    key
                );
            } else if (key === 'ambient_air_target' && node.type === 'Material') {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const cfdSolvers = candidateNodes.filter(n => ['CFDSolver', 'CFDSolver2D', 'CFDSolver3D', 'MarineHarbourDomain'].includes(n.type));

                let currentSolverId = node.parameters['ambient_air_target'] || '';
                if (!currentSolverId && state) {
                    const conn = state.connections.find(c => (c.fromNode === node.id && c.toPort === 'air') || (c.toNode === node.id && c.fromPort === 'air'));
                    if (conn) currentSolverId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...cfdSolvers.map(solver => ({
                        value: solver.id,
                        label: `${(solver as any).name || solver.parameters?.name || solver.type} [${solver.id.substring(0, 6)}]`
                    }))
                ];
                if (currentSolverId && !options.some(o => o.value === currentSolverId)) {
                    options.push({
                        value: currentSolverId,
                        label: `Target Domain [${currentSolverId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentSolverId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { ambient_air_target: newVal });
                        this.syncAmbientAirTargetConnection(node.id, newVal);
                    },
                    key
                );
            } else if (key === 'water_target' && node.type === 'Material') {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const waterDomains = candidateNodes.filter(n => ['MarineHarbourDomain', 'CFDSolver3D'].includes(n.type));

                let currentDomainId = node.parameters['water_target'] || '';
                if (!currentDomainId && state) {
                    const conn = state.connections.find(c => (c.fromNode === node.id && (c.toPort === 'water' || c.toPort === 'fluid')) || (c.toNode === node.id && (c.fromPort === 'water' || c.fromPort === 'fluid')));
                    if (conn) currentDomainId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...waterDomains.map(d => ({
                        value: d.id,
                        label: `${(d as any).name || d.parameters?.name || d.type} [${d.id.substring(0, 6)}]`
                    }))
                ];
                if (currentDomainId && !options.some(o => o.value === currentDomainId)) {
                    options.push({
                        value: currentDomainId,
                        label: `Target Domain [${currentDomainId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentDomainId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { water_target: newVal });
                        this.syncWaterTargetConnection(node.id, newVal);
                    },
                    key
                );
            } else if (key === 'source_model_id' && ['RemapNode', 'Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(node.type)) {
                const allModels = this.stateManager.getAllModels();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const is3Dto3D = node.type === 'Remap3DTo3DNode';
                const is2Dto3D = node.type === 'Remap2DTo3DNode';
                const sourceDim = is3Dto3D ? '3D' : (is2Dto3D ? '2D' : '1D');

                const candidateModels = allModels.filter(m => {
                    if (owningModel && m.id === owningModel.id) return false;
                    return m.nodes.some(n => is3Dto3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2Dto3D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver'));
                });

                let currentModelId = node.parameters['source_model_id'] || '';

                const options = [
                    { value: '', label: '⚡ Auto-Detect Upstream' },
                    ...candidateModels.map(m => ({
                        value: m.id,
                        label: `[${sourceDim}] ${m.name || m.id}`
                    }))
                ];
                if (currentModelId && !options.some(o => o.value === currentModelId)) {
                    options.push({
                        value: currentModelId,
                        label: `[${sourceDim}] Model [${currentModelId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentModelId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { source_model_id: newVal });
                        const ws = this.stateManager.getActiveWorkspace();
                        if (ws && ws.connections) {
                            ws.connections = ws.connections.filter(c => c.toNode !== node.id);
                            if (newVal) {
                                const srcM = allModels.find(m => m.id === newVal);
                                const srcSolver = srcM?.nodes.find(n => is3Dto3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (is2Dto3D ? n.type === 'CFDSolver2D' : n.type === 'CFDSolver'));
                                if (srcSolver) {
                                    ws.connections.push({
                                        fromNode: srcSolver.id,
                                        fromPort: 'telemetry',
                                        toNode: node.id,
                                        toPort: 'in'
                                    });
                                }
                            }
                        }
                        if (newVal && owningModel) {
                            const remapOutConn = owningModel.connections.find(c => c.fromNode === node.id && (c.toPort === 'remap' || c.toPort === 'in'));
                            const tSolverId = node.parameters['target_solver'] || remapOutConn?.toNode;
                            const tSolver = tSolverId ? owningModel.nodes.find(n => n.id === tSolverId) : owningModel.nodes.find(n => n.type === 'CFDSolver2D' || n.type === 'CFDSolver3D');
                            if (tSolver && tSolver.parameters && (tSolver.type === 'CFDSolver2D' || tSolver.type === 'CFDSolver3D')) {
                                tSolver.parameters['init_mode'] = is3Dto3D ? 'From3D' : (is2Dto3D ? 'From2D' : 'From1D');
                            }
                        }
                        if (owningModel) {
                            this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                        }
                        const state = this.stateManager.getCurrentState();
                        if (state) {
                            this.stateManager.pushState(state);
                        }
                    },
                    key
                );
            } else if (key === 'target_solver' && ['RemapNode', 'Remap1DTo2DNode', 'Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(node.type)) {
                const state = this.stateManager.getCurrentState();
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const candidateNodes = owningModel ? owningModel.nodes : (state ? state.nodes : []);
                const is3D = node.type === 'Remap1DTo3DNode' || node.type === 'Remap2DTo3DNode' || node.type === 'Remap3DTo3DNode';
                const targetSolvers = candidateNodes.filter(n => is3D ? (n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') : (n.type === 'CFDSolver2D' || n.type === 'FSICoupler2D'));

                let currentSolverId = node.parameters['target_solver'] || '';
                if (!currentSolverId && state) {
                    const conn = state.connections.find(c => (c.fromNode === node.id && (c.toPort === 'remap' || c.toPort === 'in')) || (c.toNode === node.id && c.toPort === 'remap'));
                    if (conn) currentSolverId = conn.toNode === node.id ? conn.fromNode : conn.toNode;
                }

                const options = [
                    { value: '', label: '(None / Disconnected)' },
                    ...targetSolvers.map(s => ({
                        value: s.id,
                        label: `${(s as any).name || s.parameters?.name || s.type} [${s.id.substring(0, 6)}]`
                    }))
                ];
                if (currentSolverId && !options.some(o => o.value === currentSolverId)) {
                    options.push({
                        value: currentSolverId,
                        label: `Target Solver [${currentSolverId.substring(0, 6)}]`
                    });
                }

                inputEl = this.createCustomDropdown(
                    options,
                    currentSolverId,
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { target_solver: newVal });
                        if (state) {
                            state.connections = state.connections.filter(c => !(c.fromNode === node.id && (c.toPort === 'remap' || c.toPort === 'in')));
                            if (newVal) {
                                state.connections.push({
                                    fromNode: node.id,
                                    fromPort: 'remap',
                                    toNode: newVal,
                                    toPort: 'remap'
                                });
                                const tSolver = candidateNodes.find(s => s.id === newVal);
                                if (tSolver && tSolver.parameters && (tSolver.type === 'CFDSolver2D' || tSolver.type === 'CFDSolver3D')) {
                                    tSolver.parameters['init_mode'] = node.type === 'Remap3DTo3DNode' ? 'From3D' : (node.type === 'Remap2DTo3DNode' ? 'From2D' : 'From1D');
                                }
                            }
                            if (owningModel) {
                                this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
                            }
                            this.stateManager.pushState(state);
                        }
                    },
                    key
                );
            } else if (typeof value === 'boolean' || key === 'afterburn_enabled') {
                const isEnableKey = key.startsWith('enable_') || key.startsWith('smooth_') || key.endsWith('_enabled');
                inputEl = this.createCustomDropdown(
                    [
                        { value: 'true', label: isEnableKey ? 'Enabled' : 'True' },
                        { value: 'false', label: isEnableKey ? 'Disabled' : 'False' }
                    ],
                    value ? 'true' : 'false',
                    (newVal) => {
                        this.stateManager.updateNodeParameters(node.id, { [key]: newVal === 'true' });
                    },
                    key
                );
            } else if (dropdowns[key] || PARAMETER_DEFINITIONS[key]?.allowedValues || key === 'preset') {
                const allowedList = dropdowns[key] || (PARAMETER_DEFINITIONS[key]?.allowedValues as string[] | undefined);
                let options: { value: string; label: string; category?: string }[];
                if (key === 'preset') {
                    const matType = node.parameters['material_type'];
                    let currentModel = node.parameters['material_model'];
                    if (matType === 'JWL Charge') {
                        currentModel = 'JWL Detonation Gas';
                    } else if (matType === 'Ideal Gas Charge') {
                        currentModel = 'Ideal Gas Charge';
                    } else if (matType === 'Air') {
                        currentModel = 'Ideal Gas';
                    } else if (!currentModel) {
                        currentModel = 'Hypoelastic';
                    }
                    const categorizedGroups = getCategorizedPresetsForModel(currentModel);
                    options = [];
                    categorizedGroups.forEach(group => {
                        group.presets.forEach(opt => {
                            options.push({
                                value: opt,
                                label: opt,
                                category: group.category
                            });
                        });
                    });
                } else if (allowedList) {
                    options = allowedList.map(opt => {
                        let label = opt;
                        if (key === 'font_size') {
                            label = `${opt}px`;
                        } else if (key === 'device') {
                            if (opt === 'cpu') label = 'CPU';
                            else if (opt === 'cuda') label = 'CUDA GPU';
                        } else if (key === 'refresh_rate') {
                            if (opt === '0.016') label = '60 FPS (16.6ms / Max)';
                            else if (opt === '0.033') label = '30 FPS (0.033s / 33.3ms)';
                            else if (opt === '0.05') label = '20 FPS (0.05s / 50ms)';
                            else if (opt === '0.1') label = '10 FPS (0.1s / 100ms)';
                            else if (opt === '0.2') label = '5 FPS (0.2s / 200ms)';
                            else if (opt === '0.5') label = '2 FPS (0.5s / Default)';
                            else if (opt === '1.0') label = '1 FPS (1.0s)';
                            else if (opt === '2.0') label = '0.5 FPS (2.0s)';
                            else if (opt === '5.0') label = '0.2 FPS (5.0s)';
                            else if (opt === '10.0') label = '0.1 FPS (10.0s)';
                            else if (opt === '20.0') label = '0.05 FPS (20.0s)';
                            else if (opt === '50.0') label = '0.02 FPS (50.0s)';
                            else if (opt === '100.0') label = '0.01 FPS (100.0s)';
                            else if (opt === '1000.0') label = '0.001 FPS (1000.0s / 16.7m)';
                        } else if (key === 'stl_outside_domain') {
                            if (opt === 'nan') label = 'NaN (No Value)';
                            else if (opt === 'zero') label = 'Zero (0.0)';
                            else if (opt === 'omit') label = 'Omit Outside Faces';
                        }
                        return { value: opt, label: label };
                    });
                } else {
                    options = [];
                }
                let selectedVal = String(value ?? (allowedList ? allowedList[0] : ''));
                if (allowedList && allowedList.includes('Enabled') && allowedList.includes('Disabled')) {
                    if (value === true || value === 'true' || value === 'Enabled') selectedVal = 'Enabled';
                    else if (value === false || value === 'false' || value === 'Disabled') selectedVal = 'Disabled';
                }
                inputEl = this.createCustomDropdown(
                    options,
                    selectedVal,
                    (newVal) => {
                        console.log("[DEBUG] Custom Dropdown onChange triggered:", key, newVal, "for node:", node.id);
                        if (key === 'space_time_scheme') {
                            if (node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D') {
                                this.stateManager.updateNodeParameters(node.id, { [key]: newVal });
                            } else {
                                let s_order = 2;
                                let t_order = 2;
                                if (newVal === 'ADER-3 (3rd-Order Space/Time)') {
                                    s_order = 3;
                                    t_order = 3;
                                } else {
                                    s_order = 2;
                                    t_order = 2;
                                }
                                
                                this.stateManager.updateNodeParameters(node.id, {
                                    space_time_scheme: newVal,
                                    spatial_order: s_order,
                                    temporal_order: t_order
                                });
                            }
                            return;
                        }
                        const numericKeys = [
                            'domain_radius', 'cell_size', 'atm_pressure', 'atm_temperature', 'initial_temperature',
                            'water_temperature', 'soil_temperature', 'air_temperature',
                            'charge_mass', 'rho', 'detonation_energy', 'jwl_A', 'jwl_B',
                            'jwl_R1', 'jwl_R2', 'jwl_omega', 'det_vel', 'cfl', 'endtime',
                            'spatial_order', 'temporal_order', 'gamma', 'plot_stride', 'refresh_rate', 'fps',
                            'ascii_precision', 'step_interval', 'time_interval', 'downsample_stride', 'tessellation_max_edge',
                            'telemetry_channel', 'telemetry_interval_ms', 'vtk_step_interval',
                            // 2D CFD keys
                            'nr', 'nz', 'min_r', 'min_z', 'max_r', 'max_z', 'explosive_x', 'explosive_y', 'explosive_z', 'explosive_radius', 'remap_radius', 'explosive_r',
                            'charge_r', 'charge_z', 'charge_radius', 'charge_height', 'charge_aspect_ratio',
                            'detonator_r', 'detonator_z', 'detonator_radius', 'detonator_x', 'detonator_y', 'time_delay', 'detonator_time',
                            'trigger_r', 'trigger_z', 'trigger_radius', 'trigger_x', 'trigger_y',
                            'ideal_gamma', 'ideal_R', 'ideal_rho_0', 'ideal_e_0', 'high_rho', 'ambient_rho', 'ambient_p',
                            // 3D CFD keys
                            'nx', 'ny', 'nz', 'xmax', 'ymax', 'zmax',
                            'charge_x', 'charge_y', 'charge_z', 'charge_lx', 'charge_ly', 'charge_lz',
                            'charge_rot_x', 'charge_rot_y', 'charge_rot_z',
                            'detonator_x', 'detonator_y', 'detonator_z', 'trigger_x', 'trigger_y', 'trigger_z', 'xmin', 'ymin', 'zmin',
                            'scale_factor',
                            'min_y', 'max_y', 'min_val', 'max_val', 'stl_min_val', 'stl_max_val', 'obstacles_min_val', 'obstacles_max_val', 'ambientLevel', 'specularIntensity', 'aoRadius', 'aoIntensity', 'aoBias', 'gauge_size', 'gauge_opacity', 'stl_opacity', 'obstacles_opacity', 'grid_opacity',
                            'charge_opacity', 'detonators_size', 'detonator_size', 'detonators_opacity', 'detonator_opacity', 'triggers_size', 'trigger_size', 'triggers_opacity', 'trigger_opacity',
                            'amr_max_levels', 'amr_threshold', 'amr_coarsen_ratio', 'amr_tile_size',
                            'center_x', 'center_y', 'center_z', 'size_x', 'size_y', 'size_z', 'radius', 'height', 'length',
                            'offset', 'stride',
                            // MPM keys
                            'pos_x', 'pos_y', 'pos_z', 'size_x', 'size_y', 'size_z', 'vel_x', 'vel_y', 'vel_z', 'initial_velocity_x', 'initial_velocity_y', 'initial_velocity_z', 'initial_velocity_r', 'radius', 'inner_radius',
                            'scale_x', 'scale_y', 'scale_z',
                            'rot_x', 'rot_y', 'rot_z',
                            'clip_z_min', 'clip_z_max',
                            'stl_scale_x', 'stl_scale_y', 'stl_scale_z', 'stl_pos_x', 'stl_pos_y', 'stl_pos_z', 'stl_rot_x', 'stl_rot_y', 'stl_rot_z',
                            'angular_vel', 'angular_vel_x', 'angular_vel_y', 'angular_vel_z',
                            'density', 'youngs_modulus', 'poissons_ratio', 'yield_stress', 'hardening_modulus', 'cs_C', 'cs_P',
                            'failure_strain', 'tensile_failure_stress', 'erosion_strain', 'erosion_stress', 'erosion_min_density', 'erosion_min_density_ratio',
                            'mpm_cell_size', 'mpm_xmin', 'mpm_xmax', 'mpm_ymin', 'mpm_ymax', 'mpm_zmin', 'mpm_zmax',
                            'jc_A', 'jc_B', 'jc_n', 'jc_C', 'jc_m', 'jc_d1', 'jc_d2', 'jc_d3', 'jc_d4', 'jc_d5', 'T_melt', 'T_room', 'Cp',
                            'weibull_modulus', 'weibull_scale', 'weibull_ref_volume',
                            'anisotropy_ratio', 'anisotropy_dir_x', 'anisotropy_dir_y', 'anisotropy_dir_z',
                            'mg_gamma0', 'mg_c0', 'mg_s',
                            'ppc', 'phase_particle_ppc', 'charge_ppc',
                            'mpmParticleDiameter', 'mpmParticleSize', 'mpmParticleMinVal', 'mpmParticleMaxVal', 'mpmParticleOpacity', 'flip_blend',
                            'phaseParticleDiameter', 'phaseParticleSize', 'phaseParticleOpacity', 'phaseParticleStride',
                            'dem_friction', 'dem_restitution', 'dem_contact_scale', 'dem_velocity_threshold',
                            'sdf_barrier_restitution', 'sdf_barrier_friction', 'sdf_barrier_skin',
                            // FEM keys
                            'hourglass_coeff', 'bulk_viscosity_b1', 'bulk_viscosity_b2', 'timestep_erosion_factor', 'min_volume_ratio', 'max_volume_ratio', 'max_damage', 'contact_stiffness', 'contact_penalty_scale', 'friction_static', 'friction_kinetic', 'contact_damping', 'cohesive_fracture_energy', 'node_merge_tolerance',
                            'mpm_particles_per_failed_element', 'material_heterogeneity', 'debris_velocity_smoothing', 'debris_clumping', 'debris_max_clump_size', 'random_seed', 'rebar_diameter', 'rebar_area', 'beamRadius', 'beam_radius', 'beam_area', 'diameter', 'cross_section_area', 'beamMinVal', 'beamMaxVal',
                            'rebarRadius', 'viewport_refresh_rate', 'node1_x', 'node1_y', 'node1_z', 'node2_x', 'node2_y', 'node2_z',
                            'femMinVal', 'femMaxVal', 'femOpacity', 'femContourLevels', 'sliceContourLevels', 'beamContourLevels', 'mpmContourLevels', 'vacuum_density', 'vacuum_pressure', 'fsi_rho_vac', 'fsi_p_vac', 'uncovering_tolerance',
                            // Concrete Core & Models (RHT, K&C, CSCM)
                            'fc', 'ft', 'G_f', 'moisture_content', 'dif_cap_compression', 'dif_cap_tension',
                            'rht_A', 'rht_N', 'rht_B', 'rht_M', 'rht_Q0', 'rht_BQ', 'rht_D1', 'rht_D2',
                            'rht_p_crush', 'rht_p_lock', 'rht_alpha0', 'rht_n_comp', 'rht_betac', 'rht_deltat', 'rht_f_el_c',
                            'kc_a0', 'kc_a1', 'kc_a2', 'kc_a0y', 'kc_a1y', 'kc_a2y', 'kc_a1r', 'kc_a2r', 'kc_b1', 'kc_omega',
                            'cscm_alpha', 'cscm_theta', 'cscm_lambda', 'cscm_beta', 'cscm_R', 'cscm_X0', 'cscm_W', 'cscm_D1', 'cscm_D2',
                            // Hyperelastic, CDP, Hill48, Foam, JH-2, Steinberg-Guinan Keys
                            'yeoh_c10', 'yeoh_c20', 'yeoh_c30', 'mr_c10', 'mr_c01', 'k_bulk',
                            'cdp_f_t0', 'cdp_f_c0', 'cdp_g_f', 'cdp_l_ch',
                            'hill_F', 'hill_G', 'hill_H', 'hill_L', 'hill_M', 'hill_N', 'hill_sigma_y0',
                            'foam_plateau_stress', 'foam_densification_strain', 'foam_alpha', 'foam_hardening',
                            'jh2_sigma_hel', 'jh2_p_hel', 'jh2_t_max', 'jh2_A', 'jh2_N', 'jh2_B', 'jh2_M', 'jh2_C',
                            'jh2_D1', 'jh2_D2', 'jh2_K1', 'jh2_K2', 'jh2_K3', 'jh2_beta',
                            'sg_Y0', 'sg_Ymax', 'sg_beta', 'sg_n', 'sg_bp', 'sg_bT',
                            // Tait Water & Shock Fluid Keys
                            'tait_gamma', 'tait_B', 'tait_rho0', 'tait_c0', 'tait_p_cav', 'tait_p0', 'tait_viscosity', 'tait_gruneisen', 'tait_variant',
                            // Davis & CREST Reactive Burn
                            'davis_c0', 'davis_s1', 'davis_gamma0', 'davis_cv', 'davis_t0', 'davis_rho0',
                            'davis_a', 'davis_b', 'davis_k', 'davis_vc', 'davis_pc', 'davis_q_det',
                            'crest_b1', 'crest_c1', 'crest_m1', 'crest_b2', 'crest_c2', 'crest_c3', 'crest_m2', 'crest_s0', 'crest_s_threshold', 'crest_awe_K0s', 'crest_awe_A1', 'crest_awe_A2', 'crest_awe_A3', 'crest_awe_B1', 'crest_awe_B2', 'crest_awe_B3', 'crest_awe_fc', 'crest_awe_delta', 'crest_awe_Gamma1', 'crest_awe_Gamma2', 'crest_awe_gamma00', 'crest_awe_m', 'crest_awe_c0', 'crest_awe_c1', 'crest_awe_c2', 'crest_awe_c3', 'crest_awe_c6', 'crest_awe_c8', 'crest_awe_c9', 'crest_awe_c10', 'crest_awe_c11', 'crest_awe_c12', 'crest_awe_c13',
                            'initiation_radius', 'booster_overpressure',
                            // JWL Programmed Burn & Lee-Tarver Ignition & Growth
                            'burn_zone_cells', 'tau_burn_min',
                            'lt_I', 'lt_a', 'lt_b', 'lt_x',
                            'lt_G1', 'lt_c', 'lt_d', 'lt_y',
                            'lt_G2', 'lt_e', 'lt_g', 'lt_z',
                            'lt_F_ig_max', 'lt_F_G1_max', 'lt_F_G2_min', 'jwlr_A', 'jwlr_B', 'jwlr_R1', 'jwlr_R2', 'jwlr_omega', 'jwlr_Cv', 'jwlr_T0',
                            // Afterburn & Aerobic Combustion
                            'afterburn_energy', 'afterburn_fuel_fraction', 'afterburn_stoich_ratio',
                            'afterburn_ignition_temp', 'afterburn_tau_chem', 'afterburn_c_edc', 'afterburn_tau_expansion',
                            'afterburn_ambient_o2_fraction', 'ambient_o2_fraction',
                            // VTK ROI & Strides
                            'roi_xmin', 'roi_xmax', 'roi_ymin', 'roi_ymax', 'roi_zmin', 'roi_zmax', 'volume_stride', 'slice_stride', 'compression_level',
                            'nonlocal_radius', 'opacity',
                            // Lysmer-Kuhlemeyer Absorbing Boundaries
                            'lysmer_rho', 'lysmer_cp', 'lysmer_cs', 'lysmer_normal_relaxation', 'lysmer_shear_relaxation',
                            'lysmer_x_min', 'lysmer_x_max', 'lysmer_y_min', 'lysmer_y_max', 'lysmer_z_min', 'lysmer_z_max', 'lysmer_tol',
                            // Zonal MPM-to-FV Water Handoff Sleeve & Symplectic Multi-Rate Subcycling
                            'hybrid_sleeve_radius', 'hybrid_overlap_thickness', 'hybrid_subcycles', 'hybrid_macro_dt',
                            // Virtual Gauges Massive & External Dataset Keys
                            'sampling_stride_steps', 'external_probe_count',
                            'external_bounds_min_x', 'external_bounds_max_x',
                            'external_bounds_min_y', 'external_bounds_max_y',
                            'external_bounds_min_z', 'external_bounds_max_z',
                            // TelemetryText Keys
                            'font_size', 'buffer_capacity',
                            // Camera & Viewport Navigation Keys
                            'camera_fov', 'camera_pitch', 'camera_yaw', 'camera_distance',
                            'target_x', 'target_y', 'target_z',
                            // Marine Blast & UNDEX Zonal Keys
                            'water_surface_z', 'seabed_surface_z', 'gravity_z', 'k0_earth_pressure', 'nearfield_sleeve_radius', 'nearfield_ppc', 'weber_breakup_threshold',
                            'soil_density', 'soil_friction_angle', 'soil_cohesion', 'crater_bed_width', 'crater_bed_depth',
                            'friction_angle', 'cohesion', 'dilation_angle', 'tensile_cutoff',
                            'soil_c0', 'seabed_c0', 'soil_gamma', 'seabed_gamma', 'soil_s', 'seabed_s', 'soil_gruneisen', 'seabed_gruneisen', 'soil_p_cav', 'seabed_p_cav', 'soil_eos_variant',
                            'dp_cohesion', 'dp_friction_angle', 'dp_dilatancy_angle', 'dp_tensile_cutoff', 'dp_hardening_modulus',
                            'cap_X0', 'cap_W', 'cap_D1', 'cap_D2', 'cap_R',
                            'hb_sigma_ci', 'hb_mi', 'hb_gsi', 'hb_D'
                        ];

                        let castValue: any = newVal;
                        if (numericKeys.includes(key)) {
                            castValue = Number(newVal);
                        } else if (newVal === 'true' || newVal === 'Enabled') {
                            castValue = true;
                        } else if (newVal === 'false' || newVal === 'Disabled') {
                            castValue = false;
                        }
                        const updates: Record<string, any> = { [key]: castValue };
                        if (node.type === 'Material' && key === 'composition') {
                            const preset = EXPLOSIVE_PRESETS[newVal];
                            if (preset) {
                                const matType = node.parameters['material_type'] || 'JWL Charge';
                                if (matType === 'Ideal Gas Charge') {
                                    updates['ideal_rho_0'] = preset.rho;
                                    updates['ideal_e_0'] = preset.detonation_energy;
                                    updates['detonation_energy'] = preset.detonation_energy;
                                    updates['ideal_gamma'] = 1.4;
                                    updates['gamma'] = 1.4;
                                } else {
                                    Object.assign(updates, preset);
                                }
                            }
                        } else if (node.type === 'Material' && key === 'preset') {
                            const presetData = MPM_MATERIAL_PRESETS[newVal];
                            if (presetData) {
                                const currentTs = node.parameters['transfer_scheme'];
                                const currentSps = node.parameters['smooth_plastic_strain'];
                                const currentDfgs = node.parameters['enable_crack_splitting'];
                                Object.assign(updates, presetData);
                                if (currentTs !== undefined) {
                                    updates['transfer_scheme'] = currentTs;
                                } else {
                                    updates['transfer_scheme'] = 'Default';
                                }
                                updates['smooth_plastic_strain'] = (currentSps !== undefined) ? currentSps : 'Default';
                                updates['enable_crack_splitting'] = (currentDfgs !== undefined) ? currentDfgs : 'Default';
                                if (presetData.category === 'Ideal Gas Presets') {
                                    updates['material_type'] = 'Air';
                                    updates['material_model'] = 'Ideal Gas';
                                    if (presetData.atm_pressure !== undefined) {
                                        updates['ambient_p'] = presetData.atm_pressure;
                                        const t = presetData.atm_temperature || 288.15;
                                        const rSpec = presetData.ideal_R ?? 287.058;
                                        const rho = presetData.density ?? (presetData.atm_pressure / (rSpec * t));
                                        updates['ideal_R'] = rSpec;
                                        updates['density'] = rho;
                                        updates['ambient_rho'] = rho;
                                    }
                                } else if (presetData.category === 'JWL Detonation Gas Presets') {
                                    updates['material_type'] = 'JWL Charge';
                                    updates['material_model'] = 'JWL Detonation Gas';
                                    if (presetData.composition) updates['composition'] = presetData.composition;
                                } else if (presetData.category === 'Ideal Gas Blast Presets') {
                                    updates['material_type'] = 'Ideal Gas Charge';
                                    updates['material_model'] = 'Ideal Gas Charge';
                                    if (presetData.composition) updates['composition'] = presetData.composition;
                                } else if (presetData.category === 'Tait Water & Hydrodynamic Fluids') {
                                    updates['material_type'] = 'Fluid';
                                    updates['material_model'] = 'Tait Water';
                                    if (presetData.density !== undefined) {
                                        updates['density'] = presetData.density;
                                        updates['ambient_rho'] = presetData.density;
                                        updates['ambient_p'] = 101325.0;
                                    }
                                } else if (presetData.category === 'Energetic Solids & Unreacted Explosives' ||
                                           presetData.category === 'CREST Reactive Burn Presets') {
                                    // Energetic solid presets must activate the CREST reactive burn model
                                    // so the backend detonation hotspot logic is triggered on INIT_MPM_3D
                                    updates['material_type'] = 'JWL Charge';
                                    updates['material_model'] = 'CREST Reactive Burn';
                                } else if (presetData.category === 'JWL Programmed Burn Presets') {
                                    updates['material_type'] = 'JWL Charge';
                                    updates['material_model'] = 'JWL Programmed Burn';
                                } else if (presetData.category === 'Lee-Tarver Ignition & Growth Presets') {
                                    updates['material_type'] = 'JWL Charge';
                                    updates['material_model'] = 'Lee-Tarver Ignition & Growth';
                                }
                                if (presetData.provenance) updates['provenance'] = presetData.provenance;
                                if (presetData.reference) updates['reference'] = presetData.reference;
                                if (presetData.test_method) updates['test_method'] = presetData.test_method;
                                if (presetData.solid_model) updates['solid_model'] = presetData.solid_model;
                                if (presetData.burn_model) updates['burn_model'] = presetData.burn_model;
                                if (presetData.product_model) updates['product_model'] = presetData.product_model;
                            }
                        } else if (node.type === 'Material' && key === 'material_model') {
                            if (newVal === 'Ideal Gas') {
                                updates['material_model'] = 'Ideal Gas';
                                updates['material_type'] = 'Air';
                                delete updates['composition'];
                                delete updates['solid_model'];
                                delete updates['burn_model'];
                                delete updates['product_model'];
                                const defPreset = 'Air (Standard STP, gamma=1.4)';
                                updates['preset'] = defPreset;
                                const presetData = MPM_MATERIAL_PRESETS[defPreset];
                                if (presetData) {
                                    Object.assign(updates, presetData);
                                    const p = presetData.atm_pressure ?? 101325.0;
                                    const t = presetData.atm_temperature || 288.15;
                                    const rSpec = presetData.ideal_R ?? 287.058;
                                    const rho = presetData.density ?? (p / (rSpec * t));
                                    updates['ideal_R'] = rSpec;
                                    updates['density'] = rho;
                                    updates['ambient_rho'] = rho;
                                    updates['ambient_p'] = p;
                                }
                            } else if (newVal === 'Tait Water') {
                                updates['material_model'] = 'Tait Water';
                                updates['material_type'] = 'Fluid';
                                delete updates['composition'];
                                delete updates['solid_model'];
                                delete updates['burn_model'];
                                delete updates['product_model'];
                                const defPreset = 'Liquid Water (Isentropic Modified Tait)';
                                updates['preset'] = defPreset;
                                const presetData = MPM_MATERIAL_PRESETS[defPreset];
                                if (presetData) {
                                    Object.assign(updates, presetData);
                                    updates['density'] = presetData.density ?? 1000.0;
                                    updates['ambient_rho'] = presetData.density ?? 1000.0;
                                    updates['ambient_p'] = 101325.0;
                                }
                            } else if (newVal === 'JWL Detonation Gas') {
                                updates['material_model'] = 'JWL Detonation Gas';
                                updates['material_type'] = 'JWL Charge';
                                updates['composition'] = 'TNT';
                                delete updates['solid_model'];
                                delete updates['burn_model'];
                                delete updates['product_model'];
                                const defPreset = 'TNT (Trinitrotoluene)';
                                updates['preset'] = defPreset;
                                const presetData = MPM_MATERIAL_PRESETS[defPreset];
                                if (presetData) Object.assign(updates, presetData);
                            } else if (newVal === 'Ideal Gas Charge') {
                                updates['material_model'] = 'Ideal Gas Charge';
                                updates['material_type'] = 'Ideal Gas Charge';
                                updates['composition'] = 'TNT';
                                delete updates['solid_model'];
                                delete updates['burn_model'];
                                delete updates['product_model'];
                                const defPreset = 'TNT (Ideal Gas Equivalent)';
                                updates['preset'] = defPreset;
                                const presetData = MPM_MATERIAL_PRESETS[defPreset];
                                if (presetData) Object.assign(updates, presetData);
                            } else if (newVal === 'JWL Programmed Burn' || newVal === 'Lee-Tarver Ignition & Growth' || newVal === 'CREST Reactive Burn' || newVal === 'Davis Reactive Burn') {
                                updates['material_model'] = newVal;
                                updates['material_type'] = 'JWL Charge';
                                const defPreset = getDefaultPresetForModel(newVal) || 'C-4 (Composition C-4) - JWL Programmed Burn';
                                updates['preset'] = defPreset;
                                const presetData = MPM_MATERIAL_PRESETS[defPreset];
                                if (presetData) {
                                    Object.assign(updates, presetData);
                                    if (presetData.provenance) updates['provenance'] = presetData.provenance;
                                    if (presetData.reference) updates['reference'] = presetData.reference;
                                    if (presetData.test_method) updates['test_method'] = presetData.test_method;
                                    if (presetData.solid_model) updates['solid_model'] = presetData.solid_model;
                                    if (presetData.burn_model) updates['burn_model'] = presetData.burn_model;
                                    if (presetData.product_model) updates['product_model'] = presetData.product_model;
                                }
                            } else {
                                delete updates['material_type'];
                                delete updates['composition'];
                                delete updates['solid_model'];
                                delete updates['burn_model'];
                                delete updates['product_model'];
                                const defPreset = getDefaultPresetForModel(newVal);
                                if (defPreset) {
                                    updates['preset'] = defPreset;
                                    const presetData = MPM_MATERIAL_PRESETS[defPreset];
                                    if (presetData) {
                                        Object.assign(updates, presetData);
                                        if (presetData.provenance) updates['provenance'] = presetData.provenance;
                                        if (presetData.reference) updates['reference'] = presetData.reference;
                                        if (presetData.test_method) updates['test_method'] = presetData.test_method;
                                    }
                                }
                            }
                        } else if (node.type === 'Material' && !['preset', 'material_model', 'name', 'color', 'charge_target', 'seabed_target', 'ambient_air_target', 'water_target', 'domain_target', 'body_target', 'composition', 'material_type', 'provenance', 'reference', 'description', 'notes', 'tags', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting'].includes(key)) {
                            updates['preset'] = 'Custom';
                            updates['provenance'] = 'user';
                        } else if (node.type === 'FEMObject3D' && (key === 'shape_type' || key === 'mesh_source')) {
                            const curTopo = node.parameters['element_topology'];
                            const isHexOrUnset = !curTopo || curTopo === 'Hex8' || curTopo === 'Hex8_SRI' || curTopo === 'Hex8_FullGauss8';
                            if (key === 'shape_type') {
                                updates['mesh_source'] = newVal === 'Cylinder' ? 'Cylinder Generator' : (newVal === 'STL' ? 'STL File' : (newVal === 'Plate' ? 'Plate Generator' : (newVal === 'LS-DYNA File' ? 'LS-DYNA Keyword File' : 'Box Generator')));
                                if (newVal === 'STL' && isHexOrUnset) updates['element_topology'] = 'Tet4_ANP';
                            } else if (key === 'mesh_source') {
                                updates['shape_type'] = newVal === 'Cylinder Generator' ? 'Cylinder' : (newVal === 'STL File' ? 'STL' : (newVal === 'Plate Generator' ? 'Plate' : (newVal === 'LS-DYNA Keyword File' ? 'LS-DYNA File' : 'Box')));
                                if (newVal === 'STL File' && isHexOrUnset) updates['element_topology'] = 'Tet4_ANP';
                            }
                        } else if (node.type === 'MPMObject3D' && ((key === 'shape_type' && newVal === 'STL') || (key === 'origin_mode' && newVal === 'CAD Origin'))) {
                            if (key === 'shape_type' && newVal === 'STL') {
                                updates['origin_mode'] = node.parameters['origin_mode'] || 'CAD Origin';
                            }
                            if (Number(node.parameters['pos_x']) === 0.5 && Number(node.parameters['pos_y']) === 0.5 && Number(node.parameters['pos_z']) === 0.5) {
                                updates['pos_x'] = 0.0;
                                updates['pos_y'] = 0.0;
                                updates['pos_z'] = 0.0;
                            }
                        }
                        if (node.type === 'STLGeometry' && key === 'voxelization_method') {
                            const rand = Math.floor(Math.random() * 1000000);
                            const simpleHash = 'stl_' + rand.toString(36);
                            updates['geometry_hash'] = simpleHash;
                        }
                        this.stateManager.updateNodeParameters(node.id, updates);
                    },
                    key
                );
            } else if (typeof value === 'boolean' || key === 'track_mpm_velocity') {
                const cb = document.createElement('input');
                cb.type = 'checkbox';
                cb.checked = Boolean(value);
                cb.dataset.key = key;
                cb.style.margin = '4px 0';
                cb.addEventListener('change', () => {
                    this.stateManager.updateNodeParameters(node.id, { [key]: cb.checked });
                });
                inputEl = cb;
            } else {
                const input = document.createElement('input');
                const isNumeric = typeof value === 'number';
                input.type = isNumeric ? 'number' : 'text';
                if (isNumeric) input.step = 'any';
                input.value = typeof value === 'number' ? parseFloat(value.toPrecision(7)).toString() : value.toString();
                input.dataset.key = key;
                input.style.width = '100%';
                input.style.fontSize = 'var(--font-xs)';
                input.style.background = '#222';
                input.style.color = '#ccc';
                input.style.border = '1px solid #444';
                input.style.padding = '1px 2px';


                input.addEventListener('input', () => {
                    const newVal = isNumeric ? Number(input.value) : input.value;
                    const updates: Record<string, any> = { [key]: newVal };
                    if (node.type === 'Material' && ['rho', 'detonation_energy', 'det_vel', 'jwl_A', 'jwl_B', 'jwl_R1', 'jwl_R2', 'jwl_omega'].includes(key)) {
                        updates['composition'] = 'Custom';
                    }
                    if (node.type === 'Material' && ['ideal_rho_0', 'ideal_e_0'].includes(key)) {
                        updates['composition'] = 'Custom';
                    }
                    if (node.type === 'Material' && (key === 'atm_pressure' || key === 'atm_temperature' || key === 'initial_temperature' || key === 'ideal_R')) {
                        const p = Number(key === 'atm_pressure' ? newVal : (node.parameters['atm_pressure'] ?? 101325.0));
                        const t = Number((key === 'atm_temperature' || key === 'initial_temperature') ? newVal : (node.parameters['initial_temperature'] ?? node.parameters['atm_temperature'] ?? 288.15));
                        const rSpec = Math.max(1.0, Number(key === 'ideal_R' ? newVal : (node.parameters['ideal_R'] ?? 287.058)));
                        updates['initial_temperature'] = t;
                        updates['atm_temperature'] = t;
                        updates['ideal_R'] = rSpec;
                        if (node.parameters['material_model'] === 'Ideal Gas' || node.parameters['material_type'] === 'Air') {
                            const rho = p / (rSpec * Math.max(1.0, t));
                            updates['density'] = rho;
                            updates['ambient_rho'] = rho;
                            updates['ambient_p'] = p;
                        } else if (node.parameters['material_model'] === 'Ideal Gas Charge' || node.parameters['material_type'] === 'Ideal Gas Charge') {
                            const gamma = Number(node.parameters['ideal_gamma'] ?? node.parameters['gamma'] ?? 1.4);
                            const cv = rSpec / Math.max(0.01, gamma - 1.0);
                            const e0 = cv * t;
                            updates['ideal_e_0'] = e0;
                            updates['detonation_energy'] = e0;
                        }
                        updates['preset'] = 'Custom';
                        updates['provenance'] = 'user';
                    } else if (node.type === 'Material' && (key === 'ideal_e_0' || key === 'detonation_energy') && (node.parameters['material_model'] === 'Ideal Gas Charge' || node.parameters['material_type'] === 'Ideal Gas Charge')) {
                        const e0 = Number(newVal);
                        const rSpec = Math.max(1.0, Number(node.parameters['ideal_R'] ?? 287.058));
                        const gamma = Number(node.parameters['ideal_gamma'] ?? node.parameters['gamma'] ?? 1.4);
                        const cv = rSpec / Math.max(0.01, gamma - 1.0);
                        updates['ideal_e_0'] = e0;
                        updates['detonation_energy'] = e0;
                        updates['initial_temperature'] = e0 / cv;
                        updates['preset'] = 'Custom';
                        updates['provenance'] = 'user';
                    } else if (node.type === 'Material' && (key === 'ideal_gamma' || key === 'gamma') && (node.parameters['material_model'] === 'Ideal Gas Charge' || node.parameters['material_type'] === 'Ideal Gas Charge')) {
                        const gamma = Number(newVal);
                        const rSpec = Math.max(1.0, Number(node.parameters['ideal_R'] ?? 287.058));
                        const cv = rSpec / Math.max(0.01, gamma - 1.0);
                        const e0 = Number(node.parameters['ideal_e_0'] ?? node.parameters['detonation_energy'] ?? 4.29e6);
                        updates['ideal_gamma'] = gamma;
                        updates['gamma'] = gamma;
                        updates['initial_temperature'] = e0 / cv;
                        updates['preset'] = 'Custom';
                        updates['provenance'] = 'user';
                    } else if (node.type === 'Material' && key === 'density' && node.parameters['material_model'] === 'Ideal Gas') {
                        updates['ambient_rho'] = Number(newVal);
                        updates['preset'] = 'Custom';
                        updates['provenance'] = 'user';
                    } else if (node.type === 'Material' && !['preset', 'base_preset', 'material_model', 'name', 'color', 'charge_target', 'seabed_target', 'ambient_air_target', 'water_target', 'domain_target', 'body_target', 'composition', 'material_type', 'provenance', 'reference', 'description', 'notes', 'tags', 'transfer_scheme', 'smooth_plastic_strain', 'enable_crack_splitting'].includes(key)) {
                        updates['preset'] = 'Custom';
                        updates['provenance'] = 'user';
                    }
                    
                    const isDynamicCfl = (node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver' || node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D' || node.type === 'FEMDomain3D' || node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D' || node.type === 'FEMFSICoupler3D') && key === 'cfl';
                    const isDynamicEndtime = (node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain' || node.type === 'CFDSolver2D' || node.type === 'CFDSolver' || node.type === 'MPMDomain2D' || node.type === 'MPMDomain3D' || node.type === 'FEMDomain3D' || node.type === 'FSICoupler2D' || node.type === 'FSICoupler3D' || node.type === 'FEMFSICoupler3D') && key === 'endtime';
                    if (isDynamicCfl || isDynamicEndtime) {
                        this.stateManager.updateNodeParametersInPlace(node.id, updates);
                        const net = (window as any).networkManager;
                        if (net && net.isConnected()) {
                            let targetModelId = node.id;
                            const models = this.stateManager.getAppState().models;
                            for (const [mid, m] of Object.entries(models)) {
                                if (m.nodes.some(n => n.id === node.id)) {
                                    targetModelId = mid;
                                    break;
                                }
                            }
                            let scope = "1d";
                            if (node.type === 'CFDSolver3D' || node.type === 'MarineHarbourDomain' || node.type === 'MPMDomain3D' || node.type === 'FEMDomain3D' || node.type === 'FSICoupler3D' || node.type === 'FEMFSICoupler3D') scope = "3d";
                            else if (node.type === 'CFDSolver2D' || node.type === 'MPMDomain2D' || node.type === 'FSICoupler2D') scope = "2d";
                            if (isDynamicCfl) {
                                net.send({
                                    command: "UPDATE_CFL",
                                    modelId: targetModelId,
                                    cfl: Number(newVal),
                                    scope: scope
                                });
                            } else {
                                net.send({
                                    command: "UPDATE_ENDTIME",
                                    modelId: targetModelId,
                                    endtime: Number(newVal),
                                    scope: scope
                                });
                            }
                        }
                    } else {
                        const isFileOrDirKey = key === 'stl_file' || key === 'k_file' || key === 'vtk_dir' || key === 'output_dir' || key === 'external_file_path' || key === 'file_path';
                        const owningModel = isFileOrDirKey ? (this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel()) : null;
                        if (isFileOrDirKey && typeof newVal === 'string' && newVal.trim()) {
                            const resolved = resolveResourcePath(newVal.trim(), owningModel?.filename);
                            if (resolved.startsWith('/') || resolved.startsWith('~') || /^[A-Za-z]:[\\/]/.test(resolved)) {
                                recordRecentFolder(resolved, key === 'vtk_dir' || key === 'output_dir');
                            }
                            if (key === 'stl_file') {
                                updates['geometry_hash'] = 'stl_' + Math.floor(Math.random() * 1000000).toString(36);
                                (this.stateManager as any).invalidateSTLGeometry?.(node.id);
                            } else if (key === 'k_file') {
                                updates['geometry_hash'] = 'k_' + Math.floor(Math.random() * 1000000).toString(36);
                            }
                        }
                        this.stateManager.updateNodeParameters(node.id, updates);
                        if (key === 'stl_file' && typeof newVal === 'string' && newVal.trim()) {
                            const net = (window as any).networkManager;
                            if (net && net.isConnected()) {
                                const resolved = resolveResourcePath(newVal.trim(), owningModel?.filename);
                                net.send({ command: 'LOAD_STL_GEOMETRY', filePath: resolved, modelId: owningModel?.id || 'default' });
                            }
                        }
                    }
                });

                if (key === 'stl_file' || key === 'k_file' || key === 'vtk_dir' || key === 'output_dir' || key === 'external_file_path' || key === 'file_path') {
                    const wrapper = document.createElement('div');
                    wrapper.style.display = 'flex';
                    wrapper.style.gap = '4px';
                    wrapper.style.alignItems = 'center';
                    wrapper.style.width = '100%';

                    input.style.flex = '1';
                    input.style.minWidth = '0';
                    wrapper.appendChild(input);

                    const isK = key === 'k_file';
                    const isStl = key === 'stl_file';
                    const isDir = key === 'vtk_dir' || key === 'output_dir';
                    const isExternal = key === 'external_file_path' || key === 'file_path';

                    const applyCanvasPath = (selectedPath: string) => {
                        input.value = selectedPath;
                        const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                        const resolved = resolveResourcePath(selectedPath, owningModel?.filename);
                        if (resolved.startsWith('/') || resolved.startsWith('~') || /^[A-Za-z]:[\\/]/.test(resolved)) {
                            recordRecentFolder(resolved, isDir);
                        }
                        const paramUpdates: Record<string, any> = { [key]: selectedPath };
                        if (isK || isStl) {
                            const rand = Math.floor(Math.random() * 1000000);
                            paramUpdates['geometry_hash'] = (isK ? 'k_' : 'stl_') + rand.toString(36);
                        }
                        if (isStl) {
                            (this.stateManager as any).invalidateSTLGeometry?.(node.id);
                        }
                        this.stateManager.updateNodeParameters(node.id, paramUpdates);
                        if (isStl) {
                            const net = (window as any).networkManager;
                            if (net && net.isConnected()) {
                                net.send({ command: 'LOAD_STL_GEOMETRY', filePath: resolved, modelId: owningModel?.id || 'default' });
                            }
                        }
                    };

                    const openCanvasBrowserAt = (initialOverride?: string) => {
                        const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                        const rawCurrent = String(node.parameters[key] || '');
                        const startPath = initialOverride !== undefined
                            ? initialOverride
                            : (rawCurrent ? resolveResourcePath(rawCurrent, owningModel?.filename) : '');

                        let filters: FileFilterPreset[] | undefined = undefined;
                        let title = 'Select File (Host)';
                        if (isK) {
                            title = 'Select LS-DYNA Keyword File (*.k, *.key)';
                            filters = [
                                { label: 'LS-DYNA Keyword Files (*.k, *.key, *.dyn)', extensions: ['.k', '.key', '.dyn'] },
                                { label: 'All Files (*.*)', extensions: ['*'] }
                            ];
                        } else if (isStl) {
                            title = 'Select STL 3D Geometry (*.stl)';
                            filters = [
                                { label: 'STL 3D Geometry (*.stl)', extensions: ['.stl'] },
                                { label: 'All Files (*.*)', extensions: ['*'] }
                            ];
                        } else if (isDir) {
                            title = 'Select Output Directory (Host)';
                        } else if (isExternal) {
                            title = 'Select Data / Sensor File (Host)';
                            filters = [
                                { label: 'Data / CSV Files (*.dat, *.csv, *.txt)', extensions: ['.dat', '.csv', '.txt'] },
                                { label: 'All Files (*.*)', extensions: ['*'] }
                            ];
                        }

                        const browser = new HostFileBrowserModal(
                            (window as any).networkManager,
                            {
                                title,
                                mode: isDir ? 'save' : 'open',
                                selectFolderOnly: isDir,
                                filters,
                                onSelect: (path: string) => applyCanvasPath(path)
                            }
                        );
                        browser.open(startPath);
                    };

                    const browseBtn = document.createElement('button');
                    browseBtn.type = 'button';
                    browseBtn.textContent = '...';
                    browseBtn.title = isDir ? 'Browse host output directory' : 'Browse host filesystem';
                    browseBtn.style.padding = '1px 4px';
                    browseBtn.style.background = '#333';
                    browseBtn.style.color = '#fff';
                    browseBtn.style.border = '1px solid #555';
                    browseBtn.style.cursor = 'pointer';
                    browseBtn.style.fontSize = 'var(--font-xs)';
                    browseBtn.onclick = (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        openCanvasBrowserAt();
                    };
                    wrapper.appendChild(browseBtn);

                    const recentBtn = document.createElement('button');
                    recentBtn.type = 'button';
                    recentBtn.textContent = '🕒';
                    recentBtn.title = isDir ? 'Pick from Recent Folders' : 'Browse from a Recent Folder';
                    recentBtn.style.padding = '1px 4px';
                    recentBtn.style.background = '#2a2d2e';
                    recentBtn.style.color = '#ccc';
                    recentBtn.style.border = '1px solid #555';
                    recentBtn.style.cursor = 'pointer';
                    recentBtn.style.fontSize = '10px';
                    recentBtn.onclick = (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        showRecentFoldersQuickMenu(
                            recentBtn,
                            (folderPath) => {
                                if (isDir) {
                                    applyCanvasPath(folderPath);
                                } else {
                                    openCanvasBrowserAt(folderPath);
                                }
                            },
                            {
                                title: isDir ? 'Set Output Folder' : 'Browse Recent Folder',
                                onBrowseOther: () => openCanvasBrowserAt()
                            }
                        );
                    };
                    wrapper.appendChild(recentBtn);

                    inputEl = wrapper;
                } else {
                    inputEl = input;
                }
            }

            inputEl.addEventListener('mousedown', (e) => e.stopPropagation());
            row.appendChild(inputEl);
            if (currentGridDiv) {
                currentGridDiv.appendChild(row);
            } else {
                form.appendChild(row);
            }
        }
        if (gridInfoDiv) {
            form.appendChild(gridInfoDiv);
        }
        if (mpmInfoDiv) {
            form.appendChild(mpmInfoDiv);
        }
        if (femInfoDiv) {
            form.appendChild(femInfoDiv);
        }
        if (geomInfoDiv) {
            form.appendChild(geomInfoDiv);
        }
        if (couplerInfoDiv) {
            form.appendChild(couplerInfoDiv);
        }
        if (telemetryInfoDiv) {
            form.appendChild(telemetryInfoDiv);
        }

        container.appendChild(form);
    }

    private createCustomDropdown(
        options: { value: string; label: string; category?: string }[],
        currentValue: string,
        onChange: (val: string) => void,
        dataKey?: string
    ): HTMLElement {
        const container = document.createElement('div');
        container.className = 'custom-select-container';
        if (dataKey) {
            container.dataset.key = dataKey;
            container.classList.add(dataKey);
        }

        const normalize = (s: string) => String(s || '').toLowerCase().replace(/[\s_\-]/g, '');
        const normCurrent = normalize(currentValue);

        let currentOpt = options.find(opt => opt.value === currentValue || normalize(opt.value) === normCurrent);
        if (!currentOpt && currentValue !== '' && currentValue !== 'undefined' && currentValue !== 'null') {
            currentOpt = {
                value: currentValue,
                label: currentValue
            };
            options.push(currentOpt);
        }

        if (options.length === 0) {
            options.push({ value: '', label: '(None / Disconnected)' });
        }

        const selectedValue = currentOpt ? currentOpt.value : (options[0]?.value ?? '');

        const trigger = document.createElement('div');
        trigger.className = 'custom-select-trigger';
        trigger.textContent = currentOpt ? currentOpt.label : (options[0]?.label ?? '(None)');
        container.appendChild(trigger);

        const optionsDiv = document.createElement('div');
        optionsDiv.className = 'custom-select-options';
        optionsDiv.style.display = 'none';

        let lastCategory = '';
        options.forEach(opt => {
            if (opt.category && opt.category !== lastCategory) {
                lastCategory = opt.category;
                const headerDiv = document.createElement('div');
                headerDiv.className = 'custom-select-category-header';
                headerDiv.textContent = lastCategory;
                headerDiv.style.fontWeight = 'bold';
                headerDiv.style.fontSize = '10px';
                headerDiv.style.textTransform = 'uppercase';
                headerDiv.style.letterSpacing = '0.5px';
                headerDiv.style.color = '#569cd6';
                headerDiv.style.padding = '6px 8px 3px 8px';
                headerDiv.style.borderBottom = '1px solid #333';
                headerDiv.style.pointerEvents = 'none';
                optionsDiv.appendChild(headerDiv);
            }

            const optDiv = document.createElement('div');
            optDiv.className = 'custom-select-option';
            optDiv.dataset.value = opt.value;
            optDiv.textContent = opt.label;
            if (opt.value === selectedValue || normalize(opt.value) === normCurrent) {
                optDiv.classList.add('selected');
            }

            optDiv.addEventListener('click', (e) => {
                e.stopPropagation();
                optionsDiv.style.display = 'none';
                trigger.textContent = opt.label;
                
                optionsDiv.querySelectorAll('.custom-select-option').forEach(o => {
                    o.classList.remove('selected');
                });
                optDiv.classList.add('selected');

                onChange(opt.value);
            });
            optionsDiv.appendChild(optDiv);
        });

        container.appendChild(optionsDiv);

        ['mousedown', 'mouseup', 'click'].forEach(evtType => {
            container.addEventListener(evtType, (e) => e.stopPropagation());
        });

        trigger.addEventListener('click', (e) => {
            e.stopPropagation();
            document.querySelectorAll('.custom-select-options').forEach(el => {
                if (el !== optionsDiv) (el as HTMLElement).style.display = 'none';
            });
            const isOpen = optionsDiv.style.display === 'block';
            optionsDiv.style.display = isOpen ? 'none' : 'block';
        });

        return container;
    }

    private getNodeDescription(type: string): string {
        return getMasterNodeDescription(type);
    }


    public layoutModelNodes(model: { id: string, name?: string, nodes: Node[], connections: Connection[] }, state: SimulationState, startX: number, startY: number): { width: number, height: number } {
        const modelNodes = state.nodes.filter(n => model.nodes.some(mn => mn.id === n.id));
        if (modelNodes.length === 0) return { width: 0, height: 0 };

        const modelNodeIds = new Set(modelNodes.map(n => n.id));
        const internalConnections = state.connections.filter(c => modelNodeIds.has(c.fromNode) && modelNodeIds.has(c.toNode));

        modelNodes.forEach(n => {
            n.orientation = this.layoutOrientation;
        });

        // 1. Assign Ranks (Topological Sort / Layering)
        const ranks = new Map<string, number>();
        const inDegree = new Map<string, number>();

        // Default base rank by role
        modelNodes.forEach(n => {
            let baseRank = 0;
            const t = n.type;
            if (t === 'ThePainter' || t.startsWith('Remap')) {
                baseRank = 1;
            } else if (t.includes('Solver') || t.includes('Domain') || t.includes('Coupler')) {
                baseRank = 2;
            } else if (t.startsWith('Telemetry') || t === 'VirtualGauges' || t === 'VTKOutput') {
                baseRank = 3;
            }
            ranks.set(n.id, baseRank);
            inDegree.set(n.id, 0);
        });

        internalConnections.forEach(c => {
            inDegree.set(c.toNode, (inDegree.get(c.toNode) || 0) + 1);
        });

        // Topological queue
        const queue: string[] = [];
        modelNodes.forEach(n => {
            if ((inDegree.get(n.id) || 0) === 0) {
                queue.push(n.id);
            }
        });

        while (queue.length > 0) {
            const uId = queue.shift()!;
            const uRank = ranks.get(uId)!;

            internalConnections.filter(c => c.fromNode === uId).forEach(c => {
                const vId = c.toNode;
                ranks.set(vId, Math.max(ranks.get(vId)!, uRank + 1));
                inDegree.set(vId, (inDegree.get(vId) || 1) - 1);
                if (inDegree.get(vId) === 0) queue.push(vId);
            });
        }

        // 2. Group into layers
        const layers = new Map<number, string[]>();
        ranks.forEach((rank, id) => {
            if (!layers.has(rank)) layers.set(rank, []);
            layers.get(rank)!.push(id);
        });

        const sortedRanks = Array.from(layers.keys()).sort((a, b) => a - b);

        // Normalize layers without gaps
        const normalizedLayers: string[][] = [];
        sortedRanks.forEach(r => {
            const ids = layers.get(r);
            if (ids && ids.length > 0) {
                normalizedLayers.push(ids);
            }
        });

        // 3. Position nodes within layers
        let currentX = startX;
        let maxModelHeight = 0;
        let totalWidth = 0;

        if (this.layoutOrientation === 'HORIZ') {
            const layerGap = 80;
            const nodeGap = 35;

            normalizedLayers.forEach((nodeIds, layerIdx) => {
                // Sort within layer to minimize wire crossings
                if (layerIdx > 0) {
                    nodeIds.sort((a, b) => {
                        const avgA = this.getAveragePredecessorY(a, internalConnections, modelNodes);
                        const avgB = this.getAveragePredecessorY(b, internalConnections, modelNodes);
                        return avgA - avgB;
                    });
                }

                let maxNodeWidthInLayer = 0;
                let currentY = startY;

                nodeIds.forEach(id => {
                    const node = modelNodes.find(n => n.id === id)!;
                    const w = this.getNodeEstimatedWidth(node);
                    const h = this.getNodeEstimatedHeight(node);
                    if (w > maxNodeWidthInLayer) maxNodeWidthInLayer = w;

                    node.x = currentX;
                    node.y = currentY;

                    currentY += h + nodeGap;
                });

                const layerHeight = currentY - startY - nodeGap;
                if (layerHeight > maxModelHeight) maxModelHeight = layerHeight;

                currentX += Math.max(maxNodeWidthInLayer, 180) + layerGap;
            });

            totalWidth = currentX - startX - layerGap;
        } else {
            // VERT layout
            const layerGap = 80;
            const nodeGap = 35;
            let currentY = startY;
            let maxModelWidth = 0;

            normalizedLayers.forEach((nodeIds) => {
                let maxNodeHeightInLayer = 0;
                let layerX = startX;

                nodeIds.forEach(id => {
                    const node = modelNodes.find(n => n.id === id)!;
                    const w = this.getNodeEstimatedWidth(node);
                    const h = this.getNodeEstimatedHeight(node);
                    if (h > maxNodeHeightInLayer) maxNodeHeightInLayer = h;

                    node.x = layerX;
                    node.y = currentY;

                    layerX += w + nodeGap;
                });

                const layerWidth = layerX - startX - nodeGap;
                if (layerWidth > maxModelWidth) maxModelWidth = layerWidth;

                currentY += Math.max(maxNodeHeightInLayer, 80) + layerGap;
            });

            totalWidth = maxModelWidth;
            maxModelHeight = currentY - startY - layerGap;
        }

        return { width: Math.max(totalWidth, 200), height: Math.max(maxModelHeight, 150) };
    }

    public tidyUpModel(modelId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;
        const model = this.stateManager.getAllModels().find(m => m.id === modelId);
        if (!model || model.nodes.length === 0) return;

        // Find existing top-left of this model
        let minX = Infinity;
        let minY = Infinity;
        model.nodes.forEach(n => {
            const stateNode = state.nodes.find(sn => sn.id === n.id);
            if (stateNode) {
                if (stateNode.x < minX) minX = stateNode.x;
                if (stateNode.y < minY) minY = stateNode.y;
            }
        });
        if (minX === Infinity || !isFinite(minX)) { minX = 60; minY = 60; }

        this.layoutModelNodes(model, state, minX, minY);
        this.portOffsets.clear();
        this.stateManager.pushState(state);
        this.render();
    }

    public autoArrange(targetModelId?: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        const models = this.stateManager.getWorkspaceModels();
        if (models.length === 0) return;

        if (targetModelId) {
            this.tidyUpModel(targetModelId);
            return;
        }

        if (models.length === 1) {
            this.layoutModelNodes(models[0], state, 60, 60);
            this.portOffsets.clear();
            this.stateManager.pushState(state);
            this.fitToView();
            return;
        }

        // Multi-model workspace arrangement:
        // First layout each model internally to calculate its bounding dimensions
        const modelDimensions = new Map<string, { width: number, height: number }>();
        models.forEach(m => {
            const dim = this.layoutModelNodes(m, state, 0, 0);
            modelDimensions.set(m.id, dim);
        });

        // Determine columns and rows
        const numModels = models.length;
        const numCols = numModels <= 2 ? numModels : (numModels <= 6 ? 2 : (numModels <= 12 ? 3 : 4));
        const numRows = Math.ceil(numModels / numCols);

        const colWidths: number[] = new Array(numCols).fill(0);
        const rowHeights: number[] = new Array(numRows).fill(0);
        const MARGIN_X = 140;
        const MARGIN_Y = 120;

        models.forEach((m, idx) => {
            const col = idx % numCols;
            const row = Math.floor(idx / numCols);
            const dim = modelDimensions.get(m.id) || { width: 350, height: 250 };
            colWidths[col] = Math.max(colWidths[col], dim.width);
            rowHeights[row] = Math.max(rowHeights[row], dim.height);
        });

        // Position each model cleanly in the grid
        models.forEach((m, idx) => {
            const col = idx % numCols;
            const row = Math.floor(idx / numCols);
            let startX = 60;
            for (let c = 0; c < col; c++) {
                startX += colWidths[c] + MARGIN_X;
            }
            let startY = 60;
            for (let r = 0; r < row; r++) {
                startY += rowHeights[r] + MARGIN_Y;
            }

            this.layoutModelNodes(m, state, startX, startY);
        });

        this.portOffsets.clear();
        this.stateManager.pushState(state);
        this.fitToView();
    }

    private saveViewportState(): void {
        if (this.viewportSaveTimeout) clearTimeout(this.viewportSaveTimeout);
        this.viewportSaveTimeout = setTimeout(() => {
            this.stateManager.updatePanelOptions(this.panelId, {
                zoom: this.zoom,
                panX: this.panX,
                panY: this.panY
            });
        }, 300);
    }

    public fitToView(): void {
        const state = this.stateManager.getCurrentState();
        if (!state || state.nodes.length === 0) {
            this.zoom = 1.0;
            this.panX = 0;
            this.panY = 0;
            this.updateTransform();
            return;
        }

        // Calculate bounding box of all nodes
        let minX = Infinity;
        let minY = Infinity;
        let maxX = -Infinity;
        let maxY = -Infinity;

        state.nodes.forEach(node => {
            const w = this.getNodeEstimatedWidth(node);
            const h = this.getNodeEstimatedHeight(node);
            if (node.x < minX) minX = node.x;
            if (node.y < minY) minY = node.y;
            if (node.x + w > maxX) maxX = node.x + w;
            if (node.y + h > maxY) maxY = node.y + h;
        });

        const modelW = maxX - minX;
        const modelH = maxY - minY;

        const viewRect = this.viewport.getBoundingClientRect();
        const viewW = viewRect.width || this.viewport.offsetWidth || 800;
        const viewH = viewRect.height || this.viewport.offsetHeight || 600;

        const padding = 40;
        const availW = viewW - padding * 2;
        const availH = viewH - padding * 2;

        let newZoom = 1.0;
        if (modelW > 0 && modelH > 0 && availW > 0 && availH > 0) {
            newZoom = Math.min(availW / modelW, availH / modelH);
        }
        
        // Clamp zoom level to the same bounds as onWheel
        this.zoom = Math.min(Math.max(newZoom, 0.2), 1.5);

        const modelCenterX = minX + modelW / 2;
        const modelCenterY = minY + modelH / 2;

        this.panX = viewW / 2 - modelCenterX * this.zoom;
        this.panY = viewH / 2 - modelCenterY * this.zoom;

        this.updateTransform();
        
        // Save immediately
        if (this.viewportSaveTimeout) clearTimeout(this.viewportSaveTimeout);
        this.stateManager.updatePanelOptions(this.panelId, {
            zoom: this.zoom,
            panX: this.panX,
            panY: this.panY
        });
    }

    private getAveragePredecessorY(nodeId: string, connections: Connection[], nodes: Node[]): number {
        const preds = connections.filter(c => c.toNode === nodeId).map(c => c.fromNode);
        if (preds.length === 0) return 0;
        const sumY = preds.reduce((sum, id) => {
            const n = nodes.find(node => node.id === id);
            return sum + (n ? n.y : 0);
        }, 0);
        return sumY / preds.length;
    }

    private getNodeEstimatedWidth(node: Node): number {
        const displayMode = node.displayMode || 'expanded';
        if (displayMode === 'compact') return 100;
        if (node.width !== undefined) return node.width;
        if (node.type === 'PrimitiveGeometry3D' && displayMode === 'expanded') {
            return 460;
        }
        if (node.type === 'STLGeometry' && displayMode === 'expanded') {
            const stlFile = node.parameters['stl_file'] || '';
            return Math.max(180, Math.ceil(stlFile.length * 6) + 65);
        }
        return 200;
    }

    private getNodeEstimatedHeight(node: Node): number {
        const displayMode = node.displayMode || 'expanded';
        if (displayMode === 'compact') return 40;
        if (node.height !== undefined) return node.height;

        let base = 30; // Header
        if (displayMode === 'normal') {
            if (node.type === 'TelemetryText') return 130;
            if (node.type === 'TelemetryGraph') return 150;
            if (node.type === 'TelemetryContour') return 300;
            if (node.type === 'Telemetry3DViewport') return 350;
            if (node.type === 'VirtualGauges') return 200;
            base += Math.max(node.inputs.length, node.outputs.length) * 20;
        } else if (displayMode === 'expanded') {
            if (node.type === 'PrimitiveGeometry3D') {
                return 280;
            }
            base += Object.keys(node.parameters).length * 25;
            if (node.type === 'TelemetryText') base += 100;
            if (node.type === 'TelemetryGraph') base += 120;
            if (node.type === 'TelemetryContour') base += 270;
            if (node.type === 'Telemetry3DViewport') base += 320;
            if (node.type === 'VirtualGauges') base += 250;
            base += Math.max(node.inputs.length, node.outputs.length) * 20;
        }
        return Math.max(base, 60);
    }

    private renderPrimitiveGeometryNodeCanvasEditor(node: Node, container: HTMLElement): void {
        container.style.overflow = 'visible';
        let form = container.querySelector('.node-params-form') as HTMLFormElement;
        
        // Save focus and cursor selection state
        const activeInput = document.activeElement as HTMLElement;
        const activeInputId = (activeInput && form && form.contains(activeInput)) ? activeInput.id : null;
        let selectionStart: number | null = null;
        let selectionEnd: number | null = null;
        if (activeInput instanceof HTMLInputElement && (activeInput.type === 'text' || activeInput.type === 'number')) {
            selectionStart = activeInput.selectionStart;
            selectionEnd = activeInput.selectionEnd;
        }

        if (!form) {
            form = document.createElement('form');
            form.className = 'node-params-form';
            form.style.padding = '6px';
            form.style.display = 'flex';
            form.style.flexDirection = 'column';
            form.style.gap = '6px';
            form.style.height = '100%';
            form.style.boxSizing = 'border-box';
            form.onsubmit = (e) => e.preventDefault();
            container.appendChild(form);
        } else {
            form.innerHTML = '';
        }

        form.addEventListener('mousedown', (e) => e.stopPropagation());

        const primitives = node.parameters.primitives || [];
        const voxelizationMethod = node.parameters.voxelization_method || 'watertight_floodfill';

        // Voxelization Method Dropdown
        const voxRow = document.createElement('div');
        voxRow.style.display = 'flex';
        voxRow.style.flexDirection = 'column';
        voxRow.style.gap = '2px';

        const voxLabel = document.createElement('label');
        voxLabel.style.fontSize = '9px';
        voxLabel.style.color = '#888';
        voxLabel.style.fontWeight = 'bold';
        voxLabel.textContent = 'VOXELIZATION METHOD';
        voxRow.appendChild(voxLabel);

        const voxSelect = this.createCustomDropdown(
            [
                { value: 'watertight_floodfill', label: 'Watertight Floodfill' },
                { value: 'watertight_raycast', label: 'Watertight Raycast' },
                { value: 'thin_shell', label: 'Thin Shell' },
                { value: 'winding_number', label: 'Winding Number' }
            ],
            voxelizationMethod,
            (newVal) => {
                this.stateManager.updateNodeParameters(node.id, { voxelization_method: newVal });
            },
            'voxelization_method'
        );
        voxRow.appendChild(voxSelect);
        form.appendChild(voxRow);

        // Active shape index
        let focusedIdx = this.focusedPrimitiveIndexMap.get(node.id) ?? 0;
        if (focusedIdx >= primitives.length) {
            focusedIdx = primitives.length - 1;
        }
        if (focusedIdx < 0) {
            focusedIdx = 0;
        }
        this.focusedPrimitiveIndexMap.set(node.id, focusedIdx);

        // Split Layout Container
        const splitContainer = document.createElement('div');
        splitContainer.style.display = 'flex';
        splitContainer.style.flex = '1';
        splitContainer.style.gap = '6px';
        splitContainer.style.minHeight = '0'; // Crucial for nested flex scrolling

        // --- Left Pane (List & Reordering) ---
        const leftPane = document.createElement('div');
        leftPane.style.width = '190px';
        leftPane.style.display = 'flex';
        leftPane.style.flexDirection = 'column';
        leftPane.style.gap = '4px';
        leftPane.style.minHeight = '0';

        const listContainer = document.createElement('div');
        listContainer.style.flex = '1';
        listContainer.style.overflowY = 'auto';
        listContainer.style.display = 'flex';
        listContainer.style.flexDirection = 'column';
        listContainer.style.gap = '3px';
        listContainer.style.border = '1px solid #333';
        listContainer.style.background = '#151515';
        listContainer.style.padding = '3px';
        listContainer.style.borderRadius = '4px';

        primitives.forEach((prim: any, idx: number) => {
            const item = document.createElement('div');
            item.style.background = idx === focusedIdx ? '#2d2d30' : '#1e1e1e';
            item.style.border = idx === focusedIdx ? '1px solid #007acc' : '1px solid #3c3c3c';
            item.style.borderRadius = '3px';
            item.style.padding = '2px 4px';
            item.style.display = 'flex';
            item.style.alignItems = 'center';
            item.style.gap = '4px';
            item.style.cursor = 'pointer';

            item.onclick = (e) => {
                this.focusedPrimitiveIndexMap.set(node.id, idx);
                this.renderPrimitiveGeometryNodeCanvasEditor(node, container);
            };

            // tiny reordering arrows
            const arrowsDiv = document.createElement('div');
            arrowsDiv.style.display = 'flex';
            arrowsDiv.style.flexDirection = 'column';
            arrowsDiv.style.alignItems = 'center';
            arrowsDiv.style.gap = '1px';

            const upArrow = document.createElement('button');
            upArrow.textContent = '▲';
            upArrow.style.padding = '0';
            upArrow.style.background = 'transparent';
            upArrow.style.color = idx > 0 ? '#aaa' : '#444';
            upArrow.style.border = 'none';
            upArrow.style.fontSize = '8px';
            upArrow.style.cursor = idx > 0 ? 'pointer' : 'default';
            upArrow.disabled = idx === 0;
            upArrow.onclick = (e) => {
                e.stopPropagation();
                const updated = [...primitives];
                const temp = updated[idx];
                updated[idx] = updated[idx - 1];
                updated[idx - 1] = temp;
                this.focusedPrimitiveIndexMap.set(node.id, idx - 1);
                this.stateManager.updateNodeParameters(node.id, { primitives: updated });
            };
            arrowsDiv.appendChild(upArrow);

            const downArrow = document.createElement('button');
            downArrow.textContent = '▼';
            downArrow.style.padding = '0';
            downArrow.style.background = 'transparent';
            downArrow.style.color = idx < primitives.length - 1 ? '#aaa' : '#444';
            downArrow.style.border = 'none';
            downArrow.style.fontSize = '8px';
            downArrow.style.cursor = idx < primitives.length - 1 ? 'pointer' : 'default';
            downArrow.disabled = idx === primitives.length - 1;
            downArrow.onclick = (e) => {
                e.stopPropagation();
                const updated = [...primitives];
                const temp = updated[idx];
                updated[idx] = updated[idx + 1];
                updated[idx + 1] = temp;
                this.focusedPrimitiveIndexMap.set(node.id, idx + 1);
                this.stateManager.updateNodeParameters(node.id, { primitives: updated });
            };
            arrowsDiv.appendChild(downArrow);
            item.appendChild(arrowsDiv);

            // Name Input
            const nameInput = document.createElement('input');
            nameInput.type = 'text';
            nameInput.id = `prim-name-${node.id}-${idx}`;
            nameInput.value = prim.name || `${prim.type.charAt(0).toUpperCase() + prim.type.slice(1)} ${idx + 1}`;
            nameInput.style.flex = '1';
            nameInput.style.minWidth = '0';
            nameInput.style.background = 'transparent';
            nameInput.style.color = '#fff';
            nameInput.style.border = 'none';
            nameInput.style.fontSize = '9px';
            nameInput.style.padding = '0';
            nameInput.onchange = (e) => {
                const updated = [...primitives];
                updated[idx] = { ...prim, name: nameInput.value };
                this.stateManager.updateNodeParameters(node.id, { primitives: updated });
            };
            nameInput.onclick = (e) => {
                e.stopPropagation();
                if (focusedIdx !== idx) {
                    this.focusedPrimitiveIndexMap.set(node.id, idx);
                    this.renderPrimitiveGeometryNodeCanvasEditor(node, container);
                }
            };
            nameInput.onmousedown = (e) => e.stopPropagation();
            nameInput.onkeydown = (e) => e.stopPropagation();
            item.appendChild(nameInput);

            // Subtractive toggle label
            const subLabel = document.createElement('label');
            subLabel.style.display = 'flex';
            subLabel.style.alignItems = 'center';
            subLabel.style.gap = '2px';
            subLabel.style.fontSize = '8px';
            subLabel.style.color = '#aaa';
            subLabel.style.cursor = 'pointer';
            subLabel.textContent = 'Sub';
            subLabel.onclick = (e) => e.stopPropagation();

            const subCheckbox = document.createElement('input');
            subCheckbox.type = 'checkbox';
            subCheckbox.id = `prim-sub-${node.id}-${idx}`;
            subCheckbox.checked = !!prim.subtractive;
            subCheckbox.style.margin = '0';
            subCheckbox.style.cursor = 'pointer';
            subCheckbox.onchange = () => {
                const updated = [...primitives];
                updated[idx] = { ...prim, subtractive: subCheckbox.checked };
                this.stateManager.updateNodeParameters(node.id, { primitives: updated });
            };
            subCheckbox.onclick = (e) => e.stopPropagation();
            subCheckbox.onmousedown = (e) => e.stopPropagation();
            subLabel.insertBefore(subCheckbox, subLabel.firstChild);
            item.appendChild(subLabel);

            // Delete button
            const delBtn = document.createElement('button');
            delBtn.innerHTML = '✕';
            delBtn.style.background = 'transparent';
            delBtn.style.border = 'none';
            delBtn.style.color = '#ef4444';
            delBtn.style.cursor = 'pointer';
            delBtn.style.fontSize = '9px';
            delBtn.style.padding = '0 2px';
            delBtn.onclick = (e) => {
                e.preventDefault();
                e.stopPropagation();
                const updated = primitives.filter((_: any, i: number) => i !== idx);
                this.stateManager.updateNodeParameters(node.id, { primitives: updated });
            };
            item.appendChild(delBtn);

            listContainer.appendChild(item);
        });

        if (primitives.length === 0) {
            const empty = document.createElement('div');
            empty.style.color = '#666';
            empty.style.fontSize = '9px';
            empty.style.textAlign = 'center';
            empty.style.padding = '20px 0';
            empty.textContent = 'No shapes. Add below.';
            listContainer.appendChild(empty);
        }
        leftPane.appendChild(listContainer);

        // Add Shape Buttons (Bottom of left pane)
        const addRow = document.createElement('div');
        addRow.style.display = 'flex';
        addRow.style.gap = '3px';

        const createAddBtn = (labelStr: string, shapeType: string, defaultParams: any) => {
            const btn = document.createElement('button');
            btn.textContent = `+ ${labelStr}`;
            btn.style.flex = '1';
            btn.style.padding = '2px 0';
            btn.style.fontSize = '8px';
            btn.style.background = '#333';
            btn.style.color = '#fff';
            btn.style.border = '1px solid #555';
            btn.style.cursor = 'pointer';
            btn.style.borderRadius = '3px';
            btn.onclick = (e) => {
                e.preventDefault();
                e.stopPropagation();
                const nameStr = `${shapeType.charAt(0).toUpperCase() + shapeType.slice(1)} ${primitives.length + 1}`;
                const updated = [...primitives, { type: shapeType, name: nameStr, subtractive: false, ...defaultParams }];
                this.focusedPrimitiveIndexMap.set(node.id, updated.length - 1);
                this.stateManager.updateNodeParameters(node.id, { primitives: updated });
            };
            return btn;
        };

        addRow.appendChild(createAddBtn('Cube', 'cuboid', { xmin: 0.0, xmax: 0.2, ymin: 0.0, ymax: 0.2, zmin: 0.0, zmax: 0.2, voxelization_method: 'use_node_default' }));
        addRow.appendChild(createAddBtn('Cyl', 'cylinder', { x: 0.5, y: 0.5, z: 0.5, radius: 0.1, length: 0.2, orientation: 'Z', voxelization_method: 'use_node_default' }));
        addRow.appendChild(createAddBtn('Wedge', 'wedge', { xmin: 0.0, xmax: 0.2, ymin: 0.0, ymax: 0.2, zmin: 0.0, zmax: 0.2, orientation: '+X', voxelization_method: 'use_node_default' }));
        leftPane.appendChild(addRow);
        splitContainer.appendChild(leftPane);

        // --- Right Pane (Properties of focused shape) ---
        const rightPane = document.createElement('div');
        rightPane.style.flex = '1';
        rightPane.style.display = 'flex';
        rightPane.style.flexDirection = 'column';
        rightPane.style.gap = '4px';
        rightPane.style.overflowY = 'auto';
        rightPane.style.border = '1px solid #333';
        rightPane.style.background = '#181818';
        rightPane.style.padding = '4px';
        rightPane.style.borderRadius = '4px';
        rightPane.style.minHeight = '0';

        const activePrim = primitives[focusedIdx];
        if (activePrim) {
            const title = document.createElement('div');
            title.style.fontSize = '9px';
            title.style.fontWeight = 'bold';
            title.style.color = '#569cd6';
            title.style.borderBottom = '1px solid #2d2d2d';
            title.style.paddingBottom = '2px';
            title.style.marginBottom = '4px';
            title.textContent = activePrim.name || `Shape #${focusedIdx + 1}`;
            rightPane.appendChild(title);

            const grid = document.createElement('div');
            grid.style.display = 'grid';
            grid.style.gridTemplateColumns = '1fr 1fr';
            grid.style.gap = '4px';

            const updatePrimVal = (key: string, val: any) => {
                const updated = [...primitives];
                updated[focusedIdx] = { ...activePrim, [key]: val };
                this.stateManager.updateNodeParameters(node.id, { primitives: updated });
            };

            Object.entries(activePrim).forEach(([key, value]) => {
                if (key === 'type' || key === 'name' || key === 'subtractive') return;

                const inputRow = document.createElement('div');
                inputRow.style.display = 'flex';
                inputRow.style.flexDirection = 'column';
                inputRow.style.gap = '1px';

                const label = document.createElement('span');
                label.style.fontSize = '8px';
                label.style.color = '#aaa';
                label.style.fontWeight = 'bold';
                label.textContent = key.toUpperCase();
                inputRow.appendChild(label);

                if (key === 'voxelization_method') {
                    const select = this.createCustomDropdown(
                        [
                            { value: 'use_node_default', label: 'Use Node Default' },
                            { value: 'watertight_floodfill', label: 'Watertight Floodfill' },
                            { value: 'watertight_raycast', label: 'Watertight Raycast' },
                            { value: 'thin_shell', label: 'Thin Shell' },
                            { value: 'winding_number', label: 'Winding Number' }
                        ],
                        String(value || 'use_node_default'),
                        (newVal) => {
                            updatePrimVal(key, newVal);
                        }
                    );
                    inputRow.appendChild(select);
                } else if (key === 'orientation') {
                    const select = document.createElement('select');
                    select.id = `prim-orient-${node.id}-${focusedIdx}`;
                    select.style.background = '#151515';
                    select.style.color = '#ccc';
                    select.style.border = '1px solid #444';
                    select.style.fontSize = '9px';
                    select.style.padding = '1px';

                    const opts = activePrim.type === 'cylinder' ? ['X', 'Y', 'Z'] : ['+X', '-X', '+Y', '-Y'];
                    let matched = false;
                    opts.forEach(o => {
                        const opt = document.createElement('option');
                        opt.value = o;
                        opt.text = o;
                        if (o === value) {
                            opt.selected = true;
                            matched = true;
                        }
                        select.appendChild(opt);
                    });
                    if (!matched && value) {
                        const customOpt = document.createElement('option');
                        customOpt.value = String(value);
                        customOpt.text = String(value);
                        customOpt.selected = true;
                        select.appendChild(customOpt);
                    }
                    select.onchange = () => {
                        updatePrimVal(key, select.value);
                    };
                    inputRow.appendChild(select);
                } else {
                    const input = document.createElement('input');
                    input.type = 'number';
                    input.id = `prim-prop-${node.id}-${focusedIdx}-${key}`;
                    input.step = 'any';
                    input.style.background = '#151515';
                    input.style.color = '#ccc';
                    input.style.border = '1px solid #444';
                    input.style.fontSize = '9px';
                    input.style.padding = '1px 2px';
                    input.value = String(value);
                    input.onchange = () => {
                        updatePrimVal(key, Number(input.value));
                    };
                    input.onmousedown = (e) => e.stopPropagation();
                    input.onkeydown = (e) => e.stopPropagation();
                    inputRow.appendChild(input);
                }
                grid.appendChild(inputRow);
            });

            rightPane.appendChild(grid);
        } else {
            const emptyLabel = document.createElement('div');
            emptyLabel.style.color = '#666';
            emptyLabel.style.fontSize = '9px';
            emptyLabel.style.textAlign = 'center';
            emptyLabel.style.padding = '40px 0';
            emptyLabel.textContent = 'Select a shape to view parameters.';
            rightPane.appendChild(emptyLabel);
        }
        splitContainer.appendChild(rightPane);

        form.appendChild(splitContainer);

        // Restore focus and cursor selection state
        if (activeInputId) {
            const el = form.querySelector(`#${activeInputId}`) as HTMLElement;
            if (el) {
                el.focus();
                if (el instanceof HTMLInputElement && selectionStart !== null && selectionEnd !== null) {
                    try {
                        el.setSelectionRange(selectionStart, selectionEnd);
                    } catch (e) {
                        // ignore if element type doesn't support selection range
                    }
                }
            }
        }
    }

    private renderVirtualGaugesContent(node: Node, container: HTMLElement): void {
        const state = this.stateManager.getCurrentState();
        const has2D = state?.nodes.some(n => isDomainMesh2DNode(n.type)) || false;
        const is3D = state?.nodes.some(n => isDomainMesh3DNode(n.type) || n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain') || false;
        const gauges = node.parameters?.gauges || [];

        const setupKeyInterceptors = (input: HTMLInputElement) => {
            input.onkeydown = (e) => {
                e.stopPropagation();
                if (e.key === 'Tab') {
                    this.tabbedFromId = input.id;
                    this.isTabbingForward = !e.shiftKey;
                    this.isTabbingBackward = e.shiftKey;
                } else if (e.key === 'Enter') {
                    this.pressedEnterOnId = input.id;
                    input.blur();
                }
            };
        };
        const ALL_CHANNELS = [
            { id: 0, param: 'qty_pressure',    label: 'Pressure (Pa)' },
            { id: 1, param: 'qty_density',     label: 'Density (kg/m³)' },
            { id: 2, param: 'qty_velocity',    label: 'Velocity (m/s)' },
            { id: 3, param: 'qty_energy',      label: 'Energy (J/kg)' },
            { id: 4, param: 'qty_reacted',     label: 'Reacted Fraction' },
            { id: 5, param: 'qty_unreacted',   label: 'Unreacted Fraction' },
            { id: 6, param: 'qty_air',         label: 'Air Fraction' },
            { id: 7, param: 'qty_overpressure',label: 'Overpressure (Pa)' },
            { id: 8, param: 'qty_impulse',     label: 'Impulse (Pa·s)' }
        ];

        const enabledChannels = ALL_CHANNELS.filter(ch => node.parameters?.[ch.param] !== false);
        const plottableChannels = enabledChannels.length > 0 ? enabledChannels : ALL_CHANNELS;
        let currentChannel = Number(node.parameters?.telemetry_channel ?? 0);
        if (plottableChannels.length > 0 && !plottableChannels.some(ch => ch.id === currentChannel)) {
            currentChannel = plottableChannels[0].id;
            setTimeout(() => {
                this.stateManager.updateNodeParametersInPlace(node.id, { telemetry_channel: currentChannel });
            }, 0);
        }

        // Ensure collapsible states are initialized in GraphRenderer maps
        if (!this.gaugesPanelOpen.has(node.id)) {
            this.gaugesPanelOpen.set(node.id, true);
        }
        if (!this.gaugesActiveTab.has(node.id)) {
            this.gaugesActiveTab.set(node.id, 'list');
        }

        let mainArea = container.querySelector('.gauges-main-area') as HTMLElement;
        let controlsPanel = container.querySelector('.gauges-controls-panel') as HTMLElement;
        let toggleBtn = container.querySelector('.gauges-toggle-btn') as HTMLElement;
        let splitter = container.querySelector('.gauges-panel-splitter') as HTMLElement;

        if (!mainArea || !controlsPanel || !toggleBtn) {
            container.innerHTML = '';
            container.style.flexDirection = 'row';
            container.style.display = 'flex';
            container.style.height = '100%';
            container.style.width = '100%';
            container.style.overflow = 'hidden';
            container.style.position = 'relative';

            mainArea = document.createElement('div');
            mainArea.className = 'gauges-main-area';
            mainArea.style.display = 'flex';
            mainArea.style.flexDirection = 'column';
            mainArea.style.flex = '1';
            mainArea.style.minWidth = '0';
            mainArea.style.height = '100%';
            mainArea.style.position = 'relative';
            container.appendChild(mainArea);

            controlsPanel = document.createElement('div');
            controlsPanel.className = 'gauges-controls-panel';
            controlsPanel.style.background = '#121214';
            controlsPanel.style.display = 'flex';
            controlsPanel.style.flexDirection = 'column';
            controlsPanel.style.height = '100%';
            controlsPanel.style.overflow = 'hidden';
            controlsPanel.style.flexShrink = '0';
            controlsPanel.style.transition = 'width 0.15s, padding 0.15s, border-left 0.15s';
            container.appendChild(controlsPanel);

            splitter = document.createElement('div');
            splitter.className = 'gauges-panel-splitter';
            container.insertBefore(splitter, controlsPanel);

            toggleBtn = document.createElement('button');
            toggleBtn.className = 'gauges-toggle-btn';
            toggleBtn.style.position = 'absolute';
            toggleBtn.style.top = '4px';
            toggleBtn.style.right = '4px';
            toggleBtn.style.zIndex = '110';
            toggleBtn.style.background = '#1e1e24';
            toggleBtn.style.color = '#ccc';
            toggleBtn.style.border = '1px solid #444';
            toggleBtn.style.borderRadius = '3px';
            toggleBtn.style.fontSize = '9px';
            toggleBtn.style.padding = '2px 6px';
            toggleBtn.style.cursor = 'pointer';
            toggleBtn.onmousedown = (e) => e.stopPropagation();
            mainArea.appendChild(toggleBtn);
        }

        if (splitter) {
            const newSplitter = splitter.cloneNode(true) as HTMLElement;
            splitter.parentNode?.replaceChild(newSplitter, splitter);
            splitter = newSplitter;
            splitter.onmousedown = (e) => e.stopPropagation();

            splitter.addEventListener('mousedown', (e) => {
                e.stopPropagation();
                e.preventDefault();
                const startX = e.clientX;
                const startW = controlsPanel.offsetWidth;
                controlsPanel.style.transition = 'none';

                const onMove = (me: MouseEvent) => {
                    const dx = (me.clientX - startX) / this.zoom;
                    const newW = Math.max(160, Math.min(600, startW - dx));
                    controlsPanel.style.width = `${newW}px`;
                    this.gaugesPanelWidth.set(node.id, newW);

                    const canvas = mainArea.querySelector('canvas') as HTMLCanvasElement;
                    if (canvas) {
                        canvas.width = canvas.clientWidth || 250;
                        canvas.height = canvas.clientHeight || 100;
                        const history = this.stateManager.getTelemetry(node.id);
                        if (history) {
                            this.drawGaugesChart(canvas, history, gauges, currentChannel, has2D, node.id);
                        }
                    }
                };

                const onUp = () => {
                    controlsPanel.style.transition = 'width 0.15s, padding 0.15s, border-left 0.15s';
                    window.removeEventListener('mousemove', onMove);
                    window.removeEventListener('mouseup', onUp);
                };

                window.addEventListener('mousemove', onMove);
                window.addEventListener('mouseup', onUp);
            });
        }

        // Apply open/collapsed state classes and sizes
        const panelOpen = this.gaugesPanelOpen.get(node.id) !== false;
        if (panelOpen) {
            const preferredW = this.gaugesPanelWidth.get(node.id) ?? 260;
            controlsPanel.style.width = `${preferredW}px`;
            controlsPanel.style.padding = '8px';
            controlsPanel.style.borderLeft = '1px solid #222';
            toggleBtn.textContent = '▶ Hide';
            if (splitter) splitter.style.display = 'block';
        } else {
            controlsPanel.style.width = '0px';
            controlsPanel.style.padding = '0px';
            controlsPanel.style.borderLeft = 'none';
            toggleBtn.textContent = '◀ Controls';
            if (splitter) splitter.style.display = 'none';
        }

        // Toggle panel click handler
        toggleBtn.onclick = (e) => {
            e.stopPropagation();
            const isOpen = this.gaugesPanelOpen.get(node.id) !== false;
            const nextOpen = !isOpen;
            this.gaugesPanelOpen.set(node.id, nextOpen);

            if (nextOpen) {
                const preferredW = this.gaugesPanelWidth.get(node.id) ?? 260;
                controlsPanel.style.width = `${preferredW}px`;
                controlsPanel.style.padding = '8px';
                controlsPanel.style.borderLeft = '1px solid #222';
                toggleBtn.textContent = '▶ Hide';
                if (splitter) splitter.style.display = 'block';
            } else {
                controlsPanel.style.width = '0px';
                controlsPanel.style.padding = '0px';
                controlsPanel.style.borderLeft = 'none';
                toggleBtn.textContent = '◀ Controls';
                if (splitter) splitter.style.display = 'none';
            }

            // Redraw chart canvas on layout transition
            const canvas = mainArea.querySelector('canvas') as HTMLCanvasElement;
            if (canvas) {
                canvas.width = canvas.clientWidth || 250;
                canvas.height = canvas.clientHeight || 100;
                const history = this.stateManager.getTelemetry(node.id);
                if (history) {
                    this.drawGaugesChart(canvas, history, gauges, currentChannel, has2D, node.id);
                }
            }
        };

        // 1. Rebuild Left Main Area (Chart Area) contents except the toggle button
        Array.from(mainArea.children).forEach(child => {
            if (child !== toggleBtn) mainArea.removeChild(child);
        });

        // Add Toolbar
        const toolbar = document.createElement('div');
        toolbar.style.display = 'flex';
        toolbar.style.gap = '6px';
        toolbar.style.alignItems = 'center';
        toolbar.style.padding = '4px 8px';
        toolbar.style.borderBottom = '1px solid #222';
        toolbar.style.background = '#1a1a1c';

        const outputLabel = document.createElement('span');
        outputLabel.textContent = 'Quantity:';
        outputLabel.style.fontSize = '9px';
        outputLabel.style.fontWeight = 'bold';
        outputLabel.style.color = '#888';
        toolbar.appendChild(outputLabel);

        const outputSelect = document.createElement('select');
        outputSelect.style.fontSize = '9px';
        outputSelect.style.background = '#222';
        outputSelect.style.color = '#ccc';
        outputSelect.style.border = '1px solid #444';
        outputSelect.style.padding = '1px 3px';
        outputSelect.style.borderRadius = '2px';

        plottableChannels.forEach((ch) => {
            const opt = document.createElement('option');
            opt.value = String(ch.id);
            opt.textContent = ch.label;
            if (ch.id === currentChannel) opt.selected = true;
            outputSelect.appendChild(opt);
        });
        outputSelect.onchange = () => {
            this.stateManager.updateNodeParameters(node.id, { telemetry_channel: Number(outputSelect.value) });
        };
        outputSelect.onmousedown = (e) => e.stopPropagation();
        toolbar.appendChild(outputSelect);
        mainArea.appendChild(toolbar);

        // Add Canvas Container & Canvas
        const canvasContainer = document.createElement('div');
        canvasContainer.className = 'gauges-canvas-container';
        canvasContainer.style.flex = '1';
        canvasContainer.style.position = 'relative';
        canvasContainer.style.minHeight = '0';
        canvasContainer.style.background = '#1e1e1e';
        canvasContainer.style.transition = 'outline 0.15s, box-shadow 0.15s';
        canvasContainer.style.borderRadius = '4px';
        if (this.focusedChartNodeId === node.id) {
            canvasContainer.style.outline = '2px solid #38bdf8';
            canvasContainer.style.outlineOffset = '-2px';
            canvasContainer.style.boxShadow = '0 0 8px rgba(56, 189, 248, 0.4)';
        } else {
            canvasContainer.style.outline = '';
            canvasContainer.style.boxShadow = '';
        }
        mainArea.appendChild(canvasContainer);

        const canvas = document.createElement('canvas');
        canvas.style.position = 'absolute';
        canvas.style.top = '0';
        canvas.style.left = '0';
        canvas.style.width = '100%';
        canvas.style.height = '100%';
        canvasContainer.appendChild(canvas);

        const getActiveGaugesBounds = () => {
            const history = this.stateManager.getTelemetry(node.id);
            let minVal = 0;
            let maxVal = 1;
            let timesLength = 0;
            const defaultMinX = 0;
            const defaultMaxX = history && history.times ? history.times.length - 1 || 1 : 1;
            
            const zoomedOrPanned = this.gaugesZoomedOrPanned.get(node.id) || false;
            const activeMinX = zoomedOrPanned ? (this.gaugesZoomMinX.get(node.id) ?? defaultMinX) : defaultMinX;
            const activeMaxX = zoomedOrPanned ? (this.gaugesZoomMaxX.get(node.id) ?? defaultMaxX) : defaultMaxX;

            if (history && history.times && history.times.length > 0 && history.values) {
                timesLength = history.times.length;
                let minV = Infinity;
                let maxV = -Infinity;
                let hasData = false;
                
                const startIdx = zoomedOrPanned ? Math.max(0, Math.floor(activeMinX)) : 0;
                const endIdx = zoomedOrPanned ? Math.min(timesLength - 1, Math.ceil(activeMaxX)) : timesLength - 1;

                gauges.filter((g: any) => g.plot !== false).forEach((g: any) => {
                    const gData = history.values[g.id];
                    if (gData && gData[currentChannel]) {
                        const arr = gData[currentChannel];
                        const limit = Math.min(arr.length - 1, endIdx);
                        for (let i = startIdx; i <= limit; i++) {
                            const v = arr[i];
                            if (isFinite(v)) {
                                if (v < minV) minV = v;
                                if (v > maxV) maxV = v;
                                hasData = true;
                            }
                        }
                    }
                });
                if (hasData) {
                    minVal = minV;
                    maxVal = maxV;
                }
            }
            
            return {
                minX: activeMinX,
                maxX: activeMaxX,
                minY: minVal,
                maxY: maxVal
            };
        };

        canvas.style.touchAction = 'none';

        canvas.addEventListener('pointerdown', (e) => {
            e.stopPropagation();
            
            if (this.focusedChartNodeId !== node.id) {
                if (this.focusedChartNodeId) {
                    const prevNodeEl = this.nodeElements.get(this.focusedChartNodeId);
                    if (prevNodeEl) {
                        const container = prevNodeEl.querySelector('.gauges-canvas-container');
                        if (container) {
                            (container as HTMLElement).style.outline = '';
                            (container as HTMLElement).style.boxShadow = '';
                        }
                    }
                }
                this.focusedChartNodeId = node.id;
                canvasContainer.style.outline = '2px solid #38bdf8';
                canvasContainer.style.outlineOffset = '-2px';
                canvasContainer.style.boxShadow = '0 0 8px rgba(56, 189, 248, 0.4)';
            }
            
            canvas.setPointerCapture(e.pointerId);
            const rect = canvas.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            
            this.gaugesIsDragging.set(node.id, true);
            this.gaugesDragStartX.set(node.id, mouseX);
            
            const active = getActiveGaugesBounds();
            this.gaugesDragStartMinX.set(node.id, active.minX);
            this.gaugesDragStartMaxX.set(node.id, active.maxX);
            
            e.preventDefault();
        });

        canvas.addEventListener('pointermove', (e) => {
            if (this.gaugesIsDragging.get(node.id) && canvas.hasPointerCapture(e.pointerId)) {
                e.stopPropagation();
                const rect = canvas.getBoundingClientRect();
                const mouseX = e.clientX - rect.left;
                
                const dxScreen = mouseX - (this.gaugesDragStartX.get(node.id) ?? 0);
                
                const paddingLeft = 50;
                const paddingRight = 10;
                const plotWidth = rect.width - paddingLeft - paddingRight;
                
                if (plotWidth > 0) {
                    const startMinX = this.gaugesDragStartMinX.get(node.id) ?? 0;
                    const startMaxX = this.gaugesDragStartMaxX.get(node.id) ?? 1.0;
                    const rangeX = startMaxX - startMinX;
                    const dx = (dxScreen / plotWidth) * rangeX;
                    
                    this.gaugesZoomMinX.set(node.id, startMinX - dx);
                    this.gaugesZoomMaxX.set(node.id, startMaxX - dx);
                    this.gaugesZoomedOrPanned.set(node.id, true);
                    
                    const history = this.stateManager.getTelemetry(node.id);
                    if (history) {
                        this.drawGaugesChart(canvas, history, gauges, currentChannel, has2D, node.id);
                    }
                }
            }
        });

        const releaseGaugesCapture = (e: PointerEvent) => {
            if (canvas.hasPointerCapture(e.pointerId)) {
                canvas.releasePointerCapture(e.pointerId);
                this.gaugesIsDragging.set(node.id, false);
            }
        };

        canvas.addEventListener('pointerup', releaseGaugesCapture);
        canvas.addEventListener('pointercancel', releaseGaugesCapture);

        canvas.addEventListener('wheel', (e) => {
            e.stopPropagation();
            if (this.focusedChartNodeId !== node.id) {
                return;
            }
            
            e.preventDefault();
            
            const rect = canvas.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            
            const paddingLeft = 50;
            const paddingRight = 10;
            const plotWidth = rect.width - paddingLeft - paddingRight;
            
            if (plotWidth <= 0) return;
            
            const active = getActiveGaugesBounds();
            const zoomFactor = e.deltaY > 0 ? 1.1 : 0.9;
            
            const pctX = (mouseX - paddingLeft) / plotWidth;
            const targetX = active.minX + pctX * (active.maxX - active.minX);
            const newRangeX = (active.maxX - active.minX) * zoomFactor;
            
            this.gaugesZoomMinX.set(node.id, targetX - pctX * newRangeX);
            this.gaugesZoomMaxX.set(node.id, this.gaugesZoomMinX.get(node.id)! + newRangeX);
            this.gaugesZoomedOrPanned.set(node.id, true);
            
            const history = this.stateManager.getTelemetry(node.id);
            if (history) {
                this.drawGaugesChart(canvas, history, gauges, currentChannel, has2D, node.id);
            }
        }, { passive: false });

        canvas.addEventListener('dblclick', (e) => {
            e.stopPropagation();
            this.gaugesZoomedOrPanned.set(node.id, false);
            const history = this.stateManager.getTelemetry(node.id);
            if (history) {
                this.drawGaugesChart(canvas, history, gauges, currentChannel, has2D, node.id);
            }
            e.preventDefault();
        });

        // 2. Rebuild Right Collapsible controlsPanel contents
        const oldScrollTop = (controlsPanel.querySelector('.gauges-panel-content') as HTMLElement)?.scrollTop || 0;
        controlsPanel.innerHTML = '';

        const activeTab = this.gaugesActiveTab.get(node.id) || 'list';

        // Tab headers
        const tabBar = document.createElement('div');
        tabBar.style.display = 'flex';
        tabBar.style.borderBottom = '1px solid #333';
        tabBar.style.marginBottom = '6px';
        tabBar.style.gap = '4px';

        const tabBtnList = document.createElement('button');
        tabBtnList.textContent = 'GAUGES';
        tabBtnList.style.padding = '4px 6px';
        tabBtnList.style.fontSize = '9px';
        tabBtnList.style.fontWeight = 'bold';
        tabBtnList.style.background = activeTab === 'list' ? '#1e1e1e' : 'transparent';
        tabBtnList.style.color = activeTab === 'list' ? '#38bdf8' : '#888';
        tabBtnList.style.border = 'none';
        tabBtnList.style.borderBottom = activeTab === 'list' ? '2px solid #38bdf8' : '2px solid transparent';
        tabBtnList.style.cursor = 'pointer';
        tabBtnList.style.flex = '1';
        tabBtnList.style.textAlign = 'center';
        tabBtnList.onmousedown = (e) => e.stopPropagation();
        tabBtnList.onclick = (e) => {
            e.stopPropagation();
            this.gaugesActiveTab.set(node.id, 'list');
            this.renderVirtualGaugesContent(node, container);
        };
        tabBar.appendChild(tabBtnList);

        const tabBtnSettings = document.createElement('button');
        tabBtnSettings.textContent = 'SETTINGS';
        tabBtnSettings.style.padding = '4px 6px';
        tabBtnSettings.style.fontSize = '9px';
        tabBtnSettings.style.fontWeight = 'bold';
        tabBtnSettings.style.background = activeTab === 'settings' ? '#1e1e1e' : 'transparent';
        tabBtnSettings.style.color = activeTab === 'settings' ? '#38bdf8' : '#888';
        tabBtnSettings.style.border = 'none';
        tabBtnSettings.style.borderBottom = activeTab === 'settings' ? '2px solid #38bdf8' : '2px solid transparent';
        tabBtnSettings.style.cursor = 'pointer';
        tabBtnSettings.style.flex = '1';
        tabBtnSettings.style.textAlign = 'center';
        tabBtnSettings.onmousedown = (e) => e.stopPropagation();
        tabBtnSettings.onclick = (e) => {
            e.stopPropagation();
            this.gaugesActiveTab.set(node.id, 'settings');
            this.renderVirtualGaugesContent(node, container);
        };
        tabBar.appendChild(tabBtnSettings);
        controlsPanel.appendChild(tabBar);

        // Tab Content Scroll Container
        const panelContent = document.createElement('div');
        panelContent.className = 'gauges-panel-content';
        panelContent.style.flex = '1';
        panelContent.style.overflowY = 'auto';
        panelContent.style.display = 'flex';
        panelContent.style.flexDirection = 'column';
        panelContent.style.gap = '8px';
        panelContent.style.minHeight = '0';
        controlsPanel.appendChild(panelContent);

        if (activeTab === 'list') {
            // Add/Clear Buttons Row
            const buttonsRow = document.createElement('div');
            buttonsRow.style.display = 'flex';
            buttonsRow.style.gap = '6px';

            const addBtn = document.createElement('button');
            addBtn.textContent = '+ Gauge';
            addBtn.style.flex = '1';
            addBtn.style.padding = '3px 6px';
            addBtn.style.fontSize = '9px';
            addBtn.style.fontWeight = 'bold';
            addBtn.style.background = '#38bdf8';
            addBtn.style.color = '#0f172a';
            addBtn.style.border = 'none';
            addBtn.style.borderRadius = '3px';
            addBtn.style.cursor = 'pointer';
            addBtn.onmousedown = (e) => e.stopPropagation();
            addBtn.onclick = () => {
                const nextIdx = gauges.length + 1;
                const newGauge = is3D 
                    ? { id: `G${nextIdx}`, x: 0.5, y: 0.5, z: 0.5, active: true, plot: true }
                    : { id: `G${nextIdx}`, r: 0.1, z: 0.0, active: true, plot: true };
                const newGauges = [...gauges, newGauge];
                this.stateManager.updateNodeParameters(node.id, { gauges: newGauges });
            };
            buttonsRow.appendChild(addBtn);

            const deleteSelBtn = document.createElement('button');
            deleteSelBtn.textContent = 'Delete Sel';
            deleteSelBtn.style.flex = '1.2';
            deleteSelBtn.style.padding = '3px 6px';
            deleteSelBtn.style.fontSize = '9px';
            deleteSelBtn.style.fontWeight = 'bold';
            deleteSelBtn.style.background = '#e11d48';
            deleteSelBtn.style.color = '#fff';
            deleteSelBtn.style.border = 'none';
            deleteSelBtn.style.borderRadius = '3px';
            deleteSelBtn.style.cursor = 'pointer';
            deleteSelBtn.onmousedown = (e) => e.stopPropagation();
            
            const selectedCount = gauges.filter((g: any) => g.plot !== false).length;
            if (selectedCount === 0) {
                deleteSelBtn.disabled = true;
                deleteSelBtn.style.opacity = '0.5';
                deleteSelBtn.style.cursor = 'not-allowed';
            }
            deleteSelBtn.onclick = () => {
                const remaining = gauges.filter((g: any) => g.plot === false);
                this.stateManager.updateNodeParameters(node.id, { gauges: remaining });
            };
            buttonsRow.appendChild(deleteSelBtn);

            const clearBtn = document.createElement('button');
            clearBtn.textContent = 'Clear';
            clearBtn.style.flex = '1';
            clearBtn.style.padding = '3px 6px';
            clearBtn.style.fontSize = '9px';
            clearBtn.style.fontWeight = 'bold';
            clearBtn.style.background = '#dc2626';
            clearBtn.style.color = '#fff';
            clearBtn.style.border = 'none';
            clearBtn.style.borderRadius = '3px';
            clearBtn.style.cursor = 'pointer';
            clearBtn.onmousedown = (e) => e.stopPropagation();
            clearBtn.onclick = () => {
                this.stateManager.updateNodeParameters(node.id, { gauges: [] });
            };
            buttonsRow.appendChild(clearBtn);
            panelContent.appendChild(buttonsRow);

            // Gauges table
            const listDiv = document.createElement('div');
            listDiv.style.border = '1px solid #333';
            listDiv.style.borderRadius = '3px';
            listDiv.style.background = '#181818';
            listDiv.style.minHeight = '40px';

            if (gauges.length === 0) {
                const empty = document.createElement('div');
                empty.style.padding = '8px';
                empty.style.fontSize = '9px';
                empty.style.color = '#666';
                empty.style.fontStyle = 'italic';
                empty.textContent = 'No gauges defined';
                listDiv.appendChild(empty);
            } else {
                const table = document.createElement('table');
                table.className = 'gauges-table';
                table.style.width = '100%';
                table.style.borderCollapse = 'collapse';
                table.style.fontSize = '9px';
                table.style.color = '#ccc';
                table.style.tableLayout = 'fixed';

                const thead = document.createElement('thead');
                thead.style.borderBottom = '1px solid #333';
                thead.style.background = '#1a1a1c';
                const headerTr = document.createElement('tr');
                const thSel = document.createElement('th');
                thSel.style.width = '24px';
                thSel.style.textAlign = 'center';
                const masterCheck = document.createElement('input');
                masterCheck.type = 'checkbox';
                const plottedCount = gauges.filter((g: any) => g.plot !== false).length;
                masterCheck.checked = gauges.length > 0 && plottedCount === gauges.length;
                masterCheck.indeterminate = plottedCount > 0 && plottedCount < gauges.length;
                masterCheck.onmousedown = (e) => e.stopPropagation();
                masterCheck.onchange = () => {
                    const checked = masterCheck.checked;
                    gauges.forEach((g: any) => { g.plot = checked; });
                    this.stateManager.updateNodeParametersInPlace(node.id, { gauges: [...gauges] });
                    this.render();
                };
                thSel.appendChild(masterCheck);
                headerTr.appendChild(thSel);

                if (is3D) {
                    headerTr.insertAdjacentHTML('beforeend', `
                        <th style="text-align:left;padding:2px 4px;width:40px;">ID</th>
                        <th style="text-align:left;padding:2px 4px;width:55px;">X</th>
                        <th style="text-align:left;padding:2px 4px;width:55px;">Y</th>
                        <th style="text-align:left;padding:2px 4px;width:55px;">Z</th>
                        <th style="width:20px;"></th>
                    `);
                } else {
                    headerTr.insertAdjacentHTML('beforeend', `
                        <th style="text-align:left;padding:2px 4px;width:40px;">ID</th>
                        <th style="text-align:left;padding:2px 4px;width:75px;">R</th>
                        ${has2D ? '<th style="text-align:left;padding:2px 4px;width:75px;">Z</th>' : ''}
                        <th style="width:20px;"></th>
                    `);
                }
                thead.appendChild(headerTr);
                table.appendChild(thead);

                const tbody = document.createElement('tbody');
                gauges.forEach((g: any, idx: number) => {
                    const tr = document.createElement('tr');
                    tr.style.borderBottom = '1px solid #222';

                    const tdSel = document.createElement('td');
                    tdSel.style.padding = '2px 4px';
                    tdSel.style.textAlign = 'center';
                    const check = document.createElement('input');
                    check.type = 'checkbox';
                    check.checked = g.plot !== false;
                    check.onmousedown = (e) => e.stopPropagation();
                    check.onchange = () => {
                        g.plot = check.checked;
                        this.stateManager.updateNodeParameters(node.id, { gauges: gauges });
                    };
                    tdSel.appendChild(check);
                    tr.appendChild(tdSel);

                    const tdId = document.createElement('td');
                    tdId.style.padding = '2px 4px';
                    const inputId = document.createElement('input');
                    inputId.type = 'text';
                    inputId.id = `gauge-input-${node.id}-${idx}-id`;
                    inputId.value = g.id || g.name || '';
                    inputId.style.width = '100%';
                    inputId.style.fontWeight = 'bold';
                    inputId.onmousedown = (e) => e.stopPropagation();
                    setupKeyInterceptors(inputId);
                    inputId.addEventListener('change', () => {
                        const val = inputId.value.trim();
                        if (val) {
                            g.id = val;
                            g.name = val;
                            this.stateManager.updateNodeParameters(node.id, { gauges: gauges });
                        } else {
                            inputId.value = g.id || g.name || '';
                        }
                    });
                    tdId.appendChild(inputId);
                    tr.appendChild(tdId);

                    if (is3D) {
                        const tdX = document.createElement('td');
                        tdX.style.padding = '2px 4px';
                        const inputX = document.createElement('input');
                        inputX.type = 'text';
                        inputX.id = `gauge-input-${node.id}-${idx}-x`;
                        inputX.inputMode = 'decimal';
                        inputX.value = String(g.x ?? 0.5);
                        inputX.style.width = '100%';
                        inputX.onmousedown = (e) => e.stopPropagation();
                        setupKeyInterceptors(inputX);
                        inputX.addEventListener('change', () => {
                            const val = Number(inputX.value);
                            if (!isNaN(val)) {
                                g.x = val;
                                this.stateManager.updateNodeParameters(node.id, { gauges: gauges });
                            }
                        });
                        tdX.appendChild(inputX);
                        tr.appendChild(tdX);

                        const tdY = document.createElement('td');
                        tdY.style.padding = '2px 4px';
                        const inputY = document.createElement('input');
                        inputY.type = 'text';
                        inputY.id = `gauge-input-${node.id}-${idx}-y`;
                        inputY.inputMode = 'decimal';
                        inputY.value = String(g.y ?? 0.5);
                        inputY.style.width = '100%';
                        inputY.onmousedown = (e) => e.stopPropagation();
                        setupKeyInterceptors(inputY);
                        inputY.addEventListener('change', () => {
                            const val = Number(inputY.value);
                            if (!isNaN(val)) {
                                g.y = val;
                                this.stateManager.updateNodeParameters(node.id, { gauges: gauges });
                            }
                        });
                        tdY.appendChild(inputY);
                        tr.appendChild(tdY);

                        const tdZ = document.createElement('td');
                        tdZ.style.padding = '2px 4px';
                        const inputZ = document.createElement('input');
                        inputZ.type = 'text';
                        inputZ.id = `gauge-input-${node.id}-${idx}-z`;
                        inputZ.inputMode = 'decimal';
                        inputZ.value = String(g.z ?? 0.5);
                        inputZ.style.width = '100%';
                        inputZ.onmousedown = (e) => e.stopPropagation();
                        setupKeyInterceptors(inputZ);
                        inputZ.addEventListener('change', () => {
                            const val = Number(inputZ.value);
                            if (!isNaN(val)) {
                                g.z = val;
                                this.stateManager.updateNodeParameters(node.id, { gauges: gauges });
                            }
                        });
                        tdZ.appendChild(inputZ);
                        tr.appendChild(tdZ);
                    } else {
                        const tdR = document.createElement('td');
                        tdR.style.padding = '2px 4px';
                        const inputR = document.createElement('input');
                        inputR.type = 'text';
                        inputR.id = `gauge-input-${node.id}-${idx}-r`;
                        inputR.inputMode = 'decimal';
                        inputR.value = String(g.r ?? 0.1);
                        inputR.style.width = '100%';
                        inputR.onmousedown = (e) => e.stopPropagation();
                        setupKeyInterceptors(inputR);
                        inputR.addEventListener('change', () => {
                            const val = Number(inputR.value);
                            if (!isNaN(val)) {
                                g.r = val;
                                this.stateManager.updateNodeParameters(node.id, { gauges: gauges });
                            }
                        });
                        tdR.appendChild(inputR);
                        tr.appendChild(tdR);

                        if (has2D) {
                            const tdZ = document.createElement('td');
                            tdZ.style.padding = '2px 4px';
                            const inputZ = document.createElement('input');
                            inputZ.type = 'text';
                            inputZ.id = `gauge-input-${node.id}-${idx}-z`;
                            inputZ.inputMode = 'decimal';
                            inputZ.value = String(g.z ?? 0.0);
                            inputZ.style.width = '100%';
                            inputZ.onmousedown = (e) => e.stopPropagation();
                            setupKeyInterceptors(inputZ);
                            inputZ.addEventListener('change', () => {
                                const val = Number(inputZ.value);
                                if (!isNaN(val)) {
                                    g.z = val;
                                    this.stateManager.updateNodeParameters(node.id, { gauges: gauges });
                                }
                            });
                            tdZ.appendChild(inputZ);
                            tr.appendChild(tdZ);
                        }
                    }

                    // Delete Button
                    const tdDel = document.createElement('td');
                    tdDel.style.padding = '2px 4px';
                    tdDel.style.textAlign = 'right';
                    const delBtn = document.createElement('button');
                    delBtn.textContent = '×';
                    delBtn.style.background = 'none';
                    delBtn.style.color = '#ef4444';
                    delBtn.style.border = 'none';
                    delBtn.style.cursor = 'pointer';
                    delBtn.style.fontWeight = 'bold';
                    delBtn.style.fontSize = '12px';
                    delBtn.style.padding = '0';
                    delBtn.onmousedown = (e) => e.stopPropagation();
                    delBtn.onclick = () => {
                        const updated = gauges.filter((_: any, i: number) => i !== idx);
                        this.stateManager.updateNodeParameters(node.id, { gauges: updated });
                    };
                    tdDel.appendChild(delBtn);
                    tr.appendChild(tdDel);

                    tbody.appendChild(tr);
                });
                table.appendChild(tbody);
                listDiv.appendChild(table);
            }
            panelContent.appendChild(listDiv);
        } else if (activeTab === 'settings') {
            const mkSection = (label: string) => {
                const hdr = document.createElement('div');
                hdr.style.fontSize = '9px';
                hdr.style.color = '#555';
                hdr.style.fontWeight = 'bold';
                hdr.style.letterSpacing = '0.08em';
                hdr.style.padding = '6px 0 2px';
                hdr.style.borderTop = '1px solid #2a2a2a';
                hdr.style.marginTop = '4px';
                hdr.textContent = label;
                panelContent.appendChild(hdr);
            };

            const mkRow = (labelText: string, el: HTMLElement) => {
                const wrap = document.createElement('div');
                wrap.style.display = 'flex';
                wrap.style.flexDirection = 'column';
                wrap.style.gap = '2px';
                wrap.style.marginBottom = '4px';
                const lbl = document.createElement('label');
                lbl.style.fontSize = '8px';
                lbl.style.color = '#666';
                lbl.textContent = labelText;
                wrap.appendChild(lbl);
                wrap.appendChild(el);
                return wrap;
            };

            const createCheckboxField = (key: string, value: boolean, labelText: string) => {
                const row = document.createElement('div');
                row.style.display = 'flex';
                row.style.alignItems = 'center';
                row.style.gap = '4px';
                row.style.padding = '1px 0';

                const cb = document.createElement('input');
                cb.type = 'checkbox';
                cb.checked = value;
                cb.style.cursor = 'pointer';
                cb.style.margin = '0';
                cb.onchange = () => {
                    this.stateManager.updateNodeParameters(node.id, { [key]: cb.checked });
                };
                cb.onmousedown = (e) => e.stopPropagation();

                const span = document.createElement('span');
                span.style.fontSize = '9px';
                span.style.color = '#ccc';
                span.style.cursor = 'pointer';
                span.textContent = labelText;
                span.onclick = () => {
                    cb.checked = !cb.checked;
                    cb.dispatchEvent(new Event('change'));
                };

                row.appendChild(cb);
                row.appendChild(span);
                return row;
            };

            const mkInput = (type: string, val: string | number, key: string, onChange: (v: string) => void): HTMLInputElement => {
                const inp = document.createElement('input');
                inp.type = type;
                if (type === 'number') inp.step = 'any';
                inp.value = String(val);
                inp.style.width = '100%';
                inp.style.fontSize = '9px';
                inp.style.background = '#1a1a1c';
                inp.style.color = '#ccc';
                inp.style.border = '1px solid #333';
                inp.style.padding = '1px 3px';
                inp.style.borderRadius = '2px';
                inp.style.boxSizing = 'border-box';
                inp.onchange = () => onChange(inp.value);
                inp.addEventListener('mousedown', e => e.stopPropagation());
                return inp;
            };

            // FORMAT
            mkSection('FORMAT');
            const formatGrid = document.createElement('div');
            formatGrid.style.display = 'grid';
            formatGrid.style.gridTemplateColumns = 'repeat(2, 1fr)';
            formatGrid.style.gap = '4px';
            formatGrid.appendChild(createCheckboxField('export_ascii', !!node.parameters?.export_ascii, 'ASCII'));
            formatGrid.appendChild(createCheckboxField('export_binary', !!node.parameters?.export_binary, 'Binary'));
            formatGrid.appendChild(createCheckboxField('export_hdf5', !!node.parameters?.export_hdf5, 'HDF5'));
            panelContent.appendChild(formatGrid);

            // CONFIG
            mkSection('CONFIG');
            const delimSel = document.createElement('select');
            delimSel.style.width = '100%';
            delimSel.style.background = '#1a1a1c';
            delimSel.style.color = '#ccc';
            delimSel.style.border = '1px solid #333';
            delimSel.style.borderRadius = '3px';
            delimSel.style.fontSize = '9px';
            delimSel.style.padding = '1px';
            delimSel.innerHTML = '<option value="Comma">Comma (,)</option><option value="Tab">Tab (\\t)</option><option value="Space">Space ( )</option>';
            const rawDelim = node.parameters?.ascii_delimiter;
            const normDelim = (rawDelim === 'Tab' || rawDelim === '\\t' || rawDelim === '\t')
                ? 'Tab'
                : ((rawDelim === 'Space' || rawDelim === ' ') ? 'Space' : 'Comma');
            delimSel.value = normDelim;
            delimSel.onchange = () => {
                this.stateManager.updateNodeParameters(node.id, { ascii_delimiter: delimSel.value });
            };
            delimSel.onmousedown = (e) => e.stopPropagation();
            panelContent.appendChild(mkRow('ASCII DELIMITER', delimSel));

            const precInput = mkInput('number', node.parameters?.ascii_precision ?? 6, 'ascii_precision', (v) => {
                this.stateManager.updateNodeParameters(node.id, { ascii_precision: Number(v) });
            });
            panelContent.appendChild(mkRow('ASCII PRECISION', precInput));

            panelContent.appendChild(createCheckboxField('include_header', node.parameters?.include_header !== false, 'Include Header'));

            const strideSel = document.createElement('select');
            strideSel.style.width = '100%';
            strideSel.style.background = '#1a1a1c';
            strideSel.style.color = '#ccc';
            strideSel.style.border = '1px solid #333';
            strideSel.style.borderRadius = '3px';
            strideSel.style.fontSize = '9px';
            strideSel.style.padding = '1px';
            
            const STRIDES = [
                { value: 1, label: 'Every step' },
                { value: 2, label: 'Every 2 steps' },
                { value: 5, label: 'Every 5 steps' },
                { value: 10, label: 'Every 10 steps' },
                { value: 20, label: 'Every 20 steps' },
                { value: 50, label: 'Every 50 steps' },
                { value: 100, label: 'Every 100 steps' }
            ];
            STRIDES.forEach(s => {
                const opt = document.createElement('option');
                opt.value = String(s.value);
                opt.textContent = s.label;
                if (Number(node.parameters?.plot_stride ?? 1) === s.value) opt.selected = true;
                strideSel.appendChild(opt);
            });
            strideSel.onchange = () => {
                this.stateManager.updateNodeParameters(node.id, { plot_stride: Number(strideSel.value) });
            };
            strideSel.onmousedown = (e) => e.stopPropagation();
            panelContent.appendChild(mkRow('PLOT STRIDE', strideSel));

            // FILE
            mkSection('FILE');
            const fileInput = mkInput('text', node.parameters?.custom_filename ?? '', 'custom_filename', (v) => {
                this.stateManager.updateNodeParameters(node.id, { custom_filename: v });
            });
            panelContent.appendChild(mkRow('FILENAME', fileInput));

            const dirWrap = document.createElement('div');
            dirWrap.style.display = 'flex';
            dirWrap.style.gap = '4px';
            dirWrap.style.alignItems = 'center';

            const applyGaugeDir = (folderPath: string) => {
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const resolved = resolveResourcePath(String(folderPath || '').trim(), owningModel?.filename);
                if (resolved.startsWith('/') || resolved.startsWith('~') || /^[A-Za-z]:[\\/]/.test(resolved)) {
                    recordRecentFolder(resolved, true);
                }
                if (dirInput instanceof HTMLInputElement) {
                    dirInput.value = folderPath;
                }
                this.stateManager.updateNodeParameters(node.id, { output_dir: folderPath });
            };

            const dirInput = mkInput('text', node.parameters?.output_dir ?? '', 'output_dir', (v) => {
                applyGaugeDir(String(v ?? ''));
            });
            dirInput.style.flex = '1';
            dirInput.style.minWidth = '0';
            dirWrap.appendChild(dirInput);

            const openGaugeDirBrowser = (initialOverride?: string) => {
                const owningModel = this.stateManager.getModelForNode(node.id) || this.stateManager.getActiveModel();
                const rawCurrent = String(node.parameters?.output_dir || '');
                const startPath = initialOverride !== undefined
                    ? initialOverride
                    : (rawCurrent ? resolveResourcePath(rawCurrent, owningModel?.filename) : '');
                const modal = new HostFileBrowserModal(
                    (window as any).networkManager,
                    {
                        title: 'Select Output Directory (Host)',
                        mode: 'save',
                        selectFolderOnly: true,
                        onSelect: (folderPath) => applyGaugeDir(folderPath)
                    }
                );
                modal.open(startPath);
            };

            const browseBtn = document.createElement('button');
            browseBtn.type = 'button';
            browseBtn.textContent = '...';
            browseBtn.title = 'Browse host output directory';
            browseBtn.style.padding = '1px 6px';
            browseBtn.style.fontSize = '9px';
            browseBtn.style.background = '#333';
            browseBtn.style.color = '#ccc';
            browseBtn.style.border = '1px solid #444';
            browseBtn.style.borderRadius = '3px';
            browseBtn.style.cursor = 'pointer';
            browseBtn.onmousedown = (e) => e.stopPropagation();
            browseBtn.onclick = (e) => {
                e.preventDefault();
                e.stopPropagation();
                openGaugeDirBrowser();
            };
            dirWrap.appendChild(browseBtn);

            const recentBtn = document.createElement('button');
            recentBtn.type = 'button';
            recentBtn.textContent = '🕒';
            recentBtn.title = 'Pick from Recent Folders';
            recentBtn.style.padding = '1px 4px';
            recentBtn.style.fontSize = '9px';
            recentBtn.style.background = '#2a2d2e';
            recentBtn.style.color = '#ccc';
            recentBtn.style.border = '1px solid #444';
            recentBtn.style.borderRadius = '3px';
            recentBtn.style.cursor = 'pointer';
            recentBtn.onmousedown = (e) => e.stopPropagation();
            recentBtn.onclick = (e) => {
                e.preventDefault();
                e.stopPropagation();
                showRecentFoldersQuickMenu(
                    recentBtn,
                    (folderPath) => applyGaugeDir(folderPath),
                    {
                        title: 'Set Output Folder',
                        onBrowseOther: () => openGaugeDirBrowser()
                    }
                );
            };
            dirWrap.appendChild(recentBtn);
            panelContent.appendChild(mkRow('OUTPUT DIR', dirWrap));

            // QUANTITIES
            mkSection('QUANTITIES');
            const qtyGrid = document.createElement('div');
            qtyGrid.style.display = 'grid';
            qtyGrid.style.gridTemplateColumns = 'repeat(2, 1fr)';
            qtyGrid.style.gap = '4px';
            qtyGrid.appendChild(createCheckboxField('qty_pressure', node.parameters?.qty_pressure !== false, 'Pressure'));
            qtyGrid.appendChild(createCheckboxField('qty_density', node.parameters?.qty_density !== false, 'Density'));
            qtyGrid.appendChild(createCheckboxField('qty_velocity', node.parameters?.qty_velocity !== false, 'Velocity'));
            qtyGrid.appendChild(createCheckboxField('qty_energy', node.parameters?.qty_energy !== false, 'Energy'));
            qtyGrid.appendChild(createCheckboxField('qty_reacted', node.parameters?.qty_reacted !== false, 'Reacted'));
            qtyGrid.appendChild(createCheckboxField('qty_unreacted', node.parameters?.qty_unreacted !== false, 'Unreacted'));
            qtyGrid.appendChild(createCheckboxField('qty_air', node.parameters?.qty_air !== false, 'Air'));
            qtyGrid.appendChild(createCheckboxField('qty_overpressure', node.parameters?.qty_overpressure !== false, 'Overpressure'));
            qtyGrid.appendChild(createCheckboxField('qty_impulse', node.parameters?.qty_impulse !== false, 'Impulse'));
            panelContent.appendChild(qtyGrid);
        }

        if (oldScrollTop > 0) {
            panelContent.scrollTop = oldScrollTop;
        }

        // Draw chart and automatically adjust layout and canvas resolution when resized
        const history = this.stateManager.getTelemetry(node.id);
        const ro = new ResizeObserver((entries) => {
            for (const entry of entries) {
                canvas.width = canvas.clientWidth || 250;
                canvas.height = canvas.clientHeight || 100;
                if (history) {
                    this.drawGaugesChart(canvas, history, gauges, currentChannel, has2D, node.id);
                }
            }
        });
        ro.observe(canvasContainer);

        // Restore focus if we tabbed or pressed enter
        if (activeTab === 'list') {
            const table = container.querySelector('table') as HTMLTableElement;
            if (table) {
                const inputs = Array.from(table.querySelectorAll('input[type="text"]')) as HTMLInputElement[];
                if (this.tabbedFromId) {
                    const idx = inputs.findIndex(inp => inp.id === this.tabbedFromId);
                    if (idx !== -1) {
                        if (this.isTabbingForward && idx < inputs.length - 1) {
                            inputs[idx + 1].focus();
                            inputs[idx + 1].select();
                        } else if (this.isTabbingBackward && idx > 0) {
                            inputs[idx - 1].focus();
                            inputs[idx - 1].select();
                        }
                    }
                    this.tabbedFromId = null;
                    this.isTabbingForward = false;
                    this.isTabbingBackward = false;
                } else if (this.pressedEnterOnId) {
                    const idx = inputs.findIndex(inp => inp.id === this.pressedEnterOnId);
                    if (idx !== -1) {
                        inputs[idx].focus();
                        inputs[idx].select();
                    }
                    this.pressedEnterOnId = null;
                }
            }
        }
    }

    private drawGaugesChart(canvas: HTMLCanvasElement, history: any, gauges: any[], channel: number, has2D: boolean, nodeId: string): void {
        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        if (canvas.width <= 0 || canvas.height <= 0) {
            canvas.width = canvas.clientWidth || 300;
            canvas.height = canvas.clientHeight || 160;
        }

        const width = canvas.width;
        const height = canvas.height;

        ctx.clearRect(0, 0, width, height);

        if (history && (history.gauges_history || Array.isArray(history)) && (!history.times || !history.values)) {
            history = this.stateManager.normalizeGaugesTelemetry(history);
        }

        // If no data
        if (!history || !history.times || history.times.length === 0 || gauges.length === 0) {
            ctx.fillStyle = '#666';
            ctx.font = '10px sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText('Waiting for telemetry...', width / 2, height / 2);
            return;
        }

        const times = history.times;
        const values = history.values; // Record<gaugeId, Record<channelIdx, number[]>>

        const defaultMinX = 0;
        const defaultMaxX = times.length - 1 || 1;

        let activeMinX = defaultMinX;
        let activeMaxX = defaultMaxX;

        const zoomedOrPanned = this.gaugesZoomedOrPanned.get(nodeId) || false;
        if (zoomedOrPanned) {
            activeMinX = this.gaugesZoomMinX.get(nodeId) ?? defaultMinX;
            activeMaxX = this.gaugesZoomMaxX.get(nodeId) ?? defaultMaxX;
        } else {
            this.gaugesZoomMinX.set(nodeId, defaultMinX);
            this.gaugesZoomMaxX.set(nodeId, defaultMaxX);
        }

        // Find min/max values for scaling over visible range
        let minVal = Infinity;
        let maxVal = -Infinity;
        let hasData = false;

        const startIdx = zoomedOrPanned ? Math.max(0, Math.floor(activeMinX)) : 0;
        const endIdx = zoomedOrPanned ? Math.min(times.length - 1, Math.ceil(activeMaxX)) : times.length - 1;

        gauges.filter(g => g.plot !== false).forEach((g, gIdx) => {
            const gData = values[g.id] || values[g.name] || (g.id ? values[g.id.toUpperCase()] : undefined) || (g.id ? values[g.id.toLowerCase()] : undefined) || values[gIdx] || values[String(gIdx)] || values['G' + (gIdx + 1)] || values['g' + (gIdx + 1)];
            if (gData && gData[channel]) {
                const arr = gData[channel];
                const limit = Math.min(arr.length - 1, endIdx);
                for (let i = startIdx; i <= limit; i++) {
                    const v = arr[i];
                    if (isFinite(v)) {
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                        hasData = true;
                    }
                }
            }
        });

        if (!hasData) {
            ctx.fillStyle = '#666';
            ctx.font = '10px sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText('No gauge data for selected channel', width / 2, height / 2);
            return;
        }

        const paddingLeft = 50;
        const paddingRight = 10;
        const paddingTop = 15;
        const paddingBottom = 25;
        const plotWidth = width - paddingLeft - paddingRight;
        const plotHeight = height - paddingTop - paddingBottom;

        let activeMinY = minVal;
        let activeMaxY = maxVal;
        if (activeMinY === activeMaxY) {
            activeMinY -= 1.0;
            activeMaxY += 1.0;
        } else {
            const yRange = activeMaxY - activeMinY;
            activeMinY -= yRange * 0.05;
            activeMaxY += yRange * 0.05;
        }

        const activeRangeY = activeMaxY - activeMinY || 1;

        // Draw grid/bounds labels
        ctx.strokeStyle = '#333';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(paddingLeft, paddingTop);
        ctx.lineTo(paddingLeft, height - paddingBottom);
        ctx.lineTo(width - paddingRight, height - paddingBottom);
        ctx.stroke();

        ctx.fillStyle = '#888';
        ctx.font = '8px monospace';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';

        const numTicksY = 4;
        for (let i = 0; i < numTicksY; i++) {
            const pct = i / (numTicksY - 1);
            const val = activeMinY + pct * activeRangeY;
            const y = height - paddingBottom - pct * plotHeight;
            
            ctx.strokeStyle = '#333';
            ctx.beginPath();
            ctx.moveTo(paddingLeft - 4, y);
            ctx.lineTo(paddingLeft, y);
            ctx.stroke();
            
            ctx.fillText(val.toExponential(1), paddingLeft - 4, y);
        }

        // Display start and end times at the bottom of the chart
        const getTimeAtIndex = (idx: number) => {
            if (!times || times.length === 0) return 0;
            const low = Math.max(0, Math.min(times.length - 1, Math.floor(idx)));
            const high = Math.max(0, Math.min(times.length - 1, Math.ceil(idx)));
            if (low === high) return times[low];
            const frac = idx - low;
            return times[low] * (1 - frac) + times[high] * frac;
        };

        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        const numTicksX = 4;
        const activeRangeX = activeMaxX - activeMinX || 1;
        for (let i = 0; i < numTicksX; i++) {
            const pct = i / (numTicksX - 1);
            const idx = activeMinX + pct * activeRangeX;
            const tVal = getTimeAtIndex(idx);
            const x = paddingLeft + pct * plotWidth;
            
            ctx.strokeStyle = '#333';
            ctx.beginPath();
            ctx.moveTo(x, height - paddingBottom);
            ctx.lineTo(x, height - paddingBottom + 4);
            ctx.stroke();
            
            ctx.fillText(`t=${tVal.toFixed(4)}s`, x, height - paddingBottom + 2);
        }

        ctx.save();
        ctx.beginPath();
        ctx.rect(paddingLeft, paddingTop, plotWidth, plotHeight);
        ctx.clip();

        // Draw curves
        const colors = ['#38bdf8', '#fb7185', '#34d399', '#fbbf24', '#a78bfa', '#2dd4bf'];
        gauges.filter(g => g.plot !== false).forEach((g, gIdx) => {
            const gData = values[g.id] || values[g.name] || (g.id ? values[g.id.toUpperCase()] : undefined) || (g.id ? values[g.id.toLowerCase()] : undefined) || values[gIdx] || values[String(gIdx)] || values['G' + (gIdx + 1)] || values['g' + (gIdx + 1)];
            if (gData && gData[channel]) {
                const arr = gData[channel];
                ctx.strokeStyle = colors[gIdx % colors.length];
                ctx.lineWidth = 1.5;
                ctx.beginPath();

                let first = true;
                arr.forEach((v: number, i: number) => {
                    if (i >= times.length) return;
                    const x = paddingLeft + ((i - activeMinX) / (activeMaxX - activeMinX || 1)) * plotWidth;
                    const y = height - paddingBottom - ((v - activeMinY) / activeRangeY) * plotHeight;
                    if (first) {
                        ctx.moveTo(x, y);
                        first = false;
                    } else {
                        ctx.lineTo(x, y);
                    }
                });
                ctx.stroke();
            }
        });

        ctx.restore();
    }

    private formatRangeValue(val: number): string {
        if (Math.abs(val) < 1e-3 || Math.abs(val) > 1e6) {
            return val.toExponential(4);
        }
        return val.toFixed(1);
    }

    private syncSliceConfig(node: Node, slices: any[]) {
        const worker = this.nodeWorkers.get(node.id);
        if (worker) {
            worker.postMessage({
                type: 'setConfig',
                data: {
                    slices: slices,
                    focusedSliceIndex: node.parameters?.focusedSliceIndex ?? 0,
                    quantityRanges: node.parameters?.quantity_ranges || {}
                }
            });
        }
        
        const net = (window as any).networkManager;
        if (net && net.isConnected()) {
            let targetModelId = node.id;
            const models = this.stateManager.getAppState().models;
            for (const [mid, m] of Object.entries(models)) {
                if (m.nodes.some(n => n.id === node.id)) {
                    targetModelId = mid;
                    break;
                }
            }
            const currentRate = Number(node.parameters?.refresh_rate ?? 2.0);
            net.send({ command: "VIEW3D_CONFIG", modelId: targetModelId, slices, refresh_rate: currentRate });
        }
    }

    public setSTLGeometry(nodeId: string, vertices: Float32Array | null, meshId: string = 'default'): void {
        const vp = this.viewport3Ds.get(nodeId);
        if (vp) {
            vp.setSTLGeometry(vertices, undefined, meshId);
        }
    }

    public setObstaclesGeometry(nodeId: string, vertices: Float32Array | null, cells: Int32Array | null, meshId: string = 'default'): void {
        const vp = this.viewport3Ds.get(nodeId);
        if (vp) {
            vp.setObstaclesGeometry(vertices, cells, undefined, meshId);
        }
    }

    private syncMaterialConnection(nodeId: string, matId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === nodeId && c.toPort === 'material') &&
            !(c.fromNode === nodeId && c.fromPort === 'material')
        );

        if (matId) {
            const matNode = state.nodes.find(n => n.id === matId);
            if (matNode) {
                state.connections.push({
                    fromNode: matId,
                    fromPort: 'out',
                    toNode: nodeId,
                    toPort: 'material'
                });
            }
        }

        const targetNodeInState = state.nodes.find(n => n.id === nodeId);
        if (targetNodeInState) {
            if (!targetNodeInState.parameters) targetNodeInState.parameters = {};
            targetNodeInState.parameters['material'] = matId;
        }

        const targetModel = this.stateManager.getModelForNode(nodeId) || this.stateManager.getActiveModel();
        if (targetModel) {
            const modelNode = targetModel.nodes.find(n => n.id === nodeId);
            if (modelNode) {
                if (!modelNode.parameters) modelNode.parameters = {};
                modelNode.parameters['material'] = matId;
            }
            this.stateManager.setModelStatus(targetModel.id, 'UNINITIALIZED');
        }
        this.stateManager.updateNodeParametersInPlace(nodeId, { material: matId });
        this.stateManager.pushState(state);
        this.render();
    }

    private syncTargetDomainConnection(nodeId: string, nodeType: string, targetSolverId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        const isCharge = nodeType.startsWith('Charge');
        const targetPort = isCharge ? 'charge' : 'detonator';

        state.connections = state.connections.filter(c => 
            !(c.fromNode === nodeId && (c.toPort === 'charge' || c.toPort === 'explosive' || c.toPort === 'detonator' || c.toPort === 'trigger'))
        );

        if (targetSolverId) {
            state.connections.push({
                fromNode: nodeId,
                fromPort: targetPort,
                toNode: targetSolverId,
                toPort: targetPort
            });
        }

        const owningModel = this.stateManager.getModelForNode(nodeId) || this.stateManager.getActiveModel();
        if (owningModel) {
            this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
        this.render();
    }

    private syncAirConnection(solverId: string, matId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === solverId && c.toPort === 'air') &&
            !(c.fromNode === solverId && c.fromPort === 'air')
        );

        if (matId) {
            state.connections.push({
                fromNode: matId,
                fromPort: 'air',
                toNode: solverId,
                toPort: 'air'
            });
        }

        const owningModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (owningModel) {
            this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
        this.render();
    }

    private syncExplosiveChargeConnection(solverId: string, chargeId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.toNode === solverId && (c.toPort === 'charge' || c.toPort === 'explosive'))
        );

        if (chargeId) {
            state.connections.push({
                fromNode: chargeId,
                fromPort: 'charge',
                toNode: solverId,
                toPort: 'charge'
            });
        }

        const owningModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (owningModel) {
            this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
        this.render();
    }

    private syncAmbientAirTargetConnection(matId: string, solverId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c => 
            !(c.fromNode === matId && c.toPort === 'air') &&
            !(c.toNode === matId && c.fromPort === 'air')
        );

        if (solverId) {
            state.connections.push({
                fromNode: matId,
                fromPort: 'air',
                toNode: solverId,
                toPort: 'air'
            });
        }

        const owningModel = this.stateManager.getModelForNode(matId) || this.stateManager.getActiveModel();
        if (owningModel) {
            this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
        this.render();
    }

    private syncWaterConnection(solverId: string, matId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c =>
            !(c.toNode === solverId && (c.toPort === 'water' || c.toPort === 'fluid')) &&
            !(c.fromNode === solverId && (c.fromPort === 'water' || c.fromPort === 'fluid'))
        );

        if (matId) {
            state.connections.push({
                fromNode: matId,
                fromPort: 'out',
                toNode: solverId,
                toPort: 'water'
            });
        }

        const owningModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (owningModel) {
            this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
        this.render();
    }

    private syncSeabedConnection(solverId: string, matId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c =>
            !(c.toNode === solverId && (c.toPort === 'seabed' || c.toPort === 'soil')) &&
            !(c.fromNode === solverId && (c.fromPort === 'seabed' || c.fromPort === 'soil'))
        );

        if (matId) {
            state.connections.push({
                fromNode: matId,
                fromPort: 'out',
                toNode: solverId,
                toPort: 'seabed'
            });
        }

        const owningModel = this.stateManager.getModelForNode(solverId) || this.stateManager.getActiveModel();
        if (owningModel) {
            this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
        this.render();
    }

    private syncDetonatorConnection(chargeId: string, detId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c =>
            !(c.toNode === chargeId && (c.toPort === 'detonator' || c.toPort === 'trigger'))
        );

        if (detId) {
            state.connections.push({
                fromNode: detId,
                fromPort: 'detonator',
                toNode: chargeId,
                toPort: 'detonator'
            });
        }

        const owningModel = this.stateManager.getModelForNode(chargeId) || this.stateManager.getActiveModel();
        if (owningModel) {
            this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
        this.render();
    }

    private syncWaterTargetConnection(matId: string, solverId: string): void {
        const state = this.stateManager.getCurrentState();
        if (!state) return;

        state.connections = state.connections.filter(c =>
            !(c.fromNode === matId && (c.toPort === 'water' || c.toPort === 'fluid')) &&
            !(c.toNode === matId && (c.fromPort === 'water' || c.fromPort === 'fluid'))
        );

        if (solverId) {
            state.connections.push({
                fromNode: matId,
                fromPort: 'out',
                toNode: solverId,
                toPort: 'water'
            });
        }

        const owningModel = this.stateManager.getModelForNode(matId) || this.stateManager.getActiveModel();
        if (owningModel) {
            this.stateManager.setModelStatus(owningModel.id, 'UNINITIALIZED');
        }
        this.stateManager.pushState(state);
        this.render();
    }

    private validateGraph(state: SimulationState): {
        nodeStatus: Record<string, { state: 'error' | 'warning' | 'valid'; messages: string[] }>;
        flawedConnections: Map<string, string>;
    } {
        return validateSimulationState(state);
    }
}

