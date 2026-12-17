import { STAGE_THEMES, type Node, type Model, type PanelType, type StageThemeId, isDomainMesh3DNode, isDomainMesh2DNode, isParticleDomain3DNode, isParticleObject3DNode, isModelSphContext } from './types.js';
import { StateManager, resolveSliceDomainBounds, canonicalizeQuantity, DEFAULT_QUANTITY_RANGES, resolveResourcePath, getSliceAxisLabel, getLSDynaDeckMeta, resolveMPMCounts } from './state-manager.js';
import { computeSPHAutoFitBounds3D, resolveSPHPreviewCellSize, resolveParticlePpc, resolveParticleDistribution } from './particle-seeding.js';
import {
    COLORMAP_OPTIONS,
    CONTOUR_BAND_PRESETS,
    type QuantityContourStyle,
    normalizeColormapId,
    getColormapLabel,
    getQuantityStyle,
    buildAllQuantityStylesMap,
    applyQuantityStyleUpdate,
    syncLegacyParamsToQuantityStyles,
    buildColormapCSSGradient
} from './contour-style.js';

function getFocusedQuantityAndRange(vpNode: any): { quantity: string, min: number, max: number } {
    const params = vpNode?.parameters || {};
    const slices = params.slices || [];
    const focusedIdx = params.focusedSliceIndex ?? 0;
    const slice = slices[focusedIdx] || slices[0] || { quantities: ['pressure'] };
    const rawQty = slice.quantities?.[0] || 'pressure';
    const qty = canonicalizeQuantity(rawQty);
    const style = getQuantityStyle(params, qty);
    return { quantity: qty, min: style.minVal, max: style.maxVal };
}

import type { DiscoveredFEMPart } from './viewport/ViewportTypes.js';
import { sampleColormapRGB, getColormapCssGradient } from './viewport/ColormapUtils.js';

export type { DiscoveredFEMPart };

function isMarineHarbourMPMActive(harbourNode: any): boolean {
    if (!harbourNode || harbourNode.type !== 'MarineHarbourDomain') return false;
    const waterMode = String(harbourNode.parameters?.water_discretization_mode || 'Spherical_MPM_Sleeve');
    const isPureWater = (waterMode === 'Pure_FV' || waterMode === 'Pure FV' || waterMode === 'LPTP_Phase_Tracking_Sleeve' || waterMode === 'Full_Column_LPTP_Cylinder');
    const bedType = String(harbourNode.parameters?.seabed_mesh_type || 'Hybrid_MPM_Crater_FEM_FarField');
    const hasWaterMPM = !isPureWater && (Number(harbourNode.parameters?.nearfield_sleeve_radius ?? 2.5) > 0);
    const hasBedMPM = (bedType !== 'Pure_FV' && bedType !== 'Pure FV' && bedType !== 'Pure_Hex8_FEM' && bedType !== 'Pure Hex8 FEM');
    return hasWaterMPM || hasBedMPM;
}

export class Telemetry3DViewport {
    private container: HTMLElement;
    private canvas: HTMLCanvasElement;
    private worker: Worker;
    private stateManager: StateManager;
    private panelId: string;
    private stateListener: () => void;
    private netCallback: ((data: string | ArrayBuffer) => void) | null = null;
    private openListener: (() => void) | null = null;
    private currentSTLPath: string | null = null;
    private currentGeometryHash: string | null = null;
    private cachedSTLs: Map<string, { vertices: Float32Array | null, flags?: Float32Array | null }> = new Map();
    private stlGeometryHashes: Map<string, string> = new Map();
    /** Signature of the last STL transform set pushed to the worker (forces re-push when live state differs). */
    private lastSTLTransformsSig: string = '';
    private hadSTLGeometry: boolean = false;
    /** Last seen model status; used to drop cached STL meshes whenever the model is (re)initialized so edited files on disk are re-read. */
    private lastSTLStatusSeen: string = '';
    private lastTelemetryGridKey: string = '';
    private debugOverlay: HTMLElement | null = null;
    private hasTelemetryGrid = false;
    private overlayCanvas: HTMLCanvasElement | null = null;
    private latestFrameData: any = null;
    private activeThemeId: StageThemeId = 'studio-slate';
    private themeChangeListener: ((e: any) => void) | null = null;

    // Overlay Elements
    private topControlsBar: HTMLElement | null = null;
    private activeDrawerTab: 'parts' | 'matrix' | 'colorbars' | 'view' = 'parts';
    private controlsOverlay: HTMLElement | null = null;
    private floatOpenBtn: HTMLElement | null = null;
    private bottomViewDock: HTMLElement | null = null;
    private sliceListContainer: HTMLElement | null = null;
    private staticListContainer: HTMLElement | null = null;
    private expandedSliceIndices = new Set<number>();
    private needsSlicesRebuild = true;
    private isOpen = false;
    private latestSliceRanges: { min: number, max: number }[] = [];
    private latestEmpiricalRange: { min: number, max: number } | null = null;
    private latestMPMRange: { min: number, max: number } | null = null;
    private latestFEMRange: { min: number, max: number } | null = null;
    private latestBeamRange: { min: number, max: number } | null = null;
    private latestSTLRange: { min: number, max: number } | null = null;
    private latestObstaclesRange: { min: number, max: number } | null = null;
    private latestEmpiricalSpacing: number = 0;
    private latestQuantityRanges: Record<string, [number, number]> = {};
    private colorbarUpdateRafId: number | null = null;
    private _lastSliceKey: string = '';
    private _updatingSlices: boolean = false;

    // Colorbar Overlay Container
    private colorbarContainer: HTMLElement | null = null;
    private usePerspective: boolean = true;
    private isWorkerBusy: boolean = false;
    private pendingFrames: Map<number, { buffer: ArrayBuffer, modelId?: string }> = new Map();
    private workerTimer: any = null;

    private viewTypeSuffix: string;
    private viewportNodeId: string | null = null;
    private virtualNodes: Record<string, any> = {};
    private modelStatusListener: ((modelId: string, status: any) => void) | null = null;
    private resizeObserver: ResizeObserver | null = null;
    private windowResizeHandler: (() => void) | null = null;
    private cachedSTL: { vertices: Float32Array | null, meshId: string } | null = null;
    private cachedObstacles: { vertices: Float32Array | null, cells: Int32Array | null, meshId: string } | null = null;
    private syncControlsScheduled: boolean = false;
    private syncControlsPendingWorker: boolean = false;
    private pendingWorkerConfig: Record<string, any> | null = null;

    private queueWorkerConfig(data: Record<string, any>): void {
        if (!data || Object.keys(data).length === 0) return;
        if (!this.pendingWorkerConfig) {
            this.pendingWorkerConfig = { ...data };
            if (data.stlTransforms && data.stlTransforms.length > 0) {
                delete this.pendingWorkerConfig.stlTransform;
            }
            queueMicrotask(() => {
                const payload = this.pendingWorkerConfig;
                this.pendingWorkerConfig = null;
                if (payload && this.worker) {
                    this.worker.postMessage({ type: 'setConfig', data: payload });
                }
            });
        } else {
            Object.assign(this.pendingWorkerConfig, data);
            if (data.stlTransforms && data.stlTransforms.length > 0) {
                delete this.pendingWorkerConfig.stlTransform;
            }
        }
    }

    private scheduleSyncControls(postToWorker: boolean = false): void {
        if (postToWorker) {
            this.syncControlsPendingWorker = true;
        }
        if (this.syncControlsScheduled) return;
        this.syncControlsScheduled = true;
        queueMicrotask(() => {
            this.syncControlsScheduled = false;
            const shouldPost = this.syncControlsPendingWorker;
            this.syncControlsPendingWorker = false;
            this.syncControls(shouldPost);
        });
    }

    private requestColorbarUpdate(): void {
        if (this.colorbarUpdateRafId !== null) return;
        this.colorbarUpdateRafId = requestAnimationFrame(() => {
            this.colorbarUpdateRafId = null;
            const vpNode = this.getViewportNode();
            this.syncColorbarOverlay(vpNode || { parameters: {} });
        });
    }

    public triggerResize = () => {
        const r = this.container.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        if (r.width > 0 && r.height > 0) {
            this.worker.postMessage({
                type: 'resize',
                data: {
                    width: r.width * dpr,
                    height: r.height * dpr,
                    dpr
                }
            });
        }
        this.applyColorbarContainerPosition(this.getViewportNode()?.parameters);
    };

    private getElId(base: string): string {
        return `${base}-${this.panelId}${this.viewTypeSuffix}`;
    }

    constructor(container: HTMLElement, panelId: string, stateManager: StateManager, viewTypeSuffix: string = '', viewportNodeId?: string | null) {
        this.container = container;
        this.panelId = panelId;
        this.stateManager = stateManager;
        this.viewTypeSuffix = viewTypeSuffix;
        this.viewportNodeId = viewportNodeId || null;

        this.windowResizeHandler = () => this.triggerResize();
        window.addEventListener('resize', this.windowResizeHandler);

        this.stateManager.onInPlaceParameterChange((nodeId, parameters) => {
            const vpNode = this.getViewportNode();
            const targetModel = this.getTargetModel();
            const isVpNode = (nodeId === vpNode?.id || (this.viewportNodeId && nodeId === this.viewportNodeId) || nodeId.startsWith('virtual-viewport-'));
            const isModelNode = targetModel ? targetModel.nodes.some((n: any) => n.id === nodeId) : false;

            if (isVpNode || isModelNode) {
                if (nodeId.startsWith('virtual-viewport-')) {
                    const modelId = nodeId.substring('virtual-viewport-'.length);
                    if (this.virtualNodes[modelId]) {
                        Object.assign(this.virtualNodes[modelId].parameters, parameters);
                    }
                }

                const workerData: any = {};
                const p = parameters;

                if (isVpNode) {
                    if (p.showMPMParticles !== undefined) workerData.showMPMParticles = p.showMPMParticles;
                if (p.showPhaseParticles !== undefined) workerData.showPhaseParticles = p.showPhaseParticles;
                if (p.phaseParticleRenderMode !== undefined) workerData.phaseParticleRenderMode = p.phaseParticleRenderMode;
                if (p.phaseParticleDiameter !== undefined) workerData.phaseParticleDiameter = Number(p.phaseParticleDiameter);
                if (p.phaseParticleSize !== undefined) workerData.phaseParticleSize = Number(p.phaseParticleSize);
                if (p.phaseParticleOpacity !== undefined) workerData.phaseParticleOpacity = Number(p.phaseParticleOpacity);
                if (p.phaseParticleQuantity !== undefined) workerData.phaseParticleQuantity = p.phaseParticleQuantity;
                if (p.phaseParticleColormap !== undefined) workerData.phaseParticleColormap = p.phaseParticleColormap;
                if (p.phaseParticleStride !== undefined) workerData.phaseParticleStride = Number(p.phaseParticleStride);
                if (p.showFEMMesh !== undefined) workerData.showFEMMesh = p.showFEMMesh;
                if (p.femSolid !== undefined) workerData.femSolid = p.femSolid;
                if (p.femWireframe !== undefined) workerData.femWireframe = p.femWireframe;
                if (p.femResults !== undefined) workerData.femResults = Boolean(p.femResults);
                if (p.femLighting !== undefined) workerData.femLighting = p.femLighting;
                if (p.femOpacity !== undefined) workerData.femOpacity = Number(p.femOpacity);
                if (p.femQuantity !== undefined) workerData.femQuantity = p.femQuantity;
                if (p.femColormap !== undefined) workerData.femColormap = p.femColormap;
                if (p.femAutoScale !== undefined) workerData.femAutoScale = p.femAutoScale;
                if (p.femLogScale !== undefined) workerData.femLogScale = p.femLogScale;
                if (p.femMinVal !== undefined) workerData.femMinVal = Number(p.femMinVal);
                if (p.femMaxVal !== undefined) workerData.femMaxVal = Number(p.femMaxVal);
                if (p.femContourLevels !== undefined) workerData.femContourLevels = Number(p.femContourLevels);
                if (p.femSmoothContours !== undefined) workerData.femSmoothContours = Boolean(p.femSmoothContours);
                if (p.femInterpolate !== undefined) workerData.femInterpolate = Boolean(p.femInterpolate);

                if (p.showBeams !== undefined) workerData.showBeams = p.showBeams;
                if (p.beamSolid !== undefined) workerData.beamSolid = p.beamSolid;
                if (p.beamWireframe !== undefined) workerData.beamWireframe = p.beamWireframe;
                if (p.beamRadius !== undefined) workerData.beamRadius = Number(p.beamRadius);
                if (p.beamQuantity !== undefined) workerData.beamQuantity = p.beamQuantity;
                if (p.beamColormap !== undefined) workerData.beamColormap = p.beamColormap;
                if (p.beamAutoScale !== undefined) workerData.beamAutoScale = p.beamAutoScale;
                if (p.beamLogScale !== undefined) workerData.beamLogScale = p.beamLogScale;
                if (p.beamMinVal !== undefined) workerData.beamMinVal = Number(p.beamMinVal);
                if (p.beamMaxVal !== undefined) workerData.beamMaxVal = Number(p.beamMaxVal);
                if (p.beamOpacity !== undefined) workerData.beamOpacity = Number(p.beamOpacity);
                if (p.beamContourLevels !== undefined) workerData.beamContourLevels = Number(p.beamContourLevels);
                if (p.beamSmoothContours !== undefined) workerData.beamSmoothContours = Boolean(p.beamSmoothContours);

                if (p.showRebar !== undefined) workerData.showRebar = p.showRebar;
                if (p.rebarSolid !== undefined) workerData.rebarSolid = p.rebarSolid;
                if (p.rebarWireframe !== undefined) workerData.rebarWireframe = p.rebarWireframe;
                if (p.rebarRadius !== undefined) workerData.rebarRadius = Number(p.rebarRadius);
                if (p.rebarOpacity !== undefined) workerData.rebarOpacity = Number(p.rebarOpacity);

                if (p.show_stl !== undefined) workerData.showSTL = p.show_stl;
                if (p.showSTL !== undefined) workerData.showSTL = p.showSTL;
                if (p.stl_solids !== undefined) workerData.stlSolids = p.stl_solids;
                if (p.stlSolids !== undefined) workerData.stlSolids = p.stlSolids;
                if (p.stl_wireframe !== undefined) workerData.stlWireframe = p.stl_wireframe;
                if (p.stlWireframe !== undefined) workerData.stlWireframe = p.stlWireframe;
                if (p.stl_lighting !== undefined) workerData.stlLighting = p.stl_lighting;
                if (p.stlLighting !== undefined) workerData.stlLighting = p.stlLighting;
                if (p.stl_colormap !== undefined) workerData.stlColormap = p.stl_colormap;
                if (p.stlColormap !== undefined) workerData.stlColormap = p.stlColormap;
                if (p.stl_opacity !== undefined) workerData.stlOpacity = Number(p.stl_opacity);
                if (p.stlOpacity !== undefined) workerData.stlOpacity = Number(p.stlOpacity);
                if (p.stl_show_results !== undefined) workerData.stlShowResults = p.stl_show_results;
                if (p.stlShowResults !== undefined) workerData.stlShowResults = p.stlShowResults;
                if (p.stl_quantity !== undefined) workerData.stlQuantity = p.stl_quantity;
                if (p.stlQuantity !== undefined) workerData.stlQuantity = p.stlQuantity;
                if (p.stl_sampling_mode !== undefined) workerData.stlSamplingMode = p.stl_sampling_mode;
                if (p.stl_auto_scale !== undefined) workerData.stlAutoScale = p.stl_auto_scale;
                if (p.stl_log_scale !== undefined) workerData.stlLogScale = p.stl_log_scale;
                if (p.stl_min_val !== undefined) workerData.stlMinVal = Number(p.stl_min_val);
                if (p.stl_max_val !== undefined) workerData.stlMaxVal = Number(p.stl_max_val);
                if (p.stl_contour_levels !== undefined) workerData.stlContourLevels = Number(p.stl_contour_levels);
                if (p.stl_smooth_contours !== undefined) workerData.stlSmoothContours = Boolean(p.stl_smooth_contours);

                if (p.show_obstacles !== undefined) workerData.showObstacles = p.show_obstacles;
                if (p.showObstacles !== undefined) workerData.showObstacles = p.showObstacles;
                if (p.obstacles_solid !== undefined) workerData.obstaclesSolid = p.obstacles_solid;
                if (p.obstaclesSolid !== undefined) workerData.obstaclesSolid = p.obstaclesSolid;
                if (p.obstacles_gridlines !== undefined) workerData.obstaclesGridlines = p.obstacles_gridlines;
                if (p.obstaclesGridlines !== undefined) workerData.obstaclesGridlines = p.obstaclesGridlines;
                if (p.obstacles_lighting !== undefined) workerData.obstaclesLighting = p.obstacles_lighting;
                if (p.obstaclesLighting !== undefined) workerData.obstaclesLighting = p.obstaclesLighting;
                if (p.obstacles_colormap !== undefined) workerData.obstaclesColormap = p.obstacles_colormap;
                if (p.obstacles_opacity !== undefined) workerData.obstaclesOpacity = Number(p.obstacles_opacity);
                if (p.obstacles_quantity !== undefined) workerData.obstaclesQuantity = p.obstacles_quantity;
                if (p.obstacles_auto_scale !== undefined) workerData.obstaclesAutoScale = p.obstacles_auto_scale;
                if (p.obstacles_log_scale !== undefined) workerData.obstaclesLogScale = p.obstacles_log_scale;
                if (p.obstacles_interpolate !== undefined) workerData.obstaclesInterpolate = Boolean(p.obstacles_interpolate);
                if (p.obstacles_min_val !== undefined) workerData.obstaclesMinVal = Number(p.obstacles_min_val);
                if (p.obstacles_max_val !== undefined) workerData.obstaclesMaxVal = Number(p.obstacles_max_val);
                if (p.obstacles_contour_levels !== undefined) workerData.obstaclesContourLevels = Number(p.obstacles_contour_levels);
                if (p.obstacles_smooth_contours !== undefined) workerData.obstaclesSmoothContours = Boolean(p.obstacles_smooth_contours);

                if (p.show_charge !== undefined) workerData.showCharge = p.show_charge;
                if (p.showCharge !== undefined) workerData.showCharge = p.showCharge;
                if (p.charge_solid !== undefined) workerData.chargeSolid = p.charge_solid;
                if (p.chargeSolid !== undefined) workerData.chargeSolid = p.chargeSolid;
                if (p.charge_wireframe !== undefined) workerData.chargeWireframe = p.charge_wireframe;
                if (p.chargeWireframe !== undefined) workerData.chargeWireframe = p.chargeWireframe;
                if (p.charge_lighting !== undefined) workerData.chargeLighting = p.charge_lighting;
                if (p.chargeLighting !== undefined) workerData.chargeLighting = p.chargeLighting;
                if (p.charge_opacity !== undefined) workerData.chargeOpacity = Number(p.charge_opacity);
                if (p.chargeOpacity !== undefined) workerData.chargeOpacity = Number(p.chargeOpacity);
                if (p.charge_color !== undefined) workerData.chargeColor = p.charge_color;
                if (p.chargeColor !== undefined) workerData.chargeColor = p.chargeColor;

                if (p.show_triggers !== undefined || p.show_trigger !== undefined || p.show_detonators !== undefined || p.show_detonator !== undefined) workerData.showDetonators = (p.show_triggers ?? p.show_trigger ?? p.show_detonators ?? p.show_detonator) !== false;
                if (p.triggerSolid !== undefined || p.trigger_solid !== undefined || p.detonatorSolid !== undefined || p.detonator_solid !== undefined) workerData.detonatorSolid = (p.triggerSolid ?? p.trigger_solid ?? p.detonatorSolid ?? p.detonator_solid) !== false;
                if (p.triggerWireframe !== undefined || p.trigger_wireframe !== undefined || p.detonatorWireframe !== undefined || p.detonator_wireframe !== undefined) workerData.detonatorWireframe = (p.triggerWireframe ?? p.trigger_wireframe ?? p.detonatorWireframe ?? p.detonator_wireframe) !== false;
                if (p.triggerLighting !== undefined || p.trigger_lighting !== undefined || p.detonatorLighting !== undefined || p.detonator_lighting !== undefined) workerData.detonatorLighting = (p.triggerLighting ?? p.trigger_lighting ?? p.detonatorLighting ?? p.detonator_lighting) !== false;
                if (p.triggerSize !== undefined || p.trigger_size !== undefined || p.triggers_size !== undefined || p.detonatorSize !== undefined || p.detonator_size !== undefined || p.detonators_size !== undefined) workerData.detonatorSize = Number(p.triggerSize ?? p.trigger_size ?? p.triggers_size ?? p.detonatorSize ?? p.detonator_size ?? p.detonators_size);
                if (p.triggerOpacity !== undefined || p.trigger_opacity !== undefined || p.triggers_opacity !== undefined || p.detonatorOpacity !== undefined || p.detonator_opacity !== undefined || p.detonators_opacity !== undefined) workerData.detonatorOpacity = Number(p.triggerOpacity ?? p.trigger_opacity ?? p.triggers_opacity ?? p.detonatorOpacity ?? p.detonator_opacity ?? p.detonators_opacity);

                if (p.show_grid !== undefined) workerData.showGrid = p.show_grid;
                if (p.showGrid !== undefined) workerData.showGrid = p.showGrid;
                if (p.show_grid_box !== undefined) workerData.showGridBox = p.show_grid_box;
                if (p.showGridBox !== undefined) workerData.showGridBox = p.showGridBox;
                if (p.grid_opacity !== undefined) workerData.gridOpacity = Number(p.grid_opacity);
                if (p.gridOpacity !== undefined) workerData.gridOpacity = Number(p.gridOpacity);
                if (p.grid_meshlines !== undefined) workerData.gridMeshlines = p.grid_meshlines;

                if (p.show_gauges !== undefined) workerData.showGauges = p.show_gauges;
                if (p.showGauges !== undefined) workerData.showGauges = p.showGauges;
                if (p.gauge_solid !== undefined || p.gaugeSolid !== undefined) workerData.gaugeSolid = p.gauge_solid ?? p.gaugeSolid;
                if (p.gauge_size !== undefined || p.gaugeSize !== undefined) workerData.gaugeSize = Number(p.gauge_size ?? p.gaugeSize);
                if (p.gauge_opacity !== undefined || p.gaugeOpacity !== undefined) workerData.gaugeOpacity = Number(p.gauge_opacity ?? p.gaugeOpacity);
                if (p.gauge_quantity !== undefined || p.gaugeQuantity !== undefined) workerData.gaugeQuantity = p.gauge_quantity ?? p.gaugeQuantity;

                if (p.lightingEnabled !== undefined) workerData.lightingEnabled = p.lightingEnabled;
                if (p.aoEnabled !== undefined) workerData.aoEnabled = p.aoEnabled;
                if (p.aoRadius !== undefined) workerData.aoRadius = Number(p.aoRadius);
                if (p.aoIntensity !== undefined) workerData.aoIntensity = Number(p.aoIntensity);
                if (p.aoBias !== undefined) workerData.aoBias = Number(p.aoBias);
                if (p.aoSphereImpostor !== undefined) workerData.aoSphereImpostor = p.aoSphereImpostor;

                if (p.mpmParticleRenderMode !== undefined) workerData.mpmParticleRenderMode = p.mpmParticleRenderMode;
                if (p.mpmParticleDiameter !== undefined) workerData.mpmParticleDiameter = Number(p.mpmParticleDiameter);
                if (p.mpmParticleSize !== undefined) workerData.mpmParticleSize = Number(p.mpmParticleSize);
                if (p.mpmParticleOpacity !== undefined) workerData.mpmParticleOpacity = Number(p.mpmParticleOpacity);
                if (p.mpmParticleQuantity !== undefined) workerData.mpmParticleQuantity = p.mpmParticleQuantity;
                if (p.mpmParticleColormap !== undefined) workerData.mpmParticleColormap = p.mpmParticleColormap;
                if (p.mpmParticleAutoScale !== undefined) workerData.mpmParticleAutoScale = p.mpmParticleAutoScale;
                if (p.mpmParticleLogScale !== undefined) workerData.mpmParticleLogScale = p.mpmParticleLogScale;
                if (p.mpmParticleMinVal !== undefined) workerData.mpmParticleMinVal = Number(p.mpmParticleMinVal);
                if (p.mpmParticleMaxVal !== undefined) workerData.mpmParticleMaxVal = Number(p.mpmParticleMaxVal);
                if (p.mpmContourLevels !== undefined) workerData.mpmContourLevels = Number(p.mpmContourLevels);
                if (p.mpmSmoothContours !== undefined) workerData.mpmSmoothContours = Boolean(p.mpmSmoothContours);

                if (p.show_slices !== undefined) workerData.showSlices = p.show_slices;
                if (p.showSlices !== undefined) workerData.showSlices = p.showSlices;
                if (p.sliceContourLevels !== undefined) workerData.sliceContourLevels = Number(p.sliceContourLevels);
                if (p.sliceSmoothContours !== undefined) workerData.sliceSmoothContours = Boolean(p.sliceSmoothContours);
                if (p.slices !== undefined) {
                    workerData.slices = p.slices;
                    workerData.sliceOpacities = p.slices.map((s: any) => s.opacity !== undefined ? s.opacity : 1.0);
                }

                if (p.colormap !== undefined) workerData.colormap = p.colormap;
                if (p.quantity !== undefined) workerData.focusedQuantity = p.quantity;
                if (p.focusedQuantity !== undefined) workerData.focusedQuantity = p.focusedQuantity;
                if (p.min_val !== undefined || p.minVal !== undefined) workerData.minVal = Number(p.min_val ?? p.minVal);
                if (p.max_val !== undefined || p.maxVal !== undefined) workerData.maxVal = Number(p.max_val ?? p.maxVal);
                if (p.autoScale !== undefined || p.auto_scale !== undefined) workerData.autoScale = Boolean(p.autoScale ?? p.auto_scale);
                if (p.logScale !== undefined || p.log_scale !== undefined) workerData.logScale = Boolean(p.logScale ?? p.log_scale);
                if (p.lock_quantity_ranges !== undefined || p.lockQuantityRanges !== undefined) workerData.lockQuantityRanges = Boolean(p.lock_quantity_ranges ?? p.lockQuantityRanges);
                if (p.mpm_lock_quantity_range !== undefined || p.mpmLockQuantityRange !== undefined) workerData.mpmLockQuantityRange = Boolean(p.mpm_lock_quantity_range ?? p.mpmLockQuantityRange);
                if (p.fem_lock_quantity_range !== undefined || p.femLockQuantityRange !== undefined) workerData.femLockQuantityRange = Boolean(p.fem_lock_quantity_range ?? p.femLockQuantityRange);
                if (p.beam_lock_quantity_range !== undefined || p.beamLockQuantityRange !== undefined) workerData.beamLockQuantityRange = Boolean(p.beam_lock_quantity_range ?? p.beamLockQuantityRange);
                if (p.stl_lock_quantity_range !== undefined || p.stlLockQuantityRange !== undefined) workerData.stlLockQuantityRange = Boolean(p.stl_lock_quantity_range ?? p.stlLockQuantityRange);
                if (p.obstacles_lock_quantity_range !== undefined || p.obstaclesLockQuantityRange !== undefined) workerData.obstaclesLockQuantityRange = Boolean(p.obstacles_lock_quantity_range ?? p.obstaclesLockQuantityRange);
                if (p.quantity_ranges !== undefined || p.quantityRanges !== undefined) workerData.quantityRanges = p.quantity_ranges ?? p.quantityRanges;
                if (p.quantity_auto_scales !== undefined || p.quantityAutoScales !== undefined) workerData.quantityAutoScales = p.quantity_auto_scales ?? p.quantityAutoScales;
                if (p.quantity_log_scales !== undefined || p.quantityLogScales !== undefined) workerData.quantityLogScales = p.quantity_log_scales ?? p.quantityLogScales;
                if (p.quantity_colormaps !== undefined || p.quantityColormaps !== undefined) workerData.quantityColormaps = p.quantity_colormaps ?? p.quantityColormaps;
                workerData.quantityStyles = buildAllQuantityStylesMap(vpNode?.parameters || p);
                }

                // Check for charge or MPM geometry updates
                const changedNode = targetModel?.nodes.find((n: any) => n.id === nodeId);
                if (changedNode) {
                    if (['Charge3D', 'Charge2D', 'ExplosiveMaterial'].includes(changedNode.type)) {
                        workerData.charge = {
                            shape: changedNode.parameters.charge_shape || 'Sphere',
                            x: Number(changedNode.parameters.x ?? changedNode.parameters.charge_x ?? 0.0),
                            y: Number(changedNode.parameters.y ?? changedNode.parameters.charge_y ?? 0.0),
                            z: Number(changedNode.parameters.z ?? changedNode.parameters.charge_z ?? 0.0),
                            radius: Number(changedNode.parameters.radius ?? changedNode.parameters.charge_radius ?? 0.1),
                            lx: Number(changedNode.parameters.lx ?? changedNode.parameters.charge_lx ?? 0.2),
                            ly: Number(changedNode.parameters.ly ?? changedNode.parameters.charge_ly ?? 0.2),
                            lz: Number(changedNode.parameters.lz ?? changedNode.parameters.charge_lz ?? 0.2),
                            rot_x: Number(changedNode.parameters.rot_x ?? changedNode.parameters.charge_rot_x ?? 0.0),
                            rot_y: Number(changedNode.parameters.rot_y ?? changedNode.parameters.charge_rot_y ?? 0.0),
                            rot_z: Number(changedNode.parameters.rot_z ?? changedNode.parameters.charge_rot_z ?? 0.0),
                            visible: changedNode.parameters.visible !== false && !changedNode.parameters.hidden
                        };
                        if (targetModel?.nodes.some((n: any) => n.type === 'MarineHarbourDomain')) {
                            workerData.mpmObjects = this.getDiscoveredMPMObjects(targetModel);
                        }
                    } else if (['Remap1DTo3DNode', 'Remap2DTo3DNode', 'Remap3DTo3DNode'].includes(changedNode.type)) {
                        const dm = targetModel?.nodes.find((n: any) => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh');
                        const xm0 = Number(dm?.parameters?.xmin ?? dm?.parameters?.x_min ?? 0.0);
                        const xm1 = Number(dm?.parameters?.xmax ?? dm?.parameters?.x_max ?? 1.0);
                        const ym0 = Number(dm?.parameters?.ymin ?? dm?.parameters?.y_min ?? 0.0);
                        const ym1 = Number(dm?.parameters?.ymax ?? dm?.parameters?.y_max ?? 1.0);
                        const zm0 = Number(dm?.parameters?.zmin ?? dm?.parameters?.z_min ?? 0.0);
                        const zm1 = Number(dm?.parameters?.zmax ?? dm?.parameters?.z_max ?? 1.0);
                        workerData.charge = this.resolveRemap3DChargeParams(targetModel, xm0, xm1, ym0, ym1, zm0, zm1);
                    } else if (['MPMObject3D', 'SPHObject3D', 'MPMObject2D', 'MPMDomain3D', 'SPHDomain3D', 'MPMDomain2D', 'MarineHarbourDomain'].includes(changedNode.type)) {
                        workerData.mpmObjects = this.getDiscoveredMPMObjects(targetModel);
                        const geomNode = (changedNode.parameters?.stl_file || changedNode.parameters?.file_path) ? changedNode : this.getGeometryNode(changedNode.id);
                        if (geomNode) {
                            const isGeomVis = geomNode.parameters.visible !== false && !geomNode.parameters.hidden && geomNode.parameters.show_stl !== false;
                            workerData.stlTransform = {
                                node_id: geomNode.id,
                                stl_file: geomNode.parameters.stl_file || geomNode.parameters.file_path || '',
                                origin_mode: geomNode.parameters.origin_mode || 'CAD Origin',
                                scale_x: Number(geomNode.parameters.scale_x ?? 1.0),
                                scale_y: Number(geomNode.parameters.scale_y ?? 1.0),
                                scale_z: Number(geomNode.parameters.scale_z ?? 1.0),
                                pos_x: Number(geomNode.parameters.pos_x ?? 0.0),
                                pos_y: Number(geomNode.parameters.pos_y ?? 0.0),
                                pos_z: Number(geomNode.parameters.pos_z ?? 0.0),
                                rot_x: Number(geomNode.parameters.rot_x ?? 0.0),
                                rot_y: Number(geomNode.parameters.rot_y ?? 0.0),
                                rot_z: Number(geomNode.parameters.rot_z ?? 0.0),
                                visible: isGeomVis,
                                hidden: !isGeomVis
                            };
                        }
                        if (changedNode.type === 'MarineHarbourDomain' && !isMarineHarbourMPMActive(changedNode)) {
                            this.worker.postMessage({ type: 'clearMPM' });
                            workerData.showMPMParticles = false;
                        }
                    } else if (['FEMObject3D', 'LSDynaImporter3D', 'FEMDomain3D', 'FEMBeam3D', 'FEMRebar3D', 'StructuralObject3D'].includes(changedNode.type)) {
                        const discovered = this.getDiscoveredFEMParts();
                        workerData.femObjects = discovered.map(p => ({
                            id: p.id,
                            node_id: p.nodeId,
                            type: p.isLine ? 'FEMBeam3D' : 'FEMObject3D',
                            part_type: p.isLine ? 'beam' : 'solid',
                            name: p.name,
                            visible: p.visible,
                            render_mode: p.renderMode,
                            opacity: p.opacity,
                            color: p.color,
                            shape: p.shapeType || 'Box',
                            shape_type: p.shapeType || 'Box',
                            mesh_source: (p.shapeType === 'Cylinder' ? 'Cylinder Generator' : (p.shapeType === 'LS-DYNA File' ? 'LS-DYNA Keyword File' : 'Box Generator')),
                            origin_mode: p.originMode || 'Center',
                            x: p.x,
                            y: p.y,
                            z: p.z,
                            pos_x: p.x,
                            pos_y: p.y,
                            pos_z: p.z,
                            size_x: p.sizeX,
                            size_y: p.sizeY,
                            size_z: p.sizeZ,
                            radius: p.radius ?? 0.1,
                            inner_radius: p.innerRadius ?? 0.0,
                            height: p.height ?? 0.2,
                            nx: p.nx ?? 10,
                            ny: p.ny ?? 10,
                            nz: p.nz ?? 10,
                            rot_x: p.rotX ?? 0.0,
                            rot_y: p.rotY ?? 0.0,
                            rot_z: p.rotZ ?? 0.0,
                            is_line: p.isLine,
                            bounds: p.bounds
                        }));
                        const geomNode = (changedNode.parameters?.stl_file || changedNode.parameters?.file_path) ? changedNode : this.getGeometryNode(changedNode.id);
                        if (geomNode) {
                            const isGeomVis = geomNode.parameters.visible !== false && !geomNode.parameters.hidden && geomNode.parameters.show_stl !== false;
                            workerData.stlTransform = {
                                node_id: geomNode.id,
                                stl_file: geomNode.parameters.stl_file || geomNode.parameters.file_path || '',
                                origin_mode: geomNode.parameters.origin_mode || 'CAD Origin',
                                scale_x: Number(geomNode.parameters.scale_x ?? 1.0),
                                scale_y: Number(geomNode.parameters.scale_y ?? 1.0),
                                scale_z: Number(geomNode.parameters.scale_z ?? 1.0),
                                pos_x: Number(geomNode.parameters.pos_x ?? 0.0),
                                pos_y: Number(geomNode.parameters.pos_y ?? 0.0),
                                pos_z: Number(geomNode.parameters.pos_z ?? 0.0),
                                rot_x: Number(geomNode.parameters.rot_x ?? 0.0),
                                rot_y: Number(geomNode.parameters.rot_y ?? 0.0),
                                rot_z: Number(geomNode.parameters.rot_z ?? 0.0),
                                visible: isGeomVis,
                                hidden: !isGeomVis
                            };
                        }
                    } else if (['STLGeometry', 'STLGeometry3D', 'CADImporter3D', 'CADDomain3D', 'PrimitiveGeometry3D'].includes(changedNode.type)) {
                        const isVis = changedNode.parameters.visible !== false && !changedNode.parameters.hidden && changedNode.parameters.show_stl !== false;
                        workerData.stlTransform = {
                            node_id: changedNode.id,
                            stl_file: changedNode.parameters.stl_file || changedNode.parameters.file_path || '',
                            origin_mode: changedNode.parameters.origin_mode || 'CAD Origin',
                            scale_x: Number(changedNode.parameters.scale_x ?? 1.0),
                            scale_y: Number(changedNode.parameters.scale_y ?? 1.0),
                            scale_z: Number(changedNode.parameters.scale_z ?? 1.0),
                            pos_x: Number(changedNode.parameters.pos_x ?? 0.0),
                            pos_y: Number(changedNode.parameters.pos_y ?? 0.0),
                            pos_z: Number(changedNode.parameters.pos_z ?? 0.0),
                            rot_x: Number(changedNode.parameters.rot_x ?? 0.0),
                            rot_y: Number(changedNode.parameters.rot_y ?? 0.0),
                            rot_z: Number(changedNode.parameters.rot_z ?? 0.0),
                            visible: isVis,
                            hidden: !isVis
                        };
                        workerData.mpmObjects = this.getDiscoveredMPMObjects(targetModel);
                        const discovered = this.getDiscoveredFEMParts();
                        workerData.femObjects = discovered.map(p => ({
                            id: p.id,
                            node_id: p.nodeId,
                            type: p.isLine ? 'FEMBeam3D' : 'FEMObject3D',
                            part_type: p.isLine ? 'beam' : 'solid',
                            name: p.name,
                            visible: p.visible,
                            render_mode: p.renderMode,
                            opacity: p.opacity,
                            color: p.color,
                            shape: p.shapeType || 'Box',
                            shape_type: p.shapeType || 'Box',
                            mesh_source: (p.shapeType === 'Cylinder' ? 'Cylinder Generator' : (p.shapeType === 'LS-DYNA File' ? 'LS-DYNA Keyword File' : 'Box Generator')),
                            origin_mode: p.originMode || 'Center',
                            x: p.x,
                            y: p.y,
                            z: p.z,
                            pos_x: p.x,
                            pos_y: p.y,
                            pos_z: p.z,
                            size_x: p.sizeX,
                            size_y: p.sizeY,
                            size_z: p.sizeZ,
                            radius: p.radius ?? 0.1,
                            inner_radius: p.innerRadius ?? 0.0,
                            height: p.height ?? 0.2,
                            nx: p.nx ?? 10,
                            ny: p.ny ?? 10,
                            nz: p.nz ?? 10,
                            rot_x: p.rotX ?? 0.0,
                            rot_y: p.rotY ?? 0.0,
                            rot_z: p.rotZ ?? 0.0,
                            is_line: p.isLine,
                            bounds: p.bounds
                        }));
                    } else if (['TriggerLocation3D', 'TriggerLocation', 'DetonatorLocation3D', 'DetonatorLocation', 'DetonatorPoint3D', 'DetonatorLine3D', 'DetonatorPlane3D', 'Detonator'].includes(changedNode.type)) {
                        const detNodes = targetModel?.nodes.filter((n: any) => ['TriggerLocation3D', 'TriggerLocation', 'DetonatorLocation3D', 'DetonatorLocation', 'DetonatorPoint3D', 'DetonatorLine3D', 'DetonatorPlane3D', 'Detonator'].includes(n.type)) || [];
                        workerData.detonators = detNodes.map((n: any) => ({
                            id: n.id,
                            x: Number(n.parameters?.detonator_x ?? n.parameters?.trigger_x ?? n.parameters?.det_x ?? n.parameters?.pos_x ?? n.parameters?.x ?? 0),
                            y: Number(n.parameters?.detonator_y ?? n.parameters?.trigger_y ?? n.parameters?.det_y ?? n.parameters?.pos_y ?? n.parameters?.y ?? 0),
                            z: Number(n.parameters?.detonator_z ?? n.parameters?.trigger_z ?? n.parameters?.det_z ?? n.parameters?.pos_z ?? n.parameters?.z ?? 0),
                            radius: Number(n.parameters?.detonator_radius ?? n.parameters?.trigger_radius ?? n.parameters?.det_radius ?? n.parameters?.radius ?? 0.01),
                            visible: n.parameters.visible !== false && !n.parameters.hidden
                        }));
                    } else if (['VirtualGauges', 'VirtualGauges3D', 'VirtualGaugeProbe3D', 'VirtualGauge', 'VirtualGaugeArray'].includes(changedNode.type)) {
                        workerData.gauges = this.getVirtualGauges();
                    } else if (['Obstacle3D', 'ImmersedObstacle', 'Obstacle', 'ObstacleDomain3D', 'CSGObstacle3D', 'ObstacleBox3D', 'ObstacleCylinder3D', 'ObstacleSphere3D'].includes(changedNode.type)) {
                        workerData.showObstacles = (changedNode.parameters.visible !== false && !changedNode.parameters.hidden);
                    } else if (isDomainMesh3DNode(changedNode.type) || changedNode.type === 'DomainMesh' || isDomainMesh2DNode(changedNode.type)) {
                        if (p.visible !== undefined || p.hidden !== undefined) {
                            const isVis = changedNode.parameters.visible !== false && !changedNode.parameters.hidden;
                            workerData.showGrid = isVis;
                            workerData.showGridBox = isVis;
                        }
                        if (p.slices !== undefined && Array.isArray(changedNode.parameters.slices)) {
                            workerData.slices = changedNode.parameters.slices;
                            if (vpNode && vpNode.id !== changedNode.id) {
                                vpNode.parameters.slices = changedNode.parameters.slices;
                            }
                        }
                    } else if (['CFDSolver3D', 'CFDSolver2D'].includes(changedNode.type)) {
                        if (p.visible !== undefined || p.hidden !== undefined || p.show_slices !== undefined) {
                            const isVis = changedNode.parameters.visible !== false && !changedNode.parameters.hidden && changedNode.parameters.show_slices !== false;
                            workerData.showSlices = isVis;
                        }
                    }
                    const allTransforms = this.getAllSTLGeometryNodes(targetModel).map(e => e.transform);
                    if (allTransforms.length > 0) {
                        workerData.stlTransforms = allTransforms;
                        delete workerData.stlTransform;
                    }
                }

                const hasWorkerDelta = Object.keys(workerData).length > 0;
                if (hasWorkerDelta) {
                    this.queueWorkerConfig(workerData);
                }
                this.requestColorbarUpdate();
                // Do NOT call syncControls(true) when the ONLY changed keys are pure camera
                // navigation params (camera_pitch, camera_yaw, camera_distance, target_x/y/z,
                // camera_fov). These are written back to state by the cameraChanged handler
                // as a persistence record – posting a full setConfig+requestRender in response
                // causes a 1-frame flash with stale stlMinVal/stlMaxVal after every rotation.
                const CAMERA_ONLY_KEYS = new Set([
                    'camera_pitch', 'camera_yaw', 'camera_distance',
                    'target_x', 'target_y', 'target_z', 'camera_fov'
                ]);
                const changedKeys = Object.keys(parameters);
                const isCameraOnlyChange = changedKeys.length > 0 &&
                    changedKeys.every(k => CAMERA_ONLY_KEYS.has(k));
                if (!isCameraOnlyChange) {
                    this.scheduleSyncControls(!hasWorkerDelta);
                }
            }
        });

        // Container relative positioning & focusable setup
        this.container.style.position = 'relative';
        this.container.style.overflow = 'hidden';
        this.container.tabIndex = 0;
        this.container.classList.add('viewport-3d-container');

        const handleFocus = () => {
            this.stateManager.setFocusedViewport(this.viewportNodeId, this.panelId);
        };
        this.container.addEventListener('pointerdown', handleFocus, { capture: true, passive: true });
        this.container.addEventListener('focus', handleFocus, { passive: true });
        this.container.addEventListener('click', handleFocus, { passive: true });

        const updateFocusDisplay = (focusedVpId: string | null, focusedPanelId: string | null) => {
            const isFocused = (focusedPanelId && focusedPanelId === this.panelId) || 
                              (focusedVpId && this.viewportNodeId && (focusedVpId === this.viewportNodeId || focusedVpId === `virtual-viewport-${this.viewportNodeId}`));
            if (isFocused) {
                this.container.classList.add('viewport-focused');
            } else {
                this.container.classList.remove('viewport-focused');
            }
        };
        this.stateManager.onFocusedViewportChange(updateFocusDisplay);

        // Initial focus registration if not set
        if (!this.stateManager.getFocusedViewportId()) {
            this.stateManager.setFocusedViewport(this.viewportNodeId, this.panelId);
        }

        // Camera keyboard hotkeys when this viewport is in focus
        this.container.addEventListener('keydown', (e: KeyboardEvent) => {
            if (['INPUT', 'SELECT', 'TEXTAREA'].includes((e.target as HTMLElement)?.tagName)) return;

            if (e.key === 't' || e.key === 'T') {
                e.preventDefault();
                this.alignCamera('top');
                this.showCameraToast('Camera: Top View (+Z)');
            } else if (e.key === 'f' || e.key === 'F') {
                e.preventDefault();
                this.alignCamera('front');
                this.showCameraToast('Camera: Front View (-Y)');
            } else if (e.key === 'r' || e.key === 'R') {
                e.preventDefault();
                this.snapCameraPreset('reset');
                this.showCameraToast('Camera: Reset View');
            } else if (e.key === 's' || e.key === 'S') {
                e.preventDefault();
                this.alignCamera('right');
                this.showCameraToast('Camera: Side View (+X)');
            } else if (e.key === 'o' || e.key === 'O') {
                e.preventDefault();
                this.setProjection(!this.usePerspective);
                this.showCameraToast(`Projection: ${this.usePerspective ? 'Perspective' : 'Orthographic'}`);
            }
        });

        this.canvas = document.createElement('canvas');
        this.canvas.style.width = '100%';
        this.canvas.style.height = '100%';
        this.canvas.style.display = 'block';
        this.container.appendChild(this.canvas);

        this.overlayCanvas = document.createElement('canvas');
        this.overlayCanvas.style.position = 'absolute';
        this.overlayCanvas.style.top = '0';
        this.overlayCanvas.style.left = '0';
        this.overlayCanvas.style.width = '100%';
        this.overlayCanvas.style.height = '100%';
        this.overlayCanvas.style.pointerEvents = 'none';
        this.overlayCanvas.style.zIndex = '5';
        this.container.appendChild(this.overlayCanvas);

        this.worker = new Worker(new URL('./ViewportWorker.ts?t=' + Date.now(), import.meta.url), { type: 'module' });

        this.worker.onerror = (e) => {
            console.error("[ViewportWorker System Error]", e);
            if (this.workerTimer) {
                clearTimeout(this.workerTimer);
                this.workerTimer = null;
            }
            this.isWorkerBusy = false;
        };

        this.worker.onmessage = (e) => {
            const { type, renderer, min, max } = e.data;
            if (type === 'renderFrame' || type === 'frameComplete' || type === 'error') {
                if (this.workerTimer) {
                    clearTimeout(this.workerTimer);
                    this.workerTimer = null;
                }
                this.isWorkerBusy = false;
                if (type === 'renderFrame') {
                    this.latestFrameData = e.data.data;
                }
                if (type === 'error') {
                    console.error("[ViewportWorker Error]", e.data.message);
                    const badge = document.getElementById(this.getElId('viewport-renderer-badge'));
                    if (badge) {
                        badge.innerHTML = 'ERROR';
                        badge.style.color = '#ff3333';
                        badge.style.background = 'rgba(255, 51, 51, 0.2)';
                    }
                    if (this.debugOverlay) {
                        this.debugOverlay.style.color = '#ff3333';
                        this.debugOverlay.innerHTML = `WORKER ERROR: ${e.data.message}`;
                    }
                }
                this.drainNextPendingFrame();
            } else if (type === 'rendererInfo') {
                const badge = document.getElementById(this.getElId('viewport-renderer-badge'));
                if (badge) {
                    badge.innerHTML = renderer;
                    if (renderer === 'WebGPU') {
                        badge.style.color = '#00ff66';
                        badge.style.background = 'rgba(0, 255, 102, 0.1)';
                    } else if (renderer.startsWith('WebGL')) {
                        badge.style.color = '#00adff';
                        badge.style.background = 'rgba(0, 173, 255, 0.1)';
                    } else {
                        badge.style.color = '#ffaa00';
                        badge.style.background = 'rgba(255, 170, 0, 0.1)';
                    }
                }
                if (this.debugOverlay) {
                    this.debugOverlay.style.color = '#00ff66';
                    this.debugOverlay.innerHTML = `Renderer: ${renderer} Active`;
                }
                const currentModelId = this.getCurrentModelId();
                if (currentModelId) {
                    const activeView = this.stateManager.getModelActiveView(currentModelId);
                    if (activeView) {
                        (this as any).applyModelView(activeView);
                    }
                }
            } else if (type === 'cameraChanged') {
                const cam = e.data.data;
                if (cam) {
                    const modelId = this.getCurrentModelId();
                    if (modelId) {
                        this.stateManager.updateModelActiveViewCamera(modelId, {
                            pitch: cam.pitch,
                            yaw: cam.yaw,
                            distance: cam.distance,
                            target: [cam.targetX, cam.targetY, cam.targetZ],
                            usePerspective: cam.usePerspective,
                            fov: cam.fov
                        });
                    }
                    const vpNode = this.getViewportNode();
                    if (vpNode && vpNode.id && !vpNode.id.startsWith('virtual-viewport-')) {
                        this.stateManager.updateNodeParametersInPlace(vpNode.id, {
                            camera_pitch: cam.pitch,
                            camera_yaw: cam.yaw,
                            camera_distance: cam.distance,
                            target_x: cam.targetX,
                            target_y: cam.targetY,
                            target_z: cam.targetZ,
                            camera_fov: cam.fov
                        });
                    }
                }
            } else if (type === 'log') {
                console.log("[ViewportWorker Log]", e.data.message);
            } else if (type === 'rangeUpdated') {
                const vpNode = this.getViewportNode();
                if (vpNode) {
                    const { index, min, max, quantity } = e.data;
                    let targetQty = quantity;
                    if (!targetQty && index !== undefined) {
                        const slices = vpNode.parameters.slices || [];
                        targetQty = slices[index]?.quantities?.[0];
                    }
                    if (!targetQty) {
                        targetQty = getFocusedQuantityAndRange(vpNode).quantity;
                    }
                    this.updateQuantityContourStyle(targetQty, {
                        autoScale: false,
                        minVal: min,
                        maxVal: max
                    });
                }
            } else if (type === 'quantityRangesUpdated') {
                this.latestQuantityRanges = e.data.ranges || {};
                this.requestColorbarUpdate();
            } else if (type === 'sliceRanges') {
                this.latestSliceRanges = e.data.ranges;
                this.requestColorbarUpdate();
            } else if (type === 'obstaclesRangeUpdated') {
                this.latestObstaclesRange = { min: e.data.min, max: e.data.max };
                this.requestColorbarUpdate();
            } else if (type === 'mpmParticleSpacingUpdated') {
                const { spacing } = e.data;
                if (spacing && spacing > 0) {
                    this.latestEmpiricalSpacing = spacing;
                }
            } else if (type === 'mpmRangeUpdated') {
                this.latestMPMRange = { min: e.data.min, max: e.data.max };
                this.requestColorbarUpdate();
            } else if (type === 'femRangeUpdated') {
                this.latestFEMRange = { min: e.data.min, max: e.data.max };
                this.requestColorbarUpdate();
            } else if (type === 'beamRangeUpdated') {
                this.latestBeamRange = { min: e.data.min, max: e.data.max };
                this.requestColorbarUpdate();
            } else if (type === 'stlRangeUpdated') {
                this.latestSTLRange = { min: e.data.min, max: e.data.max };
                this.requestColorbarUpdate();
            } else if (type === 'currentRange') {
                const { min, max } = e.data;
                this.latestEmpiricalRange = { min, max };
                const rangeLabel = document.getElementById(this.getElId('viewport-current-range'));
                if (rangeLabel) {
                    rangeLabel.textContent = `Current: [${this.formatRangeValue(min)}, ${this.formatRangeValue(max)}]`;
                }
            } else if (type === 'objectPicked') {
                this.handleObjectPicked(e.data.data);
            } else if (type === 'rotationCenterSet') {
                const label = e.data.data?.label || 'Selected Point';
                this.showCameraToast(`Rotation Pivot: ${label}`);
            } else if (type === 'objectHovered') {
                this.handleObjectHovered(e.data.data);
            }
        };

        this.initInteraction();

        // Bi-directional selection synchronization with StateManager
        this.stateManager.onSelectionChange((nodeId) => {
            if (!nodeId) {
                this.worker.postMessage({ type: 'setSelectedObject', data: null });
                return;
            }
            const targetModel = this.getTargetModel();
            const node = targetModel?.nodes?.find((n: any) => n.id === nodeId);
            if (node) {
                if (node.type === 'Telemetry3DViewport' || isDomainMesh3DNode(node.type) || node.type === 'DomainMesh' || node.type === 'CFDSolver3D' || node.type === 'CFDSolver' || node.type === 'CFDSolver2D') {
                    const sliceIdx = this.stateManager.getSelectedSliceIndex();
                    if (sliceIdx !== null && sliceIdx !== undefined) {
                        const slices = this.getSlices();
                        const slice = slices[sliceIdx];
                        const axisStr = slice ? ` (${getSliceAxisLabel(slice.axis)})` : '';
                        const selLabel = `Slice #${sliceIdx}${axisStr}`;
                        this.worker.postMessage({
                            type: 'setSelectedObject',
                            data: { objectType: 'Slice', sliceIndex: sliceIdx, label: selLabel }
                        });
                    } else {
                        this.worker.postMessage({ type: 'setSelectedObject', data: null });
                    }
                } else {
                    const objData = this.extractObjectGeometryData(node);
                    this.worker.postMessage({
                        type: 'setSelectedObject',
                        data: objData
                    });
                }
            }
        });

        this.stateManager.onSliceSelectionChange((sliceIdx) => {
            if (sliceIdx !== null && sliceIdx !== undefined) {
                const slices = this.getSlices();
                const slice = slices[sliceIdx];
                const axisStr = slice ? ` (${getSliceAxisLabel(slice.axis)})` : '';
                const selLabel = `Slice #${sliceIdx}${axisStr}`;
                this.worker.postMessage({
                    type: 'setSelectedObject',
                    data: {
                        objectType: 'Slice',
                        sliceIndex: sliceIdx,
                        label: selLabel
                    }
                });
                const chip = this.getOrCreateHudChip();
                chip.textContent = `🎯 ${selLabel}`;
                chip.classList.add('is-selected');
                chip.style.opacity = '1';
                chip.style.transform = 'translateY(0)';
            }
        });

        this.stateManager.onHoverChange((nodeId, sliceIdx) => {
            if (!nodeId && (sliceIdx === null || sliceIdx === undefined)) {
                this.worker.postMessage({ type: 'setHoveredObject', data: null });
                return;
            }
            const targetModel = this.getTargetModel();
            const node = targetModel?.nodes?.find((n: any) => n.id === nodeId);
            if (node) {
                if (node.type === 'Telemetry3DViewport' && sliceIdx !== null && sliceIdx !== undefined) {
                    this.worker.postMessage({
                        type: 'setHoveredObject',
                        data: { objectType: 'Slice', sliceIndex: sliceIdx, label: `Slice #${sliceIdx}` }
                    });
                } else {
                    const objData = this.extractObjectGeometryData(node);
                    if (objData) {
                        objData.sliceIndex = sliceIdx ?? undefined;
                    }
                    this.worker.postMessage({
                        type: 'setHoveredObject',
                        data: objData
                    });
                }
            } else if (sliceIdx !== null && sliceIdx !== undefined) {
                this.worker.postMessage({
                    type: 'setHoveredObject',
                    data: { objectType: 'Slice', sliceIndex: sliceIdx, label: `Slice #${sliceIdx}` }
                });
            }
        });

        const rect = this.container.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        // @ts-ignore
        const offscreen = this.canvas.transferControlToOffscreen();
        // @ts-ignore
        const offscreenOverlay = this.overlayCanvas ? this.overlayCanvas.transferControlToOffscreen() : null;
        const transferList = offscreenOverlay ? [offscreen, offscreenOverlay] : [offscreen];
        this.worker.postMessage({
            type: 'init',
            data: {
                canvas: offscreen,
                overlayCanvas: offscreenOverlay,
                width: (rect.width || 800) * dpr,
                height: (rect.height || 600) * dpr,
                dpr
            }
        }, transferList);

        const storedThemeId = localStorage.getItem('blastdemon_stage_theme') as StageThemeId | null;
        if (storedThemeId && STAGE_THEMES.some(t => t.id === storedThemeId)) {
            this.activeThemeId = storedThemeId;
        }
        const initialTheme = STAGE_THEMES.find(t => t.id === this.activeThemeId) || STAGE_THEMES[0];
        this.setBackgroundColor(initialTheme.clearColor.r, initialTheme.clearColor.g, initialTheme.clearColor.b);

        this.themeChangeListener = (e: any) => {
            if (e?.detail?.themeId && STAGE_THEMES.some(t => t.id === e.detail.themeId)) {
                this.activeThemeId = e.detail.themeId as StageThemeId;
                const theme = STAGE_THEMES.find(t => t.id === this.activeThemeId);
                if (theme) {
                    this.setBackgroundColor(theme.clearColor.r, theme.clearColor.g, theme.clearColor.b);
                }
                const dockBgSel = document.getElementById(this.getElId('viewport-dock-bg-sel')) as HTMLSelectElement | null;
                if (dockBgSel && dockBgSel.value !== this.activeThemeId) {
                    dockBgSel.value = this.activeThemeId;
                }
                const cardBgSel = document.getElementById(this.getElId('viewport-card-bg-sel')) as HTMLSelectElement | null;
                if (cardBgSel && cardBgSel.value !== this.activeThemeId) {
                    cardBgSel.value = this.activeThemeId;
                }
            }
        };
        window.addEventListener('blastdemon-theme-change', this.themeChangeListener);

        // Diagnostic Overlay for STL Loading
        this.debugOverlay = document.createElement('div');
        this.debugOverlay.id = `viewport-debug-stl-${this.panelId}`;
        this.debugOverlay.style.position = 'absolute';
        this.debugOverlay.style.bottom = '10px';
        this.debugOverlay.style.left = '50%';
        this.debugOverlay.style.transform = 'translateX(-50%)';
        this.debugOverlay.style.color = '#ffaa00';
        this.debugOverlay.style.background = 'rgba(16, 16, 19, 0.82)';
        this.debugOverlay.style.backdropFilter = 'blur(12px)';
        this.debugOverlay.style.border = '1px solid rgba(255, 255, 255, 0.12)';
        this.debugOverlay.style.padding = '4px 8px';
        this.debugOverlay.style.borderRadius = '4px';
        this.debugOverlay.style.fontSize = '10px';
        this.debugOverlay.style.fontFamily = 'monospace';
        this.debugOverlay.style.pointerEvents = 'none';
        this.debugOverlay.style.zIndex = '100';
        this.debugOverlay.style.whiteSpace = 'nowrap';
        this.debugOverlay.style.display = 'none';
        this.debugOverlay.innerHTML = 'STL Status: Initializing...';
        this.container.appendChild(this.debugOverlay);

        this.resizeObserver = new ResizeObserver(entries => {
            for (let entry of entries) {
                const dpr = window.devicePixelRatio || 1;
                if (entry.contentRect.width > 0 && entry.contentRect.height > 0) {
                    this.worker.postMessage({
                        type: 'resize',
                        data: {
                            width: entry.contentRect.width * dpr,
                            height: entry.contentRect.height * dpr,
                            dpr
                        }
                    });
                }
            }
        });
        this.resizeObserver.observe(this.container);

        requestAnimationFrame(this.triggerResize);
        setTimeout(this.triggerResize, 100);
        setTimeout(this.triggerResize, 500);

        const net = (window as any).networkManager;
        if (net) {
            this.openListener = () => {
                // Force geometry re-request on every new broker connection
                this.currentGeometryHash = null;
                this.currentSTLPath = null;
                this.stlGeometryHashes.clear();
                this.lastSTLTransformsSig = '';
                this.syncControls();
            };
            net.onOpen(this.openListener);

            this.netCallback = (data: string | ArrayBuffer) => {
                if (typeof data === 'string') {
                    try {
                        const msg = JSON.parse(data);
                        if (msg.type === 'load_stl_response') {
                            // Check model ID if we have a definite binding, otherwise accept all
                            const myModelId = this.getCurrentModelId();
                            if (msg.modelId && myModelId && msg.modelId !== myModelId) return;
                            if (msg.status === 'success' && msg.vertices) {
                                if (this.debugOverlay) {
                                    this.debugOverlay.innerHTML = `Load: OK (${(msg.vertices.length / 3).toFixed(0)} verts from model ${msg.modelId})`;
                                }
                                const verts = new Float32Array(msg.vertices);
                                const flags = msg.subtractive_flags ? new Float32Array(msg.subtractive_flags) : null;
                                const filePath = msg.filePath || '';
                                if (filePath) {
                                    this.cachedSTLs.set(filePath, { vertices: verts, flags });
                                }
                                this.cachedSTL = { vertices: verts, meshId: filePath };
                                const curModel = this.stateManager.getAllModels().find(m => m.id === (msg.modelId || this.getCurrentModelId()));
                                const stlNodes = this.getAllSTLGeometryNodes(curModel);
                                const matchingEntries = stlNodes.filter(e => e.filePath === filePath || resolveResourcePath(e.filePath, curModel?.filename) === filePath);
                                if (matchingEntries.length > 0) {
                                    for (const entry of matchingEntries) {
                                        this.worker.postMessage({
                                            type: 'setSTLGeometry',
                                            data: {
                                                id: entry.node.id,
                                                meshId: filePath,
                                                filePath: entry.filePath,
                                                vertices: verts,
                                                subtractive_flags: flags,
                                                stlTransform: entry.transform
                                            }
                                        });
                                    }
                                } else if (stlNodes.length === 0) {
                                    const geomNode = this.getGeometryNode();
                                    const stlTransform = geomNode ? {
                                        node_id: geomNode.id,
                                        stl_file: geomNode.parameters.stl_file || '',
                                        origin_mode: geomNode.parameters.origin_mode || 'CAD Origin',
                                        scale_x: Number(geomNode.parameters.scale_x ?? 1.0),
                                        scale_y: Number(geomNode.parameters.scale_y ?? 1.0),
                                        scale_z: Number(geomNode.parameters.scale_z ?? 1.0),
                                        pos_x: Number(geomNode.parameters.pos_x ?? 0.0),
                                        pos_y: Number(geomNode.parameters.pos_y ?? 0.0),
                                        pos_z: Number(geomNode.parameters.pos_z ?? 0.0),
                                        rot_x: Number(geomNode.parameters.rot_x ?? 0.0),
                                        rot_y: Number(geomNode.parameters.rot_y ?? 0.0),
                                        rot_z: Number(geomNode.parameters.rot_z ?? 0.0),
                                        visible: geomNode.parameters.visible !== false && !geomNode.parameters.hidden,
                                        hidden: geomNode.parameters.hidden === true || geomNode.parameters.visible === false
                                    } : undefined;
                                    this.worker.postMessage({
                                        type: 'setSTLGeometry',
                                        data: { id: geomNode?.id || filePath, meshId: filePath, vertices: verts, subtractive_flags: flags, stlTransform }
                                    });
                                }
                            } else {
                                if (this.debugOverlay) {
                                    this.debugOverlay.innerHTML = `Load: ERROR (${msg.error})`;
                                }
                                console.error("[Viewport] Failed to load geometry:", msg.error);
                                // Allow the next sync to retry instead of staying stuck with no mesh.
                                this.stlGeometryHashes.clear();
                            }
                        } else if (msg.type === 'obstacles_mesh') {
                            const myModelId = this.getCurrentModelId();
                            if (msg.modelId && myModelId && msg.modelId !== myModelId) return;
                            if (msg.vertices && msg.cells) {
                                const verts = new Float32Array(msg.vertices);
                                const cells = new Int32Array(msg.cells);
                                this.worker.postMessage({
                                    type: 'setObstaclesGeometry',
                                    data: { vertices: verts, cells: cells }
                                });
                            }
                        }
                    } catch (e) {}
                }
            };
            net.onMessage(this.netCallback);
        }

        const currentModelId = this.getCurrentModelId();
        const cachedConfig = (currentModelId ? this.stateManager.getTelemetry(currentModelId + "-config-3d") : null)
            || (this.viewportNodeId ? this.stateManager.getTelemetry(this.viewportNodeId + "-config-3d") : null);
        if (cachedConfig) {
            this.updateTelemetry(cachedConfig, currentModelId || undefined);
        }

        this.stateListener = () => this.syncControls();
        this.stateManager.onStateChange(this.stateListener);
        this.stateManager.onDerivedStatsChanged(() => {
            const badge = this.container.querySelector('[data-viewport-mpm-badge="true"]');
            const st = this.getTargetModel();
            if (badge && st) {
                const mpmDomain = st.nodes.find(n => isParticleDomain3DNode(n.type) || n.type === 'MPMDomain2D');
                if (mpmDomain) {
                    const mc = resolveMPMCounts(mpmDomain, st as any);
                    const live = mc.liveStats;
                    const totalPts = (live && live.activeParticles > 0) ? live.activeParticles : (mc.connectedParticles ?? 0);
                    const vramMB = (live && live.vramTotalMB > 0) ? live.vramTotalMB : (mc.estTotalVramMB ?? mc.totalVramMB ?? 0);
                    const vramStr = vramMB >= 1024 ? `${(vramMB / 1024).toFixed(2)}GB` : `${vramMB.toFixed(1)}MB`;
                    const tag = (live && live.activeParticles > 0) ? 'LIVE' : 'est';
                    badge.textContent = `(${totalPts.toLocaleString()} pts ${tag} | ${vramStr} VRAM)`;
                }
            }
        });

        this.modelStatusListener = (modelId: string, status: any) => {
            if (status === 'UNINITIALIZED' || status === 'INCOMPLETE') {
                this.resetSimulationData(modelId);
                this.dispatchFEMObjectsToWorker();
                this.dispatchMPMObjectsToWorker();
                this.syncControls(false);
            } else if (status === 'PAUSED' || status === 'INITIALIZED' || status === 'TERMINATED') {
                if (this.workerTimer) {
                    clearTimeout(this.workerTimer);
                    this.workerTimer = null;
                }
                this.isWorkerBusy = false;
                this.drainNextPendingFrame();
            }
        };
        this.stateManager.onModelStatusChange(this.modelStatusListener);

        this.buildColorbarContainer();
        this.buildTopControlsBar();
        this.buildControlsOverlay();
        this.buildBottomControlsDock();
        this.syncControls();
    }

    private initInteraction() {
        let isDragging = false;
        let dragMode: 'orbit' | 'pan' = 'orbit';
        let lastX = 0;
        let lastY = 0;
        let downX = 0;
        let downY = 0;
        let downTime = 0;
        let downButton = 0;

        let pendingInputRaf: number | null = null;
        let pendingDy = 0;
        let pendingDpx = 0;
        let pendingDpy = 0;
        let pendingDrx = 0;
        let pendingDry = 0;

        const flushInput = () => {
            pendingInputRaf = null;
            if (pendingDy === 0 && pendingDpx === 0 && pendingDpy === 0 && pendingDrx === 0 && pendingDry === 0) {
                return;
            }
            const data: any = {};
            if (pendingDy !== 0) {
                data.dy = pendingDy;
                pendingDy = 0;
            }
            if (pendingDpx !== 0 || pendingDpy !== 0) {
                data.dpx = pendingDpx;
                data.dpy = pendingDpy;
                pendingDpx = 0;
                pendingDpy = 0;
            }
            if (pendingDrx !== 0 || pendingDry !== 0) {
                data.drx = pendingDrx;
                data.dry = pendingDry;
                pendingDrx = 0;
                pendingDry = 0;
            }
            this.worker.postMessage({ type: 'input', data });
        };

        const scheduleFlushInput = () => {
            if (pendingInputRaf === null) {
                pendingInputRaf = requestAnimationFrame(flushInput);
            }
        };

        this.canvas.addEventListener('contextmenu', (e) => {
            e.preventDefault();
        });

        this.canvas.addEventListener('mousedown', (e) => {
            e.stopPropagation();
            e.preventDefault();
            if (document.activeElement !== this.container) {
                this.container.focus({ preventScroll: true });
            }
            this.stateManager.setFocusedViewport(this.viewportNodeId, this.panelId);
            downX = e.clientX;
            downY = e.clientY;
            downTime = performance.now();
            downButton = e.button;

            if (e.button === 0 && e.ctrlKey) {
                const rect = this.canvas.getBoundingClientRect();
                const dpr = window.devicePixelRatio || 1;
                const mouseX = (e.clientX - rect.left) * dpr;
                const mouseY = (e.clientY - rect.top) * dpr;
                this.worker.postMessage({
                    type: 'setRotationCenterFromClick',
                    data: { mouseX, mouseY, screenX: e.clientX, screenY: e.clientY }
                });
                return;
            }
            isDragging = true;
            lastX = e.clientX;
            lastY = e.clientY;
            if (e.button === 2 || e.shiftKey || e.button === 1) {
                dragMode = 'pan';
            } else {
                dragMode = 'orbit';
            }
        });

        window.addEventListener('mousemove', (e) => {
            if (!isDragging) return;
            const dx = e.clientX - lastX;
            const dy = e.clientY - lastY;
            lastX = e.clientX;
            lastY = e.clientY;
            
            if (dragMode === 'pan') {
                pendingDpx += dx;
                pendingDpy += dy;
            } else {
                pendingDrx += dy;
                pendingDry += dx;
            }
            scheduleFlushInput();
        });

        window.addEventListener('mouseup', (e) => {
            if (isDragging) {
                isDragging = false;
                if (pendingInputRaf !== null) {
                    cancelAnimationFrame(pendingInputRaf);
                    flushInput();
                }
                const dist = Math.hypot(e.clientX - downX, e.clientY - downY);
                const dt = performance.now() - downTime;
                // If short click with minimal motion (< 14px, < 800ms)
                if (dist < 14 && dt < 800) {
                    const rect = this.canvas.getBoundingClientRect();
                    const dpr = window.devicePixelRatio || 1;
                    const mouseX = (e.clientX - rect.left) * dpr;
                    const mouseY = (e.clientY - rect.top) * dpr;
                    this.worker.postMessage({
                        type: 'pickObject',
                        data: {
                            mouseX,
                            mouseY,
                            button: downButton,
                            screenX: e.clientX,
                            screenY: e.clientY
                        }
                    });
                }
            }
        });

        // Mouse-over / hover selection in the 3D viewport is disabled per user preference.
        // Explicit click selection remains active via pickObject on mouseup.
        this.canvas.addEventListener('mouseleave', () => {
            this.worker.postMessage({
                type: 'hoverObject',
                data: { clear: true }
            });
            this.hideHoverBadge();
            this.canvas.style.cursor = 'default';
        });

        this.canvas.addEventListener('wheel', (e) => {
            e.preventDefault();
            e.stopPropagation();
            e.stopImmediatePropagation();
            pendingDy += e.deltaY;
            scheduleFlushInput();
        }, { passive: false });
    }

    private hudChipEl: HTMLDivElement | null = null;

    private getOrCreateHudChip(): HTMLDivElement {
        if (!this.hudChipEl) {
            this.hudChipEl = document.createElement('div');
            this.hudChipEl.className = 'viewport-object-hud-chip';
            if (this.container) {
                this.container.appendChild(this.hudChipEl);
            } else {
                document.body.appendChild(this.hudChipEl);
            }
        }
        return this.hudChipEl;
    }

    private showHoverBadge(label: string): void {
        const chip = this.getOrCreateHudChip();
        chip.textContent = `🔍 ${label}`;
        chip.classList.remove('is-selected');
        chip.style.opacity = '1';
        chip.style.transform = 'translateY(0)';
    }

    private hideHoverBadge(): void {
        if (this.hudChipEl) {
            this.hudChipEl.style.opacity = '0';
            this.hudChipEl.style.transform = 'translateY(-4px)';
        }
    }

    private handleObjectHovered(data: any) {
        if (data && data.hit) {
            this.canvas.style.cursor = 'pointer';
            this.showHoverBadge(data.label || data.objectType);
        } else {
            this.canvas.style.cursor = 'default';
            this.hideHoverBadge();
        }
    }

    private showCameraToast(text: string): void {
        document.querySelectorAll('.viewport-pick-toast').forEach(el => el.remove());
        const toast = document.createElement('div');
        toast.className = 'viewport-pick-toast';
        toast.textContent = text;

        if (this.container) {
            this.container.appendChild(toast);
        } else {
            document.body.appendChild(toast);
        }

        setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transform = 'translateY(-6px)';
            setTimeout(() => toast.remove(), 350);
        }, 1200);
    }

    private handleObjectPicked(data: any) {
        if (!data) return;
        const { hit, objectType, objectId, sliceIndex, gaugeIndex, label, screenX, screenY, button } = data;

        if (button === 0) {
            // LEFT CLICK: Select & Focus DAG Node & Slice
            if (hit) {
                const targetModel = this.getTargetModel();
                let matchedNode: any = null;
                let matchedChildId: string | undefined = undefined;
                let pickedLabel = label;
                if (targetModel && targetModel.nodes) {
                    if (objectType === 'Slice') {
                        matchedNode = this.getSlicesCarrierNode() || this.getViewportNode();
                        const sIdx = sliceIndex ?? 0;
                        const slices = this.getSlices();
                        const slice = slices[sIdx];
                        const axisStr = slice ? ` (${getSliceAxisLabel(slice.axis)})` : '';
                        const sliceLabel = label || `Slice #${sIdx}${axisStr}`;
                        this.stateManager.setSelectedSliceIndex(sIdx);
                        const tc = (window as any).transportController;
                        if (tc) {
                            tc.setActiveSliceIndex?.(sIdx);
                            tc.setSelectedObject?.({
                                objectType: 'Slice',
                                sliceIndex: sIdx,
                                label: sliceLabel,
                                nodeId: matchedNode?.id
                            });
                        }
                    } else {
                        this.stateManager.setSelectedSliceIndex(null);
                        if (objectType === 'VirtualGauges3D') {
                            matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                          targetModel.nodes.find((n: any) => n.type === 'VirtualGauges' || n.type === 'VirtualGauges3D' || n.type === 'VirtualGauge') || null;
                        } else if (objectType === 'Charge3D') {
                            matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                          targetModel.nodes.find((n: any) => n.type === 'Charge3D' || n.type === 'Charge2D' || n.type === 'ExplosiveMaterial' || n.type === 'Remap1DTo3DNode' || n.type === 'Remap2DTo3DNode' || n.type === 'Remap3DTo3DNode') || null;
                        } else if (objectType === 'DetonatorLocation3D' || objectType === 'TriggerLocation3D' || objectType === 'TriggerLocation') {
                            matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                          targetModel.nodes.find((n: any) => n.type === 'TriggerLocation3D' || n.type === 'TriggerLocation' || n.type === 'DetonatorLocation3D' || n.type === 'DetonatorLocation') || null;
                        } else if (objectType === 'FEMObject3D') {
                            const femObjNodes = targetModel.nodes.filter((n: any) => n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D');
                            matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                          (objectId !== undefined && !isNaN(Number(objectId)) ? femObjNodes[Math.round(Number(objectId))] : null) ||
                                          femObjNodes[0] ||
                                          targetModel.nodes.find((n: any) => n.type === 'FEMDomain3D') || null;
                        } else if (objectType === 'MPMObject3D' || objectType === 'SPHObject3D' || objectType === 'MPMObject2D') {
                            const discovered = this.getDiscoveredMPMObjects(targetModel);
                            const matchedDisc = discovered.find((d: any) => d.id === objectId) ||
                                                (objectId !== undefined && !isNaN(Number(objectId)) ? discovered[Math.round(Number(objectId))] : null);
                            if (matchedDisc) {
                                matchedNode = targetModel.nodes.find((n: any) => n.id === matchedDisc.node_id) || null;
                                matchedChildId = matchedDisc.child_id;
                                if (matchedDisc.name) pickedLabel = matchedDisc.name;
                            } else {
                                const mpmObjNodes = targetModel.nodes.filter((n: any) => isParticleObject3DNode(n.type) || n.type === 'MPMObject2D');
                                matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                              (objectId !== undefined && !isNaN(Number(objectId)) ? mpmObjNodes[Math.round(Number(objectId))] : null) ||
                                              targetModel.nodes.find((n: any) => (isParticleObject3DNode(n.type) || n.type === 'MPMObject2D') && String(n.parameters?.object_id) === String(objectId)) ||
                                              mpmObjNodes[0] ||
                                              targetModel.nodes.find((n: any) => n.type === 'MarineHarbourDomain') ||
                                              targetModel.nodes.find((n: any) => isParticleDomain3DNode(n.type)) || null;
                            }
                        } else if (objectType === 'STLGeometry') {
                            matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                          targetModel.nodes.find((n: any) => n.type === 'STLGeometry') ||
                                          targetModel.nodes.find((n: any) => n.type === 'PrimitiveGeometry3D') || null;
                        } else if (objectType === 'PrimitiveGeometry3D' || objectType === 'Obstacle' || objectType === 'Obstacles' || objectType === 'Obstacle3D') {
                            matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                          targetModel.nodes.find((n: any) => n.type === 'PrimitiveGeometry3D' || n.type === 'Obstacle') ||
                                          targetModel.nodes.find((n: any) => n.type === 'STLGeometry') ||
                                          targetModel.nodes.find((n: any) => n.type === 'CFDSolver3D') ||
                                          this.getViewportNode() || null;
                        } else if (isDomainMesh3DNode(objectType)) {
                            matchedNode = targetModel.nodes.find((n: any) => isDomainMesh3DNode(n.type) || n.type === 'Mesh3D' || n.type === 'CFDSolver3D') || null;
                        }
                    }
                }

                if (matchedNode) {
                    this.stateManager.setSelectedNode(matchedNode.id);
                }

                const selLabel = pickedLabel || (objectType === 'Obstacle' ? 'Immersed Obstacle' : objectType);
                const chip = this.getOrCreateHudChip();
                chip.textContent = `🎯 ${selLabel}`;
                chip.classList.add('is-selected');
                chip.style.opacity = '1';
                chip.style.transform = 'translateY(0)';

                this.showCameraToast(`Selected: ${selLabel}`);

                const tc = (window as any).transportController;
                if (tc) {
                    tc.setSelectedObject?.({
                        objectType,
                        objectId,
                        sliceIndex,
                        gaugeIndex,
                        label: selLabel,
                        nodeId: matchedNode?.id,
                        childId: matchedChildId
                    });
                    if (tc.setSelectedObjectDetails) {
                        tc.setSelectedObjectDetails({
                            objectType,
                            objectId,
                            sliceIndex,
                            gaugeIndex,
                            label: selLabel,
                            nodeId: matchedNode?.id,
                            childId: matchedChildId
                        });
                    }
                }
                const pb = (window as any).pipelineBrowser;
                if (pb) {
                    if (matchedChildId) {
                        pb.setSelectedChildId?.(matchedChildId);
                    } else {
                        pb.setSelectedChildId?.(null);
                    }
                }
            } else {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.setSelectedNode(vp.id);
                    this.stateManager.setSelectedSliceIndex(null);
                }
                if (this.hudChipEl) {
                    this.hudChipEl.style.opacity = '0';
                    this.hudChipEl.style.transform = 'translateY(-4px)';
                }
                const tc = (window as any).transportController;
                if (tc) {
                    tc.setSelectedObject?.(null);
                    if (tc.setSelectedObjectDetails) {
                        tc.setSelectedObjectDetails(null);
                    }
                }
            }
        } else if (button === 2) {
            // RIGHT CLICK: Context Menu
            this.showContextMenu(data, screenX, screenY);
        }
    }

    private showContextMenu(data: any, screenX: number, screenY: number): void {
        document.querySelectorAll('.viewport-3d-context-menu').forEach(el => el.remove());

        const menu = document.createElement('div');
        menu.className = 'viewport-3d-context-menu';

        const { hit, objectType, objectId, sliceIndex, label } = data || {};

        if (hit) {
            const header = document.createElement('div');
            header.className = 'vcm-header';
            header.innerHTML = `
                <span class="vcm-icon">📦</span>
                <span class="vcm-title">${label || objectType}</span>
                <span class="vcm-type-badge">${objectType}</span>
            `;
            menu.appendChild(header);

            const targetModel = this.getTargetModel();
            let matchedNode: any = null;
            if (targetModel && targetModel.nodes) {
                if (objectType === 'Slice') matchedNode = this.getSlicesCarrierNode() || this.getViewportNode();
                else if (objectType === 'VirtualGauges3D') matchedNode = targetModel.nodes.find((n: any) => n.type === 'VirtualGauges' || n.type === 'VirtualGauges3D') || null;
                else if (objectType === 'Charge3D') matchedNode = targetModel.nodes.find((n: any) => n.type === 'Charge3D' || n.type === 'Remap1DTo3DNode' || n.type === 'Remap2DTo3DNode' || n.type === 'Remap3DTo3DNode') || null;
                else if (objectType === 'DetonatorLocation3D' || objectType === 'TriggerLocation3D' || objectType === 'TriggerLocation') matchedNode = targetModel.nodes.find((n: any) => n.type === 'TriggerLocation3D' || n.type === 'TriggerLocation' || n.type === 'DetonatorLocation3D' || n.type === 'DetonatorLocation') || null;
                else if (objectType === 'FEMObject3D') {
                    const femObjNodes = targetModel.nodes.filter((n: any) => n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D');
                    matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                  (objectId !== undefined && !isNaN(Number(objectId)) ? femObjNodes[Math.round(Number(objectId))] : null) ||
                                  femObjNodes[0] ||
                                  targetModel.nodes.find((n: any) => n.type === 'FEMDomain3D') || null;
                } else if (objectType === 'MPMObject3D' || objectType === 'SPHObject3D') {
                    const mpmObjNodes = targetModel.nodes.filter((n: any) => isParticleObject3DNode(n.type));
                    matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                  (objectId !== undefined && !isNaN(Number(objectId)) ? mpmObjNodes[Math.round(Number(objectId))] : null) ||
                                  targetModel.nodes.find((n: any) => isParticleObject3DNode(n.type) && String(n.parameters?.object_id) === String(objectId)) ||
                                  mpmObjNodes[0] ||
                                  targetModel.nodes.find((n: any) => isParticleDomain3DNode(n.type)) || null;
                }
                else if (objectType === 'STLGeometry') matchedNode = targetModel.nodes.find((n: any) => n.type === 'STLGeometry') || null;
                else if (objectType === 'PrimitiveGeometry3D' || objectType === 'Obstacle' || objectType === 'Obstacles' || objectType === 'Obstacle3D') {
                    matchedNode = targetModel.nodes.find((n: any) => n.id === objectId) ||
                                  targetModel.nodes.find((n: any) => n.type === 'PrimitiveGeometry3D' || n.type === 'Obstacle') ||
                                  targetModel.nodes.find((n: any) => n.type === 'STLGeometry') ||
                                  targetModel.nodes.find((n: any) => n.type === 'CFDSolver3D') ||
                                  this.getViewportNode() || null;
                }
                else if (isDomainMesh3DNode(objectType)) matchedNode = targetModel.nodes.find((n: any) => isDomainMesh3DNode(n.type)) || null;
            }

            // Action 1: Inspect Properties
            if (matchedNode) {
                const inspectItem = this.createContextMenuItem('🔍 Inspect Properties in Sidebar', () => {
                    this.stateManager.setSelectedNode(matchedNode.id);
                });
                menu.appendChild(inspectItem);
            }

            // Action 2: Frame Selection in Viewport
            const frameItem = this.createContextMenuItem('🎯 Frame / Focus Selection', () => {
                this.worker.postMessage({ type: 'setView', data: { pitch: 0.35, yaw: 0.78 } });
            });
            menu.appendChild(frameItem);

            const sep = document.createElement('div');
            sep.className = 'vcm-divider';
            menu.appendChild(sep);

            // Object-Specific Quick Actions
            if (objectType === 'Slice') {
                const cycleAxisItem = this.createContextMenuItem('🔄 Cycle Axis (X-Normal ➔ Y-Normal ➔ Z-Normal)', () => {
                    const vpNode = this.getViewportNode();
                    if (vpNode) {
                        const slices = [...(vpNode.parameters?.slices || [])];
                        const idx = sliceIndex ?? 0;
                        if (slices[idx]) {
                            const curAxis = slices[idx].axis || 'xy';
                            const nextAxis = (curAxis === 'yz' || curAxis === '2' || curAxis === 'x') ? 'xz' : (curAxis === 'xz' || curAxis === '1' || curAxis === 'y') ? 'xy' : 'yz';
                            slices[idx].axis = nextAxis;
                            this.stateManager.updateNodeParametersInPlace(vpNode.id, { slices });
                        }
                    }
                });
                menu.appendChild(cycleAxisItem);

                const centerSliceItem = this.createContextMenuItem('🎯 Center Slice at Domain Midpoint', () => {
                    const vpNode = this.getViewportNode();
                    if (vpNode) {
                        const slices = [...(vpNode.parameters?.slices || [])];
                        const idx = sliceIndex ?? 0;
                        if (slices[idx]) {
                            const curAxis = slices[idx].axis || 'xy';
                            const bounds = getSliceBounds(curAxis, this.getMeshNode());
                            slices[idx].offset = (bounds.min + bounds.max) / 2.0;
                            this.stateManager.updateNodeParametersInPlace(vpNode.id, { slices });
                        }
                    }
                });
                menu.appendChild(centerSliceItem);
            } else if (objectType === 'PrimitiveGeometry3D' || objectType === 'Obstacle' || objectType === 'Obstacles' || objectType === 'Obstacle3D') {
                const toggleSolidItem = this.createContextMenuItem('🧱 Toggle Solid / Wireframe Obstacle', () => {
                    const vpNode = this.getViewportNode();
                    if (vpNode) {
                        const curSolid = vpNode.parameters?.obstacles_solid !== false;
                        this.stateManager.updateNodeParametersInPlace(vpNode.id, { obstacles_solid: !curSolid });
                        this.worker.postMessage({ type: 'setConfig', data: { obstaclesSolid: !curSolid } });
                    }
                });
                menu.appendChild(toggleSolidItem);
                const toggleGridItem = this.createContextMenuItem('📐 Toggle Surface Gridlines', () => {
                    const vpNode = this.getViewportNode();
                    if (vpNode) {
                        const curGrid = vpNode.parameters?.obstacles_gridlines !== false;
                        this.stateManager.updateNodeParametersInPlace(vpNode.id, { obstacles_gridlines: !curGrid });
                        this.worker.postMessage({ type: 'setConfig', data: { obstaclesGridlines: !curGrid } });
                    }
                });
                menu.appendChild(toggleGridItem);
            } else if (objectType === 'Charge3D') {
                const shapeItem = this.createContextMenuItem('💥 Cycle Charge Geometry (Sphere / Cylinder / Block)', () => {
                    if (matchedNode) {
                        const curGeom = matchedNode.parameters?.geometry || 'SPHERE';
                        const nextGeom = curGeom === 'SPHERE' ? 'CYLINDER' : curGeom === 'CYLINDER' ? 'BOX' : 'SPHERE';
                        this.stateManager.updateNodeParameters(matchedNode.id, { geometry: nextGeom });
                    }
                });
                menu.appendChild(shapeItem);
            }
        } else {
            // Viewport Canvas Context Menu (Empty Space)
            const header = document.createElement('div');
            header.className = 'vcm-header';
            header.innerHTML = `
                <span class="vcm-icon">🎥</span>
                <span class="vcm-title">3D Viewport</span>
                <span class="vcm-type-badge">Canvas</span>
            `;
            menu.appendChild(header);

            menu.appendChild(this.createContextMenuItem('🏠 Reset Camera View', () => {
                this.snapCameraPreset('reset');
            }));

            menu.appendChild(this.createContextMenuItem('📐 Snap View: +Z (Top)', () => {
                this.alignCamera('top');
            }));

            menu.appendChild(this.createContextMenuItem('📐 Snap View: -Y (Front)', () => {
                this.alignCamera('front');
            }));

            menu.appendChild(this.createContextMenuItem('📐 Snap View: +X (Right)', () => {
                this.alignCamera('right');
            }));

            menu.appendChild(this.createContextMenuItem('⬡ Snap View: Isometric', () => {
                this.alignCamera('iso');
            }));

            const sep = document.createElement('div');
            sep.className = 'vcm-divider';
            menu.appendChild(sep);

            menu.appendChild(this.createContextMenuItem('🥞 Add Orthogonal Slice (Z-Normal)', () => {
                const vpNode = this.getViewportNode();
                if (vpNode) {
                    const slices = [...(vpNode.parameters?.slices || [])];
                    const bounds = getSliceBounds('xy', this.getMeshNode());
                    slices.push({ axis: 'xy', offset: (bounds.min + bounds.max) / 2.0, enabled: true, colormap: 'rainbow', opacity: 1.0 });
                    this.stateManager.updateNodeParametersInPlace(vpNode.id, { slices });
                }
            }));

            menu.appendChild(this.createContextMenuItem('🎯 Add Sensor Gauge Probe', () => {
                const targetModel = this.getTargetModel();
                const gaugeNode = targetModel?.nodes.find((n: any) => n.type === 'VirtualGauges3D');
                if (gaugeNode) {
                    const gauges = [...(gaugeNode.parameters?.gauges || [])];
                    gauges.push({ id: `P${gauges.length + 1}`, x: 0, y: 0, z: 0 });
                    this.stateManager.updateNodeParametersInPlace(gaugeNode.id, { gauges });
                }
            }));
        }

        // Position menu clamped to screen
        menu.style.left = `${Math.min(window.innerWidth - 220, Math.max(10, screenX))}px`;
        menu.style.top = `${Math.min(window.innerHeight - 300, Math.max(10, screenY))}px`;
        document.body.appendChild(menu);

        const closeMenu = (ev: MouseEvent | KeyboardEvent) => {
            if (ev instanceof MouseEvent && menu.contains(ev.target as HTMLElement)) return;
            menu.remove();
            window.removeEventListener('mousedown', closeMenu);
            window.removeEventListener('keydown', onKeyDown);
        };
        const onKeyDown = (ev: KeyboardEvent) => {
            if (ev.key === 'Escape') {
                menu.remove();
                window.removeEventListener('mousedown', closeMenu);
                window.removeEventListener('keydown', onKeyDown);
            }
        };

        setTimeout(() => {
            window.addEventListener('mousedown', closeMenu);
            window.addEventListener('keydown', onKeyDown);
        }, 50);
    }

    private createContextMenuItem(label: string, onClick: () => void): HTMLElement {
        const item = document.createElement('div');
        item.className = 'vcm-item';
        item.textContent = label;
        item.addEventListener('click', (e) => {
            e.stopPropagation();
            document.querySelectorAll('.viewport-3d-context-menu').forEach(el => el.remove());
            onClick();
        });
        return item;
    }

    private getTargetModel() {
        const modelId = this.getCurrentModelId();
        if (modelId) {
            return this.stateManager.getAllModels().find(m => m.id === modelId) || null;
        }
        return this.stateManager.getActiveModel();
    }

    private buildOverlay() {
        // In-viewport floating panels removed in favor of the unified workstation control bar
    }

    private formatRangeValue(val: number, rangeSpan?: number): string {
        if (val === 0 || Math.abs(val) < 1e-12) return '0';
        const absVal = Math.abs(val);

        if (absVal >= 1e5 || absVal < 0.01) {
            const expStr = val.toExponential(2);
            return expStr.replace(/\+0?/, '').replace(/e-0/, 'e-');
        }

        if (rangeSpan !== undefined && rangeSpan > 0) {
            if (rangeSpan >= 100) return val.toFixed(0);
            if (rangeSpan >= 10) return val.toFixed(1);
            if (rangeSpan >= 1) return val.toFixed(2);
            if (rangeSpan >= 0.1) return val.toFixed(3);
            return val.toFixed(4);
        }

        if (absVal >= 100) return val.toFixed(0);
        if (absVal >= 10) return val.toFixed(1);
        if (absVal >= 1) return val.toFixed(2);
        if (absVal >= 0.1) return val.toFixed(3);
        return val.toFixed(4);
    }

    private applyButtonStyle(btn: HTMLElement) {
        btn.style.background = '#25252a';
        btn.style.color = '#ffffff';
        btn.style.border = '1px solid rgba(255, 255, 255, 0.12)';
        btn.style.borderRadius = '4px';
        btn.style.padding = '3px 7px';
        btn.style.cursor = 'pointer';
        btn.style.fontSize = '10px';
        btn.style.fontWeight = '500';
        btn.style.transition = 'background 0.2s';
        btn.onmouseover = () => btn.style.background = '#35353c';
        btn.onmouseout = () => btn.style.background = '#25252a';
    }

    private createCard(
        parent: HTMLElement,
        titleText: string,
        icon: string,
        enabledKey?: string,
        defaultEnabled: boolean = true,
        onEnableChange?: (enabled: boolean) => void
    ): { card: HTMLElement; body: HTMLElement; header: HTMLElement } {
        const card = document.createElement('div');
        card.style.background = 'rgba(255, 255, 255, 0.025)';
        card.style.border = '1px solid rgba(255, 255, 255, 0.08)';
        card.style.borderRadius = '5px';
        card.style.padding = '5px 7px';
        card.style.display = 'flex';
        card.style.flexDirection = 'column';
        card.style.gap = '4px';
        card.style.width = '100%';
        card.style.boxSizing = 'border-box';
        card.style.transition = 'border-color 0.2s, background 0.2s';
        parent.appendChild(card);

        const header = document.createElement('div');
        header.style.display = 'flex';
        header.style.justifyContent = 'space-between';
        header.style.alignItems = 'center';
        header.style.width = '100%';
        header.style.boxSizing = 'border-box';

        const titleWrap = document.createElement('div');
        titleWrap.style.display = 'flex';
        titleWrap.style.alignItems = 'center';
        titleWrap.style.gap = '5px';

        let isEnabled = defaultEnabled;
        if (enabledKey) {
            const vpNode = this.getViewportNode();
            if (vpNode) {
                isEnabled = vpNode.parameters[enabledKey] !== false;
            }
            const enableCb = document.createElement('input');
            enableCb.type = 'checkbox';
            enableCb.checked = isEnabled;
            enableCb.title = `Enable/Disable ${titleText}`;
            enableCb.style.margin = '0';
            enableCb.onchange = (e) => {
                e.stopPropagation();
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { [enabledKey]: enableCb.checked });
                    if (onEnableChange) onEnableChange(enableCb.checked);
                    this.syncControls(true);
                }
            };
            this.bindEditingEvents(enableCb);
            titleWrap.appendChild(enableCb);
        }

        const iconSpan = document.createElement('span');
        iconSpan.textContent = icon;
        iconSpan.style.fontSize = '10px';
        titleWrap.appendChild(iconSpan);

        const titleLabel = document.createElement('span');
        titleLabel.textContent = titleText;
        titleLabel.style.fontWeight = 'bold';
        titleLabel.style.fontSize = '9.5px';
        titleLabel.style.color = '#00adff';
        titleLabel.style.letterSpacing = '0.4px';
        titleLabel.style.textTransform = 'uppercase';
        titleWrap.appendChild(titleLabel);

        header.appendChild(titleWrap);

        let isExpanded = true;
        const toggleBtn = document.createElement('span');
        toggleBtn.textContent = '▲';
        toggleBtn.style.cursor = 'pointer';
        toggleBtn.style.fontSize = '8px';
        toggleBtn.style.color = '#888';
        header.appendChild(toggleBtn);

        card.appendChild(header);

        const body = document.createElement('div');
        body.style.display = 'flex';
        body.style.flexDirection = 'column';
        body.style.gap = '4px';
        body.style.width = '100%';
        body.style.boxSizing = 'border-box';
        body.style.marginTop = '2px';
        card.appendChild(body);

        toggleBtn.onclick = (e) => {
            e.stopPropagation();
            isExpanded = !isExpanded;
            body.style.display = isExpanded ? 'flex' : 'none';
            toggleBtn.textContent = isExpanded ? '▲' : '⚙️';
        };

        return { card, body, header };
    }

    private buildUnifiedControlsTable(parent: HTMLElement) {
        const vpNode = this.getViewportNode();

        // 1. Top Bar: Refresh Rate & Add Slice Button
        const topBar = document.createElement('div');
        topBar.style.display = 'flex';
        topBar.style.justifyContent = 'space-between';
        topBar.style.alignItems = 'center';
        topBar.style.gap = '6px';
        topBar.style.width = '100%';
        topBar.style.marginBottom = '6px';
        topBar.style.boxSizing = 'border-box';

        const rateRow = document.createElement('div');
        rateRow.style.display = 'flex';
        rateRow.style.alignItems = 'center';
        rateRow.style.gap = '4px';
        rateRow.style.fontSize = '10px';
        rateRow.style.color = '#aaa';
        rateRow.appendChild(document.createTextNode('Refresh Rate:'));

        const rateSel = document.createElement('select');
        rateSel.id = this.getElId('viewport-refresh-rate-sel-matrix');
        this.applySelectStyle(rateSel);
        rateSel.style.width = '145px';
        rateSel.innerHTML = `
            <option value="0.016">60 FPS (16.6ms / Max)</option>
            <option value="0.033">30 FPS (0.033s)</option>
            <option value="0.05">20 FPS (0.05s)</option>
            <option value="0.1">10 FPS (0.1s)</option>
            <option value="0.2">5 FPS (0.2s)</option>
            <option value="0.5">2 FPS (0.5s / Default)</option>
            <option value="1.0">1 FPS (1.0s)</option>
            <option value="2.0">0.5 FPS (2.0s)</option>
            <option value="5.0">0.2 FPS (5.0s)</option>
            <option value="10.0">0.1 FPS (10.0s)</option>
            <option value="20.0">0.05 FPS (20.0s)</option>
            <option value="50.0">0.02 FPS (50.0s)</option>
            <option value="100.0">0.01 FPS (100.0s)</option>
            <option value="1000.0">0.001 FPS (1000.0s)</option>
        `;
        const targetModel = this.getTargetModel();
        const initialRate = targetModel ? this.stateManager.getModelRefreshRate(targetModel.id) : (vpNode ? (vpNode.parameters.refresh_rate ?? 0.5) : 0.5);
        this.selectOptionByNumericValue(rateSel, initialRate);
        this.bindEditingEvents(rateSel, () => {
            const val = Number(rateSel.value);
            const m = this.getTargetModel();
            if (m) {
                this.stateManager.setModelRefreshRate(m.id, val);
            } else {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { refresh_rate: val });
                }
            }
            this.sendView3DConfig();
        });
        rateRow.appendChild(rateSel);

        const refreshBtn = document.createElement('button');
        refreshBtn.innerHTML = '🔄 Refresh';
        refreshBtn.title = 'Manual Telemetry Refresh: Request current state from solver and plot in 3D viewport';
        this.applyButtonStyle(refreshBtn);
        refreshBtn.onclick = () => {
            const targetModelId = this.getTargetModel()?.id || this.stateManager.getActiveModelId();
            this.sendView3DConfig();
            if (targetModelId && typeof (window as any).executeModelCommand === 'function') {
                (window as any).executeModelCommand(targetModelId, 'REFRESH');
                return;
            }
            const pb = (window as any).playbackBuffer;
            const latest = targetModelId ? pb?.getLatestFrameForModel?.(targetModelId) : pb?.getLatestFrame?.();
            if (latest) {
                if (latest.sliceBuffer) {
                    this.pushFrame(latest.sliceBuffer, latest.modelId);
                } else if (latest.buffer && latest.buffer !== latest.mpmBuffer && latest.buffer !== latest.phaseParticlesBuffer && latest.buffer !== latest.femBuffer) {
                    this.pushFrame(latest.buffer, latest.modelId);
                }
                if (latest.mpmBuffer) {
                    this.pushFrame(latest.mpmBuffer, latest.modelId);
                }
                if (latest.phaseParticlesBuffer) {
                    this.pushFrame(latest.phaseParticlesBuffer, latest.modelId);
                }
                if (latest.femBuffer) {
                    this.pushFrame(latest.femBuffer, latest.modelId);
                }
            }
        };
        rateRow.appendChild(refreshBtn);
        topBar.appendChild(rateRow);

        const addSliceBtn = document.createElement('button');
        addSliceBtn.innerHTML = '+ Add Slice';
        this.applyButtonStyle(addSliceBtn);
        addSliceBtn.onclick = () => this.addSlice();
        topBar.appendChild(addSliceBtn);

        parent.appendChild(topBar);

        // 2. Real Data Table Card
        const tableCard = document.createElement('div');
        tableCard.style.background = 'rgba(255, 255, 255, 0.02)';
        tableCard.style.border = '1px solid rgba(255, 255, 255, 0.08)';
        tableCard.style.borderRadius = '6px';
        tableCard.style.padding = '4px';
        tableCard.style.width = '100%';
        tableCard.style.boxSizing = 'border-box';
        tableCard.style.overflow = 'hidden';
        parent.appendChild(tableCard);

        const table = document.createElement('table');
        table.style.width = '100%';
        table.style.tableLayout = 'fixed';
        table.style.borderCollapse = 'collapse';
        table.style.fontSize = '9.5px';
        table.style.color = '#ccc';
        tableCard.appendChild(table);

        const thead = document.createElement('thead');
        thead.innerHTML = `
            <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.15); color: #00adff; font-weight: bold; font-size: 8.5px; text-transform: uppercase; letter-spacing: 0.5px;">
                <th style="padding: 4px 2px; text-align: center; width: 20px;" title="Visibility">👁</th>
                <th style="padding: 4px 4px; text-align: left; width: 82px;">LAYER</th>
                <th style="padding: 4px 2px; text-align: center; width: 32px;" title="Solids / Volume Surface">SOL</th>
                <th style="padding: 4px 2px; text-align: center; width: 38px;" title="Lines, Mesh Gridlines & Cell Edges">LINES</th>
                <th style="padding: 4px 2px; text-align: center; width: 34px;" title="Results / Surface Lighting / Size">RES</th>
                <th style="padding: 4px 4px; text-align: left; width: 92px;" title="Displayed Physical Quantity">QTY</th>
                <th style="padding: 4px 2px; text-align: center; width: 28px;" title="Show / Hide Quantity Colour Bar">BAR</th>
                <th style="padding: 4px 4px; text-align: center; width: 48px;">OPACITY</th>
                <th style="padding: 4px 2px; text-align: center; width: 18px;">🗑</th>
            </tr>
        `;
        table.appendChild(thead);

        const sliceTbody = document.createElement('tbody');
        table.appendChild(sliceTbody);
        this.sliceListContainer = sliceTbody;

        const staticTbody = document.createElement('tbody');
        table.appendChild(staticTbody);
        this.staticListContainer = staticTbody;

        // Render static component rows below slices
        this.buildObstacleRow(staticTbody);
        this.buildSTLRow(staticTbody);
        this.buildChargeRow(staticTbody);
        this.buildDetonatorRow(staticTbody);
        this.buildGridRow(staticTbody);
        this.buildGaugeRow(staticTbody);
        this.buildMPMParticlesTableRow(staticTbody);
        this.buildFEMMeshTableRow(staticTbody);
        this.buildBeamTableRow(staticTbody);
        this.buildLightingTableRow(staticTbody);
    }

    private activePopover: HTMLElement | null = null;
    private currentOutsideListener: ((e: MouseEvent) => void) | null = null;

    private closePopover() {
        if (this.currentOutsideListener) {
            window.removeEventListener('mousedown', this.currentOutsideListener);
            this.currentOutsideListener = null;
        }
        if (this.activePopover) {
            this.activePopover.remove();
            this.activePopover = null;
        }
    }

    private showPopover(targetEl: HTMLElement, contentBuilder: (popover: HTMLElement) => void) {
        this.closePopover();

        const popover = document.createElement('div');
        popover.className = 'viewport-controls-popover';
        popover.style.position = 'fixed';
        popover.style.zIndex = '99999';
        popover.style.background = '#181c24';
        popover.style.border = '1px solid #00adff';
        popover.style.borderRadius = '5px';
        popover.style.padding = '6px';
        popover.style.boxShadow = '0 6px 20px rgba(0, 0, 0, 0.7)';
        popover.style.fontSize = '9.5px';
        popover.style.color = '#eee';
        popover.style.minWidth = '130px';

        contentBuilder(popover);

        document.body.appendChild(popover);
        this.activePopover = popover;

        const rect = targetEl.getBoundingClientRect();
        let top = rect.bottom + 4;
        let left = rect.left;

        popover.style.visibility = 'hidden';
        const popRect = popover.getBoundingClientRect();
        if (left + popRect.width > window.innerWidth - 10) {
            left = window.innerWidth - popRect.width - 10;
        }
        if (top + popRect.height > window.innerHeight - 10) {
            top = rect.top - popRect.height - 4;
        }
        popover.style.left = `${Math.max(10, left)}px`;
        popover.style.top = `${Math.max(10, top)}px`;
        popover.style.visibility = 'visible';

        const onClickOutside = (e: MouseEvent) => {
            const target = e.target as any;
            if (popover && !popover.contains(target) && !targetEl.contains(target)) {
                this.closePopover();
            }
        };
        this.currentOutsideListener = onClickOutside;
        setTimeout(() => {
            if (this.activePopover === popover) {
                window.addEventListener('mousedown', onClickOutside);
            }
        }, 10);
    }

    private getQuantityOptionsForContext(context: 'cfd' | 'mpm' | 'fem' | 'beam'): Array<{ id: string; label: string }> {
        const cfdQuantities = [
            { id: 'pressure', label: '📊 Pressure' },
            { id: 'density', label: '⚖️ Density' },
            { id: 'velocity', label: '💨 Speed' },
            { id: 'energy', label: '🔥 Energy' },
            { id: 'species1', label: '💥 Reacted' },
            { id: 'species2', label: '🧪 Unreacted' },
            { id: 'species3', label: '🌬️ Air' },
            { id: 'peak_overpressure', label: '📈 Pk Overpress' },
            { id: 'peak_impulse', label: '⏱️ Pk Impulse' }
        ];

        const mpmQuantities = [
            { id: 'vonMises', label: '🛡️ Von Mises' },
            { id: 'plastic_strain', label: '🔨 Plastic Strain' },
            { id: 'damage', label: '💥 Damage' },
            { id: 'temperature', label: '🌡️ Temperature' },
            { id: 'cluster_id', label: '🧩 Fragments' },
            { id: 'density', label: '⚖️ Density' },
            { id: 'pressure', label: '📊 Pressure' },
            { id: 'has_failed', label: '⚠️ Failure' },
            { id: 'object_id', label: '🆔 Object ID' },
            { id: 'velocity', label: '💨 Speed' }
        ];

        const femQuantities = [
            { id: 'vonMises', label: '🛡️ Von Mises' },
            { id: 'plasticStrain', label: '🔨 Plastic Strain' },
            { id: 'pressure', label: '📊 Pressure' },
            { id: 'velocity', label: '💨 Velocity' },
            { id: 'damage', label: '💥 Damage' }
        ];

        const beamQuantities = [
            { id: 'plasticStrain', label: '🔨 Plastic Strain (εp)' },
            { id: 'vonMises', label: '🛡️ Axial / Eff Stress' },
            { id: 'momentOrForce', label: '📐 Moment / Force' },
            { id: 'velocity', label: '💨 Velocity' },
            { id: 'damage', label: '💥 Failure / Erosion' }
        ];

        if (context === 'mpm') return mpmQuantities;
        if (context === 'fem') return femQuantities;
        if (context === 'beam') return beamQuantities;
        return cfdQuantities;
    }

    private showQuantityPopover(targetEl: HTMLElement, currentQty: string, context: 'cfd' | 'mpm' | 'fem' | 'beam', onSelect: (qty: string) => void) {
        const quantities = this.getQuantityOptionsForContext(context);

        this.showPopover(targetEl, (popover) => {
            const title = document.createElement('div');
            title.textContent = 'Select Quantity';
            title.style.fontWeight = 'bold';
            title.style.color = '#00adff';
            title.style.marginBottom = '6px';
            title.style.fontSize = '9px';
            title.style.textTransform = 'uppercase';
            popover.appendChild(title);

            quantities.forEach(q => {
                const item = document.createElement('div');
                item.textContent = q.label;
                item.style.padding = '3px 6px';
                item.style.borderRadius = '3px';
                item.style.cursor = 'pointer';
                item.style.background = q.id === currentQty ? '#007acc' : 'transparent';
                item.style.color = q.id === currentQty ? '#fff' : '#ccc';
                item.onmouseenter = () => { if (q.id !== currentQty) item.style.background = 'rgba(255,255,255,0.1)'; };
                item.onmouseleave = () => { if (q.id !== currentQty) item.style.background = 'transparent'; };
                item.onclick = (e) => {
                    e.stopPropagation();
                    onSelect(q.id);
                    this.closePopover();
                };
                popover.appendChild(item);
            });
        });
    }

    private showColormapPopover(targetEl: HTMLElement, currentCmap: string, onSelect: (cmap: string) => void) {
        const normCurrent = normalizeColormapId(currentCmap);

        this.showPopover(targetEl, (popover) => {
            const title = document.createElement('div');
            title.textContent = 'Select Colormap';
            title.style.fontWeight = 'bold';
            title.style.color = '#00adff';
            title.style.marginBottom = '6px';
            title.style.fontSize = '9px';
            title.style.textTransform = 'uppercase';
            popover.appendChild(title);

            COLORMAP_OPTIONS.forEach(c => {
                const item = document.createElement('div');
                item.style.display = 'flex';
                item.style.alignItems = 'center';
                item.style.justifyContent = 'space-between';
                item.style.gap = '8px';
                item.style.padding = '3px 6px';
                item.style.borderRadius = '3px';
                item.style.cursor = 'pointer';
                item.style.background = c.id === normCurrent ? '#007acc' : 'transparent';
                item.style.color = c.id === normCurrent ? '#fff' : '#ccc';

                const nameSpan = document.createElement('span');
                nameSpan.textContent = c.label;
                item.appendChild(nameSpan);

                const swatch = document.createElement('div');
                swatch.style.width = '40px';
                swatch.style.height = '10px';
                swatch.style.borderRadius = '2px';
                swatch.style.background = buildColormapCSSGradient(c.id, 'to right', 0, true);
                swatch.style.border = '1px solid rgba(255,255,255,0.3)';
                item.appendChild(swatch);

                item.onmouseenter = () => { if (c.id !== normCurrent) item.style.background = 'rgba(255,255,255,0.1)'; };
                item.onmouseleave = () => { if (c.id !== normCurrent) item.style.background = 'transparent'; };
                item.onclick = (e) => {
                    e.stopPropagation();
                    onSelect(c.id);
                    this.closePopover();
                };
                popover.appendChild(item);
            });
        });
    }

    private showOpacityPopover(targetEl: HTMLElement, currentVal: number, onChange: (opac: number) => void) {
        this.showPopover(targetEl, (popover) => {
            const title = document.createElement('div');
            title.textContent = 'Opacity Preset';
            title.style.fontWeight = 'bold';
            title.style.color = '#00adff';
            title.style.marginBottom = '6px';
            title.style.fontSize = '9px';
            title.style.textTransform = 'uppercase';
            popover.appendChild(title);

            const grid = document.createElement('div');
            grid.style.display = 'grid';
            grid.style.gridTemplateColumns = '1fr 1fr 1fr';
            grid.style.gap = '4px';
            grid.style.marginBottom = '6px';

            const presets = [1.0, 0.75, 0.50, 0.25, 0.10, 0.0];
            presets.forEach(p => {
                const btn = document.createElement('button');
                btn.textContent = `${Math.round(p * 100)}%`;
                this.applyButtonStyle(btn);
                btn.style.fontSize = '8.5px';
                btn.style.padding = '2px 0';
                if (Math.abs(p - currentVal) < 0.04) {
                    btn.style.background = '#007acc';
                    btn.style.borderColor = '#00adff';
                }
                btn.onclick = (e) => {
                    e.stopPropagation();
                    onChange(p);
                    this.closePopover();
                };
                grid.appendChild(btn);
            });
            popover.appendChild(grid);

            const customRow = document.createElement('div');
            customRow.style.display = 'flex';
            customRow.style.alignItems = 'center';
            customRow.style.gap = '4px';
            const numInp = document.createElement('input');
            numInp.type = 'number';
            numInp.min = '0';
            numInp.max = '1';
            numInp.step = '0.05';
            numInp.value = String(currentVal);
            this.applyInputStyle(numInp);
            numInp.style.width = '60px';
            numInp.onchange = () => {
                const val = Math.max(0, Math.min(1, Number(numInp.value)));
                onChange(val);
                this.closePopover();
            };
            customRow.appendChild(document.createTextNode('Custom:'));
            customRow.appendChild(numInp);
            popover.appendChild(customRow);
        });
    }

    private getEmpiricalRange(): { min: number, max: number } | null {
        if (this.latestEmpiricalRange && isFinite(this.latestEmpiricalRange.min) && isFinite(this.latestEmpiricalRange.max)) {
            return this.latestEmpiricalRange;
        }
        if (this.latestSliceRanges && this.latestSliceRanges.length > 0) {
            let min = Infinity;
            let max = -Infinity;
            this.latestSliceRanges.forEach(r => {
                if (r && isFinite(r.min) && isFinite(r.max)) {
                    if (r.min < min) min = r.min;
                    if (r.max > max) max = r.max;
                }
            });
            if (min !== Infinity && max !== -Infinity) {
                return { min, max };
            }
        }
        return null;
    }

    private showRangePopover(targetEl: HTMLElement, qtyName: string, minVal: number, maxVal: number, autoScale: boolean, logScale: boolean, onApply?: (minV: number, maxV: number, autoV: boolean, logV: boolean) => void) {
        this.showPopover(targetEl, (popover) => {
            const title = document.createElement('div');
            title.textContent = `Scale (${qtyName})`;
            title.style.fontWeight = 'bold';
            title.style.color = '#00adff';
            title.style.marginBottom = '6px';
            title.style.fontSize = '9px';
            title.style.textTransform = 'uppercase';
            popover.appendChild(title);

            // Auto & Log toggles
            const togglesRow = document.createElement('div');
            togglesRow.style.display = 'flex';
            togglesRow.style.gap = '8px';
            togglesRow.style.marginBottom = '8px';

            const autoLbl = document.createElement('label');
            autoLbl.style.display = 'flex';
            autoLbl.style.alignItems = 'center';
            autoLbl.style.gap = '3px';
            autoLbl.style.cursor = 'pointer';
            const autoCb = document.createElement('input');
            autoCb.type = 'checkbox';
            autoCb.checked = autoScale;
            autoLbl.appendChild(autoCb);
            autoLbl.appendChild(document.createTextNode('Auto'));
            togglesRow.appendChild(autoLbl);

            const logLbl = document.createElement('label');
            logLbl.style.display = 'flex';
            logLbl.style.alignItems = 'center';
            logLbl.style.gap = '3px';
            logLbl.style.cursor = 'pointer';
            const logCb = document.createElement('input');
            logCb.type = 'checkbox';
            logCb.checked = logScale;
            logLbl.appendChild(logCb);
            logLbl.appendChild(document.createTextNode('Log'));
            togglesRow.appendChild(logLbl);

            popover.appendChild(togglesRow);

            // Min & Max inputs
            const inputsGrid = document.createElement('div');
            inputsGrid.style.display = 'grid';
            inputsGrid.style.gridTemplateColumns = '40px 1fr';
            inputsGrid.style.gap = '4px';
            inputsGrid.style.alignItems = 'center';
            inputsGrid.style.marginBottom = '8px';

            const minLbl = document.createElement('span');
            minLbl.textContent = 'Min:';
            const minInp = document.createElement('input');
            minInp.type = 'number';
            minInp.value = String(minVal);
            this.applyInputStyle(minInp);
            minInp.disabled = autoScale;

            const maxLbl = document.createElement('span');
            maxLbl.textContent = 'Max:';
            const maxInp = document.createElement('input');
            maxInp.type = 'number';
            maxInp.value = String(maxVal);
            this.applyInputStyle(maxInp);
            maxInp.disabled = autoScale;

            const commitRange = () => {
                const minV = Number(minInp.value);
                const maxV = Number(maxInp.value);
                if (!isNaN(minV) && !isNaN(maxV) && onApply) {
                    onApply(minV, maxV, autoCb.checked, logCb.checked);
                }
            };

            autoCb.onchange = () => {
                minInp.disabled = autoCb.checked;
                maxInp.disabled = autoCb.checked;
                if (!autoCb.checked) {
                    const emp = this.getEmpiricalRange();
                    if (emp) {
                        minInp.value = String(emp.min);
                        maxInp.value = String(emp.max);
                    }
                }
                commitRange();
            };
            logCb.onchange = () => {
                commitRange();
            };

            minInp.oninput = minInp.onchange = () => {
                if (autoCb.checked) {
                    autoCb.checked = false;
                    minInp.disabled = false;
                    maxInp.disabled = false;
                }
                commitRange();
            };
            maxInp.oninput = maxInp.onchange = () => {
                if (autoCb.checked) {
                    autoCb.checked = false;
                    minInp.disabled = false;
                    maxInp.disabled = false;
                }
                commitRange();
            };

            minInp.onkeydown = maxInp.onkeydown = (e: KeyboardEvent) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    commitRange();
                    this.closePopover();
                }
            };

            inputsGrid.appendChild(minLbl);
            inputsGrid.appendChild(minInp);
            inputsGrid.appendChild(maxLbl);
            inputsGrid.appendChild(maxInp);
            popover.appendChild(inputsGrid);

            // Set to Current Button
            const empRange = this.getEmpiricalRange();
            const setBtn = document.createElement('button');
            setBtn.textContent = empRange ? `🎯 Set to Current [${this.formatRangeValue(empRange.min)}, ${this.formatRangeValue(empRange.max)}]` : '🎯 Set to Current';
            this.applyButtonStyle(setBtn);
            setBtn.style.width = '100%';
            setBtn.style.marginBottom = '6px';
            setBtn.style.background = 'rgba(0, 173, 255, 0.15)';
            setBtn.style.border = '1px solid #00adff';
            setBtn.style.color = '#00adff';
            setBtn.style.fontSize = '9px';
            setBtn.style.padding = '4px 0';
            setBtn.onclick = (e) => {
                e.stopPropagation();
                const curEmp = this.getEmpiricalRange();
                if (curEmp) {
                    autoCb.checked = false;
                    minInp.disabled = false;
                    maxInp.disabled = false;
                    minInp.value = String(curEmp.min);
                    maxInp.value = String(curEmp.max);
                    commitRange();
                }
            };
            popover.appendChild(setBtn);

            const applyBtn = document.createElement('button');
            applyBtn.textContent = 'Apply Scale';
            this.applyButtonStyle(applyBtn);
            applyBtn.style.width = '100%';
            applyBtn.onclick = (e) => {
                e.stopPropagation();
                commitRange();
                this.closePopover();
            };
            popover.appendChild(applyBtn);
        });
    }

    private showAmbientPopover(targetEl: HTMLElement, currentVal: number, onChange: (val: number) => void) {
        this.showPopover(targetEl, (popover) => {
            const title = document.createElement('div');
            title.textContent = 'Ambient Level';
            title.style.fontWeight = 'bold';
            title.style.color = '#00adff';
            title.style.marginBottom = '6px';
            title.style.fontSize = '9px';
            title.style.textTransform = 'uppercase';
            popover.appendChild(title);

            const grid = document.createElement('div');
            grid.style.display = 'grid';
            grid.style.gridTemplateColumns = '1fr 1fr 1fr';
            grid.style.gap = '4px';
            grid.style.marginBottom = '6px';

            const presets = [
                { val: 0.10, label: '10%' },
                { val: 0.30, label: '30%' },
                { val: 0.50, label: '50%' },
                { val: 0.70, label: '70%' },
                { val: 0.85, label: '85%' },
                { val: 1.00, label: '100%' }
            ];
            presets.forEach(p => {
                const btn = document.createElement('button');
                btn.textContent = p.label;
                this.applyButtonStyle(btn);
                btn.style.fontSize = '8.5px';
                btn.style.padding = '2px 0';
                if (Math.abs(p.val - currentVal) < 0.04) {
                    btn.style.background = '#007acc';
                    btn.style.borderColor = '#00adff';
                }
                btn.onclick = (e) => {
                    e.stopPropagation();
                    onChange(p.val);
                    this.closePopover();
                };
                grid.appendChild(btn);
            });
            popover.appendChild(grid);

            const customRow = document.createElement('div');
            customRow.style.display = 'flex';
            customRow.style.alignItems = 'center';
            customRow.style.gap = '4px';
            const numInp = document.createElement('input');
            numInp.type = 'number';
            numInp.min = '0';
            numInp.max = '1';
            numInp.step = '0.05';
            numInp.value = String(currentVal);
            this.applyInputStyle(numInp);
            numInp.style.width = '60px';
            numInp.oninput = () => {
                const valStr = numInp.value.trim();
                if (valStr !== '') {
                    const val = Number(valStr);
                    if (!isNaN(val)) {
                        onChange(Math.max(0, Math.min(1, val)));
                    }
                }
            };
            numInp.onkeydown = (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    const val = Math.max(0, Math.min(1, Number(numInp.value)));
                    onChange(val);
                    this.closePopover();
                }
            };
            customRow.appendChild(document.createTextNode('Custom:'));
            customRow.appendChild(numInp);
            popover.appendChild(customRow);
        });
    }

    private showSpecularPopover(targetEl: HTMLElement, currentVal: number, onChange: (val: number) => void) {
        this.showPopover(targetEl, (popover) => {
            const title = document.createElement('div');
            title.textContent = 'Specular Level';
            title.style.fontWeight = 'bold';
            title.style.color = '#00adff';
            title.style.marginBottom = '6px';
            title.style.fontSize = '9px';
            title.style.textTransform = 'uppercase';
            popover.appendChild(title);

            const grid = document.createElement('div');
            grid.style.display = 'grid';
            grid.style.gridTemplateColumns = '1fr 1fr 1fr';
            grid.style.gap = '4px';
            grid.style.marginBottom = '6px';

            const presets = [
                { val: 0.00, label: '0%' },
                { val: 0.20, label: '20%' },
                { val: 0.40, label: '40%' },
                { val: 0.60, label: '60%' },
                { val: 0.80, label: '80%' },
                { val: 1.00, label: '100%' }
            ];
            presets.forEach(p => {
                const btn = document.createElement('button');
                btn.textContent = p.label;
                this.applyButtonStyle(btn);
                btn.style.fontSize = '8.5px';
                btn.style.padding = '2px 0';
                if (Math.abs(p.val - currentVal) < 0.04) {
                    btn.style.background = '#007acc';
                    btn.style.borderColor = '#00adff';
                }
                btn.onclick = (e) => {
                    e.stopPropagation();
                    onChange(p.val);
                    this.closePopover();
                };
                grid.appendChild(btn);
            });
            popover.appendChild(grid);

            const customRow = document.createElement('div');
            customRow.style.display = 'flex';
            customRow.style.alignItems = 'center';
            customRow.style.gap = '4px';
            const numInp = document.createElement('input');
            numInp.type = 'number';
            numInp.min = '0';
            numInp.max = '1';
            numInp.step = '0.05';
            numInp.value = String(currentVal);
            this.applyInputStyle(numInp);
            numInp.style.width = '60px';
            numInp.oninput = () => {
                const valStr = numInp.value.trim();
                if (valStr !== '') {
                    const val = Number(valStr);
                    if (!isNaN(val)) {
                        onChange(Math.max(0, Math.min(1, val)));
                    }
                }
            };
            numInp.onkeydown = (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    const val = Math.max(0, Math.min(1, Number(numInp.value)));
                    onChange(val);
                    this.closePopover();
                }
            };
            customRow.appendChild(document.createTextNode('Custom:'));
            customRow.appendChild(numInp);
            popover.appendChild(customRow);
        });
    }

    private showAOPopover(targetEl: HTMLElement) {
        this.showPopover(targetEl, (popover) => {
            const vp = this.getViewportNode();
            const p = vp?.parameters || {};
            const curEnabled = p.aoEnabled !== false;
            const curRadius = Number(p.aoRadius ?? 0.15);
            const curIntensity = Number(p.aoIntensity ?? 1.2);
            const curSphereAO = p.aoSphereImpostor !== false;

            popover.style.width = '210px';

            const title = document.createElement('div');
            title.textContent = '✨ Screen-Space Ambient Occlusion';
            title.style.fontWeight = 'bold';
            title.style.color = '#00adff';
            title.style.marginBottom = '8px';
            title.style.fontSize = '9px';
            title.style.textTransform = 'uppercase';
            popover.appendChild(title);

            // Master Toggle Row
            const toggleRow = document.createElement('div');
            toggleRow.style.display = 'flex';
            toggleRow.style.alignItems = 'center';
            toggleRow.style.justifyContent = 'space-between';
            toggleRow.style.marginBottom = '8px';
            toggleRow.style.fontSize = '9px';
            toggleRow.style.color = '#ccc';

            const toggleLabel = document.createElement('span');
            toggleLabel.textContent = 'Enable SSAO Shadows:';
            const toggleCb = document.createElement('input');
            toggleCb.type = 'checkbox';
            toggleCb.checked = curEnabled;
            toggleCb.onchange = () => {
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { aoEnabled: toggleCb.checked });
                    this.worker.postMessage({ type: 'setConfig', data: { aoEnabled: toggleCb.checked } });
                }
            };
            toggleRow.appendChild(toggleLabel);
            toggleRow.appendChild(toggleCb);
            popover.appendChild(toggleRow);

            // Radius Slider
            const rRow = document.createElement('div');
            rRow.style.marginBottom = '6px';
            rRow.style.fontSize = '9px';
            const rLabel = document.createElement('div');
            rLabel.textContent = `Sampling Radius: ${(curRadius * 100).toFixed(0)}cm`;
            rLabel.style.color = '#aaa';
            rLabel.style.marginBottom = '2px';
            const rSlider = document.createElement('input');
            rSlider.type = 'range';
            rSlider.min = '1';
            rSlider.max = '100';
            rSlider.value = String(Math.round(curRadius * 100));
            rSlider.style.width = '100%';
            rSlider.oninput = () => {
                const rVal = Number(rSlider.value) / 100.0;
                rLabel.textContent = `Sampling Radius: ${rSlider.value}cm`;
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { aoRadius: rVal });
                    this.worker.postMessage({ type: 'setConfig', data: { aoRadius: rVal } });
                }
            };
            rRow.appendChild(rLabel);
            rRow.appendChild(rSlider);
            popover.appendChild(rRow);

            // Intensity Slider
            const intRow = document.createElement('div');
            intRow.style.marginBottom = '6px';
            intRow.style.fontSize = '9px';
            const intLabel = document.createElement('div');
            intLabel.textContent = `Shadow Intensity: ${Math.round(curIntensity * 100)}%`;
            intLabel.style.color = '#aaa';
            intLabel.style.marginBottom = '2px';
            const intSlider = document.createElement('input');
            intSlider.type = 'range';
            intSlider.min = '10';
            intSlider.max = '300';
            intSlider.value = String(Math.round(curIntensity * 100));
            intSlider.style.width = '100%';
            intSlider.oninput = () => {
                const iVal = Number(intSlider.value) / 100.0;
                intLabel.textContent = `Shadow Intensity: ${intSlider.value}%`;
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { aoIntensity: iVal });
                    this.worker.postMessage({ type: 'setConfig', data: { aoIntensity: iVal } });
                }
            };
            intRow.appendChild(intLabel);
            intRow.appendChild(intSlider);
            popover.appendChild(intRow);

            // Sphere Impostor AO Toggle
            const sphereRow = document.createElement('div');
            sphereRow.style.display = 'flex';
            sphereRow.style.alignItems = 'center';
            sphereRow.style.justifyContent = 'space-between';
            sphereRow.style.marginTop = '6px';
            sphereRow.style.fontSize = '9px';
            sphereRow.style.color = '#ccc';

            const particlePrefix = isModelSphContext(this.getTargetModel()?.nodes) ? 'γ-SPH' : 'MPM';
            const sphereLabel = document.createElement('span');
            sphereLabel.textContent = `${particlePrefix} Sphere Impostor AO:`;
            const sphereCb = document.createElement('input');
            sphereCb.type = 'checkbox';
            sphereCb.checked = curSphereAO;
            sphereCb.onchange = () => {
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { aoSphereImpostor: sphereCb.checked });
                    this.worker.postMessage({ type: 'setConfig', data: { aoSphereImpostor: sphereCb.checked } });
                }
            };
            sphereRow.appendChild(sphereLabel);
            sphereRow.appendChild(sphereCb);
            popover.appendChild(sphereRow);

            // Particle Render Mode Dropdown
            const curRenderMode = p.mpmParticleRenderMode || 'auto';
            const modeRow = document.createElement('div');
            modeRow.style.display = 'flex';
            modeRow.style.flexDirection = 'column';
            modeRow.style.gap = '3px';
            modeRow.style.marginTop = '6px';

            const modeLabel = document.createElement('span');
            modeLabel.textContent = `${particlePrefix} Render Mode:`;
            modeLabel.style.fontSize = '9px';
            modeLabel.style.color = '#ccc';

            const modeSelect = document.createElement('select');
            modeSelect.style.width = '100%';
            modeSelect.style.background = '#181818';
            modeSelect.style.color = '#fff';
            modeSelect.style.border = '1px solid #444';
            modeSelect.style.borderRadius = '3px';
            modeSelect.style.padding = '3px 6px';
            modeSelect.style.fontSize = '9px';

            [
                { value: 'auto', label: 'Auto (Hardware Points >100k / Spheres)' },
                { value: 'points', label: 'Fast Hardware Points (10M+)' },
                { value: 'spheres', label: 'Billboard Spheres' }
            ].forEach(opt => {
                const o = document.createElement('option');
                o.value = opt.value;
                o.textContent = opt.label;
                o.selected = opt.value === curRenderMode;
                modeSelect.appendChild(o);
            });

            modeSelect.onchange = () => {
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { mpmParticleRenderMode: modeSelect.value });
                    this.worker.postMessage({ type: 'setConfig', data: { mpmParticleRenderMode: modeSelect.value } });
                    this.syncControls(true);
                }
            };

            modeRow.appendChild(modeLabel);
            modeRow.appendChild(modeSelect);
            popover.appendChild(modeRow);

            // MPM Particle Diameter Controls (SI Units: meters)
            const autoDiam = this.getAutoParticleDiameter();
            const curDiam = Number(p.mpmParticleDiameter && p.mpmParticleDiameter > 0 ? p.mpmParticleDiameter : autoDiam);
            const mpmDiamRow = document.createElement('div');
            mpmDiamRow.style.display = 'flex';
            mpmDiamRow.style.flexDirection = 'column';
            mpmDiamRow.style.gap = '5px';
            mpmDiamRow.style.marginTop = '8px';
            mpmDiamRow.style.borderTop = '1px solid rgba(255,255,255,0.08)';
            mpmDiamRow.style.paddingTop = '6px';

            const diamHeader = document.createElement('div');
            diamHeader.style.display = 'flex';
            diamHeader.style.justifyContent = 'space-between';
            diamHeader.style.alignItems = 'center';

            const diamLabel = document.createElement('span');
            diamLabel.style.fontSize = '9px';
            diamLabel.style.color = '#aaa';
            diamLabel.textContent = `Sphere Diameter (m):`;

            diamHeader.appendChild(diamLabel);
            mpmDiamRow.appendChild(diamHeader);

            const formatSI = (d: number) => {
                if (!isFinite(d) || d <= 0) return '0 m';
                if (d >= 0.01) return `${d.toFixed(3)} m`;
                if (d >= 0.001) return `${d.toFixed(4).replace(/0+$/, '')} m`;
                if (d >= 0.0001) return `${d.toFixed(5).replace(/0+$/, '')} m`;
                return `${d.toExponential(2)} m`;
            };

            // Float input + Default button row
            const inputRow = document.createElement('div');
            inputRow.style.display = 'flex';
            inputRow.style.gap = '4px';
            inputRow.style.alignItems = 'center';

            const diamInput = document.createElement('input');
            diamInput.type = 'number';
            diamInput.step = '0.0001';
            diamInput.min = '0.00001';
            diamInput.value = String(curDiam);
            diamInput.placeholder = 'Diameter in meters (m)';
            diamInput.style.flex = '1';
            diamInput.style.background = '#181818';
            diamInput.style.color = '#fff';
            diamInput.style.border = '1px solid #444';
            diamInput.style.borderRadius = '3px';
            diamInput.style.padding = '3px 6px';
            diamInput.style.fontSize = '10px';

            const defaultBtn = document.createElement('button');
            defaultBtn.textContent = `Default (Ø ${formatSI(autoDiam)})`;
            this.applyButtonStyle(defaultBtn);
            defaultBtn.style.fontSize = '8.5px';
            defaultBtn.style.padding = '3px 6px';
            defaultBtn.style.color = '#00adff';
            defaultBtn.style.fontWeight = 'bold';
            defaultBtn.title = 'Set diameter to non-overlapping spacing from initial meshing (Δx / ∛ppc)';

            inputRow.appendChild(diamInput);
            inputRow.appendChild(defaultBtn);
            mpmDiamRow.appendChild(inputRow);

            const diamSlider = document.createElement('input');
            diamSlider.type = 'range';
            diamSlider.min = '0.0001';
            diamSlider.max = '0.0500';
            diamSlider.step = '0.0001';
            diamSlider.value = String(Math.max(0.0001, Math.min(0.0500, curDiam)));
            diamSlider.style.width = '100%';

            const applyDiameter = (dVal: number) => {
                diamInput.value = String(dVal);
                diamSlider.value = String(Math.max(0.0001, Math.min(0.0500, dVal)));
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { mpmParticleDiameter: dVal });
                    this.worker.postMessage({ type: 'setConfig', data: { mpmParticleDiameter: dVal } });
                    this.syncControls(true);
                }
            };

            diamInput.onchange = () => {
                const d = parseFloat(diamInput.value);
                if (isFinite(d) && d > 0) {
                    applyDiameter(d);
                }
            };
            diamInput.onkeydown = (ev) => {
                if (ev.key === 'Enter') {
                    const d = parseFloat(diamInput.value);
                    if (isFinite(d) && d > 0) {
                        applyDiameter(d);
                    }
                }
            };

            diamSlider.oninput = () => {
                const d = parseFloat(diamSlider.value);
                applyDiameter(d);
            };

            defaultBtn.onclick = () => {
                applyDiameter(autoDiam);
            };
            mpmDiamRow.appendChild(diamSlider);

            // Presets row in SI units (meters)
            const presetsRow = document.createElement('div');
            presetsRow.style.display = 'flex';
            presetsRow.style.gap = '3px';
            presetsRow.style.flexWrap = 'wrap';
            [0.0005, 0.001, 0.002, 0.0025, 0.005, 0.010, 0.020].forEach(pM => {
                const pBtn = document.createElement('button');
                pBtn.textContent = formatSI(pM);
                this.applyButtonStyle(pBtn);
                pBtn.style.fontSize = '8px';
                pBtn.style.padding = '1px 3px';
                pBtn.onclick = () => {
                    applyDiameter(pM);
                };
                presetsRow.appendChild(pBtn);
            });
            mpmDiamRow.appendChild(presetsRow);
            popover.appendChild(mpmDiamRow);
        });
    }

    private showGaugeSizePopover(targetEl: HTMLElement, currentVal: number, onChange: (val: number) => void) {
        this.showPopover(targetEl, (popover) => {
            popover.style.width = '210px';

            const title = document.createElement('div');
            title.textContent = '🎯 Gauge Sphere Size';
            title.style.fontWeight = 'bold';
            title.style.color = '#00adff';
            title.style.marginBottom = '4px';
            title.style.fontSize = '9px';
            title.style.textTransform = 'uppercase';
            popover.appendChild(title);

            const sub = document.createElement('div');
            sub.textContent = 'Size in multiples of cell size (dx):';
            sub.style.fontSize = '8.5px';
            sub.style.color = '#aaa';
            sub.style.marginBottom = '6px';
            popover.appendChild(sub);

            const grid = document.createElement('div');
            grid.style.display = 'grid';
            grid.style.gridTemplateColumns = '1fr 1fr 1fr';
            grid.style.gap = '4px';
            grid.style.marginBottom = '8px';

            const presets = [
                { val: 0.25, label: '0.25x' },
                { val: 0.50, label: '0.50x' },
                { val: 1.00, label: '1.00x' },
                { val: 1.50, label: '1.50x' },
                { val: 2.00, label: '2.00x' },
                { val: 3.00, label: '3.00x' }
            ];

            presets.forEach(p => {
                const btn = document.createElement('button');
                btn.textContent = p.label;
                this.applyButtonStyle(btn);
                btn.style.fontSize = '8.5px';
                btn.style.padding = '2px 0';
                if (Math.abs(p.val - currentVal) < 0.05) {
                    btn.style.background = '#007acc';
                    btn.style.borderColor = '#00adff';
                }
                btn.onclick = (e) => {
                    e.stopPropagation();
                    onChange(p.val);
                    this.closePopover();
                };
                grid.appendChild(btn);
            });
            popover.appendChild(grid);

            // Slider & Readout
            const sliderHeader = document.createElement('div');
            sliderHeader.style.display = 'flex';
            sliderHeader.style.justifyContent = 'space-between';
            sliderHeader.style.fontSize = '8.5px';
            sliderHeader.style.color = '#aaa';
            sliderHeader.style.marginBottom = '3px';

            const sliderLbl = document.createElement('span');
            sliderLbl.textContent = 'Multiplier:';
            const sliderValSpan = document.createElement('span');
            sliderValSpan.style.color = '#00adff';
            sliderValSpan.style.fontWeight = 'bold';
            sliderValSpan.textContent = `${currentVal.toFixed(2)}x cell`;

            sliderHeader.appendChild(sliderLbl);
            sliderHeader.appendChild(sliderValSpan);
            popover.appendChild(sliderHeader);

            const slider = document.createElement('input');
            slider.type = 'range';
            slider.min = '0.1';
            slider.max = '5.0';
            slider.step = '0.05';
            slider.value = String(currentVal);
            slider.style.width = '100%';
            slider.style.accentColor = '#00adff';
            slider.style.cursor = 'pointer';
            slider.style.marginBottom = '8px';

            let numInp: HTMLInputElement | null = null;

            const updateVal = (v: number) => {
                sliderValSpan.textContent = `${v.toFixed(2)}x cell`;
                if (numInp) numInp.value = v.toFixed(2);
                onChange(v);
            };

            slider.oninput = () => {
                updateVal(Number(slider.value));
            };
            popover.appendChild(slider);

            // Exact numeric entry
            const customRow = document.createElement('div');
            customRow.style.display = 'flex';
            customRow.style.alignItems = 'center';
            customRow.style.gap = '6px';
            customRow.style.fontSize = '8.5px';

            const numLbl = document.createElement('span');
            numLbl.textContent = 'Exact (cell dx):';

            numInp = document.createElement('input');
            numInp.type = 'number';
            numInp.min = '0.05';
            numInp.max = '10.0';
            numInp.step = '0.05';
            numInp.value = currentVal.toFixed(2);
            this.applyInputStyle(numInp);
            numInp.style.width = '65px';
            numInp.style.fontSize = '9px';
            numInp.oninput = () => {
                const valStr = numInp!.value.trim();
                if (valStr !== '') {
                    const v = Number(valStr);
                    if (!isNaN(v) && v > 0) {
                        slider.value = String(v);
                        sliderValSpan.textContent = `${v.toFixed(2)}x cell`;
                        onChange(v);
                    }
                }
            };
            numInp.onkeydown = (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    let v = Number(numInp!.value);
                    if (!isNaN(v) && v > 0) {
                        onChange(v);
                    }
                    this.closePopover();
                }
            };

            customRow.appendChild(numLbl);
            customRow.appendChild(numInp);
            popover.appendChild(customRow);
        });
    }

    private showSlicePositionPopover(targetEl: HTMLElement, sliceIndex: number, slice: any, meshNode: any) {
        this.showPopover(targetEl, (popover) => {
            popover.style.width = '250px';

            const title = document.createElement('div');
            title.style.fontWeight = 'bold';
            title.style.marginBottom = '6px';
            title.style.color = '#00adff';
            title.style.fontSize = '9px';
            title.style.textTransform = 'uppercase';
            title.innerHTML = `🔪 Slice #${sliceIndex + 1} Plane & Position`;
            popover.appendChild(title);

            // 1. Plane Buttons (XY, XZ, YZ)
            const planeLabel = document.createElement('div');
            planeLabel.style.fontSize = '8.5px';
            planeLabel.style.color = '#aaa';
            planeLabel.style.marginBottom = '3px';
            planeLabel.textContent = 'Slice Plane Orientation:';
            popover.appendChild(planeLabel);

            const planeRow = document.createElement('div');
            planeRow.style.display = 'flex';
            planeRow.style.gap = '4px';
            planeRow.style.marginBottom = '8px';

            const planes = [
                { id: 'yz', label: 'X-Normal' },
                { id: 'xz', label: 'Y-Normal' },
                { id: 'xy', label: 'Z-Normal' }
            ];

            let currentAxis = slice.axis || 'xy';
            const planeBtns: Record<string, HTMLButtonElement> = {};

            planes.forEach(p => {
                const btn = document.createElement('button');
                btn.textContent = p.label;
                this.applyButtonStyle(btn);
                btn.style.flex = '1';
                btn.style.fontSize = '8.5px';
                btn.style.padding = '3px 0';
                if (p.id === currentAxis) {
                    btn.style.background = '#007acc';
                    btn.style.borderColor = '#00adff';
                    btn.style.color = '#fff';
                }
                planeBtns[p.id] = btn;
                planeRow.appendChild(btn);
            });
            popover.appendChild(planeRow);

            // 2. Position Slider & Live Reading
            let bounds = getSliceBounds(currentAxis, meshNode);
            let curOffset = Number(slice.offset ?? (bounds.min + bounds.max) / 2.0);

            const posHeader = document.createElement('div');
            posHeader.style.display = 'flex';
            posHeader.style.justifyContent = 'space-between';
            posHeader.style.alignItems = 'center';
            posHeader.style.fontSize = '8.5px';
            posHeader.style.color = '#aaa';
            posHeader.style.marginBottom = '4px';

            const posLbl = document.createElement('span');
            posLbl.textContent = 'Offset Position:';
            const posValSpan = document.createElement('span');
            posValSpan.style.color = '#00adff';
            posValSpan.style.fontWeight = 'bold';
            posValSpan.textContent = `${curOffset.toFixed(3)} m`;

            posHeader.appendChild(posLbl);
            posHeader.appendChild(posValSpan);
            popover.appendChild(posHeader);

            const slider = document.createElement('input');
            slider.type = 'range';
            slider.min = bounds.min.toString();
            slider.max = bounds.max.toString();
            slider.step = Math.max(0.0001, (bounds.max - bounds.min) / 200).toString();
            slider.value = String(curOffset);
            slider.style.width = '100%';
            slider.style.accentColor = '#00adff';
            slider.style.cursor = 'pointer';
            slider.style.marginBottom = '8px';

            let numInp: HTMLInputElement | null = null;
            const presetBtns: HTMLButtonElement[] = [];

            const updatePresetHighlights = (v: number) => {
                const span = bounds.max - bounds.min;
                const presets = [0.00, 0.25, 0.50, 0.75, 1.00];
                presetBtns.forEach((btn, pIdx) => {
                    const pVal = bounds.min + presets[pIdx] * span;
                    if (Math.abs(v - pVal) < Math.max(span * 0.02, 1e-4)) {
                        btn.style.background = '#007acc';
                        btn.style.borderColor = '#00adff';
                        btn.style.color = '#fff';
                    } else {
                        btn.style.background = '#25252a';
                        btn.style.borderColor = 'rgba(255, 255, 255, 0.12)';
                        btn.style.color = '#ffffff';
                    }
                });
            };

            const updatePos = (v: number, immediateNetwork: boolean = false) => {
                curOffset = v;
                posValSpan.textContent = `${v.toFixed(3)} m`;
                if (numInp && document.activeElement !== numInp) {
                    numInp.value = v.toFixed(3);
                }
                updatePresetHighlights(v);
                this.updateSliceProperty(sliceIndex, { offset: v }, immediateNetwork);
            };

            slider.oninput = () => {
                updatePos(Number(slider.value), false);
            };
            slider.onchange = () => {
                updatePos(Number(slider.value), true);
            };
            popover.appendChild(slider);

            // Plane button click event (updates in-place without closing popover)
            planes.forEach(p => {
                const btn = planeBtns[p.id];
                btn.onclick = (e) => {
                    e.stopPropagation();
                    if (currentAxis === p.id) return;
                    currentAxis = p.id;
                    planes.forEach(otherP => {
                        const otherBtn = planeBtns[otherP.id];
                        if (otherP.id === currentAxis) {
                            otherBtn.style.background = '#007acc';
                            otherBtn.style.borderColor = '#00adff';
                            otherBtn.style.color = '#fff';
                        } else {
                            otherBtn.style.background = '#25252a';
                            otherBtn.style.borderColor = 'rgba(255, 255, 255, 0.12)';
                            otherBtn.style.color = '#ffffff';
                        }
                    });

                    bounds = getSliceBounds(currentAxis, meshNode);
                    const newOffset = (bounds.min + bounds.max) / 2.0;
                    slider.min = bounds.min.toString();
                    slider.max = bounds.max.toString();
                    slider.step = Math.max(0.0001, (bounds.max - bounds.min) / 200).toString();
                    slider.value = String(newOffset);
                    if (numInp) {
                        numInp.min = bounds.min.toString();
                        numInp.max = bounds.max.toString();
                        numInp.value = newOffset.toFixed(3);
                    }
                    updatePos(newOffset, true);
                    this.updateSliceProperty(sliceIndex, { axis: currentAxis, offset: newOffset }, true);
                };
            });

            // 3. Quick Preset Percentages
            const presetRow = document.createElement('div');
            presetRow.style.display = 'flex';
            presetRow.style.gap = '3px';
            presetRow.style.marginBottom = '8px';

            const presets = [
                { frac: 0.00, label: '0%' },
                { frac: 0.25, label: '25%' },
                { frac: 0.50, label: '50%' },
                { frac: 0.75, label: '75%' },
                { frac: 1.00, label: '100%' }
            ];

            presets.forEach(pr => {
                const btn = document.createElement('button');
                btn.textContent = pr.label;
                this.applyButtonStyle(btn);
                btn.style.flex = '1';
                btn.style.fontSize = '8.5px';
                btn.style.padding = '2px 0';
                presetBtns.push(btn);

                btn.onclick = (e) => {
                    e.stopPropagation();
                    const pVal = bounds.min + pr.frac * (bounds.max - bounds.min);
                    slider.value = String(pVal);
                    updatePos(pVal, true);
                };
                presetRow.appendChild(btn);
            });
            updatePresetHighlights(curOffset);
            popover.appendChild(presetRow);

            // 4. Exact Value Entry
            const customRow = document.createElement('div');
            customRow.style.display = 'flex';
            customRow.style.alignItems = 'center';
            customRow.style.gap = '6px';
            customRow.style.fontSize = '8.5px';

            const numLbl = document.createElement('span');
            numLbl.textContent = 'Exact (m):';

            numInp = document.createElement('input');
            numInp.type = 'number';
            numInp.min = bounds.min.toString();
            numInp.max = bounds.max.toString();
            numInp.step = '0.001';
            numInp.value = curOffset.toFixed(3);
            this.applyInputStyle(numInp);
            numInp.style.width = '75px';
            numInp.style.fontSize = '9px';
            numInp.oninput = () => {
                const valStr = numInp!.value.trim();
                if (valStr !== '') {
                    const v = Number(valStr);
                    if (!isNaN(v)) {
                        const clamped = Math.max(bounds.min, Math.min(bounds.max, v));
                        slider.value = String(clamped);
                        updatePos(clamped, false);
                    }
                }
            };
            numInp.onchange = () => {
                const valStr = numInp!.value.trim();
                if (valStr !== '') {
                    const v = Number(valStr);
                    if (!isNaN(v)) {
                        const clamped = Math.max(bounds.min, Math.min(bounds.max, v));
                        slider.value = String(clamped);
                        updatePos(clamped, true);
                    }
                }
            };
            numInp.onkeydown = (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    let v = Number(numInp!.value);
                    if (!isNaN(v)) {
                        v = Math.max(bounds.min, Math.min(bounds.max, v));
                        updatePos(v, true);
                    }
                    this.closePopover();
                }
            };

            customRow.appendChild(numLbl);
            customRow.appendChild(numInp);
            popover.appendChild(customRow);
        });
    }

    public getQuantityContourStyle(qty: string): QuantityContourStyle {
        const vpNode = this.getViewportNode();
        return getQuantityStyle(vpNode?.parameters || {}, qty);
    }

    public getLiveQuantityRange(rawQty: string, preferEmpirical: boolean = false): [number, number] {
        const cQty = canonicalizeQuantity(rawQty);
        const vpNode = this.getViewportNode();
        const params = vpNode?.parameters || {};
        const style = getQuantityStyle(params, cQty);

        if (!style.autoScale && !preferEmpirical) {
            return [style.minVal, style.maxVal];
        }

        const liveQRange = this.latestQuantityRanges?.[cQty] || this.latestQuantityRanges?.[rawQty];
        if (liveQRange && isFinite(liveQRange[0]) && isFinite(liveQRange[1]) && liveQRange[1] > liveQRange[0]) {
            return [liveQRange[0], liveQRange[1]];
        }

        let empMin = Infinity;
        let empMax = -Infinity;
        const mergeEmp = (r?: { min: number; max: number } | null) => {
            if (r && isFinite(r.min) && isFinite(r.max) && r.max > r.min) {
                if (r.min < empMin) empMin = r.min;
                if (r.max > empMax) empMax = r.max;
            }
        };

        const slices = params.slices || [];
        slices.forEach((s: any, idx: number) => {
            if (s.enabled !== false && canonicalizeQuantity(s.quantities?.[0] || 'pressure') === cQty) {
                mergeEmp(this.latestSliceRanges?.[idx] || this.latestEmpiricalRange);
            }
        });
        if (canonicalizeQuantity(params.obstacles_quantity || 'pressure') === cQty) {
            mergeEmp(this.latestObstaclesRange);
        }
        if (canonicalizeQuantity(params.stl_quantity || 'pressure') === cQty) {
            mergeEmp(this.latestSTLRange);
        }
        if (canonicalizeQuantity(params.mpmParticleQuantity || 'vonMises') === cQty) {
            mergeEmp(this.latestMPMRange);
        }
        if (canonicalizeQuantity(params.femQuantity || 'vonMises') === cQty) {
            mergeEmp(this.latestFEMRange);
        }
        if (canonicalizeQuantity(params.beamQuantity || 'plasticStrain') === cQty) {
            mergeEmp(this.latestBeamRange);
        }

        if (isFinite(empMin) && isFinite(empMax) && empMax > empMin) {
            return [empMin, empMax];
        }
        return [style.minVal, style.maxVal];
    }

    public updateQuantityContourStyle(qty: string, patch: Partial<QuantityContourStyle>): void {
        const vpNode = this.getViewportNode();
        if (!vpNode) return;

        const effectivePatch: Partial<QuantityContourStyle> = { ...patch };
        if (effectivePatch.autoScale === false && effectivePatch.minVal === undefined && effectivePatch.maxVal === undefined) {
            const [liveMin, liveMax] = this.getLiveQuantityRange(qty, true);
            if (isFinite(liveMin) && isFinite(liveMax) && liveMax > liveMin) {
                effectivePatch.minVal = liveMin;
                effectivePatch.maxVal = liveMax;
            }
        }

        const { canonicalQty, nextStyle: style, updates: paramUpdates } = applyQuantityStyleUpdate(vpNode.parameters, qty, effectivePatch);
        const mergedParams = { ...vpNode.parameters, ...paramUpdates };

        if (!style.autoScale) {
            if (!this.latestQuantityRanges) this.latestQuantityRanges = {};
            this.latestQuantityRanges[canonicalQty] = [style.minVal, style.maxVal];
            this.latestQuantityRanges[qty] = [style.minVal, style.maxVal];
            if (canonicalQty === 'velocity') this.latestQuantityRanges['speed'] = [style.minVal, style.maxVal];
        }

        this.stateManager.updateNodeParametersInPlace(vpNode.id, paramUpdates);
        this.needsSlicesRebuild = true;
        this.worker.postMessage({
            type: 'setConfig',
            data: {
                quantityStyles: buildAllQuantityStylesMap(mergedParams),
                quantityRanges: paramUpdates.quantity_ranges,
                quantityAutoScales: paramUpdates.quantity_auto_scales,
                quantityLogScales: paramUpdates.quantity_log_scales,
                quantityColormaps: paramUpdates.quantity_colormaps,
                slices: paramUpdates.slices,
                stlColormap: paramUpdates.stl_colormap,
                stlMinVal: paramUpdates.stl_min_val,
                stlMaxVal: paramUpdates.stl_max_val,
                stlAutoScale: paramUpdates.stl_auto_scale,
                stlLogScale: paramUpdates.stl_log_scale,
                stlSamplingMode: paramUpdates.stl_sampling_mode,
                stlContourLevels: paramUpdates.stl_contour_levels,
                stlSmoothContours: paramUpdates.stl_smooth_contours,
                obstaclesColormap: paramUpdates.obstacles_colormap,
                obstaclesMinVal: paramUpdates.obstacles_min_val,
                obstaclesMaxVal: paramUpdates.obstacles_max_val,
                obstaclesAutoScale: paramUpdates.obstacles_auto_scale,
                obstaclesLogScale: paramUpdates.obstacles_log_scale,
                obstaclesInterpolate: paramUpdates.obstacles_interpolate,
                obstaclesContourLevels: paramUpdates.obstacles_contour_levels,
                obstaclesSmoothContours: paramUpdates.obstacles_smooth_contours,
                mpmParticleColormap: paramUpdates.mpmParticleColormap,
                mpmParticleMinVal: paramUpdates.mpmParticleMinVal,
                mpmParticleMaxVal: paramUpdates.mpmParticleMaxVal,
                mpmParticleAutoScale: paramUpdates.mpmParticleAutoScale,
                mpmParticleLogScale: paramUpdates.mpmParticleLogScale,
                mpmContourLevels: paramUpdates.mpmContourLevels,
                mpmSmoothContours: paramUpdates.mpmSmoothContours,
                femColormap: paramUpdates.femColormap,
                femMinVal: paramUpdates.femMinVal,
                femMaxVal: paramUpdates.femMaxVal,
                femAutoScale: paramUpdates.femAutoScale,
                femLogScale: paramUpdates.femLogScale,
                femInterpolate: paramUpdates.femInterpolate,
                femContourLevels: paramUpdates.femContourLevels,
                femSmoothContours: paramUpdates.femSmoothContours,
                beamColormap: paramUpdates.beamColormap,
                beamMinVal: paramUpdates.beamMinVal,
                beamMaxVal: paramUpdates.beamMaxVal,
                beamAutoScale: paramUpdates.beamAutoScale,
                beamLogScale: paramUpdates.beamLogScale,
                beamContourLevels: paramUpdates.beamContourLevels,
                beamSmoothContours: paramUpdates.beamSmoothContours
            }
        });
        this.syncControls(false);
        this.requestColorbarUpdate();
        const tc = (window as any).transportController;
        if (tc) {
            tc.syncStateFromViewport?.();
            tc.requestTabRender?.();
        }
    }

    public setQuantityColormap(qty: string, cmap: string) {
        this.updateQuantityContourStyle(qty, { colormap: normalizeColormapId(cmap) });
    }

    public setQuantityLogScale(qty: string, logV: boolean) {
        this.updateQuantityContourStyle(qty, { logScale: logV });
    }

    public setQuantityAutoScale(qty: string, autoV: boolean) {
        const patch: Partial<QuantityContourStyle> = { autoScale: autoV };
        if (!autoV) {
            const [liveMin, liveMax] = this.getLiveQuantityRange(qty, true);
            if (isFinite(liveMin) && isFinite(liveMax) && liveMax > liveMin) {
                patch.minVal = liveMin;
                patch.maxVal = liveMax;
            }
        }
        this.updateQuantityContourStyle(qty, patch);
    }

    public setQuantityRange(qty: string, minV: number, maxV: number, autoV: boolean = false, logV?: boolean, interpV?: boolean) {
        const patch: Partial<QuantityContourStyle> = {
            minVal: minV,
            maxVal: maxV,
            autoScale: autoV
        };
        if (logV !== undefined) patch.logScale = logV;
        if (interpV !== undefined) patch.interpolate = interpV;
        this.updateQuantityContourStyle(qty, patch);
    }

    public setQuantityContourLevels(qty: string, contourLevels: number, smoothContours: boolean) {
        this.updateQuantityContourStyle(qty, { contourLevels, smoothContours });
    }

    public setQuantityInterpolate(qty: string, interpolate: boolean) {
        this.updateQuantityContourStyle(qty, { interpolate });
    }

    public setQuantityShowColorbar(qty: string, show: boolean) {
        this.updateQuantityContourStyle(qty, { showColorbar: show });
    }

    private syncToggleBtnState(btn: HTMLElement | null, checked: boolean) {
        if (!btn) return;
        btn.dataset.checked = checked ? 'true' : 'false';
        btn.style.background = checked ? '#007acc' : 'transparent';
        btn.style.border = checked ? '1px solid #007acc' : '1px solid rgba(255,255,255,0.2)';
        btn.style.color = checked ? '#fff' : '#ccc';
    }

    private createToggleBtn(idStr: string, text: string, checked: boolean, onChange: (v: boolean) => void) {
        const btn = document.createElement('div');
        btn.id = this.getElId(idStr);
        btn.innerText = text;
        btn.dataset.checked = checked ? 'true' : 'false';
        
        const updateStyle = () => {
            const isChecked = btn.dataset.checked === 'true';
            btn.style.background = isChecked ? '#007acc' : 'transparent';
            btn.style.border = isChecked ? '1px solid #007acc' : '1px solid rgba(255,255,255,0.2)';
            btn.style.color = isChecked ? '#fff' : '#ccc';
        };
        
        updateStyle();
        btn.style.borderRadius = '3px';
        btn.style.padding = '2px 0px';
        btn.style.fontSize = '8px';
        btn.style.cursor = 'pointer';
        btn.style.textAlign = 'center';
        btn.style.userSelect = 'none';
        btn.style.width = '100%';
        btn.style.boxSizing = 'border-box';
        
        btn.onclick = (e: MouseEvent) => {
            e.stopPropagation();
            const nextState = btn.dataset.checked !== 'true';
            btn.dataset.checked = nextState ? 'true' : 'false';
            updateStyle();
            onChange(nextState);
        };
        this.bindEditingEvents(btn);
        return btn;
    }

    private buildObstacleRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.show_obstacles !== false) : true;
        const initGrid = vpNode ? (vpNode.parameters.obstacles_gridlines !== false) : true;
        const initSolid = vpNode ? (vpNode.parameters.obstacles_solid !== false) : true;
        const initLight = vpNode ? (vpNode.parameters.obstacles_lighting !== false) : true;
        const initOpacity = vpNode ? (vpNode.parameters.obstacles_opacity ?? 1.0) : 1.0;
        const initQty = vpNode ? (vpNode.parameters.obstacles_quantity || 'pressure') : 'pressure';
        const initCbShow = getQuantityStyle(vpNode?.parameters || {}, initQty).showColorbar;

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        // Col 1: Vis Checkbox
        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-obs-show-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('obstacles', showCb.checked);
            this.sendView3DConfig();
        };
        this.bindEditingEvents(showCb);
        tdVis.appendChild(showCb);
        tr.appendChild(tdVis);

        // Col 2: Layer Title
        const tdLayer = document.createElement('td');
        tdLayer.style.padding = '3px 4px';
        tdLayer.innerHTML = '🧱 <b>Obstacles</b>';
        tr.appendChild(tdLayer);

        const appendToggleCol = (text: string, id: string, init: boolean, onChange: (v: boolean) => void) => {
            const td = document.createElement('td');
            td.style.padding = '3px 2px';
            td.appendChild(this.createToggleBtn(id, text, init, onChange));
            tr.appendChild(td);
        };

        // Col 3: SOL (Solid obstacles)
        appendToggleCol('Sol', 'viewport-obs-solid-btn', initSolid, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { obstacles_solid: v });
                this.worker.postMessage({ type: 'setConfig', data: { obstaclesSolid: v } });
                this.requestColorbarUpdate();
            }
        });
        // Col 4: LINES (Obstacle surface gridlines)
        appendToggleCol('Msh', 'viewport-obs-grid-btn', initGrid, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { obstacles_gridlines: v });
                this.worker.postMessage({ type: 'setConfig', data: { obstaclesGridlines: v } });
            }
        });
        // Col 5: RES (Obstacle lighting)
        appendToggleCol('Lgt', 'viewport-obs-light-btn', initLight, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { obstacles_lighting: v });
                this.worker.postMessage({ type: 'setConfig', data: { obstaclesLighting: v } });
            }
        });

        // Col 6: QTY (Quantity Popover Pill)
        const tdQty = document.createElement('td');
        tdQty.style.padding = '3px 4px';
        const qtyPill = document.createElement('button');
        qtyPill.id = this.getElId('viewport-obs-qty-pill');
        const qtyLabels: Record<string, string> = {
            pressure: 'Press', density: 'Density', velocity: 'Speed', energy: 'Energy',
            species1: 'Reacted', species2: 'Unreacted', species3: 'Air',
            overpressure: 'Overpress', peak_overpressure: 'Pk Overpress', peak_impulse: 'Pk Impulse', amr_level: 'AMR Level'
        };
        qtyPill.textContent = `${qtyLabels[initQty] || initQty} ▾`;
        this.applyButtonStyle(qtyPill);
        qtyPill.style.fontSize = '8.5px';
        qtyPill.style.width = '100%';
        qtyPill.style.padding = '2px 0';
        qtyPill.onclick = (e) => {
            e.stopPropagation();
            const currentQty = this.getViewportNode()?.parameters.obstacles_quantity || 'pressure';
            this.showQuantityPopover(qtyPill, currentQty, 'cfd', (newQ) => {
                const vp = this.getViewportNode();
                if (vp) {
                    const merged = { ...vp.parameters, obstacles_quantity: newQ };
                    this.stateManager.updateNodeParametersInPlace(vp.id, { obstacles_quantity: newQ });
                    this.worker.postMessage({
                        type: 'setConfig',
                        data: {
                            obstaclesQuantity: newQ,
                            quantityStyles: buildAllQuantityStylesMap(merged)
                        }
                    });
                    this.sendView3DConfig();
                    this.syncControls(true);
                }
            });
        };
        tdQty.appendChild(qtyPill);
        tr.appendChild(tdQty);

        // Col 7: BAR (Quantity Colour Bar Visibility Toggle)
        const tdBar = document.createElement('td');
        tdBar.style.padding = '3px 2px';
        tdBar.style.textAlign = 'center';
        const cbToggleBtn = this.createToggleBtn('viewport-obs-cb-btn', '🎨', initCbShow, (v) => {
            const activeQty = this.getViewportNode()?.parameters.obstacles_quantity || 'pressure';
            this.setQuantityShowColorbar(activeQty, v);
        });
        cbToggleBtn.style.width = '22px';
        cbToggleBtn.title = 'Show / Hide Quantity Colour Bar (configure Colormap, Scale & Range on Colour Bar)';
        tdBar.appendChild(cbToggleBtn);
        tr.appendChild(tdBar);

        // Col 8: OPACITY (Opacity Popover)
        const tdOpac = document.createElement('td');
        tdOpac.style.padding = '3px 4px';
        const opacPill = document.createElement('button');
        opacPill.id = this.getElId('viewport-obs-opac-pill');
        opacPill.textContent = `${Math.round(initOpacity * 100)}% ▾`;
        this.applyButtonStyle(opacPill);
        opacPill.style.fontSize = '8.5px';
        opacPill.style.width = '100%';
        opacPill.style.padding = '2px 0';
        opacPill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.obstacles_opacity ?? 1.0;
            this.showOpacityPopover(opacPill, curVal, (newOpac) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { obstacles_opacity: newOpac });
                    this.worker.postMessage({ type: 'setConfig', data: { obstaclesOpacity: newOpac } });
                    opacPill.textContent = `${Math.round(newOpac * 100)}% ▾`;
                }
            });
        };
        tdOpac.appendChild(opacPill);
        tr.appendChild(tdOpac);

        // Col 9: Empty Delete Cell
        const tdDel = document.createElement('td');
        tdDel.innerHTML = '<span style="color:#444;">—</span>';
        tdDel.style.textAlign = 'center';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private buildSTLRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.show_stl !== false) : true;
        const initWf = vpNode ? (!!vpNode.parameters.stl_wireframe) : false;
        const initSolids = vpNode ? (vpNode.parameters.stl_solids !== false) : true;
        const initOpacity = vpNode ? (vpNode.parameters.stl_opacity ?? 0.5) : 0.5;
        const initShowResults = vpNode ? (vpNode.parameters.stl_show_results !== false) : true;
        const initQty = vpNode ? (vpNode.parameters.stl_quantity || 'pressure') : 'pressure';
        const initCbShow = getQuantityStyle(vpNode?.parameters || {}, initQty).showColorbar;

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        // Col 1: Vis Checkbox
        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-stl-show-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('stl', showCb.checked);
            this.sendView3DConfig();
        };
        this.bindEditingEvents(showCb);
        tdVis.appendChild(showCb);
        tr.appendChild(tdVis);

        // Col 2: Layer Title
        const tdLayer = document.createElement('td');
        tdLayer.style.padding = '3px 4px';
        tdLayer.innerHTML = '📐 <b>STL Mesh</b>';
        tr.appendChild(tdLayer);

        const appendToggleCol = (text: string, id: string, init: boolean, onChange: (v: boolean) => void) => {
            const td = document.createElement('td');
            td.style.padding = '3px 2px';
            td.appendChild(this.createToggleBtn(id, text, init, onChange));
            tr.appendChild(td);
        };

        // Col 3: SOL (Solid geometry shading)
        appendToggleCol('Sol', 'viewport-stl-solids-btn', initSolids, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { stl_solids: v });
                this.worker.postMessage({ type: 'setConfig', data: { stlSolids: v } });
            }
        });
        // Col 4: LINES (Wireframe lines)
        appendToggleCol('Wir', 'viewport-stl-wf-btn', initWf, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { stl_wireframe: v });
                this.worker.postMessage({ type: 'setConfig', data: { stlWireframe: v } });
            }
        });
        // Col 5: RES (Surface contour results shading)
        appendToggleCol('Res', 'viewport-stl-show-results-btn', initShowResults, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { stl_show_results: v });
                this.worker.postMessage({ type: 'setConfig', data: { stlShowResults: v } });
                this.sendView3DConfig();
                this.requestColorbarUpdate();
            }
        });

        // Col 6: QTY (Quantity Popover Pill)
        const tdQty = document.createElement('td');
        tdQty.style.padding = '3px 4px';
        const qtyPill = document.createElement('button');
        qtyPill.id = this.getElId('viewport-stl-qty-pill');
        const qtyLabels: Record<string, string> = {
            pressure: 'Press', density: 'Density', velocity: 'Speed', energy: 'Energy',
            species1: 'Reacted', species2: 'Unreacted', species3: 'Air',
            overpressure: 'Overpress', peak_overpressure: 'Pk Overpress', peak_impulse: 'Pk Impulse', amr_level: 'AMR Level'
        };
        qtyPill.textContent = `${qtyLabels[initQty] || initQty} ▾`;
        this.applyButtonStyle(qtyPill);
        qtyPill.style.fontSize = '8.5px';
        qtyPill.style.width = '100%';
        qtyPill.style.padding = '2px 0';
        qtyPill.onclick = (e) => {
            e.stopPropagation();
            const currentQty = this.getViewportNode()?.parameters.stl_quantity || 'pressure';
            this.showQuantityPopover(qtyPill, currentQty, 'cfd', (newQ) => {
                const vp = this.getViewportNode();
                if (vp) {
                    const merged = { ...vp.parameters, stl_quantity: newQ };
                    this.stateManager.updateNodeParametersInPlace(vp.id, { stl_quantity: newQ });
                    this.worker.postMessage({
                        type: 'setConfig',
                        data: {
                            stlQuantity: newQ,
                            quantityStyles: buildAllQuantityStylesMap(merged)
                        }
                    });
                    this.sendView3DConfig();
                    this.syncControls(true);
                }
            });
        };
        tdQty.appendChild(qtyPill);
        tr.appendChild(tdQty);

        // Col 7: BAR (Quantity Colour Bar Visibility Toggle)
        const tdBar = document.createElement('td');
        tdBar.style.padding = '3px 2px';
        tdBar.style.textAlign = 'center';
        const cbToggleBtn = this.createToggleBtn('viewport-stl-cb-btn', '🎨', initCbShow, (v) => {
            const activeQty = this.getViewportNode()?.parameters.stl_quantity || 'pressure';
            this.setQuantityShowColorbar(activeQty, v);
        });
        cbToggleBtn.style.width = '22px';
        cbToggleBtn.title = 'Show / Hide Quantity Colour Bar (configure Colormap, Scale & Range on Colour Bar)';
        tdBar.appendChild(cbToggleBtn);
        tr.appendChild(tdBar);

        // Col 8: OPACITY (Opacity Popover)
        const tdOpac = document.createElement('td');
        tdOpac.style.padding = '3px 4px';
        const opacPill = document.createElement('button');
        opacPill.id = this.getElId('viewport-stl-opac-pill');
        opacPill.textContent = `${Math.round(initOpacity * 100)}% ▾`;
        this.applyButtonStyle(opacPill);
        opacPill.style.fontSize = '8.5px';
        opacPill.style.width = '100%';
        opacPill.style.padding = '2px 0';
        opacPill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.stl_opacity ?? 0.5;
            this.showOpacityPopover(opacPill, curVal, (newOpac) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { stl_opacity: newOpac });
                    this.worker.postMessage({ type: 'setConfig', data: { stlOpacity: newOpac } });
                    opacPill.textContent = `${Math.round(newOpac * 100)}% ▾`;
                }
            });
        };
        tdOpac.appendChild(opacPill);
        tr.appendChild(tdOpac);

        // Col 9: Empty Delete Cell
        const tdDel = document.createElement('td');
        tdDel.innerHTML = '<span style="color:#444;">—</span>';
        tdDel.style.textAlign = 'center';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private buildChargeRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.show_charge !== false) : true;
        const initSolid = vpNode ? (vpNode.parameters.charge_solid !== false) : true;
        const initWf = vpNode ? (vpNode.parameters.charge_wireframe !== false) : true;
        const initLight = vpNode ? (vpNode.parameters.charge_lighting !== false) : true;
        const initOpacity = vpNode ? (vpNode.parameters.charge_opacity ?? 0.65) : 0.65;

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-charge-show-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('charge', showCb.checked);
            this.sendView3DConfig();
        };
        this.bindEditingEvents(showCb);
        tdVis.appendChild(showCb);
        tr.appendChild(tdVis);

        const tdLayer = document.createElement('td');
        tdLayer.style.padding = '3px 4px';
        tdLayer.innerHTML = '💥 <b>Charge</b>';
        tr.appendChild(tdLayer);

        const appendToggleCol = (text: string, id: string, init: boolean, onChange: (v: boolean) => void) => {
            const td = document.createElement('td');
            td.style.padding = '3px 2px';
            td.appendChild(this.createToggleBtn(id, text, init, onChange));
            tr.appendChild(td);
        };

        appendToggleCol('Sol', 'viewport-charge-solid-btn', initSolid, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { charge_solid: v });
                this.worker.postMessage({ type: 'setConfig', data: { chargeSolid: v } });
            }
        });
        appendToggleCol('Msh', 'viewport-charge-wf-btn', initWf, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { charge_wireframe: v });
                this.worker.postMessage({ type: 'setConfig', data: { chargeWireframe: v } });
            }
        });
        appendToggleCol('Lgt', 'viewport-charge-light-btn', initLight, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { charge_lighting: v });
                this.worker.postMessage({ type: 'setConfig', data: { chargeLighting: v } });
            }
        });

        // Col 6, 7: QTY & BAR (Empty)
        for (let i = 0; i < 2; i++) {
            const tdEmpty = document.createElement('td');
            tdEmpty.innerHTML = '<span style="color:#444;">—</span>';
            tdEmpty.style.textAlign = 'center';
            tr.appendChild(tdEmpty);
        }

        // Col 8: OPACITY
        const tdOpac = document.createElement('td');
        tdOpac.style.padding = '3px 4px';
        const opacPill = document.createElement('button');
        opacPill.textContent = `${Math.round(initOpacity * 100)}% ▾`;
        this.applyButtonStyle(opacPill);
        opacPill.style.fontSize = '8.5px';
        opacPill.style.width = '100%';
        opacPill.style.padding = '2px 0';
        opacPill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.charge_opacity ?? 0.65;
            this.showOpacityPopover(opacPill, curVal, (newOpac) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { charge_opacity: newOpac });
                    this.worker.postMessage({ type: 'setConfig', data: { chargeOpacity: newOpac } });
                    opacPill.textContent = `${Math.round(newOpac * 100)}% ▾`;
                }
            });
        };
        tdOpac.appendChild(opacPill);
        tr.appendChild(tdOpac);

        // Col 9: Empty Delete Cell
        const tdDel = document.createElement('td');
        tdDel.innerHTML = '<span style="color:#444;">—</span>';
        tdDel.style.textAlign = 'center';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private buildDetonatorRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.show_detonators !== false && vpNode.parameters.show_detonator !== false) : true;
        const initSolid = vpNode ? (vpNode.parameters.detonators_solid !== false && vpNode.parameters.detonator_solid !== false) : true;
        const initWf = vpNode ? (vpNode.parameters.detonators_wireframe !== false && vpNode.parameters.detonator_wireframe !== false) : true;
        const initLight = vpNode ? (vpNode.parameters.detonators_lighting !== false && vpNode.parameters.detonator_lighting !== false) : true;
        const initOpacity = vpNode ? (vpNode.parameters.detonators_opacity ?? vpNode.parameters.detonator_opacity ?? 1.0) : 1.0;

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-det-show-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('detonators', showCb.checked);
            this.sendView3DConfig();
        };
        this.bindEditingEvents(showCb);
        tdVis.appendChild(showCb);
        tr.appendChild(tdVis);

        const tdLayer = document.createElement('td');
        tdLayer.style.padding = '3px 4px';
        tdLayer.innerHTML = '🎯 <b>Detonators</b>';
        tr.appendChild(tdLayer);

        const appendToggleCol = (text: string, id: string, init: boolean, onChange: (v: boolean) => void) => {
            const td = document.createElement('td');
            td.style.padding = '3px 2px';
            td.appendChild(this.createToggleBtn(id, text, init, onChange));
            tr.appendChild(td);
        };

        appendToggleCol('Sol', 'viewport-det-solid-btn', initSolid, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { detonators_solid: v, detonator_solid: v });
                this.worker.postMessage({ type: 'setConfig', data: { detonatorSolid: v } });
            }
        });
        appendToggleCol('Msh', 'viewport-det-wf-btn', initWf, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { detonators_wireframe: v, detonator_wireframe: v });
                this.worker.postMessage({ type: 'setConfig', data: { detonatorWireframe: v } });
            }
        });
        appendToggleCol('Lgt', 'viewport-det-light-btn', initLight, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { detonators_lighting: v, detonator_lighting: v });
                this.worker.postMessage({ type: 'setConfig', data: { detonatorLighting: v } });
            }
        });

        // Col 6, 7: QTY & BAR (Empty)
        for (let i = 0; i < 2; i++) {
            const tdEmpty = document.createElement('td');
            tdEmpty.innerHTML = '<span style="color:#444;">—</span>';
            tdEmpty.style.textAlign = 'center';
            tr.appendChild(tdEmpty);
        }

        // Col 8: OPACITY
        const tdOpac = document.createElement('td');
        tdOpac.style.padding = '3px 4px';
        const opacPill = document.createElement('button');
        opacPill.id = this.getElId('viewport-det-opac-pill');
        opacPill.textContent = `${Math.round(initOpacity * 100)}% ▾`;
        this.applyButtonStyle(opacPill);
        opacPill.style.fontSize = '8.5px';
        opacPill.style.width = '100%';
        opacPill.style.padding = '2px 0';
        opacPill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.detonators_opacity ?? this.getViewportNode()?.parameters.detonator_opacity ?? 1.0;
            this.showOpacityPopover(opacPill, curVal, (newOpac) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { detonators_opacity: newOpac, detonator_opacity: newOpac });
                    this.worker.postMessage({ type: 'setConfig', data: { detonatorOpacity: newOpac } });
                    opacPill.textContent = `${Math.round(newOpac * 100)}% ▾`;
                }
            });
        };
        tdOpac.appendChild(opacPill);
        tr.appendChild(tdOpac);

        // Col 9: Empty Delete Cell
        const tdDel = document.createElement('td');
        tdDel.innerHTML = '<span style="color:#444;">—</span>';
        tdDel.style.textAlign = 'center';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private buildGridRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = this.isGridEnabled(vpNode);
        const initEdges = vpNode ? (!!vpNode.parameters.cell_edges) : false;
        const initBox = this.isGridBoxEnabled(vpNode);
        const initOpacity = vpNode ? (vpNode.parameters.grid_opacity ?? 1.0) : 1.0;

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        // Col 1: Vis Checkbox
        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-grid-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('grid', showCb.checked);
        };
        this.bindEditingEvents(showCb);
        tdVis.appendChild(showCb);
        tr.appendChild(tdVis);

        // Col 2: Layer Title
        const tdLayer = document.createElement('td');
        tdLayer.style.padding = '3px 4px';
        tdLayer.innerHTML = '📦 <b>Grid & Box</b>';
        tr.appendChild(tdLayer);

        // Col 3: SOL (Empty)
        const tdSolE = document.createElement('td');
        tdSolE.innerHTML = '<span style="color:#555;">—</span>';
        tdSolE.style.textAlign = 'center';
        tr.appendChild(tdSolE);

        // Col 4: LINES (Edg & Box buttons both in LINES column)
        const tdMsh = document.createElement('td');
        tdMsh.style.padding = '3px 2px';
        const mshWrap = document.createElement('div');
        mshWrap.style.display = 'flex';
        mshWrap.style.gap = '2px';
        mshWrap.appendChild(this.createToggleBtn('viewport-edges-btn', 'Edg', initEdges, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { cell_edges: v });
                this.worker.postMessage({ type: 'setConfig', data: { showCellEdges: v } });
            }
        }));
        mshWrap.appendChild(this.createToggleBtn('viewport-box-btn', 'Box', initBox, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { show_grid_box: v, show_grid_box_user_enabled: v });
                this.worker.postMessage({ type: 'setConfig', data: { showGridBox: v } });
            }
        }));
        tdMsh.appendChild(mshWrap);
        tr.appendChild(tdMsh);

        // Col 5, 6, 7: Empty (RES, QTY, BAR)
        for (let i = 0; i < 3; i++) {
            const tdEmpty = document.createElement('td');
            tdEmpty.innerHTML = '<span style="color:#555;">—</span>';
            tdEmpty.style.textAlign = 'center';
            tr.appendChild(tdEmpty);
        }

        // Col 8: OPACITY (Opacity Popover)
        const tdOpac = document.createElement('td');
        tdOpac.style.padding = '3px 4px';
        const opacPill = document.createElement('button');
        opacPill.textContent = `${Math.round(initOpacity * 100)}% ▾`;
        this.applyButtonStyle(opacPill);
        opacPill.style.fontSize = '8.5px';
        opacPill.style.width = '100%';
        opacPill.style.padding = '2px 0';
        opacPill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.grid_opacity ?? 1.0;
            this.showOpacityPopover(opacPill, curVal, (newOpac) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { grid_opacity: newOpac });
                    this.worker.postMessage({ type: 'setConfig', data: { gridOpacity: newOpac } });
                    opacPill.textContent = `${Math.round(newOpac * 100)}% ▾`;
                }
            });
        };
        tdOpac.appendChild(opacPill);
        tr.appendChild(tdOpac);

        // Col 9: Empty Delete Cell
        const tdDel = document.createElement('td');
        tdDel.innerHTML = '<span style="color:#444;">—</span>';
        tdDel.style.textAlign = 'center';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private buildGaugeRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.show_gauges !== false) : true;
        const initQty = vpNode ? (vpNode.parameters.gauge_quantity || 'pressure') : 'pressure';
        const initSolid = vpNode ? (vpNode.parameters.gauge_solid !== false) : true;
        const initOpacity = vpNode ? (vpNode.parameters.gauge_opacity ?? 1.0) : 1.0;

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        // Col 1: Vis Checkbox
        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-gauges-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('gauges', showCb.checked);
        };
        this.bindEditingEvents(showCb);
        tdVis.appendChild(showCb);
        tr.appendChild(tdVis);

        // Col 2: Layer Title
        const tdLayer = document.createElement('td');
        tdLayer.style.padding = '3px 4px';
        tdLayer.innerHTML = '🎯 <b>Gauges</b>';
        tr.appendChild(tdLayer);

        // Col 3: SOL (Solid Gauge Spheres)
        const tdSph = document.createElement('td');
        tdSph.style.padding = '3px 2px';
        tdSph.appendChild(this.createToggleBtn('viewport-gauge-solid-btn', 'Sph', initSolid, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { gauge_solid: v });
                this.worker.postMessage({ type: 'setConfig', data: { gaugeSolid: v } });
            }
        }));
        tr.appendChild(tdSph);

        // Col 4: LINES (Gauge Size Popover Pill)
        const initSize = vpNode ? (vpNode.parameters.gauge_size ?? 1.0) : 1.0;
        const tdSize = document.createElement('td');
        tdSize.style.padding = '3px 4px';
        const sizePill = document.createElement('button');
        sizePill.textContent = `${initSize.toFixed(2)}x ▾`;
        this.applyButtonStyle(sizePill);
        sizePill.style.fontSize = '8.5px';
        sizePill.style.width = '100%';
        sizePill.style.padding = '2px 0';
        sizePill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.gauge_size ?? 1.0;
            this.showGaugeSizePopover(sizePill, curVal, (newSize) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { gauge_size: newSize });
                    this.worker.postMessage({ type: 'setConfig', data: { gaugeSize: newSize } });
                    sizePill.textContent = `${newSize.toFixed(2)}x ▾`;
                }
            });
        };
        tdSize.appendChild(sizePill);
        tr.appendChild(tdSize);

        // Col 5: RES (Empty)
        const tdResEmpty = document.createElement('td');
        tdResEmpty.innerHTML = '<span style="color:#555;">—</span>';
        tdResEmpty.style.textAlign = 'center';
        tr.appendChild(tdResEmpty);

        // Col 6: QTY (Quantity Popover Pill)
        const tdQty = document.createElement('td');
        tdQty.style.padding = '3px 4px';
        const qtyPill = document.createElement('button');
        const qtyLabels: Record<string, string> = {
            pressure: 'Press', density: 'Density', velocity: 'Speed', energy: 'Energy',
            species1: 'Reacted', species2: 'Unreacted', species3: 'Air',
            overpressure: 'Overpress', peak_overpressure: 'Pk Overpress', peak_impulse: 'Pk Impulse', amr_level: 'AMR Level'
        };
        qtyPill.textContent = `${qtyLabels[initQty] || initQty} ▾`;
        this.applyButtonStyle(qtyPill);
        qtyPill.style.fontSize = '8.5px';
        qtyPill.style.width = '100%';
        qtyPill.style.padding = '2px 0';
        qtyPill.onclick = (e) => {
            e.stopPropagation();
            const currentQty = this.getViewportNode()?.parameters.gauge_quantity || 'pressure';
            this.showQuantityPopover(qtyPill, currentQty, 'cfd', (newQ) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { gauge_quantity: newQ });
                    this.worker.postMessage({ type: 'setConfig', data: { gaugeQuantity: newQ } });
                    qtyPill.textContent = `${qtyLabels[newQ] || newQ} ▾`;
                }
            });
        };
        tdQty.appendChild(qtyPill);
        tr.appendChild(tdQty);

        // Col 7: BAR (Empty)
        const tdEmpty = document.createElement('td');
        tdEmpty.innerHTML = '<span style="color:#555;">—</span>';
        tdEmpty.style.textAlign = 'center';
        tr.appendChild(tdEmpty);

        // Col 8: OPACITY (Opacity Popover)
        const tdOpac = document.createElement('td');
        tdOpac.style.padding = '3px 4px';
        const opacPill = document.createElement('button');
        opacPill.textContent = `${Math.round(initOpacity * 100)}% ▾`;
        this.applyButtonStyle(opacPill);
        opacPill.style.fontSize = '8.5px';
        opacPill.style.width = '100%';
        opacPill.style.padding = '2px 0';
        opacPill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.gauge_opacity ?? 1.0;
            this.showOpacityPopover(opacPill, curVal, (newOpac) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { gauge_opacity: newOpac });
                    this.worker.postMessage({ type: 'setConfig', data: { gaugeOpacity: newOpac } });
                    opacPill.textContent = `${Math.round(newOpac * 100)}% ▾`;
                }
            });
        };
        tdOpac.appendChild(opacPill);
        tr.appendChild(tdOpac);

        // Col 9: Empty Delete Cell
        const tdDel = document.createElement('td');
        tdDel.innerHTML = '<span style="color:#444;">—</span>';
        tdDel.style.textAlign = 'center';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private buildLightingTableRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initLight = vpNode ? (vpNode.parameters.lightingEnabled !== false) : true;
        const initAO = vpNode ? (vpNode.parameters.aoEnabled !== false) : true;
        const initAmb = vpNode ? (vpNode.parameters.ambientLevel ?? 0.3) : 0.3;
        const initSpec = vpNode ? (vpNode.parameters.specularIntensity ?? 0.4) : 0.4;

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        // Col 1: Vis Checkbox (Enable Lighting)
        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const lightCb = document.createElement('input');
        lightCb.type = 'checkbox';
        lightCb.id = this.getElId('viewport-lighting-cb');
        lightCb.checked = initLight;
        lightCb.onchange = () => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { lightingEnabled: lightCb.checked });
                this.worker.postMessage({ type: 'setConfig', data: { lightingEnabled: lightCb.checked } });
            }
        };
        this.bindEditingEvents(lightCb);
        tdVis.appendChild(lightCb);
        tr.appendChild(tdVis);

        // Col 2: Layer Title
        const tdLayer = document.createElement('td');
        tdLayer.style.padding = '3px 4px';
        tdLayer.innerHTML = '💡 <b>Lighting</b>';
        tr.appendChild(tdLayer);

        // Col 3, 4: SOL & LINES (Empty)
        for (let i = 0; i < 2; i++) {
            const tdEmpty = document.createElement('td');
            tdEmpty.innerHTML = '<span style="color:#555;">—</span>';
            tdEmpty.style.textAlign = 'center';
            tr.appendChild(tdEmpty);
        }

        // Col 5: RES (AO toggle & popover button)
        const tdAo = document.createElement('td');
        tdAo.style.padding = '3px 2px';
        const aoWrap = document.createElement('div');
        aoWrap.style.display = 'flex';
        aoWrap.style.alignItems = 'center';
        aoWrap.style.gap = '2px';

        const aoBtn = this.createToggleBtn('viewport-ao-btn', 'AO', initAO, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { aoEnabled: v });
                this.worker.postMessage({ type: 'setConfig', data: { aoEnabled: v } });
            }
        });
        aoBtn.style.flex = '1';

        const aoMenuBtn = document.createElement('button');
        aoMenuBtn.textContent = '▾';
        this.applyButtonStyle(aoMenuBtn);
        aoMenuBtn.style.fontSize = '8px';
        aoMenuBtn.style.padding = '1px 3px';
        aoMenuBtn.style.minWidth = '14px';
        aoMenuBtn.title = 'Configure SSAO sampling radius, intensity and sphere impostors';
        aoMenuBtn.onclick = (e) => {
            e.stopPropagation();
            this.showAOPopover(aoMenuBtn);
        };

        aoWrap.appendChild(aoBtn);
        aoWrap.appendChild(aoMenuBtn);
        tdAo.appendChild(aoWrap);
        tr.appendChild(tdAo);

        // Col 6: QTY (Ambient Level Popover Pill)
        const tdAmb = document.createElement('td');
        tdAmb.style.padding = '3px 4px';
        const ambPill = document.createElement('button');
        ambPill.textContent = `Amb ${initAmb.toFixed(2)} ▾`;
        this.applyButtonStyle(ambPill);
        ambPill.style.fontSize = '8.5px';
        ambPill.style.width = '100%';
        ambPill.style.padding = '2px 0';
        ambPill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.ambientLevel ?? 0.3;
            this.showAmbientPopover(ambPill, curVal, (newAmb) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { ambientLevel: newAmb });
                    this.worker.postMessage({ type: 'setConfig', data: { ambientLevel: newAmb } });
                    ambPill.textContent = `Amb ${newAmb.toFixed(2)} ▾`;
                }
            });
        };
        tdAmb.appendChild(ambPill);
        tr.appendChild(tdAmb);

        // Col 7: BAR (Empty)
        const tdBarEmpty = document.createElement('td');
        tdBarEmpty.innerHTML = '<span style="color:#444;">—</span>';
        tdBarEmpty.style.textAlign = 'center';
        tr.appendChild(tdBarEmpty);

        // Col 8: OPACITY column hosts Specular Level Popover Pill
        const tdSpec = document.createElement('td');
        tdSpec.style.padding = '3px 4px';
        const specPill = document.createElement('button');
        specPill.textContent = `Spec ${initSpec.toFixed(2)} ▾`;
        this.applyButtonStyle(specPill);
        specPill.style.fontSize = '8.5px';
        specPill.style.width = '100%';
        specPill.style.padding = '2px 0';
        specPill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.specularIntensity ?? 0.4;
            this.showSpecularPopover(specPill, curVal, (newSpec) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { specularIntensity: newSpec });
                    this.worker.postMessage({ type: 'setConfig', data: { specularIntensity: newSpec } });
                    specPill.textContent = `Spec ${newSpec.toFixed(2)} ▾`;
                }
            });
        };
        tdSpec.appendChild(specPill);
        tr.appendChild(tdSpec);

        // Col 9: Empty Delete Cell
        const tdDel = document.createElement('td');
        tdDel.innerHTML = '<span style="color:#444;">—</span>';
        tdDel.style.textAlign = 'center';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private sampleColormapRGB(v: number, cmapName: string): [number, number, number] {
        return sampleColormapRGB(v, cmapName);
    }

    private getColormapCssGradient(cmapId: string, direction: 'to top' | 'to right' = 'to top', contourLevels: number = 0): string {
        return getColormapCssGradient(cmapId, direction, contourLevels);
    }

    private setFocusedQuantity(qty: string) {
        const vpNode = this.getViewportNode();
        if (!vpNode) return;
        const slices = vpNode.parameters.slices ? [...vpNode.parameters.slices] : [];
        const focusedIdx = vpNode.parameters.focusedSliceIndex ?? 0;
        if (slices[focusedIdx]) {
            slices[focusedIdx] = {
                ...slices[focusedIdx],
                quantities: [qty]
            };
            this.stateManager.updateNodeParametersInPlace(vpNode.id, { slices });
            this.updateSlices(slices);
        } else {
            this.stateManager.updateNodeParametersInPlace(vpNode.id, { stl_quantity: qty, obstacles_quantity: qty });
        }
        this.syncControls(true);
    }

    private applyColorbarContainerPosition(params?: Record<string, any> | null, resetDraggedCards: boolean = false) {
        if (!this.colorbarContainer) return;
        const rawPos = String(params?.color_bar_position || 'left-top');
        // Legacy default 'left-center' migrates to 'left-top' so colour bar always sits at top-left unless user explicitly picks another corner
        const pos = rawPos === 'left-center' ? 'left-top' : rawPos;

        this.colorbarContainer.style.position = 'absolute';
        this.colorbarContainer.style.zIndex = '12';
        this.colorbarContainer.style.pointerEvents = 'none';
        this.colorbarContainer.style.flexWrap = 'wrap';
        this.colorbarContainer.style.gap = '8px';

        if (resetDraggedCards) {
            Array.from(this.colorbarContainer.children).forEach((el) => {
                const c = el as HTMLElement;
                c.style.position = 'relative';
                c.style.left = '';
                c.style.top = '';
            });
        }

        const topBarClearance = (this.topControlsBar && this.topControlsBar.offsetHeight > 0)
            ? (this.topControlsBar.offsetTop + this.topControlsBar.offsetHeight + 10)
            : 52;
        const drawerClearance = this.isOpen ? '496px' : '12px';

        if (pos === 'left-middle') {
            this.colorbarContainer.style.top = '50%';
            this.colorbarContainer.style.left = '12px';
            this.colorbarContainer.style.bottom = 'auto';
            this.colorbarContainer.style.right = 'auto';
            this.colorbarContainer.style.transform = 'translateY(-50%)';
            this.colorbarContainer.style.flexDirection = 'column';
        } else if (pos === 'left-bottom') {
            this.colorbarContainer.style.bottom = '16px';
            this.colorbarContainer.style.left = '12px';
            this.colorbarContainer.style.top = 'auto';
            this.colorbarContainer.style.right = drawerClearance;
            this.colorbarContainer.style.transform = 'none';
            this.colorbarContainer.style.flexDirection = 'row';
        } else if (pos === 'right-bottom') {
            this.colorbarContainer.style.bottom = '16px';
            this.colorbarContainer.style.right = drawerClearance;
            this.colorbarContainer.style.top = 'auto';
            this.colorbarContainer.style.left = 'auto';
            this.colorbarContainer.style.transform = 'none';
            this.colorbarContainer.style.flexDirection = 'row';
        } else {
            // left-top (default): strictly below topControlsBar (Model badge + drawer buttons) and away from right drawer
            this.colorbarContainer.style.top = `${Math.max(50, topBarClearance)}px`;
            this.colorbarContainer.style.left = '12px';
            this.colorbarContainer.style.right = drawerClearance;
            this.colorbarContainer.style.bottom = 'auto';
            this.colorbarContainer.style.transform = 'none';
            this.colorbarContainer.style.flexDirection = 'row';
        }
    }

    private isLayerColorbarVisible(params: Record<string, any> | undefined | null, layerKey: string, qty: string): boolean {
        const p = params || {};
        const layerMap = p.colorbar_layer_visible;
        if (layerMap && typeof layerMap === 'object' && layerMap[layerKey] !== undefined) {
            return Boolean(layerMap[layerKey]);
        }
        if (layerKey === 'mpm' && p.mpmParticleShowColorbar !== undefined) {
            // Legacy default in state-manager was false even when showColorbar on quantity style was true;
            // only treat explicit layerMap as hiding unless user explicitly toggled it via setLayerColorbarVisible.
        }
        if (layerKey === 'fem' && p.femShowColorbar !== undefined && layerMap) return Boolean(p.femShowColorbar);
        if (layerKey === 'beam' && p.beamShowColorbar !== undefined && layerMap) return Boolean(p.beamShowColorbar);
        if (layerKey === 'stl' && p.stl_show_colorbar !== undefined && layerMap) return Boolean(p.stl_show_colorbar);
        if (layerKey === 'obstacles' && p.obstacles_show_colorbar !== undefined && layerMap) return Boolean(p.obstacles_show_colorbar);
        const style = getQuantityStyle(p, qty);
        return style.showColorbar !== false;
    }

    private setLayerColorbarVisible(layerKey: string, visible: boolean): void {
        const vp = this.getViewportNode();
        if (!vp) return;
        const p = vp.parameters || {};
        const nextLayerMap: Record<string, boolean> = {
            ...(p.colorbar_layer_visible && typeof p.colorbar_layer_visible === 'object' ? p.colorbar_layer_visible : {}),
            [layerKey]: visible
        };
        const updates: Record<string, any> = {
            colorbar_layer_visible: nextLayerMap
        };
        if (layerKey === 'mpm') updates.mpmParticleShowColorbar = visible;
        else if (layerKey === 'fem') updates.femShowColorbar = visible;
        else if (layerKey === 'beam') updates.beamShowColorbar = visible;
        else if (layerKey === 'stl') updates.stl_show_colorbar = visible;
        else if (layerKey === 'obstacles') updates.obstacles_show_colorbar = visible;
        else if (layerKey.startsWith('slice-')) {
            const idx = parseInt(layerKey.slice('slice-'.length), 10);
            if (!isNaN(idx) && Array.isArray(p.slices) && p.slices[idx]) {
                const nextSlices = [...p.slices];
                nextSlices[idx] = { ...nextSlices[idx], show_colorbar: visible };
                updates.slices = nextSlices;
            }
        }
        this.stateManager.updateNodeParametersInPlace(vp.id, updates);
        const updatedVp = this.getViewportNode() || vp;
        this.syncColorbarOverlay(updatedVp);
        this.scheduleSyncControls(false);
    }

    private buildColorbarContainer() {
        if (this.colorbarContainer) return;
        const container = document.createElement('div');
        container.id = this.getElId('viewport-colorbars-container');
        container.className = 'viewport-colorbars-container';
        container.style.display = 'flex';
        this.colorbarContainer = container;
        this.applyColorbarContainerPosition(this.getViewportNode()?.parameters);
        this.container.appendChild(container);
    }

    private populateColorbarTicks(ticksCol: HTMLElement, spec: {
        colormap: string;
        quantity: string;
        minVal: number;
        maxVal: number;
        logScale: boolean;
        onSetMinMax: (min: number, max: number) => void;
    }) {
        ticksCol.innerHTML = '';
        const isMaterials = spec.colormap === 'materials' || spec.colormap === 'material' || spec.colormap === 'phase' || spec.quantity === 'materials' || spec.quantity === 'material' || spec.quantity === 'phase';
        ticksCol.dataset.isMaterials = isMaterials ? 'true' : 'false';

        if (isMaterials) {
            const materialLabels = [
                { id: 5, name: 'FEM Solid', color: '#c084fc' },
                { id: 4, name: 'Det Products', color: '#f87171' },
                { id: 3, name: 'Solid HE', color: '#fb923c' },
                { id: 2, name: 'Seabed Soil', color: '#fbbf24' },
                { id: 1, name: 'Seawater', color: '#38bdf8' },
                { id: 0, name: 'Air', color: '#7dd3fc' }
            ];
            for (const m of materialLabels) {
                const tickRow = document.createElement('div');
                tickRow.style.display = 'flex';
                tickRow.style.alignItems = 'center';
                tickRow.style.gap = '5px';
                tickRow.style.height = '16px';

                const tickLine = document.createElement('div');
                tickLine.style.width = '4px';
                tickLine.style.height = '1.5px';
                tickLine.style.background = m.color;
                tickLine.style.flexShrink = '0';
                tickLine.style.marginRight = '2px';
                tickRow.appendChild(tickLine);

                const label = document.createElement('span');
                label.textContent = `${m.id}: ${m.name}`;
                label.style.fontSize = '8px';
                label.style.fontFamily = "'JetBrains Mono', monospace";
                label.style.color = m.color;
                label.style.lineHeight = '14px';
                label.style.whiteSpace = 'nowrap';
                label.style.fontWeight = '500';
                tickRow.appendChild(label);

                ticksCol.appendChild(tickRow);
            }
            return;
        }

        const numTicks = 5;
        let displayMinVal = spec.minVal;
        let displayMaxVal = spec.maxVal;
        if (displayMaxVal <= displayMinVal) {
            displayMaxVal = displayMinVal + 1.0;
        }
        if (spec.logScale) {
            if (displayMaxVal <= 0) displayMaxVal = 1.0;
            if (displayMinVal <= 0) displayMinVal = displayMaxVal / 1000000.0;
        }
        const rangeSpan = Math.abs(displayMaxVal - displayMinVal);

        for (let i = 0; i < numTicks; i++) {
            const t = (numTicks - 1 - i) / (numTicks - 1);
            let val: number;
            if (spec.logScale && displayMinVal > 0 && displayMaxVal > displayMinVal) {
                val = displayMinVal * Math.pow(displayMaxVal / displayMinVal, t);
            } else {
                val = displayMinVal + t * (displayMaxVal - displayMinVal);
            }

            const tickRow = document.createElement('div');
            tickRow.style.display = 'flex';
            tickRow.style.alignItems = 'center';
            tickRow.style.gap = '5px';
            tickRow.style.height = '14px';

            const tickLine = document.createElement('div');
            tickLine.style.width = '4px';
            tickLine.style.height = '1.5px';
            tickLine.style.background = 'rgba(255,255,255,0.45)';
            tickLine.style.flexShrink = '0';
            tickLine.style.marginRight = '2px';
            tickRow.appendChild(tickLine);

            if (i === 0 || i === numTicks - 1) {
                const isMax = (i === 0);
                const input = document.createElement('input');
                input.type = 'text';
                input.className = 'viewport-colorbar-input';
                input.dataset.tickRole = isMax ? 'max' : 'min';
                input.value = this.formatRangeValue(isMax ? spec.maxVal : spec.minVal, rangeSpan);
                input.style.width = '48px';
                input.style.height = '13px';
                input.style.background = 'rgba(0,0,0,0.45)';
                input.style.border = '1px solid rgba(255,255,255,0.15)';
                input.style.borderRadius = '2px';
                input.style.color = '#38bdf8';
                input.style.fontFamily = "'JetBrains Mono', monospace";
                input.style.fontSize = '8px';
                input.style.padding = '0 2px';
                input.style.boxSizing = 'border-box';
                input.style.outline = 'none';
                input.title = isMax ? 'Edit Maximum (Click to type)' : 'Edit Minimum (Click to type)';

                input.onfocus = () => {
                    input.dataset.editing = 'true';
                    input.value = String(isMax ? spec.maxVal : spec.minVal);
                    input.select();
                };
                input.onblur = () => {
                    delete input.dataset.editing;
                    const newV = Number(input.value);
                    if (!isNaN(newV) && input.value.trim() !== '') {
                        if (isMax) spec.onSetMinMax(spec.minVal, newV);
                        else spec.onSetMinMax(newV, spec.maxVal);
                    } else {
                        input.value = this.formatRangeValue(isMax ? spec.maxVal : spec.minVal, rangeSpan);
                    }
                };
                input.onkeydown = (e) => {
                    if (e.key === 'Enter') {
                        input.blur();
                    } else if (e.key === 'Escape') {
                        delete input.dataset.editing;
                        input.value = this.formatRangeValue(isMax ? spec.maxVal : spec.minVal, rangeSpan);
                        input.blur();
                    }
                };
                tickRow.appendChild(input);
            } else {
                const label = document.createElement('span');
                label.dataset.tickRole = 'intermediate';
                label.dataset.tickIndex = String(i);
                label.textContent = this.formatRangeValue(val, rangeSpan);
                label.style.fontSize = '8px';
                label.style.fontFamily = "'JetBrains Mono', monospace";
                label.style.color = '#94a3b8';
                label.style.lineHeight = '13px';
                label.style.whiteSpace = 'nowrap';
                tickRow.appendChild(label);
            }

            ticksCol.appendChild(tickRow);
        }
    }

    private showColorbarSettingsPopover(targetEl: HTMLElement, spec: {
        quantity: string;
        domain?: 'cfd' | 'mpm' | 'fem' | 'beam';
        colormap: string;
        autoScale: boolean;
        logScale: boolean;
        contourLevels?: number;
        smoothContours?: boolean;
        interpolate?: boolean;
        onToggleAuto: () => void;
        onToggleLog: () => void;
        onSelectColormap: (cmap: string) => void;
        onSelectQuantityValue?: (qty: string) => void;
        onSetPosition?: (pos: string) => void;
        onSetContourLevels?: (levels: number) => void;
        onToggleSmooth?: (smooth: boolean) => void;
        onToggleInterpolate?: (interpolate: boolean) => void;
    }) {
        const normCurrent = normalizeColormapId(spec.colormap);

        this.showPopover(targetEl, (popover) => {
            popover.style.minWidth = '175px';

            if (spec.onSelectQuantityValue) {
                const qtyRow = document.createElement('div');
                qtyRow.style.display = 'flex';
                qtyRow.style.flexDirection = 'column';
                qtyRow.style.gap = '3px';
                qtyRow.style.marginBottom = '6px';
                qtyRow.style.paddingBottom = '6px';
                qtyRow.style.borderBottom = '1px solid rgba(255,255,255,0.1)';

                const qtyHdr = document.createElement('div');
                qtyHdr.textContent = 'Plotting Variable';
                qtyHdr.style.fontWeight = 'bold';
                qtyHdr.style.color = '#00adff';
                qtyHdr.style.fontSize = '8.5px';
                qtyHdr.style.textTransform = 'uppercase';
                qtyRow.appendChild(qtyHdr);

                const qtySel = document.createElement('select');
                this.applySelectStyle(qtySel);
                qtySel.style.width = '100%';
                qtySel.style.fontSize = '9.5px';
                const opts = this.getQuantityOptionsForContext(spec.domain || 'cfd');
                const curCanon = canonicalizeQuantity(spec.quantity);
                opts.forEach(o => {
                    const opt = document.createElement('option');
                    opt.value = o.id;
                    opt.textContent = o.label;
                    if (canonicalizeQuantity(o.id) === curCanon) opt.selected = true;
                    qtySel.appendChild(opt);
                });
                qtySel.onchange = (e) => {
                    e.stopPropagation();
                    spec.onSelectQuantityValue!(qtySel.value);
                    this.closePopover();
                };
                qtyRow.appendChild(qtySel);
                popover.appendChild(qtyRow);
            }

            if (spec.onSetPosition) {
                const posRow = document.createElement('div');
                posRow.style.display = 'flex';
                posRow.style.alignItems = 'center';
                posRow.style.justifyContent = 'space-between';
                posRow.style.gap = '6px';
                posRow.style.marginBottom = '6px';
                posRow.style.paddingBottom = '6px';
                posRow.style.borderBottom = '1px solid rgba(255,255,255,0.1)';

                const posLbl = document.createElement('span');
                posLbl.textContent = 'Position:';
                posLbl.style.fontSize = '8.5px';
                posLbl.style.color = '#94a3b8';
                posLbl.style.fontWeight = 'bold';
                posRow.appendChild(posLbl);

                const posSel = document.createElement('select');
                this.applySelectStyle(posSel);
                posSel.style.fontSize = '8.5px';
                posSel.style.width = '98px';
                const rawCurPos = String(this.getViewportNode()?.parameters?.color_bar_position || 'left-top');
                const curPos = rawCurPos === 'left-center' ? 'left-top' : rawCurPos;
                [
                    { id: 'left-top', label: 'Top Left' },
                    { id: 'left-middle', label: 'Left Middle' },
                    { id: 'left-bottom', label: 'Bottom Left' },
                    { id: 'right-bottom', label: 'Bottom Right' }
                ].forEach(p => {
                    const opt = document.createElement('option');
                    opt.value = p.id;
                    opt.textContent = p.label;
                    if (p.id === curPos) opt.selected = true;
                    posSel.appendChild(opt);
                });
                posSel.onchange = (e) => {
                    e.stopPropagation();
                    spec.onSetPosition!(posSel.value);
                    this.closePopover();
                };
                posRow.appendChild(posSel);
                popover.appendChild(posRow);
            }

            const togglesGrid = document.createElement('div');
            togglesGrid.style.display = 'grid';
            togglesGrid.style.gridTemplateColumns = '1fr 1fr';
            togglesGrid.style.gap = '4px';
            togglesGrid.style.marginBottom = '6px';
            togglesGrid.style.paddingBottom = '6px';
            togglesGrid.style.borderBottom = '1px solid rgba(255,255,255,0.1)';

            const makePill = (label: string, active: boolean, activeColor: string, onClick: () => void) => {
                const btn = document.createElement('button');
                btn.textContent = label;
                this.applyButtonStyle(btn);
                btn.style.fontSize = '8px';
                btn.style.fontWeight = '700';
                btn.style.padding = '3px 4px';
                btn.style.background = active ? `${activeColor}33` : 'rgba(255,255,255,0.06)';
                btn.style.borderColor = active ? activeColor : 'rgba(255,255,255,0.15)';
                btn.style.color = active ? activeColor : '#cbd5e1';
                btn.onclick = (e) => {
                    e.stopPropagation();
                    onClick();
                    this.closePopover();
                };
                return btn;
            };

            togglesGrid.appendChild(makePill(
                spec.autoScale ? 'Range: AUTO' : 'Range: MAN',
                spec.autoScale,
                spec.autoScale ? '#38bdf8' : '#fbbf24',
                () => spec.onToggleAuto()
            ));

            togglesGrid.appendChild(makePill(
                spec.logScale ? 'Scale: LOG' : 'Scale: LIN',
                spec.logScale,
                '#c084fc',
                () => spec.onToggleLog()
            ));

            if (spec.onToggleInterpolate) {
                const isSmoothInterp = spec.interpolate !== false;
                togglesGrid.appendChild(makePill(
                    isSmoothInterp ? 'Shade: SMOOTH' : 'Shade: CELL',
                    isSmoothInterp,
                    isSmoothInterp ? '#38bdf8' : '#fbbf24',
                    () => spec.onToggleInterpolate!(!isSmoothInterp)
                ));
            }

            if (spec.onSetContourLevels) {
                const isSmooth = spec.smoothContours !== undefined
                    ? Boolean(spec.smoothContours)
                    : (spec.contourLevels === undefined || spec.contourLevels <= 1);
                const curLevels = spec.contourLevels ?? 0;
                togglesGrid.appendChild(makePill(
                    isSmooth ? 'Bands: CONT' : `Bands: ${curLevels}`,
                    !isSmooth,
                    '#38bdf8',
                    () => {
                        const levelsCycle = CONTOUR_BAND_PRESETS as readonly number[];
                        const curIdx = isSmooth ? 0 : levelsCycle.indexOf(curLevels);
                        const nextLevels = levelsCycle[(curIdx + 1) % levelsCycle.length];
                        if (nextLevels <= 1) {
                            spec.onToggleSmooth?.(true);
                            spec.onSetContourLevels?.(0);
                        } else {
                            spec.onToggleSmooth?.(false);
                            spec.onSetContourLevels?.(nextLevels);
                        }
                    }
                ));
            }

            popover.appendChild(togglesGrid);

            const title = document.createElement('div');
            title.textContent = 'Colormap';
            title.style.fontWeight = 'bold';
            title.style.color = '#00adff';
            title.style.marginBottom = '4px';
            title.style.fontSize = '8.5px';
            title.style.textTransform = 'uppercase';
            popover.appendChild(title);

            COLORMAP_OPTIONS.forEach(c => {
                const item = document.createElement('div');
                item.style.display = 'flex';
                item.style.alignItems = 'center';
                item.style.justifyContent = 'space-between';
                item.style.gap = '8px';
                item.style.padding = '3px 6px';
                item.style.borderRadius = '3px';
                item.style.cursor = 'pointer';
                item.style.background = c.id === normCurrent ? '#007acc' : 'transparent';
                item.style.color = c.id === normCurrent ? '#fff' : '#ccc';

                const nameSpan = document.createElement('span');
                nameSpan.textContent = c.label;
                item.appendChild(nameSpan);

                const swatch = document.createElement('div');
                swatch.style.width = '40px';
                swatch.style.height = '10px';
                swatch.style.borderRadius = '2px';
                swatch.style.background = buildColormapCSSGradient(c.id, 'to right', 0, true);
                swatch.style.border = '1px solid rgba(255,255,255,0.3)';
                item.appendChild(swatch);

                item.onmouseenter = () => { if (c.id !== normCurrent) item.style.background = 'rgba(255,255,255,0.1)'; };
                item.onmouseleave = () => { if (c.id !== normCurrent) item.style.background = 'transparent'; };
                item.onclick = (e) => {
                    e.stopPropagation();
                    spec.onSelectColormap(c.id);
                    this.closePopover();
                };
                popover.appendChild(item);
            });
        });
    }

    private createColorbarCard(spec: {
        id: string;
        title: string;
        tooltip?: string;
        quantity: string;
        domain?: 'cfd' | 'mpm' | 'fem' | 'beam';
        colormap: string;
        autoScale: boolean;
        logScale: boolean;
        minVal: number;
        maxVal: number;
        contourLevels?: number;
        smoothContours?: boolean;
        interpolate?: boolean;
        onToggleOff: () => void;
        onToggleAuto: () => void;
        onToggleLog: () => void;
        onSelectColormap: (cmap: string) => void;
        onSetMinMax: (min: number, max: number) => void;
        onSelectQuantity: (anchorEl: HTMLElement) => void;
        onSelectQuantityValue?: (qty: string) => void;
        onSetPosition?: (pos: string) => void;
        onSetContourLevels?: (levels: number) => void;
        onToggleSmooth?: (smooth: boolean) => void;
        onToggleInterpolate?: (interpolate: boolean) => void;
    }): HTMLElement {
        const card = document.createElement('div');
        card.id = this.getElId(`viewport-colorbar-card-${spec.id}`);
        card.className = 'viewport-colorbar-card';
        card.style.background = 'rgba(14, 15, 19, 0.88)';
        card.style.backdropFilter = 'blur(12px)';
        card.style.border = '1px solid rgba(255, 255, 255, 0.14)';
        card.style.borderRadius = '6px';
        card.style.padding = '5px 6px';
        card.style.display = 'flex';
        card.style.flexDirection = 'column';
        card.style.gap = '4px';
        card.style.color = '#e2e8f0';
        card.style.fontFamily = 'system-ui, -apple-system, sans-serif';
        card.style.fontSize = '9px';
        card.style.boxShadow = '0 4px 16px rgba(0, 0, 0, 0.55)';
        card.style.userSelect = 'none';
        card.style.boxSizing = 'border-box';
        card.style.pointerEvents = 'auto';
        card.style.width = 'fit-content';

        // 1. Top Header Row (Title + Drag Handle + Close Button)
        const topRow = document.createElement('div');
        topRow.style.display = 'flex';
        topRow.style.alignItems = 'center';
        topRow.style.justifyContent = 'space-between';
        topRow.style.gap = '5px';
        topRow.style.cursor = 'grab';
        topRow.title = 'Drag to reposition card';

        const leftHeader = document.createElement('div');
        leftHeader.style.display = 'flex';
        leftHeader.style.alignItems = 'center';
        leftHeader.style.gap = '3px';

        const dragHandle = document.createElement('span');
        dragHandle.innerHTML = '⋮⋮';
        dragHandle.style.color = '#64748b';
        dragHandle.style.fontSize = '9px';
        dragHandle.style.cursor = 'grab';
        dragHandle.title = 'Drag to reposition';
        leftHeader.appendChild(dragHandle);

        const titleSpan = document.createElement('span');
        titleSpan.className = 'viewport-colorbar-title';
        titleSpan.style.fontWeight = '700';
        titleSpan.style.color = '#38bdf8';
        titleSpan.style.cursor = 'pointer';
        titleSpan.style.fontSize = '8.5px';
        titleSpan.style.letterSpacing = '0.2px';
        titleSpan.style.whiteSpace = 'nowrap';
        titleSpan.style.padding = '1px 3px';
        titleSpan.style.borderRadius = '3px';
        titleSpan.textContent = `${spec.title} ▾`;
        titleSpan.title = spec.tooltip || `${spec.title} (Click to change quantity)`;
        titleSpan.onmouseenter = () => { titleSpan.style.background = 'rgba(56, 189, 248, 0.16)'; };
        titleSpan.onmouseleave = () => { titleSpan.style.background = 'transparent'; };
        titleSpan.onclick = (e) => {
            e.stopPropagation();
            spec.onSelectQuantity(titleSpan);
        };
        leftHeader.appendChild(titleSpan);
        topRow.appendChild(leftHeader);

        const closeBtn = document.createElement('span');
        closeBtn.className = 'viewport-colorbar-close-btn';
        closeBtn.style.fontSize = '9px';
        closeBtn.style.fontWeight = 'bold';
        closeBtn.style.color = '#94a3b8';
        closeBtn.style.cursor = 'pointer';
        closeBtn.style.padding = '0 2px';
        closeBtn.style.lineHeight = '1';
        closeBtn.style.flexShrink = '0';
        closeBtn.textContent = '✕';
        closeBtn.title = 'Close color bar';
        closeBtn.onmouseenter = () => closeBtn.style.color = '#ef4444';
        closeBtn.onmouseleave = () => closeBtn.style.color = '#94a3b8';
        closeBtn.onclick = (e) => {
            e.stopPropagation();
            spec.onToggleOff();
        };
        topRow.appendChild(closeBtn);

        // Draggable Card Drag Handler
        topRow.onmousedown = (e: MouseEvent) => {
            if (e.target === closeBtn || e.target === titleSpan) return;
            e.preventDefault();
            const startX = e.clientX;
            const startY = e.clientY;
            const origLeft = card.offsetLeft;
            const origTop = card.offsetTop;

            const onMouseMove = (moveEv: MouseEvent) => {
                const dx = moveEv.clientX - startX;
                const dy = moveEv.clientY - startY;
                card.style.position = 'absolute';
                card.style.left = `${origLeft + dx}px`;
                card.style.top = `${origTop + dy}px`;
            };

            const onMouseUp = () => {
                window.removeEventListener('mousemove', onMouseMove);
                window.removeEventListener('mouseup', onMouseUp);
            };

            window.addEventListener('mousemove', onMouseMove);
            window.addEventListener('mouseup', onMouseUp);
        };

        card.appendChild(topRow);

        // 2. Main Body (Gradient Bar + Ticks)
        const bodyRow = document.createElement('div');
        bodyRow.style.display = 'flex';
        bodyRow.style.alignItems = 'stretch';
        bodyRow.style.gap = '4px';

        const gradBar = document.createElement('div');
        gradBar.className = 'viewport-colorbar-grad-bar';
        gradBar.style.width = '10px';
        gradBar.style.height = '120px';
        gradBar.style.borderRadius = '2px';
        gradBar.style.border = '1px solid rgba(255, 255, 255, 0.2)';
        gradBar.style.boxShadow = 'inset 0 0 3px rgba(0,0,0,0.5)';
        gradBar.style.cursor = 'pointer';
        gradBar.style.background = buildColormapCSSGradient(
            spec.colormap,
            'to top',
            spec.contourLevels ?? 0,
            spec.smoothContours !== false
        );
        const bandsLabel = (spec.smoothContours === false && (spec.contourLevels ?? 0) > 1) ? `${spec.contourLevels} Bands` : 'Continuous';
        const interpLabel = spec.interpolate === false ? 'Cell' : 'Smooth';
        gradBar.title = `Colormap: ${getColormapLabel(spec.colormap)} | ${spec.autoScale ? 'Auto' : 'Manual'} | ${spec.logScale ? 'Log' : 'Linear'} | ${bandsLabel} | ${interpLabel} (Click to configure)`;
        gradBar.onclick = (e) => {
            e.stopPropagation();
            this.showColorbarSettingsPopover(gradBar, spec);
        };
        bodyRow.appendChild(gradBar);

        // Ticks Container
        const ticksCol = document.createElement('div');
        ticksCol.className = 'viewport-colorbar-ticks-col';
        ticksCol.style.display = 'flex';
        ticksCol.style.flexDirection = 'column';
        ticksCol.style.justifyContent = 'space-between';
        ticksCol.style.height = '120px';
        ticksCol.style.minWidth = '0';
        ticksCol.style.flex = '1';

        this.populateColorbarTicks(ticksCol, spec);

        bodyRow.appendChild(ticksCol);
        card.appendChild(bodyRow);
        return card;
    }

    private updateColorbarCard(card: HTMLElement, spec: {
        id: string;
        title: string;
        tooltip?: string;
        quantity: string;
        domain?: 'cfd' | 'mpm' | 'fem' | 'beam';
        colormap: string;
        autoScale: boolean;
        logScale: boolean;
        minVal: number;
        maxVal: number;
        contourLevels?: number;
        smoothContours?: boolean;
        interpolate?: boolean;
        onToggleOff: () => void;
        onToggleAuto: () => void;
        onToggleLog: () => void;
        onSelectColormap: (cmap: string) => void;
        onSetMinMax: (min: number, max: number) => void;
        onSelectQuantity: (anchorEl: HTMLElement) => void;
        onSelectQuantityValue?: (qty: string) => void;
        onSetPosition?: (pos: string) => void;
        onSetContourLevels?: (levels: number) => void;
        onToggleSmooth?: (smooth: boolean) => void;
        onToggleInterpolate?: (interpolate: boolean) => void;
    }) {
        const titleSpan = card.querySelector('.viewport-colorbar-title') as HTMLElement;
        if (titleSpan) {
            titleSpan.textContent = `${spec.title} ▾`;
            titleSpan.title = spec.tooltip || `${spec.title} (Click to change quantity)`;
            titleSpan.onclick = (e) => {
                e.stopPropagation();
                spec.onSelectQuantity(titleSpan);
            };
        }

        const closeBtn = card.querySelector('.viewport-colorbar-close-btn') as HTMLElement;
        if (closeBtn) {
            closeBtn.onclick = (e) => {
                e.stopPropagation();
                spec.onToggleOff();
            };
        }

        const gradBar = card.querySelector('.viewport-colorbar-grad-bar') as HTMLElement;
        if (gradBar) {
            gradBar.style.background = buildColormapCSSGradient(
                spec.colormap,
                'to top',
                spec.contourLevels ?? 0,
                spec.smoothContours !== false
            );
            const bandsLabel = (spec.smoothContours === false && (spec.contourLevels ?? 0) > 1) ? `${spec.contourLevels} Bands` : 'Continuous';
            const interpLabel = spec.interpolate === false ? 'Cell' : 'Smooth';
            gradBar.title = `Colormap: ${getColormapLabel(spec.colormap)} | ${spec.autoScale ? 'Auto' : 'Manual'} | ${spec.logScale ? 'Log' : 'Linear'} | ${bandsLabel} | ${interpLabel} (Click to configure)`;
            gradBar.onclick = (e) => {
                e.stopPropagation();
                this.showColorbarSettingsPopover(gradBar, spec);
            };
        }

        const ticksCol = card.querySelector('.viewport-colorbar-ticks-col') as HTMLElement;
        const isMaterials = normalizeColormapId(spec.colormap) === 'materials' || spec.quantity === 'materials' || spec.quantity === 'material' || spec.quantity === 'phase';
        if (ticksCol) {
            const wasMaterials = ticksCol.dataset.isMaterials === 'true';
            if (wasMaterials !== isMaterials) {
                this.populateColorbarTicks(ticksCol, spec);
            }
        }

        if (!isMaterials) {
            const numTicks = 5;
            let displayMinVal = spec.minVal;
            let displayMaxVal = spec.maxVal;
            if (displayMaxVal <= displayMinVal) {
                displayMaxVal = displayMinVal + 1.0;
            }
            if (spec.logScale) {
                if (displayMaxVal <= 0) displayMaxVal = 1.0;
                if (displayMinVal <= 0) displayMinVal = displayMaxVal / 1000000.0;
            }
            const rangeSpan = Math.abs(displayMaxVal - displayMinVal);

            const maxInput = card.querySelector('input[data-tick-role="max"]') as HTMLInputElement;
            if (maxInput) {
                if (maxInput.dataset.editing !== 'true' && document.activeElement !== maxInput) {
                    maxInput.value = this.formatRangeValue(spec.maxVal, rangeSpan);
                }
                maxInput.onfocus = () => {
                    maxInput.dataset.editing = 'true';
                    maxInput.value = String(spec.maxVal);
                    maxInput.select();
                };
                maxInput.onblur = () => {
                    delete maxInput.dataset.editing;
                    const newV = Number(maxInput.value);
                    if (!isNaN(newV) && maxInput.value.trim() !== '') {
                        spec.onSetMinMax(spec.minVal, newV);
                    } else {
                        maxInput.value = this.formatRangeValue(spec.maxVal, rangeSpan);
                    }
                };
            }

            const minInput = card.querySelector('input[data-tick-role="min"]') as HTMLInputElement;
            if (minInput) {
                if (minInput.dataset.editing !== 'true' && document.activeElement !== minInput) {
                    minInput.value = this.formatRangeValue(spec.minVal, rangeSpan);
                }
                minInput.onfocus = () => {
                    minInput.dataset.editing = 'true';
                    minInput.value = String(spec.minVal);
                    minInput.select();
                };
                minInput.onblur = () => {
                    delete minInput.dataset.editing;
                    const newV = Number(minInput.value);
                    if (!isNaN(newV) && minInput.value.trim() !== '') {
                        spec.onSetMinMax(newV, spec.maxVal);
                    } else {
                        minInput.value = this.formatRangeValue(spec.minVal, rangeSpan);
                    }
                };
            }

            for (let i = 1; i < numTicks - 1; i++) {
                const t = (numTicks - 1 - i) / (numTicks - 1);
                let val: number;
                if (spec.logScale && displayMinVal > 0 && displayMaxVal > displayMinVal) {
                    val = displayMinVal * Math.pow(displayMaxVal / displayMinVal, t);
                } else {
                    val = displayMinVal + t * (displayMaxVal - displayMinVal);
                }
                const label = card.querySelector(`span[data-tick-role="intermediate"][data-tick-index="${i}"]`) as HTMLElement;
                if (label) {
                    label.textContent = this.formatRangeValue(val, rangeSpan);
                }
            }
        }
    }

    private syncColorbarOverlay(vpNode: any) {
        if (!this.colorbarContainer) {
            this.buildColorbarContainer();
        }
        if (!this.colorbarContainer) return;
        if (!vpNode) vpNode = { parameters: {} };
        const params = vpNode.parameters || {};

        if (this.colorbarContainer) {
            const activeEl = document.activeElement;
            if (activeEl && this.colorbarContainer.contains(activeEl) && activeEl.getAttribute('data-editing') === 'true') {
                return;
            }
        }

        const unitMap: Record<string, string> = {
            pressure: 'Pa',
            density: 'kg/m³',
            velocity: 'm/s',
            energy: 'J/kg',
            species1: 'frac',
            species2: 'frac',
            species3: 'frac',
            overpressure: 'Pa',
            peak_overpressure: 'Pa',
            impulse: 'Pa·s',
            peak_impulse: 'Pa·s',
            vonMises: 'Pa',
            von_mises: 'Pa',
            plasticStrain: 'frac',
            plastic_strain: 'frac',
            damage: 'frac',
            has_failed: 'frac',
            cluster_id: 'ID',
            object_id: 'ID',
            temperature: 'K',
            displacement: 'm',
            momentOrForce: 'N/N·m'
        };

        const qtyDisplayMap: Record<string, string> = {
            pressure: 'Pressure',
            density: 'Density',
            velocity: 'Speed',
            energy: 'Energy',
            species1: 'Reacted',
            species2: 'Unreacted',
            species3: 'Air',
            solid: 'Solid',
            overpressure: 'Overpress',
            peak_overpressure: 'Pk Overpress',
            impulse: 'Pk Impulse',
            peak_impulse: 'Pk Impulse',
            vonMises: 'Von Mises',
            von_mises: 'Von Mises',
            plasticStrain: 'Pl Strain',
            plastic_strain: 'Pl Strain',
            damage: 'Damage',
            has_failed: 'Failure',
            cluster_id: 'Fragments',
            object_id: 'Obj ID',
            temperature: 'Temp',
            displacement: 'Disp',
            momentOrForce: 'Force/Mom'
        };

        const formatUnifiedCbTitle = (qty: string) => {
            const cQ = canonicalizeQuantity(qty);
            const label = qtyDisplayMap[cQ] || qtyDisplayMap[qty] || qty;
            const unit = unitMap[cQ] || unitMap[qty] ? ` (${unitMap[cQ] || unitMap[qty]})` : '';
            return `${label}${unit}`;
        };

        this.applyColorbarContainerPosition(params);

        interface QtyGroup {
            key: string;
            qty: string;
            rawQty: string;
            domain: 'cfd' | 'mpm' | 'fem' | 'beam';
            sources: Array<{ type: 'slice' | 'obstacles' | 'stl' | 'mpm' | 'fem' | 'beam'; layerKey: string; sliceIdx?: number; label: string }>;
            style: QuantityContourStyle;
            hasEmpiricalRange: boolean;
            empiricalMin: number;
            empiricalMax: number;
        }

        const groupsByKey = new Map<string, QtyGroup>();

        const addSourceToGroup = (
            rawQty: string,
            domain: 'cfd' | 'mpm' | 'fem' | 'beam',
            source: { type: 'slice' | 'obstacles' | 'stl' | 'mpm' | 'fem' | 'beam'; layerKey: string; sliceIdx?: number; label: string },
            empiricalRange?: { min: number; max: number } | null
        ) => {
            const qty = canonicalizeQuantity(rawQty);
            if (!this.isLayerColorbarVisible(params, source.layerKey, qty)) return;
            const groupKey = `${domain}:${qty}`;
            let grp = groupsByKey.get(groupKey);
            if (!grp) {
                grp = {
                    key: groupKey,
                    qty,
                    rawQty,
                    domain,
                    sources: [],
                    style: getQuantityStyle(params, qty),
                    hasEmpiricalRange: false,
                    empiricalMin: Infinity,
                    empiricalMax: -Infinity
                };
                groupsByKey.set(groupKey, grp);
            }
            grp.sources.push(source);
            if (empiricalRange && isFinite(empiricalRange.min) && isFinite(empiricalRange.max) && empiricalRange.max > empiricalRange.min) {
                grp.hasEmpiricalRange = true;
                if (empiricalRange.min < grp.empiricalMin) grp.empiricalMin = empiricalRange.min;
                if (empiricalRange.max > grp.empiricalMax) grp.empiricalMax = empiricalRange.max;
            }
        };

        const activeModel = this.getTargetModel() || this.stateManager.getActiveModel();
        const modelNodes = activeModel?.nodes || [];
        const hasCFD = modelNodes.some((n: any) =>
            ['CFDSolver3D', 'CFDSolver2D', 'CFDSolver', 'MarineHarbourDomain'].includes(n.type)
        );
        const hasObstacles = modelNodes.some((n: any) =>
            ['ObstacleDomain3D', 'CSGObstacle3D', 'ObstacleBox3D', 'ObstacleCylinder3D', 'ObstacleSphere3D', 'Obstacle3D', 'ImmersedObstacle', 'Obstacle'].includes(n.type) &&
            n.parameters?.visible !== false && !n.parameters?.hidden
        ) || Boolean(this.latestObstaclesRange);
        const hasSTL = this.getAllSTLGeometryNodes(activeModel).some(e => e.transform?.visible !== false) || Boolean(this.latestSTLRange);
        const hasMPM = Boolean(
            modelNodes.some((n: any) => isParticleDomain3DNode(n.type) || isParticleObject3DNode(n.type) || (n.type === 'MarineHarbourDomain' && isMarineHarbourMPMActive(n))) ||
            this.latestMPMRange
        );
        const discoveredFEM = this.getDiscoveredFEMParts();
        const hasSolidFEM = discoveredFEM.some(p => !p.isLine && p.visible !== false) || Boolean(this.latestFEMRange);
        const hasBeamFEM = discoveredFEM.some(p => p.isLine && p.visible !== false) || Boolean(this.latestBeamRange);

        // 1. Visible CFD Slices (only when a CFD solver is present)
        const slices = params.slices || [];
        if (hasCFD && params.show_slices !== false && slices.length > 0) {
            slices.forEach((slice: any, idx: number) => {
                if (slice.enabled !== false) {
                    const rawQty = slice.quantities?.[0] || 'pressure';
                    const emp = (this.latestSliceRanges && this.latestSliceRanges[idx]) ? this.latestSliceRanges[idx] : this.latestEmpiricalRange;
                    addSourceToGroup(rawQty, 'cfd', { type: 'slice', layerKey: `slice-${idx}`, sliceIdx: idx, label: `Slice #${idx + 1}` }, emp);
                }
            });
        }

        // 2. Visible CFD Obstacles (only when a CFD solver is present)
        if (hasCFD && hasObstacles && params.show_obstacles !== false && params.obstacles_solid !== false) {
            const rawQty = params.obstacles_quantity || 'pressure';
            addSourceToGroup(rawQty, 'cfd', { type: 'obstacles', layerKey: 'obstacles', label: 'Obstacles' }, this.latestObstaclesRange);
        }

        // 3. Visible CFD STL Mesh Results (only when a CFD solver is present)
        if (hasCFD && hasSTL && params.show_stl !== false && params.stl_show_results !== false) {
            const rawQty = params.stl_quantity || 'pressure';
            addSourceToGroup(rawQty, 'cfd', { type: 'stl', layerKey: 'stl', label: 'STL' }, this.latestSTLRange);
        }

        // 4. Visible MPM / γ-SPH Particles
        if (hasMPM && params.showMPMParticles !== false) {
            const rawQty = params.mpmParticleQuantity || 'vonMises';
            const pLabel = isModelSphContext(modelNodes) ? 'γ-SPH' : 'MPM';
            addSourceToGroup(rawQty, 'mpm', { type: 'mpm', layerKey: 'mpm', label: pLabel }, this.latestMPMRange);
        }

        // 5. Visible Solid FEM Mesh Results
        if (hasSolidFEM && params.showFEMMesh !== false && params.femResults !== false) {
            const rawQty = params.femQuantity || 'vonMises';
            addSourceToGroup(rawQty, 'fem', { type: 'fem', layerKey: 'fem', label: 'FEM' }, this.latestFEMRange);
        }

        // 6. Visible Beams / 1D Elements
        if (hasBeamFEM && params.showBeams !== false && params.showRebar !== false && params.femResults !== false) {
            const rawQty = params.beamQuantity || 'plasticStrain';
            addSourceToGroup(rawQty, 'beam', { type: 'beam', layerKey: 'beam', label: 'Beams (1D)' }, this.latestBeamRange);
        }

        const specs: Array<{
            id: string;
            title: string;
            tooltip: string;
            quantity: string;
            domain: 'cfd' | 'mpm' | 'fem' | 'beam';
            colormap: string;
            autoScale: boolean;
            logScale: boolean;
            minVal: number;
            maxVal: number;
            contourLevels?: number;
            smoothContours?: boolean;
            interpolate?: boolean;
            onToggleOff: () => void;
            onToggleAuto: () => void;
            onToggleLog: () => void;
            onSelectColormap: (cmap: string) => void;
            onSetMinMax: (min: number, max: number) => void;
            onSelectQuantity: (anchorEl: HTMLElement) => void;
            onSelectQuantityValue: (newQ: string) => void;
            onSetPosition: (pos: string) => void;
            onSetContourLevels?: (levels: number) => void;
            onToggleSmooth?: (smooth: boolean) => void;
            onToggleInterpolate?: (interpolate: boolean) => void;
        }> = [];

        groupsByKey.forEach((grp) => {
            const qty = grp.qty;
            const style = grp.style;

            let minVal = style.minVal;
            let maxVal = style.maxVal;
            if (style.autoScale) {
                const liveQRange = this.latestQuantityRanges?.[qty] || this.latestQuantityRanges?.[grp.rawQty];
                if (liveQRange && isFinite(liveQRange[0]) && isFinite(liveQRange[1]) && liveQRange[1] > liveQRange[0]) {
                    minVal = liveQRange[0];
                    maxVal = liveQRange[1];
                } else if (grp.hasEmpiricalRange && grp.empiricalMax > grp.empiricalMin) {
                    const isFraction = (qty === 'plastic_strain' || qty === 'damage' || qty === 'has_failed' || qty === 'species1' || qty === 'species2' || qty === 'species3' || qty === 'solid');
                    if (!isFraction || grp.empiricalMax > 1e-7) {
                        minVal = grp.empiricalMin;
                        maxVal = grp.empiricalMax;
                    }
                }
            }

            const title = formatUnifiedCbTitle(qty);
            const activeLabels = grp.sources.map(s => s.label).join(', ');
            const tooltip = `${title} — Active on: ${activeLabels} (Click to switch variable)`;

            const applySelectedQuantity = (newQ: string) => {
                const cNewQ = canonicalizeQuantity(newQ);
                const currentSlices = params.slices ? [...params.slices] : [];
                let slicesChanged = false;
                const vpUpdates: any = {};
                const workerUpdates: any = {};

                for (const src of grp.sources) {
                    if (src.type === 'slice' && src.sliceIdx !== undefined && currentSlices[src.sliceIdx]) {
                        currentSlices[src.sliceIdx] = {
                            ...currentSlices[src.sliceIdx],
                            quantities: [cNewQ]
                        };
                        slicesChanged = true;
                    } else if (src.type === 'obstacles') {
                        vpUpdates.obstacles_quantity = cNewQ;
                        workerUpdates.obstaclesQuantity = cNewQ;
                    } else if (src.type === 'stl') {
                        vpUpdates.stl_quantity = cNewQ;
                        workerUpdates.stlQuantity = cNewQ;
                    } else if (src.type === 'mpm') {
                        vpUpdates.mpmParticleQuantity = cNewQ;
                        workerUpdates.mpmParticleQuantity = cNewQ;
                    } else if (src.type === 'fem') {
                        const femQ = cNewQ === 'plastic_strain' ? 'plasticStrain' : cNewQ;
                        vpUpdates.femQuantity = femQ;
                        workerUpdates.femQuantity = femQ;
                    } else if (src.type === 'beam') {
                        const beamQ = cNewQ === 'plastic_strain' ? 'plasticStrain' : cNewQ;
                        vpUpdates.beamQuantity = beamQ;
                        workerUpdates.beamQuantity = beamQ;
                    }
                }

                if (slicesChanged) {
                    vpUpdates.slices = currentSlices;
                    this.updateSlices(currentSlices);
                }
                if (Object.keys(vpUpdates).length > 0 && vpNode?.id) {
                    this.stateManager.updateNodeParametersInPlace(vpNode.id, vpUpdates);
                }
                for (const src of grp.sources) {
                    this.setLayerColorbarVisible(src.layerKey, true);
                }
                const updatedVp = this.getViewportNode();
                workerUpdates.quantityStyles = buildAllQuantityStylesMap(updatedVp?.parameters || { ...params, ...vpUpdates });
                this.worker.postMessage({ type: 'setConfig', data: workerUpdates });
                this.sendView3DConfig();
                this.syncControls(false);
            };

            specs.push({
                id: `qty-${grp.domain}-${qty}`,
                title,
                tooltip,
                quantity: qty,
                domain: grp.domain,
                colormap: style.colormap,
                autoScale: style.autoScale,
                logScale: style.logScale,
                minVal,
                maxVal,
                contourLevels: style.contourLevels,
                smoothContours: style.smoothContours,
                interpolate: style.interpolate,
                onToggleOff: () => {
                    for (const src of grp.sources) {
                        this.setLayerColorbarVisible(src.layerKey, false);
                    }
                },
                onToggleAuto: () => {
                    this.setQuantityAutoScale(qty, !style.autoScale);
                },
                onToggleLog: () => {
                    this.setQuantityLogScale(qty, !style.logScale);
                },
                onSelectColormap: (newCmap: string) => {
                    this.setQuantityColormap(qty, newCmap);
                },
                onSetMinMax: (minN: number, maxN: number) => {
                    this.setQuantityRange(qty, minN, maxN, false);
                },
                onSetContourLevels: (lvl: number) => {
                    this.setQuantityContourLevels(qty, lvl, lvl <= 1);
                },
                onToggleSmooth: (smooth: boolean) => {
                    this.setQuantityContourLevels(qty, smooth ? 0 : (style.contourLevels > 1 ? style.contourLevels : 10), smooth);
                },
                onToggleInterpolate: (interp: boolean) => {
                    this.setQuantityInterpolate(qty, interp);
                },
                onSelectQuantity: (anchorEl: HTMLElement) => {
                    this.showQuantityPopover(anchorEl, qty, grp.domain, applySelectedQuantity);
                },
                onSelectQuantityValue: applySelectedQuantity,
                onSetPosition: (newPos: string) => {
                    if (vpNode?.id) {
                        this.stateManager.updateNodeParametersInPlace(vpNode.id, { color_bar_position: newPos });
                    }
                    const updatedVp = this.getViewportNode();
                    this.applyColorbarContainerPosition(updatedVp?.parameters || { ...params, color_bar_position: newPos }, true);
                    this.syncColorbarOverlay(updatedVp || { parameters: { ...params, color_bar_position: newPos } });
                }
            });
        });

        if (specs.length === 0) {
            this.colorbarContainer.style.display = 'none';
            this.colorbarContainer.innerHTML = '';
            return;
        }

        this.colorbarContainer.style.display = 'flex';
        const activeCardIds = new Set<string>();
        specs.forEach(spec => {
            const cardId = this.getElId(`viewport-colorbar-card-${spec.id}`);
            activeCardIds.add(cardId);
            const existingCard = document.getElementById(cardId);
            if (existingCard && this.colorbarContainer!.contains(existingCard)) {
                this.updateColorbarCard(existingCard, spec);
            } else {
                this.colorbarContainer!.appendChild(this.createColorbarCard(spec));
            }
        });

        const childCards = Array.from(this.colorbarContainer.children) as HTMLElement[];
        childCards.forEach(c => {
            if (!activeCardIds.has(c.id)) {
                c.remove();
            }
        });
    }

    private getAutoParticleDiameter(): number {
        if (this.latestEmpiricalSpacing > 0) {
            return this.latestEmpiricalSpacing * 0.8;
        }
        const state = this.getTargetModel();
        if (state) {
            const sphDomain = state.nodes.find(n => n.type === 'SPHDomain3D');
            const mpmMesh = state.nodes.find(n => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh' || n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain');
            const mpmDomain = state.nodes.find(n => isParticleDomain3DNode(n.type) || n.type === 'MarineHarbourDomain');
            const mpmObjects = state.nodes.filter(n => isParticleObject3DNode(n.type));
            let maxPpc = Number(mpmDomain?.parameters['nearfield_ppc'] ?? mpmDomain?.parameters['ppc'] ?? mpmMesh?.parameters['ppc'] ?? 8);
            for (const obj of mpmObjects) {
                if (obj.parameters['ppc'] != null && Number(obj.parameters['ppc']) > 0) {
                    maxPpc = Math.max(maxPpc, Number(obj.parameters['ppc']));
                }
            }
            if (sphDomain && !mpmMesh) {
                const dpExplicit = Number(sphDomain.parameters?.['particle_spacing'] ?? 0);
                if (Number.isFinite(dpExplicit) && dpExplicit > 0) {
                    return dpExplicit * 0.8;
                }
                const cellDx = resolveSPHPreviewCellSize(sphDomain.parameters, maxPpc);
                const pPerDimSph = Math.max(1, Math.round(Math.cbrt(maxPpc)));
                return (cellDx / pPerDimSph) * 0.8;
            }
            const xmin = Number(mpmMesh?.parameters['xmin'] ?? mpmMesh?.parameters['x_min'] ?? 0);
            const xmax = Number(mpmMesh?.parameters['xmax'] ?? mpmMesh?.parameters['x_max'] ?? 1);
            const nx = Number(mpmMesh?.parameters['nx'] ?? 0);
            let cellSize = 0.001;
            if (nx > 0 && xmax > xmin) {
                cellSize = (xmax - xmin) / nx;
            } else {
                cellSize = Number(mpmMesh?.parameters['cell_size'] ?? mpmMesh?.parameters['dx'] ?? 0.001);
            }
            if (sphDomain && Number(sphDomain.parameters?.['particle_spacing'] ?? 0) > 0) {
                return Number(sphDomain.parameters['particle_spacing']) * 0.8;
            }
            const pPerDim = Math.max(1, Math.round(Math.cbrt(maxPpc)));
            return (cellSize / pPerDim) * 0.8;
        }
        return 0.0005;
    }

    private buildParticleLayerLabelHtml(): string {
        const state = this.getTargetModel();
        let particleCountText = '';
        const isSphSolver = isModelSphContext(state?.nodes);
        if (state) {
            const mpmDomain = state.nodes.find(n => isParticleDomain3DNode(n.type) || n.type === 'MPMDomain2D');
            if (mpmDomain) {
                const mc = resolveMPMCounts(mpmDomain, state as any);
                const live = mc.liveStats;
                const totalPts = (live && live.activeParticles > 0) ? live.activeParticles : (mc.connectedParticles ?? 0);
                const vramMB = (live && live.vramTotalMB > 0) ? live.vramTotalMB : (mc.estTotalVramMB ?? mc.totalVramMB ?? 0);
                if ((mc.objCount ?? 0) > 0 || totalPts > 0) {
                    const vramStr = vramMB >= 1024 ? `${(vramMB / 1024).toFixed(2)}GB` : `${vramMB.toFixed(1)}MB`;
                    const tag = (live && live.activeParticles > 0) ? 'LIVE' : 'est';
                    particleCountText = `<span data-viewport-mpm-badge="true" style="font-size: 8px; color: #4ec9b0; font-weight: normal; margin-left: 4px;">(${totalPts.toLocaleString()} pts ${tag} | ${vramStr} VRAM)</span>`;
                }
            }
        }
        return `🔮 <b>${isSphSolver ? 'γ-SPH Particles' : 'MPM Particles'}</b>${particleCountText}`;
    }

    private buildMPMParticlesTableRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.showMPMParticles !== false) : true;
        const autoDiam = this.getAutoParticleDiameter();
        const initDiam = Number(vpNode?.parameters.mpmParticleDiameter && vpNode.parameters.mpmParticleDiameter > 0 ? vpNode.parameters.mpmParticleDiameter : autoDiam);
        const initSize = vpNode ? (vpNode.parameters.mpmParticleSize ?? 4.0) : 4.0;
        const initQty = vpNode ? (vpNode.parameters.mpmParticleQuantity || 'vonMises') : 'vonMises';

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        // Col 1: Vis Checkbox
        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-mpm-particles-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('mpm', showCb.checked);
        };
        this.bindEditingEvents(showCb);
        tdVis.appendChild(showCb);
        tr.appendChild(tdVis);

        // Col 2: Layer Title (dynamically refreshed in syncControls)
        const tdLayer = document.createElement('td');
        tdLayer.id = this.getElId('viewport-mpm-particles-label');
        tdLayer.style.padding = '3px 4px';
        tdLayer.innerHTML = this.buildParticleLayerLabelHtml();
        tr.appendChild(tdLayer);

        // Col 3, 4: Empty SOL / LINES
        for (let i = 0; i < 2; i++) {
            const tdEmpty = document.createElement('td');
            tdEmpty.innerHTML = '<span style="color:#555;">—</span>';
            tdEmpty.style.textAlign = 'center';
            tr.appendChild(tdEmpty);
        }

        // Col 5: RES (Point Size / Physical Diameter Popover Pill)
        const tdSize = document.createElement('td');
        tdSize.style.padding = '3px 2px';
        const sizePill = document.createElement('button');
        sizePill.id = this.getElId('viewport-mpm-size-btn');
        if (initDiam > 0) {
            sizePill.textContent = `Ø ${formatSIDiameter(initDiam)} ▾`;
        } else {
            sizePill.textContent = `Pt ${initSize}px ▾`;
        }
        this.applyButtonStyle(sizePill);
        sizePill.style.fontSize = '8.5px';
        sizePill.style.width = '100%';
        sizePill.style.padding = '2px 0';
        sizePill.onclick = (e) => {
            e.stopPropagation();
            this.showPopover(sizePill, (popover) => {
                popover.style.minWidth = '200px';
                popover.style.padding = '6px 8px';

                const autoD = this.getAutoParticleDiameter();
                const autoStr = formatSIDiameter(autoD);

                const autoBtn = document.createElement('button');
                autoBtn.innerHTML = `⚡ <b>Default (Mesh Spacing)</b>: Ø ${autoStr}`;
                this.applyButtonStyle(autoBtn);
                autoBtn.style.width = '100%';
                autoBtn.style.padding = '4px 6px';
                autoBtn.style.marginBottom = '6px';
                autoBtn.style.fontSize = '9px';
                autoBtn.style.textAlign = 'left';
                autoBtn.style.background = 'rgba(0, 173, 255, 0.15)';
                autoBtn.style.border = '1px solid rgba(0, 173, 255, 0.4)';
                autoBtn.style.color = '#00adff';
                autoBtn.title = 'Set diameter to non-overlapping spacing from initial meshing (Δx / ∛ppc)';
                autoBtn.onclick = (ev) => {
                    ev.stopPropagation();
                    const vp = this.getViewportNode();
                    if (vp) {
                        this.stateManager.updateNodeParametersInPlace(vp.id, { mpmParticleDiameter: autoD });
                        this.worker.postMessage({ type: 'setConfig', data: { mpmParticleDiameter: autoD } });
                        sizePill.textContent = `Ø ${autoStr} ▾`;
                        this.closePopover();
                    }
                };
                popover.appendChild(autoBtn);

                const hdrDiam = document.createElement('div');
                hdrDiam.textContent = 'PHYSICAL DIAMETER (SI: METERS)';
                hdrDiam.style.fontSize = '8px';
                hdrDiam.style.fontWeight = 'bold';
                hdrDiam.style.color = '#888';
                hdrDiam.style.margin = '4px 0 3px 0';
                popover.appendChild(hdrDiam);

                const diamGrid = document.createElement('div');
                diamGrid.style.display = 'grid';
                diamGrid.style.gridTemplateColumns = 'repeat(3, 1fr)';
                diamGrid.style.gap = '3px';
                diamGrid.style.marginBottom = '6px';

                [0.0005, 0.001, 0.002, 0.0025, 0.005, 0.008, 0.010, 0.015, 0.020, 0.030, 0.050].forEach(dVal => {
                    const item = document.createElement('div');
                    const dStr = formatSIDiameter(dVal);
                    item.textContent = dStr;
                    item.style.padding = '3px 2px';
                    item.style.fontSize = '8.5px';
                    item.style.textAlign = 'center';
                    item.style.cursor = 'pointer';
                    item.style.borderRadius = '3px';
                    item.style.background = '#252526';
                    item.style.border = '1px solid #3c3c3c';
                    item.onmouseenter = () => item.style.background = '#094771';
                    item.onmouseleave = () => item.style.background = '#252526';
                    item.onclick = (ev) => {
                        ev.stopPropagation();
                        const vp = this.getViewportNode();
                        if (vp) {
                            this.stateManager.updateNodeParametersInPlace(vp.id, { mpmParticleDiameter: dVal });
                            this.worker.postMessage({ type: 'setConfig', data: { mpmParticleDiameter: dVal } });
                            sizePill.textContent = `Ø ${dStr} ▾`;
                            this.closePopover();
                        }
                    };
                    diamGrid.appendChild(item);
                });
                popover.appendChild(diamGrid);

                // Float SI meter input + Default button row
                const customRow = document.createElement('div');
                customRow.style.display = 'flex';
                customRow.style.gap = '4px';
                customRow.style.alignItems = 'center';
                customRow.style.marginBottom = '6px';
                const customInput = document.createElement('input');
                customInput.type = 'number';
                customInput.step = '0.0001';
                customInput.min = '0.00001';
                customInput.value = String(initDiam);
                customInput.placeholder = 'Diameter in meters (m)';
                customInput.style.flex = '1';
                customInput.style.background = '#111';
                customInput.style.color = '#fff';
                customInput.style.border = '1px solid #444';
                customInput.style.borderRadius = '3px';
                customInput.style.padding = '2px 4px';
                customInput.style.fontSize = '9px';

                const applyBtn = document.createElement('button');
                applyBtn.textContent = 'Set (m)';
                this.applyButtonStyle(applyBtn);
                applyBtn.style.padding = '2px 6px';
                applyBtn.style.fontSize = '8.5px';

                const defaultSmallBtn = document.createElement('button');
                defaultSmallBtn.textContent = 'Default';
                this.applyButtonStyle(defaultSmallBtn);
                defaultSmallBtn.style.padding = '2px 6px';
                defaultSmallBtn.style.fontSize = '8.5px';
                defaultSmallBtn.style.color = '#00adff';
                defaultSmallBtn.style.fontWeight = 'bold';
                defaultSmallBtn.title = 'Set diameter to non-overlapping spacing based on initial meshing (Δx / ∛ppc)';

                const applyCustom = (ev: Event) => {
                    ev.stopPropagation();
                    const dM = parseFloat(customInput.value);
                    if (isFinite(dM) && dM > 0) {
                        const vp = this.getViewportNode();
                        if (vp) {
                            this.stateManager.updateNodeParametersInPlace(vp.id, { mpmParticleDiameter: dM });
                            this.worker.postMessage({ type: 'setConfig', data: { mpmParticleDiameter: dM } });
                            const dStr = formatSIDiameter(dM);
                            sizePill.textContent = `Ø ${dStr} ▾`;
                            this.closePopover();
                        }
                    }
                };
                applyBtn.onclick = applyCustom;
                customInput.onkeydown = (ev) => {
                    if (ev.key === 'Enter') applyCustom(ev);
                };

                defaultSmallBtn.onclick = (ev) => {
                    ev.stopPropagation();
                    const vp = this.getViewportNode();
                    if (vp) {
                        this.stateManager.updateNodeParametersInPlace(vp.id, { mpmParticleDiameter: autoD });
                        this.worker.postMessage({ type: 'setConfig', data: { mpmParticleDiameter: autoD } });
                        sizePill.textContent = `Ø ${autoStr} ▾`;
                        this.closePopover();
                    }
                };

                customRow.appendChild(customInput);
                customRow.appendChild(applyBtn);
                customRow.appendChild(defaultSmallBtn);
                popover.appendChild(customRow);

                const hdrPx = document.createElement('div');
                hdrPx.textContent = 'FIXED SCREEN PIXELS (POINT CLOUD)';
                hdrPx.style.fontSize = '8px';
                hdrPx.style.fontWeight = 'bold';
                hdrPx.style.color = '#888';
                hdrPx.style.margin = '4px 0 3px 0';
                hdrPx.style.borderTop = '1px solid rgba(255,255,255,0.1)';
                hdrPx.style.paddingTop = '4px';
                popover.appendChild(hdrPx);

                const pxGrid = document.createElement('div');
                pxGrid.style.display = 'grid';
                pxGrid.style.gridTemplateColumns = 'repeat(4, 1fr)';
                pxGrid.style.gap = '3px';
                [2, 3, 4, 6, 8, 10, 16].forEach(sz => {
                    const item = document.createElement('div');
                    item.textContent = `${sz}px`;
                    item.style.padding = '3px 2px';
                    item.style.fontSize = '8.5px';
                    item.style.textAlign = 'center';
                    item.style.cursor = 'pointer';
                    item.style.borderRadius = '3px';
                    item.style.background = '#252526';
                    item.style.border = '1px solid #3c3c3c';
                    item.onmouseenter = () => item.style.background = '#094771';
                    item.onmouseleave = () => item.style.background = '#252526';
                    item.onclick = (ev) => {
                        ev.stopPropagation();
                        const vp = this.getViewportNode();
                        if (vp) {
                            this.stateManager.updateNodeParametersInPlace(vp.id, { mpmParticleDiameter: 0, mpmParticleSize: sz });
                            this.worker.postMessage({ type: 'setConfig', data: { mpmParticleDiameter: 0, mpmParticleSize: sz } });
                            sizePill.textContent = `Pt ${sz}px ▾`;
                            this.closePopover();
                        }
                    };
                    pxGrid.appendChild(item);
                });
                popover.appendChild(pxGrid);
            });
        };
        tdSize.appendChild(sizePill);
        tr.appendChild(tdSize);

        // Col 6: QTY (Quantity Selector Pill)
        const tdQty = document.createElement('td');
        tdQty.style.padding = '3px 4px';
        const qtyPill = document.createElement('div');
        qtyPill.id = this.getElId('viewport-mpm-qty-pill');
        qtyPill.style.fontSize = '9px';
        qtyPill.style.padding = '2px 4px';
        qtyPill.style.borderRadius = '3px';
        qtyPill.style.cursor = 'pointer';
        qtyPill.style.background = 'rgba(0, 173, 255, 0.12)';
        qtyPill.style.border = '1px solid rgba(0, 173, 255, 0.3)';
        qtyPill.style.color = '#00adff';
        qtyPill.style.fontWeight = '500';
        qtyPill.textContent = `${initQty} ▾`;
        qtyPill.onclick = (e) => {
            e.stopPropagation();
            const curQ = this.getViewportNode()?.parameters.mpmParticleQuantity || initQty;
            this.showQuantityPopover(qtyPill, curQ, 'mpm', (newQ) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { mpmParticleQuantity: newQ });
                    const updatedVp = this.getViewportNode();
                    this.worker.postMessage({
                        type: 'setConfig',
                        data: {
                            mpmParticleQuantity: newQ,
                            quantityStyles: buildAllQuantityStylesMap(updatedVp?.parameters || vp.parameters)
                        }
                    });
                    qtyPill.textContent = `${newQ} ▾`;
                    this.syncControls(false);
                }
            });
        };
        tdQty.appendChild(qtyPill);
        tr.appendChild(tdQty);

        // Col 7: BAR (Quantity Colour Bar Toggle)
        const tdBar = document.createElement('td');
        tdBar.style.padding = '3px 2px';
        tdBar.style.textAlign = 'center';
        const initCbShow = getQuantityStyle(vpNode?.parameters || {}, initQty).showColorbar !== false;
        const cbToggleBtn = this.createToggleBtn('viewport-mpm-cb-btn', '🎨', initCbShow, (v) => {
            const curQ = this.getViewportNode()?.parameters.mpmParticleQuantity || initQty;
            this.setQuantityShowColorbar(curQ, v);
        });
        cbToggleBtn.style.width = '22px';
        cbToggleBtn.title = 'Toggle Quantity Colour Bar (configure colormap, range, scale & bands on the Colour Bar)';
        tdBar.appendChild(cbToggleBtn);
        tr.appendChild(tdBar);

        // Col 8: OPACITY (Opacity Popover)
        const tdOpac = document.createElement('td');
        tdOpac.style.padding = '3px 4px';
        const initOpacity = vpNode ? (vpNode.parameters.mpmParticleOpacity ?? 1.0) : 1.0;
        const opacPill = document.createElement('button');
        opacPill.id = this.getElId('viewport-mpm-opac-pill');
        opacPill.textContent = `${Math.round(initOpacity * 100)}% ▾`;
        this.applyButtonStyle(opacPill);
        opacPill.style.fontSize = '8.5px';
        opacPill.style.width = '100%';
        opacPill.style.padding = '2px 0';
        opacPill.onclick = (e) => {
            e.stopPropagation();
            const curVal = this.getViewportNode()?.parameters.mpmParticleOpacity ?? 1.0;
            this.showOpacityPopover(opacPill, curVal, (newOpac) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { mpmParticleOpacity: newOpac });
                    this.worker.postMessage({ type: 'setConfig', data: { mpmParticleOpacity: newOpac } });
                    opacPill.textContent = `${Math.round(newOpac * 100)}% ▾`;
                }
            });
        };
        tdOpac.appendChild(opacPill);
        tr.appendChild(tdOpac);

        // Col 9: Empty Delete Cell
        const tdDel = document.createElement('td');
        tdDel.innerHTML = '<span style="color:#444;">—</span>';
        tdDel.style.textAlign = 'center';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private buildFEMMeshTableRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.showFEMMesh !== false) : true;
        const initSol = vpNode ? (vpNode.parameters.femSolid !== false) : true;
        const initWir = vpNode ? (vpNode.parameters.femWireframe !== false) : true;
        const initRes = vpNode ? (vpNode.parameters.femResults !== false) : true;
        const initQty = vpNode ? (vpNode.parameters.femQuantity || 'vonMises') : 'vonMises';
        const initOpac = vpNode ? (vpNode.parameters.femOpacity ?? 1.0) : 1.0;

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        // Col 1: Vis Checkbox
        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-fem-mesh-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('fem', showCb.checked);
        };
        this.bindEditingEvents(showCb);
        tdVis.appendChild(showCb);
        tr.appendChild(tdVis);

        // Col 2: Layer Title
        const tdLayer = document.createElement('td');
        tdLayer.style.padding = '3px 4px';
        const state = this.getTargetModel();
        let femCountText = '';
        if (state) {
            const femNodes = state.nodes.filter(n => n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D');
            if (femNodes.length > 0) {
                femCountText = `<span style="font-size: 8px; color: #00ff66; font-weight: normal; margin-left: 4px;">(Structural FEA Mesh)</span>`;
            }
        }
        tdLayer.innerHTML = `🏗️ <b>FEM Mesh</b>${femCountText}`;
        tr.appendChild(tdLayer);

        // Col 3: SOL (Solid Toggle Button)
        const tdSol = document.createElement('td');
        tdSol.style.padding = '3px 2px';
        tdSol.style.textAlign = 'center';
        const solBtn = this.createToggleBtn('viewport-fem-sol-btn', 'Sol', initSol, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { femSolid: v });
                this.worker.postMessage({ type: 'setConfig', data: { femSolid: v } });
                this.syncControls(true);
            }
        });
        tdSol.appendChild(solBtn);
        tr.appendChild(tdSol);

        // Col 4: LINES (Wireframe Toggle Button)
        const tdWir = document.createElement('td');
        tdWir.style.padding = '3px 2px';
        tdWir.style.textAlign = 'center';
        const wirBtn = this.createToggleBtn('viewport-fem-wir-btn', 'Wir', initWir, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { femWireframe: v });
                this.worker.postMessage({ type: 'setConfig', data: { femWireframe: v } });
                this.syncControls(true);
            }
        });
        tdWir.appendChild(wirBtn);
        tr.appendChild(tdWir);

        // Col 5: RES (Results Toggle Button)
        const tdRes = document.createElement('td');
        tdRes.style.padding = '3px 2px';
        tdRes.style.textAlign = 'center';
        const resBtn = this.createToggleBtn('viewport-fem-res-btn', 'Res', initRes, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { femResults: v });
                this.worker.postMessage({ type: 'setConfig', data: { femResults: v } });
                this.syncControls(true);
            }
        });
        tdRes.appendChild(resBtn);
        tr.appendChild(tdRes);

        // Col 6: QTY (Quantity Selector Pill)
        const tdQty = document.createElement('td');
        tdQty.style.padding = '3px 4px';
        const qtyPill = document.createElement('div');
        qtyPill.id = this.getElId('viewport-fem-qty-pill');
        qtyPill.style.fontSize = '9px';
        qtyPill.style.padding = '2px 4px';
        qtyPill.style.borderRadius = '3px';
        qtyPill.style.cursor = 'pointer';
        qtyPill.style.background = 'rgba(0, 255, 102, 0.12)';
        qtyPill.style.border = '1px solid rgba(0, 255, 102, 0.3)';
        qtyPill.style.color = '#00ff66';
        qtyPill.style.fontWeight = '500';
        qtyPill.textContent = `${initQty} ▾`;
        qtyPill.onclick = (e) => {
            e.stopPropagation();
            const curQ = this.getViewportNode()?.parameters.femQuantity || initQty;
            this.showQuantityPopover(qtyPill, curQ, 'fem', (newQ) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { femQuantity: newQ });
                    const updatedVp = this.getViewportNode();
                    this.worker.postMessage({
                        type: 'setConfig',
                        data: {
                            femQuantity: newQ,
                            quantityStyles: buildAllQuantityStylesMap(updatedVp?.parameters || vp.parameters)
                        }
                    });
                    qtyPill.textContent = `${newQ} ▾`;
                    this.syncControls(false);
                }
            });
        };
        tdQty.appendChild(qtyPill);
        tr.appendChild(tdQty);

        // Col 7: BAR (Quantity Colour Bar Toggle)
        const tdBar = document.createElement('td');
        tdBar.style.padding = '3px 2px';
        tdBar.style.textAlign = 'center';
        const initCbShow = getQuantityStyle(vpNode?.parameters || {}, initQty).showColorbar !== false;
        const cbToggleBtn = this.createToggleBtn('viewport-fem-cb-btn', '🎨', initCbShow, (v) => {
            const curQ = this.getViewportNode()?.parameters.femQuantity || initQty;
            this.setQuantityShowColorbar(curQ, v);
        });
        cbToggleBtn.style.width = '22px';
        cbToggleBtn.title = 'Toggle Quantity Colour Bar (configure colormap, range, scale & bands on the Colour Bar)';
        tdBar.appendChild(cbToggleBtn);
        tr.appendChild(tdBar);

        // Col 8: OPACITY (Opacity Select)
        const tdOpac = document.createElement('td');
        tdOpac.style.padding = '3px 4px';
        tdOpac.style.textAlign = 'center';
        const opacSel = document.createElement('select');
        opacSel.id = this.getElId('viewport-fem-opac-sel');
        this.applySelectStyle(opacSel);
        opacSel.style.width = '100%';
        opacSel.innerHTML = `
            <option value="1.0">100%</option>
            <option value="0.8">80%</option>
            <option value="0.6">60%</option>
            <option value="0.4">40%</option>
            <option value="0.2">20%</option>
            <option value="0.0">0%</option>
        `;
        this.selectOptionByNumericValue(opacSel, initOpac);
        this.bindEditingEvents(opacSel, () => {
            const vp = this.getViewportNode();
            if (vp) {
                const val = Number(opacSel.value);
                this.stateManager.updateNodeParametersInPlace(vp.id, { femOpacity: val });
                this.worker.postMessage({ type: 'setConfig', data: { femOpacity: val } });
            }
        });
        tdOpac.appendChild(opacSel);
        tr.appendChild(tdOpac);

        // Col 9: Delete / Empty
        const tdDel = document.createElement('td');
        tdDel.style.padding = '3px 2px';
        tdDel.style.textAlign = 'center';
        tdDel.innerHTML = '<span style="color:#555;">—</span>';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private buildBeamTableRow(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.showBeams !== false && vpNode.parameters.showRebar !== false) : true;
        const initSol = vpNode ? (vpNode.parameters.beamSolid !== false && vpNode.parameters.rebarSolid !== false) : true;
        const initWir = vpNode ? (vpNode.parameters.beamWireframe !== false && vpNode.parameters.rebarWireframe !== false) : true;
        const initRes = vpNode ? (vpNode.parameters.femResults !== false) : true;
        const initQty = vpNode ? (vpNode.parameters.beamQuantity || 'plasticStrain') : 'plasticStrain';
        const initRadius = vpNode ? (vpNode.parameters.beamRadius ?? vpNode.parameters.rebarRadius ?? 0.008) : 0.008;

        const tr = document.createElement('tr');
        tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';

        // Col 1: Vis Checkbox
        const tdVis = document.createElement('td');
        tdVis.style.padding = '3px 2px';
        tdVis.style.textAlign = 'center';
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-beam-mesh-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('beams', showCb.checked);
        };
        this.bindEditingEvents(showCb);
        tdVis.appendChild(showCb);
        tr.appendChild(tdVis);

        // Col 2: Layer Title
        const tdLayer = document.createElement('td');
        tdLayer.style.padding = '3px 4px';
        const state = this.stateManager.getCurrentState();
        let beamCountText = '';
        if (state) {
            const femNodes = state.nodes.filter(n => n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D');
            if (femNodes.length > 0) {
                beamCountText = `<span style="font-size: 8px; color: #ffaa00; font-weight: normal; margin-left: 4px;">(1D Lines)</span>`;
            }
        }
        tdLayer.innerHTML = `📐 <b>Beams / 1D Elements</b>${beamCountText}`;
        tr.appendChild(tdLayer);

        // Col 3: SOL (Solid 3D Ribbons Toggle Button)
        const tdSol = document.createElement('td');
        tdSol.style.padding = '3px 2px';
        tdSol.style.textAlign = 'center';
        const solBtn = this.createToggleBtn('viewport-beam-sol-btn', 'Sol', initSol, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { beamSolid: v, rebarSolid: v });
                this.worker.postMessage({ type: 'setConfig', data: { beamSolid: v, rebarSolid: v } });
                this.syncControls(true);
            }
        });
        tdSol.appendChild(solBtn);
        tr.appendChild(tdSol);

        // Col 4: LINES (Wireframe Toggle Button)
        const tdWir = document.createElement('td');
        tdWir.style.padding = '3px 2px';
        tdWir.style.textAlign = 'center';
        const wirBtn = this.createToggleBtn('viewport-beam-wir-btn', 'Wir', initWir, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { beamWireframe: v, rebarWireframe: v });
                this.worker.postMessage({ type: 'setConfig', data: { beamWireframe: v, rebarWireframe: v } });
                this.syncControls(true);
            }
        });
        tdWir.appendChild(wirBtn);
        tr.appendChild(tdWir);

        // Col 5: RES (Results Toggle Button)
        const tdRes = document.createElement('td');
        tdRes.style.padding = '3px 2px';
        tdRes.style.textAlign = 'center';
        const resBtn = this.createToggleBtn('viewport-beam-res-btn', 'Res', initRes, (v) => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { femResults: v });
                this.worker.postMessage({ type: 'setConfig', data: { femResults: v } });
                this.syncControls(true);
            }
        });
        tdRes.appendChild(resBtn);
        tr.appendChild(tdRes);

        // Col 6: QTY (Quantity Selector Pill)
        const tdQty = document.createElement('td');
        tdQty.style.padding = '3px 4px';
        const qtyPill = document.createElement('div');
        qtyPill.id = this.getElId('viewport-beam-qty-pill');
        qtyPill.style.fontSize = '9px';
        qtyPill.style.padding = '2px 4px';
        qtyPill.style.borderRadius = '3px';
        qtyPill.style.cursor = 'pointer';
        qtyPill.style.background = 'rgba(255, 170, 0, 0.12)';
        qtyPill.style.border = '1px solid rgba(255, 170, 0, 0.3)';
        qtyPill.style.color = '#ffaa00';
        qtyPill.style.fontWeight = '500';
        qtyPill.textContent = `${initQty} ▾`;
        qtyPill.onclick = (e) => {
            e.stopPropagation();
            const curQ = this.getViewportNode()?.parameters.beamQuantity || initQty;
            this.showQuantityPopover(qtyPill, curQ, 'beam', (newQ) => {
                const vp = this.getViewportNode();
                if (vp) {
                    this.stateManager.updateNodeParametersInPlace(vp.id, { beamQuantity: newQ });
                    const updatedVp = this.getViewportNode();
                    this.worker.postMessage({
                        type: 'setConfig',
                        data: {
                            beamQuantity: newQ,
                            quantityStyles: buildAllQuantityStylesMap(updatedVp?.parameters || vp.parameters)
                        }
                    });
                    qtyPill.textContent = `${newQ} ▾`;
                    this.syncControls(false);
                }
            });
        };
        tdQty.appendChild(qtyPill);
        tr.appendChild(tdQty);

        // Col 7: BAR (Quantity Colour Bar Toggle)
        const tdBar = document.createElement('td');
        tdBar.style.padding = '3px 2px';
        tdBar.style.textAlign = 'center';
        const initCbShow = getQuantityStyle(vpNode?.parameters || {}, initQty).showColorbar !== false;
        const cbToggleBtn = this.createToggleBtn('viewport-beam-cb-btn', '🎨', initCbShow, (v) => {
            const curQ = this.getViewportNode()?.parameters.beamQuantity || initQty;
            this.setQuantityShowColorbar(curQ, v);
        });
        cbToggleBtn.style.width = '22px';
        cbToggleBtn.title = 'Toggle Quantity Colour Bar (configure colormap, range, scale & bands on the Colour Bar)';
        tdBar.appendChild(cbToggleBtn);
        tr.appendChild(tdBar);

        // Col 8: RADIUS / SECTION DIAMETER
        const tdRadius = document.createElement('td');
        tdRadius.style.padding = '3px 4px';
        tdRadius.style.textAlign = 'center';
        const radSel = document.createElement('select');
        radSel.id = this.getElId('viewport-beam-radius-sel');
        this.applySelectStyle(radSel);
        radSel.style.width = '100%';
        radSel.innerHTML = `
            <option value="0.002">Ø4mm</option>
            <option value="0.004">Ø8mm</option>
            <option value="0.004765">Ø9.53mm (Kim 2022)</option>
            <option value="0.005">Ø10mm (HD10)</option>
            <option value="0.006">Ø12mm</option>
            <option value="0.008">Ø16mm</option>
            <option value="0.010">Ø20mm</option>
            <option value="0.012">Ø24mm</option>
            <option value="0.016">Ø32mm</option>
            <option value="0.020">Ø40mm</option>
        `;
        this.selectOptionByNumericValue(radSel, initRadius);
        this.bindEditingEvents(radSel, () => {
            const vp = this.getViewportNode();
            if (vp) {
                const val = Number(radSel.value);
                this.stateManager.updateNodeParametersInPlace(vp.id, { beamRadius: val, rebarRadius: val });
                this.worker.postMessage({ type: 'setConfig', data: { beamRadius: val, rebarRadius: val } });
            }
        });
        tdRadius.appendChild(radSel);
        tr.appendChild(tdRadius);

        // Col 9: Delete / Empty
        const tdDel = document.createElement('td');
        tdDel.style.padding = '3px 2px';
        tdDel.style.textAlign = 'center';
        tdDel.innerHTML = '<span style="color:#555;">—</span>';
        tr.appendChild(tdDel);

        parent.appendChild(tr);
    }

    private selectOptionByNumericValue(sel: HTMLSelectElement | null, val: number | string): void {
        if (!sel) return;
        const target = Number(val);
        let matched = false;
        for (let i = 0; i < sel.options.length; i++) {
            const optVal = Number(sel.options[i].value);
            if (Math.abs(optVal - target) < 0.0005 || (target > 0 && Math.abs(optVal - target) / target < 0.05)) {
                sel.selectedIndex = i;
                matched = true;
                break;
            }
        }
        if (!matched && sel.options.length > 0) {
            for (let i = 0; i < sel.options.length; i++) {
                if (Math.abs(Number(sel.options[i].value) - 0.5) < 0.001 || Math.abs(Number(sel.options[i].value) - 2.0) < 0.001) {
                    sel.selectedIndex = i;
                    break;
                }
            }
        }
    }



    private applySelectStyle(sel: HTMLSelectElement) {
        sel.style.background = '#1b1b1e';
        sel.style.color = '#fff';
        sel.style.border = '1px solid rgba(255, 255, 255, 0.12)';
        sel.style.borderRadius = '3px';
        sel.style.padding = '1px 3px';
        sel.style.fontSize = '10px';
        sel.style.outline = 'none';
        sel.style.width = '100%';
        sel.style.boxSizing = 'border-box';
        sel.style.minWidth = '0';
        sel.style.height = '20px';
    }

    private applyInputStyle(inp: HTMLInputElement) {
        inp.style.background = '#1b1b1e';
        inp.style.color = '#fff';
        inp.style.border = '1px solid rgba(255, 255, 255, 0.12)';
        inp.style.borderRadius = '3px';
        inp.style.padding = '1px 3px';
        inp.style.fontSize = '10px';
        inp.style.outline = 'none';
        inp.style.width = '100%';
        inp.style.boxSizing = 'border-box';
        inp.style.minWidth = '0';
        inp.style.height = '20px';
    }

    public setViewportNodeId(id: string | null): void {
        this.viewportNodeId = id;
    }

    private getViewportNode(): Node | null {
        const allModels = this.stateManager.getAllModels();
        if (this.viewportNodeId) {
            for (const m of allModels) {
                const node = m.nodes.find(n => n.id === this.viewportNodeId);
                if (node) return node;
            }
        }

        const currentModelId = this.getCurrentModelId();
        if (currentModelId) {
            const targetModel = allModels.find(m => m.id === currentModelId);
            let node = targetModel?.nodes.find(n => n.type === 'Telemetry3DViewport');
            if (!node && targetModel) {
                const has3D = targetModel.nodes.some(n => 
                    isDomainMesh3DNode(n.type) || n.type === 'CFDSolver3D' || 
                    isParticleDomain3DNode(n.type) || isParticleObject3DNode(n.type) || 
                    n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || 
                    n.type === 'STLGeometry'
                );
                if (has3D) {
                    this.stateManager.healModelGraph(targetModel);
                    node = targetModel.nodes.find(n => n.type === 'Telemetry3DViewport');
                }
            }
            if (node) return node;

            if (!this.virtualNodes[currentModelId]) {
                const defaultSlices = [
                    { axis: 'xy', offset: 0.5, quantities: ['pressure'], stride: 1, enabled: true }
                ];

                this.virtualNodes[currentModelId] = {
                    id: 'virtual-viewport-' + currentModelId,
                    type: 'Telemetry3DViewport',
                    parameters: {
                        ...this.stateManager.getDefaultParameters('Telemetry3DViewport'),
                        slices: defaultSlices
                    }
                };
            }
            return this.virtualNodes[currentModelId];
        }

        return null;
    }

    private getActiveLayerContext(vpNode: any): { layer: string, quantity: string, colormap: string } {
        const state = this.stateManager.getCurrentState();
        const nodes = state?.nodes || [];
        const hasFEM = nodes.some(n => n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'FEMFSICoupler3D' || n.type === 'MarineHarbourDomain');
        const hasMPM = nodes.some(n => isParticleDomain3DNode(n.type) || isParticleObject3DNode(n.type) || (n.type === 'MarineHarbourDomain' && isMarineHarbourMPMActive(n)));
        const hasCFD = nodes.some(n => n.type === 'CFDSolver3D' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D' || n.type === 'MarineHarbourDomain');
        const slices = vpNode?.parameters?.slices || [];
        const anySliceEnabled = slices.some((s: any) => s.enabled !== false);

        // If CFD has active slices and CFD solver is present, prioritize CFD slice
        if (anySliceEnabled && hasCFD) {
            const focusedIdx = vpNode?.parameters?.focusedSliceIndex ?? 0;
            const slice = slices[focusedIdx] || slices[0] || { quantities: ['pressure'] };
            const qty = slice.quantities?.[0] || 'pressure';
            const cmap = vpNode?.parameters?.quantity_colormaps?.[qty] || slice.colormap || vpNode?.parameters?.colormap || 'rainbow';
            return { layer: 'slice', quantity: qty, colormap: cmap };
        }

        // If FEM is present or FEM mesh is explicitly visible
        if (hasFEM || (vpNode?.parameters?.showFEMMesh !== false && (vpNode?.parameters?.femSolid !== false || vpNode?.parameters?.femWireframe !== false))) {
            const qty = vpNode?.parameters?.femQuantity || 'plasticStrain';
            const cmap = vpNode?.parameters?.femColormap || 'rainbow';
            return { layer: 'fem', quantity: qty, colormap: cmap };
        }

        // If Beams / 1D Elements are explicitly visible
        if ((vpNode?.parameters?.showBeams !== false && vpNode?.parameters?.showRebar !== false) &&
            (vpNode?.parameters?.beamSolid !== false || vpNode?.parameters?.rebarSolid !== false || vpNode?.parameters?.beamWireframe !== false || vpNode?.parameters?.rebarWireframe !== false)) {
            const qty = vpNode?.parameters?.beamQuantity || 'plasticStrain';
            const cmap = vpNode?.parameters?.beamColormap || 'rainbow';
            return { layer: 'beam', quantity: qty, colormap: cmap };
        }

        // If MPM is present and MPM particles are visible
        if (hasMPM && (vpNode?.parameters?.showMPMParticles !== false)) {
            const qty = vpNode?.parameters?.mpmParticleQuantity || 'vonMises';
            const cmap = vpNode?.parameters?.mpmParticleColormap || 'rainbow';
            return { layer: 'mpm', quantity: qty, colormap: cmap };
        }

        // If STL results are active
        if (vpNode?.parameters?.show_stl !== false && vpNode?.parameters?.stl_show_results !== false) {
            const qty = vpNode?.parameters?.stl_quantity || 'pressure';
            const cmap = vpNode?.parameters?.stl_colormap || 'rainbow';
            return { layer: 'stl', quantity: qty, colormap: cmap };
        }

        // Fallback to focused slice
        const { quantity } = getFocusedQuantityAndRange(vpNode || { parameters: {} });
        const cmap = vpNode?.parameters?.colormap || 'rainbow';
        return { layer: 'slice', quantity, colormap: cmap };
    }



    private _sendConfigTimeout: any = null;
    private _lastSendConfigTime: number = 0;

    public sendView3DConfig(immediate: boolean = true): void {
        const vpNode = this.getViewportNode();
        if (!vpNode) return;
        const net = (window as any).networkManager;
        if (!net || !net.isConnected()) return;

        const doSend = () => {
            let targetModelId = this.getCurrentModelId() || this.stateManager.getActiveModelId() || vpNode.id;
            const modelStatus = targetModelId ? this.stateManager.getModelStatus(targetModelId) : 'UNINITIALIZED';
            if (modelStatus === 'UNINITIALIZED' || modelStatus === 'INCOMPLETE' || modelStatus === 'TERMINATED' || modelStatus === 'ERROR') {
                return;
            }

            const showObstacles = vpNode.parameters.show_obstacles !== false;
            const obstaclesQuantity = vpNode.parameters.obstacles_quantity || 'pressure';
            const showSTL = vpNode.parameters.show_stl !== false;
            const stlShowResults = vpNode.parameters.stl_show_results !== false;
            const stlQuantity = vpNode.parameters.stl_quantity || 'pressure';

            const userSlices = (vpNode.parameters.slices ? [...vpNode.parameters.slices] : []);
            const fullSlices = [...userSlices];

            if (showObstacles) {
                fullSlices.push({
                    axis: 'obstacles',
                    offset: 0.0,
                    quantities: [obstaclesQuantity],
                    stride: 1
                });
            }
            if (showSTL && stlShowResults) {
                let volStride = 1;
                const meshNode = this.getMeshNode();
                if (meshNode) {
                    const cellSize = Number(meshNode.parameters.cell_size ?? 0.05);
                    const xmin = Number(meshNode.parameters.xmin ?? 0.0);
                    const xmax = Number(meshNode.parameters.xmax ?? 1.0);
                    const ymin = Number(meshNode.parameters.ymin ?? 0.0);
                    const ymax = Number(meshNode.parameters.ymax ?? 1.0);
                    const zmin = Number(meshNode.parameters.zmin ?? 0.0);
                    const zmax = Number(meshNode.parameters.zmax ?? 1.0);
                    const nx = Math.max(1, Math.round((xmax - xmin) / cellSize));
                    const ny = Math.max(1, Math.round((ymax - ymin) / cellSize));
                    const nz = Math.max(1, Math.round((zmax - zmin) / cellSize));
                    const totalCells = nx * ny * nz;
                    if (totalCells > 1000000) {
                        volStride = 4;
                    } else if (totalCells > 200000) {
                        volStride = 2;
                    }
                }
                fullSlices.push({
                    axis: 'volume',
                    offset: 0.0,
                    quantities: [stlQuantity],
                    stride: volStride
                });
            }

            const persistentRate = targetModelId ? this.stateManager.getModelRefreshRate(targetModelId) : Number(vpNode.parameters.refresh_rate ?? 0.5);
            net.send({
                command: "VIEW3D_CONFIG",
                modelId: targetModelId,
                refresh_rate: persistentRate,
                slices: fullSlices
            });
        };

        if (!immediate) {
            const now = Date.now();
            const elapsed = now - this._lastSendConfigTime;
            if (elapsed >= 100) {
                this._lastSendConfigTime = now;
                if (this._sendConfigTimeout) {
                    clearTimeout(this._sendConfigTimeout);
                    this._sendConfigTimeout = null;
                }
                doSend();
            } else if (!this._sendConfigTimeout) {
                this._sendConfigTimeout = setTimeout(() => {
                    this._sendConfigTimeout = null;
                    this._lastSendConfigTime = Date.now();
                    doSend();
                }, 100 - elapsed);
            }
            return;
        }

        if (this._sendConfigTimeout) {
            clearTimeout(this._sendConfigTimeout);
            this._sendConfigTimeout = null;
        }
        this._lastSendConfigTime = Date.now();
        doSend();
    }

    public getSlicesCarrierNode(): Node | null {
        const meshNode = this.getMeshNode();
        if (meshNode) return meshNode;
        const solverNode = this.getSolverNode();
        if (solverNode) return solverNode;
        return this.getViewportNode();
    }

    public getSlices(): any[] {
        const carrier = this.getSlicesCarrierNode();
        if (carrier && carrier.parameters?.slices && Array.isArray(carrier.parameters.slices)) {
            return carrier.parameters.slices;
        }
        const vpNode = this.getViewportNode();
        if (vpNode && vpNode.parameters?.slices && Array.isArray(vpNode.parameters.slices)) {
            return vpNode.parameters.slices;
        }
        return [];
    }

    public updateSlices(slices: any[], immediateNetwork: boolean = true) {
        if (this._updatingSlices) return;
        this._updatingSlices = true;
        try {
            const carrier = this.getSlicesCarrierNode();
            if (carrier) {
                this.stateManager.updateNodeParametersInPlace(carrier.id, { slices });
            }
            const vpNode = this.getViewportNode();
            if (vpNode && carrier?.id !== vpNode.id) {
                this.stateManager.updateNodeParametersInPlace(vpNode.id, { slices });
            }
            const modelId = this.getCurrentModelId();
            if (modelId) {
                this.stateManager.updateModelActiveViewSlices(modelId, slices);
            }
            
            const opacities = slices.map((s: any) => s.opacity !== undefined ? s.opacity : 1.0);
            this.worker.postMessage({
                type: 'setConfig',
                data: {
                    slices: slices,
                    sliceOpacities: opacities,
                    focusedSliceIndex: vpNode?.parameters.focusedSliceIndex ?? 0,
                    quantityRanges: vpNode?.parameters.quantity_ranges || {}
                }
            });

            this.sendView3DConfig(immediateNetwork);
        } finally {
            this._updatingSlices = false;
        }
    }

    public setSlices(slices: any[], immediateNetwork: boolean = true): void {
        this.updateSlices(slices, immediateNetwork);
    }

    public applyModelView(view: any): void {
        if (!view) return;
        if (view.camera) {
            const cam = view.camera;
            this.worker.postMessage({
                type: 'setView',
                data: {
                    pitch: cam.pitch,
                    yaw: cam.yaw,
                    distance: cam.distance,
                    targetX: cam.target ? cam.target[0] : 0,
                    targetY: cam.target ? cam.target[1] : 0,
                    targetZ: cam.target ? cam.target[2] : 0,
                    usePerspective: cam.usePerspective,
                    fov: cam.fov
                }
            });
            if (cam.usePerspective !== undefined) {
                this.usePerspective = Boolean(cam.usePerspective);
                this.syncProjectionButtons();
            }
        }
        if (view.slices && Array.isArray(view.slices)) {
            this.updateSlices(view.slices);
        }
        if (view.toggles) {
            const vpNode = this.getViewportNode();
            if (vpNode && vpNode.id && !vpNode.id.startsWith('virtual-viewport-')) {
                this.stateManager.updateNodeParametersInPlace(vpNode.id, view.toggles);
            }
            this.worker.postMessage({
                type: 'updateConfig',
                data: {
                    showGrid: view.toggles.show_grid !== false,
                    showGridBox: view.toggles.show_grid_box !== false,
                    cellEdges: Boolean(view.toggles.cell_edges),
                    showSTL: view.toggles.show_stl !== false,
                    stlOpacity: view.toggles.stl_opacity !== undefined ? Number(view.toggles.stl_opacity) : 0.5,
                    showObstacles: view.toggles.show_obstacles !== false,
                    obstaclesOpacity: view.toggles.obstacles_opacity !== undefined ? Number(view.toggles.obstacles_opacity) : 1.0
                }
            });
        }
    }

    public extractObjectGeometryData(node: any): any {
        if (!node) return null;
        const p = node.parameters || {};
        const meshNode = this.getMeshNode();
        const xmin = Number(meshNode?.parameters?.xmin ?? meshNode?.parameters?.x_min ?? 0.0);
        const xmax = Number(meshNode?.parameters?.xmax ?? meshNode?.parameters?.x_max ?? 1.0);
        const ymin = Number(meshNode?.parameters?.ymin ?? meshNode?.parameters?.y_min ?? 0.0);
        const ymax = Number(meshNode?.parameters?.ymax ?? meshNode?.parameters?.y_max ?? 1.0);
        const zmin = Number(meshNode?.parameters?.zmin ?? meshNode?.parameters?.z_min ?? 0.0);
        const zmax = Number(meshNode?.parameters?.zmax ?? meshNode?.parameters?.z_max ?? 1.0);
        const midX = (xmin + xmax) * 0.5;
        const midY = (ymin + ymax) * 0.5;
        const midZ = (zmin + zmax) * 0.5;

        const isDetonator = (node.type === 'DetonatorLocation3D' || node.type === 'DetonatorLocation' || node.type === 'TriggerLocation3D' || node.type === 'TriggerLocation');
        const shape = p.shape_type || p.shape || p.mesh_source || p.charge_shape || (isDetonator ? 'Sphere' : 'Box');
        const posX = Number(p.detonator_x ?? p.trigger_x ?? p.pos_x ?? p.x ?? p.charge_x ?? p.det_x ?? midX);
        const posY = Number(p.detonator_y ?? p.trigger_y ?? p.pos_y ?? p.y ?? p.charge_y ?? p.det_y ?? midY);
        const posZ = Number(p.detonator_z ?? p.trigger_z ?? p.pos_z ?? p.z ?? p.charge_z ?? p.det_z ?? midZ);
        const radius = Number(p.detonator_radius ?? p.trigger_radius ?? p.radius ?? p.det_radius ?? p.charge_radius ?? (isDetonator ? 0.05 : 0.1));
        const innerRadius = Number(p.inner_radius ?? 0.0);
        const height = Number(p.height ?? p.charge_height ?? 0.2);
        const sizeX = Number(p.size_x ?? p.lx ?? p.charge_lx ?? 0.2);
        const sizeY = Number(p.size_y ?? p.ly ?? p.charge_ly ?? 0.2);
        const sizeZ = Number(p.size_z ?? p.lz ?? p.charge_lz ?? 0.2);
        const rotX = Number(p.rot_x ?? p.charge_rot_x ?? 0.0);
        const rotY = Number(p.rot_y ?? p.charge_rot_y ?? 0.0);
        const rotZ = Number(p.rot_z ?? p.charge_rot_z ?? 0.0);

        return {
            objectType: node.type,
            objectId: node.id,
            label: p.name || p.label || node.type,
            shape: shape,
            shape_type: shape,
            pos_x: posX,
            pos_y: posY,
            pos_z: posZ,
            x: posX,
            y: posY,
            z: posZ,
            detonator_x: posX,
            detonator_y: posY,
            detonator_z: posZ,
            detonator_radius: radius,
            det_x: posX,
            det_y: posY,
            det_z: posZ,
            det_radius: radius,
            radius: radius,
            inner_radius: innerRadius,
            height: height,
            size_x: sizeX,
            size_y: sizeY,
            size_z: sizeZ,
            lx: sizeX,
            ly: sizeY,
            lz: sizeZ,
            rot_x: rotX,
            rot_y: rotY,
            rot_z: rotZ,
            origin_mode: p.origin_mode || 'CAD Origin',
            scale_x: Number(p.scale_x ?? p.scale_factor ?? 1.0),
            scale_y: Number(p.scale_y ?? p.scale_factor ?? 1.0),
            scale_z: Number(p.scale_z ?? p.scale_factor ?? 1.0),
            stl_file: p.stl_file || ''
        };
    }

    private getMeshNode() {
        const vpNode = this.getViewportNode();
        if (!vpNode) return null;

        const allModels = this.stateManager.getAllModels();
        let targetModel: any = null;
        const currentModelId = this.getCurrentModelId();
        if (currentModelId) {
            targetModel = allModels.find(m => m.id === currentModelId) || null;
        }
        if (!targetModel) {
            for (const m of Object.values(allModels)) {
                if (m.nodes.some(n => n.id === vpNode.id)) {
                    targetModel = m;
                    break;
                }
            }
        }
        if (!targetModel) return null;

        const solverNode = this.getSolverNode();
        if (solverNode && (solverNode.type === 'CFDSolver3D' || isParticleDomain3DNode(solverNode.type) || solverNode.type === 'FEMDomain3D' || solverNode.type === 'MarineHarbourDomain')) {
            const connToSolver = targetModel.connections.find((c: any) => c.toNode === solverNode.id && c.toPort === 'mesh');
            if (connToSolver) {
                const currNode = targetModel.nodes.find((n: any) => n.id === connToSolver.fromNode);
                if (currNode && (isDomainMesh3DNode(currNode.type) || isDomainMesh2DNode(currNode.type) || currNode.type === 'DomainMesh')) {
                    return currNode;
                }
            }
            if (solverNode.type === 'MarineHarbourDomain' && solverNode.parameters?.xmin !== undefined && solverNode.parameters?.xmax !== undefined) {
                return solverNode;
            }
        }
        // Fallback to explicit DomainMesh in targetModel
        const explicitMesh = targetModel.nodes.find((n: any) => isDomainMesh3DNode(n.type) || isDomainMesh2DNode(n.type) || n.type === 'DomainMesh');
        if (explicitMesh) return explicitMesh;

        // Fallback: check if domain node has explicit spatial parameters
        const mpmDomain = targetModel.nodes.find((n: any) => isParticleDomain3DNode(n.type));
        if (mpmDomain && mpmDomain.parameters?.xmin !== undefined && mpmDomain.parameters?.xmax !== undefined) return mpmDomain;
        const femDomain = targetModel.nodes.find((n: any) => n.type === 'FEMDomain3D');
        if (femDomain && femDomain.parameters?.xmin !== undefined && femDomain.parameters?.xmax !== undefined) return femDomain;
        const marineHarbour = targetModel.nodes.find((n: any) => n.type === 'MarineHarbourDomain');
        if (marineHarbour && marineHarbour.parameters?.xmin !== undefined && marineHarbour.parameters?.xmax !== undefined) return marineHarbour;

        return null;
    }

    public isIdealGas(): boolean {
        const targetModel = this.getTargetModel();
        if (!targetModel || !targetModel.nodes) return false;
        const cfd = targetModel.nodes.find((n: any) => ['CFDSolver3D', 'CFDSolver2D', 'CFDSolver1D', 'MarineHarbourDomain'].includes(n.type));
        if (cfd) {
            if (cfd.type === 'MarineHarbourDomain') return false;
            if (cfd.parameters?.init_mode === 'Ideal Gas' || cfd.parameters?.is_ideal_gas === true) return true;
            if (['Multi-Material JWL', 'From1D', 'From2D', 'From3D', 'JWL', 'Hydrostatic_Stratified_3D'].includes(cfd.parameters?.init_mode)) return false;
        }
        const mat = targetModel.nodes.find((n: any) => ['Material', 'ExplosiveMaterial'].includes(n.type));
        if (mat) {
            if (mat.parameters?.material_type === 'Ideal Gas' || mat.parameters?.material_type === 'Ideal Gas Charge' || mat.parameters?.explosive_type === 'MaterialIdealGas') return true;
            if (mat.parameters?.material_type === 'JWL Charge' || mat.parameters?.explosive_type === 'MaterialExplosive') return false;
        }
        return false;
    }

    private getSolverNode(): Node | null {
        const vpNode = this.getViewportNode();
        if (!vpNode) return null;

        const allModels = this.stateManager.getAllModels();
        let targetModel: any = null;
        const currentModelId = this.getCurrentModelId();
        if (currentModelId) {
            targetModel = allModels.find(m => m.id === currentModelId) || null;
        }
        if (!targetModel) {
            for (const m of Object.values(allModels)) {
                if (m.nodes.some(n => n.id === vpNode.id)) {
                    targetModel = m;
                    break;
                }
            }
        }
        if (!targetModel) return null;

        const connToViewport = targetModel.connections.find((c: any) => c.toNode === vpNode.id);
        if (connToViewport) {
            const connectedNode = targetModel.nodes.find((n: any) => n.id === connToViewport.fromNode);
            if (connectedNode) {
                if (connectedNode.type === 'FSICoupler3D' || connectedNode.type === 'FEMFSICoupler3D') {
                    const cfdConn = targetModel.connections.find((c: any) => c.toNode === connectedNode.id && c.toPort === 'cfd');
                    if (cfdConn) {
                        const cfdSolver = targetModel.nodes.find((n: any) => n.id === cfdConn.fromNode);
                        if (cfdSolver) return cfdSolver;
                    }
                } else {
                    return connectedNode;
                }
            }
        }
        return targetModel.nodes.find((n: any) => n.type === 'CFDSolver3D' || isParticleDomain3DNode(n.type) || n.type === 'FEMDomain3D' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D' || n.type === 'MarineHarbourDomain') || null;
    }

    private addSlice() {
        const carrier = this.getSlicesCarrierNode();
        const vpNode = this.getViewportNode();
        if (!carrier && !vpNode) return;
        const slices = [...this.getSlices()];
        const bounds = getSliceBounds('xy', this.getMeshNode());
        const defaultOffset = (bounds.min + bounds.max) / 2.0;

        const defaultQty = 'pressure';
        let auto_scale = true;
        let min_val = 101325.0;
        let max_val = 101325.0 * 10.0;

        const ranges = vpNode?.parameters.quantity_ranges || {};
        if (ranges[defaultQty]) {
            [min_val, max_val] = ranges[defaultQty];
        } else {
            const range = DEFAULT_QUANTITY_RANGES[defaultQty] || [0.0, 1.0];
            min_val = range[0];
            max_val = range[1];
        }

        slices.push({
            axis: 'xy',
            offset: defaultOffset,
            quantities: [defaultQty],
            stride: 1,
            opacity: 1.0,
            colormap: 'rainbow',
            auto_scale,
            log_scale: false,
            interpolate: true,
            min_val,
            max_val,
            enabled: true,
            smooth_contours: true,
            contour_levels: 0
        });
        this.needsSlicesRebuild = true;
        this.updateSlices(slices);
    }

    private deleteSlice(index: number) {
        const slices = [...this.getSlices()];
        if (slices.length > index) {
            slices.splice(index, 1);
            this.expandedSliceIndices.delete(index);
            this.needsSlicesRebuild = true;
            this.updateSlices(slices);
        }
    }

    private propagateSliceQuantitySettings(slices: any[], index: number, updates: any) {
        const currentSlice = slices[index];
        const currentQty = currentSlice.quantities?.[0] || 'pressure';

        // 1. Propagate updates to all other slices of the same quantity
        const keysToSync = ['min_val', 'max_val', 'auto_scale', 'log_scale'];
        const hasSyncKey = Object.keys(updates).some(k => keysToSync.includes(k));
        if (hasSyncKey) {
            slices.forEach((s, i) => {
                if (i !== index && (s.quantities?.[0] === currentQty)) {
                    keysToSync.forEach(k => {
                        if (updates[k] !== undefined) {
                            s[k] = updates[k];
                        }
                    });
                }
            });
        }
    }

    private updateSliceProperty(index: number, updates: any, immediateNetwork: boolean = true) {
        const vpNode = this.getViewportNode();
        const slices = [...this.getSlices()];
        if (slices.length > index) {
            const oldQty = slices[index].quantities?.[0] || 'pressure';
            const newQty = updates.quantities?.[0];
            
            // If changing axis, compute new offset (midpoint of the new axis bounds)
            if (updates.axis && updates.axis !== slices[index].axis) {
                const meshNode = this.getMeshNode();
                const bounds = getSliceBounds(updates.axis, meshNode);
                updates.offset = (bounds.min + bounds.max) / 2.0;
            }
            
            slices[index] = { ...slices[index], ...updates };

            if (newQty && newQty !== oldQty) {
                const st = getQuantityStyle(vpNode?.parameters || {}, newQty);
                slices[index].colormap = st.colormap;
                slices[index].min_val = st.minVal;
                slices[index].max_val = st.maxVal;
                slices[index].auto_scale = st.autoScale;
                slices[index].log_scale = st.logScale;
                slices[index].contour_levels = st.contourLevels;
                slices[index].smooth_contours = st.smoothContours;
                slices[index].interpolate = newQty === 'solid' ? false : st.interpolate;
                slices[index].show_colorbar = st.showColorbar;
            } else if (vpNode) {
                const activeQty = slices[index].quantities?.[0] || oldQty;
                const stylePatch: Partial<QuantityContourStyle> = {};
                if (updates.colormap !== undefined) stylePatch.colormap = normalizeColormapId(updates.colormap);
                if (updates.auto_scale !== undefined) stylePatch.autoScale = Boolean(updates.auto_scale);
                if (updates.log_scale !== undefined) stylePatch.logScale = Boolean(updates.log_scale);
                if (updates.min_val !== undefined) stylePatch.minVal = Number(updates.min_val);
                if (updates.max_val !== undefined) stylePatch.maxVal = Number(updates.max_val);
                if (updates.contour_levels !== undefined) stylePatch.contourLevels = Number(updates.contour_levels);
                if (updates.smooth_contours !== undefined) stylePatch.smoothContours = Boolean(updates.smooth_contours);
                if (updates.interpolate !== undefined) stylePatch.interpolate = Boolean(updates.interpolate);
                if (updates.show_colorbar !== undefined) stylePatch.showColorbar = Boolean(updates.show_colorbar);
                if (Object.keys(stylePatch).length > 0) {
                    const { updates: qUpdates } = applyQuantityStyleUpdate(vpNode.parameters, activeQty, stylePatch);
                    this.stateManager.updateNodeParametersInPlace(vpNode.id, qUpdates);
                }
            }

            this.propagateSliceQuantitySettings(slices, index, updates);
            this.updateSlices(slices, immediateNetwork);
        }
    }

    private syncControls(postToWorker: boolean = true) {
        const vpNode = this.getViewportNode();
        const geomNode = this.getGeometryNode();
        this.syncColorbarOverlay(vpNode || { parameters: {} });
        if (!vpNode) return;

        const solverNode = this.getSolverNode();

        // Resolve connected DomainMesh3D
        const meshNode = this.getMeshNode();

        // Sync Bottom Controls Dock Chips & Inputs
        const updateChipStyle = (idSuffix: string, active: boolean) => {
            const chip = document.getElementById(this.getElId(`viewport-chip-${idSuffix}`));
            if (chip) {
                chip.dataset.active = String(active);
                chip.style.background = active ? '#007acc' : '#25252a';
                chip.style.border = active ? '1px solid #00adff' : '1px solid rgba(255,255,255,0.12)';
                chip.style.color = active ? '#ffffff' : '#aaaaaa';
                chip.style.fontWeight = active ? '600' : '500';
            }
        };

        const slicesEnabled = (vpNode.parameters.slices || []).some((s: any) => s.enabled !== false);
        const femVisible = vpNode.parameters.showFEMMesh !== false && (vpNode.parameters.femSolid !== false || vpNode.parameters.femWireframe !== false);
        const beamVisible = vpNode.parameters.showBeams !== false && (vpNode.parameters.beamSolid !== false || vpNode.parameters.beamWireframe !== false);
        const rebarVisible = vpNode.parameters.showRebar !== false && (vpNode.parameters.rebarSolid !== false || vpNode.parameters.rebarWireframe !== false);
        updateChipStyle('slices', slicesEnabled);
        updateChipStyle('fem', femVisible);
        updateChipStyle('beams', beamVisible);
        updateChipStyle('rebar', rebarVisible);
        updateChipStyle('mpm', vpNode.parameters.showMPMParticles !== false);
        updateChipStyle('stl', vpNode.parameters.show_stl !== false);
        updateChipStyle('obstacles', vpNode.parameters.show_obstacles !== false);
        updateChipStyle('grid', this.isGridEnabled(vpNode));
        updateChipStyle('gauges', vpNode.parameters.show_gauges !== false);
        updateChipStyle('lighting', vpNode.parameters.lightingEnabled !== false);

        const stlStyle = getQuantityStyle(vpNode.parameters, vpNode.parameters.stl_quantity || 'pressure');
        const obsStyle = getQuantityStyle(vpNode.parameters, vpNode.parameters.obstacles_quantity || 'pressure');
        const mpmStyle = getQuantityStyle(vpNode.parameters, vpNode.parameters.mpmParticleQuantity || 'vonMises');
        const femStyle = getQuantityStyle(vpNode.parameters, vpNode.parameters.femQuantity || 'vonMises');
        const beamStyle = getQuantityStyle(vpNode.parameters, vpNode.parameters.beamQuantity || 'plasticStrain');

        const colorbarsShown = femStyle.showColorbar
            || mpmStyle.showColorbar
            || stlStyle.showColorbar
            || obsStyle.showColorbar
            || beamStyle.showColorbar
            || (vpNode.parameters.slices || []).some((s: any) => getQuantityStyle(vpNode.parameters, s?.quantities?.[0] || 'pressure').showColorbar);
        updateChipStyle('colorbars', colorbarsShown);

        const topModelBadge = document.getElementById(this.getElId('viewport-top-model-badge'));
        if (topModelBadge) {
            const m = this.getTargetModel();
            topModelBadge.innerHTML = `🧊 ${m?.name || '3D Viewport'}`;
        }
        const topProjBtn = document.getElementById(this.getElId('viewport-top-proj-btn'));
        if (topProjBtn) {
            topProjBtn.innerHTML = this.usePerspective ? '👁️ Persp' : '📐 Ortho';
        }

        const activeCtx = this.getActiveLayerContext(vpNode);
        const dockQtySel = document.getElementById(this.getElId('viewport-dock-qty-sel')) as HTMLSelectElement;
        if (dockQtySel && dockQtySel.dataset.editing !== 'true' && document.activeElement !== dockQtySel) {
            dockQtySel.value = activeCtx.quantity || 'pressure';
        }

        const dockCmapSel = document.getElementById(this.getElId('viewport-dock-cmap-sel')) as HTMLSelectElement;
        if (dockCmapSel && dockCmapSel.dataset.editing !== 'true' && document.activeElement !== dockCmapSel) {
            dockCmapSel.value = activeCtx.colormap || 'rainbow';
        }

        // 1. Sync Render Settings & Global Refresh Rates

        const currentTargetModel = this.getTargetModel();
        const rateVal = currentTargetModel ? this.stateManager.getModelRefreshRate(currentTargetModel.id) : Number(vpNode.parameters.refresh_rate ?? 0.5);

        const rateSelMatrix = document.getElementById(this.getElId('viewport-refresh-rate-sel-matrix')) as HTMLSelectElement;
        if (rateSelMatrix && rateSelMatrix.dataset.editing !== 'true' && document.activeElement !== rateSelMatrix) {
            this.selectOptionByNumericValue(rateSelMatrix, rateVal);
        }

        const rateSelDock = document.getElementById(this.getElId('viewport-refresh-rate-sel-dock')) as HTMLSelectElement;
        if (rateSelDock && rateSelDock.dataset.editing !== 'true' && document.activeElement !== rateSelDock) {
            this.selectOptionByNumericValue(rateSelDock, rateVal);
        }

        // Lighting & AO Table Row Sync
        const lightCb = document.getElementById(this.getElId('viewport-lighting-cb')) as HTMLInputElement;
        if (lightCb && document.activeElement !== lightCb) lightCb.checked = vpNode.parameters.lightingEnabled !== false;
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-ao-btn')), vpNode.parameters.aoEnabled !== false);

        const ambSlider = document.getElementById(this.getElId('viewport-ambient-slider')) as HTMLInputElement;
        if (ambSlider && document.activeElement !== ambSlider) {
            const val = vpNode.parameters.ambientLevel ?? 0.3;
            ambSlider.value = String(val);
            const ambLabel = ambSlider.previousElementSibling as HTMLElement;
            if (ambLabel) ambLabel.innerHTML = `Ambient Level: ${Number(val).toFixed(2)}`;
        }
        const specSlider = document.getElementById(this.getElId('viewport-specular-slider')) as HTMLInputElement;
        if (specSlider && document.activeElement !== specSlider) {
            const val = vpNode.parameters.specularIntensity ?? 0.4;
            specSlider.value = String(val);
            const specLabel = specSlider.previousElementSibling as HTMLElement;
            if (specLabel) specLabel.innerHTML = `Specular Level: ${Number(val).toFixed(2)}`;
        }

        // STL Table Row Sync
        const stlShowCb = document.getElementById(this.getElId('viewport-stl-show-cb')) as HTMLInputElement;
        if (stlShowCb && document.activeElement !== stlShowCb) stlShowCb.checked = vpNode.parameters.show_stl !== false;
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-stl-solids-btn')), vpNode.parameters.stl_solids !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-stl-wf-btn')), !!vpNode.parameters.stl_wireframe);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-stl-show-results-btn')), vpNode.parameters.stl_show_results !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-stl-cb-btn')), stlStyle.showColorbar);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-stl-autoscale-btn')), stlStyle.autoScale);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-stl-logscale-btn')), stlStyle.logScale);

        // Obstacles Table Row Sync
        const obsShowCb = document.getElementById(this.getElId('viewport-obs-show-cb')) as HTMLInputElement;
        if (obsShowCb && document.activeElement !== obsShowCb) obsShowCb.checked = vpNode.parameters.show_obstacles !== false;
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-obs-solid-btn')), vpNode.parameters.obstacles_solid !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-obs-grid-btn')), vpNode.parameters.obstacles_gridlines !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-obs-light-btn')), vpNode.parameters.obstacles_lighting !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-obs-cb-btn')), obsStyle.showColorbar);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-obs-auto-btn')), obsStyle.autoScale);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-obs-log-btn')), obsStyle.logScale);

        // Charge Table Row Sync
        const chargeShowCb = document.getElementById(this.getElId('viewport-charge-show-cb')) as HTMLInputElement;
        if (chargeShowCb && document.activeElement !== chargeShowCb) chargeShowCb.checked = vpNode.parameters.show_charge !== false;
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-charge-solid-btn')), vpNode.parameters.charge_solid !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-charge-wf-btn')), vpNode.parameters.charge_wireframe !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-charge-light-btn')), vpNode.parameters.charge_lighting !== false);

        // Detonators Table Row Sync
        const detShowCb = document.getElementById(this.getElId('viewport-det-show-cb')) as HTMLInputElement;
        if (detShowCb && document.activeElement !== detShowCb) detShowCb.checked = (vpNode.parameters.show_detonators !== false && vpNode.parameters.show_detonator !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-det-solid-btn')), (vpNode.parameters.detonators_solid !== false && vpNode.parameters.detonator_solid !== false));
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-det-wf-btn')), (vpNode.parameters.detonators_wireframe !== false && vpNode.parameters.detonator_wireframe !== false));
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-det-light-btn')), (vpNode.parameters.detonators_lighting !== false && vpNode.parameters.detonator_lighting !== false));

        // Grid & Box Table Row Sync
        const gridCb = document.getElementById(this.getElId('viewport-grid-cb')) as HTMLInputElement;
        if (gridCb && document.activeElement !== gridCb) gridCb.checked = this.isGridEnabled(vpNode);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-edges-btn')), !!vpNode.parameters.cell_edges);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-box-btn')), this.isGridBoxEnabled(vpNode));

        // Gauges Table Row Sync
        const showGauges = vpNode.parameters.show_gauges !== false;
        const gaugeSize = vpNode.parameters.gauge_size ?? 1.0;
        const gaugeOpacity = vpNode.parameters.gauge_opacity ?? 1.0;
        const gaugeQuantity = vpNode.parameters.gauge_quantity || 'pressure';
        const gaugeSolid = vpNode.parameters.gauge_solid !== false;
        const gauges = this.getVirtualGauges();

        const showGaugesCb = document.getElementById(this.getElId('viewport-gauges-cb')) as HTMLInputElement;
        if (showGaugesCb && document.activeElement !== showGaugesCb) showGaugesCb.checked = showGauges;
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-gauge-solid-btn')), gaugeSolid);

        // MPM / γ-SPH Particles Table Row Sync
        const mpmLabelTd = document.getElementById(this.getElId('viewport-mpm-particles-label'));
        if (mpmLabelTd) {
            const nextHtml = this.buildParticleLayerLabelHtml();
            if (mpmLabelTd.innerHTML !== nextHtml) mpmLabelTd.innerHTML = nextHtml;
        }
        const mpmShowCb = document.getElementById(this.getElId('viewport-mpm-particles-cb')) as HTMLInputElement;
        if (mpmShowCb && document.activeElement !== mpmShowCb) mpmShowCb.checked = vpNode.parameters.showMPMParticles !== false;
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-mpm-cb-btn')), mpmStyle.showColorbar);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-mpm-auto-btn')), mpmStyle.autoScale);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-mpm-log-btn')), mpmStyle.logScale);

        const mpmSizePill = document.getElementById(this.getElId('viewport-mpm-size-btn')) as HTMLButtonElement;
        if (mpmSizePill) {
            const curDiam = Number(vpNode.parameters.mpmParticleDiameter ?? 0);
            const curSize = Number(vpNode.parameters.mpmParticleSize ?? 4.0);
            if (curDiam > 0) {
                mpmSizePill.textContent = `Ø ${formatSIDiameter(curDiam)} ▾`;
            } else {
                mpmSizePill.textContent = `Pt ${curSize}px ▾`;
            }
        }
        const mpmQtyPill = document.getElementById(this.getElId('viewport-mpm-qty-pill'));
        if (mpmQtyPill) {
            const curQty = vpNode.parameters.mpmParticleQuantity || 'vonMises';
            mpmQtyPill.textContent = `${curQty} ▾`;
        }

        // FEM Mesh Table Row Sync
        const femMeshCb = document.getElementById(this.getElId('viewport-fem-mesh-cb')) as HTMLInputElement;
        if (femMeshCb && document.activeElement !== femMeshCb) femMeshCb.checked = vpNode.parameters.showFEMMesh !== false;
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-fem-sol-btn')), vpNode.parameters.femSolid !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-fem-wir-btn')), vpNode.parameters.femWireframe !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-fem-res-btn')), vpNode.parameters.femResults !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-fem-cb-btn')), femStyle.showColorbar);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-fem-auto-btn')), femStyle.autoScale);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-fem-log-btn')), femStyle.logScale);

        const femLvlPill = document.getElementById(this.getElId('viewport-fem-lvl-pill'));
        if (femLvlPill) {
            const curLvl = femStyle.contourLevels ?? 0;
            femLvlPill.textContent = (!femStyle.smoothContours && curLvl > 1) ? `${curLvl}L` : 'CONT';
            femLvlPill.style.background = (!femStyle.smoothContours && curLvl > 1) ? 'rgba(56, 189, 248, 0.2)' : 'rgba(255, 255, 255, 0.08)';
            femLvlPill.style.color = (!femStyle.smoothContours && curLvl > 1) ? '#38bdf8' : '#94a3b8';
            femLvlPill.style.border = (!femStyle.smoothContours && curLvl > 1) ? '1px solid rgba(56, 189, 248, 0.35)' : '1px solid rgba(255, 255, 255, 0.15)';
        }

        // Beams Table Row Sync
        const beamMeshCb = document.getElementById(this.getElId('viewport-beam-mesh-cb')) as HTMLInputElement;
        if (beamMeshCb && document.activeElement !== beamMeshCb) beamMeshCb.checked = (vpNode.parameters.showBeams !== false && vpNode.parameters.showRebar !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-beam-sol-btn')), vpNode.parameters.beamSolid !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-beam-wir-btn')), vpNode.parameters.beamWireframe !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-beam-res-btn')), vpNode.parameters.femResults !== false);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-beam-cb-btn')), beamStyle.showColorbar);
        this.syncToggleBtnState(document.getElementById(this.getElId('viewport-beam-auto-btn')), beamStyle.autoScale);

        const modelState = currentTargetModel;
        const allStlEntries = this.getAllSTLGeometryNodes(modelState);

        if (postToWorker) {
            const qCmaps = vpNode.parameters.quantity_colormaps || {};
            const stlQty = vpNode.parameters.stl_quantity || 'pressure';
            const resStlCmap = qCmaps[stlQty] || vpNode.parameters.stl_colormap || 'rainbow';

            const obsQty = vpNode.parameters.obstacles_quantity || 'pressure';
            const resObsCmap = qCmaps[obsQty] || vpNode.parameters.obstacles_colormap || 'rainbow';

            // Use model-scoped solver/domain nodes to avoid bleeding from other models
            const solverNode3D = this.getSolverNode();
            const domainMesh3DNode = this.getMeshNode();
            const sphDomainNode = modelState?.nodes.find((n: any) => n.type === 'SPHDomain3D') || null;
            let domainMesh3D: any = (domainMesh3DNode && (isDomainMesh3DNode(domainMesh3DNode.type) || domainMesh3DNode.type === 'MarineHarbourDomain' || isParticleDomain3DNode(domainMesh3DNode.type) || domainMesh3DNode.type === 'FEMDomain3D')) ? domainMesh3DNode : null;
            if (!domainMesh3D && solverNode3D && (solverNode3D.type === 'MarineHarbourDomain' || isParticleDomain3DNode(solverNode3D.type) || solverNode3D.type === 'FEMDomain3D')) {
                if (solverNode3D.parameters?.xmin !== undefined && solverNode3D.parameters?.xmax !== undefined) {
                    domainMesh3D = solverNode3D;
                }
            }
            let xmin = Number(domainMesh3D?.parameters.xmin ?? domainMesh3D?.parameters.x_min ?? 0.0);
            let xmax = Number(domainMesh3D?.parameters.xmax ?? domainMesh3D?.parameters.x_max ?? 1.0);
            let ymin = Number(domainMesh3D?.parameters.ymin ?? domainMesh3D?.parameters.y_min ?? 0.0);
            let ymax = Number(domainMesh3D?.parameters.ymax ?? domainMesh3D?.parameters.y_max ?? 1.0);
            let zmin = Number(domainMesh3D?.parameters.zmin ?? domainMesh3D?.parameters.z_min ?? 0.0);
            let zmax = Number(domainMesh3D?.parameters.zmax ?? domainMesh3D?.parameters.z_max ?? 1.0);
            let cellSize = Number(domainMesh3D?.parameters.cell_size ?? domainMesh3D?.parameters.dx ?? 0.01);
            if (!domainMesh3D && sphDomainNode && modelState) {
                const sphObjs = modelState.nodes.filter((n: any) => isParticleObject3DNode(n.type));
                const autoSph = computeSPHAutoFitBounds3D(sphDomainNode.parameters, sphObjs);
                xmin = autoSph.xmin; xmax = autoSph.xmax;
                ymin = autoSph.ymin; ymax = autoSph.ymax;
                zmin = autoSph.zmin; zmax = autoSph.zmax;
                cellSize = autoSph.dx;
            }
            let nx = Number(domainMesh3D?.parameters.nx ?? Math.max(1, Math.round((xmax - xmin) / cellSize)));
            let ny = Number(domainMesh3D?.parameters.ny ?? Math.max(1, Math.round((ymax - ymin) / cellSize)));
            let nz = Number(domainMesh3D?.parameters.nz ?? Math.max(1, Math.round((zmax - zmin) / cellSize)));

            // Resolve the charge node via connections from the model-scoped solver or standalone node in model
            const chargeConn = (solverNode3D && modelState) ? modelState.connections.find((c: any) => c.toNode === solverNode3D.id && c.toPort === 'charge') : null;
            const chargeNode = chargeConn
                ? modelState?.nodes.find((n: any) => n.id === chargeConn.fromNode)
                : (modelState?.nodes.find((n: any) => n.type === 'Charge3D' || n.type === 'Charge') || null);

            let chargeParams: any = null;
            if (chargeNode) {
                const shape = chargeNode.parameters.charge_shape || 'Sphere';
                const cx = Number(chargeNode.parameters.charge_x ?? ((xmin + xmax) * 0.5));
                const cy = Number(chargeNode.parameters.charge_y ?? ((ymin + ymax) * 0.5));
                const cz = Number(chargeNode.parameters.charge_z ?? ((zmin + zmax) * 0.5));
                const radius = Number(chargeNode.parameters.charge_radius ?? 0.1);
                const height = Number(chargeNode.parameters.charge_height ?? 0.2);
                const lx = Number(chargeNode.parameters.charge_lx ?? 0.2);
                const ly = Number(chargeNode.parameters.charge_ly ?? 0.2);
                const lz = Number(chargeNode.parameters.charge_lz ?? 0.2);
                const rot_x = Number(chargeNode.parameters.charge_rot_x ?? 0.0);
                const rot_y = Number(chargeNode.parameters.charge_rot_y ?? 0.0);
                const rot_z = Number(chargeNode.parameters.charge_rot_z ?? 0.0);

                chargeParams = {
                    id: chargeNode.id,
                    type: chargeNode.type,
                    shape: shape,
                    x: cx, y: cy, z: cz,
                    radius: radius, height: height,
                    lx: lx, ly: ly, lz: lz,
                    rot_x: rot_x, rot_y: rot_y, rot_z: rot_z,
                    visible: (chargeNode.parameters.visible !== false && !chargeNode.parameters.hidden)
                };

                const detConn = (solverNode3D && modelState) ? modelState.connections.find((c: any) => c.toNode === solverNode3D.id && (c.toPort === 'trigger' || c.toPort === 'detonator')) : null;
                const detNode = detConn
                    ? modelState?.nodes.find((n: any) => n.id === detConn.fromNode)
                    : (modelState?.nodes.find((n: any) => n.type === 'TriggerLocation3D' || n.type === 'TriggerLocation' || n.type === 'DetonatorLocation3D' || n.type === 'DetonatorLocation') || null);
                if (detNode) {
                    chargeParams.det_x = Number(detNode.parameters.detonator_x ?? detNode.parameters.det_x ?? detNode.parameters.trigger_x ?? detNode.parameters.x ?? cx);
                    chargeParams.det_y = Number(detNode.parameters.detonator_y ?? detNode.parameters.det_y ?? detNode.parameters.trigger_y ?? detNode.parameters.y ?? cy);
                    chargeParams.det_z = Number(detNode.parameters.detonator_z ?? detNode.parameters.det_z ?? detNode.parameters.trigger_z ?? detNode.parameters.z ?? cz);
                }
            } else if (modelState) {
                chargeParams = this.resolveRemap3DChargeParams(modelState, xmin, xmax, ymin, ymax, zmin, zmax);
            }

            const mpmObjects = this.getDiscoveredMPMObjects(modelState);

            const discoveredParts = this.getDiscoveredFEMParts();
            const femObjects = discoveredParts.map(p => ({
                id: p.id,
                node_id: p.nodeId,
                type: p.isLine ? 'FEMBeam3D' : 'FEMObject3D',
                part_type: p.isLine ? 'beam' : 'solid',
                name: p.name,
                visible: p.visible,
                render_mode: p.renderMode,
                opacity: p.opacity,
                color: p.color,
                shape: p.shapeType || 'Box',
                shape_type: p.shapeType || 'Box',
                mesh_source: (p.shapeType === 'Cylinder' ? 'Cylinder Generator' : (p.shapeType === 'LS-DYNA File' ? 'LS-DYNA Keyword File' : 'Box Generator')),
                origin_mode: p.originMode || 'Center',
                x: p.x,
                y: p.y,
                z: p.z,
                pos_x: p.x,
                pos_y: p.y,
                pos_z: p.z,
                size_x: p.sizeX,
                size_y: p.sizeY,
                size_z: p.sizeZ,
                radius: p.radius ?? 0.1,
                inner_radius: p.innerRadius ?? 0.0,
                height: p.height ?? 0.2,
                nx: p.nx ?? 10,
                ny: p.ny ?? 10,
                nz: p.nz ?? 10,
                rot_x: p.rotX ?? 0.0,
                rot_y: p.rotY ?? 0.0,
                rot_z: p.rotZ ?? 0.0,
                is_line: p.isLine,
                bounds: p.bounds
            }));

            const detonatorNodes = modelState?.nodes.filter((n: any) => n.type === 'TriggerLocation3D' || n.type === 'TriggerLocation' || n.type === 'DetonatorLocation3D' || n.type === 'DetonatorLocation') || [];
            let detonatorsList = detonatorNodes.map((n: any) => ({
                id: n.id,
                x: Number(n.parameters?.detonator_x ?? n.parameters?.trigger_x ?? n.parameters?.det_x ?? n.parameters?.pos_x ?? n.parameters?.x ?? 0),
                y: Number(n.parameters?.detonator_y ?? n.parameters?.trigger_y ?? n.parameters?.det_y ?? n.parameters?.pos_y ?? n.parameters?.y ?? 0),
                z: Number(n.parameters?.detonator_z ?? n.parameters?.trigger_z ?? n.parameters?.det_z ?? n.parameters?.pos_z ?? n.parameters?.z ?? 0),
                radius: Number(n.parameters?.detonator_radius ?? n.parameters?.trigger_radius ?? n.parameters?.det_radius ?? n.parameters?.radius ?? 0.01),
                visible: n.parameters?.visible !== false && !n.parameters?.hidden
            }));
            if (detonatorsList.length === 0 && chargeParams && (chargeParams.det_x !== undefined || chargeParams.det_y !== undefined || chargeParams.det_z !== undefined)) {
                detonatorsList = [{
                    id: 'det_core',
                    x: chargeParams.det_x,
                    y: chargeParams.det_y,
                    z: chargeParams.det_z,
                    radius: 0.015,
                    visible: true
                }];
            }

            const submeshes: any[] = [];

            if (!domainMesh3D && femObjects.length > 0) {
                let minX = Infinity, maxX = -Infinity;
                let minY = Infinity, maxY = -Infinity;
                let minZ = Infinity, maxZ = -Infinity;
                for (const o of femObjects) {
                    const hx = (Number(o.size_x) || 0.2) * 0.5;
                    const hy = (Number(o.size_y) || 0.2) * 0.5;
                    const hz = (Number(o.size_z) || 0.2) * 0.5;
                    minX = Math.min(minX, o.x - hx);
                    maxX = Math.max(maxX, o.x + hx);
                    minY = Math.min(minY, o.y - hy);
                    maxY = Math.max(maxY, o.y + hy);
                    minZ = Math.min(minZ, o.z - hz);
                    maxZ = Math.max(maxZ, o.z + hz);
                }
                if (isFinite(minX) && isFinite(maxX) && maxX > minX) {
                    xmin = minX; xmax = maxX;
                    ymin = minY; ymax = maxY;
                    zmin = minZ; zmax = maxZ;
                    cellSize = Math.max(0.001, (xmax - xmin) / 64.0);
                    nx = Math.max(1, Math.round((xmax - xmin) / cellSize));
                    ny = Math.max(1, Math.round((ymax - ymin) / cellSize));
                    nz = Math.max(1, Math.round((zmax - zmin) / cellSize));
                }
            }

            if (postToWorker) {
                const cfgData: any = {
                    xmin,
                    xmax,
                    ymin,
                    ymax,
                    zmin,
                    zmax,
                    dx: cellSize,
                    dy: cellSize,
                    dz: cellSize,
                    nx,
                    ny,
                    nz,
                    quantityStyles: buildAllQuantityStylesMap(vpNode.parameters),
                    quantityColormaps: qCmaps,
                    quantityRanges: vpNode.parameters.quantity_ranges,
                    quantityAutoScales: vpNode.parameters.quantity_auto_scales,
                    quantityLogScales: vpNode.parameters.quantity_log_scales,
                    lockQuantityRanges: vpNode.parameters.lock_quantity_ranges !== false,
                    mpmLockQuantityRange: vpNode.parameters.mpm_lock_quantity_range !== false,
                    femLockQuantityRange: vpNode.parameters.fem_lock_quantity_range !== false,
                    beamLockQuantityRange: vpNode.parameters.beam_lock_quantity_range !== false,
                    stlLockQuantityRange: vpNode.parameters.stl_lock_quantity_range !== false,
                    obstaclesLockQuantityRange: vpNode.parameters.obstacles_lock_quantity_range !== false,
                    showGauges,
                    gaugeSize,
                    gaugeOpacity,
                    gaugeQuantity,
                    gaugeSolid,
                    gauges,
                    gridOpacity: vpNode.parameters.grid_opacity ?? 1.0,
                    gridMeshlines: vpNode.parameters.cell_edges === true,
                    showGridBox: this.isGridBoxEnabled(vpNode),
                    stlColormap: resStlCmap,
                    obstaclesColormap: resObsCmap,
                    obstaclesQuantity: obsQty,
                    obstaclesSolid: vpNode.parameters.obstacles_solid !== false,
                    obstaclesGridlines: vpNode.parameters.obstacles_gridlines !== false,
                    obstaclesLighting: vpNode.parameters.obstacles_lighting !== false,
                    obstaclesOpacity: vpNode.parameters.obstacles_opacity ?? 1.0,
                    obstaclesAutoScale: vpNode.parameters.obstacles_auto_scale !== false,
                    obstaclesLogScale: vpNode.parameters.obstacles_log_scale === true,
                    obstaclesInterpolate: vpNode.parameters.obstacles_interpolate !== false,
                    showCharge: vpNode.parameters.show_charge !== false,
                    chargeSolid: vpNode.parameters.charge_solid !== false,
                    chargeWireframe: vpNode.parameters.charge_wireframe !== false,
                    chargeLighting: vpNode.parameters.charge_lighting !== false,
                    chargeOpacity: vpNode.parameters.charge_opacity ?? 0.65,
                    charge: chargeParams,
                    showDetonators: (vpNode.parameters.show_detonators !== false && vpNode.parameters.show_detonator !== false),
                    detonatorSolid: (vpNode.parameters.detonators_solid !== false && vpNode.parameters.detonator_solid !== false),
                    detonatorWireframe: (vpNode.parameters.detonators_wireframe !== false && vpNode.parameters.detonator_wireframe !== false),
                    detonatorLighting: (vpNode.parameters.detonators_lighting !== false && vpNode.parameters.detonator_lighting !== false),
                    detonatorSize: vpNode.parameters.detonators_size ?? vpNode.parameters.detonator_size ?? 1.0,
                    detonatorOpacity: vpNode.parameters.detonators_opacity ?? vpNode.parameters.detonator_opacity ?? 1.0,
                    detonators: detonatorsList,
                    mpmObjects: mpmObjects,
                    femObjects: femObjects,
                    stlTransform: (allStlEntries.length === 0 && geomNode) ? {
                        node_id: geomNode.id,
                        stl_file: geomNode.parameters.stl_file || geomNode.parameters.file_path || '',
                        origin_mode: geomNode.parameters.origin_mode || 'CAD Origin',
                        scale_x: Number(geomNode.parameters.scale_x ?? 1.0),
                        scale_y: Number(geomNode.parameters.scale_y ?? 1.0),
                        scale_z: Number(geomNode.parameters.scale_z ?? 1.0),
                        pos_x: Number(geomNode.parameters.pos_x ?? 0.0),
                        pos_y: Number(geomNode.parameters.pos_y ?? 0.0),
                        pos_z: Number(geomNode.parameters.pos_z ?? 0.0),
                        rot_x: Number(geomNode.parameters.rot_x ?? 0.0),
                        rot_y: Number(geomNode.parameters.rot_y ?? 0.0),
                        rot_z: Number(geomNode.parameters.rot_z ?? 0.0),
                        visible: geomNode.parameters.visible !== false && !geomNode.parameters.hidden && geomNode.parameters.show_stl !== false,
                        hidden: geomNode.parameters.hidden === true || geomNode.parameters.visible === false || geomNode.parameters.show_stl === false
                    } : undefined,
                    stlTransforms: allStlEntries.map(e => e.transform),
                    submeshes: submeshes,
                    ppc: (() => {
                        const objPpc = Number(modelState?.nodes.find((n: any) => isParticleObject3DNode(n.type))?.parameters['ppc'] ?? 0);
                        if (Number.isFinite(objPpc) && objPpc >= 1) return objPpc;
                        const domNode = modelState?.nodes.find((n: any) => isParticleDomain3DNode(n.type) || isDomainMesh3DNode(n.type) || n.type === 'MarineHarbourDomain');
                        return Number(domNode?.parameters['nearfield_ppc'] ?? domNode?.parameters['ppc'] ?? 8);
                    })(),
                    showMPMParticles: vpNode.parameters.showMPMParticles !== false,
                    mpmParticleDiameter: (vpNode.parameters.mpmParticleDiameter !== undefined && vpNode.parameters.mpmParticleDiameter !== null)
                        ? Number(vpNode.parameters.mpmParticleDiameter)
                        : this.getAutoParticleDiameter(),
                    mpmParticleSize: vpNode.parameters.mpmParticleSize ?? 4.0,
                    mpmParticleQuantity: vpNode.parameters.mpmParticleQuantity || 'vonMises',
                    mpmParticleColormap: vpNode.parameters.mpmParticleColormap || 'rainbow',
                    mpmParticleAutoScale: vpNode.parameters.mpmParticleAutoScale !== false,
                    mpmParticleLogScale: vpNode.parameters.mpmParticleLogScale === true,
                    mpmParticleOpacity: vpNode.parameters.mpmParticleOpacity ?? 1.0,
                    showFEMMesh: vpNode.parameters.showFEMMesh !== false,
                    femSolid: vpNode.parameters.femSolid !== false,
                    femWireframe: vpNode.parameters.femWireframe !== false,
                    femResults: vpNode.parameters.femResults !== false,
                    showRebar: vpNode.parameters.showRebar !== false,
                    rebarSolid: vpNode.parameters.rebarSolid !== false,
                    rebarWireframe: vpNode.parameters.rebarWireframe !== false,
                    rebarRadius: vpNode.parameters.rebarRadius ?? 0.008,
                    showBeams: vpNode.parameters.showBeams !== false,
                    beamSolid: vpNode.parameters.beamSolid !== false,
                    beamWireframe: vpNode.parameters.beamWireframe !== false,
                    beamRadius: vpNode.parameters.beamRadius ?? vpNode.parameters.rebarRadius ?? 0.008,
                    beamQuantity: vpNode.parameters.beamQuantity || 'plasticStrain',
                    beamColormap: vpNode.parameters.beamColormap || 'rainbow',
                    beamAutoScale: vpNode.parameters.beamAutoScale !== false,
                    beamLogScale: vpNode.parameters.beamLogScale === true,
                    femQuantity: vpNode.parameters.femQuantity || 'vonMises',
                    femColormap: vpNode.parameters.femColormap || 'rainbow',
                    femAutoScale: vpNode.parameters.femAutoScale !== false,
                    femLogScale: vpNode.parameters.femLogScale === true,
                    femOpacity: vpNode.parameters.femOpacity ?? 1.0,
                    femContourLevels: vpNode.parameters.femContourLevels ?? 0,
                    femSmoothContours: vpNode.parameters.femSmoothContours !== false,
                    sliceContourLevels: vpNode.parameters.sliceContourLevels ?? 0,
                    sliceSmoothContours: vpNode.parameters.sliceSmoothContours !== false,
                    beamContourLevels: vpNode.parameters.beamContourLevels ?? 0,
                    beamSmoothContours: vpNode.parameters.beamSmoothContours !== false,
                    mpmContourLevels: vpNode.parameters.mpmContourLevels ?? 0,
                    mpmSmoothContours: vpNode.parameters.mpmSmoothContours !== false
                };
                if (vpNode.parameters.min_val !== undefined) cfgData.minVal = Number(vpNode.parameters.min_val);
                if (vpNode.parameters.max_val !== undefined) cfgData.maxVal = Number(vpNode.parameters.max_val);
                if (vpNode.parameters.auto_scale !== undefined || vpNode.parameters.autoScale !== undefined) {
                    cfgData.autoScale = Boolean(vpNode.parameters.auto_scale ?? vpNode.parameters.autoScale);
                }
                if (vpNode.parameters.log_scale !== undefined || vpNode.parameters.logScale !== undefined) {
                    cfgData.logScale = Boolean(vpNode.parameters.log_scale ?? vpNode.parameters.logScale);
                }
                if (vpNode.parameters.obstacles_min_val !== undefined) cfgData.obstaclesMinVal = vpNode.parameters.obstacles_min_val;
                if (vpNode.parameters.obstacles_max_val !== undefined) cfgData.obstaclesMaxVal = vpNode.parameters.obstacles_max_val;
                if (vpNode.parameters.mpmParticleMinVal !== undefined) cfgData.mpmParticleMinVal = vpNode.parameters.mpmParticleMinVal;
                if (vpNode.parameters.mpmParticleMaxVal !== undefined) cfgData.mpmParticleMaxVal = vpNode.parameters.mpmParticleMaxVal;
                if (vpNode.parameters.beamMinVal !== undefined) cfgData.beamMinVal = vpNode.parameters.beamMinVal;
                if (vpNode.parameters.beamMaxVal !== undefined) cfgData.beamMaxVal = vpNode.parameters.beamMaxVal;
                if (vpNode.parameters.femMinVal !== undefined) cfgData.femMinVal = vpNode.parameters.femMinVal;
                if (vpNode.parameters.femMaxVal !== undefined) cfgData.femMaxVal = vpNode.parameters.femMaxVal;

                this.worker.postMessage({
                    type: 'setConfig',
                    data: cfgData
                });
            }

            // Re-sync currently selected object highlight so property edits update outline live
            const selNodeId = this.stateManager.selectedNodeId;
            if (selNodeId) {
                const selNode = modelState?.nodes.find((n: any) => n.id === selNodeId);
                if (selNode && !['Telemetry3DViewport', 'DomainMesh', 'CFDSolver3D', 'CFDSolver', 'CFDSolver2D'].includes(selNode.type) && !isDomainMesh3DNode(selNode.type)) {
                    const selGeom = this.extractObjectGeometryData(selNode);
                    if (selGeom) {
                        this.worker.postMessage({
                            type: 'setSelectedObject',
                            data: selGeom
                        });
                    }
                }
            }
        }

        const curModel = this.stateManager.getAllModels().find(m => m.id === this.getCurrentModelId()) || modelState;
        const net = (window as any).networkManager;

        if (geomNode && geomNode.type === 'PrimitiveGeometry3D') {
            const primsStr = JSON.stringify(geomNode.parameters.primitives || []) + '_' + (geomNode.parameters.voxelization_method || 'watertight_floodfill');
            let hash = 5381;
            for (let i = 0; i < primsStr.length; i++) {
                hash = ((hash << 5) + hash) + primsStr.charCodeAt(i);
                hash = hash & hash;
            }
            const primHash = 'prims_' + Math.abs(hash).toString(16);
            if (primHash !== this.currentGeometryHash) {
                if (net && net.isConnected()) {
                    this.currentGeometryHash = primHash;
                    net.send({ command: "LOAD_PRIMITIVE_GEOMETRY", primitives: geomNode.parameters.primitives || [], voxelization_method: geomNode.parameters.voxelization_method || 'watertight_floodfill', modelId: this.getCurrentModelId() });
                }
            }
        }

        {
            const mid = this.getCurrentModelId();
            const st = mid ? String(this.stateManager.getModelStatus(mid) || '') : '';
            if (st !== this.lastSTLStatusSeen) {
                if (st === 'INITIALIZED' && this.lastSTLStatusSeen !== 'INITIALIZED') {
                    this.cachedSTLs.clear();
                    this.stlGeometryHashes.clear();
                }
                this.lastSTLStatusSeen = st;
            }
        }
        if (allStlEntries.length > 0) {
            this.hadSTLGeometry = true;
            const activeIdSet = new Set(allStlEntries.map(e => e.node.id));
            for (const oldId of Array.from(this.stlGeometryHashes.keys())) {
                if (!activeIdSet.has(oldId)) {
                    this.stlGeometryHashes.delete(oldId);
                }
            }
            for (const entry of allStlEntries) {
                const resolvedPath = resolveResourcePath(entry.filePath, curModel?.filename);
                const entryHash = entry.node.id + '_' + resolvedPath + '_' + (entry.node.parameters.geometry_hash || '');
                if (entryHash !== this.stlGeometryHashes.get(entry.node.id)) {
                    const cached = this.cachedSTLs.get(resolvedPath) || this.cachedSTLs.get(entry.filePath);
                    if (cached && cached.vertices) {
                        this.stlGeometryHashes.set(entry.node.id, entryHash);
                        this.worker.postMessage({
                            type: 'setSTLGeometry',
                            data: {
                                id: entry.node.id,
                                meshId: resolvedPath,
                                filePath: entry.filePath,
                                vertices: cached.vertices,
                                subtractive_flags: cached.flags,
                                stlTransform: entry.transform
                            }
                        });
                    } else if (net && net.isConnected()) {
                        this.stlGeometryHashes.set(entry.node.id, entryHash);
                        net.send({ command: "LOAD_STL_GEOMETRY", filePath: resolvedPath, modelId: this.getCurrentModelId() });
                    }
                }
            }
            // Always reconcile worker transforms and active node IDs with the live state
            const liveTransforms = allStlEntries.map(e => e.transform);
            const activeIds = allStlEntries.map(e => e.node.id);
            const tSig = JSON.stringify({ liveTransforms, activeIds });
            if (tSig !== this.lastSTLTransformsSig) {
                this.lastSTLTransformsSig = tSig;
                this.queueWorkerConfig({ stlTransforms: liveTransforms, activeSTLNodeIds: activeIds });
            }
        } else if (!geomNode || geomNode.type !== 'PrimitiveGeometry3D') {
            if (this.hadSTLGeometry || this.currentGeometryHash !== '' || this.stlGeometryHashes.size > 0) {
                this.hadSTLGeometry = false;
                this.currentGeometryHash = '';
                this.stlGeometryHashes.clear();
                this.lastSTLTransformsSig = '';
                this.worker.postMessage({ type: 'setSTLGeometry', data: { vertices: null } });
                this.queueWorkerConfig({ activeSTLNodeIds: [] });
            }
        }
        // Re-render static component rows below slices so popovers and buttons update instantly
        if (this.staticListContainer && !this.activePopover) {
            this.staticListContainer.innerHTML = '';
            this.buildObstacleRow(this.staticListContainer);
            this.buildSTLRow(this.staticListContainer);
            this.buildChargeRow(this.staticListContainer);
            this.buildDetonatorRow(this.staticListContainer);
            this.buildGridRow(this.staticListContainer);
            this.buildGaugeRow(this.staticListContainer);
            this.buildMPMParticlesTableRow(this.staticListContainer);
            this.buildFEMMeshTableRow(this.staticListContainer);
            this.buildBeamTableRow(this.staticListContainer);
            this.buildLightingTableRow(this.staticListContainer);
        }

        // 2. Sync Slices Row list
        const slices = vpNode.parameters.slices || [];
        if (this.sliceListContainer) {
            const currentRows = this.sliceListContainer.children.length;
            // Force rebuild if slice axis or quantity changed (structural changes)
            const currSliceKey = slices.map((s: any) => {
                const q = s.quantities?.[0] || 'pressure';
                return `${s.axis}:${q}`;
            }).join('|');

            if (currSliceKey !== this._lastSliceKey) {
                this.needsSlicesRebuild = true;
            }
            this._lastSliceKey = currSliceKey;
            if ((this.needsSlicesRebuild || currentRows !== slices.length) && !this.activePopover) {
                this.sliceListContainer.innerHTML = '';
                this.needsSlicesRebuild = false;
                const focusedSliceIndex = vpNode.parameters.focusedSliceIndex ?? 0;
                slices.forEach((slice: any, idx: number) => {
                    const qty = slice.quantities?.[0] || 'pressure';
                    const sliceStyle = getQuantityStyle(vpNode.parameters, qty);
                    const autoScaleVal = sliceStyle.autoScale;
                    const logScaleVal = sliceStyle.logScale;

                    const tr = document.createElement('tr');
                    tr.style.borderBottom = '1px solid rgba(255,255,255,0.06)';
                    tr.style.background = idx === focusedSliceIndex ? 'rgba(0, 173, 255, 0.12)' : 'transparent';

                    // Col 1: Vis Checkbox
                    const tdVis = document.createElement('td');
                    tdVis.style.padding = '3px 2px';
                    tdVis.style.textAlign = 'center';
                    const enableCb = document.createElement('input');
                    enableCb.type = 'checkbox';
                    enableCb.className = 'slice-enable-cb';
                    enableCb.checked = slice.enabled !== false;
                    enableCb.onchange = (e) => {
                        e.stopPropagation();
                        this.updateSliceProperty(idx, { enabled: enableCb.checked });
                    };
                    tdVis.appendChild(enableCb);
                    tr.appendChild(tdVis);

                    // Col 2: Layer Title & Plane/Position Pill Button
                    const tdLayer = document.createElement('td');
                    tdLayer.style.padding = '3px 4px';
                    tdLayer.style.cursor = 'pointer';
                    tdLayer.onclick = () => this.stateManager.updateNodeParametersInPlace(vpNode.id, { focusedSliceIndex: idx });
                    
                    const titleRow = document.createElement('div');
                    titleRow.style.display = 'flex';
                    titleRow.style.alignItems = 'center';
                    titleRow.style.justifyContent = 'space-between';
                    titleRow.style.fontSize = '9px';
                    titleRow.style.fontWeight = 'bold';
                    titleRow.style.color = '#ccc';
                    titleRow.innerHTML = `🔪 Slice #${idx + 1}`;
                    tdLayer.appendChild(titleRow);

                    const bounds = getSliceBounds(slice.axis, meshNode);
                    const curOffset = Number(slice.offset ?? (bounds.min + bounds.max) / 2.0);
                    const axisLabel = getSliceAxisLabel(slice.axis);

                    const posPill = document.createElement('button');
                    posPill.className = 'slice-pos-pill';
                    posPill.innerHTML = `📐 <b>${axisLabel}</b> @ ${curOffset.toFixed(2)}m ▾`;
                    this.applyButtonStyle(posPill);
                    posPill.style.fontSize = '8.5px';
                    posPill.style.width = '100%';
                    posPill.style.marginTop = '2px';
                    posPill.style.padding = '2px 4px';
                    posPill.style.textAlign = 'center';
                    posPill.onclick = (e) => {
                        e.stopPropagation();
                        this.showSlicePositionPopover(posPill, idx, slice, meshNode);
                    };
                    tdLayer.appendChild(posPill);
                    tr.appendChild(tdLayer);

                    // Col 3: SOL (Empty for Slices)
                    const tdSolE = document.createElement('td');
                    tdSolE.innerHTML = '<span style="color:#555;">—</span>';
                    tdSolE.style.textAlign = 'center';
                    tr.appendChild(tdSolE);

                    // Col 4: LINES (Cell Edges Toggle Button)
                    const tdLines = document.createElement('td');
                    tdLines.style.padding = '3px 2px';
                    const initCellEdges = vpNode.parameters.cell_edges === true;
                    tdLines.appendChild(this.createToggleBtn(`slice-edges-btn-${idx}`, 'Edg', initCellEdges, (v) => {
                        const vp = this.getViewportNode();
                        if (vp) {
                            this.stateManager.updateNodeParametersInPlace(vp.id, { cell_edges: v });
                            this.worker.postMessage({ type: 'setConfig', data: { showCellEdges: v } });
                        }
                    }));
                    tr.appendChild(tdLines);

                    // Col 5: RES (Interpolate / Smooth Contours Toggle)
                    const tdRes = document.createElement('td');
                    tdRes.style.padding = '3px 2px';
                    const initInterp = sliceStyle.interpolate;
                    tdRes.appendChild(this.createToggleBtn(`slice-interp-btn-${idx}`, 'Int', initInterp, (v) => {
                        this.setQuantityInterpolate(qty, v);
                    }));
                    tr.appendChild(tdRes);

                    // Col 6: QTY (Quantity Popover Pill)
                    const tdQty = document.createElement('td');
                    tdQty.style.padding = '3px 4px';
                    const qtyPill = document.createElement('button');
                    qtyPill.className = 'slice-qty-pill';
                    const qtyLabels: Record<string, string> = {
                        pressure: 'Press', density: 'Density', velocity: 'Speed', energy: 'Energy',
                        species1: 'Reacted', species2: 'Unreacted', species3: 'Air',
                        overpressure: 'Overpress', peak_overpressure: 'Pk Overpress', peak_impulse: 'Pk Impulse', amr_level: 'AMR Level'
                    };
                    qtyPill.textContent = `${qtyLabels[qty] || qty} ▾`;
                    this.applyButtonStyle(qtyPill);
                    qtyPill.style.fontSize = '8.5px';
                    qtyPill.style.width = '100%';
                    qtyPill.style.padding = '2px 0';
                    qtyPill.onclick = (e) => {
                        e.stopPropagation();
                        this.showQuantityPopover(qtyPill, qty, 'cfd', (newQ) => {
                            const newSt = getQuantityStyle(vpNode.parameters, newQ);
                            this.updateSliceProperty(idx, { quantities: [newQ], colormap: newSt.colormap });
                        });
                    };
                    tdQty.appendChild(qtyPill);
                    tr.appendChild(tdQty);

                    // Col 7: COLOR (Colormap Popover Button + Colorbar Toggle)
                    const tdCmap = document.createElement('td');
                    tdCmap.style.padding = '3px 4px';
                    const cmapWrap = document.createElement('div');
                    cmapWrap.style.display = 'flex';
                    cmapWrap.style.gap = '3px';
                    cmapWrap.style.alignItems = 'center';

                    const curCmap = sliceStyle.colormap;
                    const cmapPill = document.createElement('button');
                    cmapPill.className = 'slice-cmap-pill';
                    cmapPill.textContent = `${curCmap.charAt(0).toUpperCase() + curCmap.slice(1)} ▾`;
                    this.applyButtonStyle(cmapPill);
                    cmapPill.style.fontSize = '8.5px';
                    cmapPill.style.flex = '1';
                    cmapPill.style.padding = '2px 0';
                    cmapPill.onclick = (e) => {
                        e.stopPropagation();
                        this.showColormapPopover(cmapPill, curCmap, (newC) => {
                            this.setQuantityColormap(qty, newC);
                        });
                    };
                    cmapWrap.appendChild(cmapPill);

                    const initSliceCbShow = sliceStyle.showColorbar;
                    const sliceCbBtn = this.createToggleBtn(`slice-cb-btn-${idx}`, '🎨', initSliceCbShow, (v) => {
                        this.setQuantityShowColorbar(qty, v);
                    });
                    sliceCbBtn.style.width = '20px';
                    sliceCbBtn.title = `Toggle Color Bar for Slice #${idx + 1} in 3D Viewport`;
                    cmapWrap.appendChild(sliceCbBtn);

                    tdCmap.appendChild(cmapWrap);
                    tr.appendChild(tdCmap);

                    // Col 8: SCL (Auto, Log & Range Popover)
                    const tdScl = document.createElement('td');
                    tdScl.style.padding = '3px 2px';
                    const sclWrap = document.createElement('div');
                    sclWrap.style.display = 'flex';
                    sclWrap.style.gap = '2px';
                    
                    sclWrap.appendChild(this.createToggleBtn(`slice-auto-btn-${idx}`, 'A', autoScaleVal, (v) => {
                        this.setQuantityAutoScale(qty, v);
                    }));
                    sclWrap.appendChild(this.createToggleBtn(`slice-log-btn-${idx}`, 'L', logScaleVal, (v) => {
                        this.setQuantityLogScale(qty, v);
                    }));

                    const cfgBtn = this.createToggleBtn(`slice-cfg-btn-${idx}`, '⚙️', false, () => {
                        const curSt = getQuantityStyle(vpNode.parameters, qty);
                        this.showRangePopover(cfgBtn, qty, curSt.minVal, curSt.maxVal, curSt.autoScale, curSt.logScale, (minV, maxV, autoVal, logVal) => {
                            this.setQuantityRange(qty, minV, maxV, autoVal, logVal);
                        });
                    });
                    sclWrap.appendChild(cfgBtn);

                    tdScl.appendChild(sclWrap);
                    tr.appendChild(tdScl);

                    // Col 9: OPACITY (Opacity Popover)
                    const tdOpac = document.createElement('td');
                    tdOpac.style.padding = '3px 4px';
                    const sliceOpac = slice.opacity ?? 1.0;
                    const opacPill = document.createElement('button');
                    opacPill.className = 'slice-opac-pill';
                    opacPill.textContent = `${Math.round(sliceOpac * 100)}% ▾`;
                    this.applyButtonStyle(opacPill);
                    opacPill.style.fontSize = '8.5px';
                    opacPill.style.width = '100%';
                    opacPill.style.padding = '2px 0';
                    opacPill.onclick = (e) => {
                        e.stopPropagation();
                        this.showOpacityPopover(opacPill, sliceOpac, (newOpac) => {
                            this.updateSliceProperty(idx, { opacity: newOpac });
                        });
                    };
                    tdOpac.appendChild(opacPill);
                    tr.appendChild(tdOpac);

                    // Col 10: Delete Button Cell
                    const tdDel = document.createElement('td');
                    tdDel.style.padding = '3px 2px';
                    tdDel.style.textAlign = 'center';
                    const delBtn = document.createElement('span');
                    delBtn.innerHTML = '✕';
                    delBtn.style.color = '#ff4444';
                    delBtn.style.cursor = 'pointer';
                    delBtn.style.fontSize = '10px';
                    delBtn.onclick = (e) => { e.stopPropagation(); this.deleteSlice(idx); };
                    tdDel.appendChild(delBtn);
                    tr.appendChild(tdDel);

                    this.sliceListContainer!.appendChild(tr);
                });

                this.needsSlicesRebuild = false;
            } else {
                // Just sync values of existing inputs in place
                const focusedSliceIndex = vpNode.parameters.focusedSliceIndex ?? 0;
                slices.forEach((slice: any, idx: number) => {
                    const row = this.sliceListContainer!.children[idx] as HTMLElement;
                    if (!row) return;

                    row.style.background = idx === focusedSliceIndex ? 'rgba(0, 173, 255, 0.12)' : 'transparent';
                    row.style.opacity = slice.enabled !== false ? '1.0' : '0.55';

                    // 1. Vis Checkbox
                    const enableCb = row.querySelector('.slice-enable-cb') as HTMLInputElement;
                    if (enableCb && enableCb.dataset.editing !== 'true' && document.activeElement !== enableCb) {
                        enableCb.checked = slice.enabled !== false;
                    }

                    // 2. Position / axis Pill
                    const bounds = getSliceBounds(slice.axis, meshNode);
                    const curOffset = Number(slice.offset ?? (bounds.min + bounds.max) / 2.0);
                    const axisLabel = getSliceAxisLabel(slice.axis);
                    const posPill = row.querySelector('.slice-pos-pill') as HTMLButtonElement;
                    if (posPill) {
                        posPill.innerHTML = `📐 <b>${axisLabel}</b> @ ${curOffset.toFixed(2)}m ▾`;
                    }

                    // 3. Edg toggle
                    const edgesBtn = document.getElementById(this.getElId(`slice-edges-btn-${idx}`));
                    this.syncToggleBtnState(edgesBtn, vpNode.parameters.cell_edges === true);

                    // 4. Int toggle
                    const qty = slice.quantities?.[0] || 'pressure';
                    const sliceStyle = getQuantityStyle(vpNode.parameters, qty);
                    const interpBtn = document.getElementById(this.getElId(`slice-interp-btn-${idx}`));
                    this.syncToggleBtnState(interpBtn, sliceStyle.interpolate);

                    // 5. Qty Pill
                    const qtyPill = row.querySelector('.slice-qty-pill') as HTMLButtonElement;
                    if (qtyPill) {
                        const qtyLabels: Record<string, string> = {
                            pressure: 'Press', density: 'Density', velocity: 'Speed', energy: 'Energy',
                            species1: 'Reacted', species2: 'Unreacted', species3: 'Air',
                            overpressure: 'Overpress', peak_overpressure: 'Pk Overpress', peak_impulse: 'Pk Impulse', amr_level: 'AMR Level'
                        };
                        qtyPill.textContent = `${qtyLabels[qty] || qty} ▾`;
                    }

                    // 6. Cmap Pill
                    const cmapPill = row.querySelector('.slice-cmap-pill') as HTMLButtonElement;
                    if (cmapPill) {
                        const curCmap = sliceStyle.colormap;
                        cmapPill.textContent = `${curCmap.charAt(0).toUpperCase() + curCmap.slice(1)} ▾`;
                    }

                    // 7. Auto scale / Log scale toggles
                    const autoBtn = document.getElementById(this.getElId(`slice-auto-btn-${idx}`));
                    this.syncToggleBtnState(autoBtn, sliceStyle.autoScale);

                    const logBtn = document.getElementById(this.getElId(`slice-log-btn-${idx}`));
                    this.syncToggleBtnState(logBtn, sliceStyle.logScale);

                    const cbBtn = document.getElementById(this.getElId(`slice-cb-btn-${idx}`));
                    this.syncToggleBtnState(cbBtn, sliceStyle.showColorbar);

                    // 8. Opacity Pill
                    const opacPill = row.querySelector('.slice-opac-pill') as HTMLButtonElement;
                    if (opacPill) {
                        const sliceOpac = slice.opacity ?? 1.0;
                        opacPill.textContent = `${Math.round(sliceOpac * 100)}% ▾`;
                    }
                });
            }
        }

        // 4. Find connected domain mesh dimensions and configure worker
        let dimX = 1.0, dimY = 1.0, dimZ = 1.0, cellSize = 0.01;
        let xmin = 0.0, ymin = 0.0, zmin = 0.0;
        let xmax = 1.0, ymax = 1.0, zmax = 1.0;
        if (meshNode && isDomainMesh3DNode(meshNode.type)) {
            xmin = Number(meshNode.parameters?.xmin ?? meshNode.parameters?.x_min ?? 0.0);
            xmax = Number(meshNode.parameters?.xmax ?? meshNode.parameters?.x_max ?? 1.0);
            ymin = Number(meshNode.parameters?.ymin ?? meshNode.parameters?.y_min ?? 0.0);
            ymax = Number(meshNode.parameters?.ymax ?? meshNode.parameters?.y_max ?? 1.0);
            zmin = Number(meshNode.parameters?.zmin ?? meshNode.parameters?.z_min ?? 0.0);
            zmax = Number(meshNode.parameters?.zmax ?? meshNode.parameters?.z_max ?? 1.0);
            dimX = xmax - xmin;
            dimY = ymax - ymin;
            dimZ = zmax - zmin;
            cellSize = Number(meshNode.parameters?.cell_size ?? 0.01);
        } else {
            const targetModel = this.getCurrentModel();
            if (targetModel) {
                const femObjNodes = targetModel.nodes.filter((n: any) => n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D');
                const mpmObjNodes = targetModel.nodes.filter((n: any) => isParticleObject3DNode(n.type));
                const mpmDomain = targetModel.nodes.find((n: any) => isParticleDomain3DNode(n.type));
                const sphDomain = targetModel.nodes.find((n: any) => n.type === 'SPHDomain3D');
                const marineDomain = targetModel.nodes.find((n: any) => n.type === 'MarineHarbourDomain');
                if (marineDomain) {
                    if (marineDomain.parameters?.cell_size) cellSize = Number(marineDomain.parameters.cell_size);
                    if (marineDomain.parameters?.xmin !== undefined && marineDomain.parameters?.xmax !== undefined) {
                        xmin = Number(marineDomain.parameters.xmin);
                        xmax = Number(marineDomain.parameters.xmax);
                        ymin = Number(marineDomain.parameters.ymin ?? 0.0);
                        ymax = Number(marineDomain.parameters.ymax ?? 1.0);
                        zmin = Number(marineDomain.parameters.zmin ?? 0.0);
                        zmax = Number(marineDomain.parameters.zmax ?? 1.0);
                        dimX = xmax - xmin;
                        dimY = ymax - ymin;
                        dimZ = zmax - zmin;
                    }
                } else if (sphDomain && !mpmDomain?.parameters?.cell_size) {
                    const autoSph = computeSPHAutoFitBounds3D(sphDomain.parameters, mpmObjNodes);
                    cellSize = autoSph.dx;
                    xmin = autoSph.xmin; xmax = autoSph.xmax;
                    ymin = autoSph.ymin; ymax = autoSph.ymax;
                    zmin = autoSph.zmin; zmax = autoSph.zmax;
                    dimX = xmax - xmin;
                    dimY = ymax - ymin;
                    dimZ = zmax - zmin;
                } else if (mpmDomain && mpmDomain.parameters?.cell_size) {
                    cellSize = Number(mpmDomain.parameters.cell_size);
                }
                if (!marineDomain && !sphDomain && mpmDomain && mpmDomain.parameters?.xmin !== undefined && mpmDomain.parameters?.xmax !== undefined) {
                    xmin = Number(mpmDomain.parameters.xmin);
                    xmax = Number(mpmDomain.parameters.xmax);
                    ymin = Number(mpmDomain.parameters.ymin ?? 0.0);
                    ymax = Number(mpmDomain.parameters.ymax ?? 1.0);
                    zmin = Number(mpmDomain.parameters.zmin ?? 0.0);
                    zmax = Number(mpmDomain.parameters.zmax ?? 1.0);
                    dimX = xmax - xmin;
                    dimY = ymax - ymin;
                    dimZ = zmax - zmin;
                } else if (!sphDomain && (femObjNodes.length > 0 || mpmObjNodes.length > 0)) {
                    let minX = Infinity, maxX = -Infinity;
                    let minY = Infinity, maxY = -Infinity;
                    let minZ = Infinity, maxZ = -Infinity;
                    for (const obj of [...femObjNodes, ...mpmObjNodes]) {
                        const px = Number(obj.parameters?.pos_x ?? 0.0);
                        const py = Number(obj.parameters?.pos_y ?? 0.0);
                        const pz = Number(obj.parameters?.pos_z ?? 0.0);
                        const shape = obj.parameters?.shape_type || 'Box';
                        const meshSrc = obj.parameters?.mesh_source || 'Box Generator';

                        let objMinX = px, objMaxX = px;
                        let objMinY = py, objMaxY = py;
                        let objMinZ = pz, objMaxZ = pz;

                        if (shape === 'Cylinder' || meshSrc === 'Cylinder Generator') {
                            const rad = Number(obj.parameters?.radius ?? 0.1);
                            const h = Number(obj.parameters?.height ?? obj.parameters?.length ?? obj.parameters?.size_z ?? 0.2);
                            objMinX = px - rad; objMaxX = px + rad;
                            objMinY = py - rad; objMaxY = py + rad;
                            objMinZ = pz; objMaxZ = pz + h;
                        } else if (shape === 'Sphere' || meshSrc === 'Sphere Generator') {
                            const rad = Number(obj.parameters?.radius ?? 0.1);
                            objMinX = px - rad; objMaxX = px + rad;
                            objMinY = py - rad; objMaxY = py + rad;
                            objMinZ = pz - rad; objMaxZ = pz + rad;
                        } else {
                            const kFile = obj.parameters?.k_file || '';
                            const deck = getLSDynaDeckMeta(kFile);
                            const sf = Number(obj.parameters?.scale_factor ?? 1.0);
                            if (deck) {
                                objMinX = deck.bounds[0] * sf; objMaxX = deck.bounds[1] * sf;
                                objMinY = deck.bounds[2] * sf; objMaxY = deck.bounds[3] * sf;
                                objMinZ = deck.bounds[4] * sf; objMaxZ = deck.bounds[5] * sf;
                            } else {
                                const lx = Number(obj.parameters?.size_x ?? obj.parameters?.length ?? 0.1);
                                const ly = Number(obj.parameters?.size_y ?? obj.parameters?.length ?? 0.1);
                                const lz = Number(obj.parameters?.size_z ?? obj.parameters?.height ?? 0.1);
                                objMinX = px; objMaxX = px + lx;
                                objMinY = py; objMaxY = py + ly;
                                objMinZ = pz; objMaxZ = pz + lz;
                            }
                        }

                        minX = Math.min(minX, objMinX);
                        maxX = Math.max(maxX, objMaxX);
                        minY = Math.min(minY, objMinY);
                        maxY = Math.max(maxY, objMaxY);
                        minZ = Math.min(minZ, objMinZ);
                        maxZ = Math.max(maxZ, objMaxZ);
                    }
                    if (isFinite(minX) && isFinite(maxX) && maxX > minX) {
                        xmin = minX; xmax = maxX;
                        ymin = minY; ymax = maxY;
                        zmin = minZ; zmax = maxZ;
                        dimX = xmax - xmin;
                        dimY = ymax - ymin;
                        dimZ = zmax - zmin;
                    }
                }
            }
        }
        const nx = Math.round(dimX / cellSize);
        const ny = Math.round(dimY / cellSize);
        const nz = Math.round(dimZ / cellSize);

        const { min: syncFocusedMin, max: syncFocusedMax } = getFocusedQuantityAndRange(vpNode);

        const qCmaps = vpNode.parameters.quantity_colormaps || {};
        const stlQty = vpNode.parameters.stl_quantity || 'pressure';
        const resStlCmap = stlStyle.colormap;

        const obsQty = vpNode.parameters.obstacles_quantity || 'pressure';
        const resObsCmap = obsStyle.colormap;

        const resSlices = (vpNode.parameters.slices || []).map((s: any) => {
            const q = s.quantities?.[0] || 'pressure';
            const st = getQuantityStyle(vpNode.parameters, q);
            return { ...s, colormap: st.colormap };
        });

        const targetModel = this.getCurrentModel();
        const hasCFDSolver = targetModel ? targetModel.nodes.some((n: any) => n.type === 'CFDSolver3D' || n.type === 'FSICoupler3D' || n.type === 'FEMFSICoupler3D') : false;

        const configData: any = {
            hasCFDSolver: hasCFDSolver,
            meshType: solverNode?.parameters?.mesh_type || 'regular',
            colormap: vpNode.parameters.colormap || 'rainbow',
            minY: syncFocusedMin,
            maxY: syncFocusedMax,
            autoScale: vpNode.parameters.auto_scale !== false,
            showGrid: this.isGridEnabled(vpNode),
            showGridBox: this.isGridBoxEnabled(vpNode),
            useLogScale: vpNode.parameters.log_scale === true,
            showCellEdges: vpNode.parameters.cell_edges === true,
            interpolate: vpNode.parameters.interpolate !== false,
            showSTL: vpNode.parameters.show_stl !== false,
            stlWireframe: !!vpNode.parameters.stl_wireframe,
            stlSolids: vpNode.parameters.stl_solids !== false,
            stlOpacity: vpNode.parameters.stl_opacity ?? 0.5,
            stlColormap: resStlCmap,
            stlShowResults: vpNode.parameters.stl_show_results !== false,
            stlQuantity: stlQty,
            stlSamplingMode: stlStyle.interpolate ? 'linear' : 'nearest',
            stlAutoScale: stlStyle.autoScale,
            stlLogScale: stlStyle.logScale,
            stlMinVal: stlStyle.minVal,
            stlMaxVal: stlStyle.maxVal,
            slices: resSlices,
            showSlices: vpNode.parameters.show_slices !== false,
            focusedSliceIndex: vpNode.parameters.focusedSliceIndex ?? 0,
            sliceOpacities: (resSlices || []).map((s: any) => s.opacity !== undefined ? s.opacity : 1.0),
            lightingEnabled: vpNode.parameters.lightingEnabled !== false,
            aoEnabled: vpNode.parameters.aoEnabled !== false,
            aoRadius: Number(vpNode.parameters.aoRadius ?? 0.15),
            aoIntensity: Number(vpNode.parameters.aoIntensity ?? 1.2),
            aoBias: Number(vpNode.parameters.aoBias ?? 0.005),
            aoSphereImpostor: vpNode.parameters.aoSphereImpostor !== false,
            ambientLevel: vpNode.parameters.ambientLevel ?? 0.3,
            specularIntensity: vpNode.parameters.specularIntensity ?? 0.4,
            quantityStyles: buildAllQuantityStylesMap(vpNode.parameters),
            quantityColormaps: qCmaps,
            quantityRanges: vpNode.parameters.quantity_ranges || {},
            showObstacles: vpNode.parameters.show_obstacles !== false,
            obstaclesGridlines: vpNode.parameters.obstacles_gridlines !== false,
            obstaclesLighting: vpNode.parameters.obstacles_lighting !== false,
            obstaclesOpacity: vpNode.parameters.obstacles_opacity ?? 1.0,
            obstaclesQuantity: obsQty,
            obstaclesColormap: resObsCmap,
            showFEMMesh: vpNode.parameters.showFEMMesh !== false,
            femSolid: vpNode.parameters.femSolid !== false,
            femWireframe: vpNode.parameters.femWireframe !== false,
            femResults: vpNode.parameters.femResults !== false,
            femQuantity: vpNode.parameters.femQuantity || 'vonMises',
            femColormap: femStyle.colormap,
            femAutoScale: femStyle.autoScale,
            femLogScale: femStyle.logScale,
            femOpacity: vpNode.parameters.femOpacity ?? 1.0,
            femMinVal: vpNode.parameters.femMinVal ?? 0.0,
            femMaxVal: vpNode.parameters.femMaxVal ?? 500.0e6
        };

        configData.xmin = xmin;
        configData.xmax = xmax;
        configData.ymin = ymin;
        configData.ymax = ymax;
        configData.zmin = zmin;
        configData.zmax = zmax;

        const currentModelId = this.getCurrentModelId();
        const cachedConfig = (vpNode ? this.stateManager.getTelemetry(vpNode.id + "-config-3d") : null)
            || (currentModelId ? this.stateManager.getTelemetry(currentModelId + "-config-3d") : null);
        if (cachedConfig) {
            this.hasTelemetryGrid = true;
            configData.dx = cachedConfig.dx ?? cellSize;
            configData.dy = cachedConfig.dy ?? (dimY / (ny || 1));
            configData.dz = cachedConfig.dz ?? (dimZ / (nz || 1));
            configData.nx = cachedConfig.nx ?? nx;
            configData.ny = cachedConfig.ny ?? ny;
            configData.nz = cachedConfig.nz ?? nz;
        } else {
            configData.dx = cellSize;
            configData.dy = dimY / (ny || 1);
            configData.dz = dimZ / (nz || 1);
            configData.nx = nx;
            configData.ny = ny;
            configData.nz = nz;
        }

        if (postToWorker) {
            this.worker.postMessage({
                type: 'setConfig',
                data: configData
            });
        }
    }

    public getCurrentModelId(): string | null {
        const allModels = this.stateManager.getAllModels();
        if (this.viewportNodeId) {
            const matchedModel = allModels.find(m => m.id === this.viewportNodeId);
            if (matchedModel) return matchedModel.id;
            for (const m of allModels) {
                if (m.nodes.some(n => n.id === this.viewportNodeId)) {
                    return m.id;
                }
            }
        }
        const ws = this.stateManager.getActiveWorkspace();
        if (ws && ws.activeModelId && allModels.some(m => m.id === ws.activeModelId)) {
            return ws.activeModelId;
        }
        return this.stateManager.getActiveModelId();
    }

    public isGridBoxEnabled(vpNode: any): boolean {
        if (!vpNode || !vpNode.parameters) return true;
        return vpNode.parameters.show_grid_box !== false;
    }

    public isGridEnabled(vpNode: any): boolean {
        if (!vpNode || !vpNode.parameters) return true;
        return vpNode.parameters.show_grid !== false;
    }

    public getCurrentModel(): any {
        const modelId = this.getCurrentModelId();
        if (!modelId) return null;
        return this.stateManager.getAllModels().find(m => m.id === modelId) || null;
    }

    public isFEMOnlyModel(): boolean {
        const model = this.getCurrentModel();
        if (model) {
            const hasFEM = model.nodes.some((n: any) => n.type === 'FEMDomain3D');
            const hasCFD = model.nodes.some((n: any) => n.type === 'CFDSolver3D' || n.type === 'MarineHarbourDomain');
            const hasMPM = model.nodes.some((n: any) => isParticleDomain3DNode(n.type) || (n.type === 'MarineHarbourDomain' && isMarineHarbourMPMActive(n)));
            return hasFEM && !hasCFD && !hasMPM;
        }
        return false;
    }

    public setPageVisibility(hidden: boolean) {
        if (hidden) {
            this.pendingFrames.clear();
        } else {
            this.isWorkerBusy = false;
            if (this.workerTimer) {
                clearTimeout(this.workerTimer);
                this.workerTimer = null;
            }
        }
        this.worker.postMessage({ type: 'setVisibility', data: { hidden } });
    }

    public pushFrame(buffer: ArrayBuffer, modelId?: string, transferable: boolean = false) {
        if (!buffer || buffer.byteLength === 0) return;
        if ((typeof document !== 'undefined' && document.hidden) || (typeof window !== 'undefined' && (window as any).__blastRenderPaused)) return;
        if (this.container && !this.container.isConnected && this.container.offsetWidth === 0) return;
        if (modelId) {
            const currentId = this.getCurrentModelId();
            if (currentId && currentId !== modelId) {
                return;
            }
        }
        const magic = buffer.byteLength >= 4 ? new DataView(buffer).getUint32(0, true) : 0;
        if (this.isWorkerBusy) {
            this.pendingFrames.set(magic, { buffer, modelId, transferable } as any);
            return;
        }
        this.isWorkerBusy = true;
        if (this.workerTimer) clearTimeout(this.workerTimer);
        this.workerTimer = setTimeout(() => {
            if (this.isWorkerBusy) {
                console.warn("[Telemetry3DViewport] Worker watchdog: frame processing exceeded 30s timeout, resetting busy flag");
                this.isWorkerBusy = false;
                this.drainNextPendingFrame();
            }
        }, 30000);
        if (transferable) {
            this.worker.postMessage({ type: 'frame', data: { buffer } }, [buffer]);
        } else {
            this.worker.postMessage({ type: 'frame', data: { buffer } });
        }
    }

    private drainNextPendingFrame() {
        if (this.pendingFrames.size > 0) {
            const firstKey = this.pendingFrames.keys().next().value;
            if (firstKey !== undefined) {
                const next = this.pendingFrames.get(firstKey) as any;
                this.pendingFrames.delete(firstKey);
                if (next && next.buffer && next.buffer.byteLength > 0) {
                    this.pushFrame(next.buffer, next.modelId, next.transferable);
                }
            }
        }
    }

    public resetSimulationData(modelId?: string) {
        if (modelId) {
            const currentId = this.getCurrentModelId();
            if (currentId && currentId !== modelId) return;
        }
        this.worker.postMessage({ type: 'resetSimulationData' });
    }

    public updateTelemetry(data: any, modelId?: string) {
        if (modelId) {
            const currentId = this.getCurrentModelId();
            if (currentId && currentId !== modelId) return;
        }
        if (data && (data.type === 'TELEMETRY_3D' || data.type === 'TELEMETRY_FEM_3D') &&
            data.xmin !== undefined && data.nx !== undefined) {
            this.hasTelemetryGrid = true;
            const xmin = data.xmin;
            const ymin = data.ymin ?? 0.0;
            const zmin = data.zmin ?? 0.0;
            const dx = data.dx ?? data.cell_size ?? 0.01;
            const dy = data.dy ?? dx;
            const dz = data.dz ?? dx;
            const nx = data.nx;
            const ny = data.ny ?? nx;
            const nz = data.nz ?? nx;
            const gridKey = `${xmin}_${ymin}_${zmin}_${dx}_${dy}_${dz}_${nx}_${ny}_${nz}`;
            if (gridKey !== this.lastTelemetryGridKey) {
                this.lastTelemetryGridKey = gridKey;
                this.worker.postMessage({
                    type: 'setConfig',
                    data: {
                        xmin,
                        ymin,
                        zmin,
                        xmax: xmin + nx * dx,
                        ymax: ymin + ny * dy,
                        zmax: zmin + nz * dz,
                        dx,
                        dy,
                        dz,
                        nx,
                        ny,
                        nz
                    }
                });
            }
        }
    }

    public attachTo(container: HTMLElement) {
        if (this.resizeObserver) {
            this.resizeObserver.disconnect();
        }
        this.container = container;
        this.container.style.position = 'relative';
        this.container.style.overflow = 'hidden';

        if (this.canvas.parentNode !== this.container) {
            this.container.appendChild(this.canvas);
        }
        if (this.overlayCanvas && this.overlayCanvas.parentNode !== this.container) {
            this.container.appendChild(this.overlayCanvas);
        }
        if (this.topControlsBar && this.topControlsBar.parentNode !== this.container) {
            this.container.appendChild(this.topControlsBar);
        }
        if (this.controlsOverlay && this.controlsOverlay.parentNode !== this.container) {
            this.container.appendChild(this.controlsOverlay);
        }
        if (this.bottomViewDock && this.bottomViewDock.parentNode !== this.container) {
            this.container.appendChild(this.bottomViewDock);
        }
        if (this.floatOpenBtn && this.floatOpenBtn.parentNode !== this.container) {
            this.container.appendChild(this.floatOpenBtn);
        }
        if (this.debugOverlay && this.debugOverlay.parentNode !== this.container) {
            this.container.appendChild(this.debugOverlay);
        }
        if (this.colorbarContainer && this.colorbarContainer.parentNode !== this.container) {
            this.container.appendChild(this.colorbarContainer);
        }

        const vpNode = this.getViewportNode();
        this.syncColorbarOverlay(vpNode || { parameters: {} });

        if (this.resizeObserver) {
            this.resizeObserver.observe(this.container);
        }

        this.triggerResize();
        requestAnimationFrame(this.triggerResize);
        setTimeout(this.triggerResize, 100);
        setTimeout(this.triggerResize, 500);
    }

    private buildSTLControls(parent: HTMLElement) {
        // Show STL Mesh checkbox
        const showRow = document.createElement('label');
        showRow.style.display = 'flex';
        showRow.style.alignItems = 'center';
        showRow.style.gap = '6px';
        showRow.style.cursor = 'pointer';
        
        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-stl-show-cb');
        showCb.onchange = () => {
            this.setLayerVisibility('stl', showCb.checked);
        };
        showRow.appendChild(showCb);
        showRow.appendChild(document.createTextNode('Show STL Mesh'));
        parent.appendChild(showRow);

        // Wireframe toggle
        const wfRow = document.createElement('label');
        wfRow.style.display = 'flex';
        wfRow.style.alignItems = 'center';
        wfRow.style.gap = '6px';
        wfRow.style.cursor = 'pointer';
        
        const wfCb = document.createElement('input');
        wfCb.type = 'checkbox';
        wfCb.id = this.getElId('viewport-stl-wf-cb');
        wfCb.onchange = () => {
            const vpNode = this.getViewportNode();
            if (vpNode) {
                this.stateManager.updateNodeParametersInPlace(vpNode.id, { stl_wireframe: wfCb.checked });
                this.worker.postMessage({ type: 'setConfig', data: { stlWireframe: wfCb.checked } });
            }
        };
        wfRow.appendChild(wfCb);
        wfRow.appendChild(document.createTextNode('Show Wireframe'));
        parent.appendChild(wfRow);

        // Solids toggle
        const solidsRow = document.createElement('label');
        solidsRow.style.display = 'flex';
        solidsRow.style.alignItems = 'center';
        solidsRow.style.gap = '6px';
        solidsRow.style.cursor = 'pointer';
        
        const solidsCb = document.createElement('input');
        solidsCb.type = 'checkbox';
        solidsCb.id = this.getElId('viewport-stl-solids-cb');
        solidsCb.onchange = () => {
            const vpNode = this.getViewportNode();
            if (vpNode) {
                this.stateManager.updateNodeParametersInPlace(vpNode.id, { stl_solids: solidsCb.checked });
                this.worker.postMessage({ type: 'setConfig', data: { stlSolids: solidsCb.checked } });
            }
        };
        solidsRow.appendChild(solidsCb);
        solidsRow.appendChild(document.createTextNode('Show Solids'));
        parent.appendChild(solidsRow);

        // Opacity Slider
        const opacWrap = document.createElement('div');
        opacWrap.style.display = 'flex';
        opacWrap.style.flexDirection = 'column';
        opacWrap.style.gap = '2px';
        
        const opacLabel = document.createElement('span');
        opacLabel.style.fontSize = '8px';
        opacLabel.style.color = '#aaa';
        
        const opacSlider = document.createElement('input');
        opacSlider.type = 'range';
        opacSlider.id = this.getElId('viewport-stl-opacity-slider');
        opacSlider.min = '0';
        opacSlider.max = '1';
        opacSlider.step = '0.05';
        opacSlider.style.width = '100%';
        opacSlider.oninput = () => {
            opacLabel.innerHTML = `Opacity: ${Number(opacSlider.value).toFixed(2)}`;
            const vpNode = this.getViewportNode();
            if (vpNode) {
                this.stateManager.updateNodeParametersInPlace(vpNode.id, { stl_opacity: Number(opacSlider.value) });
                this.worker.postMessage({ type: 'setConfig', data: { stlOpacity: Number(opacSlider.value) } });
            }
        };
        opacWrap.appendChild(opacLabel);
        opacWrap.appendChild(opacSlider);
        parent.appendChild(opacWrap);
    }

    private buildObstacleControls(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.show_obstacles !== false) : true;
        const initGrid = vpNode ? (vpNode.parameters.obstacles_gridlines !== false) : true;
        const initLight = vpNode ? (vpNode.parameters.obstacles_lighting !== false) : true;
        const initOpacity = vpNode ? (vpNode.parameters.obstacles_opacity ?? 1.0) : 1.0;
        const initQty = vpNode ? (vpNode.parameters.obstacles_quantity || 'pressure') : 'pressure';

        // Show Obstacles toggle
        const showRow = document.createElement('label');
        showRow.style.display = 'flex';
        showRow.style.alignItems = 'center';
        showRow.style.gap = '6px';
        showRow.style.cursor = 'pointer';

        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-obs-show-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('obstacles', showCb.checked);
        };
        this.bindEditingEvents(showCb);
        showRow.appendChild(showCb);
        showRow.appendChild(document.createTextNode('Show Obstacles'));
        parent.appendChild(showRow);

        // Gridlines toggle
        const gridRow = document.createElement('label');
        gridRow.style.display = 'flex';
        gridRow.style.alignItems = 'center';
        gridRow.style.gap = '6px';
        gridRow.style.cursor = 'pointer';

        const gridCb = document.createElement('input');
        gridCb.type = 'checkbox';
        gridCb.id = this.getElId('viewport-obs-grid-cb');
        gridCb.checked = initGrid;
        gridCb.onchange = () => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { obstacles_gridlines: gridCb.checked });
                this.worker.postMessage({ type: 'setConfig', data: { obstaclesGridlines: gridCb.checked } });
            }
        };
        this.bindEditingEvents(gridCb);
        gridRow.appendChild(gridCb);
        gridRow.appendChild(document.createTextNode('Show Gridlines'));
        parent.appendChild(gridRow);

        // Lighting toggle
        const lightRow = document.createElement('label');
        lightRow.style.display = 'flex';
        lightRow.style.alignItems = 'center';
        lightRow.style.gap = '6px';
        lightRow.style.cursor = 'pointer';

        const lightCb = document.createElement('input');
        lightCb.type = 'checkbox';
        lightCb.id = this.getElId('viewport-obs-light-cb');
        lightCb.checked = initLight;
        lightCb.onchange = () => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { obstacles_lighting: lightCb.checked });
                this.worker.postMessage({ type: 'setConfig', data: { obstaclesLighting: lightCb.checked } });
            }
        };
        this.bindEditingEvents(lightCb);
        lightRow.appendChild(lightCb);
        lightRow.appendChild(document.createTextNode('Enable Lighting'));
        parent.appendChild(lightRow);

        // Quantity selector
        const qtyRow = document.createElement('div');
        qtyRow.style.display = 'flex';
        qtyRow.style.justifyContent = 'space-between';
        qtyRow.style.alignItems = 'center';
        qtyRow.style.gap = '6px';
        qtyRow.style.width = '100%';
        qtyRow.style.boxSizing = 'border-box';
        qtyRow.style.marginTop = '4px';
        qtyRow.innerHTML = '<span style="font-size:11px;color:#aaa;flex-shrink:0;">Quantity</span>';

        const qtySel = document.createElement('select');
        qtySel.id = this.getElId('viewport-obs-qty-sel');
        this.applySelectStyle(qtySel);
        qtySel.style.flex = '1';
        qtySel.style.minWidth = '0';
        const isIdeal = this.isIdealGas();
        const obsSpeciesOpts = !isIdeal ? '<option value="species1">Reacted (Alpha1)</option><option value="species2">Unreacted (Alpha2)</option><option value="species3">Air</option>' : '';
        qtySel.innerHTML = `<option value="pressure">Pressure</option><option value="density">Density</option><option value="velocity">Speed</option><option value="energy">Energy</option>${obsSpeciesOpts}<option value="peak_overpressure">Peak Overpressure</option><option value="peak_impulse">Peak Impulse</option>`;
        qtySel.value = initQty;
        qtySel.onchange = () => {
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { obstacles_quantity: qtySel.value });
                this.worker.postMessage({ type: 'setConfig', data: { obstaclesQuantity: qtySel.value } });
                // Re-send slice config so backend starts extracting the new quantity
                const net = (window as any).networkManager;
                if (net && net.isConnected()) {
                    let targetModelId = vp.id;
                    const models = this.stateManager.getAppState().models;
                    for (const [mid, m] of Object.entries(models)) {
                        if (m.nodes.some(n => n.id === vp.id)) {
                            targetModelId = mid;
                            break;
                        }
                    }
                    const showObstacles = vp.parameters.show_obstacles !== false;
                    const slices = [...(vp.parameters.slices || [])];
                    if (showObstacles) {
                        slices.push({
                            axis: 'obstacles',
                            offset: 0.0,
                            quantities: [qtySel.value],
                            stride: 1
                        });
                    }
                    const persistentRate = targetModelId ? this.stateManager.getModelRefreshRate(targetModelId) : Number(vp.parameters.refresh_rate ?? 0.5);
                    net.send({
                        command: "VIEW3D_CONFIG",
                        modelId: targetModelId,
                        slices: slices,
                        refresh_rate: persistentRate
                    });
                }
                this.syncControls(true);
            }
        };
        this.bindEditingEvents(qtySel);
        qtyRow.appendChild(qtySel);
        parent.appendChild(qtyRow);

        // Opacity Slider
        const opacWrap = document.createElement('div');
        opacWrap.style.display = 'flex';
        opacWrap.style.flexDirection = 'column';
        opacWrap.style.gap = '2px';
        opacWrap.style.marginTop = '4px';

        const opacLabel = document.createElement('span');
        opacLabel.style.fontSize = '8px';
        opacLabel.style.color = '#aaa';
        opacLabel.innerHTML = `Opacity: ${Number(initOpacity).toFixed(2)}`;

        const opacSlider = document.createElement('input');
        opacSlider.type = 'range';
        opacSlider.id = this.getElId('viewport-obs-opacity-slider');
        opacSlider.min = '0';
        opacSlider.max = '1';
        opacSlider.step = '0.05';
        opacSlider.style.width = '100%';
        opacSlider.value = String(initOpacity);
        opacSlider.oninput = () => {
            opacLabel.innerHTML = `Opacity: ${Number(opacSlider.value).toFixed(2)}`;
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { obstacles_opacity: Number(opacSlider.value) });
                this.worker.postMessage({ type: 'setConfig', data: { obstaclesOpacity: Number(opacSlider.value) } });
            }
        };
        this.bindEditingEvents(opacSlider);
        opacWrap.appendChild(opacLabel);
        opacWrap.appendChild(opacSlider);
        parent.appendChild(opacWrap);
    }

    private getAllSTLGeometryNodes(targetModel?: Model | null): Array<{
        node: Node;
        filePath: string;
        transform: any;
    }> {
        const vpNode = this.getViewportNode();
        const allModels = this.stateManager.getAllModels();
        let model: any = targetModel;

        const currentModelId = this.getCurrentModelId();
        if (!model && currentModelId) {
            model = allModels.find(m => m.id === currentModelId) || null;
        }
        if (!model && vpNode) {
            for (const m of Object.values(allModels)) {
                if (m.nodes.some(n => n.id === vpNode.id)) {
                    model = m;
                    break;
                }
            }
        }
        if (!model && this.viewportNodeId) {
            model = allModels.find(m => m.id === this.viewportNodeId) || null;
        }
        if (!model) {
            const ws = this.stateManager.getActiveWorkspace();
            if (ws && ws.activeModelId) {
                model = allModels.find(m => m.id === ws.activeModelId) || null;
            }
        }
        if (!model || !model.nodes) return [];

        const isDedicatedSTLNode = (n: any) => {
            if (!n) return false;
            const t = n.type as string;
            return t === 'STLGeometry' || t === 'STLGeometry3D' || t === 'CADImporter3D' || t === 'CADDomain3D';
        };

        const isGeomNode = (n: any) => {
            if (!n) return false;
            const t = n.type as string;
            return (
                isDedicatedSTLNode(n) ||
                ((isParticleObject3DNode(t) || t === 'MPMObject2D') && (n.parameters?.shape_type === 'STL' || n.parameters?.stl_file || n.parameters?.file_path)) ||
                ((t === 'FEMObject3D' || t === 'LSDynaImporter3D' || t === 'FEMDomain3D') && (n.parameters?.shape_type === 'STL' || n.parameters?.mesh_source === 'STL Tetrahedral Mesher' || n.parameters?.stl_file || n.parameters?.file_path)) ||
                (t === 'Obstacle3D' && (n.parameters?.shape_type === 'STL' || n.parameters?.stl_file))
            );
        };

        const dedicatedSTLNodes = model.nodes.filter((n: any) => isDedicatedSTLNode(n));
        const results: Array<{ node: Node; filePath: string; transform: any }> = [];

        for (const n of model.nodes) {
            if (!isGeomNode(n)) continue;

            // If this is a simulation/obstacle node that is connected to a dedicated STLGeometry node
            // or shares its stl_file with a dedicated STLGeometry node in the model, skip it here
            // so the STL mesh is registered only once under the dedicated STLGeometry node's ID.
            if (!isDedicatedSTLNode(n)) {
                const conns = (model.connections || []).filter((c: any) =>
                    (c.toNode === n.id && (c.toPort === 'stl' || c.toPort === 'geometry' || c.toPort === 'cad')) ||
                    (c.fromNode === n.id && (c.fromPort === 'stl' || c.fromPort === 'geometry' || c.fromPort === 'cad'))
                );
                let hasConnectedDedicatedSTL = false;
                for (const c of conns) {
                    const partnerId = c.toNode === n.id ? c.fromNode : c.toNode;
                    const partner = model.nodes.find((other: any) => other.id === partnerId);
                    if (partner && isDedicatedSTLNode(partner)) {
                        hasConnectedDedicatedSTL = true;
                        break;
                    }
                }
                if (hasConnectedDedicatedSTL) continue;

                const inlinePath = (n.parameters?.stl_file || n.parameters?.file_path || '') as string;
                if (inlinePath && dedicatedSTLNodes.some((sn: any) => (sn.parameters?.stl_file === inlinePath || sn.parameters?.file_path === inlinePath))) {
                    continue;
                }
            }

            let filePath = (n.parameters?.stl_file || n.parameters?.file_path || '') as string;
            if (!filePath && model.connections) {
                const conns = model.connections.filter((c: any) =>
                    (c.toNode === n.id && (c.toPort === 'stl' || c.toPort === 'geometry' || c.toPort === 'cad')) ||
                    (c.fromNode === n.id && (c.fromPort === 'stl' || c.fromPort === 'geometry' || c.fromPort === 'cad'))
                );
                for (const c of conns) {
                    const partnerId = c.toNode === n.id ? c.fromNode : c.toNode;
                    const partner = model.nodes.find((other: any) => other.id === partnerId);
                    if (partner && (partner.parameters?.stl_file || partner.parameters?.file_path)) {
                        filePath = partner.parameters.stl_file || partner.parameters.file_path;
                        break;
                    }
                }
            }

            if (!filePath) continue;

            const isNodeVis = n.parameters.visible !== false && !n.parameters.hidden;
            const isShowStl = n.parameters.show_stl !== false;
            const isVis = isNodeVis && isShowStl;

            const transform = {
                node_id: n.id,
                stl_file: filePath,
                origin_mode: n.parameters.origin_mode || 'CAD Origin',
                scale_x: Number(n.parameters.scale_x ?? n.parameters.scale_factor ?? 1.0),
                scale_y: Number(n.parameters.scale_y ?? n.parameters.scale_factor ?? 1.0),
                scale_z: Number(n.parameters.scale_z ?? n.parameters.scale_factor ?? 1.0),
                pos_x: Number(n.parameters.pos_x ?? n.parameters.x ?? 0.0),
                pos_y: Number(n.parameters.pos_y ?? n.parameters.y ?? 0.0),
                pos_z: Number(n.parameters.pos_z ?? n.parameters.z ?? 0.0),
                rot_x: Number(n.parameters.rot_x ?? 0.0),
                rot_y: Number(n.parameters.rot_y ?? 0.0),
                rot_z: Number(n.parameters.rot_z ?? 0.0),
                visible: isVis,
                hidden: !isVis
            };

            results.push({ node: n, filePath, transform });
        }

        return results;
    }

    private getSTLFilePath(): string | null {
        const geomNode = this.getGeometryNode();
        if (geomNode) {
            return geomNode.parameters?.stl_file || geomNode.parameters?.file_path || null;
        }
        return null;
    }

    private getGeometryNode(forNodeId?: string): Node | null {
        const vpNode = this.getViewportNode();
        const allModels = this.stateManager.getAllModels();
        let targetModel: any = null;

        const currentModelId = this.getCurrentModelId();
        if (currentModelId) {
            targetModel = allModels.find(m => m.id === currentModelId) || null;
        }
        if (!targetModel && vpNode) {
            for (const m of Object.values(allModels)) {
                if (m.nodes.some(n => n.id === vpNode.id)) {
                    targetModel = m;
                    break;
                }
            }
        }
        if (!targetModel && this.viewportNodeId) {
            targetModel = allModels.find(m => m.id === this.viewportNodeId) || null;
        }
        if (!targetModel) {
            const ws = this.stateManager.getActiveWorkspace();
            if (ws && ws.activeModelId) {
                targetModel = allModels.find(m => m.id === ws.activeModelId) || null;
            }
        }
        if (!targetModel) return null;

        const isGeomNode = (n: any) => {
            if (!n) return false;
            const t = n.type as string;
            return (
                t === 'STLGeometry' ||
                t === 'STLGeometry3D' ||
                t === 'CADImporter3D' ||
                t === 'CADDomain3D' ||
                t === 'PrimitiveGeometry3D' ||
                ((isParticleObject3DNode(t) || t === 'MPMObject2D') && (n.parameters?.shape_type === 'STL' || n.parameters?.stl_file || n.parameters?.file_path)) ||
                ((t === 'FEMObject3D' || t === 'LSDynaImporter3D' || t === 'FEMDomain3D') && (n.parameters?.shape_type === 'STL' || n.parameters?.mesh_source === 'STL Tetrahedral Mesher' || n.parameters?.stl_file || n.parameters?.file_path)) ||
                (t === 'Obstacle3D' && (n.parameters?.shape_type === 'STL' || n.parameters?.stl_file))
            );
        };
        const isNodeVisible = (n: any) =>
            n && n.parameters?.visible !== false && !n.parameters?.hidden && n.parameters?.show_stl !== false;

        if (forNodeId) {
            const focusNode = targetModel.nodes.find((n: any) => n.id === forNodeId);
            if (focusNode) {
                if (isGeomNode(focusNode)) {
                    // Check if it has a connected dedicated STL node
                    const conns = targetModel.connections.filter((c: any) =>
                        (c.toNode === focusNode.id && (c.toPort === 'stl' || c.toPort === 'geometry' || c.toPort === 'cad')) ||
                        (c.fromNode === focusNode.id && (c.fromPort === 'stl' || c.fromPort === 'geometry' || c.fromPort === 'cad'))
                    );
                    for (const c of conns) {
                        const partnerId = c.toNode === focusNode.id ? c.fromNode : c.toNode;
                        const partner = targetModel.nodes.find((n: any) => n.id === partnerId);
                        if (partner && isGeomNode(partner)) return partner;
                    }
                    return focusNode;
                }
                // Check connected nodes for geometry
                const conns = targetModel.connections.filter((c: any) => c.toNode === focusNode.id || c.fromNode === focusNode.id);
                for (const c of conns) {
                    const partnerId = c.toNode === focusNode.id ? c.fromNode : c.toNode;
                    const partner = targetModel.nodes.find((n: any) => n.id === partnerId);
                    if (partner && isGeomNode(partner)) {
                        return partner;
                    }
                }
                const focusFile = focusNode.parameters?.stl_file || focusNode.parameters?.file_path;
                if (focusFile) {
                    const matching = targetModel.nodes.find((n: any) => isGeomNode(n) && (n.parameters?.stl_file === focusFile || n.parameters?.file_path === focusFile));
                    if (matching) return matching;
                }
            }
            return null;
        }

        const findUpstreamGeom = (nodeId: string, requireVisible: boolean, visited = new Set<string>()): Node | null => {
            if (visited.has(nodeId)) return null;
            visited.add(nodeId);
            const inConns = targetModel.connections.filter((c: any) => c.toNode === nodeId);
            for (const conn of inConns) {
                const parent = targetModel.nodes.find((n: any) => n.id === conn.fromNode);
                if (parent) {
                    if (isGeomNode(parent) && (!requireVisible || isNodeVisible(parent))) {
                        return parent;
                    }
                    const found = findUpstreamGeom(parent.id, requireVisible, visited);
                    if (found) return found;
                }
            }
            return null;
        };

        if (vpNode) {
            const foundVisible = findUpstreamGeom(vpNode.id, true);
            if (foundVisible) return foundVisible;
        }

        const visibleGeomNode = targetModel.nodes.find((n: any) => isGeomNode(n) && isNodeVisible(n));
        if (visibleGeomNode) return visibleGeomNode;

        if (vpNode) {
            const foundAny = findUpstreamGeom(vpNode.id, false);
            if (foundAny) return foundAny;
        }

        const geomNode = targetModel.nodes.find((n: any) => isGeomNode(n));
        if (geomNode) return geomNode;

        return null;
    }

    private resolveRemap3DChargeParams(
        modelState: any,
        xmin: number, xmax: number,
        ymin: number, ymax: number,
        zmin: number, zmax: number
    ): any {
        if (!modelState || !Array.isArray(modelState.nodes)) return null;
        const remapNode = modelState.nodes.find((n: any) =>
            n.type === 'Remap1DTo3DNode' || n.type === 'Remap2DTo3DNode' || n.type === 'Remap3DTo3DNode'
        );
        if (!remapNode) return null;

        const allModels = this.stateManager.getAllModels();
        const ws = this.stateManager.getActiveWorkspace();
        const findUpstreamModel = (rNode: any): any => {
            if (!rNode) return null;
            const explicitId = String(rNode.parameters?.source_model_id || '');
            if (explicitId) {
                const found = allModels.find(m => m.id === explicitId);
                if (found) return found;
            }
            const conn = ws?.connections?.find((c: any) => c.toNode === rNode.id);
            if (conn) {
                return allModels.find(m => m.nodes.some((n: any) => n.id === conn.fromNode)) || null;
            }
            return null;
        };

        const upModel1 = findUpstreamModel(remapNode);
        const upRemapNode = upModel1?.nodes?.find((n: any) =>
            n.type === 'RemapNode' || n.type === 'Remap1DTo2DNode'
        );
        const upModel2 = upRemapNode ? findUpstreamModel(upRemapNode) : null;

        const srcChargeModel =
            (upModel1?.nodes?.some((n: any) => n.type === 'Charge1D' || n.type === 'Charge2D') ? upModel1 : null) ||
            (upModel2?.nodes?.some((n: any) => n.type === 'Charge1D' || n.type === 'Charge2D') ? upModel2 : null);
        const srcChargeNode = srcChargeModel?.nodes?.find((n: any) => n.type === 'Charge1D' || n.type === 'Charge2D');
        const jwlMat = srcChargeModel?.nodes?.find((n: any) =>
            (n.type === 'Material' || n.type === 'ExplosiveMaterial') &&
            String(n.parameters?.eos_type || n.type).toUpperCase().includes('JWL')
        );
        const rho0 = Number(jwlMat?.parameters?.rho ?? jwlMat?.parameters?.density ?? 1630.0) || 1630.0;
        const chargeMass = Number(srcChargeNode?.parameters?.charge_mass ?? 0);
        let coreRadius = Number(
            srcChargeNode?.parameters?.charge_radius ??
            srcChargeNode?.parameters?.explosive_radius ??
            srcChargeNode?.parameters?.explosive_r ?? 0
        );
        if (chargeMass > 0 && coreRadius <= 0) {
            const vol = chargeMass / rho0;
            coreRadius = Math.pow((3.0 * vol) / (4.0 * Math.PI), 1.0 / 3.0);
        }
        if (coreRadius <= 0) {
            coreRadius = Math.max(0.02, Math.min(xmax - xmin, ymax - ymin, zmax - zmin) * 0.025);
        }

        const cx = Number(remapNode.parameters?.explosive_x ?? ((xmin + xmax) * 0.5));
        const cy = Number(remapNode.parameters?.explosive_y ?? ((ymin + ymax) * 0.5));
        let cz = Number(remapNode.parameters?.explosive_z ?? ((zmin + zmax) * 0.5));
        let remapShape: 'Sphere' | 'Cylinder' = 'Sphere';
        let remapRadiusVal = 0.0;

        if (remapNode.type === 'Remap2DTo3DNode') {
            remapShape = 'Cylinder';
            const up2DCharge = upModel1?.nodes?.find((n: any) => n.type === 'Charge2D');
            const up2DMesh = upModel1?.nodes?.find((n: any) => isDomainMesh2DNode(n.type) || n.type === 'DomainMesh');
            const up2DMaxZ = Number(up2DMesh?.parameters?.max_z ?? 1.0);
            const up2DBurstZ = up2DCharge
                ? Number(up2DCharge.parameters?.charge_z ?? up2DCharge.parameters?.z_offset ?? (up2DMaxZ * 0.5))
                : (upRemapNode ? Number(upRemapNode.parameters?.explosive_z ?? (up2DMaxZ * 0.5)) : 0.0);
            cz = Number(remapNode.parameters?.explosive_z ?? 0.0) + up2DBurstZ;
            const cutR = Number(remapNode.parameters?.remap_radius ?? 0);
            const up2DMaxR = Number(up2DMesh?.parameters?.max_r ?? 0);
            remapRadiusVal = cutR > 0 ? cutR : up2DMaxR;
        } else {
            const rr = Number(remapNode.parameters?.remap_radius ?? 0);
            const up1DMesh = upModel1?.nodes?.find((n: any) => n.type === 'DomainMesh');
            const up1DMaxR = Number(up1DMesh?.parameters?.domain_radius ?? 0);
            remapRadiusVal = rr > 0 ? rr : up1DMaxR;
        }

        return {
            id: remapNode.id,
            type: remapNode.type,
            shape: 'Sphere',
            x: cx,
            y: cy,
            z: cz,
            radius: coreRadius,
            height: coreRadius * 2.0,
            lx: coreRadius * 2.0,
            ly: coreRadius * 2.0,
            lz: coreRadius * 2.0,
            rot_x: 0.0,
            rot_y: 0.0,
            rot_z: 0.0,
            remap_radius: remapRadiusVal,
            remap_shape: remapShape,
            visible: (remapNode.parameters?.visible !== false && !remapNode.parameters?.hidden)
        };
    }

    private getVirtualGauges(): any[] {
        const vpNode = this.getViewportNode();
        if (!vpNode) return [];

        const allModels = this.stateManager.getAllModels();
        let targetModel: any = null;
        const currentModelId = this.getCurrentModelId();
        if (currentModelId) {
            targetModel = allModels.find(m => m.id === currentModelId) || null;
        }
        if (!targetModel && vpNode) {
            for (const m of Object.values(allModels)) {
                if (m.nodes.some(n => n.id === vpNode.id)) {
                    targetModel = m;
                    break;
                }
            }
        }
        if (!targetModel) {
            const ws = this.stateManager.getActiveWorkspace();
            if (ws && ws.activeModelId) {
                targetModel = allModels.find(m => m.id === ws.activeModelId) || null;
            }
        }
        if (!targetModel) return [];

        const vgNodes = targetModel.nodes.filter((n: any) =>
            ['VirtualGauges', 'VirtualGauges3D', 'VirtualGaugeProbe3D', 'VirtualGauge', 'VirtualGaugeArray'].includes(n.type)
        );
        const allGauges: any[] = [];
        for (const vgNode of vgNodes) {
            const isNodeVis = vgNode.parameters?.visible !== false && !vgNode.parameters?.hidden;
            if (vgNode.parameters?.gauges && Array.isArray(vgNode.parameters.gauges)) {
                for (const g of vgNode.parameters.gauges) {
                    const gVis = isNodeVis && g.visible !== false && !g.hidden && g.plot !== false && g.active !== false;
                    allGauges.push({
                        ...g,
                        visible: gVis,
                        hidden: !gVis
                    });
                }
            }
        }

        if (allGauges.length === 0) {
            const dmNode = targetModel.nodes.find((n: any) => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh');
            if (dmNode && Array.isArray(dmNode.parameters?.gauges)) {
                for (const g of dmNode.parameters.gauges) {
                    const gVis = g.visible !== false && !g.hidden && g.plot !== false && g.active !== false;
                    allGauges.push({
                        ...g,
                        visible: gVis,
                        hidden: !gVis
                    });
                }
            }
        }

        return allGauges;
    }

    private buildGaugeControls(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        const initShow = vpNode ? (vpNode.parameters.show_gauges !== false) : true;
        const initSize = vpNode ? (vpNode.parameters.gauge_size ?? 0.03) : 0.03;

        // Show Gauges toggle
        const showRow = document.createElement('label');
        showRow.style.display = 'flex';
        showRow.style.alignItems = 'center';
        showRow.style.gap = '6px';
        showRow.style.cursor = 'pointer';

        const showCb = document.createElement('input');
        showCb.type = 'checkbox';
        showCb.id = this.getElId('viewport-gauges-show-cb');
        showCb.checked = initShow;
        showCb.onchange = () => {
            this.setLayerVisibility('gauges', showCb.checked);
        };
        showRow.appendChild(showCb);
        showRow.appendChild(document.createTextNode('Show Gauge Locations'));
        parent.appendChild(showRow);

        // Gauge Size Slider
        const sizeWrap = document.createElement('div');
        sizeWrap.style.display = 'flex';
        sizeWrap.style.flexDirection = 'column';
        sizeWrap.style.gap = '2px';

        const sizeLabel = document.createElement('span');
        sizeLabel.style.fontSize = '8px';
        sizeLabel.style.color = '#aaa';
        sizeLabel.innerHTML = `Marker Size: ${Number(initSize).toFixed(3)}`;

        const sizeSlider = document.createElement('input');
        sizeSlider.type = 'range';
        sizeSlider.id = this.getElId('viewport-gauge-size-slider');
        sizeSlider.min = '0.005';
        sizeSlider.max = '0.2';
        sizeSlider.step = '0.005';
        sizeSlider.style.width = '100%';
        sizeSlider.value = String(initSize);
        sizeSlider.oninput = () => {
            sizeLabel.innerHTML = `Marker Size: ${Number(sizeSlider.value).toFixed(3)}`;
            const vp = this.getViewportNode();
            if (vp) {
                this.stateManager.updateNodeParametersInPlace(vp.id, { gauge_size: Number(sizeSlider.value) });
                this.worker.postMessage({ type: 'setConfig', data: { gaugeSize: Number(sizeSlider.value) } });
            }
        };
        sizeWrap.appendChild(sizeLabel);
        sizeWrap.appendChild(sizeSlider);
        parent.appendChild(sizeWrap);
    }

    private bindEditingEvents(el: HTMLElement, onAction?: () => void) {
        el.addEventListener('focus', () => { el.dataset.editing = 'true'; });
        el.addEventListener('mousedown', () => { el.dataset.editing = 'true'; });
        el.addEventListener('blur', () => { delete el.dataset.editing; });
        el.addEventListener('change', () => {
            delete el.dataset.editing;
            if (onAction) onAction();
        });
    }

    public setSTLGeometry(vertices: Float32Array | null, modelId?: string, meshId: string = 'default'): void {
        if (modelId) {
            const myModelId = this.getCurrentModelId();
            if (myModelId && myModelId !== modelId) return;
        }
        if (meshId && meshId !== 'default') {
            const prev = this.cachedSTLs.get(meshId);
            this.cachedSTLs.set(meshId, { vertices, flags: prev?.flags ?? null });
        }
        this.cachedSTL = { vertices, meshId };
        if (this.debugOverlay) {
            this.debugOverlay.innerHTML = `Load STL: OK (${(vertices ? vertices.length / 3 : 0).toFixed(0)} verts, mesh: ${meshId})`;
        }
        const curModel = this.stateManager.getAllModels().find(m => m.id === (modelId || this.getCurrentModelId()));
        const stlNodes = this.getAllSTLGeometryNodes(curModel);
        const matchingEntries = stlNodes.filter(e =>
            e.filePath === meshId ||
            resolveResourcePath(e.filePath, curModel?.filename) === meshId ||
            e.node.id === meshId
        );
        if (matchingEntries.length > 0) {
            for (const entry of matchingEntries) {
                this.worker.postMessage({
                    type: 'setSTLGeometry',
                    data: {
                        id: entry.node.id,
                        meshId: meshId,
                        filePath: entry.filePath,
                        vertices,
                        stlTransform: entry.transform
                    }
                });
            }
        } else {
            const geomNode = this.getGeometryNode(meshId !== 'default' ? meshId : undefined);
            const stlTransform = geomNode ? {
                node_id: geomNode.id,
                stl_file: geomNode.parameters.stl_file || geomNode.parameters.file_path || '',
                origin_mode: geomNode.parameters.origin_mode || 'CAD Origin',
                scale_x: Number(geomNode.parameters.scale_x ?? 1.0),
                scale_y: Number(geomNode.parameters.scale_y ?? 1.0),
                scale_z: Number(geomNode.parameters.scale_z ?? 1.0),
                pos_x: Number(geomNode.parameters.pos_x ?? 0.0),
                pos_y: Number(geomNode.parameters.pos_y ?? 0.0),
                pos_z: Number(geomNode.parameters.pos_z ?? 0.0),
                rot_x: Number(geomNode.parameters.rot_x ?? 0.0),
                rot_y: Number(geomNode.parameters.rot_y ?? 0.0),
                rot_z: Number(geomNode.parameters.rot_z ?? 0.0),
                visible: geomNode.parameters.visible !== false && !geomNode.parameters.hidden && geomNode.parameters.show_stl !== false,
                hidden: geomNode.parameters.hidden === true || geomNode.parameters.visible === false || geomNode.parameters.show_stl === false
            } : undefined;
            this.worker.postMessage({
                type: 'setSTLGeometry',
                data: {
                    id: geomNode?.id || meshId,
                    meshId,
                    filePath: geomNode?.parameters?.stl_file || meshId,
                    vertices,
                    stlTransform
                }
            });
        }
    }

    public setObstaclesGeometry(vertices: Float32Array | null, cells: Int32Array | null, modelId?: string, meshId: string = 'default'): void {
        if (modelId) {
            const myModelId = this.getCurrentModelId();
            if (myModelId && myModelId !== modelId) return;
        }
        this.cachedObstacles = { vertices, cells, meshId };
        this.worker.postMessage({
            type: 'setObstaclesGeometry',
            data: { vertices, cells, meshId }
        });
    }


    public destroy() {
        if (this.themeChangeListener) {
            window.removeEventListener('blastdemon-theme-change', this.themeChangeListener);
            this.themeChangeListener = null;
        }
        if (this.windowResizeHandler) {
            window.removeEventListener('resize', this.windowResizeHandler);
            this.windowResizeHandler = null;
        }
        if (this.resizeObserver) {
            this.resizeObserver.disconnect();
            this.resizeObserver = null;
        }
        if (this.stateListener) {
            this.stateManager.offStateChange(this.stateListener);
        }
        if (this.modelStatusListener) {
            this.stateManager.offModelStatusChange(this.modelStatusListener);
            this.modelStatusListener = null;
        }
        const net = (window as any).networkManager;
        if (net) {
            if (this.netCallback) net.offMessage(this.netCallback);
            if (this.openListener) net.offOpen(this.openListener);
        }
        this.worker.terminate();
        this.canvas.remove();
        if (this.overlayCanvas) this.overlayCanvas.remove();
        if (this.topControlsBar) this.topControlsBar.remove();
        if (this.controlsOverlay) this.controlsOverlay.remove();
        if (this.bottomViewDock) this.bottomViewDock.remove();
        if (this.floatOpenBtn) this.floatOpenBtn.remove();
        if (this.colorbarContainer) this.colorbarContainer.remove();
    }

    private syncProjectionButtons() {
        const hudBtn = document.getElementById(this.getElId('viewport-hud-proj-btn'));
        if (hudBtn) {
            hudBtn.innerHTML = this.usePerspective ? '👁️ Persp' : '📐 Ortho';
        }
        const cardBtn = document.getElementById(this.getElId('viewport-card-proj-btn'));
        if (cardBtn) {
            cardBtn.innerHTML = this.usePerspective ? '👁️ Perspective' : '📐 Orthographic';
        }
    }

    private alignCamera(val: string) {
        const v = val.toLowerCase().trim();
        let pitch = 0.0;
        let yaw = 0.0;
        if (v === 'top' || v === '+z') {
            pitch = Math.PI / 2;
            yaw = Math.PI;
        } else if (v === 'bottom' || v === '-z') {
            pitch = -Math.PI / 2;
            yaw = Math.PI;
        } else if (v === 'front' || v === '-y') {
            pitch = 0.0;
            yaw = Math.PI;
        } else if (v === 'back' || v === '+y') {
            pitch = 0.0;
            yaw = 0.0;
        } else if (v === 'left' || v === '-x') {
            pitch = 0.0;
            yaw = -Math.PI / 2;
        } else if (v === 'right' || v === '+x') {
            pitch = 0.0;
            yaw = Math.PI / 2;
        } else if (v === 'iso') {
            pitch = 0.42;
            yaw = 2.356;
        }

        this.worker.postMessage({
            type: 'setView',
            data: { pitch, yaw }
        });
    }

    private createDockSeparator(): HTMLElement {
        const sep = document.createElement('div');
        sep.style.width = '1px';
        sep.style.height = '16px';
        sep.style.background = 'rgba(255, 255, 255, 0.15)';
        sep.style.margin = '0 3px';
        return sep;
    }

    public getDiscoveredFEMParts(): DiscoveredFEMPart[] {
        const targetModel = this.getTargetModel();
        if (!targetModel) return [];
        const vpNode = this.getViewportNode();
        const visOverrides = (vpNode?.parameters?.fem_part_visibility || {}) as Record<string, boolean>;
        const modeOverrides = (vpNode?.parameters?.fem_part_render_mode || {}) as Record<string, 'solid' | 'wireframe' | 'both'>;
        const opacityOverrides = (vpNode?.parameters?.fem_part_opacity || {}) as Record<string, number>;

        const parts: DiscoveredFEMPart[] = [];
        const nodes = targetModel.nodes || [];

        const femDomainNode = nodes.find((nd: any) => nd.type === 'FEMDomain3D' || nd.type === 'FEMDomain2D');
        const isDomainVis = !femDomainNode || (femDomainNode.parameters?.visible !== false && !femDomainNode.parameters?.hidden);

        const resolveSetupPartVis = (nodeId: string, isLine: boolean): boolean | undefined => {
            for (const nd of nodes) {
                const setupParts = nd.parameters?.fem_setup?.parts;
                if (Array.isArray(setupParts)) {
                    const matched = setupParts.find((sp: any) =>
                        sp.node_id === nodeId &&
                        ((sp.section_type === 'Beam3D' || sp.section_type === 'Truss1D') === isLine)
                    ) || setupParts.find((sp: any) => sp.node_id === nodeId);
                    if (matched && (matched.visible !== undefined || matched.suppressed !== undefined)) {
                        return matched.visible !== false && !matched.suppressed;
                    }
                }
            }
            return undefined;
        };

        for (const n of nodes) {
            if (!['FEMObject3D', 'LSDynaImporter3D', 'FEMBeam3D', 'FEMRebar3D', 'StructuralObject3D'].includes(n.type)) continue;

            const isNodeVis = isDomainVis && (n.parameters?.visible !== false && !n.parameters?.hidden && n.parameters?.showFEMMesh !== false);
            const isBeamVis = isDomainVis && (n.parameters?.visible !== false && !n.parameters?.hidden && n.parameters?.showBeams !== false && n.parameters?.showRebar !== false);

            const kFile = String(n.parameters?.k_file || '');
            const deck = getLSDynaDeckMeta(kFile);
            const scaleFactor = Number(n.parameters?.scale_factor ?? 1.0);
            const nodeName = n.parameters?.name || n.id;

            // Check if node has explicit sub-parts in parameters (e.g. fem_parts)
            if (Array.isArray(n.parameters?.fem_parts) && n.parameters.fem_parts.length > 0) {
                for (let pIdx = 0; pIdx < n.parameters.fem_parts.length; pIdx++) {
                    const p = n.parameters.fem_parts[pIdx];
                    const partId = `${n.id}_part_${p.id || pIdx}`;
                    const isLine = p.is_line === true || p.type === 'beam' || p.type === 'rebar';
                    const setupVis = resolveSetupPartVis(n.id, isLine);
                    const partVis = (isLine ? isBeamVis : isNodeVis) && (visOverrides[partId] ?? setupVis ?? (p.visible !== false));
                    const partMode = modeOverrides[partId] ?? (p.render_mode || (isLine ? 'solid' : 'both'));
                    const partOpacity = opacityOverrides[partId] ?? (p.opacity ?? 1.0);
                    const isSelfPart = (n.parameters.fem_parts.length === 1 || p.node_id === n.id || p.id === n.id);
                    const partNx = isSelfPart ? Number(n.parameters?.nx ?? p.nx ?? 10) : Number(p.nx ?? n.parameters?.nx ?? 10);
                    const partNy = isSelfPart ? Number(n.parameters?.ny ?? p.ny ?? 10) : Number(p.ny ?? n.parameters?.ny ?? 10);
                    const partNz = isSelfPart ? Number(n.parameters?.nz ?? p.nz ?? 10) : Number(p.nz ?? n.parameters?.nz ?? 10);
                    const partSizeX = isSelfPart ? Number(n.parameters?.size_x ?? p.size_x ?? 0.2) : Number(p.size_x ?? n.parameters?.size_x ?? 0.2);
                    const partSizeY = isSelfPart ? Number(n.parameters?.size_y ?? p.size_y ?? 0.2) : Number(p.size_y ?? n.parameters?.size_y ?? 0.2);
                    const partSizeZ = isSelfPart ? Number(n.parameters?.size_z ?? p.size_z ?? 0.2) : Number(p.size_z ?? n.parameters?.size_z ?? 0.2);
                    const partPosX = isSelfPart ? Number(n.parameters?.pos_x ?? p.pos_x ?? 0) : Number(p.pos_x ?? n.parameters?.pos_x ?? 0);
                    const partPosY = isSelfPart ? Number(n.parameters?.pos_y ?? p.pos_y ?? 0) : Number(p.pos_y ?? n.parameters?.pos_y ?? 0);
                    const partPosZ = isSelfPart ? Number(n.parameters?.pos_z ?? p.pos_z ?? 0) : Number(p.pos_z ?? n.parameters?.pos_z ?? 0);

                    parts.push({
                        id: partId,
                        nodeId: n.id,
                        name: p.name || `${nodeName} - Part ${pIdx + 1}`,
                        type: isLine ? 'beam' : (p.type || 'solid'),
                        shapeType: String(p.shape_type || n.parameters?.shape_type || (isLine ? 'Beam' : 'Box')),
                        originMode: String(p.origin_mode || n.parameters?.origin_mode || 'Center'),
                        numElements: Number(p.num_elements || (partNx * partNy * partNz)),
                        nx: partNx,
                        ny: partNy,
                        nz: partNz,
                        radius: Number(p.radius ?? n.parameters?.radius ?? 0.1),
                        innerRadius: Number(p.inner_radius ?? n.parameters?.inner_radius ?? 0.0),
                        height: Number(p.height ?? n.parameters?.height ?? 0.2),
                        visible: partVis,
                        renderMode: partMode,
                        opacity: partOpacity,
                        color: p.color,
                        isLine: isLine,
                        x: partPosX,
                        y: partPosY,
                        z: partPosZ,
                        rotX: isSelfPart ? Number(n.parameters?.rot_x ?? p.rot_x ?? 0) : Number(p.rot_x ?? n.parameters?.rot_x ?? 0),
                        rotY: isSelfPart ? Number(n.parameters?.rot_y ?? p.rot_y ?? 0) : Number(p.rot_y ?? n.parameters?.rot_y ?? 0),
                        rotZ: isSelfPart ? Number(n.parameters?.rot_z ?? p.rot_z ?? 0) : Number(p.rot_z ?? n.parameters?.rot_z ?? 0),
                        sizeX: partSizeX,
                        sizeY: partSizeY,
                        sizeZ: partSizeZ
                    });
                }
                continue;
            }

            // If LS-DYNA deck with both solids and beams
            if (deck && deck.numSolidElements > 0 && deck.numBeamElements > 0) {
                const b = deck.bounds;
                const offX = Number(n.parameters?.pos_x ?? 0.0);
                const offY = Number(n.parameters?.pos_y ?? 0.0);
                const offZ = Number(n.parameters?.pos_z ?? 0.0);
                const sizeX = (b[1] - b[0]) * scaleFactor;
                const sizeY = (b[3] - b[2]) * scaleFactor;
                const sizeZ = (b[5] - b[4]) * scaleFactor;
                const posX = (b[0] + b[1]) * 0.5 * scaleFactor + offX;
                const posY = (b[2] + b[3]) * 0.5 * scaleFactor + offY;
                const posZ = (b[4] + b[5]) * 0.5 * scaleFactor + offZ;
                const deckBounds: [number, number, number, number, number, number] = [
                    b[0] * scaleFactor + offX, b[1] * scaleFactor + offX,
                    b[2] * scaleFactor + offY, b[3] * scaleFactor + offY,
                    b[4] * scaleFactor + offZ, b[5] * scaleFactor + offZ
                ];

                // Part 1: Solid elements (e.g. Concrete)
                const solidPartId = `${n.id}_solids`;
                const solidSetupVis = resolveSetupPartVis(n.id, false);
                const solidVis = isNodeVis && (visOverrides[solidPartId] ?? solidSetupVis ?? true);
                const solidMode = modeOverrides[solidPartId] ?? 'both';
                const solidOpacity = opacityOverrides[solidPartId] ?? 1.0;
                parts.push({
                    id: solidPartId,
                    nodeId: n.id,
                    name: `${nodeName} (Solids / Concrete)`,
                    type: 'solid',
                    numElements: deck.numSolidElements,
                    visible: solidVis,
                    renderMode: solidMode,
                    opacity: solidOpacity,
                    color: '#60a5fa',
                    isLine: false,
                    bounds: deckBounds,
                    x: posX, y: posY, z: posZ,
                    rotX: Number(n.parameters?.rot_x ?? 0),
                    rotY: Number(n.parameters?.rot_y ?? 0),
                    rotZ: Number(n.parameters?.rot_z ?? 0),
                    sizeX, sizeY, sizeZ
                });

                // Part 2: Beam elements (e.g. Rebar Cage)
                const beamPartId = `${n.id}_beams`;
                const beamSetupVis = resolveSetupPartVis(n.id, true);
                const beamVis = isBeamVis && (visOverrides[beamPartId] ?? beamSetupVis ?? true);
                const beamMode = modeOverrides[beamPartId] ?? 'solid';
                const beamOpacity = opacityOverrides[beamPartId] ?? 1.0;
                parts.push({
                    id: beamPartId,
                    nodeId: n.id,
                    name: `${nodeName} (Rebar Cage / 1D Beams)`,
                    type: 'beam',
                    numElements: deck.numBeamElements,
                    visible: beamVis,
                    renderMode: beamMode,
                    opacity: beamOpacity,
                    color: '#f59e0b',
                    isLine: true,
                    bounds: deckBounds,
                    x: posX, y: posY, z: posZ,
                    rotX: Number(n.parameters?.rot_x ?? 0),
                    rotY: Number(n.parameters?.rot_y ?? 0),
                    rotZ: Number(n.parameters?.rot_z ?? 0),
                    sizeX, sizeY, sizeZ
                });
                continue;
            }

            // Standard single part
            const isLineNode = (n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D');
            const defaultMode: 'solid' | 'wireframe' | 'both' = isLineNode ? 'solid' : 'both';
            let numElem = 0;
            if (deck) {
                numElem = deck.totalElements;
            } else if (n.parameters?.num_elements) {
                numElem = Number(n.parameters.num_elements);
            } else {
                const nx = Number(n.parameters?.nx ?? 10);
                const ny = Number(n.parameters?.ny ?? 10);
                const nz = Number(n.parameters?.nz ?? 10);
                numElem = nx * ny * nz;
            }

            let sizeX = Number(n.parameters?.size_x ?? n.parameters?.lx ?? 1.0);
            let sizeY = Number(n.parameters?.size_y ?? n.parameters?.ly ?? 1.0);
            let sizeZ = Number(n.parameters?.size_z ?? n.parameters?.lz ?? 1.0);
            let posX = Number(n.parameters?.pos_x ?? 0.0);
            let posY = Number(n.parameters?.pos_y ?? 0.0);
            let posZ = Number(n.parameters?.pos_z ?? 0.0);
            let singleBounds: [number, number, number, number, number, number] | undefined = undefined;
            if (deck) {
                const b = deck.bounds;
                const offX = posX;
                const offY = posY;
                const offZ = posZ;
                sizeX = (b[1] - b[0]) * scaleFactor;
                sizeY = (b[3] - b[2]) * scaleFactor;
                sizeZ = (b[5] - b[4]) * scaleFactor;
                posX = (b[0] + b[1]) * 0.5 * scaleFactor + offX;
                posY = (b[2] + b[3]) * 0.5 * scaleFactor + offY;
                posZ = (b[4] + b[5]) * 0.5 * scaleFactor + offZ;
                singleBounds = [
                    b[0] * scaleFactor + offX, b[1] * scaleFactor + offX,
                    b[2] * scaleFactor + offY, b[3] * scaleFactor + offY,
                    b[4] * scaleFactor + offZ, b[5] * scaleFactor + offZ
                ];
            }

            const partId = n.id;
            const setupVis = resolveSetupPartVis(n.id, isLineNode);
            const partVis = (isLineNode ? isBeamVis : isNodeVis) && (visOverrides[partId] ?? setupVis ?? true);
            const partMode = modeOverrides[partId] ?? defaultMode;
            const partOpacity = opacityOverrides[partId] ?? 1.0;

            parts.push({
                id: partId,
                nodeId: n.id,
                name: nodeName,
                type: isLineNode ? 'beam' : 'solid',
                shapeType: String(n.parameters?.shape_type || (isLineNode ? 'Beam' : 'Box')),
                originMode: String(n.parameters?.origin_mode || 'Center'),
                numElements: numElem,
                nx: Number(n.parameters?.nx ?? 10),
                ny: Number(n.parameters?.ny ?? 10),
                nz: Number(n.parameters?.nz ?? 10),
                radius: Number(n.parameters?.radius ?? 0.1),
                innerRadius: Number(n.parameters?.inner_radius ?? 0.0),
                height: Number(n.parameters?.height ?? 0.2),
                visible: partVis,
                renderMode: partMode,
                opacity: partOpacity,
                color: isLineNode ? '#f59e0b' : '#38bdf8',
                isLine: isLineNode,
                bounds: singleBounds,
                x: posX, y: posY, z: posZ,
                rotX: Number(n.parameters?.rot_x ?? 0),
                rotY: Number(n.parameters?.rot_y ?? 0),
                rotZ: Number(n.parameters?.rot_z ?? 0),
                sizeX, sizeY, sizeZ
            });
        }

        return parts;
    }

    public getDiscoveredMPMObjects(targetModel?: any): any[] {
        const model = targetModel || this.getTargetModel();
        if (!model) return [];
        const allMpmNodes = model.nodes.filter((n: any) => isParticleObject3DNode(n.type) || n.type === 'MPMObject2D') || [];
        const mpmDomain = model.nodes.find((n: any) => isParticleDomain3DNode(n.type) || n.type === 'MPMDomain2D');
        const linkedMesh = model.nodes.find((n: any) => isDomainMesh3DNode(n.type));
        const isDomainVis = !mpmDomain || (mpmDomain.parameters?.visible !== false && !mpmDomain.parameters?.hidden && mpmDomain.parameters?.showMPMParticles !== false);
        let orderedMpmNodes: any[] = [];
        if (mpmDomain && Array.isArray(model.connections)) {
            const connected = model.connections
                .filter((c: any) => c.toNode === mpmDomain.id && (c.toPort === 'objects' || c.toPort === 'mpm_objects' || c.toPort === 'sph_objects' || c.toPort === 'parts' || c.toPort === 'in'))
                .map((c: any) => model.nodes.find((n: any) => n.id === c.fromNode))
                .filter((n: any) => n && (isParticleObject3DNode(n.type) || n.type === 'MPMObject2D'));
            const seen = new Set<string>();
            for (const n of connected) {
                if (!seen.has(n.id)) {
                    seen.add(n.id);
                    orderedMpmNodes.push(n);
                }
            }
            for (const n of allMpmNodes) {
                if (!seen.has(n.id)) {
                    seen.add(n.id);
                    orderedMpmNodes.push(n);
                }
            }
        } else {
            orderedMpmNodes = allMpmNodes;
        }
        const mpmObjects: any[] = orderedMpmNodes.map((n: any, idx: number) => {
            const geom = this.extractObjectGeometryData(n);
            const stlConn = (model.connections || []).find((c: any) =>
                (c.toNode === n.id && (c.toPort === 'stl' || c.toPort === 'geometry' || c.toPort === 'cad')) ||
                (c.fromNode === n.id && (c.fromPort === 'stl' || c.fromPort === 'geometry' || c.fromPort === 'cad'))
            );
            const connectedStlNode = stlConn
                ? model.nodes.find((other: any) => other.id === (stlConn.toNode === n.id ? stlConn.fromNode : stlConn.toNode) &&
                    ['STLGeometry', 'STLGeometry3D', 'CADImporter3D', 'CADDomain3D'].includes(other.type))
                : null;
            const stlP = connectedStlNode?.parameters;
            const isSTL = Boolean(connectedStlNode) || (geom?.shape_type === 'STL' || n.parameters?.shape_type === 'STL');
            const effOriginMode = stlP?.origin_mode || geom?.origin_mode || n.parameters?.origin_mode || 'CAD Origin';
            const isCADOrigin = (effOriginMode === 'CAD Origin');
            const defPos = (isSTL && isCADOrigin) ? 0.0 : (n.type === 'SPHObject3D' ? 0.0 : 0.5);
            const effPosX = stlP ? Number(stlP.pos_x ?? stlP.x ?? defPos) : (geom?.pos_x ?? defPos);
            const effPosY = stlP ? Number(stlP.pos_y ?? stlP.y ?? defPos) : (geom?.pos_y ?? defPos);
            const effPosZ = stlP ? Number(stlP.pos_z ?? stlP.z ?? defPos) : (geom?.pos_z ?? defPos);
            const effScaleX = stlP ? Number(stlP.scale_x ?? stlP.scale_factor ?? 1.0) : (geom?.scale_x ?? 1.0);
            const effScaleY = stlP ? Number(stlP.scale_y ?? stlP.scale_factor ?? 1.0) : (geom?.scale_y ?? 1.0);
            const effScaleZ = stlP ? Number(stlP.scale_z ?? stlP.scale_factor ?? 1.0) : (geom?.scale_z ?? 1.0);
            const effRotX = stlP ? Number(stlP.rot_x ?? 0.0) : (geom?.rot_x ?? 0.0);
            const effRotY = stlP ? Number(stlP.rot_y ?? 0.0) : (geom?.rot_y ?? 0.0);
            const effRotZ = stlP ? Number(stlP.rot_z ?? 0.0) : (geom?.rot_z ?? 0.0);
            const effStlFile = stlP ? (stlP.stl_file || stlP.file_path || '') : (geom?.stl_file || n.parameters?.stl_file || '');
            const isVisible = isDomainVis && (n.parameters?.visible !== false && !n.parameters?.hidden) && (n.parameters?.showMPMParticles !== false);
            const isStlVis = (n.parameters?.visible !== false && !n.parameters?.hidden) && (n.parameters?.show_stl !== false);
            const effPpc = resolveParticlePpc(n.parameters?.ppc, mpmDomain?.parameters?.ppc, n.type === 'MPMObject2D').ppc;
            let effDist = 'Cartesian';
            try {
                effDist = resolveParticleDistribution(n.parameters?.particle_distribution, mpmDomain?.parameters?.particle_distribution).distribution;
            } catch {
                effDist = 'Cartesian';
            }
            let objParticleSpacing = 0;
            if (mpmDomain?.type === 'SPHDomain3D') {
                if (linkedMesh && Number(linkedMesh.parameters?.cell_size) > 0) {
                    objParticleSpacing = Number(linkedMesh.parameters.cell_size) / Math.cbrt(Math.max(1, effPpc));
                } else {
                    const domDp = Number(mpmDomain.parameters?.particle_spacing ?? 0);
                    const previewCellDx = resolveSPHPreviewCellSize(mpmDomain.parameters, effPpc);
                    objParticleSpacing = (Number.isFinite(domDp) && domDp > 0) ? domDp : (previewCellDx / Math.cbrt(Math.max(1, effPpc)));
                }
            }
            return {
                id: n.id,
                node_id: n.id,
                stl_node_id: connectedStlNode?.id || undefined,
                node_type: n.type,
                solver_type: mpmDomain?.type || '',
                name: n.parameters?.name || n.id,
                object_id: idx + 1,
                ppc: effPpc,
                particle_spacing: objParticleSpacing,
                particle_distribution: effDist,
                preview_particles: mpmDomain?.type === 'SPHDomain3D' || n.type === 'SPHObject3D',
                shape: connectedStlNode ? 'STL' : (geom?.shape || (isSTL ? 'STL' : 'Box')),
                shape_type: connectedStlNode ? 'STL' : (geom?.shape_type || (isSTL ? 'STL' : 'Box')),
                pos_x: effPosX,
                pos_y: effPosY,
                pos_z: effPosZ,
                x: effPosX,
                y: effPosY,
                z: effPosZ,
                size_x: geom?.size_x ?? 0.2,
                size_y: geom?.size_y ?? 0.2,
                size_z: geom?.size_z ?? 0.2,
                radius: geom?.radius ?? 0.1,
                inner_radius: geom?.inner_radius ?? 0.0,
                height: geom?.height ?? 0.2,
                scale_x: effScaleX,
                scale_y: effScaleY,
                scale_z: effScaleZ,
                rot_x: effRotX,
                rot_y: effRotY,
                rot_z: effRotZ,
                origin_mode: effOriginMode,
                stl_file: effStlFile,
                show_stl: isStlVis,
                visible: isVisible,
                hidden: !isVisible
            };
        });

        const harbourNode = model.nodes.find((n: any) => n.type === 'MarineHarbourDomain');
        if (harbourNode && isMarineHarbourMPMActive(harbourNode)) {
            // 1. Find connected or designated charge node
            const chgConn = (model.connections || []).find((c: any) =>
                (c.toNode === harbourNode.id && (c.toPort === 'charge' || c.toPort === 'explosive')) ||
                (c.fromNode === harbourNode.id && (c.fromPort === 'charge' || c.fromPort === 'explosive'))
            );
            let chgNode = chgConn ? model.nodes.find((n: any) => n.id === (chgConn.toNode === harbourNode.id ? chgConn.fromNode : chgConn.toNode)) : null;
            if (!chgNode && harbourNode.parameters?.explosive_charge) {
                chgNode = model.nodes.find((n: any) => n.id === harbourNode.parameters.explosive_charge || n.name === harbourNode.parameters.explosive_charge);
            }
            if (!chgNode) {
                chgNode = model.nodes.find((n: any) => n.type === 'Charge3D' || n.type === 'Charge2D');
            }

            // 2. Find connected or designated detonator node
            const detConn = (model.connections || []).find((c: any) =>
                (c.toNode === harbourNode.id && (c.toPort === 'detonator' || c.toPort === 'trigger')) ||
                (c.fromNode === harbourNode.id && (c.fromPort === 'detonator' || c.fromPort === 'trigger'))
            );
            let detNode = detConn ? model.nodes.find((n: any) => n.id === (detConn.toNode === harbourNode.id ? detConn.fromNode : detConn.toNode)) : null;
            if (!detNode && harbourNode.parameters?.connected_detonators) {
                detNode = model.nodes.find((n: any) => n.id === harbourNode.parameters.connected_detonators || n.name === harbourNode.parameters.connected_detonators);
            }
            if (!detNode) {
                detNode = model.nodes.find((n: any) => n.type === 'DetonatorLocation3D' || n.type === 'TriggerLocation3D');
            }

            let chgX = Number(chgNode?.parameters?.charge_x ?? chgNode?.parameters?.pos_x ?? chgNode?.parameters?.x ?? detNode?.parameters?.detonator_x ?? 0.0);
            let chgY = Number(chgNode?.parameters?.charge_y ?? chgNode?.parameters?.pos_y ?? chgNode?.parameters?.y ?? detNode?.parameters?.detonator_y ?? 0.0);
            let chgZ = Number(chgNode?.parameters?.charge_z ?? chgNode?.parameters?.pos_z ?? chgNode?.parameters?.z ?? 0.0);
            if (isNaN(chgZ) || chgZ === 0.0) {
                chgZ = Number(detNode?.parameters?.detonator_z ?? detNode?.parameters?.trigger_z ?? detNode?.parameters?.z ?? 0.0);
            }
            const chgR = Number(chgNode?.parameters?.radius ?? chgNode?.parameters?.charge_radius ?? 0.1);

            const waterMode = harbourNode.parameters?.water_discretization_mode || 'Spherical_MPM_Sleeve';
            const isPureFV = (waterMode === 'Pure_FV' || waterMode === 'Pure FV' || waterMode === 'LPTP_Phase_Tracking_Sleeve' || waterMode === 'Full_Column_LPTP_Cylinder');
            const sleeveR = Number(harbourNode.parameters?.nearfield_sleeve_radius ?? 2.5);
            const waterZ = Number(harbourNode.parameters?.water_surface_z ?? 10.0);
            const seabedZ = Number(harbourNode.parameters?.seabed_surface_z ?? 2.0);

            if (!isPureFV && sleeveR > 0) {
                const hasWaterSleeve = mpmObjects.some(o =>
                    (o.material_name && String(o.material_name).toLowerCase().includes('water')) ||
                    (o.name && String(o.name).toLowerCase().includes('sleeve')) ||
                    (o.material_model === 'TaitWater')
                );
                if (!hasWaterSleeve) {
                    const isCylinder = waterMode === 'Full_Column_MPM_Cylinder';
                    const cylHeight = Math.max(0.1, waterZ - seabedZ);
                    const cylPosZ = seabedZ + 0.5 * cylHeight;
                    const isWaterVisible = (harbourNode.parameters?.show_water_sleeve !== false) &&
                                           (harbourNode.parameters?.visible !== false && !harbourNode.parameters?.hidden);
                    mpmObjects.push({
                        id: `${harbourNode.id}_water_sleeve`,
                        node_id: harbourNode.id,
                        child_id: 'water_sleeve',
                        name: isCylinder ? 'Water Column MPM Cylinder' : 'Nearfield Water Sleeve',
                        shape: isCylinder ? 'Cylinder' : 'Sphere',
                        shape_type: isCylinder ? 'Cylinder' : 'Sphere',
                        pos_x: chgX,
                        pos_y: chgY,
                        pos_z: isCylinder ? cylPosZ : chgZ,
                        x: chgX,
                        y: chgY,
                        z: isCylinder ? cylPosZ : chgZ,
                        radius: sleeveR,
                        inner_radius: isCylinder ? 0.0 : chgR,
                        height: isCylinder ? cylHeight : undefined,
                        size_x: sleeveR * 2,
                        size_y: sleeveR * 2,
                        size_z: isCylinder ? cylHeight : sleeveR * 2,
                        rot_x: 0, rot_y: 0, rot_z: 0,
                        scale_x: 1, scale_y: 1, scale_z: 1,
                        origin_mode: 'Center',
                        visible: isWaterVisible
                    });

                    const hasChargeMpm = mpmObjects.some(o =>
                        (o.material_model && (o.material_model.includes('JWL') || o.material_model.includes('Explosive'))) ||
                        (o.name && o.name.toLowerCase().includes('charge'))
                    );
                    if (!hasChargeMpm && chgR > 0) {
                        mpmObjects.push({
                            id: `${harbourNode.id}_explosive_charge`,
                            node_id: harbourNode.id,
                            child_id: 'explosive_charge',
                            name: 'Nearfield Explosive Charge',
                            shape: 'Sphere',
                            shape_type: 'Sphere',
                            pos_x: chgX,
                            pos_y: chgY,
                            pos_z: chgZ,
                            x: chgX,
                            y: chgY,
                            z: chgZ,
                            radius: chgR,
                            inner_radius: 0.0,
                            size_x: chgR * 2,
                            size_y: chgR * 2,
                            size_z: chgR * 2,
                            rot_x: 0, rot_y: 0, rot_z: 0,
                            scale_x: 1, scale_y: 1, scale_z: 1,
                            origin_mode: 'Center',
                            visible: harbourNode.parameters?.visible !== false && !harbourNode.parameters?.hidden
                        });
                    }
                }
            }

            const vpNode = this.getViewportNode();
            const slices = vpNode?.parameters?.slices || [];
            const anySliceEnabled = slices.some((s: any) => s.enabled !== false);
            const bedType = harbourNode.parameters?.seabed_mesh_type || 'Hybrid_MPM_Crater_FEM_FarField';
            const isPureBed = (bedType === 'Pure_Hex8_FEM' || bedType === 'Pure Hex8 FEM' || bedType === 'Pure_FV' || bedType === 'Pure FV');
            if (!isPureBed && !anySliceEnabled) {
                const hasSoilMpm = mpmObjects.some(o =>
                    (o.material_name && String(o.material_name).toLowerCase().includes('soil')) ||
                    (o.name && String(o.name).toLowerCase().includes('seabed')) ||
                    (o.material_model === 'DruckerPrager' || o.material_model === 'MohrCoulomb' || o.material_model === 'Drucker-Prager' || o.material_model === 'Mohr-Coulomb' || o.material_model === 'Geological Cap (MAT_025)' || o.material_model === 'Geological Cap' || o.material_model === 'Hoek-Brown Rock')
                );
                if (!hasSoilMpm) {
                    const isFullDomain = (bedType === 'Full_Domain_MPM' || bedType === 'Pure_MPM');
                    const meshNode = model.nodes.find((n: any) => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh');
                    const xmin = Number(meshNode?.parameters?.xmin ?? meshNode?.parameters?.x_min ?? -20.0);
                    const xmax = Number(meshNode?.parameters?.xmax ?? meshNode?.parameters?.x_max ?? 20.0);
                    const ymin = Number(meshNode?.parameters?.ymin ?? meshNode?.parameters?.y_min ?? -20.0);
                    const ymax = Number(meshNode?.parameters?.ymax ?? meshNode?.parameters?.y_max ?? 20.0);
                    const zmin = Number(meshNode?.parameters?.zmin ?? meshNode?.parameters?.z_min ?? 0.0);

                    let boxX = chgX;
                    let boxY = chgY;
                    let sizeX = Number(harbourNode.parameters?.crater_bed_width ?? Math.max(5.0, 2.0 * sleeveR));
                    let sizeY = sizeX;
                    let sizeZ = Number(harbourNode.parameters?.crater_bed_depth ?? Math.max(3.0, sleeveR));
                    let boxZ = seabedZ - 0.5 * sizeZ;

                    if (isFullDomain) {
                        sizeX = Math.max(0.1, xmax - xmin);
                        sizeY = Math.max(0.1, ymax - ymin);
                        sizeZ = Math.max(0.1, seabedZ - zmin);
                        boxX = 0.5 * (xmin + xmax);
                        boxY = 0.5 * (ymin + ymax);
                        boxZ = zmin + 0.5 * sizeZ;
                    }

                    const isSoilVisible = (harbourNode.parameters?.show_soil_mpm !== false) &&
                                          (harbourNode.parameters?.visible !== false && !harbourNode.parameters?.hidden);
                    mpmObjects.push({
                        id: `${harbourNode.id}_seabed_soil`,
                        node_id: harbourNode.id,
                        child_id: 'seabed_soil',
                        name: isFullDomain ? 'Full Domain Seabed' : 'Seabed Crater Bed',
                        shape: 'Box',
                        shape_type: 'Box',
                        pos_x: boxX,
                        pos_y: boxY,
                        pos_z: boxZ,
                        x: boxX,
                        y: boxY,
                        z: boxZ,
                        size_x: sizeX,
                        size_y: sizeY,
                        size_z: sizeZ,
                        radius: 0.1,
                        inner_radius: 0.0,
                        height: sizeZ,
                        rot_x: 0, rot_y: 0, rot_z: 0,
                        scale_x: 1, scale_y: 1, scale_z: 1,
                        origin_mode: 'Center',
                        visible: isSoilVisible
                    });
                }
            }
        }

        return mpmObjects;
    }

    public dispatchMPMObjectsToWorker(): void {
        const mpmObjects = this.getDiscoveredMPMObjects();
        this.worker.postMessage({
            type: 'setConfig',
            data: { mpmObjects }
        });
        this.worker.postMessage({ type: 'requestRender' });
    }

    private syncPartVisibilityToModel(visMap: Record<string, boolean>) {
        const targetModel = this.getTargetModel();
        if (!targetModel) return;
        for (const [pId, vis] of Object.entries(visMap)) {
            if (pId.endsWith('_solids')) {
                const nodeId = pId.slice(0, -'_solids'.length);
                const cNode = targetModel.nodes.find((n: any) => n.id === nodeId);
                if (cNode) {
                    this.stateManager.updateNodeParametersInPlace(cNode.id, { showFEMMesh: vis });
                }
                for (const nd of targetModel.nodes) {
                    if (Array.isArray(nd.parameters?.fem_setup?.parts)) {
                        const copy = JSON.parse(JSON.stringify(nd.parameters.fem_setup));
                        let changed = false;
                        for (const sp of copy.parts) {
                            if (sp.node_id === nodeId && sp.section_type !== 'Beam3D' && sp.section_type !== 'Truss1D') {
                                sp.visible = vis;
                                changed = true;
                            }
                        }
                        if (changed) this.stateManager.updateNodeParametersInPlace(nd.id, { fem_setup: copy });
                    }
                }
            } else if (pId.endsWith('_beams')) {
                const nodeId = pId.slice(0, -'_beams'.length);
                const cNode = targetModel.nodes.find((n: any) => n.id === nodeId);
                if (cNode) {
                    this.stateManager.updateNodeParametersInPlace(cNode.id, { showBeams: vis, showRebar: vis });
                }
                for (const nd of targetModel.nodes) {
                    if (Array.isArray(nd.parameters?.fem_setup?.parts)) {
                        const copy = JSON.parse(JSON.stringify(nd.parameters.fem_setup));
                        let changed = false;
                        for (const sp of copy.parts) {
                            if (sp.node_id === nodeId && (sp.section_type === 'Beam3D' || sp.section_type === 'Truss1D')) {
                                sp.visible = vis;
                                changed = true;
                            }
                        }
                        if (changed) this.stateManager.updateNodeParametersInPlace(nd.id, { fem_setup: copy });
                    }
                }
            } else {
                const cNode = targetModel.nodes.find((n: any) => n.id === pId);
                if (cNode) {
                    const isBeamNode = cNode.type === 'FEMBeam3D' || cNode.type === 'FEMRebar3D';
                    const upd: Record<string, any> = { visible: vis, hidden: !vis };
                    if (isBeamNode) {
                        upd.showBeams = vis;
                        upd.showRebar = vis;
                    } else {
                        upd.showFEMMesh = vis;
                    }
                    this.stateManager.updateNodeParametersInPlace(cNode.id, upd);
                }
                for (const nd of targetModel.nodes) {
                    if (Array.isArray(nd.parameters?.fem_setup?.parts)) {
                        const copy = JSON.parse(JSON.stringify(nd.parameters.fem_setup));
                        let changed = false;
                        for (const sp of copy.parts) {
                            if (sp.node_id === pId) {
                                sp.visible = vis;
                                changed = true;
                            }
                        }
                        if (changed) this.stateManager.updateNodeParametersInPlace(nd.id, { fem_setup: copy });
                    }
                }
            }
        }
    }

    public setPartVisibility(partId: string, visible: boolean) {
        const vpNode = this.getViewportNode();
        if (!vpNode) return;
        const current = { ...(vpNode.parameters.fem_part_visibility || {}) };
        current[partId] = visible;
        const vpUpdates: Record<string, any> = { fem_part_visibility: current };
        if (visible) {
            if (partId.endsWith('_beams')) {
                vpUpdates.showBeams = true;
                vpUpdates.showRebar = true;
            } else {
                vpUpdates.showFEMMesh = true;
            }
        }
        this.stateManager.updateNodeParametersInPlace(vpNode.id, vpUpdates);
        this.syncPartVisibilityToModel({ [partId]: visible });
        this.dispatchFEMObjectsToWorker();
        this.syncControls(false);
    }

    public setPartRenderMode(partId: string, mode: 'solid' | 'wireframe' | 'both') {
        const vpNode = this.getViewportNode();
        if (!vpNode) return;
        const current = { ...(vpNode.parameters.fem_part_render_mode || {}) };
        current[partId] = mode;
        this.stateManager.updateNodeParametersInPlace(vpNode.id, { fem_part_render_mode: current });
        this.dispatchFEMObjectsToWorker();
        this.syncControls(false);
    }

    public setPartOpacity(partId: string, opacity: number) {
        const vpNode = this.getViewportNode();
        if (!vpNode) return;
        const current = { ...(vpNode.parameters.fem_part_opacity || {}) };
        current[partId] = opacity;
        this.stateManager.updateNodeParametersInPlace(vpNode.id, { fem_part_opacity: current });
        this.dispatchFEMObjectsToWorker();
        this.syncControls(false);
    }

    public soloPart(partId: string) {
        const parts = this.getDiscoveredFEMParts();
        const vpNode = this.getViewportNode();
        if (!vpNode || parts.length === 0) return;

        const currentlySoloed = parts.every(p => (p.id === partId ? p.visible : !p.visible));
        const nextVis: Record<string, boolean> = {};

        if (currentlySoloed) {
            for (const p of parts) nextVis[p.id] = true;
        } else {
            for (const p of parts) nextVis[p.id] = (p.id === partId);
        }
        this.stateManager.updateNodeParametersInPlace(vpNode.id, { fem_part_visibility: nextVis, showFEMMesh: true, showBeams: true, showRebar: true });
        this.syncPartVisibilityToModel(nextVis);
        this.dispatchFEMObjectsToWorker();
        this.syncControls(false);
    }

    public dispatchFEMObjectsToWorker() {
        const parts = this.getDiscoveredFEMParts();
        const femObjectsData = parts.map(p => ({
            id: p.id,
            node_id: p.nodeId,
            name: p.name,
            type: p.isLine ? 'FEMBeam3D' : 'FEMObject3D',
            part_type: p.isLine ? 'beam' : 'solid',
            is_line: p.isLine,
            visible: p.visible,
            render_mode: p.renderMode,
            opacity: p.opacity,
            color: p.color,
            shape: p.shapeType || 'Box',
            shape_type: p.shapeType || 'Box',
            mesh_source: (p.shapeType === 'Cylinder' ? 'Cylinder Generator' : (p.shapeType === 'LS-DYNA File' ? 'LS-DYNA Keyword File' : 'Box Generator')),
            origin_mode: p.originMode || 'Center',
            x: p.x,
            y: p.y,
            z: p.z,
            pos_x: p.x,
            pos_y: p.y,
            pos_z: p.z,
            size_x: p.sizeX,
            size_y: p.sizeY,
            size_z: p.sizeZ,
            radius: p.radius ?? 0.1,
            inner_radius: p.innerRadius ?? 0.0,
            height: p.height ?? 0.2,
            nx: p.nx ?? 10,
            ny: p.ny ?? 10,
            nz: p.nz ?? 10,
            rot_x: p.rotX ?? 0.0,
            rot_y: p.rotY ?? 0.0,
            rot_z: p.rotZ ?? 0.0,
            bounds: p.bounds
        }));

        this.worker.postMessage({
            type: 'setConfig',
            data: {
                femObjects: femObjectsData
            }
        });

        const currentModelId = this.getCurrentModelId();
        const modelStatus = currentModelId ? this.stateManager.getModelStatus(currentModelId) : null;
        if (modelStatus !== 'UNINITIALIZED' && modelStatus !== 'INCOMPLETE') {
            const latest = (window as any).playbackBuffer?.getLatestFrame();
            if (latest && latest.femBuffer) {
                this.pushFrame(latest.femBuffer, latest.modelId);
            }
        }
    }

    public buildTopControlsBar() {
        if (this.topControlsBar) return;
        const bar = document.createElement('div');
        bar.id = this.getElId('viewport-top-controls-bar');
        bar.style.position = 'absolute';
        bar.style.top = '8px';
        bar.style.left = '8px';
        bar.style.right = '8px';
        bar.style.display = 'flex';
        bar.style.alignItems = 'center';
        bar.style.justifyContent = 'space-between';
        bar.style.gap = '6px';
        bar.style.padding = '4px 8px';
        bar.style.background = 'rgba(16, 18, 24, 0.88)';
        bar.style.backdropFilter = 'blur(14px)';
        bar.style.border = '1px solid rgba(255, 255, 255, 0.12)';
        bar.style.borderRadius = '6px';
        bar.style.boxShadow = '0 4px 16px rgba(0, 0, 0, 0.5)';
        bar.style.zIndex = '14';
        bar.style.fontFamily = 'system-ui, -apple-system, sans-serif';
        bar.style.fontSize = '10.5px';
        bar.style.color = '#e0e0e0';
        bar.style.userSelect = 'none';

        // Left group: Model Title & Focus Pill
        const leftGroup = document.createElement('div');
        leftGroup.style.display = 'flex';
        leftGroup.style.alignItems = 'center';
        leftGroup.style.gap = '8px';
        leftGroup.style.minWidth = '0';

        const modelBadge = document.createElement('span');
        modelBadge.id = this.getElId('viewport-top-model-badge');
        modelBadge.style.fontWeight = '700';
        modelBadge.style.color = '#38bdf8';
        modelBadge.style.letterSpacing = '0.3px';
        modelBadge.style.whiteSpace = 'nowrap';
        modelBadge.style.overflow = 'hidden';
        modelBadge.style.textOverflow = 'ellipsis';
        const targetModel = this.getTargetModel();
        modelBadge.innerHTML = `🧊 ${targetModel?.name || '3D Viewport'}`;
        leftGroup.appendChild(modelBadge);

        const focusPill = document.createElement('span');
        focusPill.className = 'viewport-focus-pill';
        focusPill.textContent = '● FOCUSED';
        focusPill.title = 'Active 3D Viewport (receives camera keyboard shortcuts)';
        leftGroup.appendChild(focusPill);

        bar.appendChild(leftGroup);

        // Right group: Clean 1-to-1 Drawer Tab Toggles
        const rightGroup = document.createElement('div');
        rightGroup.style.display = 'flex';
        rightGroup.style.alignItems = 'center';
        rightGroup.style.gap = '4px';
        rightGroup.style.flexShrink = '0';

        const topTabs: { id: 'parts' | 'matrix' | 'colorbars' | 'view', elSuffix: string, label: string, title: string }[] = [
            { id: 'parts', elSuffix: 'parts', label: '🧩 Parts', title: 'Toggle Structural Parts & Mesh visibility' },
            { id: 'matrix', elSuffix: 'matrix', label: '⚡ Layers', title: 'Toggle Display & Layer Matrix' },
            { id: 'colorbars', elSuffix: 'cb', label: '🎨 Colorbars', title: 'Toggle Colorbar Manager (colormaps, ranges, linear/log)' },
            { id: 'view', elSuffix: 'view', label: '🎥 Scene', title: 'Toggle Camera, Projection & Scene Settings' }
        ];

        topTabs.forEach(t => {
            const btn = document.createElement('button');
            btn.id = this.getElId(`viewport-top-${t.elSuffix}-btn`);
            btn.className = 'viewport-top-tab-btn';
            btn.textContent = t.label;
            btn.title = t.title;
            btn.onclick = () => this.toggleDrawerTab(t.id);
            rightGroup.appendChild(btn);
        });

        bar.appendChild(rightGroup);
        this.topControlsBar = bar;
        this.container.appendChild(bar);
        this.updateTopBarActiveStates();
    }

    private updateTopBarActiveStates() {
        const mapping: { tab: 'parts' | 'matrix' | 'colorbars' | 'view', elSuffix: string }[] = [
            { tab: 'parts', elSuffix: 'parts' },
            { tab: 'matrix', elSuffix: 'matrix' },
            { tab: 'colorbars', elSuffix: 'cb' },
            { tab: 'view', elSuffix: 'view' }
        ];
        mapping.forEach(m => {
            const btn = document.getElementById(this.getElId(`viewport-top-${m.elSuffix}-btn`));
            if (btn) {
                btn.classList.toggle('is-active', this.isOpen && this.activeDrawerTab === m.tab);
            }
        });
        this.applyColorbarContainerPosition(this.getViewportNode()?.parameters);
    }

    public toggleDrawerTab(tab: 'parts' | 'matrix' | 'colorbars' | 'view') {
        if (this.isOpen && this.activeDrawerTab === tab) {
            this.isOpen = false;
            if (this.controlsOverlay) {
                this.controlsOverlay.style.display = 'none';
            }
            this.updateTopBarActiveStates();
            return;
        }
        this.openDrawerTab(tab);
    }

    public openDrawerTab(tab: 'parts' | 'matrix' | 'colorbars' | 'view') {
        this.activeDrawerTab = tab;
        this.isOpen = true;
        if (!this.controlsOverlay) {
            this.buildControlsOverlay();
        }
        if (this.controlsOverlay) {
            this.controlsOverlay.style.display = 'flex';
            this.renderDrawerContent();
        }
        this.updateTopBarActiveStates();
    }

    public toggleDrawer() {
        this.isOpen = !this.isOpen;
        if (!this.controlsOverlay) {
            this.buildControlsOverlay();
        }
        if (this.controlsOverlay) {
            this.controlsOverlay.style.display = this.isOpen ? 'flex' : 'none';
            if (this.isOpen) {
                this.renderDrawerContent();
            }
        }
        this.updateTopBarActiveStates();
    }

    public buildControlsOverlay() {
        if (this.controlsOverlay) return;
        const overlay = document.createElement('div');
        overlay.id = this.getElId('viewport-controls-overlay');
        overlay.style.position = 'absolute';
        overlay.style.top = '44px';
        overlay.style.right = '8px';
        overlay.style.bottom = '48px';
        overlay.style.width = '480px';
        overlay.style.maxWidth = 'calc(100% - 16px)';
        overlay.style.display = this.isOpen ? 'flex' : 'none';
        overlay.style.flexDirection = 'column';
        overlay.style.background = 'rgba(14, 16, 22, 0.95)';
        overlay.style.backdropFilter = 'blur(18px)';
        overlay.style.border = '1px solid rgba(255, 255, 255, 0.14)';
        overlay.style.borderRadius = '8px';
        overlay.style.boxShadow = '0 12px 40px rgba(0, 0, 0, 0.75)';
        overlay.style.zIndex = '20';
        overlay.style.color = '#e2e8f0';
        overlay.style.fontFamily = 'system-ui, -apple-system, sans-serif';
        overlay.style.fontSize = '11px';
        overlay.style.overflow = 'hidden';

        // 1. Overlay Header with Tabs & Close button
        const header = document.createElement('div');
        header.style.display = 'flex';
        header.style.alignItems = 'center';
        header.style.justifyContent = 'space-between';
        header.style.padding = '6px 10px';
        header.style.borderBottom = '1px solid rgba(255, 255, 255, 0.1)';
        header.style.background = 'rgba(0, 0, 0, 0.3)';

        const tabsRow = document.createElement('div');
        tabsRow.style.display = 'flex';
        tabsRow.style.alignItems = 'center';
        tabsRow.style.gap = '4px';

        const tabDefs: { id: 'parts' | 'matrix' | 'colorbars' | 'view', label: string, icon: string }[] = [
            { id: 'parts', label: 'FEM Parts', icon: '🧩' },
            { id: 'matrix', label: 'Layers Matrix', icon: '⚡' },
            { id: 'colorbars', label: 'Colorbars', icon: '🎨' },
            { id: 'view', label: 'View & Scene', icon: '🎥' }
        ];

        tabDefs.forEach(t => {
            const tabBtn = document.createElement('button');
            tabBtn.id = this.getElId(`viewport-drawer-tab-${t.id}`);
            tabBtn.innerHTML = `${t.icon} ${t.label}`;
            this.applyButtonStyle(tabBtn);
            tabBtn.style.padding = '3px 8px';
            tabBtn.style.fontSize = '10px';
            tabBtn.onclick = () => {
                this.activeDrawerTab = t.id;
                this.renderDrawerContent();
                this.updateTopBarActiveStates();
            };
            tabsRow.appendChild(tabBtn);
        });
        header.appendChild(tabsRow);

        const closeBtn = document.createElement('button');
        closeBtn.innerHTML = '✕';
        this.applyButtonStyle(closeBtn);
        closeBtn.style.padding = '2px 8px';
        closeBtn.style.fontSize = '12px';
        closeBtn.title = 'Close drawer';
        closeBtn.onclick = () => {
            this.isOpen = false;
            overlay.style.display = 'none';
            this.updateTopBarActiveStates();
        };
        header.appendChild(closeBtn);
        overlay.appendChild(header);

        // 2. Drawer Body (Scrollable container)
        const body = document.createElement('div');
        body.id = this.getElId('viewport-drawer-body');
        body.style.flex = '1';
        body.style.overflowY = 'auto';
        body.style.overflowX = 'hidden';
        body.style.padding = '8px 10px';
        body.style.display = 'flex';
        body.style.flexDirection = 'column';
        body.style.gap = '8px';
        overlay.appendChild(body);

        this.controlsOverlay = overlay;
        this.container.appendChild(overlay);
        this.renderDrawerContent();
    }

    public renderDrawerContent() {
        if (!this.controlsOverlay) return;
        const body = document.getElementById(this.getElId('viewport-drawer-body'));
        if (!body) return;
        body.innerHTML = '';

        // Update active tab button styles
        const tabDefs = ['parts', 'matrix', 'colorbars', 'view'];
        tabDefs.forEach(tabId => {
            const btn = document.getElementById(this.getElId(`viewport-drawer-tab-${tabId}`));
            if (btn) {
                const isActive = (this.activeDrawerTab === tabId);
                btn.style.background = isActive ? 'rgba(56, 189, 248, 0.25)' : 'rgba(255, 255, 255, 0.05)';
                btn.style.border = isActive ? '1px solid #38bdf8' : '1px solid rgba(255, 255, 255, 0.12)';
                btn.style.color = isActive ? '#ffffff' : '#94a3b8';
                btn.style.fontWeight = isActive ? 'bold' : 'normal';
            }
        });

        if (this.activeDrawerTab === 'parts') {
            this.renderFEMPartsTab(body);
        } else if (this.activeDrawerTab === 'matrix') {
            this.buildUnifiedControlsTable(body);
        } else if (this.activeDrawerTab === 'colorbars') {
            this.renderColorbarsManagerTab(body);
        } else if (this.activeDrawerTab === 'view') {
            this.renderViewSceneTab(body);
        }
    }

    private renderFEMPartsTab(parent: HTMLElement) {
        const parts = this.getDiscoveredFEMParts();

        // 1. Tab Header with Stats & Batch Actions
        const headerCard = document.createElement('div');
        headerCard.style.background = 'rgba(255, 255, 255, 0.03)';
        headerCard.style.border = '1px solid rgba(255, 255, 255, 0.08)';
        headerCard.style.borderRadius = '6px';
        headerCard.style.padding = '6px 8px';
        headerCard.style.display = 'flex';
        headerCard.style.flexDirection = 'column';
        headerCard.style.gap = '6px';

        const topRow = document.createElement('div');
        topRow.style.display = 'flex';
        topRow.style.justifyContent = 'space-between';
        topRow.style.alignItems = 'center';

        const countBadge = document.createElement('span');
        countBadge.style.fontWeight = 'bold';
        countBadge.style.color = '#38bdf8';
        countBadge.innerHTML = `🧩 Structural Parts (${parts.length})`;
        topRow.appendChild(countBadge);

        const actionsRow = document.createElement('div');
        actionsRow.style.display = 'flex';
        actionsRow.style.gap = '4px';

        const showAllBtn = document.createElement('button');
        showAllBtn.innerHTML = '👁️ Show All';
        this.applyButtonStyle(showAllBtn);
        showAllBtn.style.padding = '2px 5px';
        showAllBtn.style.fontSize = '9px';
        showAllBtn.onclick = () => {
            const vp = this.getViewportNode();
            if (!vp) return;
            const nextVis: Record<string, boolean> = {};
            for (const p of parts) nextVis[p.id] = true;
            this.stateManager.updateNodeParametersInPlace(vp.id, { fem_part_visibility: nextVis });
            this.dispatchFEMObjectsToWorker();
            this.renderDrawerContent();
        };
        actionsRow.appendChild(showAllBtn);

        const hideAllBtn = document.createElement('button');
        hideAllBtn.innerHTML = '🙈 Hide All';
        this.applyButtonStyle(hideAllBtn);
        hideAllBtn.style.padding = '2px 5px';
        hideAllBtn.style.fontSize = '9px';
        hideAllBtn.onclick = () => {
            const vp = this.getViewportNode();
            if (!vp) return;
            const nextVis: Record<string, boolean> = {};
            for (const p of parts) nextVis[p.id] = false;
            this.stateManager.updateNodeParametersInPlace(vp.id, { fem_part_visibility: nextVis });
            this.dispatchFEMObjectsToWorker();
            this.renderDrawerContent();
        };
        actionsRow.appendChild(hideAllBtn);

        const allSolidBtn = document.createElement('button');
        allSolidBtn.innerHTML = '🧱 Solid';
        this.applyButtonStyle(allSolidBtn);
        allSolidBtn.style.padding = '2px 5px';
        allSolidBtn.style.fontSize = '9px';
        allSolidBtn.onclick = () => {
            const vp = this.getViewportNode();
            if (!vp) return;
            const nextMode: Record<string, any> = {};
            for (const p of parts) nextMode[p.id] = 'solid';
            this.stateManager.updateNodeParametersInPlace(vp.id, { fem_part_render_mode: nextMode });
            this.dispatchFEMObjectsToWorker();
            this.renderDrawerContent();
        };
        actionsRow.appendChild(allSolidBtn);

        const allWireBtn = document.createElement('button');
        allWireBtn.innerHTML = '📐 Wire';
        this.applyButtonStyle(allWireBtn);
        allWireBtn.style.padding = '2px 5px';
        allWireBtn.style.fontSize = '9px';
        allWireBtn.onclick = () => {
            const vp = this.getViewportNode();
            if (!vp) return;
            const nextMode: Record<string, any> = {};
            for (const p of parts) nextMode[p.id] = 'wireframe';
            this.stateManager.updateNodeParametersInPlace(vp.id, { fem_part_render_mode: nextMode });
            this.dispatchFEMObjectsToWorker();
            this.renderDrawerContent();
        };
        actionsRow.appendChild(allWireBtn);

        topRow.appendChild(actionsRow);
        headerCard.appendChild(topRow);
        parent.appendChild(headerCard);

        if (parts.length === 0) {
            const emptyMsg = document.createElement('div');
            emptyMsg.style.padding = '20px 10px';
            emptyMsg.style.textAlign = 'center';
            emptyMsg.style.color = '#94a3b8';
            emptyMsg.style.fontSize = '10px';
            emptyMsg.innerHTML = 'No structural FEM parts detected in current model.<br><br>Add an <b>FEMObject3D</b>, <b>FEMBeam3D</b>, or <b>LSDynaImporter3D</b> node to load structural components.';
            parent.appendChild(emptyMsg);
            return;
        }

        // 2. Part Cards List
        const list = document.createElement('div');
        list.style.display = 'flex';
        list.style.flexDirection = 'column';
        list.style.gap = '6px';

        for (const p of parts) {
            const card = document.createElement('div');
            card.style.background = 'rgba(255, 255, 255, 0.025)';
            card.style.border = p.visible ? '1px solid rgba(56, 189, 248, 0.25)' : '1px solid rgba(255, 255, 255, 0.08)';
            card.style.borderRadius = '6px';
            card.style.padding = '6px 8px';
            card.style.display = 'flex';
            card.style.flexDirection = 'column';
            card.style.gap = '6px';

            // Top Row: Eye, Name, Badges, Solo
            const row1 = document.createElement('div');
            row1.style.display = 'flex';
            row1.style.alignItems = 'center';
            row1.style.justifyContent = 'space-between';
            row1.style.gap = '6px';

            const leftBox = document.createElement('div');
            leftBox.style.display = 'flex';
            leftBox.style.alignItems = 'center';
            leftBox.style.gap = '6px';
            leftBox.style.minWidth = '0';

            const eyeBtn = document.createElement('button');
            eyeBtn.innerHTML = p.visible ? '👁️' : '🙈';
            eyeBtn.title = p.visible ? 'Hide Part' : 'Show Part';
            this.applyButtonStyle(eyeBtn);
            eyeBtn.style.padding = '2px 4px';
            eyeBtn.style.fontSize = '10px';
            eyeBtn.style.background = p.visible ? 'rgba(56, 189, 248, 0.2)' : 'rgba(255,255,255,0.05)';
            eyeBtn.onclick = () => {
                this.setPartVisibility(p.id, !p.visible);
                this.renderDrawerContent();
            };
            leftBox.appendChild(eyeBtn);

            const nameSpan = document.createElement('span');
            nameSpan.style.fontWeight = '600';
            nameSpan.style.fontSize = '10.5px';
            nameSpan.style.color = p.visible ? (p.color || '#e2e8f0') : '#64748b';
            nameSpan.style.whiteSpace = 'nowrap';
            nameSpan.style.overflow = 'hidden';
            nameSpan.style.textOverflow = 'ellipsis';
            nameSpan.textContent = p.name;
            leftBox.appendChild(nameSpan);

            const elemBadge = document.createElement('span');
            elemBadge.style.fontSize = '8.5px';
            elemBadge.style.padding = '1px 4px';
            elemBadge.style.borderRadius = '3px';
            elemBadge.style.background = 'rgba(255, 255, 255, 0.06)';
            elemBadge.style.color = '#94a3b8';
            elemBadge.textContent = `${p.numElements.toLocaleString()} ${p.isLine ? 'beams' : 'elements'}`;
            leftBox.appendChild(elemBadge);

            row1.appendChild(leftBox);

            const soloBtn = document.createElement('button');
            soloBtn.innerHTML = 'SOLO';
            this.applyButtonStyle(soloBtn);
            soloBtn.style.padding = '1px 5px';
            soloBtn.style.fontSize = '8.5px';
            soloBtn.style.fontWeight = 'bold';
            soloBtn.title = 'Isolate this part (hide all other parts)';
            soloBtn.onclick = () => {
                this.soloPart(p.id);
                this.renderDrawerContent();
            };
            row1.appendChild(soloBtn);
            card.appendChild(row1);

            // Bottom Row: Render Mode (Solid/Wire/Both) & Opacity
            const row2 = document.createElement('div');
            row2.style.display = 'flex';
            row2.style.alignItems = 'center';
            row2.style.justifyContent = 'space-between';
            row2.style.gap = '8px';

            const modeGroup = document.createElement('div');
            modeGroup.style.display = 'flex';
            modeGroup.style.alignItems = 'center';
            modeGroup.style.gap = '2px';

            const modeLabel = document.createElement('span');
            modeLabel.style.fontSize = '9px';
            modeLabel.style.color = '#888';
            modeLabel.style.marginRight = '2px';
            modeLabel.textContent = 'Mode:';
            modeGroup.appendChild(modeLabel);

            const modes: { id: 'solid' | 'wireframe' | 'both', label: string }[] = [
                { id: 'solid', label: 'Solid' },
                { id: 'wireframe', label: 'Wire' },
                { id: 'both', label: 'Both' }
            ];
            modes.forEach(m => {
                const btn = document.createElement('button');
                btn.textContent = m.label;
                this.applyButtonStyle(btn);
                btn.style.padding = '1px 5px';
                btn.style.fontSize = '8.5px';
                const isSelected = (p.renderMode === m.id);
                btn.style.background = isSelected ? 'rgba(56, 189, 248, 0.3)' : 'rgba(255,255,255,0.05)';
                btn.style.borderColor = isSelected ? '#38bdf8' : 'rgba(255,255,255,0.12)';
                btn.style.color = isSelected ? '#ffffff' : '#94a3b8';
                btn.onclick = () => {
                    this.setPartRenderMode(p.id, m.id);
                    this.renderDrawerContent();
                };
                modeGroup.appendChild(btn);
            });
            row2.appendChild(modeGroup);

            // Opacity slider
            const opacityGroup = document.createElement('div');
            opacityGroup.style.display = 'flex';
            opacityGroup.style.alignItems = 'center';
            opacityGroup.style.gap = '4px';

            const opLabel = document.createElement('span');
            opLabel.style.fontSize = '9px';
            opLabel.style.color = '#888';
            opLabel.textContent = `Opacity: ${(p.opacity * 100).toFixed(0)}%`;
            opacityGroup.appendChild(opLabel);

            const opSlider = document.createElement('input');
            opSlider.type = 'range';
            opSlider.min = '0.05';
            opSlider.max = '1.0';
            opSlider.step = '0.05';
            opSlider.value = String(p.opacity);
            opSlider.style.width = '65px';
            opSlider.oninput = () => {
                const val = Number(opSlider.value);
                opLabel.textContent = `Opacity: ${(val * 100).toFixed(0)}%`;
                this.setPartOpacity(p.id, val);
            };
            opacityGroup.appendChild(opSlider);
            row2.appendChild(opacityGroup);

            card.appendChild(row2);
            list.appendChild(card);
        }

        parent.appendChild(list);
    }

    private renderColorbarsManagerTab(parent: HTMLElement) {
        const vpNode = this.getViewportNode();
        if (!vpNode) return;
        const params = vpNode.parameters || {};

        // 1. Master Controls Header
        const headerCard = document.createElement('div');
        headerCard.style.background = 'rgba(255, 255, 255, 0.03)';
        headerCard.style.border = '1px solid rgba(255, 255, 255, 0.08)';
        headerCard.style.borderRadius = '6px';
        headerCard.style.padding = '6px 8px';
        headerCard.style.display = 'flex';
        headerCard.style.justifyContent = 'space-between';
        headerCard.style.alignItems = 'center';

        const title = document.createElement('span');
        title.style.fontWeight = 'bold';
        title.style.color = '#c084fc';
        title.innerHTML = '🎨 Colorbar Overlay Manager';
        headerCard.appendChild(title);

        const actionsRow = document.createElement('div');
        actionsRow.style.display = 'flex';
        actionsRow.style.gap = '4px';

        const showAllBtn = document.createElement('button');
        showAllBtn.innerHTML = '👁️ Show All';
        this.applyButtonStyle(showAllBtn);
        showAllBtn.style.padding = '2px 6px';
        showAllBtn.style.fontSize = '9px';
        showAllBtn.onclick = () => {
            this.setAllColorbarsVisible(true);
            this.renderDrawerContent();
        };
        actionsRow.appendChild(showAllBtn);

        const hideAllBtn = document.createElement('button');
        hideAllBtn.innerHTML = '🙈 Hide All';
        this.applyButtonStyle(hideAllBtn);
        hideAllBtn.style.padding = '2px 6px';
        hideAllBtn.style.fontSize = '9px';
        hideAllBtn.onclick = () => {
            this.setAllColorbarsVisible(false);
            this.renderDrawerContent();
        };
        actionsRow.appendChild(hideAllBtn);

        const posSel = document.createElement('select');
        this.applySelectStyle(posSel);
        posSel.style.fontSize = '8.5px';
        posSel.style.padding = '1px 4px';
        posSel.title = 'Colour bar dock position in 3D viewport';
        const rawCurPos = String(params.color_bar_position || 'left-top');
        const curPos = rawCurPos === 'left-center' ? 'left-top' : rawCurPos;
        [
            { id: 'left-top', label: 'Pos: Top Left' },
            { id: 'left-middle', label: 'Pos: Left Middle' },
            { id: 'left-bottom', label: 'Pos: Bottom Left' },
            { id: 'right-bottom', label: 'Pos: Bottom Right' }
        ].forEach(p => {
            const opt = document.createElement('option');
            opt.value = p.id;
            opt.textContent = p.label;
            if (p.id === curPos) opt.selected = true;
            posSel.appendChild(opt);
        });
        posSel.onchange = () => {
            this.stateManager.updateNodeParametersInPlace(vpNode.id, { color_bar_position: posSel.value });
            const updatedVp = this.getViewportNode() || vpNode;
            this.applyColorbarContainerPosition(updatedVp.parameters, true);
            this.syncColorbarOverlay(updatedVp);
        };
        actionsRow.appendChild(posSel);

        headerCard.appendChild(actionsRow);
        parent.appendChild(headerCard);

        // 2. Individual Colorbar Rows (strictly filtered to layers present in active model, independent per-layer visibility)
        const list = document.createElement('div');
        list.style.display = 'flex';
        list.style.flexDirection = 'column';
        list.style.gap = '6px';

        const renderItem = (
            layerKey: string,
            name: string,
            rawQty: string,
            domain: 'cfd' | 'mpm' | 'fem' | 'beam',
            onSelectQty: (q: string) => void
        ) => {
            const qty = canonicalizeQuantity(rawQty);
            const style = getQuantityStyle(params, qty);
            const isShown = this.isLayerColorbarVisible(params, layerKey, qty);
            const cmap = style.colormap;
            const autoScale = style.autoScale;
            const logScale = style.logScale;
            const liveRange = this.getLiveQuantityRange(qty);
            const minVal = liveRange[0];
            const maxVal = liveRange[1];
            const isSmooth = style.smoothContours !== false && style.contourLevels <= 0;
            const bandCount = style.contourLevels > 0 ? style.contourLevels : 10;
            const isInterpolated = style.interpolate !== false;

            const card = document.createElement('div');
            card.style.background = 'rgba(255, 255, 255, 0.025)';
            card.style.border = isShown ? '1px solid rgba(168, 85, 247, 0.35)' : '1px solid rgba(255, 255, 255, 0.08)';
            card.style.borderRadius = '6px';
            card.style.padding = '6px 8px';
            card.style.display = 'flex';
            card.style.flexDirection = 'column';
            card.style.gap = '5px';

            // Row 1: Checkbox (per-layer, no cross-linking), Name, Badges (Auto, Log, Cont/Banded, Smooth/Cell)
            const r1 = document.createElement('div');
            r1.style.display = 'flex';
            r1.style.alignItems = 'center';
            r1.style.justifyContent = 'space-between';

            const left = document.createElement('div');
            left.style.display = 'flex';
            left.style.alignItems = 'center';
            left.style.gap = '6px';

            const cb = document.createElement('input');
            cb.type = 'checkbox';
            cb.checked = isShown;
            cb.style.cursor = 'pointer';
            cb.onchange = () => {
                this.setLayerColorbarVisible(layerKey, cb.checked);
                this.renderDrawerContent();
            };
            left.appendChild(cb);

            const nameEl = document.createElement('span');
            nameEl.style.fontWeight = 'bold';
            nameEl.style.fontSize = '10px';
            nameEl.style.color = isShown ? '#ffffff' : '#888';
            nameEl.textContent = name;
            left.appendChild(nameEl);

            r1.appendChild(left);

            const badges = document.createElement('div');
            badges.style.display = 'flex';
            badges.style.gap = '3px';

            const autoBtn = document.createElement('button');
            autoBtn.innerHTML = autoScale ? 'AUTO' : 'MAN';
            this.applyButtonStyle(autoBtn);
            autoBtn.style.padding = '1px 5px';
            autoBtn.style.fontSize = '8px';
            autoBtn.style.background = autoScale ? 'rgba(0,173,255,0.2)' : 'rgba(245,158,11,0.2)';
            autoBtn.style.borderColor = autoScale ? '#00adff' : '#f59e0b';
            autoBtn.style.color = autoScale ? '#38bdf8' : '#fbbf24';
            autoBtn.onclick = () => {
                this.setQuantityAutoScale(qty, !autoScale);
                this.renderDrawerContent();
            };
            badges.appendChild(autoBtn);

            const logBtn = document.createElement('button');
            logBtn.innerHTML = logScale ? 'LOG' : 'LIN';
            this.applyButtonStyle(logBtn);
            logBtn.style.padding = '1px 5px';
            logBtn.style.fontSize = '8px';
            logBtn.style.background = logScale ? 'rgba(168,85,247,0.2)' : 'rgba(255,255,255,0.05)';
            logBtn.style.borderColor = logScale ? '#a855f7' : 'rgba(255,255,255,0.12)';
            logBtn.style.color = logScale ? '#c084fc' : '#94a3b8';
            logBtn.onclick = () => {
                this.setQuantityLogScale(qty, !logScale);
                this.renderDrawerContent();
            };
            badges.appendChild(logBtn);

            const bandBtn = document.createElement('button');
            bandBtn.innerHTML = isSmooth ? 'CONT' : `${bandCount}L`;
            bandBtn.title = isSmooth ? 'Continuous gradient — click for discrete iso-bands' : `Discrete (${bandCount} bands) — click for continuous gradient`;
            this.applyButtonStyle(bandBtn);
            bandBtn.style.padding = '1px 5px';
            bandBtn.style.fontSize = '8px';
            bandBtn.style.background = !isSmooth ? 'rgba(16,185,129,0.2)' : 'rgba(255,255,255,0.05)';
            bandBtn.style.borderColor = !isSmooth ? '#10b981' : 'rgba(255,255,255,0.12)';
            bandBtn.style.color = !isSmooth ? '#34d399' : '#94a3b8';
            bandBtn.onclick = () => {
                if (isSmooth) {
                    this.updateQuantityContourStyle(qty, { smoothContours: false, contourLevels: 12 });
                } else {
                    this.updateQuantityContourStyle(qty, { smoothContours: true, contourLevels: 0 });
                }
                this.renderDrawerContent();
            };
            badges.appendChild(bandBtn);

            const interpBtn = document.createElement('button');
            interpBtn.innerHTML = isInterpolated ? 'SMOOTH' : 'CELL';
            interpBtn.title = isInterpolated ? 'Smooth nodal/bilinear interpolation — click for crisp flat cells' : 'Flat cell shading — click for smooth interpolation';
            this.applyButtonStyle(interpBtn);
            interpBtn.style.padding = '1px 5px';
            interpBtn.style.fontSize = '8px';
            interpBtn.style.background = isInterpolated ? 'rgba(56,189,248,0.18)' : 'rgba(255,255,255,0.05)';
            interpBtn.style.borderColor = isInterpolated ? '#38bdf8' : 'rgba(255,255,255,0.12)';
            interpBtn.style.color = isInterpolated ? '#7dd3fc' : '#94a3b8';
            interpBtn.onclick = () => {
                this.updateQuantityContourStyle(qty, { interpolate: !isInterpolated });
                this.renderDrawerContent();
            };
            badges.appendChild(interpBtn);

            r1.appendChild(badges);
            card.appendChild(r1);

            // Row 2: Variable Selector, Colormap Selector & Min / Max inputs
            const r2 = document.createElement('div');
            r2.style.display = 'flex';
            r2.style.alignItems = 'center';
            r2.style.justifyContent = 'space-between';
            r2.style.gap = '4px';

            const qtySelect = document.createElement('select');
            this.applySelectStyle(qtySelect);
            qtySelect.style.width = '102px';
            qtySelect.style.fontSize = '8.5px';
            qtySelect.title = 'Plotting variable for this layer';
            this.getQuantityOptionsForContext(domain).forEach(optDef => {
                const opt = document.createElement('option');
                opt.value = optDef.id;
                opt.textContent = optDef.label;
                if (canonicalizeQuantity(optDef.id) === qty) opt.selected = true;
                qtySelect.appendChild(opt);
            });
            qtySelect.onchange = () => {
                onSelectQty(qtySelect.value);
                this.renderDrawerContent();
            };
            r2.appendChild(qtySelect);

            const cmapSelect = document.createElement('select');
            this.applySelectStyle(cmapSelect);
            cmapSelect.style.width = '78px';
            cmapSelect.style.fontSize = '8.5px';
            COLORMAP_OPTIONS.forEach(optDef => {
                const opt = document.createElement('option');
                opt.value = optDef.id;
                opt.textContent = optDef.label;
                if (optDef.id === cmap) opt.selected = true;
                cmapSelect.appendChild(opt);
            });
            cmapSelect.onchange = () => {
                this.setQuantityColormap(qty, cmapSelect.value);
                this.renderDrawerContent();
            };
            r2.appendChild(cmapSelect);

            const minMaxGroup = document.createElement('div');
            minMaxGroup.style.display = 'flex';
            minMaxGroup.style.alignItems = 'center';
            minMaxGroup.style.gap = '2px';

            const minIn = document.createElement('input');
            minIn.type = 'text';
            minIn.value = this.formatRangeValue(minVal, Math.abs(maxVal - minVal));
            minIn.style.width = '46px';
            minIn.style.fontSize = '8px';
            minIn.style.background = 'rgba(0,0,0,0.4)';
            minIn.style.border = '1px solid rgba(255,255,255,0.15)';
            minIn.style.borderRadius = '2px';
            minIn.style.color = autoScale ? '#38bdf8' : '#fbbf24';
            minIn.style.padding = '1px 3px';
            minIn.onfocus = () => { minIn.value = String(minVal); minIn.select(); };
            minIn.onblur = () => {
                const n = Number(minIn.value);
                if (!isNaN(n)) {
                    this.setQuantityRange(qty, n, maxVal);
                    this.renderDrawerContent();
                }
            };
            minIn.onkeydown = (e) => { if (e.key === 'Enter') minIn.blur(); };
            minMaxGroup.appendChild(minIn);

            const toSpan = document.createElement('span');
            toSpan.style.color = '#64748b';
            toSpan.style.fontSize = '8px';
            toSpan.textContent = '→';
            minMaxGroup.appendChild(toSpan);

            const maxIn = document.createElement('input');
            maxIn.type = 'text';
            maxIn.value = this.formatRangeValue(maxVal, Math.abs(maxVal - minVal));
            maxIn.style.width = '46px';
            maxIn.style.fontSize = '8px';
            maxIn.style.background = 'rgba(0,0,0,0.4)';
            maxIn.style.border = '1px solid rgba(255,255,255,0.15)';
            maxIn.style.borderRadius = '2px';
            maxIn.style.color = autoScale ? '#38bdf8' : '#fbbf24';
            maxIn.style.padding = '1px 3px';
            maxIn.onfocus = () => { maxIn.value = String(maxVal); maxIn.select(); };
            maxIn.onblur = () => {
                const n = Number(maxIn.value);
                if (!isNaN(n)) {
                    this.setQuantityRange(qty, minVal, n);
                    this.renderDrawerContent();
                }
            };
            maxIn.onkeydown = (e) => { if (e.key === 'Enter') maxIn.blur(); };
            minMaxGroup.appendChild(maxIn);

            r2.appendChild(minMaxGroup);
            card.appendChild(r2);

            list.appendChild(card);
        };

        const activeModel = this.getTargetModel() || this.stateManager.getActiveModel();
        const modelNodes = activeModel?.nodes || [];
        const hasCFD = modelNodes.some((n: any) =>
            ['CFDSolver3D', 'CFDSolver2D', 'CFDSolver', 'MarineHarbourDomain'].includes(n.type)
        );
        const hasMPM = Boolean(
            modelNodes.some((n: any) => isParticleDomain3DNode(n.type) || isParticleObject3DNode(n.type) || (n.type === 'MarineHarbourDomain' && isMarineHarbourMPMActive(n))) ||
            this.latestMPMRange
        );
        const discoveredFEM = this.getDiscoveredFEMParts();
        const hasSolidFEM = discoveredFEM.some(p => !p.isLine && p.visible !== false) || Boolean(this.latestFEMRange);
        const hasBeamFEM = discoveredFEM.some(p => p.isLine && p.visible !== false) || Boolean(this.latestBeamRange);
        const hasObstacles = modelNodes.some((n: any) =>
            ['ObstacleDomain3D', 'CSGObstacle3D', 'ObstacleBox3D', 'ObstacleCylinder3D', 'ObstacleSphere3D', 'Obstacle3D', 'ImmersedObstacle', 'Obstacle'].includes(n.type) &&
            n.parameters?.visible !== false && !n.parameters?.hidden
        ) || Boolean(this.latestObstaclesRange);
        const hasSTL = this.getAllSTLGeometryNodes(activeModel).some(e => e.transform?.visible !== false) || Boolean(this.latestSTLRange);

        // Render CFD Slices (only when CFD solver exists)
        if (hasCFD) {
            const slices = params.slices || [];
            slices.forEach((s: any, idx: number) => {
                const qty = canonicalizeQuantity(s.quantities?.[0] || 'pressure');
                renderItem(`slice-${idx}`, `🥞 Slice #${idx + 1}`, qty, 'cfd', (q) => {
                    this.updateSliceProperty(idx, { quantities: [canonicalizeQuantity(q)] });
                });
            });
        }

        // Render MPM / γ-SPH Particles (only when particle solver/objects exist)
        if (hasMPM) {
            const mpmQty = canonicalizeQuantity(params.mpmParticleQuantity || 'vonMises');
            const isSphColorbar = isModelSphContext(modelNodes);
            renderItem('mpm', `${isSphColorbar ? '💧 γ-SPH' : '✨ MPM'} Particles`, mpmQty, 'mpm', (q) => {
                this.setQuantity(q, 'mpm');
            });
        }

        // Render FEM Solid Mesh (only when FEM exists)
        if (hasSolidFEM) {
            const femQty = canonicalizeQuantity(params.femQuantity || 'vonMises');
            renderItem('fem', '🏗️ FEM Solid Mesh', femQty, 'fem', (q) => {
                this.setQuantity(q, 'fem');
            });
        }

        // Render 1D Beams (only when 1D beams exist)
        if (hasBeamFEM) {
            const beamQty = canonicalizeQuantity(params.beamQuantity || params.femQuantity || 'plasticStrain');
            renderItem('beam', '📏 1D Beams & Rebar', beamQty, 'beam', (q) => {
                this.setQuantity(q, 'beams');
            });
        }

        // Render CAD / STL CFD Results (only when CFD + STL exist)
        if (hasCFD && hasSTL) {
            const stlQty = canonicalizeQuantity(params.stl_quantity || 'pressure');
            renderItem('stl', '📐 CAD / STL Mesh', stlQty, 'cfd', (q) => {
                this.setQuantity(q, 'stl');
            });
        }

        // Render Obstacles CFD Results (only when CFD + Obstacles exist)
        if (hasCFD && hasObstacles) {
            const obsQty = canonicalizeQuantity(params.obstacles_quantity || 'pressure');
            renderItem('obstacles', '🧱 Obstacles Mesh', obsQty, 'cfd', (q) => {
                this.setQuantity(q, 'obstacles');
            });
        }

        if (list.children.length === 0) {
            const emptyMsg = document.createElement('div');
            emptyMsg.style.color = '#64748b';
            emptyMsg.style.fontSize = '10px';
            emptyMsg.style.padding = '8px';
            emptyMsg.style.textAlign = 'center';
            emptyMsg.textContent = 'No active contour layers in this model.';
            list.appendChild(emptyMsg);
        }

        parent.appendChild(list);
    }

    private renderViewSceneTab(parent: HTMLElement) {
        this.buildCameraViewCard(parent);
    }

    private buildBottomControlsDock() {
        // Floating HUD dock permanently removed — all controls are in the dedicated Transport Bar
        if (this.bottomViewDock) {
            this.bottomViewDock.remove();
            this.bottomViewDock = null;
        }
    }

    private buildCameraViewCard(parent: HTMLElement) {
        const { card, body } = this.createCard(parent, 'Camera & View', '🎥', undefined, true);
        
        // 1. Projection Mode Selector Row
        const projRow = document.createElement('div');
        projRow.style.display = 'flex';
        projRow.style.justifyContent = 'space-between';
        projRow.style.alignItems = 'center';
        projRow.style.marginTop = '4px';
        projRow.innerHTML = '<span style="font-size:11px;color:#aaa">Projection</span>';

        const projBtn = document.createElement('button');
        projBtn.id = this.getElId('viewport-card-proj-btn');
        projBtn.innerHTML = this.usePerspective ? '👁️ Perspective' : '📐 Orthographic';
        this.applyButtonStyle(projBtn);
        projBtn.style.width = '140px';
        projBtn.onclick = () => this.setProjection(!this.usePerspective);
        projRow.appendChild(projBtn);
        body.appendChild(projRow);

        // 2. Background Theme Selector Row
        const bgRow = document.createElement('div');
        bgRow.style.display = 'flex';
        bgRow.style.justifyContent = 'space-between';
        bgRow.style.alignItems = 'center';
        bgRow.style.marginTop = '6px';
        bgRow.innerHTML = '<span style="font-size:11px;color:#aaa">Background</span>';

        const cardBgSel = document.createElement('select');
        cardBgSel.id = this.getElId('viewport-card-bg-sel');
        this.applySelectStyle(cardBgSel);
        cardBgSel.style.width = '140px';

        const cardLightThemes = STAGE_THEMES.filter(t => t.group === 'light');
        const cardDarkThemes = STAGE_THEMES.filter(t => t.group === 'dark');

        const cardLightGroup = document.createElement('optgroup');
        cardLightGroup.label = 'Light Themes (Particle Contrast)';
        cardLightThemes.forEach(t => {
            const opt = document.createElement('option');
            opt.value = t.id;
            opt.textContent = `${t.icon} ${t.label}`;
            if (t.id === this.activeThemeId) opt.selected = true;
            cardLightGroup.appendChild(opt);
        });
        cardBgSel.appendChild(cardLightGroup);

        const cardDarkGroup = document.createElement('optgroup');
        cardDarkGroup.label = 'Dark Studio Themes';
        cardDarkThemes.forEach(t => {
            const opt = document.createElement('option');
            opt.value = t.id;
            opt.textContent = `${t.icon} ${t.label}`;
            if (t.id === this.activeThemeId) opt.selected = true;
            cardDarkGroup.appendChild(opt);
        });
        cardBgSel.appendChild(cardDarkGroup);

        this.bindEditingEvents(cardBgSel, () => {
            const themeId = cardBgSel.value as StageThemeId;
            this.setViewportTheme(themeId);
        });
        bgRow.appendChild(cardBgSel);
        body.appendChild(bgRow);

        // 2. Standard Views Align Row
        const alignRow = document.createElement('div');
        alignRow.style.display = 'flex';
        alignRow.style.flexDirection = 'column';
        alignRow.style.gap = '4px';
        alignRow.style.marginTop = '6px';
        
        const alignLabel = document.createElement('span');
        alignLabel.style.fontSize = '10px';
        alignLabel.style.color = '#aaa';
        alignLabel.textContent = 'Align Camera Face:';
        alignRow.appendChild(alignLabel);

        const btnGrid = document.createElement('div');
        btnGrid.style.display = 'grid';
        btnGrid.style.gridTemplateColumns = 'repeat(3, 1fr)';
        btnGrid.style.gap = '4px';

        const views = [
            { name: 'Top', val: 'top' },
            { name: 'Bottom', val: 'bottom' },
            { name: 'Front', val: 'front' },
            { name: 'Back', val: 'back' },
            { name: 'Left', val: 'left' },
            { name: 'Right', val: 'right' }
        ];

        views.forEach(v => {
            const btn = document.createElement('button');
            btn.textContent = v.name;
            this.applyButtonStyle(btn);
            btn.onclick = () => this.alignCamera(v.val);
            btnGrid.appendChild(btn);
        });
        alignRow.appendChild(btnGrid);
        body.appendChild(alignRow);

        // 3. Reset View Row
        const resetRow = document.createElement('div');
        resetRow.style.marginTop = '6px';
        resetRow.style.display = 'flex';
        resetRow.style.width = '100%';

        const resetBtn = document.createElement('button');
        resetBtn.innerHTML = '🏠 Reset Camera to Default';
        this.applyButtonStyle(resetBtn);
        resetBtn.style.width = '100%';
        resetBtn.style.padding = '5px 0';
        resetBtn.onclick = () => this.snapCameraPreset('reset');
        resetRow.appendChild(resetBtn);
        body.appendChild(resetRow);
    }

    public snapCameraPreset(preset: string): void {
        const p = preset.toLowerCase().trim();
        if (p === 'reset') {
            this.worker.postMessage({
                type: 'setView',
                data: {
                    pitch: 0.42,
                    yaw: 2.356,
                    distance: 1.35,
                    targetX: 0.0,
                    targetY: 0.0,
                    targetZ: 0.0
                }
            });
            return;
        }
        this.alignCamera(p);
    }

    public setBackgroundColor(r: number, g: number, b: number): void {
        if (this.worker) {
            this.worker.postMessage({
                type: 'setConfig',
                data: { clearColor: { r, g, b } }
            });
        }
    }

    public setViewportTheme(themeId: StageThemeId): void {
        const theme = STAGE_THEMES.find(t => t.id === themeId);
        if (!theme) return;
        this.activeThemeId = themeId;
        this.setBackgroundColor(theme.clearColor.r, theme.clearColor.g, theme.clearColor.b);
        localStorage.setItem('blastdemon_stage_theme', themeId);
        window.dispatchEvent(new CustomEvent('blastdemon-theme-change', { detail: { themeId } }));
    }

    public getViewportTheme(): StageThemeId {
        return this.activeThemeId;
    }

    public setGridVisible(visible: boolean): void {
        this.setLayerVisibility('grid', visible);
    }

    public setProjection(perspective: boolean): void {
        this.usePerspective = perspective;
        this.syncProjectionButtons();
        const vp = this.getViewportNode();
        if (vp) {
            this.stateManager.updateNodeParametersInPlace(vp.id, { usePerspective: perspective });
        }
        this.worker.postMessage({
            type: 'setConfig',
            data: { usePerspective: perspective }
        });
    }

    public setSlice(plane: 'xy' | 'xz' | 'yz' | string, enabled: boolean, offset: number): void {
        this.updateSlicePlane(plane as any, enabled, offset);
    }

    public updateSlicePlane(plane: 'xy' | 'xz' | 'yz', enabled: boolean, offset: number): void {
        const vp = this.getViewportNode();
        if (!vp) return;
        const meshNode = this.getMeshNode();
        const bounds = getSliceBounds(plane, meshNode);
        const pos = (offset >= bounds.min && offset <= bounds.max)
            ? offset
            : (bounds.min + (offset + 1.0) * 0.5 * (bounds.max - bounds.min));
        let slices = vp.parameters.slices || [];
        const targetIdx = slices.findIndex((s: any) => s.axis === plane);
        if (targetIdx === -1) {
            slices = [...slices, {
                axis: plane,
                position: pos,
                offset: pos,
                enabled: enabled,
                quantities: [vp.parameters.focusedQuantity || 'pressure'],
                colormap: vp.parameters.colormap || 'rainbow'
            }];
        } else {
            slices = slices.map((s: any, idx: number) => {
                if (idx === targetIdx) {
                    return { ...s, position: pos, offset: pos, enabled: enabled };
                }
                return s;
            });
        }
        this.stateManager.updateNodeParametersInPlace(vp.id, { slices });
        this.updateSlices(slices);
        this.syncControls(true);
    }

    public setColormap(colormap: string, min?: number, max?: number, targetLayer?: string): void {
        const vp = this.getViewportNode();
        if (!vp) return;
        const cmap = normalizeColormapId(colormap);
        const activeModel = this.getTargetModel() || this.stateManager.getActiveModel();
        const hasCFD = activeModel?.nodes.some((n: any) => n.type === 'CFDSolver3D' || n.type === 'CFDSolver2D' || n.type === 'CFDSolver' || n.type === 'MarineHarbourDomain');
        const hasFEM = activeModel?.nodes.some((n: any) => n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'MarineHarbourDomain');
        const hasMPM = activeModel?.nodes.some((n: any) => isParticleDomain3DNode(n.type) || isParticleObject3DNode(n.type) || (n.type === 'MarineHarbourDomain' && isMarineHarbourMPMActive(n)));

        let target = targetLayer;
        if (!target) {
            if (hasCFD) target = 'cfd';
            else if (hasFEM) target = 'fem';
            else if (hasMPM) target = 'mpm';
            else target = 'cfd';
        }

        const stylePatch: Partial<QuantityContourStyle> = { colormap: cmap };
        if (min !== undefined && max !== undefined) {
            stylePatch.minVal = min;
            stylePatch.maxVal = max;
            stylePatch.autoScale = false;
        }

        let targetQty = 'pressure';
        if (target === 'fem') {
            targetQty = canonicalizeQuantity(vp.parameters.femQuantity || 'vonMises');
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => n.type === 'FEMObject3D' || n.type === 'FEMDomain3D' || n.type === 'LSDynaImporter3D')
                    .forEach((n: any) => {
                        const nodeUp: any = { colormap: cmap, femColormap: cmap };
                        if (min !== undefined && max !== undefined) {
                            nodeUp.min_val = min;
                            nodeUp.max_val = max;
                            nodeUp.femMinVal = min;
                            nodeUp.femMaxVal = max;
                            nodeUp.autoScale = false;
                            nodeUp.femAutoScale = false;
                        }
                        this.stateManager.updateNodeParametersInPlace(n.id, nodeUp);
                    });
            }
        } else if (target === 'mpm') {
            targetQty = canonicalizeQuantity(vp.parameters.mpmParticleQuantity || 'velocity');
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => isParticleObject3DNode(n.type) || isParticleDomain3DNode(n.type))
                    .forEach((n: any) => {
                        const nodeUp: any = { colormap: cmap, mpmParticleColormap: cmap };
                        if (min !== undefined && max !== undefined) {
                            nodeUp.min_val = min;
                            nodeUp.max_val = max;
                            nodeUp.mpmParticleMinVal = min;
                            nodeUp.mpmParticleMaxVal = max;
                            nodeUp.autoScale = false;
                            nodeUp.mpmParticleAutoScale = false;
                        }
                        this.stateManager.updateNodeParametersInPlace(n.id, nodeUp);
                    });
            }
        } else if (target === 'beams') {
            targetQty = canonicalizeQuantity(vp.parameters.beamQuantity || vp.parameters.femQuantity || 'vonMises');
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D')
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { colormap: cmap, beamColormap: cmap });
                    });
            }
        } else if (target === 'stl') {
            targetQty = canonicalizeQuantity(vp.parameters.stl_quantity || 'pressure');
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => n.type === 'STLGeometry3D' || n.type === 'CADImporter3D' || n.type === 'STLGeometry')
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { colormap: cmap, stl_colormap: cmap });
                    });
            }
        } else if (target === 'obstacles') {
            targetQty = canonicalizeQuantity(vp.parameters.obstacles_quantity || 'pressure');
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => n.type === 'ObstacleDomain3D' || n.type === 'CSGObstacle3D' || n.type === 'ObstacleBox3D' || n.type === 'ObstacleCylinder3D' || n.type === 'ObstacleSphere3D')
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { colormap: cmap, obstacles_colormap: cmap });
                    });
            }
        } else {
            // CFD / Slices / Global
            const sIdx = this.stateManager.getSelectedSliceIndex() ?? (vp.parameters.focusedSliceIndex ?? 0);
            const slices = vp.parameters.slices || [];
            const activeSlice = slices[sIdx] || slices[0];
            targetQty = canonicalizeQuantity(activeSlice?.quantities?.[0] || vp.parameters.focusedQuantity || 'pressure');
        }

        this.updateQuantityContourStyle(targetQty, stylePatch);
        const tc = (window as any).transportController;
        if (tc) {
            tc.syncStateFromViewport?.();
            tc.requestTabRender?.();
        }
    }

    public setQuantity(quantity: string, targetLayer?: string): void {
        const vp = this.getViewportNode();
        if (!vp) return;
        let q = quantity;
        if (q === 'species_1' || q === 'species' || q === 'products' || q === 'detonation_products' || q === 'detonation' || q === 'reacted' || q === 'reacted_gas' || q === 'alpha1' || q === 'alpha_1') q = 'species1';
        else if (q === 'species_2' || q === 'unreacted' || q === 'unreacted_solid' || q === 'solid_he' || q === 'alpha2' || q === 'alpha_2') q = 'species2';
        else if (q === 'species_3' || q === 'air' || q === 'ambient_air' || q === 'alpha3' || q === 'alpha_3') q = 'species3';
        else if (q === 'von_mises') q = 'vonMises';
        else if (q === 'plastic_strain') q = 'plasticStrain';

        const activeModel = this.getTargetModel() || this.stateManager.getActiveModel();
        const hasCFD = activeModel?.nodes.some((n: any) => n.type === 'CFDSolver3D' || n.type === 'CFDSolver2D' || n.type === 'CFDSolver' || n.type === 'MarineHarbourDomain');
        const hasFEM = activeModel?.nodes.some((n: any) => n.type === 'FEMDomain3D' || n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'MarineHarbourDomain');
        const hasMPM = activeModel?.nodes.some((n: any) => isParticleDomain3DNode(n.type) || isParticleObject3DNode(n.type) || (n.type === 'MarineHarbourDomain' && isMarineHarbourMPMActive(n)));

        let target = targetLayer;
        if (!target) {
            if (hasCFD) target = 'cfd';
            else if (hasFEM) target = 'fem';
            else if (hasMPM) target = 'mpm';
            else target = 'cfd';
        }

        const updates: any = {};
        const workerData: any = {};

        if (target === 'fem') {
            const femQ = q === 'plastic_strain' ? 'plasticStrain' : q;
            updates.femQuantity = femQ;
            workerData.femQuantity = femQ;
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => n.type === 'FEMObject3D' || n.type === 'FEMDomain3D' || n.type === 'LSDynaImporter3D')
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { quantity: femQ, femQuantity: femQ });
                    });
            }
        } else if (target === 'mpm') {
            const mpmQ = q === 'plasticStrain' ? 'plastic_strain' : q;
            updates.mpmParticleQuantity = mpmQ;
            workerData.mpmParticleQuantity = mpmQ;
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => isParticleObject3DNode(n.type) || isParticleDomain3DNode(n.type))
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { quantity: mpmQ, mpmParticleQuantity: mpmQ });
                    });
            }
        } else if (target === 'beams') {
            const beamQ = q === 'plastic_strain' ? 'plasticStrain' : q;
            updates.beamQuantity = beamQ;
            workerData.beamQuantity = beamQ;
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D')
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { quantity: beamQ, beamQuantity: beamQ });
                    });
            }
        } else if (target === 'stl') {
            updates.stl_quantity = q;
            workerData.stlQuantity = q;
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => n.type === 'STLGeometry3D' || n.type === 'CADImporter3D' || n.type === 'STLGeometry')
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { quantity: q, stl_quantity: q });
                    });
            }
        } else if (target === 'obstacles') {
            updates.obstacles_quantity = q;
            workerData.obstaclesQuantity = q;
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => n.type === 'ObstacleDomain3D' || n.type === 'CSGObstacle3D' || n.type === 'ObstacleBox3D' || n.type === 'ObstacleCylinder3D' || n.type === 'ObstacleSphere3D')
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { quantity: q, obstacles_quantity: q });
                    });
            }
        } else {
            // CFD / Slices
            const sIdx = this.stateManager.getSelectedSliceIndex();
            const currentSlices = [...(vp.parameters.slices || [])];
            const qStyle = getQuantityStyle(vp.parameters, q);
            const sliceHydration = {
                quantities: [q],
                quantity: q,
                colormap: qStyle.colormap,
                auto_scale: qStyle.autoScale,
                log_scale: qStyle.logScale,
                min_val: qStyle.minVal,
                max_val: qStyle.maxVal,
                show_colorbar: qStyle.showColorbar
            };
            let updatedSlices = currentSlices;

            if (sIdx !== null && sIdx !== undefined && currentSlices[sIdx]) {
                currentSlices[sIdx] = { ...currentSlices[sIdx], ...sliceHydration };
                updatedSlices = currentSlices;
            } else {
                updatedSlices = currentSlices.map((s: any) => ({ ...s, ...sliceHydration }));
            }
            updates.slices = updatedSlices;
            updates.focusedQuantity = q;
            this.updateSlices(updatedSlices);
        }

        this.stateManager.updateNodeParametersInPlace(vp.id, updates);
        const updatedVp = this.getViewportNode() || vp;
        workerData.quantityStyles = buildAllQuantityStylesMap(updatedVp.parameters);
        if (Object.keys(workerData).length > 0) {
            this.queueWorkerConfig(workerData);
        }
        this.scheduleSyncControls(false);
        this.syncColorbarOverlay(updatedVp);
        const tc = (window as any).transportController;
        if (tc) {
            tc.syncStateFromViewport?.();
            tc.requestTabRender?.();
        }
    }

    public setLayerVisibility(layer: string, active: boolean): void {
        const vp = this.getViewportNode();
        if (!vp) return;
        const updates: any = {};
        const workerData: any = {};
        const activeModel = this.getTargetModel() || this.stateManager.getActiveModel();

        if (layer === 'slices') {
            const currentSlices = vp.parameters.slices || [];
            const slices = currentSlices.map((s: any) => ({ ...s, enabled: active, visible: active }));
            updates.slices = slices;
            updates.show_slices = active;
            workerData.showSlices = active;
            workerData.slices = slices;
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => isDomainMesh3DNode(n.type) || n.type === 'CFDSolver3D')
                    .forEach((n: any) => {
                        const nodeSlices = Array.isArray(n.parameters?.slices)
                            ? n.parameters.slices.map((s: any) => ({ ...s, enabled: active, visible: active }))
                            : slices;
                        this.stateManager.updateNodeParametersInPlace(n.id, { slices: nodeSlices, show_slices: active });
                    });
            }
            this.updateSlices(slices);
        } else if (layer === 'fem') {
            updates.showFEMMesh = active;
            if (active && vp.parameters.femSolid === false && vp.parameters.femWireframe === false) {
                updates.femSolid = true;
                updates.femWireframe = true;
            }
            workerData.showFEMMesh = active;
            Object.assign(workerData, updates);
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => n.type === 'FEMDomain3D')
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, showFEMMesh: active });
                    });
                const femObjs = activeModel.nodes.filter((n: any) => n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D');
                femObjs.forEach((n: any) => {
                    this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, showFEMMesh: active });
                });
                const parts = this.getDiscoveredFEMParts().filter(p => !p.isLine);
                const partVis = { ...(vp.parameters.fem_part_visibility || {}) };
                for (const p of parts) {
                    partVis[p.id] = active;
                    partVis[String(p.id)] = active;
                }
                updates.fem_part_visibility = partVis;
                this.syncPartVisibilityToModel(partVis);
                this.dispatchFEMObjectsToWorker();
            }
        } else if (layer === 'beams') {
            updates.showBeams = active;
            updates.showRebar = active;
            if (active && (vp.parameters.beamSolid === false || vp.parameters.rebarSolid === false) && (vp.parameters.beamWireframe === false || vp.parameters.rebarWireframe === false)) {
                updates.beamSolid = true;
                updates.beamWireframe = true;
                updates.rebarSolid = true;
                updates.rebarWireframe = true;
            }
            workerData.showBeams = active;
            workerData.showRebar = active;
            Object.assign(workerData, updates);
            if (activeModel) {
                const beamObjs = activeModel.nodes.filter((n: any) => n.type === 'FEMBeam3D' || n.type === 'FEMRebar3D' || n.type === 'StructuralObject3D');
                beamObjs.forEach((n: any) => {
                    this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, showBeams: active, showRebar: active });
                });
                activeModel.nodes
                    .filter((n: any) => n.type === 'LSDynaImporter3D' || n.type === 'FEMDomain3D')
                    .forEach((n: any) => {
                        this.stateManager.updateNodeParametersInPlace(n.id, { showBeams: active, showRebar: active });
                    });
                const parts = this.getDiscoveredFEMParts().filter(p => p.isLine);
                const partVis = { ...(vp.parameters.fem_part_visibility || {}) };
                for (const p of parts) {
                    partVis[p.id] = active;
                    partVis[String(p.id)] = active;
                }
                updates.fem_part_visibility = partVis;
                this.syncPartVisibilityToModel(partVis);
                this.dispatchFEMObjectsToWorker();
            }
        } else if (layer === 'mpm') {
            updates.showMPMParticles = active;
            workerData.showMPMParticles = active;
            if (activeModel) {
                activeModel.nodes
                    .filter((n: any) => isParticleDomain3DNode(n.type) || n.type === 'MarineHarbourDomain')
                    .forEach((n: any) => {
                        if (n.type === 'MarineHarbourDomain') {
                            this.stateManager.updateNodeParametersInPlace(n.id, {
                                show_water_sleeve: active,
                                show_soil_mpm: active
                            });
                        } else {
                            this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, showMPMParticles: active });
                        }
                    });
                const mpmObjs = activeModel.nodes.filter((n: any) => isParticleObject3DNode(n.type) || n.type === 'MPMObject2D');
                mpmObjs.forEach((n: any) => {
                    const hasSTL = !!n.parameters?.stl_file || n.parameters?.shape_type === 'STL';
                    const stlVis = hasSTL && n.parameters?.show_stl !== false;
                    const nodeVis = active ? true : stlVis;
                    this.stateManager.updateNodeParametersInPlace(n.id, {
                        showMPMParticles: active,
                        visible: nodeVis,
                        hidden: !nodeVis
                    });
                });
                workerData.mpmObjects = this.getDiscoveredMPMObjects(activeModel);
            }
        } else if (layer === 'stl') {
            updates.show_stl = active;
            workerData.showSTL = active;
            if (activeModel) {
                const stlObjs = activeModel.nodes.filter((n: any) => n.type === 'STLGeometry3D' || n.type === 'CADImporter3D' || n.type === 'STLGeometry' || n.type === 'CADDomain3D');
                stlObjs.forEach((n: any) => {
                    this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, show_stl: active });
                });
                const inlineStlObjs = activeModel.nodes.filter((n: any) =>
                    ((isParticleObject3DNode(n.type) || n.type === 'MPMObject2D' || n.type === 'FEMObject3D' || n.type === 'LSDynaImporter3D' || n.type === 'FEMDomain3D' || n.type === 'Obstacle3D') &&
                     (n.parameters?.shape_type === 'STL' || n.parameters?.mesh_source === 'STL Tetrahedral Mesher' || !!n.parameters?.stl_file || !!n.parameters?.file_path))
                );
                inlineStlObjs.forEach((n: any) => {
                    const nodeUpd: Record<string, any> = { show_stl: active };
                    if (active) {
                        nodeUpd.visible = true;
                        nodeUpd.hidden = false;
                    } else if (isParticleObject3DNode(n.type) || n.type === 'MPMObject2D') {
                        if (n.parameters?.showMPMParticles === false) {
                            nodeUpd.visible = false;
                            nodeUpd.hidden = true;
                        }
                    }
                    this.stateManager.updateNodeParametersInPlace(n.id, nodeUpd);
                });
                const allGeoNodes = this.getAllSTLGeometryNodes(activeModel);
                if (allGeoNodes.length > 0) {
                    workerData.stlTransforms = allGeoNodes.map((entry: any) => entry.transform);
                    delete workerData.stlTransform;
                }
            }
        } else if (layer === 'obstacles') {
            updates.show_obstacles = active;
            workerData.showObstacles = active;
            if (activeModel) {
                const obsObjs = activeModel.nodes.filter((n: any) => n.type === 'ObstacleDomain3D' || n.type === 'CSGObstacle3D' || n.type === 'ObstacleBox3D' || n.type === 'ObstacleCylinder3D' || n.type === 'ObstacleSphere3D' || n.type === 'PrimitiveGeometry3D' || n.type === 'Obstacle3D' || n.type === 'ImmersedObstacle' || n.type === 'Obstacle');
                obsObjs.forEach((n: any) => {
                    this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, show_obstacles: active });
                });
            }
            const net = (window as any).networkManager;
            if (net && net.isConnected()) {
                let targetModelId = vp.id;
                const models = this.stateManager.getAppState().models;
                for (const [mid, m] of Object.entries(models)) {
                    if (m.nodes.some(n => n.id === vp.id)) {
                        targetModelId = mid;
                        break;
                    }
                }
                const obstaclesQuantity = vp.parameters.obstacles_quantity || 'pressure';
                const slices = [...(vp.parameters.slices || [])];
                if (active) {
                    slices.push({
                        axis: 'obstacles',
                        offset: 0.0,
                        quantities: [obstaclesQuantity],
                        stride: 1
                    });
                }
                const persistentRate = targetModelId ? this.stateManager.getModelRefreshRate(targetModelId) : Number(vp.parameters.refresh_rate ?? 0.5);
                net.send({
                    command: "VIEW3D_CONFIG",
                    modelId: targetModelId,
                    slices: slices,
                    refresh_rate: persistentRate
                });
            }
        } else if (layer === 'charge') {
            updates.show_charge = active;
            workerData.showCharge = active;
            if (activeModel) {
                const chargeObjs = activeModel.nodes.filter((n: any) =>
                    n.type === 'Charge3D' || n.type === 'Charge2D' || n.type === 'ExplosiveMaterial' ||
                    n.type === 'Charge' || n.type === 'Remap1DTo3DNode' || n.type === 'Remap2DTo3DNode' || n.type === 'Remap3DTo3DNode'
                );
                chargeObjs.forEach((n: any) => {
                    this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, show_charge: active });
                });
            }
        } else if (layer === 'detonator' || layer === 'detonators') {
            updates.show_detonators = active;
            updates.show_detonator = active;
            workerData.showDetonators = active;
            if (activeModel) {
                const detObjs = activeModel.nodes.filter((n: any) => n.type === 'DetonatorLocation3D' || n.type === 'DetonatorLocation' || n.type === 'TriggerLocation3D' || n.type === 'TriggerLocation' || n.type === 'DetonatorPoint3D' || n.type === 'DetonatorLine3D' || n.type === 'DetonatorPlane3D' || n.type === 'Detonator');
                detObjs.forEach((n: any) => {
                    this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, show_detonator: active, show_detonators: active });
                });
            }
        } else if (layer === 'grid') {
            updates.show_grid = active;
            workerData.showGrid = active;
            updates.show_grid_box = active;
            workerData.showGridBox = active;
            if (activeModel) {
                const gridObjs = activeModel.nodes.filter((n: any) => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh');
                gridObjs.forEach((n: any) => {
                    this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, show_grid: active, show_grid_box: active });
                });
            }
        } else if (layer === 'gridBox') {
            updates.show_grid_box = active;
            workerData.showGridBox = active;
            if (activeModel) {
                const gridObjs = activeModel.nodes.filter((n: any) => isDomainMesh3DNode(n.type) || n.type === 'DomainMesh');
                gridObjs.forEach((n: any) => {
                    this.stateManager.updateNodeParametersInPlace(n.id, { visible: active, hidden: !active, show_grid_box: active });
                });
            }
        } else if (layer === 'gauges') {
            updates.show_gauges = active;
            workerData.showGauges = active;
            if (activeModel) {
                const gaugeObjs = activeModel.nodes.filter((n: any) => n.type === 'VirtualGauges3D' || n.type === 'VirtualGaugeProbe3D' || n.type === 'VirtualGauge' || n.type === 'VirtualGauges' || n.type === 'VirtualGaugeArray');
                gaugeObjs.forEach((n: any) => {
                    const nodeUpdates: any = { visible: active, hidden: !active, show_gauges: active };
                    if (Array.isArray(n.parameters?.gauges)) {
                        nodeUpdates.gauges = n.parameters.gauges.map((g: any) => ({
                            ...g,
                            visible: active,
                            hidden: !active,
                            plot: active
                        }));
                    }
                    this.stateManager.updateNodeParametersInPlace(n.id, nodeUpdates);
                });
                workerData.gauges = this.getVirtualGauges();
            }
        } else if (layer === 'lighting') {
            updates.lightingEnabled = active;
            updates.aoEnabled = active;
            workerData.lightingEnabled = active;
            workerData.aoEnabled = active;
        } else if (layer === 'colorbars') {
            this.setAllColorbarsVisible(active);
            return;
        }
        this.stateManager.updateNodeParametersInPlace(vp.id, updates);
        if (Object.keys(workerData).length > 0) {
            this.queueWorkerConfig(workerData);
        }
        this.scheduleSyncControls(false);
        const tc = (window as any).transportController;
        if (tc) {
            tc.syncStateFromViewport?.();
            tc.requestTabRender?.();
        }
    }

    public setAllColorbarsVisible(visible: boolean): void {
        const vp = this.getViewportNode();
        if (!vp) return;
        const params = vp.parameters || {};
        const currentSlices = params.slices || [];
        const slices = currentSlices.map((s: any) => ({ ...s, show_colorbar: visible }));

        const activeQuantities = new Set<string>();
        currentSlices.forEach((s: any) => {
            if (s.quantities?.[0]) activeQuantities.add(canonicalizeQuantity(s.quantities[0]));
        });
        if (params.femQuantity) activeQuantities.add(canonicalizeQuantity(params.femQuantity));
        else activeQuantities.add('vonMises');
        if (params.beamQuantity) activeQuantities.add(canonicalizeQuantity(params.beamQuantity));
        if (params.mpmParticleQuantity) activeQuantities.add(canonicalizeQuantity(params.mpmParticleQuantity));
        else activeQuantities.add('velocity');
        if (params.stl_quantity) activeQuantities.add(canonicalizeQuantity(params.stl_quantity));
        else activeQuantities.add('pressure');
        if (params.obstacles_quantity) activeQuantities.add(canonicalizeQuantity(params.obstacles_quantity));
        if (params.quantity_styles && typeof params.quantity_styles === 'object') {
            Object.keys(params.quantity_styles).forEach(q => activeQuantities.add(canonicalizeQuantity(q)));
        }

        const nextLayerMap: Record<string, boolean> = {
            ...(params.colorbar_layer_visible && typeof params.colorbar_layer_visible === 'object' ? params.colorbar_layer_visible : {}),
            mpm: visible,
            fem: visible,
            beam: visible,
            stl: visible,
            obstacles: visible
        };
        currentSlices.forEach((_: any, idx: number) => {
            nextLayerMap[`slice-${idx}`] = visible;
        });

        const combinedUpdates: Record<string, any> = {
            slices,
            colorbar_layer_visible: nextLayerMap,
            show_colorbar: visible,
            femShowColorbar: visible,
            mpmParticleShowColorbar: visible,
            beamShowColorbar: visible,
            stl_show_colorbar: visible,
            obstacles_show_colorbar: visible
        };
        const workingParams = { ...params, ...combinedUpdates };
        for (const cQty of activeQuantities) {
            const { updates: u } = applyQuantityStyleUpdate(workingParams, cQty, { showColorbar: visible });
            Object.assign(workingParams, u);
            Object.assign(combinedUpdates, u);
        }

        this.stateManager.updateNodeParametersInPlace(vp.id, combinedUpdates);
        const updatedVp = this.getViewportNode() || vp;
        this.syncColorbarOverlay(updatedVp);
        this.scheduleSyncControls(false);
    }

    public setRefreshRate(rate: number, targetModelId?: string): void {
        const vp = this.getViewportNode();
        const targetModel = this.getTargetModel();
        if (targetModelId && (!targetModel || targetModel.id !== targetModelId)) {
            return;
        }
        if (targetModel) {
            this.stateManager.setModelRefreshRate(targetModel.id, rate);
        } else if (vp) {
            this.stateManager.updateNodeParametersInPlace(vp.id, { refresh_rate: rate });
        }
        this.sendView3DConfig();
        this.scheduleSyncControls(false);
    }

    public setShadingConfig(config: any): void {
        const vp = this.getViewportNode();
        if (vp) {
            const expandedConfig = { ...config };
            // Component-specific keys must never be cloned across modalities/components!
            // Synchronize aliases within the same component only.
            if (config.minVal !== undefined && config.min_val === undefined) {
                expandedConfig.min_val = Number(config.minVal);
            }
            if (config.maxVal !== undefined && config.max_val === undefined) {
                expandedConfig.max_val = Number(config.maxVal);
            }
            if (config.autoScale !== undefined && config.auto_scale === undefined) {
                expandedConfig.auto_scale = config.autoScale;
            }
            if (config.logScale !== undefined && config.log_scale === undefined) {
                expandedConfig.log_scale = config.logScale;
            }
            if (config.useLogScale !== undefined && config.log_scale === undefined) {
                expandedConfig.log_scale = config.useLogScale;
            }
            if (config.showColorbar !== undefined && config.show_colorbar === undefined) {
                expandedConfig.show_colorbar = Boolean(config.showColorbar);
            }
            if (config.showMeshLines !== undefined && config.wireframe === undefined) {
                expandedConfig.wireframe = Boolean(config.showMeshLines);
                expandedConfig.cell_edges = Boolean(config.showMeshLines);
            }

            // Numeric contour levels per component
            if (config.sliceContourLevels !== undefined) {
                expandedConfig.sliceContourLevels = Number(config.sliceContourLevels);
            }
            if (config.sliceSmoothContours !== undefined) {
                expandedConfig.sliceSmoothContours = Boolean(config.sliceSmoothContours);
            }
            if (config.femContourLevels !== undefined) {
                expandedConfig.femContourLevels = Number(config.femContourLevels);
            }
            if (config.femSmoothContours !== undefined) {
                expandedConfig.femSmoothContours = Boolean(config.femSmoothContours);
            }
            if (config.beamContourLevels !== undefined) {
                expandedConfig.beamContourLevels = Number(config.beamContourLevels);
            }
            if (config.beamSmoothContours !== undefined) {
                expandedConfig.beamSmoothContours = Boolean(config.beamSmoothContours);
            }
            if (config.mpmContourLevels !== undefined) {
                expandedConfig.mpmContourLevels = Number(config.mpmContourLevels);
            }
            if (config.mpmSmoothContours !== undefined) {
                expandedConfig.mpmSmoothContours = Boolean(config.mpmSmoothContours);
            }
            if (config.contourLevels !== undefined) {
                if (config.sliceContourLevels === undefined && config.femContourLevels === undefined && config.beamContourLevels === undefined && config.mpmContourLevels === undefined) {
                    expandedConfig.sliceContourLevels = Number(config.contourLevels);
                }
            }
            if (config.smoothContours !== undefined) {
                if (config.sliceSmoothContours === undefined && config.femSmoothContours === undefined && config.beamSmoothContours === undefined && config.mpmSmoothContours === undefined) {
                    expandedConfig.sliceSmoothContours = Boolean(config.smoothContours);
                }
            }
            if (config.mpmParticleDiameter !== undefined) {
                expandedConfig.mpmParticleDiameter = Number(config.mpmParticleDiameter);
            }
            if (config.mpmParticleSize !== undefined) {
                expandedConfig.mpmParticleSize = Number(config.mpmParticleSize);
            }
            if (config.mpmParticleRenderMode !== undefined) {
                expandedConfig.mpmParticleRenderMode = config.mpmParticleRenderMode;
            }
            if (config.mpmParticleWireframe !== undefined && config.mpmParticleRenderMode === undefined) {
                expandedConfig.mpmParticleRenderMode = config.mpmParticleWireframe ? 'points' : 'auto';
            }
            if (config.mpmParticleOpacity !== undefined) {
                expandedConfig.mpmParticleOpacity = Number(config.mpmParticleOpacity);
            }
            if (config.show_water_sleeve !== undefined || config.show_soil_mpm !== undefined || config.mpmObjects !== undefined) {
                expandedConfig.mpmObjects = config.mpmObjects || this.getDiscoveredMPMObjects();
            }

            this.stateManager.updateNodeParametersInPlace(vp.id, expandedConfig);
            const updatedVp = this.getViewportNode() || vp;
            expandedConfig.quantityStyles = buildAllQuantityStylesMap(updatedVp.parameters);
            this.queueWorkerConfig(expandedConfig);
            this.syncColorbarOverlay(updatedVp);
            this.scheduleSyncControls(false);
        }
    }

    public setROIConfig(roi: any): void {
        const vp = this.getViewportNode();
        if (vp) {
            this.stateManager.updateNodeParametersInPlace(vp.id, roi);
            this.queueWorkerConfig(roi);
            this.scheduleSyncControls(false);
        }
    }

    public setParticleFilter(filter: any): void {
        const vp = this.getViewportNode();
        if (vp) {
            this.stateManager.updateNodeParametersInPlace(vp.id, filter);
        }
        this.queueWorkerConfig(filter);
        this.scheduleSyncControls(false);
    }
}

function getSliceBounds(axis: string, meshNode: any) {
    const res = resolveSliceDomainBounds(axis, meshNode, null, null);
    return { min: res.min, max: res.max };
}

function formatSIDiameter(d: number): string {
    if (!isFinite(d) || d <= 0) return '0 m';
    if (d >= 0.01) return `${d.toFixed(3)} m`;
    if (d >= 0.001) return `${d.toFixed(4).replace(/0+$/, '')} m`;
    if (d >= 0.00001) return `${d.toFixed(6).replace(/0+$/, '')} m`;
    return `${d.toExponential(2)} m`;
}

